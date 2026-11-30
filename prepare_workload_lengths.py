"""Build the request-length workloads (prompt length, output length) for the simulator.

ShareGPT: real ChatGPT conversations shared by users (the cleaned V3 split used by vLLM).
Alpaca:   Stanford Alpaca instruction data (52K instruction-answer pairs).

For each request we keep the first user message as the prompt and the first model
reply as the output, count both in tokens with the OPT tokenizer, and apply the same
filter as vLLM's ShareGPT benchmark. The prompt text is saved too, for training the
output-length predictor. Filter:
    drop if prompt < 4 or output < 4 tokens
    drop if prompt > 1024 tokens or prompt + output > 2048 tokens (OPT context limit)

Run once on a machine with internet access (it downloads the data and the tokenizer):
    python prepare_workload_lengths.py
"""

import argparse
import json
import os
import urllib.request

import numpy as np
import pandas as pd

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
SHAREGPT_REPO = "anon8231489123/ShareGPT_Vicuna_unfiltered"
SHAREGPT_FILE = "ShareGPT_V3_unfiltered_cleaned_split.json"
ALPACA_URL = "https://raw.githubusercontent.com/tatsu-lab/stanford_alpaca/main/alpaca_data.json"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--project_dir", default=PROJECT_DIR)
    p.add_argument("--tokenizer", default="facebook/opt-13b")
    p.add_argument("--sharegpt_json", default=None, help="Local ShareGPT file. Downloaded if not given.")
    p.add_argument("--alpaca_json", default=None, help="Local Alpaca file. Downloaded if not given.")
    p.add_argument("--min_len", type=int, default=4)
    p.add_argument("--max_prompt_len", type=int, default=1024)
    p.add_argument("--max_total_len", type=int, default=2048)
    return p.parse_args()


def get_sharegpt_file(args, cache_dir):
    if args.sharegpt_json:
        return args.sharegpt_json
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo_id=SHAREGPT_REPO, filename=SHAREGPT_FILE,
                           repo_type="dataset", cache_dir=cache_dir)


def get_alpaca_file(args, raw_dir):
    if args.alpaca_json:
        return args.alpaca_json
    path = os.path.join(raw_dir, "alpaca_data.json")
    if not os.path.exists(path):
        print(f"Downloading Alpaca to {path}")
        urllib.request.urlretrieve(ALPACA_URL, path)
    return path


def load_sharegpt_pairs(path):
    with open(path) as f:
        data = json.load(f)
    ids, prompts, outputs = [], [], []
    for conv in data:
        turns = conv.get("conversations", [])
        if len(turns) < 2:
            continue
        if turns[0].get("from") != "human" or turns[1].get("from") != "gpt":
            continue
        ids.append(conv.get("id", str(len(ids))))
        prompts.append(turns[0]["value"])
        outputs.append(turns[1]["value"])
    return len(data), ids, prompts, outputs


def load_alpaca_pairs(path):
    with open(path) as f:
        data = json.load(f)
    ids, prompts, outputs = [], [], []
    for i, row in enumerate(data):
        prompt = row["instruction"]
        if row.get("input"):
            prompt = prompt + "\n" + row["input"]
        ids.append(str(i))
        prompts.append(prompt)
        outputs.append(row["output"])
    return len(data), ids, prompts, outputs


def count_tokens(tokenizer, texts, batch_size=1000):
    lengths = []
    for start in range(0, len(texts), batch_size):
        enc = tokenizer(texts[start:start + batch_size], add_special_tokens=False)["input_ids"]
        lengths.extend(len(x) for x in enc)
    return np.array(lengths, dtype=np.int64)


def build_workload(name, loader, path, tokenizer, args, data_dir):
    n_raw, ids, prompts, outputs = loader(path)
    print(f"[{name}] {n_raw} raw records, {len(ids)} prompt-answer pairs. Tokenizing...")
    prompt_len = count_tokens(tokenizer, prompts)
    output_len = count_tokens(tokenizer, outputs)

    keep = (prompt_len >= args.min_len) & (output_len >= args.min_len)
    keep &= (prompt_len <= args.max_prompt_len) & (prompt_len + output_len <= args.max_total_len)

    df = pd.DataFrame({"source_id": ids, "prompt_len": prompt_len, "output_len": output_len})[keep]
    df = df.reset_index(drop=True)
    df.insert(0, "request_id", np.arange(len(df)))
    out_csv = os.path.join(data_dir, f"{name}_request_lengths.csv")
    df.to_csv(out_csv, index=False)

    # prompt text of the kept requests, for training the output-length predictor
    kept_prompts = [p for p, k in zip(prompts, keep) if k]
    out_jsonl = os.path.join(data_dir, f"{name}_prompts.jsonl")
    with open(out_jsonl, "w") as f:
        for rid, text in zip(df["request_id"], kept_prompts):
            f.write(json.dumps({"request_id": int(rid), "prompt": text}) + "\n")

    def stats(x):
        return {"mean": round(float(x.mean()), 1), "median": float(np.median(x)),
                "p95": float(np.percentile(x, 95)), "max": int(x.max())}

    summary = {"raw_records": n_raw, "pairs": len(ids), "kept": int(keep.sum()),
               "prompt_len": stats(df["prompt_len"].values),
               "output_len": stats(df["output_len"].values), "csv": out_csv}
    print(f"[{name}] kept {summary['kept']} requests -> {out_csv} (prompts -> {out_jsonl})")
    print(f"[{name}] prompt tokens: {summary['prompt_len']}")
    print(f"[{name}] output tokens: {summary['output_len']}")
    return summary


def main():
    args = parse_args()
    from transformers import AutoTokenizer

    data_dir = os.path.join(args.project_dir, "data")
    raw_dir = os.path.join(data_dir, "raw")
    cache_dir = os.path.join(args.project_dir, "hf_cache")
    os.makedirs(raw_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, cache_dir=cache_dir)

    summary = {"tokenizer": args.tokenizer,
               "filter": {"min_len": args.min_len, "max_prompt_len": args.max_prompt_len,
                          "max_total_len": args.max_total_len}}
    summary["sharegpt"] = build_workload("sharegpt", load_sharegpt_pairs,
                                         get_sharegpt_file(args, cache_dir), tokenizer, args, data_dir)
    summary["alpaca"] = build_workload("alpaca", load_alpaca_pairs,
                                       get_alpaca_file(args, raw_dir), tokenizer, args, data_dir)

    out_json = os.path.join(data_dir, "workload_length_summary.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Summary -> {out_json}")


if __name__ == "__main__":
    main()
