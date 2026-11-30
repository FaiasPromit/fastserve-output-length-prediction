"""Measure iteration times of an LLM on one GPU, for the simulator's iteration-time model.

Two kinds of iterations are timed, the same two that FastServe's scheduler reasons about:
  prefill iteration: the first iteration of a request, which processes the whole prompt;
                     timed for each (batch size, prompt length)
  decode iteration:  every later iteration, which makes one new token per request;
                     timed for each (batch size, context length), where the context
                     length is the number of tokens already in the KV cache

Each setting gets warm-up runs, then timed runs; we keep the median.
For decode iterations the KV cache is filled with random values of the right shape,
since the iteration time depends only on the shape, not on the values.

Download the model once (on a node with internet access):
    python measure_gpu_iteration_times.py --download_only
Then run the measurement on a GPU node:
    python measure_gpu_iteration_times.py
"""

import argparse
import json
import os
import platform
import statistics
import time
from datetime import datetime

import pandas as pd
import torch

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--project_dir", default=PROJECT_DIR)
    p.add_argument("--model", default="facebook/opt-13b")
    p.add_argument("--output_dir", default=None, help="Default: <project_dir>/results/gpu_iteration_times")
    p.add_argument("--prefill_batch_sizes", default="1,2,4,8")
    p.add_argument("--prompt_lengths", default="16,32,64,128,256,512,1024")
    p.add_argument("--decode_batch_sizes", default="1,2,4,8,16,32,64")
    p.add_argument("--context_lengths", default="128,256,512,1024,1536,2000")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--repeats", type=int, default=10)
    p.add_argument("--memory_fraction", type=float, default=0.90,
                   help="Skip a setting if it needs more than this share of the free GPU memory.")
    p.add_argument("--download_only", action="store_true")
    return p.parse_args()


def int_list(text):
    return [int(x) for x in text.split(",") if x]


def download_model(model_name, cache_dir):
    from huggingface_hub import list_repo_files, snapshot_download
    # fetch one copy of the weights: safetensors if the repo has them, otherwise .bin
    files = list_repo_files(model_name)
    weights = "*.safetensors" if any(f.endswith(".safetensors") for f in files) else "*.bin"
    path = snapshot_download(model_name, cache_dir=cache_dir, allow_patterns=["*.json", "*.txt", weights])
    print(f"Model files ready at {path}")


def load_model(model_name, cache_dir, device):
    from transformers import AutoModelForCausalLM
    kwargs = {"cache_dir": cache_dir, "torch_dtype": torch.float16 if device == "cuda" else torch.float32}
    if device == "cuda":
        kwargs.update({"device_map": {"": 0}, "low_cpu_mem_usage": True})
    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    if device != "cuda":
        model = model.to(device)
    model.eval()
    return model


def time_forward(fn, device, warmup, repeats):
    """Run fn warmup + repeats times and return the timed runs in milliseconds."""
    times = []
    for i in range(warmup + repeats):
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        if device == "cuda":
            torch.cuda.synchronize()
        if i >= warmup:
            times.append((time.perf_counter() - start) * 1000.0)
    return times


def fits_in_memory(needed_bytes, device, memory_fraction):
    if device != "cuda":
        return True
    free_bytes, _ = torch.cuda.mem_get_info()
    return needed_bytes < memory_fraction * free_bytes


def model_shape(model):
    cfg = model.config
    n_heads = cfg.num_attention_heads
    return cfg.num_hidden_layers, n_heads, cfg.hidden_size // n_heads, cfg.vocab_size


def measure_prefill(model, device, dtype, batch_sizes, prompt_lengths, args):
    n_layers, n_heads, head_dim, vocab = model_shape(model)
    rows = []
    for bs in batch_sizes:
        for plen in prompt_lengths:
            # eager attention keeps a (batch, heads, len, len) score matrix per layer in fp16 and fp32
            act_bytes = bs * n_heads * plen * plen * 6 + (1 << 30)
            if not fits_in_memory(act_bytes, device, args.memory_fraction):
                print(f"  skip prefill batch={bs} prompt={plen} (not enough GPU memory)")
                continue
            input_ids = torch.randint(10, vocab - 10, (bs, plen), device=device)
            mask = torch.ones(bs, plen, dtype=torch.long, device=device)

            def forward_once():
                # like a serving engine, compute the next-token logits only for the last position
                with torch.no_grad():
                    hidden = model.model(input_ids=input_ids, attention_mask=mask, use_cache=False)[0]
                    model.lm_head(hidden[:, -1:, :])

            t = time_forward(forward_once, device, args.warmup, args.repeats)
            rows.append({"batch_size": bs, "prompt_len": plen, "total_tokens": bs * plen,
                         "median_ms": statistics.median(t), "min_ms": min(t), "max_ms": max(t)})
            print(f"  prefill batch={bs:3d} prompt={plen:5d}: {rows[-1]['median_ms']:.2f} ms")
            del input_ids, mask
            if device == "cuda":
                torch.cuda.empty_cache()
    return rows


def measure_decode(model, device, dtype, batch_sizes, context_lengths, args):
    n_layers, n_heads, head_dim, vocab = model_shape(model)
    bytes_per_value = 2 if dtype == torch.float16 else 4
    rows = []
    for bs in batch_sizes:
        for ctx in context_lengths:
            kv_bytes = 2 * n_layers * bs * n_heads * ctx * head_dim * bytes_per_value
            # one extra layer of K and V is copied during the iteration
            needed = kv_bytes * (1 + 1.0 / n_layers) + (1 << 30)
            if not fits_in_memory(needed, device, args.memory_fraction):
                print(f"  skip decode batch={bs} context={ctx} (not enough GPU memory)")
                continue
            past = tuple(
                (torch.randn(bs, n_heads, ctx, head_dim, dtype=dtype, device=device) * 0.1,
                 torch.randn(bs, n_heads, ctx, head_dim, dtype=dtype, device=device) * 0.1)
                for _ in range(n_layers))
            input_ids = torch.randint(10, vocab - 10, (bs, 1), device=device)
            mask = torch.ones(bs, ctx + 1, dtype=torch.long, device=device)

            def forward_once():
                # use_cache=False: the iteration still reads the whole cache, but the
                # grown cache is not kept, so every timed run sees the same context length
                with torch.no_grad():
                    hidden = model.model(input_ids=input_ids, attention_mask=mask,
                                         past_key_values=past, use_cache=False)[0]
                    model.lm_head(hidden)

            t = time_forward(forward_once, device, args.warmup, args.repeats)
            rows.append({"batch_size": bs, "context_len": ctx, "kv_tokens": bs * ctx,
                         "median_ms": statistics.median(t), "min_ms": min(t), "max_ms": max(t)})
            print(f"  decode  batch={bs:3d} context={ctx:5d}: {rows[-1]['median_ms']:.2f} ms")
            del past, input_ids, mask
            if device == "cuda":
                torch.cuda.empty_cache()
    return rows


def main():
    args = parse_args()
    cache_dir = os.path.join(args.project_dir, "hf_cache")
    out_dir = args.output_dir or os.path.join(args.project_dir, "results", "gpu_iteration_times")

    if args.download_only:
        download_model(args.model, cache_dir)
        return

    os.makedirs(out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print(f"Loading {args.model} on {device}")
    model = load_model(args.model, cache_dir, device)

    print("Measuring prefill iterations")
    prefill = measure_prefill(model, device, dtype, int_list(args.prefill_batch_sizes),
                              int_list(args.prompt_lengths), args)
    pd.DataFrame(prefill).to_csv(os.path.join(out_dir, "prefill_iteration_times.csv"), index=False)

    print("Measuring decode iterations")
    decode = measure_decode(model, device, dtype, int_list(args.decode_batch_sizes),
                            int_list(args.context_lengths), args)
    pd.DataFrame(decode).to_csv(os.path.join(out_dir, "decode_iteration_times.csv"), index=False)

    import transformers
    info = {"model": args.model, "device": device,
            "gpu": torch.cuda.get_device_name(0) if device == "cuda" else platform.processor(),
            "dtype": str(dtype), "attention": getattr(model.config, "_attn_implementation", "eager"),
            "torch": torch.__version__, "transformers": transformers.__version__,
            "warmup": args.warmup, "repeats": args.repeats,
            "date": datetime.now().isoformat(timespec="seconds")}
    with open(os.path.join(out_dir, "measurement_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    print(f"Results -> {out_dir}")


if __name__ == "__main__":
    main()
