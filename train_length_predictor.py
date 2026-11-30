"""Train the output-length predictor and attach its predictions to the request-length files.

The predictor is TF-IDF features of the prompt (1- and 2-grams) with ridge regression on
log(1 + n), where n is the output length in tokens. Each dataset is split 70% / 30% with a
fixed seed. The predictor is trained on the 70% part; the simulator draws its requests only
from the held-out 30%, so every prediction it uses is for an unseen prompt.

Adds two columns to data/<dataset>_request_lengths.csv:
    split                   "train" or "test"
    predicted_output_len    predicted output length (tokens)
and writes data/length_predictor_report.json with the predictor's quality on the test part.

    python train_length_predictor.py
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--project_dir", default=PROJECT_DIR)
    p.add_argument("--datasets", default="sharegpt,alpaca")
    p.add_argument("--train_fraction", type=float, default=0.7)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ridge_alpha", type=float, default=1.0)
    return p.parse_args()


def quality(true_len, pred_len):
    log_err = np.log1p(pred_len) - np.log1p(true_len)
    ratio = pred_len / true_len
    return {
        "log_rmse": float(np.sqrt(np.mean(log_err ** 2))),
        "within_factor_2_percent": float(np.mean((ratio >= 0.5) & (ratio <= 2.0)) * 100),
        "spearman": float(spearmanr(true_len, pred_len).correlation),
        "kendall_tau": float(kendalltau(true_len, pred_len).correlation),
        "mae_tokens": float(np.mean(np.abs(pred_len - true_len))),
        "mean_output_tokens": float(np.mean(true_len)),
        "over_prediction_percent": float(np.mean(pred_len > true_len) * 100),
    }


def train_one(name, data_dir, args):
    lengths_path = os.path.join(data_dir, f"{name}_request_lengths.csv")
    df = pd.read_csv(lengths_path)
    prompts = pd.read_json(os.path.join(data_dir, f"{name}_prompts.jsonl"), lines=True)
    df = df.drop(columns=["split", "predicted_output_len"], errors="ignore")
    df = df.merge(prompts, on="request_id", how="left", validate="one_to_one")

    rng = np.random.default_rng(args.seed)
    is_train = rng.random(len(df)) < args.train_fraction
    df["split"] = np.where(is_train, "train", "test")

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    x_train = vectorizer.fit_transform(df.loc[is_train, "prompt"])
    y_train = np.log1p(df.loc[is_train, "output_len"].values)
    model = Ridge(alpha=args.ridge_alpha).fit(x_train, y_train)

    pred = np.expm1(model.predict(vectorizer.transform(df["prompt"])))
    max_out = 2048 - df["prompt_len"].values
    df["predicted_output_len"] = np.clip(np.rint(pred), 1, max_out).astype(int)

    test = df[~is_train]
    report = {"train_requests": int(is_train.sum()), "test_requests": int((~is_train).sum()),
              **quality(test["output_len"].values.astype(float),
                        test["predicted_output_len"].values.astype(float))}
    df.drop(columns=["prompt"]).to_csv(lengths_path, index=False)
    print(f"[{name}] {report}")
    return report


def main():
    args = parse_args()
    data_dir = os.path.join(args.project_dir, "data")
    report = {"features": "TF-IDF 1-2 grams of the prompt",
              "model": f"ridge regression (alpha={args.ridge_alpha}) on log(1+n)",
              "train_fraction": args.train_fraction, "seed": args.seed}
    for name in args.datasets.split(","):
        report[name] = train_one(name, data_dir, args)
    out = os.path.join(data_dir, "length_predictor_report.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"Report -> {out}")


if __name__ == "__main__":
    main()
