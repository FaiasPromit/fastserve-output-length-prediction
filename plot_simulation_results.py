"""Make the figures and summary tables from the simulation CSVs.

Every number is the mean over seeds of one setting, with a 95% confidence interval from the
t-distribution. "Change vs FastServe" is paired: for each seed it compares a scheduler with
FastServe on the same requests and arrivals, then averages over seeds (negative = faster).
Nothing is averaged across datasets, loads or schedulers.

    python plot_simulation_results.py
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

# figures are drawn at the size they are printed in the paper, in Times (the paper font),
# so their text matches the paper text
plt.rcParams.update({"font.family": "serif",
                     "font.serif": ["TeX Gyre Termes", "Nimbus Roman", "Times New Roman", "STIXGeneral"],
                     "mathtext.fontset": "stix", "font.size": 9})
FIG_WIDTH = 5.6  # inches

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
EXPERIMENTS = ["load_sweep", "prediction_error", "cap_sweep", "starvation_limit", "queue_count"]
INK, GRID = "#333333", "#e6e6e6"
STYLE = {  # one fixed color and marker per policy, in every figure
    "FastServe":                 ("#257de0", "o"),
    "FastServe-SPF (predictor)": ("#f47230", "s"),
    "FastServe-LP (predictor)":  ("#00b894", "^"),
    "FCFS":                      ("#f2a600", "v"),
    "SRPT":                      ("#ee7fac", "D"),
    "FastServe-LP (true)":       ("#008a17", "P"),
    "FastServe-LP-Cap":          ("#6a4ce2", "X"),
    "FastServe-LP":              ("#00b894", "^"),
    "FastServe-SPF":             ("#f47230", "s"),
}
DATASET_TITLE = {"sharegpt": "ShareGPT", "alpaca": "Alpaca"}
METRICS = ["mean_per_token_latency_ms", "p95_per_token_latency_ms", "p99_per_token_latency_ms",
           "short_mean_per_token_latency_ms", "long_mean_per_token_latency_ms", "mean_ttft_ms",
           "throughput_req_per_s"]
SETTING = ["dataset", "policy", "load", "rate_req_per_s", "sigma", "mu", "cap", "kappa", "num_queues"]
PAIR_KEY = ["dataset", "load", "kappa", "num_queues", "seed"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--results_dir", default=os.path.join(PROJECT_DIR, "results", "simulation"))
    return p.parse_args()


def policy_label(row):
    """Scheduler name, plus the source of the prediction for FastServe-LP and FastServe-SPF."""
    if row["scheduler"] in ("FastServe-LP", "FastServe-SPF") and row["prediction"] in ("predictor", "true"):
        return f"{row['scheduler']} ({row['prediction']})"
    return row["scheduler"]


def ci95(x):
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return 0.0
    return float(stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


def add_paired_change(df):
    fs = df[df["policy"] == "FastServe"][PAIR_KEY + ["mean_per_token_latency_ms", "p95_per_token_latency_ms"]]
    fs = fs.drop_duplicates(PAIR_KEY).rename(columns={"mean_per_token_latency_ms": "fs_mean",
                                                      "p95_per_token_latency_ms": "fs_p95"})
    df = df.merge(fs, on=PAIR_KEY, how="left")
    df["mean_change_vs_fastserve_pct"] = (df["mean_per_token_latency_ms"] / df["fs_mean"] - 1) * 100
    df["p95_change_vs_fastserve_pct"] = (df["p95_per_token_latency_ms"] / df["fs_p95"] - 1) * 100
    return df.drop(columns=["fs_mean", "fs_p95"])


def summarize(df):
    cols = METRICS + ["mean_change_vs_fastserve_pct", "p95_change_vs_fastserve_pct"]
    g = df.groupby(SETTING, dropna=False)
    out = g[cols].mean()
    for c in cols:
        out[c + "_ci95"] = g[c].apply(ci95)
    out["seeds"] = g.size()
    return out.reset_index()


def style_axis(ax, xlabel, ylabel, title=""):
    ax.set_title(title, color=INK, fontsize=9)
    ax.set_xlabel(xlabel, color=INK, fontsize=9)
    ax.set_ylabel(ylabel, color=INK, fontsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#999999")
    ax.tick_params(colors=INK, labelsize=8)


def draw(ax, x, y, err, policy):
    color, marker = STYLE[policy]
    ax.errorbar(x, y, yerr=err, color=color, linewidth=1.2, marker=marker, markersize=4,
                markeredgecolor="white", markeredgewidth=0.6, capsize=1.5, elinewidth=0.7, label=policy)


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"Figure -> {path}")


def datasets_in(s):
    return [d for d in ["sharegpt", "alpaca"] if d in set(s["dataset"])]


def plot_latency_vs_rate(s, path):
    """Mean and P95 per-token latency of every scheduler across request rate."""
    ds_list = datasets_in(s)
    rows = [("mean_per_token_latency_ms", "mean per-token latency (ms)"),
            ("p95_per_token_latency_ms", "P95 per-token latency (ms)")]
    order = ["FCFS", "FastServe", "FastServe-LP (predictor)", "FastServe-LP (true)",
             "FastServe-SPF (predictor)", "SRPT"]
    fig, axes = plt.subplots(2, len(ds_list), figsize=(FIG_WIDTH, 3.7), squeeze=False)
    for col, ds in enumerate(ds_list):
        for row, (m, ylabel) in enumerate(rows):
            ax = axes[row][col]
            for p in order:
                sub = s[(s["dataset"] == ds) & (s["policy"] == p)].sort_values("rate_req_per_s")
                if len(sub):
                    draw(ax, sub["rate_req_per_s"], sub[m], sub[m + "_ci95"], p)
            ax.set_yscale("log")
            style_axis(ax, "request rate (req/s)", ylabel, DATASET_TITLE[ds] if row == 0 else "")
    axes[0][0].legend(frameon=False, fontsize=7, handlelength=1.6, labelspacing=0.3)
    save(fig, path)


def plot_change_vs_fastserve(s, path):
    """Paired change in mean per-token latency against FastServe, across request rate."""
    ds_list = datasets_in(s)
    m = "mean_change_vs_fastserve_pct"
    fig, axes = plt.subplots(1, len(ds_list), figsize=(FIG_WIDTH, 2.1), squeeze=False)
    for col, ds in enumerate(ds_list):
        ax = axes[0][col]
        ax.axhline(0, color=STYLE["FastServe"][0], linewidth=1.0, linestyle="--", label="FastServe")
        for p in ["FastServe-LP (predictor)", "FastServe-LP (true)", "FastServe-SPF (predictor)"]:
            sub = s[(s["dataset"] == ds) & (s["policy"] == p)].sort_values("rate_req_per_s")
            if len(sub):
                draw(ax, sub["rate_req_per_s"], sub[m], sub[m + "_ci95"], p)
        style_axis(ax, "request rate (req/s)", "mean latency vs FastServe (%)",
                   DATASET_TITLE[ds])
    axes[0][0].legend(frameon=False, fontsize=7, handlelength=1.6, labelspacing=0.3)
    save(fig, path)


def plot_prediction_error(s, path):
    """Paired change against FastServe as the prediction gets noisier (top) or biased (bottom)."""
    ds_list = datasets_in(s)
    m = "mean_change_vs_fastserve_pct"
    fig, axes = plt.subplots(2, len(ds_list), figsize=(FIG_WIDTH, 3.7), squeeze=False)
    for col, ds in enumerate(ds_list):
        part = s[(s["dataset"] == ds) & s["policy"].isin(["FastServe-LP", "FastServe-LP-Cap", "FastServe-SPF"])]
        for row, (x, xlabel, other) in enumerate([("sigma", r"prediction noise $\sigma$ (bias $\mu=0$)", "mu"),
                                                 ("mu", r"prediction bias $\mu$ (noise $\sigma=0$)", "sigma")]):
            ax = axes[row][col]
            ax.axhline(0, color=STYLE["FastServe"][0], linewidth=1.0, linestyle="--", label="FastServe")
            for p in ["FastServe-LP", "FastServe-LP-Cap", "FastServe-SPF"]:
                sub = part[(part["policy"] == p) & (part[other] == 0)].sort_values(x)
                if len(sub):
                    draw(ax, sub[x], sub[m], sub[m + "_ci95"], p)
            style_axis(ax, xlabel, "mean latency vs FastServe (%)",
                       DATASET_TITLE[ds] if row == 0 else "")
    # one legend above the panels, so it never covers a line
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, fontsize=8,
               bbox_to_anchor=(0.5, 1.0), handlelength=1.6, columnspacing=1.2)
    fig.savefig(path, dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"Figure -> {path}")


def plot_starvation_limit(s, path):
    """Mean per-token latency across starvation limits, one row per load."""
    ds_list = datasets_in(s)
    loads = sorted(s["load"].unique())
    kappas = sorted(s["kappa"].unique())
    pos = {k: i for i, k in enumerate(kappas)}
    fig, axes = plt.subplots(len(loads), len(ds_list), figsize=(FIG_WIDTH, 2.1 * len(loads)), squeeze=False)
    for col, ds in enumerate(ds_list):
        for row, load in enumerate(loads):
            ax = axes[row][col]
            part = s[(s["dataset"] == ds) & (s["load"] == load)]
            for p in ["FastServe", "FastServe-LP (predictor)", "FastServe-SPF (predictor)"]:
                sub = part[part["policy"] == p].sort_values("kappa")
                if len(sub):
                    draw(ax, [pos[k] for k in sub["kappa"]], sub["mean_per_token_latency_ms"],
                         sub["mean_per_token_latency_ms_ci95"], p)
            ax.set_xticks(range(len(kappas)))
            ax.set_xticklabels([r"$\infty$" if np.isinf(k) else f"{k:g}" for k in kappas])
            rate = part["rate_req_per_s"].iloc[0] if len(part) else float("nan")
            style_axis(ax, r"starvation limit $\kappa$ ($\alpha=\kappa\bar{S}$)", "mean per-token latency (ms)",
                       f"{DATASET_TITLE[ds]}, {rate:.2f} req/s")
    axes[0][0].legend(frameon=False, fontsize=7, handlelength=1.6, labelspacing=0.3)
    save(fig, path)


def main():
    args = parse_args()
    d = args.results_dir
    summaries = {}
    for exp in EXPERIMENTS:
        path = os.path.join(d, f"{exp}_runs.csv")
        if not os.path.exists(path):
            print(f"skip {exp}: {path} not found")
            continue
        df = pd.read_csv(path)
        df["policy"] = df.apply(policy_label, axis=1)
        s = summarize(add_paired_change(df))
        s.to_csv(os.path.join(d, f"{exp}_summary.csv"), index=False)
        print(f"Table -> {os.path.join(d, f'{exp}_summary.csv')}")
        summaries[exp] = s

    if "load_sweep" in summaries:
        s = summaries["load_sweep"]
        plot_latency_vs_rate(s, os.path.join(d, "load_sweep_latency_vs_rate.png"))
        plot_change_vs_fastserve(s, os.path.join(d, "load_sweep_change_vs_fastserve.png"))
        with open(os.path.join(d, "simulation_settings.json")) as f:
            heavy_load = json.load(f)["heavy_load"]
        heavy = s[np.isclose(s["load"], heavy_load)]
        table = heavy[["dataset", "policy", "rate_req_per_s", "short_mean_per_token_latency_ms",
                       "long_mean_per_token_latency_ms", "p95_per_token_latency_ms", "p99_per_token_latency_ms"]]
        path = os.path.join(d, "load_sweep_short_long_at_heavy_load.csv")
        table.to_csv(path, index=False)
        print(f"Table -> {path}")
    if "prediction_error" in summaries:
        plot_prediction_error(summaries["prediction_error"], os.path.join(d, "prediction_error.png"))
    if "starvation_limit" in summaries:
        plot_starvation_limit(summaries["starvation_limit"], os.path.join(d, "starvation_limit.png"))


if __name__ == "__main__":
    main()
