"""Fit the simulator's iteration-time formula to the measured GPU iteration times.

    iteration (ms) = D0 + D1*(b-1) + D2*sum(context of decoding requests)
                     + sum over prefilling requests of (A + Bp*L + Cp*L^2)

D0 is the time of the smallest iteration, D1 the extra time per extra request in the batch,
D2 the time to read one past token's keys and values, and A + Bp*L + Cp*L^2 the extra
work of reading an L-token prompt (Cp is the attention part).

First D0, D1 and D2 are fitted on the decode measurements. Then D0 and D1 are kept and
A, Bp and Cp are fitted on the prefill measurements. Both fits keep the relative error
small, so short iterations are priced as well as long ones.

    python fit_iteration_time_model.py
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# drawn at the size it is printed in the paper, in Times (the paper font)
plt.rcParams.update({"font.family": "serif",
                     "font.serif": ["TeX Gyre Termes", "Nimbus Roman", "Times New Roman", "STIXGeneral"],
                     "mathtext.fontset": "stix", "font.size": 9})

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
BLUES = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]  # ordinal ramp for batch sizes
INK, GRID = "#333333", "#e6e6e6"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--results_dir", default=os.path.join(PROJECT_DIR, "results", "gpu_iteration_times"))
    return p.parse_args()


def relative_lstsq(features, target, offset=0.0):
    """Least squares on (target - offset), each row divided by target (relative error)."""
    coef, *_ = np.linalg.lstsq(features / target[:, None], (target - offset) / target, rcond=None)
    return coef


def fit_quality(pred, target):
    ss_res = float(((target - pred) ** 2).sum())
    ss_tot = float(((target - target.mean()) ** 2).sum())
    return {"r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0,
            "max_relative_error": float(np.max(np.abs(pred - target) / target))}


def decode_pred(c, b, ctx):
    return c["D0"] + c["D1"] * (b - 1) + c["D2"] * b * ctx


def prefill_pred(c, n, plen):
    return c["D0"] + c["D1"] * (n - 1) + n * (c["A"] + c["Bp"] * plen + c["Cp"] * plen ** 2)


def pick_four(values):
    values = sorted(set(values))
    if len(values) <= 4:
        return values
    return [values[i] for i in np.round(np.linspace(0, len(values) - 1, 4)).astype(int)]


def style_axis(ax, xlabel, title):
    ax.set_title(title, color=INK, fontsize=9)
    ax.set_xlabel(xlabel, color=INK, fontsize=9)
    ax.set_ylabel("iteration time (ms)", color=INK, fontsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#999999")
    ax.tick_params(colors=INK, labelsize=8)


def plot_panel(ax, df, x_col, predict, title, xlabel):
    for color, bs in zip(BLUES, pick_four(df["batch_size"])):
        sub = df[df["batch_size"] == bs].sort_values(x_col)
        xs = np.linspace(sub[x_col].min(), sub[x_col].max(), 100)
        ax.plot(xs, predict(bs, xs), color=color, linewidth=1.2)
        ax.plot(sub[x_col], sub["median_ms"], "o", color=color, markersize=4,
                markeredgecolor="white", markeredgewidth=0.6, label=f"batch {bs}")
    style_axis(ax, xlabel, title)
    ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.25),
              handletextpad=0.2, columnspacing=0.8)


def main():
    args = parse_args()
    dec = pd.read_csv(os.path.join(args.results_dir, "decode_iteration_times.csv"))
    pre = pd.read_csv(os.path.join(args.results_dir, "prefill_iteration_times.csv"))

    b, ctx, t_dec = dec["batch_size"].values, dec["context_len"].values, dec["median_ms"].values
    d0, d1, d2 = relative_lstsq(np.column_stack([np.ones(len(dec)), b - 1, b * ctx]), t_dec)

    n, plen, t_pre = pre["batch_size"].values, pre["prompt_len"].values.astype(float), pre["median_ms"].values
    a, bp, cp = relative_lstsq(np.column_stack([n, n * plen, n * plen ** 2]), t_pre, offset=d0 + d1 * (n - 1))

    c = {"D0": float(d0), "D1": float(d1), "D2": float(d2), "A": float(a), "Bp": float(bp), "Cp": float(cp)}
    model = {
        "formula": "D0 + D1*(b-1) + D2*sum(decode context) + sum_prefill(A + Bp*L + Cp*L^2)",
        "coefficients": c,
        "decode_fit": dict(fit_quality(decode_pred(c, b, ctx), t_dec), points=len(dec)),
        "prefill_fit": dict(fit_quality(prefill_pred(c, n, plen), t_pre), points=len(pre)),
    }
    out_json = os.path.join(args.results_dir, "iteration_time_model.json")
    with open(out_json, "w") as f:
        json.dump(model, f, indent=2)
    print(json.dumps(model, indent=2))
    print(f"Iteration-time model -> {out_json}")

    fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.4))
    plot_panel(axes[0], pre, "prompt_len", lambda bs, x: prefill_pred(c, bs, x),
               "Prefill iteration", "prompt length (tokens)")
    plot_panel(axes[1], dec, "context_len", lambda bs, x: decode_pred(c, bs, x),
               "Decode iteration", "context length (tokens)")
    fig.tight_layout()
    out_png = os.path.join(args.results_dir, "iteration_time_fit.png")
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.03)
    print(f"Figure -> {out_png}")


if __name__ == "__main__":
    main()
