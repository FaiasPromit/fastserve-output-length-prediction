"""Run the simulation experiments and save one CSV of runs per experiment.

load_sweep         all schedulers across load levels
prediction_error   FastServe-LP, FastServe-LP-Cap and FastServe-SPF as the prediction gets noisier
                   (sigma) or biased (mu), at heavy load
cap_sweep          FastServe-LP-Cap with the predictor across cap values c, at heavy load
starvation_limit   starvation limit alpha = kappa * S_bar, at heavy load and at overload
queue_count        number of queues K, at heavy load

Every experiment runs on ShareGPT and Alpaca with batch size 8, K = the fewest queues whose quanta
cover the longest request, alpha = 8 x the mean standalone request time, 6000 requests per run and
10 seeds. Requests come from the held-out 30% split of the predictor. Load levels are fractions of
the request rate that keeps a full batch busy; every row also records the rate in req/s.

    python run_simulation_experiments.py \
        --iteration_time_model results/gpu_iteration_times/iteration_time_model.json
    python run_simulation_experiments.py --quick     # small test run
"""

import argparse
import itertools
import json
import os
import time
from multiprocessing import Pool

import pandas as pd

from fastserve_simulator import (IterationTimeModel, SimConfig, capacity_req_per_s, mean_standalone_ms,
                                 queues_to_cover, simulate)

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
ALL_EXPERIMENTS = ["load_sweep", "prediction_error", "cap_sweep", "starvation_limit", "queue_count"]
INF = float("inf")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--project_dir", default=PROJECT_DIR)
    p.add_argument("--iteration_time_model", default=None,
                   help="iteration_time_model.json from the GPU measurement; parametric defaults if not given")
    p.add_argument("--experiments", default=",".join(ALL_EXPERIMENTS))
    p.add_argument("--datasets", default="sharegpt,alpaca")
    p.add_argument("--n_requests", type=int, default=6000)
    p.add_argument("--seeds", type=int, default=10)
    p.add_argument("--max_batch_size", type=int, default=8)
    p.add_argument("--kappa", type=float, default=8.0, help="starvation limit alpha = kappa * S_bar")
    p.add_argument("--cap", type=int, default=2)
    p.add_argument("--heavy_load", type=float, default=0.98,
                   help="load of prediction_error, cap_sweep and queue_count")
    p.add_argument("--overload", type=float, default=1.05, help="second load of starvation_limit")
    p.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    p.add_argument("--output_dir", default=None, help="Default: <project_dir>/results/simulation")
    p.add_argument("--quick", action="store_true")
    return p.parse_args()


def build_runs(args, info):
    seeds = list(range(args.seeds))
    loads = [0.40, 0.56, 0.75, 0.85, 0.94, 0.98, 1.02]
    sigmas, mus = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0], [-2.0, -1.0, 0.0, 1.0, 2.0]
    caps, kappas, queue_counts = [0, 1, 2, 3, 4, 5], [1, 2, 4, 8, 16, INF], [4, 6, 8, 10, 12, 14]
    if args.quick:
        seeds, loads, sigmas, mus = seeds[:2], [0.75, 0.98], [0.0, 1.0], [-2.0, 2.0]
        caps, kappas, queue_counts = [0, 2], [8, INF], [8, 12]

    runs = []
    for exp, ds in itertools.product(args.experiments.split(","), args.datasets.split(",")):
        d = info[ds]

        def add(scheduler, prediction, load, seed, sigma=0.0, mu=0.0, cap=args.cap,
                kappa=args.kappa, num_queues=None):
            runs.append({"experiment": exp, "dataset": ds, "scheduler": scheduler, "prediction": prediction,
                         "load": load, "rate_req_per_s": load * d["capacity_req_per_s"], "seed": seed,
                         "sigma": sigma, "mu": mu, "cap": cap, "kappa": kappa,
                         "starve_limit_ms": kappa * d["mean_standalone_ms"],
                         "num_queues": num_queues or d["num_queues"], "max_batch_size": args.max_batch_size})

        refs = [("FastServe", "none"), ("SRPT", "true")]
        if exp == "load_sweep":
            policies = [("FCFS", "none"), ("FastServe", "none"), ("FastServe-LP", "predictor"),
                        ("FastServe-LP", "true"), ("FastServe-SPF", "predictor"), ("SRPT", "true")]
            for (s, pr), load, seed in itertools.product(policies, loads, seeds):
                add(s, pr, load, seed)
        elif exp == "prediction_error":
            for s, seed in itertools.product(["FastServe-LP", "FastServe-LP-Cap", "FastServe-SPF"], seeds):
                for sigma in sigmas:
                    add(s, "noise", args.heavy_load, seed, sigma=sigma)
                for mu in mus:
                    if mu != 0.0:
                        add(s, "noise", args.heavy_load, seed, mu=mu)
            for (s, pr), seed in itertools.product(refs, seeds):
                add(s, pr, args.heavy_load, seed)
        elif exp == "cap_sweep":
            for c, seed in itertools.product(caps, seeds):
                add("FastServe-LP-Cap", "predictor", args.heavy_load, seed, cap=c)
            for (s, pr), seed in itertools.product(refs + [("FastServe-LP", "predictor")], seeds):
                add(s, pr, args.heavy_load, seed)
        elif exp == "starvation_limit":
            policies = [("FastServe", "none"), ("FastServe-LP", "predictor"), ("FastServe-SPF", "predictor")]
            for (s, pr), load, kappa, seed in itertools.product(policies, [args.heavy_load, args.overload],
                                                               kappas, seeds):
                add(s, pr, load, seed, kappa=kappa)
        elif exp == "queue_count":
            policies = [("FastServe", "none"), ("FastServe-LP", "predictor"), ("FastServe-SPF", "predictor")]
            for (s, pr), k, seed in itertools.product(policies, queue_counts, seeds):
                add(s, pr, args.heavy_load, seed, num_queues=k)
        else:
            raise ValueError(f"unknown experiment {exp}")
    return runs


# loaded once in each worker process
_DATA, _TIMES, _N = None, None, None


def init_worker(length_files, iteration_time_model, n_requests):
    global _DATA, _TIMES, _N
    _DATA = {ds: pd.read_csv(path).query("split == 'test'").reset_index(drop=True)
             for ds, path in length_files.items()}
    _TIMES = IterationTimeModel.from_json(iteration_time_model)
    _N = n_requests


def run_one(run):
    cfg = SimConfig(scheduler=run["scheduler"], max_batch_size=run["max_batch_size"],
                    num_queues=run["num_queues"], starve_limit_ms=run["starve_limit_ms"], cap=run["cap"])
    prediction = "true" if run["prediction"] == "none" else run["prediction"]
    t0 = time.time()
    metrics = simulate(_DATA[run["dataset"]], _TIMES, cfg, _N, run["rate_req_per_s"], run["seed"],
                       prediction=prediction, sigma=run["sigma"], mu=run["mu"])
    return dict(run, **metrics, sim_seconds=round(time.time() - t0, 2))


def main():
    args = parse_args()
    out_dir = args.output_dir or os.path.join(args.project_dir, "results", "simulation")
    os.makedirs(out_dir, exist_ok=True)
    if args.quick:
        args.n_requests = min(args.n_requests, 600)

    times = IterationTimeModel.from_json(args.iteration_time_model)
    datasets = args.datasets.split(",")
    length_files = {ds: os.path.join(args.project_dir, "data", f"{ds}_request_lengths.csv") for ds in datasets}
    info = {}
    for ds in datasets:
        df = pd.read_csv(length_files[ds])
        if "split" not in df:
            raise SystemExit(f"{length_files[ds]} has no split column: run train_length_predictor.py first")
        test = df[df["split"] == "test"]
        info[ds] = {"test_requests": len(test),
                    "mean_prompt_len": float(test["prompt_len"].mean()),
                    "mean_output_len": float(test["output_len"].mean()),
                    "capacity_req_per_s": float(capacity_req_per_s(test, times, args.max_batch_size)),
                    "num_queues": int(queues_to_cover(df, times)),
                    "mean_standalone_ms": mean_standalone_ms(test, times)}
        print(f"[{ds}] {info[ds]}")

    with open(os.path.join(out_dir, "simulation_settings.json"), "w") as f:
        json.dump({"iteration_time_model": args.iteration_time_model or "parametric defaults",
                   "coefficients": times.as_dict(), "datasets": info, "n_requests": args.n_requests,
                   "seeds": args.seeds, "max_batch_size": args.max_batch_size, "kappa": args.kappa,
                   "cap": args.cap, "heavy_load": args.heavy_load, "overload": args.overload}, f, indent=2)

    runs = build_runs(args, info)
    print(f"{len(runs)} runs on {args.workers} workers")
    t0, rows = time.time(), []
    with Pool(args.workers, initializer=init_worker,
              initargs=(length_files, args.iteration_time_model, args.n_requests)) as pool:
        for i, row in enumerate(pool.imap_unordered(run_one, runs, chunksize=2), 1):
            rows.append(row)
            if i % 50 == 0 or i == len(runs):
                print(f"  {i}/{len(runs)} done ({time.time() - t0:.0f}s)", flush=True)

    df = pd.DataFrame(rows)
    for exp, part in df.groupby("experiment"):
        path = os.path.join(out_dir, f"{exp}_runs.csv")
        part.sort_values(["dataset", "scheduler", "prediction", "load", "sigma", "mu", "cap", "kappa",
                          "num_queues", "seed"]).to_csv(path, index=False)
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
