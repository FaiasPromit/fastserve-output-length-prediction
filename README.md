# Output Length Prediction for FastServe

Code for the report *Adding Output Length Prediction to FastServe's Skip-Join MLFQ Scheduler*
([paper](paper.pdf)), by Faias Satter and Mohammad Farhad. We did this work as the course project for
CSCE 555: Principles of Operating Systems Theory at the University of Louisiana at Lafayette (ULL).

FastServe schedules LLM requests with a skip-join multi-level feedback queue (MLFQ). It places each
request by its prompt length, because the output length is unknown when the request arrives. We ask
two questions: (i) can a rough output-length prediction move FastServe closer to SRPT, and (ii) how
much does a wrong prediction hurt? We try the prediction in two places:

- **FastServe-LP** uses the predicted output length to choose the starting queue.
- **FastServe-SPF** (shortest predicted first) keeps FastServe's queues and uses the prediction only
  to order the requests inside each queue.

We compare them with FCFS, FastServe and SRPT in an iteration-level simulator. The simulator takes
its iteration times from a formula fitted to measurements of OPT-13B on an NVIDIA A100 GPU, replays
real ShareGPT and Alpaca requests, and uses a TF-IDF + ridge regression predictor trained on real
prompts.

## Main result

Mean per-token latency (ms) at heavy load, with the paired change against FastServe (negative = faster):

| Scheduler | ShareGPT | Alpaca |
|---|---|---|
| FCFS | 2805 (+191%) | 649 (+298%) |
| FastServe | 968 | 163 |
| FastServe-LP (predictor) | 1209 (+25.3%) | 199 (+18.4%) |
| FastServe-LP (true) | 1065 (+10.0%) | 153 (−9.8%) |
| FastServe-SPF (predictor) | 886 (−8.5%) | 146 (−9.8%) |
| SRPT (true) | 88 (−90.8%) | 35 (−76.3%) |

FastServe-SPF is never slower than FastServe at any load and stays faster under every level of
prediction noise and bias we tested. FastServe-LP gains only below saturation and is hurt badly by
predictions that are too high.

## Files

| File | What it does |
|---|---|
| `prepare_workload_lengths.py` | Downloads ShareGPT and Alpaca, counts prompt and output tokens with the OPT tokenizer, and applies vLLM's ShareGPT filter. |
| `train_length_predictor.py` | Trains the predictor (TF-IDF + ridge regression on log output length) on a 70% split and adds its predicted output length for every request. |
| `measure_gpu_iteration_times.py` | Times prefill and decode iterations of OPT-13B on one GPU. |
| `fit_iteration_time_model.py` | Fits the iteration-time formula to the GPU measurements. |
| `fastserve_simulator.py` | The simulator: FCFS, FastServe, FastServe-LP, FastServe-LP-Cap, FastServe-SPF and SRPT. |
| `check_simulator.py` | Small correctness checks for the simulator. |
| `run_simulation_experiments.py` | Runs all experiments: load sweep, prediction error, cap sweep, starvation limit and queue count. |
| `plot_simulation_results.py` | Summary tables (mean and 95% CI over 10 seeds) and figures. |
| `*.sbatch` | SLURM job scripts for the GPU measurement and the simulation experiments. |
| `results/` | Our measured iteration times, fitted formula, simulation runs, summaries and figures. |

The iteration-time formula is

```
iteration (ms) = D0 + D1*(b-1) + D2*sum(context of decoding requests)
                 + sum over prefilling requests of (A + Bp*L + Cp*L^2)
```

where `b` is the batch size and `L` is the prompt length.

## Setup

```bash
export HF_HOME=$PWD/hf_cache
export XDG_CACHE_HOME=$PWD/cache
conda create --prefix ./env python=3.10 -y
conda activate ./env
pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

The two `export` lines keep the model, data and pip caches inside the repository folder. Set them
again in each new shell before steps 1 and 2 below; the job scripts set them on their own.

## Running

1. Prepare the requests (needs internet):
   ```bash
   python prepare_workload_lengths.py
   ```
2. Download OPT-13B (needs internet), then measure iteration times on a GPU and fit the formula:
   ```bash
   python measure_gpu_iteration_times.py --download_only
   sbatch measure_gpu_iteration_times.sbatch
   ```
3. Train the predictor, check the simulator, run all experiments and make the figures (CPU only):
   ```bash
   sbatch run_simulation_experiments.sbatch
   ```

Without SLURM, run the commands inside the `.sbatch` files directly. The job scripts use our
cluster's account, partitions and modules; change those lines for your cluster. To run the
simulation on our measured formula without a GPU, skip step 2 and use
`results/gpu_iteration_times/iteration_time_model.json`, which is included. A quick test run:

```bash
python train_length_predictor.py
python check_simulator.py
python run_simulation_experiments.py --quick \
    --iteration_time_model results/gpu_iteration_times/iteration_time_model.json
```

## Citation

```bibtex
@misc{satter2026fastserve_length_prediction,
  title  = {Adding Output Length Prediction to FastServe's Skip-Join MLFQ Scheduler},
  author = {Satter, Faias and Farhad, Mohammad},
  year   = {2026},
  note   = {CSCE 555 course project, University of Louisiana at Lafayette},
  url    = {https://github.com/FaiasPromit/fastserve-output-length-prediction}
}
```

FastServe is by B. Wu et al., *FastServe: Iteration-Level Preemptive Scheduling for Large Language Model
Inference* (USENIX NSDI 2026).
This repository is not affiliated with the FastServe authors.

## License

MIT. See [LICENSE](LICENSE).
