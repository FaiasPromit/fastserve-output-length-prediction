"""Small correctness checks for fastserve_simulator.py. Run: python check_simulator.py"""

import numpy as np
import pandas as pd

from fastserve_simulator import (Job, SimConfig, Simulator, IterationTimeModel, make_jobs, mean_standalone_ms,
                                 queues_to_cover, summarize)

TIMES = IterationTimeModel()  # parametric defaults


def job(i, arrival, prompt, out, pred=None):
    return Job(seq=i, arrival=arrival, prompt_len=prompt, output_len=out, predicted_len=pred or out)


def random_lengths(n=300, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"prompt_len": rng.integers(4, 500, n), "output_len": rng.integers(4, 800, n),
                         "predicted_output_len": rng.integers(4, 800, n)})


def check_lone_request_matches_standalone_time():
    j = job(0, 0.0, 100, 50)
    Simulator(SimConfig(scheduler="FastServe"), TIMES).run([j])
    assert abs(j.finish - TIMES.job_total_ms(100, 50)) < 1e-6, (j.finish, TIMES.job_total_ms(100, 50))


def check_iteration_time_formula():
    batch = [job(0, 0, 1024, 5), job(1, 0, 10, 5), job(2, 0, 10, 5)]
    batch[1].generated = batch[2].generated = 3
    # D0 + D1*(b-1) + one prefill of A + Bp*L, with the default constants
    assert abs(TIMES.iteration_ms(batch) - (25 + 0.4 * 2 + 4 + 0.09 * 1024)) < 1e-9


def check_all_tokens_generated():
    for s in ["FCFS", "FastServe", "FastServe-LP", "FastServe-LP-Cap", "FastServe-SPF", "SRPT"]:
        for pred in ["true", "noise", "predictor"]:
            jobs = make_jobs(random_lengths(), 300, rate_per_s=2.0, seed=0, prediction=pred, sigma=1.0)
            Simulator(SimConfig(scheduler=s, starve_limit_ms=5000), TIMES).run(jobs)
            assert all(j.generated == j.output_len and j.first_token <= j.finish for j in jobs), (s, pred)


def check_fcfs_order_with_batch_one():
    jobs = [job(i, float(i), 10, 20 + (7 * i) % 30) for i in range(20)]
    Simulator(SimConfig(scheduler="FCFS", max_batch_size=1), TIMES).run(jobs)
    finishes = [j.finish for j in sorted(jobs, key=lambda j: j.arrival)]
    assert finishes == sorted(finishes)


def check_srpt_best_mean_with_batch_one():
    lengths = pd.DataFrame({"prompt_len": np.full(200, 20),
                            "output_len": np.random.default_rng(2).integers(5, 300, 200)})
    means = {}
    for s in ["FCFS", "FastServe", "FastServe-LP", "FastServe-SPF", "SRPT"]:
        jobs = make_jobs(lengths, 200, rate_per_s=4.0, seed=3)
        Simulator(SimConfig(scheduler=s, max_batch_size=1), TIMES).run(jobs)
        means[s] = summarize(jobs)["mean_per_token_latency_ms"]
    assert means["SRPT"] <= min(means.values()) + 1e-9, means


def check_placement_rules():
    fs = Simulator(SimConfig(scheduler="FastServe"), TIMES)
    lp = Simulator(SimConfig(scheduler="FastServe-LP"), TIMES)
    cap = Simulator(SimConfig(scheduler="FastServe-LP-Cap", cap=2), TIMES)
    spf = Simulator(SimConfig(scheduler="FastServe-SPF"), TIMES)
    long_answer = job(0, 0, 10, 1500)
    assert fs.initial_queue(job(1, 0, 1000, 10)) > fs.initial_queue(job(2, 0, 10, 10))  # skip-join
    assert lp.initial_queue(long_answer) > fs.initial_queue(long_answer)
    assert cap.initial_queue(long_answer) == fs.initial_queue(long_answer) + 2
    assert spf.initial_queue(long_answer) == fs.initial_queue(long_answer)  # SPF keeps FastServe's queue
    # a request whose predicted total time fits the starting quantum is never demoted
    j = job(3, 0, 10, 30)
    q = lp.initial_queue(j)
    assert lp.quanta[q] >= TIMES.job_total_ms(10, 30)


def check_demotion_and_quantum_doubling():
    sim = Simulator(SimConfig(scheduler="FastServe"), TIMES)
    assert all(abs(sim.quanta[i + 1] / sim.quanta[i] - 2.0) < 1e-12 for i in range(len(sim.quanta) - 1))
    j = job(0, 0.0, 10, 1500)
    start = sim.initial_queue(j)
    sim.run([j])
    assert j.queue > start


def check_spf_orders_inside_queue():
    sim = Simulator(SimConfig(scheduler="FastServe-SPF"), TIMES)
    a, b = job(0, 0.0, 10, 100, pred=300), job(1, 1.0, 10, 100, pred=20)
    a.queue = b.queue = 1
    assert sim.priority(b) < sim.priority(a)   # later arrival, shorter prediction, runs first


def check_starvation_guard_finishes_long_job():
    jobs = [job(0, 0.0, 10, 400)] + [job(i, 30.0 * i, 10, 5) for i in range(1, 3000)]
    Simulator(SimConfig(scheduler="FastServe", max_batch_size=1, starve_limit_ms=2000), TIMES).run(jobs)
    assert jobs[0].finish > 0


def check_queue_count_and_mean_standalone_time():
    lengths = pd.DataFrame({"prompt_len": [10, 20], "output_len": [100, 2000]})
    k = queues_to_cover(lengths, TIMES)
    q1 = TIMES.decode_iteration_ms(0)
    longest = TIMES.job_total_ms(20, 2000)
    assert q1 * (2 ** k - 1) >= longest > q1 * (2 ** (k - 1) - 1)
    assert abs(mean_standalone_ms(lengths, TIMES) - (TIMES.job_total_ms(10, 100) + longest) / 2) < 1e-6


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("check_") and callable(fn):
            fn()
            print(f"PASS {name}")
