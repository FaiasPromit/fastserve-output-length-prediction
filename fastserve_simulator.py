"""Iteration-level simulator of LLM request scheduling.

The simulator moves forward one iteration at a time. Before every iteration the scheduler
picks up to B requests. A request's first iteration is its prefill (it reads the prompt and
makes the first output token); every later iteration makes one more token. KV cache swapping
is modeled as free, since FastServe reports it adds under 5% latency.

Iteration time (ms) for a batch of b requests:
    D0 + D1*(b-1) + D2*sum(context of decoding requests)
       + sum over prefilling requests of (A + Bp*L + Cp*L^2)
The constants are fitted to GPU measurements (iteration_time_model.json). Without that file the
simulator uses parametric defaults: D0=25, D1=0.4, A=4, Bp=0.09 and D2=Cp=0.

Each request uses up its queue's quantum at its standalone iteration time (the time the
iteration would take with that request alone), so demotion does not depend on who else is
in the batch.

Schedulers
  FCFS              vLLM-style continuous batching: requests run to completion in arrival order
  FastServe         skip-join MLFQ: a new request joins the highest queue whose quantum is at least
                    its first-iteration time t1; demoted when its quantum runs out; promoted to the
                    top queue after waiting longer than the starvation limit alpha
  FastServe-LP      FastServe, but the starting queue uses the predicted total time t1 + (n_hat-1)*td
  FastServe-LP-Cap  FastServe-LP, but at most c queues below FastServe's choice
  FastServe-SPF     shortest predicted first: every request starts in FastServe's queue, and inside
                    each queue the request with the shortest predicted remaining time runs first
  SRPT              ideal reference: runs the requests with the least true remaining processing time
"""

import heapq
import json
from dataclasses import dataclass

import numpy as np

DEFAULT_ITERATION_TIMES = {"D0": 25.0, "D1": 0.4, "D2": 0.0, "A": 4.0, "Bp": 0.09, "Cp": 0.0}


class IterationTimeModel:
    def __init__(self, coefficients=None):
        c = dict(DEFAULT_ITERATION_TIMES)
        if coefficients:
            c.update({k: float(coefficients[k]) for k in DEFAULT_ITERATION_TIMES if k in coefficients})
        self.D0, self.D1, self.D2 = c["D0"], c["D1"], c["D2"]
        self.A, self.Bp, self.Cp = c["A"], c["Bp"], c["Cp"]

    @classmethod
    def from_json(cls, path):
        if path is None:
            return cls()
        with open(path) as f:
            return cls(json.load(f)["coefficients"])

    def as_dict(self):
        return {k: getattr(self, k) for k in DEFAULT_ITERATION_TIMES}

    def prefill_extra_ms(self, prompt_len):
        return self.A + self.Bp * prompt_len + self.Cp * prompt_len * prompt_len

    def first_iteration_ms(self, prompt_len):
        """t1: standalone prefill iteration (makes the first token)."""
        return self.D0 + self.prefill_extra_ms(prompt_len)

    def decode_iteration_ms(self, context_len):
        """td: standalone decode iteration at this context length."""
        return self.D0 + self.D2 * context_len

    def standalone_ms(self, job):
        if job.generated == 0:
            return self.first_iteration_ms(job.prompt_len)
        return self.decode_iteration_ms(job.prompt_len + job.generated)

    def iteration_ms(self, batch):
        t = self.D0 + self.D1 * (len(batch) - 1)
        for j in batch:
            if j.generated == 0:
                t += self.prefill_extra_ms(j.prompt_len)
            else:
                t += self.D2 * (j.prompt_len + j.generated)
        return t

    def job_total_ms(self, prompt_len, output_len):
        """Standalone processing time of a whole request."""
        ctx_sum = output_len * prompt_len + output_len * (output_len - 1) / 2.0
        return self.first_iteration_ms(prompt_len) + (output_len - 1) * self.D0 + self.D2 * (
            ctx_sum - prompt_len)


@dataclass
class Job:
    seq: int
    arrival: float
    prompt_len: int
    output_len: int
    predicted_len: int
    generated: int = 0
    queue: int = 0
    queue_enter: float = 0.0
    queue_used_ms: float = 0.0
    last_run_end: float = 0.0
    first_token: float = -1.0
    finish: float = -1.0


SCHEDULERS = {
    # name: (kind, placement, capped, order inside a queue)
    "FCFS": ("fcfs", None, False, None),
    "FastServe": ("mlfq", "prompt", False, "fcfs"),
    "FastServe-LP": ("mlfq", "predicted", False, "fcfs"),
    "FastServe-LP-Cap": ("mlfq", "predicted", True, "fcfs"),
    "FastServe-SPF": ("mlfq", "prompt", False, "predicted_remaining"),
    "SRPT": ("srpt", None, False, None),
}


@dataclass
class SimConfig:
    scheduler: str = "FastServe"
    max_batch_size: int = 8
    num_queues: int = 12
    starve_limit_ms: float = float("inf")
    cap: int = 2
    quantum_ratio: float = 2.0


class Simulator:
    def __init__(self, cfg: SimConfig, times: IterationTimeModel):
        if cfg.scheduler not in SCHEDULERS:
            raise ValueError(f"unknown scheduler {cfg.scheduler}")
        self.cfg, self.times = cfg, times
        self.kind, self.placement, capped, self.order = SCHEDULERS[cfg.scheduler]
        self.cap = cfg.cap if capped else None
        q1 = times.decode_iteration_ms(0)  # the shortest iteration
        self.quanta = [q1 * cfg.quantum_ratio ** i for i in range(cfg.num_queues)]

    def level_for(self, t_ms):
        for i, q in enumerate(self.quanta):
            if q >= t_ms:
                return i
        return len(self.quanta) - 1

    def initial_queue(self, job):
        t1 = self.times.first_iteration_ms(job.prompt_len)
        level_fs = self.level_for(t1)
        if self.placement == "prompt":
            return level_fs
        td = self.times.decode_iteration_ms(job.prompt_len)
        level_lp = self.level_for(t1 + (job.predicted_len - 1) * td)
        if self.cap is not None:
            level_lp = min(level_lp, level_fs + self.cap)
        return level_lp

    def remaining_ms(self, job, n_tokens):
        """Standalone time to finish if the request makes n_tokens tokens in total."""
        left = max(n_tokens - job.generated, 1)
        td = self.times.decode_iteration_ms(job.prompt_len + job.generated)
        if job.generated == 0:
            return self.times.first_iteration_ms(job.prompt_len) + (left - 1) * td
        return left * td

    def priority(self, job):
        if self.kind == "fcfs":
            return (0 if job.generated > 0 else 1, job.arrival, job.seq)
        if self.kind == "srpt":
            return (self.remaining_ms(job, job.output_len), job.arrival, job.seq)
        if self.order == "predicted_remaining":
            return (job.queue, self.remaining_ms(job, job.predicted_len), job.queue_enter, job.seq)
        return (job.queue, job.queue_enter, job.seq)

    def run(self, jobs):
        """Simulate until every request finishes; fills in first_token and finish of each job.

        Only the requests that ran (and any promoted ones) change priority in an iteration, so
        waiting requests sit in a heap and are not re-sorted every iteration. A second heap,
        ordered by when each request last ran, finds the requests that waited past the
        starvation limit. Old heap entries are skipped by a per-request version number.
        """
        jobs = sorted(jobs, key=lambda j: j.arrival)
        for i, j in enumerate(jobs):
            j.seq = i
        n, pending, done, now = len(jobs), 0, 0, 0.0
        version = [0] * n
        ready, waiting_since = [], []
        bottom = len(self.quanta) - 1
        limit = self.cfg.starve_limit_ms
        use_starvation = self.kind == "mlfq" and limit != float("inf")
        batch_size = self.cfg.max_batch_size

        def push(j):
            version[j.seq] += 1
            heapq.heappush(ready, (self.priority(j), version[j.seq], j.seq))
            if use_starvation and j.queue > 0:
                heapq.heappush(waiting_since, (j.last_run_end, version[j.seq], j.seq))

        while done < n:
            while pending < n and jobs[pending].arrival <= now:
                j = jobs[pending]
                j.queue = self.initial_queue(j) if self.kind == "mlfq" else 0
                j.queue_enter = j.last_run_end = j.arrival
                push(j)
                pending += 1
            if pending == done:            # nothing waiting: jump to the next arrival
                now = jobs[pending].arrival
                continue

            batch = []
            while ready and len(batch) < batch_size:
                _, v, s = heapq.heappop(ready)
                if v == version[s]:
                    batch.append(jobs[s])
            cost = [self.times.standalone_ms(j) for j in batch]
            now += self.times.iteration_ms(batch)

            for j, c in zip(batch, cost):
                j.generated += 1
                j.queue_used_ms += c
                j.last_run_end = now
                if j.generated == 1:
                    j.first_token = now
                if j.generated >= j.output_len:
                    j.finish = now
                    version[j.seq] += 1    # drop its starvation entry
                    done += 1
                    continue
                if self.kind == "mlfq" and j.queue < bottom and j.queue_used_ms >= self.quanta[j.queue]:
                    j.queue += 1           # demotion
                    j.queue_used_ms = 0.0
                    j.queue_enter = now
                push(j)

            if use_starvation:
                while waiting_since and now - waiting_since[0][0] >= limit:
                    _, v, s = heapq.heappop(waiting_since)
                    j = jobs[s]
                    if v != version[s] or j.queue == 0:
                        continue
                    j.queue, j.queue_used_ms = 0, 0.0   # starvation guard: promote to the top queue
                    j.queue_enter = j.last_run_end = now
                    push(j)
        return jobs


# ---------- number of queues, starvation limit and load ----------

def queues_to_cover(lengths, times, quantum_ratio=2.0):
    """K = fewest queues whose quanta add up to at least the longest request's standalone time."""
    longest = max(times.job_total_ms(p, o) for p, o in zip(lengths["prompt_len"], lengths["output_len"]))
    q1, total, k = times.decode_iteration_ms(0), 0.0, 0
    while total < longest:
        total += q1 * quantum_ratio ** k
        k += 1
    return k


def mean_standalone_ms(lengths, times):
    """S_bar: mean standalone processing time; the starvation limit is alpha = kappa * S_bar."""
    pairs = zip(lengths["prompt_len"], lengths["output_len"])
    return float(np.mean([times.job_total_ms(p, o) for p, o in pairs]))


def capacity_req_per_s(lengths, times, max_batch_size):
    """Request rate that keeps a full batch busy; load levels are fractions of this rate."""
    b = max_batch_size
    mean_p, mean_o = lengths["prompt_len"].mean(), lengths["output_len"].mean()
    full_iter = times.D0 + times.D1 * (b - 1) + times.D2 * b * (mean_p + mean_o / 2.0)
    mean_p2 = float((lengths["prompt_len"].astype(float) ** 2).mean())
    prefill = times.A + times.Bp * mean_p + times.Cp * mean_p2
    return 1000.0 / (mean_o * full_iter / b + prefill)


# ---------- workload and metrics ----------

def make_jobs(lengths, n_requests, rate_per_s, seed, prediction="true", sigma=0.0, mu=0.0,
              max_total_len=2048):
    """Sample requests with Poisson arrivals and attach a predicted output length.

    prediction = "true":      n_hat = n, the true output length
                 "noise":     n_hat = n * exp(mu + sigma * Z), Z ~ N(0, 1)
                 "predictor": n_hat from the trained predictor (column predicted_output_len)
    The same seed gives the same requests, arrivals and noise for every scheduler (paired runs).
    """
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(lengths), size=n_requests, replace=n_requests > len(lengths))
    prompts = lengths["prompt_len"].values[idx].astype(int)
    outputs = lengths["output_len"].values[idx].astype(int)
    arrivals = np.cumsum(rng.exponential(1000.0 / rate_per_s, size=n_requests))
    z = rng.standard_normal(n_requests)
    if prediction == "true":
        pred = outputs.astype(float)
    elif prediction == "noise":
        pred = outputs * np.exp(mu + sigma * z)
    elif prediction == "predictor":
        pred = lengths["predicted_output_len"].values[idx].astype(float)
    else:
        raise ValueError(prediction)
    pred = np.clip(np.rint(pred), 1, max_total_len - prompts).astype(int)
    return [Job(seq=i, arrival=float(arrivals[i]), prompt_len=int(prompts[i]), output_len=int(outputs[i]),
                predicted_len=int(pred[i])) for i in range(n_requests)]


def summarize(jobs):
    out = np.array([j.output_len for j in jobs])
    lat = np.array([j.finish - j.arrival for j in jobs])
    ptl = lat / out
    short, long_ = out <= np.median(out), out >= np.percentile(out, 90)
    span = max(j.finish for j in jobs) - min(j.arrival for j in jobs)
    return {
        "mean_per_token_latency_ms": float(ptl.mean()),
        "p95_per_token_latency_ms": float(np.percentile(ptl, 95)),
        "p99_per_token_latency_ms": float(np.percentile(ptl, 99)),
        "short_mean_per_token_latency_ms": float(ptl[short].mean()),
        "long_mean_per_token_latency_ms": float(ptl[long_].mean()),
        "mean_ttft_ms": float(np.mean([j.first_token - j.arrival for j in jobs])),
        "throughput_req_per_s": float(len(jobs) / span * 1000.0),
    }


def simulate(lengths, times, cfg, n_requests, rate_per_s, seed, prediction="true", sigma=0.0, mu=0.0):
    jobs = make_jobs(lengths, n_requests, rate_per_s, seed, prediction, sigma, mu)
    Simulator(cfg, times).run(jobs)
    return summarize(jobs)
