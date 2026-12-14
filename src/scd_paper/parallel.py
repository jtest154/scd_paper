"""Run independent jobs at the same time, each in its own process on its own GPUs.

The OOD benchmark trains two unrelated models per method (all points, and the
split's training points). ``run_concurrent`` runs such jobs in separate worker
processes, each seeing only its own GPUs. The models and their settings are
the same as when the jobs run one after the other.

The parent process must not have initialised JAX on the GPUs (JAX reserves
most of each visible GPU's memory on first use).

A job is a picklable dict ``{"function": "module:name", "kwargs": {...}}``. The
worker imports the function, calls it with the kwargs, and returns its
(picklable) result.
"""
from __future__ import annotations

import os
import pickle
import subprocess
import sys
import tempfile


def visible_gpus() -> list[str]:
    """GPU ids visible to this process, without initialising JAX."""
    env = os.environ.get("CUDA_VISIBLE_DEVICES")
    if env is not None:
        return [g for g in env.split(",") if g.strip() != ""]
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
                             capture_output=True, text=True, check=True).stdout
        return [l.strip() for l in out.splitlines() if l.strip()]
    except Exception:
        return []


def split_gpus(gpus, n_jobs):
    """Split GPUs into n_jobs contiguous groups (sizes differ by at most one)."""
    n = len(gpus)
    if n < n_jobs:
        return None
    sizes = [n // n_jobs + (i < n % n_jobs) for i in range(n_jobs)]
    out, i = [], 0
    for s in sizes:
        out.append(gpus[i:i + s]); i += s
    return out


def run_concurrent(jobs, gpu_groups, workdir=None, log_prefix=None):
    """Run each job in a subprocess restricted to its GPU group; return results in order."""
    tmp = tempfile.mkdtemp(prefix="scd_jobs_", dir=workdir)
    procs = []
    for i, (job, gpus) in enumerate(zip(jobs, gpu_groups)):
        inp, out = os.path.join(tmp, f"job{i}.pkl"), os.path.join(tmp, f"res{i}.pkl")
        with open(inp, "wb") as f:
            pickle.dump(job, f)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(gpus))
        log = open(f"{log_prefix}_job{i}.log" if log_prefix else os.devnull, "w")
        procs.append((subprocess.Popen([sys.executable, "-u", "-m", "scd_paper.parallel", inp, out],
                                       env=env, stdout=log, stderr=subprocess.STDOUT), out, log))
    results = []
    for p, out, log in procs:
        rc = p.wait(); log.close()
        if rc != 0:
            raise RuntimeError(f"worker failed (exit {rc}); see {log.name}")
        with open(out, "rb") as f:
            results.append(pickle.load(f))
        os.remove(out)
    for f in os.listdir(tmp):
        os.remove(os.path.join(tmp, f))
    os.rmdir(tmp)
    return results


def _worker(inp, out):
    import importlib

    with open(inp, "rb") as f:
        job = pickle.load(f)
    module, name = job["function"].split(":")
    result = getattr(importlib.import_module(module), name)(**job["kwargs"])
    with open(out, "wb") as f:
        pickle.dump(result, f)


if __name__ == "__main__":
    _worker(sys.argv[1], sys.argv[2])
