"""Run the simulation study and write the raw replicate table to results/.

    python experiments/run_study.py --reps 1000 --design-reps 500 --workers 11

Main study: six simulated models, benchmark runs of 1,000 problems with 4 samples of each of the seven versions,
every estimator including the mixed model. Design study: the steady and brittle models with 200 or 1,000
problems and 2, 4 or 8 samples, without the mixed model, to show how the error bars and the power to detect
hidden sensitivity depend on the size of the run. Null check: a seventh model whose six wordings are exchangeable,
at 1,000 problems x 4 samples and at 200 x 2, for the false-alarm rate of the hidden-sensitivity test
(--add-null runs only these and adds them to an existing raw.csv.gz). Truths are computed first by Monte Carlo over 2,000,000
simulated problems per model (results/truth.json). Every replicate has its own seed, so any one can be rerun
with flipaudit.study.run_replicate. Checkpoints every 50 replicates; --resume continues from one.

Per-replicate times are CPU seconds, so a computer that sleeps during the run does not inflate them.
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from flipaudit.simulate import MODELS, PROFILES  # noqa: E402
from flipaudit.study import run_replicate, truth_for  # noqa: E402

MAIN = [(p, 1000, 4) for p in MODELS]
DESIGN = [(p, i, r) for p in ("steady", "brittle") for i in (200, 1000) for r in (2, 4, 8) if (i, r) != (1000, 4)]
# The null check: a model whose wordings are exchangeable, at the main size and the smallest design, without the
# mixed model (its sigma_u is zero, on the boundary). Every sensitivity estimand is exactly zero.
NULL = [("invariant", 1000, 4), ("invariant", 200, 2)]


def _truth(args):
    name, n = args
    return name, truth_for(name, n)


def _job(args):
    name, n_items, n_samples, rep, tr, boot, use_glmm = args
    try:
        return run_replicate(name, n_items, n_samples, rep, tr, boot=boot, use_glmm=use_glmm)
    except Exception as err:  # name the replicate, so it can be rerun on its own
        raise RuntimeError(f"replicate {(name, n_items, n_samples, rep)} failed: {err!r}") from err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--design-reps", type=int, default=500)
    ap.add_argument("--glmm-reps", type=int, default=None, help="fit the mixed model in the first N main replicates")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--truth-n", type=int, default=2_000_000)
    ap.add_argument("--out", default=str(ROOT / "results"))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--add-null", action="store_true",
                    help="run only the null-check replicates and add them to an existing results/raw.csv.gz")
    args = ap.parse_args()
    glmm_reps = args.reps if args.glmm_reps is None else args.glmm_reps
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    t0 = time.perf_counter()
    truth_path = out / "truth.json"
    keep = (args.resume or args.add_null) and truth_path.exists()
    truths = json.loads(truth_path.read_text())["truth"] if keep else {}
    todo = [p for p in PROFILES if p not in truths]
    if todo:
        with ProcessPoolExecutor(min(args.workers, len(todo))) as ex:
            for p, t in ex.map(_truth, [(p, args.truth_n) for p in todo]):
                truths[p] = t
        truth_path.write_text(json.dumps({"n": args.truth_n, "truth": truths}, indent=2))
    print(f"truth: {time.perf_counter() - t0:.0f} s", flush=True)

    jobs = [(p, i, r, k, k < glmm_reps) for k in range(args.reps) for p, i, r in MAIN]
    jobs += [(p, i, r, k, False) for k in range(args.design_reps) for p, i, r in DESIGN]
    null_jobs = [(p, i, r, k, False) for k in range(args.reps) for p, i, r in NULL]
    jobs = null_jobs if args.add_null else jobs + null_jobs
    rows = []
    partial = out / "raw.partial.csv.gz"
    if args.resume and partial.exists():
        rows = pd.read_csv(partial).to_dict("records")
        done = {(r["profile"], int(r["n_items"]), int(r["n_samples"]), int(r["rep"])) for r in rows
                if r["quantity"] == "_seconds"}
        jobs = [j for j in jobs if j[:4] not in done]
        print(f"resuming: {len(done)} replicates kept, {len(jobs)} to run", flush=True)
    t1 = time.perf_counter()
    with ProcessPoolExecutor(args.workers) as ex:
        tasks = [(p, i, r, k, truths[p], args.boot, g) for p, i, r, k, g in jobs]
        for n, res in enumerate(ex.map(_job, tasks, chunksize=1), 1):
            rows += res
            if n % 50 == 0 or n == len(jobs):
                print(f"{n}/{len(jobs)} replicates, {time.perf_counter() - t1:.0f} s wall", flush=True)
                if n < len(jobs):
                    pd.DataFrame(rows).to_csv(partial, index=False)
    df = pd.DataFrame(rows)
    wall = time.perf_counter() - t1
    prev = {}
    if args.add_null:   # the null replicates join the earlier ones; their seeds do not depend on what else ran
        old = pd.read_csv(out / "raw.csv.gz")
        df = pd.concat([old[old.profile != "invariant"], df], ignore_index=True)
        prev = json.loads((out / "run_meta.json").read_text())
        wall += prev.get("wall_seconds", 0.0)
    df.to_csv(out / "raw.csv.gz", index=False)
    partial.unlink(missing_ok=True)
    cpu = df[df.quantity == "_seconds"]
    meta = dict(reps=args.reps, design_reps=prev.get("design_reps", args.design_reps),
                glmm_reps=prev.get("glmm_reps", glmm_reps), main=MAIN, design=DESIGN, null=NULL,
                boot=args.boot, truth_n=args.truth_n, workers=args.workers,
                cpu_seconds=round(float(cpu.estimate.sum()), 1), wall_seconds=round(wall, 1),
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, pandas=pd.__version__)
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2))
    print("done", meta)


if __name__ == "__main__":
    main()
