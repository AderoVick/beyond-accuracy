"""Summarise results/raw.csv.gz into the tables the paper and the site read.

    python experiments/summarize.py

summary.csv: for every model, run size, quantity and estimator: replicates, truth, mean estimate, bias and its
Monte Carlo standard error, empirical and mean model standard errors and their ratio, root mean squared error,
coverage of the 95% interval and its Monte Carlo error, mean interval width, and the share of replicates in which
the test rejects at 5% (the hidden-sensitivity test, Spiegelhalter's test) or the interval excludes zero. For the
mixed model's standard deviations the standard errors are on the log scale, where their intervals are built, so
their ratio to the empirical standard error uses the spread of the log estimates.
key_numbers.json: run sizes and compute time.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
KEYS = ["profile", "n_items", "n_samples", "quantity", "estimator"]


LOG_SCALE = ("sigma_u", "sigma_b")   # standard deviations: standard errors and intervals are on the log scale


def summarise(raw: pd.DataFrame) -> pd.DataFrame:
    d = raw[raw.quantity != "_seconds"].copy()
    d["err"] = d.estimate - d.truth
    d["cover"] = np.where(d.lo.notna() & d.hi.notna(), (d.lo <= d.truth) & (d.truth <= d.hi), np.nan)
    d["width"] = d.hi - d.lo
    d["reject"] = np.where(d.p.notna() & ~d.quantity.isin(LOG_SCALE), d.p < 0.05, np.nan)
    d["excl0"] = np.where(d.lo.notna() & d.hi.notna(), (d.lo > 1e-9) | (d.hi < -1e-9), np.nan)
    # the scale on which each standard error is stated, so that the ratio of model to empirical SE compares like
    # with like: log(sigma) for the mixed model's standard deviations, the estimate itself otherwise
    logs = d.quantity.isin(LOG_SCALE)
    d["se_scale"] = np.where(logs, np.log(d.estimate.where(d.estimate > 0)), d.estimate)
    g = d.groupby(KEYS, sort=False)
    s = g.agg(reps=("estimate", "size"), truth=("truth", "first"), mean_estimate=("estimate", "mean"),
              emp_se=("estimate", "std"), emp_se_scale=("se_scale", "std"), model_se=("se", "mean"),
              model_se_median=("se", "median"), bias=("err", "mean"),
              mse=("err", lambda x: float(np.mean(x ** 2))), coverage=("cover", "mean"), width=("width", "mean"),
              reject=("reject", "mean"), excl0=("excl0", "mean")).reset_index()
    s["bias_se"] = s.emp_se / np.sqrt(s.reps)
    s["rmse"] = np.sqrt(s.mse)
    s["se_scale"] = np.where(s.quantity.isin(LOG_SCALE), "log", "")
    s["se_ratio"] = s.model_se / s.emp_se_scale
    s["coverage"] = 100 * s.coverage
    s["coverage_se"] = np.sqrt(s.coverage * (100 - s.coverage) / s.reps)
    s["reject"] = 100 * s.reject
    s["excl0"] = 100 * s.excl0
    conv = d[d.quantity == "sigma_u"].groupby(KEYS, sort=False).p.mean().rename("converged") * 100
    s = s.merge(conv.reset_index(), on=KEYS, how="left")
    return s.drop(columns="mse")


def main() -> None:
    global RESULTS
    if len(sys.argv) > 1:
        RESULTS = Path(sys.argv[1])
    raw = pd.read_csv(RESULTS / "raw.csv.gz")
    meta = json.loads((RESULTS / "run_meta.json").read_text())
    s = summarise(raw)
    s.to_csv(RESULTS / "summary.csv", index=False, float_format="%.6g")
    secs = raw[raw.quantity == "_seconds"]
    main_secs = secs[(secs.n_items == 1000) & (secs.n_samples == 4) & (secs.profile != "invariant")]
    key = {"reps": meta["reps"], "design_reps": meta["design_reps"], "glmm_reps": meta["glmm_reps"],
           "replicates": int(len(secs)), "boot": meta["boot"], "truth_n": meta["truth_n"], "workers": meta["workers"],
           "cpu_hours": round(meta["cpu_seconds"] / 3600, 2),
           "seconds_moment": round(float(main_secs["_moment"].mean()), 3),
           "seconds_calibration": round(float(main_secs["_calibration"].mean()), 2),
           "seconds_glmm": round(float(main_secs["_glmm"].dropna().mean()), 1),
           "glmm_iterations": round(float(main_secs["_glmm_iterations"].dropna().mean()), 0)}
    (RESULTS / "key_numbers.json").write_text(json.dumps(key, indent=2))
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 400)
    show = s[(s.n_items == 1000) & (s.n_samples == 4)]
    cols = ["profile", "quantity", "estimator", "reps", "truth", "mean_estimate", "bias", "bias_se", "se_ratio",
            "coverage", "reject", "excl0"]
    print(show[cols].round(4).to_string(index=False))
    print(json.dumps(key, indent=2))


if __name__ == "__main__":
    sys.exit(main())
