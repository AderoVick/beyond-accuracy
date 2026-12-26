"""Data for the website's demo.

    python experiments/export_demo.py

Writes results/demo.json:
  check     the package's report on benchmark/example-responses-lite.jsonl, without the bootstrap and the mixed
            model: the numbers the browser's own scorer must reproduce (the page prints the largest difference);
  glmm      the mixed model's fit to the same file, which the browser shows but does not recompute;
  format    how many example responses lack an 'Answer:' line, an answer or a confidence;
  profiles  the simulated models: parameters and true values;
  study     summary rows for the study explorer;
  gh        Gauss-Hermite nodes and weights (probabilists'), which the in-browser simulator uses for exact truths.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.polynomial.hermite_e import hermegauss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from flipaudit.bench import NAMES, REWORDINGS, read_jsonl  # noqa: E402
from flipaudit.glmm import fit  # noqa: E402
from flipaudit.metrics import from_scored, report  # noqa: E402
from flipaudit.scoring import score  # noqa: E402
from flipaudit.simulate import MODELS, PROFILES, PROFILES_RAW  # noqa: E402

QUANTITIES = ["acc", "acc_all", "kappa", "pass_k", "delta", "phi", "h", "stale", "acc_changed", "ece", "ce2",
              "sigma_u", "sigma_b"]


def clean(x):
    """JSON-safe copy: floats rounded to 12 significant digits, NaN and infinities as null."""
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        x = float(x)
        return None if not math.isfinite(x) else float(f"{x:.12g}")
    return x


def main() -> None:
    bench = read_jsonl(ROOT / "benchmark" / "flipaudit-v1-lite.jsonl")
    resp = read_jsonl(ROOT / "benchmark" / "example-responses-lite.jsonl")
    t0 = time.perf_counter()
    scored = score(resp, bench)
    R = from_scored(scored)
    rep = report(R, boot=0, glmm=False)
    t1 = time.perf_counter()
    g = fit(R.k, R.n, R.cell)
    t2 = time.perf_counter()
    fmt = {"no_answer_line": int((~scored["answer_line"]).sum()), "unparsed": int(scored["answer"].isna().sum()),
           "no_confidence": int(scored["confidence"].isna().sum())}
    gs = g.summary()

    truth = json.loads((ROOT / "results" / "truth.json").read_text(encoding="utf-8"))
    prof = {}
    for p in PROFILES_RAW:
        tp = PROFILES[p.name]
        t = truth["truth"][p.name] if "truth" in truth else truth[p.name]
        prof[p.name] = {"label": p.label, "theta": tp.theta, "sigma_b": p.sigma_b, "sigma_u": tp.u_sd,
                        "spike_p": p.spike_p, "spike_sd": p.spike_sd, "stale": p.stale, "conf_a": p.conf_a,
                        "conf_lambda": p.conf_lambda, "conf_omega": p.conf_omega, "conf_tau": p.conf_tau,
                        "conf_grid": p.conf_grid, "gamma_scale": p.gamma_scale,
                        "truth": {k: t[k] for k in ("acc", "acc_all", "kappa", "pass_4", "acc_pow_4", "phi_avg",
                                                    "h_avg", "delta_avg", "stale", "ce2", "ece15")}}

    s = pd.read_csv(ROOT / "results" / "summary.csv")
    s = s[s.quantity.isin(QUANTITIES)]
    cols = ["profile", "n_items", "n_samples", "quantity", "estimator", "reps", "truth", "mean_estimate", "bias",
            "emp_se", "se_ratio", "coverage", "reject", "excl0", "width"]
    study = [{c: (r[c] if isinstance(r[c], str) else clean(r[c])) for c in cols} for _, r in s[cols].iterrows()]

    z, w = hermegauss(40)
    out = {"check": clean(rep), "glmm": clean({"sigma_u": gs["sigma_u"], "sigma_b": gs["sigma_b"],
                                               "gamma": dict(zip(REWORDINGS, g.gamma.tolist())),
                                               "converged": bool(g.converged), "seconds": t2 - t1}),
           "seconds_report": round(t1 - t0, 3),
           "format": fmt, "names": NAMES, "rewordings": list(REWORDINGS), "models": MODELS,
           "profiles": clean(prof), "study": study,
           "gh": {"z": clean(z.tolist()), "w": clean((w / w.sum()).tolist())},
           "files": {"benchmark_lite": "flipaudit-v1-lite.jsonl", "benchmark": "flipaudit-v1.jsonl",
                     "example": "example-responses-lite.jsonl"}}
    path = ROOT / "results" / "demo.json"
    path.write_text(json.dumps(out, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    print(f"{path} written: {len(resp)} example responses, report {t1 - t0:.2f} s, mixed model {t2 - t1:.1f} s, "
          f"{len(study)} study rows")


if __name__ == "__main__":
    main()
