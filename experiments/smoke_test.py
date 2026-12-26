"""An end-to-end check in about a minute, run in continuous integration.

    python experiments/smoke_test.py

Scores the example responses against the lite benchmark through the command line, runs one replicate of the
simulation study for the brittle model (with the mixed model) and one for the steady model at the smallest
design, and checks that every estimate is finite, every interval contains its estimate, the truths are
probabilities, and the summary table can be built from the output.
"""
from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import io  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from contextlib import redirect_stdout  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from flipaudit.cli import main as cli  # noqa: E402
from flipaudit.study import run_replicate, truth_for  # noqa: E402
from summarize import summarise  # noqa: E402


def main() -> None:
    t0 = time.perf_counter()
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = cli(["score", "--benchmark", str(ROOT / "benchmark" / "flipaudit-v1-lite.jsonl"),
                  "--responses", str(ROOT / "benchmark" / "example-responses-lite.jsonl"), "--boot", "50"])
    text = buf.getvalue()
    assert rc == 0 and "Hidden sensitivity" in text and "sigma_u" in text, text
    rows = []
    for name, n_items, n_samples, glmm in (("brittle", 1000, 4, True), ("steady", 200, 2, False)):
        tr = truth_for(name, n_items=100_000)
        assert 0 < tr["acc"] < 1 and 0 <= tr["phi_avg"] < 1
        rows += run_replicate(name, n_items, n_samples, 0, tr, boot=50, use_glmm=glmm)
    df = pd.DataFrame(rows)
    est = df[df.quantity != "_seconds"]
    assert np.isfinite(est.estimate).all(), est[~np.isfinite(est.estimate)]
    iv = est.dropna(subset=["lo", "hi"])
    assert ((iv.lo <= iv.estimate + 1e-12) & (iv.estimate <= iv.hi + 1e-12)).all()
    s = summarise(df)
    assert {"phi", "h", "kappa", "pass_k", "ce2", "sigma_u"} <= set(s.quantity)
    print(text.splitlines()[0])
    print(s[s.quantity.isin(["phi", "sigma_u", "ce2"])][["profile", "n_items", "n_samples", "quantity", "estimator",
                                                            "truth", "mean_estimate"]].round(4).to_string(index=False))
    print(f"smoke test passed in {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
