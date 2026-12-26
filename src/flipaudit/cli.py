"""Command line: make or check a benchmark, and score a model's responses.

    python -m flipaudit benchmark --out benchmark/ [--seed N] [--per-cell 50]
    python -m flipaudit validate benchmark/flipaudit-v1.jsonl
    python -m flipaudit score --benchmark benchmark/flipaudit-v1.jsonl --responses my_model.jsonl [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .bench import REWORDINGS, make_benchmark, read_jsonl, write_jsonl
from .metrics import from_scored, report
from .scoring import score
from .solvers import validate


def _ci(e: dict, scale: float = 100, digits: int = 1) -> str:
    return f"{scale * e['est']:.{digits}f} ({scale * e['lo']:.{digits}f} to {scale * e['hi']:.{digits}f})"


def format_report(rep: dict) -> str:
    a, ins, s, ed, cal = (rep[k] for k in ("accuracy", "instability", "sensitivity", "edited", "calibration"))
    av = s["average"]
    lines = [f"Problems: {rep['items']}   responses: {rep['responses']}"]
    if "format" in rep:
        f = rep["format"]
        lines.append(f"Responses without an 'Answer:' line: {f['no_answer_line']}   "
                     f"with no answer found (scored wrong): {f['unparsed']}   without a confidence: {f['no_confidence']}")
    lines += ["",
             "Estimates with 95% intervals; problems are the sampling unit.", "",
             f"Accuracy, original wording        {_ci(a['acc'])}%   (treating responses as independent "
             f"would give +/-{100 * 1.96 * a['acc']['se_naive']:.1f} instead of +/-{100 * 1.96 * a['acc']['se']:.1f})",
             f"Accuracy, all six wordings        {_ci(a['acc_all'])}%"]
    for lv in range(1, 6):
        if f"acc_level{lv}" in a:
            lines.append(f"  level {lv}                         {_ci(a[f'acc_level{lv}'])}%")
    lines += ["", f"Two samples of one prompt disagree {_ci(ins['kappa'])}% of the time"]
    if "pass_k" in ins:
        k = ins["pass_k"]["k"]
        lines.append(f"All {k} samples correct (pass^{k})   {_ci(ins['pass_k'])}%   "
                     f"(accuracy^{k} would suggest {100 * ins['acc_pow_k']['est']:.1f}%)")
    lines += ["", "Rewording            accuracy change (pts)      excess flip rate (%)"]
    for v in REWORDINGS:
        e = s[v]
        lines.append(f"  {v:<18} {_ci(e['delta']):<26} {_ci(e['phi'], scale=100, digits=2)}")
    lines += [f"  average            {_ci(av['delta']):<26} {_ci(av['phi'], digits=2)}",
              f"Hidden sensitivity (flips that accuracy cannot show): {_ci(av['h'], digits=2)}, "
              f"one-sided p = {av['h']['p']:.3g}",
              f"One sample of each version would have suggested a flip rate of {100 * av['naive_flip']['est']:.1f}%, "
              "mostly sampling noise.", "",
              f"Edited control: accuracy {_ci(ed['acc_changed'])}%, answered with the unedited problem's answer "
              f"{_ci(ed['stale'])}%"]
    if "ce2" in cal:
        lines += ["", f"Stated confidence: mean {100 * cal['mean_conf']:.1f}% over {cal['n']} responses",
                  f"  calibration error (L2, debiased for problems)  {100 * cal['ce2']:.1f} pts"
                  + (f" ({100 * cal['ce2_cl_lo']:.1f} to {100 * cal['ce2_cl_hi']:.1f})" if "ce2_cl_lo" in cal else ""),
                  f"  usual ECE (15 bins, plug-in)                  {100 * cal['ece']:.1f} pts",
                  f"  Spiegelhalter test, problem-clustered: p = {cal['spiegelhalter_cluster_p']:.3g}"]
    if "glmm" in rep:
        su = rep["glmm"]["sigma_u"]
        lines += ["", f"Wording sensitivity on the log-odds scale (mixed model): sigma_u = {su['est']:.2f} "
                      f"({su['lo_robust']:.2f} to {su['hi_robust']:.2f})"]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="flipaudit")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("benchmark", help="generate a benchmark")
    b.add_argument("--out", default="benchmark")
    b.add_argument("--seed", type=int, default=20261226)
    b.add_argument("--per-cell", type=int, default=50)
    v = sub.add_parser("validate", help="re-solve every problem from its text")
    v.add_argument("path")
    s = sub.add_parser("score", help="score responses and report")
    s.add_argument("--benchmark", required=True)
    s.add_argument("--responses", required=True)
    s.add_argument("--json")
    s.add_argument("--no-glmm", action="store_true")
    s.add_argument("--boot", type=int, default=200)
    a = ap.parse_args(argv)
    if a.cmd == "benchmark":
        rows = make_benchmark(a.seed, a.per_cell)
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"flipaudit-seed{a.seed}.jsonl"
        write_jsonl(rows, path)
        print(f"{len(rows)} prompts written to {path}")
        return 0
    if a.cmd == "validate":
        res = validate(read_jsonl(a.path))
        print(f"{res['problems']} problems in {res['items']} items, {len(res['failures'])} failures")
        for f in res["failures"][:20]:
            print("  ", f)
        return 1 if res["failures"] else 0
    scored = score(read_jsonl(a.responses), read_jsonl(a.benchmark))
    rep = report(from_scored(scored), boot=a.boot, glmm=not a.no_glmm)
    rep["format"] = {"no_answer_line": int((~scored["answer_line"]).sum()),
                     "unparsed": int(scored["answer"].isna().sum()),
                     "no_confidence": int(scored["confidence"].isna().sum())}
    print(format_report(rep))
    if a.json:
        Path(a.json).write_text(json.dumps(rep, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
