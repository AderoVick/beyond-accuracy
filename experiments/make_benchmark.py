"""Write the released benchmark, its lite subset, an example responses file, and their checks to benchmark/.

    python experiments/make_benchmark.py

flipaudit-v1.jsonl       1,000 problems (50 per family and level) x 7 versions = 7,000 prompts
flipaudit-v1-lite.jsonl  the first 10 problems of every family and level: 200 problems, 1,400 prompts
example-responses-lite.jsonl
                         4 responses to every lite prompt from the simulated "brittle" model (no real model),
                         for trying the scorer and the browser demo
stats.json               validation result, counts, words per prompt, SHA-256 of every file
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from flipaudit.bench import FAMILIES, LEVELS, VARIANTS, VERSION, make_benchmark, write_jsonl  # noqa: E402
from flipaudit.simulate import PROFILES, simulate_text  # noqa: E402
from flipaudit.solvers import validate  # noqa: E402

SEED = 20261226
OUT = ROOT / "benchmark"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    rows = make_benchmark(SEED, 50)
    lite = [r for r in rows if int(r["item"].split("-")[1]) < 10]
    res = validate(rows)
    if res["failures"]:
        raise SystemExit(f"validation failed: {res['failures'][:5]}")
    write_jsonl(rows, OUT / "flipaudit-v1.jsonl")
    write_jsonl(lite, OUT / "flipaudit-v1-lite.jsonl")
    example = simulate_text(PROFILES["brittle"], lite, 4, SEED)
    write_jsonl(example, OUT / "example-responses-lite.jsonl")
    words = defaultdict(list)
    for r in rows:
        words[f"{r['family']}-{r['level']}"].append(len(r["problem"].split()))
    stats = {
        "version": VERSION, "seed": SEED, "problems": len({r["item"] for r in rows}), "prompts": len(rows),
        "lite_problems": len({r["item"] for r in lite}), "lite_prompts": len(lite),
        "families": list(FAMILIES), "levels": list(LEVELS), "variants": list(VARIANTS),
        "validation": {"checked": res["problems"], "failures": len(res["failures"])},
        "answer_types": dict(Counter(r["answer_type"] for r in rows if r["variant"] == "original")),
        "words": {k: {"min": min(v), "mean": round(sum(v) / len(v), 1), "max": max(v)} for k, v in words.items()},
        "words_all": {"min": min(len(r["problem"].split()) for r in rows),
                      "mean": round(sum(len(r["problem"].split()) for r in rows) / len(rows), 1),
                      "max": max(len(r["problem"].split()) for r in rows)},
        "example_responses": len(example),
        "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in sorted(OUT.glob("*.jsonl"))},
    }
    (OUT / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps({k: v for k, v in stats.items() if k not in ("words", "sha256")}, indent=2))


if __name__ == "__main__":
    main()
