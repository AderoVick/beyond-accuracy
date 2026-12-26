"""Score free-text model responses against the benchmark.

A responses file is JSON Lines with one row per response: {"id": "<prompt id>", "response": "<the model's text>"},
optionally with "sample" (which repeated draw this is) and "confidence" (a number in [0, 1] when the confidence
comes from somewhere other than the text, for example token probabilities). The final answer is read from the last
line that starts with "Answer:", and the stated confidence from a "Confidence: NN%" line.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .bench import NAMES
from .numbers import parse_words

_TIME = re.compile(r"\b(\d{1,2})[:.h](\d{2})\s*(a\.?m\.?|p\.?m\.?)?", re.I)
_INT = re.compile(r"-?\d[\d,]*")
_NAME = re.compile(r"\b(" + "|".join(NAMES) + r")\b")


def answer_line(text: str) -> tuple[str, bool]:
    """The text after the last 'Answer:' (and whether one was found); otherwise the last non-empty line."""
    hits = re.findall(r"(?im)^\s*\**\s*(?:final\s+)?answer\s*\**\s*[:\-]\s*(.+)$", text)
    if hits:
        return hits[-1].strip().strip("*_`").strip(), True
    lines = [ln for ln in text.strip().splitlines() if ln.strip() and not re.match(r"(?i)\s*confidence", ln)]
    return (lines[-1].strip() if lines else ""), False


def normalise(text: str, kind: str) -> str | None:
    """The answer in canonical form: an integer, a name, or HH:MM on a 24-hour clock; None if none is found."""
    if kind == "time":
        m = _TIME.search(text)
        if not m:
            return None
        h, mm, ampm = int(m.group(1)), int(m.group(2)), (m.group(3) or "").lower().replace(".", "")
        if ampm == "am" and h == 12:
            h = 0
        elif ampm == "pm" and h != 12:
            h += 12
        return f"{h % 24:02d}:{mm:02d}" if mm < 60 else None
    if kind == "name":
        m = _NAME.search(text)
        return m.group(1) if m else None
    m = _INT.search(text)
    if m:
        return str(int(m.group().replace(",", "")))
    for phrase in re.findall(r"[A-Za-z][A-Za-z\- ]*", text):
        v = parse_words(phrase)
        if v is not None:
            return str(v)
    return None


def confidence(text: str) -> float:
    """Stated confidence in [0, 1] from 'Confidence: 85%' (or 0.85); NaN if absent."""
    hits = re.findall(r"(?im)confidence\s*\**\s*[:\-]?\s*\**\s*(\d+(?:\.\d+)?)\s*(%?)", text)
    if not hits:
        return float("nan")
    value, pct = hits[-1]
    x = float(value)
    x = x / 100 if (pct or x > 1) else x
    return float(min(max(x, 0.0), 1.0))


def score(responses: list[dict], benchmark: list[dict]) -> pd.DataFrame:
    """One row per response: item, family, level, variant, sample, correct, stale, confidence, parsed answer."""
    bench = {r["id"]: r for r in benchmark}
    rows, counter = [], {}
    for r in responses:
        b = bench.get(r["id"])
        if b is None:
            raise KeyError(f"unknown prompt id {r['id']!r}")
        text = r.get("response") or ""
        line, found = answer_line(text)
        got = normalise(line, b["answer_type"])
        conf = r.get("confidence")
        conf = confidence(text) if conf is None else float(conf)
        s = r.get("sample")
        if s is None:
            s = counter.get(r["id"], 0)
            counter[r["id"]] = s + 1
        rows.append({"id": r["id"], "item": b["item"], "family": b["family"], "level": b["level"],
                     "variant": b["variant"], "sample": int(s), "answer": got, "gold": b["answer"],
                     "correct": int(got == b["answer"]),
                     "stale": int(b["variant"] == "changed" and got == b["original_answer"]),
                     "confidence": conf, "answer_line": found})
    return pd.DataFrame(rows)


def counts(scored: pd.DataFrame, variants) -> dict:
    """Arrays for the estimators: per item and variant, the number of responses and of correct ones."""
    items = sorted(scored["item"].unique())
    idx = {it: i for i, it in enumerate(items)}
    vidx = {v: j for j, v in enumerate(variants)}
    n = np.zeros((len(items), len(variants)))
    k = np.zeros_like(n)
    sub = scored[scored["variant"].isin(variants)]
    for (it, v), g in sub.groupby(["item", "variant"]):
        n[idx[it], vidx[v]] = len(g)
        k[idx[it], vidx[v]] = g["correct"].sum()
    return {"items": items, "n": n, "k": k}
