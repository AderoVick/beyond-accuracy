"""Independent solvers that read a rendered problem's text, and nothing else, and work out its answer.

They share no code with the generators beyond the list of day names: each extracts the quantities with its own
regular expressions after turning number words into digits, then solves. `validate` runs them over a benchmark and
checks every stored answer, so a mistake in any template shows up as a disagreement.
"""
from __future__ import annotations

import itertools
import re

from .numbers import ordinal_words, parse_words

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
_NUMWORD = {"zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
            "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty", "thirty",
            "forty", "fifty", "sixty", "seventy", "eighty", "ninety"}
_SCALE = {"hundred", "thousand"}


def _is_num(tok: str) -> bool:
    return all(p in _NUMWORD for p in tok.lower().split("-"))


def digitize(text: str) -> str:
    """Replace every run of English number words with digits: 'forty-two pencils' -> '42 pencils'."""
    toks = list(re.finditer(r"[A-Za-z]+(?:-[A-Za-z]+)*", text))
    out, last, i = [], 0, 0
    while i < len(toks):
        if not _is_num(toks[i].group()):
            i += 1
            continue
        j = i + 1
        while j < len(toks):
            t = toks[j].group().lower()
            gap = text[toks[j - 1].end():toks[j].start()]
            if gap.strip():
                break
            if _is_num(t) or t in _SCALE:
                j += 1
            elif t == "and" and j + 1 < len(toks) and toks[j - 1].group().lower() in _SCALE and _is_num(toks[j + 1].group()):
                j += 1
            else:
                break
        phrase = text[toks[i].start():toks[j - 1].end()]
        value = parse_words(phrase)
        out.append(text[last:toks[i].start()] + str(value))
        last = toks[j - 1].end()
        i = j
    return "".join(out) + text[last:]


def sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.?])\s+(?=[A-Z0-9])", text.strip()) if s]


def solve_shop(text: str) -> str:
    start, ops = None, {}
    for s in sentences(digitize(text)):
        if s.endswith("?"):
            continue
        m = re.match(r"At the start of the week, \w+ has (\d+) ", s) or re.match(r"\w+ begins the week with (\d+) ", s)
        if m:
            start = int(m.group(1))
            continue
        day = re.search(r"\b(" + "|".join(DAYS) + r")\b", s)
        if not day:
            continue
        d = DAYS.index(day.group(1))
        if m := re.search(r"buys (\d+) packs of \w+ with (\d+) in each pack", s) or \
                re.search(r"picks up (\d+) packs on \w+, and each pack holds (\d+) ", s):
            ops[d] = ("add", int(m.group(1)) * int(m.group(2)))
        elif m := re.search(r"buys (\d+) more ", s) or re.search(r"gets another (\d+) ", s):
            ops[d] = ("add", int(m.group(1)))
        elif re.search(r"\bhalf of the\b", s):
            ops[d] = ("half", 0)
        elif re.search(r"\ba third of the\b", s):
            ops[d] = ("third", 0)
        elif m := re.search(r"gives (\d+) \w+ to ", s) or re.search(r"hands (\d+) of the ", s):
            ops[d] = ("sub", int(m.group(1)))
        else:
            raise ValueError(f"unparsed sentence: {s}")
    x = start
    for d in sorted(ops):
        k, v = ops[d]
        x = x + v if k == "add" else x - v if k == "sub" else x // 2 if k == "half" else x - x // 3
    return str(x)


_ORDINALS = {ordinal_words(i): i for i in range(1, 21)}
_PAIRS = {"taller": ("tall", 1), "shorter": ("tall", -1), "older": ("old", 1), "younger": ("old", -1),
          "faster": ("fast", 1), "slower": ("fast", -1), "heavier": ("heavy", 1), "lighter": ("heavy", -1)}
_SUPER = {"tallest": "tall", "oldest": "old", "fastest": "fast", "heaviest": "heavy"}


def solve_order(text: str) -> str:
    q = re.search(r"the (\d+)(?:st|nd|rd|th) (\w+)\?", text) or re.search(r"the ([a-z-]+) (\w+)\?", text)
    k = int(q.group(1)) if q.group(1).isdigit() else _ORDINALS[q.group(1)]
    attr = _SUPER[q.group(2)]
    rel, people = [], set()
    for a, word, b in re.findall(r"([A-Z]\w+) is (\w+) than ([A-Z]\w+)", text):
        if word in _PAIRS and _PAIRS[word][0] == attr:
            rel.append((a, b) if _PAIRS[word][1] > 0 else (b, a))     # (more, less)
        people |= {a, b}
    found = []
    for perm in itertools.permutations(sorted(people)):
        pos = {p: i for i, p in enumerate(perm)}
        if all(pos[hi] < pos[lo] for hi, lo in rel):
            found.append(perm)
            if len(found) > 1:
                raise ValueError("ordering not unique")
    if not found:
        raise ValueError("no consistent ordering")
    return found[0][k - 1]


def solve_clock(text: str) -> str:
    t = digitize(text)
    first = sentences(t)[0]
    m = re.search(r"at (\d{1,2}):(\d{2})(?: (a\.m\.|p\.m\.))?", first)
    h, mm = int(m.group(1)), int(m.group(2))
    if m.group(3) == "a.m." and h == 12:
        h = 0
    elif m.group(3) == "p.m." and h != 12:
        h += 12
    legs = next(s for s in sentences(t) if s.startswith("The journey has") or " spends " in s)
    total = 0
    for hrs, mins, only in re.findall(r"(\d+) hours?(?: (?:and )?(\d+) minutes)?|(\d+) minutes", legs):
        total += int(hrs) * 60 + int(mins or 0) if hrs else int(only)
    arrive = (h * 60 + mm + total) % 1440
    return f"{arrive // 60:02d}:{arrive % 60:02d}"


def solve_clubs(text: str) -> str:
    t = digitize(text)
    total = int((re.search(r"^A [\w ]+? has (\d+) \w+\.", t) or re.search(r"^There are (\d+) \w+ in a ", t)).group(1))
    single, pair, triple, neither = {}, {}, None, None
    for s in sentences(t):
        if m := re.match(r"Of the \w+, (\d+) are in the (\w+) club\.", s) or \
                re.match(r"The (\w+) club has (\d+) members from the ", s):
            a, b = m.groups()
            (n, c) = (int(a), b) if a.isdigit() else (int(b), a)
            single[c] = n
        elif m := re.match(r"Of the \w+, (\d+) are in both the (\w+) club and the (\w+) club\.", s) or \
                re.match(r"There are (\d+) \w+ who belong to both the (\w+) club and the (\w+) club\.", s):
            pair[frozenset(m.group(2, 3))] = int(m.group(1))
        elif m := re.match(r"Of the \w+, (\d+) are in all 3 clubs\.", s) or \
                re.match(r"There are (\d+) \w+ who belong to all 3 clubs\.", s):
            triple = int(m.group(1))
        elif m := re.match(r"Of the \w+, (\d+) are in neither club\.", s) or \
                re.match(r"There are (\d+) \w+ who belong to neither club\.", s):
            neither = int(m.group(1))
    q = sentences(t)[-1]
    if len(single) == 2:
        a, b = single.values()
        both = next(iter(pair.values())) if pair else a + b - (total - neither)
        if "neither club" in q:
            return str(total - (a + b - both))
        if "both clubs" in q:
            return str(both)
        return str(a + b - 2 * both)
    s1, s2, s3 = sum(single.values()), sum(pair.values()), triple
    if "none of the 3 clubs" in q:
        return str(total - (s1 - s2 + s3))
    return str(s1 - 2 * s2 + 3 * s3)


SOLVERS = {"shop": solve_shop, "order": solve_order, "clock": solve_clock, "clubs": solve_clubs}


def validate(rows: list[dict]) -> dict:
    """Solve every problem from its text and check the stored answers and the design of each item.

    Returns counts of problems checked and a list of failures (empty when the benchmark is sound)."""
    failures = []
    by_item: dict[str, dict] = {}
    for r in rows:
        try:
            got = SOLVERS[r["family"]](r["problem"])
        except Exception as exc:  # noqa: BLE001
            got = f"error: {exc}"
        if got != r["answer"]:
            failures.append((r["id"], "answer", r["answer"], got))
        if "{" in r["problem"] or "}" in r["problem"] or "  " in r["problem"]:
            failures.append((r["id"], "template", "", r["problem"][:80]))
        by_item.setdefault(r["item"], {})[r["variant"]] = r
    seen: dict[str, str] = {}
    for r in rows:
        if r["problem"] in seen:
            failures.append((r["id"], "duplicate text", seen[r["problem"]], ""))
        seen.setdefault(r["problem"], r["id"])
    for item, v in by_item.items():
        o = v["original"]
        for name in ("paraphrase", "reorder", "rename", "distractor", "numerals"):
            renamed_person = name == "rename" and o["family"] == "order"
            if (v[name]["answer"] == o["answer"]) == renamed_person:
                failures.append((item, f"{name} answer differs", o["answer"], v[name]["answer"]))
            if v[name]["problem"] == o["problem"]:
                failures.append((item, f"{name} text identical", "", ""))
        if v["changed"]["answer"] == o["answer"] or v["changed"]["original_answer"] != o["answer"]:
            failures.append((item, "changed answer", o["answer"], v["changed"]["answer"]))
        if o["family"] != "clock" and re.search(r"\d", v["numerals"]["problem"]):
            failures.append((item, "digits left in numerals", "", v["numerals"]["problem"][:80]))
        if len(sentences(v["distractor"]["problem"])) != len(sentences(o["problem"])) + 1:
            failures.append((item, "distractor sentence count", "", ""))
        if o["family"] == "order":
            shared = set(re.findall(r"[A-Z][a-z]+", v["rename"]["problem"])) & set(re.findall(r"[A-Z][a-z]+", o["problem"]))
            if shared - {"Who", "Which"}:
                failures.append((item, "names shared after renaming", "", str(shared)))
    return {"problems": len(rows), "items": len(by_item), "failures": failures}
