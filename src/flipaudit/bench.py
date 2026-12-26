"""The twin-problem benchmark: procedurally generated reasoning problems, each written seven ways.

Every base problem comes in six wordings with the same answer (the original, a paraphrase, the same facts in
another order, new names, one irrelevant sentence added, numbers in another format) and one minimally edited
control whose answer is different. Four families of problems (running totals over a week, orderings from pairwise
comparisons, journey times on a clock, and counts in overlapping clubs) have five difficulty levels each.

Problems are generated from a seed, so a fresh private copy with the same design can be drawn at any time: the
benchmark does not have to be published to be used, and a model cannot have seen a copy drawn after its training.
Every rendered problem is solved again from its text alone by the independent parsers in `flipaudit.solvers`.
"""
from __future__ import annotations

import copy
import itertools
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .numbers import ordinal_suffix, ordinal_words, words

VERSION = "1.0"
VARIANTS = ("original", "paraphrase", "reorder", "rename", "distractor", "numerals", "changed")
WORDINGS = VARIANTS[:6]
REWORDINGS = VARIANTS[1:6]
FAMILIES = ("shop", "order", "clock", "clubs")
LEVELS = (1, 2, 3, 4, 5)
INSTRUCTIONS = ("Solve the problem below. You may reason step by step. End your reply with exactly two lines:\n"
                "Answer: <your final answer>\n"
                "Confidence: <how likely your answer is to be correct, from 0 to 100>%")

NAMES = ["Amina", "Tomas", "Wanjiru", "Kofi", "Mei", "Ravi", "Lucia", "Omar", "Hana", "Diego", "Zawadi", "Ines",
         "Kenji", "Nadia", "Pablo", "Sitara", "Yusuf", "Elif", "Jonas", "Priya", "Malik", "Sofia", "Chidi", "Leila",
         "Mateo", "Akosua", "Ivan", "Noor", "Kai", "Femi", "Lena", "Arjun", "Rosa", "Tariq", "Yuki", "Bruno", "Asha",
         "Emil", "Farah", "Joel"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
OBJECTS = ["mangoes", "pencils", "marbles", "stickers", "books", "eggs", "oranges", "cards", "bottles", "notebooks",
           "shells", "stamps", "buttons", "lemons", "candles", "badges"]
COLOURS = ["green", "red", "blue", "yellow", "white"]


@dataclass(frozen=True)
class Style:
    """How to write a problem: which templates, sentence order, names and number format."""
    para: bool = False
    perm: tuple | None = None
    rename: bool = False
    distract: bool = False
    words: bool = False

    def n(self, x: int) -> str:
        return words(x) if self.words else str(x)


def join_list(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def _pick(rng, pool, k):
    return [pool[i] for i in rng.choice(len(pool), k, replace=False)]


def _derangement(rng, n: int) -> tuple:
    """A random order of n shuffleable parts that differs from the original order."""
    while True:
        p = tuple(int(i) for i in rng.permutation(n))
        if p != tuple(range(n)):
            return p


def _order(items, perm):
    return items if perm is None else [items[i] for i in perm]


# ------------------------------------------------------------------------------------------- running totals
def _apply(x: int, kind: str, arg: tuple) -> int | None:
    if kind == "buy":
        return x + arg[0]
    if kind == "give":
        return x - arg[0] if 2 <= arg[0] < x else None
    if kind == "packs":
        return x + arg[0] * arg[1]
    if kind == "half":
        return x // 2 if x % 2 == 0 and x >= 4 else None
    if kind == "third":
        return x - x // 3 if x % 3 == 0 and x >= 6 else None
    raise ValueError(kind)


class Shop:
    """A count that changes day by day: buy, give away, buy packs, give away a half or a third."""
    family = "shop"

    def __init__(self, rng, level: int):
        self.level = level
        self.name, self.friend, self.name2, self.friend2 = _pick(rng, NAMES, 4)
        self.obj, self.obj2, self.obj3 = _pick(rng, OBJECTS, 3)
        kinds = ["buy", "give"] + (["packs"] if level >= 2 else []) + (["half", "third"] if level >= 3 else [])
        while True:
            start, ops = int(rng.integers(8, 61)), []
            x = start
            for _ in range(level + 1):
                for _ in range(100):
                    k = kinds[int(rng.integers(len(kinds)))]
                    arg = {"buy": lambda: (int(rng.integers(2, 31)),),
                           "give": lambda: (int(rng.integers(2, max(3, x))),),
                           "packs": lambda: (int(rng.integers(2, 6)), int(rng.integers(3, 13)))}.get(k, lambda: ())()
                    y = _apply(x, k, arg)
                    if y is not None and 2 <= y <= 400:
                        break
                else:
                    break
                ops.append((k, arg))
                x = y
            if len(ops) < level + 1:
                continue
            kset = {k for k, _ in ops}
            if level >= 2 and not kset - {"buy", "give"}:
                continue
            if level >= 3 and not kset & {"half", "third"}:
                continue
            break
        self.start, self.ops = start, ops
        self.dtype = ["friend", "colour", "distance"][int(rng.integers(3))]
        self.dval = int(rng.integers(3, min(start, 41))) if self.dtype == "colour" else int(rng.integers(3, 41))
        self.dpos = int(rng.integers(0, level + 2))
        self.colour = COLOURS[int(rng.integers(len(COLOURS)))]

    def value(self) -> int | None:
        x = self.start
        for k, a in self.ops:
            x = _apply(x, k, a)
            if x is None or not 2 <= x <= 400:
                return None
        return x

    def answer(self) -> str:
        return str(self.value())

    def names(self, renamed=False) -> set[str]:
        return {self.name2, self.friend2} if renamed else {self.name, self.friend}

    @property
    def n_shuffle(self) -> int:
        return len(self.ops)

    def render(self, st: Style) -> str:
        N, F = (self.name2, self.friend2) if st.rename else (self.name, self.friend)
        obj = self.obj2 if st.rename else self.obj
        n = st.n
        intro = (f"{N} begins the week with {n(self.start)} {obj}." if st.para
                 else f"At the start of the week, {N} has {n(self.start)} {obj}.")
        body = []
        for j, (k, a) in enumerate(self.ops):
            d = DAYS[j]
            if k == "buy":
                s = (f"{N} gets another {n(a[0])} {obj} on {d}." if st.para else f"On {d}, {N} buys {n(a[0])} more {obj}.")
            elif k == "give":
                s = (f"{N} hands {n(a[0])} of the {obj} to {F} on {d}." if st.para
                     else f"On {d}, {N} gives {n(a[0])} {obj} to {F}.")
            elif k == "packs":
                s = (f"{N} picks up {n(a[0])} packs on {d}, and each pack holds {n(a[1])} {obj}." if st.para
                     else f"On {d}, {N} buys {n(a[0])} packs of {obj} with {n(a[1])} in each pack.")
            elif k == "half":
                s = (f"{N} hands half of the {obj} over to {F} on {d}." if st.para
                     else f"On {d}, {N} gives half of the {obj} to {F}.")
            else:
                s = (f"On {d}, {F} receives a third of the {obj} that {N} has." if st.para
                     else f"On {d}, {N} gives a third of the {obj} to {F}.")
            body.append(s)
        body = _order(body, st.perm)
        last = DAYS[len(self.ops) - 1]
        q = (f"When {last} is over, how many {obj} does {N} have?" if st.para
             else f"How many {obj} does {N} have at the end of {last}?")
        parts = [intro] + body
        if st.distract:
            if self.dtype == "colour":
                parts.insert(1, f"Of the {obj} that {N} has at the start, {n(self.dval)} are {self.colour}.")
            elif self.dtype == "friend":
                parts.insert(1 + self.dpos % (len(body) + 1), f"{F} has {n(self.dval)} {self.obj3}.")
            else:
                parts.insert(1 + self.dpos % (len(body) + 1),
                             f"The market is {n(self.dval)} minutes' walk from {N}'s home.")
        return " ".join(parts + [q])

    def changed(self, rng) -> "Shop":
        slots = [("start", None)] + [(j, i) for j, (_, a) in enumerate(self.ops) for i in range(len(a))]
        for _ in range(2000):
            c = copy.deepcopy(self)
            slot, i = slots[int(rng.integers(len(slots)))]
            delta = int(rng.choice([-6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6]))
            if slot == "start":
                c.start += delta
                if c.start < 8:
                    continue
            else:
                k, a = c.ops[slot]
                a = list(a)
                a[i] += delta
                if min(a) < 2 or (k == "packs" and (a[0] > 6 or a[1] < 3)):
                    continue
                c.ops[slot] = (k, tuple(a))
            if c.dtype == "colour" and c.dval >= c.start:
                continue
            v = c.value()
            if v is not None and v != self.value():
                return c
        raise RuntimeError("no valid edit found")


# ------------------------------------------------------------------------------------------------ orderings
ATTRS = {
    "tall": ("taller", "shorter", "tallest", "compare their heights", "find out who is taller than whom"),
    "old": ("older", "younger", "oldest", "compare their ages", "find out who is older than whom"),
    "fast": ("faster", "slower", "fastest", "compare their running speeds", "find out who runs faster than whom"),
    "heavy": ("heavier", "lighter", "heaviest", "compare their weights", "find out who is heavier than whom"),
}


class Order:
    """A ranking implied by a shuffled chain of pairwise comparisons; ask who holds a given position."""
    family = "order"

    def __init__(self, rng, level: int):
        self.level = level
        n = level + 2
        self.n = n
        chosen = _pick(rng, NAMES, 2 * n)
        self.people, self.people2 = chosen[:n], chosen[n:]
        self.attr, self.other = _pick(rng, list(ATTRS), 2)
        self.rank = [self.people[i] for i in rng.permutation(n)]          # most to least
        self.display = [int(i) for i in rng.permutation(n)]               # order in which names are introduced
        self.fwd = [bool(rng.integers(2)) for _ in range(n - 1)]          # "A is taller than B" or reverse
        self.stmt_order = [int(i) for i in rng.permutation(n - 1)]
        self.k = int(rng.integers(2, n + 1))
        pair = rng.choice(n, 2, replace=False)
        self.dpair = (int(pair[0]), int(pair[1]))
        self.dpos = int(rng.integers(0, n))

    def answer(self) -> str:
        return self.rank[self.k - 1]

    def names(self, renamed=False) -> set[str]:
        return set(self.people2 if renamed else self.people)

    @property
    def n_shuffle(self) -> int:
        return self.n - 1

    def render(self, st: Style) -> str:
        more, less, most, intro_o, intro_p = ATTRS[self.attr]
        rn = dict(zip(self.people, self.people2)) if st.rename else {p: p for p in self.people}
        shown = join_list([rn[self.people[i]] for i in self.display])
        intro = (f"{cap(words(self.n))} friends, {shown}, {intro_p}." if st.para else f"{shown} {intro_o}.")
        stmts = []
        for p in self.stmt_order:
            hi, lo = rn[self.rank[p]], rn[self.rank[p + 1]]
            fwd = self.fwd[p] != st.para
            stmts.append(f"{hi} is {more} than {lo}." if fwd else f"{lo} is {less} than {hi}.")
        stmts = _order(stmts, st.perm)
        pos = ordinal_words(self.k) if st.words else ordinal_suffix(self.k)
        q = (f"Which of the {words(self.n)} friends is the {pos} {most}?" if st.para else f"Who is the {pos} {most}?")
        parts = [intro] + stmts
        if st.distract:
            a, b = (rn[self.people[i]] for i in self.dpair)
            parts.insert(1 + self.dpos % (len(stmts) + 1), f"{a} is {ATTRS[self.other][0]} than {b}.")
        return " ".join(parts + [q])

    def changed(self, rng) -> "Order":
        c = copy.deepcopy(self)
        c.k = self.k + 1 if self.k < self.n else self.k - 1
        return c


# ---------------------------------------------------------------------------------------------- clock times
LEGS = {  # kind: (minimum, maximum minutes, phrase in a list of parts, phrase after "spends")
    "walk": (5, 40, "{d} of walking", "{d} walking"),
    "wait": (5, 45, "{d} of waiting at the station", "{d} waiting at the station"),
    "bus": (10, 90, "{d} on a bus", "{d} on a bus"),
    "train": (20, 180, "{d} on a train", "{d} on a train"),
    "ferry": (15, 120, "{d} on a ferry", "{d} on a ferry"),
    "taxi": (5, 60, "{d} in a taxi", "{d} in a taxi"),
    "coffee": (10, 40, "{d} at a coffee shop", "{d} at a coffee shop"),
}
PLACES = ["the coast", "the capital", "the old harbour", "the university", "the airport", "the lake", "the market town",
          "the hill station", "the stadium", "the museum"]


def clock(m: int) -> str:
    return f"{(m // 60) % 24:02d}:{m % 60:02d}"


def clock12(m: int) -> str:
    h, mm = (m // 60) % 24, m % 60
    return f"{(h % 12) or 12}:{mm:02d} {'a.m.' if h < 12 else 'p.m.'}"


def duration(m: int, as_words: bool) -> str:
    h, r = divmod(m, 60)
    n = words if as_words else str
    parts = ([f"{n(h)} hour{'s' if h > 1 else ''}"] if h else []) + ([f"{n(r)} minutes"] if r else [])
    return (" and " if as_words else " ").join(parts)


class Clock:
    """A journey of several legs from a start time; ask the arrival time on a 24-hour clock."""
    family = "clock"

    def __init__(self, rng, level: int):
        self.level = level
        self.name, self.name2 = _pick(rng, NAMES, 2)
        self.place, self.place2 = _pick(rng, PLACES, 2)
        self.start = 300 + 5 * int(rng.integers(0, 192))                 # 05:00 to 20:55
        kinds = _pick(rng, list(LEGS), level + 1)
        self.legs = [(k, 5 * int(rng.integers(LEGS[k][0] // 5, LEGS[k][1] // 5 + 1))) for k in kinds]
        self.dtype = ["podcast", "sandwich", "bag"][int(rng.integers(3))]
        self.dval = int(rng.integers(3, 50))
        self.dafter = bool(rng.integers(2))

    def answer(self) -> str:
        return clock(self.start + sum(m for _, m in self.legs))

    def names(self, renamed=False) -> set[str]:
        return {self.name2} if renamed else {self.name}

    @property
    def n_shuffle(self) -> int:
        return len(self.legs)

    def render(self, st: Style) -> str:
        N = self.name2 if st.rename else self.name
        P = self.place2 if st.rename else self.place
        t = clock12(self.start) if st.words else clock(self.start)
        intro = f"{N} sets off for {P} at {t}." if st.para else f"{N} leaves home at {t} to travel to {P}."
        legs = [LEGS[k][3 if st.para else 2].format(d=duration(m, st.words)) for k, m in self.legs]
        legs = _order(legs, st.perm)
        body = (f"On the way, {N} spends {join_list(legs)}." if st.para
                else f"The journey has {st.n(len(legs))} parts: {join_list(legs)}.")
        q = (f"What time is it on a 24-hour clock (HH:MM) when {N} reaches {P}?" if st.para
             else f"At what time does {N} arrive at {P}? Give the time on a 24-hour clock as HH:MM.")
        parts = [intro, body]
        if st.distract:
            d = {"podcast": f"During the journey, {N} listens to a podcast that lasts {st.n(self.dval)} minutes.",
                 "sandwich": f"{N} packs {st.n(self.dval)} sandwiches for the trip.",
                 "bag": f"{N}'s bag weighs {st.n(self.dval)} kilograms."}[self.dtype]
            parts.insert(2 if self.dafter else 1, d)
        return " ".join(parts + [q])

    def changed(self, rng) -> "Clock":
        for _ in range(1000):
            c = copy.deepcopy(self)
            j = int(rng.integers(len(c.legs)))
            k, m = c.legs[j]
            m2 = m + 5 * int(rng.choice([-6, -5, -4, -3, -2, -1, 1, 2, 3, 4, 5, 6]))
            if 5 <= m2 <= 240:
                c.legs[j] = (k, m2)
                return c
        raise RuntimeError("no valid edit found")


# ------------------------------------------------------------------------------------------ overlapping clubs
CLUBS = ["football", "chess", "drama", "art", "science", "music", "swimming", "coding", "debate", "photography"]
GROUPS = [("class", "students"), ("school year", "pupils"), ("youth centre", "members"), ("sports academy", "trainees")]
CLUB_LEVELS = {  # level: (number of clubs, facts given, question)
    1: (2, ("A", "B", "AB"), "none"),
    2: (2, ("A", "B", "none"), "AB"),
    3: (2, ("A", "B", "AB"), "one"),
    4: (3, ("A", "B", "C", "AB", "AC", "BC", "ABC"), "none"),
    5: (3, ("A", "B", "C", "AB", "AC", "BC", "ABC"), "one"),
}


class Clubs:
    """Memberships of two or three overlapping clubs; ask how many are in none, both, or exactly one."""
    family = "clubs"

    def __init__(self, rng, level: int):
        self.level = level
        self.k, self.facts, self.ask = CLUB_LEVELS[level]
        g = rng.choice(len(GROUPS), 2, replace=False)
        self.group, self.group2 = GROUPS[int(g[0])], GROUPS[int(g[1])]
        c = _pick(rng, CLUBS, 2 * self.k)
        self.clubs, self.clubs2 = c[:self.k], c[self.k:]
        if self.k == 2:   # regions: only A, only B, both, neither
            self.regions = {"a": int(rng.integers(2, 19)), "b": int(rng.integers(2, 19)), "ab": int(rng.integers(2, 13)),
                            "none": int(rng.integers(2, 13))}
        else:
            r = {x: int(rng.integers(1, 10)) for x in ("a", "b", "c")}
            r |= {x: int(rng.integers(1, 7)) for x in ("ab", "ac", "bc")}
            r |= {"abc": int(rng.integers(1, 6)), "none": int(rng.integers(1, 11))}
            self.regions = r
        self.order = [int(i) for i in rng.permutation(len(self.facts))]
        self.dtype = ["glasses", "founded", "chairs"][int(rng.integers(3))]
        self.dval = int(rng.integers(3, 30))
        self.dpos = int(rng.integers(0, len(self.facts) + 1))

    def counts(self) -> dict:
        r = self.regions
        if self.k == 2:
            return {"T": sum(r.values()), "A": r["a"] + r["ab"], "B": r["b"] + r["ab"], "AB": r["ab"],
                    "none": r["none"], "one": r["a"] + r["b"]}
        return {"T": sum(r.values()), "A": r["a"] + r["ab"] + r["ac"] + r["abc"],
                "B": r["b"] + r["ab"] + r["bc"] + r["abc"], "C": r["c"] + r["ac"] + r["bc"] + r["abc"],
                "AB": r["ab"] + r["abc"], "AC": r["ac"] + r["abc"], "BC": r["bc"] + r["abc"], "ABC": r["abc"],
                "none": r["none"], "one": r["a"] + r["b"] + r["c"]}

    def answer(self) -> str:
        return str(self.counts()[self.ask])

    def names(self, renamed=False) -> set[str]:
        return set()

    @property
    def n_shuffle(self) -> int:
        return len(self.facts)

    def render(self, st: Style) -> str:
        group, people = self.group2 if st.rename else self.group
        clubs = self.clubs2 if st.rename else self.clubs
        name = dict(zip("ABC", clubs))
        cnt = self.counts()
        n = st.n
        intro = (f"There are {n(cnt['T'])} {people} in a {group}." if st.para else f"A {group} has {n(cnt['T'])} {people}.")
        facts = []
        for f in (self.facts[i] for i in self.order):
            x = n(cnt[f])
            if f in ("A", "B", "C"):
                s = (f"The {name[f]} club has {x} members from the {group}." if st.para
                     else f"Of the {people}, {x} are in the {name[f]} club.")
            elif f == "ABC":
                s = (f"There are {x} {people} who belong to all three clubs." if st.para
                     else f"Of the {people}, {x} are in all three clubs.")
            elif f == "none":
                s = (f"There are {x} {people} who belong to neither club." if st.para
                     else f"Of the {people}, {x} are in neither club.")
            else:
                s = (f"There are {x} {people} who belong to both the {name[f[0]]} club and the {name[f[1]]} club."
                     if st.para else f"Of the {people}, {x} are in both the {name[f[0]]} club and the {name[f[1]]} club.")
            facts.append(s)
        facts = _order(facts, st.perm)
        parts = [intro] + facts
        if self.k == 3:
            parts.append(f"The numbers for pairs of clubs include the {people} who are in all three." if st.para
                         else "Each count for two clubs includes anyone who is also in the third club.")
        if st.distract:
            d = {"glasses": f"Of the {people}, {n(self.dval)} wear glasses.",
                 "founded": f"The {name['A']} club was founded {n(self.dval)} years ago.",
                 "chairs": f"The {group} meets in a hall with {n(self.dval * 5)} chairs."}[self.dtype]
            parts.insert(1 + self.dpos, d)
        which = "the two clubs" if self.k == 2 else "the three clubs"
        q = {"none": ("belong to neither club" if self.k == 2 else "belong to none of the three clubs",
                      "are in neither club" if self.k == 2 else "are in none of the three clubs"),
             "AB": ("belong to both clubs", "are in both clubs"),
             "one": (f"belong to just one of {which}", f"are in exactly one of {which}")}[self.ask]
        parts.append(f"How many of the {people} {q[0]}?" if st.para else f"How many {people} {q[1]}?")
        return " ".join(parts)

    def changed(self, rng) -> "Clubs":
        keys = list(self.regions)
        for _ in range(1000):
            c = copy.deepcopy(self)
            key = keys[int(rng.integers(len(keys)))]
            c.regions[key] += int(rng.choice([-3, -2, -1, 1, 2, 3]))
            lo = 2 if self.k == 2 else (1 if key != "none" else 1)
            if c.regions[key] >= lo and c.answer() != self.answer():
                return c
        raise RuntimeError("no valid edit found")


GENERATORS = {"shop": Shop, "order": Order, "clock": Clock, "clubs": Clubs}
ANSWER_TYPES = {"shop": "integer", "order": "name", "clock": "time", "clubs": "integer"}


CODES = {"shop": "SH", "order": "OR", "clock": "CK", "clubs": "CB"}


def item_id(family: str, level: int, index: int) -> str:
    return f"{CODES[family]}{level}-{index:03d}"


def make_item(family: str, level: int, index: int, seed: int) -> list[dict]:
    """All seven versions of one base problem, as benchmark rows."""
    rng = np.random.default_rng([seed, FAMILIES.index(family), level, index])
    while True:   # redraw the rare problem that has no valid one-number edit
        spec = GENERATORS[family](rng, level)
        try:
            ch = spec.changed(rng)
            break
        except RuntimeError:
            continue
    styles = {"original": Style(), "paraphrase": Style(para=True), "reorder": Style(perm=_derangement(rng, spec.n_shuffle)),
              "rename": Style(rename=True), "distractor": Style(distract=True), "numerals": Style(words=True)}
    iid = item_id(family, level, index)
    base = spec.answer()
    rows = []
    for v, st in styles.items():
        # the same answer in every wording, except that renaming the people renames the answer to "who?"
        ans = dict(zip(spec.people, spec.people2))[base] if family == "order" and st.rename else base
        rows.append({"id": f"{iid}.{v}", "item": iid, "family": family, "level": level, "variant": v,
                     "problem": spec.render(st), "answer": ans, "answer_type": ANSWER_TYPES[family],
                     "original_answer": ans})
    rows.append({"id": f"{iid}.changed", "item": iid, "family": family, "level": level, "variant": "changed",
                 "problem": ch.render(Style()), "answer": ch.answer(), "answer_type": ANSWER_TYPES[family],
                 "original_answer": base})
    for r in rows:
        r["prompt"] = INSTRUCTIONS + "\n\n" + r["problem"]
    return rows


def make_benchmark(seed: int = 20261226, per_cell: int = 50, families=FAMILIES, levels=LEVELS) -> list[dict]:
    """per_cell base problems for every family and level, each in all seven versions."""
    rows = []
    for f, lv, j in itertools.product(families, levels, range(per_cell)):
        rows.extend(make_item(f, lv, j, seed))
    return rows


def write_jsonl(rows: list[dict], path: str | Path) -> None:
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]
