"""Numbers written as words and read back, for the number-format rewordings and for answer parsing."""
from __future__ import annotations

import re

_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
         "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
_ORD = {"one": "first", "two": "second", "three": "third", "five": "fifth", "eight": "eighth", "nine": "ninth",
        "twelve": "twelfth"}


def words(n: int) -> str:
    """English words for 0 <= n < 1,000,000, e.g. 347 -> 'three hundred and forty-seven'."""
    if not 0 <= n < 1_000_000 or int(n) != n:
        raise ValueError(f"out of range: {n}")
    n = int(n)
    if n < 20:
        return _ONES[n]
    if n < 100:
        t, o = divmod(n, 10)
        return _TENS[t] + ("" if o == 0 else "-" + _ONES[o])
    if n < 1000:
        h, r = divmod(n, 100)
        return _ONES[h] + " hundred" + ("" if r == 0 else " and " + words(r))
    k, r = divmod(n, 1000)
    if r == 0:
        return words(k) + " thousand"
    return words(k) + " thousand" + (" and " if r < 100 else " ") + words(r)


def ordinal_words(n: int) -> str:
    """'first', 'second', ..., 'twenty-first'."""
    w = words(n)
    head, sep, last = w.rpartition("-") if "-" in w else ("", "", w)
    if last in _ORD:
        last = _ORD[last]
    elif last.endswith("y"):
        last = last[:-1] + "ieth"
    else:
        last = last + "th"
    return head + sep + last


def ordinal_suffix(n: int) -> str:
    """'1st', '2nd', '3rd', '4th', '11th', '22nd'."""
    if 10 <= n % 100 <= 20:
        return f"{n}th"
    return f"{n}" + {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")


_WORD_VALUE = {w: i for i, w in enumerate(_ONES)} | {w: 10 * i for i, w in enumerate(_TENS) if w}


def parse_words(text: str) -> int | None:
    """Read an English number in words ('one hundred and forty-seven') as an integer; None if it is not one."""
    tokens = [t for t in re.split(r"[\s\-]+", text.lower().strip()) if t and t != "and"]
    if not tokens:
        return None
    total, current = 0, 0
    for t in tokens:
        if t in _WORD_VALUE:
            current += _WORD_VALUE[t]
        elif t == "hundred" and current:
            current *= 100
        elif t == "thousand":
            total += max(current, 1) * 1000
            current = 0
        else:
            return None
    return total + current
