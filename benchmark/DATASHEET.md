# Datasheet: the flipaudit twin-problem benchmark, version 1.0

This datasheet follows the questions of *Datasheets for Datasets* (Gebru et al., 2021), shortened to the ones that
apply to a procedurally generated benchmark.

## Motivation

**Why was it made?** Accuracy on a fixed set of questions cannot show whether a model's answer to a problem
depends on how the problem is worded, whether repeated samples agree, or whether a model notices when a problem
has changed. This benchmark is built so that those properties can be estimated with known sampling error: every
problem comes in six wordings that share one answer, plus one minimally edited control whose answer differs.

**Who made it?** Victor Odhiambo Adero, independent statistician, as part of the working paper *Beyond accuracy: a
statistical framework for detecting hidden reasoning failures in large language models*.

**Funding.** None.

## Composition

**What is in it?** Text reasoning problems in English with a single short answer. Four families, five difficulty
levels each, 50 base problems per family and level:

| family | what is asked | answer | what the level changes |
|---|---|---|---|
| `shop` | a count after a week of buying, giving away, buying packs, giving away a half or a third | integer | number of days (2 to 6) and which operations appear (packs from level 2, halves and thirds from level 3) |
| `order` | who holds a given place in a ranking stated as shuffled pairwise comparisons | a name | number of people (3 to 7) |
| `clock` | arrival time after a journey of several legs | 24-hour time HH:MM | number of legs (2 to 6) |
| `clubs` | how many people are in none, both, or exactly one of two or three overlapping clubs | integer | two clubs (levels 1 to 3, asking none, both, exactly one) or three clubs (levels 4 and 5, asking none, exactly one) |

**Seven versions of each base problem.**

| variant | what changes | answer |
|---|---|---|
| `original` | nothing | the base answer |
| `paraphrase` | every sentence uses a second template; comparisons are stated in the reverse direction | same |
| `reorder` | the facts are shuffled into a different order (never the original order) | same |
| `rename` | new people, objects, places, groups or clubs | same, except in `order`, where the answer is the renamed person |
| `distractor` | one irrelevant sentence with a number or comparison is inserted | same |
| `numerals` | numbers written as words; times on a 12-hour clock with a.m. and p.m.; ordinals as words | same |
| `changed` | the original wording with one number (or the asked-for place) changed | different |

**How many?** 1,000 base problems and 7,000 prompts in `flipaudit-v1.jsonl`. The lite subset
`flipaudit-v1-lite.jsonl` is the first 10 base problems of every family and level: 200 problems, 1,400 prompts.
Answer types among the 1,000 base problems: 500 integers, 250 names, 250 times. Problems run from 22 to 120 words
(mean 56.7); `stats.json` gives the range for every family and level.

**Fields of each row.** `id` (`<item>.<variant>`, for example `SH3-017.reorder`), `item` (`SH`, `OR`, `CK` or `CB`,
the level, and a three-digit index), `family`, `level`, `variant`, `problem` (the problem text), `answer` (the
correct answer in canonical form), `answer_type` (`integer`, `name` or `time`), `original_answer` (for `changed`,
the answer of the unedited problem; otherwise the same as `answer`), and `prompt` (fixed instructions followed by
the problem).

**Instructions in every prompt.** The model may reason step by step and must end with two lines, `Answer: ...`
and `Confidence: NN%`.

**Is there anything confidential, personal or offensive in it?** No. All text is generated from templates. The
names are a fixed list of 40 common given names from many regions; no row refers to a real person, place, product
or event.

**Is it a sample of something larger?** It is one draw, from seed 20261226, of a generator that can produce any
number of problems with the same design. `python -m flipaudit benchmark --seed N` draws a fresh private copy; a
model cannot have seen a copy drawn after its training, which is the remedy if this public copy is ever suspected
of leaking into training data.

## Collection and checking

**How was it made?** By `src/flipaudit/bench.py` with numpy's PCG64 generator seeded by family, level, index and the
global seed, so each problem is reproducible on its own. A base problem is redrawn in the rare case that no valid
one-number edit with a different answer exists.

**How was it checked?** Every one of the 7,000 prompts was solved again from its text alone by independent regular
expression parsers in `src/flipaudit/solvers.py`, which do not see the generator's internal state. The design was
checked at the same time: the six wordings of a problem share an answer (with the renaming exception above), the
`changed` version's answer differs, no two prompts have the same text, and the `reorder` version really differs from
the original. Result: 0 failures (`stats.json`). The continuous-integration workflow repeats this check on every push.

**SHA-256 of the released files.**

| file | SHA-256 |
|---|---|
| `flipaudit-v1.jsonl` | `308e91e8b1e18892ead891a41335f681478966612e4bc4b011f6f653d457889f` |
| `flipaudit-v1-lite.jsonl` | `ed4b2a949ddf35bbf8797b206568ccc3a3e2741475c2f70147c67d391b14b94a` |
| `example-responses-lite.jsonl` | `8d6ff126df3fec21db62eac6135ff0bf97296830f4139c4bf71fdc2ffe4f516a` |

## The example responses file

`example-responses-lite.jsonl` holds 4 responses to each of the 1,400 lite prompts (5,600 rows) written by the
simulated "brittle" model of the paper. **No real language model produced them.** They exist to try the scorer
and the browser demo; the simulated model's true accuracy, wording sensitivity and calibration are known, so the
report it produces can be checked against the paper's Table 1.

## Uses

**Intended.** Measuring, with confidence intervals that treat problems as the sampling unit:
accuracy by level; disagreement between repeated samples and the chance that all k samples are correct (pass^k);
the excess flip rate between wordings and the part of it that accuracy cannot show; how often a model answers an
edited problem with the old answer; and calibration of stated confidence.

**Responses format for scoring.** JSON Lines, one row per response:
`{"id": "SH3-017.reorder", "response": "<the model's full text>", "sample": 0}`; `sample` is optional (repeats of
an id are numbered in order) and `confidence` in [0, 1] may be given instead of reading it from the text.
At least two samples per prompt are needed for the instability and sensitivity estimates; four are recommended
(the paper's design study shows how precision changes with problems and samples).

**Not intended.** Ranking models on general reasoning ability: four families of arithmetic and logic word problems
are a narrow slice of reasoning. A high score here says a model is stable on these problems, not that it reasons
well elsewhere. The difficulty levels are ordered by construction, not calibrated against people.

**Known limits.** English only; templated language is more regular than natural text, so the wording changes are
milder than those a user would produce; the answer parser expects the `Answer:` line and falls back to the last
line, so a model that does not follow the output format is scored wrong, and the scorer reports how many responses
had no `Answer:` line.

## Distribution and maintenance

Released with the code at https://github.com/AderoVick/beyond-accuracy under the MIT licence (code) and CC BY 4.0
(benchmark files and paper). Version 1.0 will not change; any fix will be released as a new version with a new
file name, so results on `flipaudit-v1` stay comparable. Questions and corrections: through the repository's issues
or https://aderovick.github.io/#contact.
