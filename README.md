# Beyond accuracy

**A statistical framework for detecting hidden reasoning failures in large language models**

Victor Odhiambo Adero · independent statistician · working paper, 26 December 2026 · [DOI 10.5281/zenodo.25655799](https://doi.org/10.5281/zenodo.25655799)

[Website and in-browser auditor](https://aderovick.github.io/beyond-accuracy/) · [Paper (HTML)](https://aderovick.github.io/beyond-accuracy/paper.html) · [PDF](https://aderovick.github.io/beyond-accuracy/paper.pdf) · [Brief](https://aderovick.github.io/beyond-accuracy/brief.html) · [Benchmark datasheet](benchmark/DATASHEET.md)

Benchmark accuracy cannot show whether a model's answer depends on how a problem is worded, whether repeated samples agree, whether the model notices that a problem has changed, or whether its stated confidence means anything, and the error bars reported with it usually treat every response as independent. This repository has three things:

1. **A twin-problem benchmark** (`benchmark/`): 1,000 procedurally generated reasoning problems in four families and five difficulty levels, each written in six wordings that share an answer and one minimally edited twin whose answer differs. 7,000 prompts, every one re-solved from its text by an independent parser. A seeded generator draws fresh private copies.
2. **`flipaudit`, a Python package** that scores free-text model responses and estimates, with the problem as the sampling unit: accuracy; the disagreement between repeated samples and pass^k; the excess flip rate between wordings and its hidden part, with a test; stale answers to edited twins; calibration of stated confidence (debiased CE₂, a problem-clustered Spiegelhalter test, problem bootstrap); and wording sensitivity on the log-odds scale from a binomial mixed model.
3. **A simulation study** of simulated models with known failure processes, which checks every estimator's bias, coverage, false-alarm rate and power.

**No real language model was evaluated.** Every result below comes from simulated models whose true behaviour is known; that is how the estimators are checked. The package scores real models' responses in the same way.

## Key results

<!-- key-results:start -->
Six simulated models, five of them with the same 75.0% accuracy; 1,000 simulated benchmark runs of 1,000 problems × 7 versions × 4 samples each:

| Simulated model | Excess flip rate φ (truth) | One-sample flip rate | Test of hidden sensitivity rejects | Calibration error CE₂ (truth) | Accuracy-interval coverage: responses independent / problems as unit |
|---|---:|---:|---:|---:|---:|
| Steady | 0.59% | 22.6% | 73.1% | 0.0 | 47% / 95% |
| Brittle | 5.37% | 25.6% | 100.0% | 10.3 | 53% / 95% |
| Erratic | 0.93% | 33.2% | 83.9% | 5.4 | 83% / 99% |
| Overconfident | 0.59% | 22.5% | 72.0% | 22.4 | 47% / 96% |
| Strong but brittle (92.0% accuracy) | 2.09% | 11.5% | 100.0% | 7.8 | 56% / 96% |
| Rare large flips | 3.35% | 24.2% | 100.0% | 9.7 | 49% / 94% |

* **Null check.** For a model whose wordings are exchangeable, the test of hidden sensitivity rejected 3.7% of the time with 1,000 problems × 4 samples and 4.2% with 200 × 2 (nominal 5%).
* **Calibration.** For the calibrated steady model, Spiegelhalter's test with an independent-response variance rejected in 54.2% of runs; with a problem-clustered variance, 5.5%. For the miscalibrated models, bootstrap intervals for CE₂ that resample responses covered 62–87%; resampling problems, 93.2–94.5%.
* **Mixed model.** The logit-scale wording sensitivity σ_u was recovered with coverage 94.6–97.2% where the model is correctly specified. When sensitivity comes in rare large jumps, the normal model reported 0.98 against a true standard deviation of 1.22 (coverage 0%), while φ stayed unbiased.

No real language model was evaluated: every number comes from simulated models whose true behaviour is known.
<!-- key-results:end -->

## Score a model

```bash
python -m pip install -e .
# 1. send every prompt in benchmark/flipaudit-v1.jsonl (field "prompt") to your model, 2 to 8 times each
# 2. save one JSON line per response: {"id": "SH3-017.reorder", "response": "<full text>", "sample": 0}
python -m flipaudit score --benchmark benchmark/flipaudit-v1.jsonl --responses my_model.jsonl --json report.json
```

Try it on the example file, written by the simulated "brittle" model:

```bash
python -m flipaudit score --benchmark benchmark/flipaudit-v1-lite.jsonl --responses benchmark/example-responses-lite.jsonl
```

Draw a private copy of the benchmark, and check any copy:

```bash
python -m flipaudit benchmark --seed 12345 --out private/
python -m flipaudit validate private/flipaudit-seed12345.jsonl
```

The [website](https://aderovick.github.io/beyond-accuracy/#demo) runs the same scorer in the browser on the example file or on your own responses file; nothing is uploaded.

## Reproduce the study

<!-- runtime:start -->The full study (13,000 simulated benchmark runs, each scored with every estimator, 200 bootstrap resamples for calibration, and the mixed model in 500 runs per model) used 21.1 CPU hours, 3.0 hours of wall time on 11 worker processes.<!-- runtime:end -->

```bash
python -m pip install -e ".[test,site]"
pytest
python experiments/smoke_test.py
python experiments/run_study.py --workers 8
python experiments/summarize.py
python experiments/export_demo.py
python experiments/make_figures.py
python experiments/build_paper.py
python experiments/build_site.py
```

To rebuild the paper and site from the saved results, skip `run_study.py`. `build_site.py` prints the PDF with Edge or Chrome; add `--no-pdf` to skip it.

## Layout

| Path | What it is |
|---|---|
| `src/flipaudit/bench.py` | the benchmark generator |
| `src/flipaudit/solvers.py` | independent parsers that re-solve every prompt from its text |
| `src/flipaudit/scoring.py` | reads answers and confidence from free text |
| `src/flipaudit/metrics.py` | the estimators |
| `src/flipaudit/glmm.py` | the binomial mixed model |
| `src/flipaudit/simulate.py` | the simulated models and their true values |
| `src/flipaudit/study.py` | one replicate of the simulation study |
| `experiments/` | the study, tables, figures, paper and site builders |
| `benchmark/` | the benchmark, its lite subset, example responses and the datasheet |
| `results/` | raw replicate results, summaries and true values |
| `paper/` | the paper's template and the filled version |
| `docs/` | the website (GitHub Pages) |

## Cite

```bibtex
@techreport{adero2026flip,
  author      = {Adero, Victor Odhiambo},
  title       = {Beyond accuracy: a statistical framework for detecting hidden reasoning failures in large language models},
  institution = {AderoVick working papers},
  year        = {2026},
  type        = {Working paper},
  doi         = {10.5281/zenodo.25655799},
  url         = {https://aderovick.github.io/beyond-accuracy/paper.html},
  note        = {Simulation study. Benchmark and software at https://github.com/AderoVick/beyond-accuracy}
}
```

Companion paper: *Right answer, wrong reasoning* ([reasoning-reliability](https://github.com/AderoVick/reasoning-reliability), DOI [10.5281/zenodo.25578292](https://doi.org/10.5281/zenodo.25578292)).

## Licence

Code: MIT. Benchmark files, paper and figures: CC BY 4.0.
