"""Fill the paper's numbers from the study's outputs.

    python experiments/build_paper.py [--draft]

Reads paper/paper.template.md and results/ (summarize.py and export_demo.py write it) and writes
paper/paper.md, the version people read on GitHub and the one build_site.py turns into the web page
and PDF, and the key-results and runtime blocks of README.md. Every number comes through a named
placeholder, the same ones the site uses, so the paper cannot drift from the study. Edit the template,
not paper.md.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_site import LABEL, MAIN, ROOT, fill, get, load, num, signed, site_values  # noqa: E402

from flipaudit.bench import REWORDINGS  # noqa: E402
from flipaudit.simulate import MODELS, PROFILES, PROFILES_RAW  # noqa: E402

CONF_TEXT = {"steady": "calibrated", "brittle": "mildly off", "erratic": "mildly off",
             "overconfident": "overconfident", "strong": "mildly off", "spiky": "mildly off",
             "invariant": "calibrated"}


def _md_table(header, align, rows) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(align) + "|"]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def table_profiles(truth: dict) -> str:
    rows = []
    for p in PROFILES_RAW:
        t, tp = truth[p.name], PROFILES[p.name]
        su = num(tp.u_sd, 2) + ("ᵃ" if p.spike_p else "")
        rows.append([LABEL[p.name], num(p.sigma_b, 1), su, CONF_TEXT[p.name], num(100 * t["acc"], 1),
                     num(100 * t["kappa"], 1), f"{num(100 * t['pass_4'], 1)} ({num(100 * t['acc_pow_4'], 1)})",
                     num(100 * t["phi_avg"], 2), num(100 * t["h_avg"], 2), num(100 * p.stale, 0),
                     num(100 * t["ce2"], 1)])
    return _md_table(["Model", "σ_b", "σ_u", "Confidence", "Accuracy, %", "κ, %", "pass^4 (acc^4), %", "φ, %",
                      "h, %", "Stale, %", "CE₂, points"], ["---"] + ["---:"] * 3 + ["---:"] * 7, rows)


def table_accuracy(s: pd.DataFrame) -> str:
    rows = []
    for m in MODELS:
        w = get(s, m, "acc_all", "cluster", "width") / get(s, m, "acc_all", "naive", "width")
        rows.append([LABEL[m],
                     f"{num(get(s, m, 'acc', 'naive', 'coverage'), 1)} / {num(get(s, m, 'acc', 'cluster', 'coverage'), 1)}",
                     f"{num(get(s, m, 'acc_all', 'naive', 'coverage'), 1)} / "
                     f"{num(get(s, m, 'acc_all', 'cluster', 'coverage'), 1)}",
                     num(w, 1),
                     f"{signed(100 * get(s, m, 'kappa', 'plugin', 'bias'), 2)} / "
                     f"{signed(100 * get(s, m, 'kappa', 'unbiased', 'bias'), 2)}",
                     num(get(s, m, "kappa", "unbiased", "coverage"), 1),
                     f"{signed(100 * get(s, m, 'pass_k', 'acc_pow', 'bias'), 1)} / "
                     f"{signed(100 * get(s, m, 'pass_k', 'unbiased', 'bias'), 2)}",
                     num(get(s, m, "pass_k", "unbiased", "coverage"), 1)])
    return _md_table(["Model", "Accuracy, original: coverage (independent / problems)", "Accuracy, all six wordings: "
                      "coverage (independent / problems)", "Width ratio", "κ bias, points (plug-in / unbiased)",
                      "κ coverage", "pass^4 bias, points (acc^4 / unbiased)", "pass^4 coverage"],
                     ["---"] + ["---:"] * 7, rows)


def table_sensitivity(s: pd.DataFrame) -> str:
    rows = []
    for m in MODELS + ["invariant"]:
        rows.append([LABEL[m], num(100 * get(s, m, "phi", "unbiased", "truth"), 2),
                     f"{signed(100 * get(s, m, 'phi', 'unbiased', 'bias'), 3)} "
                     f"({num(100 * get(s, m, 'phi', 'unbiased', 'bias_se'), 3)})",
                     num(get(s, m, "phi", "unbiased", "se_ratio"), 2),
                     num(get(s, m, "phi", "unbiased", "coverage"), 1),
                     num(100 * get(s, m, "phi", "naive_flip", "mean_estimate"), 1),
                     num(100 * get(s, m, "h", "unbiased", "truth"), 2),
                     num(get(s, m, "h", "unbiased", "reject"), 1),
                     signed(100 * get(s, m, "delta", "unbiased", "truth"), 2),
                     num(get(s, m, "delta", "unbiased", "coverage"), 1)])
    return _md_table(["Model", "φ, %", "φ bias, points (MC SE)", "SE ratio", "φ coverage", "One-sample flip rate, %",
                      "h, %", "Test of h rejects, %", "Δ, points", "Δ coverage"], ["---"] + ["---:"] * 9, rows)


def table_calibration(s: pd.DataFrame) -> str:
    rows = []
    for m in MODELS + ["invariant"]:
        rows.append([LABEL[m], num(100 * get(s, m, "ce2", "cluster", "truth"), 2),
                     f"{num(100 * get(s, m, 'ece', 'plugin15', 'mean_estimate'), 2)} "
                     f"({num(100 * get(s, m, 'ece', 'plugin15', 'truth'), 2)})",
                     f"{num(100 * get(s, m, 'ce2', 'iid', 'mean_estimate'), 2)} / "
                     f"{num(100 * get(s, m, 'ce2', 'cluster', 'mean_estimate'), 2)}",
                     f"{num(get(s, m, 'ce2', 'iid', 'coverage'), 1)} / {num(get(s, m, 'ce2', 'cluster', 'coverage'), 1)}",
                     f"{num(get(s, m, 'ce2', 'iid', 'reject'), 1)} / {num(get(s, m, 'ce2', 'cluster', 'reject'), 1)}"])
    return _md_table(["Model", "CE₂, points", "ECE₁₅, mean (truth)", "CE₂ estimate, mean (independent / problems)",
                      "CE₂ interval coverage (independent / problems)", "Spiegelhalter rejects, % (independent / "
                      "problems)"], ["---"] + ["---:"] * 5, rows)


def table_design(s: pd.DataFrame) -> str:
    rows = []
    for m in ("steady", "brittle", "invariant"):
        sizes = sorted({(r.n_items, r.n_samples) for r in s[s.profile == m].itertuples()})
        for I, R in sizes:
            sz = (I, R)
            rows.append([LABEL[m], f"{I:,}", str(R), f"{I * R * 7:,}",
                         num(100 * get(s, m, "acc", "cluster", "emp_se", sz), 2),
                         num(100 * get(s, m, "phi", "unbiased", "emp_se", sz), 3),
                         num(get(s, m, "phi", "unbiased", "coverage", sz), 1),
                         num(get(s, m, "h", "unbiased", "reject", sz), 1)])
    return _md_table(["Model", "Problems", "Samples per prompt", "Responses", "Accuracy: empirical SE, points",
                      "φ: empirical SE, points", "φ coverage", "Test of h rejects, %"],
                     ["---", "---:", "---:", "---:", "---:", "---:", "---:", "---:"], rows)


def table_glmm(s: pd.DataFrame) -> str:
    rows = []
    for m in MODELS:
        g = s[(s.profile == m) & s.quantity.str.startswith("gamma_") & (s.estimator == "glmm")
              & (s.n_items == MAIN[0]) & (s.n_samples == MAIN[1])]
        rows.append([LABEL[m], num(get(s, m, "sigma_u", "glmm", "truth"), 2),
                     num(get(s, m, "sigma_u", "glmm", "mean_estimate"), 3),
                     f"{signed(get(s, m, 'sigma_u', 'glmm', 'bias'), 3)} ({num(get(s, m, 'sigma_u', 'glmm', 'bias_se'), 3)})",
                     f"{num(get(s, m, 'sigma_u', 'glmm', 'se_ratio'), 2)} / "
                     f"{num(get(s, m, 'sigma_u', 'glmm_robust', 'se_ratio'), 2)}",
                     f"{num(get(s, m, 'sigma_u', 'glmm', 'coverage'), 1)} / "
                     f"{num(get(s, m, 'sigma_u', 'glmm_robust', 'coverage'), 1)}",
                     f"{signed(get(s, m, 'sigma_b', 'glmm', 'bias'), 3)}",
                     num(get(s, m, "sigma_b", "glmm", "coverage"), 1),
                     f"{num(g.coverage.min(), 1)}–{num(g.coverage.max(), 1)}"])
    return _md_table(["Model", "σ_u", "Mean estimate", "Bias (MC SE)", "SE ratio (model / sandwich)",
                      "Coverage (model / sandwich)", "σ_b bias", "σ_b coverage", "γ coverage, range over 5"],
                     ["---"] + ["---:"] * 8, rows)


def paper_values() -> dict:
    v = site_values()
    s, key, meta, truth, demo, stats = load()
    v.update({"table_profiles_md": table_profiles(truth), "table_accuracy_md": table_accuracy(s),
              "table_sensitivity_md": table_sensitivity(s), "table_calibration_md": table_calibration(s),
              "table_design_md": table_design(s), "table_glmm_md": table_glmm(s)})
    return v


README_RESULTS = """Six simulated models, five of them with the same {{ta_steady}}% accuracy; {{reps}} simulated benchmark runs of 1,000 problems × 7 versions × 4 samples each:

| Simulated model | Excess flip rate φ (truth) | One-sample flip rate | Test of hidden sensitivity rejects | Calibration error CE₂ (truth) | Accuracy-interval coverage: responses independent / problems as unit |
|---|---:|---:|---:|---:|---:|
| Steady | {{tr_phi_unbiased_steady}}% | {{est_phi_naive_flip_steady}}% | {{rej_h_unbiased_steady}}% | {{tce2_steady}} | {{cov0_acc_all_naive_steady}}% / {{cov0_acc_all_cluster_steady}}% |
| Brittle | {{tr_phi_unbiased_brittle}}% | {{est_phi_naive_flip_brittle}}% | {{rej_h_unbiased_brittle}}% | {{tce2_brittle}} | {{cov0_acc_all_naive_brittle}}% / {{cov0_acc_all_cluster_brittle}}% |
| Erratic | {{tr_phi_unbiased_erratic}}% | {{est_phi_naive_flip_erratic}}% | {{rej_h_unbiased_erratic}}% | {{tce2_erratic}} | {{cov0_acc_all_naive_erratic}}% / {{cov0_acc_all_cluster_erratic}}% |
| Overconfident | {{tr_phi_unbiased_overconfident}}% | {{est_phi_naive_flip_overconfident}}% | {{rej_h_unbiased_overconfident}}% | {{tce2_overconfident}} | {{cov0_acc_all_naive_overconfident}}% / {{cov0_acc_all_cluster_overconfident}}% |
| Strong but brittle ({{ta_strong}}% accuracy) | {{tr_phi_unbiased_strong}}% | {{est_phi_naive_flip_strong}}% | {{rej_h_unbiased_strong}}% | {{tce2_strong}} | {{cov0_acc_all_naive_strong}}% / {{cov0_acc_all_cluster_strong}}% |
| Rare large flips | {{tr_phi_unbiased_spiky}}% | {{est_phi_naive_flip_spiky}}% | {{rej_h_unbiased_spiky}}% | {{tce2_spiky}} | {{cov0_acc_all_naive_spiky}}% / {{cov0_acc_all_cluster_spiky}}% |

* **Null check.** For a model whose wordings are exchangeable, the test of hidden sensitivity rejected {{rej_h_unbiased_invariant}}% of the time with 1,000 problems × 4 samples and {{rej_h_unbiased_invariant_200x2}}% with 200 × 2 (nominal 5%).
* **Calibration.** For the calibrated steady model, Spiegelhalter's test with an independent-response variance rejected in {{rej_ce2_iid_steady}}% of runs; with a problem-clustered variance, {{rej_ce2_cluster_steady}}%. For the miscalibrated models, bootstrap intervals for CE₂ that resample responses covered {{covce2iid_lo}}–{{covce2iid_hi}}%; resampling problems, {{covce2cl_lo}}–{{covce2cl_hi}}%.
* **Mixed model.** The logit-scale wording sensitivity σ_u was recovered with coverage {{covsu_lo}}–{{covsu_hi}}% where the model is correctly specified. When sensitivity comes in rare large jumps, the normal model reported {{est_sigma_u_glmm_spiky}} against a true standard deviation of {{tr_sigma_u_glmm_spiky}} (coverage {{cov0_sigma_u_glmm_spiky}}%), while φ stayed unbiased.

No real language model was evaluated: every number comes from simulated models whose true behaviour is known."""

README_RUNTIME = ("The full study ({{replicates_total}} simulated benchmark runs, each scored with every estimator, "
                  "{{boot}} bootstrap resamples for calibration, and the mixed model in {{glmm_reps}} runs per model) "
                  "used {{cpu_hours}} CPU hours, {{wall_hours}} hours of wall time on {{workers}} worker processes.")


def fill_readme(values: dict) -> None:
    path = ROOT / "README.md"
    text = path.read_text(encoding="utf-8")
    for name, block in (("key-results", README_RESULTS), ("runtime", README_RUNTIME)):
        body = fill(block, values)
        sep = "\n" if name == "key-results" else ""
        pattern = re.compile(rf"(<!-- {name}:start -->).*?(<!-- {name}:end -->)", re.S)
        if not pattern.search(text):
            raise SystemExit(f"README.md is missing the {name} markers")
        text = pattern.sub(lambda m: m.group(1) + sep + body + sep + m.group(2), text, count=1)
    path.write_text(text, encoding="utf-8", newline="\n")


def main() -> None:
    src = (ROOT / "paper" / "paper.template.md").read_text(encoding="utf-8")
    values = paper_values()
    fill_readme(values)
    out = fill(src, values)
    left = re.findall(r"\{\{\w+\}\}|@@\w+@@|\[\[CHECK[^\]]*\]\]", out)
    if left and "--draft" not in sys.argv:
        raise SystemExit(f"unfilled placeholders or unchecked claims: {sorted(set(left))}")
    banner = ("<!-- Generated by experiments/build_paper.py from paper/paper.template.md and results/. "
              "Edit the template, not this file. -->\n")
    out = re.sub(r"\A(---\n.*?\n---\n)", lambda m: m.group(1) + banner, out, flags=re.S)
    (ROOT / "paper" / "paper.md").write_text(out, encoding="utf-8", newline="\n")
    print("paper/paper.md written,", len(out.split()), "words", "(draft: markers left)" if left else "")


if __name__ == "__main__":
    main()
