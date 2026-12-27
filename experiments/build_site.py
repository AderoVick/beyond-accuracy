"""Build the GitHub Pages site in docs/ from the study's outputs.

    python experiments/build_site.py            # site and docs/paper.pdf
    python experiments/build_site.py --no-pdf   # site only

Reads results/ (run_study.py, summarize.py and export_demo.py write it), figures/ (make_figures.py),
benchmark/, paper/paper.md and the templates in site/, and writes docs/. Every number on the overview and
brief pages is filled in from results/, so they cannot drift from the study. Requires the optional
``markdown`` package (``pip install -e ".[site]"``). The PDF is printed by experiments/build_pdf.py
with Edge or Chrome.
"""
from __future__ import annotations

import html
import json
import math
import re
import shutil
import sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DOCS = ROOT / "docs"
SITE = ROOT / "site"
NAME = "beyond-accuracy"
BASE_URL = f"https://aderovick.github.io/{NAME}/"
REPO_URL = f"https://github.com/AderoVick/{NAME}"
PAPER_DESCRIPTION = (
    "An open benchmark of paired problems tests how wording changes, repeated sampling and "
    "confidence reveal reasoning failures in simulated language models."
)
PAPER_TITLE = ("Beyond accuracy: a statistical framework for detecting hidden reasoning failures in large "
               "language models")
DATE_ISO, DATE_TEXT = "2026-12-26", "26 December 2026"
sys.path.insert(0, str(ROOT / "src"))

from flipaudit.bench import REWORDINGS  # noqa: E402
from flipaudit.simulate import MODELS, PROFILES, PROFILES_RAW  # noqa: E402

MINUS = "\u2212"
MAIN = (1000, 4)
LABEL = {p.name: p.label for p in PROFILES_RAW}
# quantities on the probability scale, shown in percent, and how many decimals each needs
PCT1 = {"acc", "acc_all", "kappa", "pass_k", "stale", "acc_changed"} | {f"acc_level{i}" for i in range(1, 6)}
PCT2 = {"phi", "h", "delta", "ece", "ce2"} | {f"{a}_{v}" for a in ("phi", "delta") for v in REWORDINGS}
LOGIT = {"sigma_u", "sigma_b"} | {f"gamma_{v}" for v in REWORDINGS}


def _bad(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))


def num(x: float, digits: int = 1) -> str:
    return "–" if _bad(x) else f"{x:.{digits}f}".replace("-", MINUS)


def signed(x: float, digits: int = 1) -> str:
    if _bad(x):
        return "–"
    s = f"{x:+.{digits}f}"
    return s.replace("-", MINUS) if float(s) != 0 else s[1:]


def big(x: float) -> str:
    return "–" if _bad(x) else f"{x:,.0f}".replace("-", MINUS)


def fill(template: str, values: dict) -> str:
    def sub(m):
        key = m.group(1)
        if key not in values:
            raise KeyError(f"template placeholder {{{{{key}}}}} has no value")
        return str(values[key])

    return re.sub(r"\{\{(\w+)\}\}", sub, template)


def protect_math(text: str):
    store = []

    def keep(m):
        store.append(m.group(0))
        return f"@@MATH{len(store) - 1}@@"

    text = re.sub(r"\$\$.+?\$\$", keep, text, flags=re.S)
    text = re.sub(r"(?<![\\$])\$(?!\s)([^$\n]+?)(?<!\s)\$", keep, text)
    return text, store


def restore_math(text: str, store) -> str:
    def put(m):
        s = store[int(m.group(1))]
        if s.startswith("$$"):
            return "\\[" + html.escape(s[2:-2], quote=False) + "\\]"
        return "\\(" + html.escape(s[1:-1], quote=False) + "\\)"

    return re.sub(r"@@MATH(\d+)@@", put, text)


def render_paper() -> str:
    import markdown

    src = (ROOT / "paper" / "paper.md").read_text(encoding="utf-8")
    src = re.sub(r"\A---\n.*?\n---\n", "", src, flags=re.S)
    src = re.sub(r"\A<!--.*?-->\n", "", src, flags=re.S)
    src = src.replace("](../figures/", "](figures/")
    body, store = protect_math(src)
    out = markdown.markdown(body, extensions=["tables", "fenced_code", "toc", "sane_lists"])
    out = restore_math(out, store)
    out = re.sub(r'<p>(<img [^>]*>)</p>\s*<p><em>(Figure [^<]*)</em></p>',
                 r'<figure class="paper-figure">\1<figcaption>\2</figcaption></figure>', out)
    return out


def load():
    s = pd.read_csv(RESULTS / "summary.csv")
    key = json.loads((RESULTS / "key_numbers.json").read_text(encoding="utf-8"))
    meta = json.loads((RESULTS / "run_meta.json").read_text(encoding="utf-8"))
    truth = json.loads((RESULTS / "truth.json").read_text(encoding="utf-8"))["truth"]
    demo = json.loads((RESULTS / "demo.json").read_text(encoding="utf-8"))
    stats = json.loads((ROOT / "benchmark" / "stats.json").read_text(encoding="utf-8"))
    return s, key, meta, truth, demo, stats


def scale(q: str) -> tuple[float, int]:
    """Multiplier and decimals for a quantity: percent for probabilities, raw for the logit-scale parameters."""
    if q in PCT1:
        return 100, 1
    if q in PCT2:
        return 100, 2
    return 1, 2


def row_values(s: pd.DataFrame) -> dict:
    """tr_phi_unbiased_steady, cov_acc_naive_brittle, rej_h_unbiased_invariant_200x2, ... for every summary row."""
    v = {}
    for r in s.itertuples():
        size = "" if (r.n_items, r.n_samples) == MAIN else f"_{r.n_items}x{r.n_samples}"
        sfx = f"_{r.quantity}_{r.estimator}_{r.profile}{size}"
        m, d = scale(r.quantity)
        if r.estimator == "naive_flip":
            d = 1
        v["tr" + sfx] = num(m * r.truth, d)
        v["est" + sfx] = num(m * r.mean_estimate, d)
        v["b" + sfx] = signed(m * r.bias, d + 1)
        v["babs" + sfx] = num(abs(m * r.bias), d + 1)
        v["bse" + sfx] = num(m * r.bias_se, d + 1)
        v["esd" + sfx] = num(m * r.emp_se, d + 1)
        v["ser" + sfx] = num(r.se_ratio, 2)
        v["cov" + sfx] = num(r.coverage, 1)
        v["cov0" + sfx] = num(r.coverage, 0)
        v["covse" + sfx] = num(r.coverage_se, 1)
        v["rej" + sfx] = num(r.reject, 1)
        v["ex0" + sfx] = num(r.excl0, 1)
        v["wid" + sfx] = num(m * r.width, d + 1)
        if r.truth and not _bad(r.truth):
            v["relb" + sfx] = signed(100 * r.bias / r.truth, 0)
    return v


def main_rows(s: pd.DataFrame) -> pd.DataFrame:
    return s[(s.n_items == MAIN[0]) & (s.n_samples == MAIN[1])]


def get(s, profile, q, e, col, size=MAIN):
    r = s[(s.profile == profile) & (s.quantity == q) & (s.estimator == e) & (s.n_items == size[0])
          & (s.n_samples == size[1])]
    return float(r[col].iloc[0])


def main_table(s: pd.DataFrame) -> str:
    """For each model: true values, and the estimators' coverage, on the main design."""
    rows = []
    for m in MODELS:
        cov_naive = get(s, m, "acc_all", "naive", "coverage")
        cov_cl = get(s, m, "acc_all", "cluster", "coverage")
        cells = [f'{num(100 * get(s, m, "acc", "cluster", "truth"), 1)}%',
                 f'{num(100 * get(s, m, "phi", "unbiased", "truth"), 2)}',
                 f'{num(100 * get(s, m, "phi", "naive_flip", "mean_estimate"), 1)}',
                 f'{num(get(s, m, "h", "unbiased", "reject"), 0)}%',
                 f'{num(100 * get(s, m, "ce2", "cluster", "truth"), 1)}',
                 f'<span class="lowcov">{num(cov_naive, 0)}%</span>' if cov_naive < 90 else f"{num(cov_naive, 0)}%",
                 f"{num(cov_cl, 0)}%"]
        rows.append(f'<tr><th scope="row">{html.escape(LABEL[m])}</th>'
                    + "".join(f'<td class="num">{c}</td>' for c in cells) + "</tr>")
    head = ("<tr><th>Simulated model</th><th class=\"num\">Accuracy</th><th class=\"num\">Excess flip rate φ, "
            "points</th><th class=\"num\">One-sample flip rate, %</th><th class=\"num\">Hidden-sensitivity test "
            "rejects</th><th class=\"num\">Calibration error CE₂, points</th><th class=\"num\">Coverage, "
            "responses independent</th><th class=\"num\">Coverage, problems as unit</th></tr>")
    return ('<div class="table-scroll"><table class="results"><thead>' + head + "</thead><tbody>" + "".join(rows)
            + "</tbody></table></div>"
            '<p class="sans" style="color:var(--ink-2);font-size:.84rem">True values, except the one-sample flip '
            "rate (mean over runs) and the test's rejection rate. Coverage is for 95% intervals for accuracy over "
            "all six wordings, in red when below 90%. Each row: 1,000 simulated runs of 1,000 problems × 7 versions "
            "× 4 samples.</p>")


def site_values() -> dict:
    s, key, meta, truth, demo, stats = load()
    v = {"base_url": BASE_URL, "repo_url": REPO_URL, "paper_title": PAPER_TITLE, "date_iso": DATE_ISO,
         "date_slash": DATE_ISO.replace("-", "/"), "date_text": DATE_TEXT, "table_main": main_table(s)}
    v["paper_doi"] = json.loads((ROOT / "project.json").read_text(encoding="utf-8"))["paperDoi"]
    v["citation_bib"] = html.escape((ROOT / "CITATION.bib").read_text(encoding="utf-8").strip())
    v.update(row_values(s))
    # run sizes and computing
    v.update({"reps": big(key["reps"]), "design_reps": key["design_reps"], "glmm_reps": key["glmm_reps"],
              "replicates_total": big(key["replicates"]), "boot": key["boot"], "truth_n": big(key["truth_n"]),
              "workers": key["workers"], "cpu_hours": num(key["cpu_hours"], 1),
              "wall_hours": num(meta["wall_seconds"] / 3600, 1),
              "secs_moment": num(key["seconds_moment"], 3), "secs_cal": num(key["seconds_calibration"], 1),
              "secs_glmm": num(key["seconds_glmm"], 0), "glmm_iter": f"{key['glmm_iterations']:.0f}",
              "n_models": len(MODELS), "n_profiles": len(PROFILES_RAW)})
    # the benchmark
    w = stats["words_all"]
    v.update({"bench_problems": big(stats["problems"]), "bench_prompts": big(stats["prompts"]),
              "lite_problems": big(stats["lite_problems"]), "lite_prompts": big(stats["lite_prompts"]),
              "words_min": w["min"], "words_mean": num(w["mean"], 1), "words_max": w["max"],
              "n_integer": big(stats["answer_types"]["integer"]), "n_name": big(stats["answer_types"]["name"]),
              "n_time": big(stats["answer_types"]["time"]), "example_n": big(stats["example_responses"]),
              "validation_failures": stats["validation"]["failures"], "seed": stats["seed"],
              "sha_full": stats["sha256"]["flipaudit-v1.jsonl"]})
    # the simulated models
    for p in PROFILES_RAW:
        t, tp = truth[p.name], PROFILES[p.name]
        n = p.name
        v.update({f"theta_{n}": num(tp.theta, 2), f"sb_{n}": num(p.sigma_b, 1), f"su_{n}": num(tp.u_sd, 2),
                  f"stale_{n}": num(100 * p.stale, 0), f"ta_{n}": num(100 * t["acc"], 1),
                  f"tpass4_{n}": num(100 * t["pass_4"], 1), f"tpow4_{n}": num(100 * t["acc_pow_4"], 1),
                  f"tphi_{n}": num(100 * t["phi_avg"], 2), f"th_{n}": num(100 * t["h_avg"], 2),
                  f"tdelta_{n}": signed(100 * t["delta_avg"], 2), f"tkappa_{n}": num(100 * t["kappa"], 1),
                  f"tce2_{n}": num(100 * t["ce2"], 1), f"tece_{n}": num(100 * t["ece15"], 2)})
    pr = PROFILES["spiky"]
    v.update({"spike_p": num(100 * pr.spike_p, 0), "spike_sd": num(pr.spike_sd, 1), "spike_base": num(pr.sigma_u, 2)})
    v["phi_ratio_bs"] = num(truth["brittle"]["phi_avg"] / truth["strong"]["phi_avg"], 1)
    # interval width ratios: cluster over naive, accuracy over all six wordings
    ratios = [get(s, m, "acc_all", "cluster", "width") / get(s, m, "acc_all", "naive", "width") for m in MODELS]
    v["wratio_lo"], v["wratio_hi"] = num(min(ratios), 1), num(max(ratios), 1)
    covs = [get(s, m, "acc_all", "naive", "coverage") for m in MODELS]
    v["covnaive_all_lo"], v["covnaive_all_hi"] = num(min(covs), 0), num(max(covs), 0)
    covs = [get(s, m, "acc", "naive", "coverage") for m in MODELS]
    v["covnaive_acc_lo"], v["covnaive_acc_hi"] = num(min(covs), 0), num(max(covs), 0)
    covs = [get(s, m, "acc", "cluster", "coverage") for m in MODELS] + \
           [get(s, m, "acc_all", "cluster", "coverage") for m in MODELS if m != "erratic"]
    v["covcl_lo"], v["covcl_hi"] = num(min(covs), 1), num(max(covs), 1)
    covs = [get(s, m, "acc_all", "cluster", "coverage") for m in MODELS]
    v["covcl_all_lo"], v["covcl_all_hi"] = num(min(covs), 1), num(max(covs), 1)
    covs = [get(s, m, "phi", "unbiased", "coverage") for m in MODELS]
    v["covphi_lo"], v["covphi_hi"] = num(min(covs), 1), num(max(covs), 1)
    covs = [get(s, m, "ce2", "iid", "coverage") for m in MODELS if m != "steady"]
    v["covce2iid_lo"], v["covce2iid_hi"] = num(min(covs), 0), num(max(covs), 0)
    covs = [get(s, m, "ce2", "cluster", "coverage") for m in MODELS if m != "steady"]
    v["covce2cl_lo"], v["covce2cl_hi"] = num(min(covs), 1), num(max(covs), 1)
    ok = [m for m in MODELS if m != "spiky"]
    covs = [get(s, m, "sigma_u", "glmm", "coverage") for m in ok]
    v["covsu_lo"], v["covsu_hi"] = num(min(covs), 1), num(max(covs), 1)
    covs = [get(s, m, "sigma_b", "glmm", "coverage") for m in MODELS]
    v["covsb_lo"], v["covsb_hi"] = num(min(covs), 1), num(max(covs), 1)
    g = s[s.quantity.str.startswith("gamma_") & (s.estimator == "glmm")]
    v["covg_lo"], v["covg_hi"] = num(g.coverage.min(), 1), num(g.coverage.max(), 1)
    sers = [get(s, m, q, "glmm", "se_ratio") for m in ok for q in ("sigma_u", "sigma_b")]
    v["sersig_lo"], v["sersig_hi"] = num(min(sers), 2), num(max(sers), 2)
    kb = [get(s, m, "kappa", "plugin", "bias") / get(s, m, "kappa", "plugin", "truth") for m in MODELS]
    v["kappa_plug_rel"] = num(100 * abs(sum(kb) / len(kb)), 0)
    # the example responses, scored by the package
    c = demo["check"]
    a, av, cal = c["accuracy"], c["sensitivity"]["average"], c["calibration"]
    v.update({"ex_acc": num(100 * a["acc"]["est"], 1), "ex_acc_lo": num(100 * a["acc"]["lo"], 1),
              "ex_acc_hi": num(100 * a["acc"]["hi"], 1), "ex_phi": num(100 * av["phi"]["est"], 2),
              "ex_phi_lo": num(100 * av["phi"]["lo"], 2), "ex_phi_hi": num(100 * av["phi"]["hi"], 2),
              "ex_naive": num(100 * av["naive_flip"]["est"], 1), "ex_h_p": f"{av['h']['p']:.1g}",
              "ex_su": num(demo["glmm"]["sigma_u"]["est"], 2), "ex_su_lo": num(demo["glmm"]["sigma_u"]["lo_robust"], 2),
              "ex_su_hi": num(demo["glmm"]["sigma_u"]["hi_robust"], 2), "ex_ce2": num(100 * cal["ce2"], 1),
              "ex_secs": num(demo["seconds_report"], 2), "ex_glmm_secs": num(demo["glmm"]["seconds"], 1)})
    # headline tiles
    v["tile_1"] = f"{v['est_phi_naive_flip_steady']}%"
    v["tile_1_text"] = ("one-sample flip rate for the steady model. Its true excess flip rate after accounting "
                        f"for sampling noise is {v['tr_phi_unbiased_steady']}%")
    v["tile_2"] = f"{v['cov0_acc_all_naive_steady']}%"
    v["tile_2_text"] = ("coverage of ‘95%’ intervals for accuracy when every response is treated as independent "
                        f"(problems as the unit: {v['cov0_acc_all_cluster_steady']}%)")
    v["tile_3"] = f"{v['rej_ce2_iid_steady']}%"
    v["tile_3_text"] = ("of runs in which the usual calibration test calls a calibrated model miscalibrated "
                        f"({v['rej_ce2_cluster_steady']}% with problems as the unit)")
    v["og_description"] = (f"Five simulated models with the same {v['ta_steady']}% accuracy and very different "
                           "reasoning: an open benchmark of twin problems, estimators with problem-level error bars, "
                           f"and a {v['replicates_total']}-run simulation study that checks them against the truth.")
    return v


def write_zip() -> None:
    with ZipFile(DOCS / "source.zip", "w", compression=ZIP_DEFLATED, compresslevel=6) as z:
        for folder in ("paper", "experiments", "results", "site", "figures", "src", "tests", "benchmark", ".github"):
            for f in sorted((ROOT / folder).rglob("*")):
                if (f.is_file() and not set(f.parts) & {"__pycache__", ".pytest_cache"} and ".partial." not in f.name
                        and f.suffix in {".py", ".txt", ".html", ".js", ".css", ".png", ".md", ".json", ".gz", ".csv",
                                         ".jsonl", ".yml"}):
                    z.write(f, f"{NAME}/" + f.relative_to(ROOT).as_posix())
        for name in ("pyproject.toml", "LICENSE", "README.md", "CITATION.cff", "CITATION.bib", "project.json",
                     ".gitignore"):
            z.write(ROOT / name, f"{NAME}/" + name)


def main() -> None:
    draft = "--draft" in sys.argv
    values = site_values()
    for frag in sorted((SITE / "fragments").glob("*.html")):
        values[frag.stem + "_html"] = fill(frag.read_text(encoding="utf-8"), values)

    (DOCS / "assets").mkdir(parents=True, exist_ok=True)
    shutil.copytree(ROOT / "figures", DOCS / "figures", dirs_exist_ok=True)
    for f in (SITE / "assets").iterdir():
        shutil.copy(f, DOCS / "assets" / f.name)
    shutil.copy(ROOT / "CITATION.bib", DOCS / "citation.bib")
    shutil.copy(RESULTS / "summary.csv", DOCS / "assets" / "summary.csv")
    shutil.copy(RESULTS / "demo.json", DOCS / "assets" / "demo.json")
    for name in ("flipaudit-v1.jsonl", "flipaudit-v1-lite.jsonl", "example-responses-lite.jsonl", "DATASHEET.md"):
        shutil.copy(ROOT / "benchmark" / name, DOCS / "assets" / name)
    (DOCS / ".nojekyll").write_text("", encoding="utf-8")

    def checked(page: str, name: str) -> None:
        marks = sorted(set(re.findall(r"\[\[CHECK[^\]]*\]\]", page)))
        if marks and not draft:
            raise SystemExit(f"{name}: claims still marked for checking: {', '.join(marks)}")

    for name in ("index", "brief"):
        page = fill((SITE / f"{name}.template.html").read_text(encoding="utf-8"), values)
        checked(page, f"site/{name}")
        if name == "index":
            data = (DOCS / "assets" / "demo.json").read_text(encoding="utf-8").replace("<", r"\u003c")
            page = page.replace('<script src="assets/demo.js">',
                                f'<script type="application/json" id="fa-demo">{data}</script>\n'
                                '<script src="assets/demo.js">')
        (DOCS / f"{name}.html").write_text(page, encoding="utf-8", newline="\n")

    paper_html = render_paper()
    left = re.findall(r"\{\{\w+\}\}", paper_html)
    if left:
        raise SystemExit(f"paper/paper.md still has unfilled placeholders: {sorted(set(left))}")
    checked(paper_html, "paper/paper.md")
    values_paper = dict(values, paper_body=paper_html, paper_description=html.escape(PAPER_DESCRIPTION, quote=True))
    paper = fill((SITE / "paper.template.html").read_text(encoding="utf-8"), values_paper)
    (DOCS / "paper.html").write_text(paper, encoding="utf-8", newline="\n")
    write_zip()
    print("site written to", DOCS)
    if "--no-pdf" not in sys.argv:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from build_pdf import print_pdf

        print("PDF written to", print_pdf(DOCS / "paper.html", DOCS / "paper.pdf"))


if __name__ == "__main__":
    main()
