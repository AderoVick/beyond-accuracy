"""Figures for the paper and website, from results/ (run_study.py and summarize.py write it).

    python experiments/make_figures.py

fig1_profiles.png      what accuracy does not show: six simulated models on five measures
fig2_flip_rates.png    what a one-sample flip rate is made of
fig3_inference.png     intervals that treat responses as independent, against problem-clustered ones
fig4_design.png        how precision and power depend on the number of problems and samples
fig5_logit_scale.png   the mixed model's sensitivity, and why the excess flip rate falls as accuracy rises
"""
from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS, FIGURES = ROOT / "results", ROOT / "figures"
sys.path.insert(0, str(ROOT / "src"))

from flipaudit.simulate import MODELS, PROFILES, draw_items  # noqa: E402

INK, INK2, GREY, LIGHT = "#222222", "#555555", "#8a8a8a", "#d9d9d9"
# Okabe-Ito colours (colour-blind safe), each model with its own marker as well
STYLE = {
    "steady": ("#0072B2", "o"),
    "brittle": ("#D55E00", "D"),
    "erratic": ("#E69F00", "^"),
    "overconfident": ("#CC79A7", "s"),
    "strong": ("#009E73", "v"),
    "spiky": ("#56B4E9", "P"),
}
LABEL = {m: PROFILES[m].label for m in MODELS}


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "axes.grid": True, "grid.color": "#e8e8e8", "grid.linewidth": 0.8, "axes.axisbelow": True,
        "savefig.dpi": 160, "figure.dpi": 100, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.titlelocation": "left",
    })


def save(fig, name):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / name, bbox_inches=None)
    plt.close(fig)


def load():
    s = pd.read_csv(RESULTS / "summary.csv")
    raw = pd.read_csv(RESULTS / "raw.csv.gz")
    return s, raw[raw.quantity != "_seconds"]


def main_rows(df):
    return df[(df.n_items == 1000) & (df.n_samples == 4)]


def fig1_profiles(s, raw):
    """Truth and the middle 95% of estimates, for five measures and six models."""
    panels = [("acc", "cluster", "Accuracy, original wording", 100, "%"),
              ("phi", "unbiased", "Excess flip rate φ", 100, "%"),
              ("kappa", "unbiased", "Two samples disagree, κ", 100, "%"),
              ("ce2", "cluster", "Calibration error, CE₂", 100, "points"),
              ("stale", "cluster", "Stale answers, edited twin", 100, "%")]
    fig, axes = plt.subplots(1, len(panels), figsize=(15, 4.9), sharey=True)
    fig.subplots_adjust(left=0.13, right=0.985, top=0.80, bottom=0.14, wspace=0.12)
    r, s1 = main_rows(raw), main_rows(s)
    ys = np.arange(len(MODELS))[::-1]
    for ax, (q, e, title, scale, unit) in zip(axes, panels):
        for y, m in zip(ys, MODELS):
            col, mk = STYLE[m]
            v = scale * r[(r.profile == m) & (r.quantity == q) & (r.estimator == e)].estimate
            lo, hi = np.quantile(v, [0.025, 0.975])
            ax.plot([lo, hi], [y, y], color=col, lw=4, alpha=0.35, solid_capstyle="round")
            t = scale * float(s1[(s1.profile == m) & (s1.quantity == q) & (s1.estimator == e)].truth.iloc[0])
            ax.plot(t, y, mk, color=col, ms=8, mec="white", mew=1.2, zorder=3)
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel(unit)
        ax.grid(axis="y", visible=False)
        lo = min(0, ax.get_xlim()[0])
        ax.set_xlim(lo, ax.get_xlim()[1] * 1.05)
    axes[0].set_yticks(ys, [LABEL[m] for m in MODELS])
    fig.suptitle("Five models with 75% accuracy and one with 92%: what accuracy does not show", x=0.013, ha="left",
                 fontsize=13, fontweight="bold")
    fig.text(0.013, 0.885, "Marker: the true value. Bar: the middle 95% of estimates from 1,000 simulated benchmark "
             "runs of 1,000 problems × 7 versions × 4 samples.", fontsize=9.5, color=INK2)
    save(fig, "fig1_profiles.png")


def fig2_flip_rates(s):
    """A one-sample flip rate = excess flip rate (rewording) + disagreement between samples of one prompt."""
    s1 = main_rows(s)
    fig, ax = plt.subplots(figsize=(12, 4.9))
    fig.subplots_adjust(left=0.15, right=0.97, top=0.80, bottom=0.14)
    ys = np.arange(len(MODELS))[::-1]
    for y, m in zip(ys, MODELS):
        col, mk = STYLE[m]
        g = s1[s1.profile == m]
        phi = 100 * float(g[(g.quantity == "phi") & (g.estimator == "unbiased")].truth.iloc[0])
        naive = 100 * float(g[(g.quantity == "phi") & (g.estimator == "naive_flip")].mean_estimate.iloc[0])
        ax.barh(y, phi, color=col, height=0.62, edgecolor="white", linewidth=2)
        ax.barh(y, naive - phi, left=phi, color=LIGHT, height=0.62, edgecolor="white", linewidth=2)
        ax.text(naive + 0.4, y, f"{naive:.1f}% flip, of which {phi:.1f} points from rewording",
                va="center", fontsize=9.3, color=INK)
    ax.set_yticks(ys, [LABEL[m] for m in MODELS])
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, 52)
    ax.set_xlabel("share of problems answered correctly in one version and wrongly in the other (%), one sample each")
    fig.suptitle("A flip rate from one sample per version is mostly sampling noise", x=0.013, ha="left",
                 fontsize=13, fontweight="bold")
    fig.text(0.013, 0.885, "Coloured: the excess flip rate φ that rewording causes. Grey: the disagreement two samples "
             "of the same prompt would show anyway (the mean of κ over the two versions).", fontsize=9.5, color=INK2)
    save(fig, "fig2_flip_rates.png")


def fig3_inference(s):
    """Coverage of intervals built as if responses were independent, against problem-clustered ones."""
    s1 = main_rows(s)
    rows = [("acc", "Accuracy, original wording"), ("acc_all", "Accuracy, all six wordings"),
            ("ce2", "Calibration error CE₂ (bootstrap)")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.6, 1], "wspace": 0.38})
    fig.subplots_adjust(left=0.2, right=0.97, top=0.80, bottom=0.13)
    ax = axes[0]
    labels, y = [], 0
    for q, lab in rows:
        for m in MODELS:
            g = s1[(s1.profile == m) & (s1.quantity == q)]
            if q == "ce2" and m == "steady":
                continue            # truth 0 is on the boundary; shown on the right
            naive = g[g.estimator.isin(["naive", "iid"])].coverage.iloc[0]
            clus = g[g.estimator == "cluster"].coverage.iloc[0]
            col, mk = STYLE[m]
            ax.plot([naive, clus], [y, y], color=LIGHT, lw=2, zorder=1)
            ax.plot(naive, y, mk, color=col, ms=7, mfc="white", mew=1.4, zorder=2)
            ax.plot(clus, y, mk, color=col, ms=7, zorder=3)
            labels.append((y, LABEL[m]))
            y -= 1
        y -= 1.0
    ax.axvline(95, color=INK, lw=1, ls=(0, (4, 3)))
    ax.set_yticks([a for a, _ in labels], [b for _, b in labels], fontsize=8.8)
    ax.set_xlim(40, 100)
    ax.set_ylim(labels[-1][0] - 0.7, labels[0][0] + 1.5)
    ax.set_xlabel("coverage of nominal 95% intervals (%)")
    ax.set_title("Hollow: responses treated as independent. Filled: problems as the unit.", fontsize=10)
    ax.grid(axis="y", visible=False)
    for yy, txt in ((labels[0][0] + 0.95, "Accuracy, original wording"), (labels[6][0] + 0.95, "Accuracy, all six wordings"),
                    (labels[12][0] + 0.95, "Calibration error CE₂ (bootstrap intervals)")):
        ax.text(40.5, yy, txt, fontsize=9, color=INK, va="center", fontweight="bold")
    ax2 = axes[1]
    g = s1[s1.profile == "steady"]
    items = [("Spiegelhalter's test rejects", "ce2", "reject"), ("CE₂ interval excludes 0", "ce2", "excl0")]
    yy = [1, 0]
    for (lab, q, col_), y0 in zip(items, yy):
        ax2.text(1, y0 + 0.3, lab, fontsize=9.5, color=INK, fontweight="bold")
        for est, face in (("iid", "white"), ("cluster", STYLE["steady"][0])):
            v = float(g[(g.quantity == q) & (g.estimator == est)][col_].iloc[0])
            ax2.plot(v, y0, "o", color=STYLE["steady"][0], mfc=face, ms=9, mew=1.5)
            ax2.text(v + 3, y0 - 0.02, f"{v:.0f}%", ha="left", va="center", fontsize=9, color=INK)
    ax2.axvline(5, color=INK, lw=1, ls=(0, (4, 3)))
    ax2.text(6, -0.5, "nominal 5%", fontsize=9, color=INK2)
    ax2.set_yticks([])
    ax2.set_ylim(-0.65, 1.6)
    ax2.set_xlim(0, 110)
    ax2.set_xlabel("false alarms for a calibrated model (%)")
    ax2.set_title("The steady model is calibrated", fontsize=10)
    ax2.grid(axis="y", visible=False)
    fig.suptitle("Treating responses as independent overstates what 1,000 problems can show", x=0.013,
                 ha="left", fontsize=13, fontweight="bold")
    fig.text(0.013, 0.885, "1,000 simulated runs per model of 1,000 problems × 7 versions × 4 samples. Dashed lines: "
             "the nominal level. Steady has no CE₂ row: its true CE₂, 0, is on the boundary.",
             fontsize=9.5, color=INK2)
    save(fig, "fig3_inference.png")


def fig4_design(s):
    """Empirical SE of the excess flip rate and power of the hidden-sensitivity test, by run size."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.9), gridspec_kw={"wspace": 0.28})
    fig.subplots_adjust(left=0.07, right=0.80, top=0.80, bottom=0.14)
    R = [2, 4, 8]
    for m in ("steady", "brittle"):
        col, mk = STYLE[m]
        for I, ls in ((200, (0, (4, 2))), (1000, "-")):
            g = s[(s.profile == m) & (s.n_items == I) & s.n_samples.isin(R)]
            se = [100 * float(g[(g.n_samples == r) & (g.quantity == "phi") & (g.estimator == "unbiased")].emp_se.iloc[0])
                  for r in R]
            pw = [float(g[(g.n_samples == r) & (g.quantity == "h") & (g.estimator == "unbiased")].reject.iloc[0])
                  for r in R]
            lab = f"{LABEL[m]}, {I:,} problems"
            axes[0].plot(R, se, marker=mk, ls=ls, color=col, ms=7, lw=1.6, label=lab)
            axes[1].plot(R, pw, marker=mk, ls=ls, color=col, ms=7, lw=1.6, label=lab)
    nul = s[(s.profile == "invariant") & (s.quantity == "h") & (s.estimator == "unbiased")]
    for r in nul.itertuples():
        axes[1].plot(r.n_samples, r.reject, "X", color=INK, ms=9, zorder=4)
        axes[1].annotate(f"null, {r.n_items:,} × {r.n_samples}: {r.reject:.1f}%", (r.n_samples, r.reject),
                         xytext=(9, 8 if r.n_items == 1000 else -13), textcoords="offset points", fontsize=8.8,
                         color=INK)
    axes[1].axhline(5, color=GREY, lw=1, ls=(0, (2, 2)))
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks(R, [str(r) for r in R])
        ax.set_xlabel("samples of each prompt")
    axes[0].set_ylabel("percentage points")
    axes[0].set_title("Empirical standard error of φ")
    axes[0].set_ylim(0, None)
    axes[1].set_ylabel("%")
    axes[1].set_ylim(-12, 105)
    axes[1].set_yticks([0, 20, 40, 60, 80, 100])
    axes[1].set_title("Test of hidden sensitivity rejects (5% level)")
    axes[1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, fontsize=9)
    fig.suptitle("How big a run? Precision and power by problems and samples", x=0.013, ha="left", fontsize=13,
                 fontweight="bold")
    fig.text(0.013, 0.885, "500 simulated runs for each size (1,000 for 1,000 problems × 4 samples). Crosses: a model "
             "whose wordings are exchangeable, where the test should reject 5% of the time.", fontsize=9.5,
             color=INK2)
    save(fig, "fig4_design.png")


def phi_curve(sigma_u: float, thetas, n=200_000, seed=7):
    """Accuracy and excess flip rate of a profile like 'brittle' with the given sigma_u, across ability theta."""
    base = replace(PROFILES["brittle"], sigma_u=sigma_u)
    acc, phi = [], []
    for k, th in enumerate(thetas):
        _, p = draw_items(replace(base, theta=float(th)), n, np.random.default_rng([seed, k]))
        acc.append(p[:, 0].mean())
        phi.append(((p[:, 1:6] - p[:, :1]) ** 2).mean())
    return np.array(acc), np.array(phi)


def fig5_logit_scale(s, raw):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.1), gridspec_kw={"width_ratios": [1, 1.15], "wspace": 0.25})
    fig.subplots_adjust(left=0.13, right=0.97, top=0.80, bottom=0.13)
    ax = axes[0]
    r = main_rows(raw)
    ys = np.arange(len(MODELS))[::-1]
    for y, m in zip(ys, MODELS):
        col, mk = STYLE[m]
        v = r[(r.profile == m) & (r.quantity == "sigma_u") & (r.estimator == "glmm")].estimate.to_numpy()
        jit = (np.random.default_rng(1).random(len(v)) - 0.5) * 0.42
        ax.scatter(v, y + jit, s=6, color=col, alpha=0.35, lw=0)
        t = float(main_rows(s)[(main_rows(s).profile == m) & (main_rows(s).quantity == "sigma_u")].truth.iloc[0])
        ax.plot([t, t], [y - 0.32, y + 0.32], color=INK, lw=2)
    ax.set_yticks(ys, [LABEL[m] for m in MODELS])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("σᵤ, standard deviation of the wording effect (log-odds)")
    ax.set_title("Mixed-model estimates (black: truth)", fontsize=10.5)
    ax.set_xlim(0, 1.9)
    ax.text(1.27, ys[-1], "heavy-tailed truth;\nthe normal model\nfinds less", fontsize=8.6, color=INK2, ha="left",
            va="center")
    ax2 = axes[1]
    th = np.linspace(-6, 8, 43)
    for su, ls in ((0.35, (0, (4, 2))), (1.3, "-")):
        a, f = phi_curve(su, th)
        ax2.plot(100 * a, 100 * f, color=INK, lw=1.4, ls=ls)
        i = int(np.argmin(np.abs(a - 0.86)))
        ax2.annotate(f"σᵤ = {su}", (100 * a[i], 100 * f[i]), xytext=(10, 6) if su > 1 else (-4, 14),
                     textcoords="offset points", fontsize=9, color=INK)
    s1 = main_rows(s)
    for m in MODELS:
        col, mk = STYLE[m]
        acc = float(s1[(s1.profile == m) & (s1.quantity == "acc") & (s1.estimator == "cluster")].truth.iloc[0])
        phi = float(s1[(s1.profile == m) & (s1.quantity == "phi") & (s1.estimator == "unbiased")].truth.iloc[0])
        ms = 6 if m == "overconfident" else 10          # overconfident sits on top of steady
        ax2.plot(100 * acc, 100 * phi, mk, color=col, ms=ms, mec="white", mew=1.2, zorder=3, label=LABEL[m])
    ax2.set_xlabel("accuracy, original wording (%)")
    ax2.set_ylabel("excess flip rate φ (%)")
    ax2.set_xlim(0, 100)
    ax2.set_ylim(0, None)
    ax2.set_title("Same σᵤ, fewer flips once accuracy passes 50%", fontsize=10.5)
    ax2.legend(loc="upper left", frameon=False, fontsize=8.8)
    fig.suptitle("Two scales for one property: log-odds sensitivity and the flips it causes", x=0.013, ha="left",
                 fontsize=13, fontweight="bold")
    fig.text(0.013, 0.885, "Left: 500 runs per model. Right: curves computed for models like 'brittle' with problem "
             "spread σ_b = 2.2 and the study's systematic wording shifts, across ability.", fontsize=9.5, color=INK2)
    save(fig, "fig5_logit_scale.png")


def main():
    style()
    s, raw = load()
    fig1_profiles(s, raw)
    fig2_flip_rates(s)
    fig3_inference(s)
    fig4_design(s)
    fig5_logit_scale(s, raw)
    print("figures written to", FIGURES)


if __name__ == "__main__":
    main()
