r"""Estimators for what accuracy hides, with problems (not responses) as the sampling unit.

Notation. Problem i is asked in wordings v = 0 (original) ... 5 and the model's chance of answering wording v
correctly is p_iv. Each prompt is sampled n_iv times and k_iv answers are correct, so \hat p_iv = k_iv / n_iv.
Every estimand is an average over the population of problems that the benchmark is drawn from, so every
standard error below comes from the spread of per-problem contributions (a cluster-robust variance with the
problem as the cluster). Treating the n = sum n_iv responses as independent understates it.

Wording sensitivity. For a rewording t the per-problem change is d_i = p_it - p_i0. One sample of each version
disagrees in correctness with probability p_i0 + p_it - 2 p_i0 p_it; two samples of the *same* prompt disagree
with probability 2 p(1 - p). The difference between the two, averaged, is the excess flip rate

    phi_t = E[(p_it - p_i0)^2] = Delta_t^2 + Var(d_i),

the part of the flips that rewording causes rather than sampling. Its first term is the systematic shift that a
change in accuracy shows; the second, the hidden sensitivity h_t = Var(d_i), is invisible to accuracy because
rewording helps some problems as much as it hurts others. With n_iv >= 2,

    \hat f_i = (\hat p_it - \hat p_i0)^2 - \hat p_i0(1 - \hat p_i0)/(n_i0 - 1) - \hat p_it(1 - \hat p_it)/(n_it - 1)

is unbiased for (p_it - p_i0)^2, because \hat p(1 - \hat p)/(n - 1) is unbiased for Var(\hat p) = p(1 - p)/n.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from math import comb

import numpy as np
from scipy.special import ndtr

from .bench import LEVELS, WORDINGS

Z95 = 1.959963984540054


@dataclass
class Responses:
    """Scored responses in array form.

    n, k: (items, 6) responses and correct responses for the six wordings (original first);
    first: (items, 6) correctness of the first sample (NaN if none);
    n_ch, k_ch, stale_ch: (items,) responses, correct ones and stale ones for the edited control;
    level: (items,) difficulty level; cell: (items,) family-level cell index;
    r_item, r_y, r_c: one entry per response to the six wordings: problem index, correctness, stated confidence.
    """
    n: np.ndarray
    k: np.ndarray
    first: np.ndarray
    n_ch: np.ndarray
    k_ch: np.ndarray
    stale_ch: np.ndarray
    level: np.ndarray
    cell: np.ndarray
    r_item: np.ndarray = field(default_factory=lambda: np.zeros(0, int))
    r_y: np.ndarray = field(default_factory=lambda: np.zeros(0))
    r_c: np.ndarray = field(default_factory=lambda: np.zeros(0))

    @property
    def n_items(self) -> int:
        return self.n.shape[0]


def from_scored(scored) -> Responses:
    """Build the arrays from flipaudit.scoring.score output."""
    from .bench import FAMILIES
    items = sorted(scored["item"].unique())
    idx = {it: i for i, it in enumerate(items)}
    vidx = {v: j for j, v in enumerate(WORDINGS)}
    I = len(items)
    n, k = np.zeros((I, 6)), np.zeros((I, 6))
    first = np.full((I, 6), np.nan)
    n_ch, k_ch, st = np.zeros(I), np.zeros(I), np.zeros(I)
    level, cell = np.zeros(I, int), np.zeros(I, int)
    meta = scored.drop_duplicates("item").set_index("item")
    for it, i in idx.items():
        level[i] = meta.loc[it, "level"]
        cell[i] = FAMILIES.index(meta.loc[it, "family"]) * len(LEVELS) + LEVELS.index(level[i])
    s = scored.sort_values(["item", "variant", "sample"])
    w = s[s["variant"].isin(WORDINGS)]
    ii = w["item"].map(idx).to_numpy()
    vv = w["variant"].map(vidx).to_numpy()
    y = w["correct"].to_numpy(float)
    np.add.at(n, (ii, vv), 1)
    np.add.at(k, (ii, vv), y)
    firsts = w.drop_duplicates(["item", "variant"])
    first[firsts["item"].map(idx).to_numpy(), firsts["variant"].map(vidx).to_numpy()] = firsts["correct"].to_numpy(float)
    c = s[s["variant"] == "changed"]
    ci = c["item"].map(idx).to_numpy()
    np.add.at(n_ch, ci, 1)
    np.add.at(k_ch, ci, c["correct"].to_numpy(float))
    np.add.at(st, ci, c["stale"].to_numpy(float))
    return Responses(n, k, first, n_ch, k_ch, st, level, cell, ii, y, w["confidence"].to_numpy(float))


def mean_se(x: np.ndarray) -> tuple[float, float]:
    """Mean of per-problem contributions and its standard error (problems as the sampling unit)."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    m = len(x)
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(m)) if m > 1 else float("nan")


def _est(x) -> dict:
    m, s = mean_se(x)
    return {"est": m, "se": s, "lo": m - Z95 * s, "hi": m + Z95 * s}


def _phat(R: Responses):
    with np.errstate(invalid="ignore", divide="ignore"):
        p = R.k / R.n
        noise = np.where(R.n >= 2, p * (1 - p) / (R.n - 1), np.nan)    # unbiased for Var(p_hat) = p(1-p)/n
    return p, noise


# ---------------------------------------------------------------------------------------------------- accuracy
def accuracy(R: Responses) -> dict:
    """Accuracy on the original wording and over all six wordings, with problem-clustered and naive errors."""
    p, _ = _phat(R)
    out = {}
    for name, x, nn in (("acc", p[:, 0], R.n[:, 0]), ("acc_all", np.nanmean(p, axis=1), R.n.sum(axis=1))):
        e = _est(x)
        e["se_naive"] = float(np.sqrt(e["est"] * (1 - e["est"]) / nn.sum()))
        e["deff"] = (e["se"] / e["se_naive"]) ** 2
        out[name] = e
    for lv in LEVELS:
        sel = R.level == lv
        if sel.any():
            out[f"acc_level{lv}"] = _est(np.nanmean(p[sel], axis=1))
    return out


# ------------------------------------------------------------------------------------------------- instability
def instability(R: Responses, k: int | None = None) -> dict:
    """Disagreement between two samples of the same prompt, kappa = E[2 p (1 - p)], and pass^k = E[p^k].

    kappa: unbiased U-statistic 2 c (n - c) / (n (n - 1)) per prompt, against the plug-in 2 p_hat (1 - p_hat).
    pass^k: chance that k independent samples are all correct, unbiased C(c, k) / C(n, k), against the
    accuracy-based guess acc^k that assumes every problem is equally hard."""
    p, _ = _phat(R)
    with np.errstate(invalid="ignore", divide="ignore"):
        u = np.where(R.n >= 2, 2 * R.k * (R.n - R.k) / (R.n * (R.n - 1)), np.nan)
    out = {"kappa": _est(np.nanmean(u, axis=1)), "kappa_plugin": _est(np.nanmean(2 * p * (1 - p), axis=1))}
    k = int(np.nanmin(R.n)) if k is None else k
    if k >= 2:
        pk = np.vectorize(lambda c, n: comb(int(c), k) / comb(int(n), k) if n >= k else np.nan)(R.k, R.n)
        out["pass_k"] = _est(np.nanmean(pk, axis=1))
        out["pass_k"]["k"] = k
        acc = np.nanmean(p)
        out["acc_pow_k"] = {"est": float(acc ** k), "k": k}
    return out


# ------------------------------------------------------------------------------------------ wording sensitivity
def sensitivity(R: Responses) -> dict:
    """Per rewording and averaged over the five: accuracy shift Delta, excess flip rate phi (unbiased), hidden
    sensitivity h = Var(d), the naive one-sample flip rate, and a one-sided test of h = 0."""
    p, noise = _phat(R)
    out = {}
    d_all, f_all, psi_all, g_all = [], [], [], []
    for t, name in enumerate(WORDINGS[1:], start=1):
        d = p[:, t] - p[:, 0]
        nz = noise[:, 0] + noise[:, t]
        f = d ** 2 - nz
        ok = np.isfinite(d)
        dbar = np.nanmean(d)
        h = float(np.nanvar(d, ddof=1) - np.nanmean(nz))
        psi = (d - dbar) ** 2 - nz
        g = np.abs(R.first[:, t] - R.first[:, 0])
        out[name] = {"delta": _est(d), "phi": _est(f), "h": {**_est(psi), "est": h}, "naive_flip": _est(g),
                     "n": int(ok.sum())}
        out[name]["h"]["lo"], out[name]["h"]["hi"] = h - Z95 * out[name]["h"]["se"], h + Z95 * out[name]["h"]["se"]
        d_all.append(d), f_all.append(f), psi_all.append(psi - np.nanmean(psi) + h), g_all.append(g)
    D, F, P, G = (np.nanmean(np.vstack(a), axis=0) for a in (d_all, f_all, psi_all, g_all))
    avg = {"delta": _est(D), "phi": _est(F), "h": _est(P), "naive_flip": _est(G),
           "delta_sq": float(np.mean([out[n]["delta"]["est"] ** 2 for n in WORDINGS[1:]]))}
    z = avg["h"]["est"] / avg["h"]["se"]
    avg["h"]["z"], avg["h"]["p"] = float(z), float(1 - ndtr(z))
    out["average"] = avg
    return out


# --------------------------------------------------------------------------------------------- edited controls
def stale(R: Responses) -> dict:
    """On the minimally edited control: accuracy, and how often the answer is the unedited problem's answer."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"acc_changed": _est(R.k_ch / R.n_ch), "stale": _est(R.stale_ch / R.n_ch)}


# -------------------------------------------------------------------------------------------------- calibration
def calibration_bins(c: np.ndarray, max_levels: int = 21, n_bins: int = 15) -> np.ndarray:
    """Bin index per response: each stated level when confidence is verbalised on a coarse grid, otherwise
    equal-mass bins."""
    levels = np.unique(c)
    if len(levels) <= max_levels:
        return np.searchsorted(levels, c)
    edges = np.quantile(c, np.linspace(0, 1, n_bins + 1)[1:-1])
    return np.searchsorted(edges, c, side="right")


def _bin_stats(item, e, b, n_items, n_bins, w_item=None, w_resp=None):
    """Per bin: responses, mean residual, iid and problem-clustered variance of the mean residual."""
    wr = np.ones_like(e) if w_resp is None else w_resp
    if w_item is not None:
        wr = wr * w_item[item]
    nb = np.bincount(b, wr, n_bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        eb = np.bincount(b, wr * e, n_bins) / nb
        dev = e - eb[b]
        v_iid = np.bincount(b, wr * dev ** 2, n_bins) / (nb * (nb - 1))
        key = item * n_bins + b
        s = np.bincount(key, dev * (1 if w_resp is None else w_resp), n_items * n_bins).reshape(n_items, n_bins)
        wi = np.ones(n_items) if w_item is None else w_item
        present = (np.bincount(key, minlength=n_items * n_bins).reshape(n_items, n_bins) > 0)
        m_b = (wi[:, None] * present).sum(axis=0)
        v_cl = (wi[:, None] * s ** 2).sum(axis=0) / nb ** 2 * m_b / (m_b - 1)
    v_iid = np.where(nb >= 2, v_iid, 0.0)
    v_cl = np.where(m_b >= 2, v_cl, v_iid)        # a bin with one problem has no between-problem spread to use
    return nb, eb, v_iid, v_cl


def calibration(R: Responses, boot: int = 0, rng=None) -> dict:
    """Calibration of stated confidence on the six wordings.

    ece: the usual expected calibration error, 15 equal-width bins, plug-in (L1).
    ce2_iid: squared calibration error per bin minus the iid variance of the bin's mean residual (debiased as if
    responses were independent), square-rooted.  ce2: the same with a problem-clustered variance, which is what
    the residuals of repeated samples and rewordings of one problem need. Spiegelhalter's z test with iid and
    cluster-robust variances. With boot > 0, percentile intervals from resampling responses (iid) and problems."""
    ok = np.isfinite(R.r_c)
    item, y, c = R.r_item[ok], R.r_y[ok], R.r_c[ok]
    I = R.n_items
    out = {"n": int(ok.sum()), "mean_conf": float(c.mean()) if len(c) else float("nan")}
    if len(c) < 10:
        return out
    e = y - c
    eb15 = np.minimum((c * 15).astype(int), 14)
    n15 = np.bincount(eb15, minlength=15)
    with np.errstate(invalid="ignore", divide="ignore"):
        ece = np.nansum(n15 / len(c) * np.abs(np.bincount(eb15, e, 15) / n15))
    out["ece"] = float(ece)
    b = calibration_bins(c)
    nbins = int(b.max()) + 1

    def ce2(w_item=None, w_resp=None):
        nb, eb, v_iid, v_cl = _bin_stats(item, e, b, I, nbins, w_item, w_resp)
        w = nb / nb.sum()
        sq_iid = float(np.nansum(w * (eb ** 2 - np.nan_to_num(v_iid))))
        sq_cl = float(np.nansum(w * (eb ** 2 - np.nan_to_num(v_cl))))
        return sq_iid, sq_cl

    sq_iid, sq_cl = ce2()
    out["ce2_sq_iid"], out["ce2_sq"] = sq_iid, sq_cl
    out["ce2_iid"], out["ce2"] = float(np.sqrt(max(sq_iid, 0))), float(np.sqrt(max(sq_cl, 0)))
    # Spiegelhalter's test of E[Y | C] = C
    a = e * (1 - 2 * c)
    num = a.sum()
    v_iid = ((1 - 2 * c) ** 2 * c * (1 - c)).sum()
    v_cl = (np.bincount(item, a, I) ** 2).sum()
    for tag, v in (("iid", v_iid), ("cluster", v_cl)):
        z = num / np.sqrt(v)
        out[f"spiegelhalter_{tag}_z"], out[f"spiegelhalter_{tag}_p"] = float(z), float(2 * (1 - ndtr(abs(z))))
    if boot:
        rng = np.random.default_rng(rng)
        res_iid, res_cl = [], []
        for _ in range(boot):
            wr = rng.multinomial(len(e), np.full(len(e), 1 / len(e))).astype(float)
            res_iid.append(ce2(w_resp=wr)[0])
            wi = rng.multinomial(I, np.full(I, 1 / I)).astype(float)
            res_cl.append(ce2(w_item=wi)[1])
        for tag, vals in (("iid", res_iid), ("cl", res_cl)):
            v = np.sqrt(np.maximum(vals, 0))
            out[f"ce2_{tag}_lo"], out[f"ce2_{tag}_hi"] = (float(x) for x in np.quantile(v, [0.025, 0.975]))
    return out


def report(R: Responses, boot: int = 200, seed: int = 0, glmm: bool = True) -> dict:
    """Everything, for one model: accuracy, instability, wording sensitivity, edited controls, calibration and,
    if requested, the logit-scale sensitivity from the mixed-effects model."""
    out = {"items": R.n_items, "responses": int(R.n.sum() + R.n_ch.sum()),
           "accuracy": accuracy(R), "instability": instability(R), "sensitivity": sensitivity(R),
           "edited": stale(R), "calibration": calibration(R, boot=boot, rng=seed)}
    if glmm:
        from .glmm import fit
        out["glmm"] = fit(R.k, R.n, R.cell).summary()
    return out
