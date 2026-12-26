"""One replicate of the simulation study: simulate a benchmark run, apply every estimator, compare with the truth."""
from __future__ import annotations

import time

import numpy as np

from . import metrics
from .bench import REWORDINGS
from .glmm import fit as glmm_fit
from .simulate import PROFILES, simulate, truth

SEED = 20261226
PROFILE_NAMES = list(PROFILES)


def truth_for(name: str, n_items: int = 2_000_000) -> dict:
    return truth(PROFILES[name], n_items=n_items, ks=(2, 4, 8), seed=SEED + PROFILE_NAMES.index(name))


def _row(out, q, e, est, se=np.nan, lo=np.nan, hi=np.nan, tr=np.nan, p=np.nan):
    out.append({"quantity": q, "estimator": e, "estimate": float(est), "se": float(se), "lo": float(lo),
                "hi": float(hi), "truth": float(tr), "p": float(p)})


def run_replicate(name: str, n_items: int, n_samples: int, rep: int, tr: dict, boot: int = 200,
                  use_glmm: bool = True) -> list[dict]:
    pr = PROFILES[name]
    rng = np.random.default_rng([SEED, PROFILE_NAMES.index(name), n_items, n_samples, rep])
    R, _ = simulate(pr, n_items, n_samples, rng)
    out: list[dict] = []
    t0 = time.process_time()
    a = metrics.accuracy(R)
    for q in ("acc", "acc_all"):
        e = a[q]
        _row(out, q, "cluster", e["est"], e["se"], e["lo"], e["hi"], tr[q])
        _row(out, q, "naive", e["est"], e["se_naive"], e["est"] - metrics.Z95 * e["se_naive"],
             e["est"] + metrics.Z95 * e["se_naive"], tr[q])
    for lv in range(1, 6):
        e = a[f"acc_level{lv}"]
        _row(out, f"acc_level{lv}", "cluster", e["est"], e["se"], e["lo"], e["hi"], tr[f"acc_level{lv}"])
    ins = metrics.instability(R, k=n_samples)
    for est, key in (("unbiased", "kappa"), ("plugin", "kappa_plugin")):
        e = ins[key]
        _row(out, "kappa", est, e["est"], e["se"], e["lo"], e["hi"], tr["kappa"])
    if n_samples >= 2:
        e = ins["pass_k"]
        _row(out, "pass_k", "unbiased", e["est"], e["se"], e["lo"], e["hi"], tr[f"pass_{n_samples}"])
        _row(out, "pass_k", "acc_pow", ins["acc_pow_k"]["est"], tr=tr[f"pass_{n_samples}"])
    s = metrics.sensitivity(R)
    av = s["average"]
    _row(out, "delta", "unbiased", av["delta"]["est"], av["delta"]["se"], av["delta"]["lo"], av["delta"]["hi"],
         tr["delta_avg"])
    _row(out, "phi", "unbiased", av["phi"]["est"], av["phi"]["se"], av["phi"]["lo"], av["phi"]["hi"], tr["phi_avg"])
    _row(out, "phi", "naive_flip", av["naive_flip"]["est"], av["naive_flip"]["se"], av["naive_flip"]["lo"],
         av["naive_flip"]["hi"], tr["phi_avg"])
    _row(out, "phi", "delta_sq", av["delta_sq"], tr=tr["phi_avg"])
    _row(out, "h", "unbiased", av["h"]["est"], av["h"]["se"], av["h"]["lo"], av["h"]["hi"], tr["h_avg"], av["h"]["p"])
    for j, v in enumerate(REWORDINGS):
        e = s[v]
        _row(out, f"delta_{v}", "unbiased", e["delta"]["est"], e["delta"]["se"], e["delta"]["lo"], e["delta"]["hi"],
             tr["delta"][j])
        _row(out, f"phi_{v}", "unbiased", e["phi"]["est"], e["phi"]["se"], e["phi"]["lo"], e["phi"]["hi"], tr["phi"][j])
    st = metrics.stale(R)
    for q in ("stale", "acc_changed"):
        e = st[q]
        _row(out, q, "cluster", e["est"], e["se"], e["lo"], e["hi"], tr[q])
    t1 = time.process_time()
    cal = metrics.calibration(R, boot=boot, rng=rng)
    _row(out, "ece", "plugin15", cal["ece"], tr=tr["ece15"])
    _row(out, "ce2", "iid", cal["ce2_iid"], lo=cal.get("ce2_iid_lo", np.nan), hi=cal.get("ce2_iid_hi", np.nan),
         tr=tr["ce2"], p=cal["spiegelhalter_iid_p"])
    _row(out, "ce2", "cluster", cal["ce2"], lo=cal.get("ce2_cl_lo", np.nan), hi=cal.get("ce2_cl_hi", np.nan),
         tr=tr["ce2"], p=cal["spiegelhalter_cluster_p"])
    _row(out, "ce2_sq", "iid", cal["ce2_sq_iid"], tr=tr["ce2"] ** 2)
    _row(out, "ce2_sq", "cluster", cal["ce2_sq"], tr=tr["ce2"] ** 2)
    t2 = time.process_time()
    secs = {"moment": t1 - t0, "calibration": t2 - t1}
    if use_glmm:
        g = glmm_fit(R.k, R.n, R.cell)
        su, sb = g.sigma_u, g.sigma_b
        _row(out, "sigma_u", "glmm", su["est"], su["se_log"], su["lo"], su["hi"], tr["sigma_u"], float(g.converged))
        _row(out, "sigma_u", "glmm_robust", su["est"], su["se_log_robust"], su["lo_robust"], su["hi_robust"],
             tr["sigma_u"], float(g.converged))
        _row(out, "sigma_b", "glmm", sb["est"], sb["se_log"], sb["lo"], sb["hi"], tr["sigma_b"])
        se_g = np.sqrt(np.diag(g.cov_robust))[g.n_cells:-2]
        for j, v in enumerate(REWORDINGS):
            gj = float(g.gamma[j])
            _row(out, f"gamma_{v}", "glmm", gj, se_g[j], gj - metrics.Z95 * se_g[j], gj + metrics.Z95 * se_g[j],
                 tr["gamma"][j])
        secs["glmm"] = time.process_time() - t2
        secs["glmm_iterations"] = g.iterations
    for r in out:
        r.update({"profile": name, "n_items": n_items, "n_samples": n_samples, "rep": rep})
    out.append({"profile": name, "n_items": n_items, "n_samples": n_samples, "rep": rep, "quantity": "_seconds",
                "estimator": "all", "estimate": sum(v for k, v in secs.items() if k != "glmm_iterations"),
                **{f"_{k}": v for k, v in secs.items()}})
    return out
