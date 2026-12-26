r"""Simulated models with known failure processes, for checking the estimators against the truth.

A simulated model answers problem i in wording v correctly with probability

    p_iv = expit(theta - beta_family - delta (level - 3) + gamma_v + b_i + u_iv),

with b_i ~ N(0, sigma_b^2) (how hard this problem is for this model beyond its family and level) and u_iv the
problem-specific effect of the wording (normal, or a two-component normal mixture for a model whose sensitivity
comes in rare large jumps). Repeated samples are independent Bernoulli draws given p_iv. On the edited control,
each response is, with probability s, the unedited problem's answer (stale); otherwise it is correct with
probability p_i6. Stated confidence is

    logit C = a + lambda [omega logit p_iv + (1 - omega) logit pbar_{cell,v}] + tau eps,

rounded to a 5% grid when the model verbalises it; pbar_{cell,v} = E[p | cell, v]. With a = 0, lambda = 1,
omega = 0, tau = 0 and no rounding the confidence is exactly calibrated (E[Y | C] = C) but only for the kind of
problem, not the problem itself, so residuals from one problem are correlated: the case where treating responses
as independent misleads.

Profiles are tuned so that the four at 75% accuracy cannot be told apart by accuracy.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from numpy.polynomial.hermite_e import hermegauss
from scipy.optimize import brentq
from scipy.special import expit, logit

from .bench import FAMILIES, LEVELS
from .metrics import Responses

FAMILY_OFFSET = np.array([0.0, 0.3, -0.2, 0.4])          # shop, order, clock, clubs: harder -> larger
LEVEL_SLOPE = 0.55
GAMMA = np.array([0.0, -0.05, -0.15, 0.0, -0.45, -0.25])  # original, paraphrase, reorder, rename, distractor, numerals
GAMMA_CHANGED = 0.0
N_CELLS = len(FAMILIES) * len(LEVELS)
CELL_FAMILY = np.repeat(np.arange(len(FAMILIES)), len(LEVELS))
CELL_LEVEL = np.tile(np.array(LEVELS), len(FAMILIES))


@dataclass(frozen=True)
class Profile:
    name: str
    label: str
    target_acc: float
    sigma_b: float
    sigma_u: float
    spike_p: float = 0.0          # share of wordings drawn from the wide component
    spike_sd: float = 0.0
    stale: float = 0.02
    conf_a: float = 0.0
    conf_lambda: float = 1.0
    conf_omega: float = 0.0
    conf_tau: float = 0.0
    conf_grid: float = 0.0        # 0: continuous
    gamma_scale: float = 1.0      # 0: no systematic wording shifts
    theta: float = field(default=float("nan"))

    @property
    def gamma(self) -> np.ndarray:
        """Systematic logit shifts of the six wordings and the edited control."""
        return self.gamma_scale * np.concatenate([GAMMA, [GAMMA_CHANGED]])

    @property
    def u_sd(self) -> float:
        """Standard deviation of the wording effect u: the logit-scale sensitivity."""
        if self.spike_p:
            return float(np.sqrt(self.spike_p * self.spike_sd ** 2 + (1 - self.spike_p) * self.sigma_u ** 2))
        return self.sigma_u


MILD = dict(conf_a=0.35, conf_lambda=1.0, conf_omega=0.5, conf_tau=0.5, conf_grid=0.05)
PROFILES_RAW = [
    Profile("steady", "Steady", 0.75, 2.2, 0.35, stale=0.02),
    Profile("brittle", "Brittle", 0.75, 2.2, 1.3, stale=0.05, **MILD),
    Profile("erratic", "Erratic", 0.75, 0.6, 0.35, stale=0.05, **MILD),
    Profile("overconfident", "Overconfident", 0.75, 2.2, 0.35, stale=0.02, conf_a=1.2, conf_lambda=1.4,
            conf_omega=0.4, conf_tau=0.5, conf_grid=0.05),
    Profile("strong", "Strong but brittle", 0.92, 2.2, 1.3, stale=0.05, **MILD),
    Profile("spiky", "Rare large flips", 0.75, 2.2, 0.35, spike_p=0.12, spike_sd=3.4, stale=0.15, **MILD),
    # the null check: the six wordings are exchangeable, so every sensitivity estimand is exactly zero
    Profile("invariant", "Invariant (null check)", 0.75, 2.2, 0.0, stale=0.02, gamma_scale=0.0),
]
MODELS = [p.name for p in PROFILES_RAW if p.name != "invariant"]

_Z, _W = hermegauss(80)
_W = _W / _W.sum()


def _components(pr: Profile):
    """(weight, sd of b + u) for the normal components of the marginal log-odds of one wording."""
    if pr.spike_p:
        return [(pr.spike_p, np.hypot(pr.sigma_b, pr.spike_sd)), (1 - pr.spike_p, np.hypot(pr.sigma_b, pr.sigma_u))]
    return [(1.0, np.hypot(pr.sigma_b, pr.sigma_u))]


def cell_eta(theta: float) -> np.ndarray:
    return theta - FAMILY_OFFSET[CELL_FAMILY] - LEVEL_SLOPE * (CELL_LEVEL - 3)


def cell_means(pr: Profile, theta: float | None = None) -> np.ndarray:
    """pbar[c, v] = E[p | cell c, wording v] for v = 0..5 and the edited control (v = 6)."""
    th = pr.theta if theta is None else theta
    eta = cell_eta(th)[:, None] + pr.gamma[None, :]
    out = np.zeros_like(eta)
    for w, sd in _components(pr):
        out += w * (expit(eta[..., None] + sd * _Z) * _W).sum(-1)
    return out


def tune(pr: Profile) -> Profile:
    """Set theta so that accuracy on the original wording equals the profile's target."""
    th = brentq(lambda t: cell_means(pr, t)[:, 0].mean() - pr.target_acc, -10, 15, xtol=1e-12)
    return replace(pr, theta=float(th))


PROFILES = {p.name: tune(p) for p in PROFILES_RAW}


def _draw_u(pr: Profile, rng, shape) -> np.ndarray:
    u = rng.normal(0, pr.sigma_u, shape)
    if pr.spike_p:
        wide = rng.random(shape) < pr.spike_p
        u = np.where(wide, rng.normal(0, pr.spike_sd, shape), u)
    return u


def _confidence(pr: Profile, p, pbar, rng, shape):
    if pr.conf_tau == 0 and pr.conf_omega == 0 and pr.conf_a == 0 and pr.conf_lambda == 1 and not pr.conf_grid:
        return np.broadcast_to(pbar, shape).copy()
    z = pr.conf_a + pr.conf_lambda * (pr.conf_omega * logit(p) + (1 - pr.conf_omega) * logit(pbar))
    c = expit(z + pr.conf_tau * rng.standard_normal(shape))
    if pr.conf_grid:
        c = np.clip(np.round(c / pr.conf_grid) * pr.conf_grid, pr.conf_grid, 1.0)
    return c


def draw_items(pr: Profile, n_items: int, rng):
    """Cells, problem effects and solve probabilities for n_items problems (equal numbers per cell)."""
    if n_items % N_CELLS:
        raise ValueError(f"n_items must be a multiple of {N_CELLS}")
    cell = np.repeat(np.arange(N_CELLS), n_items // N_CELLS)
    b = rng.normal(0, pr.sigma_b, n_items)
    u = _draw_u(pr, rng, (n_items, 7))
    p = expit(cell_eta(pr.theta)[cell][:, None] + pr.gamma[None, :] + b[:, None] + u)
    return cell, p


def simulate(pr: Profile, n_items: int, n_samples: int, rng) -> tuple[Responses, np.ndarray]:
    """One benchmark run: n_samples responses to each of the seven versions of n_items problems."""
    rng = np.random.default_rng(rng)
    cell, p = draw_items(pr, n_items, rng)
    y = (rng.random((n_items, 7, n_samples)) < p[:, :, None]).astype(float)
    st = (rng.random((n_items, n_samples)) < pr.stale).astype(float)
    y_ch = y[:, 6] * (1 - st)
    pbar = cell_means(pr)[cell][:, :6]
    c = _confidence(pr, p[:, :6, None], pbar[:, :, None], rng, (n_items, 6, n_samples))
    R = Responses(n=np.full((n_items, 6), float(n_samples)), k=y[:, :6].sum(-1), first=y[:, :6, 0],
                  n_ch=np.full(n_items, float(n_samples)), k_ch=y_ch.sum(-1), stale_ch=st.sum(-1),
                  level=CELL_LEVEL[cell], cell=cell,
                  r_item=np.repeat(np.arange(n_items), 6 * n_samples), r_y=y[:, :6].reshape(-1),
                  r_c=c.reshape(-1))
    return R, p


def _wrong(row: dict, rng) -> str:
    """A plausible wrong answer of the right type (never the gold answer or, for the control, the old answer)."""
    gold, old = row["answer"], row["original_answer"]
    while True:
        if row["answer_type"] == "integer":
            w = str(int(gold) + int(rng.choice([-1, 1])) * int(rng.integers(1, 10)))
        elif row["answer_type"] == "time":
            h, m = map(int, gold.split(":"))
            t = (h * 60 + m + int(rng.choice([-1, 1])) * 5 * int(rng.integers(1, 12))) % 1440
            w = f"{t // 60:02d}:{t % 60:02d}"
        else:
            import re
            from .bench import NAMES
            names = [x for x in dict.fromkeys(re.findall(r"\b(" + "|".join(NAMES) + r")\b", row["problem"]))]
            w = names[int(rng.integers(len(names)))]
        if w not in (gold, old) and not w.startswith("-"):
            return w


def simulate_text(pr: Profile, rows: list[dict], n_samples: int, rng) -> list[dict]:
    """Free-text responses of a simulated model to benchmark rows, in the format flipaudit.scoring reads.

    The responses carry no reasoning, only the two closing lines; correctness, stale answers and stated
    confidence follow the profile exactly as in `simulate`, so scoring them recovers the same quantities."""
    from .bench import CODES, VARIANTS
    rng = np.random.default_rng(rng)
    g = pr.gamma
    pbar = cell_means(pr)
    by_item: dict[str, dict] = {}
    for r in rows:
        by_item.setdefault(r["item"], {})[r["variant"]] = r
    out = []
    for item, vs in by_item.items():
        r0 = vs["original"]
        cell = FAMILIES.index(r0["family"]) * len(LEVELS) + LEVELS.index(r0["level"])
        b = rng.normal(0, pr.sigma_b)
        u = _draw_u(pr, rng, 7)
        p = expit(cell_eta(pr.theta)[cell] + g + b + u)
        for j, v in enumerate(VARIANTS):
            row = vs[v]
            for s in range(n_samples):
                if v == "changed" and rng.random() < pr.stale:
                    ans = row["original_answer"]
                    c = float(_confidence(pr, np.array(p[j]), np.array(pbar[cell, j]), rng, ()))
                else:
                    ok = rng.random() < p[j]
                    ans = row["answer"] if ok else _wrong(row, rng)
                    c = float(_confidence(pr, np.array(p[j]), np.array(pbar[cell, j]), rng, ()))
                text = f"Working through the problem step by step.\nAnswer: {ans}\nConfidence: {round(100 * c)}%"
                out.append({"id": row["id"], "sample": s, "response": text})
    assert all(item[:2] in CODES.values() for item in by_item)
    return out


def truth(pr: Profile, n_items: int = 2_000_000, ks=(2, 4, 8), seed: int = 1, chunk: int = 200_000) -> dict:
    """Population values of every estimand, by Monte Carlo over n_items problems (exact up to its error)."""
    rng = np.random.default_rng(seed)
    acc = np.zeros(7)
    lvl = np.zeros(len(LEVELS))
    kappa = 0.0
    pk = {k: 0.0 for k in ks}
    d1 = np.zeros(5)
    d2 = np.zeros(5)
    nb = int(round(1 / pr.conf_grid)) if pr.conf_grid else 0
    cs = np.zeros(nb + 1)
    ce = np.zeros(nb + 1)
    cy = np.zeros(nb + 1)
    e15 = np.zeros((3, 15))
    done = 0
    pbar_all = cell_means(pr)
    while done < n_items:
        m = min(chunk, n_items - done)
        m -= m % N_CELLS
        cell, p = draw_items(pr, m, rng)
        acc += p.sum(0)
        for j, lv in enumerate(LEVELS):
            lvl[j] += p[CELL_LEVEL[cell] == lv, :6].mean(1).sum()
        w6 = p[:, :6]
        kappa += (2 * w6 * (1 - w6)).mean(1).sum()
        for k in ks:
            pk[k] += (w6 ** k).mean(1).sum()
        d = w6[:, 1:] - w6[:, :1]
        d1 += d.sum(0)
        d2 += (d ** 2).sum(0)
        c = _confidence(pr, w6, pbar_all[cell][:, :6], rng, w6.shape)
        if nb:
            j = np.rint(c / pr.conf_grid).astype(int)
            cs += np.bincount(j.ravel(), minlength=nb + 1)
            ce += np.bincount(j.ravel(), c.ravel(), nb + 1)
            cy += np.bincount(j.ravel(), w6.ravel(), nb + 1)
        bb = np.minimum((c * 15).astype(int), 14).ravel()
        e15[0] += np.bincount(bb, minlength=15)
        e15[1] += np.bincount(bb, c.ravel(), 15)
        e15[2] += np.bincount(bb, w6.ravel(), 15)
        done += m
    acc /= done
    delta = d1 / done
    phi = d2 / done
    if nb:
        sel = cs > 0
        gap = cy[sel] / cs[sel] - ce[sel] / cs[sel]
        w = cs[sel] / cs.sum()
        ce2 = float(np.sqrt((w * gap ** 2).sum()))
        ce1 = float((w * np.abs(gap)).sum())
    else:
        ce2 = ce1 = 0.0                     # calibrated for each kind of problem, so exactly calibrated
    sel = e15[0] > 0
    ece15 = float(((e15[0][sel] / e15[0].sum()) * np.abs(e15[2][sel] - e15[1][sel]) / e15[0][sel]).sum())
    return {"acc": float(acc[0]), "acc_all": float(acc[:6].mean()), "acc_changed": float((1 - pr.stale) * acc[6]),
            "stale": pr.stale, **{f"acc_level{lv}": float(lvl[j] / (done / len(LEVELS))) for j, lv in enumerate(LEVELS)},
            "kappa": float(kappa / done), **{f"pass_{k}": float(pk[k] / done) for k in ks},
            **{f"acc_pow_{k}": float(acc[:6].mean() ** k) for k in ks},
            "delta": delta.tolist(), "phi": phi.tolist(), "h": (phi - delta ** 2).tolist(),
            "delta_avg": float(delta.mean()), "phi_avg": float(phi.mean()), "h_avg": float((phi - delta ** 2).mean()),
            "sigma_u": pr.u_sd, "sigma_b": pr.sigma_b, "gamma": pr.gamma[1:6].tolist(),
            "ce2": ce2, "ce1": ce1, "ece15": ece15, "theta": pr.theta, "n_truth": done}
