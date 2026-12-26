r"""Wording sensitivity on the logit scale: a binomial mixed model fitted by maximum likelihood.

    logit p_iv = alpha_{cell(i)} + gamma_v + b_i + u_iv,    b_i ~ N(0, sigma_b^2),   u_iv ~ N(0, sigma_u^2),

for problem i in family-and-level cell c(i) and wording v = 0..5 (gamma_0 = 0). sigma_b is how much problems in
one cell differ in difficulty for this model; gamma_v is the systematic effect of rewording type v; sigma_u is the
wording sensitivity: how far one problem's log-odds of success move from one wording to another beyond the
systematic shift. Unlike the excess flip rate, sigma_u does not shrink just because a model is strong: a model
that gets most problems right has few problems near p = 1/2, where a shift in log-odds moves p the most, so
probability-scale flip rates make strong models look robust even when their sensitivity is the same.

The likelihood integrates b_i and the u_iv out. Given b_i the six wordings are independent, so

    L_i = \int \prod_v [ \int Bin(k_iv | n_iv, expit(eta_iv + b + u)) phi(u; sigma_u) du ] phi(b; sigma_b) db.

The inner integrals use Gauss-Hermite quadrature on N(0, sigma_u^2). The outer one uses a pseudo-adaptive rule:
nodes are centred at each problem's posterior mode of b and scaled by its curvature, both computed once at the
starting values, with the prior-to-proposal density ratio in the weights (Rizopoulos, 2012). Gradients are
analytic, from per-problem score vectors, which also give sandwich (problem-clustered) standard errors.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.polynomial.hermite_e import hermegauss
from scipy.optimize import minimize
from scipy.special import expit, gammaln

LOG_SQRT_2PI = 0.5 * np.log(2 * np.pi)


@dataclass
class GLMMFit:
    params: np.ndarray
    cov: np.ndarray
    cov_robust: np.ndarray
    loglik: float
    converged: bool
    iterations: int
    n_cells: int
    n_items: int

    def _sigma(self, j: int, z: float = 1.959963984540054) -> dict:
        lp = self.params[j]
        se, ser = np.sqrt(self.cov[j, j]), np.sqrt(self.cov_robust[j, j])
        return {"est": float(np.exp(lp)), "se_log": float(se), "se_log_robust": float(ser),
                "lo": float(np.exp(lp - z * se)), "hi": float(np.exp(lp + z * se)),
                "lo_robust": float(np.exp(lp - z * ser)), "hi_robust": float(np.exp(lp + z * ser))}

    @property
    def sigma_u(self) -> dict:
        return self._sigma(-1)

    @property
    def sigma_b(self) -> dict:
        return self._sigma(-2)

    @property
    def gamma(self) -> np.ndarray:
        return self.params[self.n_cells:-2]

    def summary(self) -> dict:
        se = np.sqrt(np.diag(self.cov_robust))[self.n_cells:-2]
        return {"sigma_u": self.sigma_u, "sigma_b": self.sigma_b,
                "gamma": [{"est": float(g), "se": float(s)} for g, s in zip(self.gamma, se)],
                "loglik": self.loglik, "converged": self.converged, "iterations": self.iterations}


class _Model:
    def __init__(self, k, n, cell, qb=9, qu=11):
        self.k, self.n = np.asarray(k, float), np.asarray(n, float)
        cells, self.cidx = np.unique(np.asarray(cell), return_inverse=True)
        self.C = len(cells)
        self.I, self.V = self.k.shape
        self.P = self.C + self.V - 1 + 2
        zb, wb = hermegauss(qb)
        zu, wu = hermegauss(qu)
        self.zb, self.log_wb = zb, np.log(wb) - LOG_SQRT_2PI
        self.zu, self.log_wu = zu, np.log(wu) - LOG_SQRT_2PI
        self.const = float((gammaln(self.n + 1) - gammaln(self.k + 1) - gammaln(self.n - self.k + 1)).sum())
        self.onehot = np.zeros((self.I, self.C))
        self.onehot[np.arange(self.I), self.cidx] = 1

    def start(self) -> np.ndarray:
        k, n = self.k, self.n
        pc = np.array([(k[self.cidx == c].sum() + 0.5) / (n[self.cidx == c].sum() + 1) for c in range(self.C)])
        pv = (k.sum(0) + 0.5) / (n.sum(0) + 1)
        lg = lambda p: np.log(p / (1 - p))  # noqa: E731
        alpha, gamma = lg(pc), lg(pv[1:]) - lg(pv[0])
        ks, ns = k.sum(1), n.sum(1)
        li = np.log((ks + 0.5) / (ns - ks + 0.5))
        within = li - np.array([li[self.cidx == c].mean() for c in range(self.C)])[self.cidx]
        samp = (1 / (ks + 0.5) + 1 / (ns - ks + 0.5)).mean()
        sb = np.sqrt(max(within.var() - samp, 0.09)) * 1.3          # logits of pooled proportions shrink
        return np.concatenate([alpha, gamma, [np.log(sb), np.log(0.5)]])

    def centre(self, theta) -> None:
        """Posterior mode and curvature of each b_i at theta, ignoring u: the nodes of the adaptive rule."""
        eta = self.eta(theta)
        sb = np.exp(theta[-2])

        def obj(b):
            lin = eta + b[:, None]
            return (self.k * lin - self.n * np.logaddexp(0, lin)).sum(1) - 0.5 * (b / sb) ** 2

        # Newton with step-halving: plain Newton oscillates for problems answered all right or all wrong
        b = np.zeros(self.I)
        f = obj(b)
        for _ in range(100):
            p = expit(eta + b[:, None])
            g = (self.k - self.n * p).sum(1) - b / sb ** 2
            h = -(self.n * p * (1 - p)).sum(1) - 1 / sb ** 2
            step = -g / h
            t = np.ones(self.I)
            for _ in range(40):
                fn = obj(b + t * step)
                bad = fn < f - 1e-12
                if not bad.any():
                    break
                t = np.where(bad, t / 2, t)
            b = b + t * step
            f = obj(b)
            if np.abs(t * step).max() < 1e-9:
                break
        p = expit(eta + b[:, None])
        h = -(self.n * p * (1 - p)).sum(1) - 1 / sb ** 2
        s = 1.25 / np.sqrt(-h)                                      # widened for the u_iv the mode ignores
        self.B = b[:, None] + s[:, None] * self.zb[None, :]           # (I, J) nodes
        self.log_w_adj = self.log_wb[None, :] + np.log(s)[:, None] + 0.5 * self.zb[None, :] ** 2 + LOG_SQRT_2PI

    def eta(self, theta) -> np.ndarray:
        alpha = theta[:self.C]
        gamma = np.concatenate([[0.0], theta[self.C:self.C + self.V - 1]])
        return alpha[self.cidx][:, None] + gamma[None, :]

    def loglik(self, theta, scores=False):
        sb, su = np.exp(theta[-2]), np.exp(theta[-1])
        eta = self.eta(theta)
        lin = eta[:, :, None, None] + self.B[:, None, :, None] + su * self.zu[None, None, None, :]
        sp = np.logaddexp(0, lin)
        kk, nn = self.k[:, :, None, None], self.n[:, :, None, None]
        a = kk * lin - nn * sp + self.log_wu
        amax = a.max(axis=3, keepdims=True)
        ea = np.exp(a - amax)
        sea = ea.sum(axis=3, keepdims=True)
        logf = (amax + np.log(sea))[..., 0]                            # (I, V, J)
        lw = self.log_w_adj - 0.5 * (self.B / sb) ** 2 - np.log(sb) - LOG_SQRT_2PI
        t = lw + logf.sum(axis=1)                                      # (I, J)
        tmax = t.max(axis=1, keepdims=True)
        et = np.exp(t - tmax)
        st = et.sum(axis=1, keepdims=True)
        logL = (tmax + np.log(st))[:, 0]
        ll = float(logL.sum())
        if not scores:
            return ll
        pi = et / st                                                   # (I, J) posterior weights of b nodes
        rho = ea / sea                                                 # (I, V, J, Q) posterior weights of u nodes
        r = rho * (kk - nn * np.exp(lin - sp))
        s_ivj = r.sum(axis=3)                                          # (I, V, J)
        s_eta = (pi[:, None, :] * s_ivj).sum(axis=2)                   # (I, V)
        s_su = (pi[:, None, :, None] * r * self.zu).sum(axis=(1, 2, 3)) * su
        s_sb = (pi * ((self.B / sb) ** 2 - 1)).sum(axis=1)             # d/dlog sb of the prior density
        G = np.hstack([self.onehot * s_eta.sum(axis=1, keepdims=True), s_eta[:, 1:], s_sb[:, None], s_su[:, None]])
        return ll, G


def fit(k, n, cell, qb: int = 9, qu: int = 11, start=None, hessian: bool = True) -> GLMMFit:
    """Maximum-likelihood fit. k, n: (items, wordings) correct and total responses; cell: (items,) cell labels."""
    m = _Model(k, n, cell, qb, qu)
    theta0 = m.start() if start is None else np.asarray(start, float)
    m.centre(theta0)

    def f(th):
        ll, G = m.loglik(th, scores=True)
        return -ll, -G.sum(axis=0)

    bounds = [(None, None)] * (m.P - 2) + [(-4.0, 2.5), (-4.0, 2.5)]
    res = minimize(f, theta0, jac=True, method="L-BFGS-B", bounds=bounds,
                   options={"maxiter": 500, "gtol": 1e-6, "ftol": 1e-12})
    th = res.x
    # recentre at the estimate and polish, so the quadrature is accurate where it matters
    m.centre(th)
    res2 = minimize(f, th, jac=True, method="L-BFGS-B", bounds=bounds,
                    options={"maxiter": 200, "gtol": 1e-7, "ftol": 1e-13})
    th = res2.x
    ll, G = m.loglik(th, scores=True)
    if hessian:
        H = np.zeros((m.P, m.P))
        g0 = G.sum(axis=0)
        for j in range(m.P):
            h = 1e-5 * max(1.0, abs(th[j]))
            e = th.copy()
            e[j] += h
            H[:, j] = (m.loglik(e, scores=True)[1].sum(axis=0) - g0) / h
        H = 0.5 * (H + H.T)
        try:
            cov = np.linalg.inv(-H)
        except np.linalg.LinAlgError:
            cov = np.full((m.P, m.P), np.nan)
        cov_r = cov @ (G.T @ G) @ cov
    else:
        cov = cov_r = np.full((m.P, m.P), np.nan)
    return GLMMFit(th, cov, cov_r, ll + m.const, bool(res.success and res2.success),
                   int(res.nit + res2.nit), m.C, m.I)
