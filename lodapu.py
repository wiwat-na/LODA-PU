"""LODA-PU: Latent-Onset Delay-Aware PU learning, and the baselines it is compared with.

Notation: account v, onset tau_v (first illicit tx, latent for unlabeled accounts), reporting delay d_v,
label cut-off T. A mule is labeled iff tau_v + d_v <= T and it is kept by the constant reporting rate c, so
    e_v = P(s_v = 1 | y_v = 1, x_v) = c * E_q[F_d(T - tau_v)]
LODA-PU (1) fits F_d from labeled mules with a right-truncation-corrected likelihood, (2) fits a discrete-time
onset hazard on causal 6-hour slot features (inverse-probability weighted by 1/F_d(T - tau) to undo the
truncation of the labeled onsets), (3) runs SAR-PU EM with e_v.
"""
import os, copy, numpy as np, pandas as pd, lightgbm as lgb
from scipy import stats, optimize

DAY, SLOT = 1440, 360
LGB = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_child_samples=20, min_sum_hessian_in_leaf=1e-3,
           feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, verbose=-1, num_threads=4,
           deterministic=True, force_row_wise=True)   # bit-for-bit repeatable fits (review P0-05)
ROUNDS = 250
U_SUB = 150_000
EPS = 1e-6


# ---------------------------------------------------------------- 1. reporting-delay CDF, truncation-corrected
class Delay:
    """Parametric delay (days) fitted by truncated MLE: sum log f(d_i) - log F(b_i), b_i = T - tau_i."""
    FAMILIES = ("lognorm", "weibull", "expon")

    def __init__(self, fam, par):
        self.fam, self.par = fam, par

    def cdf(self, x):
        x = np.maximum(np.asarray(x, float), 0)
        f, p = self.fam, self.par
        if f == "lognorm": return stats.lognorm.cdf(x, p[1], scale=np.exp(p[0]))
        if f == "weibull": return stats.weibull_min.cdf(x, p[0], scale=p[1])
        return stats.expon.cdf(x, scale=p[0])

    def logpdf(self, x):
        f, p = self.fam, self.par
        if f == "lognorm": return stats.lognorm.logpdf(x, p[1], scale=np.exp(p[0]))
        if f == "weibull": return stats.weibull_min.logpdf(x, p[0], scale=p[1])
        return stats.expon.logpdf(x, scale=p[0])

    def median(self):
        # diagnostic only; a degenerate fit (cdf < 0.5 up to 1e4) returns inf instead of crashing the run
        g = lambda z: self.cdf(z) - 0.5
        if not (g(1e-6) < 0 < g(1e4)): return float("inf") if g(1e4) < 0 else 0.0
        return float(optimize.brentq(g, 1e-6, 1e4))

    @staticmethod
    def fit(d, b, family=None, truncated=True):
        d = np.maximum(np.asarray(d, float), 1e-4); b = np.asarray(b, float)
        best = None
        for fam in ([family] if family else Delay.FAMILIES):
            def unpack(th):
                if fam == "lognorm": return (th[0], np.exp(th[1]))
                if fam == "weibull": return (np.exp(th[0]), np.exp(th[1]))
                return (np.exp(th[0]),)
            def nll(th):
                m = Delay(fam, unpack(th))
                ll = m.logpdf(d).sum()
                if truncated: ll -= np.log(np.maximum(m.cdf(b), 1e-300)).sum()
                return -ll if np.isfinite(ll) else 1e12
            x0 = {"lognorm": [np.log(np.median(d)), 0.0], "weibull": [0.0, np.log(d.mean())], "expon": [np.log(d.mean())]}[fam]
            r = optimize.minimize(nll, x0, method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-6, fatol=1e-8))
            aic = 2 * r.fun + 2 * len(x0)
            if best is None or aic < best[0]: best = (aic, Delay(fam, unpack(r.x)))
        return best[1]


# ---------------------------------------------------------------- shared LightGBM helpers
def lgb_fit(X, y, w, seed, rounds=ROUNDS, **kw):
    return lgb.train({**LGB, **kw, "seed": seed}, lgb.Dataset(X, y, weight=w), rounds)


def weighted_set(lab, unl_sub, wU, scale, wL=None):
    """Labeled -> positive (weight wL, default 1). Each sampled unlabeled -> positive with weight w and negative with 1-w."""
    idx = np.concatenate([lab, unl_sub, unl_sub])
    y = np.concatenate([np.ones(len(lab)), np.ones(len(unl_sub)), np.zeros(len(unl_sub))])
    wt = np.concatenate([np.ones(len(lab)) if wL is None else wL, wU * scale, (1 - wU) * scale])
    keep = wt > 1e-8
    return idx[keep], y[keep], wt[keep]


# ---------------------------------------------------------------- 2. latent-onset hazard over causal slots
class OnsetModel:
    FEATS_EXCL = ("v", "k", "t_first")

    def __init__(self, slots, T):
        self.S, self.T = slots, T
        self.feats = [c for c in slots.columns if c not in self.FEATS_EXCL]

    def fit(self, lab_v, lab_tau, delay, seed, ipw=True):
        S = self.S
        kv = pd.Series(lab_tau // SLOT, index=lab_v)
        sub = S[S.v.isin(lab_v)].copy()
        sub["kon"] = kv.reindex(sub.v.values).values
        sub = sub[sub.k <= sub.kon]
        y = (sub.k == sub.kon).astype(int).values
        w = np.ones(len(sub))
        if ipw:   # labeled onsets are truncated: P(labeled | tau) proportional to F_d(T - tau)
            Fb = delay.cdf((self.T - pd.Series(lab_tau, index=lab_v).reindex(sub.v.values).values) / DAY)
            w = 1 / np.clip(Fb, 0.02, 1)
        self.m = lgb_fit(sub[self.feats].values, y, w, seed, rounds=150, num_leaves=15, learning_rate=0.05)
        self.n_train_mules = int(y.sum())
        return self

    def q(self):
        """q_v(k) = h_k prod_{j<k}(1-h_j), renormalised over v's active slots in the window."""
        S = self.S
        h = np.clip(self.m.predict(S[self.feats].values), 1e-4, 1 - 1e-4)
        surv_before = np.exp(pd.Series(np.log1p(-h)).groupby(S.v.values).cumsum().values - np.log1p(-h))
        qk = h * surv_before
        qk = qk / pd.Series(qk).groupby(S.v.values).transform("sum").values
        return qk

    def expected_F(self, delay, n):
        """e~_v = sum_k q_v(k) F_d(T - t_vk) for each account index in [0, n)."""
        qk = self.q()
        Fk = delay.cdf((self.T - self.S.t_first.values) / DAY)
        out = pd.Series(qk * Fk).groupby(self.S.v.values).sum()
        eF = np.full(n, np.nan); eF[out.index.values] = out.values
        kmap = pd.DataFrame({"v": self.S.v.values, "k": self.S.k.values, "q": qk})
        self.argmax_slot = kmap.loc[kmap.groupby("v").q.idxmax()].set_index("v").k
        return eF


def neighbour_label_feats(lv, slots, lab, tau_all):
    """Per (v, k): tx in slot k with a labeled counterparty after that counterparty's known onset, and cumulative."""
    labset = np.zeros(len(tau_all), bool); labset[lab] = True
    m = lv[labset[lv.cp.values]]
    m = m[m.t >= tau_all[m.cp.values]]
    c = m.groupby(["v", "k"]).size().rename("nbL_cnt")
    out = slots[["v", "k"]].merge(c.reset_index(), on=["v", "k"], how="left").fillna({"nbL_cnt": 0})
    out["nbL_cum"] = out.groupby("v").nbL_cnt.cumsum()
    return out.nbL_cnt.values.astype(np.float32), out.nbL_cum.values.astype(np.float32)


# ---------------------------------------------------------------- 3. SAR-PU EM with a given time factor e~_v
def naive_oof(X, s, rng, seed, K=3):
    """Calibrated out-of-fold P(s=1|x) for every training account + a model fitted on all."""
    n = len(s); g = np.zeros(n); fold = rng.integers(0, K, n)
    L = np.flatnonzero(s == 1); U = np.flatnonzero(s == 0)
    def fit(trn_mask, sd):
        Lk = L[trn_mask[L]]; Uk = U[trn_mask[U]]
        Us = Uk if len(Uk) <= U_SUB else rng.choice(Uk, U_SUB, replace=False)
        i = np.concatenate([Lk, Us]); y = np.r_[np.ones(len(Lk)), np.zeros(len(Us))]
        w = np.r_[np.ones(len(Lk)), np.full(len(Us), len(Uk) / len(Us))]
        return lgb_fit(X[i], y, w, sd)
    for k in range(K):
        g[fold == k] = fit(fold != k, seed * 10 + k).predict(X[fold == k])
    return g, fold, fit(np.ones(n, bool), seed * 10 + 9)


N_ITER = int(os.environ.get("N_ITER", 4))   # review P1-05: iteration sensitivity


def sar_em(X, s, eT, g, fold, rng, seed, n_iter=None, c_fixed=None, lab_w=None, checkpoints=None, stop_rule=None):
    """EM for f(x) = P(y=1|x) with e_v = c * eT_v. Returns OOF f, posterior w for unlabeled, c, final model.
    lab_w (optional, length n): weight of each labeled account in the M-step, e.g. proportional to 1/F_d(T - tau_v)
    so that the labeled positives stand for all positives and not only the early-onset, fast-reported ones."""
    n = len(s); L = np.flatnonzero(s == 1); U = np.flatnonzero(s == 0); K = fold.max() + 1
    n_iter = N_ITER if n_iter is None else n_iter
    lw = np.ones(n) if lab_w is None else lab_w
    c_en = g[L].mean()
    f = np.clip(g / max(c_en, EPS), 0, 0.999)
    hist = []; ck = {}; calm = 0; stop_it = None
    for it in range(n_iter + 1):
        c = c_fixed if c_fixed is not None else float(np.clip(len(L) / max((f * eT).sum(), EPS), 1e-3, 1))
        e = np.clip(c * eT, EPS, 1)
        w = np.where(s == 1, 1.0, f * (1 - e) / np.maximum(1 - f * e, EPS))
        h = dict(it=it, c=c, prior=float(f.mean()), df=float(np.abs(f - f_prev).mean()) if it else 0.0)
        if checkpoints is not None and it:   # review round 3 (R04): training-only traces
            h.update(dw=float(np.abs(w[U] - w_prev[U]).mean()), dc_rel=float(abs(c - hist[-1]["c"]) / max(hist[-1]["c"], EPS)),
                     rank_corr=float(stats.spearmanr(f[U][::50], f_prev[U][::50])[0]))
        hist.append(h)
        # checkpoints: refit the final model as a run with n_iter = it would, on a copy of the random stream, so the
        # checkpoint equals that run exactly and the remaining iterations are unaffected
        if checkpoints is not None and it:
            if stop_rule is not None and stop_it is None:
                calm = calm + 1 if (h["df"] < stop_rule[0] and h["dc_rel"] < stop_rule[1]) else 0
                if calm >= 2 or it == n_iter: stop_it = it
            if it in checkpoints or it == stop_it:
                r2 = copy.deepcopy(rng); Us2 = U if len(U) <= U_SUB else r2.choice(U, U_SUB, replace=False)
                i2, y2, wt2 = weighted_set(L, Us2, w[Us2], len(U) / len(Us2), lw[L])
                ck[it] = dict(w=w.copy(), c=c, model=lgb_fit(X[i2], y2, wt2, seed * 10 + 9), stop=(it == stop_it))
        f_prev, w_prev = f, w
        if it == n_iter: break
        fnew = np.zeros(n)
        for k in range(K):
            Uk = U[fold[U] != k]
            Us = Uk if len(Uk) <= U_SUB else rng.choice(Uk, U_SUB, replace=False)
            Lk = L[fold[L] != k]
            i, y, wt = weighted_set(Lk, Us, w[Us], len(Uk) / len(Us), lw[Lk])
            fnew[fold == k] = lgb_fit(X[i], y, wt, seed * 10 + k).predict(X[fold == k])
        f = np.clip(fnew, 0, 0.999)
    Us = U if len(U) <= U_SUB else rng.choice(U, U_SUB, replace=False)
    i, y, wt = weighted_set(L, Us, w[Us], len(U) / len(Us), lw[L])
    final = lgb_fit(X[i], y, wt, seed * 10 + 9)
    return dict(f=f, w=w, c=c, e=e, model=final, hist=hist, ck=ck, stop_it=stop_it)


# ---------------------------------------------------------------- baseline: DFM (Chapelle, KDD 2014)
def dfm(X, Z, s, elapsed, d_lab, g, fold, rng, seed, n_iter=4):
    """Delayed feedback model with an observed clock: P(s=1|x,e) = p(x)(1 - exp(-lambda(x) e)),
    lambda(x) = exp(theta' z), exponential delay, no reporting rate. p: LightGBM (Chapelle used logistic regression)."""
    n = len(s); L = np.flatnonzero(s == 1); U = np.flatnonzero(s == 0); K = fold.max() + 1
    Z1 = np.c_[np.ones(n), Z]
    p = np.clip(g / max(g[L].mean(), EPS), 0, 0.999)
    th = np.zeros(Z1.shape[1]); th[0] = -np.log(max(np.mean(d_lab), 1e-3))
    for it in range(n_iter + 1):
        lam = np.exp(np.clip(Z1 @ th, -20, 20))
        surv = np.exp(-lam * elapsed)
        w = np.where(s == 1, 1.0, p * surv / np.maximum(1 - p + p * surv, EPS))
        if it == n_iter: break
        def nll(t):
            eta = np.clip(Z1 @ t, -20, 20); lm = np.exp(eta)
            ll = (eta[L] - lm[L] * d_lab).sum() - (w[U] * lm[U] * elapsed[U]).sum()
            gr = Z1[L].T @ (1 - lm[L] * d_lab) - Z1[U].T @ (w[U] * lm[U] * elapsed[U])
            return -ll, -gr
        th = optimize.minimize(nll, th, jac=True, method="L-BFGS-B").x
        pn = np.zeros(n)
        for k in range(K):
            Uk = U[fold[U] != k]
            Us = Uk if len(Uk) <= U_SUB else rng.choice(Uk, U_SUB, replace=False)
            i, y, wt = weighted_set(L[fold[L] != k], Us, w[Us], len(Uk) / len(Us))
            pn[fold == k] = lgb_fit(X[i], y, wt, seed * 10 + k).predict(X[fold == k])
        p = np.clip(pn, 0, 0.999)
    Us = U if len(U) <= U_SUB else rng.choice(U, U_SUB, replace=False)
    i, y, wt = weighted_set(L, Us, w[Us], len(U) / len(Us))
    return dict(f=p, w=w, model=lgb_fit(X[i], y, wt, seed * 10 + 9), lam_median_days=float(np.median(1 / lam)))


class DelayAFT:
    """Covariate-dependent log-normal delay (accelerated failure time): log d = b0 + gamma'z + sigma*eps,
    fitted by the right-truncated likelihood sum log f(d_i|z_i) - log F(b_i|z_i). Reduces to Delay('lognorm') at gamma=0."""
    def __init__(self, b0, gam, sig):
        self.b0, self.gam, self.sig = b0, np.asarray(gam), sig

    def cdf(self, x, z):
        x = np.maximum(np.asarray(x, float), 1e-9)
        return stats.norm.cdf((np.log(x) - self.b0 - z @ self.gam) / self.sig)

    @staticmethod
    def fit(d, b, z, truncated=True):
        # truncated=False (review round 3, R06): same model, covariates and optimiser, without the -log F(b|z) term
        d = np.maximum(np.asarray(d, float), 1e-4); b = np.maximum(np.asarray(b, float), 1e-4); k = z.shape[1]
        ld, lb = np.log(d), np.log(b); tr = 1.0 if truncated else 0.0
        def nll(th):
            m = th[0] + z @ th[1:1 + k]; s = np.exp(th[-1])
            ll = stats.norm.logpdf((ld - m) / s) - np.log(s) - ld - tr * stats.norm.logcdf((lb - m) / s)
            return -ll.sum()
        x0 = np.r_[np.median(ld), np.zeros(k), 0.0]
        r = optimize.minimize(nll, x0, method="L-BFGS-B")
        m = DelayAFT(r.x[0], r.x[1:1 + k], float(np.exp(r.x[-1])))
        r0 = optimize.minimize(lambda t: nll(np.r_[t[0], np.zeros(k), t[1]]), x0[[0, -1]], method="L-BFGS-B")
        m.aic, m.aic_pooled = 2 * r.fun + 2 * (k + 2), 2 * r0.fun + 4      # pooled log-normal = gamma fixed at 0
        return m


# ---------------------------------------------------------------- review round 3 (R06): simple recency weights
def recency_weights(age, window, kind, ess_target):
    """Weights for labeled positives that depend only on their age b = T - tau (no delay model).
    u = 1 - b / window in [0, 1] (recent positives have u near 1); kind = lin: 1 + a*u, exp: exp(a*u),
    rank: 1 + a*percentile(u). The scale a >= 0 is chosen on training data only so that the ESS ratio of the
    weights equals ess_target (the ESS ratio of the truncation-corrected weights of the same scenario); weights are
    normalised to mean 1. Returns (weights, a)."""
    u = np.clip(1 - np.asarray(age, float) / window, 0, 1)
    if kind == "rank": u = stats.rankdata(u) / len(u)
    f = {"lin": lambda a: 1 + a * u, "exp": lambda a: np.exp(a * u), "rank": lambda a: 1 + a * u}[kind]
    ess = lambda w: w.sum() ** 2 / (w ** 2).sum() / len(w)
    lo, hi = 0.0, 1.0
    while ess(f(hi)) > ess_target and hi < 1e4: hi *= 2
    if ess(f(0.0)) <= ess_target: a = 0.0
    else:
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if ess(f(mid)) > ess_target else (lo, mid)
        a = (lo + hi) / 2
    w = f(a); return w / w.mean(), a
