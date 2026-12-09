"""Extra PU baselines: BaggingPU (Mordelet & Vert 2014), nnPU (Kiryo et al. 2017, MLP, true class prior given),
SAR-EM (Bekker et al. 2019) with observed propensity attributes. Each returns (score for train accounts used for
hidden-mule recovery, score for test accounts)."""
import numpy as np, torch
from sklearn.linear_model import LogisticRegression
import lodapu as LP


def bagging_pu(X, s, Xte, rng, seed, n_bags=20, lab_w=None, neg_w=None):
    """BaggingPU. LODA-Bag variant: lab_w = delay IPW weight of each labeled account (mean 1);
    neg_w = weight of each unlabeled account used as a negative (1 - posterior that it is an unreported positive)."""
    L = np.flatnonzero(s == 1); U = np.flatnonzero(s == 0)
    oob = np.zeros(len(s)); cnt = np.zeros(len(s)); te = np.zeros(len(Xte))
    for b in range(n_bags):
        Ub = rng.choice(U, len(L), replace=False)
        i = np.r_[L, Ub]; y = np.r_[np.ones(len(L)), np.zeros(len(Ub))]
        w = None
        if lab_w is not None or neg_w is not None:
            wl = np.ones(len(L)) if lab_w is None else lab_w[L]
            wu = np.ones(len(Ub)) if neg_w is None else neg_w[Ub]
            wu = wu * len(Ub) / max(wu.sum(), 1e-9)                    # keep the class balance of the bag
            w = np.r_[wl * len(L) / wl.sum(), wu]
        m = LP.lgb_fit(X[i], y, w, seed * 100 + b, rounds=100)
        out = np.ones(len(s), bool); out[Ub] = False; out[L] = False
        oob[out] += m.predict(X[out]); cnt[out] += 1
        te += m.predict(Xte) / n_bags
    return oob / np.maximum(cnt, 1), te


def _prep(X, Xte):
    f = lambda A: (lambda Z: np.sign(Z) * np.log1p(np.abs(Z)))(np.nan_to_num(A, nan=0.0, posinf=0.0, neginf=0.0))
    A, B = f(X), f(Xte); mu, sd = A.mean(0), A.std(0) + 1e-6
    return ((A - mu) / sd).astype(np.float32), ((B - mu) / sd).astype(np.float32)


LR = 1e-3
LOSS = "logistic"


def _nnpu_fit(XL, XU, prior, seed, epochs=20, bs=4096, beta=0.0, gamma=1.0):
    torch.manual_seed(seed)
    d = XL.shape[1]
    net = torch.nn.Sequential(torch.nn.Linear(d, 128), torch.nn.ReLU(), torch.nn.Linear(128, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1))
    opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=1e-5)
    XL, XU = torch.from_numpy(XL), torch.from_numpy(XU)
    loss = (lambda z, t: torch.nn.functional.softplus(-t * z)) if LOSS == "logistic" else (lambda z, t: torch.sigmoid(-t * z))
    g = torch.Generator().manual_seed(seed)
    nb = max(1, len(XU) // bs)
    for _ in range(epochs):
        pu = torch.randperm(len(XU), generator=g)
        for k in range(nb):
            xu = XU[pu[k * bs:(k + 1) * bs]]
            xl = XL[torch.randint(len(XL), (min(len(XL), 512),), generator=g)]
            zl, zu = net(xl).squeeze(1), net(xu).squeeze(1)
            r_pos = prior * loss(zl, 1).mean()
            r_neg = loss(zu, -1).mean() - prior * loss(zl, -1).mean()
            opt.zero_grad()
            if r_neg.item() < -beta:
                (-gamma * r_neg).backward()
            else:
                (r_pos + r_neg).backward()
            opt.step()
    net.eval()
    return lambda A: net(torch.from_numpy(A)).squeeze(1).detach().numpy()


def nnpu(X, s, Xte, prior, fold, seed):
    torch.set_num_threads(4)
    A, B = _prep(X, Xte)
    sc = np.zeros(len(s))
    for k in range(fold.max() + 1):
        tr = fold != k
        f = _nnpu_fit(A[tr & (s == 1)], A[tr & (s == 0)], prior, seed * 10 + k)
        sc[~tr] = f(A[~tr])
    f = _nnpu_fit(A[s == 1], A[s == 0], prior, seed * 10 + 9)
    return sc, f(B)


def sar_em_bd(X, Aprop, s, g, fold, rng, seed, n_iter=4):
    """SAR-EM: f(x) LightGBM, e(a) = logistic regression on propensity attributes a (observed: time since first
    activity, activity counts), both refitted in each EM iteration."""
    n = len(s); L = np.flatnonzero(s == 1); U = np.flatnonzero(s == 0); K = fold.max() + 1
    f = np.clip(g / max(g[L].mean(), LP.EPS), 0, 0.999)
    e = np.full(n, len(L) / max(f.sum(), 1))
    for it in range(n_iter + 1):
        w = np.where(s == 1, 1.0, f * (1 - e) / np.maximum(1 - f * e, LP.EPS))
        if it == n_iter: break
        # propensity M-step: among (expected) positives, labeled = 1, unlabeled positives = 0
        Ai = np.r_[Aprop[L], Aprop[U]]; yi = np.r_[np.ones(len(L)), np.zeros(len(U))]; wi = np.r_[np.ones(len(L)), w[U]]
        lr = LogisticRegression(C=1.0, max_iter=500).fit(Ai, yi, sample_weight=wi)
        e = np.clip(lr.predict_proba(Aprop)[:, 1], 1e-3, 1)
        fn = np.zeros(n)
        for k in range(K):
            Uk = U[fold[U] != k]
            Us = Uk if len(Uk) <= LP.U_SUB else rng.choice(Uk, LP.U_SUB, replace=False)
            i, y, wt = LP.weighted_set(L[fold[L] != k], Us, w[Us], len(Uk) / len(Us))
            fn[fold == k] = LP.lgb_fit(X[i], y, wt, seed * 10 + k).predict(X[fold == k])
        f = np.clip(fn, 0, 0.999)
    Us = U if len(U) <= LP.U_SUB else rng.choice(U, LP.U_SUB, replace=False)
    i, y, wt = LP.weighted_set(L, Us, w[Us], len(U) / len(Us))
    return w, LP.lgb_fit(X[i], y, wt, seed * 10 + 9), e


def dla_df(X, Aprop, s, fold, rng, seed, n_rounds=3):
    """DLA-DF (Saito et al. SIGIR 2020), adapted: a conversion model f(x) and a propensity model theta(a) on observed
    propensity attributes a (elapsed time since first activity + activity), learned alternately with IPS-weighted
    losses. Negative IPS weights (1 - s/theta) are clipped at 0, as in non-negative IPS. f: LightGBM, theta: logistic."""
    n = len(s); L = np.flatnonzero(s == 1); U = np.flatnonzero(s == 0); K = fold.max() + 1
    theta = np.full(n, 0.5); f = np.full(n, max(len(L) / n, 1e-3))
    def fit_f(trn_L, trn_U, th, sd):
        Us = trn_U if len(trn_U) <= LP.U_SUB else rng.choice(trn_U, LP.U_SUB, replace=False)
        i = np.r_[trn_L, Us]; y = np.r_[np.ones(len(trn_L)), np.zeros(len(Us))]
        w = np.r_[1 / np.clip(th[trn_L], 0.05, 1), np.full(len(Us), len(trn_U) / len(Us))]
        return LP.lgb_fit(X[i], y, w, sd)
    for r in range(n_rounds):
        fn = np.zeros(n)
        for k in range(K):
            fn[fold == k] = fit_f(L[fold[L] != k], U[fold[U] != k], theta, seed * 10 + k).predict(X[fold == k])
        f = np.clip(fn, 1e-4, 1)
        # propensity: labeled weighted 1/f (positive), unlabeled weight 1 (negative), clipped IPS
        Ai = np.r_[Aprop[L], Aprop[U]]; yi = np.r_[np.ones(len(L)), np.zeros(len(U))]
        wi = np.r_[1 / np.clip(f[L], 0.05, 1), np.ones(len(U))]
        theta = np.clip(LogisticRegression(max_iter=500).fit(Ai, yi, sample_weight=wi).predict_proba(Aprop)[:, 1], 1e-3, 1)
    return f, fit_f(L, U, theta, seed * 10 + 9)


def sign_features(edges_u, edges_v, n, X_rows, rows, hops=2):
    """SIGN (Frasca et al. 2020) propagation on the undirected training-window graph: [X, AX, A^2X] for `rows`,
    with row-normalised adjacency over all n nodes (non-candidate nodes carry zero features)."""
    import scipy.sparse as sp
    A = sp.coo_matrix((np.ones(len(edges_u), np.float32), (edges_u, edges_v)), shape=(n, n)).tocsr()
    A = ((A + A.T) > 0).astype(np.float32)
    deg = np.asarray(A.sum(1)).ravel(); A = sp.diags(1 / np.maximum(deg, 1)) @ A
    Xf = np.zeros((n, X_rows.shape[1]), np.float32)
    Xf[rows] = np.nan_to_num(X_rows, nan=0.0, posinf=0.0, neginf=0.0)
    outs, H = [Xf[rows]], Xf
    for _ in range(hops):
        H = A @ H; outs.append(H[rows])
    return np.hstack(outs)
