"""First LODA-PU experiment on AMLworld HI-Small.
Usage: python run_hi_small.py <datadir> <out.csv>
Env: MEANS (mean true delay, days), SIGMA (log-normal shape of the true delay), CS (reporting rate), SEEDS, METHODS."""
import os, sys, time, json, numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as ap, roc_auc_score as auc
from scipy import stats
import lodapu as LP
import baselines as BL

D, OUT = sys.argv[1], sys.argv[2]
DAY, SLOT = 1440, 360
T = int(os.environ.get("TEND_MIN", 5 * 1440))      # label cut-off = end of the training window (minutes)
MEANS = [float(x) for x in os.environ.get("MEANS", "1,2").split(",")]
SIGMA = float(os.environ.get("SIGMA", 1.0))
CS = [float(x) for x in os.environ.get("CS", "0.3").split(",")]
SEEDS = [int(x) for x in os.environ.get("SEEDS", "0,1,2").split(",")]
MODE = os.environ.get("DELAY_MODE", "iid")      # iid | illicit (more illicit tx -> reported sooner)
BETA = float(os.environ.get("BETA", 1.0))
IPW_FLOOR = float(os.environ.get("IPW_FLOOR", 0.05))
EXTRA = os.environ.get("EXTRA", "0") == "1"
RNG_PROTOCOL = int(os.environ.get("RNG_PROTOCOL", 2))
METHODS = os.environ.get("METHODS", "naive,scar,dfm,obsclock,loda,loda_cknown,oracle_onset,oracle_e").split(",")

acc = pd.read_parquet(f"{D}/accounts.parquet"); n = len(acc)
onset, first_act = acc.onset.values, acc.first_active.values
tr = pd.read_parquet(f"{D}/win_train.parquet"); te = pd.read_parquet(f"{D}/win_test.parquet")
FEATS = [c for c in tr.columns if c not in ("acct_idx", "y_window")]
te = te.reindex(columns=tr.columns)
Xtr, Xte = tr[FEATS].values.astype(np.float32), te[FEATS].values.astype(np.float32)
vtr, ytr = tr.acct_idx.values, tr.y_window.values
pos_tr = {v: i for i, v in enumerate(vtr)}
slots0 = pd.read_parquet(f"{D}/slots_train.parquet")
tx = pd.read_parquet(f"{D}/tx.parquet", columns=["t", "s", "d", "usd", "fmt", "xbank", "xcur", "label"])
w = tx[(tx.t < T) & (tx.s != tx.d)]
lv = pd.DataFrame({"v": np.r_[w.s.values, w.d.values], "cp": np.r_[w.d.values, w.s.values], "t": np.r_[w.t.values, w.t.values]})
lv["k"] = (lv.t // SLOT).astype(np.int16)
tx_ill = tx[tx.label == 1][["t", "s", "d"]]
TE_LO = int(os.environ.get("TE_LO_MIN", T)); TE_HI = int(os.environ.get("TE_HI_MIN", 2 * T))
tx_te = tx[(tx.t >= TE_LO) & (tx.t < TE_HI) & (tx.s != tx.d)][["s", "d"]]
SIGN_TR = SIGN_TE = None
GNN = None
if "pugnn" in METHODS:      # compact train / test window graphs (only nodes touching a candidate account)
    import torch, pugnn as PG
    _f = lambda A: (lambda Z: np.sign(Z) * np.log1p(np.abs(Z)))(np.nan_to_num(A, nan=0.0, posinf=0.0, neginf=0.0))
    _A = _f(Xtr); _st = (_A.mean(0), _A.std(0) + 1e-6); del _A
    _ea_mu = None
    def _graph(wd, rows, X):
        global _ea_mu
        nodes = np.unique(np.r_[wd.s.values, wd.d.values, rows]); mp = np.full(n, -1); mp[nodes] = np.arange(len(nodes))
        Xn = PG.prep_nodes(len(nodes), [mp[rows]], [X], stats=_st)
        ei = torch.as_tensor(np.vstack([mp[wd.s.values], mp[wd.d.values]]), dtype=torch.long)
        la = np.log1p(wd.usd.values.astype(np.float64))
        if _ea_mu is None: _ea_mu = (la.mean(), la.std() + 1e-9)
        ea = torch.as_tensor(((la - _ea_mu[0]) / _ea_mu[1])[:, None], dtype=torch.float32)
        return Xn, ei, ea, mp[rows]
    _wte = tx[(tx.t >= TE_LO) & (tx.t < TE_HI) & (tx.s != tx.d)]
    GNN = (_graph(w, vtr, Xtr), _graph(_wte, te.acct_idx.values, Xte)); del _wte
del tx, w
# DFM delay covariates: a few standardised log features
ZC = ["out_cnt", "in_cnt", "deg", "out_uniq_cp", "in_uniq_cp", "n_slots"]
Z = np.log1p(np.nan_to_num(tr[ZC].values.clip(0)))
Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-9)


def true_delay(mean):
    mu = np.log(mean) - SIGMA ** 2 / 2
    return mu, LP.Delay("lognorm", (mu, SIGMA))


def topk_recall(y, s, frac):
    k = max(1, int(frac * len(y))); o = np.argsort(-s)[:k]
    return y[o].sum() / max(1, y.sum())


def test_metrics(score, lab_acc):
    keep = ~np.isin(te.acct_idx.values, lab_acc)
    y, s = te.y_window.values[keep], score[keep]
    o = onset[te.acct_idx.values[keep]]
    new = (o < 0) | (o >= T)            # accounts with no illicit activity before the cut-off
    out = {}
    for nm, m in (("all", np.ones(len(y), bool)), ("new", new)):
        out[f"test_{nm}_auprc"] = ap(y[m], s[m]); out[f"test_{nm}_auroc"] = auc(y[m], s[m])
        out[f"test_{nm}_r1"] = topk_recall(y[m], s[m], 0.01)
        if EXTRA:
            yy, ss = y[m], s[m]; o = np.argsort(-ss); cy = np.cumsum(yy[o])
            out[f"test_{nm}_n"] = int(len(yy)); out[f"test_{nm}_prev"] = float(yy.mean())
            for K in (100, 500, 1000, 2000):
                out[f"test_{nm}_p@{K}"] = float(cy[K - 1] / K); out[f"test_{nm}_rec@{K}"] = float(cy[K - 1] / max(1, yy.sum()))
            k1 = max(1, int(0.01 * len(yy))); out[f"test_{nm}_lift1"] = float((cy[k1 - 1] / k1) / max(yy.mean(), 1e-12))
            prec = cy / np.arange(1, len(yy) + 1); rec = cy / max(1, yy.sum())
            grid = np.linspace(0.02, 1, 50)
            out[f"test_{nm}_pr"] = json.dumps([round(float(prec[rec >= g].max()) if (rec >= g).any() else 0.0, 5) for g in grid])
    return out


def ece(y, p, nb=10):
    b = np.minimum((np.clip(p, 0, 1) * nb).astype(int), nb - 1)
    return float(sum(abs(y[b == k].mean() - p[b == k].mean()) * (b == k).mean() for k in range(nb) if (b == k).any()))


VARIANTS = {f"em_{cl}_{ip}": (cl, ip, None) for cl in ("const", "obs", "unif", "haz", "orc") for ip in (0, 1)}
VARIANTS.update({"cfix_1": ("haz", 1, 1.0), "cfix_05": ("haz", 1, 0.5), "cfix_2": ("haz", 1, 2.0)})
# review P0-04: weights from an untruncated delay fit ("u") or from the true inclusion probability ("o"), same backbone
VARIANTS.update({f"em_{cl}_{ip}": (cl, ip, None) for cl in ("const", "haz") for ip in ("u", "o")})
BAGW = ("bag_w_u", "bag_w_t", "bag_w_o")
# review round 3 (R06): simple recency weights (age only, no delay model), ESS matched to the truncated weights
RECW = {f"{b}_{k}": (b, k) for b in ("em_const", "bag_w") for k in ("lin", "exp", "rank")}

# run manifest (review P0-05): settings, input and code hashes, package versions; one file per output CSV
import hashlib, platform, importlib.metadata as _im
def _sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""): h.update(blk)
    return h.hexdigest()[:16]
_here = os.path.dirname(os.path.abspath(__file__))
_man = dict(out=OUT, data=D, env={k: v for k, v in os.environ.items() if k in ("TEND_MIN", "TE_LO_MIN", "TE_HI_MIN", "MEANS", "SIGMA", "CS", "SEEDS",
            "DELAY_MODE", "BETA", "IPW_FLOOR", "EXTRA", "METHODS", "RNG_PROTOCOL", "FIT_FAMILY", "N_ITER", "PUGNN_LOSS", "GNN_EPOCHS", "GNN_LR", "GNN_H")},
            rng_protocol=RNG_PROTOCOL, python=platform.python_version(),
            packages={p: _im.version(p) for p in ("numpy", "pandas", "scipy", "scikit-learn", "lightgbm")},
            data_sha256={f: _sha(os.path.join(D, f)) for f in sorted(os.listdir(D)) if f.endswith(".parquet")},
            code_sha256={f: _sha(os.path.join(_here, f)) for f in ("run_hi_small.py", "lodapu.py", "baselines.py", "features.py")},
            started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
with open(OUT + ".manifest.json", "a") as fh: fh.write(json.dumps(_man) + "\n")

rows = []
done = set()
if os.path.exists(OUT):
    prev = pd.read_csv(OUT); rows = prev.to_dict("records")
    done = set(zip(prev["mean"], prev["c"], prev.seed, prev.method))
for mean in MEANS:
    for c in CS:
        for seed in SEEDS:
            rng = np.random.default_rng(10_000 + 1000 * seed + int(100 * c) + int(10 * mean))
            mu, Ftrue = true_delay(mean)
            M = np.flatnonzero(ytr == 1); tau = onset[vtr[M]]
            assert (tau >= 0).all() and (tau < T).all()
            scale = np.ones(len(M))
            if MODE == "illicit":
                Lt = tx_ill[tx_ill.t < T]
                nill = pd.concat([Lt.s, Lt.d]).value_counts().reindex(vtr[M]).fillna(0).values
                z = np.log1p(nill); z = (z - z.mean()) / (z.std() + 1e-9)
                scale = np.exp(-BETA * z); scale /= scale.mean()
            elif MODE == "activity":   # review P1-01/P2-01: delay tied to an observed covariate (training-window activity)
                act = np.nan_to_num(tr.out_cnt.values[M]) + np.nan_to_num(tr.in_cnt.values[M])
                z = np.log1p(act); z = (z - z.mean()) / (z.std() + 1e-9)
                scale = np.exp(-BETA * z); scale /= scale.mean()
            dl = rng.lognormal(mu, SIGMA, len(M)) * DAY * scale
            Ftrue_v = lambda x: Ftrue.cdf(x / scale)
            rep = tau + dl <= T
            keep = rep & (rng.random(len(M)) < c)
            L = M[keep]; s = np.zeros(len(vtr), int); s[L] = 1
            labv, labtau, labd = vtr[L], onset[vtr[L]], dl[keep] / DAY
            hidden = (ytr == 1) & (s == 0)
            base = dict(mode=MODE, beta=BETA if MODE != "iid" else 0, mean=mean, sigma=SIGMA, c=c, seed=seed, n_mules=len(M), n_reported=int(rep.sum()), n_labeled=len(L),
                        frac_hidden=float(hidden.sum() / len(M)))
            print(json.dumps(base), flush=True)
            # (1) delay CDF from labeled: truncation-corrected vs naive (diagnostic)
            Fhat = LP.Delay.fit(labd, (T - labtau) / DAY, family=os.environ.get("FIT_FAMILY") or None)
            Fnaive = LP.Delay.fit(labd, (T - labtau) / DAY, truncated=False)
            grid = np.linspace(0.01, 5, 200)
            dly = dict(F_family=Fhat.fam, F_median=Fhat.median(), F_true_median=Ftrue.median(), F_naive_median=Fnaive.median(),
                       F_ks=float(np.abs(Fhat.cdf(grid) - Ftrue.cdf(grid)).max()),
                       F_naive_ks=float(np.abs(Fnaive.cdf(grid) - Ftrue.cdf(grid)).max()))
            # (2) onset model with scenario-specific neighbour-label features
            sl = slots0.copy()
            sl["nbL_cnt"], sl["nbL_cum"] = LP.neighbour_label_feats(lv, sl, labv, onset)
            t0 = time.time()
            om = LP.OnsetModel(sl, T).fit(labv, labtau, Fhat, seed)
            eT_all = om.expected_F(Fhat, n)
            fill = np.nanmean(eT_all)
            eT_loda = np.nan_to_num(eT_all[vtr], nan=fill)
            kt = (onset[vtr[M]] // SLOT)
            kh = om.argmax_slot.reindex(vtr[M]).values
            dly.update(onset_slot_mae=float(np.nanmean(np.abs(kh - kt))), onset_slot_acc=float(np.nanmean(kh == kt)), t_onset=time.time() - t0)
            # q x true F (for oracle_e on non-mules)
            eT_qtrue = np.nan_to_num(om.expected_F(Ftrue, n)[vtr], nan=fill)
            # observed clock: first activity replaces the onset
            fa = first_act[vtr]
            Fobs = LP.Delay.fit((labtau + labd * DAY - first_act[labv]) / DAY, (T - first_act[labv]) / DAY)
            eT_obs = Fobs.cdf((T - fa) / DAY)
            eT_orc = eT_loda.copy(); eT_orc[M] = Fhat.cdf((T - tau) / DAY)
            # uniform onset: q_v uniform over v's active slots (no hazard model)
            _fu = pd.Series(Fhat.cdf((T - sl.t_first.values) / DAY)).groupby(sl.v.values).mean()
            eT_unif = np.full(n, np.nan); eT_unif[_fu.index.values] = _fu.values
            eT_unif = np.nan_to_num(eT_unif[vtr], nan=float(np.nanmean(eT_unif)))
            eT_true = eT_qtrue.copy(); eT_true[M] = Ftrue_v((T - tau) / DAY)
            e_true_M = c * Ftrue_v((T - tau) / DAY)
            # covariate-dependent delay (AFT on the observed activity covariates Z), averaged over the latent onset
            Fx = LP.DelayAFT.fit(labd, (T - labtau) / DAY, Z[L])
            Zacc = np.zeros((n, Z.shape[1])); Zacc[vtr] = Z
            qk = om.q(); Sv = sl.v.values
            Fk = Fx.cdf((T - sl.t_first.values) / DAY, Zacc[Sv])
            ex = pd.Series(qk * Fk).groupby(Sv).sum()
            eT_x = np.full(n, np.nan); eT_x[ex.index.values] = ex.values
            eT_x = np.nan_to_num(eT_x[vtr], nan=float(np.nanmean(eT_x)))
            Fx_lab = Fx.cdf((T - labtau) / DAY, Z[L])
            dly.update(aic_aft=Fx.aic, aic_pooled=Fx.aic_pooled)
            g, fold, naive_model = LP.naive_oof(Xtr, s, rng, seed)
            # review round 3 (R03): fingerprints of the label vector and the cross-fitting folds shared by all methods
            _fp = lambda a: hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]
            dly.update(labels_sha=_fp(s.astype(np.int8)), folds_sha=_fp(fold.astype(np.int16)))
            _iw = 1 / np.clip(Fhat.cdf((T - onset[vtr[L]]) / DAY), 0.05, 1); w_sel = np.ones(len(vtr)); w_sel[L] = _iw / _iw.mean()
            # candidate reporting-rate estimators (Elkan-Noto, and its SAR form g_v / e~_v on labeled accounts)
            eTL = Fhat.cdf((T - onset[vtr[L]]) / DAY)
            dly.update(c_en=float(g[L].mean()), c_en_sar=float(np.mean(g[L] / np.clip(eTL, 0.05, 1))),
                       c_en_sar_top=float(np.quantile(g[L] / np.clip(eTL, 0.05, 1), 0.9)))
            for meth in METHODS:
                if (mean, c, seed, meth) in done: continue
                t0 = time.time(); r = dict(base, method=meth, **dly); o = None
                # method options after "@" (review P1-04/P1-05), e.g. em_haz_1@floor=0.01 or em_haz_1@it=8
                meth, _, _opt = meth.partition("@"); _opt = dict(kv.split("=") for kv in _opt.split(";") if kv)
                flr = float(_opt.get("floor", IPW_FLOOR)); nit = int(_opt["it"]) if "it" in _opt else None
                if _opt: r.update(floor=flr, n_iter=nit if nit is not None else LP.N_ITER)
                # random-stream protocol (review P0-05): labels and folds come from the scenario stream above; every method
                # then gets a fresh stream with the same seed (common random numbers), so a method's result does not
                # depend on which methods ran before it in the same call. RNG_PROTOCOL=1 restores the old shared stream.
                if RNG_PROTOCOL == 2: rng = np.random.default_rng([10_000 + 1000 * seed + int(100 * c) + int(10 * mean), 1])
                if meth == "aiconly":
                    rows.append(r); pd.DataFrame(rows).to_csv(OUT, index=False); continue
                if "trace" in _opt:
                    # review round 3 (R04): one run of n_iter = trace iterations with pre-specified checkpoints and a
                    # training-only stopping rule (mean |change| of f < 1e-3 and relative change of c < 1e-2 in two
                    # consecutive iterations); writes one row per checkpoint, method "<name>@ck=<it>" and "<name>@stop"
                    if (mean, c, seed, f"{meth}@ck={int(_opt['trace'])}") in done: continue
                    clock, ipw, _ = VARIANTS[meth]
                    Fl = Fhat.cdf((T - onset[vtr[L]]) / DAY); iw = 1 / np.clip(Fl, flr, 1)
                    lw = np.ones(len(vtr)); lw[L] = iw / iw.mean() if ipw else 1.0
                    eT = dict(const=np.ones(len(vtr)), haz=eT_loda)[clock]
                    nmax = int(_opt["trace"]); cks = [k for k in (1, 2, 4, 8, 16, 32, 64) if k <= nmax]
                    o = LP.sar_em(Xtr, s, eT, g, fold, rng, seed, lab_w=lw if ipw else None, n_iter=nmax, checkpoints=cks, stop_rule=(1e-3, 1e-2))
                    U = s == 0
                    for k, ckd in sorted(o["ck"].items()):
                        for nm in ([f"{meth}@ck={k}"] if k in cks else []) + ([f"{meth}@stop"] if ckd["stop"] else []):
                            rr = dict(r, method=nm, n_iter=k, c_hat=ckd["c"], stop_it=o["stop_it"], trace=json.dumps(o["hist"][:k + 1]))
                            ts = ckd["model"].predict(Xte); hw = ckd["w"]
                            rr.update(hidden_auprc=ap(hidden[U], hw[U]), **test_metrics(ts, labv), secs=time.time() - t0)
                            rows.append(rr)
                    pd.DataFrame(rows).to_csv(OUT, index=False)
                    print(meth, "trace done, stop at", o["stop_it"], flush=True)
                    continue
                if meth in VARIANTS or meth == "naive_ipw":
                    # factorial ablation: onset model (const/obs/unif/haz/orc) x IPW of labeled positives (0/1),
                    # and c sensitivity (cfix_<mult>: c fixed at mult x true c, LODA-IPW otherwise)
                    clock, ipw, cmul = VARIANTS.get(meth, ("haz", 1, None))
                    if clock == "obs": Fl = Fobs.cdf((T - first_act[labv]) / DAY)
                    elif ipw == "u": Fl = Fnaive.cdf((T - onset[vtr[L]]) / DAY)
                    elif ipw == "o": Fl = Ftrue_v((T - tau) / DAY)[keep]
                    else: Fl = Fhat.cdf((T - onset[vtr[L]]) / DAY)
                    iw = 1 / np.clip(Fl, flr, 1); lw = np.ones(len(vtr)); lw[L] = iw / iw.mean() if ipw else 1.0
                    wl = lw[L]
                    r.update(ess_ratio=float(wl.sum() ** 2 / (wl ** 2).sum() / len(wl)), w_q50=float(np.quantile(wl, .5)),
                             w_q90=float(np.quantile(wl, .9)), w_q99=float(np.quantile(wl, .99)), w_max=float(wl.max()),
                             frac_floor=float((Fl <= flr).mean()))
                    if meth == "naive_ipw":     # IPW-only LightGBM: labeled (IPW weights) vs unlabeled, no EM, no propensity
                        Uu = np.flatnonzero(s == 0); Us = Uu if len(Uu) <= LP.U_SUB else rng.choice(Uu, LP.U_SUB, replace=False)
                        hs = np.zeros(len(vtr))
                        for k in range(fold.max() + 1):
                            Lk, Uk = L[fold[L] != k], Us[fold[Us] != k]
                            i = np.r_[Lk, Uk]; yy = np.r_[np.ones(len(Lk)), np.zeros(len(Uk))]
                            ww = np.r_[lw[Lk], np.full(len(Uk), len(Uu) / len(Us))]
                            hs[fold == k] = LP.lgb_fit(Xtr[i], yy, ww, seed * 10 + k).predict(Xtr[fold == k])
                        i = np.r_[L, Us]; yy = np.r_[np.ones(len(L)), np.zeros(len(Us))]; ww = np.r_[lw[L], np.full(len(Us), len(Uu) / len(Us))]
                        hid_score, test_score = hs, LP.lgb_fit(Xtr[i], yy, ww, seed * 10 + 9).predict(Xte)
                    else:
                        eT = dict(const=np.ones(len(vtr)), obs=eT_obs, unif=eT_unif, haz=eT_loda, orc=eT_orc)[clock]
                        cf = None if cmul is None else min(1.0, cmul * c)
                        o = LP.sar_em(Xtr, s, eT, g, fold, rng, seed, c_fixed=cf, lab_w=lw if ipw else None, n_iter=nit)
                        hid_score, test_score = o["w"], o["model"].predict(Xte)
                        eM = o["e"][M]; Uh = s == 0
                        r.update(c_hat=o["c"], prior_hat=o["hist"][-1]["prior"], prior_true=float(ytr.mean()),
                                 e_mae=float(np.abs(eM - e_true_M).mean()), e_spearman=float(stats.spearmanr(eM, e_true_M)[0]),
                                 e_mae_hidden=float(np.abs(eM[~keep] - e_true_M[~keep]).mean()),
                                 hist=json.dumps(o["hist"]), brier_hidden=float(np.mean((o["w"][Uh] - hidden[Uh]) ** 2)),
                                 ece_hidden=ece(hidden[Uh], o["w"][Uh]),
                                 prior_err=float(o["hist"][-1]["prior"] / ytr.mean()))
                        if clock in ("haz", "orc", "unif"):   # onset accuracy of the time factor on hidden mules
                            r.update(eT_mae_hidden=float(np.abs(eT[M][~keep] - Ftrue_v((T - tau) / DAY)[~keep]).mean()))
                elif meth in RECW:
                    bb, kind = RECW[meth]
                    Ft = Fhat.cdf((T - onset[vtr[L]]) / DAY); iwt = 1 / np.clip(Ft, flr, 1); iwt = iwt / iwt.mean()
                    ess_t = float(iwt.sum() ** 2 / (iwt ** 2).sum() / len(iwt))
                    wl, a = LP.recency_weights((T - onset[vtr[L]]) / DAY, T / DAY, kind, ess_t)
                    lw = np.ones(len(vtr)); lw[L] = wl
                    r.update(ess_ratio=float(wl.sum() ** 2 / (wl ** 2).sum() / len(wl)), ess_target=ess_t, w_scale=a,
                             w_max=float(wl.max()), w_q99=float(np.quantile(wl, .99)),
                             w_spearman_trunc=float(stats.spearmanr(wl, iwt)[0]))
                    if bb == "bag_w":
                        hid_score, test_score = BL.bagging_pu(Xtr, s, Xte, rng, seed, lab_w=lw)
                    else:
                        o = LP.sar_em(Xtr, s, np.ones(len(vtr)), g, fold, rng, seed, lab_w=lw, n_iter=nit)
                        hid_score, test_score = o["w"], o["model"].predict(Xte)
                        r.update(c_hat=o["c"])
                elif meth == "naive":
                    hid_score, test_score = g, naive_model.predict(Xte)
                elif meth == "dfm":
                    el = (T - fa) / DAY
                    dlab = (labtau + labd * DAY - first_act[labv]) / DAY
                    o = LP.dfm(Xtr, Z, s, el, dlab, g, fold, rng, seed)
                    hid_score, test_score = o["w"], o["model"].predict(Xte)
                    r.update(dfm_delay_median=o["lam_median_days"])
                elif meth == "bagging":
                    hid_score, test_score = BL.bagging_pu(Xtr, s, Xte, rng, seed)
                elif meth in BAGW:   # BaggingPU with labeled weights from untruncated / truncated (pooled) / true inclusion prob.
                    FlL = {"bag_w_u": lambda: Fnaive.cdf((T - onset[vtr[L]]) / DAY), "bag_w_t": lambda: Fhat.cdf((T - onset[vtr[L]]) / DAY),
                           "bag_w_o": lambda: Ftrue_v((T - tau) / DAY)[keep]}[meth]()
                    lw = np.ones(len(vtr)); iw = 1 / np.clip(FlL, flr, 1); lw[L] = iw / iw.mean(); wl = lw[L]
                    r.update(ess_ratio=float(wl.sum() ** 2 / (wl ** 2).sum() / len(wl)), w_q99=float(np.quantile(wl, .99)),
                             w_max=float(wl.max()), frac_floor=float((FlL <= flr).mean()))
                    hid_score, test_score = BL.bagging_pu(Xtr, s, Xte, rng, seed, lab_w=lw)
                elif meth == "nnpu":
                    hid_score, test_score = BL.nnpu(Xtr, s, Xte, float(ytr.mean()), fold, seed)
                elif meth in ("bag_ipw", "bag_ipw_neg", "bag_oracle"):
                    use_x = Fx.aic < Fx.aic_pooled - 2
                    if meth == "bag_oracle": FlL, eTm = Ftrue_v((T - tau) / DAY)[keep], eT_true
                    else: FlL, eTm = (Fx_lab, eT_x) if use_x else (Fhat.cdf((T - onset[vtr[L]]) / DAY), eT_loda)
                    lw = np.ones(len(vtr)); iw = 1 / np.clip(FlL, IPW_FLOOR, 1); lw[L] = iw / iw.mean()
                    nw = None
                    if meth != "bag_ipw":
                        o = LP.sar_em(Xtr, s, eTm, g, fold, rng, seed, lab_w=lw, c_fixed=c if meth == "bag_oracle" else None)
                        nw = 1 - o["w"]
                    hid_score, test_score = BL.bagging_pu(Xtr, s, Xte, rng, seed, lab_w=lw, neg_w=nw)
                    r.update(use_aft=bool(use_x))
                elif meth == "dladf":
                    hid_score, mdl = BL.dla_df(Xtr, np.c_[(T - fa) / DAY, Z], s, fold, rng, seed)
                    test_score = mdl.predict(Xte)
                elif meth == "sign_nnpu":
                    if SIGN_TR is None:
                        SIGN_TR = BL.sign_features(lv.v.values, lv.cp.values, n, Xtr, vtr)
                        wte = tx_te
                        SIGN_TE = BL.sign_features(wte.s.values, wte.d.values, n, Xte, te.acct_idx.values)
                    hid_score, test_score = BL.nnpu(SIGN_TR, s, SIGN_TE, float(ytr.mean()), fold, seed)
                elif meth == "pugnn":
                    (Xa, ea_, eaa, ra), (Xb, eb_, eba, rb) = GNN
                    hid_score, test_score, nep = PG.pu_gnn(Xa, ea_, ra, s, float(ytr.mean()), Xb, eb_, rb, seed,
                                                           ea_tr=eaa, ea_te=eba, epochs=int(os.environ.get("GNN_EPOCHS", 300)),
                                                           lr=float(os.environ.get("GNN_LR", 5e-3)), h=int(os.environ.get("GNN_H", 64)),
                                                           eval_every=int(os.environ.get("GNN_EVAL", 1)))
                    r.update(gnn_epochs=nep, gnn_loss=PG.LOSS)
                elif meth == "sar_em_bd":
                    Ap = np.c_[(T - fa) / DAY, Z]
                    hid_score, mdl, e_bd = BL.sar_em_bd(Xtr, Ap, s, g, fold, rng, seed)
                    test_score = mdl.predict(Xte)
                    r.update(e_mae=float(np.abs(e_bd[M] - e_true_M).mean()), e_spearman=float(stats.spearmanr(e_bd[M], e_true_M)[0]))
                elif meth in ("loda_ipw", "oracle_ipw", "lodax_ipw"):
                    # labeled onsets are known: weight labeled positives by 1/F_d(T - tau) (normalised to mean 1)
                    Fl = {"loda_ipw": lambda: Fhat.cdf((T - onset[vtr[L]]) / DAY), "lodax_ipw": lambda: Fx_lab,
                          "oracle_ipw": lambda: Ftrue_v((T - tau) / DAY)[keep]}[meth]()
                    lw = np.ones(len(vtr)); iw = 1 / np.clip(Fl, IPW_FLOOR, 1); lw[L] = iw / iw.mean()
                    eT = {"loda_ipw": eT_loda, "lodax_ipw": eT_x, "oracle_ipw": eT_true}[meth]
                    o = LP.sar_em(Xtr, s, eT, g, fold, rng, seed, c_fixed=c if meth == "oracle_ipw" else None, lab_w=lw)
                    hid_score, test_score = o["w"], o["model"].predict(Xte)
                    eM = o["e"][M]
                    r.update(c_hat=o["c"], prior_hat=o["hist"][-1]["prior"], prior_true=float(ytr.mean()),
                             e_mae=float(np.abs(eM - e_true_M).mean()), e_spearman=float(stats.spearmanr(eM, e_true_M)[0]),
                             e_mae_hidden=float(np.abs(eM[~keep] - e_true_M[~keep]).mean()), lab_w_max=float(lw[L].max()))
                else:
                    eT = dict(scar=np.ones(len(vtr)), obsclock=eT_obs, loda=eT_loda, loda_cknown=eT_loda, oracle_onset=eT_orc, oracle_e=eT_true)[meth]
                    o = LP.sar_em(Xtr, s, eT, g, fold, rng, seed, c_fixed=c if meth in ("oracle_e", "loda_cknown") else None)
                    hid_score, test_score = o["w"], o["model"].predict(Xte)
                    eM = o["e"][M]
                    r.update(c_hat=o["c"], prior_hat=o["hist"][-1]["prior"], prior_true=float(ytr.mean()),
                             e_mae=float(np.abs(eM - e_true_M).mean()), e_spearman=float(stats.spearmanr(eM, e_true_M)[0]),
                             e_mae_hidden=float(np.abs(eM[~keep] - e_true_M[~keep]).mean()))
                U = s == 0
                # training-only selection proxy (review P1-03): delay-weighted AUPRC of labeled vs unlabeled training accounts,
                # computed on out-of-fold training scores; uses no test labels and no hidden ground truth
                oof = o["f"] if (isinstance(o, dict) and "f" in o and hid_score is o.get("w")) else hid_score
                r.update(sel_proxy=float(ap(s, oof, sample_weight=w_sel)))
                r.update(hidden_auprc=ap(hidden[U], hid_score[U]), hidden_r1=topk_recall(hidden[U], hid_score[U], 0.01),
                         hidden_prev=float(hidden[U].mean()), **test_metrics(test_score, labv), secs=time.time() - t0)
                rows.append(r); pd.DataFrame(rows).to_csv(OUT, index=False)
                print(meth, {k: round(v, 4) for k, v in r.items() if k.startswith(("hidden_auprc", "test_all_auprc", "test_new_auprc", "c_hat", "e_mae", "secs"))}, flush=True)
