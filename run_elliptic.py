"""LODA-PU on Elliptic (Weber et al. 2019). Unit = transaction node; population = nodes with a known class
(illicit = positive, licit = negative); time = time step (1-49, ~2 weeks each). Train steps 1-34, test 35-49.
Here the onset (the node's own time step) is OBSERVED for every node, so Elliptic is the observed-clock contrast:
LODA reduces to the delay model with known onset, and the latent-onset model is not needed.
Delays are simulated in time-step units with the same protocol as AMLworld/PaySim.
Usage: python run_elliptic.py <elliptic_dir> <out.csv>   Env: MEANS (steps), CS, SEEDS, DELAY_MODE (iid|degree), METHODS"""
import os, sys, time, json, hashlib, numpy as np, pandas as pd
from sklearn.metrics import average_precision_score as ap, roc_auc_score as auc
import lodapu as LP, baselines as BL
from scipy import stats
import torch

SRC, OUT = sys.argv[1], sys.argv[2]
T = 34.5                                      # label cut-off: end of step 34 (onset of a step-k node = k - 0.5)
MEANS = [float(x) for x in os.environ.get("MEANS", "5,10,17").split(",")]
CS = [float(x) for x in os.environ.get("CS", "0.3,0.1").split(",")]
SEEDS = [int(x) for x in os.environ.get("SEEDS", "0,1,2,3,4").split(",")]
MODE = os.environ.get("DELAY_MODE", "iid"); BETA = 1.0; SIGMA = 1.0
METHODS = os.environ.get("METHODS", "naive,bagging,nnpu,scar,sar_em_bd,dfm,loda,loda_ipw,oracle_ipw").split(",")

feat = pd.read_csv(f"{SRC}/elliptic_txs_features.csv", header=None)
cls = pd.read_csv(f"{SRC}/elliptic_txs_classes.csv")
edges = pd.read_csv(f"{SRC}/elliptic_txs_edgelist.csv")
feat.columns = ["txId", "step"] + [f"f{i}" for i in range(feat.shape[1] - 2)]
df = feat.merge(cls, on="txId")
ALL = pd.Index(feat.txId.values)                        # every node (incl. unknown class), for graph propagation
EU, EV = ALL.get_indexer(edges.txId1), ALL.get_indexer(edges.txId2)
deg = pd.concat([edges.txId1, edges.txId2]).value_counts()
df["deg"] = df.txId.map(deg).fillna(0).values
df = df[df["class"].astype(str) != "unknown"].reset_index(drop=True)
df["y"] = (df["class"].astype(str) == "1").astype(int)
F = [c for c in df.columns if c.startswith("f")] + ["deg"]
tr, te = df[df.step <= 34].reset_index(drop=True), df[df.step >= 35].reset_index(drop=True)
Xtr, Xte = tr[F].values.astype(np.float32), te[F].values.astype(np.float32)
ytr, yte = tr.y.values, te.y.values
onset = tr.step.values - 0.5
Z = np.log1p(tr[["deg"]].values); Z = (Z - Z.mean(0)) / Z.std(0)
SIGN_TR = SIGN_TE = None
GNN = None
print("train", len(tr), "pos", ytr.sum(), "test", len(te), "pos", yte.sum(), flush=True)


def topk_recall(y, s, frac):
    k = max(1, int(frac * len(y))); return y[np.argsort(-s)[:k]].sum() / max(1, y.sum())


rows = []; done = set()
if os.path.exists(OUT):
    prev = pd.read_csv(OUT); rows = prev.to_dict("records"); done = set(zip(prev["mean"], prev.c, prev.seed, prev.method))
for mean in MEANS:
    for c in CS:
        for seed in SEEDS:
            rng = np.random.default_rng(20_000 + 1000 * seed + int(100 * c) + int(10 * mean))
            M = np.flatnonzero(ytr == 1); tau = onset[M]
            mu = np.log(mean) - SIGMA ** 2 / 2; Ftrue = LP.Delay("lognorm", (mu, SIGMA))
            scale = np.ones(len(M))
            if MODE == "degree":       # better-connected illicit transactions are reported sooner
                z = np.log1p(tr.deg.values[M]); z = (z - z.mean()) / (z.std() + 1e-9)
                scale = np.exp(-BETA * z); scale /= scale.mean()
            dl = rng.lognormal(mu, SIGMA, len(M)) * scale
            keep = (tau + dl <= T) & (rng.random(len(M)) < c)
            L = M[keep]; s = np.zeros(len(tr), int); s[L] = 1
            hidden = (ytr == 1) & (s == 0)
            Fhat = LP.Delay.fit(dl[keep], T - tau[keep], family=os.environ.get("FIT_FAMILY") or None)
            Fnaive = LP.Delay.fit(dl[keep], T - tau[keep], truncated=False)   # review P0-04: ignores truncation
            Fx = LP.DelayAFT.fit(dl[keep], T - tau[keep], Z[L])     # covariate-dependent delay (log degree)
            eT_x = Fx.cdf(T - onset, Z)
            # review round 3 (R06): same AFT model, covariates and optimiser without the truncation term
            Fxu = LP.DelayAFT.fit(dl[keep], T - tau[keep], Z[L], truncated=False)
            eT_xu = Fxu.cdf(T - onset, Z)
            grid = np.linspace(0.05, 34, 200)
            base = dict(mode=MODE, mean=mean, c=c, seed=seed, n_pos=len(M), n_labeled=len(L), F_family=Fhat.fam,
                        F_ks=float(np.abs(Fhat.cdf(grid) - Ftrue.cdf(grid)).max()))
            base_extra = None
            base.update(aic_aft=Fx.aic, aic_pooled=Fx.aic_pooled)
            print(json.dumps(base), flush=True)
            eT_hat = Fhat.cdf(T - onset)                     # onset observed for all nodes
            eT_true = np.ones(len(tr)); eT_true[M] = Ftrue.cdf((T - tau) / scale)
            e_true_M = c * eT_true[M]
            g, fold, naive_model = LP.naive_oof(Xtr, s, rng, seed)
            # review round 3 (R03): fingerprints of the label vector and the cross-fitting folds shared by all methods
            _fp = lambda a: hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]
            base.update(labels_sha=_fp(s.astype(np.int8)), folds_sha=_fp(fold.astype(np.int16)))
            for meth in METHODS:
                if (mean, c, seed, meth) in done: continue
                t0 = time.time(); r = dict(base, method=meth)
                # common random numbers per method (review P0-05); RNG_PROTOCOL=1 restores the shared stream
                if int(os.environ.get("RNG_PROTOCOL", 2)) == 2: rng = np.random.default_rng([20_000 + 1000 * seed + int(100 * c) + int(10 * mean), 1])
                if meth == "aiconly":
                    rows.append(r); pd.DataFrame(rows).to_csv(OUT, index=False); continue
                if meth == "naive":
                    hs, ts = g, naive_model.predict(Xte)
                elif meth == "bagging":
                    hs, ts = BL.bagging_pu(Xtr, s, Xte, rng, seed)
                elif meth in ("bag_w_lin", "bag_w_exp", "bag_w_rank"):   # review round 3 (R06): recency weights, ESS matched to AFT weights
                    iwx = 1 / np.clip(eT_x[L], 0.05, 1); iwx = iwx / iwx.mean(); ess_t = float(iwx.sum() ** 2 / (iwx ** 2).sum() / len(iwx))
                    wl, a = LP.recency_weights(T - onset[L], T - 0.5, meth.split("_")[-1], ess_t)
                    lw = np.ones(len(tr)); lw[L] = wl
                    r.update(ess_ratio=float(wl.sum() ** 2 / (wl ** 2).sum() / len(wl)), ess_target=ess_t, w_scale=a, w_max=float(wl.max()),
                             w_spearman_aft=float(stats.spearmanr(wl, iwx)[0]))
                    hs, ts = BL.bagging_pu(Xtr, s, Xte, rng, seed, lab_w=lw)
                elif meth in ("bag_w_u", "bag_w_t", "bag_w_o", "bag_w_x", "bag_w_xu"):   # BaggingPU with labeled weights only
                    FlL = {"bag_w_u": lambda: Fnaive.cdf(T - onset[L]), "bag_w_t": lambda: Fhat.cdf(T - onset[L]),
                           "bag_w_o": lambda: eT_true[L], "bag_w_x": lambda: eT_x[L], "bag_w_xu": lambda: eT_xu[L]}[meth]()
                    lw = np.ones(len(tr)); iw = 1 / np.clip(FlL, 0.05, 1); lw[L] = iw / iw.mean(); wl = lw[L]
                    r.update(ess_ratio=float(wl.sum() ** 2 / (wl ** 2).sum() / len(wl)), w_max=float(wl.max()))
                    hs, ts = BL.bagging_pu(Xtr, s, Xte, rng, seed, lab_w=lw)
                elif meth == "nnpu":
                    hs, ts = BL.nnpu(Xtr, s, Xte, float(ytr.mean()), fold, seed)
                elif meth == "sar_em_bd":
                    hs, mdl, _ = BL.sar_em_bd(Xtr, np.c_[T - onset, Z], s, g, fold, rng, seed); ts = mdl.predict(Xte)
                elif meth in ("bag_ipw", "bag_ipw_neg", "bag_oracle"):
                    use_x = Fx.aic < Fx.aic_pooled - 2
                    if meth == "bag_oracle": FlL, eTm = eT_true[L], eT_true
                    else: FlL, eTm = (eT_x[L], eT_x) if use_x else (Fhat.cdf(T - onset[L]), eT_hat)
                    lw = np.ones(len(tr)); iw = 1 / np.clip(FlL, 0.05, 1); lw[L] = iw / iw.mean()
                    nw = None
                    if meth != "bag_ipw":
                        o = LP.sar_em(Xtr, s, eTm, g, fold, rng, seed, lab_w=lw, c_fixed=c if meth == "bag_oracle" else None)
                        nw = 1 - o["w"]
                    hs, ts = BL.bagging_pu(Xtr, s, Xte, rng, seed, lab_w=lw, neg_w=nw)
                    r.update(use_aft=bool(use_x))
                elif meth == "dladf":
                    hs, mdl = BL.dla_df(Xtr, np.c_[T - onset, Z], s, fold, rng, seed); ts = mdl.predict(Xte)
                elif meth == "sign_nnpu":
                    if SIGN_TR is None:
                        SIGN_TR = BL.sign_features(EU, EV, len(ALL), Xtr, ALL.get_indexer(tr.txId))
                        SIGN_TE = BL.sign_features(EU, EV, len(ALL), Xte, ALL.get_indexer(te.txId))
                    hs, ts = BL.nnpu(SIGN_TR, s, SIGN_TE, float(ytr.mean()), fold, seed)
                elif meth == "pugnn":
                    import pugnn as PG
                    if GNN is None:
                        fa = feat.copy(); fa["deg"] = fa.txId.map(deg).fillna(0).values
                        Xn = PG.prep_nodes(len(ALL), [ALL.get_indexer(tr.txId), ALL.get_indexer(te.txId)], [Xtr, Xte],
                                           extra=(np.arange(len(ALL)), fa[F].values.astype(np.float32)))
                        ei = torch.as_tensor(np.vstack([EU, EV]), dtype=torch.long)
                        GNN = (Xn, ei)
                    hs, ts, nep = PG.pu_gnn(GNN[0], GNN[1], ALL.get_indexer(tr.txId), s, float(ytr.mean()),
                                            GNN[0], GNN[1], ALL.get_indexer(te.txId), seed)
                    r.update(gnn_epochs=nep, gnn_loss=PG.LOSS)
                elif meth == "dfm":
                    o = LP.dfm(Xtr, Z, s, T - onset, dl[keep], g, fold, rng, seed); hs, ts = o["w"], o["model"].predict(Xte)
                else:
                    lw = None
                    if meth in ("loda_ipw", "oracle_ipw", "lodax_ipw", "ipw_u", "ipw_o", "lodax_ipw_u"):
                        # ipw_u / ipw_o: same EM backbone and propensity as loda_ipw, weights from an untruncated delay fit / true F
                        Fl = {"loda_ipw": Fhat.cdf(T - onset[L]), "oracle_ipw": eT_true[L], "lodax_ipw": eT_x[L],
                              "ipw_u": Fnaive.cdf(T - onset[L]), "ipw_o": eT_true[L], "lodax_ipw_u": eT_xu[L]}[meth]
                        lw = np.ones(len(tr)); iw = 1 / np.clip(Fl, float(os.environ.get("IPW_FLOOR", 0.05)), 1); lw[L] = iw / iw.mean()
                        wl = lw[L]; r.update(ess_ratio=float(wl.sum() ** 2 / (wl ** 2).sum() / len(wl)), w_max=float(wl.max()))
                    # audit fix (review round 2): "scar" must use a constant propensity; earlier runs gave it eT_hat, which
                    # made it identical in design to "loda" (observed-onset propensity without weights)
                    eT = np.ones(len(tr)) if meth == "scar" else eT_true if meth == "oracle_ipw" else (eT_x if meth == "lodax_ipw" else eT_xu if meth == "lodax_ipw_u" else eT_hat)
                    o = LP.sar_em(Xtr, s, eT, g, fold, rng, seed, c_fixed=c if meth == "oracle_ipw" else None, lab_w=lw)
                    hs, ts = o["w"], o["model"].predict(Xte)
                    r.update(c_hat=o["c"], e_mae=float(np.abs(o["e"][M] - e_true_M).mean()))
                U = s == 0
                r.update(hidden_auprc=ap(hidden[U], hs[U]), hidden_r1=topk_recall(hidden[U], hs[U], 0.01),
                         test_auprc=ap(yte, ts), test_auroc=auc(yte, ts), test_r1=topk_recall(yte, ts, 0.01),
                         test_auprc_pre43=ap(yte[te.step < 43], ts[te.step.values < 43]), secs=time.time() - t0)
                rows.append(r); pd.DataFrame(rows).to_csv(OUT, index=False)
                print(meth, round(r["test_auprc"], 4), round(r["hidden_auprc"], 4), round(r["secs"], 1), flush=True)
