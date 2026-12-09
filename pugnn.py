"""PU-GNN baseline (Choi et al., arXiv:2211.08604): two bidirectional GATv2 layers over the transaction graph,
skip connection, graph representation concatenated with the node's own features, trained with the non-negative
PU risk (nnPU, Kiryo et al. 2017) with the sigmoid loss as in the paper.
Deviations (data do not allow / paper does not specify): no behaviour-log encoder (we use the same window features
as every other method as node features); no GraphSMOTE oversampling; class prior = true training prior (as for nnPU);
hidden size 64, lr 5e-3, dropout 0.2, <=300 full-batch epochs, early stopping (patience 10) on the nnPU risk of a 20%
held-out split of the training nodes. LOSS env var: sigmoid (paper) | logistic."""
import os, numpy as np, torch
from torch import nn
from torch_geometric.nn import GATv2Conv

LOSS = os.environ.get("PUGNN_LOSS", "sigmoid")


def prep_nodes(n, rows_list, X_list, extra=None, stats=None):
    """Node feature matrix over all n graph nodes: candidate rows get their (sign-log, standardised) window
    features, other nodes zeros; plus an indicator column 'has features'. Standardisation uses the first block."""
    f = lambda A: (lambda Z: np.sign(Z) * np.log1p(np.abs(Z)))(np.nan_to_num(A, nan=0.0, posinf=0.0, neginf=0.0))
    if stats is None: A0 = f(X_list[0]); mu, sd = A0.mean(0), A0.std(0) + 1e-6
    else: mu, sd = stats
    d = X_list[0].shape[1]
    Xn = np.zeros((n, d + 1), np.float32)
    if extra is not None:                                    # features for non-candidate nodes (e.g. Elliptic unknown)
        r, Xe = extra; Xn[r, :d] = (f(Xe) - mu) / sd; Xn[r, d] = 1
    for rows, X in zip(rows_list, X_list):
        Xn[rows, :d] = (f(X) - mu) / sd; Xn[rows, d] = 1
    return torch.from_numpy(np.clip(Xn, -10, 10))


class BiGAT(nn.Module):
    def __init__(self, d, h=64, edge_dim=None, drop=0.2):
        super().__init__()
        hh = h // 2
        self.f1 = GATv2Conv(d, hh, edge_dim=edge_dim, add_self_loops=True)
        self.b1 = GATv2Conv(d, hh, edge_dim=edge_dim, add_self_loops=True)
        self.s1 = nn.Linear(d, h); self.n1 = nn.BatchNorm1d(h)
        self.f2 = GATv2Conv(h, hh, edge_dim=edge_dim, add_self_loops=True)
        self.b2 = GATv2Conv(h, hh, edge_dim=edge_dim, add_self_loops=True)
        self.s2 = nn.Linear(h, h); self.n2 = nn.BatchNorm1d(h)
        self.head = nn.Sequential(nn.Linear(h + d, h), nn.ReLU(), nn.Dropout(drop), nn.Linear(h, 1))
        self.drop = nn.Dropout(drop)

    def forward(self, x, ei, ea=None):
        er = ei.flip(0)
        h = torch.cat([self.f1(x, ei, ea), self.b1(x, er, ea)], 1) + self.s1(x)
        h = self.drop(torch.relu(self.n1(h)))
        h2 = torch.cat([self.f2(h, ei, ea), self.b2(h, er, ea)], 1) + self.s2(h)
        h2 = self.drop(torch.relu(self.n2(h2)))
        return self.head(torch.cat([h2, x], 1)).squeeze(1)


def _risk(z, pos, unl, prior):
    l = (lambda z, t: torch.sigmoid(-t * z)) if LOSS == "sigmoid" else (lambda z, t: nn.functional.softplus(-t * z))
    zl, zu = z[pos], z[unl]
    r_pos = prior * l(zl, 1).mean()
    r_neg = l(zu, -1).mean() - prior * l(zl, -1).mean()
    return r_pos, r_neg


def pu_gnn(Xn_tr, ei_tr, rows_tr, s, prior, Xn_te, ei_te, rows_te, seed, ea_tr=None, ea_te=None,
           epochs=300, lr=5e-3, patience=10, h=64, eval_every=1, min_epochs=30):
    """Returns (score for training rows, score for test rows). Inductive: fit on the training-window graph,
    score test rows on the test-window graph (same graph objects may be passed for both)."""
    torch.manual_seed(seed); torch.set_num_threads(4)
    rng = np.random.default_rng(seed)
    rows_tr = torch.as_tensor(rows_tr, dtype=torch.long)
    va = rng.random(len(s)) < 0.2
    idx = lambda m: rows_tr[torch.as_tensor(np.flatnonzero(m))]
    P_tr, U_tr = idx((s == 1) & ~va), idx((s == 0) & ~va)
    P_va, U_va = idx((s == 1) & va), idx((s == 0) & va)
    net = BiGAT(Xn_tr.shape[1], h=h, edge_dim=None if ea_tr is None else ea_tr.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-5)
    best, bad, state = np.inf, 0, None
    for ep in range(epochs):
        net.train(); z = net(Xn_tr, ei_tr, ea_tr)
        r_pos, r_neg = _risk(z, P_tr, U_tr, prior)
        opt.zero_grad()
        (-r_neg if r_neg.item() < 0 else r_pos + r_neg).backward()
        opt.step()
        if (ep + 1) % eval_every and ep + 1 < epochs: continue
        net.eval()
        with torch.no_grad():
            z = net(Xn_tr, ei_tr, ea_tr); a, b = _risk(z, P_va, U_va, prior)
            v = (a + torch.clamp(b, min=0)).item()
        if v < best - 1e-5: best, bad, state = v, 0, {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad * eval_every >= patience and ep >= min_epochs: break
    net.load_state_dict(state); net.eval()
    with torch.no_grad():
        hs = net(Xn_tr, ei_tr, ea_tr)[rows_tr].numpy()
        ts = net(Xn_te, ei_te, ea_te)[torch.as_tensor(rows_te, dtype=torch.long)].numpy()
    return hs, ts, ep + 1
