"""Stage 4 exactness on a toy domain, vectorised over runs.

d = 3 attributes x 3 values, P = 3 pairs [(0,1),(0,2),(1,2)]. A spanning tree drops one
pair; BFS from attribute 0 (same orientation as synth.select_tree):
  drop (1,2): 0->1, 0->2 ; drop (0,2): 0->1, 1->2 ; drop (0,1): 0->2, 2->1.
Rows are sampled from the enumerated joint (27 cells), and COUPLE's replacement is drawn
from the residual (P' - P)+ / TV, which is exactly the distribution of the rejection loop.
Consistency with the scalar synthesiser is checked in tests/test_toy.py.
"""
import numpy as np

from . import accounting as acc

PAIRS = [(0, 1), (0, 2), (1, 2)]
TREES = {2: [(0, 1), (0, 2)], 1: [(0, 1), (1, 2)], 0: [(0, 2), (2, 1)]}  # key: dropped pair
GRID = np.array([(a, b, c) for a in range(3) for b in range(3) for c in range(3)])


def counts_of(X):
    c = np.zeros((3, 3, 3))
    for p, (a, b) in enumerate(PAIRS):
        np.add.at(c[p], (X[:, a], X[:, b]), 1)
    return c


def mi(cn):
    T = np.maximum(cn, 0) + 0.5
    p = T / T.sum(axis=(-2, -1), keepdims=True)
    pa = p.sum(-1, keepdims=True)
    pb = p.sum(-2, keepdims=True)
    return (p * (np.log(p) - np.log(pa) - np.log(pb))).sum(axis=(-2, -1))


def joint(cmeas, tree):
    """cmeas (R,3,3,3) noisy tables per pair; tree (R,) dropped-pair id -> (R,27) probs."""
    R = cmeas.shape[0]
    out = np.zeros((R, 27))
    for t, edges in TREES.items():
        sel = np.flatnonzero(tree == t)
        if sel.size == 0:
            continue
        lp = np.zeros((sel.size, 27))
        first = True
        for par, ch in edges:
            a, b = min(par, ch), max(par, ch)
            T = np.maximum(cmeas[sel, PAIRS.index((a, b))], 0) + 0.5
            To = T if par == a else np.transpose(T, (0, 2, 1))
            th = To / To.sum(-1, keepdims=True)
            if first:
                root = To.sum(-1) / To.sum(axis=(-2, -1))[:, None]
                lp += np.log(root[:, GRID[:, 0]])
                first = False
            lp += np.log(th[:, GRID[:, par], GRID[:, ch]])
        out[sel] = np.exp(lp)
    return out / out.sum(1, keepdims=True)


def sample_rows(Pj, N, rng):
    cdf = np.cumsum(Pj, axis=1)
    u = rng.random((Pj.shape[0], N, 1)) * cdf[:, None, -1:]
    return np.minimum((u >= cdf[:, None, :]).sum(-1), 26)


def fresh(c, sg, R, rng):
    Zsel = rng.standard_normal((R, 3, 3, 3)) * sg["sig_sel"]
    csel = c[None] + Zsel
    tree = np.argmin(mi(csel), axis=1)  # max spanning tree drops the min-MI pair
    Zmeas = rng.standard_normal((R, 3, 3, 3)) * sg["sig_meas"]
    return dict(Zsel=Zsel, csel=csel, tree=tree, Zmeas=Zmeas, cmeas=c[None] + Zmeas)


def delete(st, c2, sg, lam, rng):
    R = st["Zsel"].shape[0]
    a = np.sqrt(lam * (2 - lam))
    Zsel = (1 - lam) * st["Zsel"] + a * sg["sig_sel"] * rng.standard_normal(st["Zsel"].shape)
    csel = c2[None] + Zsel
    tree = np.argmin(mi(csel), axis=1)
    Zref = (1 - lam) * st["Zmeas"] + a * sg["sig_meas"] * rng.standard_normal(st["Zmeas"].shape)
    Znew = rng.standard_normal(st["Zmeas"].shape) * sg["sig_meas"]
    # a pair is an old edge iff it was not the dropped pair of the old tree
    old_edge = np.arange(3)[None, :] != st["tree"][:, None]  # (R, 3)
    Zmeas = np.where(old_edge[:, :, None, None], Zref, Znew)
    return dict(Zsel=Zsel, csel=csel, tree=tree, Zmeas=Zmeas, cmeas=c2[None] + Zmeas)


def couple(S, P_old, P_new, rng):
    R, N = S.shape
    po = np.take_along_axis(P_old, S, 1)
    pn = np.take_along_axis(P_new, S, 1)
    keep = rng.random((R, N)) < np.minimum(1.0, pn / po)
    resid = np.maximum(P_new - P_old, 0)
    tv = resid.sum(1)
    S2 = S.copy()
    nrep = (~keep).sum(1)
    rr, cc = np.nonzero(~keep)
    if rr.size:
        rows = sample_rows(resid[rr] / tv[rr, None], 1, rng)[:, 0]
        S2[rr, cc] = rows
    return S2, nrep, tv


def run(lam, R=100_000, N=4, eps=1.0, seed=0):
    from scipy import stats
    rng = np.random.default_rng([seed, int(lam * 1000)])
    X = np.random.default_rng(5).integers(0, 3, size=(40, 3))
    c = counts_of(X)
    c2 = counts_of(X[1:])
    sg = acc.sigmas(eps, 3)
    # arm A: release on D, then delete record 0
    A = fresh(c, sg, R, rng)
    PA = joint(A["cmeas"], A["tree"])
    SA = sample_rows(PA, N, rng)
    A2 = delete(A, c2, sg, lam, rng)
    PA2 = joint(A2["cmeas"], A2["tree"])
    SA2, nrep, tv = couple(SA, PA, PA2, rng)
    # arm B: fresh release on D'
    B = fresh(c2, sg, R, rng)
    PB = joint(B["cmeas"], B["tree"])
    SB = sample_rows(PB, N, rng)
    catA = A2["tree"] * 27 + SA2[:, 0]
    catB = B["tree"] * 27 + SB[:, 0]
    tab = np.vstack([np.bincount(catA, minlength=81), np.bincount(catB, minlength=81)])
    tab = tab[:, tab.sum(0) > 0]
    chi = stats.chi2_contingency(tab)
    ks_cell = stats.ks_2samp(A2["csel"][:, 0, 0, 0], B["csel"][:, 0, 0, 0])
    binom_ref = rng.binomial(N, tv)
    ks_rep = stats.ks_2samp(nrep, binom_ref)
    return dict(lam=lam, R=R, chi2=float(chi[0]), chi2_df=int(chi[2]), chi2_p=float(chi[1]),
                ks_cell_stat=float(ks_cell.statistic), ks_cell_p=float(ks_cell.pvalue),
                ks_replaced_stat=float(ks_rep.statistic), ks_replaced_p=float(ks_rep.pvalue),
                mean_replaced=float(nrep.mean()), mean_N_tv=float(N * tv.mean()),
                tree_change_rate=float(np.mean(A2["tree"] != A["tree"])))
