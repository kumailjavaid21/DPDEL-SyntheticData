"""MST-style select-measure-generate synthesiser (Gaussian noise only).

Pairwise tables are stored padded as (P, M, M) with a domain mask.
"""
import numpy as np
from scipy.sparse.csgraph import breadth_first_order, minimum_spanning_tree

from . import accounting as acc


class Domain:
    def __init__(self, sizes):
        self.sizes = np.asarray(sizes, int)
        self.d = len(self.sizes)
        self.M = int(self.sizes.max())
        self.pairs = [(a, b) for a in range(self.d) for b in range(a + 1, self.d)]
        self.P = len(self.pairs)
        self.pidx = {p: i for i, p in enumerate(self.pairs)}
        self.A = np.array([a for a, _ in self.pairs])
        self.B = np.array([b for _, b in self.pairs])
        mask = np.zeros((self.P, self.M, self.M), bool)
        for i, (a, b) in enumerate(self.pairs):
            mask[i, :self.sizes[a], :self.sizes[b]] = True
        self.mask = mask


def pair_counts(X, dom):
    M = dom.M
    c = np.empty((dom.P, M, M))
    for i, (a, b) in enumerate(dom.pairs):
        c[i] = np.bincount(X[:, a] * M + X[:, b], minlength=M * M).reshape(M, M)
    return c


def remove_record(counts, x, dom):
    c = counts.copy()
    c[np.arange(dom.P), x[dom.A], x[dom.B]] -= 1.0
    return c


def gauss(dom, sigma, rng, shape=None):
    shape = (dom.P, dom.M, dom.M) if shape is None else shape
    return rng.standard_normal(shape) * sigma


def mutual_info(noisy, mask):
    T = np.where(mask, np.maximum(noisy, 0.0) + 0.5, 0.0)
    p = T / T.sum(axis=(-2, -1), keepdims=True)
    pa = p.sum(axis=-1, keepdims=True)
    pb = p.sum(axis=-2, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(mask, p * (np.log(p) - np.log(pa) - np.log(pb)), 0.0)
    return t.sum(axis=(-2, -1))


def select_tree(csel, dom):
    mi = mutual_info(csel, dom.mask)
    W = np.zeros((dom.d, dom.d))
    W[dom.A, dom.B] = -(mi + 1.0)
    mst = minimum_spanning_tree(W)
    sym = mst + mst.T
    order, pred = breadth_first_order(sym, 0, directed=False, return_predecessors=True)
    edges = tuple((int(pred[j]), int(j)) for j in order[1:])
    return edges


def edge_pair(e):
    return (min(e), max(e))


def fit_model(cmeas, edges, dom):
    """cmeas: {pair: (M, M) noisy table}. Deterministic post-processing."""
    conds = []
    root_marg = None
    for par, ch in edges:
        a, b = edge_pair((par, ch))
        T = np.maximum(cmeas[(a, b)][:dom.sizes[a], :dom.sizes[b]], 0.0) + 0.5
        To = T if par == a else T.T
        th = To / To.sum(axis=1, keepdims=True)
        cdf = np.cumsum(th, axis=1)
        cdf = cdf / cdf[:, -1:]
        cdf[:, -1] = 1.0
        # flattened offset cdf: block v holds v + cdf[v, :] (strictly increasing overall)
        flat = (np.arange(th.shape[0])[:, None] + cdf).ravel()
        conds.append((par, ch, np.log(th), (flat, th.shape[1])))
        if root_marg is None and par == 0:
            root_marg = To.sum(axis=1) / To.sum()
    return dict(edges=edges, conds=conds, root=root_marg, log_root=np.log(root_marg),
                cdf_root=np.cumsum(root_marg))


def logp(model, S):
    lp = model["log_root"][S[:, 0]].copy()
    for par, ch, lth, _ in model["conds"]:
        lp += lth[S[:, par], S[:, ch]]
    return lp


def sample(model, N, rng, d):
    S = np.empty((N, d), np.int64)
    cr = model["cdf_root"]
    S[:, 0] = np.minimum(np.searchsorted(cr, rng.random(N) * cr[-1], side="right"), len(cr) - 1)
    for par, ch, _, (flat, m) in model["conds"]:
        v = S[:, par]
        idx = np.searchsorted(flat, v + rng.random(N), side="right")
        S[:, ch] = np.minimum(idx - v * m, m - 1)
    return S


def release(counts, dom, eps, N, rng):
    """Full pipeline on counts c(D). Returns the curator's stored state."""
    sg = acc.sigmas(eps, dom.d)
    Zsel = gauss(dom, sg["sig_sel"], rng) * dom.mask
    edges = select_tree(counts + Zsel, dom)
    Zmeas = {}
    cmeas = {}
    for e in edges:
        p = edge_pair(e)
        Zmeas[p] = gauss(dom, sg["sig_meas"], rng, (dom.M, dom.M)) * dom.mask[dom.pidx[p]]
        cmeas[p] = counts[dom.pidx[p]] + Zmeas[p]
    model = fit_model(cmeas, edges, dom)
    S = sample(model, N, rng, dom.d)
    return dict(counts=counts, Zsel=Zsel, edges=edges, Zmeas=Zmeas, cmeas=cmeas,
                model=model, S=S, lpS=logp(model, S), eps=eps, sg=sg)
