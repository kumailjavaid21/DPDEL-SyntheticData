"""Pilot v3: real MST (McKenna, Miklau, Sheldon 2021) on vendored Private-PGM, deletion variants
(REGEN, SUBTRACT, OURS-lam) and noisy-table attacks (A-MARG-W, A-REM).

Follows third_party/private-pgm/mechanisms/mst.py (commit 514dea3) with these recorded deviations:
  * replace-one calibration (as in v1/v2): per-table Delta^2 = 2, EM score sensitivity 2;
  * domain compression DISABLED (shared tables must keep one cell layout across releases so their
    noise can be refreshed element-wise; attributes are already capped at 16 values);
  * selection's 1-way independence model computed exactly (Euclidean projection onto the scaled
    simplex = the optimum of the reference's 1000-iteration PGM fit on 1-way tables; tested);
  * Kruskal / union-find written here (no networkx / DisjointSet in mechanism code);
  * fixed iteration count ITERS (reference: 5000) chosen for the compute budget; every fit (also
    SUBTRACT) starts cold, so old -> new model changes are driven by the measurement change only;
  * i.i.d. ancestral sampling from the fitted junction tree (reference rounds counts), needed for
    exact per-row probabilities and the maximal coupling.
"""
import os
import sys
import time

import numpy as np
from scipy.special import logsumexp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PGM_SRC = os.path.join(ROOT, "third_party", "private-pgm", "src")
if PGM_SRC not in sys.path:
    sys.path.insert(0, PGM_SRC)
import mbi  # noqa: E402

from . import accounting as acc  # noqa: E402

PGM_COMMIT = "514dea358e91432ea5d5e41b16acb601d8266d99"
ITERS = 300
SUB_ITERS = None  # unused: SUBTRACT re-fits cold (warm start allowed but not used)


# ------------------------------------------------------------------ data / counts
class Spec:
    def __init__(self, sizes):
        self.sizes = np.asarray(sizes, int)
        self.d = len(self.sizes)
        self.names = [f"a{j}" for j in range(self.d)]
        self.dom = mbi.Domain(self.names, [int(s) for s in self.sizes])
        self.pairs = [(a, b) for a in range(self.d) for b in range(a + 1, self.d)]
        self.P = len(self.pairs)
        self.pidx = {p: i for i, p in enumerate(self.pairs)}

    def cell2(self, X, p):
        a, b = p
        return X[..., a] * self.sizes[b] + X[..., b]

    def counts(self, X):
        X = np.atleast_2d(X)
        c1 = [np.bincount(X[:, j], minlength=self.sizes[j]).astype(float) for j in range(self.d)]
        c2 = {p: np.bincount(self.cell2(X, p), minlength=self.sizes[p[0]] * self.sizes[p[1]]).astype(float)
              for p in self.pairs}
        return c1, c2

    def sub(self, cnt, X):
        """counts minus the records X (k, d)."""
        X = np.atleast_2d(X)
        c1 = [c.copy() for c in cnt[0]]
        c2 = {p: c.copy() for p, c in cnt[1].items()}
        for j in range(self.d):
            np.subtract.at(c1[j], X[:, j], 1.0)
        for p in self.pairs:
            np.subtract.at(c2[p], self.cell2(X, p), 1.0)
        return c1, c2


def sigmas(eps, d):
    rho = acc.rho_from_eps(eps)
    return dict(rho=rho, sig1=float(np.sqrt(d / (rho / 3))), sig2=float(np.sqrt((d - 1) / (rho / 3))),
                eps_em=float(np.sqrt(8 * (rho / 3) / (d - 1))), sens_em=2.0, eps=eps)


# ------------------------------------------------------------------ selection
def proj_simplex(y, total):
    u = np.sort(y)[::-1]
    css = np.cumsum(u) - total
    k = np.arange(1, y.size + 1)
    cond = u - css / k > 0
    r = k[cond][-1]
    return np.maximum(y - css[cond][-1] / r, 0.0)


def indep_model(y1, sizes):
    """Optimum of PGM's L2 fit on 1-way tables only (equal sigma): total = inverse-variance mean
    of the table sums (variance sigma^2 * size), each marginal = simplex projection."""
    s = np.array([y.sum() for y in y1])
    w = 1.0 / np.asarray(sizes, float)
    total = max(1.0, float((w * s).sum() / w.sum()))
    return [proj_simplex(y, total) for y in y1], total


def edge_weights(spec, cnt, y1):
    mus, total = indep_model(y1, spec.sizes)
    return np.array([np.abs(cnt[1][(a, b)] - np.outer(mus[a], mus[b]).ravel() / total).sum()
                     for a, b in spec.pairs])


def select(spec, w, sg, rng):
    """Exponential-mechanism Kruskal (reference select() with r = d components)."""
    parent = list(range(spec.d))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    A = np.array([a for a, _ in spec.pairs])
    B = np.array([b for _, b in spec.pairs])
    cand = np.arange(spec.P)
    edges = []
    for _ in range(spec.d - 1):
        roots = np.array([find(i) for i in range(spec.d)])
        cand = cand[roots[A[cand]] != roots[B[cand]]]
        sc = 0.5 * sg["eps_em"] / sg["sens_em"] * w[cand]
        pr = np.exp(sc - logsumexp(sc))
        e = int(cand[rng.choice(cand.size, p=pr)])
        a, b = spec.pairs[e]
        parent[find(a)] = find(b)
        edges.append((a, b))
    return edges


# ------------------------------------------------------------------ measurement
def gauss(shape, sigma, rng):
    return rng.standard_normal(shape) * sigma


def refresh(Z, sigma, lam, rng):
    return (1 - lam) * Z + np.sqrt(lam * (2 - lam)) * sigma * rng.standard_normal(Z.shape)


def measure_fresh(spec, cnt, sg, rng):
    Z1 = [gauss(spec.sizes[j], sg["sig1"], rng) for j in range(spec.d)]
    y1 = [cnt[0][j] + Z1[j] for j in range(spec.d)]
    edges = select(spec, edge_weights(spec, cnt, y1), sg, rng)
    Z2 = {e: gauss(cnt[1][e].size, sg["sig2"], rng) for e in edges}
    y2 = {e: cnt[1][e] + Z2[e] for e in edges}
    return dict(Z1=Z1, y1=y1, edges=edges, Z2=Z2, y2=y2)


def measure_ours(spec, cnt2, old, sg, lam, rng):
    """Fresh selection; every table in both releases gets refreshed noise; new tables fresh.
    Draw order equals measure_fresh, so lam = 1 reproduces REGEN under the same rng."""
    Z1 = [refresh(old["Z1"][j], sg["sig1"], lam, rng) for j in range(spec.d)]
    y1 = [cnt2[0][j] + Z1[j] for j in range(spec.d)]
    edges = select(spec, edge_weights(spec, cnt2, y1), sg, rng)
    Z2 = {}
    for e in edges:
        Z2[e] = refresh(old["Z2"][e], sg["sig2"], lam, rng) if e in old["Z2"] else \
            gauss(cnt2[1][e].size, sg["sig2"], rng)
    y2 = {e: cnt2[1][e] + Z2[e] for e in edges}
    return dict(Z1=Z1, y1=y1, edges=edges, Z2=Z2, y2=y2)


def measure_subtract(spec, old, XB):
    """Keep selection and all noise; measurements minus c(B)."""
    cB = spec.counts(XB)
    return dict(Z1=old["Z1"], y1=[old["y1"][j] - cB[0][j] for j in range(spec.d)], edges=list(old["edges"]),
                Z2=old["Z2"], y2={e: old["y2"][e] - cB[1][e] for e in old["edges"]})


# ------------------------------------------------------------------ estimation (Private-PGM)
def fit(spec, meas, sg, iters=None, warm=None):
    """Deterministic in the measurements: zero init (unless warm = old mbi model, SUBTRACT only),
    fixed iterations, mirror descent (reference engine)."""
    ms = [(None, meas["y1"][j], sg["sig1"], (spec.names[j],)) for j in range(spec.d)]
    for a, b in sorted(meas["edges"]):
        ms.append((None, meas["y2"][(a, b)], sg["sig2"], (spec.names[a], spec.names[b])))
    eng = mbi.FactoredInference(spec.dom, iters=ITERS if iters is None else iters,
                                warm_start=warm is not None)
    if warm is not None:
        eng.model = warm
    m = eng.estimate(ms, engine="MD", options={})
    return TreeModel(spec, m)


class TreeModel:
    """Exact row log-probabilities and i.i.d. sampling from a fitted junction tree."""

    def __init__(self, spec, m):
        self.mbi = m
        idx = {nm: j for j, nm in enumerate(spec.names)}
        tabs = {}
        for cl in m.cliques:
            f = m.marginals[cl]
            p = np.asarray(f.datavector(flatten=False), float)
            tabs[cl] = ([idx[a] for a in f.domain.attrs], p / p.sum())
        nb = {cl: [] for cl in m.cliques}
        for c1, c2 in m.junction_tree.tree.edges():
            nb[c1].append(c2)
            nb[c2].append(c1)
        root = m.cliques[0]
        order, seen, steps = [root], {root}, []
        i = 0
        while i < len(order):
            par = order[i]
            for ch in nb[par]:
                if ch not in seen:
                    seen.add(ch)
                    order.append(ch)
                    steps.append((par, ch))
            i += 1
        assert len(seen) == len(m.cliques)
        sz = spec.sizes
        ra, rp = tabs[root]
        self.root = (ra, rp.ravel(), np.cumsum(rp.ravel()), [int(sz[a]) for a in ra])
        self.steps = []
        for par, ch in steps:
            ca, cp = tabs[ch]
            pa = set(tabs[par][0])
            S = [a for a in ca if a in pa]
            R = [a for a in ca if a not in pa]
            perm = [ca.index(a) for a in S + R]
            T = np.transpose(cp, perm)
            nS = int(np.prod([sz[a] for a in S])) if S else 1
            nR = int(np.prod([sz[a] for a in R]))
            T = T.reshape(nS, nR)
            pS = T.sum(axis=1)
            cond = T / pS[:, None]
            cdf = np.cumsum(cond, axis=1)
            cdf = cdf / cdf[:, -1:]
            cdf[:, -1] = 1.0
            flat = (np.arange(nS)[:, None] + cdf).ravel()
            self.steps.append(dict(S=S, R=R, dS=[int(sz[a]) for a in S], dR=[int(sz[a]) for a in R],
                                   nR=nR, logT=np.log(T), logS=np.log(pS), flat=flat))
        self.d = spec.d

    @staticmethod
    def _idx(X, attrs, dims):
        if not attrs:
            return np.zeros(X.shape[0], np.int64)
        return np.ravel_multi_index(tuple(X[:, a] for a in attrs), dims)

    def logp(self, X):
        ra, rp, _, rd = self.root
        lp = np.log(rp)[self._idx(X, ra, rd)]
        for s in self.steps:
            si = self._idx(X, s["S"], s["dS"])
            ri = self._idx(X, s["R"], s["dR"])
            lp = lp + s["logT"][si, ri] - s["logS"][si]
        return lp

    def sample(self, N, rng):
        X = np.zeros((N, self.d), np.int64)
        ra, rp, cdf, rd = self.root
        k = np.minimum(np.searchsorted(cdf, rng.random(N) * cdf[-1], side="right"), rp.size - 1)
        for a, v in zip(ra, np.unravel_index(k, rd)):
            X[:, a] = v
        for s in self.steps:
            si = self._idx(X, s["S"], s["dS"])
            idx = np.searchsorted(s["flat"], si + rng.random(N), side="right")
            ri = np.clip(idx - si * s["nR"], 0, s["nR"] - 1)
            for a, v in zip(s["R"], np.unravel_index(ri, s["dR"])):
                X[:, a] = v
        return X


def couple(S, lpS, old, new, rng, max_props=50_000_000):
    """Per-row maximal coupling (as v1/v2): keep row w.p. min(1, P'/P); else draw from
    (P' - P)_+ by rejection from P'."""
    lp_new_S = new.logp(S)
    keep = rng.random(S.shape[0]) < np.exp(np.minimum(0.0, lp_new_S - lpS))
    rep = np.flatnonzero(~keep)
    S2, lp2 = S.copy(), lp_new_S.copy()
    need, got_r, got_l, props = rep.size, [], [], 0
    acc_est = max(need / S.shape[0], 1e-4)
    while need > 0:
        B = int(min(max(256, 1.25 * need / acc_est), 2_000_000))
        cand = new.sample(B, rng)
        ln, lo = new.logp(cand), old.logp(cand)
        a = rng.random(B) < np.maximum(0.0, 1.0 - np.exp(lo - ln))
        props += B
        idx = np.flatnonzero(a)
        if idx.size:
            acc_est = max(idx.size / B, 1e-6)
            take = idx[:need]
            got_r.append(cand[take])
            got_l.append(ln[take])
            need -= take.size
        if props > max_props:
            raise RuntimeError("COUPLE: too many proposals")
    if rep.size:
        S2[rep] = np.concatenate(got_r)[:rep.size]
        lp2[rep] = np.concatenate(got_l)[:rep.size]
    return S2, lp2, rep


# ------------------------------------------------------------------ releases / deletion
def release(spec, cnt, sg, N, rng_meas, rng_samp):
    meas = measure_fresh(spec, cnt, sg, rng_meas)
    model = fit(spec, meas, sg)
    S = model.sample(N, rng_samp)
    return dict(cnt=cnt, meas=meas, model=model, S=S, lpS=model.logp(S))


def delete(spec, st, XB, method, sg, lam, rng_meas, rng_samp, reuse=None):
    """method REGEN | SUBTRACT | OURS. reuse = (meas, model) of a fit already done on exactly the
    same measurements (OURS-1 vs REGEN under a common rng; asserted by the caller)."""
    t0 = time.perf_counter()
    cnt2 = spec.sub(st["cnt"], XB)
    N = st["S"].shape[0]
    if method == "REGEN":
        meas = measure_fresh(spec, cnt2, sg, rng_meas)
        model = fit(spec, meas, sg)
        S = model.sample(N, rng_samp)
        lpS, rep = model.logp(S), None
    else:
        if method == "SUBTRACT":
            meas = measure_subtract(spec, st["meas"], XB)
            model = fit(spec, meas, sg)  # cold start, same ITERS: change is driven by c(B) only
        else:
            meas = measure_ours(spec, cnt2, st["meas"], sg, lam, rng_meas)
            if reuse is not None:
                assert same_meas(meas, reuse[0]), "reuse requires identical measurements"
                model = reuse[1]
            else:
                model = fit(spec, meas, sg)
        S, lpS, rep = couple(st["S"], st["lpS"], st["model"], model, rng_samp)
    new = dict(cnt=cnt2, meas=meas, model=model, S=S, lpS=lpS)
    return new, dict(replaced=rep, ms=(time.perf_counter() - t0) * 1000,
                     edges_shared=len(set(meas["edges"]) & set(st["meas"]["edges"])),
                     tree_changed=set(meas["edges"]) != set(st["meas"]["edges"]))


def same_meas(m1, m2):
    if sorted(m1["edges"]) != sorted(m2["edges"]):
        return False
    return all(np.array_equal(a, b) for a, b in zip(m1["y1"], m2["y1"])) and \
        all(np.array_equal(m1["y2"][e], m2["y2"][e]) for e in m1["edges"])


# ------------------------------------------------------------------ noisy-table attacks
def _tables(spec, meas, sg):
    """[(key, y, sigma, cell_fn)] for all measured tables of a release."""
    out = [(("1", j), meas["y1"][j], sg["sig1"]) for j in range(spec.d)]
    out += [(("2", e), meas["y2"][e], sg["sig2"]) for e in meas["edges"]]
    return out


def _cells(spec, key, C):
    kind, k = key
    return C[:, k] if kind == "1" else spec.cell2(C, k)


def _cnt(cnt, key):
    return cnt[0][key[1]] if key[0] == "1" else cnt[1][key[1]]


def amarg_w(spec, old, new, cnt_minus_x, cnt2, C, sg, method, lam):
    """Deleted target x = C[0]. Uses only noisy tables. Returns scores for the rows of C."""
    newt = {k: y for k, y, _ in _tables(spec, new, sg)}
    sc = np.zeros(C.shape[0])
    for key, y, s in _tables(spec, old, sg):
        a = y - _cnt(cnt_minus_x, key)
        cells = _cells(spec, key, C)
        inb = key in newt
        if method == "SUBTRACT" and inb:
            r = a - (newt[key] - _cnt(cnt2, key))  # = c_t(x) exactly
            sc += r[cells] / s ** 2
            continue
        phi = (1.0 - lam) if (method == "OURS" and inb) else 0.0
        b = (newt[key] - _cnt(cnt2, key)) if inb else 0.0
        v = s ** 2 * (1 - phi ** 2)
        sc += (a - phi * b)[cells] / v - 1.0 / (2 * v)
    return sc


def arem(spec, old, new, cnt_minus_r, cnt2_minus_r, C, sg, method, lam):
    """Remaining target r = C[0]; attacker knows every record except r.
    Returns (one-release scores, two-release scores)."""
    oldt = {k: (y, s) for k, y, s in _tables(spec, old, sg)}
    newt = {k: (y, s) for k, y, s in _tables(spec, new, sg)}
    one = np.zeros(C.shape[0])
    two = np.zeros(C.shape[0])
    for key, (y, s) in oldt.items():
        cells = _cells(spec, key, C)
        a = y - _cnt(cnt_minus_r, key)
        t1 = a[cells] / s ** 2 - 1.0 / (2 * s ** 2)
        one += t1
        if key in newt:
            b = newt[key][0] - _cnt(cnt2_minus_r, key)
            phi = {"REGEN": 0.0, "SUBTRACT": 1.0}.get(method, 1.0 - lam)
            two += (a + b)[cells] / (s ** 2 * (1 + phi)) - 1.0 / (s ** 2 * (1 + phi))
        else:
            two += t1
    for key, (y, s) in newt.items():
        if key not in oldt:
            cells = _cells(spec, key, C)
            b = y - _cnt(cnt2_minus_r, key)
            two += b[cells] / s ** 2 - 1.0 / (2 * s ** 2)
    return one, two


def min_overlap_decoys(spec, target, Xtest, edges_union, rng, m=5):
    eq = Xtest == target[None, :]
    ov = eq.sum(axis=1).astype(float)
    for a, b in edges_union:
        ov += eq[:, a] & eq[:, b]
    perm = rng.permutation(Xtest.shape[0])
    pick = perm[np.argsort(ov[perm], kind="stable")[:m]]
    return pick, float(ov[pick].mean())
