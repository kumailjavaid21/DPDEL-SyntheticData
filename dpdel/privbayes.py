"""Campaign block 3: PrivBayes, Gaussian variant (degree k = 2), with deletion variants and accounting.

Structure follows third_party/private-pgm/examples/privbayes.py (commit 514dea3): the first attribute's 1-way
marginal, then one (attribute, parents) marginal per attribute, noisy; inference = clip negatives at 0, CPT =
joint / parent marginal, uniform CPT row where the parent mass is 0; ancestral sampling.
Deviations (recorded in the README):
  * The reference's network selection is ektelo's compiled privBayesSelect (not vendored; Laplace, eps/2).
    It is re-implemented here from Zhang et al. (TODS 2017): first attribute uniformly at random (data-independent),
    then d-1 exponential-mechanism steps over (child not yet chosen, parent set = all k-subsets of the chosen
    attributes, or all chosen attributes while fewer than k) scored by mutual information I(child; parents)
    (natural log) with sensitivity Delta_I = (2/n) log((n+1)/2) + ((n-1)/n) log((n+1)/(n-1)) (their Lemma, the
    non-binary case, neighbours = one tuple replaced). Each step is (eps_s^2/8)-zCDP, eps_s = sqrt(8 rho_sel/(d-1)).
  * Gaussian noise in zCDP, replace-one: rho_meas = 0.7 rho over d marginals, sigma = sqrt(d / (0.7 rho)).
  * i.i.d. ancestral sampling of N = n rows (the reference samples per parent configuration with np.random).
"""
import time

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp

from . import accounting as acc
from . import accounting_v3 as av

K = 2
SEL_FRAC = 0.3


def sigmas(eps, d, n):
    rho = acc.rho_from_eps(eps)
    rs, rm = SEL_FRAC * rho, (1 - SEL_FRAC) * rho
    dI = (2.0 / n) * np.log((n + 1) / 2.0) + ((n - 1) / n) * np.log((n + 1) / (n - 1))
    return dict(rho=rho, rho_sel=rs, rho_meas=rm, sigma=float(np.sqrt(d / rm)), eps_step=float(np.sqrt(8 * rs / (d - 1))),
                sens_mi=float(dI), eps=eps)


def _xlogx(c):
    c = np.asarray(c, float)
    return np.where(c > 0, c * np.log(np.where(c > 0, c, 1.0)), 0.0)


class PBData:
    """Counts of the base dataset D for all 1-, 2- and 3-way attribute sets (for exact mutual information on
    D minus any small set of removed records, by cell lookups), plus table counts for measurement."""

    def __init__(self, X, sizes):
        X = np.asarray(X, np.int64)
        self.X = X
        self.n = X.shape[0]
        self.sizes = np.asarray(sizes, int)
        d = self.d = len(self.sizes)
        self.pairs = [(a, b) for a in range(d) for b in range(a + 1, d)]
        self.triples = [(a, b, c) for a in range(d) for b in range(a + 1, d) for c in range(b + 1, d)]
        self.pidx = {p: i for i, p in enumerate(self.pairs)}
        self.tidx = {t: i for i, t in enumerate(self.triples)}
        self.c1 = [np.bincount(X[:, j], minlength=self.sizes[j]).astype(np.int64) for j in range(d)]
        self.S1 = np.array([_xlogx(c).sum() for c in self.c1])
        self.c2, self.S2 = [], np.zeros(len(self.pairs))
        for i, (a, b) in enumerate(self.pairs):
            c = np.bincount(X[:, a] * self.sizes[b] + X[:, b], minlength=self.sizes[a] * self.sizes[b]).astype(np.int64)
            self.c2.append(c)
            self.S2[i] = _xlogx(c).sum()
        sz = [int(self.sizes[a] * self.sizes[b] * self.sizes[c]) for a, b, c in self.triples]
        self.off3 = np.concatenate([[0], np.cumsum(sz)]).astype(np.int64)
        self.C3 = np.zeros(self.off3[-1], np.int64)
        self.S3 = np.zeros(len(self.triples))
        T = np.array(self.triples, np.int64).reshape(-1, 3)
        self.T = T
        self.m3 = np.stack([self.sizes[T[:, 1]] * self.sizes[T[:, 2]], self.sizes[T[:, 2]],
                            np.ones(len(T), np.int64)], axis=1) if len(T) else np.zeros((0, 3), np.int64)
        for i, (a, b, c) in enumerate(self.triples):
            cc = np.bincount((X[:, a] * self.sizes[b] + X[:, b]) * self.sizes[c] + X[:, c], minlength=sz[i])
            self.C3[self.off3[i]:self.off3[i + 1]] = cc
            self.S3[i] = _xlogx(cc).sum()
        P = np.array(self.pairs, np.int64).reshape(-1, 2)
        self.P = P
        self.off2 = np.concatenate([[0], np.cumsum([len(c) for c in self.c2])]).astype(np.int64)
        self.C2 = np.concatenate(self.c2) if self.c2 else np.zeros(0, np.int64)
        self.off1 = np.concatenate([[0], np.cumsum(self.sizes)]).astype(np.int64)
        self.C1 = np.concatenate(self.c1)

    # ---- entropies of D minus removed rows R (k x d), exact
    @staticmethod
    def _adj(S, Cflat, cells):
        """cells: (T, k) flat indices of the removed rows in each table -> adjusted sum c log c."""
        S = S.copy()
        k = cells.shape[1]
        for j in range(k):
            prior = (cells[:, :j] == cells[:, j:j + 1]).sum(axis=1) if j else 0
            c = Cflat[cells[:, j]] - prior
            S += -_xlogx(c) + _xlogx(c - 1)
        return S

    def entropies(self, R):
        R = np.atleast_2d(np.asarray(R, np.int64)).reshape(-1, self.d)
        n = self.n - R.shape[0]
        if R.shape[0]:
            c1 = self.off1[:-1, None] + R.T
            S1 = self._adj(self.S1, self.C1, c1)
            c2 = self.off2[:-1, None] + R[:, self.P[:, 0]].T * self.sizes[self.P[:, 1]][:, None] + R[:, self.P[:, 1]].T
            S2 = self._adj(self.S2, self.C2, c2)
            c3 = self.off3[:-1, None] + (R[:, self.T[:, 0]].T * self.m3[:, 0:1] + R[:, self.T[:, 1]].T * self.m3[:, 1:2]
                                        + R[:, self.T[:, 2]].T)
            S3 = self._adj(self.S3, self.C3, c3)
        else:
            S1, S2, S3 = self.S1, self.S2, self.S3
        H = lambda S: np.log(n) - S / n  # noqa: E731
        return H(S1), H(S2), H(S3), n

    def table_counts(self, key, R):
        """Counts over axes (attr, *parents) of D minus R, flattened in C order."""
        attr, par = key
        axes = (attr,) + tuple(par)
        dims = [int(self.sizes[a]) for a in axes]
        srt = tuple(sorted(axes))
        if len(axes) == 1:
            base = self.c1[attr].astype(float)
        else:
            sdims = [int(self.sizes[a]) for a in srt]
            if len(axes) == 2:
                flat = self.c2[self.pidx[srt]]
            else:
                i = self.tidx[srt]
                flat = self.C3[self.off3[i]:self.off3[i + 1]]
            base = np.transpose(flat.reshape(sdims), [srt.index(a) for a in axes]).reshape(-1).astype(float)
        R = np.atleast_2d(np.asarray(R, np.int64)).reshape(-1, self.d)
        if R.shape[0]:
            np.subtract.at(base, np.ravel_multi_index(tuple(R[:, a] for a in axes), dims), 1.0)
        return base


def cell_index(sizes, key, C):
    attr, par = key
    axes = (attr,) + tuple(par)
    return np.ravel_multi_index(tuple(C[:, a] for a in axes), [int(sizes[a]) for a in axes])


# ------------------------------------------------------------------ selection
def select(pbd, R, sg, rng):
    """Greedy network (degree K) by exponential mechanism on exact MI of D minus R. Returns [(attr, parents)]."""
    d = pbd.d
    H1, H2, H3, n = pbd.entropies(R)
    first = int(rng.integers(d))
    chosen = [first]
    net = [(first, ())]
    while len(chosen) < d:
        rest = np.array([a for a in range(d) if a not in chosen])
        if len(chosen) < K:
            # parents = all chosen (one attribute)
            p = chosen[0]
            cand = [(int(a), (p,)) for a in rest]
            sc = np.array([H1[a] + H1[p] - H2[pbd.pidx[(min(a, p), max(a, p))]] for a, _ in cand])
        else:
            ch = sorted(chosen)
            pp = [(ch[i], ch[j]) for i in range(len(ch)) for j in range(i + 1, len(ch))]
            A = np.repeat(rest, len(pp))
            P1 = np.tile([q[0] for q in pp], len(rest))
            P2 = np.tile([q[1] for q in pp], len(rest))
            srt = np.sort(np.stack([A, P1, P2], 1), axis=1)
            ti = np.array([pbd.tidx[tuple(r)] for r in srt]) if len(srt) < 50000 else \
                np.array(list(map(lambda r: pbd.tidx[(r[0], r[1], r[2])], srt.tolist())))
            pi = np.array([pbd.pidx[(a, b)] for a, b in zip(P1.tolist(), P2.tolist())])
            sc = H1[A] + H2[pi] - H3[ti]
            cand = list(zip(A.tolist(), zip(P1.tolist(), P2.tolist())))
        s = 0.5 * sg["eps_step"] / sg["sens_mi"] * sc
        pr = np.exp(s - logsumexp(s))
        i = int(rng.choice(len(cand), p=pr))
        a, par = cand[i]
        chosen.append(int(a))
        net.append((int(a), tuple(int(q) for q in par)))
    return net


# ------------------------------------------------------------------ measurement / fit
def measure_fresh(pbd, R, sg, rng):
    net = select(pbd, R, sg, rng)
    Z, y = {}, {}
    for key in net:
        c = pbd.table_counts(key, R)
        Z[key] = rng.standard_normal(c.size) * sg["sigma"]
        y[key] = c + Z[key]
    return dict(net=net, Z=Z, y=y, R=np.atleast_2d(np.asarray(R, np.int64)).reshape(-1, pbd.d))


def measure_ours(pbd, R, old, sg, lam, rng):
    """Fresh selection; same (attr, parents) as in the old release -> AR(1)-refreshed noise; new -> fresh.
    Draw order equals measure_fresh, so lam = 1 reproduces REGEN under the same rng."""
    net = select(pbd, R, sg, rng)
    Z, y = {}, {}
    for key in net:
        c = pbd.table_counts(key, R)
        if key in old["Z"]:
            Z[key] = (1 - lam) * old["Z"][key] + np.sqrt(lam * (2 - lam)) * sg["sigma"] * rng.standard_normal(c.size)
        else:
            Z[key] = rng.standard_normal(c.size) * sg["sigma"]
        y[key] = c + Z[key]
    return dict(net=net, Z=Z, y=y, R=np.atleast_2d(np.asarray(R, np.int64)).reshape(-1, pbd.d))


def measure_subtract(pbd, old, XB):
    XB = np.atleast_2d(XB)
    y = {}
    for key in old["net"]:
        cx = np.zeros(old["y"][key].size)
        np.add.at(cx, cell_index(pbd.sizes, key, XB), 1.0)
        y[key] = old["y"][key] - cx
    return dict(net=list(old["net"]), Z=old["Z"], y=y, R=np.vstack([old["R"], XB]))


def same_meas(m1, m2):
    return m1["net"] == m2["net"] and all(np.array_equal(m1["y"][k], m2["y"][k]) for k in m1["net"])


class PBModel:
    def __init__(self, sizes, meas):
        self.sizes = np.asarray(sizes, int)
        self.d = len(self.sizes)
        self.net = list(meas["net"])
        self.cond = []
        for key in self.net:
            attr, par = key
            sa = int(self.sizes[attr])
            pdims = [int(self.sizes[p]) for p in par]
            npar = int(np.prod(pdims)) if pdims else 1
            T = np.maximum(meas["y"][key], 0.0).reshape([sa] + pdims)
            T = np.moveaxis(T, 0, -1).reshape(npar, sa)
            tot = T.sum(axis=1, keepdims=True)
            cpt = np.where(tot > 0, T / np.where(tot > 0, tot, 1.0), 1.0 / sa)
            cdf = np.cumsum(cpt, axis=1)
            cdf = cdf / cdf[:, -1:]
            cdf[:, -1] = 1.0
            with np.errstate(divide="ignore"):
                lc = np.log(cpt)
            self.cond.append(dict(attr=attr, par=par, pdims=pdims, sa=sa, logcpt=lc, cpt=cpt,
                                  flat=(np.arange(npar)[:, None] + cdf).ravel()))

    def _pidx(self, X, c):
        if not c["par"]:
            return np.zeros(X.shape[0], np.int64)
        return np.ravel_multi_index(tuple(X[:, p] for p in c["par"]), c["pdims"])

    def logp(self, X):
        lp = np.zeros(X.shape[0])
        with np.errstate(invalid="ignore"):
            for c in self.cond:
                lp = lp + c["logcpt"][self._pidx(X, c), X[:, c["attr"]]]
        return lp

    def sample(self, N, rng):
        X = np.zeros((N, self.d), np.int64)
        for c in self.cond:
            pi = self._pidx(X, c)
            idx = np.searchsorted(c["flat"], pi + rng.random(N), side="right")
            X[:, c["attr"]] = np.clip(idx - pi * c["sa"], 0, c["sa"] - 1)
        return X


def fit(sizes, meas):
    return PBModel(sizes, meas)


# ------------------------------------------------------------------ releases / deletion
def release(pbd, sg, N, seed_meas, seed_samp):
    meas = measure_fresh(pbd, np.zeros((0, pbd.d), np.int64), sg, np.random.default_rng(seed_meas))
    t = time.perf_counter()
    model = fit(pbd.sizes, meas)
    ft = time.perf_counter() - t
    g = np.random.default_rng(seed_samp)
    gs = g.bit_generator.state
    S = model.sample(N, g)
    return dict(meas=meas, model=model, S=S, lpS=model.logp(S)), gs, ft


def delete(pbd, st, XB, method, sg, lam, seed_meas, seed_samp, reuse=None, couple_fn=None):
    """method REGEN | SUBTRACT | OURS. couple_fn = mst_real.couple (generic in logp/sample)."""
    t0 = time.perf_counter()
    XB = np.atleast_2d(np.asarray(XB, np.int64))
    R = np.vstack([st["meas"]["R"], XB])
    N = st["S"].shape[0]
    rm = np.random.default_rng(seed_meas)
    g = np.random.default_rng(seed_samp)
    gs = g.bit_generator.state
    tsel = tf = tc = 0.0
    if method == "REGEN":
        t1 = time.perf_counter(); meas = measure_fresh(pbd, R, sg, rm); tsel = time.perf_counter() - t1
        t1 = time.perf_counter(); model = fit(pbd.sizes, meas); tf = time.perf_counter() - t1
        t1 = time.perf_counter(); S = model.sample(N, g); lpS = model.logp(S); tc = time.perf_counter() - t1
        rep = None
    else:
        t1 = time.perf_counter()
        meas = measure_subtract(pbd, st["meas"], XB) if method == "SUBTRACT" else measure_ours(pbd, R, st["meas"], sg, lam, rm)
        tsel = time.perf_counter() - t1
        if reuse is not None:
            assert same_meas(meas, reuse[0]), "reuse requires identical measurements"
            model = reuse[1]
        else:
            t1 = time.perf_counter(); model = fit(pbd.sizes, meas); tf = time.perf_counter() - t1
        t1 = time.perf_counter()
        with np.errstate(over="ignore", invalid="ignore"):
            S, lpS, rep = couple_fn(st["S"], st["lpS"], st["model"], model, g)
        tc = time.perf_counter() - t1
    new = dict(meas=meas, model=model, S=S, lpS=lpS)
    sh = len(set(meas["net"]) & set(st["meas"]["net"]))
    return new, dict(replaced=rep, shared=sh, select_sec=tsel, fit_sec=tf, couple_sec=tc, sec=time.perf_counter() - t0,
                     rng_state_samp=gs)


# ------------------------------------------------------------------ accounting
def rho_two(method, lam, s_shared, rho, d):
    """Realised (rho_del, rho_rem): selection 0.3 rho fresh per release; d marginals of 0.7 rho / d each."""
    if method == "REGEN":
        return rho, 2 * rho
    if method == "SUBTRACT":
        return np.inf, rho
    rt = (1 - SEL_FRAC) * rho / d
    phi = 1 - lam
    qd, qr = av.quadform_ar1([1, 0], phi), av.quadform_ar1([1, 1], phi)
    rd = SEL_FRAC * rho + rt * (s_shared * qd + (d - s_shared))
    rr = 2 * SEL_FRAC * rho + rt * (s_shared * qr + 2 * (d - s_shared))
    return rd, rr


def rho_two_worst(method, lam, rho, d):
    if method in ("REGEN", "SUBTRACT"):
        return rho_two(method, lam, d, rho, d)
    return rho_two(method, lam, d, rho, d)[0], rho_two(method, lam, 0, rho, d)[1]


def lambda_star_pb(d=10):
    """Minimax lam with persistent marginals: rho_del(all shared) = rho_rem(all shared)."""
    f = lambda l: rho_two("OURS", l, d, 1.0, d)[0] - rho_two("OURS", l, d, 1.0, d)[1]  # noqa: E731
    return float(brentq(f, 1e-6, 1.0 - 1e-9, xtol=1e-14))


# ------------------------------------------------------------------ noisy-table attacks
def amarg_w(pbd, old, new, R_mx, R2, C, sg, method, lam):
    """Deleted target x = C[0]; R_mx = removed rows defining D \\ {x}; R2 = removed rows of the new release."""
    s2 = sg["sigma"] ** 2
    sc = np.zeros(C.shape[0])
    for key in old["net"]:
        a = old["y"][key] - pbd.table_counts(key, R_mx)
        cells = cell_index(pbd.sizes, key, C)
        inb = key in new["y"]
        if method == "SUBTRACT" and inb:
            sc += (a - (new["y"][key] - pbd.table_counts(key, R2)))[cells] / s2
            continue
        phi = (1.0 - lam) if (method == "OURS" and inb) else 0.0
        b = (new["y"][key] - pbd.table_counts(key, R2)) if inb else 0.0
        v = s2 * (1 - phi ** 2)
        sc += (a - phi * b)[cells] / v - 1.0 / (2 * v)
    return sc


def arem(pbd, old, new, R_mr, R2_mr, C, sg, method, lam):
    s2 = sg["sigma"] ** 2
    one, two = np.zeros(C.shape[0]), np.zeros(C.shape[0])
    for key in old["net"]:
        cells = cell_index(pbd.sizes, key, C)
        a = old["y"][key] - pbd.table_counts(key, R_mr)
        t1 = a[cells] / s2 - 1.0 / (2 * s2)
        one += t1
        if key in new["y"]:
            b = new["y"][key] - pbd.table_counts(key, R2_mr)
            phi = {"REGEN": 0.0, "SUBTRACT": 1.0}.get(method, 1.0 - lam)
            two += (a + b)[cells] / (s2 * (1 + phi)) - 1.0 / (s2 * (1 + phi))
        else:
            two += t1
    for key in new["net"]:
        if key not in old["y"]:
            cells = cell_index(pbd.sizes, key, C)
            b = new["y"][key] - pbd.table_counts(key, R2_mr)
            two += b[cells] / s2 - 1.0 / (2 * s2)
    return one, two
