"""Campaign block 1 additions (earlier modules untouched): census loader, split check,
exchangeable decoys, A-DROP, row-attack ceilings, cached real-MST releases (exact row regeneration)."""
import gzip
import hashlib
import json
import os
import pickle

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import norm
from sklearn.model_selection import train_test_split

from . import data
from . import mst_real as mr

ROOT = data.ROOT


# ------------------------------------------------------------------ data
def load_large():
    """Identical to run_pilot_v3.load_large (copied so the v3 runner is not imported)."""
    meta = json.load(open(os.path.join(ROOT, "data", "raw", "datasets_v3.json")))
    keyn = list(meta)[0]
    m = meta[keyn]
    p = os.path.join(ROOT, m["file"])
    h = data.sha256_of(p)
    if h != m["sha256"]:
        raise SystemExit(f"STOP: {keyn} sha256 {h} != {m['sha256']}")
    df = pd.read_csv(p, low_memory=False)
    assert list(df.shape) == m["shape"]
    dropped = {"census-income": ["V25"], "covertype": []}[keyn]
    target = {"census-income": "V42", "covertype": df.columns[-1]}[keyn]
    df = df.drop(columns=dropped)
    Xa, cols, levels = data.encode(df, target)
    t = cols.index(target)
    idx = np.arange(Xa.shape[0])
    tr, te = train_test_split(idx, test_size=0.2, stratify=Xa[:, t], random_state=0)
    sizes = np.array([len(l) for l in levels])
    return dict(name=keyn, X=Xa[np.sort(tr)], Xtest=Xa[np.sort(te)], sizes=sizes, target=t, n=len(tr),
                d=Xa.shape[1], dropped=dropped, cols=cols)


def split_check(D):
    """Chi-square (train vs holdout contingency) per attribute."""
    out = []
    for j in range(D["d"]):
        a = np.bincount(D["X"][:, j], minlength=D["sizes"][j])
        b = np.bincount(D["Xtest"][:, j], minlength=D["sizes"][j])
        keep = (a + b) > 0
        tab = np.vstack([a[keep], b[keep]])
        if tab.shape[1] < 2:
            p = 1.0
        else:
            p = float(stats.chi2_contingency(tab)[1])
        out.append(dict(dataset=D["name"], attribute=j, levels=int(keep.sum()), chi2_p=p,
                        is_target=(j == D["target"])))
    return out


# ------------------------------------------------------------------ attacks / ceilings
def exch_decoys(rng, n_test, m=20):
    return rng.choice(n_test, m, replace=False)


def pick_rates(sc, n_targets):
    """sc[:n_targets] targets, sc[n_targets:] decoys -> per-target pairwise win rate (ties 0.5)."""
    if sc is None:
        return np.full(n_targets, 0.5)
    t, dcy = sc[:n_targets, None], sc[None, n_targets:]
    return np.mean((t > dcy) + 0.5 * (t == dcy), axis=1)


def adrop_scores(spec, drop, S_old, edges_old, C):
    """score(c) = sum_t log((n_drop,t(c_t)+.5)/(|drop|+.5|cells_t|)) - log((n_old,t(c_t)+.5)/(N+.5|cells_t|))
    over the OLD release's tables (all 1-way + its tree edges)."""
    nd, N = drop.shape[0], S_old.shape[0]
    sc = np.zeros(C.shape[0])
    for j in range(spec.d):
        m = int(spec.sizes[j])
        cd = np.bincount(drop[:, j], minlength=m) if nd else np.zeros(m)
        co = np.bincount(S_old[:, j], minlength=m)
        sc += np.log((cd[C[:, j]] + 0.5) / (nd + 0.5 * m)) - np.log((co[C[:, j]] + 0.5) / (N + 0.5 * m))
    for e in edges_old:
        m = int(spec.sizes[e[0]] * spec.sizes[e[1]])
        cd = np.bincount(spec.cell2(drop, e), minlength=m) if nd else np.zeros(m)
        co = np.bincount(spec.cell2(S_old, e), minlength=m)
        cc = spec.cell2(C, e)
        sc += np.log((cd[cc] + 0.5) / (nd + 0.5 * m)) - np.log((co[cc] + 0.5) / (N + 0.5 * m))
    return sc


def adrop_prior_scores(spec, drop, S_old, edges_old, C, kappa=1.0):
    """A-DROP-P (PI-approved primary variant): prior-smoothed toward the old release's distribution,
    score(c) = sum_t log((n_drop,t(c_t) + kappa p_old,t(c_t)) / ((|drop| + kappa) p_old,t(c_t))),
    p_old,t = (n_old,t + 0.5) / (N + 0.5 |cells_t|). A cell absent from the dropped rows scores the same
    constant for every candidate, so rarity alone is not rewarded (the specified +0.5 smoothing is)."""
    nd, N = drop.shape[0], S_old.shape[0]
    sc = np.zeros(C.shape[0])
    tabs = [(lambda X, j=j: X[:, j], int(spec.sizes[j])) for j in range(spec.d)] +            [(lambda X, e=e: spec.cell2(X, e), int(spec.sizes[e[0]] * spec.sizes[e[1]])) for e in edges_old]
    for f, m in tabs:
        po = (np.bincount(f(S_old), minlength=m) + 0.5) / (N + 0.5 * m)
        cd = np.bincount(f(drop), minlength=m) if nd else np.zeros(m)
        cc = f(C)
        sc += np.log((cd[cc] + kappa * po[cc]) / ((nd + kappa) * po[cc]))
    return sc


def ceil_rigorous(rho):
    return 1.0 if not np.isfinite(rho) else float(min(1.0, 0.5 + np.sqrt(rho / 8.0)))


def ceil_gauss(rho):
    return 1.0 if not np.isfinite(rho) else float(norm.cdf(np.sqrt(rho / 2.0)))


# ------------------------------------------------------------------ cached releases
def model_state(model):
    return dict(root=model.root, steps=model.steps, d=model.d)


def model_from_state(st):
    m = mr.TreeModel.__new__(mr.TreeModel)
    m.__dict__.update(st)
    m.mbi = None
    return m


def rows_sha(S):
    return hashlib.sha256(np.ascontiguousarray(S, dtype=np.int64).tobytes()).hexdigest()


class Cache:
    """One gz-pickle per release: measurements + noise, fitted junction-tree tables, RNG seeds and the
    generator state at row generation, parent release, deleted/decoy indices, sha256 of the rows.
    Rows are NOT stored."""

    def __init__(self, root):
        self.root = root
        os.makedirs(root, exist_ok=True)

    def path(self, rid):
        return os.path.join(self.root, rid + ".pkl.gz")

    def put(self, rid, rel, *, kind, seed_samp, state_samp, parent=None, deleted=None, decoys=None, extra=None):
        rec = dict(rid=rid, kind=kind, meas=rel["meas"], model=model_state(rel["model"]), seed_samp=seed_samp,
                   rng_state_samp=state_samp, parent=parent, N=int(rel["S"].shape[0]),
                   deleted=None if deleted is None else np.asarray(deleted),
                   decoys=None if decoys is None else np.asarray(decoys), rows_sha256=rows_sha(rel["S"]),
                   extra=extra or {})
        with gzip.open(self.path(rid), "wb", compresslevel=1) as fh:
            pickle.dump(rec, fh, protocol=5)

    def get(self, rid):
        with gzip.open(self.path(rid), "rb") as fh:
            return pickle.load(fh)

    def regenerate(self, rid):
        """Rows of release rid rebuilt from the cache (recursively through parents), no refitting."""
        rec = self.get(rid)
        model = model_from_state(rec["model"])
        g = np.random.default_rng()
        g.bit_generator.state = rec["rng_state_samp"]
        if rec["parent"] is None or rec["kind"] == "fresh":
            S = model.sample(rec["N"], g)
        else:
            Sp, mp = self.regenerate(rec["parent"])
            S, _, _ = mr.couple(Sp, mp.logp(Sp), mp, model, g)
        return S, model


# ------------------------------------------------------------------ release / deletion with cache info
def release(spec, cnt, sg, N, seed_meas, seed_samp, iters=None):
    meas = mr.measure_fresh(spec, cnt, sg, np.random.default_rng(seed_meas))
    model = mr.fit(spec, meas, sg, iters=iters)
    g = np.random.default_rng(seed_samp)
    st = g.bit_generator.state
    S = model.sample(N, g)
    return dict(cnt=cnt, meas=meas, model=model, S=S, lpS=model.logp(S)), st


def delete_batch(spec, st, XB, method, sg, lam, seed_meas, seed_samp, reuse=None, iters=None):
    """Real-MST BATCH deletion: one refresh on c(D \\ B), then coupling (OURS/SUBTRACT) or fresh sample
    (REGEN). Same code path as mst_real.delete; returns the sampling-rng state for the cache."""
    import time
    t0 = time.perf_counter()
    XB = np.atleast_2d(XB)
    cnt2 = spec.sub(st["cnt"], XB)
    N = st["S"].shape[0]
    rm = np.random.default_rng(seed_meas)
    g = np.random.default_rng(seed_samp)
    gstate = g.bit_generator.state
    tf = 0.0
    if method == "REGEN":
        meas = mr.measure_fresh(spec, cnt2, sg, rm)
        t1 = time.perf_counter(); model = mr.fit(spec, meas, sg, iters=iters); tf = time.perf_counter() - t1
        S = model.sample(N, g)
        lpS, rep = model.logp(S), None
    else:
        if method == "SUBTRACT":
            meas = mr.measure_subtract(spec, st["meas"], XB)
        else:
            meas = mr.measure_ours(spec, cnt2, st["meas"], sg, lam, rm)
        if reuse is not None:
            assert mr.same_meas(meas, reuse[0]), "reuse requires identical measurements"
            model = reuse[1]
        else:
            t1 = time.perf_counter(); model = mr.fit(spec, meas, sg, iters=iters); tf = time.perf_counter() - t1
        S, lpS, rep = mr.couple(st["S"], st["lpS"], st["model"], model, g)
    new = dict(cnt=cnt2, meas=meas, model=model, S=S, lpS=lpS)
    sh = len(set(meas["edges"]) & set(st["meas"]["edges"]))
    return new, dict(replaced=rep, edges_shared=sh, fit_sec=tf, sec=time.perf_counter() - t0,
                     tree_changed=set(meas["edges"]) != set(st["meas"]["edges"]), rng_state_samp=gstate)


def max_clique_tv(m1, m2):
    """max over cliques of TV between the two fits' normalised clique marginals (same cliques)."""
    out = 0.0
    for cl in m1.mbi.cliques:
        a = m1.mbi.marginals[cl].datavector(); b = m2.mbi.marginals[cl].datavector()
        out = max(out, 0.5 * np.abs(a / a.sum() - b / b.sum()).sum())
    return float(out)
