"""Deletion responses: REGEN, SUBTRACT (lam = 0), OURS-lam, NO-UNLEARN; COUPLE."""
import time

import numpy as np

from . import synth


def refresh(Z, sigma, lam, rng, mask=None):
    """Z' = (1 - lam) Z + sqrt(lam (2 - lam)) sigma xi."""
    if lam == 0:
        return Z.copy()
    out = (1 - lam) * Z + np.sqrt(lam * (2 - lam)) * sigma * rng.standard_normal(Z.shape)
    return out * mask if mask is not None else out


def couple(S, lp_old_S, m_old, m_new, rng, d, max_props=50_000_000):
    """Per-row maximal coupling. Returns (S_new, lp_new_S_new, replaced_idx, n_proposals)."""
    lp_new_S = synth.logp(m_new, S)
    keep = rng.random(S.shape[0]) < np.exp(np.minimum(0.0, lp_new_S - lp_old_S))
    rep = np.flatnonzero(~keep)
    S_new = S.copy()
    lp_out = lp_new_S.copy()
    need = rep.size
    got_rows, got_lp = [], []
    props = 0
    acc_est = max(need / S.shape[0], 1e-4)
    while need > 0:
        B = int(min(max(256, 1.25 * need / acc_est), 2_000_000))
        cand = synth.sample(m_new, B, rng, d)
        ln = synth.logp(m_new, cand)
        lo = synth.logp(m_old, cand)
        a = rng.random(B) < np.maximum(0.0, 1.0 - np.exp(lo - ln))
        props += B
        idx = np.flatnonzero(a)
        if idx.size:
            acc_est = max(idx.size / B, 1e-6)
            take = idx[:need]  # proposals are i.i.d.; first accepted ones in order
            got_rows.append(cand[take])
            got_lp.append(ln[take])
            need -= take.size
        if props > max_props:
            raise RuntimeError("COUPLE: too many proposals")
    if rep.size:
        S_new[rep] = np.concatenate(got_rows)[:rep.size]
        lp_out[rep] = np.concatenate(got_lp)[:rep.size]
    return S_new, lp_out, rep, props


def delete(state, x, method, dom, rng, lam=None):
    """Apply one deletion to a stored state. Returns (new_state, info)."""
    t0 = time.perf_counter()
    counts2 = synth.remove_record(state["counts"], x, dom)
    N = state["S"].shape[0]
    info = dict(method=method, lam=lam)
    if method == "NO-UNLEARN":
        new = dict(state)
        info.update(replaced=np.empty(0, int), tree_changed=False, props=0)
    elif method == "REGEN":
        new = synth.release(counts2, dom, state["eps"], N, rng)
        info.update(replaced=None, tree_changed=new["edges"] != state["edges"], props=0)
    else:  # SUBTRACT (lam = 0) or OURS-lam
        sg = state["sg"]
        Zsel = refresh(state["Zsel"], sg["sig_sel"], lam, rng, dom.mask)
        edges = synth.select_tree(counts2 + Zsel, dom)
        Zmeas, cmeas = {}, {}
        for e in edges:
            p = synth.edge_pair(e)
            m = dom.mask[dom.pidx[p]]
            if p in state["Zmeas"]:
                Zmeas[p] = refresh(state["Zmeas"][p], sg["sig_meas"], lam, rng, m)
            else:
                Zmeas[p] = synth.gauss(dom, sg["sig_meas"], rng, (dom.M, dom.M)) * m
            cmeas[p] = counts2[dom.pidx[p]] + Zmeas[p]
        model = synth.fit_model(cmeas, edges, dom)
        S, lpS, rep, props = couple(state["S"], state["lpS"], state["model"], model, rng, dom.d)
        new = dict(counts=counts2, Zsel=Zsel, edges=edges, Zmeas=Zmeas, cmeas=cmeas,
                   model=model, S=S, lpS=lpS, eps=state["eps"], sg=sg)
        info.update(replaced=rep, tree_changed=edges != state["edges"], props=props)
    if method == "NO-UNLEARN":
        new["counts"] = counts2  # bookkeeping only; release unchanged
    info["ms"] = (time.perf_counter() - t0) * 1000
    return new, info


# ------------------------------------------------------------------ multisets
class RowKey:
    """Exact mixed-radix row keys when prod(sizes) < 2^62, else a 64-bit random linear
    hash (collision probability ~ N^2 / 2^64, negligible)."""

    def __init__(self, sizes):
        sizes = np.asarray(sizes, int)
        self.exact = float(np.sum(np.log2(sizes))) < 62
        if self.exact:
            r = np.ones(len(sizes), np.int64)
            for j in range(len(sizes) - 2, -1, -1):
                r[j] = r[j + 1] * sizes[j + 1]
            self.m = r
        else:
            g = np.random.default_rng(12345)
            self.m = g.integers(1, 2 ** 62, size=len(sizes), dtype=np.int64) | 1

    def __call__(self, S):
        if self.exact:
            return S.astype(np.int64) @ self.m
        with np.errstate(over="ignore"):
            return (S.astype(np.uint64) * self.m.astype(np.uint64)).sum(axis=1).view(np.int64)


def ms_intersection(ka, kb):
    ua, ca = np.unique(ka, return_counts=True)
    ub, cb = np.unique(kb, return_counts=True)
    _, ia, ib = np.intersect1d(ua, ub, assume_unique=True, return_indices=True)
    return int(np.minimum(ca[ia], cb[ib]).sum())


def ms_difference_rows(A, B, key):
    """Rows of multiset(A) - multiset(B)."""
    if A.shape[0] == 0:
        return A
    ka, kb = key(A), key(B)
    ua, ia, ca = np.unique(ka, return_index=True, return_counts=True)
    ub, cb = np.unique(kb, return_counts=True)
    cbm = np.zeros_like(ca)
    if len(ub):
        pos = np.minimum(np.searchsorted(ub, ua), len(ub) - 1)
        hit = ub[pos] == ua
        cbm[hit] = cb[pos[hit]]
    rem = np.maximum(ca - cbm, 0)
    return A[np.repeat(ia, rem)]


def churn_and_removed(S_old, S_new, replaced, key):
    """churn_multiset and removed multiset R. For coupled methods the common rows cancel,
    so both are computed exactly from the replaced positions only."""
    N = S_old.shape[0]
    if replaced is not None:
        Ao, An = S_old[replaced], S_new[replaced]
        inter = (N - replaced.size) + (ms_intersection(key(Ao), key(An)) if replaced.size else 0)
        R = ms_difference_rows(Ao, An, key)
    else:
        inter = ms_intersection(key(S_old), key(S_new))
        R = ms_difference_rows(S_old, S_new, key)
    return 1.0 - inter / N, R
