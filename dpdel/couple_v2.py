"""Campaign block 5: mst_real.couple with an exhaustion counter (per-row proposal cap C = 1e6, PI-approved).
RNG use and output are identical to mst_real.couple. A replaced row's proposal count is the gap between successive
accepted proposals (rows are filled in proposal order); a gap > C counts as an exhaustion and drawing simply continues
(exactness kept). The 5e7 global safeguard of mst_real.couple is kept."""
import numpy as np

C_ROW = 10 ** 6


def couple(S, lpS, old, new, rng, max_props=50_000_000, C=C_ROW):
    lp_new_S = new.logp(S)
    keep = rng.random(S.shape[0]) < np.exp(np.minimum(0.0, lp_new_S - lpS))
    rep = np.flatnonzero(~keep)
    S2, lp2 = S.copy(), lp_new_S.copy()
    need, got_r, got_l, props = rep.size, [], [], 0
    acc_est = max(need / S.shape[0], 1e-4)
    acc_global = []
    while need > 0:
        B = int(min(max(256, 1.25 * need / acc_est), 2_000_000))
        cand = new.sample(B, rng)
        ln, lo = new.logp(cand), old.logp(cand)
        a = rng.random(B) < np.maximum(0.0, 1.0 - np.exp(lo - ln))
        idx = np.flatnonzero(a)
        if idx.size:
            acc_est = max(idx.size / B, 1e-6)
            take = idx[:need]
            got_r.append(cand[take])
            got_l.append(ln[take])
            acc_global.append(props + take)
            need -= take.size
        props += B
        if props > max_props:
            raise RuntimeError("COUPLE: too many proposals")
    if rep.size:
        S2[rep] = np.concatenate(got_r)[:rep.size]
        lp2[rep] = np.concatenate(got_l)[:rep.size]
    if acc_global:
        g = np.concatenate(acc_global)[:rep.size]
        gaps = np.diff(np.concatenate([[-1], g]))
        stats = dict(exhaustions=int((gaps > C).sum()), max_proposals_per_row=int(gaps.max()), proposals=int(props), replaced=int(rep.size))
    else:
        stats = dict(exhaustions=0, max_proposals_per_row=0, proposals=int(props), replaced=int(rep.size))
    return S2, lp2, rep, stats
