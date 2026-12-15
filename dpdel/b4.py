r"""Campaign block 4: multi-target A-REM with a null control, on top of dpdel.privbayes (unchanged).

RNG scheme extends block 3 Stage 1 (base b = [80, dataset_index, seed, eps]):
  [b, 0]           base measurements (identical to pb.release's measurement stream)
  [b, 2, t]        (deleted x, first target r0)  -- block 3's draw
  [b, 3, t]        decoys of r0                  -- block 3's draw
  [b, 4, t, 0]     REGEN measurements on D \ {x} -- block 3
  [b, 4, t, 3]     OURS-lam*_PB measurements     -- block 3
  [b, 6, t]        extra targets (uniform over D \ {x, r0}, without replacement)
  [b, 7, t, j]     decoys of extra target j
  [b, 8, t]        null-control release on D_null = D \ {all targets of the trial}
With targets_per_trial = 1 the REGEN / OURS values are block 3's exactly.
Null control: the attacker's background for target r is 'every record except r' of the release's dataset, i.e.
D_null itself (r is not in it), so the residual is pure noise and the expected pick is exactly 0.5."""
import numpy as np

from . import b1
from . import privbayes as pb


def trial_targets(n, n_test, b, t, tpt, m=20):
    ix, ir = np.random.default_rng(b + [2, t]).choice(n, 2, replace=False)
    targets = [int(ir)]
    decoys = [b1.exch_decoys(np.random.default_rng(b + [3, t]), n_test, m)]
    if tpt > 1:
        g = np.random.default_rng(b + [6, t])
        pool = g.choice(n, tpt + 1, replace=False)
        extra = [int(v) for v in pool if v not in (ix, ir)][:tpt - 1]
        assert len(extra) == tpt - 1
        targets += extra
        decoys += [b1.exch_decoys(np.random.default_rng(b + [7, t, j]), n_test, m) for j in range(1, tpt)]
    return int(ix), targets, decoys


def null_release(pbd, X, targets, sg, b, t):
    R_null = X[np.asarray(targets)]
    assert len(set(targets)) == len(targets)
    tot = pbd.table_counts((0, ()), R_null).sum()
    assert int(round(tot)) == pbd.n - len(targets), "D_null must have n - targets records"
    return pb.measure_fresh(pbd, R_null, sg, np.random.default_rng(b + [8, t])), R_null


def arem_trial(pbd, X, Xt, old, sg, b, t, tpt, lam_pb, with_ours=True, with_null=True):
    """old: base measurements (pb.measure_fresh with [b, 0]). Returns one dict per target."""
    n, d = pbd.n, pbd.d
    ix, targets, decoys = trial_targets(n, Xt.shape[0], b, t, tpt)
    x = X[ix]
    reg = pb.measure_fresh(pbd, x[None], sg, np.random.default_rng(b + [4, t, 0]))
    our = pb.measure_ours(pbd, x[None], old, sg, lam_pb, np.random.default_rng(b + [4, t, 3])) if with_ours else None
    nul, R_null = null_release(pbd, X, targets, sg, b, t) if with_null else (None, None)
    rho = sg["rho"]
    rr_reg = pb.rho_two("REGEN", 1.0, 0, rho, d)[1]
    sh = len(set(our["net"]) & set(old["net"])) if with_ours else 0
    rr_our = pb.rho_two("OURS", lam_pb, sh, rho, d)[1] if with_ours else np.nan
    out = []
    for j, (ti, dec) in enumerate(zip(targets, decoys)):
        r = X[ti]
        C = np.vstack([r[None], Xt[dec]])
        one, two = pb.arem(pbd, old, reg, r[None], np.vstack([x, r]), C, sg, "REGEN", 1.0)
        row = dict(target_j=j, target=ti, deleted=ix, pick_rem1=b1.pick_rates(one, 1)[0], pick_rem2_regen=b1.pick_rates(two, 1)[0],
                   ceil_rem1_rig=b1.ceil_rigorous(rho), ceil_rem1_gauss=b1.ceil_gauss(rho),
                   ceil_rem2_regen_rig=b1.ceil_rigorous(rr_reg), ceil_rem2_regen_gauss=b1.ceil_gauss(rr_reg))
        if with_ours:
            _, two_o = pb.arem(pbd, old, our, r[None], np.vstack([x, r]), C, sg, "OURS", lam_pb)
            row.update(pick_rem2_ours=b1.pick_rates(two_o, 1)[0], ceil_rem2_ours_rig=b1.ceil_rigorous(rr_our),
                       ceil_rem2_ours_gauss=b1.ceil_gauss(rr_our), shared_ours=sh)
        if with_null:
            one_n, _ = pb.arem(pbd, nul, nul, R_null, R_null, C, sg, "REGEN", 1.0)
            row["pick_null"] = b1.pick_rates(one_n, 1)[0]
        out.append(row)
    seeds = dict(base=b + [0], targets=[b + [2, t], b + [6, t]], decoys=[b + [3, t]] + [b + [7, t, j] for j in range(1, tpt)],
                 regen=b + [4, t, 0], ours=b + [4, t, 3], null=b + [8, t])
    return out, dict(deleted=ix, targets=targets, decoys=[list(map(int, dd)) for dd in decoys], seeds=seeds)
