"""Stage 5 (v2) exactness on the v1 toy: BATCH (drop the first k records) and SPLIT
(separate lam for selection and measurement noise). Reuses dpdel.toy unchanged."""
import numpy as np
from scipy import stats

from . import accounting as acc
from . import toy


def delete_split(st, c2, sg, lam_sel, lam_meas, rng):
    a_s = np.sqrt(lam_sel * (2 - lam_sel))
    a_m = np.sqrt(lam_meas * (2 - lam_meas))
    Zsel = (1 - lam_sel) * st["Zsel"] + a_s * sg["sig_sel"] * rng.standard_normal(st["Zsel"].shape)
    csel = c2[None] + Zsel
    tree = np.argmin(toy.mi(csel), axis=1)
    Zref = (1 - lam_meas) * st["Zmeas"] + a_m * sg["sig_meas"] * rng.standard_normal(st["Zmeas"].shape)
    Znew = rng.standard_normal(st["Zmeas"].shape) * sg["sig_meas"]
    old_edge = np.arange(3)[None, :] != st["tree"][:, None]
    Zmeas = np.where(old_edge[:, :, None, None], Zref, Znew)
    return dict(Zsel=Zsel, csel=csel, tree=tree, Zmeas=Zmeas, cmeas=c2[None] + Zmeas)


def run(lam_sel, lam_meas, k=1, R=100_000, N=4, eps=1.0, seed=0, label=""):
    rng = np.random.default_rng([seed, int(lam_sel * 1000), int(lam_meas * 1000), k, 77])
    X = np.random.default_rng(5).integers(0, 3, size=(40, 3))
    c = toy.counts_of(X)
    c2 = toy.counts_of(X[k:])
    sg = acc.sigmas(eps, 3)
    A = toy.fresh(c, sg, R, rng)
    PA = toy.joint(A["cmeas"], A["tree"])
    SA = toy.sample_rows(PA, N, rng)
    A2 = delete_split(A, c2, sg, lam_sel, lam_meas, rng)
    PA2 = toy.joint(A2["cmeas"], A2["tree"])
    SA2, nrep, tv = toy.couple(SA, PA, PA2, rng)
    B = toy.fresh(c2, sg, R, rng)
    PB = toy.joint(B["cmeas"], B["tree"])
    SB = toy.sample_rows(PB, N, rng)
    tab = np.vstack([np.bincount(A2["tree"] * 27 + SA2[:, 0], minlength=81),
                     np.bincount(B["tree"] * 27 + SB[:, 0], minlength=81)])
    tab = tab[:, tab.sum(0) > 0]
    chi = stats.chi2_contingency(tab)
    ks = stats.ks_2samp(A2["csel"][:, 0, 0, 0], B["csel"][:, 0, 0, 0])
    return dict(config=label, k=k, lam_sel=lam_sel, lam_meas=lam_meas, R=R,
                chi2=float(chi[0]), chi2_df=int(chi[2]), chi2_p=float(chi[1]),
                ks_cell_stat=float(ks.statistic), ks_cell_p=float(ks.pvalue),
                mean_replaced=float(nrep.mean()), mean_N_tv=float(N * tv.mean()),
                tree_change_rate=float(np.mean(A2["tree"] != A["tree"])))
