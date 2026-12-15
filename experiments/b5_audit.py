"""Campaign block 5, Step 0: read-only audit. Writes results/campaign_b5/audit_domain.csv and audit.json."""
import gzip
import json
import os
import pickle
import sys

for _v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]:
    os.environ[_v] = "1"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dpdel import env  # noqa: E402

env.lower_priority()
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from dpdel import data  # noqa: E402
from dpdel import privbayes as pb  # noqa: E402

OUT = os.path.join(ROOT, "results", "campaign_b5")


def frames():
    """(name, df used by encode, target, sorted train indices) exactly as each loader builds them."""
    out = {}
    for nm in ("adult", "bank-marketing", "mushroom"):
        df = data.load_frame(nm)
        t = data.TARGET[nm]
        X, cols, _ = data.encode(df, t)
        tr, _ = train_test_split(np.arange(X.shape[0]), test_size=0.2, stratify=X[:, cols.index(t)], random_state=0)
        out[nm] = (df, t, np.sort(tr))
    m = json.load(open(os.path.join(ROOT, "data", "raw", "datasets_b2.json")))
    k = list(m)[0]
    df = pd.read_csv(os.path.join(ROOT, m[k]["file"]), low_memory=False)
    t = m[k]["default_target"]
    X, cols, _ = data.encode(df, t)
    tr, _ = train_test_split(np.arange(X.shape[0]), test_size=0.2, stratify=X[:, cols.index(t)], random_state=0)
    out["electricity"] = (df, t, np.sort(tr))
    m = json.load(open(os.path.join(ROOT, "data", "raw", "datasets_v3.json")))
    df = pd.read_csv(os.path.join(ROOT, m["census-income"]["file"]), low_memory=False).drop(columns=["V25"])
    X, cols, _ = data.encode(df, "V42")
    tr, _ = train_test_split(np.arange(X.shape[0]), test_size=0.2, stratify=X[:, cols.index("V42")], random_state=0)
    out["census-income"] = (df, "V42", np.sort(tr))
    return out


class DomainModel:
    """Exact emulation of data.encode's domain construction, with O(1) re-evaluation after removing rows."""

    def __init__(self, df, target):
        self.df, self.target, self.cols = df, target, list(df.columns)
        self.info = {}
        for c in self.cols:
            s = df[c]
            if c != target and pd.api.types.is_numeric_dtype(s):
                v = s.to_numpy(dtype=float)
                ok = ~np.isnan(v)
                lo, hi = np.nanmin(v), np.nanmax(v)
                self.info[c] = ("num", v, lo, hi, int((v == lo).sum()), int((v == hi).sum()), int((~ok).sum()))
            else:
                st = s.astype(object).where(s.notna(), "NA").astype(str)
                self.info[c] = ("cat", st.to_numpy(), st.value_counts())

    @staticmethod
    def _levels(vc):
        vc = vc[vc > 0]
        vc = vc.sort_index(kind="stable").sort_values(ascending=False, kind="stable")
        if len(vc) > data.MAX_CATS:
            keep = list(vc.index[:data.MAX_CATS - 1])
            return tuple(sorted(keep + ["OTHER"])) if "OTHER" not in keep else tuple(sorted(keep))
        return tuple(sorted(vc.index))

    def changes(self, rows):
        what = []
        for c in self.cols:
            inf = self.info[c]
            if inf[0] == "num":
                _, v, lo, hi, nlo, nhi, nna = inf
                vals = v[rows]
                if (vals == lo).sum() >= nlo and nlo > 0:
                    what.append(f"{c}: min (lower bin edge) changes")
                if (vals == hi).sum() >= nhi and nhi > 0:
                    what.append(f"{c}: max (upper bin edge) changes")
                if nna > 0 and np.isnan(vals).sum() >= nna:
                    what.append(f"{c}: NA level disappears")
            else:
                _, st, vc = inf
                vc2 = vc.copy()
                for val in st[rows]:
                    vc2[val] -= 1
                if self._levels(vc) != self._levels(vc2):
                    gone = [k for k in vc.index if vc2[k] <= 0]
                    what.append(f"{c}: category list / OTHER merge changes" + (f" (level {gone} disappears)" if gone else ""))
        return what


def trials():
    """Main-table trials of blocks 2-3 and the block-3 mushroom real-MST trials (single deletions)."""
    T = []
    tr2 = {"adult": 2, "bank-marketing": 2, "electricity": 2, "census-income": 1}
    seeds = {"adult": range(0, 10), "bank-marketing": range(0, 10), "electricity": range(0, 15), "census-income": range(0, 10)}
    for di, ds in enumerate(("adult", "bank-marketing", "electricity", "census-income")):
        for e in (1, 4):
            for seed in seeds[ds]:
                for t in range(tr2[ds]):
                    blk = "block2" if seed < 5 else "block3"
                    T.append((ds, e, seed, t, blk, [50, di, seed, e, 2, t],
                              f"s2_{ds}_e{e}_s{seed}_base_t{t}_REGEN" if blk == "block2" else f"s4_{ds}_e{e}_s{seed}_base_t{t}_REGEN"))
    for e in (1, 4):
        for seed in range(10):
            for t in range(2):
                T.append(("mushroom", e, seed, t, "block3", [90, seed, e, 2, t], f"s2_mushroom_e{e}_s{seed}_base_t{t}_REGEN"))
    return T


def cached_deleted(blk, rid):
    d = os.path.join(ROOT, "results", "campaign_b2" if blk == "block2" else "campaign_b3", "cache")
    p = os.path.join(d, rid.replace("*", "star") + ".pkl.gz")
    if not os.path.exists(p):
        return None
    with gzip.open(p, "rb") as fh:
        return [int(v) for v in pickle.load(fh)["deleted"]]


def main():
    F = frames()
    DM = {k: DomainModel(df, t) for k, (df, t, _) in F.items()}
    rows, verified, mismatched = [], 0, 0
    for ds, e, seed, t, blk, sl, rid in trials():
        df, tgt, tr = F[ds]
        n = len(tr)
        xi = int(np.random.default_rng(sl).integers(n))
        cd = cached_deleted(blk, rid)
        if cd is not None:
            if cd == [xi]:
                verified += 1
            else:
                mismatched += 1
        what = DM[ds].changes(np.array([tr[xi]]))
        rows.append(dict(dataset=ds, eps=e, seed=seed, trial=t, block=blk, deleted_train_index=xi, raw_row=int(tr[xi]),
                         redraw_verified_against_cache=cd == [xi] if cd is not None else None,
                         changed="yes" if what else "no", what_changed="; ".join(what)))
    A = pd.DataFrame(rows)
    A.to_csv(os.path.join(OUT, "audit_domain.csv"), index=False)
    # 0b coupling
    mins = []
    m10 = pd.read_csv(os.path.join(ROOT, "results", "campaign_b3", "main10_new_trials.csv"))
    m2 = pd.read_csv(os.path.join(ROOT, "results", "campaign_b2", "main_trials.csv"))
    for src, df_ in (("b3 main table", pd.concat([m10, m2])),):
        g = df_[df_.method == "OURS-1"].groupby(["dataset", "eps"]).churn_multiset.mean()
        mins += [(f"{src} {k[0]} e{k[1]:g}", v) for k, v in g.items()]
    mu = pd.read_csv(os.path.join(ROOT, "results", "campaign_b3", "mushroom_mst.csv"))
    mins += [(f"b3 mushroom e{k:g}", v) for k, v in mu[mu.method == "OURS-1"].groupby("eps").churn_multiset.mean().items()]
    t6 = pd.read_csv(os.path.join(ROOT, "results", "campaign_b3", "t6_trials.csv"))
    mins += [("b3 T6 adult e4", t6[t6.method == "OURS-1"].churn_multiset.mean())]
    f6 = pd.read_csv(os.path.join(ROOT, "results", "campaign_b4", "frontier6.csv"))
    mins += [(f"b4 frontier e{k:g}", v) for k, v in f6[f6.method == "OURS-1"].groupby("eps").churn_multiset.mean().items()]
    s6 = pd.read_csv(os.path.join(ROOT, "results", "campaign_b4", "stream6.csv"))
    mins += [(f"b4 stream {k[1]} e{k[0]:g}", v) for k, v in s6.groupby(["eps", "strategy"]).mean_update_churn.mean().items()]
    lab, tvmin = min(mins, key=lambda z: z[1])
    Nmax, C = 239428, 10 ** 6
    log10_bound = np.log10(Nmax) + C * np.log10(1 - tvmin)
    # 0c PrivBayes sensitivity
    sens = []
    for ds in ("adult", "bank-marketing", "electricity", "census-income", "mushroom"):
        n = len(F[ds][2])
        dI = lambda m: (2.0 / m) * np.log((m + 1) / 2.0) + ((m - 1) / m) * np.log((m + 1) / (m - 1))  # noqa: E731
        for k in (1, 10):
            r = dI(n - k) / dI(n)
            sens.append(dict(dataset=ds, n=n, removed=k, sens_n=dI(n), sens_n_minus_k=dI(n - k), rel_change_sensitivity=r - 1,
                             rel_change_em_scale=1 / r - 1))
    au = dict(
        domain=dict(
            rule=("data.encode is applied to the WHOLE raw table (train + holdout together) before the 80/20 stratified split "
                  "(random_state 0). Numeric non-target columns: 8 equal-width bins over [min, max] of the whole column "
                  "(np.linspace), values assigned with searchsorted on the inner edges and clipped to bins 0..7; an extra 'NA' "
                  "level if the column has any missing value. Other columns (and the target): missing -> 'NA'; if more than 16 "
                  "distinct values, the 15 most frequent (ties broken by sorted value) are kept and the rest become 'OTHER'; "
                  "levels are the sorted distinct values. Census drops V25; electricity drops nothing."),
            trials=len(A), changed=int((A.changed == "yes").sum()), redraw_verified=verified, redraw_mismatched=mismatched,
            redraw_unverifiable=int(A.redraw_verified_against_cache.isna().sum()),
            label="deletion-invariant" if (A.changed == "yes").sum() == 0 else "NOT deletion-invariant",
            by_dataset=A.groupby("dataset").changed.apply(lambda s: int((s == "yes").sum())).to_dict()),
        coupling=dict(cap=("mst_real.couple: one GLOBAL cap max_props = 50,000,000 proposals per update (summed over all "
                           "replaced rows); on exhaustion it raises RuntimeError('COUPLE: too many proposals'), which would "
                           "abort the run. There is no per-row cap and no exhaustion counter in blocks 1-4. Every block-1-4 "
                           "run completed, so no exhaustion occurred."),
                      smallest_mean_ours1_churn=dict(cell=lab, value=float(tvmin)), N=Nmax, C_per_row=C,
                      log10_failure_bound_per_update=float(log10_bound),
                      couple_v2="dpdel/couple_v2.py: the same coupling (identical RNG use and output); adds a per-row proposal "
                                "count from the gaps between accepted proposals, an exhaustion counter (gap > C = 1e6; counted, "
                                "drawing continues so exactness is kept) and keeps the 5e7 global safeguard."),
        privbayes=dict(statement=("pb.sigmas(eps, d, n) is called once per (dataset, eps) with n = |D| (the full training "
                                  "split) and the same sg is reused for every release, so the MI sensitivity uses n, not n - |B|, "
                                  "at release 1 and after."), table=sens),
        mst_gauss=("v2.delete_v2 for the coupled methods REFRESHES the selection-score noise across releases: Zsel' = (1-lam_sel) "
                   "Zsel + sqrt(lam_sel(2-lam_sel)) sigma_sel xi (deletion.refresh); REGEN draws it fresh (release_v2)."),
        adjacency=("Replace-one throughout. One count table: one record changes two cells by 1, L2 sensitivity sqrt(2) (Delta^2 = 2); "
                   "sigma is calibrated so that a table's zCDP is Delta^2/(2 sigma^2) = 1/sigma^2. MST-Gauss selection uses noisy pair "
                   "tables with the same Delta^2 = 2. Real MST's exponential-mechanism selection uses L1 score sensitivity 2 (one "
                   "record moves |x - x_hat|_1 by at most 2); PrivBayes' MI score uses Zhang et al.'s one-tuple-replaced bound. "
                   "All match replace-one; add/remove would be sqrt(1) and sensitivity 1."))
    json.dump(au, open(os.path.join(OUT, "audit.json"), "w"), indent=2, default=float)
    print(json.dumps({k: v for k, v in au["domain"].items() if k != "rule"}, indent=1, default=float))
    print(au["coupling"]["smallest_mean_ours1_churn"], "log10 bound", log10_bound)
    print(pd.DataFrame(sens).round(8).to_string(index=False))
    print(A[A.changed == "yes"].head(20).to_string(index=False))


if __name__ == "__main__":
    main()
