"""Campaign block 3 helpers (earlier modules untouched): real-MST fit that works for size-1 tables, headline
ratio bootstrap, TOST labels, a cache that stores any picklable model, real-MST stream accounting."""
import contextlib
import gzip
import io
import os
import pickle

import numpy as np
from scipy import stats

from . import accounting_v3 as av
from . import b1, b2
from . import mst_real as mr


def lipschitz_identity(spec, ms):
    """Private-PGM's FactoredInference._lipschitz for identity measurement matrices (eig(Q'Q) = 1), computed in
    closed form: max over model cliques of sum_{measurements in clique} size(cl) / size(proj) / sigma^2."""
    cliques = mr.mbi.GraphicalModel(spec.dom, [m[3] for m in ms]).cliques
    eigs = {cl: 0.0 for cl in cliques}
    for _, y, noise, proj in ms:
        for cl in cliques:
            if set(proj) <= set(cl):
                eigs[cl] += spec.dom.size(cl) / spec.dom.size(proj) / noise ** 2
                break
    return max(eigs.values())


def fit_mst(spec, meas, sg, iters=None, engine=None):
    """b2.fit, except that when a measured table has a single cell (mushroom's constant attribute) the
    Lipschitz constant is passed explicitly (Private-PGM's eigsh path fails for 1x1). Identical to b2.fit
    otherwise (same engine, iterations, cold start)."""
    ms = [(None, meas["y1"][j], sg["sig1"], (spec.names[j],)) for j in range(spec.d)]
    for a, b in sorted(meas["edges"]):
        ms.append((None, meas["y2"][(a, b)], sg["sig2"], (spec.names[a], spec.names[b])))
    eng_name = b2.ENGINE if engine is None else engine
    opts = {}
    if eng_name in ("RDA", "IG") and min(y.size for _, y, _, _ in ms) == 1:
        opts = {"lipschitz": lipschitz_identity(spec, ms)}
    eng = mr.mbi.FactoredInference(spec.dom, iters=b2.ITERS if iters is None else iters)
    with contextlib.redirect_stdout(io.StringIO()):
        m = eng.estimate(ms, engine=eng_name, options=opts)
    return mr.TreeModel(spec, m)


# ------------------------------------------------------------------ statistics
def seed_means(df, cond, col):
    d = df
    for k, v in cond.items():
        d = d[d[k] == v]
    return d.groupby("seed")[col].mean()


def ratio_boot(num, den, B=10000, seed=12345, level=0.90):
    """Headline ratio = mean(num) / mean(den) over seeds (paired by seed); bootstrap CI resampling seeds."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    k = len(num)
    r = num.mean() / den.mean()
    g = np.random.default_rng(seed)
    idx = g.integers(0, k, size=(B, k))
    rb = num[idx].mean(axis=1) / den[idx].mean(axis=1)
    a = (1 - level) / 2
    return float(r), float(np.quantile(rb, a)), float(np.quantile(rb, 1 - a)), k


def ci_t(x, level=0.90):
    x = np.asarray(x, float)
    k = len(x)
    m = float(x.mean())
    se = float(x.std(ddof=1) / np.sqrt(k)) if k > 1 else np.nan
    tc = stats.t.ppf(0.5 + level / 2, k - 1) if k > 1 else np.nan
    return m, se, m - tc * se, m + tc * se, k


def tost_label(diffs, margin):
    m, se, lo, hi, k = ci_t(diffs)
    lab = "equivalent" if (lo > -margin and hi < margin) else ("different" if (lo >= margin or hi <= -margin) else "inconclusive")
    return dict(mean_diff=m, se=se, ci90_lo=lo, ci90_hi=hi, df=k - 1, margin=margin, label=lab)


def leak_label(lo, hi):
    return "no material extra leak" if (lo > -0.05 and hi < 0.05) else ("extra leak" if lo > 0.05 else "inconclusive")


# ------------------------------------------------------------------ cache for any picklable model
class Cache(b1.Cache):
    """b1.Cache, but a non-TreeModel (PrivBayes) model is pickled whole (pure numpy)."""

    def path(self, rid):
        return os.path.join(self.root, rid.replace("*", "star") + ".pkl.gz")  # '*' is invalid in Windows file names

    def put(self, rid, rel, *, kind, seed_samp, state_samp, parent=None, deleted=None, decoys=None, extra=None):
        m = rel["model"]
        mstate = b1.model_state(m) if isinstance(m, mr.TreeModel) else None
        rec = dict(rid=rid, kind=kind, meas=rel["meas"], model=mstate, model_obj=None if mstate is not None else m,
                   seed_samp=seed_samp, rng_state_samp=state_samp, parent=parent, N=int(rel["S"].shape[0]),
                   deleted=None if deleted is None else np.asarray(deleted),
                   decoys=None if decoys is None else np.asarray(decoys), rows_sha256=b1.rows_sha(rel["S"]),
                   extra=extra or {})
        with gzip.open(self.path(rid), "wb", compresslevel=1) as fh:
            pickle.dump(rec, fh, protocol=5)

    def regenerate(self, rid):
        rec = self.get(rid)
        model = rec["model_obj"] if rec.get("model_obj") is not None else b1.model_from_state(rec["model"])
        g = np.random.default_rng()
        g.bit_generator.state = rec["rng_state_samp"]
        if rec["parent"] is None or rec["kind"] == "fresh":
            return model.sample(rec["N"], g), model
        Sp, mp = self.regenerate(rec["parent"])
        with np.errstate(over="ignore", invalid="ignore"):
            S, _, _ = mr.couple(Sp, mp.logp(Sp), mp, model, g)
        return S, model


# ------------------------------------------------------------------ real-MST stream accounting
def mst_stream_rho(method, lam, edge_hist, rho, d, j_del=None):
    """Real MST: fresh EM selection (rho/3) in every release the person is in; d one-way tables always
    measured (AR(1) chain unless REGEN); 2-way edges adaptively present (chain while consecutive)."""
    n = len(edge_hist)
    u = [1] * n if j_del is None else [1 if k < j_del else 0 for k in range(n)]
    p = av.mst_parts(rho, d)
    fresh = method == "REGEN"
    phi = 0.0 if fresh else 1.0 - lam
    r = p["rho_sel"] * sum(u)
    r += d * av.table_rho(p["rho1"], [True] * n, [not fresh] * n, u, phi)
    for e in set().union(*edge_hist):
        pres = [e in E for E in edge_hist]
        link = [k > 0 and pres[k] and pres[k - 1] and not fresh for k in range(n)]
        r += av.table_rho(p["rho2"], pres, link, u, phi)
    return r


def mst_stream_worst(method, lam, n, rho, d, j_del=None):
    """Guaranteed over adaptive edge patterns (as accounting_v3.stream_worst): remaining -> edges fresh every
    release; deleted (in releases 0..j-1) -> fresh before the last release it is in, linked across the deletion."""
    p = av.mst_parts(rho, d)
    fresh = method == "REGEN"
    phi = 0.0 if fresh else 1.0 - lam
    u = [1] * n if j_del is None else [1 if k < j_del else 0 for k in range(n)]
    r = p["rho_sel"] * sum(u) + d * av.table_rho(p["rho1"], [True] * n, [not fresh] * n, u, phi)
    m = d - 1
    if j_del is None or fresh:
        r += p["rho2"] * m * sum(u)
    else:
        r += p["rho2"] * m * ((j_del - 1) + (av.quadform_ar1([1, 0], phi) if j_del < n else 1.0))
    return r
