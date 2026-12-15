"""Campaign block 2, Step 0a: compare Private-PGM estimation engines on 3 adult measurement sets.
Reference: MD 4000 iterations. Candidates: MD 1000, IG 1000, RDA 1000 (same measurements, cold start).
Adopt an engine only if max clique TV <= MD-1000's AND >= 1.5x faster. Writes results/campaign_b2/engine.csv."""
import os
import sys

for _v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]:
    os.environ[_v] = "1"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dpdel import env  # noqa: E402

env.lower_priority()
import contextlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from dpdel import data  # noqa: E402
from dpdel import mst_real as mr  # noqa: E402

OUT = os.path.join(ROOT, "results", "campaign_b2")
D = data.load("adult")
spec = mr.Spec(D["sizes"])
cnt = spec.counts(D["X"])
rows = []
t00 = time.time()


def fit(meas, sg, iters, engine):
    ms = [(None, meas["y1"][j], sg["sig1"], (spec.names[j],)) for j in range(spec.d)]
    for a, b in sorted(meas["edges"]):
        ms.append((None, meas["y2"][(a, b)], sg["sig2"], (spec.names[a], spec.names[b])))
    eng = mr.mbi.FactoredInference(spec.dom, iters=iters)
    t = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        m = eng.estimate(ms, engine=engine, options={})
    return m, time.perf_counter() - t


def tv(m1, m2):
    return max(0.5 * np.abs(m1.marginals[c].datavector() / m1.marginals[c].datavector().sum()
                            - m2.marginals[c].datavector() / m2.marginals[c].datavector().sum()).sum() for c in m1.cliques)


for i, eps in enumerate([1.0, 4.0, 1.0]):
    sg = mr.sigmas(eps, spec.d)
    meas = mr.measure_fresh(spec, cnt, sg, np.random.default_rng([40, i]))
    ref, tr = fit(meas, sg, 4000, "MD")
    rows.append(dict(set=i, eps=eps, engine="MD", iters=4000, sec=tr, max_clique_tv_vs_md4000=0.0))
    for eng, it in (("MD", 1000), ("IG", 1000), ("RDA", 1000)):
        m, s = fit(meas, sg, it, eng)
        rows.append(dict(set=i, eps=eps, engine=eng, iters=it, sec=s, max_clique_tv_vs_md4000=tv(m, ref)))
        print(i, eps, eng, it, f"{s:.1f}s TV {rows[-1]['max_clique_tv_vs_md4000']:.4f}", flush=True)
R = pd.DataFrame(rows)
R.to_csv(os.path.join(OUT, "engine.csv"), index=False)
g = R[R.iters == 1000].groupby("engine").agg(sec=("sec", "mean"), tv=("max_clique_tv_vs_md4000", "mean"),
                                             tv_max=("max_clique_tv_vs_md4000", "max")).reset_index()
md = g[g.engine == "MD"].iloc[0]
dec = {"adopted": "MD", "rows": g.to_dict("records")}
for _, r in g[g.engine != "MD"].iterrows():
    tv_ok = all(R[(R.engine == r.engine) & (R.iters == 1000)].set_index("set").max_clique_tv_vs_md4000
                <= R[(R.engine == "MD") & (R.iters == 1000)].set_index("set").max_clique_tv_vs_md4000 + 1e-12)
    speed = md.sec / r.sec
    dec[r.engine] = dict(tv_ok_all_sets=bool(tv_ok), speedup=float(speed), qualifies=bool(tv_ok and speed >= 1.5))
cands = [e for e in ("IG", "RDA") if dec[e]["qualifies"]]
if cands:
    dec["adopted"] = min(cands, key=lambda e: g[g.engine == e].sec.iloc[0])
dec["minutes"] = (time.time() - t00) / 60
json.dump(dec, open(os.path.join(OUT, "engine_decision.json"), "w"), indent=2)
print(json.dumps(dec, indent=1))
