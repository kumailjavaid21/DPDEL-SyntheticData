"""dpdel campaign block 5b (orchestration only) -- python experiments/run_campaign_b5b.py  (outputs -> results/campaign_b5b)
Re-uses block 5's code unchanged: run_campaign_b5.stage4 / stage3 (imported with DPDEL_OUT pointing here, so its cache
and CSV writes land in results/campaign_b5b), MST-PUB, opt_sigma, couple_v2, attacks_k, synth_bn.
Order: tests -> determinism test (block 5 stage4, seed 0, eps 1, all methods) -> Stage 4 seeds 2-4 (one seed per call;
every RNG stream depends only on (seed, eps), so the call order does not matter) -> forecast after the first seed ->
Stage 3 at eps = 4."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "results", "campaign_b5b")
os.environ["DPDEL_OUT"] = OUT
sys.path.insert(0, os.path.join(ROOT, "experiments"))
import run_campaign_b5 as R5  # noqa: E402  (sets threads = 1 and BELOW_NORMAL priority on import)

import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from dpdel import data  # noqa: E402

assert os.path.abspath(R5.OUT) == os.path.abspath(OUT)
B5 = os.path.join(ROOT, "results", "campaign_b5")
TARGET, CAP = 35.0, 45.0
FL = dict(s4_seeds=[2, 3, 4], s3_n=[2000, 10000, 50000])
REDUCTIONS, SEC = [], {}
T0 = time.time() - 5.38 * 60  # include attempt 1 (stopped by the naive comparison)


def log(m):
    print(f"[{(time.time() - T0) / 60:6.2f} min] {m}", flush=True)


def fix_kind(rows):
    for r in rows:
        if r.get("kind") == "null":
            r["kind"] = "null_control"
    return rows


def main():
    log(f"block 5b; real MST {R5.b2.ENGINE}-{R5.b2.ITERS}; lambda_K(10) {R5.LAMK:.5f}; outputs -> {OUT}")
    R5.run_tests("start")
    R5.TESTS[-1]["block"] = "5b"
    D = data.load("adult"); D["name"] = "adult"
    # ---------------- determinism test
    # Attempt 1 ran block 5's unchanged stage4 for seed 0, eps 1 (all methods) and compared in-memory floats with block 5's CSV,
    # which pandas stores with ~15 significant digits -> a false mismatch in the 17th digit. Its artifacts were kept
    # (determinism_*_seed0_eps1.csv, cache/s4_e1_s0_*); the corrected test compares them after the same CSV writer and
    # compares the final-release rows' SHA-256 recorded in both caches (bit-for-bit). Set B5B_RERUN_TEST=1 to recompute.
    t = time.time()
    if os.environ.get("B5B_RERUN_TEST") == "1" or not os.path.exists(os.path.join(OUT, "determinism_longhorizon_seed0_eps1.csv")):
        R5.EPS = [1.0]
        R5.FLAGS["s4_seeds"] = [0]
        rows, arows = [], []
        R5.stage4(D, rows, arows)
        os.replace(os.path.join(OUT, "longhorizon_releases.csv"), os.path.join(OUT, "determinism_longhorizon_seed0_eps1.csv"))
        os.replace(os.path.join(OUT, "arem_k_targets.csv"), os.path.join(OUT, "determinism_arem_seed0_eps1.csv"))
    new = pd.read_csv(os.path.join(OUT, "determinism_longhorizon_seed0_eps1.csv"))
    old = pd.read_csv(os.path.join(B5, "longhorizon_releases.csv"))
    old = old[(old.seed == 0) & (old.eps == 1.0)]
    new = new.sort_values(["method", "t"]).reset_index(drop=True)
    old = old.sort_values(["method", "t"]).reset_index(drop=True)
    num = new.select_dtypes("number").columns
    rel_equal = bool(((new[num].values == old[num].values) | (np.isnan(new[num].values) & np.isnan(old[num].values))).all()) and new.shape == old.shape
    opt_new = new[(new.method == "OPT-Sigma") & (new.t == 10)].cum_churn.iloc[0]
    opt_old = old[(old.method == "OPT-Sigma") & (old.t == 10)].cum_churn.iloc[0]
    an = pd.read_csv(os.path.join(OUT, "determinism_arem_seed0_eps1.csv"), keep_default_na=False)
    ao = pd.read_csv(os.path.join(B5, "arem_k_targets.csv"), keep_default_na=False)
    ao = ao[(ao.seed == 0) & (ao.eps == 1.0)]
    key = ["config", "kind", "target", "t"]
    m = an.merge(ao[key + ["pick"]], on=key, suffixes=("_new", "_old"))
    picks_equal = len(m) == len(an) == len(ao) and bool((m.pick_new.values == m.pick_old.values).all())
    opt10 = m[(m.config == "OPT") & (m.t == 10) & (m.kind == "member")]
    import gzip
    import pickle
    sha = {}
    for meth in ("REGEN", "OURS-1", "AR-lamK", "OPT-Sigma"):
        rid = f"s4_e1_s0_{meth}_t10.pkl.gz"
        a_ = pickle.load(gzip.open(os.path.join(B5, "cache", rid)))["rows_sha256"]
        b_ = pickle.load(gzip.open(os.path.join(OUT, "cache", rid)))["rows_sha256"]
        sha[meth] = bool(a_ == b_)
    det = dict(release_rows_identical_all_methods=rel_equal, opt_release10_cum_churn_new=float(opt_new), opt_release10_cum_churn_b5=float(opt_old),
               opt_cum_equal=bool(opt_new == opt_old), arem_rows_compared=int(len(m)), arem_picks_identical_all=picks_equal,
               opt_t10_picks_identical=bool((opt10.pick_new.values == opt10.pick_old.values).all()), opt_t10_targets=int(len(opt10)),
               final_release_rows_sha256_identical=sha, attempt1_minutes=5.38,
               note="attempt 1 compared in-memory floats with block 5's CSV (15-digit storage): 0.45934532797584005 vs 0.45934532797584")
    json.dump(det, open(os.path.join(OUT, "determinism_test.json"), "w"), indent=2)
    log(f"DETERMINISM TEST: {det}")
    SEC["determinism_test"] = time.time() - t + 5.38 * 60
    if not (det["opt_cum_equal"] and det["opt_t10_picks_identical"] and all(sha.values())):
        raise SystemExit("STOP: determinism test failed -- block 5 values not reproduced")
    # ---------------- Stage 4 seeds 2-4
    t = time.time()
    R5.EPS = [1.0, 4.0]
    rows4, arows4 = [], []
    first = None
    done = []
    for seed in list(FL["s4_seeds"]):
        if seed not in FL["s4_seeds"]:
            continue
        ts = time.time()
        R5.FLAGS["s4_seeds"] = [seed]
        r, a = [], []
        R5.stage4(D, r, a)
        rows4 += r; arows4 += fix_kind(a)
        done.append(seed)
        pd.DataFrame(rows4).to_csv(os.path.join(OUT, "longhorizon_releases.csv"), index=False)
        pd.DataFrame(arows4).to_csv(os.path.join(OUT, "arem_k_targets.csv"), index=False)
        if first is None:
            first = time.time() - ts
            s3 = 2 * 8.6 * 60 * (1.0 if 50000 in FL["s3_n"] else 0.6)
            fc = (time.time() - T0 + (len(FL["s4_seeds"]) - 1) * first + s3 + 120) / 60
            log(f"FORECAST (after first Stage-4 seed) total = {fc:.1f} min (target {TARGET}, cap {CAP})")
            if fc > TARGET:
                REDUCTIONS.append("1: drop OURS-0.5 from Stage 3 -- not applicable (block 5's stage3 hard-codes it at n = 10,000; PI decision)")
                log(REDUCTIONS[-1])
                FL["s3_n"] = [2000, 10000]
                REDUCTIONS.append(f"2: Stage 3 without n = 50,000 (forecast {fc:.1f} min)")
                fc = (time.time() - T0 + (len(FL["s4_seeds"]) - 1) * first + s3 * 0.6 + 120) / 60
                log(f"REDUCTION 2 -> forecast {fc:.1f} min")
                if fc > TARGET:
                    FL["s4_seeds"] = [2, 3]
                    REDUCTIONS.append(f"3: Stage 4 seeds 2-3 only (forecast {fc:.1f} min)")
                    fc = (time.time() - T0 + first + s3 * 0.6 + 120) / 60
                    log(f"REDUCTION 3 -> forecast {fc:.1f} min")
    SEC["stage4"] = time.time() - t
    # ---------------- Stage 3 at eps = 4
    t = time.time()
    R5.FLAGS["s3_n"] = FL["s3_n"]
    r3 = []
    R5.stage3(r3, 4.0)
    pd.DataFrame(r3).to_csv(os.path.join(OUT, "persistence_trials_eps4.csv"), index=False)
    if os.path.exists(os.path.join(OUT, "persistence_trials.csv")):
        os.remove(os.path.join(OUT, "persistence_trials.csv"))  # duplicate written by stage3's internal save
    SEC["stage3_eps4"] = time.time() - t
    R5.run_tests("end")
    total = (time.time() - T0) / 60
    meta = dict(command="python experiments/run_campaign_b5b.py", interpreter=sys.executable, total_min=total,
                stage_min={k: v / 60 for k, v in SEC.items()}, reductions=REDUCTIONS, tests=R5.TESTS, s4_seeds_run=done,
                s3_n=FL["s3_n"], determinism=det, exhaustions_total=int(sum(e["exhaustions"] for e in R5.EXH)), couplings=len(R5.EXH),
                max_proposals_per_row=int(max([e["max_proposals_per_row"] for e in R5.EXH] or [0])), lambda_K=R5.LAMK,
                engine=R5.b2.ENGINE, iters=R5.b2.ITERS)
    json.dump(meta, open(os.path.join(OUT, "run_meta.json"), "w"), indent=2, default=str)
    log(f"ALL DONE in {total:.2f} min")


if __name__ == "__main__":
    main()
