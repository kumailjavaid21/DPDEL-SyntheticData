"""SHA-256 of results/pilot_v1..v3 + campaign_b1..b5 (caches included), v1-v3 code, data and vendored Private-PGM. Usage: v3_hashes.py OUT.json"""
import hashlib, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE = ["dpdel/__init__.py", "dpdel/env.py", "dpdel/data.py", "dpdel/accounting.py", "dpdel/synth.py",
        "dpdel/deletion.py", "dpdel/attacks.py", "dpdel/metrics.py", "dpdel/toy.py", "dpdel/v2.py",
        "dpdel/toy_v2.py", "experiments/download_data.py", "experiments/run_pilot_v1.py",
        "experiments/report.py", "experiments/run_pilot_v2.py", "experiments/report_v2.py",
        "tests/conftest.py", "tests/test_data.py", "tests/test_synth.py", "tests/test_deletion.py",
        "tests/test_toy.py", "tests/test_v2.py", "pytest.ini", "dpdel/accounting_v3.py", "dpdel/mst_real.py", "dpdel/aim_real.py", "experiments/v3_hashes.py", "experiments/download_v3.py", "experiments/run_pilot_v3.py", "experiments/report_v3.py", "tests/test_v3.py", "dpdel/b1.py", "experiments/b1_hashes.py", "experiments/run_campaign_b1.py", "experiments/report_b1.py", "tests/test_b1.py", "dpdel/b2.py", "experiments/b2_hashes.py", "experiments/b2_engine.py", "experiments/download_b2.py", "experiments/run_campaign_b2.py", "experiments/report_b2.py", "tests/test_b2.py", "dpdel/b3.py", "dpdel/privbayes.py", "experiments/b3_hashes.py", "experiments/run_campaign_b3.py", "experiments/report_b3.py", "tests/test_b3.py", "dpdel/b4.py", "experiments/b4_hashes.py", "experiments/run_campaign_b4.py", "experiments/report_b4.py", "tests/test_b4.py", "scripts/opt_sigma_ref.py", "dpdel/opt_sigma.py", "dpdel/couple_v2.py", "dpdel/b5.py", "dpdel/mst_pub.py", "dpdel/synth_bn.py", "dpdel/attacks_k.py", "dpdel/downstream.py", "dpdel/data_b5.py", "experiments/b5_hashes.py", "experiments/b5_audit.py", "experiments/run_campaign_b5.py", "experiments/report_b5.py", "tests/test_b5.py"]
def h(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
def tree(d):
    out = {}
    for r, _, fs in os.walk(os.path.join(ROOT, d)):
        for f in sorted(fs):
            p = os.path.join(r, f); out[os.path.relpath(p, ROOT).replace(os.sep, "/")] = h(p)
    return dict(sorted(out.items()))
res = dict(pilot_v1=tree("results/pilot_v1"), pilot_v2=tree("results/pilot_v2"), pilot_v3=tree("results/pilot_v3"), campaign_b1=tree("results/campaign_b1"), campaign_b2=tree("results/campaign_b2"), campaign_b3=tree("results/campaign_b3"), campaign_b4=tree("results/campaign_b4"), campaign_b5=tree("results/campaign_b5"),
           code={c: h(os.path.join(ROOT, c)) for c in CODE}, data=tree("data/raw"),
           third_party={k: v for k, v in tree("third_party/private-pgm").items() if "/.git/" not in k and "__pycache__" not in k})
json.dump(res, open(sys.argv[1], "w"), indent=1)
print({k: len(v) for k, v in res.items()})
