"""One-time download of the three OpenML datasets (the only network use)."""
import os
import sys

for _v in ["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"]:
    os.environ[_v] = "1"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dpdel import env  # noqa: E402

env.lower_priority()
import hashlib  # noqa: E402
import json  # noqa: E402

from sklearn.datasets import fetch_openml  # noqa: E402

WANT = {"adult": (1590, "adult", "class"),
        "bank-marketing": (1461, "bank-marketing", "Class"),
        "mushroom": (24, "mushroom", "class")}
RAW = os.path.join(ROOT, "data", "raw")
CACHE = os.path.join(ROOT, "data", "openml_cache")
meta = {}
for key, (did, name, target) in WANT.items():
    b = fetch_openml(data_id=did, as_frame=True, data_home=CACHE, parser="auto")
    got = b.details.get("name")
    if got != name:
        raise SystemExit(f"STOP: data_id {did} has name {got!r}, expected {name!r}")
    df = b.frame
    if target not in df.columns:
        raise SystemExit(f"STOP: target {target!r} not in {key} columns {list(df.columns)}")
    p = os.path.join(RAW, f"{key}.csv")
    df.to_csv(p, index=False)
    h = hashlib.sha256(open(p, "rb").read()).hexdigest()
    meta[key] = dict(data_id=did, openml_name=got, version=b.details.get("version"),
                     target=target, shape=list(df.shape), sha256=h, file=f"data/raw/{key}.csv")
    print(key, meta[key])
json.dump(meta, open(os.path.join(RAW, "datasets.json"), "w"), indent=2)
