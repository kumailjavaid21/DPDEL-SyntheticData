"""Pilot v3, Stage 4: one OpenML download (KDD Census-Income by name; fallback covertype).
Writes data/raw/<key>.csv and data/raw/datasets_v3.json (datasets.json is left untouched)."""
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

RAW = os.path.join(ROOT, "data", "raw")
CACHE = os.path.join(ROOT, "data", "openml_cache")
tried = []
for nm in ["census-income", "Census-Income-KDD", "Census-Income", "covertype"]:
    try:
        b = fetch_openml(name=nm, as_frame=True, data_home=CACHE, parser="auto")
    except Exception as e:  # noqa: BLE001
        tried.append(dict(name=nm, error=f"{type(e).__name__}: {e}"[:300]))
        print("not found:", nm, tried[-1]["error"])
        continue
    tried.append(dict(name=nm, ok=True))
    break
else:
    raise SystemExit("STOP: no candidate dataset found")
det = b.details
df = b.frame
key = "census-income" if nm != "covertype" else "covertype"
p = os.path.join(RAW, f"{key}.csv")
df.to_csv(p, index=False)
h = hashlib.sha256(open(p, "rb").read()).hexdigest()
meta = {key: dict(data_id=int(det["id"]), openml_name=det.get("name"), version=det.get("version"),
                  query_name=nm, default_target=det.get("default_target_attribute"),
                  url=det.get("url"), file_id=det.get("file_id"), md5_checksum=det.get("md5_checksum"),
                  shape=list(df.shape), columns=list(df.columns), sha256=h, file=f"data/raw/{key}.csv",
                  tried=tried)}
json.dump(meta, open(os.path.join(RAW, "datasets_v3.json"), "w"), indent=2)
print(json.dumps({k: v for k, v in meta[key].items() if k != "columns"}, indent=1))
print(df.dtypes.value_counts().to_dict())
print({c: int(df[c].nunique()) for c in df.columns})
