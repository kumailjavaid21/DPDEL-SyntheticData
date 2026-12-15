"""Campaign block 6, Stage E: ACS PUMS 2024 (1-year, US person records) for the scalability study.

Public domain: built from PUMS_Data_Dictionary_2024.csv and the fixed cut points below ONLY (build_domain never
receives data). Categorical: one level per non-blank code listed in the dictionary (codes de-duplicated; REGION and
DIVISION are listed in both the housing and person sections) plus one N/A level for blanks. Numeric (#): fixed lower
bin edges (last bin open) plus N/A. Raw PUMS values, no ADJINC adjustment. Rows with AGEP >= 18 only; shuffled once
with rng 20261209; the first 100,000 rows are the public holdout H_acs, the rest the private pool (nested samples are
prefixes of the pool)."""
import csv
import gzip
import hashlib
import io
import json
import os
import zipfile

import numpy as np

ACS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "acs_pums_2024")
ZIP = os.path.join(ACS_DIR, "csv_pus.zip")
DICT = os.path.join(ACS_DIR, "PUMS_Data_Dictionary_2024.csv")
SEED = 20261209
H_ROWS = 100_000
NEG_INF = -np.inf

ATTRS = ["AGEP", "SEX", "SCHL", "MAR", "RAC1P", "COW", "WKHP", "ESR", "CIT", "PINCP",
         "HISP", "NATIVITY", "MIL", "DIS", "HICOV", "DEAR", "DEYE", "DREM", "MIG", "JWTRNS",
         "DPHY", "DOUT", "DDRS", "FER", "GCL", "ENG", "LANX", "SCH", "WKL", "MSP",
         "REGION", "WAGP", "POVPIP", "SCHG", "RELSHIPP", "PRIVCOV", "PUBCOV", "SEMP", "INTP", "JWMNP"]
SPARES = ["DIVISION", "RETP", "SSP", "PAP", "OIP", "WKWN"]
CUTS = {"AGEP": [18, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80],
        "WKHP": [1, 10, 20, 30, 35, 40, 41, 45, 50, 60],
        "PINCP": [NEG_INF, 1, 5000, 10000, 20000, 30000, 40000, 50000, 75000, 100000, 150000, 250000],
        "WAGP": [0, 1, 10000, 25000, 50000, 75000, 100000, 150000],
        "POVPIP": [0, 50, 100, 150, 200, 300, 400, 501],
        "SEMP": [NEG_INF, 0, 1, 10000], "INTP": [NEG_INF, 0, 1, 10000],
        "JWMNP": [1, 10, 20, 30, 45, 60, 90],
        "RETP": [0, 1], "SSP": [0, 1], "PAP": [0, 1], "OIP": [0, 1],
        "WKWN": [1, 27, 50]}
TARGET_ATTR, TARGET_CUT = "PINCP", 50000


def read_dictionary(path=DICT):
    """{name: {'type': 'C'|'N', 'codes': [int codes, de-duplicated, in dictionary order]}} for every variable."""
    out = {}
    with open(path, encoding="latin-1", newline="") as f:
        for r in csv.reader(f):
            if not r:
                continue
            if r[0] == "NAME":
                out.setdefault(r[1], {"type": r[2], "codes": []})
            elif r[0] == "VAL" and r[1] in out:
                lo, hi = r[4].strip(), r[5].strip()
                if set(lo) <= {"b"}:      # blank code -> the N/A level
                    continue
                if lo != hi:              # a range (only on numeric variables)
                    continue
                try:
                    c = int(lo)
                except ValueError:
                    continue
                if c not in out[r[1]]["codes"]:
                    out[r[1]]["codes"].append(c)
    return out


def select_attributes(dictionary):
    """The 40 attributes in nesting order; an attribute absent from the 2024 dictionary is replaced by the next spare."""
    spares, chosen, swaps = list(SPARES), [], []
    for a in ATTRS:
        if a in dictionary:
            chosen.append(a)
        else:
            s = spares.pop(0)
            chosen.append(s)
            swaps.append((a, s))
    return chosen, swaps


def build_domain(dictionary, attrs):
    """Public domain from the dictionary + fixed rules. Takes NO data. Returns list of dicts per attribute."""
    dom = []
    for a in attrs:
        if a in CUTS:
            e = CUTS[a]
            labels = [f"[{e[i]},{e[i + 1]})" for i in range(len(e) - 1)] + [f"[{e[-1]},inf)"] + ["N/A"]
            dom.append(dict(attr=a, kind="numeric", edges=list(e), levels=labels, size=len(labels)))
        else:
            codes = sorted(dictionary[a]["codes"])
            dom.append(dict(attr=a, kind="categorical", codes=codes, levels=[str(c) for c in codes] + ["N/A"],
                            size=len(codes) + 1))
    return dom


def encode_column(values, spec):
    """values: float array (NaN = blank). Returns int16 codes and the number of values not covered by the domain
    (mapped to N/A and counted; expected 0)."""
    na = spec["size"] - 1
    out = np.full(values.shape[0], na, np.int16)
    ok = ~np.isnan(values)
    v = values[ok]
    if spec["kind"] == "numeric":
        e = np.array(spec["edges"], float)
        b = np.searchsorted(e, v, side="right") - 1          # lower edges, last bin open
        bad = b < 0
        b = np.where(bad, na, b)
    else:
        codes = np.array(spec["codes"])
        pos = np.searchsorted(codes, v)
        pos_c = np.minimum(pos, len(codes) - 1)
        hit = codes[pos_c] == v
        b = np.where(hit, pos_c, na)
        bad = ~hit
    out[ok] = b.astype(np.int16)
    return out, int(bad.sum())


def sha256_file(p, chunk=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def load(cache_dir, log=print):
    """Encoded matrix of all 46 candidate attributes (40 + spares) for adults, shuffled; cached as int16 .npy."""
    import pandas as pd
    dct = read_dictionary()
    attrs, swaps = select_attributes(dct)
    allattrs = attrs + [s for s in SPARES if s not in attrs]
    dom = build_domain(dct, allattrs)
    npy, meta_p = os.path.join(cache_dir, "acs_encoded.npy"), os.path.join(cache_dir, "acs_encoded_meta.json")
    if os.path.exists(npy) and os.path.exists(meta_p):
        meta = json.load(open(meta_p))
        if meta.get("attrs") == allattrs:
            return np.load(npy), dom, attrs, swaps, meta
    files, parts, rows_raw = [], [], 0
    with zipfile.ZipFile(ZIP) as z:
        names = sorted(n for n in z.namelist() if n.lower().startswith("psam_pus") and n.lower().endswith(".csv"))
        for nm in names:
            with z.open(nm) as fh:
                df = pd.read_csv(fh, usecols=allattrs, dtype=float)
            rows_raw += len(df)
            df = df[df["AGEP"] >= 18]
            files.append(dict(member=nm, rows=int(rows_raw), adult_rows=int(len(df))))
            parts.append(df[allattrs].to_numpy())
            log(f"  ACS read {nm}: {len(df)} adult rows")
    V = np.vstack(parts)
    del parts
    X = np.empty((V.shape[0], len(allattrs)), np.int16)
    uncovered = {}
    for j, sp in enumerate(dom):
        X[:, j], uncovered[sp["attr"]] = encode_column(V[:, j], sp)
    na_share = {sp["attr"]: float(np.mean(X[:, j] == sp["size"] - 1)) for j, sp in enumerate(dom)}
    del V
    X = X[np.random.default_rng(SEED).permutation(X.shape[0])]
    np.save(npy, X)
    meta = dict(attrs=allattrs, zip=ZIP, zip_sha256=sha256_file(ZIP), dictionary=DICT, dictionary_sha256=sha256_file(DICT),
                members=files, rows_raw=int(rows_raw), rows_adult=int(X.shape[0]), uncovered=uncovered, na_share=na_share,
                swaps=swaps, holdout_rows=H_ROWS, pool_rows=int(X.shape[0] - H_ROWS), shuffle_seed=SEED)
    json.dump(meta, open(meta_p, "w"), indent=1)
    return X, dom, attrs, swaps, meta


# ------------------------------------------------------------------ workload counts (1-way + tree edges only)
def workload_counts(X, sizes, edges):
    c1 = [np.bincount(X[:, j], minlength=int(sizes[j])).astype(float) for j in range(len(sizes))]
    c2 = {e: np.bincount(X[:, e[0]].astype(np.int64) * int(sizes[e[1]]) + X[:, e[1]],
                         minlength=int(sizes[e[0]] * sizes[e[1]])).astype(float) for e in edges}
    return c1, c2


def workload_sub(cnt, XB, sizes, edges):
    """Incremental update: counts minus the deleted batch XB (same float arithmetic as mst_real.Spec.sub)."""
    XB = np.atleast_2d(XB)
    c1 = [c.copy() for c in cnt[0]]
    c2 = {e: c.copy() for e, c in cnt[1].items()}
    for j in range(len(sizes)):
        np.subtract.at(c1[j], XB[:, j].astype(np.int64), 1.0)
    for e in edges:
        np.subtract.at(c2[e], XB[:, e[0]].astype(np.int64) * int(sizes[e[1]]) + XB[:, e[1]], 1.0)
    return c1, c2


# ------------------------------------------------------------------ delta publication
def csv_bytes(S):
    """Exactly the bytes np.savetxt(S, fmt='%d', delimiter=',') writes, vectorised (values 0..99)."""
    S = np.asarray(S, np.int64)
    assert S.min() >= 0 and S.max() < 100
    N, d = S.shape
    tens, ones, two = S // 10, S % 10, S >= 10
    buf = np.empty((N, d, 3), np.uint8)
    keep = np.ones((N, d, 3), bool)
    buf[:, :, 0] = np.where(two, 48 + tens, 48 + ones)
    buf[:, :, 1] = 48 + ones
    keep[:, :, 1] = two
    buf[:, :, 2] = ord(",")
    buf[:, -1, 2] = ord("\n")
    return buf[keep].tobytes()


def gzip_csv_bytes(S):
    return gzip.compress(csv_bytes(S), mtime=0)


def savetxt_bytes(S):
    s = io.StringIO()
    np.savetxt(s, S, fmt="%d", delimiter=",")
    return s.getvalue().encode("ascii")


def delta_encode(prev, new):
    """gzip of (int32 positions of changed rows, their new values)."""
    pos = np.flatnonzero(np.any(prev != new, axis=1)).astype(np.int32)
    payload = np.int64(pos.size).tobytes() + pos.tobytes() + new[pos].astype(np.int16).tobytes()
    return gzip.compress(payload, mtime=0), pos.size


def delta_decode(prev, blob):
    raw = gzip.decompress(blob)
    k = int(np.frombuffer(raw[:8], np.int64)[0])
    pos = np.frombuffer(raw[8:8 + 4 * k], np.int32)
    vals = np.frombuffer(raw[8 + 4 * k:], np.int16).reshape(k, prev.shape[1])
    out = prev.copy()
    out[pos] = vals.astype(prev.dtype)
    return out
