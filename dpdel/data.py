"""Loaders + public-metadata preprocessing (bins, category lists, merge rule are PUBLIC).

Missing -> own category "NA"; numeric -> 8 equal-width bins over [min, max] (+ "NA" if any
missing); categorical with > 16 levels -> 15 most frequent + "OTHER". Target kept as an
ordinary (categorical) attribute. 20% stratified held-out test (seed 0) for utility only.
"""
import hashlib
import json
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
DATASETS = ["adult", "bank-marketing", "mushroom"]
TARGET = {"adult": "class", "bank-marketing": "Class", "mushroom": "class"}
N_BINS = 8
MAX_CATS = 16


def sha256_of(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def registry():
    return json.load(open(os.path.join(RAW, "datasets.json")))


def load_frame(name):
    meta = registry()[name]
    p = os.path.join(ROOT, meta["file"])
    h = sha256_of(p)
    if h != meta["sha256"]:
        raise ValueError(f"{name}: sha256 {h} != recorded {meta['sha256']}")
    df = pd.read_csv(p, low_memory=False)
    assert list(df.shape) == meta["shape"], (df.shape, meta["shape"])
    return df


def encode(df, target):
    cols, codes, levels = [], [], []
    for c in df.columns:
        s = df[c]
        if c != target and pd.api.types.is_numeric_dtype(s):
            v = s.to_numpy(dtype=float)
            ok = ~np.isnan(v)
            lo, hi = np.nanmin(v), np.nanmax(v)
            edges = np.linspace(lo, hi, N_BINS + 1)
            b = np.clip(np.searchsorted(edges[1:-1], v, side="right"), 0, N_BINS - 1)
            lev = [f"[{edges[i]:.4g},{edges[i + 1]:.4g}]" for i in range(N_BINS)]
            if (~ok).any():
                b = np.where(ok, b, N_BINS)
                lev.append("NA")
            code = b.astype(np.int64)
        else:
            st = s.astype(object).where(s.notna(), "NA").astype(str)
            vc = st.value_counts()
            vc = vc.sort_index(kind="stable").sort_values(ascending=False, kind="stable")
            if len(vc) > MAX_CATS:
                keep = set(vc.index[:MAX_CATS - 1])
                st = st.where(st.isin(keep), "OTHER")
            lev = sorted(st.unique())
            code = pd.Categorical(st, categories=lev).codes.astype(np.int64)
        cols.append(c)
        codes.append(code)
        levels.append(lev)
    return np.stack(codes, axis=1), cols, levels


def load(name):
    df = load_frame(name)
    target = TARGET[name]
    X, cols, levels = encode(df, target)
    t = cols.index(target)
    idx = np.arange(X.shape[0])
    tr, te = train_test_split(idx, test_size=0.2, stratify=X[:, t], random_state=0)
    sizes = np.array([len(l) for l in levels])
    return dict(name=name, X=X[np.sort(tr)], Xtest=X[np.sort(te)], cols=cols, levels=levels,
                sizes=sizes, target=t, n=len(tr), d=X.shape[1], shape_raw=list(df.shape))
