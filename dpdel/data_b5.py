"""Campaign block 5: domain_source='holdout' (a new module, so dpdel/data.py stays byte-identical).
The split is exactly data.load's (80/20, stratified on the target, random_state 0). The domain is built from the
holdout H only: numeric columns -> 8 equal-width bins over H's [min, max], training values clipped to the edge bins
(an 'NA' level only if H has missing values; a training NaN without an H 'NA' level goes to bin 0 and is counted);
categorical columns -> the 15 most frequent values in H (data.encode's tie rule) and an always-present 'OTHER' for
everything else, including values unseen in H. The target keeps H's classes."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from . import data


def load(name, domain_source="holdout"):
    assert domain_source == "holdout"
    df = data.load_frame(name)
    target = data.TARGET[name]
    X0, cols, _ = data.encode(df, target)
    t = cols.index(target)
    idx = np.arange(X0.shape[0])
    tr, te = train_test_split(idx, test_size=0.2, stratify=X0[:, t], random_state=0)
    tr, te = np.sort(tr), np.sort(te)
    codes, levels, rep = [], [], {}
    for c in df.columns:
        s = df[c]
        if c != target and pd.api.types.is_numeric_dtype(s):
            v = s.to_numpy(dtype=float)
            h = v[te]
            lo, hi = np.nanmin(h), np.nanmax(h)
            edges = np.linspace(lo, hi, data.N_BINS + 1)
            b = np.clip(np.searchsorted(edges[1:-1], v, side="right"), 0, data.N_BINS - 1)
            lev = [f"[{edges[i]:.4g},{edges[i + 1]:.4g}]" for i in range(data.N_BINS)]
            na = np.isnan(v)
            has_na_h = bool(np.isnan(h).any())
            if has_na_h:
                b = np.where(na, data.N_BINS, b)
                lev.append("NA")
            else:
                b = np.where(na, 0, b)
            vt = v[tr]
            rep[c] = dict(kind="num", clipped=int(((vt < lo) | (vt > hi)).sum()), nan_without_level=int((np.isnan(vt).sum()) if not has_na_h else 0))
            codes.append(b.astype(np.int64))
        else:
            st = s.astype(object).where(s.notna(), "NA").astype(str)
            vc = st.iloc[te].value_counts()
            vc = vc.sort_index(kind="stable").sort_values(ascending=False, kind="stable")
            if c == target:
                keep = sorted(vc.index)
                lev = keep
                mapped = st
            else:
                keep = list(vc.index[:data.MAX_CATS - 1])
                lev = sorted(set(keep) | {"OTHER"})
                mapped = st.where(st.isin(keep), "OTHER")
            rep[c] = dict(kind="cat", to_other=int((~st.iloc[tr].isin(keep)).sum()) if c != target else 0,
                          unseen_in_H=int((~st.iloc[tr].isin(set(vc.index))).sum()))
            codes.append(pd.Categorical(mapped, categories=lev).codes.astype(np.int64))
        levels.append(lev)
    X = np.stack(codes, axis=1)
    assert (X >= 0).all()
    sizes = np.array([len(l) for l in levels])
    return dict(name=name, X=X[tr], Xtest=X[te], cols=list(df.columns), levels=levels, sizes=sizes, target=t, n=len(tr),
                d=X.shape[1], domain_report=rep, domain_source="holdout")
