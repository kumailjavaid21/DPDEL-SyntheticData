"""Utility of a released synthetic table."""
import numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression

from . import synth


def pairwise_tv(S, counts_real, dom):
    cs = synth.pair_counts(S, dom)
    ps = cs / cs.sum(axis=(1, 2), keepdims=True)
    pr = counts_real / counts_real.sum(axis=(1, 2), keepdims=True)
    return float(np.mean(0.5 * np.abs(ps - pr).sum(axis=(1, 2))))


def onehot(X, sizes, drop):
    cols = [j for j in range(X.shape[1]) if j != drop]
    off = np.concatenate([[0], np.cumsum([sizes[j] for j in cols])])
    rows = np.repeat(np.arange(X.shape[0]), len(cols))
    idx = (X[:, cols] + off[:-1][None, :]).ravel()
    return sparse.csr_matrix((np.ones(idx.size), (rows, idx)), shape=(X.shape[0], off[-1]))


def tstr(S, Xtest, sizes, t):
    y = S[:, t]
    if np.unique(y).size < 2:
        return float(np.mean(Xtest[:, t] == y[0]))
    clf = LogisticRegression(max_iter=1000)
    clf.fit(onehot(S, sizes, t), y)
    return float(np.mean(clf.predict(onehot(Xtest, sizes, t)) == Xtest[:, t]))
