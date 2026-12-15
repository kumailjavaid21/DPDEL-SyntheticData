"""Campaign block 5: downstream models trained on a release and evaluated on the real holdout H.
Logistic regression: one-hot features standardised with H's per-column standard deviation (with_mean=False, so the
sparse design is kept and coefficients are comparable across releases), lbfgs, C = 1.0, max_iter = 2000.
GBM: xgboost.XGBClassifier with default parameters, random_state = seed, n_jobs = 1 (xgboost imports here)."""
import numpy as np
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score

from . import metrics

GBM_NAME = "xgboost.XGBClassifier"


def h_scale(H, sizes, t):
    Z = metrics.onehot(H, sizes, t)
    m = np.asarray(Z.mean(axis=0)).ravel()
    sd = np.sqrt(np.maximum(m - m ** 2, 0))
    return np.where(sd > 0, 1.0 / np.where(sd > 0, sd, 1.0), 1.0)


def design(X, sizes, t, scale=None):
    Z = metrics.onehot(X, sizes, t)
    return Z @ sparse.diags(scale) if scale is not None else Z


class Const:
    def __init__(self, cls, p1):
        self.cls, self.p1 = cls, p1
        self.coef_ = None

    def predict(self, Z):
        return np.full(Z.shape[0], self.cls)

    def predict_proba(self, Z):
        return np.column_stack([np.full(Z.shape[0], 1 - self.p1), np.full(Z.shape[0], self.p1)])


def fit_lr(X, sizes, t, scale):
    y = X[:, t]
    if np.unique(y).size < 2:
        return Const(int(y[0]), float(y[0] == 1))
    return LogisticRegression(C=1.0, solver="lbfgs", max_iter=2000).fit(design(X, sizes, t, scale), y)


def fit_gbm(X, sizes, t, seed):
    from xgboost import XGBClassifier
    y = X[:, t]
    if np.unique(y).size < 2:
        return Const(int(y[0]), float(y[0] == 1))
    return XGBClassifier(random_state=seed, n_jobs=1).fit(design(X, sizes, t).tocsr(), y)


def predict(model, H, sizes, t, scale=None):
    Z = design(H, sizes, t, scale).tocsr()
    p = model.predict_proba(Z)[:, 1]
    return (p >= 0.5).astype(int), p


def utility(yhat, p, y):
    return dict(accuracy=accuracy_score(y, yhat), balanced_accuracy=balanced_accuracy_score(y, yhat),
                auroc=roc_auc_score(y, p) if np.unique(y).size > 1 else np.nan, macro_f1=f1_score(y, yhat, average="macro"))


def coef(model):
    c = getattr(model, "coef_", None)
    return None if c is None else np.asarray(c).ravel()
