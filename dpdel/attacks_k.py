"""Campaign block 5: A-REM over releases 0..t of MST-PUB tables with noise correlation S across releases.
score(c) = sum_tables sum_{s,s'<=t} (S_t^{-1})_{s s'} (Y_{s'}[cell_c] - q_{s'}(rest)[cell_c]) / sigma_table^2."""
import numpy as np
from scipy.stats import norm

from . import b1


def tables(spec, meas):
    out = [(("1", j), meas["y1"][j]) for j in range(spec.d)]
    out += [(("2", e), meas["y2"][e]) for e in meas["edges"]]
    return out


def cells(spec, key, C):
    return C[:, key[1]] if key[0] == "1" else spec.cell2(C, key[1])


def counts(cnt, key):
    return cnt[0][key[1]] if key[0] == "1" else cnt[1][key[1]]


def scores(spec, Ys, rests, C, sg, S, t):
    """Ys[s]: measurement dict of release s; rests[s]: counts of D_s without the unknown record."""
    w = np.linalg.inv(np.asarray(S)[:t + 1, :t + 1]).sum(axis=0)
    sc = np.zeros(C.shape[0])
    for s in range(t + 1):
        for key, y in tables(spec, Ys[s]):
            sig2 = sg["sig1"] ** 2 if key[0] == "1" else sg["sig2"] ** 2
            sc += w[s] * (y - counts(rests[s], key))[cells(spec, key, C)] / sig2
    return sc


def pick(sc):
    return b1.pick_rates(sc, 1)[0]


def rho_t(rho, S, t):
    return float(rho * np.linalg.inv(np.asarray(S)[:t + 1, :t + 1]).sum())


def ceilings(rho_t_):
    return float(norm.cdf(np.sqrt(rho_t_ / 2))), float(min(1.0, 0.5 + np.sqrt(rho_t_ / 8)))
