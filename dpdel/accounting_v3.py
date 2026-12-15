"""Pilot v3: exact zCDP of ONE individual from table-presence patterns (replace-one convention,
as in v1/v2: rho of a table = Delta^2 / (2 sigma^2) with Delta^2 = 2).

A table measured in consecutive releases with AR(1)-refreshed Gaussian noise (corr phi = 1 - lam)
leaks rho_t * u' Sigma^{-1} u, where u[k] = 1 if the individual is in the data at release k and
Sigma is the unit-variance AR(1) correlation matrix of that chain. Fresh noise (phi = 0) or a table
that is absent from a release breaks the chain. Fresh selection = an independent release."""
import numpy as np

from . import accounting as acc


def quadform_ar1(u, phi):
    """u' Sigma^{-1} u for an AR(1) chain of len(u) releases with correlation phi."""
    u = np.asarray(u, float)
    n = u.size
    if n == 0:
        return 0.0
    if phi >= 1.0 - 1e-15:  # identical noise: differences are exact
        return np.inf if np.any(u != u[0]) else float(u[0] ** 2)
    if n == 1 or phi == 0.0:
        return float(u @ u) if phi == 0.0 else float(u[0] ** 2)
    diag = np.full(n, 1.0 + phi ** 2)
    diag[0] = diag[-1] = 1.0
    q = (diag * u * u).sum() - 2 * phi * (u[:-1] * u[1:]).sum()
    return float(q / (1.0 - phi ** 2))


def table_rho(rho_t, pres, link, u, phi):
    """pres[k]: table measured in release k; link[k] (k >= 1): its noise at k is the AR(1)
    refresh of k-1; u[k]: individual in the data at release k."""
    tot, seg = 0.0, []
    for k in range(len(pres)):
        if not pres[k]:
            if seg:
                tot += quadform_ar1([u[i] for i in seg], phi)
            seg = []
            continue
        if seg and not link[k]:
            tot += quadform_ar1([u[i] for i in seg], phi)
            seg = []
        seg.append(k)
    if seg:
        tot += quadform_ar1([u[i] for i in seg], phi)
    return rho_t * tot


# ------------------------------------------------------------------ real MST, two releases
def mst_parts(rho, d):
    """rho/3 each: d one-way tables, exponential-mechanism selection, d-1 two-way tables."""
    return dict(rho1=rho / 3 / d, rho_sel=rho / 3, rho2=rho / 3 / (d - 1), d=d)


def rho_two(method, lam, s_shared, rho, d):
    """Realised (rho_del, rho_rem) after one deletion (old release + new release).
    method: REGEN | SUBTRACT | OURS ; s_shared = #2-way edges in both releases."""
    p = mst_parts(rho, d)
    if method == "REGEN":
        return rho, 2 * rho
    if method == "SUBTRACT":  # same selection, same noise: rem learns nothing new; del exact
        return np.inf, rho
    phi = 1.0 - lam
    q_del = quadform_ar1([1, 0], phi)
    q_rem = quadform_ar1([1, 1], phi)
    m = d - 1
    r_del = p["rho_sel"] + d * p["rho1"] * q_del + p["rho2"] * (s_shared * q_del + (m - s_shared))
    r_rem = 2 * p["rho_sel"] + d * p["rho1"] * q_rem + p["rho2"] * (s_shared * q_rem + 2 * (m - s_shared))
    return r_del, r_rem


def rho_two_worst(method, lam, rho, d):
    """Guaranteed: deleted person with every edge shared, remaining person with every edge changed."""
    if method in ("REGEN", "SUBTRACT"):
        return rho_two(method, lam, d - 1, rho, d)
    return rho_two(method, lam, d - 1, rho, d)[0], rho_two(method, lam, 0, rho, d)[1]


def closed_form_del(rho, lam):
    return rho / (lam * (2 - lam))


def closed_form_rem(rho, lam, n):
    return rho * ((n - 2) * lam + 2) / (2 - lam)


def lambda_star_persist():
    """Minimax lam for the MST split when tables persist: del (all shared) = rem (all shared)."""
    return 3 - np.sqrt(7)


def lambda_star_guaranteed():
    """Minimax lam of the guaranteed worst cases (del: all shared; rem: all edges changed)."""
    return (4 - np.sqrt(10)) / 3


def numeric_minimax(fdel, frem, lo=1e-4, hi=1.0, n=200001):
    lam = np.linspace(lo, hi, n)
    v = np.maximum([fdel(l) for l in lam], [frem(l) for l in lam])
    i = int(np.argmin(v))
    return float(lam[i]), float(v[i])


# ------------------------------------------------------------------ MST-Gauss streams (v2 synth)
def stream_rho(method, lam, edge_hist, rho_sel, rho_meas, d, P, j_del=None):
    """edge_hist: list of edge sets, one per release (release 0 = original).
    method REGEN (all fresh) or C (selection tables refreshed with lam every update; measured edges
    refreshed while consecutive). j_del: number of releases the person is in (None = remaining)."""
    n = len(edge_hist)
    u = [1] * n if j_del is None else [1 if k < j_del else 0 for k in range(n)]
    fresh = method == "REGEN"
    phi = 0.0 if fresh else 1.0 - lam
    pres = [True] * n
    link = [not fresh] * n
    r = P * table_rho(rho_sel / P, pres, link, u, phi)
    alle = set().union(*edge_hist)
    for e in alle:
        pres_e = [e in E for E in edge_hist]
        link_e = [k > 0 and pres_e[k] and pres_e[k - 1] and not fresh for k in range(n)]
        r += table_rho(rho_meas / (d - 1), pres_e, link_e, u, phi)
    return r


def stream_worst(method, lam, n, rho_sel, rho_meas, d, P, j_del=None):
    """Guaranteed over adaptive edge patterns. Remaining: every measured edge fresh each release.
    Deleted (in releases 0..j-1): edges fresh before release j-1, linked across the deletion,
    giving (j-1) + 1/(lam(2-lam)) per edge slot (the maximum over presence patterns)."""
    fresh = method == "REGEN"
    phi = 0.0 if fresh else 1.0 - lam
    u = [1] * n if j_del is None else [1 if k < j_del else 0 for k in range(n)]
    r = P * table_rho(rho_sel / P, [True] * n, [not fresh] * n, u, phi)
    if j_del is None or fresh:
        r += rho_meas * sum(u)
    else:
        j = j_del
        r += rho_meas * ((j - 1) + (quadform_ar1([1, 0], phi) if j < n else 1.0))
    return r


def eps(rho):
    return acc.eps_from_rho(rho)
