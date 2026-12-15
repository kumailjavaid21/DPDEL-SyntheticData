"""zCDP <-> (eps, delta) and the pilot's budget conventions."""
import numpy as np

DELTA = 1e-5
SEL_FRAC = 0.2


def rho_from_eps(eps, delta=DELTA):
    L = np.log(1 / delta)
    return float((np.sqrt(eps + L) - np.sqrt(L)) ** 2)


def eps_from_rho(rho, delta=DELTA):
    if not np.isfinite(rho):
        return np.inf
    return float(rho + 2 * np.sqrt(rho * np.log(1 / delta)))


def sigmas(eps, d):
    """Replace-one: one record changes 2 cells of every table, Delta^2 = 2 * #tables."""
    rho = rho_from_eps(eps)
    P = d * (d - 1) // 2
    rs, rm = SEL_FRAC * rho, (1 - SEL_FRAC) * rho
    return dict(rho=rho, rho_sel=rs, rho_meas=rm, P=P,
                sig_sel=float(np.sqrt(P / rs)), sig_meas=float(np.sqrt((d - 1) / rm)))


def rho_pair(rho_old, method, lam=None):
    if method == "REGEN" or method == "NO-UNLEARN":
        return rho_old
    if lam is None or lam <= 0:
        return np.inf
    return rho_old / (lam * (2 - lam))


def eps_pair(eps, method, lam=None):
    """(replace-one, add/remove) eps of the (old, new) transcript pair."""
    r = rho_from_eps(eps)
    return (eps_from_rho(rho_pair(r, method, lam)),
            eps_from_rho(rho_pair(r / 2, method, lam)))
