"""Reference implementation: exact noise designs for dpdel (campaign B6).

Setting (as in opt_sigma_ref.py): K+1 releases t = 0..K of the same fixed-workload count
tables. Release t publishes q(D_t) + N_t, N_t ~ N(0, sigma^2 I) marginally (exactness: unit
diagonal). Across releases the noise has correlation S. A person with presence pattern u pays
u^T S^{-1} u units of one release's rho. Patterns = prefixes (deleted before release j) and the
all-ones remaining person, i.e. the columns of M^T, M = lower-triangular all-ones (counting) matrix.

Fact used here: min over unit-diagonal S of max_j u_j^T S^{-1} u_j = gamma_2(M_{K+1})^2,
the squared factorisation norm of the counting matrix (continual counting; Mathias 1993,
Henzinger-Upadhyay, Henzinger-Kalinin-Upadhyay FORC 2026). OPT-Sigma computes it exactly
(certified by opt_sigma.dual_lower_bound, gap <= 0.001 for K <= 60).

Designs (worst-person loss c, in units of one release's rho; K = 10):
  'I'     regeneration / OURS-1 (independent noise)          c = K+1 = 11
  'tree'  binary-tree continual counting, made exact         c = 5.326
  'nsr'   normalised square root = sqrt factorisation made exact (FORC 2026)   c = 2.785
  'ar'    AR(1) refresh at lambda_K                           c = 3.541
  'opt'   OPT-Sigma (gamma_2-optimal)                         c = 2.556
  'stabK' STAB-Sigma(kappa): maximise the mean lag-1 correlation subject to
          c <= (1 + kappa) * c_opt, unit diagonal. kappa = 0.2: c = 3.067, mean lag-1 0.780
          (AR(1): 0.718 at c = 3.541, so STAB(0.2) is better on both).
STAB-Sigma is a convex SDP (linear objective, LMI constraints S - u u^T / cap >= 0, diag S = 1);
solved here by SLSQP on a normalised Cholesky factor, started from OPT-Sigma.
Standard library + numpy + scipy only.
"""
import numpy as np
from math import comb
from scipy.optimize import minimize

try:
    from .opt_sigma import (patterns, losses, ar1, lam_K, opt_sigma, tree_sigma, best_tree,
                            dual_lower_bound, sample_noise_path)
except ImportError:  # run as a script next to opt_sigma_ref.py
    from opt_sigma_ref import (patterns, losses, ar1, lam_K, opt_sigma, tree_sigma, best_tree,
                               dual_lower_bound, sample_noise_path)


# ---------- normalised square root ----------
def sqrt_counting(n):
    """Lower-triangular Toeplitz C with C @ C = M_count; entries r_k = binom(2k, k) / 4^k."""
    r = np.array([comb(2 * k, k) / 4 ** k for k in range(n)])
    C = np.zeros((n, n))
    for i in range(n):
        C[i, :i + 1] = r[:i + 1][::-1]
    return C


def nsr_sigma(K):
    """Exact (unit-diagonal) noise correlation of the normalised square-root factorisation."""
    C = sqrt_counting(K + 1)
    Ct = C / np.linalg.norm(C, axis=0)
    return Ct.T @ Ct


# ---------- STAB-Sigma ----------
def _build(x, R):
    L = np.zeros((R, R)); L[np.tril_indices(R)] = x
    St = L @ L.T + 1e-12 * np.eye(R)
    d = np.sqrt(np.diag(St))
    return L, St, d, St / np.outer(d, d)


def _chain(G, L, S, St, d, R):
    G = (G + G.T) / 2
    dSt = G / np.outer(d, d) - np.diag((G * S).sum(1) / np.diag(St))
    return ((dSt + dSt.T) @ L)[np.tril_indices(R)]


def stab_sigma(K, kappa, x0=None):
    """Return (worst loss, S): max mean lag-1 correlation s.t. worst loss <= (1+kappa) c_opt."""
    R = K + 1
    P = patterns(R)
    c_opt, S_opt = opt_sigma(K)
    if kappa <= 0:
        return c_opt, S_opt
    cap = (1 + kappa) * c_opt
    E = np.zeros((R, R)); E[np.arange(R - 1), np.arange(1, R)] = 1.0 / (R - 1)
    if x0 is None:
        x0 = np.linalg.cholesky(S_opt + 1e-12 * np.eye(R))[np.tril_indices(R)]

    def obj(x):
        L, St, d, S = _build(x, R)
        return -np.diag(S, 1).mean(), _chain(-E, L, S, St, d, R)

    def con(x):
        L, St, d, S = _build(x, R)
        V = P @ np.linalg.inv(S)
        return cap - np.einsum('ij,ij->i', V, P)

    def con_jac(x):
        L, St, d, S = _build(x, R)
        V = P @ np.linalg.inv(S)
        return np.array([_chain(np.outer(v, v), L, S, St, d, R) for v in V])

    res = minimize(obj, x0, jac=True, method='SLSQP',
                   constraints=[{'type': 'ineq', 'fun': con, 'jac': con_jac}],
                   options={'maxiter': 3000, 'ftol': 1e-12})
    S = _build(res.x, R)[3]
    return losses(S, P).max(), S


# ---------- one entry point ----------
def design(name, K):
    """name in {'I','tree','nsr','ar','opt'} or 'stab<kappa>' (e.g. 'stab0.2'). Returns (S, c)."""
    R = K + 1
    P = patterns(R)
    if name == 'I':
        S = np.eye(R)
    elif name == 'tree':
        S = tree_sigma(K, best_tree(K)[0])
    elif name == 'nsr':
        S = nsr_sigma(K)
    elif name == 'ar':
        S = ar1(R, lam_K(K))
    elif name == 'opt':
        S = opt_sigma(K)[1]
    elif name.startswith('stab'):
        S = stab_sigma(K, float(name[4:]))[1]
    else:
        raise ValueError(name)
    return S, float(losses(S, P).max())


def churn_proxy(S, c, lifetime_matched=True):
    """Predicted per-update noise displacement (relative units): mean_t sqrt(2 (1 - S_t,t+1)),
    times sqrt(c) when every design gets the same lifetime budget (sigma^2 proportional to c)."""
    base = np.sqrt(2 * (1 - np.diag(S, 1))).mean()
    return base * np.sqrt(c) if lifetime_matched else base


def frontier(K, kappas=(0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.5)):
    rows = []
    for k in kappas:
        c, S = stab_sigma(K, k)
        rows.append((k, c, np.diag(S, 1).mean(), np.diag(S, 1).min(),
                     churn_proxy(S, c, False), churn_proxy(S, c, True)))
    return rows


if __name__ == '__main__':
    for K in [5, 10, 30]:
        print(f"K={K}")
        for name in ['I', 'tree', 'nsr', 'ar', 'opt', 'stab0.2']:
            S, c = design(name, K)
            print(f"  {name:8s} c={c:7.3f}  mean lag-1 {np.diag(S, 1).mean():.3f}  "
                  f"proxy(fixed sigma) {churn_proxy(S, c, False):.3f}  proxy(lifetime) {churn_proxy(S, c, True):.3f}")
