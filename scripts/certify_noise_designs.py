"""Numerical certificates for the exact noise designs used by DPDEL.

Two checks, both written to an output folder:

1. OPT-Sigma, for every horizon K = 1..K_max (default 60).
   * The design S minimises the worst-case transcript loss max_u u^T S^{-1} u over
     unit-diagonal correlation matrices, where u runs over the presence patterns
     (ones in releases 0..j-1, zeros after) and the all-ones pattern.
   * It is found by minimising a smoothed maximum over a normalised Cholesky factor.
   * It is certified by the Lagrange dual lower bound
         c*(K) >= 2 tr((D^1/2 M_w D^1/2)^1/2) - sum(d),  M_w = sum_j w_j u_j u_j^T,
     which holds for every probability vector w and every positive vector d.
   * Each row of opt_sigma_certificates.csv reports:
       - the worst-case loss of the computed design;
       - the best dual bound found;
       - their gap;
       - the largest deviation of the diagonal from 1;
       - the smallest eigenvalue;
       - the mean lag-1 correlation.
   * opt_sigma_designs.npz stores S, w and d for every K.

2. STAB-Sigma, for the horizons given by --stab-k (default 5 and 10).
   * Problem: maximise the mean lag-1 correlation subject to diag(S) = 1 and
     S - u u^T / c_bar >= 0 (PSD) for every pattern u, with c_bar = (1 + kappa) c_OPT(K).
   * This is a convex SDP in S. It is solved directly with an interior-point
     solver through CVXPY (optional dependency: pip install cvxpy).
   * stab_sigma_sdp.csv reports, at full precision:
       - the solver status and the primal objective;
       - a rigorous dual upper bound built from the solver's multipliers, and the
         certified gap between the two;
       - the worst-case loss against the cap;
       - the smallest eigenvalue of S and of every constraint block.
   * stab_sigma_designs.npz stores S.

Usage:
    python scripts/certify_noise_designs.py --out results/certificates
    python scripts/certify_noise_designs.py --kmax 60 --stab-k 5 10 --kappa 0.2
"""
import argparse
import csv
import os
import time

import numpy as np
from scipy.optimize import minimize


# ----------------------------------------------------------------------------- designs
def patterns(R):
    """All-ones pattern (never deleted) and prefix patterns (deleted at update j)."""
    P = [np.ones(R)]
    for j in range(1, R):
        u = np.zeros(R)
        u[:j] = 1
        P.append(u)
    return np.array(P)


def losses(S, P):
    Si = np.linalg.inv(S)
    return np.einsum('ij,jk,ik->i', P, Si, P)


def ar1(R, lam):
    t = np.arange(R)
    return (1 - lam) ** np.abs(t[:, None] - t[None, :])


def lam_K(K):
    """Horizon-optimal AR(1) refresh rate (1/2 for K <= 2)."""
    return 0.5 if K <= 2 else (np.sqrt(4 * K - 3) - 1) / (2 * (K - 1))


def opt_sigma(K, betas=(5, 20, 80, 300, 1000)):
    """Return (worst-case loss, S) of the minimax exact design for K updates."""
    R = K + 1
    P = patterns(R)
    iu = np.tril_indices(R)

    def unpack(x):
        L = np.zeros((R, R))
        L[iu] = x
        return L

    def fg(x, beta):
        L = unpack(x)
        St = L @ L.T + 1e-12 * np.eye(R)
        d = np.sqrt(np.diag(St))
        S = St / np.outer(d, d)
        Si = np.linalg.inv(S)
        V = P @ Si
        c = np.einsum('ij,ij->i', V, P)
        m = c.max()
        e = np.exp(beta * (c - m))
        w = e / e.sum()
        F = m + np.log(e.sum()) / beta
        G = -(V.T * w) @ V
        dSt = G / np.outer(d, d) - np.diag((G * S).sum(1) / np.diag(St))
        dL = (dSt + dSt.T) @ L
        return F, dL[iu]

    x = np.linalg.cholesky(ar1(R, lam_K(K)))[iu].copy()
    for beta in betas:
        x = minimize(fg, x, args=(beta,), jac=True, method='L-BFGS-B',
                     options={'maxiter': 20000}).x
    L = unpack(x)
    St = L @ L.T
    d = np.sqrt(np.diag(St))
    S = St / np.outer(d, d)
    return losses(S, P).max(), S


def dual_lower_bound(K, restarts=4, seed=0):
    """Best dual bound found, with the weights w and the multipliers d that attain it."""
    R = K + 1
    P = patterns(R)
    m = len(P)
    rng = np.random.default_rng(seed)

    def unpack(z):
        w = np.exp(z[:m] - z[:m].max())
        w /= w.sum()
        return w, np.exp(z[m:])

    def value(w, dd):
        M = (P.T * w) @ P
        Dh = np.diag(np.sqrt(dd))
        ev = np.clip(np.linalg.eigvalsh(Dh @ M @ Dh), 0, None)
        return 2 * np.sqrt(ev).sum() - dd.sum()

    def g(z):
        return -value(*unpack(z))

    best = (-np.inf, None, None)
    for _ in range(restarts):
        z0 = np.concatenate([0.1 * rng.standard_normal(m), 0.1 * rng.standard_normal(R)])
        z = minimize(g, z0, method='L-BFGS-B', options={'maxiter': 5000}).x
        w, dd = unpack(z)
        v = value(w, dd)
        if v > best[0]:
            best = (v, w, dd)
    return best


# ----------------------------------------------------------------------------- checks
def certify_opt(kmax, out):
    rows, store = [], {}
    for K in range(1, kmax + 1):
        R = K + 1
        P = patterns(R)
        c, S = opt_sigma(K)
        lb, w, dd = dual_lower_bound(K)
        c_full = losses(S, P).max()
        rows.append(dict(K=K, c_opt=c_full, dual_lb=lb, gap=c_full - lb,
                         diag_err=float(np.abs(np.diag(S) - 1).max()),
                         min_eig=float(np.linalg.eigvalsh(S).min()),
                         mean_lag1=float(np.mean([S[t, t + 1] for t in range(K)]))))
        store[f'S_K{K}'], store[f'w_K{K}'], store[f'd_K{K}'] = S, w, dd
        print(f'OPT  K={K:2d}  c={c_full:.6f}  dual={lb:.6f}  gap={c_full - lb:.2e}', flush=True)
    with open(os.path.join(out, 'opt_sigma_certificates.csv'), 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    np.savez_compressed(os.path.join(out, 'opt_sigma_designs.npz'), **store)
    return {r['K']: r['c_opt'] for r in rows}


def certify_stab(ks, kappa, c_opt, out):
    try:
        import cvxpy as cp
    except ImportError:
        print('cvxpy is not installed: skipping the STAB-Sigma SDP check')
        return
    rows, store = [], {}
    for K in ks:
        R = K + 1
        cbar = (1 + kappa) * c_opt[K]
        U = np.triu(np.ones((R, R)))          # column j = presence pattern u^(j+1)
        S = cp.Variable((R, R), PSD=True)
        cons = [cp.diag(S) == 1] + [S - np.outer(U[:, j], U[:, j]) / cbar >> 0 for j in range(R)]
        prob = cp.Problem(cp.Maximize(cp.sum(cp.diag(S, 1)) / K), cons)
        t0 = time.time()
        prob.solve(solver='CLARABEL')
        Sv = (S.value + S.value.T) / 2
        Si = np.linalg.inv(Sv)
        worst = max(U[:, j] @ Si @ U[:, j] for j in range(R))
        block_min = min(np.linalg.eigvalsh(Sv - np.outer(U[:, j], U[:, j]) / cbar).min() for j in range(R))
        # Dual certificate. For max <C,S> s.t. diag(S) = 1, S - B_j >= 0 (PSD), S >= 0,
        # any y and PSD Z_j with Z_0 = Diag(y) - C - sum_j Z_j PSD give the upper bound
        # sum(y) - sum_j <Z_j, B_j> on the optimum (weak duality). We take y and Z_j from the
        # solver's multipliers, project Z_j onto the PSD cone and shift y by the most negative
        # eigenvalue of Z_0, so the bound below is rigorous whatever the solver tolerance.
        C = np.zeros((R, R))
        for t in range(1, R):
            C[t - 1, t] = C[t, t - 1] = 1.0 / (2 * K)
        B = [np.outer(U[:, j], U[:, j]) / cbar for j in range(R)]

        def psd(X):
            X = (X + X.T) / 2
            ev, V = np.linalg.eigh(X)
            return (V * np.clip(ev, 0, None)) @ V.T
        Z = [psd(np.asarray(c.dual_value)) for c in cons[1:]]
        best_ub = np.inf
        for sgn in (1.0, -1.0):
            y = sgn * np.asarray(cons[0].dual_value).ravel()
            Z0 = np.diag(y) - C - sum(Z)
            shift = max(0.0, -np.linalg.eigvalsh((Z0 + Z0.T) / 2).min())
            ub = float((y + shift).sum() - sum(np.sum(Zj * Bj) for Zj, Bj in zip(Z, B)))
            best_ub = min(best_ub, ub)
        rows.append(dict(K=K, kappa=kappa, cap=cbar, status=prob.status, primal_objective=prob.value,
                         dual_upper_bound=best_ub, certified_gap=best_ub - prob.value,
                         iterations=prob.solver_stats.num_iters, seconds=time.time() - t0,
                         worst_loss=worst, diag_err=float(np.abs(np.diag(Sv) - 1).max()),
                         min_eig=float(np.linalg.eigvalsh(Sv).min()), min_block_eig=float(block_min)))
        store[f'S_K{K}'] = Sv
        print(f'STAB K={K:2d}  status={prob.status}  objective={prob.value:.6f}  worst={worst:.6f}  cap={cbar:.6f}', flush=True)
    with open(os.path.join(out, 'stab_sigma_sdp.csv'), 'w', newline='') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    np.savez_compressed(os.path.join(out, 'stab_sigma_designs.npz'), **store)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--out', default='results/certificates')
    ap.add_argument('--kmax', type=int, default=60)
    ap.add_argument('--stab-k', type=int, nargs='*', default=[5, 10])
    ap.add_argument('--kappa', type=float, default=0.2)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    c_opt = certify_opt(a.kmax, a.out)
    certify_stab(a.stab_k, a.kappa, c_opt, a.out)
