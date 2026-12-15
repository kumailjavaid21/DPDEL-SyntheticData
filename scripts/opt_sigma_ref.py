"""Reference implementation: optimal exact refresh covariance (OPT-Sigma) for dpdel.

Setting: K+1 releases (t = 0..K) of the same fixed-workload count tables. Release t
publishes q(D_t) + N_t with N_t ~ N(0, sigma^2 I) marginally (exactness: every release
is distributed exactly as a fresh run). Across releases the noise is jointly Gaussian
with correlation matrix S (unit diagonal). For a person whose presence pattern over the
releases is u (1 = present), the zCDP loss of the whole transcript, in units of one
release's rho, is u^T S^{-1} u (replace-one; the count difference is constant while the
person is present).

Patterns: the remaining person (all ones) and a person deleted before release j
(ones in releases 0..j-1, zeros after), j = 1..K.

OPT-Sigma minimises the worst pattern's loss over all unit-diagonal S. This is convex in S
(an SDP). We solve it with a Cholesky parametrisation and a smooth max, and certify it with
the dual lower bound  max_{w, D} [2 tr((D^1/2 M_w D^1/2)^1/2) - tr(D)],  M_w = sum_u w_u u u^T.

Expected values (worst-person loss / rho):
  K=1: AR(1) 1.333, OPT 1.333      K=5:  AR(1) 2.562, OPT 2.053
  K=10: AR(1) 3.541, OPT 2.556     K=30: AR(1) 5.908, OPT 3.596
  regeneration: K+1.
Standard library + numpy + scipy only.
"""
import numpy as np
from scipy.optimize import minimize


def patterns(R):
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
    """Horizon-optimal AR(1) refresh (closed form; 1/2 for K <= 2)."""
    return 0.5 if K <= 2 else (np.sqrt(4 * K - 3) - 1) / (2 * (K - 1))


def opt_sigma(K, betas=(5, 20, 80, 300, 1000)):
    """Return (worst loss, S) for the optimal exact refresh covariance over K updates."""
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
    R = K + 1
    P = patterns(R)
    m = len(P)
    rng = np.random.default_rng(seed)

    def g(z):
        w = np.exp(z[:m] - z[:m].max())
        w /= w.sum()
        dd = np.exp(z[m:])
        M = (P.T * w) @ P
        Dh = np.diag(np.sqrt(dd))
        ev = np.clip(np.linalg.eigvalsh(Dh @ M @ Dh), 0, None)
        return -(2 * np.sqrt(ev).sum() - dd.sum())

    best = -np.inf
    for _ in range(restarts):
        z0 = np.concatenate([0.1 * rng.standard_normal(m), 0.1 * rng.standard_normal(R)])
        best = max(best, -minimize(g, z0, method='L-BFGS-B', options={'maxiter': 5000}).fun)
    return best


def tree_sigma(K, a):
    """Continual-counting (binary tree) baseline made exact: q(D_0) gets noise variance a,
    each dyadic node of the deletion-update stream variance b, chosen so the largest
    release variance is 1; every release is then padded with independent noise to variance 1."""
    R = K + 1

    def dec(t):
        nodes = set()
        while t > 0:
            low = t & (-t)
            nodes.add((t - low + 1, t))
            t -= low
        return nodes
    D = [set()] + [dec(t) for t in range(1, R)]
    m = max(len(d) for d in D) or 1
    b = (1 - a) / m
    S = np.array([[1.0 if s == t else a + b * len(D[s] & D[t]) for t in range(R)] for s in range(R)])
    return S


def best_tree(K):
    P = patterns(K + 1)
    best = (None, np.inf)
    for a in np.linspace(0.01, 0.99, 197):
        try:
            v = losses(tree_sigma(K, a), P).max()
        except np.linalg.LinAlgError:
            continue
        if v < best[1]:
            best = (a, v)
    return best


def sample_noise_path(S, shape, sigma, rng):
    """Draw N_0..N_K (each of `shape`) with corr S across releases, sd sigma per cell.
    Sequentially implementable: row t of chol(S) uses only N_0..N_t."""
    L = np.linalg.cholesky(S)
    xi = rng.standard_normal((S.shape[0],) + tuple(shape))
    return sigma * np.tensordot(L, xi, axes=(1, 0))


if __name__ == '__main__':
    for K in [1, 2, 5, 10, 30]:
        R = K + 1
        va = losses(ar1(R, lam_K(K)), patterns(R)).max()
        vo, S = opt_sigma(K)
        lb = dual_lower_bound(K) if K <= 10 else float('nan')
        vt = best_tree(K)[1]
        print(f"K={K:2d}: regeneration {R:3d} | tree {vt:.3f} | AR(1) lam_K={lam_K(K):.3f} worst {va:.3f} | "
              f"OPT-Sigma worst {vo:.3f} (dual lower bound {lb:.3f}) | mean lag-1 corr {np.mean(np.diag(S, 1)):.3f}")
