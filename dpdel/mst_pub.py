"""Campaign block 5: MST-PUB. The tree is chosen once by MST's selection rule run NON-privately on the public holdout H
(exact counts, maximum-weight Kruskal on the same L1 weights); it is fixed for all releases. All of rho goes to
measurement: rho/2 to the d one-way marginals, rho/2 to the d-1 tree marginals (replace-one, Delta^2 = 2).
Each table's noise across releases follows a correlation matrix S (opt_sigma.sample_noise_path). Fit: b2.fit (RDA-1000)."""
import numpy as np

from . import accounting as acc
from . import b2
from . import mst_real as mr
from . import opt_sigma


def select_tree_public(spec, H):
    cnt = spec.counts(H)
    w = mr.edge_weights(spec, cnt, [c.astype(float) for c in cnt[0]])
    parent = list(range(spec.d))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    edges = []
    for e in np.argsort(-w, kind="stable"):
        a, b = spec.pairs[e]
        if find(a) != find(b):
            parent[find(a)] = find(b)
            edges.append((a, b))
        if len(edges) == spec.d - 1:
            break
    return edges


def sigmas(eps, d):
    rho = acc.rho_from_eps(eps)
    return dict(rho=rho, sig1=float(np.sqrt(d / (rho / 2))), sig2=float(np.sqrt((d - 1) / (rho / 2))), eps=eps)


def noise_paths(spec, edges, S, sg, rng):
    Z1 = [opt_sigma.sample_noise_path(S, (int(spec.sizes[j]),), sg["sig1"], rng) for j in range(spec.d)]
    Z2 = {e: opt_sigma.sample_noise_path(S, (int(spec.sizes[e[0]] * spec.sizes[e[1]]),), sg["sig2"], rng) for e in edges}
    return dict(Z1=Z1, Z2=Z2, edges=list(edges))


def measurements(spec, cnt, paths, t):
    e = paths["edges"]
    return dict(y1=[cnt[0][j] + paths["Z1"][j][t] for j in range(spec.d)], y2={k: cnt[1][k] + paths["Z2"][k][t] for k in e},
                edges=list(e), Z1=[paths["Z1"][j][t] for j in range(spec.d)], Z2={k: paths["Z2"][k][t] for k in e})


def fit(spec, meas, sg, iters=None):
    return b2.fit(spec, meas, sg, iters=iters)


# fixed-workload measurement with AR refresh (used by synth_bn)
def measure_fixed(spec, cnt, edges, sg, rng):
    Z1 = [rng.standard_normal(int(spec.sizes[j])) * sg["sig1"] for j in range(spec.d)]
    Z2 = {e: rng.standard_normal(int(spec.sizes[e[0]] * spec.sizes[e[1]])) * sg["sig2"] for e in edges}
    return dict(y1=[cnt[0][j] + Z1[j] for j in range(spec.d)], y2={e: cnt[1][e] + Z2[e] for e in edges}, edges=list(edges), Z1=Z1, Z2=Z2)


def measure_refresh(spec, cnt, old, edges, sg, lam, rng):
    """Shared tables (all one-way; edges in both workloads) get AR(1)-refreshed noise; new edges get fresh noise."""
    f = np.sqrt(lam * (2 - lam))
    Z1 = [(1 - lam) * old["Z1"][j] + f * sg["sig1"] * rng.standard_normal(int(spec.sizes[j])) for j in range(spec.d)]
    Z2 = {}
    for e in edges:
        m = int(spec.sizes[e[0]] * spec.sizes[e[1]])
        Z2[e] = (1 - lam) * old["Z2"][e] + f * sg["sig2"] * rng.standard_normal(m) if e in old["Z2"] else rng.standard_normal(m) * sg["sig2"]
    return dict(y1=[cnt[0][j] + Z1[j] for j in range(spec.d)], y2={e: cnt[1][e] + Z2[e] for e in edges}, edges=list(edges), Z1=Z1, Z2=Z2)
