"""Campaign block 5: synthetic Bayesian-network benchmark (d = 10 attributes, 4 levels) for structure persistence."""
import itertools

import numpy as np

D, LEV = 10, 4
SIZES = np.full(D, LEV)


def true_tree(seed=12345):
    g = np.random.default_rng(seed)
    order = g.permutation(D)
    edges = [(int(order[i]), int(order[g.integers(i)])) for i in range(1, D)]  # (child, parent), random recursive tree
    cpt_g = np.random.default_rng(seed)
    root = int(order[0])
    root_p = cpt_g.dirichlet(np.ones(LEV))
    cpts = {c: cpt_g.dirichlet(np.ones(LEV), size=LEV) for c, _ in edges}
    return dict(order=[int(v) for v in order], edges=edges, root=root, root_p=root_p, cpts=cpts,
                W0=sorted(tuple(sorted(e)) for e in edges))


def sample(T, n, seed):
    g = np.random.default_rng(seed)
    X = np.zeros((n, D), np.int64)
    X[:, T["root"]] = g.choice(LEV, n, p=T["root_p"])
    par = {c: p for c, p in T["edges"]}
    for v in T["order"][1:]:
        P = T["cpts"][v][X[:, par[v]]]
        u = g.random(n)[:, None]
        X[:, v] = np.minimum((u > np.cumsum(P, axis=1)).sum(axis=1), LEV - 1)
    return X


def round_half_up(x):
    return int(np.floor(x + 0.5))


def workload_W1(W0, kappa, seed):
    g = np.random.default_rng(seed)
    k = round_half_up(9 * kappa)
    keep = [W0[i] for i in sorted(g.choice(len(W0), k, replace=False))]
    parent = list(range(D))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for a, b in keep:
        parent[find(a)] = find(b)
    cand = [p for p in itertools.combinations(range(D), 2) if p not in set(W0)]
    edges = list(keep)
    for i in g.permutation(len(cand)):
        a, b = cand[i]
        if find(a) != find(b):
            parent[find(a)] = find(b)
            edges.append((a, b))
        if len(edges) == D - 1:
            break
    return sorted(edges), k


def all_cells():
    return np.array(list(itertools.product(range(LEV), repeat=D)), np.int64)


def exact_tv(m0, m1, cells=None):
    cells = all_cells() if cells is None else cells
    return float(0.5 * np.abs(np.exp(m0.logp(cells)) - np.exp(m1.logp(cells))).sum())
