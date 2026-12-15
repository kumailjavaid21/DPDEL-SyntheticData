"""Campaign block 5 tests."""
import numpy as np
import pytest

from dpdel import attacks_k, b1, b2, couple_v2, data, data_b5, mst_pub, opt_sigma, synth_bn
from dpdel import mst_real as mr


def test_opt_sigma_values():
    v1, _ = opt_sigma.opt_sigma(1)
    assert abs(v1 - 1.333) <= 0.002
    v10, S10 = opt_sigma.opt_sigma(10)
    assert abs(v10 - 2.556) <= 0.005
    assert opt_sigma.dual_lower_bound(10) >= 2.550
    P = opt_sigma.patterns(11)
    assert abs(opt_sigma.losses(opt_sigma.ar1(11, opt_sigma.lam_K(10)), P).max() - 3.541) <= 0.002


def test_sample_noise_path():
    _, S = opt_sigma.opt_sigma(5)
    Z = opt_sigma.sample_noise_path(S, (100000,), 3.0, np.random.default_rng(1))
    R = np.corrcoef(Z)
    assert np.max(np.abs(R - S)) <= 0.02
    assert np.max(np.abs(Z.std(axis=1) / 3.0 - 1)) <= 0.01


def test_couple_v2_bit_identical():
    D = data.load("adult")
    spec = mr.Spec(D["sizes"])
    sg = mr.sigmas(1.0, spec.d)
    cnt = spec.counts(D["X"])
    st, _, _ = b2.release(spec, cnt, sg, D["n"], [0, 1], [0, 2], iters=30)
    meas = mr.measure_ours(spec, spec.sub(cnt, D["X"][:10]), st["meas"], sg, 1.0, np.random.default_rng([0, 3]))
    new = b2.fit(spec, meas, sg, iters=30)
    a = mr.couple(st["S"], st["lpS"], st["model"], new, np.random.default_rng([0, 4]))
    b = couple_v2.couple(st["S"], st["lpS"], st["model"], new, np.random.default_rng([0, 4]))
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2])
    assert b[3]["exhaustions"] == 0 and b[3]["replaced"] == a[2].size


def test_mst_pub_identity_noise_moments():
    g = np.random.default_rng(0)
    X = g.integers(0, 3, size=(500, 3))
    spec = mr.Spec([3, 3, 3])
    edges = [(0, 1), (1, 2)]
    sg = mst_pub.sigmas(1.0, 3)
    cnts = [spec.counts(X), spec.counts(X[5:]), spec.counts(X[9:])]
    S = np.eye(3)
    draws = {t: [] for t in range(3)}
    rng = np.random.default_rng(7)
    for _ in range(2000):
        P = mst_pub.noise_paths(spec, edges, S, sg, rng)
        for t in range(3):
            m = mst_pub.measurements(spec, cnts[t], P, t)
            draws[t].append(np.concatenate(m["y1"] + [m["y2"][e] for e in edges]))
    for t in range(3):
        Y = np.array(draws[t])
        q = np.concatenate(cnts[t][0] + [cnts[t][1][e] for e in edges])
        sig = np.concatenate([np.full(9, sg["sig1"]), np.full(18, sg["sig2"])])
        z = (Y.mean(0) - q) / (sig / np.sqrt(2000))
        assert abs(z.mean()) * np.sqrt(len(z)) <= 3  # pooled mean deviation within 3 SE
        vr = (Y.var(0, ddof=1) / sig ** 2).mean()
        assert abs(vr - 1) <= 3 * np.sqrt(2 / 1999) / np.sqrt(len(z)) * 1.5


def test_holdout_domain_maps_everything():
    D = data_b5.load("adult")
    assert (D["X"] >= 0).all() and (D["X"] < D["sizes"]).all()
    rep = D["domain_report"]
    clipped = sum(v.get("clipped", 0) for v in rep.values())
    other = sum(v.get("to_other", 0) for v in rep.values())
    print(f"adult holdout domain: clipped {clipped}, mapped to OTHER {other}")
    assert clipped >= 0 and other >= 0


def test_synth_bn_workloads_and_tv():
    T = synth_bn.true_tree()
    for kappa in (0, 0.25, 0.5, 0.75, 1):
        W1, k = synth_bn.workload_W1(T["W0"], kappa, 3)
        assert len(W1) == 9 and len(set(W1) & set(T["W0"])) == synth_bn.round_half_up(9 * kappa) == k
        parent = list(range(10))

        def find(i):
            while parent[i] != i:
                i = parent[i]
            return i
        for a, b in W1:
            assert find(a) != find(b)
            parent[find(a)] = find(b)
    spec = mr.Spec(synth_bn.SIZES)
    X = synth_bn.sample(T, 3000, 1)
    sg = mst_pub.sigmas(4.0, 10)
    cnt = spec.counts(X)
    m0 = b2.fit(spec, mst_pub.measure_fixed(spec, cnt, T["W0"], sg, np.random.default_rng(1)), sg, iters=60)
    W1, _ = synth_bn.workload_W1(T["W0"], 0.5, 2)
    m1 = b2.fit(spec, mst_pub.measure_fixed(spec, cnt, W1, sg, np.random.default_rng(2)), sg, iters=60)
    tv = synth_bn.exact_tv(m0, m1)
    S = m0.sample(200000, np.random.default_rng(5))
    mc = np.mean(np.maximum(0, 1 - np.exp(m1.logp(S) - m0.logp(S))))
    assert abs(tv - mc) <= 0.01


def test_attacks_k_matches_one_release_and_null():
    g = np.random.default_rng(0)
    X = g.integers(0, 4, size=(800, 4))
    Xt = g.integers(0, 4, size=(400, 4))
    spec = mr.Spec([4, 4, 4, 4])
    edges = [(0, 1), (1, 2), (2, 3)]
    sg = mst_pub.sigmas(4.0, 4)
    cnt = spec.counts(X)
    S = np.eye(1)
    P = mst_pub.noise_paths(spec, edges, S, sg, np.random.default_rng(3))
    m = mst_pub.measurements(spec, cnt, P, 0)
    r = X[5]
    C = np.vstack([r[None], Xt[:20]])
    rest = spec.sub(cnt, r[None])
    sk = attacks_k.scores(spec, [m], [rest], C, sg, S, 0)
    sgm = dict(sig1=sg["sig1"], sig2=sg["sig2"])
    one, _ = mr.arem(spec, m, m, rest, rest, C, sgm, "REGEN", 1.0)
    assert np.allclose(sk - one, (sk - one)[0])  # equal up to a candidate-independent constant
    assert attacks_k.pick(sk) == b1.pick_rates(one, 1)[0]
    picks = []
    for rep in range(200):
        tg = np.random.default_rng([rep, 1]).choice(800, 5, replace=False)
        Dn = np.delete(X, tg, axis=0)
        cn = spec.counts(Dn)
        Pn = mst_pub.noise_paths(spec, edges, S, sg, np.random.default_rng([rep, 2]))
        mn = mst_pub.measurements(spec, cn, Pn, 0)
        for j, ti in enumerate(tg):
            Cn = np.vstack([X[ti][None], Xt[np.random.default_rng([rep, 3, j]).choice(400, 20, replace=False)]])
            picks.append(attacks_k.pick(attacks_k.scores(spec, [mn], [cn], Cn, sg, S, 0)))
    assert abs(np.mean(picks) - 0.5) <= 0.03, np.mean(picks)
