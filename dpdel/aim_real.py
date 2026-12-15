"""Pilot v3, Stage 5: AIM (McKenna et al. 2022) following third_party/private-pgm/mechanisms/aim.py
(commit 514dea3) on vendored Private-PGM, 2-way workload (weight 1), replace-one calibration as the
rest of v3 (rho_replace = rho; the reference's add/remove formulas are applied with rho / 2).
hdmm.matrix.Identity (not available) is replaced by scipy.sparse.eye (same linear operator).
run(..., time_limit=s) aborts and returns None once the wall clock exceeds the limit."""
import itertools
import time

import numpy as np
from scipy import sparse
from scipy.special import logsumexp

from . import mst_real as mr

mbi = mr.mbi


def powerset(s):
    s = list(s)
    return itertools.chain.from_iterable(itertools.combinations(s, r) for r in range(1, len(s) + 1))


def downward_closure(Ws):
    ans = set()
    for proj in Ws:
        ans.update(powerset(proj))
    return list(sorted(ans, key=len))


def hypothetical_model_size(domain, cliques):
    return mbi.GraphicalModel(domain, cliques).size * 8 / 2 ** 20


def compile_workload(workload):
    weights = {cl: wt for cl, wt in workload}
    return {cl: sum(weights[w] * len(set(cl) & set(w)) for w in weights) for cl in downward_closure(weights)}


def filter_candidates(candidates, model, size_limit):
    free = downward_closure(model.cliques)
    return {cl: v for cl, v in candidates.items()
            if hypothetical_model_size(model.domain, model.cliques + [cl]) <= size_limit or cl in free}


def em(scores_dict, eps, sens, rng):
    keys = list(scores_dict)
    q = np.array([scores_dict[k] for k in keys])
    q = q - q.max()
    s = 0.5 * eps / sens * q
    return keys[rng.choice(len(keys), p=np.exp(s - logsumexp(s)))]


def run(spec, X, rho_replace, rng, max_model_size=80, max_iters=1000, time_limit=None, log=None):
    t0 = time.perf_counter()
    rho = rho_replace / 2.0  # add/remove budget of the reference formulas
    dom = spec.dom
    names = spec.names
    rounds = 16 * spec.d
    workload = [((names[a], names[b]), 1.0) for a, b in spec.pairs]
    cand = compile_workload(workload)

    def answer(cl):
        idx = [names.index(a) for a in cl]
        return np.bincount(np.ravel_multi_index(tuple(X[:, j] for j in idx), [spec.sizes[j] for j in idx]),
                           minlength=int(np.prod([spec.sizes[j] for j in idx]))).astype(float)

    answers = {cl: answer(cl) for cl in cand}
    oneway = [cl for cl in cand if len(cl) == 1]
    sigma = np.sqrt(rounds / (2 * 0.9 * rho))
    epsilon = np.sqrt(8 * 0.1 * rho / rounds)
    meas = []
    rho_used = len(oneway) * 0.5 / sigma ** 2
    for cl in oneway:
        x = answers[cl]
        meas.append((sparse.eye(x.size), x + rng.normal(0, sigma, x.size), sigma, cl))
    eng = mbi.FactoredInference(dom, iters=max_iters, warm_start=True)
    model = eng.estimate(meas)
    t, terminate = 0, False
    while not terminate:
        t += 1
        if time_limit is not None and time.perf_counter() - t0 > time_limit:
            return None, dict(rounds_done=t - 1, rho_used_frac=rho_used / rho, sec=time.perf_counter() - t0,
                              aborted=True, planned_rounds=rounds)
        if rho - rho_used < 2 * (0.5 / sigma ** 2 + 1.0 / 8 * epsilon ** 2):
            remaining = rho - rho_used
            sigma = np.sqrt(1 / (2 * 0.9 * remaining))
            epsilon = np.sqrt(8 * 0.1 * remaining)
            terminate = True
        rho_used += 1.0 / 8 * epsilon ** 2 + 0.5 / sigma ** 2
        size_limit = max_model_size * rho_used / rho
        small = filter_candidates(cand, model, size_limit)
        errors, sens = {}, {}
        for cl, wgt in small.items():
            bias = np.sqrt(2 / np.pi) * sigma * dom.size(cl)
            errors[cl] = wgt * (np.linalg.norm(answers[cl] - model.project(cl).datavector(), 1) - bias)
            sens[cl] = abs(wgt)
        cl = em(errors, epsilon, max(sens.values()), rng)
        n = dom.size(cl)
        x = answers[cl]
        meas.append((sparse.eye(n), x + rng.normal(0, sigma, n), sigma, cl))
        z = model.project(cl).datavector()
        model = eng.estimate(meas)
        w = model.project(cl).datavector()
        if np.linalg.norm(w - z, 1) <= sigma * np.sqrt(2 / np.pi) * n:
            sigma /= 2
            epsilon *= 2
        if log and t % 10 == 0:
            log(f"    AIM round {t}: {time.perf_counter() - t0:.0f}s, budget used {rho_used / rho:.2f}")
    model = eng.estimate(meas)
    return dict(meas=meas, model=mr.TreeModel(spec, model)), dict(rounds_done=t, rho_used_frac=1.0,
                                                                   sec=time.perf_counter() - t0, aborted=False,
                                                                   planned_rounds=rounds)
