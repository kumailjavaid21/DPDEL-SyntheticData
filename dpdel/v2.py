"""Pilot v2 additions (v1 modules untouched): budget-split release, BATCH and SPLIT
deletion, A-MARG attack, pair accounting for split refresh."""
import time

import numpy as np

from . import accounting as acc
from . import deletion, synth


def sigmas_v2(eps, d, sel_frac=0.2):
    rho = acc.rho_from_eps(eps)
    P = d * (d - 1) // 2
    rs, rm = sel_frac * rho, (1 - sel_frac) * rho
    return dict(rho=rho, rho_sel=rs, rho_meas=rm, P=P, sel_frac=sel_frac,
                sig_sel=float(np.sqrt(P / rs)), sig_meas=float(np.sqrt((d - 1) / rm)))


def release_v2(counts, dom, eps, N, rng, sel_frac=0.2):
    """Same pipeline and RNG order as synth.release; selection share is a parameter."""
    sg = sigmas_v2(eps, dom.d, sel_frac)
    Zsel = synth.gauss(dom, sg["sig_sel"], rng) * dom.mask
    edges = synth.select_tree(counts + Zsel, dom)
    Zmeas, cmeas = {}, {}
    for e in edges:
        p = synth.edge_pair(e)
        Zmeas[p] = synth.gauss(dom, sg["sig_meas"], rng, (dom.M, dom.M)) * dom.mask[dom.pidx[p]]
        cmeas[p] = counts[dom.pidx[p]] + Zmeas[p]
    model = synth.fit_model(cmeas, edges, dom)
    S = synth.sample(model, N, rng, dom.d)
    return dict(counts=counts, Zsel=Zsel, edges=edges, Zmeas=Zmeas, cmeas=cmeas,
                model=model, S=S, lpS=synth.logp(model, S), eps=eps, sg=sg)


def remove_batch(counts, Xb, dom):
    c = counts.copy()
    k = Xb.shape[0]
    p = np.tile(np.arange(dom.P), k)
    np.add.at(c, (p, Xb[:, dom.A].ravel(), Xb[:, dom.B].ravel()), -1.0)
    return c


def delete_v2(state, Xb, method, dom, rng, lam_sel=None, lam_meas=None):
    """BATCH/SPLIT-capable deletion. Xb: (k, d) records deleted in ONE update.
    method in {"REGEN", "C"}; for "C", lam_sel / lam_meas (lam_meas defaults to lam_sel).
    For k = 1 and lam_sel == lam_meas it follows deletion.delete's RNG order exactly."""
    t0 = time.perf_counter()
    Xb = np.atleast_2d(Xb)
    counts2 = remove_batch(state["counts"], Xb, dom)
    N = state["S"].shape[0]
    sg = state["sg"]
    if method == "REGEN":
        new = release_v2(counts2, dom, state["eps"], N, rng, sg.get("sel_frac", 0.2))
        info = dict(replaced=None, tree_changed=new["edges"] != state["edges"], props=0)
    else:
        lam_meas = lam_sel if lam_meas is None else lam_meas
        Zsel = deletion.refresh(state["Zsel"], sg["sig_sel"], lam_sel, rng, dom.mask)
        edges = synth.select_tree(counts2 + Zsel, dom)
        Zmeas, cmeas = {}, {}
        for e in edges:
            p = synth.edge_pair(e)
            m = dom.mask[dom.pidx[p]]
            if p in state["Zmeas"]:
                Zmeas[p] = deletion.refresh(state["Zmeas"][p], sg["sig_meas"], lam_meas, rng, m)
            else:
                Zmeas[p] = synth.gauss(dom, sg["sig_meas"], rng, (dom.M, dom.M)) * m
            cmeas[p] = counts2[dom.pidx[p]] + Zmeas[p]
        model = synth.fit_model(cmeas, edges, dom)
        S, lpS, rep, props = deletion.couple(state["S"], state["lpS"], state["model"], model, rng, dom.d)
        new = dict(counts=counts2, Zsel=Zsel, edges=edges, Zmeas=Zmeas, cmeas=cmeas,
                   model=model, S=S, lpS=lpS, eps=state["eps"], sg=sg)
        info = dict(replaced=rep, tree_changed=edges != state["edges"], props=props)
    info["ms"] = (time.perf_counter() - t0) * 1000
    return new, info


# ------------------------------------------------------------------ accounting
def rho_pair_split(rho_sel, rho_meas, lam_sel, lam_meas):
    if lam_sel <= 0 or lam_meas <= 0:
        return np.inf
    return rho_sel / (lam_sel * (2 - lam_sel)) + rho_meas / (lam_meas * (2 - lam_meas))


def eps_pair_v2(sg, method, lam_sel=None, lam_meas=None):
    """(replace-one, add/remove). REGEN: rho_pair = rho_old."""
    if method == "REGEN":
        r = sg["rho"]
    else:
        r = rho_pair_split(sg["rho_sel"], sg["rho_meas"], lam_sel,
                           lam_sel if lam_meas is None else lam_meas)
    return acc.eps_from_rho(r), acc.eps_from_rho(r / 2)


# ------------------------------------------------------------------ A-MARG
def onehot_counts(x, dom):
    c = np.zeros((dom.P, dom.M, dom.M))
    c[np.arange(dom.P), x[dom.A], x[dom.B]] = 1.0
    return c


def amarg_R(old, new, x, dom, lam_sel, lam_meas):
    """R for every OLD table: (c~_old - c(D\\{x})) - (1-lam) (c~_new - c(D\\B)) [2nd term
    only if the table is also in the new release]. Returns (R_sel (P,M,M), {pair: R})."""
    cx = onehot_counts(x, dom)
    c_minus_x = old["counts"] - cx
    csel_old = old["counts"] + old["Zsel"]
    csel_new = new["counts"] + new["Zsel"]
    R_sel = (csel_old - c_minus_x) - (1 - lam_sel) * (csel_new - new["counts"])
    R_meas = {}
    for p, ct in old["cmeas"].items():
        i = dom.pidx[p]
        r = ct - c_minus_x[i]
        if p in new["cmeas"]:
            r = r - (1 - lam_meas) * (new["cmeas"][p] - new["counts"][i])
        R_meas[p] = r
    return R_sel, R_meas


def amarg_scores(R_sel, R_meas, C, dom):
    """score_M(c) = <R, c(c)> - ||c(c)||^2 / 2 (one-hot per table)."""
    n_tab = dom.P + len(R_meas)
    sc = R_sel[np.arange(dom.P)[None, :], C[:, dom.A], C[:, dom.B]].sum(axis=1)
    for (a, b), r in R_meas.items():
        sc = sc + r[C[:, a], C[:, b]]
    return sc - n_tab / 2.0
