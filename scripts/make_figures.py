"""Draw the result figures from the figure-data CSV files.

Figures (vector PDF):
    noise_designs              worst-person loss against K, and the privacy-stability plane at K = 10
    gain_and_persistence       churn reduction of DPDEL-I over REGEN, and controlled structure persistence
    budget_pareto              marginal TV against per-update churn at an equal lifetime budget
    scalability                rows changed, time and published size per update on ACS PUMS
    law_and_horizon            measured churn against predicted noise displacement, and a 30-update run

Usage:
    python scripts/make_figures.py
    python scripts/make_figures.py --data results/figure_data --out results/figures
Requires numpy, pandas and matplotlib.
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from cycler import cycler
from matplotlib.colors import LogNorm
from matplotlib.ticker import FixedFormatter, FixedLocator, NullLocator

# ----------------------------------------------------------------------------- style
MATLAB = [(0, .447, .741), (.85, .325, .098), (.929, .694, .125), (.494, .184, .556),
          (.466, .674, .188), (.301, .745, .933), (.635, .078, .184)]

M = {  # colour, marker, label for every method
    'REGEN':       dict(color=(0, 0, 0), marker='x', label='REGEN'),
    'TREE-IND':    dict(color=(.5, .5, .5), marker='+', label='TREE (indep.)'),
    'OURS-1':      dict(color=(0, .447, .741), marker='o', label='DPDEL-I'),
    'TREE-COUPLE': dict(color=(.494, .184, .556), marker='v', label='DPDEL-Tree'),
    'NSR-COUPLE':  dict(color=(.466, .674, .188), marker='d', label='DPDEL-NSR'),
    'AR-COUPLE':   dict(color=(.929, .694, .125), marker='>', label='DPDEL-AR'),
    'OPT-COUPLE':  dict(color=(.85, .325, .098), marker='^', label='DPDEL-OPT'),
    'STAB-COUPLE': dict(color=(.635, .078, .184), marker='s', label='DPDEL-STAB'),
}


def style():
    plt.rcdefaults()
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['TeX Gyre Heros', 'Helvetica', 'Arial', 'DejaVu Sans'],
        'mathtext.fontset': 'dejavusans',
        'font.size': 8, 'axes.labelsize': 8, 'axes.titlesize': 8,
        'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
        'axes.linewidth': 0.6, 'axes.edgecolor': '#262626',
        'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True,
        'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
        'axes.grid': True, 'grid.color': '#262626', 'grid.alpha': 0.15, 'grid.linewidth': 0.5,
        'legend.frameon': True, 'legend.fancybox': False, 'legend.edgecolor': '#262626',
        'legend.framealpha': 1.0, 'legend.borderpad': 0.3, 'legend.labelspacing': 0.25,
        'legend.handlelength': 1.6, 'legend.handletextpad': 0.5, 'legend.borderaxespad': 0.4,
        'legend.columnspacing': 1.0, 'patch.linewidth': 0.6, 'axes.prop_cycle': cycler(color=MATLAB),
        'pdf.fonttype': 42, 'ps.fonttype': 42,
        'savefig.dpi': 400, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
    })


def panel_letter(ax, letter, dx=-0.18, dy=1.02):
    ax.text(dx, dy, letter, transform=ax.transAxes, fontsize=9, fontweight='bold', va='bottom', ha='left')


def fixed_ticks(axis, ticks):
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_major_formatter(FixedFormatter([f'{t:g}' for t in ticks]))
    axis.set_minor_locator(NullLocator())


# ----------------------------------------------------------------------------- designs (for the K = 10 plane in the noise-design figure)
def patterns(R):
    P = [np.ones(R)]
    for j in range(1, R):
        u = np.zeros(R)
        u[:j] = 1
        P.append(u)
    return np.array(P)


def worst_loss(S):
    P = patterns(S.shape[0])
    return np.einsum('ij,jk,ik->i', P, np.linalg.inv(S), P).max()


def ar1(R, lam):
    t = np.arange(R)
    return (1 - lam) ** np.abs(t[:, None] - t[None, :])


def tree_sigma(K, a):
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
    return np.array([[1.0 if s == t else a + b * len(D[s] & D[t]) for t in range(R)] for s in range(R)])


def best_tree(K):
    best = (None, np.inf)
    for a in np.linspace(0.01, 0.99, 197):
        try:
            v = worst_loss(tree_sigma(K, a))
        except np.linalg.LinAlgError:
            continue
        if v < best[1]:
            best = (a, v)
    return tree_sigma(K, best[0])


def mean_lag1(S):
    return float(np.mean(np.diag(S, 1)))


# ----------------------------------------------------------------------------- figures
def plot_noise_designs(FD, out):
    w = pd.read_csv(os.path.join(FD, 'worstloss_vs_K.csv'))
    fr = pd.read_csv(os.path.join(FD, 'stab_frontier.csv'))
    st10 = fr[(fr.kind == 'analytic') & (fr.K == 10) & fr.kappa.notna()].sort_values('c')
    style()
    fig, axs = plt.subplots(2, 1, figsize=(3.5, 4.5))
    ax = axs[0]
    series = [('regeneration', 'REGEN', r'Independent ($K{+}1$)'), ('tree', 'TREE-COUPLE', 'Binary tree'),
              ('ar1_lamK', 'AR-COUPLE', r'AR(1) at $\lambda_K$'), ('nsr', 'NSR-COUPLE', 'Normalised sqrt'),
              ('stab02', 'STAB-COUPLE', r'STAB-$\Sigma$ ($\kappa=0.2$)'),
              ('opt_sigma', 'OPT-COUPLE', r'OPT-$\Sigma$ $=\gamma_2(M_{K+1})^2$')]
    for col, m, lab in series:
        ax.plot(w.K, w[col], color=M[m]['color'], marker=M[m]['marker'], ms=3.5, lw=1.0, label=lab,
                mfc='none' if m != 'REGEN' else None)
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel('Number of deletion updates $K$'); ax.set_ylabel(r'Worst-person loss $c$ ($\times\rho_1$)')
    ax.set_xlim(0.9, 70); ax.set_ylim(1.1, 90)
    fixed_ticks(ax.xaxis, [1, 2, 5, 10, 20, 50]); fixed_ticks(ax.yaxis, [1.5, 2, 3, 5, 10, 20, 50])
    ax.legend(loc='upper left'); panel_letter(ax, 'a')

    ax = axs[1]
    K, R = 10, 11
    lams = np.concatenate([np.linspace(0.02, 0.2, 40), np.linspace(0.2, 1.0, 80)[1:]])
    ar_c = np.array([worst_loss(ar1(R, l)) for l in lams]); ar_r = 1 - lams
    ax.plot(ar_c, ar_r, color=M['AR-COUPLE']['color'], lw=1.2, label=r'AR(1), all $\lambda$')
    ax.plot(st10.c, st10.mean_lag1, color=M['STAB-COUPLE']['color'], lw=1.4, marker='s', ms=3, label=r'STAB-$\Sigma$ frontier')
    r10 = w[w.K == K].iloc[0]
    T = best_tree(K)
    pts = [('REGEN', 11.0, 0.0, r'Independent ($\lambda{=}1$)', (-74, -2)),
           ('TREE-COUPLE', worst_loss(T), mean_lag1(T), 'Tree', (-26, -4)),
           ('NSR-COUPLE', r10.nsr, r10.lag1_nsr, 'NSR', (6, -3)),
           ('OPT-COUPLE', r10.opt_sigma, r10.lag1_opt, r'OPT-$\Sigma$', (-3, -15)),
           ('AR-COUPLE', r10.ar1_lamK, r10.lag1_ar, r'AR at $\lambda_K$', (6, -6)),
           ('STAB-COUPLE', r10.stab02, r10.lag1_stab02, r'STAB, $\kappa{=}0.2$', None)]
    for m, x, y, lab, off in pts:
        ax.plot([x], [y], linestyle='none', marker=M[m]['marker'], color=M[m]['color'], ms=5, mfc='white', mew=1.1, zorder=5)
        if off is None:
            ax.annotate(lab, (x, y), xytext=(2.42, 0.93), textcoords='data', fontsize=7, color='#262626',
                        arrowprops=dict(arrowstyle='-', lw=0.5, color='#262626', shrinkA=1, shrinkB=3))
        else:
            ax.annotate(lab, (x, y), textcoords='offset points', xytext=off, fontsize=7, color='#262626')
    ax.set_xscale('log')
    ax.set_xlabel(r'Worst-person loss $c$ ($\times\rho_1$), $K=10$'); ax.set_ylabel('Mean lag-1 noise correlation')
    ax.set_xlim(2.3, 13); ax.set_ylim(-0.09, 1.02)
    fixed_ticks(ax.xaxis, [2.5, 3, 4, 5, 6, 8, 10, 12])
    ax.legend(loc='lower left'); panel_letter(ax, 'b')
    fig.tight_layout(h_pad=0.6)
    fig.savefig(os.path.join(out, 'noise_designs.pdf')); plt.close(fig)


def plot_gain_and_persistence(FD, out):
    g6 = pd.read_csv(os.path.join(FD, 'gain_vs_structure.csv'))
    per = pd.read_csv(os.path.join(FD, 'persistence.csv'))
    p1 = per[per.eps == 1.0].pivot(index='kappa', columns='n', values='ratio')
    dss = ['adult', 'bank-marketing', 'electricity', 'census-income', 'mushroom']
    lab = ['Adult', 'Bank', 'Elec.', 'Census', 'Mush.']
    cols = {('MST', 1.0): MATLAB[0], ('MST', 4.0): MATLAB[5], ('PrivBayes', 1.0): MATLAB[1], ('PrivBayes', 4.0): MATLAB[2]}
    style()
    fig = plt.figure(figsize=(3.5, 4.3))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 0.95], hspace=0.42)
    ax = fig.add_subplot(gs[0])
    x, wdt, k = np.arange(len(dss)), 0.2, 0
    for s in ('MST', 'PrivBayes'):
        for e in (1.0, 4.0):
            sub = g6[(g6.synth == s) & (g6.eps == e)].set_index('dataset').loc[dss]
            ax.bar(x + (k - 1.5) * wdt, sub.ratio, width=wdt, color=cols[(s, e)], edgecolor='#262626', linewidth=0.4,
                   yerr=[sub.ratio - sub.ci90_lo, sub.ci90_hi - sub.ratio],
                   error_kw=dict(elinewidth=0.6, capsize=1.2, ecolor='#262626'),
                   label=f'{s}, ' + r'$\varepsilon$' + f'={int(e)}', zorder=3)
            k += 1
    ax.set_yscale('log'); ax.axhline(1, color='#262626', lw=0.6)
    ax.set_xticks(x); ax.set_xticklabels(lab)
    fixed_ticks(ax.yaxis, [1, 2, 5, 10, 20, 50])
    ax.set_ylim(0.9, 95); ax.set_ylabel('REGEN / DPDEL-I churn')
    ax.legend(loc='upper left', ncol=2); ax.grid(axis='x', visible=False)
    panel_letter(ax, 'a')
    ax = fig.add_subplot(gs[1])
    im = ax.imshow(p1.values, origin='lower', aspect='auto', cmap='viridis', norm=LogNorm(vmin=1.2, vmax=30))
    for i in range(p1.shape[0]):
        for j in range(p1.shape[1]):
            v = p1.values[i, j]
            ax.text(j, i, f'{v:.2f}' if v < 10 else f'{v:.1f}', ha='center', va='center', fontsize=7,
                    color='white' if v < 8 else 'black')
    ax.set_xticks(range(p1.shape[1])); ax.set_xticklabels([f'{int(c):,}' for c in p1.columns])
    ax.set_yticks(range(p1.shape[0])); ax.set_yticklabels([f'{r:g}' for r in p1.index])
    ax.set_xlabel('Records $n$'); ax.set_ylabel('Tree edges kept')
    ax.grid(False); ax.tick_params(top=False, right=False)
    cb = fig.colorbar(im, ax=ax, fraction=0.06, pad=0.03)
    cb.set_ticks([1.5, 3, 10, 30]); cb.set_ticklabels(['1.5', '3', '10', '30'])
    cb.ax.tick_params(labelsize=7, direction='in'); cb.minorticks_off()
    cb.set_label('REGEN / DPDEL-I churn', fontsize=7)
    panel_letter(ax, 'b')
    fig.savefig(os.path.join(out, 'gain_and_persistence.pdf')); plt.close(fig)


def plot_budget_pareto(FD, out):
    pb = pd.read_csv(os.path.join(FD, 'budget_pareto.csv'))
    order = ['REGEN', 'TREE-IND', 'OURS-1', 'TREE-COUPLE', 'NSR-COUPLE', 'AR-COUPLE', 'OPT-COUPLE', 'STAB-COUPLE']
    dsn = {'adult': 'Adult', 'bank-marketing': 'Bank', 'census-income': 'Census'}
    style()
    fig, axs = plt.subplots(2, 3, figsize=(7.16, 4.0))
    for i, e in enumerate([2, 8]):
        for j, ds in enumerate(['adult', 'bank-marketing', 'census-income']):
            ax = axs[i, j]
            sub = pb[(pb.dataset == ds) & (pb.eps_total == e)].set_index('method')
            for m in order:
                r = sub.loc[m]
                ax.errorbar(r.churn_mean, 1e3 * r.marg_tv_mean,
                            xerr=[[r.churn_mean - r.churn_min], [r.churn_max - r.churn_mean]],
                            yerr=[[1e3 * (r.marg_tv_mean - r.marg_tv_min)], [1e3 * (r.marg_tv_max - r.marg_tv_mean)]],
                            fmt=M[m]['marker'], color=M[m]['color'], ms=5, mew=1.0, elinewidth=0.6, capsize=0,
                            mfc=M[m]['color'] if m not in ('REGEN', 'TREE-IND') else 'none', label=M[m]['label'], zorder=3)
            ax.set_xscale('log')
            ax.set_title(f'{dsn[ds]}, ' + r'$\varepsilon_{\mathrm{tot}}=' + f'{e}$', fontsize=8, pad=3)
            ax.set_xlim(sub.churn_min.min() / 1.6, 1.25)
            ylo, yhi = 1e3 * sub.marg_tv_min.min(), 1e3 * sub.marg_tv_max.max()
            pad = 0.12 * (yhi - ylo)
            ax.set_ylim(ylo - pad, yhi + pad)
            if j == 0:
                ax.set_ylabel(r'Marginal TV ($\times10^{-3}$)')
            if i == 1:
                ax.set_xlabel('Per-update churn')
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=8, fontsize=7, bbox_to_anchor=(0.5, 1.035), handletextpad=0.3, columnspacing=0.8)
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=0.8, w_pad=0.6)
    fig.savefig(os.path.join(out, 'budget_pareto.pdf')); plt.close(fig)


def plot_scalability(FD, out):
    sc = pd.read_csv(os.path.join(FD, 'scale.csv'))
    e1 = sc[sc['sub'] == 'E-1']
    n = np.sort(e1.n.unique())
    get = lambda m, col: e1[e1.method == m].set_index('n').loc[n, col].values
    style()
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.35))
    ax = axs[0]
    ax.plot(n, n, color='#555555', ls='--', lw=0.8, label='All rows ($N$)')
    for m in ['REGEN', 'OURS-1', 'STAB-COUPLE']:
        ax.plot(n, get(m, 'rows_changed_mean'), color=M[m]['color'], marker=M[m]['marker'], ms=4, lw=1.1,
                label=M[m]['label'], mfc='none' if m == 'REGEN' else M[m]['color'])
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('Records $n$'); ax.set_ylabel('Rows changed per update')
    ax.set_ylim(1e3, 5e6); ax.legend(loc='upper left'); panel_letter(ax, 'a', dx=-0.26)
    ax = axs[1]
    for y, lab, col, mk in [(get('OURS-1', 'update_total_s'), 'Coupled update (total)', (.635, .078, .184), 's'),
                            (get('OURS-1', 'fit_s'), 'Model fit', (0, .447, .741), 'o'),
                            (get('OURS-1', 'couple_s'), 'Coupling', (.85, .325, .098), '^'),
                            (get('REGEN', 'sample_s'), 'Fresh sample (REGEN)', (0, 0, 0), 'x'),
                            (get('OURS-1', 'count_full_s'), 'Full recount', (.466, .674, .188), 'd')]:
        ax.plot(n, y, color=col, marker=mk, ms=4, lw=1.1, label=lab, mfc='none' if mk in ('s', 'o', '^', 'd') else None)
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_ylim(3e-6, 60)
    ax.yaxis.set_major_locator(FixedLocator([1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10]))
    ax.set_xlabel('Records $n$'); ax.set_ylabel('Seconds per update')
    ax.legend(loc='lower right'); panel_letter(ax, 'b', dx=-0.26)
    ax = axs[2]
    ax.plot(n, get('OURS-1', 'full_kb'), color='#555555', ls='--', lw=0.9, marker='.', label='Full release')
    for m in ['REGEN', 'OURS-1', 'STAB-COUPLE']:
        ax.plot(n, get(m, 'delta_kb'), color=M[m]['color'], marker=M[m]['marker'], ms=4, lw=1.1,
                label=M[m]['label'] + ' delta', mfc='none' if m == 'REGEN' else M[m]['color'])
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_ylim(10, 6e4)
    ax.set_xlabel('Records $n$'); ax.set_ylabel('Published KB per update (gzip)')
    ax.legend(loc='upper left'); panel_letter(ax, 'c', dx=-0.26)
    for ax in axs:
        ax.xaxis.set_major_locator(FixedLocator([5e4, 1e5, 2.5e5, 5e5, 1e6, 2e6]))
        ax.xaxis.set_major_formatter(FixedFormatter(['50k', '100k', '250k', '500k', '1M', '2M']))
        ax.xaxis.set_minor_locator(NullLocator())
    fig.tight_layout(w_pad=0.8)
    fig.savefig(os.path.join(out, 'scalability.pdf')); plt.close(fig)


def plot_law_and_horizon(FD, out):
    cp = pd.read_csv(os.path.join(FD, 'churn_vs_pred.csv'))
    rows = []
    for (ds, e), g in cp.groupby(['dataset', 'eps_total']):
        s = g.set_index('method')
        for m in s.index:
            rows.append(dict(method=m, eps=e, pred_rel=s.loc[m, 'pred_disp'] / s.loc['STAB-COUPLE', 'pred_disp'],
                             meas_rel=s.loc[m, 'churn_mean'] / s.loc['STAB-COUPLE', 'churn_mean']))
    R = pd.DataFrame(rows)
    pr = pd.read_csv(os.path.join(FD, 'k30_profile.csv'))
    three = pr[pr.method.isin(['AR-COUPLE', 'OPT-COUPLE', 'STAB-COUPLE'])]
    slope = (three.update_churn_mean * three.pred_disp_t).sum() / (three.pred_disp_t ** 2).sum()
    regen30 = pr[pr.method == 'REGEN'].update_churn_mean.mean()
    ours30 = pr[pr.method == 'OURS-1'].update_churn_mean.mean()
    coupled = ['OURS-1', 'TREE-COUPLE', 'NSR-COUPLE', 'AR-COUPLE', 'OPT-COUPLE']
    style()
    fig, axs = plt.subplots(2, 1, figsize=(3.5, 4.6))
    ax = axs[0]
    xx = np.array([0.95, 4.6]); ax.plot(xx, xx, color='#555555', lw=0.8, ls='--', zorder=1, label='$y=x$')
    ax.plot([1], [1], linestyle='none', marker='s', color=M['STAB-COUPLE']['color'], ms=5, label='DPDEL-STAB (ref.)', zorder=3)
    for m in coupled:
        for e, filled in ((2, False), (8, True)):
            s = R[(R.method == m) & (R.eps == e)]
            ax.plot(s.pred_rel, s.meas_rel, linestyle='none', marker=M[m]['marker'], color=M[m]['color'], ms=5, mew=1.0,
                    mfc=M[m]['color'] if filled else 'white', label=M[m]['label'] if e == 8 else None, zorder=3)
    ax.set_xscale('log'); ax.set_yscale('log')
    fixed_ticks(ax.xaxis, [1, 1.2, 1.5, 2, 3, 4]); fixed_ticks(ax.yaxis, [1, 1.2, 1.5, 2, 3, 4])
    ax.set_xlim(0.95, 4.6); ax.set_ylim(0.95, 4.6)
    ax.set_xlabel('Predicted displacement, relative to DPDEL-STAB'); ax.set_ylabel('Measured churn, relative')
    ax.legend(loc='upper left')
    ax.text(0.97, 0.05, r'open: $\varepsilon_{\mathrm{tot}}{=}2$; filled: $\varepsilon_{\mathrm{tot}}{=}8$',
            transform=ax.transAxes, ha='right', va='bottom', fontsize=7)
    panel_letter(ax, 'a')
    ax = axs[1]
    for m in ['AR-COUPLE', 'OPT-COUPLE', 'STAB-COUPLE']:
        s = pr[pr.method == m].sort_values('t')
        ax.fill_between(s.t, s.update_churn_min, s.update_churn_max, color=M[m]['color'], alpha=0.18, lw=0)
        ax.plot(s.t, s.update_churn_mean, color=M[m]['color'], lw=1.2, marker=M[m]['marker'], ms=3, markevery=3, label=M[m]['label'])
        ax.plot(s.t, slope * s.pred_disp_t, color=M[m]['color'], lw=0.9, ls='--')
    ax.set_xlim(0.5, 30.5); ax.set_ylim(0.0, 0.045)
    ax.set_xlabel(r'Update $t$ (Bank, $K=30$, $\varepsilon_{\mathrm{tot}}=8$)'); ax.set_ylabel('Per-update churn')
    ax.legend(loc='upper left', ncol=3)
    ax.text(0.98, 0.04, f'off scale: REGEN {regen30:.2f}, DPDEL-I {ours30:.2f}\ndashed: predicted displacement (scaled)',
            transform=ax.transAxes, ha='right', va='bottom', fontsize=7)
    panel_letter(ax, 'b')
    fig.tight_layout(h_pad=0.7)
    fig.savefig(os.path.join(out, 'law_and_horizon.pdf')); plt.close(fig)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Draw the result figures from the figure-data CSV files.')
    ap.add_argument('--data', default=os.path.join('results', 'figure_data'))
    ap.add_argument('--out', default=os.path.join('results', 'figures'))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for f in (plot_noise_designs, plot_gain_and_persistence, plot_budget_pareto, plot_scalability,
              plot_law_and_horizon):
        f(a.data, a.out)
        print('wrote', f.__name__)
