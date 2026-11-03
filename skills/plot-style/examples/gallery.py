"""plot-style gallery on fake data: distributions/categorical, relations/matrices, single-column example."""
import os, sys; sys.path.insert(0, os.path.expanduser('~/.claude/skills/plot-style/scripts'))
import numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, figkit as fk
from matplotlib.colors import TwoSlopeNorm
from scipy import stats
from layout_check import check_layout, report

OUT = sys.argv[1] if len(sys.argv) > 1 else 'plot_style_examples'
rng = np.random.default_rng(7)
C = fk.CYCLE
GROUPS = ['Ctrl', 'Low', 'High']


place_grid = fk.grid


def finish(fig, rows, name, ignore=()):
    fk.letters(fig, [(a, chr(65 + k)) for k, a in enumerate([a for r in rows for a in r])])
    print(f'--- {name}'); report(check_layout(fig, ignore=ignore))
    print(fk.save(fig, os.path.join(OUT, name)))


# ============================================================ 1. distributions / categorical
def fig_dist():
    data = [rng.normal(m, s, 12) for m, s in [(10, 2), (13, 2.5), (17, 3)]]
    fig = plt.figure(figsize=(7.2, 3.3))
    ax = [fig.add_subplot(2, 4, k + 1) for k in range(8)]

    # A bar + points (honest small n)
    fk.bars_points(ax[0], data, C[:3], GROUPS, ylabel='Firing rate (Hz)')
    t = stats.ttest_ind(data[0], data[2]); print('A t-test Ctrl vs High p =', f'{t.pvalue:.2g}')
    ymax = max(d.max() for d in data)
    ax[0].plot([0, 0, 2, 2], [ymax + 1, ymax + 1.8, ymax + 1.8, ymax + 1], color='k', lw=0.7)
    ax[0].text(1, ymax + 1.9, '***' if t.pvalue < 1e-3 else f'p={t.pvalue:.2g}', ha='center', va='bottom', fontsize=fk.NOTE_FS)
    ax[0].set_ylim(0, ymax + 4.5); ax[0].set_yticks([0, 10, 20])

    # B grouped bars, mean ± SEM
    envs = ['Cart', 'Pong', 'Grid']; w = 0.38
    m1, m2 = np.array([0.8, 0.55, 0.7]), np.array([0.6, 0.5, 0.4])
    e1, e2 = rng.uniform(0.03, 0.06, 3), rng.uniform(0.03, 0.06, 3)
    x = np.arange(3)
    ax[1].bar(x - w / 2, m1, w, yerr=e1, color=C[0], error_kw=dict(lw=0.8, capsize=1.5), label='Reg.')
    ax[1].bar(x + w / 2, m2, w, yerr=e2, color=C[1], error_kw=dict(lw=0.8, capsize=1.5), label='Unreg.')
    ax[1].set_xticks(x, envs); ax[1].set_ylabel('AUC'); ax[1].set_yticks([0, 0.5, 1]); ax[1].set_ylim(0, 1.05)
    ax[1].legend(loc='upper right', frameon=False, fontsize=8, handlelength=0.8, borderpad=0, borderaxespad=0.1)

    # C box plot
    bp = ax[2].boxplot(data, widths=0.5, patch_artist=True, showfliers=False,
                       medianprops=dict(color='k', lw=1), whiskerprops=dict(lw=0.8), capprops=dict(lw=0.8),
                       boxprops=dict(lw=0.8))
    for b, c in zip(bp['boxes'], C): b.set_facecolor(c); b.set_alpha(0.45)
    for k, d in enumerate(data):
        ax[2].scatter(k + 1 + 0.07 * rng.standard_normal(len(d)), d, s=5, color=C[k], lw=0, zorder=3)
    ax[2].set_xticks([1, 2, 3], GROUPS); ax[2].set_ylabel('ISI CV'); ax[2].set_yticks([5, 15, 25])

    # D violin
    big = [rng.lognormal(np.log(m), 0.35, 300) for m in (8, 12, 18)]
    vp = ax[3].violinplot(big, showextrema=False, widths=0.75)
    for b, c in zip(vp['bodies'], C): b.set_facecolor(c); b.set_alpha(0.5); b.set_edgecolor('none')
    for k, d in enumerate(big):
        q1, q2, q3 = np.percentile(d, [25, 50, 75])
        ax[3].vlines(k + 1, q1, q3, color='k', lw=1.6); ax[3].scatter(k + 1, q2, s=8, color='w', zorder=3, lw=0)
    ax[3].set_xticks([1, 2, 3], GROUPS); ax[3].set_ylabel('Firing rate (Hz)'); ax[3].set_yticks([0, 20, 40])

    # E overlaid histograms
    bins = np.linspace(-4, 6, 35)
    for k, (mu, c) in enumerate([(0, C[0]), (2, C[1])]):
        ax[4].hist(rng.normal(mu, 1.1, 2000), bins, color=c, alpha=0.35, lw=0, density=True)
        ax[4].hist(rng.normal(mu, 1.1, 2000), bins, color=c, histtype='step', lw=0.9, density=True)
    ax[4].set_xlabel('Δ weight (a.u.)'); ax[4].set_ylabel('Density'); ax[4].set_yticks([0, 0.2, 0.4])

    # F ECDF
    for k, d in enumerate(big):
        s = np.sort(d); ax[5].step(s, np.arange(1, len(s) + 1) / len(s), color=C[k], lw=1.1, where='post')
    ax[5].set_xscale('log'); ax[5].set_xticks([3, 10, 30], ['3', '10', '30']); ax[5].minorticks_off()
    ax[5].set_xlabel('Firing rate (Hz)'); ax[5].set_ylabel('Cumulative frac.'); ax[5].set_yticks([0, 0.5, 1])
    ks = stats.ks_2samp(big[0], big[2]); print('F KS Ctrl vs High p =', f'{ks.pvalue:.2g}')

    # G stacked bars (class fractions)
    cls = np.array([[0.5, 0.3, 0.2], [0.35, 0.4, 0.25], [0.2, 0.35, 0.45]])
    names = ['Pure', 'Lin.', 'Nonlin.']; cols = ['0.8', C[4], C[3]]; bot = np.zeros(3)
    yy = np.arange(3)[::-1]
    for j in range(3):
        ax[6].barh(yy, cls[:, j], 0.65, left=bot, color=cols[j], lw=0); bot += cls[:, j]
    for j, (nm, c) in enumerate(zip(names, ['0.45', C[4], C[3]])):
        ax[6].text([0.0, 0.42, 1.02][j], 2.45, nm, ha=['left', 'center', 'right'][j], va='bottom', fontsize=7.5, color=c)
    ax[6].set_yticks(yy, GROUPS); ax[6].set_xlabel('Fraction'); ax[6].set_xticks([0, 0.5, 1])
    ax[6].set_ylim(-0.5, 3.0); ax[6].spines['left'].set_bounds(-0.5, 2.5); ax[6].tick_params(axis='y', length=0)

    # H Cleveland dot plot (horizontal, CI)
    labs = ['Rate', 'CV', 'CV2', 'PR', 'LFP']; eff = np.array([0.62, 0.15, -0.05, 0.4, 0.28])
    ci = rng.uniform(0.08, 0.16, 5); y = np.arange(5)[::-1]
    ax[7].errorbar(eff, y, xerr=ci, fmt='o', color='k', ms=3, lw=0.8, capsize=0)
    ax[7].axvline(0, color=fk.REF_GREY, lw=0.6, ls=':')
    ax[7].set_yticks(y, labs); ax[7].set_xlabel('Spearman ρ'); ax[7].set_xticks([0, 0.5]); ax[7].set_xlim(-0.3, 0.85)

    for a in ax: fk.despine(a)
    rows = [ax[:4], ax[4:]]
    place_grid(fig, rows, side=1.05)
    finish(fig, rows, 'gallery_distributions')


# ============================================================ 2. relations / matrices / curves
def fig_rel():
    fig = plt.figure(figsize=(7.2, 3.15))
    ax = [fig.add_subplot(2, 4, k + 1) for k in range(8)]

    # A scatter + regression with 95% CI
    x = rng.uniform(0, 1, 60); y = 0.8 * x + 0.15 * rng.standard_normal(60)
    ax[0].scatter(x, y, s=7, color=C[0], lw=0, alpha=0.8)
    lr = stats.linregress(x, y); xx = np.linspace(0, 1, 50)
    res = y - (lr.intercept + lr.slope * x); sres = np.sqrt((res ** 2).sum() / (len(x) - 2))
    se = sres * np.sqrt(1 / len(x) + (xx - x.mean()) ** 2 / ((x - x.mean()) ** 2).sum())
    yy = lr.intercept + lr.slope * xx
    ax[0].fill_between(xx, yy - 1.96 * se, yy + 1.96 * se, color='k', alpha=0.12, lw=0)
    ax[0].plot(xx, yy, color='k', lw=1)
    ax[0].text(0.04, 0.96, f'r = {lr.rvalue:.2f}', transform=ax[0].transAxes, va='top', fontsize=fk.NOTE_FS)
    ax[0].set_xlabel('Decoding R²'); ax[0].set_ylabel('AUC'); ax[0].set_xticks([0, 0.5, 1]); ax[0].set_yticks([0, 0.5, 1])
    print(f'A r = {lr.rvalue:.2f}, p = {lr.pvalue:.2g}, n = 60')

    # B scatter coloured by third variable
    fr = rng.lognormal(np.log(10), 0.6, 150); cv = 0.6 + 0.3 * rng.standard_normal(150) + 0.01 * fr
    auc = np.exp(-np.log(fr / 10) ** 2 / 0.5)
    sc = ax[1].scatter(fr, cv, c=auc, s=7, cmap='viridis', lw=0, vmin=0, vmax=1)
    ax[1].set_xscale('log'); ax[1].set_xticks([3, 10, 30], ['3', '10', '30']); ax[1].minorticks_off()
    ax[1].set_xlabel('Firing rate (Hz)'); ax[1].set_ylabel('ISI CV'); ax[1].set_yticks([0, 0.5, 1, 1.5])

    # C 2-D density (KDE contours)
    xy = rng.multivariate_normal([0, 0], [[1, 0.7], [0.7, 1]], 800)
    g = np.linspace(-3.5, 3.5, 80); X, Y = np.meshgrid(g, g)
    Z = stats.gaussian_kde(xy.T)(np.vstack([X.ravel(), Y.ravel()])).reshape(X.shape)
    ax[2].contourf(X, Y, Z, levels=6, cmap='Blues'); ax[2].contour(X, Y, Z, levels=6, colors='k', linewidths=0.3)
    ax[2].set_xlabel('PC 1'); ax[2].set_ylabel('PC 2'); ax[2].set_xticks([-3, 0, 3]); ax[2].set_yticks([-3, 0, 3])
    
    # D correlation matrix (diverging, square cells, lower triangle)
    labs = ['FR', 'CV', 'CV2', 'PR', 'AUC']
    M = np.corrcoef(rng.multivariate_normal(np.zeros(5), np.array(
        [[1, .5, .3, .6, .4], [.5, 1, .7, .2, -.1], [.3, .7, 1, .1, -.2], [.6, .2, .1, 1, .5], [.4, -.1, -.2, .5, 1]]), 300).T)
    Mm = np.where(np.tril(np.ones_like(M), -1) > 0, M, np.nan)[1:, :4]
    im = ax[3].imshow(Mm, cmap='RdBu_r', norm=TwoSlopeNorm(0, -1, 1))
    for i in range(4):
        for j in range(i + 1):
            v = Mm[i, j]
            ax[3].text(j, i, f'{v:.1f}'.replace('0.', '.'), ha='center', va='center', fontsize=6.5,
                       color='w' if abs(v) > 0.55 else 'k')
    ax[3].set_xticks(range(4), labs[:4], rotation=90); ax[3].set_yticks(range(4), labs[1:])
    ax[3].tick_params(length=0); [s.set_visible(False) for s in ax[3].spines.values()]

    # E sequential heatmap (time x neuron, sorted by peak)
    t = np.linspace(0, 1, 60); pk = np.sort(rng.uniform(0, 1, 30))
    H = np.exp(-(t[None] - pk[:, None]) ** 2 / 0.01) + 0.1 * rng.random((30, 60)); H /= H.max()
    im2 = ax[4].imshow(H, aspect='auto', cmap='magma', extent=[0, 1, 30, 0], interpolation='nearest', vmin=0, vmax=1)
    ax[4].set_xlabel('Time (s)'); ax[4].set_ylabel('Neuron'); ax[4].set_xticks([0, 0.5, 1]); ax[4].set_yticks([1, 30])

    # F confusion matrix
    cm = np.array([[45, 4, 1], [6, 38, 6], [2, 5, 43]]) / 50
    ax[5].imshow(cm, cmap='Blues', vmin=0, vmax=1)
    for i in range(3):
        for j in range(3):
            ax[5].text(j, i, f'{cm[i, j]:.2f}'.lstrip('0'), ha='center', va='center', fontsize=7,
                       color='w' if cm[i, j] > 0.5 else 'k')
    acts = ['L', 'R', 'F']
    ax[5].set_xticks(range(3), acts); ax[5].set_yticks(range(3), acts)
    ax[5].set_xlabel('Decoded'); ax[5].set_ylabel('True action'); ax[5].tick_params(length=0)
    [s.set_visible(False) for s in ax[5].spines.values()]

    # G log-log PSD with 1/f fits
    f = np.logspace(0, 2.3, 120)
    for k, chi in enumerate([1.0, 2.0]):
        P = f ** -chi * np.exp(0.15 * rng.standard_normal(len(f)))
        ax[6].loglog(f, P, color=C[k], lw=0.9)
        ax[6].loglog(f, f ** -chi * 1.0, color=C[k], lw=0.6, ls='--')
        ax[6].text(0.04, 0.04 + 0.13 * k, f'χ = {chi:g}', color=C[k], transform=ax[6].transAxes, ha='left', va='bottom', fontsize=8)
    ax[6].set_xlabel('Frequency (Hz)'); ax[6].set_ylabel('Power (a.u.)'); ax[6].minorticks_off()
    ax[6].set_xticks([1, 10, 100], ['1', '10', '100']); ax[6].set_yticks([1e-4, 1e-2, 1])

    # H dose–response line, mean ± SEM, direct labels
    n = np.array([0, 5, 10, 20, 50, 100, 200])
    for k, (nm, k50) in enumerate([('Readout', 15), ('Random', 60)]):
        Y = 1 / (1 + (n / k50) ** 1.5) + 0.04 * rng.standard_normal((8, len(n)))
        mu, se_, _ = fk.mean_sem(Y)
        ax[7].errorbar(n + 1, mu, se_, color=C[k + 1], marker='o', ms=2.5, lw=1, capsize=0, elinewidth=0.8)
    ax[7].set_xscale('log'); ax[7].minorticks_off(); ax[7].set_xticks([1, 11, 101], ['0', '10', '100'])
    ax[7].set_xlabel('# perturbed'); ax[7].set_ylabel('Norm. return'); ax[7].set_yticks([0, 0.5, 1])
    ax[7].text(0.03, 0.03, 'Readout', color=C[1], transform=ax[7].transAxes, ha='left', va='bottom', fontsize=8)
    ax[7].text(0.03, 0.16, 'Random', color=C[2], transform=ax[7].transAxes, ha='left', va='bottom', fontsize=8)

    for a in ax: fk.despine(a)
    rows = [ax[:4], [ax[6], ax[4], ax[5], ax[7]]]       # colourbar panels share columns 1 and 3
    place_grid(fig, rows, side=0.86, cbars={(0, 1): (sc, 'AUC', [0, 1]), (0, 3): (im, 'r', [-1, 0, 1]),
                                           (1, 1): (im2, 'Rate', [0, 1])})
    finish(fig, rows, 'gallery_relations')


# ============================================================ 3. single-column example figure
def fig_single():
    S, T = 8, 300; ep = np.arange(T)
    fig = plt.figure(figsize=(3.5, 3.1))
    ax = [fig.add_subplot(2, 2, k + 1) for k in range(4)]
    conds = {'5 Hz': (C[0], 0.9, 40), '20 Hz': (C[1], 0.7, 80), 'Unreg.': (C[2], 0.5, 120)}
    for k, (nm, (c, top, tau)) in enumerate(conds.items()):
        X = top * (1 - np.exp(-ep / tau)) + 0.05 * rng.standard_normal((S, T))
        X = np.array([np.convolve(np.pad(r, 7, mode='edge'), np.ones(15) / 15, 'valid') for r in X])
        fk.band(ax[0], ep, X, c)
        ax[0].text(T * 1.02, X[:, -1].mean(), nm, color=c, fontsize=8, va='center')
    ax[0].set_xlabel('Episode'); ax[0].set_ylabel('Success'); ax[0].set_yticks([0, 0.5, 1]); ax[0].set_xticks([0, 300])
    vals = [rng.normal(v, 0.06, S) for v in (0.85, 0.68, 0.48)]
    fk.bars_points(ax[1], vals, C[:3], ['5', '20', 'None'], ylabel='Final success')
    ax[1].set_yticks([0, 0.5, 1]); ax[1].set_xlabel('Target (Hz)')
    G = np.exp(-((np.arange(6)[:, None] - 2) ** 2 + (np.arange(6)[None] - 3) ** 2) / 6) + 0.05 * rng.random((6, 6))
    im = ax[2].imshow(G / G.max(), origin='lower', cmap='viridis', vmin=0, vmax=1)
    ax[2].set_xticks([0, 5], ['0.01', '100']); ax[2].set_yticks([0, 5], ['2', '30'])
    ax[2].set_xlabel('Gain'); ax[2].set_ylabel('Target (Hz)')
    x = rng.lognormal(np.log(10), 0.5, 80); y = np.exp(-np.log(x / 10) ** 2 / 0.4) + 0.1 * rng.standard_normal(80)
    ax[3].scatter(x, y, s=5, color='0.35', lw=0); ax[3].set_xscale('log'); ax[3].minorticks_off()
    ax[3].set_xticks([3, 10, 30], ['3', '10', '30']); ax[3].set_xlabel('Rate (Hz)'); ax[3].set_ylabel('AUC')
    ax[3].set_yticks([0, 0.5, 1])
    for a in ax: fk.despine(a)
    rows = [ax[:2], ax[2:]]
    place_grid(fig, rows, side=0.88, vgap_in=0.6, cbars={(1, 0): (im, 'AUC', [0, 1])})
    finish(fig, rows, 'example_single_column')


if __name__ == '__main__':
    with fk.style():
        fig_dist(); fig_rel(); fig_single()
