import os, sys; sys.path.insert(0, os.path.expanduser('~/.claude/skills/plot-style/scripts'))
import numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, figkit as fk
from scipy.stats import spearmanr
from layout_check import check_layout, report, geometry

rng = np.random.default_rng(1)
S, T, W = 10, 2500, 400                    # seeds, episodes, warmup
ep = np.arange(T)
COND = {'Co-training': (fk.CYCLE[0], 450, 500), 'Pre-training only': (fk.CYCLE[1], 330, 800),
        'Unregularized': (fk.CYCLE[2], 260, 1100)}
curves = {}
for k, (c, top, tau) in COND.items():
    seed_top = top + 25 * rng.standard_normal((S, 1))
    x = np.clip(ep - W, 0, None)
    curves[k] = seed_top * (1 - np.exp(-x / tau)) + 20 + 25 * rng.standard_normal((S, T))
def smooth(X, w=50):
    return fk.smooth_edge(X, w)
final = {k: v[:, -250:].mean(1) for k, v in curves.items()}

# firing rate over training (Hz)
fr = {'Co-training': 15 + 30 * np.exp(-ep / 150),
      'Pre-training only': np.where(ep < W, 15 + 30 * np.exp(-ep / 150), 15 + 20 * (1 - np.exp(-(ep - W) / 600))),
      'Unregularized': 45 + 10 * (1 - np.exp(-ep / 800))}
fr = {k: v + 1.5 * rng.standard_normal((S, T)) for k, v in fr.items()}

# raster: 40 neurons x 1 s at 1 ms
n, dur = 40, 1000
rate = rng.lognormal(np.log(12), 0.7, n)
mod = 1 + 0.6 * np.sin(2 * np.pi * np.arange(dur) / 1000 * 4)
spk = rng.random((n, dur)) < (rate[:, None] * mod / 1000)
order = np.argsort(rate)

# plane: AUC over c_homeo x f_target
ch = np.logspace(-2, 2, 9); ft = np.linspace(2, 30, 8)
CH, FT = np.meshgrid(np.log10(ch), ft)
auc = np.exp(-((CH - 0.3) ** 2) / 1.2 - ((FT - 10) ** 2) / 120) + 0.05 * rng.standard_normal(CH.shape)
auc = (auc - auc.min()) / (auc.max() - auc.min())

# scatter: AUC vs achieved FR over 200 runs
afr = rng.lognormal(np.log(12), 0.6, 200)
sauc = np.exp(-(np.log(afr / 10)) ** 2 / 0.6) + 0.12 * rng.standard_normal(200)

# ISI distribution per condition
isi = {'Co-training': rng.gamma(2.5, 25, 4000), 'Unregularized': rng.gamma(0.8, 30, 4000) + 3}

# paired Δ return over training blocks
blocks = np.arange(1, 6)
D = curves['Co-training'][:, W:].reshape(S, 5, -1).mean(2) - curves['Unregularized'][:, W:].reshape(S, 5, -1).mean(2)

def build():
    with fk.style():
        fig = plt.figure(figsize=(7.2, 3.55))
        gs = fig.add_gridspec(2, 1, hspace=0.75, left=0.08, right=0.97, top=0.88, bottom=0.12)
        r1 = gs[0].subgridspec(1, 4, wspace=0.8, width_ratios=[1, 1, 1, 1.5])
        r2 = gs[1].subgridspec(1, 4, wspace=0.8)
        aA, aC, aD = fig.add_subplot(r1[0]), fig.add_subplot(r1[1]), fig.add_subplot(r1[3])
        aB_dummy = fig.add_subplot(r1[2]); aB_dummy.remove()
        aE, aF, aG, aH = [fig.add_subplot(r2[i]) for i in range(4)]

        # A learning curves
        fk.phase_band(aA, 0, W, 'Warm-up', y=0.6)
        for k, (c, *_ ) in COND.items():
            fk.band(aA, ep, smooth(curves[k]), c)
        aA.set_xlabel('Episode'); aA.set_ylabel('Return'); aA.set_ylim(0, 520)
        aA.set_yticks([0, 250, 500]); fk.kfmt(aA, 'x', [0, 1250, 2500])
        # C firing rate
        for k, (c, *_ ) in COND.items():
            fk.band(aC, ep, fr[k], c)
        fk.ref_line(aC, 15)
        aC.text(0.98, 12, 'Target', transform=aC.get_yaxis_transform(), ha='right', va='top', fontsize=fk.NOTE_FS, color=fk.REF_GREY)
        aC.set_xlabel('Episode'); aC.set_ylabel('Firing rate (Hz)'); aC.set_ylim(0, 60)
        aC.set_yticks([0, 30, 60]); fk.kfmt(aC, 'x', [0, 1250, 2500])
        # D raster
        for i, j in enumerate(order):
            t = np.nonzero(spk[j])[0]
            aD.vlines(t, i + 0.1, i + 0.9, color='k', lw=0.5)
        aD.set_xlim(0, dur); aD.set_ylim(0, n); fk.despine(aD, bottom=True)
        aD.set_ylabel('Neuron'); aD.set_yticks([0, 40])
        # E plane
        im = aE.imshow(auc, origin='lower', cmap='viridis', aspect='auto',
                       extent=[-2.25, 2.25, ft[0] - 2, ft[-1] + 2])
        aE.set_xticks([-2, 0, 2], ['0.01', '1', '100']); aE.set_yticks([5, 15, 25])
        aE.set_xlabel('Homeostatic gain'); aE.set_ylabel('Target rate (Hz)')
        # F scatter
        aF.scatter(afr, sauc, s=5, color='0.35', lw=0, alpha=0.7)
        aF.set_xscale('log'); aF.set_xticks([3, 10, 30], ['3', '10', '30'])
        aF.minorticks_off(); aF.set_xlabel('Firing rate (Hz)'); aF.set_ylabel('AUC (norm.)')
        aF.set_yticks([0, 0.5, 1]); aF.set_ylabel('AUC (norm.)', labelpad=2)
        # G ISI
        bins = np.logspace(0, 3, 40)
        for k in isi:
            aG.hist(isi[k], bins, weights=np.full(len(isi[k]), 1 / len(isi[k])), histtype='step', color=COND[k][0], lw=1.1)
        aG.set_xscale('log'); aG.set_xticks([1, 10, 100, 1000], ['1', '10', '100', '1k'])
        aG.minorticks_off(); aG.set_yticks([0, 0.1, 0.2])
        aG.set_xlabel('ISI (ms)'); aG.set_ylabel('Fraction')
        # H paired delta
        d, p = fk.paired_delta(aH, blocks, D, ylabel='Δ return')
        aH.set_xlabel('Training block'); aH.set_xticks([1, 3, 5])
        for a in (aA, aC, aE, aF, aG, aH): fk.despine(a)

        fig.canvas.draw()
        fw, fh = fig.get_size_inches()
        y1, y2, h = 2.05 / fh, 0.42 / fh, 1.05 / fh
        def put(a, x, w=1.05, y=y1): a.set_position([x / fw, y, w / fw, h])
        put(aA, 0.62); put(aC, 3.05); put(aD, 4.75, 2.25)
        put(aE, 0.62, y=y2); put(aF, 2.85, y=y2); put(aG, 4.45, y=y2); put(aH, 6.0, y=y2)
        aB = fk.attach_strip(fig, aA, width_in=0.45, gap_in=0.15)
        ks = list(COND)
        for i, k in enumerate(ks):
            aB.scatter(i + 0.08 * rng.standard_normal(S), final[k], s=7, color=COND[k][0], lw=0)
            aB.errorbar(i, final[k].mean(), final[k].std(ddof=1) / np.sqrt(S), color='k',
                        marker='_', ms=8, capsize=0, lw=1)
        aB.set_xlim(-0.6, 2.6); aB.set_xticks([]); aB.spines['bottom'].set_visible(False)
        aB.text(1, 1.0, 'Final', transform=aB.get_xaxis_transform(), ha='center', va='bottom',
                fontsize=fk.NOTE_FS, color=fk.REF_GREY)
        cb = fk.cbar_right(fig, aE, im, 'AUC', ticks=[0, 1])
        r, inv = fk._rend(fig)
        cx1 = cb.ax.get_tightbbox(r).transformed(inv).x1
        tw = sum(a.get_tightbbox(r).transformed(inv).width for a in (aF, aG, aH))
        g = (0.99 - cx1 - tw) / 3
        fk.distribute(fig, [aF, aG, aH], cx1 + g, 0.99)
        fk.scale_bar(aD, 200, '200 ms', y=-0.08)
        fk.legend_above(fig, [aA, aB, aC], fk.line_handles([v[0] for v in COND.values()]), ks)
        fk.letters(fig, [(aA, 'A'), (aC, 'B'), (aD, 'C'),
                         (aE, 'D'), (aF, 'E'), (aG, 'F'), (aH, 'G')])
        return fig, p, d

fig, p, d = build()
print(f'H: Δreturn co-train - unreg = {d.mean():.1f} ± {d.std(ddof=1)/np.sqrt(S):.1f}, Wilcoxon p = {p:.3g}, n = {S}')
print('B final:', {k: round(v.mean(), 1) for k, v in final.items()})
print('F spearman (|log FR/10|, AUC):', spearmanr(np.abs(np.log(afr/10)), sauc))
report(check_layout(fig)); geometry(fig)
out = fk.save(fig, os.path.join(sys.argv[1] if len(sys.argv) > 1 else 'plot_style_examples', 'demo'))
print(out)
