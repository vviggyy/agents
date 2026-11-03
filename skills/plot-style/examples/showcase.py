"""plot-style showcase on fake data: theta-gamma network, 3-D latent, PAC, ridgeline, phase portrait, joint, clustered corr, circular graph."""
import os, sys; sys.path.insert(0, os.path.expanduser('~/.claude/skills/plot-style/scripts'))
import numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, figkit as fk
from matplotlib.patches import PathPatch
from matplotlib.path import Path
from matplotlib.colors import TwoSlopeNorm
from mpl_toolkits.mplot3d.art3d import Line3DCollection
from scipy import signal, stats
from scipy.cluster import hierarchy as sch
from scipy.ndimage import gaussian_filter1d
from layout_check import check_layout, report

OUT = sys.argv[1] if len(sys.argv) > 1 else 'plot_style_examples'
rng = np.random.default_rng(3)
E_COL, I_COL = fk.OKABE['blue'], fk.OKABE['vermillion']
ASM = [fk.OKABE['blue'], fk.OKABE['orange'], fk.OKABE['green']]
FW, FH = 7.2, 6.95


ax_in = fk.ax_in


# ------------------------------------------------------------------ data
fs, T = 1000, 2.0
t = np.arange(0, T, 1 / fs)
phi = 2 * np.pi * np.cumsum(8 + 0.6 * gaussian_filter1d(rng.standard_normal(len(t)), 80)) / fs
gamp = ((1 + np.cos(phi)) / 2) ** 2 * (0.6 + 0.8 * gaussian_filter1d(rng.random(len(t)), 30))
gam = gamp * np.cos(2 * np.pi * 62 * t + 0.3 * np.cumsum(rng.standard_normal(len(t))) / 30)
pink = np.cumsum(rng.standard_normal(len(t))); pink = signal.detrend(pink) / pink.std()
lfp = np.cos(phi) + 0.55 * gam + 0.08 * pink + 0.05 * rng.standard_normal(len(t))
nE, nI = 64, 16
pref = np.r_[rng.vonmises(np.pi * 0.15, 3, nE), rng.vonmises(0, 8, nI)]
r0 = np.r_[rng.lognormal(np.log(7), 0.5, nE), rng.lognormal(np.log(18), 0.3, nI)]
kap = np.r_[np.full(nE, 1.2), np.full(nI, 0.8)]
rate = r0[:, None] * np.exp(kap[:, None] * (np.cos(phi[None] - pref[:, None]) - 1)) * 2.2
rate[nE:] *= 0.4 + 1.6 * gamp[None]
spk = rng.random(rate.shape) < rate / fs
order = np.r_[np.argsort(np.mod(pref[:nE], 2 * np.pi)), nE + np.argsort(np.mod(pref[nE:], 2 * np.pi))]
pop = gaussian_filter1d(spk.sum(0) * fs / (nE + nI), 5)
sphase = [np.mod(phi[np.nonzero(spk[i])[0]], 2 * np.pi) for i in range(nE + nI)]
phE, phI = np.concatenate(sphase[:nE]), np.concatenate(sphase[nE:])
mvl = lambda p: np.abs(np.exp(1j * p).mean())

# Lorenz latent
def lorenz(n=9000, dt=0.004):
    x = np.array([1., 1., 20.]); X = np.empty((n, 3))
    for k in range(n):
        dx = np.array([10 * (x[1] - x[0]), x[0] * (28 - x[2]) - x[1], x[0] * x[1] - 8 / 3 * x[2]])
        x = x + dt * dx; X[k] = x
    return X[1500:]
Z = lorenz(); Z = (Z - Z.mean(0)) / Z.std(0)

# PAC comodulogram
fp, fa = np.arange(2, 15, 0.5), np.arange(20, 122, 4)
FP, FA = np.meshgrid(fp, fa)
MI = np.exp(-((FP - 8) / 1.6) ** 2 - ((FA - 62) / 18) ** 2) + 0.12 * np.exp(-((FP - 4) / 1.2) ** 2 - ((FA - 100) / 12) ** 2)
MI = MI * 0.012 + 0.0008 * rng.random(MI.shape)

# ridgeline ISIs across homeostatic gain
gains = [0.01, 0.1, 1, 10, 100]
isi_sets = []
for k, g in enumerate(gains):
    w = 0.65 - 0.14 * k                                    # burst fraction falls with gain
    nb = int(3000 * max(w, 0.02))
    isi_sets.append(np.r_[rng.lognormal(np.log(4), 0.35, nb), rng.lognormal(np.log(60 + 15 * k), 0.55 - 0.06 * k, 3000 - nb)])

# joint
jr = rng.lognormal(np.log(8), 0.6, 1800); jcv = np.clip(1.25 - 0.18 * np.log(jr) + 0.18 * rng.standard_normal(1800), 0.05, None)

# clustered correlation
nN, labs = 36, np.repeat([0, 1, 2], 12)
Lf = np.zeros((nN, 3)); Lf[np.arange(nN), labs] = rng.uniform(0.6, 1.0, nN)
Lf[:, 0] += 0.25 * (labs == 1) - 0.25 * (labs == 2)
Xc = Lf @ rng.standard_normal((3, 600)) + 0.8 * rng.standard_normal((nN, 600))
perm = rng.permutation(nN); Xc, labs = Xc[perm], labs[perm]
Cm = np.corrcoef(Xc)
link = sch.linkage(Xc, 'average', metric='correlation')

# circular graph
nC, cl = 24, np.repeat([0, 1, 2], 8)
Wc = np.where(cl[:, None] == cl[None], rng.uniform(0.4, 1, (nC, nC)), rng.uniform(0, 0.35, (nC, nC)))
Wc *= rng.random((nC, nC)) < np.where(cl[:, None] == cl[None], 0.55, 0.12); np.fill_diagonal(Wc, 0)


def fhn(v, w, I=0.5, a=0.7, b=0.8, eps=0.08):
    return v - v ** 3 / 3 - w + I, eps * (v + a - b * w)


# ------------------------------------------------------------------ figure
def build():
    fig = plt.figure(figsize=(FW, FH))
    X0, WA = 0.62, 3.95
    # ---- A: raster / rate / LFP / spectrogram, shared time
    hs = [0.95, 0.3, 0.38, 0.5]; y = 0.22; axA = []
    for k, h in enumerate(hs):
        a = ax_in(fig, X0, y, WA, h, sharex=axA[0] if axA else None); axA.append(a); y += h + 0.05
    ar, ap, al, asp = axA
    for row, i in enumerate(order):
        ts = t[spk[i]]
        ar.vlines(ts, row + 0.15, row + 0.85, color=E_COL if i < nE else I_COL, lw=0.45)
    ar.axhspan(nE, nE + nI, color=I_COL, alpha=0.06, lw=0)
    ar.set_ylim(0, nE + nI); ar.set_yticks([nE / 2, nE + nI / 2], ['E', 'I'])
    for tl, c in zip(ar.get_yticklabels(), (E_COL, I_COL)): tl.set_color(c); tl.set_fontweight('bold')
    ar.tick_params(axis='y', length=0)
    ap.fill_between(t, pop, color='0.3', lw=0, alpha=0.85); ap.set_ylabel('Hz', rotation=0, ha='right', va='center')
    ap.set_yticks([0, round(pop.max() / 10) * 10])
    th = signal.filtfilt(*signal.butter(2, [5, 11], 'band', fs=fs), lfp)
    al.plot(t, lfp, color='0.55', lw=0.45); al.plot(t, th, color='k', lw=1.0)
    al.set_yticks([]); al.spines['left'].set_visible(False)
    al.text(-0.012, 0.5, 'LFP', transform=al.transAxes, ha='right', va='center')
    fw_ = np.arange(20, 122, 3); P = []
    for f0 in fw_:                                           # Morlet scalogram, 6 cycles
        sd = 6 / (2 * np.pi * f0); tt = np.arange(-4 * sd, 4 * sd, 1 / fs)
        wl = np.exp(2j * np.pi * f0 * tt - tt ** 2 / (2 * sd ** 2)); wl /= np.abs(wl).sum()
        pad = len(wl); xp = np.pad(lfp, pad, mode='reflect')
        P.append(np.abs(np.convolve(xp, wl, 'same')[pad:-pad]) ** 2)
    P = np.array(P); P = P / P.mean(1, keepdims=True)       # per-frequency normalised
    asp.pcolormesh(t[::4], fw_, P[:, ::4], cmap='magma', shading='gouraud', vmin=0, vmax=np.percentile(P, 97), rasterized=True)
    asp.set_ylabel('Hz', rotation=0, ha='right', va='center'); asp.set_yticks([30, 60, 120]); asp.set_ylim(20, 120)
    asp.set_xlim(0, T); asp.set_xlabel('Time (s)'); asp.set_xticks([0, 1, 2])
    for a in axA[:-1]: a.tick_params(axis='x', bottom=False, labelbottom=False); a.spines['bottom'].set_visible(False)
    for a in axA: fk.despine(a)
    # theta-peak guide lines through the whole stack
    peaks = signal.find_peaks(np.cos(phi))[0]
    for a in axA:
        for p in peaks: a.axvline(t[p], color='0.6', lw=0.35, ls=(0, (1, 2)), zorder=0)

    # ---- B: 3-D latent trajectory
    aB = ax_in(fig, 4.75, 0.02, 2.45, 2.55, projection='3d')
    seg = np.stack([Z[:-1], Z[1:]], 1)
    lc = Line3DCollection(seg, cmap='plasma', lw=0.55, alpha=0.9); lc.set_array(np.linspace(0, 1, len(seg)))
    aB.add_collection(lc)
    lo = Z.min(0) - 0.3
    aB.plot(Z[:, 0], Z[:, 1], np.full(len(Z), lo[2]), color='0.8', lw=0.3)
    aB.plot(Z[:, 0], np.full(len(Z), Z[:, 1].max() + 0.3), Z[:, 2], color='0.85', lw=0.3)
    aB.set_xlim(lo[0], Z[:, 0].max()); aB.set_ylim(lo[1], Z[:, 1].max() + 0.3); aB.set_zlim(lo[2], Z[:, 2].max())
    for axis in (aB.xaxis, aB.yaxis, aB.zaxis):
        axis.set_pane_color((1, 1, 1, 0)); axis.line.set_color('0.6'); axis.set_ticks([])
    aB.set_xlabel('PC 1', labelpad=-12); aB.set_ylabel('PC 2', labelpad=-12); aB.set_zlabel('PC 3', labelpad=-12)
    aB.view_init(18, -58); aB.grid(False)
    aB.set_box_aspect((1, 1, 0.9), zoom=0.92)
    cax = ax_in(fig, 6.25, 2.42, 0.6, 0.06)
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap='plasma'), cax=cax, orientation='horizontal', ticks=[0, 1])
    cb.set_ticklabels(['0', '20 s']); cb.outline.set_visible(False); cb.ax.tick_params(labelsize=7.5, length=2)
    cb.set_label('Time', fontsize=8, labelpad=1)

    # ---- row 2
    y2, s = 3.36, 1.08
    aC = ax_in(fig, X0, y2, s, s)
    im = aC.pcolormesh(fp, fa, MI * 1e3, cmap='viridis', shading='gouraud', rasterized=True)
    aC.contour(fp, fa, MI * 1e3, levels=[4, 8], colors='w', linewidths=0.5)
    aC.set_xlabel('Phase freq. (Hz)'); aC.set_ylabel('Amp. freq. (Hz)'); aC.set_xticks([4, 8, 12]); aC.set_yticks([30, 60, 90, 120])
    fk.despine(aC); fk.cbar_right(fig, aC, im, r'MI ($\times 10^{-3}$)', ticks=[0, 5, 10])

    aD = ax_in(fig, 2.78, y2, s, s, projection='polar')
    bins = np.linspace(0, 2 * np.pi, 25)
    for p, c in ((phE, E_COL), (phI, I_COL)):
        h, _ = np.histogram(p, bins); h = h / h.sum()
        aD.bar(bins[:-1], h, width=np.diff(bins), align='edge', color=c, alpha=0.35, lw=0)
        aD.step(np.r_[bins[:-1], bins[0]], np.r_[h, h[0]], where='post', color=c, lw=0.9)
        mu = np.angle(np.exp(1j * p).mean()); aD.annotate('', (mu, mvl(p) * 0.18), (0, 0), arrowprops=dict(arrowstyle='-|>', color=c, lw=1.2, mutation_scale=7))
    aD.set_theta_zero_location('N'); aD.set_theta_direction(-1)
    aD.set_xticks([0, np.pi / 2, np.pi, 3 * np.pi / 2], ['0', 'π/2', 'π', '3π/2']); aD.set_yticks([])
    aD.spines['polar'].set_color('0.6'); aD.spines['polar'].set_linewidth(0.6); aD.grid(color='0.88', lw=0.5)
    aD.tick_params(axis='x', pad=-1)
    aD.text(0.5, -0.2, f'E  R = {mvl(phE):.2f}', color=E_COL, transform=aD.transAxes, fontsize=7.5, ha='center', va='top')
    aD.text(0.5, -0.32, f'I  R = {mvl(phI):.2f}', color=I_COL, transform=aD.transAxes, fontsize=7.5, ha='center', va='top')

    aE = ax_in(fig, 4.62, y2, s, s)
    xs = np.linspace(0, 3.2, 300); cmap = plt.cm.viridis
    for k, d in enumerate(isi_sets):
        kde = stats.gaussian_kde(np.log10(d), 0.12)(xs); kde = kde / kde.max() * 1.7
        base = (len(isi_sets) - 1 - k) * 1.0
        c = cmap(0.1 + 0.8 * k / (len(isi_sets) - 1))
        aE.fill_between(xs, base, base + kde, color=c, alpha=0.9, lw=0, zorder=2 * k)
        aE.plot(xs, base + kde, color='w', lw=0.8, zorder=2 * k + 1)
    aE.set_yticks(np.arange(len(gains))[::-1], [f'{g:g}' for g in gains]); aE.set_ylim(-0.1, len(gains) + 0.8)
    aE.set_xticks([0, 1, 2, 3], ['1', '10', '100', '1k']); aE.set_xlabel('ISI (ms)'); aE.text(-0.03, 1.0, 'Gain', transform=aE.transAxes, ha='right', va='top', fontsize=9)
    aE.tick_params(axis='y', length=0); aE.spines['left'].set_visible(False); fk.despine(aE)

    aF = ax_in(fig, 6.1, y2, s, s)
    v, w = np.meshgrid(np.linspace(-2.6, 2.6, 40), np.linspace(-1, 2.2, 40))
    dv, dw = fhn(v, w); sp = np.hypot(dv, dw * 6)
    aF.streamplot(v, w, dv, dw, color=np.log(sp + 1e-3), cmap='Greys', density=0.9, linewidth=0.45, arrowsize=0.5, broken_streamlines=True)
    vv = np.linspace(-2.6, 2.6, 200)
    aF.plot(vv, vv - vv ** 3 / 3 + 0.5, color=fk.OKABE['orange'], lw=1, ls='--')
    aF.plot(vv, (vv + 0.7) / 0.8, color=fk.OKABE['green'], lw=1, ls='--')
    x = np.array([-2., 0.]); tr = []
    for _ in range(6000):
        d = np.array(fhn(*x)); x = x + 0.05 * d; tr.append(x.copy())
    tr = np.array(tr)[3000:]
    aF.plot(tr[:, 0], tr[:, 1], color='k', lw=1.4)
    aF.set_xlim(-2.6, 2.6); aF.set_ylim(-1, 2.2); aF.set_xlabel('v'); aF.set_ylabel('w')
    aF.set_xticks([-2, 0, 2]); aF.set_yticks([0, 1, 2]); fk.despine(aF)
    aF.text(2.5, 2.1, r'$\dot v = 0$', color=fk.OKABE['orange'], fontsize=7.5, ha='right', va='top')
    aF.text(-2.5, -0.95, r'$\dot w = 0$', color=fk.OKABE['green'], fontsize=7.5, ha='left', va='bottom')

    # ---- row 3
    y3 = 5.15
    aG = ax_in(fig, X0, y3 + 0.28, s, s)
    aG.hexbin(jr, jcv, gridsize=18, xscale='log', cmap='YlGnBu', bins='log', mincnt=1, lw=0.1, edgecolors='w')
    aG.set_xlabel('Firing rate (Hz)'); aG.set_ylabel('ISI CV'); aG.set_xticks([1, 10, 100], ['1', '10', '100']); aG.minorticks_off()
    aG.set_xlim(0.9, 80); aG.set_ylim(0, 2); aG.set_yticks([0, 1, 2]); fk.despine(aG)
    gx = ax_in(fig, X0, y3, s, 0.24, sharex=aG); gy = ax_in(fig, X0 + s + 0.04, y3 + 0.28, 0.24, s, sharey=aG)
    gx.hist(jr, np.logspace(0, np.log10(80), 30), color='0.55', lw=0); gy.hist(jcv, np.linspace(0, 2, 30), orientation='horizontal', color='0.55', lw=0)
    for a in (gx, gy): fk.despine(a, left=a is gx, bottom=a is gy)
    gx.tick_params(labelbottom=False, bottom=False); gx.spines['bottom'].set_visible(False)
    gy.tick_params(labelleft=False, left=False); gy.spines['left'].set_visible(False)
    rho = stats.spearmanr(jr, jcv)[0]
    aG.text(0.97, 0.97, f'ρ = {rho:.2f}', transform=aG.transAxes, ha='right', va='top', fontsize=fk.NOTE_FS)

    xH = 2.85; aH = ax_in(fig, xH, y3 + 0.28, s, s); dH = ax_in(fig, xH, y3, s, 0.26)
    dn = sch.dendrogram(link, ax=dH, no_labels=True, color_threshold=0, above_threshold_color='0.3')
    for c_ in dH.collections: c_.set_linewidth(0.6)
    fk.hide_axis(dH); idx = dn['leaves']
    aH.imshow(Cm[np.ix_(idx, idx)], cmap='RdBu_r', norm=TwoSlopeNorm(0, -1, 1), interpolation='nearest', aspect='auto')
    aH.set_xticks([]); aH.set_yticks([]); [sp_.set_visible(False) for sp_ in aH.spines.values()]
    sH = ax_in(fig, xH - 0.09, y3 + 0.28, 0.06, s)
    sH.imshow(labs[idx][:, None], cmap=matplotlib.colors.ListedColormap(ASM), aspect='auto', interpolation='nearest')
    fk.hide_axis(sH); aH.set_xlabel('Neuron (clustered)')
    fk.cbar_right(fig, aH, aH.images[0], 'r', ticks=[-1, 0, 1])

    aI = ax_in(fig, 5.0, y3 + 0.08, 1.45, 1.45); aI.set_aspect('equal'); aI.axis('off')
    ang = 2 * np.pi * np.arange(nC) / nC + 0.13; P = np.c_[np.cos(ang), np.sin(ang)]
    ii, jj = np.nonzero(Wc)
    for i, j in sorted(zip(ii, jj), key=lambda e: Wc[e]):
        same = cl[i] == cl[j]; ctrl = (P[i] + P[j]) * (0.45 if same else 0.08)
        path = Path([P[i] * 0.96, ctrl, P[j] * 0.96], [Path.MOVETO, Path.CURVE3, Path.CURVE3])
        aI.add_patch(PathPatch(path, fc='none', ec=ASM[cl[i]] if same else '0.6', lw=0.3 + 1.2 * Wc[i, j], alpha=0.25 + 0.5 * Wc[i, j]))
    deg = Wc.sum(1)
    aI.scatter(P[:, 0], P[:, 1], s=8 + 22 * deg / deg.max(), c=[ASM[c] for c in cl], ec='w', lw=0.6, zorder=5)
    for k, nm in enumerate(['A1', 'A2', 'A3']):
        a_ = ang[cl == k].mean(); aI.text(1.22 * np.cos(a_), 1.22 * np.sin(a_), nm, color=ASM[k], ha='center', va='center', fontsize=8.5, fontweight='bold')
    aI.set_xlim(-1.35, 1.35); aI.set_ylim(-1.35, 1.35)

    fk.letters(fig, [(ar, 'A'), (aB, 'B'), (aC, 'C'), (aD, 'D'), (aE, 'E'), (aF, 'F'), (gx, 'G'), (dH, 'H'), (aI, 'I')])
    print(f'D: theta locking E R = {mvl(phE):.2f}, I R = {mvl(phI):.2f}; G: Spearman rho = {rho:.2f}, n = {len(jr)}')
    return fig


with fk.style():
    fig = build()
    report(check_layout(fig))
    print(fk.save(fig, os.path.join(OUT, 'showcase')))
