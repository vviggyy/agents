---
name: plot-style
description: Make compact, publication-grade multi-panel matplotlib figures in one consistent style, and self-correct their layout by rendering, measuring overlaps/misalignment with a geometry checker, viewing the PNG and fixing until clean. Use whenever the user asks to plot, visualise, make or restyle a figure/panel, or to arrange existing images into a lettered figure — whether they give a data directory, a visualisation idea, or finished plots to assemble.
---

# plot-style — compact publication figures that check their own layout

Bundled helpers (standalone, no project imports):

- `scripts/figkit.py` — rc/type scale, palette, `square`, `align`, `distribute`,
  `attach_strip`, `cbar_right`, `letters`, `legend_above`, `ref_line`, `phase_band`, `band`,
  `paired_delta`, `paired_strip`, `bars_points`, `scale_bar`, `kfmt`, `image_panel`, `save`;
  layout: `grid` (square-panel rows, columns aligned, colourbars measured), `ax_in` (inch
  placement from the top-left); panels: `marginals`, `ridgeline`, `sig_bracket`,
  `annotate_cells`, `hide_axis`, `smooth_edge`, `morlet_power`.
- `scripts/layout_check.py` — `check_layout(fig)` / `report()` / `geometry(fig)`: exact
  geometry defects from the drawn figure (overlap, intrusion, occlusion, crowding, near-miss
  alignment, letters, tiny fonts, empty axes, loose margins).
- `scripts/montage.py` — arrange existing png/jpg/pdf files into one lettered figure.
- `examples/` — worked, check-clean figures on fake data, each script + preview png
  (`python examples/<name>.py <out_dir>`). Copy the closest one as a starting point:
  `demo_fig.py` (learning curves + strip, rate, raster, plane, ISI, paired Δ),
  `gallery.py` (bar/box/violin/hist/ECDF/stacked/dot-CI; scatter+fit, coloured scatter,
  KDE, corr matrix, sorted heatmap, confusion, PSD, dose-response; single-column 2×2),
  `showcase.py` (stacked raster/rate/LFP/wavelet, 3-D trajectory, comodulogram, polar
  phase, ridgeline, streamplot phase portrait, hexbin + marginals, dendrogram-clustered
  correlation, circular connectivity graph).

```python
import os, sys; sys.path.insert(0, os.path.expanduser('~/.claude/skills/plot-style/scripts'))
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, figkit as fk
from layout_check import check_layout, report, geometry
```

Read `figkit.py` once before using it; extend it there (not in throw-away code) when a new
panel type recurs.

## 1. Pick the input mode

| User gives | Do |
|---|---|
| **Data directory** | Inspect first (`ls`, file types, keys/shapes of npz/json/csv, how runs/seeds/conditions are encoded). Write a loader that returns tidy arrays (seeds × time, per-condition lists). Print n per condition. Then propose the panels (one line each: what x, y, which comparison, which test) and build. |
| **Visualisation idea** | Translate the claim into the ONE comparison each panel must make visible; choose the form (§3); find/ask for the data only if it can't be found. |
| **Finished figures to arrange** | `montage.py` (rows scaled to equal height, aspect kept, white borders cropped, letters). If the inputs have clashing fonts/sizes, say so and offer to redraw from data instead. |
| **An existing figure to fix/restyle** | Read the plotting code, apply §2–§4, run the loop (§5). |

Ask only when the scientific comparison is genuinely ambiguous; otherwise choose the
convention and state it.

## 2. Style spec (the house style)

- **Size is final print size.** `figsize` = the real width: single 3.5 in, 1.5-col 5.5 in,
  double 7.2 in. Never scale a figure after saving — fonts then lie.
- **One type scale** (`fk.style()`, used for every figure, paper or slide): 10 pt labels /
  9 pt ticks / 9 pt legend. In-panel notes 8.5 pt, nothing below 6 pt. Letters 12.5 pt bold,
  upper-case, no parentheses. Arial/Helvetica, `pdf.fonttype 42`.
- **Panels are small and square by default** (~0.9–1.3 in for a 6.4–7.2 in figure; learning
  curves, scatters, heatmaps all square). Non-square only for time series that must be long
  (rasters, traces) or for strips/insets. All panels of a row share ONE box size.
- **Spines/ticks**: no top/right spines (right only for a twin axis), no grid, outward
  ticks, 2–3 ticks per axis, round values; big numbers as `0 / 2.5k / 5k` (`fk.kfmt`).
- **No titles as sentences.** Info goes into axis labels, a shared legend or a 1–2 word
  column header (e.g. condition names in their colour). Axis labels: sentence case,
  quantity + unit — `Firing rate (Hz)`, `Episode`, `Return`, `Δ return`. Short; if a y label
  needs more than ~3 words, the panel needs a header or caption instead.
- **Colours**: Okabe–Ito cycle (`fk.OKABE`, `fk.CYCLE`). One condition → one colour across
  every figure (`fk.SEMANTIC`). References/annotations grey `0.35`; per-seed traces light
  grey `0.75`; means black or the condition colour. Sequential data → perceptual maps
  (viridis/magma/YlGnBu), signed data → diverging centred on 0 (RdBu_r + `TwoSlopeNorm`).
- **Lines**: means 1.0–1.2 pt, SEM bands alpha 0.2–0.25, reference lines 0.6–0.7 pt dashed
  or dotted. A phase (e.g. pre-training) = light grey band + rotated grey label + dashed
  curves; two identical curves get offset dash phases (`fk.dashes_offset`) so neither hides.
- **Legends**: frameless. When panels share a key, ONE figure legend centred over them
  (`fk.legend_above`), `ncol` = #entries. Otherwise direct labels at curve ends or in an
  empty corner. Never on top of data.
- **Labels must be standard publication wording** — no code names (`task_only`, `cfr0`,
  `cotrain`): e.g. "No pre-training", "Pre-training only", "Unregularized".
- **Stats on the figure**: show individual units (seeds/animals) as points or thin grey lines
  behind the mean ± SEM; for paired designs plot the paired difference (`fk.paired_delta`)
  or a paired strip (`fk.paired_strip`). Put the test result (`p = 0.002, n = 10`) in the
  caption or as a small note, and always print it to stdout for the report.
- **Heatmaps** square cells per pixel aspect when the axes mean the same thing; slim
  colourbar exactly as tall as the panel (`fk.cbar_right`); scale bars instead of time axes
  for rasters (`fk.scale_bar`), kept clear of neighbouring panels.

## 3. Layout recipe (compact assembly)

1. Sketch the grid in words first: rows, which panels, which ones share axes/legend/rows,
   which are strips/insets. Reading order A→Z left-to-right, top-to-bottom.
2. Build with `fig.add_gridspec` / `subgridspec` (nested for rows with different column
   counts), `wspace` ~0.5–0.65 for square panels with y labels. **No `tight_layout` /
   `constrained_layout`** for multi-panel figures — positions are set explicitly.
3. Draw all content, then `fig.canvas.draw()` and fix geometry in figure fractions:
   - `fk.square(fig, axes, side_in=1.1)` — one square size for the row;
   - `fk.align(axes, 'top')` / `'bottom'` — rows and attached panels share edges exactly;
   - `fk.distribute(fig, row, x0, x1)` — equal visual gaps despite different label widths;
   - `fk.attach_strip(fig, ax)` — a narrow summary strip glued to a curve panel, same y;
   - a second block (heatmaps, icons) placed relative to `ax.get_position()` of what it
     must line up with: top to top, bottom to the x axis, never by eye.
4. Shared x label under a row: one `fig.text` centred under the row, remove the per-panel
   ones. Shared legend: `fk.legend_above`.
5. Letters last: `fk.letters(fig, [(ax, 'A'), ...])` — left of the y label, level with the
   top of each panel; snapped to one y per row and one x per column.
6. Save `fk.save(fig, path)` → png (600 dpi) + pdf, `bbox_inches='tight'`.

### Panel-type recipes (all in `examples/`)

| Want | Use |
|---|---|
| n ≤ ~15 per group | `bars_points` (+ `sig_bracket`), or box + jittered points — never a bare bar |
| big n per group | violin with an IQR bar + median dot; ECDF for shifted distributions |
| composition | horizontal stacked bars, class names in colour ABOVE the top bar (ha left/center/right) |
| effect sizes | dot ± CI, rows = metrics, dotted 0 line |
| 3rd variable on a scatter | colour + `cbar_right`; dense clouds → hexbin (`bins='log'`) + `marginals` |
| symmetric matrix | lower triangle only, drop the empty first row / last column, `annotate_cells` |
| clusters in a matrix | dendrogram axes above (`hide_axis`), colour strip left, `TwoSlopeNorm` |
| many distributions | `ridgeline` with a `header` instead of a rotated y label |
| rhythms / time–frequency | `morlet_power` (per-frequency normalised) under a shared-x stack |
| 3-D | `ax_in(..., projection='3d')`, transparent panes, no ticks, `labelpad<0`, grey shadow projections, time colourbar horizontal |
| polar | same box size as the row; stats text BELOW the disc, not beside it |
| vector fields | `streamplot` in greys + coloured dashed nullclines + black trajectory |

## 4. Lessons that recur (check every figure against them)

- Letters colliding with the left neighbour's colourbar/labels → place via tight bbox
  (`fk.letter`), not a fixed offset.
- A panel's y label running into the neighbour → increase `wspace`, don't shrink fonts.
- Legend not centred over the panels it names, or a stray per-panel legend duplicating it.
- Phase label overlapping the band edge or the curve → move inside the band, rotate 90°.
- Scale-bar/colourbar text overlapping the panel below → add a gap (≥ 0.1 in).
- Squares squashed into rectangles because the cell is wider than tall → `fk.square`, or
  size the block by the limiting dimension (height-limited row ⇒ side = row height).
- A strip/summary panel larger than needed or not aligned to the panel it summarises →
  same height and y-limits (`sharey`), width ~0.4–0.6 in.
- Text that explains the panel (multi-line notes, long titles) → cut; the caption says it.
- Curves that coincide → offset dashes or a 1-line note, never silently hidden.
- Figure grows to fit the content → recompute `figsize`, keep fonts at print size.
- Colourbar showing only one tick → `ticks` outside the data range vanish; pin
  `vmin`/`vmax` (normalise the data) so the ticks you ask for exist.
- Several colourbars in one figure row → they don't fit at 4 columns of 1 in; put the
  colourbar panels in the SAME column across rows and let `grid(cbars=...)` measure them.
- Text in data coords outside the axes (labels at curve ends, notes beside a polar disc) is
  not reserved by any spacing helper and lands on the neighbour → keep it inside the axes
  or reserve room explicitly.
- Unicode glyphs Arial/Nimbus lack (`⁻³`, combining dots `v̇`) print as boxes → mathtext
  (`r'$\times10^{-3}$'`, `r'$\dot v$'`). Watch for "Glyph … missing" warnings.
- `np.convolve(mode='same')` zero-pads → smoothed curves dive at both ends; `smooth_edge`.
- A spectrogram window longer than the rhythm smears it into a flat band → wavelet
  (`morlet_power`), reflect-padded so the corners don't blow up.
- `axis('off')` still leaves ticks the checker measures → `hide_axis`.
- Stacked shared-x traces (raster / rate / LFP) intentionally touch: the checker's
  "nearly touch" warn for them is expected; say so.

## 5. Self-correction loop (mandatory before reporting)

```python
fig = build()                        # your plotting function
issues = check_layout(fig); report(issues)
geometry(fig)                        # text map of every axes in inches
png = fk.save(fig, out)
```

Then **Read the PNG** (the image itself) and judge what geometry cannot: is the comparison
the eye goes to the one the claim needs; are colours distinguishable; is anything visually
dominating; is whitespace balanced; does it read at print size.

Iterate: fix every `error`, every `warn` unless it is intentional (say why), and the visual
problems — by changing positions/gaps/text, not by shrinking fonts below the spec. Re-run
until `report` shows 0 errors and the PNG looks right; cap at ~5 rounds and report what is
left. Use `check_layout(fig, ignore=('margin',))` to silence a kind deliberately.

When running from a notebook, extract the figure code into a scratch script with the Agg
backend for the loop, then write the final code back into the cell.

## 6. Arranging existing figures

```bash
python ~/.claude/skills/plot-style/scripts/montage.py -o figs/out/Combined --width 7.2 \
    --row A.png B.png --row C.pdf --letters ABC        # '_' in --letters = no letter
```

Rows get equal heights inside the row and fill the width exactly; `--weights 2 1` sets width
shares within a row; `--gap/--hgap` in inches. It prints each input's **print scale** (placed
width / width it was drawn at, from pdf page size or png dpi): text scales with it, so a
spread > 1.3x or any scale < 0.75 is flagged — fix with `--weights`/`--width`, or redraw the
panels from data at the target size (§3). Inputs that already carry letters: pass `_` for
them (`--letters _B_`) so no panel gets two. Then Read the PNG as in §5. Inside a hand-built figure use
`fk.image_panel(ax, path)` for a single schematic/photo panel.

## 7. Report back

Path of png/pdf, final figure size, one line per panel (what it shows), printed statistics,
and any check you deliberately left unresolved. Keep a copy of the previous figure code
before rewriting a large figure.
