"""layout_check -- find the layout defects that kept coming back while assembling multi-panel
figures, from the drawn matplotlib Figure (exact geometry, no image guessing).

    from layout_check import check_layout, report
    issues = check_layout(fig)          # after every set_position / before save
    report(issues)                      # prints; returns True when clean of errors

Each issue: dict(sev='error'|'warn'|'info', kind, msg, fix).  Distances in inches.

Checks
  overlap      text vs text (tick labels, axis labels, titles, letters, legends, notes)
  intrude      text running over ANOTHER axes' frame (y label into a neighbour, a note
               into a colourbar)
  occlude      a legend / in-panel note covering plotted data
  crowd        tick labels of one axis touching each other
  font         text below MIN_FS pt at print size
  row          axes of one row whose tops / bottoms / heights almost (not exactly) match
  square       panels meant to be square (|w/h-1| < 0.15) but not exactly square
  gap          very uneven or too small gaps between neighbours in a row
  letter       letters of one row at different heights, or a letter overlapping something
  margin       large empty margins around the tight bbox (figure not compact)
  empty        axes with nothing drawn
"""
import itertools

import numpy as np
from matplotlib.text import Text
from matplotlib.legend import Legend

MIN_FS = 6.0
TOL_ALIGN_IN = 0.06      # "almost aligned" window (inches): below it, it should be exact
EXACT_IN = 0.004
OVERLAP_MIN_PX = 1.0


def _vis(a):
    try:
        return a.get_visible() and (not isinstance(a, Text) or a.get_text().strip())
    except Exception:
        return False


def _ext(a, r):
    try:
        b = a.get_window_extent(r)
    except Exception:
        return None
    return b if b is not None and b.width > 0 and b.height > 0 else None


def _is_cbar(ax):
    return hasattr(ax, '_colorbar') or ax.get_label() == '<colorbar>'


def _texts(fig, r):
    """(owner_axes|None, role, artist, bbox) for every visible text-like artist."""
    out = []
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        for role, ticks in (('xtick', ax.xaxis.get_ticklabels()),
                            ('ytick', ax.yaxis.get_ticklabels())):
            lo, hi = sorted(ax.get_xlim() if role == 'xtick' else ax.get_ylim())
            for t in ticks:
                if not _vis(t):
                    continue
                v = t.get_position()[0 if role == 'xtick' else 1]
                if not (lo - 1e-9 * abs(hi - lo) <= v <= hi + 1e-9 * abs(hi - lo)):
                    continue
                b = _ext(t, r)
                if b is not None:
                    out.append((ax, role, t, b))
        for role, t in (('xlabel', ax.xaxis.label), ('ylabel', ax.yaxis.label),
                        ('title', ax.title), ('title', ax._left_title),
                        ('title', ax._right_title)):
            if _vis(t) and (b := _ext(t, r)) is not None:
                out.append((ax, role, t, b))
        for t in ax.texts:
            if _vis(t) and (b := _ext(t, r)) is not None:
                out.append((ax, 'note', t, b))
        for c in ax.get_children():
            if isinstance(c, Legend) and c.get_visible() and (b := _ext(c, r)) is not None:
                out.append((ax, 'legend', c, b))
    for t in fig.texts:
        if _vis(t) and (b := _ext(t, r)) is not None:
            role = 'letter' if (len(t.get_text().strip()) <= 2 and t.get_text().strip()[:1].isupper()
                                and t.get_fontweight() in ('bold', 700, 'heavy')) else 'figtext'
            out.append((None, role, t, b))
    for lg in fig.legends:
        if lg.get_visible() and (b := _ext(lg, r)) is not None:
            out.append((None, 'legend', lg, b))
    return out


def _inter(a, b):
    w = min(a.x1, b.x1) - max(a.x0, b.x0)
    h = min(a.y1, b.y1) - max(a.y0, b.y0)
    return (w, h) if w > 0 and h > 0 else (0, 0)


def _name(ax, role, t):
    s = t.get_text() if isinstance(t, Text) else 'legend'
    s = (s[:22] + '…') if len(s) > 23 else s
    where = ax_id(ax) if ax is not None else 'fig'
    return f'{role} "{s}" ({where})'


_IDS = {}


def ax_id(ax):
    """Stable short name: the panel letter it belongs to if known, else axN."""
    return _IDS.get(id(ax), f'ax{ax.figure.axes.index(ax)}')


def _name_axes(fig):
    _IDS.clear()
    for s, a, _ in getattr(fig, '_panel_anchors', []):
        _IDS[id(a)] = s
    for i, a in enumerate(fig.axes):
        if id(a) not in _IDS:
            lab = a.get_ylabel() or a.get_title() or a.get_xlabel()
            _IDS[id(a)] = f'ax{i}' + (f'[{lab[:14]}]' if lab else '')


def _data_points(ax, r):
    """Display coords of plotted data (lines, scatters, bars, images extents)."""
    pts = []
    for ln in ax.lines:
        if ln.get_visible() and len(ln.get_xydata()):
            try:
                pts.append(ln.get_transform().transform(ln.get_xydata()))
            except Exception:
                pass
    for c in ax.collections:
        if not c.get_visible():
            continue
        try:
            off = c.get_offsets()
            if len(off) and c.get_offset_transform() is not None:
                pts.append(c.get_offset_transform().transform(off))
            for p in c.get_paths()[:200]:
                v = p.vertices
                if len(v) and len(off) <= 1:
                    pts.append(c.get_transform().transform(v[:: max(1, len(v) // 400)]))
        except Exception:
            pass
    for p in ax.patches:
        try:
            if p.get_visible() and p.get_alpha() != 0 and p.get_facecolor()[3] > 0.2:
                b = p.get_window_extent(r)
                if b.width > 0:
                    pts.append(np.array([[b.x0, b.y1], [b.x1, b.y1], [(b.x0 + b.x1) / 2, b.y1]]))
        except Exception:
            pass
    return np.concatenate(pts) if pts else np.zeros((0, 2))


def _rows(axes):
    """Group axes into rows by vertical overlap of their frames (>50 % of the smaller)."""
    rows = []
    for a in sorted(axes, key=lambda a: -a.get_position().y1):
        p = a.get_position()
        for row in rows:
            q = row[0].get_position()
            ov = min(p.y1, q.y1) - max(p.y0, q.y0)
            if ov > 0.5 * min(p.height, q.height):
                row.append(a)
                break
        else:
            rows.append([a])
    return [sorted(r, key=lambda a: a.get_position().x0) for r in rows]


def check_layout(fig, ignore=(), min_fs=MIN_FS, margin_in=0.25, occlude_frac=0.02):
    """Return the list of layout issues of a drawn figure.  `ignore` = kinds to skip."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    dpi = fig.dpi
    fw, fh = fig.get_size_inches()
    _name_axes(fig)
    I = []

    def add(sev, kind, msg, fix=''):
        if kind not in ignore:
            I.append(dict(sev=sev, kind=kind, msg=msg, fix=fix))

    T = _texts(fig, r)
    frames = {id(a): a.get_window_extent(r) for a in fig.axes if a.get_visible()}

    # ---- text vs text
    for (a1, r1, t1, b1), (a2, r2, t2, b2) in itertools.combinations(T, 2):
        if r1 == r2 and a1 is a2 and r1 in ('xtick', 'ytick'):
            continue                              # handled by 'crowd'
        if r1 == 'legend' and isinstance(t2, Text) and t2.figure is t1.figure and \
                t2 in getattr(t1, 'texts', []):
            continue
        w, h = _inter(b1, b2)
        if w > OVERLAP_MIN_PX and h > OVERLAP_MIN_PX:
            sev = 'error' if min(w, h) > 2 else 'warn'
            add(sev, 'overlap', f'{_name(a1, r1, t1)} overlaps {_name(a2, r2, t2)} '
                f'by {w / dpi:.2f}x{h / dpi:.2f} in',
                'move one (labelpad / set_position / shorter text) or enlarge the gap')

    # ---- text over another axes' frame
    for ax, role, t, b in T:
        if role in ('legend',) and ax is not None:
            continue
        for a in fig.axes:
            if a is ax or not a.get_visible() or not a.axison and not a.images:
                continue
            fb = frames[id(a)]
            w, h = _inter(b, fb)
            if w > 2 and h > 2:
                if ax is None and role == 'letter':
                    add('error', 'letter', f'letter "{t.get_text()}" sits on {ax_id(a)}',
                        'letter(): move left/up, or give the panel more left margin')
                elif ax is not None and (a in getattr(ax, 'child_axes', []) or
                                         ax in getattr(a, 'child_axes', [])):
                    continue
                else:
                    add('error', 'intrude', f'{_name(ax, role, t)} runs into {ax_id(a)}\'s frame '
                        f'({w / dpi:.2f} in)', 'widen the gap between the two axes')

    # ---- tick crowding
    for ax in fig.axes:
        for role in ('xtick', 'ytick'):
            bs = sorted([b for a, ro, _, b in T if a is ax and ro == role],
                        key=lambda b: b.x0 if role == 'xtick' else b.y0)
            for b1, b2 in zip(bs, bs[1:]):
                g = (b2.x0 - b1.x1) if role == 'xtick' else (b2.y0 - b1.y1)
                if g < 0.02 * dpi:
                    add('warn', 'crowd', f'{ax_id(ax)}: {role} labels touch ({g / dpi:.3f} in)',
                        'fewer ticks (2-3 per axis), k-format (2.5k) or smaller panel text')
                    break

    # ---- legend / note occluding data
    for ax in fig.axes:
        if not ax.get_visible():
            continue
        P = _data_points(ax, r)
        if not len(P):
            continue
        for a, role, t, b in T:
            if role not in ('legend', 'note', 'figtext'):
                continue
            if role == 'note' and a is not ax:
                continue
            inside = ((P[:, 0] > b.x0) & (P[:, 0] < b.x1) & (P[:, 1] > b.y0) & (P[:, 1] < b.y1))
            if inside.mean() > occlude_frac and inside.sum() >= 3:
                add('warn', 'occlude', f'{_name(a, role, t)} covers {inside.mean():.0%} of '
                    f'{ax_id(ax)}\'s data points', 'move it to the empty corner / above the panel, '
                    'or give it a white halo (path_effects) if it must sit on data')

    # ---- font size
    for ax, role, t, b in T:
        texts = t.get_texts() if isinstance(t, Legend) else [t]
        for tt in texts:
            if tt.get_fontsize() < min_fs - 1e-6:
                add('warn', 'font', f'{_name(ax, role, tt)} is {tt.get_fontsize():.1f} pt',
                    f'>= {min_fs} pt at print size')

    # ---- rows: tops / bottoms / heights almost equal
    main = [a for a in fig.axes if a.get_visible() and not _is_cbar(a) and
            a.get_position().width * fw > 0.25 and a.get_position().height * fh > 0.25]
    for row in _rows(main):
        if len(row) < 2:
            continue
        for edge, get in (('top', lambda p: p.y1 * fh), ('bottom', lambda p: p.y0 * fh),
                          ('height', lambda p: p.height * fh)):
            v = np.array([get(a.get_position()) for a in row])
            d = np.abs(v[:, None] - v[None])
            near = (d > EXACT_IN) & (d < TOL_ALIGN_IN)
            if near.any():
                i, j = np.argwhere(near)[0]
                add('warn', 'row', f'{edge}s of {ax_id(row[i])} and {ax_id(row[j])} differ by '
                    f'{d[i, j]:.3f} in (looks like a mistake)', f'figkit.align(axes, "{edge}") '
                    'or square(...) to snap them')
        # gaps between neighbours (tight bboxes)
        tb = [a.get_tightbbox(r) for a in row]
        g = np.array([(b2.x0 - b1.x1) / dpi for b1, b2 in zip(tb, tb[1:])])
        if (g < 0.04).any():
            k = int(np.argmin(g))
            add('warn', 'gap', f'{ax_id(row[k])} and {ax_id(row[k + 1])} nearly touch '
                f'({g[k]:.2f} in)', 'more wspace / figkit.distribute')
        if len(g) >= 2 and g.min() > 0 and g.max() / g.min() > 2.5 and g.max() > 0.3:
            add('info', 'gap', f'uneven gaps in row of {ax_id(row[0])}: '
                + ', '.join(f'{x:.2f}' for x in g) + ' in', 'figkit.distribute(fig, row, x0, x1)')

    # ---- near-square panels
    for a in main:
        p = a.get_position()
        ar = (p.width * fw) / (p.height * fh)
        if 0.004 < abs(ar - 1) < 0.15 and not a.images:
            add('info', 'square', f'{ax_id(a)} aspect {ar:.2f} (almost square)',
                'set_box_aspect(1) or figkit.square')

    # ---- letters on one row at the same height
    L = [(t, b) for a, ro, t, b in T if ro == 'letter']
    for (t1, b1), (t2, b2) in itertools.combinations(L, 2):
        dy = abs(b1.y1 - b2.y1) / dpi
        if EXACT_IN < dy < 0.12:
            add('warn', 'letter', f'letters "{t1.get_text()}" and "{t2.get_text()}" are '
                f'{dy:.2f} in apart vertically', 'figkit.letters() snaps a row to one y')

    # ---- empty axes
    for a in fig.axes:
        if a.get_visible() and a.axison and not (a.lines or a.collections or a.patches or
                                                 a.images or a.texts):
            add('warn', 'empty', f'{ax_id(a)} has nothing drawn', 'a.set_visible(False)')

    # ---- compactness
    tight = fig.get_tightbbox(r)
    if tight is not None:
        for side, v in (('left', tight.x0), ('bottom', tight.y0),
                        ('right', fw - tight.x1), ('top', fh - tight.y1)):
            if v > margin_in:
                add('info', 'margin', f'{v:.2f} in empty at the {side} (cropped by '
                    f'bbox_inches="tight", but the figsize/fonts ratio is off)',
                    'shrink figsize on that side so the printed font size stays true')
        if tight.x0 < -0.01 or tight.y0 < -0.01 or tight.x1 > fw + 0.01 or tight.y1 > fh + 0.01:
            add('info', 'margin', 'content extends past the canvas (saved size > figsize; '
                'fonts print smaller than set if the journal rescales)',
                'enlarge figsize or move the outlying labels in')
    return I


def report(issues, show_info=True):
    order = {'error': 0, 'warn': 1, 'info': 2}
    issues = sorted(issues, key=lambda i: order[i['sev']])
    n = {s: sum(i['sev'] == s for i in issues) for s in order}
    print(f'[layout_check] {n["error"]} error, {n["warn"]} warn, {n["info"]} info')
    for i in issues:
        if i['sev'] == 'info' and not show_info:
            continue
        print(f'  {i["sev"]:5s} {i["kind"]:8s} {i["msg"]}' + (f'\n{"":16s}-> {i["fix"]}'
                                                             if i['fix'] else ''))
    return n['error'] == 0


def geometry(fig):
    """Print every axes' frame in inches (x0, y0, w, h) -- a text map of the layout, to reason
    about moves without guessing from the PNG."""
    fig.canvas.draw()
    _name_axes(fig)
    fw, fh = fig.get_size_inches()
    print(f'[geometry] figure {fw:.2f} x {fh:.2f} in')
    for a in fig.axes:
        if not a.get_visible():
            continue
        p = a.get_position()
        print(f'  {ax_id(a):28s} x0={p.x0 * fw:5.2f} y0={p.y0 * fh:5.2f} '
              f'w={p.width * fw:4.2f} h={p.height * fh:4.2f}' + ('  (cbar)' if _is_cbar(a) else ''))
