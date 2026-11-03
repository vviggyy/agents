"""montage -- arrange EXISTING figure files (png/jpg/pdf) into one lettered, aligned figure.

Each row is scaled to one common height so the row fills the width exactly (aspect ratios
kept, nothing stretched); rows stack with a fixed gap; letters sit at each image's top-left.

    python montage.py -o figs/Talk/Combined --width 7.2 \
        --row a.png b.png --row c.pdf [--letters ABC] [--gap 0.08] [--weights 1 1]

    from montage import montage
    fig = montage([['a.png', 'b.png'], ['c.pdf']], out='figs/x/Combined', width=7.2)

`--weights` (per row, optional) are relative WIDTH shares; without them the shares follow
from equal heights.  Use `--crop` to trim white borders of the inputs first (recommended:
saved figures carry bbox padding that otherwise doubles the gaps).
"""
import argparse
import os
import sys

import numpy as np
import matplotlib
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figkit as fk  # noqa: E402


def _crop(img, thr=0.985, pad=4):
    a = img[..., :3].astype(float)
    if a.max() > 1.5:
        a = a / 255.0
    ink = a.min(-1) < thr
    if img.shape[-1] == 4:
        ink &= img[..., 3] > (0.05 * (255 if img.max() > 1.5 else 1))
    ys, xs = np.where(ink)
    if not len(ys):
        return img
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, img.shape[0])
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, img.shape[1])
    return img[y0:y1, x0:x1]


def _orig_width_in(path, px_w):
    """Width the source was drawn at (inches): pdf page size, else png dpi metadata."""
    if path.lower().endswith('.pdf'):
        import fitz
        return fitz.open(path)[0].rect.width / 72.0
    try:
        from PIL import Image
        dpi = Image.open(path).info.get('dpi', (None,))[0]
    except Exception:
        dpi = None
    return px_w / float(dpi) if dpi else None


def scale_report(rows, imgs_raw, widths, tol=1.3):
    """Print how much each input is scaled; text scales with it.  Returns False on mismatch."""
    sc = []
    print('[montage] print scale per input (1.0 = fonts as drawn):')
    for row, raw, ws in zip(rows, imgs_raw, widths):
        for p, img, w in zip(row, raw, ws):
            ow = _orig_width_in(p, img.shape[1])
            f = None if ow is None else w / ow
            sc.append(f)
            print(f'  {os.path.basename(p):32s} placed {w:4.2f} in'
                  + ('' if f is None else f'  scale {f:4.2f}'))
    v = [f for f in sc if f]
    ok = True
    if v and (max(v) / min(v) > tol):
        print(f'  WARN fonts differ {max(v) / min(v):.1f}x between inputs -> redraw at target '
              'size, or change --weights/--width so scales match')
        ok = False
    if v and min(v) < 0.75:
        print(f'  WARN an input is shrunk to {min(v):.2f}x -> its 9-10 pt text prints < 7.5 pt')
        ok = False
    return ok


def montage(rows, out=None, width=7.2, gap=0.08, hgap=None, letters=None, crop=True,
            weights=None, dpi=600, letter_dx=0.0):
    """rows: list of lists of paths.  Returns the figure (and saves when `out`)."""
    hgap = gap if hgap is None else hgap
    raw = [[fk.load_image(p) for p in row] for row in rows]
    imgs = [[_crop(i) for i in row] for row in raw] if crop else raw
    asp = [[i.shape[1] / i.shape[0] for i in row] for row in imgs]
    # per row: height h so that sum(h*aspect) + gaps == width (or weights given)
    geo, H = [], 0.0
    for k, row in enumerate(asp):
        avail = width - gap * (len(row) - 1)
        if weights and weights[k]:
            w = np.asarray(weights[k], float)
            ws = avail * w / w.sum()
            hs = ws / np.asarray(row)
            h = hs.max()
        else:
            h = avail / sum(row)
            ws, hs = h * np.asarray(row), np.full(len(row), h)
        geo.append((ws, hs, h))
        H += h
    H += hgap * (len(rows) - 1)
    # scale is judged on the cropped content width vs the uncropped source width share
    scale_report(rows, raw, [[w * r.shape[1] / c.shape[1] for w, r, c in zip(ws, rr, cc)]
                             for (ws, _, _), rr, cc in zip(geo, raw, imgs)])
    with fk.style():
        fig = plt.figure(figsize=(width, H))
        y = H
        L = iter(letters or 'ABCDEFGHIJKLMNOPQRSTUVWXYZ')
        for row, (ws, hs, h) in zip(imgs, geo):
            x = 0.0
            for img, w, hh in zip(row, ws, hs):
                ax = fig.add_axes([x / width, (y - hh) / H, w / width, hh / H])
                ax.imshow(img, interpolation='lanczos'); ax.set_axis_off()
                s = next(L, None)
                if s and s != '_':
                    fig.text((x + letter_dx) / width, y / H, s, ha='left', **fk.LETTER)
                x += w + gap
            y -= h + hgap
        if out:
            os.makedirs(os.path.dirname(os.path.abspath(out)) or '.', exist_ok=True)
            for ext in ('png', 'pdf'):
                fig.savefig(f'{out}.{ext}', dpi=dpi, bbox_inches='tight')
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('-o', '--out', required=True)
    ap.add_argument('--row', nargs='+', action='append', required=True)
    ap.add_argument('--width', type=float, default=7.2)
    ap.add_argument('--gap', type=float, default=0.08)
    ap.add_argument('--hgap', type=float, default=None)
    ap.add_argument('--letters', default=None, help="e.g. 'ABC', '_' = no letter")
    ap.add_argument('--no-crop', action='store_true')
    ap.add_argument('--weights', nargs='+', action='append', type=float, default=None)
    a = ap.parse_args()
    matplotlib.use('Agg')
    montage(a.row, a.out, a.width, a.gap, a.hgap, a.letters, not a.no_crop, a.weights)
    print(f'{a.out}.png')


if __name__ == '__main__':
    main()
