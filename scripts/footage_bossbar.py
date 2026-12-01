"""Detect whether the boss health bar is on screen in each contact-sheet tile (4x3 tiles of 480x270).
Fight frames always show the bar (bottom centre); cutscenes, menus and after-fight walking do not.
usage: python scripts/footage_bossbar.py SHEET_DIR ANNOT_DIR   -> writes ANNOT_DIR/bossbar.json {t: 0/1}
"""
import sys, os, glob, json
import numpy as np
from PIL import Image


def bar_score(tile):
    a = np.asarray(tile.convert("RGB")).astype(int)
    h, w = a.shape[:2]
    reg = a[int(h * 0.76):int(h * 0.83), int(w * 0.22):int(w * 0.78)]
    r, g, b = reg[..., 0], reg[..., 1], reg[..., 2]
    red = (r > 30) & (r > 2 * g) & (r > 2 * b)
    # the bar is a thin horizontal line: best single row's red fraction
    return float(red.mean(axis=1).max())


def line_contrast(tile):
    """A thin horizontal line redder than the rows 3 px above and below (catches desaturated / colour-graded bars)."""
    a = np.asarray(tile.convert("RGB")).astype(int); h, w = a.shape[:2]
    reg = a[int(h * 0.70):int(h * 0.88), int(w * 0.25):int(w * 0.70)]
    rg = (reg[..., 0] - np.maximum(reg[..., 1], reg[..., 2])).mean(1)
    return float(max([rg[y] - max(rg[y - 3], rg[y + 3]) for y in range(3, len(rg) - 3)] + [0]))


def run(sheet_dir, annot_dir, thr=0.04):
    meta = json.load(open(os.path.join(annot_dir, "meta.json"))); dt = 1.0 / meta["fps"]
    out = {}
    for p in sorted(glob.glob(os.path.join(sheet_dir, "sheet_*.png"))):
        k = int(os.path.basename(p)[6:10]) - 1
        im = Image.open(p); W, H = im.size; tw, th = W // 4, H // 3
        for i in range(12):
            t = round(meta.get("start", 0) + (k * 12 + i) * dt, 1)
            tile = im.crop(((i % 4) * tw, (i // 4) * th, (i % 4 + 1) * tw, (i // 4 + 1) * th))
            s = bar_score(tile); lc = line_contrast(tile)
            out[t] = [int(s > thr or lc >= 8), round(s, 3), round(lc, 1)]
    json.dump(out, open(os.path.join(annot_dir, "bossbar.json"), "w"))
    return out


if __name__ == "__main__":
    o = run(sys.argv[1], sys.argv[2])
    print(sys.argv[2], len(o), "frames, bar on", round(np.mean([v[0] for v in o.values()]), 3))
