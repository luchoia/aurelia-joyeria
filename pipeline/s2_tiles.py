"""Etapa 2: recortes hi-res (muñeca y anillos) por ambiente, full y bare.

full: superresolución NB3 del recorte del plato maestro, alineada al recorte.
bare: edición NB3 del recorte full (quitar joyería), alineada y bloqueada fuera de la joyería.
"""
import json
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from imgutil import WORK, align, bitlock, load, resize, save, to_pil
from nb import generate
from prompts import BARE_EDIT

TILE = (3072, 2048)
UPSCALE = (
    "This is a crop of a high-end jewellery campaign photograph. Re-render it as an ultra-high-resolution image with "
    "crisp, true fine detail: individual pave diamonds and facets, prongs, polished metal reflections, skin pores and "
    "fine lines, stone texture. This is a pure super-resolution: keep the composition, framing, every position, contour, "
    "shape, colour and the lighting exactly identical. Do not add, remove, move or restyle anything."
)


def boxes():
    """Cajas normalizadas [x, y, w, h] a partir de la región de joyería (aspecto de recorte 3:2)."""
    reg = np.load(WORK / "jewel_region.npy")
    H, W = reg.shape
    out = {}
    for name, (x0, x1) in {"wrist": (0.10, 0.46), "rings": (0.50, 0.88)}.items():
        sub = reg[:, int(x0 * W):int(x1 * W)]
        ys, xs = np.nonzero(sub)
        # descarta la línea larga del antebrazo: percentiles robustos
        bx0, bx1 = np.percentile(xs, [0.5, 99.5]) / W + x0
        by0, by1 = np.percentile(ys, [0.5, 99.5]) / H
        cx, cy = (bx0 + bx1) / 2, (by0 + by1) / 2
        h = (by1 - by0) * 1.22
        w = max((bx1 - bx0) * 1.22, h * 1.5 * H / W)
        h = w / 1.5 * W / H
        x, y = np.clip(cx - w / 2, 0, 1 - w), np.clip(cy - h / 2, 0, 1 - h)
        out[name] = [round(float(x), 5), round(float(y), 5), round(float(w), 5), round(float(h), 5)]
    return out


def crop(img, b):
    H, W = img.shape[:2]
    x0, y0 = int(round(b[0] * W)), int(round(b[1] * H))
    return img[y0:y0 + int(round(b[3] * H)), x0:x0 + int(round(b[2] * W))]


def main():
    bx = boxes()
    print("cajas", bx)
    (WORK / "boxes.json").write_text(json.dumps(bx))
    jobs = []
    for mood in ("day", "night"):
        full = load(WORK / f"{mood}_full.png")
        for r in ("wrist", "rings"):
            jobs.append((mood, r, crop(full, bx[r])))

    def up(job):
        mood, r, c = job
        o = generate(f"tile_{r}_{mood}_full", UPSCALE, [to_pil(c)], size="4K", aspect="3:2")
        ref = resize(c, *TILE)
        a = np.asarray(o.convert("RGB"), dtype=np.float32) / 255
        w, _, ecc = align(a, ref)
        print(f"  tile {r} {mood} full: ecc={ecc:.3f}")
        save(w, WORK / f"{r}_{mood}_full.png")
        return w

    with ThreadPoolExecutor(4) as ex:
        fulls = list(ex.map(up, jobs))

    def bare(i):
        mood, r, _ = jobs[i]
        f = fulls[i]
        o = generate(f"tile_{r}_{mood}_bare", BARE_EDIT, [to_pil(f)], size="4K", aspect="3:2")
        a = np.asarray(o.convert("RGB"), dtype=np.float32) / 255
        w, _, ecc = align(a, f)
        print(f"  tile {r} {mood} bare: ecc={ecc:.3f}")
        b, reg = bitlock(f, w)
        save(b, WORK / f"{r}_{mood}_bare.png")
        save(reg, WORK / f"{r}_{mood}_bare_region.png")

    with ThreadPoolExecutor(4) as ex:
        list(ex.map(bare, range(len(jobs))))
    print("ok")


if __name__ == "__main__":
    main()
