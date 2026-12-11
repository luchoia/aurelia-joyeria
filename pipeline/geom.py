"""Geometría por pieza en coordenadas de imagen, calculada desde las máscaras."""
import json

import numpy as np

from imgutil import WORK, load

IMG = (2720, 1530)  # tamaño de referencia del manifiesto
HERO = {1, 4, 8, 10}


def boxes():
    b = json.loads((WORK / "boxes.json").read_text())
    return b["wrist"], b["rings"]


def piece_geom(pid):
    wb, rb = boxes()
    box = wb if pid <= 4 else rb
    m = load(WORK / f"mask_{pid:02d}.png")[..., 0]
    h, w = m.shape
    ys, xs = np.nonzero(m > 0.5)
    u = box[0] + (xs + 0.5) / w * box[2]
    v = box[1] + (ys + 0.5) / h * box[3]
    cx, cy = float(u.mean()), float(v.mean())
    bbox = [float(u.min()), float(v.min()), float(u.max()), float(v.max())]
    # píxeles equivalentes en el plato de 2720x1530
    px = int(len(xs) * (box[2] * IMG[0] / w) * (box[3] * IMG[1] / h))
    zw = 0.39 if pid <= 4 else 0.29
    side = "right" if pid <= 4 else "left"
    zx = cx - (0.36 if side == "right" else 0.64) * zw
    zy = cy - 0.5 * zw
    zr = [float(np.clip(zx, 0, 1 - zw)), float(np.clip(zy, 0, 1 - zw)), zw, zw]
    return {"center": [round(cx, 5), round(cy, 5)], "bbox": [round(x, 5) for x in bbox], "zoomRect": [round(x, 5) for x in zr],
            "pixelCount": px, "panelSide": side}
