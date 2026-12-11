"""Etapa 7b (sin API): miniaturas y macros nocturnos derivados de capas Gemini ya generadas.

- miniatura = recorte por máscara del recorte de día en alta (como las miniaturas de la referencia).
- macro nocturno = macro de día (Gemini) con la estadística LAB del close-up nocturno (Gemini) de la misma pieza.
Se usa cuando la API no está disponible; s7_detail produce las versiones Gemini cuando sí lo está.
"""
import cv2
import numpy as np
from PIL import Image

from geom import HERO
from imgutil import WORK, load, resize, save
from nb import CACHE
from s7_detail import OUT


def thumb(pid):
    r = "wrist" if pid <= 4 else "rings"
    tile = load(WORK / f"{r}_day_full.png")
    H, W = tile.shape[:2]
    a = cv2.GaussianBlur(resize(load(WORK / f"mask_{pid:02d}.png")[..., 0], W, H), (0, 0), 0.8)
    ys, xs = np.nonzero(a > 0.08)
    pad = 12
    sl = (slice(max(0, ys.min() - pad), ys.max() + pad), slice(max(0, xs.min() - pad), xs.max() + pad))
    rgba = np.dstack([tile[sl], a[sl]])
    h = 280
    rgba = resize(rgba, max(1, int(rgba.shape[1] * h / rgba.shape[0])), h, cv2.INTER_AREA)
    Image.fromarray((np.clip(rgba, 0, 1) * 255 + 0.5).astype(np.uint8), "RGBA").save(WORK / f"thumb_{pid:02d}.png")


def lab(a):
    return cv2.cvtColor(a.astype(np.float32), cv2.COLOR_RGB2LAB)


def night_macro(pid):
    day = np.asarray(Image.open(CACHE / f"macro_{pid:02d}_day.png").convert("RGB"), np.float32) / 255
    day = resize(day, *OUT, cv2.INTER_AREA)
    ref = load(WORK / f"close_{pid:02d}_night.png")
    d, n = lab(day), lab(ref)
    out = (d - d.mean((0, 1))) / (d.std((0, 1)) + 1e-4) * n.std((0, 1)) + n.mean((0, 1))
    save(np.clip(cv2.cvtColor(out, cv2.COLOR_LAB2RGB), 0, 1), WORK / f"macro_{pid:02d}_night.png")
    save(day, WORK / f"macro_{pid:02d}_day.png")


if __name__ == "__main__":
    for pid in range(1, 11):
        if not (CACHE / f"thumb_{pid:02d}_matte.png").exists():
            thumb(pid)
    for pid in sorted(HERO):
        if not (CACHE / f"macro_{pid:02d}_night.png").exists():
            night_macro(pid)
    print("ok")
