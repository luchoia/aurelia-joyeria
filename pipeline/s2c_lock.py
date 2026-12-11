"""Etapa 2c: re-bloqueo de los recortes bare con una región generosa (joyería + sombras suaves)."""
import numpy as np
from PIL import Image

from imgutil import WORK, align, bitlock, load, save
from nb import CACHE

for r, src in (("wrist", "bare2"), ("rings", "bare")):
    for mood in ("day", "night"):
        full = load(WORK / f"{r}_{mood}_full.png")
        raw = np.asarray(Image.open(CACHE / f"tile_{r}_{mood}_{src}.png").convert("RGB"), np.float32) / 255
        w, _, ecc = align(raw, full)
        b, reg = bitlock(full, w, thr=2.5, grow=0.03, soft=0.012)
        save(b, WORK / f"{r}_{mood}_bare.png")
        save(reg, WORK / f"{r}_{mood}_bare_region.png")
        print(r, mood, f"ecc={ecc:.3f}", f"región={reg.mean():.3f}")
