"""Etapa 5: destellos aditivos (estrellas de 4 puntas) por pieza con diamantes, en espacio de recorte.

NB3 genera, alineado al recorte, una imagen negra con solo los destellos de los diamantes. Se queda la parte
positiva, se reparte por pieza con su máscara dilatada y se empaqueta: muñeca RG = piezas 1, 4; anillos RGB = 6, 8, 10.
"""
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from imgutil import WORK, gray, load, resize, save, to_pil
from nb import generate

FLARE = (1536, 1024)
CHANNELS = {"wrist": [1, 4], "rings": [6, 8, 10]}
PROMPT = (
    "Generate an image aligned 1:1 with this photograph, same framing, that is pure black (#000000) everywhere except "
    "small bright four-point star sparkles: thin soft cross-shaped light glints with a tiny bright core, placed exactly on "
    "the brightest diamond facets and specular highlights of the jewellery. Only the glints, no hand, no jewellery, no "
    "other content, no text."
)


def run(job):
    r, mood = job
    full = load(WORK / f"{r}_{mood}_full.png")
    o = generate(f"flare_{r}_{mood}", PROMPT, [to_pil(full)], size="2K", aspect="3:2")
    f = gray(resize(np.asarray(o.convert("RGB"), np.float32) / 255, *FLARE, cv2.INTER_AREA))
    f = np.clip((f - 0.05) / 0.95, 0, 1) ** 1.4
    out = np.zeros((FLARE[1], FLARE[0], 3), np.float32)
    total = f.sum() + 1e-6
    inside = 0.0
    for c, pid in enumerate(CHANNELS[r]):
        m = resize(load(WORK / f"mask_{pid:02d}.png")[..., 0], *FLARE, cv2.INTER_AREA)
        k = int(FLARE[0] * 0.02) | 1
        reach = cv2.GaussianBlur(cv2.dilate((m > 0.3).astype(np.uint8), np.ones((k, k), np.uint8)).astype(np.float32), (0, 0), k / 3)
        out[..., c] = f * reach
        inside += out[..., c].sum()
    print(f"  flare {r} {mood}: energía en piezas={inside / total:.2f}", flush=True)
    save(out, WORK / f"flare_{r}_{mood}.png")


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(run, [(r, m) for r in CHANNELS for m in ("day", "night")]))
