"""Etapa 2b: recorte 'bare' de muñeca desde el plato bare (sin huellas de pulseras)."""
import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from imgutil import WORK, align, bitlock, load, save, to_pil
from nb import generate
from s2_tiles import crop

PROMPT = (
    "This is a crop of a high-end photograph of a bare forearm and wrist. Re-render it as an ultra-high-resolution image "
    "with crisp true detail (skin pores, fine lines, fine hairs, stone texture). The skin must be completely clean and "
    "continuous: no marks, bands, dents, imprints or tan lines from jewellery. Keep the composition, framing, every "
    "contour, colour and the lighting exactly identical. Do not add, remove or move anything."
)


def run(mood):
    bx = json.loads((WORK / "boxes.json").read_text())
    c = crop(load(WORK / f"{mood}_bare.png"), bx["wrist"])
    full = load(WORK / f"wrist_{mood}_full.png")
    o = generate(f"tile_wrist_{mood}_bare2", PROMPT, [to_pil(c)], size="4K", aspect="3:2")
    w, _, ecc = align(np.asarray(o.convert("RGB"), dtype=np.float32) / 255, full)
    print(f"  wrist {mood} bare2: ecc={ecc:.3f}")
    b, reg = bitlock(full, w)
    save(b, WORK / f"wrist_{mood}_bare.png")
    save(reg, WORK / f"wrist_{mood}_bare_region.png")


with ThreadPoolExecutor(2) as ex:
    list(ex.map(run, ["day", "night"]))
