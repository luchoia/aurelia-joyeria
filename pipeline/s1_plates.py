"""Etapa 1: platos maestros alineados (day/night × full/bare) a 5440x3060.

day_full = candidato elegido. night_full = edición de day_full. *_bare = edición de *_full.
Cada edición se alinea (SIFT+ECC) al plato day_full y los 'bare' se bloquean píxel a píxel
lejos de la joyería. Se generan 2 candidatos por edición y se queda el de mejor puntuación.
"""
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from imgutil import WORK, align, bitlock, gray, grad_mag, lab_diff, load, resize, save, to_pil
from nb import CACHE, generate
from prompts import BARE_EDIT, NIGHT_EDIT

CHOSEN = CACHE / "cand_day_full_3.png"
N = 2


def jewel_region(full, bare):
    d = cv2.GaussianBlur(lab_diff(full, bare), (0, 0), 3)
    return cv2.dilate((d > 10).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0


def struct_score(a, b, region):
    """Correlación de gradientes dentro de la región de joyería (¿se movieron las piezas?)."""
    ga = grad_mag(gray(a))[region]
    gb = grad_mag(gray(b))[region]
    ga, gb = ga - ga.mean(), gb - gb.mean()
    return float((ga * gb).sum() / (np.sqrt((ga * ga).sum() * (gb * gb).sum()) + 1e-9))


def edits(prefix, prompt, src_img, ref, feats, region=None):
    with ThreadPoolExecutor(N) as ex:
        outs = list(ex.map(lambda i: generate(f"{prefix}_{i}", prompt, [src_img], size="4K", aspect="16:9"), range(N)))
    best = None
    for i, o in enumerate(outs):
        a = np.asarray(o.convert("RGB"), dtype=np.float32) / 255
        w, H, ecc = align(a, ref, use_features=feats)
        sc = struct_score(w, ref, region) if region is not None else ecc
        print(f"  {prefix}_{i}: ecc={ecc:.3f} score={sc:.3f}")
        if best is None or sc > best[0]:
            best = (sc, w, i)
    print(f"  -> {prefix}: elegido {best[2]} ({best[0]:.3f})")
    return best[1]


def main():
    day = load(CHOSEN)
    save(day, WORK / "day_full.png")
    src = to_pil(resize(day, 3840, 2160, cv2.INTER_AREA))

    # genera en paralelo las 4 ediciones (bare ×2, night ×2); edits() luego las lee de caché
    jobs = [(f"day_bare_{i}", BARE_EDIT) for i in range(N)] + [(f"night_full_{i}", NIGHT_EDIT) for i in range(N)]
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(lambda j: generate(j[0], j[1], [src], size="4K", aspect="16:9"), jobs))
    day_bare = edits("day_bare", BARE_EDIT, src, day, False)
    region = jewel_region(day, day_bare)
    np.save(WORK / "jewel_region.npy", region)
    night = edits("night_full", NIGHT_EDIT, src, day, True, region)
    save(night, WORK / "night_full.png")

    day_bare_l, r = bitlock(day, day_bare)
    save(day_bare_l, WORK / "day_bare.png")
    save(r, WORK / "day_bare_region.png")

    night_bare = edits("night_bare", BARE_EDIT, to_pil(resize(night, 3840, 2160, cv2.INTER_AREA)), night, False)
    night_bare_l, r = bitlock(night, night_bare)
    save(night_bare_l, WORK / "night_bare.png")
    save(r, WORK / "night_bare_region.png")
    print("ok")


if __name__ == "__main__":
    main()
