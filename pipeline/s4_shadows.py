"""Etapa 4: atlas de razón de sombra/rebote por pieza y ambiente.

Para cada pieza i: edición NB3 del recorte full → "solo la pieza i" (con su sombra y su luz reflejada).
razón_i = lin(solo_i) / lin(bare), limpiada, limitada a la zona de influencia de la pieza, / RATIO_MAX.
"""
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from imgutil import WORK, align, gray, grad_mag, lin, load, resize, save, to_pil
from nb import generate
from s3_masks import MASK, PIECES

RATIO_MAX = 1.45
CELL = (1024, 682)
LABEL = {pid: label for r in PIECES.values() for pid, label, *_ in r}


def prompt(pid):
    lab = LABEL[pid]
    return (
        f"Remove every piece of jewellery from this photograph EXCEPT the {lab}. Keep the {lab} exactly as it is, in "
        "exactly the same place and size, together with its natural contact shadow and the warm light it reflects onto "
        "the skin. Where the removed pieces were, reconstruct natural clean skin and surfaces and remove their shadows. "
        "Keep everything else identical pixel for pixel; do not move, resize or restyle anything."
    )


def region_of(pid):
    return "wrist" if pid <= 4 else "rings"


def solo(pid, mood, force=False):
    r = region_of(pid)
    full = load(WORK / f"{r}_{mood}_full.png")
    out = generate(f"solo_{pid:02d}_{mood}", prompt(pid), [to_pil(full)], size="4K", aspect="3:2", force=force)
    w, _, ecc = align(np.asarray(out.convert("RGB"), np.float32) / 255, full)
    return w, full, ecc


def validate(pid, w, full, bare):
    """¿La pieza sigue en su sitio y las demás desaparecieron?"""
    H, W = full.shape[:2]
    m = resize(load(WORK / f"mask_{pid:02d}.png")[..., 0], W, H) > 0.5
    ga, gb = grad_mag(gray(w)), grad_mag(gray(full))
    a, b = ga[m] - ga[m].mean(), gb[m] - gb[m].mean()
    keep = float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-9))
    others = np.zeros((H, W), bool)
    for q, *_ in PIECES[region_of(pid)]:
        if q != pid:
            others |= resize(load(WORK / f"mask_{q:02d}.png")[..., 0], W, H) > 0.5
    d_bare = np.abs(w[others] - bare[others]).mean()
    d_full = np.abs(w[others] - full[others]).mean()
    return keep, float(d_bare), float(d_full)


def ratio_cell(pid, w, bare):
    r = region_of(pid)
    sig = 4.0 if r == "wrist" else 2.5
    lw = lin(cv2.GaussianBlur(resize(w, *CELL, cv2.INTER_AREA), (0, 0), sig))
    lb = lin(cv2.GaussianBlur(resize(bare, *CELL, cv2.INTER_AREA), (0, 0), sig))
    q = np.clip(lw / np.maximum(lb, 2e-3), 0.05, RATIO_MAX)
    m = resize(load(WORK / f"mask_{pid:02d}.png")[..., 0], *CELL, cv2.INTER_AREA)
    mb = (m > 0.3).astype(np.uint8)
    dist = cv2.distanceTransform(1 - mb, cv2.DIST_L2, 5)
    reach = (0.10 if r == "wrist" else 0.07) * CELL[0]
    # corrige el cambio global de exposición del solo: mediana en un anillo lejano
    ring = (dist > 1.5 * reach) & (dist < 3 * reach)
    q = q / np.median(q[ring], 0)
    # sobre todo luminancia: el color del ratio se atenúa al 30 %
    qL = (q * [0.2126, 0.7152, 0.0722]).sum(-1, keepdims=True)
    q = qL * (1 + 0.3 * (q / np.maximum(qL, 1e-3) - 1))
    dev = np.abs(q - 1).max(-1, keepdims=True)
    q = 1 + (q - 1) * np.clip((dev - 0.05) / 0.08, 0, 1)  # piso de ruido
    q = 1 + (q - 1) * np.exp(-(dist / reach) ** 2)[..., None]
    # el rebote (aclarado) solo pegado a la pieza
    q = np.minimum(q, 1 + 0.35 * np.exp(-(dist / (0.4 * reach)) ** 2)[..., None])
    # el borde del recorte no lleva sombra (el fondo cambia de plato a plato)
    yy, xx = np.mgrid[0:CELL[1], 0:CELL[0]]
    edge = np.minimum.reduce([yy, xx, CELL[1] - 1 - yy, CELL[0] - 1 - xx]) / (0.08 * CELL[1])
    q = 1 + (q - 1) * np.clip(edge, 0, 1)[..., None]
    inside = cv2.dilate(mb, np.ones((3, 3), np.uint8)).astype(np.float32)
    inside = cv2.GaussianBlur(inside, (0, 0), 1.0)[..., None]
    q = q * (1 - inside) + inside  # dentro de la pieza: neutro
    return np.clip(q, 0.05, RATIO_MAX)


def build(mood):
    for r, cols in (("wrist", 2), ("rings", 3)):
        ids = [pid for pid, *_ in PIECES[r]]
        bare = load(WORK / f"{r}_{mood}_bare.png")
        atlas = np.ones((CELL[1] * 2, CELL[0] * cols, 3), np.float32)
        for j, pid in enumerate(ids):
            w, full, ecc = solo(pid, mood)
            keep, db, df = validate(pid, w, full, bare)
            print(f"  solo {pid:02d} {mood}: ecc={ecc:.3f} pieza={keep:.2f} otras→bare={db:.3f} otras→full={df:.3f}")
            q = ratio_cell(pid, w, bare)
            save(w, WORK / f"solo_{pid:02d}_{mood}.png")
            gx, gy = j % cols, j // cols
            atlas[gy * CELL[1]:(gy + 1) * CELL[1], gx * CELL[0]:(gx + 1) * CELL[0]] = q
        save(atlas / RATIO_MAX, WORK / f"shadow_{r}_{mood}.png")


if __name__ == "__main__":
    jobs = [(pid, mood) for mood in ("day", "night") for r in PIECES.values() for pid, *_ in r]
    with ThreadPoolExecutor(5) as ex:
        list(ex.map(lambda j: generate(f"solo_{j[0]:02d}_{j[1]}", prompt(j[0]),
                                       [to_pil(load(WORK / f"{region_of(j[0])}_{j[1]}_full.png"))], size="4K", aspect="3:2"), jobs))
    for mood in ("day", "night"):
        build(mood)
