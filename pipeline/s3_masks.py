"""Etapa 3: máscaras suaves por pieza (segmentación de instancias NB3 con color exacto por pieza).

Por recorte (muñeca, anillos): 2 candidatos NB3 → decodificación por paleta → limpieza →
ajuste de bordes con filtro guiado sobre la foto → validación (pureza de leyenda, solape de bordes).
"""
import json
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from imgutil import WORK, edge_overlap, guided_filter, load, resize, save, to_pil
from nb import generate

MASK = (2400, 1600)
PAL = ["#FF0000", "#00FF00", "#0000FF", "#FFFF00", "#FF00FF", "#00FFFF"]

# (id, etiqueta, punto [x, y] normalizado en el recorte, caja [x0, y0, x1, y1])
PIECES = {
    "wrist": [
        (1, "yellow gold paperclip chain bracelet with pave-set elongated links (leftmost bracelet)", (0.35, 0.54), (0.30, 0.06, 0.44, 0.89)),
        (2, "yellow gold station bracelet with pave oval links and two round solitaire diamonds (second bracelet)", (0.482, 0.48), (0.45, 0.08, 0.57, 0.88)),
        (3, "slim polished yellow gold bangle with a small diamond collar (third bracelet)", (0.60, 0.495), (0.57, 0.07, 0.68, 0.85)),
        (4, "white gold hinged bangle with three rows of pave diamonds (rightmost bracelet, nearest the hand)", (0.78, 0.375), (0.745, 0.07, 0.855, 0.87)),
    ],
    "rings": [
        (5, "petite yellow gold solitaire ring with pave band on the little finger", (0.30, 0.75), (0.26, 0.67, 0.345, 0.92)),
        (6, "pair of stacked thin diamond bands (one yellow gold, one white gold) on the ring finger, both bands together", (0.40, 0.60), (0.35, 0.46, 0.455, 0.73)),
        (7, "slim plain yellow gold midi band with one tiny flush diamond", (0.64, 0.77), (0.57, 0.68, 0.69, 0.88)),
        (8, "white gold four-prong round brilliant solitaire ring on the middle finger", (0.49, 0.35), (0.45, 0.28, 0.535, 0.52)),
        (9, "yellow gold ring with a small round solitaire and diamond shoulders near the fingertip", (0.75, 0.60), (0.675, 0.52, 0.785, 0.71)),
        (10, "yellow gold solitaire ring with a large high-set oval diamond on the index finger", (0.49, 0.12), (0.44, 0.07, 0.54, 0.31)),
    ],
}


def prompt(region):
    items = []
    for i, (pid, label, (px, py), (x0, y0, x1, y1)) in enumerate(PIECES[region]):
        items.append({
            "label": label,
            "point": [round(py * 1000), round(px * 1000)],
            "box_2d": [round(y0 * 1000), round(x0 * 1000), round(y1 * 1000), round(x1 * 1000)],
            "mask_hex_color": PAL[i],
        })
    return (
        "Generate a flat-color segmentation map aligned 1:1 with this image, same framing and size. Segment only the exact "
        "object specified by each entry (box_2d and point use [y, x] coordinates normalized 0-1000) using its exact "
        "mask_hex_color: cover the entire piece of jewellery, all of its metal, links, prongs and diamonds, and nothing "
        "else (no skin, no shadow). Render everything else pure black (#000000). No outlines, no shading, no gradients, no "
        "original textures, just crisp solid flat color masks: " + json.dumps(items)
    )


def decode(seg, n):
    """Asigna cada píxel al color de paleta más cercano (o negro). Devuelve máscaras y pureza."""
    pal = np.array([[int(h[i:i + 2], 16) for i in (1, 3, 5)] for h in PAL[:n]] + [[0, 0, 0]], np.float32) / 255
    d = ((seg[:, :, None, :] - pal[None, None]) ** 2).sum(-1)
    lab = d.argmin(-1)
    purity = float((np.sqrt(d.min(-1)) < 0.25).mean())
    return [(lab == i) for i in range(n)], purity


def clean(m, min_frac=0.002):
    m = m.astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return m.astype(np.float32)
    big = st[1:, cv2.CC_STAT_AREA].max()
    keep = np.zeros_like(m)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= max(big * 0.04, m.size * min_frac * 0.02):
            keep[lab == i] = 1
    return keep.astype(np.float32)


def refine(m, photo):
    """Ajusta el borde a la foto: filtro guiado y un leve crecimiento para cubrir el antialias."""
    soft = guided_filter(photo, cv2.GaussianBlur(m, (0, 0), 1.0), 3, 2e-3)
    soft = np.clip((soft - 0.2) / 0.6, 0, 1)
    grow = cv2.dilate(m, np.ones((3, 3), np.uint8))
    return np.clip(np.maximum(soft * grow, cv2.GaussianBlur(m, (0, 0), 0.8)), 0, 1)


def run(region):
    photo = resize(load(WORK / f"{region}_day_full.png"), *MASK, cv2.INTER_AREA)
    best = None
    for k in range(2):
        out = generate(f"seg_{region}_{k}", prompt(region), [to_pil(load(WORK / f"{region}_day_full.png"))], size="4K", aspect="3:2")
        seg = resize(np.asarray(out.convert("RGB"), np.float32) / 255, *MASK, cv2.INTER_NEAREST)
        ms, purity = decode(seg, len(PIECES[region]))
        ms = [clean(m) for m in ms]
        ok = [m.sum() > 400 for m in ms]
        eo = [edge_overlap(m, photo) for m in ms]
        # cada pieza debe caer cerca de su punto
        hits = []
        for (pid, _, (px, py), (x0, y0, x1, y1)), m in zip(PIECES[region], ms):
            ys, xs = np.nonzero(m)
            hits.append(len(xs) > 0 and x0 - 0.05 < xs.mean() / MASK[0] < x1 + 0.05 and y0 - 0.08 < ys.mean() / MASK[1] < y1 + 0.08)
        score = purity + np.mean(eo) + 2 * np.mean(ok) + 2 * np.mean(hits)
        print(f"  seg {region} {k}: pureza={purity:.3f} bordes={np.round(eo, 2).tolist()} ok={ok} pos={hits} → {score:.3f}")
        if best is None or score > best[0]:
            best = (score, ms, k)
    print(f"  -> {region}: candidato {best[2]}")
    for (pid, *_), m in zip(PIECES[region], best[1]):
        save(refine(m, photo), WORK / f"mask_{pid:02d}.png")


if __name__ == "__main__":
    # genera los 4 candidatos en paralelo, luego evalúa
    jobs = [(r, k) for r in PIECES for k in range(2)]
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(lambda j: generate(f"seg_{j[0]}_{j[1]}", prompt(j[0]), [to_pil(load(WORK / f"{j[0]}_day_full.png"))], size="4K", aspect="3:2"), jobs))
    for r in PIECES:
        run(r)
