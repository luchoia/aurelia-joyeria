"""Etapa 6: mapas de percepción NB3 con contrato RGB (normales, profundidad, materiales) full y bare.

2 candidatos por mapa; validador: alineación (gradientes vs foto), pureza de leyenda, monotonía de profundidad.
Cada mapa elegido se alinea al plato (ECC sobre gradientes) antes de guardarse.
"""
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from imgutil import WORK, align, gray, grad_mag, load, resize, save, to_pil
from nb import generate

MAP = (1920, 1080)
NORMALS = (
    "Generate a camera-space 3D surface normal map aligned 1:1 with every pixel of this image (+x right, +y up, +z toward "
    "viewer; R=(1-nx)/2*255, G=(1+ny)/2*255, B=(1+nz)/2*255): camera-facing (+Z) is light blue (128,128,255), left (-X) "
    "is pinkish red (255,128,128), right (+X) is teal (0,128,128), up (+Y) is light green (128,255,128), down (-Y) is "
    "purple (128,0,128), stripping away lighting, shadows, and textures. Keep the exact framing and silhouettes."
)
DEPTH = (
    "Generate a metric depth map aligned 1:1 with every pixel of this photograph, same framing and silhouettes. Encode "
    "depth as smooth grayscale on a logarithmic scale: the nearest surface (the front edge of the tabletop at the bottom "
    "of the frame, 0.32 m from the camera) is pure white (255) and 2.46 m (the wall far behind) is pure black (0); the "
    "hand, forearm and jewellery are at roughly 0.45-0.6 m, mid-light grey. The tabletop gets steadily darker toward its "
    "far edge. Strip away all colour, texture, lighting, reflections and shadows; metal and diamonds take the depth of "
    "their own surface; keep crisp depth edges at silhouettes. No text, no legend."
)
LEGEND = [("#0000FF", "the wall or background interior"), ("#00FF00", "the stone tabletop"), ("#FF8000", "skin"),
          ("#FF00FF", "fingernails"), ("#FFFF00", "yellow gold metal"), ("#00FFFF", "white gold metal"), ("#FFFFFF", "diamonds")]
MATERIALS = (
    "Generate a flat-color material segmentation map aligned 1:1 with every pixel of this image, same framing. Paint every "
    "pixel with exactly one of these colours by material: "
    + "; ".join(f"{h} for {n}" for h, n in LEGEND)
    + ". Follow the exact silhouettes, including thin chain links, prongs and small stones. No outlines, no shading, no "
    "gradients, no original textures, no black, just crisp solid flat colour regions."
)
PROMPTS = {"normals": NORMALS, "depth": DEPTH, "materials": MATERIALS}


def struct(a, photo):
    ga = cv2.GaussianBlur(grad_mag(gray(a)), (0, 0), 2)
    gb = cv2.GaussianBlur(grad_mag(gray(photo)), (0, 0), 2)
    ga, gb = ga - ga.mean(), gb - gb.mean()
    return float((ga * gb).sum() / np.sqrt((ga * ga).sum() * (gb * gb).sum()))


def legend_purity(a):
    pal = np.array([[int(h[i:i + 2], 16) for i in (1, 3, 5)] for h, _ in LEGEND], np.float32) / 255
    d = np.sqrt(((a[:, :, None] - pal[None, None]) ** 2).sum(-1)).min(-1)
    return float((d < 0.2).mean())


def depth_ok(a):
    g = gray(a)
    H = g.shape[0]
    bottom, mid, top = g[int(H * 0.92):].mean(), g[int(H * 0.52):int(H * 0.58)].mean(), g[:int(H * 0.3)].mean()
    return float(bottom > mid > top), (bottom, mid, top)


def score(kind, a, photo):
    s = struct(a, photo)
    if kind == "materials":
        return s + 2 * legend_purity(a), f"bordes={s:.2f} pureza={legend_purity(a):.3f}"
    if kind == "depth":
        ok, v = depth_ok(a)
        return s + 2 * ok, f"bordes={s:.2f} monótona={bool(ok)} {np.round(v, 2).tolist()}"
    wall = a[: a.shape[0] // 5].reshape(-1, 3).mean(0)
    facing = float(1 - np.abs(wall - [0.5, 0.5, 1.0]).mean())
    return s + facing, f"bordes={s:.2f} pared≈{np.round(wall * 255).astype(int).tolist()}"


def main():
    photos = {v: resize(load(WORK / f"day_{v}.png"), 3840, 2160, cv2.INTER_AREA) for v in ("full", "bare")}
    jobs = [(k, v, i) for k in PROMPTS for v in ("full", "bare") for i in range(2)]
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(lambda j: generate(f"map_{j[0]}_{j[1]}_{j[2]}", PROMPTS[j[0]], [to_pil(photos[j[1]])], size="2K", aspect="16:9"), jobs))
    for k in PROMPTS:
        for v in ("full", "bare"):
            ref = resize(photos[v], *MAP, cv2.INTER_AREA)
            best = None
            for i in range(2):
                a = np.asarray(generate(f"map_{k}_{v}_{i}", PROMPTS[k], []).convert("RGB"), np.float32) / 255
                a = resize(a, *MAP, cv2.INTER_NEAREST if k == "materials" else cv2.INTER_AREA)
                sc, info = score(k, a, ref)
                print(f"  {k} {v} {i}: {info} → {sc:.3f}")
                if best is None or sc > best[0]:
                    best = (sc, a, i)
            a = best[1]
            w, _, ecc = align(a, ref, work_w=1280)
            if ecc > 0.3:
                a = w if k != "materials" else align_nearest(a, ref)
            print(f"  -> {k} {v}: candidato {best[2]}, ecc={ecc:.3f}")
            save(a, WORK / f"map_{k}_{v}.png")


def align_nearest(a, ref):
    """Alineación sin mezclar colores de leyenda."""
    _, H, _ = align(a, ref, work_w=1280)
    return cv2.warpPerspective(a, H, (a.shape[1], a.shape[0]), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


if __name__ == "__main__":
    main()
