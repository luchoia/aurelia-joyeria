"""Etapa 7: platos de primer plano 4K (pieza sola en su sitio), macros a tres cuartos y miniaturas de bandeja.

closeup: recorte zoomRect del plato maestro → NB3 "solo esta pieza" + detalle macro 4K → alineado al recorte.
macro:   NB3 nuevo ángulo a tres cuartos desde el closeup de día; la noche es una edición del macro de día.
thumb:   NB3 recorte de producto sobre blanco + NB3 matte (blanco/negro) → PNG con alfa.
"""
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from geom import HERO, piece_geom
from imgutil import WORK, align, load, resize, save, to_pil
from nb import generate
from s3_masks import PIECES

LABEL = {pid: label for r in PIECES.values() for pid, label, *_ in r}
IDS = sorted(LABEL)
OUT = (3840, 2160)


def closeup_prompt(pid):
    lab = LABEL[pid]
    return (
        f"This is a crop of a luxury jewellery campaign photograph. Keep ONLY the {lab}; remove every other piece of "
        "jewellery and reconstruct clean natural skin and surfaces where they were, removing their shadows. Re-render the "
        "result as an ultra-detailed 4K macro photograph: razor-sharp diamond facets, prongs and pave, polished metal "
        f"reflections, real skin pores and fine lines. Keep the {lab}, the hand, the framing, every contour, the colours and "
        "the lighting exactly identical in position and size. Do not move, resize or restyle anything."
    )


def macro_prompt(pid):
    return (
        f"Photograph this same {LABEL[pid]} on the same hand from a different camera angle: a closer three-quarter macro "
        "view from slightly above and to the side, showing the depth, the side profile and the setting of the piece with "
        "crisp stones and reflections. Same woman's hand and skin, same piece of jewellery and nothing else worn, same "
        "lighting, same surfaces and background, shallow depth of field, luxury editorial photograph, 16:9."
    )


MACRO_NIGHT = (
    "Relight this exact photograph as an evening scene in an intimate dim cocktail lounge: warm low-key light, deep "
    "burgundy and dark wood out-of-focus background with amber candle bokeh, a dark polished burgundy-brown stone surface. "
    "Keep the hand, the jewellery, the pose, the camera angle and the framing exactly identical."
)


def thumb_prompt(pid):
    pose = ("standing as a vertical oval band seen from the side, exactly as it sits on the wrist" if pid <= 4
            else "standing upright, seen in three-quarter front view with the stone on top")
    return (
        f"Create a clean e-commerce product cutout of only this {LABEL[pid]}: the exact same design, metal colour and "
        f"stones, shown alone without any hand, {pose}, centered and filling the frame, on a pure flat white #FFFFFF "
        "background, soft even studio light, no shadow, no reflection, no text."
    )


MATTE = ("Generate a matte of this image aligned 1:1: the jewellery piece pure white (#FFFFFF), including every link, "
         "prong and stone, and everything else pure black (#000000). Crisp edges, no gray, no gradients.")


def crop_rect(img, r):
    H, W = img.shape[:2]
    x0, y0 = int(round(r[0] * W)), int(round(r[1] * H))
    return img[y0:y0 + int(round(r[3] * H)), x0:x0 + int(round(r[2] * W))]


def closeup(pid, mood):
    g = piece_geom(pid)
    c = resize(crop_rect(load(WORK / f"{mood}_full.png"), g["zoomRect"]), *OUT)
    o = generate(f"close_{pid:02d}_{mood}", closeup_prompt(pid), [to_pil(c)], size="4K", aspect="16:9")
    w, _, ecc = align(np.asarray(o.convert("RGB"), np.float32) / 255, c)
    print(f"  closeup {pid:02d} {mood}: ecc={ecc:.3f}", flush=True)
    save(w, WORK / f"close_{pid:02d}_{mood}.png")


def macro(pid):
    day = load(WORK / f"close_{pid:02d}_day.png")
    d = generate(f"macro_{pid:02d}_day", macro_prompt(pid), [to_pil(day)], size="4K", aspect="16:9")
    n = generate(f"macro_{pid:02d}_night", MACRO_NIGHT, [d], size="4K", aspect="16:9")
    for mood, im in (("day", d), ("night", n)):
        save(resize(np.asarray(im.convert("RGB"), np.float32) / 255, *OUT, cv2.INTER_AREA), WORK / f"macro_{pid:02d}_{mood}.png")
    print(f"  macro {pid:02d}", flush=True)


def thumb(pid):
    g = piece_geom(pid)
    x0, y0, x1, y1 = g["bbox"]
    mx, my = (x1 - x0) * 0.35 + 0.01, (y1 - y0) * 0.15 + 0.01
    c = crop_rect(load(WORK / "day_full.png"), [x0 - mx, y0 - my, x1 - x0 + 2 * mx, y1 - y0 + 2 * my])
    asp = "9:16" if pid <= 4 else "1:1"
    p = generate(f"thumb_{pid:02d}", thumb_prompt(pid), [to_pil(c)], size="1K", aspect=asp)
    m = generate(f"thumb_{pid:02d}_matte", MATTE, [p], size="1K", aspect=asp)
    rgb = np.asarray(p.convert("RGB"), np.float32) / 255
    a = np.asarray(m.convert("L").resize(p.size), np.float32) / 255
    # alfa: matte NB3, reforzado con la distancia al blanco del fondo (bordes suaves)
    bgd = np.clip((1 - rgb.min(-1)) * 6, 0, 1)
    a = np.clip(np.maximum(cv2.GaussianBlur(a, (0, 0), 0.7), bgd * (a > 0.05)), 0, 1)
    ys, xs = np.nonzero(a > 0.08)
    pad = 6
    sl = (slice(max(0, ys.min() - pad), ys.max() + pad), slice(max(0, xs.min() - pad), xs.max() + pad))
    rgba = np.dstack([rgb[sl], a[sl]])
    h = 280
    rgba = resize(rgba, max(1, int(rgba.shape[1] * h / rgba.shape[0])), h, cv2.INTER_AREA)
    from PIL import Image
    Image.fromarray((np.clip(rgba, 0, 1) * 255 + 0.5).astype(np.uint8), "RGBA").save(WORK / f"thumb_{pid:02d}.png")
    print(f"  thumb {pid:02d}", flush=True)


if __name__ == "__main__":
    what = sys.argv[1:] or ["closeups", "macros", "thumbs"]
    with ThreadPoolExecutor(5) as ex:
        if "closeups" in what:
            list(ex.map(lambda j: closeup(*j), [(p, m) for m in ("day", "night") for p in IDS]))
        if "macros" in what:
            list(ex.map(macro, sorted(HERO)))
        if "thumbs" in what:
            list(ex.map(thumb, IDS))
