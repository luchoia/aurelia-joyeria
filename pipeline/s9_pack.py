"""Etapa 9: empaqueta todo en public/assets (webp/png) y escribe manifest.json.

- recortes bare: los bloqueados de s2c.
- maps_id_mat (R id, G material full|bare<<3), maps_depth (RG 16 bits full, B 8 bits bare), lookup_hit.
- chispas del cursor: máximos locales de brillo dentro de cada máscara.
"""
import json

import cv2
import numpy as np
from PIL import Image

from geom import HERO, IMG, boxes, piece_geom
from imgutil import PUBLIC, WORK, gray, load, resize
from s4_shadows import RATIO_MAX
from s6_maps import LEGEND

TILE = (3072, 2048)
MASK = (2400, 1600)
WHITE = {4, 6, 8}
CATALOG = [
    (1, "b1_paperclip", "Pavé Paperclip Bracelet", "18k Yellow Gold", "1.85 ct Pavé Diamonds, F-G VS1", "$6,400",
     "Long paperclip links, each front face set edge to edge with round brilliant diamonds. It closes with a hidden box clasp.", (232, 168, 92)),
    (2, "b2_station", "Solitaire Station Bracelet", "18k Yellow Gold", "1.10 ct Round & Pavé, F-G VS1", "$4,900",
     "Pavé oval links, broken by two four-prong round brilliants that rest on top of the wrist.", (212, 188, 128)),
    (3, "b3_collar_bangle", "Collar Pavé Bangle", "18k Yellow Gold", "0.18 ct Collar Pavé, F-G VS1", "$3,800",
     "Mirror-polished solid gold, hinged to close flush, finished with one narrow diamond collar.", (244, 206, 108)),
    (4, "b4_pave_bangle", "Pavé Hinged Bangle", "18k White Gold", "2.40 ct Micro-Pavé, E-F VVS2", "$7,200",
     "Three tight rows of bright-cut micro-pavé run across the upper arch of a low, domed white gold bangle.", (172, 204, 232)),
    (5, "r1_pinky_solitaire", "Petite Pinky Solitaire", "18k Yellow Gold", "0.35 ct Solitaire & Pavé, F VS1", "$2,150",
     "A four-prong solitaire scaled for the little finger, on a slender pavé band.", (228, 148, 178)),
    (6, "r2_paired_bands", "Two-Tone Paired Bands", "18k Yellow & White Gold", "1.60 ct Shared-Prong, E-F VS1", "$4,100",
     "One yellow gold and one white gold diamond band, made to be worn together.", (126, 212, 218)),
    (7, "r3_midi_band", "Slim Midi Band", "18k Yellow Gold", "0.15 ct Round Brilliant, F VS1", "$1,250",
     "Plain high-polish gold shaped to sit above the knuckle, with one flush-set diamond.", (238, 152, 98)),
    (8, "r4_crown_solitaire", "Crown Round Solitaire", "18k White Gold", "1.50 ct Round Brilliant, E VVS1", "$11,800",
     "An open four-prong crown lifts a round brilliant clear of a slim white gold band.", (168, 156, 236)),
    (9, "r5_arc_solitaire", "Arc Solitaire Ring", "18k Yellow Gold", "0.52 ct Solitaire & Melee, F VS1", "$2,650",
     "A small solitaire framed by diamond shoulders, shaped to sit near the fingertip.", (132, 214, 174)),
    (10, "r6_index_solitaire", "Oval Index Solitaire", "18k Yellow Gold", "1.15 ct Oval Brilliant, F VS1", "$8,900",
     "A high-set oval brilliant on a tapered yellow gold shank, made for the index finger.", (240, 232, 216)),
]
SLUG = {c[0]: c[1] for c in CATALOG}


def webp(a, path, q=90, size=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if size:
        a = resize(a, *size, cv2.INTER_AREA)
    Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8)).save(path, "WEBP", quality=q, method=6)


def png(a, path, mode=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(a if a.dtype == np.uint8 else (np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8), mode).save(path, optimize=True)


def masks_in(region):
    ids = [1, 2, 3, 4] if region == "wrist" else [5, 6, 7, 8, 9, 10]
    return ids, [load(WORK / f"mask_{i:02d}.png")[..., 0] for i in ids]


def plates():
    for mood in ("day", "night"):
        for v in ("full", "bare"):
            webp(load(WORK / f"{mood}_{v}.png"), PUBLIC / "plates" / f"base_{mood}_{v}.webp", 90, (3840, 2160))
        for r in ("wrist", "rings"):
            full = resize(load(WORK / f"{r}_{mood}_full.png"), *TILE, cv2.INTER_AREA)
            # bare ya bloqueado en s2c (región amplia, sin costuras); la versión con región ajustada
            # a máscaras+atlas dejaba costuras donde quedaban sombras de otras pulseras
            bare = resize(load(WORK / f"{r}_{mood}_bare.png"), *TILE, cv2.INTER_AREA)
            webp(full, PUBLIC / "plates" / f"{r}_{mood}_full.webp", 92)
            webp(bare, PUBLIC / "plates" / f"{r}_{mood}_bare.webp", 92)
            webp(load(WORK / f"shadow_{r}_{mood}.png"), PUBLIC / "shadow" / f"shadow_{r}_{mood}.webp", 95)
            png(load(WORK / f"flare_{r}_{mood}.png"), PUBLIC / "flare" / f"flare_{r}_{mood}.png")


def masks():
    for r in ("wrist", "rings"):
        ids, ms = masks_in(r)
        chans = [resize(m, *MASK, cv2.INTER_AREA) for m in ms]
        if r == "wrist":
            png((np.dstack(chans) * 255 + 0.5).astype(np.uint8), PUBLIC / "masks" / "masks_wrist.png", "RGBA")
        else:
            png((np.dstack(chans[:4]) * 255 + 0.5).astype(np.uint8), PUBLIC / "masks" / "masks_rings_a.png", "RGBA")
            z = np.zeros_like(chans[0])
            png((np.dstack([chans[4], chans[5], z]) * 255 + 0.5).astype(np.uint8), PUBLIC / "masks" / "masks_rings_b.png", "RGB")


def image_space_masks(size):
    """Máscaras de cada pieza proyectadas al plato completo de tamaño `size`."""
    W, H = size
    wb, rb = boxes()
    out = {}
    for pid in range(1, 11):
        b = wb if pid <= 4 else rb
        m = load(WORK / f"mask_{pid:02d}.png")[..., 0]
        x0, y0 = int(round(b[0] * W)), int(round(b[1] * H))
        w, h = int(round(b[2] * W)), int(round(b[3] * H))
        full = np.zeros((H, W), np.float32)
        mm = resize(m, w, h, cv2.INTER_AREA)
        hh, ww = min(h, H - y0), min(w, W - x0)
        full[y0:y0 + hh, x0:x0 + ww] = mm[:hh, :ww]
        out[pid] = full
    return out


def decode_mat(path, size):
    a = resize(load(path), *size, cv2.INTER_NEAREST)
    pal = np.array([[int(h[i:i + 2], 16) for i in (1, 3, 5)] for h, _ in LEGEND], np.float32) / 255
    a = cv2.medianBlur((a * 255).astype(np.uint8), 5).astype(np.float32) / 255
    return ((a[:, :, None] - pal[None, None]) ** 2).sum(-1).argmin(-1).astype(np.uint8)


def maps():
    ms = image_space_masks(IMG)
    ids = np.zeros((IMG[1], IMG[0]), np.uint8)
    best = np.full((IMG[1], IMG[0]), 0.5, np.float32)
    for pid, m in ms.items():
        sel = m > best
        ids[sel] = pid
        best[sel] = m[sel]
    mf = decode_mat(WORK / "map_materials_full.png", IMG)
    # el mapa bare de NB3 salió mezclado con la foto (pureza 0.63): se deriva del full, joyas → piel
    mb = np.where(mf >= 4, 2, mf)
    jewel = ids > 0
    default = np.array([0, 4, 4, 4, 5, 4, 5, 4, 5, 4, 4], np.uint8)[ids]
    mf = np.where(jewel, np.where(mf >= 4, mf, default), mb)  # fuera de las piezas: material del plato bare
    g = (mf & 7) | ((mb & 7) << 3)
    png(np.dstack([ids, g.astype(np.uint8), np.zeros_like(ids)]), PUBLIC / "maps" / "maps_id_mat.png", "RGB")

    D = (1920, 1080)
    def depth(v):
        d = 1 - gray(resize(load(WORK / f"map_depth_{v}.png"), *D, cv2.INTER_AREA))
        d = cv2.medianBlur((d * 65535).astype(np.uint16), 5).astype(np.float32) / 65535
        # la fuente es de 8 bits: el filtro bilateral quita los escalones sin cruzar bordes
        d = np.clip(cv2.bilateralFilter(d, 9, 0.03, 6), 0, 1)
        # la pared salió con manchas de dos niveles: se reemplaza por el promedio de cada fila
        w = cv2.resize((mf == 0).astype(np.float32), D, interpolation=cv2.INTER_NEAREST)
        row = (d * w).sum(1) / np.maximum(w.sum(1), 1)
        row = cv2.GaussianBlur(row[:, None], (0, 0), 20)[:, 0]
        return np.where(w > 0, row[:, None], d)
    dfull, dbare = depth("full"), depth("bare")
    q = (dfull * 65535 + 0.5).astype(np.uint16)
    png(np.dstack([(q >> 8).astype(np.uint8), (q & 255).astype(np.uint8), (dbare * 255 + 0.5).astype(np.uint8)]),
        PUBLIC / "maps" / "maps_depth.png", "RGB")
    for v in ("full", "bare"):
        webp(load(WORK / f"map_normals_{v}.png"), PUBLIC / "maps" / f"normals_{v}.webp", 94, D)

    L = (680, 383)
    lid = cv2.resize(ids, L, interpolation=cv2.INTER_NEAREST)
    # piezas finas: conserva cualquier id presente en el bloque (máximo por bloque)
    lid = np.maximum(lid, cv2.resize(cv2.dilate(ids, np.ones((3, 3), np.uint8)), L, interpolation=cv2.INTER_NEAREST) * (lid == 0))
    lg = cv2.resize(g.astype(np.uint8), L, interpolation=cv2.INTER_NEAREST)
    ld = (resize(np.where(resize(ids.astype(np.float32), *D, cv2.INTER_NEAREST) > 0, dfull, dbare), *L, cv2.INTER_AREA) * 255 + 0.5).astype(np.uint8)
    png(np.dstack([lid, lg, ld]), PUBLIC / "maps" / "lookup_hit.png", "RGB")
    return ms


def sparkles(ms):
    """Hasta 48 chispas: máximos locales de brillo del plato de día dentro de cada pieza."""
    day = resize(load(WORK / "day_full.png"), *IMG, cv2.INTER_AREA)
    lum = cv2.GaussianBlur(gray(day), (0, 0), 1.2)
    out = []
    per = {1: 6, 2: 5, 3: 3, 4: 7, 5: 3, 6: 5, 7: 2, 8: 5, 9: 3, 10: 5}
    for pid, m in ms.items():
        cand = lum * (m > 0.6)
        peaks = (cand == cv2.dilate(cand, np.ones((25, 25), np.uint8))) & (cand > 0.55)
        ys, xs = np.nonzero(peaks)
        order = np.argsort(-cand[ys, xs])[: per[pid]]
        for y, x in zip(ys[order], xs[order]):
            size = 0.0055 if pid <= 4 else 0.0045
            out.append([round(x / IMG[0], 5), round(y / IMG[1], 5), size, pid])
    return out[:48]


def detail():
    for pid, slug, *_ in CATALOG:
        for mood in ("day", "night"):
            webp(load(WORK / f"close_{pid:02d}_{mood}.png"), PUBLIC / "closeups" / f"{mood}_{slug}.webp", 88, (3840, 2160))
            if pid in HERO:
                webp(load(WORK / f"macro_{pid:02d}_{mood}.png"), PUBLIC / "macro" / f"{mood}_{slug}.webp", 88, (2720, 1530))
        (PUBLIC / "thumbs").mkdir(parents=True, exist_ok=True)
        Image.open(WORK / f"thumb_{pid:02d}.png").save(PUBLIC / "thumbs" / f"{slug}.png", optimize=True)


def manifest(spark):
    wb, rb = boxes()
    pieces = []
    for pid, slug, name, metal, stones, price, desc, viz in CATALOG:
        p = {"id": pid, "slug": slug, "category": "Wrist" if pid <= 4 else "Rings", "hero": pid in HERO, "name": name,
             "metal": metal, "stones": stones, "price": price, "desc": desc, "vizColor": list(viz), **piece_geom(pid)}
        if pid in HERO:
            p["macros"] = {m: f"./assets/macro/{m}_{slug}.webp" for m in ("day", "night")}
        pieces.append(p)
    m = {"width": IMG[0], "height": IMG[1], "depthMinM": 0.317, "depthMaxM": 2.4586, "wristBox": wb, "ringsBox": rb,
         "ratioMax": RATIO_MAX, "tileSize": list(TILE), "pieces": pieces, "sparkles": spark}
    (PUBLIC / "manifest.json").write_text(json.dumps(m, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    import sys
    what = sys.argv[1:] or ["plates", "masks", "maps", "detail"]
    if "plates" in what:
        plates()
    if "masks" in what:
        masks()
    ms = maps() if "maps" in what else image_space_masks(IMG)
    if "detail" in what:
        detail()
    manifest(sparkles(ms))
    n = sum(1 for p in PUBLIC.rglob("*") if p.is_file() and p.suffix in (".webp", ".png"))
    print("capas empaquetadas:", n)
