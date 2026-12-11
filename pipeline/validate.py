"""Validador de capas: alineación, pureza de leyenda, monotonía de profundidad, bordes de máscaras.

Uso: python validate.py           → informe, código 1 si algo falla
     python validate.py --regen   → además borra de la caché las generaciones de la etapa que falla
                                    y vuelve a correr esa etapa (nuevas llamadas a Gemini)
"""
import sys

import cv2
import numpy as np

from imgutil import WORK, align, edge_overlap, load, resize
from s6_maps import depth_ok, legend_purity, struct

ECC_MIN, EDGE_MIN, PURITY_MIN, STRUCT_MIN = 0.95, 0.75, 0.95, 0.5
fails = []  # (capa, comando para regenerarla)


def check(name, ok, detail, regen=None):
    print(f"  {'OK ' if ok else 'MAL'} {name}: {detail}")
    if not ok:
        fails.append((name, regen))


print("alineación de recortes full contra la placa maestra")
from geom import boxes  # noqa: E402
for r, b in zip(("wrist", "rings"), boxes()):
    for mood in ("day", "night"):
        master = load(WORK / f"{mood}_full.png")
        H, W = master.shape[:2]
        ref = master[int(b[1] * H):int((b[1] + b[3]) * H), int(b[0] * W):int((b[0] + b[2]) * W)]
        tile = resize(load(WORK / f"{r}_{mood}_full.png"), ref.shape[1], ref.shape[0], cv2.INTER_AREA)
        _, _, ecc = align(tile, ref)
        check(f"{r}_{mood}_full", ecc >= ECC_MIN, f"ecc={ecc:.3f}", ("s2_tiles.py", f"tile_{r}_{mood}_full"))

print("máscaras: bordes sobre bordes reales en ambos ambientes")
for pid in range(1, 11):
    r = "wrist" if pid <= 4 else "rings"
    m = load(WORK / f"mask_{pid:02d}.png")[..., 0]
    for mood in ("day", "night"):
        photo = resize(load(WORK / f"{r}_{mood}_full.png"), m.shape[1], m.shape[0], cv2.INTER_AREA)
        e = edge_overlap(m, photo)
        check(f"mask_{pid:02d}@{mood}", e >= EDGE_MIN, f"bordes={e:.2f}", ("s3_masks.py", f"seg_{r}"))

print("mapas")
day = resize(load(WORK / "day_full.png"), 1920, 1080, cv2.INTER_AREA)
bare = resize(load(WORK / "day_bare.png"), 1920, 1080, cv2.INTER_AREA)
for v, photo in (("full", day), ("bare", bare)):
    n = load(WORK / f"map_normals_{v}.png")
    s = struct(n, photo)
    check(f"normals_{v}", s >= STRUCT_MIN, f"estructura={s:.2f}", ("s6_maps.py", f"map_normals_{v}"))
    ok, vals = depth_ok(load(WORK / f"map_depth_{v}.png"))
    check(f"depth_{v}", ok > 0, "abajo>medio>arriba " + " ".join(f"{x:.2f}" for x in vals), ("s6_maps.py", f"map_depth_{v}"))
p = legend_purity(load(WORK / "map_materials_full.png"))
check("materials_full", p >= PURITY_MIN, f"pureza={p:.3f}", ("s6_maps.py", "map_materials_full"))
# materials_bare no se valida: el empaquetado lo deriva de materials_full (joyas → piel)

print("atlas de sombras: neutros lejos de las piezas")
for r in ("wrist", "rings"):
    for mood in ("day", "night"):
        a = load(WORK / f"shadow_{r}_{mood}.png") * 1.45
        far = float(np.abs(a - 1)[:2].max())  # el borde del recorte debe quedar neutro
        check(f"shadow_{r}_{mood}", far < 0.02, f"desvío en el borde={far:.3f}", ("s4_shadows.py", None))

print(f"\n{len(fails)} fallas")
if fails and "--regen" in sys.argv:
    import subprocess
    from nb import CACHE
    for _, (script, prefix) in fails:
        for f in CACHE.glob(f"{prefix}*") if prefix else []:
            f.unlink()  # sin caché, la etapa vuelve a pedir la capa a Gemini
    for script in sorted({sc for _, (sc, _) in fails}):
        print("regenerando con", script)
        subprocess.run([sys.executable, script], check=False)
sys.exit(1 if fails else 0)
