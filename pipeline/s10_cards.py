"""s10: imágenes de tarjeta para la tienda, recortadas de los primeros planos 4K ya generados.

Sin llamadas a la API. Por pieza y luz: recorte 4:5 centrado en la pieza → 800×1000 WebP.
También una imagen ancha para la sección del taller (macro del solitario corona).
"""
import json
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "public" / "assets"
OUT = ASSETS / "cards"
OUT.mkdir(exist_ok=True)

m = json.loads((ASSETS / "manifest.json").read_text())
for p in m["pieces"]:
    x, y, zw, _ = p["zoomRect"]
    # el primer plano cubre exactamente zoomRect: centro de la pieza en coordenadas del plato
    cu = (p["center"][0] - x) / zw
    cv = (p["center"][1] - y) / zw
    for mood in ("day", "night"):
        im = Image.open(ASSETS / "closeups" / f"{mood}_{p['slug']}.webp").convert("RGB")
        W, H = im.size
        ch = int(H * 0.86)
        cw = int(ch * 0.8)
        left = min(max(int(cu * W - cw / 2), 0), W - cw)
        top = min(max(int(cv * H - ch / 2), 0), H - ch)
        card = im.crop((left, top, left + cw, top + ch)).resize((800, 1000), Image.LANCZOS)
        card.save(OUT / f"{mood}_{p['slug']}.webp", quality=80, method=6)

for mood in ("day", "night"):
    im = Image.open(ASSETS / "macro" / f"{mood}_r4_crown_solitaire.webp").convert("RGB")
    im.resize((1600, round(1600 * im.height / im.width)), Image.LANCZOS).save(OUT / f"atelier_{mood}.webp", quality=80, method=6)

print("tarjetas:", len(list(OUT.glob("*.webp"))))
