"""Cliente mínimo de Nano Banana 3 (Interactions API) con caché en disco.

La clave se lee de .env.local y nunca se imprime.
"""
import base64, hashlib, io, json, os, sys, time
from pathlib import Path

from dotenv import load_dotenv
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env.local")
CACHE = ROOT / "pipeline" / "cache"
CACHE.mkdir(parents=True, exist_ok=True)

MODELS = ["gemini-nano-banana-3", "gemini-3-pro-image", "nano-banana-pro-preview"]
_client = None
import threading
_lock = threading.Lock()


def client():
    global _client
    with _lock:
      if _client is None:
        from google import genai
        _client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    return _client


def _enc(img: Image.Image):
    """PNG si es pequeña; JPEG q95 si es grande (límite de tamaño de la petición)."""
    b = io.BytesIO()
    if img.width * img.height > 2600 * 1600:
        img.save(b, "JPEG", quality=95)
        return base64.b64encode(b.getvalue()).decode(), "image/jpeg"
    img.save(b, "PNG")
    return base64.b64encode(b.getvalue()).decode(), "image/png"


def generate(name: str, prompt: str, images=(), size="2K", aspect=None, force=False, model=None) -> Image.Image:
    """Genera (o reutiliza de caché) una imagen. `images` = lista de PIL.Image de entrada."""
    out = CACHE / f"{name}.png"
    meta = CACHE / f"{name}.json"
    if out.exists() and not force:
        return Image.open(out)
    inputs = [{"type": "text", "text": prompt}]
    for im in images:
        data, mime = _enc(im.convert("RGB"))
        inputs.append({"type": "image", "data": data, "mime_type": mime})
    fmt = {"type": "image", "image_size": size, "mime_type": "image/png"}
    if aspect:
        fmt["aspect_ratio"] = aspect
    last = None
    for m in ([model] if model else MODELS):
        for attempt in range(3):
            try:
                t = time.time()
                r = client().interactions.create(
                    model=m, input=inputs, response_format=fmt,
                    generation_config={"thinking_level": "high"}, timeout=600, api_version="v1beta",
                )
                data = _extract(r)
                img = Image.open(io.BytesIO(base64.b64decode(data)))
                img.load()
                img.save(out)
                meta.write_text(json.dumps({"model": m, "size": size, "aspect": aspect, "secs": round(time.time() - t, 1),
                                            "px": img.size, "prompt": prompt, "inputs": len(images)}, indent=1))
                print(f"  [nb] {name}: {m} {size} -> {img.size} ({time.time()-t:.0f}s)", flush=True)
                return img
            except Exception as e:  # noqa: BLE001
                last = e
                msg = str(e)[:300]
                print(f"  [nb] {name}: {m} intento {attempt+1} falló: {msg}", flush=True)
                if "400" in msg[:20] or "404" in msg[:20]:
                    break
                time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"generación fallida {name}: {last}")


def _extract(r):
    oi = getattr(r, "output_image", None)
    if oi is not None and getattr(oi, "data", None):
        return oi.data
    # recorre outputs genéricos
    for o in getattr(r, "outputs", None) or []:
        d = getattr(o, "data", None)
        if d and (getattr(o, "type", "") == "image" or getattr(o, "mime_type", "").startswith("image")):
            return d
    raise RuntimeError(f"sin imagen en la respuesta: {str(r)[:400]}")


if __name__ == "__main__":
    im = generate("_test", "A single polished gold ring on cream linen, studio photo.", size=sys.argv[1] if len(sys.argv) > 1 else "1K", force=True)
    print(im.size)
