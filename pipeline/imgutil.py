"""Utilidades de imagen: alineación, filtro guiado, bloqueo de píxeles, color lineal."""
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "pipeline" / "work"
WORK.mkdir(parents=True, exist_ok=True)
PUBLIC = ROOT / "public" / "assets"


def load(p) -> np.ndarray:
    """RGB float32 0..1"""
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0


def save(a: np.ndarray, p, **kw):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    a = np.clip(a, 0, 1)
    Image.fromarray((a * 255 + 0.5).astype(np.uint8)).save(p, **kw)


def to_pil(a):
    return Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8))


def resize(a, w, h, interp=cv2.INTER_LANCZOS4):
    return cv2.resize(a, (w, h), interpolation=interp)


def lin(a):
    return np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


def srgb(l):
    l = np.clip(l, 0, 1)
    return np.where(l <= 0.0031308, l * 12.92, 1.055 * l ** (1 / 2.4) - 0.055)


def gray(a):
    return (a[..., 0] * 0.299 + a[..., 1] * 0.587 + a[..., 2] * 0.114).astype(np.float32)


def grad_mag(g):
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    m = np.sqrt(gx * gx + gy * gy)
    return m / (m.max() + 1e-6)


def align(src: np.ndarray, ref: np.ndarray, work_w=1600, use_features=False, mask=None):
    """Alinea src a ref (mismo tamaño de salida que ref). Devuelve (warp, H, ecc).
    use_features: SIFT+RANSAC primero (para cambios de iluminación fuertes)."""
    H_, W_ = ref.shape[:2]
    s = work_w / W_
    sw, sh = work_w, int(round(H_ * s))
    if src.shape[:2] != ref.shape[:2]:
        src = resize(src, W_, H_)
    src_r = resize(src, sw, sh, cv2.INTER_AREA)
    ref_r = resize(ref, sw, sh, cv2.INTER_AREA)
    m_r = None if mask is None else (resize(mask.astype(np.float32), sw, sh, cv2.INTER_AREA) > 0.5).astype(np.uint8)
    H = np.eye(3, dtype=np.float32)
    if use_features:
        sift = cv2.SIFT_create(6000)
        a8 = (gray(src_r) * 255).astype(np.uint8)
        b8 = (gray(ref_r) * 255).astype(np.uint8)
        a8 = cv2.createCLAHE(3.0, (8, 8)).apply(a8)
        b8 = cv2.createCLAHE(3.0, (8, 8)).apply(b8)
        ka, da = sift.detectAndCompute(a8, None)
        kb, db = sift.detectAndCompute(b8, m_r)
        if da is not None and db is not None and len(ka) > 20 and len(kb) > 20:
            mt = cv2.BFMatcher().knnMatch(da, db, k=2)
            good = [m for m, n in (p for p in mt if len(p) == 2) if m.distance < 0.75 * n.distance]
            if len(good) > 30:
                pa = np.float32([ka[m.queryIdx].pt for m in good])
                pb = np.float32([kb[m.trainIdx].pt for m in good])
                Hf, inl = cv2.findHomography(pa, pb, cv2.RANSAC, 3.0)
                if Hf is not None and inl.sum() > 25:
                    H = Hf.astype(np.float32)
    # Refinamiento ECC sobre magnitud de gradiente (robusto a cambios de color)
    ga = grad_mag(cv2.GaussianBlur(gray(src_r), (0, 0), 1.2))
    gb = grad_mag(cv2.GaussianBlur(gray(ref_r), (0, 0), 1.2))
    ecc = -1.0
    try:
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6)
        ecc, H2 = cv2.findTransformECC(gb, ga, H.copy(), cv2.MOTION_HOMOGRAPHY, crit, m_r, 5)
        H = H2
    except cv2.error:
        pass
    S = np.diag([s, s, 1]).astype(np.float32)
    Hfull = np.linalg.inv(S) @ H @ S
    out = cv2.warpPerspective(src, Hfull, (W_, H_), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT)
    return np.clip(out, 0, 1), Hfull, float(ecc)


def guided_filter(I, p, r, eps):
    """Filtro guiado (He et al.) con guía en gris."""
    if I.ndim == 3:
        I = gray(I)
    mean = lambda x: cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1))
    mI, mp = mean(I), mean(p)
    a = (mean(I * p) - mI * mp) / (mean(I * I) - mI * mI + eps)
    b = mp - a * mI
    return mean(a) * I + mean(b)


def feather(mask, px):
    if px <= 0:
        return mask
    return cv2.GaussianBlur(mask.astype(np.float32), (0, 0), px)


def lab_diff(a, b):
    la = cv2.cvtColor(a.astype(np.float32), cv2.COLOR_RGB2LAB)
    lb = cv2.cvtColor(b.astype(np.float32), cv2.COLOR_RGB2LAB)
    return np.sqrt(((la - lb) ** 2).sum(-1))


def bitlock(full, bare, thr=6.0, grow=0.006, soft=0.004):
    """Copia 'full' en 'bare' lejos de la joyería y sus sombras. Devuelve (bare_lock, región)."""
    W = full.shape[1]
    d = cv2.GaussianBlur(lab_diff(full, bare), (0, 0), W * 0.0008)
    reg = (d > thr).astype(np.uint8)
    reg = cv2.morphologyEx(reg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    k = max(3, int(W * grow) | 1)
    reg = cv2.dilate(reg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    r = np.clip(feather(reg, W * soft) * 1.3, 0, 1)[..., None]
    return full * (1 - r) + bare * r, r[..., 0]


def edge_overlap(mask, photo, band=2):
    """Fracción del borde de la máscara que cae sobre un borde real de la foto."""
    m = (mask > 0.5).astype(np.uint8)
    edge = cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
    if edge.sum() == 0:
        return 0.0
    g = grad_mag(cv2.GaussianBlur(gray(photo), (0, 0), 1.0))
    thr = np.percentile(g, 85)
    strong = cv2.dilate((g > thr).astype(np.uint8), np.ones((2 * band + 1, 2 * band + 1), np.uint8)) > 0
    return float((strong & edge).sum() / edge.sum())
