# Blueprint: interactive 4K WebGL2 layered product showcase

This blueprint comes from the "Aurelia Fine Jewellery" build. A hand and forearm wear 4 bracelets and 6 rings. The viewer puts on and takes off each piece, with real contact shadows and glints. The scene switches between day and night. Each piece opens in a 4K close-up with a product panel. Holding Space shows the "perception" maps (normals, depth, materials, instances).

All file names, numbers and formulas come from this repo. A `{placeholder}` marks the parts that change per vertical.

---

## 0. Core idea in one paragraph

Generate **one hero photograph** that shows every piece. Then make every other image an **edit of that photograph**:
- the second mood,
- the "bare" plate with no pieces,
- one "solo" plate per piece,
- the maps,
- the close-ups.

An image model keeps the framing when it edits, and does not keep it when it generates from scratch. So every layer lands on the same pixels after a light homography plus ECC alignment.

The browser then **composites** at runtime:
- `bare × per-piece shadow ratio` (multiply),
- per-piece mask cut from `full`,
- additive flares,
- a normal-driven glint,
- cursor sparkles.

Any subset of pieces then looks physically lit. This holds although the scene was never rendered in 3D.

---

## 1. Image pipeline (`pipeline/`, Python, offline)

### 1.1 Stack and API client (`pipeline/nb.py`)

- Python venv with `google-genai==3.9.0 numpy pillow opencv-python-headless python-dotenv scipy` (see `pipeline/requirements.txt`).
- The key lives in `.env.local` as `GEMINI_API_KEY`. `nb.py` loads it with `load_dotenv(ROOT/".env.local")`. It is never printed, logged or shipped. Generation runs only offline; the client bundle has no key.
- API: the **Interactions API** through `google-genai`:

```python
client.interactions.create(
    model=m,                                   # see MODELS below
    input=[{"type": "text", "text": prompt},
           {"type": "image", "data": b64, "mime_type": "image/png" | "image/jpeg"}, ...],
    response_format={"type": "image", "image_size": "4K" | "2K" | "1K",
                     "mime_type": "image/png", "aspect_ratio": "16:9" | "3:2" | "1:1" | "9:16"},
    generation_config={"thinking_level": "high"},
    timeout=600,
    api_version="v1beta",                      # v1 rejects image/png output (HTTP 400)
)
# result: r.output_image.data (base64); fallback: scan r.outputs for an image part
```

- `MODELS = ["gemini-nano-banana-3", "gemini-3-pro-image", "nano-banana-pro-preview"]` are tried in order. Each model gets 3 attempts with a `5 s × attempt` backoff. Retries stop at once on an HTTP **400/404**, because that model will not succeed.
  - `gemini-nano-banana-3` (NB3) is the primary for everything.
  - `gemini-3-pro-image` is the automatic fallback. In this build it ran twice: NB3 returned 400 "input token count exceeds 131072" for two large-input edits.
  - `nano-banana-pro-preview` returned 404 in this project.
- Input encoding in `_enc()`: an input image over 2600×1600 px is sent as **JPEG q95**, otherwise as PNG. This keeps the request under the size limit.
- **Thread safety:** a `threading.Lock` guards the lazy client creation. Without it, parallel threads raised "client has been closed". 4–6 calls in parallel (`ThreadPoolExecutor`) work fine.
- **Cache (most important rule):** `generate(name, prompt, images, size, aspect, force=False, model=None)` writes:
  - `pipeline/cache/{name}.png`,
  - `pipeline/cache/{name}.json`, holding `{model, size, aspect, secs, px, prompt, inputs}`.

  If the PNG exists, the function returns it with no API call. Every stage is therefore idempotent and can be re-run, and a crash or `402` never loses paid work.
- Latency: 30–130 s per call. Output sizes:

| `image_size` | 16:9 | 3:2 | 1:1 |
|---|---|---|---|
| 4K | 5440×3060 | 4992×3328 | — |
| 2K | 2720×1530 | 2496×1664 | — |
| 1K | — | — | ~1024² |

- Self-test: `python nb.py 1K` makes `_test.png`.

### 1.2 Shared image utilities (`pipeline/imgutil.py`)

| Function | What it does |
|---|---|
| `load/save/to_pil/resize` | float32 RGB in [0,1] |
| `lin/srgb` | sRGB ↔ linear (IEC 61966-2-1) |
| `gray`, `grad_mag` | luminance; Sobel magnitude |
| `align(src, ref, work_w=1600, use_features=False, mask=None) -> (warped, H, ecc)` | Optional SIFT(6000)+CLAHE+ratio 0.75+RANSAC 3.0 homography, for strong relighting. Then **ECC `MOTION_HOMOGRAPHY` on gradient magnitude** (σ 1.2, 200 iterations, eps 1e-6) at 1600 px wide, scaled back to full resolution. ECC on gradients is colour-invariant, so day can align to night. |
| `bitlock(full, bare, thr=6.0, grow=0.006, soft=0.004)` | Copies `full` into `bare` wherever the LAB difference (blurred σ = 0.0008·W) is under `thr`. The region is opened, dilated and feathered ×1.3. Outside the product region the bare plate is then **bit-identical** to full, which avoids drift when compositing. |
| `guided_filter(I, p, r, eps)` | He et al. filter; snaps mask edges to photo edges |
| `feather`, `lab_diff` | Gaussian feather; ΔE in LAB |
| `edge_overlap(mask, photo, band=2)` | Fraction of the mask boundary that lies on strong photo gradients (85th percentile) |

### 1.3 Stages, in order

| Stage | Script | Input → output | Calls (this build) | Size / aspect |
|---|---|---|---|---|
| s0 | `s0_candidates.py [n]` | text → `cache/cand_day_full_{0..n-1}` (hero, mood A, full) | 4 | 4K 16:9 |
| s1 | `s1_plates.py` | hero → `work/day_full.png`; 2× `BARE_EDIT` → `day_bare`; 2× `NIGHT_EDIT` → `night_full`; 2× `BARE_EDIT` of night → `night_bare`; also writes `jewel_region.npy` | 6 | 4K 16:9; inputs sent at 3840×2160 |
| s2 | `s2_tiles.py` | Crops two 3:2 "tiles" (regions of interest) from each master, then makes them pure super-resolution (`UPSCALE`) → `work/{wrist,rings}_{day,night}_full.png` at **3072×2048**. `BARE_EDIT` per tile → `_bare`. Writes `boxes.json`. | 8 | 4K 3:2 |
| s2b | `s2b_wrist_bare.py` | Re-makes the troublesome bare tile from a **crop of the clean master bare** | 2 | 4K 3:2 |
| s2c | `s2c_lock.py` | Re-locks the bare tiles with a generous region: `bitlock(thr=2.5, grow=0.03, soft=0.012)`, about 80 % coverage | 0 | — |
| s3 | `s3_masks.py` | NB3 instance segmentation per tile, 2 candidates → `work/mask_{01..10}.png` (2400×1600, tile space, soft) | 4 | 4K 3:2 |
| s4 | `s4_shadows.py` | Per piece and mood: "remove everything except piece i" → solo plate → ratio cell → atlases `work/shadow_{wrist,rings}_{mood}.png` | 20 (= N × 2) | 4K 3:2 |
| s5 | `s5_flares.py` | Black image with 4-point glints only → per-piece channels `work/flare_{r}_{mood}.png` (1536×1024) | 4 | 2K 3:2 |
| s6 | `s6_maps.py` | Normals, depth, materials × {full, bare} × 2 candidates → `work/map_{kind}_{v}.png` (1920×1080) | 12 | 2K 16:9 |
| s7 | `s7_detail.py closeups macros thumbs` | 4K close-up per piece per mood; 3/4 macro for hero pieces (night = edit of the day macro); thumbs = product cutout plus matte | 20 + 8 + 20 planned | close/macro 4K 16:9; thumbs 1K 9:16 or 1:1 |
| s7b | `s7b_offline.py` | **No API.** Thumbs = mask cutouts of the full tiles. Night macro = day macro with LAB mean/std transferred from the night close-up. Runs only where the Gemini output is missing. | 0 | — |
| validate | `validate.py [--regen]` | Checks alignment, masks, maps and atlases. Exit 1 on failure. `--regen` deletes the failing stage's cache entries and runs that stage again. | 0 / as needed | — |
| s9 | `s9_pack.py [plates masks maps detail]` | Packs everything into `public/assets/**` and `manifest.json` | 0 | — |

**Real count in this build: 84 successful generations.**
- 68 NB3 at 4K, 14 NB3 at 2K, 2 `gemini-3-pro-image` at 2K.
- We hit `402 payment_required` before the 4 night macros and the 20 thumbnail calls. The full plan was 108.

### 1.4 Why "full + bare + edit-for-second-mood" gives pixel alignment

1. Text-to-image is used **once**, for the hero. Every other plate is an **image-to-image edit** of the hero or of its crop. The prompt pins everything: *"Keep EVERYTHING else exactly identical pixel for pixel … Do not move or resize anything."* Edits keep the camera, so the residual drift is a small projective warp.
2. Each edit is aligned back to its source with `align()`. In practice the ECC on gradient magnitude is 0.99+ for upscales and 0.6–0.8 for heavy edits. Use `use_features=True` for relighting (day → night).
3. The bare plate is **bit-locked**: outside the product region it is `full`. Uncovering a piece can therefore only change pixels near that piece.
4. The second mood is an edit of mood A **full**. Its own bare plate is a `BARE_EDIT` of night full, not a relight of day bare. So `night_full` and `night_bare` share pixels exactly like the day pair.
5. Hi-res tiles are a pure super-resolution of the master crop, aligned to it (ECC 0.993–0.996). Masks, solos, flares and the bare tile are all made **in tile space**, so they share the tile's pixels.

### 1.5 Candidates and scoring

- **Hero (s0):** 4 candidates, chosen by eye. Criteria: every piece is present and separable, nothing overlaps, and the pieces sit where the layout needs them. Spending 4 calls here is the cheapest insurance in the pipeline.
- **Plate edits (s1):** 2 candidates each.
  - `day_bare`: highest ECC.
  - `night_full`: `struct_score` = gradient correlation inside `jewel_region`, the region where full and bare differ (`lab_diff > 10`, blurred σ3, dilated 9×9). It measures "did the products stay put?".
- **Masks (s3):** `score = purity + mean(edge_overlap) + 2·mean(area > 400 px) + 2·mean(centroid inside its box ± 5–8 %)`.
  - Purity is the fraction of pixels within 0.25 RGB distance of a palette colour or black.
  - Results: purity 0.999–1.0, edge overlap 0.82–1.0 in both moods.
- **Maps (s6):**
  - Normals: `struct + facing`, where `facing = 1 − |mean(top fifth) − (0.5, 0.5, 1)|`, i.e. the wall must face the camera.
  - Depth: `struct + 2·monotonic`, where monotonic means bottom > middle > top grey.
  - Materials: `struct + 2·legend_purity` (share of pixels within 0.2 of a legend colour).
  - `struct` = correlation of the blurred gradient magnitude against the photo.
- **Solo plates (s4):** `validate()` reports:
  - `keep`: gradient correlation inside the piece mask (0.84–0.95);
  - `others→bare` vs `others→full`: mean abs difference in the other pieces' masks. A good solo has `→bare` near 0.02–0.04 and `→full` near 0.18–0.25.

### 1.6 Budget formula

With N pieces, R tiles (regions of interest), H hero pieces with alt angles, 2 moods, 4 hero candidates and 2 candidates per edit or map:

```
calls = 4 (hero) + 6 (bare A ×2, mood B ×2, bare B ×2)
      + 4R (tile full + tile bare, both moods) + 2R (seg ×2 per tile) + 2R (flares)
      + 2N (solos) + 12 (3 maps × full/bare × 2) + 2N (close-ups)
      + 2H (macros) + 2N (thumb + matte)
      = 22 + 8R + 6N + 2H        (+ re-dos, budget 10–15 %)
```

- This build: N=10, R=2, H=4 → 22 + 16 + 60 + 8 = **106**, plus 2 bare re-dos = 108 planned; 84 ran.
- Wall time is about calls × 60 s / 5 parallel, so ~20–25 min of generation.
- Cost: `calls_4K × price_4K + calls_2K × price_2K + calls_1K × price_1K`. Check current Gemini pricing and **top up prepaid credits to at least 1.3× the estimate before s0.**

### 1.7 Modular execution and surviving a 402

- Every call is cached by name, so re-running a stage costs only the missing items.
- Run stages as separate processes with `nohup … > work/sX.log`, and tail the logs.
- **Order work cheapest and most essential first.** s7 ran `closeups → macros → thumbs`, so the 402 killed the thumbs. Put small, must-have assets (thumbs) before optional ones (alt angles).
- Keep an **offline fallback per optional asset** (`s7b_offline.py`). It derives the asset from existing Gemini layers and only fills gaps: `if not (CACHE/f"...").exists()`.
- `validate.py --regen` maps each failure to its cache prefix (`tile_…`, `seg_…`, `map_…`). It deletes those entries and re-runs only that stage.
- `.gitignore`: `.env.local`, `.env*.local`, `node_modules/`, `dist/`, `ref/`, `.venv/`, `pipeline/cache/` (1.5 GB), `pipeline/work/` (0.7 GB), `screenshots/ref/`, `__pycache__/`.

---

## 2. Prompt templates (generalized from `pipeline/prompts.py` and the stage files)

`{placeholders}` are per vertical. Keep the bold constraint sentences verbatim; they are what make the edits pixel-locked.

### 2.1 Hero plate, mood A (`SCENE + PIECES`) — text→image, 4K 16:9, 4 candidates

```
{Category} editorial campaign photograph, 16:9 landscape, photographed with a medium-format camera and a {100mm}
lens at f/8, camera at {height} looking straight at {subject side}. {Subject description and exact pose, with
positions as % of frame width/height: "enters from the left edge at mid height", "wrist at about 22-33% from the left
edge", "fingertips at about 75-86%"}. The far edge of the {surface} is a straight horizontal line at about {49}% of the
frame height. Behind it is {background mood A}. {Light direction and quality} casts soft natural contact shadows of
{subject} on the {surface}. {Material realism details}. Calm, minimal, premium, photorealistic, tack-sharp, no text,
no logo.
{Subject} wears/holds exactly {N} {pieces}, spaced slightly apart, each {how it is seen}: (1) {piece 1: metal/colour,
construction, stones/finish}; (2) …; ({N}) … (this one is closest to {landmark}).
{Explicit negatives: "The thumb is tucked under the hand and not visible."} {Highlight cue: "Diamonds sparkle with
small crisp highlights."}
```

Rules:
- Use **exact counts** ("exactly four").
- Give an **ordinal position and a landmark** for each piece.
- Keep the pieces **spaced apart**, because touching pieces break segmentation and solo edits.
- Give **% positions** so later crops and zoomRects are predictable.

### 2.2 Mood B edit (`NIGHT_EDIT`) — image→image from hero full, 4K 16:9, 2 candidates, align with features

```
Relight and restage this exact photograph as {mood B scene}. Keep the {subject}, every {piece}, the pose, the camera,
the framing and every contour EXACTLY the same pixel for pixel; do not move, resize, add or remove anything on the
{subject}. Replace the {background A} with {background B, out of focus, specific props, bokeh}. Replace the {surface A}
with {surface B with reflections}, its far edge at the same height. {Light B direction/colour} gives the {subject} a
{glow} and makes the {materials} {sparkle}. Same photographic quality.
```

### 2.3 Bare plate (`BARE_EDIT`) — image→image from full (master or tile), 4K, 2 candidates

```
Remove ALL {pieces} from this photograph: every {piece type 1} and every {piece type 2}. Where each piece was,
reconstruct natural continuous {underlying surface: skin / fabric / seat leather / desk} with the same tone, texture
and lighting, and remove the shadows and reflections the {pieces} cast on the {subject} and on the {surface}. Keep
EVERYTHING else exactly identical pixel for pixel: {list of fixed elements}, lighting, colour and framing. Do not move
or resize anything.
```

Fallback for a bare tile with "imprints" (`s2b`): crop the **clean master bare** and super-resolve it:

```
This is a crop of a high-end photograph of a bare {subject part}. Re-render it as an ultra-high-resolution image with
crisp true detail ({micro textures}). The {surface} must be completely clean and continuous: no marks, bands, dents,
imprints or {tan lines} from {pieces}. Keep the composition, framing, every contour, colour and the lighting exactly
identical. Do not add, remove or move anything.
```

### 2.4 Tile super-resolution (`UPSCALE`, s2) — 4K 3:2

```
This is a crop of a high-end {category} campaign photograph. Re-render it as an ultra-high-resolution image with
crisp, true fine detail: {micro details of products}, {micro details of subject}, {surface texture}. This is a pure
super-resolution: keep the composition, framing, every position, contour, shape, colour and the lighting exactly
identical. Do not add, remove, move or restyle anything.
```

### 2.5 Per-piece instance masks (s3) — 4K 3:2, 2 candidates per tile

The palette is `PAL = ["#FF0000","#00FF00","#0000FF","#FFFF00","#FF00FF","#00FFFF"]`, at most 6 pieces per tile. Add tiles if you have more pieces. Point and box use `[y, x]` normalized 0–1000.

```
Generate a flat-color segmentation map aligned 1:1 with this image, same framing and size. Segment only the exact
object specified by each entry (box_2d and point use [y, x] coordinates normalized 0-1000) using its exact
mask_hex_color: cover the entire {piece}, all of its {sub-parts: metal, links, prongs, stones}, and nothing else (no
{subject surface}, no shadow). Render everything else pure black (#000000). No outlines, no shading, no gradients, no
original textures, just crisp solid flat color masks: [{"label": "...", "point": [y,x], "box_2d": [y0,x0,y1,x1],
"mask_hex_color": "#FF0000"}, ...]
```

Post-processing, in order:
1. `decode`: nearest palette colour or black; record purity.
2. `clean`: open 3×3, close 5×5, keep components ≥ 4 % of the largest.
3. `refine`: `guided_filter(photo, blur(m, 1.0), r=3, eps=2e-3)`, remap `(soft−0.2)/0.6`, max with `blur(m, 0.8)` inside a 3×3 dilation.

Verify on **both moods** (`edge_overlap ≥ 0.75`; this build got 0.82–1.0).

### 2.6 Solo plate for shadow ratio atlases (s4) — 4K 3:2, one per piece per mood

```
Remove every {piece} from this photograph EXCEPT the {label}. Keep the {label} exactly as it is, in exactly the same
place and size, together with its natural contact shadow and the {warm} light it reflects onto the {subject surface}.
Where the removed pieces were, reconstruct natural clean {surface} and remove their shadows. Keep everything else
identical pixel for pixel; do not move, resize or restyle anything.
```

Ratio cell (`ratio_cell(pid, solo_aligned, bare)`, final tuned version), with `CELL = (1024, 682)` and `RATIO_MAX = 1.45`:

```
σ = 4.0 (large pieces) | 2.5 (small)          # blur before ratio, kills texture mismatch
q = clip(lin(blur(solo)) / max(lin(blur(bare)), 2e-3), 0.05, 1.45)
dist = distanceTransform(outside mask>0.3);  reach = 0.10·CELLw (large) | 0.07·CELLw (small)
q /= median(q over ring 1.5·reach < dist < 3·reach)      # removes global exposure drift of the edit
qL = dot(q, [0.2126, 0.7152, 0.0722]);  q = qL·(1 + 0.3·(q/qL − 1))   # mostly luminance, 30 % chroma
dev = max_c |q−1|;  q = 1 + (q−1)·clip((dev−0.05)/0.08, 0, 1)        # noise floor
q = 1 + (q−1)·exp(−(dist/reach)²)                                     # influence falloff
q = min(q, 1 + 0.35·exp(−(dist/(0.4·reach))²))                         # bounce only hugging the piece
q = 1 + (q−1)·clip(edgeDist/(0.08·CELLh), 0, 1)                       # neutral cell border
q = lerp(q, 1, blur(dilate(mask,3×3),1.0))                            # neutral inside the piece
atlas cell = q / RATIO_MAX                                            # stored, 1.0 → 0.69
```

Atlas layout: tile 1 (4 pieces) is 2×2 = 2048×1364; tile 2 (6 pieces) is 3×2 = 3072×1364. Index = `id−first`, column = `j % cols`, row = `j / cols`.

### 2.7 Highlights / glints (s5) — 2K 3:2

```
Generate an image aligned 1:1 with this photograph, same framing, that is pure black (#000000) everywhere except
small bright four-point star sparkles: thin soft cross-shaped light glints with a tiny bright core, placed exactly on
the brightest {stone facets / chrome edges / glass highlights} and specular highlights of the {products}. Only the
glints, no {subject}, no {products}, no other content, no text.
```

Post-processing:
- `f = clip((gray−0.05)/0.95, 0, 1)^1.4`.
- Assign f to each sparkling piece channel with `blur(dilate(mask>0.3, 2 % width), k/3)`.
- Log "energy inside pieces"; 0.66–0.69 here. Under ~0.5 means the glints are in the wrong place.
- Pack wrist RG = ids 1, 4 and rings RGB = ids 6, 8, 10. Choose the pieces that really sparkle.

### 2.8 The four perception maps (s6) — 2K 16:9, full and bare, 2 candidates each

**Normals** (verbatim contract):

```
Generate a camera-space 3D surface normal map aligned 1:1 with every pixel of this image (+x right, +y up, +z toward
viewer; R=(1-nx)/2*255, G=(1+ny)/2*255, B=(1+nz)/2*255): camera-facing (+Z) is light blue (128,128,255), left (-X)
is pinkish red (255,128,128), right (+X) is teal (0,128,128), up (+Y) is light green (128,255,128), down (-Y) is
purple (128,0,128), stripping away lighting, shadows, and textures. Keep the exact framing and silhouettes.
```

The shader decodes `N = normalize(vec3(-n.r, n.g, n.b))` with `n = tex*2−1`, which matches R = (1−nx)/2.

**Depth** (log scale; set the two distances for your scene):

```
Generate a metric depth map aligned 1:1 with every pixel of this photograph, same framing and silhouettes. Encode
depth as smooth grayscale on a logarithmic scale: the nearest surface ({near object}, {0.32} m from the camera) is
pure white (255) and {2.46} m ({far object}) is pure black (0); the {subject} and {products} are at roughly {0.45-0.6} m,
mid-light grey. The {surface} gets steadily darker toward its far edge. Strip away all colour, texture, lighting,
reflections and shadows; {products} take the depth of their own surface; keep crisp depth edges at silhouettes.
No text, no legend.
```

Decode: `t = 1 − gray` (0 = near), metres = `dMin·(dMax/dMin)^t`. This build used `depthMinM = 0.317` and `depthMaxM = 2.4586`.

**Materials** (one flat colour per class; `LEGEND` order = class index 0..6):

```
Generate a flat-color material segmentation map aligned 1:1 with every pixel of this image, same framing. Paint every
pixel with exactly one of these colours by material: #0000FF for {background}; #00FF00 for {surface}; #FF8000 for
{subject material}; #FF00FF for {secondary subject material}; #FFFF00 for {product material 1}; #00FFFF for {product
material 2}; #FFFFFF for {product material 3}. Follow the exact silhouettes, including thin {fine parts}. No outlines,
no shading, no gradients, no original textures, no black, just crisp solid flat colour regions.
```

Only the **full** variant is reliable. Derive bare from full: `mb = where(mf ≥ first_product_class, subject_class, mf)` (§6).

**Instances** need no generation. They come from the s3 masks projected to image space (`image_space_masks()`), with the highest mask > 0.5 winning.

### 2.9 4K close-up of one piece (s7 `closeup_prompt`) — input = master crop at `zoomRect`, resized to 3840×2160; output 4K 16:9; aligned to the crop

```
This is a crop of a {category} campaign photograph. Keep ONLY the {label}; remove every other {piece} and reconstruct
clean natural {surface} where they were, removing their shadows. Re-render the result as an ultra-detailed 4K macro
photograph: {micro details}. Keep the {label}, the {subject}, the framing, every contour, the colours and the lighting
exactly identical in position and size. Do not move, resize or restyle anything.
```

Make it for **both moods** (crop each mood's master). ECC was 0.62–0.85.

### 2.10 Alt angle (three-quarter macro) — input = day close-up; 4K 16:9; hero pieces only

```
Photograph this same {label} on the same {subject} from a different camera angle: a closer three-quarter macro view
from slightly above and to the side, showing the depth, the side profile and the {setting/construction} of the piece
with crisp {stones} and reflections. Same {subject}, same {piece} and nothing else worn, same lighting, same surfaces
and background, shallow depth of field, {category} editorial photograph, 16:9.
```

Mood B alt angle = edit of the day macro (`MACRO_NIGHT`):

```
Relight this exact photograph as {mood B scene}: {light}, {background}, {surface}. Keep the {subject}, the {piece},
the pose, the camera angle and the framing exactly identical.
```

### 2.11 Thumbnails (tray) — 1K, 9:16 for tall pieces, 1:1 otherwise; input = crop around bbox (+35 % x, +15 % y)

```
Create a clean e-commerce product cutout of only this {label}: the exact same design, {material} colour and {details},
shown alone without any {subject}, {pose: "standing as a vertical oval band seen from the side" | "standing upright,
seen in three-quarter front view with the stone on top"}, centered and filling the frame, on a pure flat white #FFFFFF
background, soft even studio light, no shadow, no reflection, no text.
```

Then make a matte from that output:

```
Generate a matte of this image aligned 1:1: the {piece} pure white (#FFFFFF), including every {sub-part}, and
everything else pure black (#000000). Crisp edges, no gray, no gradients.
```

Alpha = `max(blur(matte, 0.7), clip((1 − min_rgb)·6, 0, 1)·(matte > 0.05))`. Crop to alpha > 0.08 plus 6 px, then scale to **height 280**.

Offline fallback (`s7b_offline.thumb`), which matches what the reference ships: the mask cutout of the full tile with alpha = `blur(mask, 0.8)`, crop plus 12 px, height 280.

---

## 3. Packing (`s9_pack.py`) and `manifest.json`

### 3.1 Files and encodings (`public/assets/`)

| Path | Size | Format | Encoding |
|---|---|---|---|
| `plates/base_{mood}_{full,bare}.webp` | 3840×2160 | WebP q90 | sRGB photo |
| `plates/{tile}_{mood}_{full,bare}.webp` | 3072×2048 | WebP q92 | hi-res tile; bare = s2c bit-locked |
| `shadow/shadow_{tile}_{mood}.webp` | 2048×1364 / 3072×1364 | WebP q95 | linear ratio / `ratioMax` (neutral = 0.69) |
| `flare/flare_{tile}_{mood}.png` | 1536×1024 | PNG | one channel per sparkling piece |
| `masks/masks_wrist.png` | 2400×1600 | PNG RGBA | R,G,B,A = ids 1..4 (soft) |
| `masks/masks_rings_a.png` / `_b.png` | 2400×1600 | PNG RGBA / RGB | ids 5..8 / ids 9,10 in R,G |
| `maps/maps_id_mat.png` | 2720×1530 | PNG RGB | **R = instance id (0 = none)**, **G = matFull \| matBare<<3** (3 bits each), B = 0 |
| `maps/maps_depth.png` | 1920×1080 | PNG RGB | **RG = 16-bit full depth `t`** (R high byte, G low byte), **B = 8-bit bare depth `t`** |
| `maps/normals_{full,bare}.webp` | 1920×1080 | WebP q94 | normal contract above |
| `maps/lookup_hit.png` | 680×383 | PNG RGB | CPU hit-test and readout: R = id (3×3-dilated for thin parts), G = mat byte, B = depth8 (full where id > 0, else bare) |
| `closeups/{mood}_{slug}.webp` | 3840×2160 | WebP q88 | plate that exactly covers `zoomRect` |
| `macro/{mood}_{slug}.webp` | 2720×1530 | WebP q88 | alt angle, hero pieces |
| `thumbs/{slug}.png` | h = 280 | PNG RGBA | tray cutouts |

Depth cleanup in `maps()`:
1. `t = 1 − gray(NB3 depth)`.
2. 5×5 median in 16 bit.
3. `bilateralFilter(d, 9, 0.03, 6)`.
4. Background class pixels (`mat == 0`) get **one smooth value per row**: the row mean over the background, blurred σ20 vertically.

Sparkles (`sparkles()`):
- Local maxima of the day luminance (blur σ1.2, 25×25 dilation, > 0.55) inside mask > 0.6.
- Per-piece quota `{1:6, 2:5, 3:3, 4:7, 5:3, 6:5, 7:2, 8:5, 9:3, 10:5}`; at most 48.
- Each entry is `[u, v, size, id]`, with size 0.0055 (bracelets) or 0.0045 (rings).

66 files, 21 MB. Counting channels and atlas cells, the showcase has ~95 layers.

### 3.2 Piece geometry (`geom.piece_geom`)

These values come from the mask, in image-normalized coordinates (`IMG = 2720×1530`):
- `center` = mean of mask pixels; `bbox = [u0, v0, u1, v1]`; `pixelCount` = in-plate pixels.
- `zoomRect = [x, y, zw, zw]` (w = h in normalized units, because image and viewport are both 16:9):
  - large piece: `zw = 0.39`, piece at 36 % from the left, panel on the right;
  - small piece: `zw = 0.29`, piece at 64 % from the left, panel on the left;
  - `y = cy − 0.5·zw`, clamped to [0, 1−zw].

### 3.3 `manifest.json` (abbreviated real example)

```json
{
 "width": 2720, "height": 1530,
 "depthMinM": 0.317, "depthMaxM": 2.4586,
 "wristBox": [0.06147, 0.37176, 0.37744, 0.44733],
 "ringsBox": [0.48644, 0.28469, 0.37878, 0.44893],
 "ratioMax": 1.45,
 "tileSize": [3072, 2048],
 "pieces": [
  {"id": 8, "slug": "r4_crown_solitaire", "category": "Rings", "hero": true,
   "name": "Crown Round Solitaire", "metal": "18k White Gold",
   "stones": "1.50 ct Round Brilliant, E VVS1", "price": "$11,800",
   "desc": "An open four-prong crown lifts a round brilliant clear of a slim white gold band.",
   "vizColor": [168, 156, 236],
   "center": [0.67139, 0.45429], "bbox": [0.65776, 0.41811, 0.68743, 0.51575],
   "zoomRect": [0.48579, 0.30929, 0.29, 0.29], "pixelCount": 5211, "panelSide": "left",
   "macros": {"day": "./assets/macro/day_r4_crown_solitaire.webp",
              "night": "./assets/macro/night_r4_crown_solitaire.webp"}}
 ],
 "sparkles": [[0.20993, 0.41961, 0.0055, 1], [0.19301, 0.54706, 0.0055, 1]]
}
```

Generalization:
- Rename `wristBox` / `ringsBox` to a `tiles: [{name, box, pieceIds}]` array.
- Rename `metal` / `stones` to the vertical's panel fields (§5).

---

## 4. WebGL2 engine (`src/`, Vite + TypeScript, no framework)

### 4.1 Files

| File | Role |
|---|---|
| `src/shaders.ts` | `VERT`, `PHOTO_FRAG`, `DETAIL_FRAG`, `OPTICS_FRAG`, plus shared `COVER`, `GRADE` |
| `src/renderer.ts` | `class Renderer`: `load(manifest)`, `preloadPlate(slug, mood)` (LRU of 4), `hasPlate`, `resize`, `screenToImage(x, y, zoomRect)`, `render(state)` |
| `src/main.ts` | State machine, tweens, input, `Lookup` (CPU hit-test), tray, close-up panel, bag, optics, test mode |
| `src/types.ts` | `Rect, Mood, Piece, Manifest, Tuning, RenderState` |
| `index.html`, `src/style.css` | DOM UI over the canvas |

- Context: `webgl2` with `{alpha:false, antialias:true, depth:false, stencil:false, powerPreference:"high-performance"}`.
- Photo textures: mipmaps plus anisotropy ≤ 8. Masks and atlases: linear. `maps_id_mat` and `maps_depth`: **NEAREST**, because they are bit-packed.

### 4.2 Programs

All programs draw a full-screen triangle (`gl_VertexID` trick, 3 vertices, no buffers). `COVER.coverUv(s)` applies object-fit cover, then the camera: `uv = uZoomRect.xy + s·uZoomRect.zw`.

1. **`PHOTO_FRAG`**, the composite. This is the main program.
2. **`DETAIL_FRAG`**: draws a close-up plate inside `uPlateRect` (= the piece's `zoomRect`) with `textureGrad(…, dFdx·0.62)` for sharpness, and `discard`s outside it.
3. **`OPTICS_FRAG`**: the perception layer, scissored to the right of the split.

### 4.3 `PHOTO_FRAG` compositing order and math

Uniforms:
- Textures: `uBaseFull/uBaseBare/uWristFull/uWristBare/uRingsFull/uRingsBare`, `uMasksWrist/uMasksRingsA/uMasksRingsB`, `uShadowWrist/uShadowRings`, `uFlareWrist/uFlareRings`, `uNormFull`.
- Tile boxes: `uWristBox`, `uRingsBox`.
- Global scalars: `uRatioMax`, `uOutAlpha`, `uIsNight`, `uAllOn`, `uTime`.
- Per-piece arrays: `uPieceAlpha[11]`, `uPieceScale[11]`, `uPieceCenter[11]`, `uPieceBbox[11]`.
- Hover glint: `uHoverId`, `uHoverSweep`, `uHoverHold`, `uGlintParams` (strength, base, spec, band), `uGlintExtra` (shininess, lift, liftNight), `uGlintWarm`, `uGlintCool`.
- `uLightParams` (flare, shadowStrength, shadowFloor, bounce).
- Cursor sparkles: `uCursor` (u, v, presence), `uSparkles[48]`, `uSparkleCount`.
- `uGrade` (EV, contrast, warmth, saturation).

Steps:
1. `samplePlate()`: base plate, then each hi-res tile mixed on top with `boxBlend = smoothstep(0, 0.032, distance to tile edge)`. Tiles use a mip bias `tileBias() = 0.55` when `zoomRect.w < 0.65`, so they stay sharp when zoomed.
2. **All worn and at rest** (`uAllOn ≥ 0.999`): output the literal `full` plate, with no compositing error.
   `allOn = smooth(0.92, 1, minAlpha)·(1 − smooth(0, 0.035, max|scale−1|))`.
3. Otherwise, **shadow / bounce** in linear light, from tuning `light = {flare 0.64, shadowStrength 0.76, shadowFloor 0.16, bounce 1}`:
   ```
   r_i   = mix(1, atlas_i(uv)·ratioMax, alpha_i)
   dark  = Π min(r_i, 1)              bounce = Σ max(r_i − 1, 0)
   lit   = bareLin · ( max(dark^0.76, 0.16) + min(bounce·1.0, 0.48) )
   lit  += 0.64 · Σ flare_i · tint_i · smoothstep(0.08, 0.92, alpha_i)    // warm = #fff0cc, cool = #f2faff
   col   = toSrgb(lit)
   ```
4. **Pieces**, drawn back to front (`ORDER = 1,2,3,4,10,8,9,6,7,5`, from the reference's ring order). Each piece is clipped to its bbox ± (0.014, 0.024). With `p = popUv(id, uv) = center + (uv − center)/scale`:
   `col = mix(col, fullTile(p), mask_id(p)·alpha_id)`. The top piece is the last one with mask > 0.45.
5. `col = mix(col, fullV, uAllOn)`.
6. **Hover glint** (normal-driven light sweep) on the top piece when it equals `uHoverId` and alpha > 0.85:
   ```
   s    = 0.78·vLocal + 0.22·uLocal                     // diagonal sweep coordinate in the bbox
   band = exp(−((s − sweep)/0.16)²)                     // sweep tweens −0.2 → 1.45 in 700 ms
   N    = normalize(vec3(−n.r, n.g, n.b)), n = normalsFull·2−1
   L    = normalize(vec3(mix(−0.45, 0.55, k), mix(0.68, −0.22, k), 0.85)), k = clamp(sweep, 0, 1)
   H    = normalize(L + (0,0,1));  spec = max(N·H, 0)^45
   glint = band·(0.24 + 1.02·spec)·0.30
   lift  = hold·(0.045 + 0.025·isNight)·0.30
   col   = min(1, col·(1 + lift) + tint·glint)
   ```
7. **Cursor sparkles**, for each `sp = [u, v, size, id]` with the piece worn and at rest:
   ```
   near = exp(−(|(cursor − sp.xy)·(aspect, 1)| / 0.11)²)
   tw   = 0.55 + 0.45·sin(time·(2.1 + fract(sp.x·91.7)·2.6) + sp.y·211)
   size = sp.z·4·(0.6 + 0.6·near), at least 3 screen px          // px = |(dFdx(uv).x·aspect, dFdy(uv).y)|·0.7071
   star(d, size): d /= size; rays = e^(−9|x|)e^(−0.9|y|) + e^(−9|y|)e^(−0.9|x|);
                  diag = 0.35(e^(−14|x−y|) + e^(−14|x+y|))e^(−2.2r); return rays·e^(−0.7r) + diag + 1.4e^(−30r²)
   col  = min(1, col + Σ tint·star·near·tw·alpha · presence·1.5)
   ```
8. `outColor = vec4(applyGrade(col), uOutAlpha)`. The day grade is `[0, 1, 0, 1.09]` (+9 % saturation).

### 4.4 Day/night crossfade

- `S.night` tweens 0 ↔ 1 over **750 ms**.
- `render()` draws the day pass at alpha 1, then the night pass with blend alpha `S.night`. Only one pass runs when the value is ≤ 0.001 or ≥ 0.999.
- Both moods' textures stay resident.
- The UI inverts through `#app[data-mood="night"]` CSS variables (ink colour, panel colour). Panel colours: day `251,237,218 @0.63`, night `53,19,8 @0.77`.
- `D` / `N` keys switch moods.

### 4.5 Camera, parallax and close-up

- **Camera** = `baseRect` (normalized image rect).
- **Parallax** is a gentle camera pan, not depth-based:
  ```
  k = amt·(0.012 stage | 0.03 detail)
  view = [x + w·k·(1 + pan.x), y + h·k·(1 + pan.y), w(1−2k), h(1−2k)]
  ```
  `amt`, `pan.x` and `pan.y` ease 6 % per frame toward the pointer.
  Upgrade path to true depth parallax: offset `uv += pan·k·(1 − t_depth)·0.5` in `PHOTO_FRAG`, sampling `maps_depth` RG. Near pixels then move more. Inpaint the edges with the bare plate.
- **Open close-up** (`openDetail(piece)`):
  1. Preload the plate (up to 220 ms).
  2. Isolate the piece: every other alpha → 0 over 240 ms.
  3. Tween `baseRect → piece.zoomRect` over **460 ms** with `easeInOutQuart`.
  4. During the zoom, the plate blend = `smoothstep(0.14, 0.86, n)`.
  5. When the plate fully covers the view, only `DETAIL_FRAG` draws.
  6. Then show the panel and preload the other mood and the next piece.
- **Close** tweens back to `[0,0,1,1]` over 420 ms.
- **Panel** fields: title, description, METAL, STONES, VIEW (`4K macro` / `Three-quarter macro`), PRICE, alt-angle thumbnail, PURCHASE, SHOW WITH STACK / SHOW SOLO, RETURN TO HAND, prev/next. The panel is 648 px wide, sits on `panelSide`, and uses a 6-stop gradient with a 7 px backdrop blur.
- **Show with stack** sets `solo = false`, plate blend 0, and returns the worn set to the zoomed composite.

### 4.6 Tray, toggles and bag

- **Tray:** 10 thumbnails, 68/66 px. A single click (170 ms window) toggles a piece; a double click inspects it. Keys `1..0` toggle pieces. Pieces not worn show a grayscale outline filter.
- Tween timings (easings: `easeOutBack = 1 + 2.95(t−1)³ + 1.95(t−1)²`, `easeInQuad`, `easeOutCubic`, `easeInOutQuart`):

| Action | Scale | Alpha |
|---|---|---|
| Toggle on | 0.8 → 1, 240 ms, `easeOutBack` | 105 ms |
| Toggle off | → 0.84, 135 ms | 125 ms, `easeInQuad` |
| Wear all | 0.91 → 1, 380 ms | 340 ms |
| Clear all | — | 18 ms stagger |

- **Bag:** a 390 px drawer. PURCHASE adds the piece and opens the drawer after 260 ms. Rows have qty ± and Remove; the subtotal is shown. Checkout is disabled in the preview ("Private preview, checkout is disabled.").

### 4.7 Perception divider (hold Space)

- Holding Space, or `optics=1` pinned, tweens `opticsAlpha` over **150 ms**.
- The split handle can be dragged; it defaults to 0.22 of width (test 0.42).
- `OPTICS_FRAG`:
  - `layer 0`: the part right of `uOpticsSplit` is cut into 4 bands: Normals | Depth | Materials | Instances, with 0.75 px hairlines.
  - `live = smoothstep(0.35, 0.65, max over worn pieces(mask·alpha))`. Every map switches between its full and bare version per pixel, so **the maps reflect the worn pieces**.
  - **Normals:** `mix(normalsBare, normalsFull, live)`.
  - **Depth:** `t = mix(B, (R·255·256 + G·255)/65535, live)`, shown through a 5-stop ramp (cream → copper → wine → slate → navy), with iso lines `smoothstep(0.955, 0.995, |fract(18t) − 0.5|·2)·0.14`.
  - **Materials:** `G & 7` (live) or `(G >> 3) & 7` (bare). A 7-colour palette with a +16 % white edge where the neighbouring class differs.
  - **Instances:** dark photo luminance `lum·0.28 + 0.03`, with the piece's `vizColor` mixed at 0.94 (lightened 28 % on hover).
- **Readout tooltip** ("0.49 m / Skin"; "Crown Round Solitaire · Diamond" on a piece):
  - Done **on the CPU**, not with `readPixels`. `Lookup` decodes `lookup_hit.png` once into an ImageData buffer.
  - `sample(u, v)` returns `{id, matFull, matBare, depth = dMin·(dMax/dMin)^(B/255)}`.
  - The tooltip is fixed-positioned at the pointer + (18, 20), clamped to the viewport.
  - The same lookup does hover and click hit-testing (`hit()` scans 2-px rings for any worn id).
- **Optics bar** (optional, pinned): COMPOSITE / SURFACE NORMALS / METRIC DEPTH / MATERIALS / INSTANCES. It sets `uOpticsLayer` 0..4.

### 4.8 Test mode (screenshots)

- Any of `screenshot, mood, stack, wearall, detail, optics, hold, bag, hover, cursor, pop` turns on test mode. Tweens then become instant, `requestAnimationFrame` is not used, and the final state is rendered twice. Then `document.body.id = "screenshot-ready"`.
- Before that final render, recompute `S.zoomRect = viewRect()`, because the frame loop is not running.
- With `cursor=`, set `ptrIn = true`; otherwise the sparkle presence decays to 0.

---

## 5. What changes per vertical and what stays

**Constant:**
- the s0…s9 structure, cache, `align`, `bitlock`, the validators and packing formats;
- all four shaders, the composite math, the tweens, test mode and `shots.mjs`;
- the UI shell (tray, panel, bag, optics).

**Changes:**
- the prompts' `{placeholders}`;
- `PIECES` (labels, points, boxes), the tile boxes, `LEGEND` and the material names;
- the depth near/far distances;
- `CATALOG` / panel fields, `vizColor`;
- `isWhiteMetal` → a generic "cool tint" flag read from the manifest;
- `ORDER` (draw order: far → near);
- the `zoomRect` widths.

| Vertical | "Pieces" (toggled layers) | Mood A / Mood B | Reactive effect | Materials palette (7 classes) | Close-up panel fields |
|---|---|---|---|---|---|
| Watches | watch on wrist, strap variants, bracelet, ring, cufflinks; or several watches on a valet tray | morning desk / evening bar | crystal glint sweep, sparkles on indices and bezel | background, surface, skin, strap leather, steel, gold, sapphire crystal | Case, Movement, Water resistance, Strap, Price |
| Sneakers | shoe pairs, laces, socks, insoles; or 4–6 shoes on a plinth step | studio daylight / neon street night | normal-driven rim-light sweep on mesh and leather, no sparkles | background, floor, mesh, leather, rubber sole, foam, reflective trim | Upper, Midsole, Outsole, Weight, Price |
| Perfume | bottles, caps, boxes, florals on a vanity | sunlit marble / candlelit boudoir | glass caustic glints, liquid highlight sweep | background, marble, glass, liquid, metal cap, paper box, botanicals | Notes (top/heart/base), Concentration, Size, Price |
| Cars / interiors | wheels, seat trims, dash inlays, steering wheel, roof options in one fixed cabin shot | showroom day / city night with ambient lighting | chrome and paint sweep, ambient LED glow as additive layer | background, glass, paint, leather, aluminium, carbon, chrome | Trim, Material, Colour code, Option price |
| Gadgets / desk setups | laptop, phone, headphones, keyboard, lamp, plant, mug on a desk | morning window / night monitor glow | screen glow additive, metal edge sweep | wall, desk wood, aluminium, glass, plastic, fabric, screen emissive | Model, Specs, Colour, Price |
| Fashion | layered garments and accessories on a model or mannequin (bag, belt, scarf, jacket, hat) | daylight street / evening event | fabric sheen sweep (normals), sequin sparkles | background, floor, skin, cotton/wool, leather, metal hardware, sequins | Fabric, Fit, Care, Sizes, Price |
| Furniture / architecture | sofa, armchair, rug, lamp, art, side table in one room shot | daylight / warm evening with practical lamps | lamp glow additive, fabric/wood sweep | wall, floor, wood, fabric, metal, glass, plant | Dimensions, Materials, Lead time, Price |
| Skincare | jars, tubes, droppers, swatches on a tray | bright bathroom / spa evening | liquid/glass glints, dropper highlight | background, tray, glass, plastic, cream, liquid, metal cap | Key actives, Skin type, Size, Price |

Rules for a new vertical:
- **Pieces must not overlap** in the hero. Keep at most 6 per tile, because the mask palette has 6 colours. Add tiles if you need more.
- A piece that occludes another (a jacket over a shirt) needs a **dependency rule**: wearing A implies the "A covers B" solo. Avoid it in the first build.
- Big, flat or reflective products (cars, laptops) show strong environment reflections. The mood B edit will change those reflections. Validate `struct_score` inside the product region, and keep the `NIGHT_EDIT` sentence "keep every contour".
- Emissive layers (screens, LEDs, lamps) fit the **flare** slot: an additive image gated by the piece's alpha.

---

## 6. Bugs and pitfalls hit in this build

| # | Symptom | Cause | Fix | Prevent from the start |
|---|---|---|---|---|
| 1 | HTTP 400 "image/png not supported in v1" | Interactions API default version | `api_version="v1beta"` | Put it in the client wrapper from the first call |
| 2 | HTTP 404 on `nano-banana-pro-preview`, slow retries | Model not available to the project | Stop retrying on 400/404; fall through `MODELS` | Probe each model once with `nb.py 1K` before the pipeline |
| 3 | "Cannot send a request, as the client has been closed" under threads | Lazy client created by several threads at once | `threading.Lock` around client creation | Create the client once, before the thread pool |
| 4 | HTTP 400 "input token count exceeds 131072" on materials-bare | Large PNG input (3840×2160) plus long prompt | Fallback model ran (`gemini-3-pro-image`) | Send map and analysis inputs at ≤ 2K or as JPEG; `_enc` switches to JPEG over 2600×1600 |
| 5 | Faint bracelet "imprints" on the bare wrist tile | NB3 removal of tight bands leaves dents and tan lines | Re-make the bare tile from a crop of the **clean master bare** (`s2b`) | Always build bare tiles from the master bare crop, not by removing pieces from the hi-res full tile |
| 6 | Bare tile got darker bands after bit-lock | `bitlock(thr=6)` copied the *full* plate's shadows of other pieces into bare | Generous lock `thr=2.5, grow=0.03, soft=0.012` (`s2c`) | Lock region = product region **plus every shadow**. Check region coverage (~80 % here is fine) |
| 7 | Shadow atlases full of coloured blotches, yellow/brown skin noise, red bands at tile tops | Solo edits shift exposure and colour globally; texture mismatch; borders differ between plates | Final `ratio_cell` (§2.6): blur before ratio, median ring exposure normalization, 70 % luminance, noise floor 0.05/0.08, reach 0.10/0.07·cell, bounce clamp, 8 % border fade | Use that `ratio_cell` from day one. Inspect atlases amplified: `0.5 + (q−1)·1.5` |
| 8 | Visible vertical seam in the composite (bottom-left of the wrist in close-up) | A tighter re-lock in packing (masks ∪ atlas deviation) cut through other pieces' shadows, mixing full and bare pixels | Ship the s2c-locked bare tile unchanged | Bit-lock once, in one place. Never re-lock with a smaller region later |
| 9 | Bare materials map half photo (purity 0.63 / 0.44) | NB3 drifts back to the photo when the input has no products to label | Derive bare from full: `mb = where(mf ≥ 4, skin, mf)` | Generate only the **full** materials map; derive bare |
| 10 | Depth view had big blotches on the flat wall; "fixes" had no effect | (a) NB3 depth is 8-bit with two plateaus on flat walls. (b) **`vite preview` serves `dist/`**, so the new assets were not copied until `npm run build` | Bilateral filter + per-row background profile; **rebuild after every pack** | Make the shots script run `npm run build` first, or test with `npm run dev`, which serves `public/` live |
| 11 | Cursor sparkles burned the frame to white | Minimum size used pixels (`dFdx·viewport`) where uv was needed, so a "3 px" floor became ~4 uv | `px = |(dFdx(uv).x·aspect, dFdy(uv).y)|·0.7071` | Keep every shader length in one unit (aspect-corrected uv). Note units in comments |
| 12 | After that fix, sparkles invisible | `star()` core is ~1/5 of `size`, so sparkles were 1–2 px; and the test cursor presence decayed because `ptrIn = false` | `size = sp.z·4·(0.6 + 0.6·near)`; `near` radius 0.11; gain 1.5; test sets `ptrIn = true` | Screenshot a 400×500 crop at 1:1 around a sparkle and tune there |
| 13 | Headless close-up capture could render with the stage camera | Test mode renders directly and skips `frame()`, which updates `S.zoomRect` | `S.zoomRect = viewRect()` before the final `gl.render` | Test-mode render path = the same state update as the frame loop |
| 14 | `402 payment_required` mid-pipeline (night macros and thumbs never ran) | Prepaid credits ran out | Disk cache kept all 84 outputs; `s7b_offline.py` derived thumbs and night macros | Budget with §1.6 × 1.3. Run cheap must-have assets first. Keep an offline fallback per optional asset |
| 15 | White-metal tint applied to a yellow-gold ring | Hard-coded id list `isWhiteMetal` | Corrected to ids 4, 6, 8 | Put a tint flag per piece in the manifest; never hard-code ids in GLSL |
| 16 | Console 404 in every capture | Missing favicon | `<link rel="icon" href="data:,">` | Add it to the HTML template |
| 17 | Reference captures never reached `#screenshot-ready` | Reference app enters capture mode only with `screenshot=1`; different slugs; no `hold/hover/cursor` params | `shots.mjs` prefixes `screenshot=1&`, maps slugs, `hold=1 → optics=1` | Read the reference's URL parsing before writing the capture list |
| 18 | Preview server stopped on its own | Background process time limit of the agent harness | Re-run `npm run preview` | Do not rely on a background server staying alive; start it in the capture script |
| 19 | Shell `sleep N; cmd` refused by the agent harness | Harness blocks foreground sleeps | Use background jobs with `until …; do sleep 0.5; done` waits | Same |
| 20 | T3 project registration | Not hit in this session's logs. The project lived in a scratch folder with a symlink. | — | Register the real folder (not the symlink) as a T3 project before you launch threads or delegates on it |

---

## 7. Mandatory visual verification loop (Playwright)

Setup: `playwright@1.66`, system Chrome for GPU WebGL. The script launches with:

```js
chromium.launch({ channel: "chrome", args: ["--enable-gpu", "--ignore-gpu-blocklist", "--use-angle=metal"] })
```

It uses a 1920×1080 viewport at DPR 1, logs console errors and page errors, waits for `body#screenshot-ready` (30 s), adds 400 ms, then takes the screenshot.

```bash
npm run build                    # copies public/ into dist/; REQUIRED after every s9_pack run
npm run preview                  # http://localhost:4173
node scripts/shots.mjs                                        # all states → screenshots/
node scripts/shots.mjs http://localhost:4173/ screenshots 06_sparkles,12_space_divider   # subset
node scripts/shots.mjs https://<reference-site>/ screenshots/ref                       # same states on the reference
```

URL test parameters (`src/main.ts`):

| Param | Effect |
|---|---|
| `screenshot=1` | capture mode with defaults |
| `mood=night` | instant mood |
| `stack=1,4,8,10` | worn subset |
| `wearall=1` (or 0..1) | all worn, with alpha k |
| `pop=` | pop scale test |
| `hover=<id>&sweep=0.45` | glint frozen mid-sweep |
| `cursor=u,v` | screen-normalized pointer; sparkles + parallax |
| `detail=<slug>` | close-up open; add `angle=1` for the alt macro, `withstack=1` for the zoomed composite |
| `bag=1` | adds pieces 4 and 8, opens the drawer |
| `hold=1&split=0.42` | Space divider with readout |
| `optics=1&layer=0..4&split=` | pinned optics bar / single layer |

Screenshot checklist (`SHOTS` in `scripts/shots.mjs`):

1. `01_day`: default
2. `02_night`
3. `03_partial_stack`: `stack=1,4,8,10`
4. `04_wear_all`
5. `05_hover_glint`
6. `06_sparkles`: cursor on a sparkling piece
7. `07_detail_day`: large piece, panel right
8. `08_detail_night`: small piece, panel left
9. `09_alt_angle`
10. `10_with_stack`
11. `11_bag`
12. `12_space_divider`: with tooltip
13. `13_optics_depth`: full-screen depth
14. `14_night_wear_all`

Review method: build 2×2 contact sheets (960×540 each) of yours and the reference's. Crop at 1:1 for fine checks (seams, sparkles, mask edges).

Acceptance criteria. Iterate until all pass:
- **No console errors** and every state reaches `#screenshot-ready`.
- **Alignment:** toggling pieces shows no ghosting or doubled edges, and `05` vs `04` differ only on the hovered piece.
- **Bare quality:** in `03`, the uncovered zones show clean skin or surface. No imprints, no seams at tile or lock borders (check at 1:1), no colour blotches from the atlases.
- **Shadows read as physical:** contact shadow on the side away from the light, bounce only hugging the piece, no darkening far from pieces.
- **Night:** same silhouettes as day; UI inverted and legible.
- **Close-up:** the plate fills the view sharply (no upscaled blur), the piece sits at 36 % / 64 %, the panel is on the correct side, and day and night both load.
- **Sparkles and glint:** visible but small (core ≤ ~6 px, rays ≤ ~30 px); no blown-out regions.
- **Optics:**
  - normals: the wall reads ≈ (128,128,255);
  - depth: smooth, near = cream, far = navy, no blotches;
  - materials: crisp classes with no photo bleed;
  - instances: only worn pieces coloured;
  - the readout shows plausible metres (subject 0.45–0.6 m) and the correct material name.
- **Parity with the reference** at the same parameters: layout, panel geometry, timing feel. The brand name must be yours.
- Pipeline: `python validate.py` reports **0 failures**. Thresholds: ECC ≥ 0.95 for tiles, mask edge overlap ≥ 0.75, normals structure ≥ 0.5, depth monotonic, materials purity ≥ 0.95, atlas border deviation < 0.02.

Commit only after all criteria pass. Never commit `.env.local`, `ref/`, caches or work folders.
