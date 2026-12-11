# Aurelia Fine Jewellery

Interactive 4K WebGL2 layered jewellery showcase. Vite + TypeScript + WebGL2, no framework.
Every image in `public/assets` comes from the Gemini API (Nano Banana 3) through the offline pipeline in `pipeline/`.

## Run

```bash
npm install
npm run dev        # http://localhost:5173
```

Production build:

```bash
npm run build
npm run preview    # http://localhost:4173
```

Keys: `1`–`0` toggle pieces, double-click a piece to inspect, `←`/`→` step, `Esc` returns, hold `Space` for the perception divider, `D`/`N` day/night.

Test URLs (set `body#screenshot-ready`): `?mood=night`, `?stack=1,4,8`, `?wearall=1`, `?detail=b4_pave_bangle`, `&angle=1`, `&withstack=1`, `?bag=1`, `?hold=1&split=0.42`, `?optics=1&layer=2`, `?hover=4&sweep=0.45`, `?cursor=0.36,0.6`.

Screenshots: `npm run preview`, then `node scripts/shots.mjs` (writes `screenshots/`).

## Pipeline (offline, Python)

The API key is read from `.env.local` (`GEMINI_API_KEY`). It never reaches the client bundle.

```bash
python3 -m venv .venv && .venv/bin/pip install -r pipeline/requirements.txt
cd pipeline
../.venv/bin/python s0_candidates.py   # 4K day hero candidates
../.venv/bin/python s1_plates.py       # night edit, bare plates, alignment, bit-lock
../.venv/bin/python s2_tiles.py        # 4K wrist/rings tiles, full + bare, both moods
../.venv/bin/python s2b_wrist_bare.py && ../.venv/bin/python s2c_lock.py
../.venv/bin/python s3_masks.py        # per-piece soft masks (NB3 segmentation)
../.venv/bin/python s4_shadows.py      # solo plates -> shadow/bounce ratio atlases
../.venv/bin/python s5_flares.py       # additive 4-point flares
../.venv/bin/python s6_maps.py         # normals, log depth, materials
../.venv/bin/python s7_detail.py       # 4K close-ups, 3/4 macros, thumbs
../.venv/bin/python s7b_offline.py     # fallback thumbs/night macros from existing layers
../.venv/bin/python validate.py        # alignment, masks, legend purity, depth monotonicity
../.venv/bin/python s9_pack.py         # public/assets + manifest.json
```

Every generation is cached in `pipeline/cache/` (gitignored), so each stage re-runs without new API calls.
`validate.py --regen` drops the cached outputs of a failing stage and runs it again.
