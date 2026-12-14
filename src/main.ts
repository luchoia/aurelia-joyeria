// Aurelia: estado de la experiencia, interacción y DOM.
import { loadImage, Renderer } from "./renderer";
import { initShop } from "./shop";
import type { Manifest, Mood, Piece, Rect, RenderState, Tuning } from "./types";

const TUNING: Tuning = {
  glint: { strength: 0.3, baseGlow: 0.24, specular: 1.02, bandWidth: 0.16, shininess: 45, durationMs: 700, holdLift: 0.045, holdLiftNight: 0.025, warmTint: "#fff0cc", coolTint: "#f2faff" },
  light: { flare: 0.64, shadowStrength: 0.76, shadowFloor: 0.16, bounce: 1, moodMs: 750 },
  gradeDay: [0, 1, 0, 1.09],
  gradeNight: [0, 1, 0, 1],
};
const MATERIALS: Record<Mood, string[]> = {
  day: ["Plaster wall", "Travertine", "Skin", "Nail", "18k Yellow Gold", "18k White Gold", "Diamond"],
  night: ["Interior", "Honed stone", "Skin", "Nail", "18k Yellow Gold", "18k White Gold", "Diamond"],
};
const RIGHT_TAG = ["Normals / Depth / Materials / Instances", "3D surface normals", "Metric depth", "Material mask", "Instance IDs"];
const FULL: Rect = [0, 0, 1, 1];

// --- curvas ---
const clamp01 = (t: number) => Math.max(0, Math.min(1, t));
const easeOutCubic = (t: number) => 1 - (1 - clamp01(t)) ** 3;
const easeOutBack = (t: number) => { const x = clamp01(t) - 1; return 1 + 2.95 * x ** 3 + 1.95 * x ** 2; };
const easeInQuad = (t: number) => clamp01(t) ** 2;
const easeInOutQuart = (t: number) => { t = clamp01(t); return t < 0.5 ? 8 * t ** 4 : 1 - (-2 * t + 2) ** 4 / 2; };
const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
const smooth = (a: number, b: number, x: number) => { const t = clamp01((x - a) / (b - a)); return t * t * (3 - 2 * t); };
const wait = (ms: number) => new Promise((r) => setTimeout(r, ms));
const $ = <T extends HTMLElement = HTMLElement>(id: string) => document.getElementById(id) as T;
const money = (n: number) => `$${Math.round(n).toLocaleString("en-US")}`;
const priceOf = (p: Piece) => Number(p.price.replace(/[^0-9.]/g, "")) || 0;

/** Mapa de consulta en CPU: id de pieza, material y profundidad por píxel. */
class Lookup {
  private d: Uint8ClampedArray | null = null;
  private w = 0;
  private h = 0;
  constructor(private dMin: number, private dMax: number) {}
  async load(src: string) {
    const im = await loadImage(src);
    const c = document.createElement("canvas");
    c.width = this.w = im.naturalWidth;
    c.height = this.h = im.naturalHeight;
    const ctx = c.getContext("2d", { willReadFrequently: true })!;
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(im, 0, 0);
    this.d = ctx.getImageData(0, 0, this.w, this.h).data;
  }
  private at(x: number, y: number) {
    return (Math.max(0, Math.min(this.h - 1, y)) * this.w + Math.max(0, Math.min(this.w - 1, x))) * 4;
  }
  sample(u: number, v: number) {
    if (!this.d) return { id: 0, matFull: 0, matBare: 0, depth: this.dMin };
    const i = this.at(Math.floor(u * this.w), Math.floor(v * this.h));
    const g = this.d[i + 1];
    return { id: this.d[i], matFull: g & 7, matBare: (g >> 3) & 7, depth: this.dMin * (this.dMax / this.dMin) ** (this.d[i + 2] / 255) };
  }
  /** Pieza puesta bajo el punto, con búsqueda en anillo de 2 px. */
  hit(u: number, v: number, worn: Set<number>) {
    if (!this.d || u < 0 || u >= 1 || v < 0 || v >= 1) return 0;
    const x = Math.floor(u * this.w), y = Math.floor(v * this.h);
    for (let r = 0; r <= 2; r++)
      for (let dy = -r; dy <= r; dy++)
        for (let dx = -r; dx <= r; dx++) {
          if (Math.max(Math.abs(dx), Math.abs(dy)) !== r) continue;
          const id = this.d[this.at(x + dx, y + dy)];
          if (id > 0 && worn.has(id)) return id;
        }
    return 0;
  }
}

async function boot() {
  const t0 = performance.now();
  const params = new URLSearchParams(location.search);
  const testKeys = ["screenshot", "mood", "stack", "wearall", "detail", "optics", "hold", "bag", "hover", "cursor", "pop"];
  const testMode = testKeys.some((k) => params.has(k));
  const m: Manifest = await fetch("./assets/manifest.json").then((r) => r.json());
  const pieces = m.pieces;
  const byId = new Map(pieces.map((p) => [p.id, p]));
  const bySlug = new Map(pieces.map((p) => [p.slug, p]));

  const app = $("app"), veil = $("introVeil"), stage = $("stageViewport");
  const macroA = $<HTMLImageElement>("macroA"), macroB = $<HTMLImageElement>("macroB");
  const whisper = $("hoverWhisper"), whisperTitle = $("whisperTitle"), whisperMeta = $("whisperMeta");
  const dayBtn = $("dayBtn"), nightBtn = $("nightBtn"), tray = $("pieceTray"), wearAllBtn = $("wearAllBtn");
  const bagBtn = $("bagBtn"), bagCount = $("bagCount"), bagBackdrop = $("bagBackdrop"), bagDrawer = $("bagDrawer");
  const bagItems = $("bagItems"), bagFooter = $("bagFooter"), bagSubtotal = $("bagSubtotal"), bagNote = $("bagCheckoutNote");
  const opticsBar = $("opticsBar"), divider = $("opticsDivider"), handle = $("opticsHandle"), rightTag = $("opticsRightTag");
  const bandTags = $("opticsBandTags"), readout = $("opticsReadout"), readDepth = $("readoutDepth"), readLabel = $("readoutLabel");
  const panel = $("detailPanel"), angleBtn = $("detailAngleBtn"), angleThumb = $<HTMLImageElement>("detailAngleThumb");
  const purchaseBtn = $("detailPurchaseBtn"), contextBtn = $("detailContextBtn"), viewDd = $("detailView");

  const gl = new Renderer($<HTMLCanvasElement>("glCanvas"));
  const lookup = new Lookup(m.depthMinM, m.depthMaxM);

  // --- estado ---
  let ready = false;
  let mode: "stage" | "transition" | "detail" = "stage";
  let mood: Mood = "day";
  const worn = new Set(pieces.map((p) => p.id));
  let current: Piece | null = null; // pieza en primer plano
  let solo = true; // plato aislado (true) o mano con todo el conjunto (false)
  let altAngle = false;
  let navToken = 0;
  let hoverId = 0;
  let hoverSrc: "hand" | "tray" | null = null;
  let opticsPinned = false, opticsHeld = false, dragging = false, layer = 0;
  let bagOpen = false;
  const bag = new Map<number, number>();
  let ptrX = innerWidth * 0.675, ptrY = innerHeight * 0.43, ptrIn = false;
  let baseRect: Rect = [...FULL];
  const pan = { x: 0, y: 0, tx: 0, ty: 0, amt: 0 };

  const S: RenderState = {
    night: 0, pieceAlpha: new Float32Array(11), pieceScale: new Float32Array(11).fill(1),
    hoverId: 0, hoverSweep: 2, hoverHold: 0, zoomRect: [...FULL], opticsAlpha: 0, opticsSplit: 0.42, opticsLayer: 0,
    detailSlug: null, detailPlateBlend: 0, cursor: [0.5, 0.5, 0], time: 0, tuning: TUNING,
  };
  for (const p of pieces) S.pieceAlpha[p.id] = 1;

  // --- tweens + bucle de render ---
  type Tween = { start: number; dur: number; from: number; to: number; ease: (t: number) => number; apply: (v: number) => void; done: () => void };
  const tweens = new Map<string, Tween>();
  let raf = 0;
  const kick = () => { if (!testMode && !raf) raf = requestAnimationFrame(frame); };
  function tween(key: string, from: number, to: number, dur: number, apply: (v: number) => void, ease = easeOutCubic, done?: () => void) {
    return new Promise<void>((res) => {
      if (dur <= 0 || Math.abs(to - from) < 1e-4) {
        tweens.delete(key);
        apply(to);
        done?.();
        kick();
        res();
        return;
      }
      tweens.set(key, { start: performance.now(), dur, from, to, ease, apply, done: () => { done?.(); res(); } });
      kick();
    });
  }

  function viewRect(): Rect {
    const k = pan.amt * (mode === "detail" ? 0.03 : 0.012);
    const [x, y, w, h] = baseRect;
    return [x + w * k * (1 + pan.x), y + h * k * (1 + pan.y), w * (1 - 2 * k), h * (1 - 2 * k)];
  }

  function frame(now: number) {
    raf = 0;
    const finished: (() => void)[] = [];
    for (const [k, t] of tweens) {
      const p = (now - t.start) / t.dur;
      if (p >= 1) { t.apply(t.to); tweens.delete(k); finished.push(t.done); }
      else t.apply(lerp(t.from, t.to, t.ease(p)));
    }
    // paneo suave con el cursor
    const panOn = ptrIn && (mode === "stage" || mode === "detail") && !opticsHeld && !opticsPinned && !bagOpen;
    pan.amt += ((panOn ? 1 : 0) - pan.amt) * 0.06;
    pan.x += (pan.tx - pan.x) * 0.06;
    pan.y += (pan.ty - pan.y) * 0.06;
    S.zoomRect = viewRect();
    // chispas: presencia del cursor
    const sparkOn = ptrIn && mode !== "transition" && !opticsHeld && !opticsPinned && !bagOpen;
    S.cursor[2] += ((sparkOn ? 1 : 0) - S.cursor[2]) * 0.1;
    if (S.cursor[2] > 0.001) {
      const [u, v] = gl.screenToImage(ptrX, ptrY, S.zoomRect);
      S.cursor[0] = u;
      S.cursor[1] = v;
    }
    S.time = now / 1000;
    gl.render(S);
    finished.forEach((f) => f());
    const settling = Math.abs(pan.amt - (panOn ? 1 : 0)) > 0.002 || Math.abs(pan.x - pan.tx) > 0.0015 || Math.abs(pan.y - pan.ty) > 0.0015;
    if (tweens.size || settling || S.cursor[2] > 0.001) raf = requestAnimationFrame(frame);
  }

  // --- piezas ---
  function popPiece(id: number, on: boolean) {
    if (on) {
      S.pieceScale[id] = 0.8;
      tween(`a${id}`, S.pieceAlpha[id], 1, 105, (v) => (S.pieceAlpha[id] = v));
      tween(`s${id}`, 0.8, 1, 240, (v) => (S.pieceScale[id] = v), easeOutBack);
    } else {
      tween(`a${id}`, S.pieceAlpha[id], 0, 125, (v) => (S.pieceAlpha[id] = v), easeInQuad);
      tween(`s${id}`, S.pieceScale[id], 0.84, 135, (v) => (S.pieceScale[id] = v), easeInQuad, () => { if (!worn.has(id)) S.pieceScale[id] = 1; });
    }
  }
  let stackToken = 0;
  function togglePiece(id: number) {
    if (!byId.has(id)) return;
    stackToken++;
    const on = !worn.has(id);
    on ? worn.add(id) : worn.delete(id);
    popPiece(id, on);
    if (!on && hoverId === id && hoverSrc === "hand") setHover(0, null);
    else if (on && hoverId === id) { S.hoverId = id; S.hoverHold = 1; }
    syncTray();
    updateReadout();
  }
  function wearAll(on: boolean) {
    const tok = ++stackToken;
    if (on) {
      for (const p of pieces) {
        if (worn.has(p.id)) continue;
        worn.add(p.id);
        S.pieceScale[p.id] = 0.91;
        tween(`a${p.id}`, S.pieceAlpha[p.id], 1, 340, (v) => (S.pieceAlpha[p.id] = v));
        tween(`s${p.id}`, 0.91, 1, 380, (v) => (S.pieceScale[p.id] = v), easeOutBack);
      }
    } else {
      let n = 0;
      for (const p of pieces) {
        if (!worn.delete(p.id)) continue;
        setTimeout(() => { if (mode === "stage" && tok === stackToken) popPiece(p.id, false); }, n++ * 18);
      }
      if (hoverSrc === "hand") setHover(0, null);
    }
    syncTray();
    updateReadout();
  }
  /** Aísla una pieza (id) o vuelve al conjunto puesto (null). */
  function isolate(id: number | null, instant = false) {
    return Promise.all(pieces.map((p) => {
      const to = id === null ? +worn.has(p.id) : +(p.id === id);
      S.pieceScale[p.id] = 1;
      return Math.abs(S.pieceAlpha[p.id] - to) > 0.005 ? tween(`a${p.id}`, S.pieceAlpha[p.id], to, instant ? 0 : 240, (v) => (S.pieceAlpha[p.id] = v)) : undefined;
    }));
  }

  // --- bandeja ---
  const trayItems = new Map<number, HTMLButtonElement>();
  const thumbDecodes: Promise<unknown>[] = [];
  for (const p of pieces) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = `tray-item is-on ${p.category === "Wrist" ? "is-bracelet" : "is-ring"}`;
    b.dataset.id = String(p.id);
    b.setAttribute("aria-label", `${p.name}, toggle on hand`);
    b.setAttribute("aria-pressed", "true");
    b.title = `${p.name} (${p.id % 10}): click to wear or remove, double-click to inspect`;
    const im = document.createElement("img");
    im.src = `./assets/thumbs/${p.slug}.png`;
    im.alt = p.name;
    thumbDecodes.push(im.decode().catch(() => {}));
    b.append(im);
    let timer = 0;
    b.addEventListener("click", () => {
      if (mode !== "stage") return;
      if (timer) { clearTimeout(timer); timer = 0; openDetail(p); }
      else timer = window.setTimeout(() => { timer = 0; togglePiece(p.id); }, 170);
    });
    b.addEventListener("pointerenter", () => mode === "stage" && setHover(p.id, "tray"));
    b.addEventListener("pointerleave", () => hoverSrc === "tray" && hoverId === p.id && setHover(0, null));
    tray.append(b);
    trayItems.set(p.id, b);
  }
  function syncTray() {
    for (const p of pieces) {
      const b = trayItems.get(p.id)!, on = worn.has(p.id);
      b.classList.toggle("is-on", on);
      b.classList.toggle("is-hovered", hoverId === p.id);
      b.setAttribute("aria-pressed", String(on));
    }
    wearAllBtn.textContent = worn.size === 0 ? "Wear all" : "Clear all";
  }

  // --- hover ---
  function setHover(id: number, src: "hand" | "tray" | null) {
    if (id === hoverId && src === hoverSrc) return;
    const prev = hoverId;
    hoverId = id;
    hoverSrc = src;
    stage.classList.toggle("is-piece-hover", mode === "stage" && src === "hand" && id > 0 && !dragging);
    if (id > 0 && id !== prev) gl.preloadPlate(byId.get(id)!.slug, mood);
    if (id > 0 && worn.has(id)) {
      S.hoverId = id;
      if (id !== prev) tween("sweep", -0.2, 1.45, TUNING.glint.durationMs, (v) => (S.hoverSweep = v));
      tween("hold", S.hoverHold, 1, 160, (v) => (S.hoverHold = v));
    } else {
      tween("hold", S.hoverHold, 0, 180, (v) => (S.hoverHold = v), easeOutCubic, () => { if (hoverId === 0) S.hoverId = 0; });
    }
    syncTray();
    const p = byId.get(hoverId);
    if (mode === "stage" && p) {
      whisperTitle.textContent = p.name;
      whisperMeta.textContent = `${p.metal}  ·  ${p.price}`;
      whisper.classList.add("visible");
    } else whisper.classList.remove("visible");
  }

  // --- ambiente ---
  const macroFor = (p: Piece, md: Mood) => p.macros?.[md] ?? null;
  let macroFront = 0, macroToken = 0;
  function showMacro(src: string, instant = false) {
    const tok = ++macroToken;
    const [show, hide] = macroFront === 0 ? [macroB, macroA] : [macroA, macroB];
    return new Promise<void>((res) => {
      const go = () => {
        if (tok === macroToken) {
          show.style.zIndex = "4";
          hide.style.zIndex = "3";
          if (instant) show.style.transition = hide.style.transition = "none";
          show.classList.remove("hidden");
          hide.classList.add("hidden");
          macroFront ^= 1;
          if (instant) { void show.offsetWidth; show.style.transition = hide.style.transition = ""; }
        }
        res();
      };
      if (show.getAttribute("src") === src && show.complete) go();
      else { show.onload = go; show.onerror = go; show.src = src; }
    });
  }
  function hideMacro(instant = false) {
    macroToken++;
    if (instant) macroA.style.transition = macroB.style.transition = "none";
    macroA.classList.add("hidden");
    macroB.classList.add("hidden");
    if (instant) { void macroA.offsetWidth; macroA.style.transition = macroB.style.transition = ""; }
  }

  async function setMood(next: Mood, instant = false) {
    if (next === mood && !instant) return;
    mood = next;
    app.dataset.mood = next;
    dayBtn.classList.toggle("active", next === "day");
    nightBtn.classList.toggle("active", next === "night");
    dayBtn.setAttribute("aria-pressed", String(next === "day"));
    nightBtn.setAttribute("aria-pressed", String(next === "night"));
    tween("mood", S.night, next === "night" ? 1 : 0, instant ? 0 : TUNING.light.moodMs, (v) => (S.night = v));
    const p = current;
    if (p && solo && !altAngle) {
      const ok = await gl.preloadPlate(p.slug, next);
      if (ok && current === p && solo && !altAngle && mood === next && S.detailPlateBlend < 0.999)
        tween("plate", S.detailPlateBlend, 1, instant ? 0 : 180, (v) => (S.detailPlateBlend = v));
      kick();
    }
    if (mode === "detail" && current) {
      if (altAngle) { const src = macroFor(current, mood); if (src) await showMacro(src, instant); }
      syncPanelView();
    }
    updateReadout();
  }

  // --- percepción ---
  const opticsOn = () => mode === "stage" && (opticsPinned || opticsHeld);
  function syncOptics(instant = false) {
    const on = opticsOn();
    const pct = `${(S.opticsSplit * 100).toFixed(3)}%`;
    opticsBar.classList.toggle("hidden", !(mode === "stage" && opticsPinned));
    divider.classList.toggle("hidden", !on || layer !== 0);
    readout.classList.toggle("hidden", !on);
    divider.style.left = bandTags.style.left = pct;
    rightTag.classList.toggle("is-gone", layer === 0);
    rightTag.textContent = RIGHT_TAG[layer];
    bandTags.classList.toggle("hidden", !(on && layer === 0 && S.opticsSplit < 0.72));
    app.dataset.opticsRight = on && (layer !== 0 || S.opticsSplit < 0.84) ? "dark" : "";
    app.dataset.opticsLeft = on && (layer !== 0 || S.opticsSplit < 0.16) ? "dark" : "";
    opticsBar.querySelectorAll<HTMLElement>("[data-layer]").forEach((b) => b.classList.toggle("active", Number(b.dataset.layer) === layer));
    $("opticsToggleBtn").classList.toggle("active", opticsPinned);
    S.opticsLayer = layer;
    tween("optics", S.opticsAlpha, on ? 1 : 0, instant ? 0 : 150, (v) => (S.opticsAlpha = v));
    if (on) updateReadout();
  }
  function setSplit(x: number) {
    S.opticsSplit = Math.max(0.06, Math.min(0.94, x));
    const pct = `${(S.opticsSplit * 100).toFixed(3)}%`;
    divider.style.left = bandTags.style.left = pct;
    const on = opticsOn();
    bandTags.classList.toggle("hidden", !(on && layer === 0 && S.opticsSplit < 0.72));
    app.dataset.opticsRight = on && (layer !== 0 || S.opticsSplit < 0.84) ? "dark" : "";
    app.dataset.opticsLeft = on && (layer !== 0 || S.opticsSplit < 0.16) ? "dark" : "";
    kick();
  }
  function updateReadout() {
    if (!opticsOn()) return;
    const [u, v] = gl.screenToImage(ptrX, ptrY, S.zoomRect);
    const s = lookup.sample(u, v);
    readDepth.textContent = `${s.depth.toFixed(2)} m`;
    const names = MATERIALS[mood];
    const p = s.id > 0 && worn.has(s.id) ? byId.get(s.id) : undefined;
    readLabel.textContent = p ? `${p.name} · ${names[s.matFull]}` : names[s.matBare] ?? "";
    const r = readout.getBoundingClientRect();
    readout.style.left = `${Math.min(innerWidth - r.width - 12, ptrX + 18)}px`;
    readout.style.top = `${Math.min(innerHeight - r.height - 12, ptrY + 20)}px`;
  }

  // --- bolsa ---
  function setBag(open: boolean) {
    bagOpen = open;
    app.dataset.bag = open ? "open" : "closed";
    bagBackdrop.classList.toggle("hidden", !open);
    bagDrawer.classList.toggle("hidden", !open);
    bagBackdrop.setAttribute("aria-hidden", String(!open));
    bagDrawer.setAttribute("aria-hidden", String(!open));
    bagBtn.setAttribute("aria-expanded", String(open));
    if (!open) bagNote.classList.add("is-gone");
    kick();
  }
  function renderBag() {
    let n = 0, total = 0;
    for (const [id, q] of bag) { n += q; total += priceOf(byId.get(id)!) * q; }
    bagCount.textContent = String(n);
    bagCount.classList.toggle("is-gone", n === 0);
    bagBtn.setAttribute("aria-label", n ? `Bag, ${n} items` : "Bag");
    bagSubtotal.textContent = money(total);
    bagFooter.classList.toggle("is-gone", n === 0);
    bagItems.replaceChildren();
    if (!n) {
      const e = document.createElement("p");
      e.className = "bag-empty";
      e.textContent = "Your bag is empty.";
      bagItems.append(e);
      return;
    }
    const el = (tag: string, cls: string, text = "") => { const e = document.createElement(tag); e.className = cls; e.textContent = text; return e; };
    for (const [id, q] of bag) {
      const p = byId.get(id)!;
      const row = el("div", "bag-item");
      const th = el("div", "bag-item-thumb");
      const im = document.createElement("img");
      im.src = `./assets/thumbs/${p.slug}.png`;
      im.alt = p.name;
      th.append(im);
      const info = el("div", "bag-item-info");
      const name = el("button", "bag-item-name", p.name) as HTMLButtonElement;
      name.type = "button";
      name.onclick = () => { setBag(false); openDetail(p); };
      const ctr = el("div", "bag-item-controls");
      const qty = el("span", "bag-qty");
      const minus = el("button", "", "−") as HTMLButtonElement;
      minus.setAttribute("aria-label", `Decrease quantity of ${p.name}`);
      minus.onclick = () => { q <= 1 ? bag.delete(id) : bag.set(id, q - 1); bagNote.classList.add("is-gone"); renderBag(); };
      const plus = el("button", "", "+") as HTMLButtonElement;
      plus.setAttribute("aria-label", `Increase quantity of ${p.name}`);
      plus.onclick = () => { bag.set(id, q + 1); bagNote.classList.add("is-gone"); renderBag(); };
      qty.append(minus, el("span", "", String(q)), plus);
      const rm = el("button", "bag-remove", "Remove") as HTMLButtonElement;
      rm.onclick = () => { bag.delete(id); bagNote.classList.add("is-gone"); renderBag(); };
      ctr.append(qty, rm);
      info.append(name, el("div", "bag-item-meta", p.metal), ctr);
      row.append(th, info, el("div", "bag-item-price", money(priceOf(p) * q)));
      bagItems.append(row);
    }
  }
  const addToBag = (p: Piece) => { bag.set(p.id, (bag.get(p.id) ?? 0) + 1); bagNote.classList.add("is-gone"); renderBag(); };

  // --- tienda bajo el hero: "verla en la mano" sube al hero y abre el primer plano ---
  const shop = initShop(pieces, {
    add: (p) => { addToBag(p); setBag(true); },
    inspect: async (p) => {
      if (!ready || mode === "transition") return;
      scrollTo({ top: 0, behavior: matchMedia("(prefers-reduced-motion: reduce)").matches ? "auto" : "smooth" });
      for (let t = 0; t < 60 && scrollY > 2; t++) await wait(25);
      openDetail(p);
    },
  });

  // --- primer plano ---
  function fillPanel(p: Piece) {
    panel.classList.remove("side-left", "side-right");
    panel.classList.add(p.panelSide === "left" ? "side-left" : "side-right");
    $("detailTitle").textContent = p.name;
    $("detailDesc").textContent = p.desc;
    $("detailMetal").textContent = p.metal;
    $("detailStones").textContent = p.stones;
    $("detailPrice").textContent = p.price;
    clearTimeout(purchaseTimer);
    purchaseBtn.textContent = "Purchase";
    syncPanelView();
  }
  function syncPanelView() {
    if (!current) return;
    const macro = macroFor(current, mood);
    angleBtn.classList.toggle("is-gone", !macro);
    if (macro) {
      const src = altAngle ? `./assets/closeups/${mood}_${current.slug}.webp` : macro;
      if (angleThumb.getAttribute("src") !== src) angleThumb.src = src;
      const label = altAngle ? "Close-up view" : "Alternate view";
      angleBtn.title = label;
      angleBtn.setAttribute("aria-label", `Switch to ${label.toLowerCase()}`);
    }
    contextBtn.classList.toggle("is-gone", altAngle);
    contextBtn.textContent = solo ? "Show with stack" : "Show solo";
    viewDd.textContent = altAngle ? "Three-quarter macro" : "4K macro";
  }
  const fadePlateIn = (p: Piece, md: Mood) => {
    if (current === p && solo && !altAngle && mood === md && gl.hasPlate(p.slug, md) && S.detailPlateBlend < 0.999)
      tween("plate", S.detailPlateBlend, 1, 180, (v) => (S.detailPlateBlend = v));
  };

  async function openDetail(p: Piece, instant = false, angle = false) {
    const tok = ++navToken;
    opticsPinned = opticsHeld = false;
    setHover(0, null);
    mode = "transition";
    app.dataset.mode = "transition";
    current = p;
    solo = true;
    altAngle = angle && !!p.macros;
    tweens.delete("plate");
    S.detailSlug = p.slug;
    S.detailPlateBlend = 0;
    const md = mood;
    const plate = gl.preloadPlate(p.slug, md);
    syncOptics(true);
    if (p.macros) { new Image().src = p.macros.day; new Image().src = p.macros.night; }
    if (instant) {
      await plate;
      if (tok !== navToken) return;
      S.detailPlateBlend = !altAngle && gl.hasPlate(p.slug, mood) ? 1 : 0;
    } else if (!gl.hasPlate(p.slug, md)) {
      await Promise.race([plate, wait(220)]);
      if (tok !== navToken) return;
    }
    const from = [...baseRect] as Rect, to = detailRect(p);
    await Promise.all([
      isolate(p.id, instant),
      tween("zoom", 0, 1, instant ? 0 : 460, (n) => {
        baseRect = [0, 1, 2, 3].map((i) => lerp(from[i], to[i], n)) as Rect;
        if (!instant && !altAngle && gl.hasPlate(p.slug, mood)) S.detailPlateBlend = smooth(0.14, 0.86, n);
      }, easeInOutQuart),
    ]);
    if (tok !== navToken) return;
    const macro = altAngle ? macroFor(p, mood) : null;
    if (macro) await showMacro(macro, instant);
    else hideMacro(true);
    if (tok !== navToken) return;
    mode = "detail";
    app.dataset.mode = "detail";
    fillPanel(p);
    panel.classList.remove("hidden");
    kick();
    if (instant) return;
    if (!altAngle && S.detailPlateBlend < 0.999) {
      if (gl.hasPlate(p.slug, mood)) fadePlateIn(p, mood);
      else plate.then((ok) => ok && tok === navToken && fadePlateIn(p, md));
    }
    // precarga: el otro ambiente y las piezas vecinas
    const i = pieces.findIndex((x) => x.id === p.id);
    (async () => {
      await plate;
      if (tok !== navToken) return;
      await gl.preloadPlate(p.slug, md === "day" ? "night" : "day");
      if (tok !== navToken) return;
      await gl.preloadPlate(pieces[(i + 1) % pieces.length].slug, md);
      if (tok !== navToken) return;
      await gl.preloadPlate(pieces[(i - 1 + pieces.length) % pieces.length].slug, md);
    })();
  }

  /** En pantallas verticales: pieza centrada y arriba del panel, dentro del plato 4K. */
  function detailRect(p: Piece): Rect {
    const f = stage.clientWidth / Math.max(1, stage.clientHeight) / (m.width / m.height);
    if (f >= 1) return p.zoomRect;
    const [px, py, pz] = p.zoomRect, z = pz * 0.6;
    const x = Math.min(px + pz - z * (0.5 + f / 2), Math.max(px - z * (0.5 - f / 2), p.center[0] - z / 2));
    const y = Math.min(py + pz - z, Math.max(py, p.center[1] - z * 0.22));
    return [x, y, z, z];
  }

  async function closeDetail() {
    if (!current || mode === "stage") return;
    const tok = ++navToken;
    mode = "transition";
    app.dataset.mode = "transition";
    panel.classList.add("hidden");
    hideMacro();
    const from = [...baseRect] as Rect;
    await Promise.all([
      tween("plate", S.detailPlateBlend, 0, 200, (v) => (S.detailPlateBlend = v)),
      tween("zoom", 0, 1, 420, (n) => (baseRect = [0, 1, 2, 3].map((i) => lerp(from[i], [stageX, 0, 1, 1][i], n)) as Rect), easeInOutQuart),
      isolate(null),
    ]);
    if (tok !== navToken) return;
    current = null;
    altAngle = false;
    S.detailSlug = null;
    S.detailPlateBlend = 0;
    mode = "stage";
    app.dataset.mode = "stage";
    syncTray();
  }

  async function step(dir: number) {
    if (!current) return;
    const i = pieces.findIndex((x) => x.id === current!.id);
    panel.classList.add("hidden");
    hideMacro();
    await openDetail(pieces[(i + dir + pieces.length) % pieces.length]);
  }

  // --- eventos ---
  let purchaseTimer = 0;
  dayBtn.onclick = () => setMood("day");
  nightBtn.onclick = () => setMood("night");
  $("wordmarkBtn").onclick = () => {
    if (scrollY > 0) scrollTo({ top: 0, behavior: "smooth" });
    if (mode === "stage") { if (opticsPinned) { opticsPinned = false; syncOptics(); } }
    else closeDetail();
  };
  wearAllBtn.onclick = () => wearAll(worn.size === 0);
  $("opticsToggleBtn").onclick = () => { opticsPinned = !opticsPinned; if (opticsPinned) setHover(0, null); syncOptics(); };
  bagBtn.onclick = () => setBag(!bagOpen);
  $("bagCloseBtn").onclick = () => setBag(false);
  bagBackdrop.onclick = () => setBag(false);
  $("bagCheckoutBtn").onclick = () => bagNote.classList.remove("is-gone");
  opticsBar.querySelectorAll<HTMLElement>("[data-layer]").forEach((b) =>
    b.addEventListener("click", () => { layer = Number(b.dataset.layer); syncOptics(true); kick(); }));
  purchaseBtn.onclick = () => {
    if (!current) return;
    addToBag(current);
    purchaseBtn.textContent = "Added to bag";
    clearTimeout(purchaseTimer);
    purchaseTimer = window.setTimeout(() => (purchaseBtn.textContent = "Purchase"), 1600);
    setTimeout(() => setBag(true), 260);
  };
  angleBtn.onclick = () => {
    const p = current;
    if (!p) return;
    const macro = macroFor(p, mood);
    if (!macro) return;
    altAngle = !altAngle;
    if (altAngle) showMacro(macro);
    else {
      hideMacro();
      if (solo) {
        if (gl.hasPlate(p.slug, mood)) { S.detailPlateBlend = 1; kick(); }
        else { const md = mood; gl.preloadPlate(p.slug, md).then((ok) => ok && fadePlateIn(p, md)); }
      }
    }
    syncPanelView();
  };
  contextBtn.onclick = () => {
    const p = current;
    if (!p || altAngle) return;
    solo = !solo;
    const has = gl.hasPlate(p.slug, mood);
    if (solo && !has) { const md = mood; gl.preloadPlate(p.slug, md).then((ok) => ok && fadePlateIn(p, md)); }
    isolate(solo ? p.id : null);
    tween("plate", S.detailPlateBlend, solo && has ? 1 : 0, 240, (v) => (S.detailPlateBlend = v));
    syncPanelView();
  };
  $("detailCloseBtn").onclick = () => void closeDetail();
  $("detailPrevBtn").onclick = () => void step(-1);
  $("detailNextBtn").onclick = () => void step(1);

  const startDrag = (e: PointerEvent, el: HTMLElement) => {
    e.stopPropagation();
    dragging = true;
    stage.classList.add("is-optics-drag");
    el.setPointerCapture(e.pointerId);
  };
  handle.addEventListener("pointerdown", (e) => startDrag(e, handle));
  handle.addEventListener("pointerup", (e) => { dragging = false; stage.classList.remove("is-optics-drag"); handle.releasePointerCapture(e.pointerId); });
  stage.addEventListener("pointerdown", (e) => {
    if (opticsOn() && layer === 0 && Math.abs(e.clientX - S.opticsSplit * innerWidth) < 28) startDrag(e, stage);
  });
  const endDrag = (e: PointerEvent) => {
    if (!dragging) return;
    dragging = false;
    stage.classList.remove("is-optics-drag");
    if (stage.hasPointerCapture(e.pointerId)) stage.releasePointerCapture(e.pointerId);
  };
  // móvil vertical: deslizar en horizontal recorre la mano; el scroll vertical sigue siendo de la página
  let stageX = 0, swipe: { x: number; ox: number } | null = null, swiped = false;
  const panRange = () => Math.max(0, (1 - stage.clientWidth / Math.max(1, stage.clientHeight) / (m.width / m.height)) / 2);
  stage.addEventListener("pointerdown", (e) => {
    if (e.pointerType === "touch" && mode === "stage" && panRange() > 0) { swipe = { x: e.clientX, ox: stageX }; swiped = false; }
  });
  stage.addEventListener("pointermove", (e) => {
    if (!swipe) return;
    const dx = e.clientX - swipe.x, r = panRange();
    if (Math.abs(dx) > 8) swiped = true;
    stageX = baseRect[0] = Math.max(-r, Math.min(r, swipe.ox - (dx / stage.clientWidth) * (1 - 2 * r)));
    kick();
  });
  const endSwipe = () => { swipe = null; };
  stage.addEventListener("pointercancel", endSwipe);
  stage.addEventListener("pointerup", endSwipe);
  stage.addEventListener("pointerup", endDrag);
  stage.addEventListener("pointercancel", endDrag);
  addEventListener("pointermove", (e) => {
    ptrX = e.clientX;
    ptrY = e.clientY;
    pan.tx = (e.clientX / innerWidth) * 2 - 1;
    pan.ty = (e.clientY / innerHeight) * 2 - 1;
    kick();
  });
  stage.addEventListener("pointermove", (e) => {
    ptrIn = true;
    if (dragging || opticsHeld) {
      if (dragging || (opticsHeld && !opticsPinned)) setSplit(e.clientX / Math.max(1, innerWidth));
      updateReadout();
      return;
    }
    if (opticsPinned) { updateReadout(); return; }
    if (mode !== "stage") return;
    const [u, v] = gl.screenToImage(e.clientX, e.clientY, S.zoomRect);
    const id = lookup.hit(u, v, worn);
    setHover(id, id > 0 ? "hand" : null);
  });
  stage.addEventListener("pointerleave", () => {
    ptrIn = false;
    if (hoverSrc === "hand") setHover(0, null);
    kick();
  });
  stage.addEventListener("click", (e) => {
    if (swiped) { swiped = false; return; }
    if (dragging || opticsOn()) return;
    if (mode === "detail") { closeDetail(); return; }
    if (mode !== "stage") return;
    const [u, v] = gl.screenToImage(e.clientX, e.clientY, S.zoomRect);
    const id = lookup.hit(u, v, worn);
    if (id > 0) openDetail(byId.get(id)!);
  });
  addEventListener("keydown", (e) => {
    if (!ready) return;
    const t = e.target as HTMLElement | null;
    if (t && /INPUT|TEXTAREA|SELECT/.test(t.tagName)) return;
    if (e.code === "Space" && mode === "stage" && !bagOpen && shop.heroVisible()) {
      e.preventDefault();
      if (!opticsHeld) { opticsHeld = true; setHover(0, null); if (!opticsPinned) setSplit(ptrX / innerWidth); syncOptics(); }
    } else if (e.code === "Escape") {
      if (bagOpen) setBag(false);
      else if (mode === "stage") { if (opticsPinned) { opticsPinned = false; syncOptics(); } }
      else closeDetail();
    } else if (mode === "detail" && !bagOpen && e.code === "ArrowRight") step(1);
    else if (mode === "detail" && !bagOpen && e.code === "ArrowLeft") step(-1);
    else if (mode === "stage" && !bagOpen && shop.heroVisible() && /^[0-9]$/.test(e.key)) togglePiece(e.key === "0" ? 10 : Number(e.key));
    else if (e.key === "d" || e.key === "D") setMood("day");
    else if (e.key === "n" || e.key === "N") setMood("night");
  });
  addEventListener("keyup", (e) => { if (e.code === "Space" && opticsHeld) { opticsHeld = false; syncOptics(); } });
  addEventListener("resize", () => {
    gl.resize(stage.clientWidth, stage.clientHeight);
    if (mode === "stage") { const r = panRange(); stageX = baseRect[0] = Math.max(-r, Math.min(r, stageX)); } kick(); if (testMode) gl.render(S); });

  // --- carga ---
  renderBag();
  syncTray();
  gl.resize(stage.clientWidth, stage.clientHeight);
  await Promise.all([gl.load(m), lookup.load("./assets/maps/lookup_hit.png"), Promise.all(thumbDecodes), Promise.race([document.fonts.ready, wait(1200)])]);

  if (testMode) {
    if (params.get("mood") === "night") await setMood("night", true);
    veil.classList.add("is-gone");
    ready = true;
    app.dataset.ready = "true";
    const stack = params.get("stack");
    if (stack !== null) {
      worn.clear();
      for (const s of stack.split(",")) { const id = Number(s.trim()); if (id >= 1 && id <= 10) worn.add(id); }
      for (const p of pieces) { S.pieceAlpha[p.id] = +worn.has(p.id); S.pieceScale[p.id] = 1; }
      syncTray();
    }
    const pop = Number(params.get("pop"));
    if (pop >= 1 && pop <= 10) { S.pieceAlpha[pop] = 1; S.pieceScale[pop] = 1.045; }
    const wa = params.get("wearall");
    if (wa !== null) {
      const k = clamp01(Number(wa));
      for (const p of pieces) { worn.add(p.id); S.pieceAlpha[p.id] = k; S.pieceScale[p.id] = lerp(0.91, 1, k); }
      syncTray();
    }
    const cur = params.get("cursor");
    if (cur) {
      // cursor=u,v en coordenadas de pantalla normalizadas
      const [cx, cy] = cur.split(",").map(Number);
      ptrX = cx * innerWidth;
      ptrY = cy * innerHeight;
      const [u, v] = gl.screenToImage(ptrX, ptrY, S.zoomRect);
      S.cursor = [u, v, 1];
      ptrIn = true; // el bucle de cuadros mantiene la presencia del cursor
    }
    const hv = Number(params.get("hover"));
    if (hv >= 1 && hv <= 10) {
      setHover(hv, "hand");
      tweens.clear();
      S.hoverId = hv;
      S.hoverHold = 1;
      S.hoverSweep = Number(params.get("sweep") ?? "0.45");
    }
    if (params.get("optics") === "1" || params.get("hold") === "1") {
      opticsPinned = params.get("optics") === "1";
      opticsHeld = params.get("hold") === "1";
      layer = Math.max(0, Math.min(4, Number(params.get("layer") ?? "0")));
      S.opticsSplit = Math.max(0.06, Math.min(0.94, Number(params.get("split") ?? "0.22")));
      if (!cur) { ptrX = innerWidth * 0.675; ptrY = innerHeight * 0.43; }
      syncOptics(true);
    }
    const d = params.get("detail");
    if (d && bySlug.has(d)) {
      const p = bySlug.get(d)!;
      await openDetail(p, true, params.get("angle") === "1");
      if (params.get("withstack") === "1") { solo = false; S.detailPlateBlend = 0; await isolate(null, true); syncPanelView(); }
    }
    if (params.get("bag") === "1") { addToBag(pieces[3]); addToBag(pieces[7]); setBag(true); }
    tweens.clear();
    S.zoomRect = viewRect();
    gl.render(S);
    gl.render(S);
    document.body.id = "screenshot-ready";
    return;
  }

  gl.render(S);
  const spent = performance.now() - t0;
  if (spent < 320) await wait(320 - spent);
  requestAnimationFrame(() => requestAnimationFrame(() => {
    ready = true;
    app.dataset.ready = "true";
    setTimeout(() => veil.classList.add("is-gone"), 600);
  }));
}

boot();
