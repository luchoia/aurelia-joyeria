import type { Piece } from "./types";

/** Tienda bajo el hero: catálogo, filtros, formularios y estado de scroll. */
export function initShop(pieces: Piece[], actions: { add: (p: Piece) => void; inspect: (p: Piece) => void }) {
  const app = document.getElementById("app")!;
  const grid = document.getElementById("productGrid")!;
  const filters = [...document.querySelectorAll<HTMLButtonElement>(".filter")];

  // --- catálogo: dos fotos por pieza (día y noche) que cambian con la luz del hero ---
  const cards = pieces.map((p) => {
    const card = document.createElement("article");
    card.className = "product";
    card.dataset.category = p.category;
    card.innerHTML = `
      <button class="product-media" type="button" aria-label="View ${p.name}">
        <img class="mood-img is-day" src="./assets/cards/day_${p.slug}.webp" alt="${p.name} worn on the hand" loading="lazy" decoding="async" width="800" height="1000" />
        <img class="mood-img is-night" src="./assets/cards/night_${p.slug}.webp" alt="" loading="lazy" decoding="async" width="800" height="1000" />
      </button>
      <div class="product-row"><h3 class="product-name">${p.name}</h3><span class="product-price">${p.price}</span></div>
      <p class="product-metal">${p.metal}</p>
      <div class="product-actions">
        <button class="action-link" type="button" data-act="add">Add to bag</button>
        <button class="action-link" type="button" data-act="see">View piece</button>
      </div>`;
    const media = card.querySelector<HTMLElement>(".product-media")!;
    media.addEventListener("click", () => openView(p));
    card.querySelector('[data-act="see"]')!.addEventListener("click", () => openView(p));
    // precarga el primer plano 4K al acercarse, para que la animación arranque sin espera
    const warm = () => closeup(p, mood());
    media.addEventListener("pointerenter", warm, { once: true });
    media.addEventListener("touchstart", warm, { once: true, passive: true });
    card.querySelector('[data-act="add"]')!.addEventListener("click", () => actions.add(p));
    grid.append(card);
    return card;
  });

  const count = (c?: string) => String(pieces.filter((p) => !c || p.category === c).length);
  document.getElementById("countAll")!.textContent = count();
  document.getElementById("countWrist")!.textContent = count("Wrist");
  document.getElementById("countRings")!.textContent = count("Rings");

  const setFilter = (f: string) => {
    for (const b of filters) {
      const on = b.dataset.filter === f;
      b.classList.toggle("is-on", on);
      b.setAttribute("aria-pressed", String(on));
    }
    for (const c of cards) c.hidden = f !== "all" && c.dataset.category !== f;
  };
  for (const b of filters) b.addEventListener("click", () => setFilter(b.dataset.filter!));
  document.querySelectorAll<HTMLAnchorElement>("[data-filter-link]").forEach((a) => a.addEventListener("click", () => setFilter(a.dataset.filterLink!)));

  // --- menú móvil: cerrar al elegir un destino ---
  const menu = document.getElementById("mobileMenu")!;
  menu.querySelectorAll("a").forEach((a) => a.addEventListener("click", () => menu.hidePopover()));

  // --- formulario de contacto: abre WhatsApp con el mensaje ya escrito ---
  const select = document.getElementById("pieceSelect") as HTMLSelectElement;
  for (const p of pieces) select.add(new Option(`${p.name}, ${p.price}`, p.name));
  const form = document.getElementById("contactForm") as HTMLFormElement;
  const note = document.getElementById("formNote")!;
  form.addEventListener("submit", (e) => {
    e.preventDefault();
    const bad = [...form.querySelectorAll<HTMLInputElement | HTMLTextAreaElement>("[required]")].filter((f) => !f.checkValidity());
    form.querySelectorAll("[aria-invalid]").forEach((f) => f.removeAttribute("aria-invalid"));
    if (bad.length) {
      bad.forEach((f) => f.setAttribute("aria-invalid", "true"));
      bad[0].focus();
      note.textContent = "Add your name, a valid email and a message.";
      return;
    }
    const d = new FormData(form);
    const text = [`Hi Aurelia, I am ${d.get("name")} (${d.get("email")}).`, d.get("piece") ? `Piece: ${d.get("piece")}.` : "", String(d.get("message"))].filter(Boolean).join("\n");
    window.open(`https://wa.me/${form.dataset.whatsapp}?text=${encodeURIComponent(text)}`, "_blank", "noopener");
    note.textContent = "WhatsApp opened with your message. Send it there to reach a jeweller.";
  });

  // ponytail: sin backend; conectar a Resend o Supabase antes de publicar
  const news = document.getElementById("newsletterForm") as HTMLFormElement;
  const newsNote = document.getElementById("newsNote")!;
  news.addEventListener("submit", (e) => {
    e.preventDefault();
    const input = news.elements.namedItem("email") as HTMLInputElement;
    newsNote.textContent = input.checkValidity() ? `Thanks. We will write to ${input.value} when new pieces arrive.` : "Enter a valid email address.";
  });

  // --- página de producto: la foto crece desde la tarjeta hasta pantalla completa ---
  const pv = document.getElementById("productView")!;
  const frame = document.getElementById("pvFrame")!;
  const pvMedia = document.getElementById("pvMedia")!;
  const pvPanel = document.getElementById("pvPanel")!;
  const imgDay = document.getElementById("pvImgDay") as HTMLImageElement;
  const imgNight = document.getElementById("pvImgNight") as HTMLImageElement;
  const behind = [document.getElementById("top")!, document.querySelector<HTMLElement>(".site")!, document.querySelector<HTMLElement>(".site-footer")!];
  const reduced = matchMedia("(prefers-reduced-motion: reduce)");
  const EASE = "cubic-bezier(0.7, 0, 0.2, 1)";
  const W = 3840, H = 2160; // tamaño de los primeros planos
  const mood = () => (app.dataset.mood === "night" ? "night" : "day");
  const cache = new Map<string, Promise<void>>();
  function closeup(p: Piece, m: string) {
    const src = `./assets/closeups/${m}_${p.slug}.webp`;
    if (!cache.has(src)) { const im = new Image(); im.src = src; cache.set(src, im.decode().catch(() => {})); }
    return cache.get(src)!;
  }
  let cur: Piece | null = null;
  let busy = false;

  /** Recorte de la tarjeta dentro del primer plano (mismo cálculo que pipeline/s10_cards.py). */
  function cropOf(p: Piece) {
    const [x, y, zw] = p.zoomRect;
    const cu = (p.center[0] - x) / zw, cv = (p.center[1] - y) / zw;
    const ch = Math.floor(H * 0.86), cw = Math.floor(ch * 0.8);
    const left = Math.min(Math.max(Math.floor(cu * W - cw / 2), 0), W - cw);
    const top = Math.min(Math.max(Math.floor(cv * H - ch / 2), 0), H - ch);
    return { left, top, cw, cu, cv };
  }
  /** Geometría final: cubre la pantalla; en vertical acerca y sube la pieza sobre el panel. */
  function layout(p: Piece) {
    const vw = innerWidth, vh = innerHeight, portrait = vw < vh * 0.9;
    const s = Math.max(vw / W, vh / H) * (portrait ? 1.35 : 1);
    const { cu, cv } = cropOf(p);
    const left = portrait ? Math.min(0, Math.max(vw - W * s, vw / 2 - cu * W * s)) : (vw - W * s) / 2;
    const top = portrait ? Math.min(0, Math.max(vh - H * s, vh * 0.22 - cv * H * s)) : (vh - H * s) / 2;
    Object.assign(frame.style, { left: `${left}px`, top: `${top}px`, width: `${W * s}px`, height: `${H * s}px` });
    return { s, left, top };
  }
  /** Transform y recorte que ponen el primer plano exactamente sobre la foto de la tarjeta. */
  function fromCard(p: Piece, g: { s: number; left: number; top: number }) {
    const card = cards[pieces.indexOf(p)];
    const box = card.querySelector(".product-media")!.getBoundingClientRect();
    const im = card.querySelector(".mood-img")!.getBoundingClientRect(); // incluye el zoom de hover
    const c = cropOf(p), s0 = im.width / c.cw;
    const tx = im.left - c.left * s0 - g.left, ty = im.top - c.top * s0 - g.top;
    const visible = !card.hidden && box.bottom > 0 && box.top < innerHeight;
    return {
      visible, card,
      transform: `translate(${tx}px, ${ty}px) scale(${s0 / g.s})`,
      clip: `inset(${box.top}px ${innerWidth - box.right}px ${innerHeight - box.bottom}px ${box.left}px)`,
    };
  }
  function fill(p: Piece) {
    cur = p;
    document.getElementById("pvTitle")!.textContent = p.name;
    document.getElementById("pvDesc")!.textContent = p.desc;
    document.getElementById("pvMetal")!.textContent = p.metal;
    document.getElementById("pvStones")!.textContent = p.stones;
    document.getElementById("pvPrice")!.textContent = p.price;
    pvPanel.classList.remove("side-left", "side-right");
    pvPanel.classList.add(p.panelSide === "left" ? "side-left" : "side-right");
    imgDay.src = `./assets/closeups/day_${p.slug}.webp`;
    imgNight.src = `./assets/closeups/night_${p.slug}.webp`;
    imgDay.alt = `${p.name}, close-up on the hand`;
  }

  async function openView(p: Piece) {
    if (busy || cur) return;
    busy = true;
    await Promise.race([closeup(p, mood()), new Promise((r) => setTimeout(r, 1500))]);
    fill(p);
    pvPanel.classList.add("hidden");
    pv.hidden = false;
    document.documentElement.classList.add("is-locked");
    behind.forEach((el) => (el.inert = true));
    const g = layout(p);
    const f = fromCard(p, g);
    if (!reduced.matches) {
      f.card.style.visibility = "hidden";
      const opt = { duration: 720, easing: EASE };
      await Promise.all([
        frame.animate([{ transform: f.transform }, { transform: "none" }], opt).finished,
        pvMedia.animate([{ clipPath: f.clip }, { clipPath: "inset(0px 0px 0px 0px)" }], opt).finished,
      ]);
      f.card.style.visibility = "";
    }
    pvPanel.classList.remove("hidden");
    (document.getElementById("pvAdd") as HTMLButtonElement).focus({ preventScroll: true });
    busy = false;
  }

  async function closeView(animate = true) {
    if (busy || !cur) return;
    busy = true;
    const p = cur;
    pvPanel.classList.add("hidden");
    const f = fromCard(p, layout(p));
    if (animate && !reduced.matches) {
      if (f.visible) {
        f.card.style.visibility = "hidden";
        const opt = { duration: 620, easing: EASE, fill: "forwards" as const };
        await Promise.all([
          frame.animate([{ transform: "none" }, { transform: f.transform }], opt).finished,
          pvMedia.animate([{ clipPath: "inset(0px 0px 0px 0px)" }, { clipPath: f.clip }], opt).finished,
        ]);
        f.card.style.visibility = "";
      } else await pv.animate([{ opacity: 1 }, { opacity: 0 }], { duration: 320, easing: "ease-out" }).finished;
    }
    pv.hidden = true;
    frame.getAnimations().forEach((a) => a.cancel());
    pvMedia.getAnimations().forEach((a) => a.cancel());
    document.documentElement.classList.remove("is-locked");
    behind.forEach((el) => (el.inert = false));
    cur = null;
    busy = false;
    f.card.querySelector<HTMLElement>(".product-media")!.focus({ preventScroll: true });
  }

  function stepView(dir: number) {
    if (!cur || busy) return;
    const p = pieces[(pieces.indexOf(cur) + dir + pieces.length) % pieces.length];
    closeup(p, mood()).then(() => {
      fill(p);
      layout(p);
      frame.animate([{ opacity: 0.2 }, { opacity: 1 }], { duration: 380, easing: "ease-out" });
    });
  }

  document.getElementById("pvClose")!.addEventListener("click", () => closeView());
  document.getElementById("pvPrev")!.addEventListener("click", () => stepView(-1));
  document.getElementById("pvNext")!.addEventListener("click", () => stepView(1));
  document.getElementById("pvAdd")!.addEventListener("click", () => cur && actions.add(cur));
  document.getElementById("pvTry")!.addEventListener("click", async () => {
    const p = cur;
    if (!p) return;
    await closeView(false);
    actions.inspect(p);
  });
  pvMedia.addEventListener("click", () => closeView());
  addEventListener("resize", () => cur && layout(cur));
  addEventListener("keydown", (e) => {
    if (!cur || app.dataset.bag === "open") return;
    if (e.key === "Escape") closeView();
    else if (e.key === "ArrowRight") stepView(1);
    else if (e.key === "ArrowLeft") stepView(-1);
  });

  // --- estado de scroll: barra superior sólida fuera del hero; atajos solo dentro ---
  let heroVisible = true;
  new IntersectionObserver(([e]) => {
    heroVisible = e.intersectionRatio > 0.35;
    app.dataset.scrolled = String(e.intersectionRatio < 0.92);
  }, { threshold: [0, 0.35, 0.92, 1] }).observe(document.getElementById("top")!);
  return { heroVisible: () => heroVisible };
}
