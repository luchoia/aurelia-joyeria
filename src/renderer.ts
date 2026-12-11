// Renderizador WebGL2: un triángulo a pantalla completa y 3 programas.
import { DETAIL_FRAG, MAX_SPARKLES, OPTICS_FRAG, PHOTO_FRAG, VERT } from "./shaders";
import type { Manifest, Rect, RenderState } from "./types";

type Mood = "day" | "night";
type MoodTex = Record<"baseFull" | "baseBare" | "wristFull" | "wristBare" | "ringsFull" | "ringsBare" | "shadowWrist" | "shadowRings" | "flareWrist" | "flareRings", WebGLTexture>;
type Filter = "mipmap" | "linear" | "nearest";

const A = "./assets/";
const MAX_PLATES = 4;

export function loadImage(src: string): Promise<HTMLImageElement> {
  return new Promise((ok, fail) => {
    const im = new Image();
    im.crossOrigin = "anonymous";
    im.decoding = "async";
    im.onload = () => ok(im);
    im.onerror = () => fail(new Error(`No se pudo cargar ${src}`));
    im.src = src;
  });
}

const smooth = (a: number, b: number, x: number) => {
  const t = Math.max(0, Math.min(1, (x - a) / (b - a)));
  return t * t * (3 - 2 * t);
};
const hex = (h: string) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16) / 255);

export class Renderer {
  readonly gl: WebGL2RenderingContext;
  private photo: WebGLProgram;
  private detail: WebGLProgram;
  private optics: WebGLProgram;
  private vao: WebGLVertexArrayObject;
  private u = new Map<WebGLProgram, Map<string, WebGLUniformLocation | null>>();
  private moods = {} as Record<Mood, MoodTex>;
  private shared = {} as Record<"masksWrist" | "masksRingsA" | "masksRingsB" | "idMat" | "depth" | "normFull" | "normBare", WebGLTexture>;
  private plates = new Map<string, WebGLTexture>();
  private inflight = new Map<string, Promise<boolean>>();
  private aniso: EXT_texture_filter_anisotropic | null;
  private maxAniso = 1;
  private maxTex: number;
  private m!: Manifest;
  width = 1;
  height = 1;
  ready = false;

  constructor(private canvas: HTMLCanvasElement) {
    const gl = canvas.getContext("webgl2", { alpha: false, antialias: true, depth: false, stencil: false, powerPreference: "high-performance" });
    if (!gl) throw new Error("WebGL2 no disponible");
    this.gl = gl;
    this.maxTex = gl.getParameter(gl.MAX_TEXTURE_SIZE) || 4096;
    this.aniso = gl.getExtension("EXT_texture_filter_anisotropic");
    if (this.aniso) this.maxAniso = Math.min(8, gl.getParameter(this.aniso.MAX_TEXTURE_MAX_ANISOTROPY_EXT) || 1);
    this.photo = this.program(PHOTO_FRAG);
    this.detail = this.program(DETAIL_FRAG);
    this.optics = this.program(OPTICS_FRAG);
    this.vao = gl.createVertexArray()!;
  }

  private program(frag: string) {
    const gl = this.gl;
    const sh = (type: number, src: string) => {
      const s = gl.createShader(type)!;
      gl.shaderSource(s, src);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(`Shader: ${gl.getShaderInfoLog(s)}`);
      return s;
    };
    const p = gl.createProgram()!;
    gl.attachShader(p, sh(gl.VERTEX_SHADER, VERT));
    gl.attachShader(p, sh(gl.FRAGMENT_SHADER, frag));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(`Link: ${gl.getProgramInfoLog(p)}`);
    this.u.set(p, new Map());
    return p;
  }

  private loc(p: WebGLProgram, name: string) {
    const m = this.u.get(p)!;
    if (!m.has(name)) m.set(name, this.gl.getUniformLocation(p, name));
    return m.get(name)!;
  }

  /** Reduce imágenes que superan MAX_TEXTURE_SIZE. */
  private fit(im: HTMLImageElement): TexImageSource {
    const s = this.maxTex / Math.max(im.naturalWidth, im.naturalHeight);
    if (s >= 1) return im;
    const c = document.createElement("canvas");
    c.width = Math.floor(im.naturalWidth * s);
    c.height = Math.floor(im.naturalHeight * s);
    const ctx = c.getContext("2d")!;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(im, 0, 0, c.width, c.height);
    return c;
  }

  private texture(im: HTMLImageElement, filter: Filter) {
    const gl = this.gl;
    const t = gl.createTexture()!;
    gl.activeTexture(gl.TEXTURE0);
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.pixelStorei(gl.UNPACK_PREMULTIPLY_ALPHA_WEBGL, false);
    gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, this.fit(im));
    const f = filter === "nearest" ? gl.NEAREST : gl.LINEAR;
    if (filter === "mipmap") {
      gl.generateMipmap(gl.TEXTURE_2D);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
      if (this.aniso && this.maxAniso > 1) gl.texParameterf(gl.TEXTURE_2D, this.aniso.TEXTURE_MAX_ANISOTROPY_EXT, this.maxAniso);
    } else gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, f);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, f);
    return t;
  }

  private async loadMood(mood: Mood): Promise<MoodTex> {
    const files: [keyof MoodTex, string, Filter][] = [
      ["baseFull", `plates/base_${mood}_full.webp`, "mipmap"],
      ["baseBare", `plates/base_${mood}_bare.webp`, "mipmap"],
      ["wristFull", `plates/wrist_${mood}_full.webp`, "mipmap"],
      ["wristBare", `plates/wrist_${mood}_bare.webp`, "mipmap"],
      ["ringsFull", `plates/rings_${mood}_full.webp`, "mipmap"],
      ["ringsBare", `plates/rings_${mood}_bare.webp`, "mipmap"],
      ["shadowWrist", `shadow/shadow_wrist_${mood}.webp`, "linear"],
      ["shadowRings", `shadow/shadow_rings_${mood}.webp`, "linear"],
      ["flareWrist", `flare/flare_wrist_${mood}.png`, "linear"],
      ["flareRings", `flare/flare_rings_${mood}.png`, "linear"],
    ];
    const ims = await Promise.all(files.map(([, f]) => loadImage(A + f)));
    const out = {} as MoodTex;
    files.forEach(([k, , filt], i) => (out[k] = this.texture(ims[i], filt)));
    return out;
  }

  async load(m: Manifest) {
    this.m = m;
    const shared: [keyof Renderer["shared"], string, Filter][] = [
      ["masksWrist", "masks/masks_wrist.png", "mipmap"],
      ["masksRingsA", "masks/masks_rings_a.png", "mipmap"],
      ["masksRingsB", "masks/masks_rings_b.png", "mipmap"],
      ["idMat", "maps/maps_id_mat.png", "nearest"],
      ["depth", "maps/maps_depth.png", "nearest"],
      ["normFull", "maps/normals_full.webp", "linear"],
      ["normBare", "maps/normals_bare.webp", "linear"],
    ];
    const [day, night, ims] = await Promise.all([
      this.loadMood("day"),
      this.loadMood("night"),
      Promise.all(shared.map(([, f]) => loadImage(A + f))),
    ]);
    this.moods = { day, night };
    shared.forEach(([k, , f], i) => (this.shared[k] = this.texture(ims[i], f)));

    const gl = this.gl;
    const center = new Float32Array(22), bbox = new Float32Array(44), colors = new Float32Array(33);
    for (const p of m.pieces) {
      center.set(p.center, p.id * 2);
      bbox.set(p.bbox, p.id * 4);
      colors.set(p.vizColor.map((c) => c / 255), p.id * 3);
    }
    const aspect = m.width / m.height;
    gl.useProgram(this.photo);
    ["uBaseFull", "uBaseBare", "uWristFull", "uWristBare", "uRingsFull", "uRingsBare", "uMasksWrist", "uMasksRingsA", "uMasksRingsB",
      "uShadowWrist", "uShadowRings", "uFlareWrist", "uFlareRings", "uNormFull"].forEach((n, i) => gl.uniform1i(this.loc(this.photo, n), i));
    gl.uniform1f(this.loc(this.photo, "uImgAspect"), aspect);
    gl.uniform4fv(this.loc(this.photo, "uWristBox"), m.wristBox);
    gl.uniform4fv(this.loc(this.photo, "uRingsBox"), m.ringsBox);
    gl.uniform1f(this.loc(this.photo, "uRatioMax"), m.ratioMax);
    gl.uniform2fv(this.loc(this.photo, "uPieceCenter"), center);
    gl.uniform4fv(this.loc(this.photo, "uPieceBbox"), bbox);
    const sp = new Float32Array(MAX_SPARKLES * 4);
    m.sparkles.slice(0, MAX_SPARKLES).forEach((s, i) => sp.set(s, i * 4));
    gl.uniform4fv(this.loc(this.photo, "uSparkles"), sp);
    gl.uniform1i(this.loc(this.photo, "uSparkleCount"), Math.min(MAX_SPARKLES, m.sparkles.length));
    gl.useProgram(this.detail);
    gl.uniform1i(this.loc(this.detail, "uDetailTex"), 0);
    gl.uniform1f(this.loc(this.detail, "uImgAspect"), aspect);
    gl.useProgram(this.optics);
    ["uIdMat", "uDepth", "uNormFull", "uNormBare", "uMasksWrist", "uMasksRingsA", "uMasksRingsB", "uBasePhoto"].forEach((n, i) =>
      gl.uniform1i(this.loc(this.optics, n), i));
    gl.uniform1f(this.loc(this.optics, "uImgAspect"), aspect);
    gl.uniform4fv(this.loc(this.optics, "uWristBox"), m.wristBox);
    gl.uniform4fv(this.loc(this.optics, "uRingsBox"), m.ringsBox);
    gl.uniform3fv(this.loc(this.optics, "uPieceColors"), colors);
    gl.uniform2f(this.loc(this.optics, "uIdMatSize"), ims[3].naturalWidth, ims[3].naturalHeight);
    this.ready = true;
  }

  // --- Platos de detalle 4K (caché LRU de 4) ---
  preloadPlate(slug: string, mood: Mood): Promise<boolean> {
    const key = `${mood}_${slug}`;
    const t = this.plates.get(key);
    if (t) {
      this.plates.delete(key);
      this.plates.set(key, t);
      return Promise.resolve(true);
    }
    const busy = this.inflight.get(key);
    if (busy) return busy;
    const job = loadImage(`${A}closeups/${key}.webp`)
      .then((im) => {
        this.inflight.delete(key);
        if (!this.plates.has(key)) this.plates.set(key, this.texture(im, "mipmap"));
        while (this.plates.size > MAX_PLATES) {
          const old = this.plates.keys().next().value!;
          this.gl.deleteTexture(this.plates.get(old)!);
          this.plates.delete(old);
        }
        return true;
      })
      .catch(() => (this.inflight.delete(key), false));
    this.inflight.set(key, job);
    return job;
  }
  hasPlate(slug: string, mood: Mood) {
    return this.plates.has(`${mood}_${slug}`);
  }

  resize(w: number, h: number) {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.width = Math.max(1, Math.round(w * dpr));
    this.height = Math.max(1, Math.round(h * dpr));
    if (this.canvas.width !== this.width || this.canvas.height !== this.height) {
      this.canvas.width = this.width;
      this.canvas.height = this.height;
    }
    this.gl.viewport(0, 0, this.width, this.height);
  }

  /** Pantalla (px CSS) → coordenadas de imagen [0..1] con el rectángulo de cámara dado. */
  screenToImage(x: number, y: number, rect: Rect): [number, number] {
    const r = this.canvas.getBoundingClientRect();
    let u = (x - r.left) / Math.max(1, r.width), v = (y - r.top) / Math.max(1, r.height);
    const va = r.width / Math.max(1, r.height), ia = this.m.width / this.m.height;
    if (va > ia) v = (v - 0.5) * (ia / va) + 0.5;
    else u = (u - 0.5) * (va / ia) + 0.5;
    return [rect[0] + u * rect[2], rect[1] + v * rect[3]];
  }

  private bind(unit: number, t: WebGLTexture) {
    this.gl.activeTexture(this.gl.TEXTURE0 + unit);
    this.gl.bindTexture(this.gl.TEXTURE_2D, t);
  }

  private grade(p: WebGLProgram, night: number, s: RenderState) {
    const g = night > 0.5 ? s.tuning.gradeNight : s.tuning.gradeDay;
    this.gl.uniform4f(this.loc(p, "uGrade"), g[0], g[1], g[2], g[3]);
  }

  private blend(alpha: number) {
    const gl = this.gl;
    if (alpha < 0.999) {
      gl.enable(gl.BLEND);
      gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    } else gl.disable(gl.BLEND);
  }

  private drawPhoto(mood: Mood, alpha: number, s: RenderState, allOn: number) {
    const gl = this.gl, p = this.photo, t = this.moods[mood], night = mood === "night" ? 1 : 0;
    const g = s.tuning.glint, l = s.tuning.light;
    gl.useProgram(p);
    [t.baseFull, t.baseBare, t.wristFull, t.wristBare, t.ringsFull, t.ringsBare, this.shared.masksWrist, this.shared.masksRingsA,
      this.shared.masksRingsB, t.shadowWrist, t.shadowRings, t.flareWrist, t.flareRings, this.shared.normFull].forEach((x, i) => this.bind(i, x));
    gl.uniform2f(this.loc(p, "uViewport"), this.width, this.height);
    gl.uniform4fv(this.loc(p, "uZoomRect"), s.zoomRect);
    gl.uniform1f(this.loc(p, "uOutAlpha"), alpha);
    gl.uniform1f(this.loc(p, "uIsNight"), night);
    gl.uniform1f(this.loc(p, "uAllOn"), allOn);
    gl.uniform1f(this.loc(p, "uTime"), s.time);
    gl.uniform1fv(this.loc(p, "uPieceAlpha"), s.pieceAlpha);
    gl.uniform1fv(this.loc(p, "uPieceScale"), s.pieceScale);
    gl.uniform1i(this.loc(p, "uHoverId"), s.hoverId);
    gl.uniform1f(this.loc(p, "uHoverSweep"), s.hoverSweep);
    gl.uniform1f(this.loc(p, "uHoverHold"), s.hoverHold);
    gl.uniform4f(this.loc(p, "uGlintParams"), g.strength, g.baseGlow, g.specular, g.bandWidth);
    gl.uniform4f(this.loc(p, "uGlintExtra"), g.shininess, g.holdLift, g.holdLiftNight, 0);
    gl.uniform3fv(this.loc(p, "uGlintWarm"), hex(g.warmTint));
    gl.uniform3fv(this.loc(p, "uGlintCool"), hex(g.coolTint));
    gl.uniform4f(this.loc(p, "uLightParams"), l.flare, l.shadowStrength, l.shadowFloor, l.bounce);
    gl.uniform3fv(this.loc(p, "uCursor"), s.cursor);
    this.grade(p, night, s);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  private drawPlate(tex: WebGLTexture, plateRect: Rect, alpha: number, night: number, s: RenderState) {
    const gl = this.gl, p = this.detail;
    gl.useProgram(p);
    this.bind(0, tex);
    gl.uniform2f(this.loc(p, "uViewport"), this.width, this.height);
    gl.uniform4fv(this.loc(p, "uZoomRect"), s.zoomRect);
    gl.uniform4fv(this.loc(p, "uPlateRect"), plateRect);
    gl.uniform1f(this.loc(p, "uAlpha"), alpha);
    this.grade(p, night, s);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  render(s: RenderState) {
    if (!this.ready) return;
    const gl = this.gl;
    gl.bindVertexArray(this.vao);
    gl.disable(gl.SCISSOR_TEST);

    // Todo puesto y quieto → plato completo literal (sin fantasmas)
    let minA = 1, maxPop = 0;
    for (let i = 1; i <= 10; i++) {
      minA = Math.min(minA, s.pieceAlpha[i]);
      maxPop = Math.max(maxPop, Math.abs(s.pieceScale[i] - 1));
    }
    const allOn = smooth(0.92, 1, minA) * (1 - smooth(0, 0.035, maxPop));

    const piece = s.detailSlug ? this.m.pieces.find((p) => p.slug === s.detailSlug) : null;
    const plateBlend = piece ? Math.max(0, Math.min(1, s.detailPlateBlend)) : 0;
    const zr = piece?.zoomRect;
    const covered = !!zr && plateBlend >= 0.999 && s.zoomRect[0] >= zr[0] - 1e-4 && s.zoomRect[1] >= zr[1] - 1e-4 &&
      s.zoomRect[0] + s.zoomRect[2] <= zr[0] + zr[2] + 1e-4 && s.zoomRect[1] + s.zoomRect[3] <= zr[1] + zr[3] + 1e-4;

    const layer = (mood: Mood, alpha: number) => {
      const night = mood === "night" ? 1 : 0;
      const plate = piece && plateBlend > 0.001 ? this.plates.get(`${mood}_${piece.slug}`) : undefined;
      if (plate && covered) {
        this.blend(alpha);
        this.drawPlate(plate, zr!, alpha, night, s);
        return;
      }
      this.blend(alpha);
      this.drawPhoto(mood, alpha, s, allOn);
      if (plate) {
        this.blend(0);
        this.drawPlate(plate, zr!, alpha * plateBlend, night, s);
      }
    };
    if (s.night <= 0.001) layer("day", 1);
    else if (s.night >= 0.999) layer("night", 1);
    else {
      layer("day", 1);
      layer("night", s.night);
    }

    if (s.opticsAlpha > 0.001) {
      const x0 = Math.floor((s.opticsLayer === 0 ? s.opticsSplit : 0) * this.width);
      const p = this.optics;
      gl.enable(gl.SCISSOR_TEST);
      gl.scissor(x0, 0, Math.max(0, this.width - x0), this.height);
      this.blend(0);
      gl.useProgram(p);
      const sh = this.shared;
      [sh.idMat, sh.depth, sh.normFull, sh.normBare, sh.masksWrist, sh.masksRingsA, sh.masksRingsB,
        this.moods[s.night > 0.5 ? "night" : "day"].baseBare].forEach((x, i) => this.bind(i, x));
      gl.uniform2f(this.loc(p, "uViewport"), this.width, this.height);
      gl.uniform4fv(this.loc(p, "uZoomRect"), s.zoomRect);
      gl.uniform1fv(this.loc(p, "uPieceAlpha"), s.pieceAlpha);
      gl.uniform1i(this.loc(p, "uHoverId"), s.hoverId);
      gl.uniform1f(this.loc(p, "uOpticsAlpha"), s.opticsAlpha);
      gl.uniform1f(this.loc(p, "uOpticsSplit"), s.opticsSplit);
      gl.uniform1i(this.loc(p, "uOpticsLayer"), s.opticsLayer);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.disable(gl.SCISSOR_TEST);
    }
    gl.disable(gl.BLEND);
  }
}
