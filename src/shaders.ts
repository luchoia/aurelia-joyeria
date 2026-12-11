// Programas GLSL: composición fotográfica, plato de detalle 4K y capa de percepción.

const GRADE = /* glsl */ `
uniform vec4 uGrade; // (exposición EV, contraste, calidez, saturación)
vec3 applyGrade(vec3 c) {
  if (abs(uGrade.x) < 0.001 && abs(uGrade.y - 1.0) < 0.001 && abs(uGrade.z) < 0.001 && abs(uGrade.w - 1.0) < 0.001) return c;
  vec3 g = c * exp2(uGrade.x);
  g *= vec3(1.0 + uGrade.z * 0.28, 1.0 + uGrade.z * 0.04, 1.0 - uGrade.z * 0.28);
  g = (g - 0.5) * uGrade.y + 0.5;
  float l = dot(g, vec3(0.299, 0.587, 0.114));
  return clamp(mix(vec3(l), g, uGrade.w), 0.0, 1.0);
}
`;

const COVER = /* glsl */ `
uniform vec2 uViewport;
uniform float uImgAspect;
uniform vec4 uZoomRect;
// object-fit: cover + rectángulo de cámara (pan/zoom) en coordenadas de imagen
vec2 coverUv(vec2 s) {
  float va = uViewport.x / max(1.0, uViewport.y);
  if (va > uImgAspect) s.y = (s.y - 0.5) * (uImgAspect / va) + 0.5;
  else s.x = (s.x - 0.5) * (va / uImgAspect) + 0.5;
  return uZoomRect.xy + s * uZoomRect.zw;
}
`;

export const VERT = /* glsl */ `#version 300 es
precision highp float;
out vec2 vScreenUv;
void main() {
  vec2 p = vec2(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0);
  vScreenUv = vec2(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
  gl_Position = vec4(p, 0.0, 1.0);
}
`;

export const MAX_SPARKLES = 48;

export const PHOTO_FRAG = /* glsl */ `#version 300 es
precision highp float;
in vec2 vScreenUv;
out vec4 outColor;

uniform sampler2D uBaseFull, uBaseBare, uWristFull, uWristBare, uRingsFull, uRingsBare;
uniform sampler2D uMasksWrist, uMasksRingsA, uMasksRingsB;
uniform sampler2D uShadowWrist, uShadowRings, uFlareWrist, uFlareRings, uNormFull;

uniform vec4 uWristBox, uRingsBox;
uniform float uRatioMax, uOutAlpha, uIsNight, uAllOn, uTime;
uniform float uPieceAlpha[11];
uniform float uPieceScale[11];
uniform vec2 uPieceCenter[11];
uniform vec4 uPieceBbox[11];
uniform int uHoverId;
uniform float uHoverSweep, uHoverHold;
uniform vec4 uGlintParams; // (fuerza, brillo base, especular, ancho de banda)
uniform vec4 uGlintExtra;  // (brillo, realce, realce nocturno, -)
uniform vec3 uGlintWarm, uGlintCool;
uniform vec4 uLightParams; // (flare, sombra, piso de sombra, rebote)
uniform vec3 uCursor;      // (u, v, presencia)
uniform vec4 uSparkles[${MAX_SPARKLES}]; // (u, v, tamaño, id)
uniform int uSparkleCount;
${COVER}
${GRADE}

vec3 toLin(vec3 c) { c = clamp(c, 0.0, 1.0); return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), step(vec3(0.04045), c)); }
vec3 toSrgb(vec3 l) { l = clamp(l, 0.0, 1.0); return mix(l * 12.92, 1.055 * pow(l, vec3(1.0 / 2.4)) - 0.055, step(vec3(0.0031308), l)); }

float tileBias() { return uZoomRect.z < 0.65 ? 0.55 : 1.0; }
float boxBlend(vec2 lu) { return smoothstep(0.0, 0.032, min(min(lu.x, 1.0 - lu.x), min(lu.y, 1.0 - lu.y))); }
bool inside(vec2 lu) { return lu.x > 0.0 && lu.x < 1.0 && lu.y > 0.0 && lu.y < 1.0; }

// Plato base con los recortes 4K de muñeca y anillos fundidos por encima
vec3 samplePlate(sampler2D base, sampler2D wrist, sampler2D rings, vec2 uv, vec2 dx, vec2 dy) {
  float b = tileBias();
  vec3 col = textureGrad(base, uv, dx, dy).rgb;
  vec2 wu = (uv - uWristBox.xy) / uWristBox.zw;
  float fw = boxBlend(wu);
  if (fw > 0.001) col = mix(col, textureGrad(wrist, clamp(wu, 0.0005, 0.9995), dx / uWristBox.zw * b, dy / uWristBox.zw * b).rgb, fw);
  vec2 ru = (uv - uRingsBox.xy) / uRingsBox.zw;
  float fr = boxBlend(ru);
  if (fr > 0.001) col = mix(col, textureGrad(rings, clamp(ru, 0.0005, 0.9995), dx / uRingsBox.zw * b, dy / uRingsBox.zw * b).rgb, fr);
  return col;
}

vec2 popUv(int id, vec2 uv) {
  float s = max(0.5, uPieceScale[id]);
  if (abs(s - 1.0) < 0.0004) return uv;
  return uPieceCenter[id] + (uv - uPieceCenter[id]) / s;
}

float pieceMask(int id, vec2 uv, vec2 dx, vec2 dy) {
  if (id <= 4) {
    vec2 lu = (uv - uWristBox.xy) / uWristBox.zw;
    if (!inside(lu)) return 0.0;
    vec4 m = textureGrad(uMasksWrist, lu, dx / uWristBox.zw, dy / uWristBox.zw);
    return id == 1 ? m.r : id == 2 ? m.g : id == 3 ? m.b : m.a;
  }
  vec2 lu = (uv - uRingsBox.xy) / uRingsBox.zw;
  if (!inside(lu)) return 0.0;
  if (id <= 8) {
    vec4 m = textureGrad(uMasksRingsA, lu, dx / uRingsBox.zw, dy / uRingsBox.zw);
    return id == 5 ? m.r : id == 6 ? m.g : id == 7 ? m.b : m.a;
  }
  vec2 m = textureGrad(uMasksRingsB, lu, dx / uRingsBox.zw, dy / uRingsBox.zw).rg;
  return id == 9 ? m.r : m.g;
}

// Atlas de razones lineales (pieza/desnudo) / ratioMax
vec3 wristRatio(int id, vec2 wu) {
  vec2 cell = vec2(float((id - 1) % 2), float((id - 1) / 2));
  vec2 pad = vec2(2.0 / 2048.0, 2.0 / 1364.0) * 2.0;
  return texture(uShadowWrist, (cell + clamp(wu, pad, 1.0 - pad)) / 2.0).rgb * uRatioMax;
}
vec3 ringRatio(int id, vec2 ru) {
  int j = id - 5;
  vec2 cell = vec2(float(j % 3), float(j / 3));
  vec2 pad = vec2(3.0 / 3072.0, 2.0 / 1364.0) * 2.0;
  return texture(uShadowRings, (cell + clamp(ru, pad, 1.0 - pad)) / vec2(3.0, 2.0)).rgb * uRatioMax;
}

bool isWhiteMetal(int id) { return id == 4 || id == 6 || id == 8; }

// Destello de 4 puntas
float star(vec2 d, float size) {
  d /= size;
  float r = length(d);
  float rays = exp(-abs(d.x) * 9.0) * exp(-abs(d.y) * 0.9) + exp(-abs(d.y) * 9.0) * exp(-abs(d.x) * 0.9);
  float diag = 0.35 * (exp(-abs(d.x - d.y) * 14.0) + exp(-abs(d.x + d.y) * 14.0)) * exp(-r * 2.2);
  return rays * exp(-r * 0.7) + diag + exp(-r * r * 30.0) * 1.4;
}

void main() {
  vec2 uv = clamp(coverUv(vScreenUv), 0.0, 1.0);
  vec2 dx = dFdx(uv), dy = dFdy(uv);
  float b = tileBias();
  vec2 mdx = dx * b, mdy = dy * b;

  vec3 fullV = samplePlate(uBaseFull, uWristFull, uRingsFull, uv, dx, dy);
  vec3 col;
  int top = 0;
  vec2 topUv = uv;
  vec2 wu = (uv - uWristBox.xy) / uWristBox.zw;
  vec2 ru = (uv - uRingsBox.xy) / uRingsBox.zw;
  bool inW = inside(wu), inR = inside(ru);

  if (uAllOn >= 0.999) {
    col = fullV;
    if (uHoverId >= 1 && pieceMask(uHoverId, uv, mdx, mdy) > 0.45) top = uHoverId;
  } else {
    vec3 bareLin = toLin(samplePlate(uBaseBare, uWristBare, uRingsBare, uv, dx, dy));
    vec3 dark = vec3(1.0), bounce = vec3(0.0);
    if (inW) for (int id = 1; id <= 4; id++) {
      float a = uPieceAlpha[id];
      if (a <= 0.002) continue;
      vec3 r = mix(vec3(1.0), wristRatio(id, wu), a);
      dark *= min(r, 1.0);
      bounce += max(r - 1.0, 0.0);
    }
    if (inR) for (int id = 5; id <= 10; id++) {
      float a = uPieceAlpha[id];
      if (a <= 0.002) continue;
      vec3 r = mix(vec3(1.0), ringRatio(id, ru), a);
      dark *= min(r, 1.0);
      bounce += max(r - 1.0, 0.0);
    }
    vec3 shaped = pow(max(dark, vec3(0.001)), vec3(uLightParams.y));
    vec3 lit = bareLin * (max(shaped, vec3(uLightParams.z)) + min(bounce * uLightParams.w, vec3(0.48)));

    // Destellos aditivos, ligados a la opacidad de su pieza
    if (inW) {
      vec2 f = texture(uFlareWrist, wu).rg;
      lit += uLightParams.x * (f.r * uGlintWarm * smoothstep(0.08, 0.92, uPieceAlpha[1])
                             + f.g * uGlintCool * smoothstep(0.08, 0.92, uPieceAlpha[4]));
    }
    if (inR) {
      vec3 f = texture(uFlareRings, ru).rgb;
      lit += uLightParams.x * (f.r * uGlintCool * smoothstep(0.08, 0.92, uPieceAlpha[6])
                             + f.g * uGlintCool * smoothstep(0.08, 0.92, uPieceAlpha[8])
                             + f.b * uGlintWarm * smoothstep(0.08, 0.92, uPieceAlpha[10]));
    }
    col = toSrgb(lit);

    // Cada pieza puesta sale del recorte completo, con su máscara y escala "pop"
    const int ORDER[10] = int[](1, 2, 3, 4, 10, 8, 9, 6, 7, 5);
    for (int i = 0; i < 10; i++) {
      int id = ORDER[i];
      float a = uPieceAlpha[id];
      if (a <= 0.002) continue;
      if (id <= 4 ? !inW : !inR) continue;
      vec4 bb = uPieceBbox[id];
      if (uv.x < bb.x - 0.014 || uv.x > bb.z + 0.014 || uv.y < bb.y - 0.024 || uv.y > bb.w + 0.024) continue;
      vec2 p = popUv(id, uv);
      float inv = 1.0 / max(0.5, uPieceScale[id]);
      float m = pieceMask(id, p, mdx * inv, mdy * inv) * a;
      if (m <= 0.002) continue;
      vec3 pc;
      if (id <= 4) pc = textureGrad(uWristFull, clamp((p - uWristBox.xy) / uWristBox.zw, 0.0005, 0.9995), mdx * inv / uWristBox.zw, mdy * inv / uWristBox.zw).rgb;
      else pc = textureGrad(uRingsFull, clamp((p - uRingsBox.xy) / uRingsBox.zw, 0.0005, 0.9995), mdx * inv / uRingsBox.zw, mdy * inv / uRingsBox.zw).rgb;
      col = mix(col, pc, m);
      if (m > 0.45) { top = id; topUv = p; }
    }
    if (uAllOn > 0.001) col = mix(col, fullV, uAllOn);
  }

  // Barrido de brillo guiado por normales sobre la pieza bajo el cursor
  if (top >= 1 && top == uHoverId && uPieceAlpha[top] > 0.85) {
    vec4 bb = uPieceBbox[top];
    float uL = clamp((topUv.x - bb.x) / max(0.001, bb.z - bb.x), 0.0, 1.0);
    float vL = clamp((topUv.y - bb.y) / max(0.001, bb.w - bb.y), 0.0, 1.0);
    float s = vL * 0.78 + uL * 0.22;
    vec3 tint = isWhiteMetal(top) ? uGlintCool : uGlintWarm;
    float glint = 0.0;
    if (uHoverSweep < 1.38) {
      vec3 n = texture(uNormFull, topUv).rgb * 2.0 - 1.0;
      vec3 N = normalize(vec3(-n.r, n.g, n.b));
      float band = exp(-pow((s - uHoverSweep) / max(0.02, uGlintParams.w), 2.0));
      float k = clamp(uHoverSweep, 0.0, 1.0);
      vec3 L = normalize(vec3(mix(-0.45, 0.55, k), mix(0.68, -0.22, k), 0.85));
      vec3 H = normalize(L + vec3(0.0, 0.0, 1.0));
      float spec = pow(max(dot(N, H), 0.0), max(1.0, uGlintExtra.x));
      glint = band * (uGlintParams.y + uGlintParams.z * spec) * uGlintParams.x;
    }
    float lift = uHoverHold * (uGlintExtra.y + uGlintExtra.z * uIsNight) * uGlintParams.x;
    col = min(vec3(1.0), col * (1.0 + lift) + tint * glint);
  }

  // Chispas de diamante que reaccionan al cursor
  if (uCursor.z > 0.001 && uSparkleCount > 0) {
    float px = length(vec2(dx.x * uImgAspect, dy.y)) * 0.7071; // tamaño de un píxel de pantalla en unidades de d
    vec3 add = vec3(0.0);
    for (int i = 0; i < ${MAX_SPARKLES}; i++) {
      if (i >= uSparkleCount) break;
      vec4 sp = uSparkles[i];
      int id = int(sp.w);
      float a = uPieceAlpha[id] * step(0.999, uPieceScale[id] + 0.001 - abs(uPieceScale[id] - 1.0) * 10.0);
      if (a <= 0.01) continue;
      vec2 d = (uv - sp.xy) * vec2(uImgAspect, 1.0);
      float near = exp(-pow(length((uCursor.xy - sp.xy) * vec2(uImgAspect, 1.0)) / 0.11, 2.0));
      float tw = 0.55 + 0.45 * sin(uTime * (2.1 + fract(sp.x * 91.7) * 2.6) + sp.y * 211.0);
      float k = near * tw * a;
      if (k < 0.01) continue;
      float size = sp.z * 4.0 * (0.6 + 0.6 * near); // star() mide el núcleo en 1/5 de size
      add += (isWhiteMetal(id) ? uGlintCool : uGlintWarm) * star(d, max(size, px * 3.0)) * k;
    }
    col = min(vec3(1.0), col + add * uCursor.z * 1.5);
  }

  outColor = vec4(applyGrade(col), uOutAlpha);
}
`;

export const DETAIL_FRAG = /* glsl */ `#version 300 es
precision highp float;
in vec2 vScreenUv;
out vec4 outColor;
uniform sampler2D uDetailTex;
uniform vec4 uPlateRect;
uniform float uAlpha;
${COVER}
${GRADE}
void main() {
  vec2 p = (coverUv(vScreenUv) - uPlateRect.xy) / uPlateRect.zw;
  vec2 dx = dFdx(p) * 0.62, dy = dFdy(p) * 0.62;
  if (p.x < 0.0 || p.x > 1.0 || p.y < 0.0 || p.y > 1.0) discard;
  outColor = vec4(applyGrade(textureGrad(uDetailTex, p, dx, dy).rgb), uAlpha);
}
`;

export const OPTICS_FRAG = /* glsl */ `#version 300 es
precision highp float;
in vec2 vScreenUv;
out vec4 outColor;
uniform sampler2D uIdMat, uDepth, uNormFull, uNormBare, uMasksWrist, uMasksRingsA, uMasksRingsB, uBasePhoto;
uniform vec4 uWristBox, uRingsBox;
uniform float uPieceAlpha[11];
uniform vec3 uPieceColors[11];
uniform int uHoverId, uOpticsLayer;
uniform float uOpticsAlpha, uOpticsSplit;
uniform vec2 uIdMatSize;
${COVER}

vec3 depthRamp(float t) {
  vec3 c[5] = vec3[](vec3(0.95, 0.90, 0.80), vec3(0.84, 0.56, 0.34), vec3(0.54, 0.25, 0.30), vec3(0.20, 0.30, 0.48), vec3(0.08, 0.13, 0.22));
  float x = clamp(t, 0.0, 1.0) * 4.0;
  int i = min(int(x), 3);
  return mix(c[i], c[i + 1], x - float(i));
}
vec3 matColor(int m) {
  vec3 p[7] = vec3[](vec3(0.10, 0.09, 0.085), vec3(0.19, 0.17, 0.15), vec3(0.49, 0.37, 0.31), vec3(0.69, 0.56, 0.51),
                     vec3(0.92, 0.74, 0.36), vec3(0.79, 0.85, 0.92), vec3(0.56, 0.96, 1.0));
  return p[clamp(m, 0, 6)];
}
int matAt(vec2 uv, bool live) {
  int g = int(floor(texture(uIdMat, uv).g * 255.0 + 0.5));
  return live ? (g & 7) : ((g >> 3) & 7);
}

void main() {
  vec2 uv = clamp(coverUv(vScreenUv), 0.0, 1.0);
  int liveId = 0;
  float cover = 0.0;
  vec2 wu = (uv - uWristBox.xy) / uWristBox.zw;
  if (wu.x > 0.0 && wu.x < 1.0 && wu.y > 0.0 && wu.y < 1.0) {
    vec4 m = texture(uMasksWrist, wu);
    float v[4] = float[](m.r * uPieceAlpha[1], m.g * uPieceAlpha[2], m.b * uPieceAlpha[3], m.a * uPieceAlpha[4]);
    for (int i = 0; i < 4; i++) if (v[i] > cover) { cover = v[i]; liveId = i + 1; }
  }
  vec2 ru = (uv - uRingsBox.xy) / uRingsBox.zw;
  if (ru.x > 0.0 && ru.x < 1.0 && ru.y > 0.0 && ru.y < 1.0) {
    vec4 a = texture(uMasksRingsA, ru);
    vec2 b = texture(uMasksRingsB, ru).rg;
    float v[6] = float[](a.r * uPieceAlpha[5], a.g * uPieceAlpha[6], a.b * uPieceAlpha[7], a.a * uPieceAlpha[8], b.r * uPieceAlpha[9], b.g * uPieceAlpha[10]);
    for (int i = 0; i < 6; i++) if (v[i] > cover) { cover = v[i]; liveId = i + 5; }
  }
  float live = smoothstep(0.35, 0.65, cover);
  if (live < 0.5) liveId = 0;

  int layer = uOpticsLayer;
  float hair = 0.0;
  if (layer == 0) {
    float span = max(0.001, 1.0 - uOpticsSplit);
    float rel = clamp((vScreenUv.x - uOpticsSplit) / span, 0.0, 0.9999);
    float f = rel * 4.0;
    layer = int(floor(f)) + 1;
    float px = min(fract(f), 1.0 - fract(f)) * span * 0.25 * uViewport.x;
    if (px < 0.75 && rel > 0.01 && rel < 0.99) hair = 0.35;
  }

  vec3 viz;
  if (layer == 1) {
    viz = mix(texture(uNormBare, uv).rgb, texture(uNormFull, uv).rgb, live);
  } else if (layer == 2) {
    vec3 d = texture(uDepth, uv).rgb;
    float t = mix(d.b, (d.r * 255.0 * 256.0 + d.g * 255.0) / 65535.0, live);
    viz = depthRamp(t);
    float iso = abs(fract(t * 18.0) - 0.5) * 2.0;
    viz = mix(viz, vec3(0.98, 0.95, 0.90), smoothstep(0.955, 0.995, iso) * 0.14);
  } else if (layer == 3) {
    bool l = live > 0.5;
    int m = matAt(uv, l);
    viz = matColor(m);
    vec2 tx = 1.0 / uIdMatSize;
    if (matAt(uv + vec2(tx.x, 0.0), l) != m || matAt(uv + vec2(0.0, tx.y), l) != m) viz = mix(viz, vec3(1.0), 0.16);
  } else {
    float lum = dot(texture(uBasePhoto, uv).rgb, vec3(0.299, 0.587, 0.114));
    viz = vec3(lum * 0.28 + 0.03);
    if (liveId >= 1) {
      vec3 c = uPieceColors[liveId];
      if (liveId == uHoverId) c = mix(c, vec3(1.0), 0.28);
      viz = mix(viz, c, 0.94);
    }
  }
  outColor = vec4(mix(viz, vec3(1.0), hair), uOpticsAlpha);
}
`;
