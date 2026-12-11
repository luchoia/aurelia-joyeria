export type Rect = [number, number, number, number];
export type Mood = "day" | "night";

export interface Piece {
  id: number;
  slug: string;
  category: "Wrist" | "Rings";
  hero: boolean;
  name: string;
  metal: string;
  stones: string;
  price: string;
  desc: string;
  vizColor: [number, number, number];
  pixelCount: number;
  center: [number, number];
  bbox: Rect; // x0, y0, x1, y1
  zoomRect: Rect;
  panelSide: "left" | "right";
  macros?: { day: string; night: string };
}

export interface Manifest {
  width: number;
  height: number;
  depthMinM: number;
  depthMaxM: number;
  wristBox: Rect;
  ringsBox: Rect;
  ratioMax: number;
  pieces: Piece[];
  sparkles: [number, number, number, number][]; // u, v, tamaño, id
}

export interface Tuning {
  glint: { strength: number; baseGlow: number; specular: number; bandWidth: number; shininess: number; durationMs: number; holdLift: number; holdLiftNight: number; warmTint: string; coolTint: string };
  light: { flare: number; shadowStrength: number; shadowFloor: number; bounce: number; moodMs: number };
  gradeDay: [number, number, number, number];
  gradeNight: [number, number, number, number];
}

export interface RenderState {
  night: number;
  pieceAlpha: Float32Array;
  pieceScale: Float32Array;
  hoverId: number;
  hoverSweep: number;
  hoverHold: number;
  zoomRect: Rect;
  opticsAlpha: number;
  opticsSplit: number;
  opticsLayer: number;
  detailSlug: string | null;
  detailPlateBlend: number;
  cursor: [number, number, number];
  time: number;
  tuning: Tuning;
}
