// Capturas de verificación con Chrome (GPU) a 1920x1080.
// Uso: node scripts/shots.mjs [baseURL] [carpeta] [solo,estos]
import { mkdirSync } from "node:fs";
import { chromium } from "playwright";

const base = process.argv[2] ?? "http://localhost:4173/";
const out = process.argv[3] ?? "screenshots";
const only = process.argv[4]?.split(",");

const SHOTS = [
  ["01_day", "screenshot=1"],
  ["02_night", "mood=night"],
  ["03_partial_stack", "stack=1,4,8,10"],
  ["04_wear_all", "wearall=1"],
  ["05_hover_glint", "wearall=1&hover=4&sweep=0.45"],
  ["06_sparkles", "wearall=1&cursor=0.355,0.6"],
  ["07_detail_day", "detail=b4_pave_bangle"],
  ["08_detail_night", "mood=night&detail=r4_crown_solitaire"],
  ["09_alt_angle", "detail=r6_index_solitaire&angle=1"],
  ["10_with_stack", "wearall=1&detail=b1_paperclip&withstack=1"],
  ["11_bag", "bag=1"],
  ["12_space_divider", "wearall=1&hold=1&split=0.42&cursor=0.62,0.5"],
  ["13_optics_depth", "wearall=1&optics=1&layer=2&split=0"],
  ["14_night_wear_all", "mood=night&wearall=1"],
];

mkdirSync(out, { recursive: true });
const browser = await chromium.launch({ channel: "chrome", args: ["--enable-gpu", "--ignore-gpu-blocklist", "--use-angle=metal"] });
const page = await browser.newPage({ viewport: { width: 1920, height: 1080 }, deviceScaleFactor: 1 });
page.on("console", (m) => m.type() === "error" && console.log("  consola:", m.text()));
page.on("pageerror", (e) => console.log("  error:", e.message));
// la referencia usa otros slugs para las mismas posiciones
const REF_SLUGS = { b4_pave_bangle: "b4_wg_bangle", r4_crown_solitaire: "r4_mid_solitaire" };
const isRef = !base.includes("localhost");
for (const [name, q0] of SHOTS) {
  if (only && !only.includes(name)) continue;
  // la referencia solo entra en modo captura con screenshot=1 y no tiene hold/hover/cursor
  const q = isRef
    ? `screenshot=1&${q0.replace(/detail=(\w+)/, (m, s) => `detail=${REF_SLUGS[s] ?? s}`).replace("hold=1", "optics=1")}`
    : q0;
  await page.goto(`${base}?${q}`, { waitUntil: "load" });
  try {
    await page.waitForSelector("body#screenshot-ready", { timeout: 30000 });
  } catch {
    console.log(`  ${name}: sin #screenshot-ready`);
  }
  await page.waitForTimeout(400);
  await page.screenshot({ path: `${out}/${name}.png` });
  console.log("ok", name);
}
await browser.close();
