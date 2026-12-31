/**
 * Zero-LLM fast pixel/luminance/glare/edge-energy pre-screener.
 * Runs in tens of ms before any VLM dispatch to power adaptive fast-paths,
 * hotspot bounding boxes, and edge-aware tile resolution scaling.
 */
import { spawnSync } from "node:child_process";
import type { Box, PrescreenConfig, PrescreenResult, QuadrantMetrics } from "./schema.ts";
import { clockFromPoint } from "./schema.ts";

const PY_PROBE = `
import json, sys, numpy as np
from PIL import Image

path = sys.argv[1]
thr_val = float(sys.argv[2])
top_pct = float(sys.argv[3])
smooth_thr = float(sys.argv[4])

im = Image.open(path).convert("RGB")
w, h = im.size
rgb = np.array(im, dtype=np.float32) / 255.0
luma = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]

mean_luma = float(luma.mean())
std_luma = float(luma.std())
max_luma = float(luma.max())
bright90_pct = float(np.mean(luma >= thr_val) * 100.0)

# Global edge activity on a downscaled copy for fast consistent variance
sw = 256
sh = max(16, int(round(sw * h / max(1, w))))
small = np.array(im.convert("L").resize((sw, sh), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
gx = np.abs(np.diff(small, axis=1))
gy = np.abs(np.diff(small, axis=0))
edge_mean = float((gx.mean() + gy.mean()) / 2.0)

# Peak hotspot inside inner 90% frame to avoid outer UI chrome corners
my, mx = max(1, sh // 20), max(1, sw // 20)
inner = small[my:sh - my, mx:sw - mx]
pct_thr = max(0.78, float(np.percentile(inner, top_pct)))
ys, xs = np.where(inner >= pct_thr)
if len(xs) == 0:
    idx = np.unravel_index(np.argmax(inner), inner.shape)
    hy, hx = float(idx[0] + my), float(idx[1] + mx)
else:
    hy, hx = float(np.mean(ys) + my), float(np.mean(xs) + mx)

hx_full = int(round(hx * w / sw))
hy_full = int(round(hy * h / sh))
hb_size = max(128, int(round(min(w, h) * 0.34)))
hb_x = max(0, min(w - hb_size, hx_full - hb_size // 2))
hb_y = max(0, min(h - hb_size, hy_full - hb_size // 2))

quads = []
for label, x0, y0, x1, y1 in [
    ("TL", 0, 0, w // 2, h // 2),
    ("TR", w // 2, 0, w, h // 2),
    ("BL", 0, h // 2, w // 2, h),
    ("BR", w // 2, h // 2, w, h),
]:
    sub = luma[y0:y1, x0:x1]
    dx = np.abs(np.diff(sub, axis=1)).mean() if sub.shape[1] > 1 else 0.0
    dy = np.abs(np.diff(sub, axis=0)).mean() if sub.shape[0] > 1 else 0.0
    q_edge = float((dx + dy) / 2.0)
    idx = np.unravel_index(np.argmax(sub), sub.shape)
    quads.append({
        "label": label,
        "bbox": {"x": int(x0), "y": int(y0), "w": int(x1 - x0), "h": int(y1 - y0)},
        "meanLuma": round(float(sub.mean()), 4),
        "maxLuma": round(float(sub.max()), 4),
        "maxX": int(idx[1] + x0),
        "maxY": int(idx[0] + y0),
        "bright90Count": int(np.sum(sub >= thr_val)),
        "bright95Count": int(np.sum(sub >= 0.95)),
        "edgeMean": round(q_edge, 5),
        "isSmooth": bool(q_edge < smooth_thr),
    })

print(json.dumps({
    "width": w,
    "height": h,
    "meanLuma": round(mean_luma, 4),
    "stdLuma": round(std_luma, 4),
    "maxLuma": round(max_luma, 4),
    "bright90Pct": round(bright90_pct, 4),
    "edgeMean": round(edge_mean, 5),
    "hotspotX": hx_full,
    "hotspotY": hy_full,
    "hotspotBbox": {"x": hb_x, "y": hb_y, "w": hb_size, "h": hb_size},
    "quadrants": quads,
}))
`;

export function runPrescreen(
  imgPath: string,
  cfg: PrescreenConfig
): PrescreenResult {
  const t0 = performance.now();
  if (!cfg.enabled) {
    const info = spawnSync("magick", [imgPath, "-format", "%w %h", "info:"], {
      encoding: "utf8",
      timeout: 5000,
    });
    const [w = 0, h = 0] = (info.stdout || "").trim().split(/\s+/).map(Number);
    return {
      width: w,
      height: h,
      meanLuma: 0,
      stdLuma: 0,
      maxLuma: 0,
      bright90Pct: 0,
      edgeMean: 0,
      isBlankOrSlate: false,
      isUniformSmooth: false,
      hotspot: {
        x: Math.round(w / 2),
        y: Math.round(h / 2),
        clock: "center",
        bbox: { x: 0, y: 0, w, h },
      },
      quadrants: [],
      wallMs: Number((performance.now() - t0).toFixed(2)),
    };
  }

  const proc = spawnSync(
    "python3",
    [
      "-c",
      PY_PROBE,
      imgPath,
      String(cfg.highlightThreshold),
      String(cfg.hotspotTopPercentile),
      String(cfg.edgeSmoothThreshold),
    ],
    { encoding: "utf8", timeout: 12_000 }
  );

  if (proc.status !== 0 || !proc.stdout.trim()) {
    throw new Error(
      `prescreen failed: ${(proc.stderr || proc.stdout || "empty output").slice(0, 240)}`
    );
  }

  const raw = JSON.parse(proc.stdout.trim()) as {
    width: number;
    height: number;
    meanLuma: number;
    stdLuma: number;
    maxLuma: number;
    bright90Pct: number;
    edgeMean: number;
    hotspotX: number;
    hotspotY: number;
    hotspotBbox: Box;
    quadrants: QuadrantMetrics[];
  };

  const isBlankOrSlate = raw.stdLuma < 0.015 && raw.edgeMean < 0.0005;
  const isUniformSmooth = raw.quadrants.every((q) => q.isSmooth);

  return {
    width: raw.width,
    height: raw.height,
    meanLuma: raw.meanLuma,
    stdLuma: raw.stdLuma,
    maxLuma: raw.maxLuma,
    bright90Pct: raw.bright90Pct,
    edgeMean: raw.edgeMean,
    isBlankOrSlate,
    isUniformSmooth,
    hotspot: {
      x: raw.hotspotX,
      y: raw.hotspotY,
      clock: clockFromPoint(raw.width / 2, raw.height / 2, raw.hotspotX, raw.hotspotY),
      bbox: raw.hotspotBbox,
    },
    quadrants: raw.quadrants,
    wallMs: Number((performance.now() - t0).toFixed(2)),
  };
}
