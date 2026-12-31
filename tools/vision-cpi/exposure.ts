/**
 * Text-masked exposure and specular glare scoring stage.
 * Detects and masks high-density horizontal glyph bands (headlines, chyrons,
 * buttons) BEFORE computing clipped-highlight and specular glare hotspots.
 */
import { spawnSync } from "node:child_process";
import type { ExposureConfig, ExposureHotspot, ExposureResult } from "./schema.ts";
import { clockFromPoint } from "./schema.ts";

const PY_EXPOSURE = `
import json, math, sys
import numpy as np
from PIL import Image
from scipy import ndimage

path = sys.argv[1]
enable_mask = sys.argv[2] == "1"
clip_thr = float(sys.argv[3])
spec_thr = float(sys.argv[4])
max_hotspots = int(sys.argv[5])

im = Image.open(path).convert("RGB")
W, H = im.size
sw = 384
sh = max(32, int(round(sw * H / max(1, W))))
scale = sw / float(W)
rgb = np.array(im.resize((sw, sh), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
luma = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]

text_mask = np.zeros((sh, sw), dtype=bool)
if enable_mask:
    # Heuristic 1: horizontal row contrast-transition density (glyph strokes alternate sharply)
    bright = luma >= 0.62
    dx_trans = np.abs(np.diff(bright.astype(np.int8), axis=1))
    # Windowed horizontal transition count per pixel
    trans_win = ndimage.uniform_filter1d(dx_trans.astype(np.float32), size=28, axis=1)
    # Pad back to sw width
    trans_full = np.pad(trans_win, ((0, 0), (0, 1)), mode="edge")
    # Also require crisp local stroke edges
    stroke = np.abs(np.diff(luma, axis=1, prepend=luma[:, :1])) > 0.16
    stroke_win = ndimage.uniform_filter1d(stroke.astype(np.float32), size=24, axis=1)
    # Candidate glyph pixels: dense horizontal transitions + crisp strokes
    cand = (trans_full >= 0.085) & (stroke_win >= 0.10)
    # Dilate horizontally to bridge letters into words/lines, then lightly vertically
    text_mask = ndimage.binary_dilation(cand, structure=np.ones((5, 13)))

    # Heuristic 2: small bright compact components in outer bands (UI icons/buttons/text caps)
    b_lbl, nb = ndimage.label(bright & (~text_mask))
    if nb > 0:
        slices = ndimage.find_objects(b_lbl)
        for i, sl in enumerate(slices, start=1):
            if sl is None:
                continue
            ys, xs = sl
            bh = ys.stop - ys.start
            bw = xs.stop - xs.start
            area = int((b_lbl[sl] == i).sum())
            # Small glyph-like stroke box near top/bottom chrome or horizontal label rows
            in_chrome = (ys.start < sh * 0.14) or (ys.stop > sh * 0.72)
            if in_chrome and area < 900 and bh <= max(26, int(sh * 0.10)):
                text_mask[max(0, ys.start - 3):min(sh, ys.stop + 3), max(0, xs.start - 6):min(sw, xs.stop + 6)] = True

masked_pct = float(np.mean(text_mask) * 100.0)
unmasked = ~text_mask

# Measure unmasked blowout (>= clip_thr) and relative specular glare (bright peak above local surround)
local_mean = ndimage.uniform_filter(luma, size=29)
blowout_mask = (luma >= clip_thr) & unmasked
specular_mask = (luma >= spec_thr) & ((luma - local_mean) >= 0.14) & unmasked
hot_union = blowout_mask | specular_mask

lbl, nh = ndimage.label(hot_union)
hotspots = []
if nh > 0:
    slices = ndimage.find_objects(lbl)
    for i, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        ys, xs = sl
        sub = (lbl[sl] == i)
        area = int(sub.sum())
        if area < 6:
            continue
        sub_luma = luma[sl][sub]
        peak = float(np.max(sub_luma))
        mean_l = float(np.mean(sub_luma))
        contrast_jump = float(np.max(luma[sl][sub] - local_mean[sl][sub]))
        # Classify blowout vs specular glare
        is_blowout = peak >= clip_thr
        kind = "blowout" if is_blowout else "specular_glare"
        score = min(1.0, (peak * 0.55) + min(0.35, contrast_jump * 0.9) + min(0.15, math.log1p(area) / 25.0))
        cy_s = ys.start + (ys.stop - ys.start) / 2.0
        cx_s = xs.start + (xs.stop - xs.start) / 2.0
        pad = max(14, int(round(max(xs.stop - xs.start, ys.stop - ys.start) * 0.7)))
        bx0 = max(0, xs.start - pad)
        by0 = max(0, ys.start - pad)
        bx1 = min(sw, xs.stop + pad)
        by1 = min(sh, ys.stop + pad)
        fx = int(round(bx0 / scale))
        fy = int(round(by0 / scale))
        fw = max(64, int(round((bx1 - bx0) / scale)))
        fh = max(64, int(round((by1 - by0) / scale)))
        hotspots.append({
            "kind": kind,
            "score": round(score, 3),
            "peakLuma": round(peak, 4),
            "meanLuma": round(mean_l, 4),
            "contrastJump": round(contrast_jump, 4),
            "areaPct": round(area * 100.0 / (sw * sh), 4),
            "center": {"x": int(round(cx_s / scale)), "y": int(round(cy_s / scale))},
            "bbox": {"x": fx, "y": fy, "w": min(W - fx, fw), "h": min(H - fy, fh)},
        })

hotspots.sort(key=lambda h: h["score"], reverse=True)
unmasked_clip_pct = float(np.mean(blowout_mask) * 100.0)
print(json.dumps({
    "maskedTextAreaPct": round(masked_pct, 3),
    "unmaskedClippedPct": round(unmasked_clip_pct, 4),
    "nonTextHotspots": hotspots[:max_hotspots],
}))
`;

export function runExposure(
  imgPath: string,
  imgWidth: number,
  imgHeight: number,
  cfg: ExposureConfig
): ExposureResult {
  const t0 = performance.now();
  if (!cfg.enabled) {
    return {
      maskedTextAreaPct: 0,
      unmaskedClippedPct: 0,
      nonTextHotspots: [],
      wallMs: 0,
    };
  }

  const proc = spawnSync(
    "python3",
    [
      "-c",
      PY_EXPOSURE,
      imgPath,
      cfg.textMask ? "1" : "0",
      String(cfg.clipThreshold),
      String(cfg.specularThreshold),
      String(cfg.maxHotspots),
    ],
    { encoding: "utf8", timeout: 12_000 }
  );

  if (proc.status !== 0 || !proc.stdout.trim()) {
    throw new Error(
      `exposure failed: ${(proc.stderr || proc.stdout || "empty output").slice(0, 240)}`
    );
  }

  const raw = JSON.parse(proc.stdout.trim()) as {
    maskedTextAreaPct: number;
    unmaskedClippedPct: number;
    nonTextHotspots: Array<Omit<ExposureHotspot, "clock">>;
  };

  const nonTextHotspots: ExposureHotspot[] = raw.nonTextHotspots.map((h) => ({
    ...h,
    clock: clockFromPoint(imgWidth / 2, imgHeight / 2, h.center.x, h.center.y),
  }));

  return {
    maskedTextAreaPct: raw.maskedTextAreaPct,
    unmaskedClippedPct: raw.unmaskedClippedPct,
    nonTextHotspots,
    wallMs: Number((performance.now() - t0).toFixed(2)),
  };
}
