/**
 * Zero-LLM connected-component, cavity/hole, and topology fingerprinting stage.
 * Domain-agnostic: detects closed loops/cavities, pinched curves, outlier aspect
 * ratios, high-curvature folds, and isolated islands on any high-edge ROI.
 */
import { spawnSync } from "node:child_process";
import type { Box, TopologyConfig, TopologyResult, TopologySuspect } from "./schema.ts";
import { clockFromPoint } from "./schema.ts";

const PY_TOPOLOGY = `
import json, math, sys
import numpy as np
from PIL import Image
from scipy import ndimage

path = sys.argv[1]
rx, ry, rw, rh = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
max_suspects = int(sys.argv[6])
min_edge_gate = float(sys.argv[7])
work_max = int(sys.argv[8])

im = Image.open(path).convert("RGB")
W, H = im.size
crop = im.crop((rx, ry, min(W, rx + rw), min(H, ry + rh)))
cw, ch = crop.size
scale = min(1.0, work_max / float(max(cw, ch, 1)))
nw = max(32, int(round(cw * scale)))
nh = max(32, int(round(ch * scale)))
small_rgb = np.array(crop.resize((nw, nh), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
luma = 0.2126 * small_rgb[:, :, 0] + 0.7152 * small_rgb[:, :, 1] + 0.0722 * small_rgb[:, :, 2]

# Gate out smooth/blank surfaces immediately so clean sealed states yield 0 false positives
gx = ndimage.sobel(luma, axis=1)
gy = ndimage.sobel(luma, axis=0)
grad = np.hypot(gx, gy)
edge_mean = float(np.mean(grad))

# Radial soft mask: focus interior ROI for geometry loops (avoid sharp outer crop edge artifacts)
yy, xx = np.ogrid[:nh, :nw]
cx0, cy0 = nw / 2.0, nh / 2.0
rad = np.hypot((xx - cx0) / (nw * 0.48), (yy - cy0) / (nh * 0.48))
interior = rad <= 1.0

if edge_mean < min_edge_gate:
    print(json.dumps({
        "roiEdgeMean": round(edge_mean, 5),
        "componentCount": 0,
        "holeCountTotal": 0,
        "gatedSmooth": True,
        "suspects": []
    }))
    sys.exit(0)

# Dual-channel seam/loop binarization:
# (a) strong local edges, (b) bright-over-local-mean ridges (catches glowing pink/white loops inside darker cells)
local_mean = ndimage.uniform_filter(luma, size=15)
ridge = (luma - local_mean) > max(0.055, float(np.std(luma - local_mean)) * 1.15)
edge_thr = max(0.14, float(np.percentile(grad[interior], 82)))
seam = ((grad >= edge_thr) | ridge) & interior
seam = ndimage.binary_closing(seam, structure=np.ones((3, 3)))

# 1. Detect enclosed cavities/holes inside the seam network (Euler-like cavity pass)
filled = ndimage.binary_fill_holes(seam)
holes_mask = filled & (~seam) & interior
hole_lbl, num_holes = ndimage.label(holes_mask)

hole_records = []
if num_holes > 0:
    slices = ndimage.find_objects(hole_lbl)
    for i, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        ys, xs = sl
        sub = (hole_lbl[sl] == i)
        area = int(sub.sum())
        if area < 18 or area > int(nw * nh * 0.14):
            continue
        bh = ys.stop - ys.start
        bw = xs.stop - xs.start
        aspect = max(bw, bh) / max(1.0, min(bw, bh))
        # Boundary perimeter estimate
        er = ndimage.binary_erosion(sub)
        perim = max(1.0, float(np.sum(sub & ~er)))
        circularity = min(1.0, (4.0 * math.pi * area) / (perim * perim))
        # Local color chroma (helps distinguish glowing pastel/pink rings from dark background gaps)
        patch_rgb = small_rgb[sl]
        chroma = float(np.mean(np.max(patch_rgb, axis=2) - np.min(patch_rgb, axis=2)))
        cy_l = ys.start + bh / 2.0
        cx_l = xs.start + bw / 2.0
        hole_records.append({
            "kind": "hole",
            "area": area,
            "bw": bw,
            "bh": bh,
            "x0": xs.start,
            "y0": ys.start,
            "cx": cx_l,
            "cy": cy_l,
            "aspect": aspect,
            "circularity": circularity,
            "perim": perim,
            "chroma": chroma,
            "luma": float(np.mean(luma[sl][sub])),
        })

# 2. Connected components of bright ridges (finds closed oval/donut loops & pinched curves directly)
bright_mask = ridge & interior
comp_lbl, num_comp = ndimage.label(bright_mask)
comp_records = []
if num_comp > 0:
    slices = ndimage.find_objects(comp_lbl)
    for i, sl in enumerate(slices, start=1):
        if sl is None:
            continue
        ys, xs = sl
        sub = (comp_lbl[sl] == i)
        area = int(sub.sum())
        if area < 24 or area > int(nw * nh * 0.25):
            continue
        bw = xs.stop - xs.start
        bh = ys.stop - ys.start
        aspect = max(bw, bh) / max(1.0, min(bw, bh))
        er = ndimage.binary_erosion(sub)
        perim = max(1.0, float(np.sum(sub & ~er)))
        circularity = min(1.0, (4.0 * math.pi * area) / (perim * perim))
        # Internal holes belonging specifically to this component
        sub_fill = ndimage.binary_fill_holes(sub)
        sub_holes = sub_fill & (~sub)
        _, hc = ndimage.label(sub_holes)
        sub_hole_area = int(sub_holes.sum())
        # Compactness ratio (higher means more folded/pinched boundary)
        fold_ratio = (perim * perim) / max(1.0, area)
        comp_records.append({
            "kind": "comp",
            "area": area,
            "bw": bw,
            "bh": bh,
            "x0": xs.start,
            "y0": ys.start,
            "cx": xs.start + bw / 2.0,
            "cy": ys.start + bh / 2.0,
            "aspect": aspect,
            "circularity": circularity,
            "holes": int(hc),
            "holeArea": sub_hole_area,
            "foldRatio": fold_ratio,
        })

# Score outliers deterministically against peer medians
suspects = []

if hole_records:
    areas = np.array([r["area"] for r in hole_records], dtype=np.float32)
    med_a = float(np.median(areas))
    std_a = max(1.0, float(np.std(areas)))
    for r in hole_records:
        z = (r["area"] - med_a) / std_a
        # High circularity + moderate chroma or outlier size signals an anomalous oval/donut cavity
        score = 0.0
        atype = "closed_loop_cavity"
        if r["circularity"] >= 0.42 and r["aspect"] <= 2.4:
            score += 0.45 * r["circularity"] + 0.25 * min(1.0, r["chroma"] * 2.0)
        if abs(z) >= 1.2:
            score += min(0.35, abs(z) * 0.12)
        if r["aspect"] >= 2.8:
            atype = "outlier_aspect"
            score += min(0.35, (r["aspect"] - 2.0) * 0.12)
        if score >= 0.36:
            suspects.append({
                "anomalyType": atype,
                "score": round(min(1.0, score), 3),
                "area": r["area"],
                "zScore": round(float(z), 2),
                "aspect": round(r["aspect"], 2),
                "circularity": round(r["circularity"], 3),
                "holes": 1,
                "x0": r["x0"],
                "y0": r["y0"],
                "bw": r["bw"],
                "bh": r["bh"],
                "cx": r["cx"],
                "cy": r["cy"],
                "detail": f"cavity area={r['area']} circ={r['circularity']:.2f} aspect={r['aspect']:.2f} chroma={r['chroma']:.2f}",
            })

if comp_records:
    areas = np.array([r["area"] for r in comp_records], dtype=np.float32)
    med_a = float(np.median(areas))
    std_a = max(1.0, float(np.std(areas)))
    med_f = float(np.median([r["foldRatio"] for r in comp_records]))
    for r in comp_records:
        z = (r["area"] - med_a) / std_a
        # Reject full-ROI parent seam webs (bbox > 40% of ROI area or degenerate circ < 0.05 with > 6 holes)
        comp_box_frac = (r["bw"] * r["bh"]) / float(max(1, nw * nh))
        if comp_box_frac > 0.40 or (r["circularity"] < 0.05 and r["holes"] > 6):
            continue
        if r["holes"] >= 1 and r["holeArea"] >= 16:
            score = min(1.0, 0.52 + 0.14 * min(3, r["holes"]) + 0.15 * r["circularity"])
            suspects.append({
                "anomalyType": "closed_loop_cavity",
                "score": round(score, 3),
                "area": r["area"],
                "zScore": round(float(z), 2),
                "aspect": round(r["aspect"], 2),
                "circularity": round(r["circularity"], 3),
                "holes": r["holes"],
                "x0": r["x0"],
                "y0": r["y0"],
                "bw": r["bw"],
                "bh": r["bh"],
                "cx": r["cx"],
                "cy": r["cy"],
                "detail": f"closed loop holes={r['holes']} holeArea={r['holeArea']} circ={r['circularity']:.2f}",
            })
        elif r["foldRatio"] >= max(38.0, med_f * 2.2):
            score = min(1.0, 0.42 + min(0.45, (r["foldRatio"] / max(1.0, med_f) - 1.5) * 0.15))
            suspects.append({
                "anomalyType": "high_curvature_fold",
                "score": round(score, 3),
                "area": r["area"],
                "zScore": round(float(z), 2),
                "aspect": round(r["aspect"], 2),
                "circularity": round(r["circularity"], 3),
                "holes": r["holes"],
                "x0": r["x0"],
                "y0": r["y0"],
                "bw": r["bw"],
                "bh": r["bh"],
                "cx": r["cx"],
                "cy": r["cy"],
                "detail": f"folded seam ratio={r['foldRatio']:.1f} (med={med_f:.1f}) aspect={r['aspect']:.2f}",
            })
        elif r["aspect"] >= 3.6 and r["area"] >= 45:
            score = min(1.0, 0.36 + min(0.35, (r["aspect"] - 3.0) * 0.08))
            suspects.append({
                "anomalyType": "outlier_aspect",
                "score": round(score, 3),
                "area": r["area"],
                "zScore": round(float(z), 2),
                "aspect": round(r["aspect"], 2),
                "circularity": round(r["circularity"], 3),
                "holes": r["holes"],
                "x0": r["x0"],
                "y0": r["y0"],
                "bw": r["bw"],
                "bh": r["bh"],
                "cx": r["cx"],
                "cy": r["cy"],
                "detail": f"pinched aspect={r['aspect']:.2f} area={r['area']}",
            })

# Deduplicate near-identical centers (keep highest score) and scale back to full image coords
suspects.sort(key=lambda s: s["score"], reverse=True)
dedup = []
min_sep = max(18.0, min(nw, nh) * 0.08)
for s in suspects:
    if any(math.hypot(s["cx"] - d["cx"], s["cy"] - d["cy"]) < min_sep for d in dedup):
        continue
    # Map padded bbox back to full image coordinates
    pad = int(round(max(s["bw"], s["bh"]) * 0.6)) + 16
    bx0 = max(0, s["x0"] - pad)
    by0 = max(0, s["y0"] - pad)
    bx1 = min(nw, s["x0"] + s["bw"] + pad)
    by1 = min(nh, s["y0"] + s["bh"] + pad)
    fx = int(round(rx + bx0 / scale))
    fy = int(round(ry + by0 / scale))
    fw = max(64, int(round((bx1 - bx0) / scale)))
    fh = max(64, int(round((by1 - by0) / scale)))
    fcx = int(round(rx + s["cx"] / scale))
    fcy = int(round(ry + s["cy"] / scale))
    dedup.append({
        "cx": s["cx"],
        "cy": s["cy"],
        "out": {
            "anomalyType": s["anomalyType"],
            "score": s["score"],
            "bbox": {"x": fx, "y": fy, "w": min(W - fx, fw), "h": min(H - fy, fh)},
            "center": {"x": fcx, "y": fcy},
            "areaPx": s["area"],
            "areaZScore": s["zScore"],
            "aspectRatio": s["aspect"],
            "circularity": s["circularity"],
            "enclosedHoles": s["holes"],
            "detail": s["detail"],
        },
    })
    if len(dedup) >= max_suspects:
        break

print(json.dumps({
    "roiEdgeMean": round(edge_mean, 5),
    "componentCount": len(comp_records),
    "holeCountTotal": len(hole_records),
    "gatedSmooth": False,
    "suspects": [d["out"] for d in dedup],
}))
`;

export function runTopology(
  imgPath: string,
  roiBox: Box,
  imgWidth: number,
  imgHeight: number,
  cfg: TopologyConfig
): TopologyResult {
  const t0 = performance.now();
  if (!cfg.enabled) {
    return {
      roiEdgeMean: 0,
      componentCount: 0,
      holeCountTotal: 0,
      gatedSmooth: true,
      suspectRegions: [],
      wallMs: 0,
    };
  }

  const proc = spawnSync(
    "python3",
    [
      "-c",
      PY_TOPOLOGY,
      imgPath,
      String(roiBox.x),
      String(roiBox.y),
      String(roiBox.w),
      String(roiBox.h),
      String(cfg.maxSuspects),
      String(cfg.minEdgeGate),
      String(cfg.workMaxDim),
    ],
    { encoding: "utf8", timeout: 15_000 }
  );

  if (proc.status !== 0 || !proc.stdout.trim()) {
    throw new Error(
      `topology failed: ${(proc.stderr || proc.stdout || "empty output").slice(0, 240)}`
    );
  }

  const raw = JSON.parse(proc.stdout.trim()) as {
    roiEdgeMean: number;
    componentCount: number;
    holeCountTotal: number;
    gatedSmooth: boolean;
    suspects: Array<Omit<TopologySuspect, "clock">>;
  };

  const cx = roiBox.x + roiBox.w / 2;
  const cy = roiBox.y + roiBox.h / 2;
  const suspectRegions: TopologySuspect[] = raw.suspects.map((s) => ({
    ...s,
    clock: clockFromPoint(cx, cy, s.center.x, s.center.y),
  }));

  return {
    roiEdgeMean: raw.roiEdgeMean,
    componentCount: raw.componentCount,
    holeCountTotal: raw.holeCountTotal,
    gatedSmooth: raw.gatedSmooth,
    suspectRegions,
    wallMs: Number((performance.now() - t0).toFixed(2)),
  };
}
