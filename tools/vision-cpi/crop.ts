/**
 * Pluggable ResVision-style crop strategy module with IoU deduplication,
 * dynamic token/latency budget control, and empirical MiniCPM-V-4.6 slice snapping.
 * Zero /tmp/ usage.
 */
import { mkdirSync, rmSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { spawnSync } from "node:child_process";
import type {
  Box,
  BudgetConfig,
  CropConfig,
  PrescreenConfig,
  PrescreenResult,
  TileSpec,
  TopologySuspect,
} from "./schema.ts";
import { BUCKET_EST_TOKENS, boxIoU, snapToSliceBucket } from "./schema.ts";

const DEFAULT_CACHE_DIR = join(
  dirname(fileURLToPath(import.meta.url)),
  ".tile-cache"
);

function clampBox(b: Box, w: number, h: number): Box {
  const x = Math.max(0, Math.min(w - 1, Math.round(b.x)));
  const y = Math.max(0, Math.min(h - 1, Math.round(b.y)));
  const bw = Math.max(16, Math.min(w - x, Math.round(b.w)));
  const bh = Math.max(16, Math.min(h - y, Math.round(b.h)));
  return { x, y, w: bw, h: bh, label: b.label };
}

function edgeForBox(box: Box, prescreen: PrescreenResult): number {
  let maxEdge = 0;
  let hits = 0;
  for (const q of prescreen.quadrants) {
    if (boxIoU(box, q.bbox) > 0.05) {
      maxEdge = Math.max(maxEdge, q.edgeMean);
      hits++;
    }
  }
  return hits > 0 ? maxEdge : prescreen.edgeMean;
}

function magickCrop(
  src: string,
  out: string,
  box: Box,
  maxDim: number,
  markBox?: Box
): void {
  const args: string[] = [src];
  if (markBox) {
    const strokeW = Math.max(3, Math.round(Math.min(box.w, box.h) / 260));
    const mx = markBox.x + Math.round(markBox.w / 2);
    const my = markBox.y + Math.round(markBox.h / 2);
    args.push(
      "-fill",
      "none",
      "-stroke",
      "#00ff88",
      "-strokewidth",
      String(strokeW),
      "-draw",
      `rectangle ${markBox.x},${markBox.y} ${markBox.x + markBox.w},${markBox.y + markBox.h}`,
      "-stroke",
      "#ffcc00",
      "-strokewidth",
      String(Math.max(2, strokeW - 1)),
      "-draw",
      `line ${mx},${markBox.y} ${mx},${markBox.y + markBox.h} line ${markBox.x},${my} ${markBox.x + markBox.w},${my}`
    );
  } else {
    args.push("-crop", `${box.w}x${box.h}+${box.x}+${box.y}`, "+repage");
  }
  args.push("-resize", `${maxDim}x${maxDim}>`, out);
  const p = spawnSync("magick", args, { encoding: "utf8", timeout: 15_000 });
  if (p.status !== 0) {
    throw new Error(`crop failed: ${(p.stderr || p.stdout || "").slice(0, 220)}`);
  }
}

export interface CropBundle {
  runDir: string;
  roiBox: Box;
  tiles: TileSpec[];
  cleanup: () => void;
  wallMs: number;
}

export function computeRoiBox(w: number, h: number, roiFraction: number): Box {
  const roiSize = Math.round(Math.min(w, h) * roiFraction);
  const rx = Math.round((w - roiSize) / 2);
  const ry = Math.round((h - roiSize) / 2);
  return clampBox({ x: rx, y: ry, w: roiSize, h: roiSize }, w, h);
}

export function buildCrops(
  imgPath: string,
  prescreen: PrescreenResult,
  cropCfg: CropConfig,
  preCfg: PrescreenConfig,
  budgetCfg: BudgetConfig,
  suspectRegions: TopologySuspect[] = []
): CropBundle {
  const t0 = performance.now();
  const rootDir = cropCfg.tileDir || DEFAULT_CACHE_DIR;
  const runId = `run-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
  const runDir = join(rootDir, runId);
  mkdirSync(runDir, { recursive: true });

  const { width: w, height: h } = prescreen;
  const roiBox = computeRoiBox(w, h, cropCfg.roiFraction);

  const candidates: Array<{ id: string; strategy: TileSpec["strategy"]; box: Box; mark?: Box }> = [];

  for (const s of cropCfg.strategies) {
    if (s === "overview") {
      candidates.push({
        id: "overview",
        strategy: "overview",
        box: { x: 0, y: 0, w, h },
        mark: roiBox,
      });
    } else if (s === "center") {
      const cw = Math.round(roiBox.w * 0.6);
      const ch = Math.round(roiBox.h * 0.6);
      candidates.push({
        id: "center",
        strategy: "center",
        box: clampBox(
          {
            x: roiBox.x + Math.round((roiBox.w - cw) / 2),
            y: roiBox.y + Math.round((roiBox.h - ch) / 2),
            w: cw,
            h: ch,
          },
          w,
          h
        ),
      });
    } else if (s === "quadrants") {
      const qw = Math.round(roiBox.w * (0.5 + cropCfg.overlapFraction));
      const qh = Math.round(roiBox.h * (0.5 + cropCfg.overlapFraction));
      candidates.push(
        { id: "tl", strategy: "quadrants", box: clampBox({ x: roiBox.x, y: roiBox.y, w: qw, h: qh }, w, h) },
        { id: "tr", strategy: "quadrants", box: clampBox({ x: roiBox.x + roiBox.w - qw, y: roiBox.y, w: qw, h: qh }, w, h) },
        { id: "bl", strategy: "quadrants", box: clampBox({ x: roiBox.x, y: roiBox.y + roiBox.h - qh, w: qw, h: qh }, w, h) },
        { id: "br", strategy: "quadrants", box: clampBox({ x: roiBox.x + roiBox.w - qw, y: roiBox.y + roiBox.h - qh, w: qw, h: qh }, w, h) }
      );
    } else if (s === "hotspots") {
      // Prioritize top topology suspect if present, otherwise pixel hotspot
      const top = suspectRegions[0];
      candidates.push({
        id: top ? `suspect_${top.anomalyType}` : "hotspot",
        strategy: "hotspots",
        box: clampBox(top ? top.bbox : prescreen.hotspot.bbox, w, h),
      });
    } else if (s === "ocr_band") {
      const bh = Math.round(h * 0.24);
      candidates.push({
        id: "ocr_bottom",
        strategy: "ocr_band",
        box: clampBox({ x: 0, y: h - bh, w, h: bh }, w, h),
      });
    } else if (s === "caller_boxes") {
      cropCfg.callerBoxes.forEach((b, i) => {
        candidates.push({
          id: b.label || `box_${i + 1}`,
          strategy: "caller_boxes",
          box: clampBox(b, w, h),
        });
      });
    }
  }

  // Dynamic cap respects both cropCfg.maxTiles and budgetCfg.maxCrops
  const effectiveMaxTiles = budgetCfg.auto
    ? Math.min(cropCfg.maxTiles, budgetCfg.maxCrops)
    : cropCfg.maxTiles;

  const accepted: typeof candidates = [];
  for (const c of candidates) {
    if (accepted.length >= effectiveMaxTiles) break;
    if (c.strategy !== "overview" && c.strategy !== "caller_boxes") {
      const dup = accepted.some(
        (a) => a.strategy !== "overview" && boxIoU(a.box, c.box) >= cropCfg.dedupIoU
      );
      if (dup) continue;
    }
    accepted.push(c);
  }

  // Dynamic token budget allocation across accepted tiles
  let remainingTokens = budgetCfg.auto ? budgetCfg.maxTotalTokens : Number.MAX_SAFE_INTEGER;
  const tiles: TileSpec[] = [];

  for (const c of accepted) {
    const edgeMean = edgeForBox(c.box, prescreen);
    const isSmooth =
      c.strategy !== "overview" &&
      c.strategy !== "caller_boxes" &&
      c.strategy !== "ocr_band" &&
      c.strategy !== "hotspots" &&
      edgeMean < preCfg.edgeSmoothThreshold;
    const skipped = preCfg.skipSmoothTiles && isSmooth;

    const rawDesired =
      c.strategy === "overview"
        ? cropCfg.overviewMaxDim
        : c.strategy === "hotspots" || edgeMean >= preCfg.edgeSmoothThreshold * 1.5
          ? cropCfg.highEdgeTileMaxDim
          : cropCfg.tileMaxDim;

    let targetMaxDim = budgetCfg.auto
      ? snapToSliceBucket(rawDesired, budgetCfg.sliceBuckets)
      : rawDesired;

    // Step down slice bucket if remaining token budget is tight
    if (budgetCfg.auto && !skipped) {
      const est = BUCKET_EST_TOKENS[targetMaxDim] ?? 348;
      if (est > remainingTokens && budgetCfg.sliceBuckets.length > 0) {
        const minBucket = Math.min(...budgetCfg.sliceBuckets);
        targetMaxDim = minBucket;
      }
      remainingTokens = Math.max(0, remainingTokens - (BUCKET_EST_TOKENS[targetMaxDim] ?? 83));
    }

    const outPath = join(runDir, `${c.id}.png`);
    if (!skipped) {
      magickCrop(imgPath, outPath, c.box, targetMaxDim, c.mark);
    }

    tiles.push({
      id: c.id,
      strategy: c.strategy,
      bbox: c.box,
      path: outPath,
      targetMaxDim,
      estTokens: skipped ? 0 : (BUCKET_EST_TOKENS[targetMaxDim] ?? 83),
      edgeMean: Number(edgeMean.toFixed(5)),
      skipped,
      skipReason: skipped ? `smooth_tile(edge=${edgeMean.toFixed(5)})` : undefined,
    });
  }

  const cleanup = () => {
    if (!cropCfg.keepTiles) {
      try {
        rmSync(runDir, { recursive: true, force: true });
      } catch {
        // best-effort cleanup
      }
    }
  };

  return {
    runDir,
    roiBox,
    tiles,
    cleanup,
    wallMs: Number((performance.now() - t0).toFixed(2)),
  };
}
