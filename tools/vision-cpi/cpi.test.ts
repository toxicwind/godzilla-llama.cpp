import { describe, expect, test } from "bun:test";
import { mkdirSync, rmSync } from "node:fs";
import { join } from "node:path";
import { spawnSync } from "node:child_process";
import {
  boxIoU,
  clockFromPoint,
  resolveConfig,
  snapToSliceBucket,
  parseLensOutput,
  runTopology,
  runExposure,
  buildConsensus,
  pickReferencePeerBox,
  type PrescreenResult,
} from "./index.ts";

describe("vision-cpi schema & dynamic budget helpers", () => {
  test("resolveConfig merges preset, focus, ocr, and caller boxes", () => {
    const cfg = resolveConfig({
      file: "x.png",
      preset: "fast",
      focus: "check header overlap",
      ocr: true,
      regions: [{ x: 10, y: 20, w: 100, h: 80, label: "badge" }],
    });
    expect(cfg.preset).toBe("fast");
    expect(cfg.lenses).toContain("focus");
    expect(cfg.lenses).toContain("ocr");
    expect(cfg.crops.strategies).toContain("ocr_band");
    expect(cfg.crops.strategies).toContain("caller_boxes");
    expect(cfg.crops.callerBoxes.length).toBe(1);
    expect(cfg.focus).toBe("check header overlap");
  });

  test("snapToSliceBucket snaps to empirical MiniCPM-V-4.6 plateaus", () => {
    const buckets = [448, 896, 1024, 1344];
    expect(snapToSliceBucket(224, buckets)).toBe(448);
    expect(snapToSliceBucket(448, buckets)).toBe(448);
    expect(snapToSliceBucket(672, buckets)).toBe(896);
    expect(snapToSliceBucket(896, buckets)).toBe(896);
    expect(snapToSliceBucket(1000, buckets)).toBe(1024);
    expect(snapToSliceBucket(1600, buckets)).toBe(1344);
  });

  test("boxIoU and clockFromPoint are accurate", () => {
    expect(boxIoU({ x: 0, y: 0, w: 100, h: 100 }, { x: 0, y: 0, w: 100, h: 100 })).toBeCloseTo(1, 5);
    expect(boxIoU({ x: 0, y: 0, w: 100, h: 100 }, { x: 200, y: 200, w: 50, h: 50 })).toBe(0);
    expect(boxIoU({ x: 0, y: 0, w: 100, h: 100 }, { x: 50, y: 0, w: 100, h: 100 })).toBeCloseTo(1 / 3, 4);
    expect(clockFromPoint(500, 500, 500, 500)).toBe("center");
    expect(clockFromPoint(500, 500, 500, 100)).toBe("12 o'clock");
    expect(clockFromPoint(500, 500, 900, 500)).toBe("3 o'clock");
  });

  test("pickReferencePeerBox mirrors across ROI center", () => {
    const ref = pickReferencePeerBox(
      { x: 600, y: 600, w: 120, h: 120 },
      { x: 200, y: 200, w: 600, h: 600 },
      1000,
      1000
    );
    expect(ref).not.toBeNull();
    expect(ref!.x).toBe(280);
    expect(ref!.y).toBe(280);
  });
});

describe("vision-cpi synthetic pixel-math fixtures", () => {
  const fxDir = join(import.meta.dir, ".test-fixtures");

  test("topology detects closed donut cavity and gates smooth frame clean", () => {
    mkdirSync(fxDir, { recursive: true });
    const donutPath = join(fxDir, "donut.png");
    const smoothPath = join(fxDir, "smooth.png");

    try {
      const py = spawnSync(
        "python3",
        [
          "-c",
          `
import numpy as np
from PIL import Image, ImageDraw
# Smooth gradient
y, x = np.mgrid[0:400, 0:400]
grad = np.clip((1.0 - np.hypot(x-200, y-200)/240.0) * 140, 20, 160).astype(np.uint8)
sm = np.stack([grad, grad, grad], axis=2)
Image.fromarray(sm).save("${smoothPath}")
# Donut ring inside dark textured background
dn = Image.fromarray(np.full((400, 400, 3), 30, dtype=np.uint8))
d = ImageDraw.Draw(dn)
for r in range(60, 190, 40):
  d.ellipse([200-r, 200-r, 200+r, 200+r], outline=(90, 90, 110), width=2)
# Bright closed oval/donut anomaly at 4-5 o'clock
d.ellipse([240, 240, 310, 300], outline=(255, 180, 220), width=10)
dn.save("${donutPath}")
`,
        ],
        { encoding: "utf8", timeout: 10000 }
      );
      expect(py.status).toBe(0);

      const smoothRes = runTopology(
        smoothPath,
        { x: 40, y: 40, w: 320, h: 320 },
        400,
        400,
        { enabled: true, maxSuspects: 5, minEdgeGate: 0.055, workMaxDim: 384, minScoreForFinding: 0.45 }
      );
      expect(smoothRes.suspectRegions.length).toBe(0);

      const donutRes = runTopology(
        donutPath,
        { x: 40, y: 40, w: 320, h: 320 },
        400,
        400,
        { enabled: true, maxSuspects: 5, minEdgeGate: 0.04, workMaxDim: 384, minScoreForFinding: 0.45 }
      );
      expect(donutRes.suspectRegions.length).toBeGreaterThan(0);
      expect(donutRes.suspectRegions.some((s) => s.anomalyType === "closed_loop_cavity")).toBe(true);
    } finally {
      rmSync(fxDir, { recursive: true, force: true });
    }
  });

  test("exposure masks white bottom text band and keeps specular glare hotspot", () => {
    mkdirSync(fxDir, { recursive: true });
    const expPath = join(fxDir, "text-plus-glare.png");
    try {
      const py = spawnSync(
        "python3",
        [
          "-c",
          `
import numpy as np
from PIL import Image, ImageDraw
im = Image.new("RGB", (600, 400), (20, 20, 28))
d = ImageDraw.Draw(im)
# Simulated bright white bottom-left headline text strokes (alternating vertical bars)
for i in range(18):
  x0 = 24 + i * 11
  d.rectangle([x0, 340, x0 + 5, 372], fill=(252, 252, 255))
# Real non-text specular glare blob at upper-left (10-11 o'clock)
yy, xx = np.mgrid[0:400, 0:600]
arr = np.array(im, dtype=np.float32)
blob = np.exp(-((xx - 190)**2 + (yy - 130)**2) / (2 * 20**2)) * 255.0
arr[:, :, 0] = np.clip(arr[:, :, 0] + blob, 0, 255)
arr[:, :, 1] = np.clip(arr[:, :, 1] + blob * 0.92, 0, 255)
arr[:, :, 2] = np.clip(arr[:, :, 2] + blob * 0.95, 0, 255)
Image.fromarray(arr.astype(np.uint8)).save("${expPath}")
`,
        ],
        { encoding: "utf8", timeout: 10000 }
      );
      expect(py.status).toBe(0);

      const res = runExposure(expPath, 600, 400, {
        enabled: true,
        textMask: true,
        clipThreshold: 0.9,
        specularThreshold: 0.66,
        maxHotspots: 4,
        minScoreForFinding: 0.55,
      });
      expect(res.maskedTextAreaPct).toBeGreaterThan(0);
      expect(res.nonTextHotspots.length).toBeGreaterThan(0);
      // Top hotspot should be the upper-left glare blob, NOT the bottom-left white text
      expect(res.nonTextHotspots[0].center.y).toBeLessThan(260);
    } finally {
      rmSync(fxDir, { recursive: true, force: true });
    }
  });
});

describe("vision-cpi parser & consensus fusion", () => {
  test("parseLensOutput handles strict JSON and negated clean pseudo-JSON", () => {
    const def = parseLensOutput(
      '{"status":"DEFECT","findings":[{"type":"glare_exposure","severity":"high","confidence":0.88,"clock":"10 o\'clock","evidence":"blown white highlight"}]}',
      "tl",
      { x: 0, y: 0, w: 400, h: 400 },
      "10 o'clock"
    );
    expect(def.status).toBe("DEFECT");
    expect(def.findings[0].type).toBe("glare_exposure");

    const clean = parseLensOutput(
      '{="CLEAN", "summary": "no defects"}',
      "center",
      { x: 100, y: 100, w: 300, h: 300 },
      "center"
    );
    expect(clean.status).toBe("CLEAN");
    expect(clean.findings.length).toBe(0);
  });

  test("buildConsensus fuses pixel_math and vlm_counterfactual sources", () => {
    const pre: PrescreenResult = {
      width: 1000,
      height: 1000,
      meanLuma: 0.2,
      stdLuma: 0.12,
      maxLuma: 0.95,
      bright90Pct: 0.3,
      edgeMean: 0.015,
      isBlankOrSlate: false,
      isUniformSmooth: false,
      hotspot: { x: 400, y: 400, clock: "10 o'clock", bbox: { x: 300, y: 300, w: 200, h: 200 } },
      quadrants: [],
      wallMs: 10,
    };
    const cons = buildConsensus(
      [],
      pre,
      {
        roiEdgeMean: 0.1,
        componentCount: 10,
        holeCountTotal: 1,
        gatedSmooth: false,
        suspectRegions: [
          {
            anomalyType: "closed_loop_cavity",
            score: 0.75,
            bbox: { x: 600, y: 600, w: 120, h: 120 },
            center: { x: 660, y: 660 },
            clock: "4 o'clock",
            areaPx: 120,
            areaZScore: 2.1,
            aspectRatio: 1.3,
            circularity: 0.78,
            enclosedHoles: 1,
            detail: "oval cavity",
          },
        ],
        wallMs: 20,
      },
      { maskedTextAreaPct: 1.2, unmaskedClippedPct: 0.05, nonTextHotspots: [], wallMs: 15 },
      {
        enabled: true,
        ran: true,
        verdict: "DIFFERENCE",
        difference: "B contains a closed pink oval loop missing in A.",
        suspectLabel: "closed_loop_cavity",
        suspectClock: "4 o'clock",
        suspectBox: { x: 600, y: 600, w: 120, h: 120 },
        referenceBox: { x: 280, y: 280, w: 120, h: 120 },
        stitchedPath: "ab.png",
        latencyMs: 180,
        promptTokens: 348,
        completionTokens: 20,
      },
      { enabled: true, maxSuspects: 5, minEdgeGate: 0.05, workMaxDim: 448, minScoreForFinding: 0.5 },
      { enabled: true, textMask: true, clipThreshold: 0.9, specularThreshold: 0.65, maxHotspots: 4, minScoreForFinding: 0.6 },
      { escalate: true, minConfidence: 0.4, dedupIoU: 0.5, maxFindings: 10, includePixelSignals: true }
    );
    expect(cons.verdict).toBe("DEFECT");
    expect(cons.defects.some((d) => d.source === "pixel_math")).toBe(true);
    expect(cons.defects.some((d) => d.source === "vlm_counterfactual")).toBe(true);
  });
});
