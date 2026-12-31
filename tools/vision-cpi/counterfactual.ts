/**
 * A/B counterfactual side-by-side stitched tile builder and de-biased
 * single-image spot-the-difference VLM verifier.
 * Enforces non-overlapping peer IoU < 0.2, neutral prompt wording, randomized
 * Left/Right order, and exposes runCounterfactualDecoy() for A === A sanity checks.
 */
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { spawnSync } from "node:child_process";
import type {
  BackendConfig,
  Box,
  CounterfactualConfig,
  CounterfactualResult,
} from "./schema.ts";
import { boxIoU } from "./schema.ts";

const PY_STITCH = `
import sys
from PIL import Image, ImageDraw

src = sys.argv[1]
out = sys.argv[2]
ax, ay, aw, ah = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
bx, by, bw, bh = int(sys.argv[7]), int(sys.argv[8]), int(sys.argv[9]), int(sys.argv[10])
panel = int(sys.argv[11])
label_l = sys.argv[12]
label_r = sys.argv[13]

im = Image.open(src).convert("RGB")
W, H = im.size

def crop_fit(x, y, w, h):
    c = im.crop((max(0, x), max(0, y), min(W, x + w), min(H, y + h)))
    return c.resize((panel, panel), Image.Resampling.BICUBIC)

pl = crop_fit(ax, ay, aw, ah)
pr = crop_fit(bx, by, bw, bh)

header = 34
gap = 12
canvas = Image.new("RGB", (panel * 2 + gap * 3, panel + header + gap), (18, 18, 22))
canvas.paste(pl, (gap, header))
canvas.paste(pr, (gap * 2 + panel, header))

draw = ImageDraw.Draw(canvas)
# Identical neutral borders so color does not prime the VLM
draw.rectangle([gap - 1, header - 1, gap + panel, header + panel], outline=(160, 170, 185), width=2)
draw.rectangle([gap * 2 + panel - 1, header - 1, gap * 2 + panel * 2, header + panel], outline=(160, 170, 185), width=2)
draw.text((gap + 6, 10), label_l, fill=(220, 225, 235))
draw.text((gap * 2 + panel + 6, 10), label_r, fill=(220, 225, 235))
canvas.save(out, "PNG")
`;

export function pickReferencePeerBox(
  suspect: Box,
  roiBox: Box,
  imgWidth: number,
  imgHeight: number
): Box | null {
  const w = Math.max(64, Math.min(Math.round(roiBox.w * 0.45), suspect.w));
  const h = Math.max(64, Math.min(Math.round(roiBox.h * 0.45), suspect.h));
  const roiCx = roiBox.x + roiBox.w / 2;
  const roiCy = roiBox.y + roiBox.h / 2;
  const sCx = suspect.x + suspect.w / 2;
  const sCy = suspect.y + suspect.h / 2;

  // Try mirrored opposite position first, then 4 ROI corner candidates
  const candidates: Array<[number, number]> = [
    [roiCx - (sCx - roiCx) - w / 2, roiCy - (sCy - roiCy) - h / 2],
    [roiBox.x, roiBox.y],
    [roiBox.x + roiBox.w - w, roiBox.y],
    [roiBox.x, roiBox.y + roiBox.h - h],
    [roiBox.x + roiBox.w - w, roiBox.y + roiBox.h - h],
  ];

  for (const [cx, cy] of candidates) {
    const x = Math.max(0, Math.min(imgWidth - w, Math.round(cx)));
    const y = Math.max(0, Math.min(imgHeight - h, Math.round(cy)));
    const box: Box = { x, y, w, h };
    if (boxIoU(suspect, box) < 0.2) {
      return box;
    }
  }
  return null;
}

const NEUTRAL_PROMPT = [
  "Two patches from the same image are shown side by side: LEFT and RIGHT.",
  "Do not assume either patch is defective or normal.",
  "Compare them neutrally. If both patches appear structurally and optically similar with no clear localized anomaly, reply exactly: NONE",
  "Otherwise, state in 1 short sentence WHICH side (LEFT or RIGHT) differs and the concrete visual difference (loop, pinch, seam break, or bright glare).",
].join("\n");

async function callStitched(
  imgPath: string,
  stitchedPath: string,
  leftBox: Box,
  rightBox: Box,
  panelSize: number,
  backend: BackendConfig,
  maxTokens: number,
  signal?: AbortSignal
): Promise<{
  text: string;
  isNone: boolean;
  latencyMs: number;
  promptTokens: number;
  completionTokens: number;
  error?: string;
}> {
  const t0 = performance.now();
  const stitch = spawnSync(
    "python3",
    [
      "-c",
      PY_STITCH,
      imgPath,
      stitchedPath,
      String(leftBox.x),
      String(leftBox.y),
      String(leftBox.w),
      String(leftBox.h),
      String(rightBox.x),
      String(rightBox.y),
      String(rightBox.w),
      String(rightBox.h),
      String(panelSize),
      "LEFT",
      "RIGHT",
    ],
    { encoding: "utf8", timeout: 10_000 }
  );

  if (stitch.status !== 0) {
    return {
      text: "",
      isNone: true,
      latencyMs: Number((performance.now() - t0).toFixed(2)),
      promptTokens: 0,
      completionTokens: 0,
      error: `stitch failed: ${(stitch.stderr || stitch.stdout || "").slice(0, 180)}`,
    };
  }

  const b64 = readFileSync(stitchedPath).toString("base64");
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(new Error("counterfactual timeout")), backend.timeoutMs);
  const onParent = () => ctrl.abort(signal?.reason ?? new Error("aborted"));
  signal?.addEventListener("abort", onParent, { once: true });

  try {
    const headers: Record<string, string> = { "Content-Type": "application/json" };
    if (backend.apiKey) headers.Authorization = `Bearer ${backend.apiKey}`;
    const res = await fetch(`${backend.baseUrl}/chat/completions`, {
      method: "POST",
      headers,
      signal: ctrl.signal,
      body: JSON.stringify({
        model: backend.model,
        temperature: 0,
        max_tokens: maxTokens,
        messages: [
          {
            role: "user",
            content: [
              { type: "image_url", image_url: { url: `data:image/png;base64,${b64}` } },
              { type: "text", text: NEUTRAL_PROMPT },
            ],
          },
        ],
      }),
    });

    if (!res.ok) {
      const txt = await res.text().catch(() => "");
      throw new Error(`HTTP ${res.status}: ${txt.slice(0, 160)}`);
    }

    const j = (await res.json()) as {
      choices?: Array<{ message?: { content?: string } }>;
      usage?: { prompt_tokens?: number; completion_tokens?: number };
    };
    const text = (j.choices?.[0]?.message?.content ?? "").trim();
    const isNone =
      /^NONE\b/i.test(text) ||
      /^no (meaningful |visible |clear )?difference/i.test(text) ||
      /(both|two) patches.*similar|no visible anomalies or differences/i.test(text);

    return {
      text: text.slice(0, 320),
      isNone,
      latencyMs: Number((performance.now() - t0).toFixed(2)),
      promptTokens: j.usage?.prompt_tokens ?? 0,
      completionTokens: j.usage?.completion_tokens ?? 0,
    };
  } catch (e) {
    return {
      text: "",
      isNone: true,
      latencyMs: Number((performance.now() - t0).toFixed(2)),
      promptTokens: 0,
      completionTokens: 0,
      error: String((e as Error).message ?? e),
    };
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener("abort", onParent);
  }
}

export async function runCounterfactual(
  imgPath: string,
  outDir: string,
  suspectBox: Box,
  suspectLabel: string,
  suspectClock: string,
  roiBox: Box,
  imgWidth: number,
  imgHeight: number,
  backend: BackendConfig,
  cfg: CounterfactualConfig,
  signal?: AbortSignal
): Promise<CounterfactualResult> {
  const refBox = pickReferencePeerBox(suspectBox, roiBox, imgWidth, imgHeight);
  const stitchedPath = join(outDir, `ab-${suspectLabel.replace(/[^a-z0-9_-]/gi, "_")}.png`);
  if (!refBox) {
    return {
      enabled: true,
      ran: false,
      verdict: "SKIPPED",
      difference: "no non-overlapping peer patch (IoU < 0.2) found",
      suspectLabel,
      suspectClock,
      suspectBox,
      referenceBox: suspectBox,
      stitchedPath,
      latencyMs: 0,
      promptTokens: 0,
      completionTokens: 0,
    };
  }

  // Randomize Left/Right placement to prevent positional bias
  const swap = Math.random() < 0.5;
  const leftBox = swap ? suspectBox : refBox;
  const rightBox = swap ? refBox : suspectBox;

  const res = await callStitched(
    imgPath,
    stitchedPath,
    leftBox,
    rightBox,
    cfg.panelSize,
    backend,
    cfg.maxTokens,
    signal
  );

  if (res.error) {
    return {
      enabled: true,
      ran: false,
      verdict: "ERROR",
      difference: "",
      suspectLabel,
      suspectClock,
      suspectBox,
      referenceBox: refBox,
      stitchedPath,
      latencyMs: res.latencyMs,
      promptTokens: 0,
      completionTokens: 0,
      error: res.error,
    };
  }

  return {
    enabled: true,
    ran: true,
    verdict: res.isNone ? "NONE" : "DIFFERENCE",
    difference: `[suspect=${swap ? "LEFT" : "RIGHT"}] ${res.text}`,
    suspectLabel,
    suspectClock,
    suspectBox,
    referenceBox: refBox,
    stitchedPath,
    latencyMs: res.latencyMs,
    promptTokens: res.promptTokens,
    completionTokens: res.completionTokens,
  };
}

/**
 * Automatic A === B identical-image decoy test to detect VLM hallucination bias.
 */
export async function runCounterfactualDecoy(
  imgPath: string,
  outDir: string,
  box: Box,
  backend: BackendConfig,
  panelSize = 448,
  maxTokens = 160
): Promise<{
  passed: boolean;
  verdict: "NONE" | "HALLUCINATED_DIFF" | "ERROR";
  rawText: string;
  latencyMs: number;
  promptTokens: number;
}> {
  const stitchedPath = join(outDir, "decoy-aa.png");
  const res = await callStitched(imgPath, stitchedPath, box, box, panelSize, backend, maxTokens);
  if (res.error) {
    return { passed: false, verdict: "ERROR", rawText: res.error, latencyMs: res.latencyMs, promptTokens: 0 };
  }
  return {
    passed: res.isNone,
    verdict: res.isNone ? "NONE" : "HALLUCINATED_DIFF",
    rawText: res.text,
    latencyMs: res.latencyMs,
    promptTokens: res.promptTokens,
  };
}
