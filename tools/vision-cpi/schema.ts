/**
 * Canonical schema, presets, empirical MiniCPM-V-4.6 slice buckets,
 * defect taxonomy, and runtime config validation for godzilla-llama.cpp vision-cpi.
 * Domain-agnostic: UI, TV frames, shaders, mobile apps, dashboards, OCR/docs.
 */

export type DefectType =
  | "geometry_anomaly"
  | "closed_loop_cavity"
  | "outlier_aspect"
  | "high_curvature_fold"
  | "isolated_island"
  | "tear_or_gap"
  | "clipping_overlap"
  | "truncation"
  | "glare_exposure"
  | "contrast_legibility"
  | "ocr_text"
  | "alignment"
  | "slate_blank"
  | "custom_focus";

export type Severity = "low" | "medium" | "high";

export type LensName =
  | "geometry"
  | "glare"
  | "ui_layout"
  | "ocr"
  | "slate"
  | "focus";

export type CropStrategy =
  | "overview"
  | "quadrants"
  | "center"
  | "hotspots"
  | "caller_boxes"
  | "ocr_band";

export type PresetName = "fast" | "balanced" | "deep" | "ui_qa" | "ocr_strict";

export type FindingSource = "pixel_math" | "vlm_tile" | "vlm_counterfactual";

export interface Box {
  x: number;
  y: number;
  w: number;
  h: number;
  label?: string;
}

export interface BackendConfig {
  baseUrl: string;
  model: string;
  apiKey?: string;
  timeoutMs: number;
  fallbackBaseUrl?: string;
  fallbackModel?: string;
}

/**
 * Empirically measured MiniCPM-V-4.6 (:25391) resolution -> token plateaus:
 * - 128..448px => 83 prompt tokens (~71ms steady state)
 * - 672..896px => 348 prompt tokens (~201ms steady state)
 * - 1024px     => 517 prompt tokens (~418ms)
 * - 1344px     => 679 prompt tokens (~363ms)
 */
export const EMPIRICAL_SLICE_BUCKETS = [448, 896, 1024, 1344] as const;

export const BUCKET_EST_TOKENS: Record<number, number> = {
  448: 83,
  896: 348,
  1024: 517,
  1344: 679,
};

export interface BudgetConfig {
  auto: boolean;
  maxWallMs: number;
  maxTotalTokens: number;
  maxCrops: number;
  sliceBuckets: number[];
}

export interface CropConfig {
  strategies: CropStrategy[];
  roiFraction: number;
  overlapFraction: number;
  overviewMaxDim: number;
  tileMaxDim: number;
  highEdgeTileMaxDim: number;
  dedupIoU: number;
  maxTiles: number;
  callerBoxes: Box[];
  keepTiles: boolean;
  tileDir?: string;
}

export interface PrescreenConfig {
  enabled: boolean;
  highlightThreshold: number;
  glareWarnPct: number;
  edgeSmoothThreshold: number;
  skipSmoothTiles: boolean;
  hotspotTopPercentile: number;
}

export interface TopologyConfig {
  enabled: boolean;
  maxSuspects: number;
  minEdgeGate: number;
  workMaxDim: number;
  minScoreForFinding: number;
}

export interface ExposureConfig {
  enabled: boolean;
  textMask: boolean;
  clipThreshold: number;
  specularThreshold: number;
  maxHotspots: number;
  minScoreForFinding: number;
}

export interface CounterfactualConfig {
  enabled: boolean;
  panelSize: number;
  maxTokens: number;
  runOnCleanVlm: boolean;
}

export interface ConsensusConfig {
  escalate: boolean;
  minConfidence: number;
  dedupIoU: number;
  maxFindings: number;
  includePixelSignals: boolean;
}

export interface CpiConfig {
  preset: PresetName;
  backend: BackendConfig;
  budget: BudgetConfig;
  crops: CropConfig;
  prescreen: PrescreenConfig;
  topology: TopologyConfig;
  exposure: ExposureConfig;
  counterfactual: CounterfactualConfig;
  lenses: LensName[];
  focus?: string;
  concurrency: number;
  maxTokensPerTile: number;
  temperature: number;
  outputFormat: "json" | "compact";
  consensus: ConsensusConfig;
}

export interface DeepPartial<T> {
  [K in keyof T]?: T[K] extends Array<infer U>
    ? Array<U>
    : T[K] extends object
      ? DeepPartial<T[K]>
      : T[K];
}

export interface InspectInput {
  file: string;
  preset?: PresetName;
  focus?: string;
  regions?: Box[];
  ocr?: boolean;
  config?: DeepPartial<CpiConfig>;
  signal?: AbortSignal;
}

export interface QuadrantMetrics {
  label: "TL" | "TR" | "BL" | "BR";
  bbox: Box;
  meanLuma: number;
  maxLuma: number;
  maxX: number;
  maxY: number;
  bright90Count: number;
  bright95Count: number;
  edgeMean: number;
  isSmooth: boolean;
}

export interface PrescreenResult {
  width: number;
  height: number;
  meanLuma: number;
  stdLuma: number;
  maxLuma: number;
  bright90Pct: number;
  edgeMean: number;
  isBlankOrSlate: boolean;
  isUniformSmooth: boolean;
  hotspot: { x: number; y: number; clock: string; bbox: Box };
  quadrants: QuadrantMetrics[];
  wallMs: number;
}

export interface TopologySuspect {
  anomalyType:
    | "closed_loop_cavity"
    | "outlier_aspect"
    | "high_curvature_fold"
    | "isolated_island"
    | "tear_or_gap";
  score: number;
  bbox: Box;
  center: { x: number; y: number };
  clock: string;
  areaPx: number;
  areaZScore: number;
  aspectRatio: number;
  circularity: number;
  enclosedHoles: number;
  detail: string;
}

export interface TopologyResult {
  roiEdgeMean: number;
  componentCount: number;
  holeCountTotal: number;
  gatedSmooth: boolean;
  suspectRegions: TopologySuspect[];
  wallMs: number;
}

export interface ExposureHotspot {
  kind: "specular_glare" | "blowout" | "black_crush";
  score: number;
  peakLuma: number;
  meanLuma: number;
  contrastJump: number;
  areaPct: number;
  center: { x: number; y: number };
  bbox: Box;
  clock: string;
}

export interface ExposureResult {
  maskedTextAreaPct: number;
  unmaskedClippedPct: number;
  nonTextHotspots: ExposureHotspot[];
  wallMs: number;
}

export interface CounterfactualResult {
  enabled: boolean;
  ran: boolean;
  verdict: "DIFFERENCE" | "NONE" | "SKIPPED" | "ERROR";
  difference: string;
  suspectLabel: string;
  suspectClock: string;
  suspectBox: Box;
  referenceBox: Box;
  stitchedPath: string;
  latencyMs: number;
  promptTokens: number;
  completionTokens: number;
  error?: string;
}

export interface TileSpec {
  id: string;
  strategy: CropStrategy;
  bbox: Box;
  path: string;
  targetMaxDim: number;
  estTokens: number;
  edgeMean: number;
  skipped: boolean;
  skipReason?: string;
}

export interface TileResult {
  id: string;
  strategy: CropStrategy;
  bbox: Box;
  clock: string;
  status: "DEFECT" | "CLEAN" | "SKIPPED" | "ERROR";
  latencyMs: number;
  promptTokens: number;
  completionTokens: number;
  backend: string;
  findings: DefectFinding[];
  rawText: string;
  error?: string;
}

export interface DefectFinding {
  id: string;
  tileId: string;
  region: string;
  clock: string;
  bbox: Box;
  type: DefectType;
  severity: Severity;
  confidence: number;
  evidence: string;
  source: FindingSource;
}

export interface InspectResult {
  ok: boolean;
  file: string;
  verdict: "DEFECT" | "CLEAN" | "SLATE" | "ERROR";
  summary: string;
  defects: DefectFinding[];
  prescreen: PrescreenResult;
  topology: TopologyResult;
  exposure: ExposureResult;
  counterfactual: CounterfactualResult | null;
  tiles: Array<{
    id: string;
    strategy: CropStrategy;
    bbox: Box;
    clock: string;
    status: TileResult["status"];
    latencyMs: number;
    promptTokens: number;
    completionTokens: number;
    skipReason?: string;
    error?: string;
  }>;
  timingMs: {
    prescreen: number;
    topology: number;
    exposure: number;
    crop: number;
    dispatch: number;
    counterfactual: number;
    consensus: number;
    total: number;
  };
  configUsed: {
    preset: PresetName;
    backend: string;
    lenses: LensName[];
    strategies: CropStrategy[];
    concurrency: number;
    tilesDispatched: number;
    tilesSkipped: number;
    sliceBuckets: number[];
    totalPromptTokens: number;
    totalCompletionTokens: number;
  };
}

const DEFAULT_BACKEND: BackendConfig = {
  baseUrl: (process.env.GODZILLA_VISION_URL || "http://127.0.0.1:25391/v1").replace(/\/+$/, ""),
  model:
    process.env.GODZILLA_VISION_MODEL ||
    "/home/toxic/models/vision/minicpm-v-4.6/MiniCPM-V-4_6-Q4_K_M.gguf",
  apiKey: process.env.GODZILLA_VISION_API_KEY,
  timeoutMs: 25_000,
  fallbackBaseUrl: process.env.MIMETITE_BASE_URL
    ? process.env.MIMETITE_BASE_URL.replace(/\/+$/, "")
    : undefined,
};

export const PRESETS: Record<PresetName, CpiConfig> = {
  fast: {
    preset: "fast",
    backend: { ...DEFAULT_BACKEND },
    budget: {
      auto: true,
      maxWallMs: 1800,
      maxTotalTokens: 1600,
      maxCrops: 3,
      sliceBuckets: [448, 896],
    },
    crops: {
      strategies: ["overview", "center"],
      roiFraction: 0.72,
      overlapFraction: 0.14,
      overviewMaxDim: 448,
      tileMaxDim: 448,
      highEdgeTileMaxDim: 896,
      dedupIoU: 0.72,
      maxTiles: 3,
      callerBoxes: [],
      keepTiles: false,
    },
    prescreen: {
      enabled: true,
      highlightThreshold: 0.9,
      glareWarnPct: 1.5,
      edgeSmoothThreshold: 0.0014,
      skipSmoothTiles: true,
      hotspotTopPercentile: 99.5,
    },
    topology: {
      enabled: false,
      maxSuspects: 4,
      minEdgeGate: 0.06,
      workMaxDim: 384,
      minScoreForFinding: 0.52,
    },
    exposure: {
      enabled: true,
      textMask: true,
      clipThreshold: 0.92,
      specularThreshold: 0.9,
      maxHotspots: 4,
      minScoreForFinding: 0.62,
    },
    counterfactual: {
      enabled: false,
      panelSize: 448,
      maxTokens: 140,
      runOnCleanVlm: false,
    },
    lenses: ["geometry", "glare", "ui_layout"],
    concurrency: 2,
    maxTokensPerTile: 140,
    temperature: 0,
    outputFormat: "compact",
    consensus: {
      escalate: false,
      minConfidence: 0.45,
      dedupIoU: 0.55,
      maxFindings: 8,
      includePixelSignals: true,
    },
  },
  balanced: {
    preset: "balanced",
    backend: { ...DEFAULT_BACKEND },
    budget: {
      auto: true,
      maxWallMs: 3200,
      maxTotalTokens: 3200,
      maxCrops: 6,
      sliceBuckets: [...EMPIRICAL_SLICE_BUCKETS],
    },
    crops: {
      strategies: ["overview", "center", "quadrants", "hotspots"],
      roiFraction: 0.74,
      overlapFraction: 0.18,
      overviewMaxDim: 896,
      tileMaxDim: 448,
      highEdgeTileMaxDim: 896,
      dedupIoU: 0.72,
      maxTiles: 6,
      callerBoxes: [],
      keepTiles: false,
    },
    prescreen: {
      enabled: true,
      highlightThreshold: 0.9,
      glareWarnPct: 1.2,
      edgeSmoothThreshold: 0.0012,
      skipSmoothTiles: true,
      hotspotTopPercentile: 99.5,
    },
    topology: {
      enabled: true,
      maxSuspects: 6,
      minEdgeGate: 0.055,
      workMaxDim: 448,
      minScoreForFinding: 0.52,
    },
    exposure: {
      enabled: true,
      textMask: true,
      clipThreshold: 0.9,
      specularThreshold: 0.88,
      maxHotspots: 5,
      minScoreForFinding: 0.6,
    },
    counterfactual: {
      enabled: true,
      panelSize: 448,
      maxTokens: 160,
      runOnCleanVlm: true,
    },
    lenses: ["geometry", "glare", "ui_layout", "ocr"],
    concurrency: 4,
    maxTokensPerTile: 180,
    temperature: 0,
    outputFormat: "json",
    consensus: {
      escalate: true,
      minConfidence: 0.4,
      dedupIoU: 0.5,
      maxFindings: 14,
      includePixelSignals: true,
    },
  },
  deep: {
    preset: "deep",
    backend: { ...DEFAULT_BACKEND },
    budget: {
      auto: true,
      maxWallMs: 6000,
      maxTotalTokens: 5200,
      maxCrops: 8,
      sliceBuckets: [...EMPIRICAL_SLICE_BUCKETS],
    },
    crops: {
      strategies: ["overview", "center", "quadrants", "hotspots", "ocr_band"],
      roiFraction: 0.85,
      overlapFraction: 0.22,
      overviewMaxDim: 1024,
      tileMaxDim: 896,
      highEdgeTileMaxDim: 1024,
      dedupIoU: 0.75,
      maxTiles: 8,
      callerBoxes: [],
      keepTiles: false,
    },
    prescreen: {
      enabled: true,
      highlightThreshold: 0.88,
      glareWarnPct: 1.0,
      edgeSmoothThreshold: 0.0005,
      skipSmoothTiles: false,
      hotspotTopPercentile: 99.2,
    },
    topology: {
      enabled: true,
      maxSuspects: 8,
      minEdgeGate: 0.045,
      workMaxDim: 512,
      minScoreForFinding: 0.45,
    },
    exposure: {
      enabled: true,
      textMask: true,
      clipThreshold: 0.88,
      specularThreshold: 0.86,
      maxHotspots: 6,
      minScoreForFinding: 0.56,
    },
    counterfactual: {
      enabled: true,
      panelSize: 512,
      maxTokens: 200,
      runOnCleanVlm: true,
    },
    lenses: ["geometry", "glare", "ui_layout", "ocr", "slate"],
    concurrency: 4,
    maxTokensPerTile: 240,
    temperature: 0,
    outputFormat: "json",
    consensus: {
      escalate: true,
      minConfidence: 0.35,
      dedupIoU: 0.45,
      maxFindings: 18,
      includePixelSignals: true,
    },
  },
  ui_qa: {
    preset: "ui_qa",
    backend: { ...DEFAULT_BACKEND },
    budget: {
      auto: true,
      maxWallMs: 3600,
      maxTotalTokens: 3400,
      maxCrops: 6,
      sliceBuckets: [448, 896, 1024],
    },
    crops: {
      strategies: ["overview", "quadrants", "ocr_band"],
      roiFraction: 0.96,
      overlapFraction: 0.14,
      overviewMaxDim: 896,
      tileMaxDim: 896,
      highEdgeTileMaxDim: 1024,
      dedupIoU: 0.7,
      maxTiles: 6,
      callerBoxes: [],
      keepTiles: false,
    },
    prescreen: {
      enabled: true,
      highlightThreshold: 0.92,
      glareWarnPct: 2.0,
      edgeSmoothThreshold: 0.001,
      skipSmoothTiles: false,
      hotspotTopPercentile: 99.5,
    },
    topology: {
      enabled: true,
      maxSuspects: 5,
      minEdgeGate: 0.06,
      workMaxDim: 448,
      minScoreForFinding: 0.55,
    },
    exposure: {
      enabled: true,
      textMask: true,
      clipThreshold: 0.92,
      specularThreshold: 0.9,
      maxHotspots: 4,
      minScoreForFinding: 0.64,
    },
    counterfactual: {
      enabled: true,
      panelSize: 448,
      maxTokens: 160,
      runOnCleanVlm: true,
    },
    lenses: ["ui_layout", "ocr", "slate"],
    concurrency: 4,
    maxTokensPerTile: 200,
    temperature: 0,
    outputFormat: "json",
    consensus: {
      escalate: true,
      minConfidence: 0.4,
      dedupIoU: 0.5,
      maxFindings: 14,
      includePixelSignals: true,
    },
  },
  ocr_strict: {
    preset: "ocr_strict",
    backend: { ...DEFAULT_BACKEND },
    budget: {
      auto: true,
      maxWallMs: 3600,
      maxTotalTokens: 3800,
      maxCrops: 6,
      sliceBuckets: [896, 1024, 1344],
    },
    crops: {
      strategies: ["overview", "ocr_band", "quadrants"],
      roiFraction: 0.98,
      overlapFraction: 0.16,
      overviewMaxDim: 896,
      tileMaxDim: 1024,
      highEdgeTileMaxDim: 1344,
      dedupIoU: 0.75,
      maxTiles: 6,
      callerBoxes: [],
      keepTiles: false,
    },
    prescreen: {
      enabled: true,
      highlightThreshold: 0.92,
      glareWarnPct: 2.5,
      edgeSmoothThreshold: 0.0005,
      skipSmoothTiles: false,
      hotspotTopPercentile: 99.5,
    },
    topology: {
      enabled: false,
      maxSuspects: 4,
      minEdgeGate: 0.08,
      workMaxDim: 384,
      minScoreForFinding: 0.6,
    },
    exposure: {
      enabled: false,
      textMask: false,
      clipThreshold: 0.94,
      specularThreshold: 0.75,
      maxHotspots: 3,
      minScoreForFinding: 0.65,
    },
    counterfactual: {
      enabled: false,
      panelSize: 448,
      maxTokens: 160,
      runOnCleanVlm: false,
    },
    lenses: ["ocr", "ui_layout"],
    concurrency: 4,
    maxTokensPerTile: 260,
    temperature: 0,
    outputFormat: "json",
    consensus: {
      escalate: false,
      minConfidence: 0.3,
      dedupIoU: 0.5,
      maxFindings: 16,
      includePixelSignals: false,
    },
  },
};

export function snapToSliceBucket(targetDim: number, buckets: number[]): number {
  const sorted = [...buckets].sort((a, b) => a - b);
  for (const b of sorted) {
    if (targetDim <= b) return b;
  }
  return sorted[sorted.length - 1] ?? 896;
}

export function resolveConfig(input: InspectInput): CpiConfig {
  const presetName: PresetName =
    input.preset && input.preset in PRESETS ? input.preset : "balanced";
  const base = PRESETS[presetName];
  const ov = input.config ?? {};

  const strategies = [...(ov.crops?.strategies ?? base.crops.strategies)];
  const lenses = [...(ov.lenses ?? base.lenses)];
  const callerBoxes = [
    ...(base.crops.callerBoxes ?? []),
    ...(ov.crops?.callerBoxes ?? []),
    ...(input.regions ?? []),
  ];

  if (callerBoxes.length > 0 && !strategies.includes("caller_boxes")) {
    strategies.push("caller_boxes");
  }
  if (input.ocr) {
    if (!strategies.includes("ocr_band")) strategies.push("ocr_band");
    if (!lenses.includes("ocr")) lenses.push("ocr");
  }
  const focus = input.focus ?? ov.focus;
  if (focus && !lenses.includes("focus")) {
    lenses.push("focus");
  }

  return {
    preset: presetName,
    backend: { ...base.backend, ...(ov.backend ?? {}) },
    budget: {
      ...base.budget,
      ...(ov.budget ?? {}),
      sliceBuckets: [...(ov.budget?.sliceBuckets ?? base.budget.sliceBuckets)],
    },
    crops: {
      ...base.crops,
      ...(ov.crops ?? {}),
      strategies,
      callerBoxes,
      maxTiles: Math.max(1, Math.min(16, ov.crops?.maxTiles ?? base.crops.maxTiles)),
      roiFraction: Math.max(0.2, Math.min(1, ov.crops?.roiFraction ?? base.crops.roiFraction)),
      overlapFraction: Math.max(
        0,
        Math.min(0.45, ov.crops?.overlapFraction ?? base.crops.overlapFraction)
      ),
      dedupIoU: Math.max(0.2, Math.min(0.95, ov.crops?.dedupIoU ?? base.crops.dedupIoU)),
    },
    prescreen: { ...base.prescreen, ...(ov.prescreen ?? {}) },
    topology: { ...base.topology, ...(ov.topology ?? {}) },
    exposure: { ...base.exposure, ...(ov.exposure ?? {}) },
    counterfactual: { ...base.counterfactual, ...(ov.counterfactual ?? {}) },
    lenses,
    focus,
    concurrency: Math.max(1, Math.min(8, ov.concurrency ?? base.concurrency)),
    maxTokensPerTile: Math.max(
      48,
      Math.min(1024, ov.maxTokensPerTile ?? base.maxTokensPerTile)
    ),
    temperature: Math.max(0, Math.min(1, ov.temperature ?? base.temperature)),
    outputFormat: ov.outputFormat ?? base.outputFormat,
    consensus: { ...base.consensus, ...(ov.consensus ?? {}) },
  };
}

export function clockFromPoint(
  cx: number,
  cy: number,
  px: number,
  py: number
): string {
  const dx = px - cx;
  const dy = py - cy;
  if (Math.hypot(dx, dy) < 12) return "center";
  const angle = Math.atan2(dy, dx);
  let hr = (angle * 180) / Math.PI / 30 + 3;
  if (hr <= 0) hr += 12;
  if (hr > 12) hr -= 12;
  const r = Math.round(hr);
  return `${r === 0 ? 12 : r} o'clock`;
}

export function boxIoU(a: Box, b: Box): number {
  const x1 = Math.max(a.x, b.x);
  const y1 = Math.max(a.y, b.y);
  const x2 = Math.min(a.x + a.w, b.x + b.w);
  const y2 = Math.min(a.y + a.h, b.y + b.h);
  const inter = Math.max(0, x2 - x1) * Math.max(0, y2 - y1);
  if (inter === 0) return 0;
  const union = a.w * a.h + b.w * b.h - inter;
  return union > 0 ? inter / union : 0;
}
