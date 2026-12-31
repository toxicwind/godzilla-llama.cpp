/**
 * Deterministic finding normalizer, overlap deduplicator, and multi-source fusion
 * combining pixel_math (topology + text-masked exposure), vlm_tile, and vlm_counterfactual.
 */
import type {
  ConsensusConfig,
  CounterfactualResult,
  DefectFinding,
  ExposureConfig,
  ExposureResult,
  PrescreenResult,
  Severity,
  TileResult,
  TopologyConfig,
  TopologyResult,
} from "./schema.ts";
import { boxIoU } from "./schema.ts";

const SEV_RANK: Record<Severity, number> = { low: 1, medium: 2, high: 3 };

export function buildConsensus(
  tileResults: TileResult[],
  prescreen: PrescreenResult,
  topology: TopologyResult,
  exposure: ExposureResult,
  counterfactual: CounterfactualResult | null,
  topoCfg: TopologyConfig,
  expCfg: ExposureConfig,
  consCfg: ConsensusConfig
): {
  verdict: "DEFECT" | "CLEAN" | "SLATE" | "ERROR";
  summary: string;
  defects: DefectFinding[];
  wallMs: number;
} {
  const t0 = performance.now();
  if (prescreen.isBlankOrSlate) {
    return {
      verdict: "SLATE",
      summary: `Blank or slate frame detected (std=${prescreen.stdLuma}, edge=${prescreen.edgeMean}).`,
      defects: [
        {
          id: "prescreen-slate",
          tileId: "overview",
          region: "FULL",
          clock: "full",
          bbox: { x: 0, y: 0, w: prescreen.width, h: prescreen.height },
          type: "slate_blank",
          severity: "high",
          confidence: 0.96,
          evidence: `Near-zero variance (std=${prescreen.stdLuma}) and edge activity (${prescreen.edgeMean}).`,
          source: "pixel_math",
        },
      ],
      wallMs: Number((performance.now() - t0).toFixed(2)),
    };
  }

  const allErrors =
    tileResults.length > 0 && tileResults.every((t) => t.status === "ERROR");
  if (allErrors && topology.suspectRegions.length === 0 && exposure.nonTextHotspots.length === 0) {
    return {
      verdict: "ERROR",
      summary: `All ${tileResults.length} tile calls failed.`,
      defects: [],
      wallMs: Number((performance.now() - t0).toFixed(2)),
    };
  }

  const rawFindings: DefectFinding[] = [];

  // 1. VLM per-tile findings
  for (const t of tileResults) {
    for (const f of t.findings) {
      if (f.confidence >= consCfg.minConfidence) {
        rawFindings.push({ ...f, source: "vlm_tile" });
      }
    }
  }

  // 2. Zero-LLM topology math findings (closed loops, folds, aspect outliers)
  if (consCfg.includePixelSignals && topoCfg.enabled) {
    topology.suspectRegions.forEach((s, i) => {
      if (s.score < topoCfg.minScoreForFinding) return;
      rawFindings.push({
        id: `topo-${i + 1}`,
        tileId: `topology_${i + 1}`,
        region: "TOPOLOGY",
        clock: s.clock,
        bbox: s.bbox,
        type: s.anomalyType,
        severity: s.score >= 0.72 ? "high" : s.score >= 0.56 ? "medium" : "low",
        confidence: Number(Math.min(0.95, s.score).toFixed(2)),
        evidence: `${s.anomalyType}: ${s.detail}`,
        source: "pixel_math",
      });
    });
  }

  // 3. Text-masked exposure/glare math findings
  if (consCfg.includePixelSignals && expCfg.enabled) {
    exposure.nonTextHotspots.forEach((h, i) => {
      if (h.score < expCfg.minScoreForFinding) return;
      rawFindings.push({
        id: `exp-${i + 1}`,
        tileId: `exposure_${i + 1}`,
        region: "EXPOSURE",
        clock: h.clock,
        bbox: h.bbox,
        type: "glare_exposure",
        severity: h.kind === "blowout" || h.peakLuma >= 0.9 ? "high" : "medium",
        confidence: Number(Math.min(0.94, h.score).toFixed(2)),
        evidence: `non-text ${h.kind} peak=${h.peakLuma} jump=${h.contrastJump} area=${h.areaPct}% (textMasked=${exposure.maskedTextAreaPct}%)`,
        source: "pixel_math",
      });
    });
  }

  // 4. Stitched A/B counterfactual VLM spot-the-difference verdict
  if (counterfactual && counterfactual.ran && counterfactual.verdict === "DIFFERENCE" && counterfactual.difference) {
    rawFindings.push({
      id: "cf-1",
      tileId: "counterfactual_ab",
      region: "A_VS_B",
      clock: counterfactual.suspectClock,
      bbox: counterfactual.suspectBox,
      type: "geometry_anomaly",
      severity: "high",
      confidence: 0.78,
      evidence: `A/B vs peer: ${counterfactual.difference}`,
      source: "vlm_counterfactual",
    });
  }

  rawFindings.sort(
    (a, b) => SEV_RANK[b.severity] - SEV_RANK[a.severity] || b.confidence - a.confidence
  );

  const merged: DefectFinding[] = [];
  for (const f of rawFindings) {
    const dup = merged.find(
      (m) => m.type === f.type && boxIoU(m.bbox, f.bbox) >= consCfg.dedupIoU
    );
    if (dup) {
      dup.confidence = Number(Math.min(0.99, Math.max(dup.confidence, f.confidence) + 0.05).toFixed(2));
      continue;
    }
    merged.push({ ...f });
    if (merged.length >= consCfg.maxFindings) break;
  }

  const verdict = merged.length > 0 ? "DEFECT" : "CLEAN";
  const summary =
    verdict === "CLEAN"
      ? `CLEAN across ${tileResults.length} tile(s) (${tileResults.filter((t) => t.status === "SKIPPED").length} smooth skipped, textMasked=${exposure.maskedTextAreaPct}%).`
      : `${merged.length} finding(s) [${merged.map((m) => `${m.type}@${m.clock}(${m.source})`).join(", ")}].`;

  return {
    verdict,
    summary,
    defects: merged,
    wallMs: Number((performance.now() - t0).toFixed(2)),
  };
}
