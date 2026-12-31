/**
 * Canonical owner entrypoint for godzilla-llama.cpp modular CPI vision inspection.
 * Imported by vision-kit-mcp (:25228) as a thin adapter and runnable directly via CLI.
 */
import { existsSync } from "node:fs";
import type {
  CounterfactualResult,
  InspectInput,
  InspectResult,
  PresetName,
} from "./schema.ts";
import { PRESETS, resolveConfig } from "./schema.ts";
import { runPrescreen } from "./prescreen.ts";
import { runTopology } from "./topology.ts";
import { runExposure } from "./exposure.ts";
import { buildCrops, computeRoiBox } from "./crop.ts";
import { dispatchTiles } from "./dispatch.ts";
import { runCounterfactual } from "./counterfactual.ts";
import { buildConsensus } from "./consensus.ts";

export * from "./schema.ts";
export { runPrescreen } from "./prescreen.ts";
export { runTopology } from "./topology.ts";
export { runExposure } from "./exposure.ts";
export { buildCrops, computeRoiBox } from "./crop.ts";
export { composeLensPrompt, parseLensOutput } from "./lenses.ts";
export { dispatchTiles } from "./dispatch.ts";
export { runCounterfactual, pickReferencePeerBox } from "./counterfactual.ts";
export { buildConsensus } from "./consensus.ts";

export async function cpiInspect(input: InspectInput): Promise<InspectResult> {
  const totalStart = performance.now();
  if (!input.file || !existsSync(input.file)) {
    throw new Error(`cpiInspect: file not found: ${input.file}`);
  }

  const cfg = resolveConfig(input);
  const prescreen = runPrescreen(input.file, cfg.prescreen);
  const roiBox = computeRoiBox(prescreen.width, prescreen.height, cfg.crops.roiFraction);

  if (prescreen.isBlankOrSlate) {
    const emptyTopo = { roiEdgeMean: 0, componentCount: 0, holeCountTotal: 0, gatedSmooth: true, suspectRegions: [], wallMs: 0 };
    const emptyExp = { maskedTextAreaPct: 0, unmaskedClippedPct: 0, nonTextHotspots: [], wallMs: 0 };
    const cons = buildConsensus([], prescreen, emptyTopo, emptyExp, null, cfg.topology, cfg.exposure, cfg.consensus);
    return {
      ok: true,
      file: input.file,
      verdict: cons.verdict,
      summary: cons.summary,
      defects: cons.defects,
      prescreen,
      topology: emptyTopo,
      exposure: emptyExp,
      counterfactual: null,
      tiles: [],
      timingMs: {
        prescreen: prescreen.wallMs,
        topology: 0,
        exposure: 0,
        crop: 0,
        dispatch: 0,
        counterfactual: 0,
        consensus: cons.wallMs,
        total: Number((performance.now() - totalStart).toFixed(2)),
      },
      configUsed: {
        preset: cfg.preset,
        backend: cfg.backend.baseUrl,
        lenses: cfg.lenses,
        strategies: cfg.crops.strategies,
        concurrency: cfg.concurrency,
        tilesDispatched: 0,
        tilesSkipped: 0,
        sliceBuckets: cfg.budget.sliceBuckets,
        totalPromptTokens: 0,
        totalCompletionTokens: 0,
      },
    };
  }

  // Zero-LLM deterministic math stages
  const topology = runTopology(input.file, roiBox, prescreen.width, prescreen.height, cfg.topology);
  const exposure = runExposure(input.file, prescreen.width, prescreen.height, cfg.exposure);

  const bundle = buildCrops(
    input.file,
    prescreen,
    cfg.crops,
    cfg.prescreen,
    cfg.budget,
    topology.suspectRegions
  );

  try {
    const dispatched = await dispatchTiles(
      bundle.tiles,
      prescreen,
      cfg.backend,
      cfg.lenses,
      {
        focus: cfg.focus,
        concurrency: cfg.concurrency,
        maxTokensPerTile: cfg.maxTokensPerTile,
        temperature: cfg.temperature,
        signal: input.signal,
      }
    );

    const anyVlmDefect = dispatched.results.some((r) => r.status === "DEFECT");
    let counterfactual: CounterfactualResult | null = null;

    // Select top math-flagged suspect (topology first, then non-text exposure) for single-image A/B counterfactual
    const topTopo = topology.suspectRegions[0];
    const topExp = exposure.nonTextHotspots[0];
    const cfTarget = topTopo
      ? { box: topTopo.bbox, label: topTopo.anomalyType, clock: topTopo.clock }
      : topExp
        ? { box: topExp.bbox, label: topExp.kind, clock: topExp.clock }
        : null;

    if (
      cfg.counterfactual.enabled &&
      cfTarget &&
      (cfg.counterfactual.runOnCleanVlm || !anyVlmDefect)
    ) {
      counterfactual = await runCounterfactual(
        input.file,
        bundle.runDir,
        cfTarget.box,
        cfTarget.label,
        cfTarget.clock,
        roiBox,
        prescreen.width,
        prescreen.height,
        cfg.backend,
        cfg.counterfactual,
        input.signal
      );
    }

    const cons = buildConsensus(
      dispatched.results,
      prescreen,
      topology,
      exposure,
      counterfactual,
      cfg.topology,
      cfg.exposure,
      cfg.consensus
    );

    const tilesSkipped = dispatched.results.filter((t) => t.status === "SKIPPED").length;
    const totalPromptTokens =
      dispatched.results.reduce((s, t) => s + t.promptTokens, 0) +
      (counterfactual?.promptTokens ?? 0);
    const totalCompletionTokens =
      dispatched.results.reduce((s, t) => s + t.completionTokens, 0) +
      (counterfactual?.completionTokens ?? 0);

    return {
      ok: cons.verdict !== "ERROR",
      file: input.file,
      verdict: cons.verdict,
      summary: cons.summary,
      defects: cons.defects,
      prescreen,
      topology,
      exposure,
      counterfactual,
      tiles: dispatched.results.map((t) => ({
        id: t.id,
        strategy: t.strategy,
        bbox: t.bbox,
        clock: t.clock,
        status: t.status,
        latencyMs: t.latencyMs,
        promptTokens: t.promptTokens,
        completionTokens: t.completionTokens,
        skipReason: t.skipReason,
        error: t.error,
      })),
      timingMs: {
        prescreen: prescreen.wallMs,
        topology: topology.wallMs,
        exposure: exposure.wallMs,
        crop: bundle.wallMs,
        dispatch: dispatched.wallMs,
        counterfactual: counterfactual?.latencyMs ?? 0,
        consensus: cons.wallMs,
        total: Number((performance.now() - totalStart).toFixed(2)),
      },
      configUsed: {
        preset: cfg.preset,
        backend: cfg.backend.baseUrl,
        lenses: cfg.lenses,
        strategies: cfg.crops.strategies,
        concurrency: cfg.concurrency,
        tilesDispatched: dispatched.results.length - tilesSkipped,
        tilesSkipped,
        sliceBuckets: cfg.budget.sliceBuckets,
        totalPromptTokens,
        totalCompletionTokens,
      },
    };
  } finally {
    bundle.cleanup();
  }
}

if (import.meta.main) {
  const args = process.argv.slice(2);
  const file = args[0];
  if (!file) {
    console.error("Usage: bun tools/vision-cpi/index.ts <image-path> [preset] [focus]");
    console.error(`Presets: ${Object.keys(PRESETS).join(", ")}`);
    process.exit(1);
  }
  const preset = (args[1] as PresetName | undefined) || "balanced";
  const focus = args.slice(2).join(" ") || undefined;
  const res = await cpiInspect({ file, preset, focus });
  console.log(JSON.stringify(res, null, 2));
}
