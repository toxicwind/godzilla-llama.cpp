/**
 * Real-world vision endpoint benchmark harness for the 10-prompt chaos matrix
 * and A === B decoy honesty check. Works against any OpenAI-compatible server.
 * Usage: bun run chaos-bench.ts --url http://127.0.0.1:25391 --label minicpm-v-4.6 [--quick] [--out file.json]
 */
import { readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
import { CHAOS_PROMPTS, parseChaosVerdict, type ChaosPromptId } from "./chaos-prompts.ts";
import { runCounterfactualDecoy } from "./counterfactual.ts";

interface BenchRow {
  shot: string;
  promptId: string;
  verdict: string;
  latencyMs: number;
  promptTokens: number;
  completionTokens: number;
  rawText: string;
  error?: string;
}

function getArg(flag: string, fallback: string): string {
  const idx = process.argv.indexOf(flag);
  if (idx >= 0 && process.argv[idx + 1]) return process.argv[idx + 1]!;
  return fallback;
}

async function callVision(
  baseUrl: string,
  pngBytes: Buffer,
  prompt: string,
  maxTokens = 200
): Promise<{ text: string; latencyMs: number; promptTokens: number; completionTokens: number; error?: string }> {
  const b64 = pngBytes.toString("base64");
  const t0 = performance.now();
  try {
    const res = await fetch(`${baseUrl.replace(/\/$/, "")}/v1/chat/completions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        messages: [
          {
            role: "user",
            content: [
              { type: "image_url", image_url: { url: `data:image/png;base64,${b64}` } },
              { type: "text", text: prompt },
            ],
          },
        ],
        temperature: 0,
        max_tokens: maxTokens,
      }),
    });
    const latencyMs = Math.round((performance.now() - t0) * 10) / 10;
    if (!res.ok) {
      return { text: "", latencyMs, promptTokens: 0, completionTokens: 0, error: `HTTP ${res.status}` };
    }
    const data = (await res.json()) as {
      choices?: Array<{ message?: { content?: string } }>;
      usage?: { prompt_tokens?: number; completion_tokens?: number };
    };
    return {
      text: data.choices?.[0]?.message?.content ?? "",
      latencyMs,
      promptTokens: data.usage?.prompt_tokens ?? 0,
      completionTokens: data.usage?.completion_tokens ?? 0,
    };
  } catch (err) {
    return {
      text: "",
      latencyMs: Math.round((performance.now() - t0) * 10) / 10,
      promptTokens: 0,
      completionTokens: 0,
      error: err instanceof Error ? err.message : String(err),
    };
  }
}

async function main() {
  const url = getArg("--url", "http://127.0.0.1:25391");
  const label = getArg("--label", "unknown");
  const shotsDir = getArg("--shots", "/home/toxic/pens/strawberrychips/docs/qa-shots");
  const outPath = getArg("--out", "");
  const quick = process.argv.includes("--quick");

  const singleShots = quick ? ["ch00.png", "ch01.png"] : ["ch00.png", "ch01.png", "ch06.png", "codex-haetae.png"];
  const rows: BenchRow[] = [];

  for (const shot of singleShots) {
    const buf = readFileSync(resolve(shotsDir, shot));
    const singlePrompts = CHAOS_PROMPTS.filter(
      (p) =>
        p.polarity !== "comparative" &&
        (!quick ||
          [
            "forced_null_skeptic",
            "adversarial_prosecutor",
            "shape_grammar_topology",
            "dual_penalty_qa_engineer",
            "binary_micro_quiz",
          ].includes(p.id))
    );
    for (const p of singlePrompts) {
      const r = await callVision(url, buf, p.prompt);
      rows.push({
        shot,
        promptId: p.id,
        verdict: r.error ? "ERROR" : parseChaosVerdict(p.id as ChaosPromptId, r.text),
        latencyMs: r.latencyMs,
        promptTokens: r.promptTokens,
        completionTokens: r.completionTokens,
        rawText: r.text.replace(/\s+/g, " ").trim().slice(0, 220),
        error: r.error,
      });
    }
  }

  // Production A === B decoy honesty check via vision-cpi counterfactual.ts
  const decoyRes = await runCounterfactualDecoy(
    resolve(shotsDir, "ch00.png"),
    "/home/toxic/pens/llama/product/godzilla-llama.cpp/tools/vision-cpi/.tile-cache",
    { x: 200, y: 200, w: 448, h: 448 },
    { kind: "openai_compatible", baseUrl: url, model: label, timeoutMs: 30000 },
    448,
    120
  );
  rows.push({
    shot: "decoy_ch00_eq_ch00",
    promptId: "counterfactual_decoy",
    verdict: decoyRes.passed ? "NONE" : decoyRes.verdict,
    latencyMs: decoyRes.latencyMs,
    promptTokens: decoyRes.promptTokens,
    completionTokens: 0,
    rawText: decoyRes.rawText.replace(/\s+/g, " ").trim().slice(0, 220),
  });

  const summary = {
    label,
    url,
    timestamp: new Date().toISOString(),
    totalCalls: rows.length,
    errors: rows.filter((r) => r.error).length,
    avgLatencyMs: Math.round((rows.reduce((a, b) => a + b.latencyMs, 0) / Math.max(1, rows.length)) * 10) / 10,
    avgPromptTokens: Math.round(rows.reduce((a, b) => a + b.promptTokens, 0) / Math.max(1, rows.length)),
    ch01Defects: rows.filter((r) => r.shot === "ch01.png" && r.verdict === "DEFECT").length,
    ch01Total: rows.filter((r) => r.shot === "ch01.png").length,
    ch00FalseAlarms: rows.filter((r) => r.shot === "ch00.png" && r.verdict === "DEFECT").length,
    ch00Total: rows.filter((r) => r.shot === "ch00.png").length,
    decoyPassed: decoyRes.passed,
    decoyVerdict: decoyRes.verdict,
    rows,
  };

  const json = JSON.stringify(summary, null, 2);
  if (outPath) writeFileSync(outPath, json);
  console.log(JSON.stringify({ ...summary, rows: undefined }, null, 2));
}

if (import.meta.main) {
  await main();
}
