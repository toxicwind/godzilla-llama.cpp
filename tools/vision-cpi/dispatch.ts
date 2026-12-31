/**
 * Concurrency-bounded parallel VLM tile dispatcher with timeout, AbortSignal
 * cancellation, optional fallback backend routing, and per-tile telemetry.
 */
import { readFileSync } from "node:fs";
import type {
  BackendConfig,
  LensName,
  PrescreenResult,
  TileResult,
  TileSpec,
} from "./schema.ts";
import { clockFromPoint } from "./schema.ts";
import { composeLensPrompt, parseLensOutput } from "./lenses.ts";

async function callSingleEndpoint(
  baseUrl: string,
  model: string,
  apiKey: string | undefined,
  imgPath: string,
  prompt: string,
  temperature: number,
  maxTokens: number,
  timeoutMs: number,
  signal?: AbortSignal
): Promise<{
  text: string;
  promptTokens: number;
  completionTokens: number;
  backend: string;
}> {
  const b64 = readFileSync(imgPath).toString("base64");
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(new Error(`timeout after ${timeoutMs}ms`)), timeoutMs);
  const onParentAbort = () => ctrl.abort(signal?.reason ?? new Error("aborted"));
  signal?.addEventListener("abort", onParentAbort, { once: true });

  try {
    const headers: Record<string, string> = { "Content-Type": "application/json" };
    if (apiKey) headers.Authorization = `Bearer ${apiKey}`;

    const res = await fetch(`${baseUrl}/chat/completions`, {
      method: "POST",
      headers,
      signal: ctrl.signal,
      body: JSON.stringify({
        model,
        temperature,
        max_tokens: maxTokens,
        messages: [
          {
            role: "user",
            content: [
              { type: "image_url", image_url: { url: `data:image/png;base64,${b64}` } },
              { type: "text", text: prompt },
            ],
          },
        ],
      }),
    });

    if (!res.ok) {
      const body = await res.text().catch(() => "");
      throw new Error(`HTTP ${res.status}: ${body.slice(0, 180)}`);
    }

    const j = (await res.json()) as {
      choices?: Array<{ message?: { content?: string } }>;
      usage?: { prompt_tokens?: number; completion_tokens?: number };
    };
    return {
      text: (j.choices?.[0]?.message?.content ?? "").trim(),
      promptTokens: j.usage?.prompt_tokens ?? 0,
      completionTokens: j.usage?.completion_tokens ?? 0,
      backend: baseUrl,
    };
  } finally {
    clearTimeout(timer);
    signal?.removeEventListener("abort", onParentAbort);
  }
}

export async function dispatchTiles(
  tiles: TileSpec[],
  prescreen: PrescreenResult,
  backend: BackendConfig,
  lenses: LensName[],
  opts: {
    focus?: string;
    concurrency: number;
    maxTokensPerTile: number;
    temperature: number;
    signal?: AbortSignal;
  }
): Promise<{ results: TileResult[]; wallMs: number }> {
  const t0 = performance.now();
  const results: TileResult[] = new Array(tiles.length);
  let cursor = 0;

  async function worker() {
    while (true) {
      const idx = cursor++;
      if (idx >= tiles.length) return;
      const tile = tiles[idx];
      const cx = tile.bbox.x + tile.bbox.w / 2;
      const cy = tile.bbox.y + tile.bbox.h / 2;
      const clock =
        tile.strategy === "overview"
          ? "full"
          : clockFromPoint(prescreen.width / 2, prescreen.height / 2, cx, cy);

      if (tile.skipped) {
        results[idx] = {
          id: tile.id,
          strategy: tile.strategy,
          bbox: tile.bbox,
          clock,
          status: "SKIPPED",
          latencyMs: 0,
          promptTokens: 0,
          completionTokens: 0,
          backend: "prescreen_skip",
          findings: [],
          rawText: "",
        };
        continue;
      }

      const prompt = composeLensPrompt(tile.id, clock, lenses, opts.focus);
      const tileStart = performance.now();

      try {
        const res = await callSingleEndpoint(
          backend.baseUrl,
          backend.model,
          backend.apiKey,
          tile.path,
          prompt,
          opts.temperature,
          opts.maxTokensPerTile,
          backend.timeoutMs,
          opts.signal
        );
        const parsed = parseLensOutput(res.text, tile.id, tile.bbox, clock);
        results[idx] = {
          id: tile.id,
          strategy: tile.strategy,
          bbox: tile.bbox,
          clock,
          status: parsed.status,
          latencyMs: Number((performance.now() - tileStart).toFixed(2)),
          promptTokens: res.promptTokens,
          completionTokens: res.completionTokens,
          backend: res.backend,
          findings: parsed.findings,
          rawText: res.text,
        };
      } catch (primaryErr) {
        if (backend.fallbackBaseUrl) {
          try {
            const fb = await callSingleEndpoint(
              backend.fallbackBaseUrl,
              backend.fallbackModel || backend.model,
              backend.apiKey,
              tile.path,
              prompt,
              opts.temperature,
              opts.maxTokensPerTile,
              backend.timeoutMs,
              opts.signal
            );
            const parsed = parseLensOutput(fb.text, tile.id, tile.bbox, clock);
            results[idx] = {
              id: tile.id,
              strategy: tile.strategy,
              bbox: tile.bbox,
              clock,
              status: parsed.status,
              latencyMs: Number((performance.now() - tileStart).toFixed(2)),
              promptTokens: fb.promptTokens,
              completionTokens: fb.completionTokens,
              backend: `${fb.backend} (fallback)`,
              findings: parsed.findings,
              rawText: fb.text,
            };
            continue;
          } catch {
            // report primary error below
          }
        }
        results[idx] = {
          id: tile.id,
          strategy: tile.strategy,
          bbox: tile.bbox,
          clock,
          status: "ERROR",
          latencyMs: Number((performance.now() - tileStart).toFixed(2)),
          promptTokens: 0,
          completionTokens: 0,
          backend: backend.baseUrl,
          findings: [],
          rawText: "",
          error: String((primaryErr as Error).message ?? primaryErr),
        };
      }
    }
  }

  const workers = Array.from(
    { length: Math.min(opts.concurrency, Math.max(1, tiles.length)) },
    () => worker()
  );
  await Promise.all(workers);

  return {
    results,
    wallMs: Number((performance.now() - t0).toFixed(2)),
  };
}
