import { describe, expect, test } from "bun:test";
import { readFileSync, existsSync } from "node:fs";
import { spawnSync } from "node:child_process";

const LIVE_DAEMONS = [
  { name: "glimmer-dflash", url: "http://127.0.0.1:25383" },
  { name: "minicpm-v-4.6", url: "http://127.0.0.1:25391" },
  { name: "qwen3-embedding", url: "http://127.0.0.1:25122" },
  { name: "lupa-reranker", url: "http://127.0.0.1:25381" },
];

describe("SHIN live integration gate", () => {
  test("all 4 live llama daemons report healthy status", async () => {
    for (const d of LIVE_DAEMONS) {
      const res = await fetch(`${d.url}/health`, { signal: AbortSignal.timeout(5000) });
      expect(res.status).toBe(200);
      const body = (await res.json()) as { status?: string };
      expect(body.status).toBe("ok");
    }
  });

  test("glimmer-dflash :25383 advertises model and completes deterministic greedy token", async () => {
    const modelsRes = await fetch("http://127.0.0.1:25383/v1/models", { signal: AbortSignal.timeout(5000) });
    expect(modelsRes.status).toBe(200);
    const modelsJson = (await modelsRes.json()) as { data?: Array<{ id: string }> };
    const ids = (modelsJson.data ?? []).map((m) => m.id);
    expect(ids).toContain("glimmer-dflash");

    const chatRes = await fetch("http://127.0.0.1:25383/v1/chat/completions", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        model: "glimmer-dflash",
        temperature: 0,
        max_tokens: 64,
        chat_template_kwargs: { enable_thinking: false },
        messages: [{ role: "user", content: "Write a 3-line TypeScript function add(a: number, b: number): number that returns a + b." }],
      }),
      signal: AbortSignal.timeout(30000),
    });
    expect(chatRes.status).toBe(200);
    const chatJson = (await chatRes.json()) as {
      choices?: Array<{ message?: { content?: string; reasoning_content?: string } }>;
      timings?: {
        predicted_n?: number;
        predicted_per_second?: number;
        draft_n?: number;
        draft_n_accepted?: number;
      };
    };
    const msg = chatJson.choices?.[0]?.message;
    const text = (msg?.content ?? "") + (msg?.reasoning_content ?? "");
    expect(text.length).toBeGreaterThan(0);
    expect(chatJson.timings?.predicted_n ?? 0).toBeGreaterThan(0);
    expect(chatJson.timings?.predicted_per_second ?? 0).toBeGreaterThan(0);
    expect(chatJson.timings?.draft_n_accepted ?? 0).toBeGreaterThan(0);
  }, 35000);

  test("minicpm-v-4.6 :25391 advertises multimodal capability", async () => {
    const res = await fetch("http://127.0.0.1:25391/v1/models", { signal: AbortSignal.timeout(5000) });
    expect(res.status).toBe(200);
    const json = (await res.json()) as {
      models?: Array<{ capabilities?: string[] }>;
    };
    const caps = json.models?.[0]?.capabilities ?? [];
    expect(caps).toContain("multimodal");
  });

  test("variance-ckpt-eviction CLI flag exists in common/arg.cpp (0 doc-lie)", () => {
    const argCppPath = "/home/toxic/pens/llama/product/godzilla-llama.cpp/common/arg.cpp";
    expect(existsSync(argCppPath)).toBe(true);
    const src = readFileSync(argCppPath, "utf8");
    expect(src).toContain("--ctx-checkpoints-eviction");
    expect(src).toContain("-ctx-ckpt-e");
  });

  test("live llama-server binary exposes draft-dflash2, ngram-map-k4v, and checkpoint eviction flags", () => {
    const bin = "/home/toxic/pens/llama/product/godzilla-llama.cpp/build-cuda/bin/llama-server";
    expect(existsSync(bin)).toBe(true);
    const proc = spawnSync(bin, ["--help"], { encoding: "utf8", timeout: 10000 });
    const out = `${proc.stdout ?? ""}\n${proc.stderr ?? ""}`;
    expect(out).toContain("draft-dflash2");
    expect(out).toContain("ngram-map-k4v");
    expect(out).toContain("--ctx-checkpoints-eviction");
  });

  test("public godzillallama.effusionlabs.com serves 200 and updated godzilla.json", async () => {
    const home = await fetch("https://godzillallama.effusionlabs.com/", { signal: AbortSignal.timeout(10000) });
    expect(home.status).toBe(200);

    const dataRes = await fetch("https://godzillallama.effusionlabs.com/data/godzilla.json", {
      signal: AbortSignal.timeout(10000),
    });
    expect(dataRes.status).toBe(200);
    const raw = await dataRes.text();
    expect(raw).not.toContain("vce-sym probe");
    expect(raw).toContain("common/arg.cpp:1753");
  });

  test("public GitHub repo toxicwind/godzilla-llama.cpp responds 200", async () => {
    const gh = await fetch("https://github.com/toxicwind/godzilla-llama.cpp", {
      signal: AbortSignal.timeout(10000),
    });
    expect(gh.status).toBe(200);
  });

  test("common.cuh exposes GGML_TYPE_Q2_0 traits", () => {
    const p = "/home/toxic/pens/llama/product/godzilla-llama.cpp/ggml/src/ggml-cuda/common.cuh";
    const src = readFileSync(p, "utf8");
    expect(src).toContain("ggml_cuda_type_traits<GGML_TYPE_Q2_0>");
  });
});
