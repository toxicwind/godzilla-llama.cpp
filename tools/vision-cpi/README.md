# godzilla-llama.cpp: vision-cpi

Canonical owner of the modular, domain-agnostic, speed-first visual QA pipeline used by `vision-kit-mcp` (`:25228`, tool `vk_cpi_inspect`) and direct Bun CLI runs.

## Architecture

1. `prescreen.ts`: zero-LLM pixel, luminance, glare, and quadrant edge-energy pre-screener plus blank/slate fast-path.
2. `topology.ts`: zero-LLM connected-component and enclosed-cavity fingerprinting (`scipy.ndimage`) detecting `closed_loop_cavity`, `outlier_aspect`, `high_curvature_fold`, and `isolated_island` with exact bboxes, clock-face labels, and peer z-scores. Gated by edge density so smooth sealed surfaces return zero false positives.
3. `exposure.ts`: horizontal text-band masking (stroke density + transition run-length + chrome-band small-component masking) BEFORE scoring non-text `specular_glare` and `blowout` hotspots.
4. `crop.ts`: pluggable ResVision-style crop strategy (`overview`, `center`, `quadrants`, `hotspots`, `ocr_band`, `caller_boxes`) with IoU deduplication and dynamic token/latency budget controller snapped to empirical MiniCPM-V-4.6 slice buckets.
5. `dispatch.ts`: concurrency-bounded parallel single-image tile dispatcher with timeouts, `AbortSignal` cancellation, and optional fallback backend routing.
6. `counterfactual.ts`: stitches `[A: reference peer | B: flagged suspect]` into a single side-by-side PNG (avoiding `llama-server` multi-image token starvation) and runs a focused spot-the-difference VLM verdict.
7. `consensus.ts`: fuses `pixel_math` (topology + exposure), `vlm_tile`, and `vlm_counterfactual` findings with overlap deduplication and severity/confidence scoring.
8. `index.ts`: public `cpiInspect()` orchestrator and CLI entrypoint.

## Empirical MiniCPM-V-4.6 (:25391) Limits

Measured on live `MiniCPM-V-4_6-Q4_K_M.gguf` + `mmproj-model-f16.gguf` (`-c 4096`):

| Crop Size | Prompt Tokens | Steady Latency | Notes |
| --- | --- | --- | --- |
| 128px - 448px | 83 | ~71 ms | Single-slice plateau; 448px gives max detail per token |
| 672px - 896px | 348 | ~201 ms | Multi-slice plateau; 896px matches 672px token cost |
| 1024px | 517 | ~418 ms | High-detail slice |
| 1344px | 679 | ~363 ms | Max detail slice |

Concurrency sweep (4x 672px patches): `conc=1` 1046ms, `conc=2` 814ms, `conc=4` 687ms (1.52x speedup with clean server slots).

## Presets

- `fast`: overview + center (448/896 buckets), exposure enabled, topology/counterfactual off.
- `balanced` (default): full modular pipeline (prescreen + topology + text-masked exposure + dynamic slice-snapped crops + A/B counterfactual + consensus).
- `deep`: higher-res buckets (up to 1024px), all smooth tiles kept, lower math outlier thresholds.
- `ui_qa`: full-viewport ROI, OCR bottom band, UI layout/overlap/truncation focus.
- `ocr_strict`: high-res OCR slices (896/1024/1344) with OCR + UI layout lenses.

## Usage

```bash
bun test ./cpi.test.ts
bun ./index.ts /path/to/frame.png balanced
bun ./index.ts /path/to/ui.png ui_qa "check header clipping"
```

Via `vision-kit-mcp` (`http://127.0.0.1:25228/mcp`): tool `vk_cpi_inspect` is a thin adapter (`vision-kit/src/modes/cpi-adapter.ts`) delegating directly to this directory.

## Ownership

- Canonical implementation: `/home/toxic/pens/llama/product/godzilla-llama.cpp/tools/vision-cpi/`
- Thin MCP adapter: `/home/toxic/pens/crypt/product/recon/vision-kit/src/modes/cpi-adapter.ts`
- Default backend: `http://127.0.0.1:25391/v1` (`MiniCPM-V-4_6-Q4_K_M.gguf`)
- Note: MiniCPM-V-4.6 has a known recall ceiling on subtle single-tile geometry anomalies; deterministic `pixel_math` (topology + text-masked exposure) and `vlm_counterfactual` A/B stitching mitigate this while keeping latency low. Override `config.backend` to route stronger VLMs (e.g., Qwen3.5-9B) through the identical pipeline.
