# godzilla-llama.cpp

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![CUDA: sm_86](https://img.shields.io/badge/CUDA-sm__86%20RTX%203090-76B900.svg)](#verified-benchmarks-same-box-rtx-3090-sm_86)
[![Branch: godzilla](https://img.shields.io/badge/branch-godzilla-00f0ff.svg)](https://github.com/toxicwind/godzilla-llama.cpp)
[![Live Lab](https://img.shields.io/badge/live-godzillallama.effusionlabs.com-ffb533.svg)](https://godzillallama.effusionlabs.com/)

**RTX 3090 (`sm_86`) CUDA optimization & unified multimodal fork of `llama.cpp`.**

Live telemetry & interactive lab: [https://godzillallama.effusionlabs.com/](https://godzillallama.effusionlabs.com/)

`godzilla-llama.cpp` consolidates custom `sm_86` CUDA decode/prefill kernels, device-resident speculative decoding buffers (`LLAMA_DFLASH_DEV`), and multimodal projector parity into one auditable Linux CUDA build tuned for RTX 3090 (24 GB GDDR6X) + AMD Ryzen Zen 4.

## Verified Benchmarks (Same-Box RTX 3090 `sm_86`)

All figures are measured on hardware with matched prompts and draft acceptance (`332 / 340`, `0.9765`). No extrapolated or projected numbers are mixed into headline claims.

| Build / Commit | Workload | Measured | Delta vs Baseline |
| :--- | :--- | :--- | :--- |
| **Wave 4 `331c3fa00`** (`LLAMA_DFLASH_DEV=1`) | `t0.0` `code_ts_sse` decode | **261.07 tok/s** | **+10.88 tok/s** vs stock `DEV=1` (`250.19`), **+73.52 tok/s** vs `cb5bf255a` (`187.55`)* |
| Wave 3 `4573c9e6f` | `t0.0` `code_ts_sse` decode | `256.04 tok/s` | +5.85 tok/s vs stock `DEV=1` |
| Stock `3bc57e8` (`DEV=1`) | `t0.0` `code_ts_sse` decode | `250.19 tok/s` | Control baseline (`DEV=1`) |
| Stock `3bc57e8` (`DEV=0`) | `t0.0` `code_ts_sse` decode | `233.98 tok/s` | Control baseline (`DEV=0`) |
| **Wave 4 `331c3fa00`** | `med_2k_chat_cpp` prefill | **1,142.93 tok/s** | **+70.40 tok/s** vs Wave 3 (`1,072.53`) |
| **Wave 4 `331c3fa00`** | `long_3k5_server_cpp` prefill | **1,268.69 tok/s** | **+89.01 tok/s** vs Wave 3 (`1,179.68`) |

*Footnote: Dec 28 baseline `cb5bf255a` records `187.55 tok/s` in the GPU profile run (an earlier pre-mmq-few log recorded `186.58 tok/s`). Both are strictly superseded by Wave 4 `331c3fa00` (`261.07 tok/s`).*

### Live Multi-Slot Check (Dec 31, 2026, `:25383` `build-cuda`, `--parallel 4`, `draft-dflash2`)

| Prompt | `pred_n` | Decode (`tok/s`) | Prefill (`tok/s`) | Draft Acceptance | Wall (`ms`) |
| :--- | ---: | ---: | ---: | :--- | ---: |
| `code_ts_sse` (cold wake) | 128 | 102.50 | 683.64 | 92/217 (42.4%) | 5,310.8 |
| `repeat_code_edit` (warm) | 160 | **195.15** | 630.35 | 130/202 (64.4%) | 964.3 |
| `short_json` (warm) | 64 | **250.65** | 407.98 | 54/63 (**85.7%**) | 377.4 |

### Key Wave 4 Changes
- **`LLAMA_DFLASH_DEV` (default ON, `LLAMA_DFLASH_DEV=0` kill switch):** Keeps DFlash `layer_inp_dev` and `h_nextn_dev` buffers device-resident with zero-alloc encode bypass.
- **`rms_norm_f32_vec` (`float4`) & non-FTZ IEEE-754 `godzilla_argmax_f32_rows`:** Cuts big DtoH (`>= 1 MB`) from `375.69 MB` down to `0.00 MB`.
- **Merged Wave 5 (`f9725ead0`):** `LLAMA_DFLASH_PIN_INP` pins `res->t_inp_embd` to the GPU backend (kill switch `=0`), plus optional `GGML_CUDA_WHT_W8A8` (`OFF` by default).

## Multimodal & `MiniCPM-o-5_5` Support

- **Merged in `godzilla` (`cfbbdb423`):** Includes `MiniCPM-o-5_5` `gguf-py`, conversion/docs, and the `minicpmo5` `mtmd` alias.
- **Dec 31 live `chaos-bench.ts` (`:25391` `MiniCPM-V-4.6`, `tools/vision-cpi/bench-v46.json`):** `33` calls, `0` errors, `967.4 ms` avg (`724.3 ms` run 1), `631` avg prompt tokens, `ch01Defects=0/8`, `ch00FalseAlarms=0/8`, `A === B` decoy `HALLUCINATED_DIFF` (`docs/benchmarks/shin-live-2026-12-31.md`).
- **Full 33-call `chaos-bench.ts` (`2026-12-31`, `:25391` `MiniCPM-V-4.6`):** `970.1 ms` avg latency, `631` avg prompt tokens, `0` errors, `ch01.png` `0 / 8` defects, `ch00.png` `0 / 8` false alarms, `A === B` decoy `HALLUCINATED_DIFF` ([full report](docs/benchmarks/vision-cpi-chaos-2026-12-31.md)).
- **Verified `MiniCPM-V-4.7-1B` (`Q8_0` + `4x` `mmproj`):** SHA256 verified on disk (`model-hub` schema v3, `gguf_ok=41`, `gguf_bad=0`, `8.0 ms` warm scan across 65 files / 144.83 GB).
- **16x spatial compression plateau (measured):** `448px` (`88 tok`, `914.7 ms`), `672px` (`353 tok`, `1,125.8 ms`), `896px` (`353 tok`, `1,096.3 ms`), `980px` (`353 tok`, `1,099.2 ms`).

## Quickstart (Linux CUDA, `sm_86`)

```bash
cmake -B build-cuda -G Ninja \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DGGML_CUDA_F16=ON \
  -DGGML_CUDA_FA=ON \
  -DGGML_CUDA_GRAPHS=ON \
  -DGGML_NATIVE=ON \
  -DGGML_CPU_ALL_VARIANTS=ON \
  -DCMAKE_C_COMPILER_LAUNCHER=ccache \
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
  -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache

cmake --build build-cuda --config Release -j "$(nproc)"
```

Run with device-resident DFlash enabled (default ON; set `LLAMA_DFLASH_DEV=0` to disable for A/B checks):

```bash
LLAMA_DFLASH_DEV=1 ./build-cuda/bin/llama-server \
  -m /path/to/model.gguf \
  -ctk q2_0 -ctv q2_0 \
  -ngl 99
```

## Caveats & Honest Notes
- Headline numbers are tuned for **RTX 3090 (`sm_86`)** and Zen 4 (`AVX-512`); other architectures should adjust `-DCMAKE_CUDA_ARCHITECTURES` and re-benchmark locally.
- Live benchmark methodology, interactive telemetry modules, and hardware notes are published at [https://godzillallama.effusionlabs.com/](https://godzillallama.effusionlabs.com/).

## Roadmap

- [x] **GOJIRA** (`v22` baseline, 33 `mtmd` drivers)
- [x] **SHIN** (Wave 4 `LLAMA_DFLASH_DEV` `261.07 tok/s`, Wave 5 `LLAMA_DFLASH_PIN_INP`, `MiniCPM-o-5_5`, `Q2_0` traits, `vision-cpi`, `0` doc-lies)
- [ ] **GHIDORAH** (`beellama v0.5.3`, `llamAmpere VISDYN` + `moe-cache`, `ik_llama.cpp fcp/`)
- [ ] **BIOLLANTE** (`NariQ TRL1..6` and audio/speech polish)
- [ ] **DESTOROYAH** (`LuckySpec` mode=10 and `VisCache` fusion)
- [ ] **MINUS-ONE** (minimal battle-tested public 1.0 preset)
