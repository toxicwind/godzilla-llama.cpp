<p align="center">
  <img src="media/godzilla-banner.png" alt="godzilla-llama.cpp RTX 3090 sm_86 CUDA fork" width="100%" />
</p>

# godzilla-llama.cpp

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![CUDA: sm_86](https://img.shields.io/badge/CUDA-sm__86%20RTX%203090-76B900.svg)](#verified-benchmarks-same-box-rtx-3090-sm_86)
[![Branch: godzilla](https://img.shields.io/badge/branch-main-00f0ff.svg)](https://github.com/toxicwind/godzilla-llama.cpp)
[![Live Lab](https://img.shields.io/badge/live-godzillallama.effusionlabs.com-ffb533.svg)](https://godzillallama.effusionlabs.com/)

**RTX 3090 (`sm_86`) CUDA optimization & unified multimodal fork of `llama.cpp`.**

Live telemetry & interactive lab: [https://godzillallama.effusionlabs.com/](https://godzillallama.effusionlabs.com/)

`godzilla-llama.cpp` consolidates custom `sm_86` CUDA decode/prefill kernels, device-resident speculative decoding buffers (`LLAMA_DFLASH_DEV`), and multimodal projector parity into one auditable Linux CUDA build tuned for RTX 3090 (24 GB GDDR6X) + AMD Ryzen Zen 4.

## Verified Benchmarks (Same-Box RTX 3090 `sm_86`)

<p align="center">
  <img src="media/demo-rtx3090-bench.png" alt="RTX 3090 sm_86 decode throughput progression and nsys CUDA launch profile" width="100%" />
</p>

All figures are measured on hardware with matched prompts and draft acceptance (`332 / 340`, `0.9765`). Pre-fix and post-fix baselines are separated explicitly.

| Build / Commit | Workload | Measured | Delta vs Baseline |
| :--- | :--- | :--- | :--- |
| **Wave 4 `331c3fa00`** (`LLAMA_DFLASH_DEV=1`) | `t0.0` `code_ts_sse` decode | **261.07 tok/s** | **+10.88 tok/s** vs stock `DEV=1` (`250.19`), **+73.52 tok/s** vs `cb5bf255a` (`187.55`)* |
| Wave 3 `4573c9e6f` | `t0.0` `code_ts_sse` decode | `256.04 tok/s` | +5.85 tok/s vs stock `DEV=1` |
| Stock `3bc57e8` (`DEV=1`) | `t0.0` `code_ts_sse` decode | `250.19 tok/s` | Control baseline (`DEV=1`) |
| Stock `3bc57e8` (`DEV=0`) | `t0.0` `code_ts_sse` decode | `233.98 tok/s` | Control baseline (`DEV=0`) |
| **Wave 4 `331c3fa00`** | `med_2k_chat_cpp` prefill | **1,142.93 tok/s** | **+70.40 tok/s** vs Wave 3 (`1,072.53`) |
| **Wave 4 `331c3fa00`** | `long_3k5_server_cpp` prefill | **1,268.69 tok/s** | **+89.01 tok/s** vs Wave 3 (`1,179.68`) |

*Pre-fix vs post-fix trace note: Prior Nsight Systems (`nsys`) tracing on **`cb5bf255a` (Dec 28, 2026)** identified **24,405 eager `cudaLaunchKernel` calls (238.99 ms)** vs only **190 `cudaGraphLaunch`**, plus **289.80 MB target-logits D2H copies** (`486.08 MB` total D2H) before `331c3fa00` shipped `LLAMA_DFLASH_DEV` (default ON, cutting big DtoH `>= 1 MB` to `0.00 MB`). Wave 5 (`3b77afbe7`) added `LLAMA_DFLASH_PIN_INP`; no post-`3b77afbe7` `nsys` trace has been captured yet.*

### Live Multi-Slot Check (Dec 31, 2026, `build-cuda`, `--parallel 4`, `draft-dflash2`)

See [docs/benchmarks/shin-live-2026-12-31.md](docs/benchmarks/shin-live-2026-12-31.md).

| Prompt | `pred_n` | Decode (`tok/s`) | Prefill (`tok/s`) | Draft Acceptance | Wall (`ms`) |
| :--- | ---: | ---: | ---: | :--- | ---: |
| `code_ts_sse` (cold wake) | 128 | 102.50 | 683.64 | 92/217 (42.4%) | 5,310.8 |
| `repeat_code_edit` (warm) | 160 | **195.15** | 630.35 | 130/202 (64.4%) | 964.3 |
| `short_json` (warm) | 64 | **250.65** | 407.98 | 54/63 (**85.7%**) | 377.4 |

### Vision Chaos Bench (Dec 31, 2026, `MiniCPM-V-4.6`, 33 calls)

See [docs/benchmarks/vision-cpi-chaos-2026-12-31.md](docs/benchmarks/vision-cpi-chaos-2026-12-31.md): `33` calls, `0` errors, `970.1 ms` avg latency, `0/8` `ch01.png` defects, `0/8` `ch00.png` false alarms, decoy `A === B` flagged `FAIL (HALLUCINATED_DIFF)`.

### Key Kernel & Speculative Changes
- **`LLAMA_DFLASH_DEV` (Wave 4 `331c3fa00`, default ON, `=0` kill switch):** Keeps DFlash `layer_inp_dev` and `h_nextn_dev` buffers device-resident with zero-alloc encode bypass.
- **`rms_norm_f32_vec` (`float4`) & non-FTZ IEEE-754 `godzilla_argmax_f32_rows` (Wave 3 `4573c9e6f`):** Cuts big DtoH (`>= 1 MB`) from `375.69 MB` down to `0.00 MB`.
- **`LLAMA_DFLASH_PIN_INP` (Wave 5 `3b77afbe7`, `=0` kill switch):** Pins `res->t_inp_embd` to the GPU backend, plus optional `GGML_CUDA_WHT_W8A8` (`OFF` by default).


## Architecture

```mermaid
flowchart LR
  P[Prompt / Tokens] --> K[sm_86 CUDA Kernels]
  K --> D[LLAMA_DFLASH_DEV=1]
  D --> G[CUDA Graph Replay]
  G --> I[LLAMA_DFLASH_PIN_INP]
  I --> O[Decoded Output]
```

Deep dives: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | [docs/README.md](docs/README.md)

## Quickstart (Linux CUDA `sm_86`)

```bash
git clone https://github.com/toxicwind/godzilla-llama.cpp.git
cd godzilla-llama.cpp

cmake -B build-cuda -G Ninja \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-cuda --target llama-server -j
```

Serve with DFlash2 speculative decoding:

```bash
./build-cuda/bin/llama-server \
  -m /path/to/target.gguf \
  -md /path/to/draft-dflash.gguf \
  -ngl 999 -ngld 999 -fa on -c 16384 \
  --spec-type draft-dflash2 --spec-draft-n-max 7
```

## Documentation & Repo Layout

- **[docs/README.md](docs/README.md)** - Full documentation index
- **[docs/architecture/GODZILLA_KING.md](docs/architecture/GODZILLA_KING.md)** - Fork mission & build policy
- **[docs/architecture/GODZILLA_LEDGER.md](docs/architecture/GODZILLA_LEDGER.md)** - Single source of truth (SSOT) for Tier 1 features
- **[docs/autopsies/BEEL_V040_REMOVAL_AUTOPSY.md](docs/autopsies/BEEL_V040_REMOVAL_AUTOPSY.md)** - Upstream removal autopsy (`beellama v0.4.0`/`v0.5.2`)
- **[docs/benchmarks/](docs/README.md#benchmarks-docsbenchmarks)** - Same-box RTX 3090 & vision chaos benchmark reports
- **[tools/shin-live-gate.test.ts](tools/shin-live-gate.test.ts)** - Live SSE, draft acceptance, and CLI verification gate

## Roadmap
- Capture post-Wave 5 (`3b77afbe7`+) `nsys` trace to verify remaining eager CUDA launches vs graph launches.
- Benchmark `MiniCPM-V-4.7-1B` (`Q8_0` + `mmproj-model-f16-4x`) and queued MoE roster (`Qwen3-30B-A3B`).
- Track upstream `ik_llama.cpp` (`621fadbc2`) and `ninfer-3090` (`c00383c35d`) selectively via isolated A/B benchmarks.
- Complete `tools/mtmd` port evaluations for `cohere-asr-v2`, `fish-rt-a`, and `reverb`.

## Contributing & License

See [CONTRIBUTING.md](CONTRIBUTING.md), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), and [SECURITY.md](SECURITY.md). Licensed under the [MIT License](LICENSE).
