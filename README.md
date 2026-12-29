# godzilla-llama.cpp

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

### Key Wave 4 Changes
- **`LLAMA_DFLASH_DEV` (default ON, `LLAMA_DFLASH_DEV=0` kill switch):** Keeps DFlash `layer_inp_dev` and `h_nextn_dev` buffers device-resident with zero-alloc encode bypass.
- **`rms_norm_f32_vec` (`float4`) & non-FTZ IEEE-754 `godzilla_argmax_f32_rows`:** Cuts big DtoH (`>= 1 MB`) from `375.69 MB` down to `0.00 MB`.
- **Known Wave 5 target:** `res->t_inp_embd` still lands on `CUDA_Host` in `ggml_backend_sched` (`~12.2 ms` planned recovery by pinning directly to `CUDA0`).

## Multimodal & `MiniCPM-o-5_5` Support

- **`staging/godzilla-o55-cherrypick`:** Adds `MiniCPM-o-5_5` support and the `minicpmo5` alias fix.
- **Counterfactual `DIFFERENCE` calibration:** Resolves prior `MiniCPM-V-4.6` rubber-stamp blindness across verified checks (`ch01.png` `DEFECT / DIFFERENCE` in `1,535 ms`, `ch00.png` `CLEAN`, and `A === B` decoy returning `NONE` in `1,191 ms`).
- **16x spatial compression plateau (measured):** `448px` (`88 tok`, `914.7 ms`), `672px` (`353 tok`, `1,125.8 ms`), `896px` (`353 tok`, `1,096.3 ms`), `980px` (`353 tok`, `1,099.2 ms`).

## Quick Start (Linux CUDA, `sm_86`)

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
