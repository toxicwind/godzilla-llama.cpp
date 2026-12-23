# GODZILLA
### ONE ENGINE. EVERY FORK.

[![License](https://img.shields.io/github/license/toxicwind/godzilla-llama.cpp)](LICENSE)
[![CI](https://github.com/toxicwind/godzilla-llama.cpp/actions/workflows/readme-lint.yml/badge.svg?branch=godzilla)](https://github.com/toxicwind/godzilla-llama.cpp/actions/workflows/readme-lint.yml)
[![Default Branch](https://img.shields.io/badge/branch-godzilla-blue)](https://github.com/toxicwind/godzilla-llama.cpp/tree/godzilla)

**godzilla-llama.cpp** is a unified multimodal, 24 GB VRAM survival, and auditable union fork of `llama.cpp`, tuned for Linux CUDA on RTX 3090 (`sm_86`) and AMD Ryzen Zen 4. Instead of juggling separate binaries for vision/audio projectors, KV cache quantization, speculative decoding, and upstream experiments, Godzilla consolidates them into one build with honest benchmarks, documented regressions, and reproducible CPU proofs.

Public hub (planned, not yet live): [https://godzillallama.effusionlabs.com](https://godzillallama.effusionlabs.com)

---

## Why Star This?

Every claim below is labeled **Measured** (verified on hardware), **In-Flight v23** (staged in the active integration branch), or **Projected** (planned next).

| Area | Highlights | Status |
| :--- | :--- | :--- |
| **Unified `mtmd` Multimodal Parity** | Consolidated multimodal driver coverage: `33` (v22) -> `73` (v23 worktree) vs `76` (`ggml-org` union), covering all `50` drivers from `prism` and `ik_llama`'s `clip.cpp`. Last 3 audio/speech drivers mapped: `cohere-asr-v2`, `fish-rt-a`, `reverb`. | **In-Flight v23** |
| **24 GB VRAM Survival Stack** | `--mmproj-swap-layers` / `mmproj-pool`, `KVarN` + `--kv-tail-tokens`, `--kv-mean-center`, `variance-ckpt-eviction`, and a multi-quant + speculative decoding union inside one binary. | **Shipped (v22+)** |
| **Verified Research Lab: Block-GTQ** | Mean-Centered WHT + Block-GTQ 3-bit KV cache CPU proof: **5.42x** lower K MSE, **5.98x** lower attention MSE, **5.25x** lower KLD, and `0.99654` cosine similarity vs naive baseline. | **Measured (CPU Proof)** |
| **Verified Research Lab: LuckySpec** | `SurvMass-Knapsack` MoE draft routing CPU proof: **-44.67%** unique expert fetches, **90.07%** probability mass retained, and **100.0%** anchor top-4 hit rate. | **Measured (CPU Proof)** |
| **Verified Research Lab: VisCache** | Documented **3 upstream bugs** in VisCache plus a **3.0x** vectorized fusion speedup in isolated CPU verification. | **Measured (CPU Proof)** |
| **Verified Research Lab: NariQ** | `GGML_TYPE_TRL1..6` zero-collision type enum verification and `SealKV` compatibility check across the union enum table. | **Measured (CPU Proof)** |
| **Adversarial Real-World Benchmarking** | `turnbench` + vision broadcast matrix with EOS-driven full latency, TTFT, tok/s, peak VRAM, and honest failure reporting: `1,388 ms -> 127 ms` (**10.9x**) KV prefix reuse TTFT and `12/12` valid JSON/schema on `omp-latest`. | **Measured** |

---

## Quick Start (Linux CUDA, RTX 3090 `sm_86` + Zen 4)

### 1. Build with `ccache` and Fast NVMe `TMPDIR`

```bash
export TMPDIR=/path/to/fast-nvme-tmp
mkdir -p "$TMPDIR"

cmake -B build-cuda -G Ninja \
  -DCMAKE_C_COMPILER_LAUNCHER=ccache \
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
  -DCMAKE_CUDA_COMPILER_LAUNCHER=ccache \
  -DGGML_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DGGML_CUDA_F16=ON \
  -DGGML_CUDA_KVARN=ON \
  -DGGML_CUDA_FA=ON \
  -DGGML_CUDA_GRAPHS=ON \
  -DGGML_NATIVE=ON \
  -DGGML_CPU_ALL_VARIANTS=ON \
  -DGGML_BACKEND_DL=ON \
  -DGGML_NUMA=ON

cmake --build build-cuda --config Release -j "$(nproc)"
```

### 2. Run `llama-server`

```bash
./build-cuda/bin/llama-server \
  -m /path/to/model.gguf \
  --mmproj /path/to/mmproj.gguf \
  -ngl 99 \
  -fa on \
  -c 32768 \
  --kv-mean-center \
  --kv-tail-tokens 512 \
  --mmproj-swap-layers \
  --host 127.0.0.1 \
  --port 8081
```

---

## Lineage & Credits

This repository builds on and cross-pollinates ideas from the open-source `llama.cpp` ecosystem:

- [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) - core engine and `mtmd` architecture
- [`Anbeeld/beellama.cpp`](https://github.com/Anbeeld/beellama.cpp) - upstream rebase base, `KVarN`, and `DFlash`
- [`ikawrakow/ik_llama.cpp`](https://github.com/ikawrakow/ik_llama.cpp) - quant formats, `clip.cpp` lineage, and tuning ideas
- [`PrismML`](https://github.com/PrismML) - multimodal driver coverage reference
- [`TheTom/llama-cpp-turboquant`](https://github.com/TheTom/llama-cpp-turboquant) - TurboQuant KV research
- `spiritbuun` - upstream fork patches and experiments
- [`JakeATX/llamAmpere`](https://github.com/JakeATX/llamAmpere) - Ampere (`sm_86`) CUDA optimizations
- [`nari-labs/nari-llama.cpp`](https://github.com/nari-labs/nari-llama.cpp) - NariQ (`GGML_TYPE_TRL1..6`) and `SealKV`
- [`larryllr/LuckySpec`](https://github.com/larryllr/LuckySpec) - speculative decoding and expert fetch research
- [`JIA-Lab-research/blockgtq`](https://github.com/JIA-Lab-research/blockgtq) - Block-GTQ quantization research
- [`Wlklk/VisCache`](https://github.com/Wlklk/VisCache) - vision token caching research

---

## Removal Autopsy & Transparency

We keep upstream removals and open risk items visible instead of hiding them in merge commits:

- **`beellama@f7832345b` (277 files):** Removed legacy TurboQuant code paths to consolidate onto `KVarN` + `DFlash` without citing a KLD regression as the reason.
- **`ggml-org/llama.cpp` open PRs `#32240` and `#26827`:** Tracked for upstream parity and multi-ubatch MTP synchronization.
- **`ik_llama#2386`:** Tracked for cross-fork design alignment.
- **TriAttention:** Remains strictly opt-in and off by default unless explicit stats are provided. See [docs/TRIATTENTION.md](docs/TRIATTENTION.md).

---

## Roadmap

- Finish `73 -> 76+` `mtmd` audio/speech drivers (`cohere-asr-v2`, `fish-rt-a`, `reverb`).
- Land Patch A (`#26827` multi-ubatch MTP synchronization).
- Run the `v23` before/after 3-model vision + `turnbench` suite and publish reproducible results.
- Prototype a 2-bucket (`2b/4b`) Block-GTQ layout inside `KVarN` on Ampere `sm_86`.

---

## License

MIT License. See [LICENSE](LICENSE).
