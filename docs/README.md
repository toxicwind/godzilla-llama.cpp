# godzilla-llama.cpp Documentation Index

All custom engineering docs, benchmarks, autopsies, guides, and archives live here so the repository root stays clean and scannable.

## Architecture & Provenance (`docs/architecture/`)
- [GODZILLA_KING.md](architecture/GODZILLA_KING.md) - Fork mission, innovation map, and Linux CUDA build policy
- [GODZILLA_LEDGER.md](architecture/GODZILLA_LEDGER.md) - Single source of truth (SSOT) for merged Tier 1 features and provenance
- [GODZILLA_INTEGRATION_PLAN.md](architecture/GODZILLA_INTEGRATION_PLAN.md) - Integration roadmap reconciled against `GODZILLA_LEDGER.md`
- [PLAN-WEIGHTS-RAM-KV-VRAM.md](architecture/PLAN-WEIGHTS-RAM-KV-VRAM.md) - Weights, RAM, KV cache, and VRAM budget planning
- [QUANT-GOD.md](architecture/QUANT-GOD.md) - Quantization strategy and notes
- [BITNET.md](architecture/BITNET.md) - BitNet (`I2_S`, `I8_S`, `TL1`, `TL2`) notes
- [TRIATTENTION.md](architecture/TRIATTENTION.md) & [TRIATTENTION-API.md](architecture/TRIATTENTION-API.md) - TriAttention KV eviction design and API
- [kv-mean-center.md](architecture/kv-mean-center.md) - KV mean-centering documentation
- [CADRE-INTEGRATION.md](architecture/CADRE-INTEGRATION.md) - Integration notes
- [beellama-features.md](architecture/beellama-features.md) - Inherited BeeLlama feature matrix

## Benchmarks (`docs/benchmarks/`)
- [shin-live-2026-12-31.md](benchmarks/shin-live-2026-12-31.md) - Live Dec 31 `:25383` `build-cuda` multi-slot (`--parallel 4`) `draft-dflash2` run
- [vision-cpi-chaos-2026-12-31.md](benchmarks/vision-cpi-chaos-2026-12-31.md) - Full 33-call `MiniCPM-V-4.6` vision chaos bench & `model-hub` v3 results
- [kvarn-hip-rocm-2026-07-25.md](benchmarks/kvarn-hip-rocm-2026-07-25.md) - Historical HIP/ROCm KVarN benchmark
- [prefill-cache-tail-2026-07-16.md](benchmarks/prefill-cache-tail-2026-07-16.md) - Historical prefill cache tail benchmark

## Autopsies (`docs/autopsies/`)
- [BEEL_V040_REMOVAL_AUTOPSY.md](autopsies/BEEL_V040_REMOVAL_AUTOPSY.md) - Primary-source removal autopsy & counter-strategy (`beellama-upstream v0.4.0`/`v0.5.2`)

## Guides (`docs/guides/`)
- [AGENT-BUILD-WORKFLOW.md](guides/AGENT-BUILD-WORKFLOW.md) - Build workflow and safety guidelines
- [WINDOWS-BUILD-TOOLCHAIN.md](guides/WINDOWS-BUILD-TOOLCHAIN.md) - Windows CUDA build toolchain guide
- [WINDOWS-UCRT-README.txt](guides/WINDOWS-UCRT-README.txt) - Windows UCRT quick notes
- [godzilla-upstream-sync-process.md](guides/godzilla-upstream-sync-process.md) - Upstream sync process
- [quickstart-gemma-4-31b-dflash.md](guides/quickstart-gemma-4-31b-dflash.md) - Gemma 4 31B DFlash quickstart
- [quickstart-qwen36-dflash.md](guides/quickstart-qwen36-dflash.md) - Qwen 3.6 DFlash quickstart
- [LOCAL-SETUP.example.md](guides/LOCAL-SETUP.example.md) - Local setup example
- [PROFILES.md](guides/PROFILES.md) - Serving profiles
- [beellama-args.md](guides/beellama-args.md) - Inherited BeeLlama CLI flags

## Archive (`docs/archive/`)
- [godzilla_bonsai_conversation_07182026.md](archive/godzilla_bonsai_conversation_07182026.md) - Archived July 2026 engineering log
- [IDEA.md](archive/IDEA.md) - Early scratch idea note

## Inherited `llama.cpp` Docs
- [build.md](build.md) · [install.md](install.md) · [speculative.md](speculative.md) · [multimodal.md](multimodal.md) · [ops.md](ops.md) · [function-calling.md](function-calling.md)
