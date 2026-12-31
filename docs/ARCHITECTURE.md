# Architecture

`godzilla-llama.cpp` is an RTX 3090 (`sm_86`) CUDA optimization and unified multimodal fork of `llama.cpp`.

```mermaid
flowchart LR
  P[Prompt / Tokens] --> K[sm_86 CUDA Kernels]
  K --> D[LLAMA_DFLASH_DEV=1<br/>Device-Resident Buffers]
  D --> G[CUDA Graph Replay]
  G --> I[LLAMA_DFLASH_PIN_INP<br/>Pinned Input Staging]
  I --> O[Decoded Token Stream]
```

## Deep Documentation

- [docs/README.md](README.md): Full documentation index.
- [docs/architecture/](architecture/): Subsystem design notes, weight/RAM/KV/VRAM planning, and kernel architecture.
- [docs/benchmarks/](benchmarks/): Raw RTX 3090 benchmark logs and `nsys` telemetry captures.
- [docs/autopsies/](autopsies/): Post-mortems for CUDA launch regressions and D2H copy bottlenecks.

## Llama 4 Dense Compatibility Audit (`LLM_ARCH_LLAMA4`)

Current state on `godzilla`:
- `src/llama-model.cpp:1087-1089` clamps `hparams.n_expert_used = 0` when `hparams.n_expert == 0 && hparams.n_expert_used > 0`, allowing the assertion at line `1103` (`n_expert_used <= n_expert`) to pass for dense configs.
- `src/models/llama4.cpp:28-33` already contains a `case 0: // MobileLLM (no MoE)` branch, indicating non-MoE handling was partially anticipated.
- **Blocking guard:** `src/models/llama4.cpp:49-51` still explicitly throws `std::runtime_error(arch_name() + " model cannot have zero experts")` inside `llama_model_llama4::load_arch_tensors`.

Patch plan for dense Llama 4 support:
1. Replace the unconditional throw at `src/models/llama4.cpp:49-51` with a conditional dense-FFN tensor load path when `hparams.n_expert == 0` (`ffn_gate`, `ffn_up`, `ffn_down`).
2. Mirror the `n_expert == 0` guard in the graph builder to skip MoE router/expert selection tensors when `n_expert == 0`.
3. Add a targeted dense-header unit/integration test confirming zero-expert Llama 4 metadata loads cleanly without affecting MoE Llama 4 models.
