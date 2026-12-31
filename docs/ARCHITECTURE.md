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
