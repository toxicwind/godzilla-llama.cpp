# Benchmarks (RTX 3090 `sm_86`)

All figures are measured on the same RTX 3090 (24 GB GDDR6X) + AMD Ryzen Zen 4 box. Pre-fix and post-fix baselines are separated explicitly.

| Build / Commit | Workload | Decode | Prefill | Notes |
| :--- | :--- | ---: | ---: | :--- |
| **Wave 4 `331c3fa00`** (`LLAMA_DFLASH_DEV=1`) | `t0.0` `code_ts_sse` | **261.07 tok/s** | matched | +10.88 tok/s vs stock `DEV=1` (`250.19`), +73.52 tok/s vs `cb5bf255a` (`187.55`) |
| Wave 3 `4573c9e6f` | `t0.0` `code_ts_sse` | 256.04 tok/s | matched | +5.85 tok/s vs stock `DEV=1` |
| Stock `DEV=1` baseline | `t0.0` `code_ts_sse` | 250.19 tok/s | matched | Draft acceptance 332/340 (0.9765) |
| `cb5bf255a` (pre-fix DFlash) | `t0.0` `code_ts_sse` | 187.55 tok/s | matched | 24,405 eager `cudaLaunchKernel`, 190 graph launches, 289.80 MB target-logits D2H |
| `Qwen2.5-3B-Instruct-Q4_K_M` (live) | `short_code` (`24p / 128g`) | 241.14 tok/s | 1,272.74 tok/s | Non-DFlash, 1,626 ms load, 2,353 MiB VRAM delta |
| `Qwen2.5-3B-Instruct-Q4_K_M` (live) | `long_prefill` (`541p / 124g`) | 237.41 tok/s | 7,268.28 tok/s | Non-DFlash, 600.9 ms wall |
| `Qwen2.5-3B-Instruct-Q4_K_M` (live) | `json_struct` (`28p / 96g`) | 238.53 tok/s | 2,393.16 tok/s | Non-DFlash, 425.6 ms wall |

See [docs/benchmarks/](benchmarks/) for full captured profiles and [../README.md](../README.md) for the summary chart.
