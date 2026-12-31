# Godzilla - king of the monsters

Godzilla is the **lab integration engine**: not a pure upstream, but the fork that is supposed to carry the **best innovations** from the other llama.cpp-class trees under `J:\LLM\engines`.

## Innovation map (source truth)

| Innovation | Origin forks | In Godzilla tree? | Notes |
|------------|--------------|-------------------|--------|
| **TriAttention** (KV eviction + CLI) | buun-llama-cpp | **Yes** (`--triattention-stats`, GPU scorers, calibrate file) | **Auto-calibrated by VandelayNexus** on serve - not a manual bolt-on |
| **TurboQuant / TURBO2/3/4 + TCQ** KV types | buun, atomic, TheTom, johndpope | **Yes** (GGML_TYPE_TURBO*, CUDA templates) | Quant path depends on model + flags |
| **dFlash** hooks | experimental / buun lineage | **Yes** (CUDA dflash markers) | Enable when recipe/cap requests |
| **Gemma4 / NEXTN / assistant tensors** | beellama / modern llama.cpp | **Yes** (recent godzilla commits) | |
| **SWA / ik normalize guards** | ik_llama.cpp | Partial / monitor when rebasing | Pull carefully on merge |
| **Stock llama.cpp HEAD** | ggml-org/llama.cpp | Via `llama-org` remote | Rebase/merge regularly |
| **MTP / draft** | various | Server draft path when present | Pair with MTP GGUF in recipe |

Remotes already wired on this repo:

- `origin` - atomicmilkshake/godzilla-llama.cpp  
- `llama-org` - ggml-org/llama.cpp  
- `beellama-upstream` / `upstream` - Anbeeld/beellama  
- `buun-source` - spiritbuun/buun-llama-cpp  
- `tq3-source` - turbo-tan/llama.cpp-tq3  
- `bitnet-upstream` - microsoft/BitNet  

## Binary policy

- **Other engines** may use **official/binary releases** (e.g. llama.cpp CUDA 13.3 under `release-bin/`).
- **Godzilla must be rebuilt** from this tree (CUDA sm_86 for RTX 3080).  
- Thin PE + DLL packs: always run with **cwd = binary directory**.

## Live Linux build (`pens`, CUDA 13.5, `sm_86`, RTX 3090)

Primary active build host as of 2026-12-23 is Linux (`pens`):

- **GPU / Toolkit:** NVIDIA GeForce RTX 3090 (`sm_86`, 24 GB VRAM), CUDA Toolkit 13.5 (`/opt/cuda`), `cmake` 4.5.1, `ninja`, `gcc` 16.2.1.
- **Live binary:** `build-gpu/bin/llama-server` (currently serving `:25122` embeddings and `:25391` MiniCPM-V-4.6; do not overwrite in place while live daemons run).
- **Isolated candidate build directory:** use a separate git worktree (e.g. `godzilla-v23-wt`) and `build-gpu-v23/` for upstream merges, smoke-testing on a temporary port before any cutover.
- **Recommended throttled CMake flags** (use `nice -n 10` so live serving stays responsive):

```bash
nice -n 10 cmake -S . -B build-gpu-v23 -G Ninja \
  -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA_FA=ON \
  -DGGML_CUDA_GRAPHS=ON -DGGML_CUDA_KVARN=ON \
  -DGGML_CCACHE=ON -DLLAMA_CURL=OFF
nice -n 10 cmake --build build-gpu-v23 --parallel 4
```

- **Provenance SSOT:** [`GODZILLA_LEDGER.md`](GODZILLA_LEDGER.md).

## Windows rebuild (legacy archive - STOP, read before library hunting)

**Do not re-discover UCRT paths.** Full pin lives in multiple places on purpose:

| Doc / script | Role |
|--------------|------|
| [`docs/WINDOWS-BUILD-TOOLCHAIN.md`](../guides/WINDOWS-BUILD-TOOLCHAIN.md) | **Canonical** MSVC / UCRT / CUDA map |
| [`docs/LOCAL-SETUP.example.md`](../guides/LOCAL-SETUP.example.md) | Env profile snippet |
| [`scripts/env-godzilla-msvc.cmd`](../../scripts/env-godzilla-msvc.cmd) | Shared `call`able env bootstrap |
| [`scripts/windows/rebuild_king.cmd`](../../scripts/windows/rebuild_king.cmd) | One-shot king rebuild → `release-bin/` |
| [`scripts/build_cuda.ps1`](../../scripts/build_cuda.ps1) | PowerShell CUDA build |
| [`scripts/godzilla-paths.ps1`](../../scripts/godzilla-paths.ps1) | Auto-detect `S:\WADK102` + UCRT prepend |

**One command:**

```bat
scripts/windows/rebuild_king.cmd
```

**Root cause of every past failure:** VS 18 `vcvars64` finds `S:\WADK102` **um/shared** but **not UCRT** → `LNK1104: ucrtd.lib`. Always **prepend** UCRT via `env-godzilla-msvc.cmd` / `Add-WdkUcrtToEnv`.

Lab pins: WDK `S:\WADK102` @ `10.0.26100.0`, CUDA **13.2**, arch **86**, VS **18**.

## Current runtime binary

`release-bin/llama-server.exe` - prefer a freshly built artifact from `scripts/windows/rebuild_king.cmd` / `build-king`.  
If a build is in progress, interim CUDA builds may be staged from the last known good TurboQuant+TriAttention package until `BUILD_OK`.

## Auto TriAttention (product)

VandelayNexus, on start with `triattention` capability / godzilla recipe:

1. Resolve GGUF → HF base id  
2. Reuse `data/triattention/*.triattention` or lab calibrations  
3. Else run TurboQuantExperimentation calibrator  
4. Inject `--triattention-stats <path>` (+ budget/window defaults) into argv  

Operator does **not** run a separate “calibrate then start” dance.

## Ollama rule (2026-12-11)

Cherry-pick FEATURES only, never add the ollama binary. Ollama's relation
to this tree is name/feature-level only (see provenance ledger): any
feature taken from ollama gets a ledger row - origin repo + full commit
SHA, what was taken, what was refused and why. No vendored ollama
executables, no runtime dependency on an ollama install.

## Live SHIN Benchmark Snapshot (2026-12-31)

- **Text/Spec (`:25383` `build-cuda`, `--parallel 4`, `draft-dflash2`):** `code_ts_sse` cold wake `102.50 tok/s` (`92/217` draft), `repeat_code_edit` warm `195.15 tok/s` (`130/202`), `short_json` warm `250.65 tok/s` (`54/63`, `85.7%`).
- **Vision (`:25391` `MiniCPM-V-4.6`, `tools/vision-cpi/chaos-bench.ts`):** `33` calls, `0` errors, `967.4 ms` avg (`724.3 ms` run 1), `631` avg prompt tokens, `ch01Defects=0/8`, `ch00FalseAlarms=0/8`, `decoyPassed=false` (`HALLUCINATED_DIFF`). See `docs/benchmarks/shin-live-2026-12-31.md`.
