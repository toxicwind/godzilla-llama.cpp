# Removal Autopsy & Counter-Strategy: beellama-upstream v0.5.2 vs Godzilla

Date: 2026-12-23
Worktree: `/home/toxic/pens/llama/product/godzilla-v23-wt` (`candidate/v23-beellama-v052-inv`)
Upstream base: `beellama-upstream/main` `v0.5.2` (`99cc399fdf4b4589e7e813ddf21c75da04ccb9f9`)

All removal reasons below are quoted verbatim from primary git commits, static guard tests, and source code in `beellama-upstream` history. Unrecorded reasons are explicitly noted as unrecorded.

## 1. Why Items Were Removed (Primary Sources)

### A. TurboQuant, TCQ, TQ3_1S/TQ4_1S, and GGML_OP_TURBO_WHT
- **Primary removal commit**: `f7832345bf764a4ad6d4e9197bb6a26ac0b0d8fc`
  - Author: `Anbeeld <anbeeld@gmail.com>`
  - Date: `Fri Jul 10 00:22:59 2026 +0200`
  - Subject: `Remove TurboQuant core support`
  - Diffstat: `277 files changed, 224 insertions(+), 18843 deletions(-)`
- **Rebase rationale commit**: `c9e746733a55a44648e0764c70d49bb5c49149cc`
  - Author: `Anbeeld <anbeeld@gmail.com>`
  - Date: `Fri Jul 10 17:22:22 2026 +0200`
  - Subject: `Complete BeeLlama v0.4.0 upstream rebase`
  - Verbatim body:
    > "Merge llama.cpp 049326a00 and cede speculative decoding to the upstream DFlash architecture, including a verified offline draft converter and removal of the legacy TurboQuant, TCQ, CopySpec, DDTree, ring-buffer, and reduced-verifier paths. Rebase KVarN and low-bit cache types onto the upstream graph and memory APIs. Add isolated CUDA KVarN dispatch, default and ALL vec policies, WHT and SWA plumbing, correct MMA workspace allocation, Vulkan integration, compatibility redirects, and regression coverage."
- **Static enforcement**: `tests/test-removed-cache-types-static.py` blocks 11 identifiers (`GGML_TYPE_TURBO2_0`, `GGML_TYPE_TURBO3_0`, `GGML_TYPE_TURBO4_0`, `GGML_TYPE_TURBO2_TCQ`, `GGML_TYPE_TURBO3_TCQ`, `GGML_TYPE_TURBO4_TCQ`, `GGML_TYPE_TQ3_1S`, `GGML_TYPE_TQ4_1S`, `GGML_OP_TURBO_WHT`, `LLAMA_FTYPE_MOSTLY_TQ3_1S`, `LLAMA_FTYPE_MOSTLY_TQ4_1S`) across 17 core files.
- **Hard loader rejection** (`src/llama-model-loader.cpp:912-915`):
  > `if (ftype_val == 43 || ftype_val == 44) throw std::runtime_error("legacy Bee TQ3/TQ4 weight format was removed in v0.4.0; re-quantize the model from source");`
- **Compatibility redirects** (`tests/test-cache-type-redirects-static.py`, `tools/llama-bench/llama-bench.cpp`, `common/arg.cpp`):
  - `turbo2` / `turbo2_tcq` -> `GGML_TYPE_Q2_0S` (2-bit KVarN fallback)
  - `turbo3` / `turbo3_tcq` -> `GGML_TYPE_Q3_0` (3-bit KVarN fallback)
  - `turbo4` / `turbo4_tcq` -> `GGML_TYPE_Q4_0` (4-bit KVarN fallback)
- **Key finding**: No KLD/quality or speed regression failure is recorded in the removal commit message itself; the stated primary reason is architectural consolidation onto `llama.cpp` upstream + `KVarN` + `DFlash` while shedding 18,843 lines of CUDA/Metal/HIP template instantiation fan-out (hundreds of `fattn-vec-instance-turbo*` and `fattn-mma-turbo-instance-*` files).

### B. `clip.h` / `clip.cpp` Consolidation into `tools/mtmd/`
- **Primary commit**: `7d7f0287530bc8981690f361d8c1627dbae1c99a`
  - Author: `Xuan-Son Nguyen <son@huggingface.co>`
  - Date: `Sun Nov 8 15:49:06 2026 +0100`
  - Subject: `mtmd: refactoring: remove clip.h, consolidate code into mtmd (#31865)`
  - Diffstat: `93 files changed, 6764 insertions(+), 6798 deletions(-)`
  - Key renames: `tools/mtmd/clip.cpp` -> `tools/mtmd/mtmd-model.cpp`, `clip-graph.h` -> `mtmd-graph.h`, `clip-impl.h` -> `mtmd-impl.h`, `clip-model.h` -> `mtmd-model.h`, `clip.h` deleted (200 lines), `mtmd-subcontext.{h,cpp}` added.
- **Reason**: Pure upstream module consolidation (no feature removal).

### C. Deprecated GGML Ops: `GGML_OP_ADD1`, `GGML_OP_DIAG_MASK_INF`, `GGML_OP_DIAG_MASK_ZERO`
- **Deprecation commit** (`ADD1`): `7cae8affd01a3c7018d0e947120c6022cfc6d84a` (Georgi Gerganov, Tue Apr 7 2026, `ggml : deprecate GGML_OP_ADD1 (#21363)`).
- **Pruning commit**: `29dbbad2b1e498d395d3e05fcc9885440f78cedd` (Georgi Gerganov, Thu Nov 12 20:58:24 2026 +0200, `ggml : prune (#29801)`, includes `#31946`).
- **Verbatim reason**:
  > "The tensor op enum is sent over the wire, so removing GGML_OP_ADD1, GGML_OP_DIAG_MASK_INF and GGML_OP_DIAG_MASK_ZERO shifts the value of every op that follows them and peers built before and after this change would misinterpret each other's ops. The handshake compares the major version for exact equality and ignores the patch version, so bumping the major version is what rejects incompatible peers instead of silently misbehaving."

### D. `ggml_mul_mat_set_prec` API Update
- **Primary commit**: `5a6caa05fc806cfd532a499cad8f340d92362010` (Georgi Gerganov, Tue Sep 8 09:06:24 2026 +0300, `ggml : update ggml_prec specification (#26675)`), followed by `29dbbad2b` pruning deprecated API.
- **Reason**: Reworked precision API to add `GGML_PREC_BF16`, `MUL_MAT_ID` support, and boolean return values.

## 2. Counter-Strategy Matrix

| Item | Upstream Commit | Decision | Concrete Godzilla Strategy |
| --- | --- | --- | --- |
| `GGML_TYPE_TURBO2_0 / 3_0 / 4_0` (slots 63-65) | `f7832345b`, `c9e746733` | **RESTORE + FIX** | Enum slots already reconciled in `8a5211120` with zero collision against upstream `49/142/143`. Restore compact `sm_86` CUDA kernels + dequant/set_rows + traits ONLY for `TURBO2_0/3_0/4_0` (do NOT re-add all 200+ template-instance files for unused backends like Metal/HIP/MUSA). Pair with `--kv-mean-center` (`bf8f56031`) and gate with `bench_before_v23.json` vs `bench_after_v23.json`. Update `test-removed-cache-types-static.py` to explicitly allow `TURBO2_0/3_0/4_0` while continuing to reject removed `TQ3_1S/TQ4_1S` weight formats. |
| `GGML_OP_TURBO_WHT` | `f7832345b` | **RESTORE (optional / scoped)** | Restore only if needed by `TURBO2_0/3_0/4_0` or `TriAttention`; otherwise reuse upstream's `KVarN` warp-shuffle WHT (`744734473`). |
| `TriAttention` (`src/llama-triattention.{h,cpp}`, `triattention-score.cu`) | Godzilla-local (not in upstream) | **RESTORE + FIX** | Port cleanly as an isolated commit onto `v0.5.2`, benchmarked directly in `bench_after_v23.json`. |
| `TURBO2_TCQ / 3_TCQ / 4_TCQ` | `f7832345b`, `c9e746733` | **DROP** | Upstream replaced with `KVarN` (`Q2_0S/Q3_0/Q4_0` fallbacks + `ce1e8eb79` sparse windowed prefill + `744734473` warp-shuffle WHT). Wait for `bench_after_v23.json` to verify if `TURBO2_0/3_0/4_0` beats `KVarN` on `sm_86`; TCQ codebook complexity is not worth restoring unless flat `TURBO*_0` loses badly. |
| `TQ3_1S / TQ4_1S` weights (`ftype 43/44`) | `f7832345b` | **DROP** | Per `docs/architecture/GODZILLA_LEDGER.md`, no `TQ3_1S/TQ4_1S` weights exist at HEAD or in local model inventory. Keep the `src/llama-model-loader.cpp:912-915` hard guard intact. |
| `clip.cpp` / `clip.h` | `7d7f02875` | **ADAPT (DONE)** | Already re-targeted `mmproj-pool` onto `tools/mtmd/mtmd-model.cpp` (`mctx->models.v->ctx_data`, `buf`) in commit `dde9bb0f8`. |
| `GGML_OP_ADD1`, `DIAG_MASK_INF`, `DIAG_MASK_ZERO` | `7cae8affd`, `29dbbad2b` | **DROP** | Replaced by standard broadcast `ADD` and mask ops; restoring would break RPC wire op-enum parity. |
| `ggml_mul_mat_set_prec` | `5a6caa05f`, `29dbbad2b` | **DROP** | Adapt any ported callers to the new `ggml_prec` API (`GGML_PREC_BF16`, bool return). |

## 3. Benchmark Gate

Before claiming victory on `TURBO2_0/3_0/4_0` + `TriAttention`, both builds are measured identically on RTX 3090 (`sm_86`, CUDA 13.5):
- **BEFORE**: `/home/toxic/pens/llama/alembun-port/bench_before_v23.json` (5 landed commits: `8a5211120`, `8b1377b2d`, `c756f9f8a`, `dde9bb0f8`, `bf8f56031`).
- **AFTER**: `/home/toxic/pens/llama/alembun-port/bench_after_v23.json` (same binary + `TURBO2_0/3_0/4_0` + `TriAttention`).
