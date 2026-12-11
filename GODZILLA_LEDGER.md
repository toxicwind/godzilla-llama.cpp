# GODZILLA_LEDGER — Tier 1 merge stack provenance

Ollama rule (37488b19a): cherry-pick FEATURES only, never the ollama binary;
provenance-track every taken feature here + in commit messages.

Sources cloned shallow to ~/pens/llama/product/sources/:
- autowheelx2: https://github.com/AutoWHEELx2/llama.cpp--mmproj-swap-layers-ByGemini-3.5-pro @ 458659ce73feec85cd37fa090e31e5113be05a3e
- prism: https://github.com/PrismML-Eng/llama.cpp (branch prism) @ cefef7c9d1415814ef2d00ca721ee1b8a6984d55
- ik_llama: https://github.com/ikawrakow/ik_llama.cpp @ 528fc2abcb3450720f0278449e3474c4d56b4f50

Build environment (pens): cmake 4.5.1, ninja, gcc 16.2.1, CUDA toolkit /opt/cuda (13.5, sm_86).
Per lead priority 2026-12-11 (box load 50+, TV serving priority): builds throttled
`nice -n 10`, `-j 2` max. CUDA full build attempted (`-DGGML_CUDA=ON
-DCUDAToolkit_ROOT=/opt/cuda -DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc
-DCMAKE_CUDA_ARCHITECTURES=86`, build_rc=130 after renice/kill under load);
verification used CPU build of touched targets/TUs:
`nice -n 10 cmake -S . -B build-tier1-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF -DLLAMA_CURL=OFF`
then `nice -n 10 cmake --build build-tier1-cpu -j 2 -- <touched .o targets>` rc=0.
Full-target link is blocked by pre-existing HEAD breaks unrelated to Tier 1
(see fix commit 82b546db2 and remaining model breaks, e.g. models/lfm2moe.cpp
hparams.swa_layers/recurrent_layer_arr missing at HEAD).

## Audit at HEAD 37488b19a (2026-12-11, grep evidence)

GGML_TYPE enum (ggml/include/ggml.h): GGML_TYPE_COUNT=66.
Slots: 62 = FREE (gap between Q8_K64=61 and TURBO2_0=63); 63=TURBO2_0, 64=TURBO3_0, 65=TURBO4_0.
Slots 49-59 are also unassigned in ggml.h (Q2_1=48, then IQ2_BN=60, Q8_K64=61);
BitNet I2_S/I8_S/TL1/TL2 live in vendor/bitnet (GGUF ids 36-39 in ggml/src/gguf.cpp, enum 56-59 per vendor/bitnet/CHERRY_PICK_CHECKLIST.md).

Integrated claims from GODZILLA_INTEGRATION_PLAN.md:
- TurboQuant turbo2/3/4 + TCQ: TRUE (ggml.h:446-448 TURBO2_0/3_0/4_0=63/64/65; common/arg.cpp turbo2_tcq etc.)
- TQ3_1S/TQ4_1S weight: FALSE at HEAD (only CHANGELOG.md:60, plan, tests/test-removed-cache-types-static.py mention them; no GGML_TYPE_TQ3_1S in ggml.h)
- BitNet I2_S/I8_S/TL1/TL2: TRUE via vendor/bitnet (ggml/src/gguf.cpp:25-28 case 36-39; vendor/bitnet/src/ggml-bitnet-mad.cpp uses GGML_TYPE_I2_S)
- ik IQ2_BN/Q8_K64: TRUE (ggml.h:444-445 =60/61)
- Q1_0=41, Q2_0=42, Q2_1=48, Q3_0=45, Q3_1=46, Q6_0=43, Q6_1=44: TRUE (ggml.h:431-440; note plan's slot numbers were stale)
- DFlash: TRUE (common/arg.cpp draft-dflash, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH common/common.h:174)
- MTP: TRUE (COMMON_SPECULATIVE_TYPE_DRAFT_MTP common/common.h:173)
- DeepSeek-3.2 indexer: TRUE (src/llama-arch.cpp deepseek32; GGML_OP_LIGHTNING_INDEXER ggml.h:605 landed Tier 2)
- GLM-DSA arch: TRUE (src/llama-arch.cpp:84 glm-dsa)
- adaptive_p sampler: TRUE (common/common.h:126 COMMON_SAMPLER_TYPE_ADAPTIVE_P)
- TriAttention: TRUE (src/llama-triattention.cpp, 46 files)
- Tier 1 artifacts absent at HEAD: TRUE (no common/llama_mmproj_pool.*, no common/spec-tuner.*, no tools/kv-mean-center/, no ggml-planar-quant.c, no ggml/src/iqk/)

## Item 2 — K-cache mean-centering --kv-mean-center (prism) — DONE

- Source: PrismML-Eng/llama.cpp@prism cefef7c9d1415814ef2d00ca721ee1b8a6984d55 (PR #51/#53 lineage)
- Branch: tier1/kv-mean-center; commits 82b546db2 (HEAD build fixes), cc3adffe2 (feature); merged to local godzilla (see git log)
- Files: common/kv-mean-center.{cpp,h}, tools/kv-mean-center/, docs/kv-mean-center.md, tests/test-kv-mean-center.cpp + hooks in include/llama.h, src/llama-{context,graph,kv-cache}.{cpp,h}, common/{arg,common,speculative}.{cpp,h}, CMakeLists x3
- Build: CPU touched-TU build rc=0 (command above); objects: llama-kv-cache.cpp.o, llama-context.cpp.o, llama-graph.cpp.o, kv-mean-center.cpp.o (common+tool), arg.cpp.o, common.cpp.o, speculative.cpp.o, test-kv-mean-center.cpp.o. Full link blocked by pre-existing HEAD model breaks (lfm2moe etc.), not this change.
- Adaptations: attn_rot_k (gz bool) vs n_rot_k; llama_batch_init/common_batch_add/llama_decode vs common_batch/llama_process; LLAMA_EXAMPLE_KV_MEAN_CENTER; memory includes + llama_memory_i dynamic_casts; graph cb() tags on both cached build_attn paths (not no-cache/DSA paths).

## Item 1 — mmproj layer-swap (AutoWHEELx2) — DONE

- Source: AutoWHEELx2/llama.cpp--mmproj-swap-layers-ByGemini-3.5-pro @ 458659ce73feec85cd37fa090e31e5113be05a3e
- Branch: tier1/mmproj-pool; merged to local godzilla (see git log)
- Files: common/llama_mmproj_pool.{cpp,h} (new), hooks in common/{arg,common.h,CMakeLists}, tools/mtmd/{clip,mtmd}.{cpp,h}, tools/server/server-context.cpp, ggml/include/ggml-backend.h + ggml/src/ggml-backend.cpp (ggml_backend_tensor_rebind)
- Build: CPU touched-TU build rc=0; objects llama_mmproj_pool.cpp.o, clip.cpp.o, mtmd.cpp.o, server-context.cpp.o, ggml-backend.cpp.o, arg.cpp.o
- Adaptations: relative include for llama-impl.h; source slot.mem hunk skipped (unrelated)

## Item 4 — variance-based checkpoint eviction (ik) — DONE

- Source: ikawrakow/ik_llama.cpp @ 528fc2abcb3450720f0278449e3474c4d56b4f50 (PR 2020)
- Branch: tier1/variance-ckpt-eviction; merged to local godzilla (see git log)
- Files: common/common.h (enum+field), common/common.cpp (from_name), common/arg.cpp (--ctx-checkpoints-eviction), tools/server/server-context.cpp (select_checkpoint_victim in create_checkpoint)
- Build: CPU touched-TU build rc=0 (common.cpp.o, arg.cpp.o, server-context.cpp.o)
- Adaptations: gz common_prompt_checkpoint has no prompt_end/data fields and no spill subsystem; variance over pos_max gaps, fifo preserves old front-erase

## Item 3 — spec-tuner (ik) — DONE (adapted)

- Source: ikawrakow/ik_llama.cpp @ 528fc2abcb3450720f0278449e3474c4d56b4f50 (PR 1595)
- Branch: tier1/spec-tuner; merged to local godzilla (see git log)
- Files: common/spec-tuner.{h,cpp} (new), hooks in common/speculative.cpp (init/draft/accept), common/common.h (autotune field), common/arg.cpp (--spec-autotune/--no-spec-autotune), common/CMakeLists.txt
- Build: CPU touched-TU build rc=0 (spec-tuner.cpp.o, speculative.cpp.o, arg.cpp.o)
- Adaptations: nested gz params via tuner_n_max/tuner_n_min helpers; DRAFT_* enum names; SUFFIX dropped (absent in gz); recurrent branch dropped; DFlash target-only arm via drafting=false; end_of_request unwired (no slot-TPS hook in gz speculative layer; per-step TPS measured in accept)
