# Vision-CPI 10-Prompt Chaos & Model-Hub v3 Benchmarks (2026-12-31)

All numbers below were measured directly on `awrawr-pc` (RTX 3090 `sm_86`, Bun `1.5.1-canary.1`) on Dec 31, 2026.

## 1. Live `chaos-bench.ts` Matrix (`:25391`, `MiniCPM-V-4.6`)

| Run | Calls | Errors | Avg Latency (ms) | Avg Prompt Tokens | `ch01.png` Defects | `ch00.png` False Alarms | `A === B` Decoy |
| :--- | ---: | ---: | ---: | ---: | :--- | :--- | :--- |
| `minicpm-v-4.6-full` (`2026-12-31`) | 33 | 0 | 970.1 | 631 | 0 / 8 | 0 / 8 | `FAIL` (`HALLUCINATED_DIFF`) |
| `minicpm-v-4.6` quick (`2026-12-29`) | 11 | 0 | 955.7 | 614 | 0 / 5 | 0 / 5 | `FAIL` (`HALLUCINATED_DIFF`) |

Raw output JSON: `tools/vision-cpi/bench-v46-full-2026-12-31.json` (and prior quick run `tools/vision-cpi/bench-v46.json`).

Key finding: scaling from 11 quick calls to 33 full calls across `ch00.png`, `ch01.png`, `ch06.png`, and `codex-haetae.png` keeps latency tight (`970.1 ms` avg, `0` errors) and cleanly reproduces `MiniCPM-V-4.6` rubber-stamp blindness (`0 / 8` defects on `ch01.png`) plus decoy hallucination (`HALLUCINATED_DIFF`), confirming why counterfactual `DIFFERENCE` calibration in `tools/vision-cpi/` is required.

## 2. `MiniCPM-V-4.7-1B` Verified Artifacts (`model-hub/vision/minicpm-v-4.7-1b/`)

| File | Bytes | SHA256 (verified on disk & HF LFS) |
| :--- | ---: | :--- |
| `MiniCPM-V-4_7-1B-Q8_0.gguf` | 1,081,517,920 | `32322779352e9c6e7b9748ecbf62c9b8a6570bb8630fa4dddb9d0394528ea7fa` |
| `mmproj-model-f16-4x.gguf` | 901,033,888 | `1e0ab439877e6896ded59ff24cdd242fdffb236394f6fc4a5b019cbd60bb5f4a` |

GGUF v3 projector header (`mmproj-model-f16-4x.gguf`): `tensor_count=444`, `kv_count=22`, `clip.projector_type=minicpmv4_7`, `clip.vision.projector.scale_factor=2` (2x2 = 4x merge), `clip.vision.image_size=448`, `clip.vision.patch_size=14`.

## 3. `model-hub` Schema v3 Orthogonal 8-Race (`N=8, K=3`, warm NVMe)

Measured across 65 live files (144.83 GB) in `/mnt/nvme0n1/model-hub/`:

| Lane | Strategy | Score | Time (ms) | Result |
| :--- | :--- | ---: | ---: | :--- |
| **C8 (Winner)** | Combo `C2+C3+C4+C5` (Full Quad-Stack) | 98 | 8.0 | `fpOk=65, ggufOk=41, ggufBad=0, dupes=0` |
| **C7 (Winner)** | Combo `C3+C4` (FastFP + GGUF Guard) | 90 | 7.7 | `fpOk=65, ggufOk=41` |
| **C6 (Winner)** | Combo `C2+C3` (Inode + FastFP) | 86 | 8.4 | `checked=65, survivesRename=true, survivesCopy=true` |
| C3 | 3-point 64 KiB fast fingerprint (cold) | 78 | 106.3 | `fingerprinted=65, dupes=0` |
| C4 | GGUF v2/v3 header safety guard | 70 | 0.3 | `ggufOk=41, ggufBad=0` |
| C5 | Duplicate `bytes+fp` waste audit | 55 | 0.1 | `sizeCollisionGroups=7, candidateGb=6.05` (0 true dupes) |
| C2 | Inode `(dev, ino)` carryover | 45 | 0.3 | `inodes=66` |
| C1 | Path-only carryover | 20 | 0.0 | baseline |

Live manifest status after backfill: `schema_version=3`, `total_files=66`, `verified_count=5`, `pending_count=61`, `gguf_ok_count=41`, `gguf_bad_count=0`, `duplicate_groups=0`.
