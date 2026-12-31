# Staged WHT-256 INT8 Tensor Core Prefill (`glimmer-forge`, MIT)

Origin: `ApatheticMioz/glimmer-forge` (`cuda/w8a8/w8a8_gemm.cu`, `cuda/glimmer_common.cuh`, `LICENSE`).
License: MIT (see `LICENSE`).

Status: **Staged behind opt-in env flag `GGML_CUDA_WHT_W8A8=1` (default OFF).**
- `w8a8_gemm.cu` implements:
  - `w8a8_dequant_wht256_q4tc_kernel` (Q4TcMatrix layout -> rotated `W_i8` + `w_scale`)
  - `w8a8_quant_act_wht256_kernel<MODE>` (FP16 activation -> WHT-256 -> `X_i8` + `x_scale`)
  - `w8a8_scale_epilogue_kernel` (`C_i32 * w_scale * x_scale -> Y_f16`)
  - `glimmer_w8a8_iq_matmul` / `glimmer_w8a8_iq_qkvg_matmul` (requires `iq_wht256.cu` for IQ dequant)
- Remaining integration step before live graph dispatch:
  1. Add a ggml `Q4_K` -> rotated `W_i8` dequant kernel (since `w8a8_dequant_wht256_q4tc_kernel` expects `Q4TcMatrix` layout rather than raw ggml `block_q4_K`).
  2. Wire `ggml_cuda_wht_w8a8_enabled()` inside `ggml/src/ggml-cuda/mmq.cu` / `mul_mat` prefill dispatch (`M >= 128`).
