// Self-contained plain-C ABI bridge for upstream stock mul_mat_q_few (Q4_K / Q8_0 / Q3_K / Q5_K / Q6_K / IQ4_NL / IQ4_XS).
// Uses zero shared ggml_backend_cuda_context layout with godzilla-int-wt's common.cuh.
#include "compat.h"
#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-float.cuh"
#include "common-math.cuh"
#include "common-reduce.cuh"
#include "quantize.cuh"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>

// On sm_86 (Ampere), PDL is unavailable; return false cleanly.
bool ggml_cuda_kernel_can_use_pdl(const void * /*kernel*/) {
    return false;
}

static inline __device__ float4 mmq_few_load4_f32(const float * x) {
    return *reinterpret_cast<const float4 *>(x);
}

static inline __device__ float4 mmq_few_load4_bf16(const nv_bfloat16 * x) {
    const nv_bfloat162 a = *reinterpret_cast<const nv_bfloat162 *>(x);
    const nv_bfloat162 b = *reinterpret_cast<const nv_bfloat162 *>(x + 2);
    const float2 fa = __bfloat1622float2(a);
    const float2 fb = __bfloat1622float2(b);
    return make_float4(fa.x, fa.y, fb.x, fb.y);
}

template <typename src_t>
static inline __device__ float4 mmq_few_load4(const src_t * x);

template <>
inline __device__ float4 mmq_few_load4<float>(const float * x) { return mmq_few_load4_f32(x); }
template <>
inline __device__ float4 mmq_few_load4<nv_bfloat16>(const nv_bfloat16 * x) { return mmq_few_load4_bf16(x); }

template <mmq_q8_1_ds_layout ds_layout>
static __device__ __forceinline__ void quantize_mmq_few_store_impl(const float4 xi, int4 * yg, const int iu, const int g) {
    float amax = fmaxf(fmaxf(fabsf(xi.x), fabsf(xi.y)), fmaxf(fabsf(xi.z), fabsf(xi.w)));
    amax = warp_reduce_max<8>(amax);

    const float d_inv = amax == 0.0f ? 0.0f : 127.0f / amax;
    char4 q;
    q.x = (signed char) roundf(xi.x * d_inv);
    q.y = (signed char) roundf(xi.y * d_inv);
    q.z = (signed char) roundf(xi.z * d_inv);
    q.w = (signed char) roundf(xi.w * d_inv);
    const float d = amax == 0.0f ? 0.0f : 1.0f / d_inv;

    [[maybe_unused]] float sum = 0.0f;
    if constexpr (ds_layout != MMQ_Q8_1_DS_LAYOUT_D4) {
        sum = d * warp_reduce_sum<8, true>(q.x + q.y + q.z + q.w);
    }

    const int s = iu / QK8_1;
    const int k = iu % QK8_1;

    ggml_cuda_memcpy_1<4>((int *) (yg + (s/2)*WARP_SIZE + 4*g + (k % 16)/4) + 2*(s % 2) + k/16, &q);
    if (k == 0) {
        int4 * ds = yg + 4*WARP_SIZE + 4*(g/2) + s/2;
        if constexpr (ds_layout == MMQ_Q8_1_DS_LAYOUT_D4) {
            ((float *) ds)[2*(s % 2) + g % 2] = d;
        } else {
            ((half2 *) ds)[2*(s % 2) + g % 2] = make_half2(d, sum);
        }
    }
}

template <typename src_t, mmq_q8_1_ds_layout ds_layout>
static __global__ void quantize_mmq_few_q8_1_kernel(
        const src_t * x_ptr, void * vy_ptr, const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int ne1, const int ne2) {
    const src_t * GGML_CUDA_RESTRICT x  = x_ptr;
    int4        * GGML_CUDA_RESTRICT vy = (int4 *) vy_ptr;
    const int64_t i0 = ((int64_t)blockDim.x*blockIdx.y + threadIdx.x)*4;
    if (i0 >= ne00) return;

    const int64_t i2 = blockIdx.z % ne2;
    const int64_t i3 = blockIdx.z / ne2;
    float4 xi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if ((int) blockIdx.x < ne1) {
        const src_t * xc = x + i3*s03 + i2*s02 + blockIdx.x*s01;
        xi = mmq_few_load4(xc + i0);
    }

    const int g = blockIdx.x % MMQ_FEW_NCOLS;
    int4 * yg = vy + ((blockIdx.z*(ne00/QK_K) + i0/QK_K)*(gridDim.x/MMQ_FEW_NCOLS) + blockIdx.x/MMQ_FEW_NCOLS)*MMQ_FEW_Q8_1_INT4;
    quantize_mmq_few_store_impl<ds_layout>(xi, yg, i0 % QK_K, g);
}

void quantize_mmq_few_q8_1_cuda(
        const void * x, const ggml_type type_src1, void * vy, const mmq_q8_1_ds_layout ds_layout, const bool nvfp4_order,
        const int64_t ne00, const int64_t s01, const int64_t s02, const int64_t s03,
        const int64_t ne1, const int64_t ne2, const int64_t ne3, cudaStream_t stream) {
    GGML_ASSERT(ne00 % QK_K == 0 && !nvfp4_order);
    const int64_t block_num_y = (ne00 + 4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ - 1) / (4*CUDA_QUANTIZE_BLOCK_SIZE_MMQ);
    const dim3 num_blocks(GGML_PAD(ne1, MMQ_FEW_NCOLS), block_num_y, ne2*ne3);
    const dim3 block_size(CUDA_QUANTIZE_BLOCK_SIZE_MMQ, 1, 1);
    if (ds_layout == MMQ_Q8_1_DS_LAYOUT_D4) {
        if (type_src1 == GGML_TYPE_BF16) {
            quantize_mmq_few_q8_1_kernel<nv_bfloat16, MMQ_Q8_1_DS_LAYOUT_D4><<<num_blocks, block_size, 0, stream>>>(
                (const nv_bfloat16 *) x, vy, ne00, s01, s02, s03, (int) ne1, (int) ne2);
        } else {
            quantize_mmq_few_q8_1_kernel<float, MMQ_Q8_1_DS_LAYOUT_D4><<<num_blocks, block_size, 0, stream>>>(
                (const float *) x, vy, ne00, s01, s02, s03, (int) ne1, (int) ne2);
        }
    } else {
        if (type_src1 == GGML_TYPE_BF16) {
            quantize_mmq_few_q8_1_kernel<nv_bfloat16, MMQ_Q8_1_DS_LAYOUT_DS4><<<num_blocks, block_size, 0, stream>>>(
                (const nv_bfloat16 *) x, vy, ne00, s01, s02, s03, (int) ne1, (int) ne2);
        } else {
            quantize_mmq_few_q8_1_kernel<float, MMQ_Q8_1_DS_LAYOUT_DS4><<<num_blocks, block_size, 0, stream>>>(
                (const float *) x, vy, ne00, s01, s02, s03, (int) ne1, (int) ne2);
        }
    }
}

// Stubs for unused branches (F16/NVFP4/ID/WMMA) so mmq-few.cu links with zero extra TUs.
void quantize_mmq_few_f16_cuda(const void *, ggml_type, void *, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, cudaStream_t) {
    GGML_ABORT("mmq-few f16 not enabled in godzilla bridge");
}
void quantize_mmq_few_nvfp4_cuda(const void *, ggml_type, void *, float *, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, cudaStream_t) {
    GGML_ABORT("mmq-few nvfp4 not enabled in godzilla bridge");
}
void quantize_mmq_few_wmma_q8_1_cuda(const void *, ggml_type, void *, mmq_q8_1_ds_layout, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, cudaStream_t) {
    GGML_ABORT("mmq-few wmma not enabled in godzilla bridge");
}
void quantize_mmq_few_id_q8_1_cuda(const void *, ggml_type, const int32_t *, void *, int *, mmq_q8_1_ds_layout, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, void *, int64_t, int64_t, int64_t, ggml_type, cudaStream_t) {
    GGML_ABORT("mmq-few id not enabled in godzilla bridge");
}

// Include stock mmq-few.cu directly in this TU so we can call its internal launch helper cleanly.
#include "mmq-few.cu"
bool ggml_cuda_mmq_prec_src1_supported(ggml_prec) { return false; }
ggml_prec ggml_cuda_mmq_get_prec_src1(ggml_type, ggml_prec, int) { return GGML_PREC_Q8; }

extern "C" bool godzilla_mmq_few_should_use(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, const int cc) {
    if (src0 == nullptr || src1 == nullptr || dst == nullptr) return false;
    // Fast-path for Ampere/Ada/Hopper/Blackwell non-MoE Q4_K / Q3_K / Q5_K / Q6_K / Q8_0 / IQ4_NL / IQ4_XS
    if (src0->type != GGML_TYPE_Q4_K && src0->type != GGML_TYPE_Q3_K &&
        src0->type != GGML_TYPE_Q5_K && src0->type != GGML_TYPE_Q6_K &&
        src0->type != GGML_TYPE_Q8_0 && src0->type != GGML_TYPE_IQ4_NL &&
        src0->type != GGML_TYPE_IQ4_XS) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) return false;
    if (dst->type != GGML_TYPE_F32) return false;
    if (src0->ne[0] % QK_K != 0) return false;
    if (src0->nb[0] != ggml_type_size(src0->type) || src1->nb[0] != ggml_type_size(src1->type)) return false;
    const int64_t ncols = src1->ne[1];
    if (ncols < 2 || ncols > MMQ_FEW_MAX_NCG * MMQ_FEW_NCOLS) return false;
    const int min_ncols = ggml_cuda_mmq_few_min_ncols(src0->type, cc, src0->ne[0], false, false);
    if (min_ncols == 0 || ncols < min_ncols) return false;
    if (src1->ne[2] * src1->ne[3] > 65535) return false;
    const int ncg = mmq_few_ncg(ncols);
    const int nmt = mmq_few_nmt(src0->type, ncg, src0->ne[1], false);
    const int nunits_stage = mmq_few_nunits_stage(src0->type, ncg, nmt, false);
    if (src0->ne[0] % (nunits_stage * QK_K) != 0) return false;
    const int x_alignment = mmq_few_unaligned(src0->type, nunits_stage) ? (mmq_few_unit_size(src0->type) % 4 == 0 ? 4 : 2) : 16;
    return ggml_cuda_is_aligned(src0, x_alignment) && ggml_cuda_is_aligned(src1, 16);
}

extern "C" size_t godzilla_mmq_few_scratch_bytes(const ggml_tensor * src0, const ggml_tensor * src1) {
    const int64_t ncg = mmq_few_ncg(src1->ne[1]);
    const int64_t nunits = src1->ne[2] * src1->ne[3] * (src0->ne[0] / QK_K) * ncg;
    return (size_t) (nunits * MMQ_FEW_Q8_1_INT4) * sizeof(int4);
}

extern "C" void godzilla_mmq_few_compute(
        const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        void * scratch_q8_1, cudaStream_t stream) {
    const int64_t ne00 = src0->ne[0];
    const int64_t ne11 = src1->ne[1];
    const int64_t ne12 = src1->ne[2];
    const int64_t ne13 = src1->ne[3];
    const size_t ts1 = ggml_type_size(src1->type);
    const int ncg = mmq_few_ncg(ne11);

    quantize_mmq_few_q8_1_cuda(
        src1->data, src1->type, scratch_q8_1, mmq_few_ds_layout(src0->type), /*nvfp4_order =*/ false,
        ne00, src1->nb[1]/ts1, src1->nb[2]/ts1, src1->nb[3]/ts1, ne11, ne12, ne13, stream);

    const int4 * sq = (const int4 *) scratch_q8_1;
    switch (src0->type) {
        case GGML_TYPE_Q8_0:   launch_mul_mat_q_few_switch_ncg<GGML_TYPE_Q8_0>  (src0, src1, dst, sq, nullptr, nullptr, nullptr, 0, ncg, stream); break;
        case GGML_TYPE_Q3_K:   launch_mul_mat_q_few_switch_ncg<GGML_TYPE_Q3_K>  (src0, src1, dst, sq, nullptr, nullptr, nullptr, 0, ncg, stream); break;
        case GGML_TYPE_Q4_K:   launch_mul_mat_q_few_switch_ncg<GGML_TYPE_Q4_K>  (src0, src1, dst, sq, nullptr, nullptr, nullptr, 0, ncg, stream); break;
        case GGML_TYPE_Q5_K:   launch_mul_mat_q_few_switch_ncg<GGML_TYPE_Q5_K>  (src0, src1, dst, sq, nullptr, nullptr, nullptr, 0, ncg, stream); break;
        case GGML_TYPE_Q6_K:   launch_mul_mat_q_few_switch_ncg<GGML_TYPE_Q6_K>  (src0, src1, dst, sq, nullptr, nullptr, nullptr, 0, ncg, stream); break;
        case GGML_TYPE_IQ4_NL: launch_mul_mat_q_few_switch_ncg<GGML_TYPE_IQ4_NL>(src0, src1, dst, sq, nullptr, nullptr, nullptr, 0, ncg, stream); break;
        case GGML_TYPE_IQ4_XS: launch_mul_mat_q_few_switch_ncg<GGML_TYPE_IQ4_XS>(src0, src1, dst, sq, nullptr, nullptr, nullptr, 0, ncg, stream); break;
        default: GGML_ABORT("unsupported type in godzilla_mmq_few_compute");
    }
}

std::unique_ptr<ggml_cuda_pool> ggml_backend_cuda_context::new_pool_for_device(ggml_backend_cuda_context &, int, int) {
    GGML_ABORT("new_pool_for_device stub in mmq_few_bridge");
}
