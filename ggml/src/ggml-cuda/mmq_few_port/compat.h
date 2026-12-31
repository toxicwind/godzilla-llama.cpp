#pragma once
#include "ggml.h"
#ifndef GGML_TYPE_F8_E4M3
#define GGML_TYPE_F8_E4M3 ((ggml_type)99)
#endif
typedef uint8_t ggml_fp8_e4m3_t;
#ifndef GGML_PREC_UNDEFINED
#define GGML_PREC_UNDEFINED ((ggml_prec)-1)
#endif
#ifndef GGML_PREC_BF16
#define GGML_PREC_BF16 ((ggml_prec)95)
#endif
#ifndef GGML_PREC_Q8
#define GGML_PREC_Q8 ((ggml_prec)96)
#endif
#ifndef GGML_PREC_Q4
#define GGML_PREC_Q4 ((ggml_prec)97)
#endif
static inline ggml_prec ggml_prec_get_src(const ggml_tensor *, int) { return GGML_PREC_DEFAULT; }
static inline ggml_prec ggml_prec_get_acc(const ggml_tensor *) { return GGML_PREC_DEFAULT; }
#ifndef QR_TQ1_0
#define QR_TQ1_0 4
#define QI_TQ1_0 64
#define QR_TQ2_0 4
#define QI_TQ2_0 64
#endif
