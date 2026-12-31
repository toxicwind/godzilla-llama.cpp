#pragma once
#include <cstdlib>

// Opt-in runtime gate for staged glimmer-forge WHT-256 INT8 Tensor Core prefill.
// Default: OFF (0). Enable explicitly with GGML_CUDA_WHT_W8A8=1 for A/B tests.
static inline bool ggml_cuda_wht_w8a8_enabled() {
    static const bool enabled = []() {
        const char * env = std::getenv("GGML_CUDA_WHT_W8A8");
        return env != nullptr && env[0] == '1';
    }();
    return enabled;
}
