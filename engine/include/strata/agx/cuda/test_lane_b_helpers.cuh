// include/strata/agx/cuda/test_lane_b_helpers.cuh - Test helper __global__ kernels relocated out of engine/tests/.
#pragma once
#include <cstdint>
#include <cuda_runtime.h>

// From engine/tests/cuda/lora_zero_tax_parity.cu
static __global__ void flip_vram_bit_kernel(uint8_t* ptr, uint64_t byte_offset, uint8_t bit_mask) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        ptr[byte_offset] ^= bit_mask;
    }
}

// From engine/src/core/boot_weight_crc_test.cu
static __global__ void async_pack_hcq_stress_kernel(uint8_t* __restrict__ dst, const uint8_t* __restrict__ src,
                                               size_t n, uint8_t xor_key, uint64_t delay_cycles) {
    const uint64_t t0 = clock64();
    while ((clock64() - t0) < delay_cycles) {}
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        dst[i] = static_cast<uint8_t>(src[i] ^ xor_key);
    }
}

// From engine/tests/test_zero_dram_gumbel_sampler_adversarial.cu
static __global__ void test_in_register_gumbel_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_tokens,
    int V,
    int num_draws,
    float temperature,
    bool greedy,
    uint64_t seed,
    uint32_t token_pos
) {
    int draw_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (draw_id >= num_draws) return;

    uint64_t cur_seed = seed + (uint64_t)draw_id * 104729ull;
    float max_val = -1e30f;
    int32_t best_idx = -1;

    for (int col = 0; col < V; ++col) {
        float raw = logits[col];
        float val;
        if (greedy || temperature <= 0.0f) {
            val = raw; // Pure unperturbed argmax
        } else {
            float g = gumbel_noise(cur_seed, token_pos, (uint32_t)col);
            val = (raw / temperature) + g;
        }

        if (val > max_val) {
            max_val = val;
            best_idx = col;
        } else if (val == max_val && (best_idx < 0 || col < best_idx)) {
            best_idx = col;
        }
    }

    out_tokens[draw_id] = best_idx;
}

// From engine/tests/test_zero_dram_gumbel_sampler_adversarial.cu
static __global__ void test_prng_independence_kernel(
    float* u_col0,
    float* u_col1,
    float* u_pos0,
    float* u_pos1,
    float* u_slot0,
    float* u_slot1,
    int N,
    uint64_t base_seed
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    // Dimension 1: Adjacent columns (col, col + 1) via Implementation Engineer native function
    u_col0[idx] = strata::kernels::philox_uniform(base_seed, 100, 0, (uint32_t)idx);
    u_col1[idx] = strata::kernels::philox_uniform(base_seed, 100, 0, (uint32_t)(idx + 1));

    // Dimension 2: Adjacent token positions (pos, pos + 1)
    u_pos0[idx] = strata::kernels::philox_uniform(base_seed, (uint64_t)idx, 0, 256);
    u_pos1[idx] = strata::kernels::philox_uniform(base_seed, (uint64_t)(idx + 1), 0, 256);

    // Dimension 3: Different slots/seeds (slot 0 vs slot 1)
    u_slot0[idx] = strata::kernels::philox_uniform(base_seed, 200, 0, (uint32_t)idx);
    u_slot1[idx] = strata::kernels::philox_uniform(base_seed + 0xDEADBEEFull, 200, 0, (uint32_t)idx);
}

// From engine/tests/test_zero_dram_gumbel_sampler_adversarial.cu
static __global__ void test_float_stability_kernel(
    float* unclamped_out,
    float* clamped_out,
    int* is_nan_unclamped,
    int* is_inf_unclamped,
    int* is_nan_clamped,
    int* is_inf_clamped
) {
    float edge_cases[6] = {0.0f, 1.0f, 1e-15f, 1.0f - 1e-15f, 1e-7f, 1.0f - 1e-7f};

    for (int i = 0; i < 6; ++i) {
        float u_raw = edge_cases[i];

        // Unclamped transformation
        float g_unclamped = -logf(-logf(u_raw));
        unclamped_out[i] = g_unclamped;
        if (isnan(g_unclamped)) is_nan_unclamped[i] = 1;
        if (isinf(g_unclamped)) is_inf_unclamped[i] = 1;

        // Clamped transformation: [1e-7f, 1.0f - 1e-7f]
        float u_clamped = fminf(fmaxf(u_raw, 1e-7f), 1.0f - 1e-7f);
        float g_clamped = -logf(-logf(u_clamped));
        clamped_out[i] = g_clamped;
        if (isnan(g_clamped)) is_nan_clamped[i] = 1;
        if (isinf(g_clamped)) is_inf_clamped[i] = 1;
    }
}
