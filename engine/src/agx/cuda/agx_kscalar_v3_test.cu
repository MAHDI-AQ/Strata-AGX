// src/agx/cuda/agx_kscalar_v3_test.cu - Standalone CUDA Parity, Odd-Tail, Dual-Canary,
// Compute-Sanitizer & Cold-L2 Benchmark Suite for:
//   1. STRATA_PF_MOE_KSCALAR_V3=1 (4W x 2T BM=64 BN=64 BK=256 cp.async.cg IQ4_XS & Q4_K)
//   2. STRATA_MARLIN_M1_SPLITK2=1 (256-thr 8-warp K-parallel Marlin M=1 GU)
//   3. STRATA_DENSE_Q6K_NOSPILL=1 (0-reg-spill 0-ULP Q6_K K=2048 T=9..32 & Q8_0 T=17..32 / KMODE=0)
//   4. STRATA_ROUTER_FUSED_WIDE=1 (65-CTA 0-ULP redux.sync 256x8 router+aux+deterministic plan n=1..32)
//
// Modes:
//   (default)   Full correctness, edge-case, subnormal, poison, dual-canary, and graph-replay gate
//   --bench     Adds Cold-L2 CUDA-event microbenchmarks for kscalar v3 vs v2 and Marlin split-K=2

#include "strata/agx/cuda/moe_prefill_types.hpp"
#include "strata/agx/cuda/moe_wide_tc_agx.hpp"
#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/marlin_repack_agx.hpp"
#include "strata/agx/marlin_runtime_agx.hpp"
#include "strata/agx/moe_kqp_marlin_env.hpp"
#include "strata/core/geometry.hpp"
#include "strata/quant/types.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_IMPL_CPP
#include "strata/quant/strata-quant-common.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace strata::agx;
using namespace strata::agx::cuda;

constexpr int kEmbd = static_cast<int>(strata::core::kCompiledGeometry.n_embd);  // 2048
constexpr int kFF   = static_cast<int>(strata::core::kCompiledGeometry.n_ff);    // 512

constexpr int T_Q8_0   = static_cast<int>(strata::quant::Type::Q8_0);    // 8
constexpr int T_Q2_K   = static_cast<int>(strata::quant::Type::Q2_K);    // 10
constexpr int T_Q3_K   = static_cast<int>(strata::quant::Type::Q3_K);    // 11
constexpr int T_Q4_K   = static_cast<int>(strata::quant::Type::Q4_K);    // 12
constexpr int T_Q6_K   = static_cast<int>(strata::quant::Type::Q6_K);    // 14
constexpr int T_IQ4_XS = static_cast<int>(strata::quant::Type::IQ4_XS);  // 23

#define CK(expr) do {                                                                 \
    cudaError_t _e = (expr);                                                          \
    if (_e != cudaSuccess) {                                                          \
        std::fprintf(stderr, "CUDA FAIL [%s:%d]: %s (%s)\n",                          \
                     __FILE__, __LINE__, #expr, cudaGetErrorString(_e));              \
        std::exit(2);                                                                 \
    }                                                                                 \
} while (0)

#define CHECK(cond, msg, ...) do {                                                    \
    if (!(cond)) {                                                                    \
        std::fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__,           \
                     ##__VA_ARGS__);                                                  \
        std::exit(1);                                                                 \
    }                                                                                 \
} while (0)

void set_env_portable(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value && value[0]) setenv(name, value, 1);
    else unsetenv(name);
#endif
}

struct GuardedDevBuf {
    static constexpr size_t kCanaryBytes = 4096u;
    static constexpr uint8_t kCanaryByte = 0xA5u;
    uint8_t* raw = nullptr;
    size_t payload_bytes = 0;

    void alloc(size_t bytes) {
        free_buf();
        payload_bytes = bytes;
        const size_t total = kCanaryBytes + bytes + kCanaryBytes;
        CK(cudaMalloc(&raw, total));
        CK(cudaMemset(raw, kCanaryByte, kCanaryBytes));
        CK(cudaMemset(raw + kCanaryBytes, 0, bytes));
        CK(cudaMemset(raw + kCanaryBytes + bytes, kCanaryByte, kCanaryBytes));
        CK(cudaStreamSynchronize(nullptr));
    }

    void* ptr() const { return raw ? (raw + kCanaryBytes) : nullptr; }

    void check_canaries(const char* tag) const {
        if (!raw) return;
        std::vector<uint8_t> head(kCanaryBytes), tail(kCanaryBytes);
        CK(cudaMemcpy(head.data(), raw, kCanaryBytes, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(tail.data(), raw + kCanaryBytes + payload_bytes, kCanaryBytes, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < kCanaryBytes; ++i) {
            CHECK(head[i] == kCanaryByte, "%s head canary corrupted at +%zu (got 0x%02x)", tag, i, head[i]);
            CHECK(tail[i] == kCanaryByte, "%s tail canary corrupted at +%zu (got 0x%02x)", tag, i, tail[i]);
        }
    }

    void free_buf() {
        if (raw) {
            (void) cudaFree(raw);
            raw = nullptr;
            payload_bytes = 0;
        }
    }
    ~GuardedDevBuf() { free_buf(); }
};

struct alignas(4) HostQ81Block36 {
    uint16_t d;
    uint16_t s;
    int8_t   qs[32];
};
static_assert(sizeof(HostQ81Block36) == 36, "HostQ81Block36 must be 36 B");

uint16_t f32_to_fp16_bits(float v) {
    __half h = __float2half_rn(v);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, 2);
    return bits;
}

float fp16_bits_to_f32(uint16_t bits) {
    __half h;
    std::memcpy(&h, &bits, 2);
    return __half2float(h);
}

uint16_t f32_to_bf16_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    const uint32_t rounding_bias = 0x00007FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

float bf16_bits_to_f32(uint16_t h) {
    const uint32_t u = static_cast<uint32_t>(h) << 16;
    float v = 0.0f;
    std::memcpy(&v, &u, 4);
    return v;
}

struct Metrics {
    double max_abs = 0.0;
    double rel_rmse = 0.0;
    double cos_sim = 1.0;
    uint32_t max_ulp = 0u;
    int nonfinite = 0;
};

uint32_t f32_ulp_diff(float a, float b) {
    if (!std::isfinite(a) || !std::isfinite(b)) return 0xFFFFFFFFu;
    if (a == 0.0f && b == 0.0f) return 0u;
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, 4);
    std::memcpy(&ub, &b, 4);
    auto ord = [](uint32_t u) -> uint32_t {
        return (u & 0x80000000u) ? (~u) : (u | 0x80000000u);
    };
    const uint32_t oa = ord(ua), ob = ord(ub);
    return (oa >= ob) ? (oa - ob) : (ob - oa);
}

Metrics compare_f32(const float* got, const float* ref, size_t n) {
    Metrics m{};
    double sse = 0.0, sref = 0.0, sgot = 0.0, dot = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            ++m.nonfinite;
            continue;
        }
        const double g = static_cast<double>(got[i]);
        const double r = static_cast<double>(ref[i]);
        const double d = g - r;
        m.max_abs = std::max(m.max_abs, std::fabs(d));
        sse += d * d;
        sref += r * r;
        sgot += g * g;
        dot += g * r;
        m.max_ulp = std::max(m.max_ulp, f32_ulp_diff(got[i], ref[i]));
    }
    m.rel_rmse = std::sqrt(sse / std::max(sref, 1e-30));
    m.cos_sim = (sref > 1e-30 && sgot > 1e-30) ? (dot / std::sqrt(sref * sgot)) : 1.0;
    return m;
}

size_t quant_block_bytes(int t) {
    switch (t) {
        case T_Q8_0:   return 34u;
        case T_Q2_K:   return 84u;
        case T_Q3_K:   return 110u;
        case T_Q4_K:   return 144u;
        case T_Q6_K:   return 210u;
        case T_IQ4_XS: return 136u;
        default:       return 0u;
    }
}

std::vector<uint8_t> make_random_quant_blocks(int t, size_t n_blocks, uint32_t seed, bool subnormal_iq4_d = false) {
    const size_t bs = quant_block_bytes(t);
    std::vector<uint8_t> buf(n_blocks * bs, 0u);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> u8(0, 255);
    std::uniform_int_distribution<int> i8(-64, 63);
    std::uniform_real_distribution<float> fsc(0.002f, 0.025f);
    std::uniform_int_distribution<int> sub_d(0x0010, 0x03FF);  // non-zero FP16 subnormal exponent=0
    for (size_t b = 0; b < n_blocks; ++b) {
        uint8_t* p = buf.data() + b * bs;
        for (size_t i = 0; i < bs; ++i) p[i] = static_cast<uint8_t>(u8(rng));
        if (t == T_Q4_K) {
            const uint16_t d = f32_to_fp16_bits(fsc(rng) * 0.4f);
            const uint16_t dm = f32_to_fp16_bits(fsc(rng) * 0.25f);
            std::memcpy(p, &d, 2);
            std::memcpy(p + 2, &dm, 2);
        } else if (t == T_Q2_K) {
            const uint16_t d = subnormal_iq4_d
                ? static_cast<uint16_t>(sub_d(rng))
                : f32_to_fp16_bits(fsc(rng) * 0.45f);
            const uint16_t dm = f32_to_fp16_bits(fsc(rng) * 0.25f);
            std::memcpy(p + 80, &d, 2);
            std::memcpy(p + 82, &dm, 2);
        } else if (t == T_Q3_K) {
            const uint16_t d = subnormal_iq4_d
                ? static_cast<uint16_t>(sub_d(rng))
                : f32_to_fp16_bits(fsc(rng) * 0.35f);
            std::memcpy(p + 108, &d, 2);
        } else if (t == T_IQ4_XS) {
            const uint16_t d = subnormal_iq4_d
                ? static_cast<uint16_t>(sub_d(rng))
                : f32_to_fp16_bits(fsc(rng) * 0.08f);
            std::memcpy(p, &d, 2);
        } else if (t == T_Q6_K) {
            const uint16_t d = f32_to_fp16_bits(fsc(rng) * 0.35f);
            std::memcpy(p + 208, &d, 2);
            for (int i = 0; i < 16; ++i) {
                p[192 + i] = static_cast<uint8_t>(static_cast<int8_t>(i8(rng)));
            }
        } else if (t == T_Q8_0) {
            const uint16_t d = f32_to_fp16_bits(fsc(rng) * 0.5f);
            std::memcpy(p, &d, 2);
            for (int i = 0; i < 32; ++i) {
                p[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(i8(rng)));
            }
        }
    }
    return buf;
}

std::vector<HostQ81Block36> quantize_f32_to_q8_1_36(const std::vector<float>& x, int T, int K, bool poison_ds_y) {
    const int nb = K / 32;
    std::vector<HostQ81Block36> out(static_cast<size_t>(T) * static_cast<size_t>(nb));
    for (int t = 0; t < T; ++t) {
        for (int b = 0; b < nb; ++b) {
            const float* src = x.data() + static_cast<size_t>(t) * static_cast<size_t>(K) + static_cast<size_t>(b) * 32u;
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(src[i]));
            const float d = amax / 127.0f;
            const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
            HostQ81Block36& blk = out[static_cast<size_t>(t) * static_cast<size_t>(nb) + static_cast<size_t>(b)];
            blk.d = f32_to_fp16_bits(d);
            int sum = 0;
            for (int i = 0; i < 32; ++i) {
                const int q = std::max(-127, std::min(127, static_cast<int>(std::lrintf(src[i] * inv))));
                blk.qs[i] = static_cast<int8_t>(q);
                sum += q;
            }
            blk.s = poison_ds_y
                ? f32_to_fp16_bits(((t + b) & 1) ? 9999.0f : -9999.0f)
                : f32_to_fp16_bits(d * static_cast<float>(sum));
        }
    }
    return out;
}

// =================================================================================================
// Suite 1: STRATA_PF_MOE_KSCALAR_V3=1 (IQ4_XS / Q4_K, odd tails, blk.3 subnormal, non-16B IQ4_XS
//          offset edge fixup, DM16=0/1, RO_EF=0/1 memcmp==0, dual canaries, CUDA Graph 2x replay)
// =================================================================================================

void run_kscalar_v3_case(int gu_type, int d_type, int T, int n_exp, bool dm16,
                         bool subnormal_iq4_d, bool odd_align_off, cudaStream_t stream) {
    const size_t gu_row = static_cast<size_t>(kEmbd / 256) * quant_block_bytes(gu_type);
    const size_t d_row  = static_cast<size_t>(kFF / 256) * quant_block_bytes(d_type);
    const size_t pad_off = !odd_align_off ? 0u
        : (gu_type == T_IQ4_XS && d_type == T_IQ4_XS) ? 8u
        : (gu_type == T_Q2_K   && (d_type == T_Q2_K || d_type == T_IQ4_XS)) ? 4u
        : (gu_type == T_Q3_K   && (d_type == T_Q3_K || d_type == T_IQ4_XS)) ? 2u
        : 0u;
    const size_t up_off   = static_cast<size_t>(kFF) * gu_row + pad_off;
    const size_t down_off = (up_off + static_cast<size_t>(kFF) * gu_row + (d_type == T_IQ4_XS ? 7u : 0u)) &
                            ~(d_type == T_IQ4_XS ? size_t(7) : size_t(0));
    const size_t blob_bytes = down_off + static_cast<size_t>(kEmbd) * d_row;

    std::mt19937 rng(static_cast<uint32_t>(1001 + T * 37 + gu_type * 13 + d_type * 7 + (subnormal_iq4_d ? 99 : 0)));
    std::normal_distribution<float> nd(0.0f, 0.75f);

    std::vector<float> h_x_f32(static_cast<size_t>(T) * static_cast<size_t>(kEmbd));
    for (float& v : h_x_f32) v = nd(rng);
    std::vector<MarlinActQ81Block64> h_xa(static_cast<size_t>(T) * static_cast<size_t>(kEmbd / 64));
    CHECK(marlin_quantize_act_f32_to_q8_1_cpu(h_x_f32.data(), h_xa.data(), T, kEmbd),
          "quantize_act failed");

    // Ragged routing: top_k = 4 (or 8 when T is small) with uneven expert counts including empty & >64-row experts.
    const int top_k = 4;
    const int64_t n_rows = static_cast<int64_t>(T) * top_k;
    std::vector<std::vector<int32_t>> exp_rows(static_cast<size_t>(n_exp));
    std::uniform_int_distribution<int> edist(0, n_exp - 1);
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < top_k; ++k) {
            int e = (t < 65 && k == 0) ? 0 : ((n_exp >= 3 && k == 1 && (t & 3) == 0) ? 1 : edist(rng));
            if (n_exp >= 4 && e == n_exp - 1) e = 0;  // leave last expert empty to test 0-row expert.
            exp_rows[static_cast<size_t>(e)].push_back(t);
        }
    }
    std::vector<int32_t> h_off(static_cast<size_t>(n_exp + 1), 0);
    std::vector<int32_t> h_src;
    h_src.reserve(static_cast<size_t>(n_rows));
    for (int e = 0; e < n_exp; ++e) {
        h_off[static_cast<size_t>(e)] = static_cast<int32_t>(h_src.size());
        for (int32_t tok : exp_rows[static_cast<size_t>(e)]) h_src.push_back(tok);
    }
    h_off[static_cast<size_t>(n_exp)] = static_cast<int32_t>(h_src.size());

    std::vector<GuardedDevBuf> d_blobs(static_cast<size_t>(n_exp));
    std::vector<const uint8_t*> h_blob_ptrs(static_cast<size_t>(n_exp), nullptr);
    for (int e = 0; e < n_exp; ++e) {
        auto g_blk = make_random_quant_blocks(gu_type, static_cast<size_t>(kFF) * (kEmbd / 256),
                                              static_cast<uint32_t>(5000 + e * 3 + 0), subnormal_iq4_d);
        auto u_blk = make_random_quant_blocks(gu_type, static_cast<size_t>(kFF) * (kEmbd / 256),
                                              static_cast<uint32_t>(5000 + e * 3 + 1), subnormal_iq4_d);
        auto d_blk = make_random_quant_blocks(d_type, static_cast<size_t>(kEmbd) * (kFF / 256),
                                              static_cast<uint32_t>(5000 + e * 3 + 2), subnormal_iq4_d);
        std::vector<uint8_t> blob(blob_bytes, 0u);
        std::memcpy(blob.data(), g_blk.data(), g_blk.size());
        std::memcpy(blob.data() + up_off, u_blk.data(), u_blk.size());
        std::memcpy(blob.data() + down_off, d_blk.data(), d_blk.size());
        d_blobs[static_cast<size_t>(e)].alloc(blob_bytes);
        CK(cudaMemcpy(d_blobs[static_cast<size_t>(e)].ptr(), blob.data(), blob_bytes, cudaMemcpyHostToDevice));
        h_blob_ptrs[static_cast<size_t>(e)] = static_cast<const uint8_t*>(d_blobs[static_cast<size_t>(e)].ptr());
    }

    GuardedDevBuf d_xa, d_off, d_src, d_ha_v2, d_ha_v3, d_dm_v2, d_dm_v3, d_dm_ef1;
    d_xa.alloc(h_xa.size() * sizeof(MarlinActQ81Block64));
    d_off.alloc(h_off.size() * sizeof(int32_t));
    d_src.alloc(h_src.size() * sizeof(int32_t));
    const size_t ha_bytes = static_cast<size_t>(n_rows) * static_cast<size_t>(kFF / 64) * 80u;
    const size_t dm_bytes = static_cast<size_t>(n_rows) * static_cast<size_t>(kEmbd) * (dm16 ? sizeof(uint16_t) : sizeof(float));
    d_ha_v2.alloc(ha_bytes);
    d_ha_v3.alloc(ha_bytes);
    d_dm_v2.alloc(dm_bytes);
    d_dm_v3.alloc(dm_bytes);
    d_dm_ef1.alloc(dm_bytes);

    CK(cudaMemcpy(d_xa.ptr(), h_xa.data(), d_xa.payload_bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_off.ptr(), h_off.data(), d_off.payload_bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_src.ptr(), h_src.data(), d_src.payload_bytes, cudaMemcpyHostToDevice));
    CK(cudaStreamSynchronize(nullptr));

    bool dm16_used_v3 = false;
    AgxMoeNativeArgs a_v2{0, n_exp, h_blob_ptrs.data(), gu_type, d_type, gu_row, d_row, up_off, down_off,
                          n_exp, n_rows, static_cast<const int32_t*>(d_off.ptr()), d_xa.ptr(),
                          static_cast<const int32_t*>(d_src.ptr()), d_ha_v2.ptr(),
                          static_cast<float*>(d_dm_v2.ptr()), dm16, nullptr, false, stream, nullptr};
    AgxMoeNativeArgs a_v3 = a_v2;
    a_v3.ha = d_ha_v3.ptr();
    a_v3.dm = static_cast<float*>(d_dm_v3.ptr());
    a_v3.dm16_used = &dm16_used_v3;

    // Reference: kscalar v2 stage-by-stage (GU + Down with explicit dm16 flag).
    CHECK(try_moe_prefill_kscalar_gu_stage_agx(a_v2), "kscalar v2 gu stage failed");
    CHECK(try_moe_prefill_kscalar_down_stage_agx(a_v2, dm16), "kscalar v2 down stage failed");

    // Candidate: kscalar v3 stage-by-stage (RO_EF=0).
    set_env_portable("STRATA_MOE_RO_EVICT_FIRST", "0");
    reset_moe_kqp_marlin_env_for_tests();
    CHECK(try_moe_prefill_kscalar_v3_gu_stage_agx(a_v3), "kscalar v3 gu stage failed");
    CHECK(try_moe_prefill_kscalar_v3_down_stage_agx(a_v3, dm16), "kscalar v3 down stage failed");

    // Candidate with RO_EF=1: must be bit-identical (memcmp == 0) to RO_EF=0.
    set_env_portable("STRATA_MOE_RO_EVICT_FIRST", "1");
    reset_moe_kqp_marlin_env_for_tests();
    AgxMoeNativeArgs a_ef1 = a_v3;
    a_ef1.dm = static_cast<float*>(d_dm_ef1.ptr());
    CHECK(try_moe_prefill_kscalar_v3_gu_stage_agx(a_ef1), "kscalar v3 gu stage (RO_EF=1) failed");
    CHECK(try_moe_prefill_kscalar_v3_down_stage_agx(a_ef1, dm16), "kscalar v3 down stage (RO_EF=1) failed");
    CK(cudaStreamSynchronize(stream));

    set_env_portable("STRATA_MOE_RO_EVICT_FIRST", "0");
    reset_moe_kqp_marlin_env_for_tests();

    // Check canaries across every device buffer.
    d_ha_v2.check_canaries("ksv3 ha_v2");
    d_ha_v3.check_canaries("ksv3 ha_v3");
    d_dm_v2.check_canaries("ksv3 dm_v2");
    d_dm_v3.check_canaries("ksv3 dm_v3");
    d_dm_ef1.check_canaries("ksv3 dm_ef1");
    for (int e = 0; e < n_exp; ++e) d_blobs[static_cast<size_t>(e)].check_canaries("ksv3 blob");

    std::vector<uint8_t> h_v2(dm_bytes), h_v3(dm_bytes), h_ef1(dm_bytes);
    CK(cudaMemcpy(h_v2.data(), d_dm_v2.ptr(), dm_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_v3.data(), d_dm_v3.ptr(), dm_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_ef1.data(), d_dm_ef1.ptr(), dm_bytes, cudaMemcpyDeviceToHost));

    CHECK(std::memcmp(h_v3.data(), h_ef1.data(), dm_bytes) == 0,
          "kscalar v3 RO_EF=0 vs RO_EF=1 mismatch (gu=%d d=%d T=%d dm16=%d)", gu_type, d_type, T, dm16 ? 1 : 0);

    std::vector<float> f_v2(static_cast<size_t>(n_rows) * kEmbd);
    std::vector<float> f_v3(static_cast<size_t>(n_rows) * kEmbd);
    if (dm16) {
        const auto* p2 = reinterpret_cast<const uint16_t*>(h_v2.data());
        const auto* p3 = reinterpret_cast<const uint16_t*>(h_v3.data());
        for (size_t i = 0; i < f_v2.size(); ++i) {
            f_v2[i] = fp16_bits_to_f32(p2[i]);
            f_v3[i] = fp16_bits_to_f32(p3[i]);
        }
    } else {
        std::memcpy(f_v2.data(), h_v2.data(), dm_bytes);
        std::memcpy(f_v3.data(), h_v3.data(), dm_bytes);
    }

    const Metrics m = compare_f32(f_v3.data(), f_v2.data(), f_v2.size());
    // Subnormal guard: ensure subnormal IQ4_XS scales actually produce non-zero output (not FTZ-zeroed).
    double max_mag = 0.0;
    for (float v : f_v3) max_mag = std::max(max_mag, static_cast<double>(std::fabs(v)));
    CHECK(max_mag > 0.0, "kscalar v3 produced all-zero output (gu=%d d=%d T=%d subnorm=%d)",
          gu_type, d_type, T, subnormal_iq4_d ? 1 : 0);
    // Strict 0-ULP contract: both FP32 and DM16 outputs must match fixed kscalar v2 at max_ulp == 0.
    CHECK(m.nonfinite == 0 && m.max_ulp == 0u,
          "kscalar v3 0-ULP parity FAIL vs kscalar v2 (gu=%d d=%d T=%d dm16=%d sub=%d odd=%d): max_ulp=%u max_abs=%.3e rel_rmse=%.3e nf=%d",
          gu_type, d_type, T, dm16 ? 1 : 0, subnormal_iq4_d ? 1 : 0, odd_align_off ? 1 : 0,
          m.max_ulp, m.max_abs, m.rel_rmse, m.nonfinite);

    // CUDA Graph capture + 2x replay self-determinism check on native entry point (when !dm16).
    if (!dm16 && T == 65 && !subnormal_iq4_d && !odd_align_off) {
        GuardedDevBuf d_g1, d_g2;
        d_g1.alloc(dm_bytes);
        d_g2.alloc(dm_bytes);
        AgxMoeNativeArgs ag = a_v3;
        ag.dm = static_cast<float*>(d_g1.ptr());
        ag.dm16_want = false;
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t gexec = nullptr;
        CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
        CHECK(try_moe_prefill_kscalar_v3_native_agx(ag, true), "kscalar v3 graph capture launch failed");
        CK(cudaStreamEndCapture(stream, &graph));
        CK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));
        CK(cudaGraphLaunch(gexec, stream));
        CK(cudaStreamSynchronize(stream));
        std::vector<uint8_t> hg1(dm_bytes), hg2(dm_bytes);
        CK(cudaMemcpy(hg1.data(), d_g1.ptr(), dm_bytes, cudaMemcpyDeviceToHost));
        CK(cudaMemsetAsync(d_g1.ptr(), 0, dm_bytes, stream));
        CK(cudaGraphLaunch(gexec, stream));
        CK(cudaStreamSynchronize(stream));
        CK(cudaMemcpy(hg2.data(), d_g1.ptr(), dm_bytes, cudaMemcpyDeviceToHost));
        CHECK(std::memcmp(hg1.data(), hg2.data(), dm_bytes) == 0,
              "kscalar v3 CUDA Graph 2x replay non-deterministic (gu=%d d=%d)", gu_type, d_type);
        CHECK(std::memcmp(hg1.data(), h_v3.data(), dm_bytes) == 0,
              "kscalar v3 CUDA Graph replay != eager (gu=%d d=%d)", gu_type, d_type);
        d_g1.check_canaries("ksv3 graph");
        CK(cudaGraphExecDestroy(gexec));
        CK(cudaGraphDestroy(graph));
    }

    std::printf("  [PASS] kscalar_v3 gu=%2d d=%2d T=%3d dm16=%d sub=%d odd=%d | max_ulp=%u rel_rmse=%.2e cos=%.7f max_abs=%.2e\n",
                gu_type, d_type, T, dm16 ? 1 : 0, subnormal_iq4_d ? 1 : 0, odd_align_off ? 1 : 0,
                m.max_ulp, m.rel_rmse, m.cos_sim, m.max_abs);
}

void suite_1_kscalar_v3(cudaStream_t stream) {
    std::printf("=== Suite 1: STRATA_PF_MOE_KSCALAR_V3=1 (40/40: IQ4_XS, Q4_K, Q3_K, Q2_K) ===\n");
    CHECK(moe_prefill_kscalar_v3_supported_agx(T_IQ4_XS, T_IQ4_XS, true), "kscalar v3 IQ4_XS not supported");
    CHECK(moe_prefill_kscalar_v3_supported_agx(T_Q4_K,   T_Q4_K,   true), "kscalar v3 Q4_K not supported");
    CHECK(moe_prefill_kscalar_v3_supported_agx(T_Q3_K,   T_IQ4_XS, true), "kscalar v3 Q3_K/IQ4_XS not supported");
    CHECK(moe_prefill_kscalar_v3_supported_agx(T_Q3_K,   T_Q4_K,   true), "kscalar v3 Q3_K/Q4_K not supported");
    CHECK(moe_prefill_kscalar_v3_supported_agx(T_Q2_K,   T_IQ4_XS, true), "kscalar v3 Q2_K/IQ4_XS not supported");
    CHECK(!moe_prefill_kscalar_v3_supported_agx(T_IQ4_XS, T_IQ4_XS, false), "kscalar v3 default=0 violated");
    CHECK(!moe_prefill_kscalar_v3_supported_agx(T_Q3_K,   T_IQ4_XS, false), "kscalar v3 Q3_K default=0 violated");
    CHECK(!moe_prefill_kscalar_v3_supported_agx(T_Q2_K,   T_IQ4_XS, false), "kscalar v3 Q2_K default=0 violated");

    for (int T : {1, 7, 63, 65, 129}) {
        run_kscalar_v3_case(T_IQ4_XS, T_IQ4_XS, T, 6, false, false, false, stream);
        run_kscalar_v3_case(T_Q4_K,   T_Q4_K,   T, 6, false, false, false, stream);
        run_kscalar_v3_case(T_Q3_K,   T_IQ4_XS, T, 6, false, false, false, stream);
        run_kscalar_v3_case(T_Q2_K,   T_IQ4_XS, T, 6, false, false, false, stream);
    }
    // Mixed pairs + pure Q3_K / Q2_K Down + DM16 FP16 down + subnormals + non-16B boundary fixups (8B/4B/2B).
    run_kscalar_v3_case(T_IQ4_XS, T_Q4_K,   65, 6, true,  false, false, stream);
    run_kscalar_v3_case(T_Q4_K,   T_IQ4_XS, 65, 6, true,  false, false, stream);
    run_kscalar_v3_case(T_Q3_K,   T_Q4_K,   65, 6, false, false, false, stream);
    run_kscalar_v3_case(T_Q3_K,   T_Q4_K,   65, 6, true,  false, false, stream);
    run_kscalar_v3_case(T_Q3_K,   T_Q3_K,   33, 4, false, false, false, stream);
    run_kscalar_v3_case(T_Q3_K,   T_Q3_K,   65, 6, true,  false, false, stream);
    run_kscalar_v3_case(T_Q2_K,   T_Q2_K,   33, 4, false, false, false, stream);
    run_kscalar_v3_case(T_Q2_K,   T_Q2_K,   65, 6, true,  false, false, stream);
    run_kscalar_v3_case(T_IQ4_XS, T_IQ4_XS, 33, 4, false, true,  false, stream);
    run_kscalar_v3_case(T_Q3_K,   T_IQ4_XS, 33, 4, false, true,  false, stream);
    run_kscalar_v3_case(T_Q2_K,   T_IQ4_XS, 33, 4, false, true,  false, stream);
    run_kscalar_v3_case(T_IQ4_XS, T_IQ4_XS, 33, 4, false, false, true,  stream);
    run_kscalar_v3_case(T_Q3_K,   T_Q3_K,   33, 4, false, false, true,  stream);
    run_kscalar_v3_case(T_Q2_K,   T_Q2_K,   33, 4, false, false, true,  stream);
}

// =================================================================================================
// Suite 2: STRATA_MARLIN_M1_SPLITK2=1 (8-warp K-parallel M=1 GU vs split_k=1, ds.y=+9999 poison,
//          CUDA Graph 2x replay memcmp==0, dual canaries)
// =================================================================================================

void run_marlin_splitk2_case(int wt, int T, cudaStream_t stream) {
    const int n_groups = (T == 1) ? 8 : 24;
    const int n_entries = T * 8;
    const size_t gu_marlin_b = marlin_v2_payload_bytes(wt, kFF, kEmbd);
    const size_t d_marlin_b  = marlin_v2_payload_bytes(wt, kEmbd, kFF);
    const size_t marlin_up_off   = gu_marlin_b;
    const size_t marlin_down_off = 2u * gu_marlin_b;
    const size_t slot_bytes      = marlin_down_off + d_marlin_b;
    const size_t raw_gu_row      = static_cast<size_t>(kEmbd / 256) * quant_block_bytes(wt);
    const size_t raw_d_row       = static_cast<size_t>(kFF / 256) * quant_block_bytes(wt);

    std::mt19937 rng(static_cast<uint32_t>(7001 + wt * 19 + T * 5));
    std::normal_distribution<float> nd(0.0f, 0.7f);

    std::vector<float> h_x_f32(static_cast<size_t>(T) * kEmbd);
    for (float& v : h_x_f32) v = nd(rng);
    // Poison ds.y = +/-9999.0f to verify Marlin Q4_K M=1 split_k=2 ignores ds.y cleanly.
    auto h_x_q8 = quantize_f32_to_q8_1_36(h_x_f32, T, kEmbd, true);

    std::vector<int32_t> h_grp_start(static_cast<size_t>(n_groups + 1), 0);
    std::vector<int32_t> h_ent_tok(static_cast<size_t>(n_entries), 0);
    std::vector<int32_t> h_ent_dst(static_cast<size_t>(n_entries), 0);
    int cur = 0;
    for (int g = 0; g < n_groups; ++g) {
        h_grp_start[static_cast<size_t>(g)] = cur;
        const int rem_g = n_groups - g;
        const int rem_e = n_entries - cur;
        const int cnt = (g == n_groups - 1) ? rem_e : std::max(1, rem_e / rem_g);
        for (int k = 0; k < cnt; ++k) {
            h_ent_tok[static_cast<size_t>(cur)] = (cur) % T;
            h_ent_dst[static_cast<size_t>(cur)] = cur;
            ++cur;
        }
    }
    h_grp_start[static_cast<size_t>(n_groups)] = cur;

    // Allocate one contiguous arena holding n_groups sealed Marlin expert slots.
    GuardedDevBuf d_arena;
    d_arena.alloc(static_cast<size_t>(n_groups) * slot_bytes);
    const uintptr_t arena_base = reinterpret_cast<uintptr_t>(d_arena.ptr());
    std::vector<unsigned long long> h_grp_ptr(static_cast<size_t>(n_groups), 0ull);
    std::vector<std::pair<uintptr_t, int16_t>> reg_slots;
    reg_slots.reserve(static_cast<size_t>(n_groups));

    for (int g = 0; g < n_groups; ++g) {
        auto raw_g = make_random_quant_blocks(wt, static_cast<size_t>(kFF) * (kEmbd / 256), 8100u + g * 3u + 0u);
        auto raw_u = make_random_quant_blocks(wt, static_cast<size_t>(kFF) * (kEmbd / 256), 8100u + g * 3u + 1u);
        auto raw_d = make_random_quant_blocks(wt, static_cast<size_t>(kEmbd) * (kFF / 256), 8100u + g * 3u + 2u);
        std::vector<uint8_t> slot_buf(slot_bytes, 0u);
        if (wt == T_Q4_K) {
            CHECK(repack_q4_k_to_marlin_v2(raw_g.data(), reinterpret_cast<MarlinTileQ4K*>(slot_buf.data()), kFF, kEmbd), "repack g");
            CHECK(repack_q4_k_to_marlin_v2(raw_u.data(), reinterpret_cast<MarlinTileQ4K*>(slot_buf.data() + marlin_up_off), kFF, kEmbd), "repack u");
            CHECK(repack_q4_k_to_marlin_v2(raw_d.data(), reinterpret_cast<MarlinTileQ4K*>(slot_buf.data() + marlin_down_off), kEmbd, kFF), "repack d");
        } else {
            CHECK(repack_iq4_xs_to_marlin_v2(raw_g.data(), reinterpret_cast<MarlinTileIQ4XS*>(slot_buf.data()), kFF, kEmbd), "repack g");
            CHECK(repack_iq4_xs_to_marlin_v2(raw_u.data(), reinterpret_cast<MarlinTileIQ4XS*>(slot_buf.data() + marlin_up_off), kFF, kEmbd), "repack u");
            CHECK(repack_iq4_xs_to_marlin_v2(raw_d.data(), reinterpret_cast<MarlinTileIQ4XS*>(slot_buf.data() + marlin_down_off), kEmbd, kFF), "repack d");
        }
        const size_t off = static_cast<size_t>(g) * slot_bytes;
        CK(cudaMemcpy(static_cast<uint8_t*>(d_arena.ptr()) + off, slot_buf.data(), slot_bytes, cudaMemcpyHostToDevice));
        const uintptr_t sp = arena_base + off;
        h_grp_ptr[static_cast<size_t>(g)] = static_cast<unsigned long long>(sp);
        reg_slots.emplace_back(sp, static_cast<int16_t>(0));
    }

    int dev = 0;
    CK(cudaGetDevice(&dev));
    marlin_clear_runtime_for_tests_agx();
    MarlinLayerSpec spec{};
    spec.on = true;
    spec.gu_type = wt;
    spec.d_type = wt;
    spec.n_embd = kEmbd;
    spec.n_ff = kFF;
    spec.marlin_up_off = marlin_up_off;
    spec.marlin_down_off = marlin_down_off;
    spec.slot_bytes = slot_bytes;
    marlin_set_layers_agx({spec});
    marlin_register_device_slots_agx(dev, arena_base, arena_base + static_cast<size_t>(n_groups) * slot_bytes, reg_slots);

    const size_t fa = ((static_cast<size_t>(n_entries) * kFF * sizeof(float)) + 255u) & ~size_t(255u);
    const size_t hq_bytes = static_cast<size_t>(n_entries) * static_cast<size_t>(kFF / 32) * sizeof(HostQ81Block36);
    const size_t scratch_bytes = 3u * fa + hq_bytes;
    const size_t out_bytes = static_cast<size_t>(n_entries) * kEmbd * sizeof(float);

    GuardedDevBuf d_grp_ptr, d_grp_start, d_ngrp, d_ent_dst, d_ent_tok, d_x, d_scratch, d_out1, d_out2, d_outg;
    d_grp_ptr.alloc(h_grp_ptr.size() * sizeof(unsigned long long));
    d_grp_start.alloc(h_grp_start.size() * sizeof(int32_t));
    d_ngrp.alloc(sizeof(int32_t));
    d_ent_dst.alloc(h_ent_dst.size() * sizeof(int32_t));
    d_ent_tok.alloc(h_ent_tok.size() * sizeof(int32_t));
    d_x.alloc(h_x_q8.size() * sizeof(HostQ81Block36));
    d_scratch.alloc(scratch_bytes);
    d_out1.alloc(out_bytes);
    d_out2.alloc(out_bytes);
    d_outg.alloc(out_bytes);

    CK(cudaMemcpy(d_grp_ptr.ptr(), h_grp_ptr.data(), d_grp_ptr.payload_bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_grp_start.ptr(), h_grp_start.data(), d_grp_start.payload_bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ngrp.ptr(), &n_groups, sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ent_dst.ptr(), h_ent_dst.data(), d_ent_dst.payload_bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ent_tok.ptr(), h_ent_tok.data(), d_ent_tok.payload_bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_x.ptr(), h_x_q8.data(), d_x.payload_bytes, cudaMemcpyHostToDevice));
    CK(cudaStreamSynchronize(nullptr));

    MoeDecodeShortMmaArgs args{};
    args.gu_type = wt;
    args.d_type = wt;
    args.n_embd = kEmbd;
    args.n_ff = kFF;
    args.gu_row_bytes = raw_gu_row;
    args.d_row_bytes = raw_d_row;
    args.up_off = static_cast<size_t>(kFF) * raw_gu_row;
    args.down_off = 2u * args.up_off;
    args.blob_bytes = args.down_off + static_cast<size_t>(kEmbd) * raw_d_row;
    args.grp_ptr = static_cast<const unsigned long long*>(d_grp_ptr.ptr());
    args.grp_start = static_cast<const int32_t*>(d_grp_start.ptr());
    args.n_groups = static_cast<const int32_t*>(d_ngrp.ptr());
    args.ent_dst = static_cast<const int32_t*>(d_ent_dst.ptr());
    args.ent_tok = static_cast<const int32_t*>(d_ent_tok.ptr());
    args.cap_groups = n_groups;
    args.cap_entries = n_entries;
    args.x_q8_1 = d_x.ptr();
    args.scratch = d_scratch.ptr();
    args.out = static_cast<float*>(d_out1.ptr());
    args.stream = stream;

    // Reference: split_k=1 (STRATA_MARLIN_M1_SPLITK2=0).
    set_env_portable("STRATA_MARLIN_M1_SPLITK2", "0");
    reset_moe_kqp_marlin_env_for_tests();
    CHECK(try_moe_decode_marlin_agx(args, true), "Marlin split_k=1 failed");
    CK(cudaStreamSynchronize(stream));
    std::vector<HostQ81Block36> hq1(hq_bytes / sizeof(HostQ81Block36));
    CK(cudaMemcpy(hq1.data(), static_cast<uint8_t*>(d_scratch.ptr()) + 3u * fa, hq_bytes, cudaMemcpyDeviceToHost));

    // Candidate: split_k=2 (STRATA_MARLIN_M1_SPLITK2=1).
    set_env_portable("STRATA_MARLIN_M1_SPLITK2", "1");
    reset_moe_kqp_marlin_env_for_tests();
    args.out = static_cast<float*>(d_out2.ptr());
    CHECK(try_moe_decode_marlin_agx(args, true), "Marlin split_k=2 failed");
    CK(cudaStreamSynchronize(stream));
    std::vector<HostQ81Block36> hq2(hq_bytes / sizeof(HostQ81Block36));
    CK(cudaMemcpy(hq2.data(), static_cast<uint8_t*>(d_scratch.ptr()) + 3u * fa, hq_bytes, cudaMemcpyDeviceToHost));

    // Verify Q8_1 hq[] differs by at most 1 quantization step (reassociation <= 1e-5 -> <= 1 step).
    int max_qstep = 0;
    for (size_t b = 0; b < hq1.size(); ++b) {
        for (int i = 0; i < 32; ++i) {
            max_qstep = std::max(max_qstep, std::abs(static_cast<int>(hq1[b].qs[i]) - static_cast<int>(hq2[b].qs[i])));
        }
    }
    std::vector<float> ho1(static_cast<size_t>(n_entries) * kEmbd);
    std::vector<float> ho2(static_cast<size_t>(n_entries) * kEmbd);
    CK(cudaMemcpy(ho1.data(), d_out1.ptr(), out_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(ho2.data(), d_out2.ptr(), out_bytes, cudaMemcpyDeviceToHost));
    const Metrics m = compare_f32(ho2.data(), ho1.data(), ho1.size());
    CHECK(m.nonfinite == 0 && max_qstep <= 1 && m.rel_rmse <= 5e-4 && m.cos_sim >= 0.99999,
          "Marlin split_k=2 parity FAIL (wt=%d T=%d): max_qstep=%d max_abs=%.3e rel_rmse=%.3e nf=%d",
          wt, T, max_qstep, m.max_abs, m.rel_rmse, m.nonfinite);

    // CUDA Graph capture + 2x replay bit-exact self-determinism (memcmp == 0).
    args.out = static_cast<float*>(d_outg.ptr());
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t gexec = nullptr;
    CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
    CHECK(try_moe_decode_marlin_agx(args, true), "Marlin split_k=2 graph capture failed");
    CK(cudaStreamEndCapture(stream, &graph));
    CK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));
    CK(cudaGraphLaunch(gexec, stream));
    CK(cudaStreamSynchronize(stream));
    std::vector<uint8_t> hg1(out_bytes), hg2(out_bytes);
    CK(cudaMemcpy(hg1.data(), d_outg.ptr(), out_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemsetAsync(d_outg.ptr(), 0, out_bytes, stream));
    CK(cudaGraphLaunch(gexec, stream));
    CK(cudaStreamSynchronize(stream));
    CK(cudaMemcpy(hg2.data(), d_outg.ptr(), out_bytes, cudaMemcpyDeviceToHost));
    CHECK(std::memcmp(hg1.data(), hg2.data(), out_bytes) == 0,
          "Marlin split_k=2 graph 2x replay non-deterministic (wt=%d T=%d)", wt, T);
    CHECK(std::memcmp(hg1.data(), ho2.data(), out_bytes) == 0,
          "Marlin split_k=2 graph replay != eager (wt=%d T=%d)", wt, T);

    CK(cudaGraphExecDestroy(gexec));
    CK(cudaGraphDestroy(graph));

    d_arena.check_canaries("marlin arena");
    d_scratch.check_canaries("marlin scratch");
    d_out1.check_canaries("marlin out1");
    d_out2.check_canaries("marlin out2");
    d_outg.check_canaries("marlin outg");

    set_env_portable("STRATA_MARLIN_M1_SPLITK2", "0");
    reset_moe_kqp_marlin_env_for_tests();
    marlin_clear_runtime_for_tests_agx();

    std::printf("  [PASS] marlin_m1_splitk2 wt=%2d T=%d (ds.y=+-9999 poison) | max_qstep=%d rel_rmse=%.2e max_abs=%.2e graph=memcmp0\n",
                wt, T, max_qstep, m.rel_rmse, m.max_abs);
}

void suite_2_marlin_splitk2(cudaStream_t stream) {
    std::printf("=== Suite 2: STRATA_MARLIN_M1_SPLITK2=1 (8-Warp K-Parallel M=1 GU) ===\n");
    for (int wt : {T_Q4_K, T_IQ4_XS}) {
        run_marlin_splitk2_case(wt, 1, stream);
        run_marlin_splitk2_case(wt, 5, stream);
    }
}

// =================================================================================================
// Suite 3: STRATA_DENSE_Q6K_NOSPILL=1 (Q6_K K=2048 T=9..32 incl. +2B unaligned base & odd n_out,
//          Q8_0 KMODE=1/2/0 T=17..32 & n_out=16384 evict_first gate, exact CPU ref, graph replay)
// =================================================================================================

void cpu_ref_q6k_q81(const uint8_t* w, const HostQ81Block36* xq, float* y, int n_in, int n_out, int T) {
    const int n_sb = n_in / 256;
    const size_t row_bytes = static_cast<size_t>(n_sb) * 210u;
    const int nb32 = n_in / 32;
    for (int t = 0; t < T; ++t) {
        const HostQ81Block36* xt = xq + static_cast<size_t>(t) * static_cast<size_t>(nb32);
        for (int r = 0; r < n_out; ++r) {
            const uint8_t* rp = w + static_cast<size_t>(r) * row_bytes;
            double acc = 0.0;
            for (int sb = 0; sb < n_sb; ++sb) {
                const uint8_t* blk = rp + static_cast<size_t>(sb) * 210u;
                const uint8_t* ql = blk;
                const uint8_t* qh = blk + 128;
                const int8_t*  sc = reinterpret_cast<const int8_t*>(blk + 192);
                uint16_t d_bits = 0;
                std::memcpy(&d_bits, blk + 208, 2);
                const float d = fp16_bits_to_f32(d_bits);
                double sb_sum = 0.0;
                for (int n = 0; n < 2; ++n) {
                    const uint8_t* ql_n = ql + n * 64;
                    const uint8_t* qh_n = qh + n * 32;
                    const int8_t*  sc_n = sc + n * 8;
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const int q1 = static_cast<int>((ql_n[l +  0] & 0xFu) | (((qh_n[l] >> 0) & 3u) << 4)) - 32;
                        const int q2 = static_cast<int>((ql_n[l + 32] & 0xFu) | (((qh_n[l] >> 2) & 3u) << 4)) - 32;
                        const int q3 = static_cast<int>((ql_n[l +  0] >> 4)   | (((qh_n[l] >> 4) & 3u) << 4)) - 32;
                        const int q4 = static_cast<int>((ql_n[l + 32] >> 4)   | (((qh_n[l] >> 6) & 3u) << 4)) - 32;
                        const int b0 = sb * 8 + n * 4;
                        sb_sum += static_cast<double>(sc_n[is + 0]) * fp16_bits_to_f32(xt[b0 + 0].d) * (q1 * xt[b0 + 0].qs[l]);
                        sb_sum += static_cast<double>(sc_n[is + 2]) * fp16_bits_to_f32(xt[b0 + 1].d) * (q2 * xt[b0 + 1].qs[l]);
                        sb_sum += static_cast<double>(sc_n[is + 4]) * fp16_bits_to_f32(xt[b0 + 2].d) * (q3 * xt[b0 + 2].qs[l]);
                        sb_sum += static_cast<double>(sc_n[is + 6]) * fp16_bits_to_f32(xt[b0 + 3].d) * (q4 * xt[b0 + 3].qs[l]);
                    }
                }
                acc += static_cast<double>(d) * sb_sum;
            }
            y[static_cast<size_t>(t) * static_cast<size_t>(n_out) + static_cast<size_t>(r)] = static_cast<float>(acc);
        }
    }
}

void cpu_ref_q80_q81(const uint8_t* w, const HostQ81Block36* xq, float* y, int n_in, int n_out, int T) {
    const int nb = n_in / 32;
    const size_t row_bytes = static_cast<size_t>(nb) * 34u;
    for (int t = 0; t < T; ++t) {
        const HostQ81Block36* xt = xq + static_cast<size_t>(t) * static_cast<size_t>(nb);
        for (int r = 0; r < n_out; ++r) {
            const uint8_t* rp = w + static_cast<size_t>(r) * row_bytes;
            double acc = 0.0;
            for (int b = 0; b < nb; ++b) {
                const uint8_t* blk = rp + static_cast<size_t>(b) * 34u;
                uint16_t dw_bits = 0;
                std::memcpy(&dw_bits, blk, 2);
                const float dw = fp16_bits_to_f32(dw_bits);
                const float dx = fp16_bits_to_f32(xt[b].d);
                const int8_t* wq = reinterpret_cast<const int8_t*>(blk + 2);
                int dot = 0;
                for (int i = 0; i < 32; ++i) dot += static_cast<int>(wq[i]) * static_cast<int>(xt[b].qs[i]);
                acc += static_cast<double>(dw) * static_cast<double>(dx) * static_cast<double>(dot);
            }
            y[static_cast<size_t>(t) * static_cast<size_t>(n_out) + static_cast<size_t>(r)] = static_cast<float>(acc);
        }
    }
}

void run_dense_nospill_case(int ggml_type, int n_in, int n_out, int T, size_t base_shift, cudaStream_t stream) {
    const size_t blks_per_row = static_cast<size_t>(n_in) / ((ggml_type == T_Q6_K) ? 256u : 32u);
    auto h_w = make_random_quant_blocks(ggml_type, static_cast<size_t>(n_out) * blks_per_row,
                                        static_cast<uint32_t>(3001 + ggml_type * 17 + n_in + n_out + T));
    std::mt19937 rng(static_cast<uint32_t>(4001 + T * 13 + n_in));
    std::normal_distribution<float> nd(0.0f, 0.8f);
    std::vector<float> h_xf(static_cast<size_t>(T) * static_cast<size_t>(n_in));
    for (float& v : h_xf) v = nd(rng);
    auto h_xq = quantize_f32_to_q8_1_36(h_xf, T, n_in, false);

    GuardedDevBuf d_w, d_xq, d_y;
    d_w.alloc(h_w.size() + base_shift);
    d_xq.alloc(h_xq.size() * sizeof(HostQ81Block36));
    d_y.alloc(static_cast<size_t>(T) * static_cast<size_t>(n_out) * sizeof(float));
    CK(cudaMemcpy(static_cast<uint8_t*>(d_w.ptr()) + base_shift, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_xq.ptr(), h_xq.data(), d_xq.payload_bytes, cudaMemcpyHostToDevice));
    CK(cudaStreamSynchronize(nullptr));

    const void* w_ptr = static_cast<const uint8_t*>(d_w.ptr()) + base_shift;
    const int chunks = n_in >> 8;
    const bool expect_ok = !(ggml_type == T_Q8_0 && chunks > 4 && chunks != 8 && T > 8 && T <= 16);
    const bool got_ok = try_dense_exact_nospill_cuda_agx(ggml_type, w_ptr, d_xq.ptr(), static_cast<float*>(d_y.ptr()),
                                                         n_in, n_out, T, stream, true);
    if (!expect_ok) {
        CHECK(!got_ok, "try_dense_exact_nospill_cuda_agx unexpectedly accepted (type=%d K=%d N=%d T=%d)",
              ggml_type, n_in, n_out, T);
        std::printf("  [PASS] dense_nospill decline type=%2d K=%4d N=%5d T=%2d (avoids 2x HBM grid.y=2)\n",
                    ggml_type, n_in, n_out, T);
        return;
    }
    CHECK(got_ok, "try_dense_exact_nospill_cuda_agx failed (type=%d K=%d N=%d T=%d)", ggml_type, n_in, n_out, T);
    CK(cudaStreamSynchronize(stream));
    d_w.check_canaries("dense_nospill w");
    d_y.check_canaries("dense_nospill y");

    std::vector<float> h_got(static_cast<size_t>(T) * static_cast<size_t>(n_out));
    CK(cudaMemcpy(h_got.data(), d_y.ptr(), d_y.payload_bytes, cudaMemcpyDeviceToHost));

    // Verify all elements in h_got are finite (including rows >= 256 when n_out=16384).
    int full_nonfinite = 0;
    for (float v : h_got) {
        if (!std::isfinite(v)) ++full_nonfinite;
    }
    CHECK(full_nonfinite == 0, "dense_nospill non-finite outputs (type=%d K=%d N=%d T=%d nf=%d)",
          ggml_type, n_in, n_out, T, full_nonfinite);

    // Check against exact CPU reference (head 256 rows + tail 256 rows when n_out > 256).
    const int ref_rows = std::min(n_out, 256);
    std::vector<float> h_ref(static_cast<size_t>(T) * static_cast<size_t>(ref_rows));
    if (ggml_type == T_Q6_K) cpu_ref_q6k_q81(h_w.data(), h_xq.data(), h_ref.data(), n_in, ref_rows, T);
    else cpu_ref_q80_q81(h_w.data(), h_xq.data(), h_ref.data(), n_in, ref_rows, T);

    std::vector<float> h_got_sub(static_cast<size_t>(T) * static_cast<size_t>(ref_rows));
    for (int t = 0; t < T; ++t) {
        std::memcpy(h_got_sub.data() + static_cast<size_t>(t) * ref_rows,
                    h_got.data() + static_cast<size_t>(t) * n_out,
                    static_cast<size_t>(ref_rows) * sizeof(float));
    }
    const Metrics m = compare_f32(h_got_sub.data(), h_ref.data(), h_ref.size());
    CHECK(m.nonfinite == 0 && m.rel_rmse <= 1e-5 && m.cos_sim >= 0.999999,
          "dense_nospill parity FAIL (type=%d K=%d N=%d T=%d shift=%zu): max_abs=%.3e rel_rmse=%.3e nf=%d",
          ggml_type, n_in, n_out, T, base_shift, m.max_abs, m.rel_rmse, m.nonfinite);

    if (n_out > ref_rows) {
        const int tail_off = n_out - ref_rows;
        const size_t row_bytes = blks_per_row * ((ggml_type == T_Q6_K) ? 210u : 34u);
        const uint8_t* w_tail = h_w.data() + static_cast<size_t>(tail_off) * row_bytes;
        if (ggml_type == T_Q6_K) cpu_ref_q6k_q81(w_tail, h_xq.data(), h_ref.data(), n_in, ref_rows, T);
        else cpu_ref_q80_q81(w_tail, h_xq.data(), h_ref.data(), n_in, ref_rows, T);
        for (int t = 0; t < T; ++t) {
            std::memcpy(h_got_sub.data() + static_cast<size_t>(t) * ref_rows,
                        h_got.data() + static_cast<size_t>(t) * n_out + tail_off,
                        static_cast<size_t>(ref_rows) * sizeof(float));
        }
        const Metrics mt = compare_f32(h_got_sub.data(), h_ref.data(), h_ref.size());
        CHECK(mt.nonfinite == 0 && mt.rel_rmse <= 1e-5 && mt.cos_sim >= 0.999999,
              "dense_nospill tail parity FAIL (type=%d K=%d N=%d T=%d tail=%d): max_abs=%.3e rel_rmse=%.3e nf=%d",
              ggml_type, n_in, n_out, T, tail_off, mt.max_abs, mt.rel_rmse, mt.nonfinite);
    }

    // CUDA Graph 2-replay self-determinism check.
    if (T == 17 || T == 32) {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t gexec = nullptr;
        CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
        CHECK(try_dense_exact_nospill_cuda_agx(ggml_type, w_ptr, d_xq.ptr(), static_cast<float*>(d_y.ptr()),
                                               n_in, n_out, T, stream, true),
              "dense_nospill graph capture failed");
        CK(cudaStreamEndCapture(stream, &graph));
        CK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));
        std::vector<float> hg_rep(h_got.size());
        for (int rep = 0; rep < 2; ++rep) {
            CK(cudaMemsetAsync(d_y.ptr(), 0, d_y.payload_bytes, stream));
            CK(cudaGraphLaunch(gexec, stream));
            CK(cudaStreamSynchronize(stream));
            CK(cudaMemcpy(hg_rep.data(), d_y.ptr(), d_y.payload_bytes, cudaMemcpyDeviceToHost));
            CHECK(std::memcmp(hg_rep.data(), h_got.data(), d_y.payload_bytes) == 0,
                  "dense_nospill graph replay %d != eager (type=%d K=%d N=%d T=%d)", rep, ggml_type, n_in, n_out, T);
        }
        d_y.check_canaries("dense_nospill graph y");
        CK(cudaGraphExecDestroy(gexec));
        CK(cudaGraphDestroy(graph));
    }
    std::printf("  [PASS] dense_nospill type=%2d K=%4d N=%5d T=%2d shift=%zu | rel_rmse=%.2e max_abs=%.2e\n",
                ggml_type, n_in, n_out, T, base_shift, m.rel_rmse, m.max_abs);
}

void suite_3_dense_nospill(cudaStream_t stream) {
    std::printf("=== Suite 3: STRATA_DENSE_Q6K_NOSPILL=1 (Q6_K & Q8_0 0-Spill Exact) ===\n");
    for (int T : {9, 12, 16, 17, 24, 31, 32}) {
        run_dense_nospill_case(T_Q6_K, 2048, 137, T, (T == 17) ? 2u : 0u, stream);
    }
    run_dense_nospill_case(T_Q8_0, 512,  137,   17, 0u, stream);
    run_dense_nospill_case(T_Q8_0, 2048, 137,   16, 0u, stream);  // chunks==8 stays active at T=16
    run_dense_nospill_case(T_Q8_0, 2048, 137,   31, 0u, stream);
    run_dense_nospill_case(T_Q8_0, 3072, 137,   17, 0u, stream);  // KMODE=0
    run_dense_nospill_case(T_Q8_0, 4096, 137,    8, 0u, stream);  // K=4096 T=8 grid.y=1 stays active
    run_dense_nospill_case(T_Q8_0, 4096, 137,   12, 0u, stream);  // K=4096 T=9..16 declined (avoids 2x HBM)
    run_dense_nospill_case(T_Q8_0, 4096, 137,   16, 0u, stream);  // K=4096 T=9..16 declined (avoids 2x HBM)
    run_dense_nospill_case(T_Q8_0, 2048, 16384, 32, 0u, stream);  // large n_out evict_first gate
}

// =================================================================================================
// Suite 4: STRATA_ROUTER_FUSED_WIDE=1 (n=1..32, PLAN=0/1, FAST_MATH=0/1, -0.0f/lowest-ID ties,
//          all--INF uniqueness, row_copy_from, plan_err, deterministic plan memcmp==0 + graph replay)
// =================================================================================================

void run_router_wide_case(int n_tok, bool want_plan, bool fast_math, bool with_aux,
                          bool with_row_copy, bool tie_mode, bool test_nonres, cudaStream_t stream) {
    constexpr int kNE = 256;
    constexpr int kK  = 8;
    const int n_ent = n_tok * kK;
    const long long capx = 256;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    const size_t plan_i32 = static_cast<size_t>(ptr_off + 4 * capx + 4);

    std::mt19937 rng(static_cast<uint32_t>(9001 + n_tok * 31 + (want_plan ? 7 : 0) + (fast_math ? 13 : 0)));
    std::normal_distribution<float> nd(0.0f, 0.5f);

    std::vector<float> h_x(static_cast<size_t>(n_tok) * kEmbd, 0.0f);
    std::vector<uint16_t> h_w(static_cast<size_t>(kNE) * kEmbd, 0u);
    std::vector<uint16_t> h_waux(static_cast<size_t>(kEmbd), 0u);

    if (tie_mode) {
        // Construct exact ties (including +0.0f / -0.0f) across specific expert IDs.
        for (int t = 0; t < n_tok; ++t) {
            h_x[static_cast<size_t>(t) * kEmbd + 0] = (t & 1) ? -0.0f : 0.0f;
            h_x[static_cast<size_t>(t) * kEmbd + 1] = 1.0f;
        }
        for (int e = 0; e < kNE; ++e) {
            const float val = (e == 0 || e == 7 || e == 31 || e == 32 || e == 63 || e == 128 || e == 200 || e == 255)
                ? 2.0f : ((e == 5 || e == 19) ? 2.0f : -1.0f);
            h_w[static_cast<size_t>(e) * kEmbd + 0] = f32_to_bf16_bits(1.0f);
            h_w[static_cast<size_t>(e) * kEmbd + 1] = f32_to_bf16_bits(val);
        }
    } else {
        for (float& v : h_x) v = nd(rng);
        for (uint16_t& w : h_w) w = f32_to_bf16_bits(nd(rng) * 0.25f);
        for (uint16_t& w : h_waux) w = f32_to_bf16_bits(nd(rng) * 0.25f);
    }

    // Exact CPU reference for logits, top-8 (lowest-ID tie-break), softmax, and deterministic first-appearance plan.
    std::vector<float> ref_logits(static_cast<size_t>(n_tok) * kNE, 0.0f);
    std::vector<float> ref_aux(static_cast<size_t>(n_tok), 0.0f);
    for (int t = 0; t < n_tok; ++t) {
        for (int e = 0; e < kNE; ++e) {
            double s = 0.0;
            for (int k = 0; k < kEmbd; ++k) {
                s += static_cast<double>(bf16_bits_to_f32(h_w[static_cast<size_t>(e) * kEmbd + k])) *
                     static_cast<double>(h_x[static_cast<size_t>(t) * kEmbd + k]);
            }
            ref_logits[static_cast<size_t>(t) * kNE + e] = static_cast<float>(s);
        }
        if (with_aux) {
            double s = 0.0;
            for (int k = 0; k < kEmbd; ++k) {
                s += static_cast<double>(bf16_bits_to_f32(h_waux[k])) *
                     static_cast<double>(h_x[static_cast<size_t>(t) * kEmbd + k]);
            }
            ref_aux[t] = static_cast<float>(s);
        }
    }

    std::vector<int32_t> h_row_copy(static_cast<size_t>(n_tok), -1);
    if (with_row_copy && n_tok >= 4) {
        h_row_copy[n_tok - 1] = 1;
        h_row_copy[n_tok - 2] = 0;
    }

    std::vector<int32_t> ref_ids(static_cast<size_t>(n_ent), -1);
    std::vector<float> ref_weights(static_cast<size_t>(n_ent), 0.0f);
    for (int t = 0; t < n_tok; ++t) {
        std::vector<float> vals(kNE);
        for (int e = 0; e < kNE; ++e) {
            float v = ref_logits[static_cast<size_t>(t) * kNE + e];
            vals[e] = std::isnan(v) ? -3.402823466e+38f : v;
        }
        float sel[8]{};
        for (int r = 0; r < 8; ++r) {
            float best = vals[0];
            int best_id = 0;
            for (int e = 1; e < kNE; ++e) {
                if (vals[e] > best || (vals[e] == best && e < best_id)) {
                    best = vals[e];
                    best_id = e;
                }
            }
            sel[r] = best;
            ref_ids[static_cast<size_t>(t) * 8u + r] = best_id;
            vals[best_id] = -std::numeric_limits<float>::infinity();
        }
        float sum = 0.0f;
        float wraw[8]{};
        for (int r = 0; r < 8; ++r) {
            wraw[r] = std::exp(sel[r] - sel[0]);
            sum += wraw[r];
        }
        sum = std::max(sum, 6.103515625e-5f);
        for (int r = 0; r < 8; ++r) ref_weights[static_cast<size_t>(t) * 8u + r] = wraw[r] / sum;
    }
    if (with_row_copy && want_plan) {
        std::vector<int32_t> orig_ids = ref_ids;
        for (int t = 0; t < n_tok; ++t) {
            const int st = h_row_copy[t];
            if (st >= 0 && st != t && st < n_tok) {
                for (int k = 0; k < 8; ++k) ref_ids[static_cast<size_t>(t) * 8u + k] = orig_ids[static_cast<size_t>(st) * 8u + k];
            }
        }
    }

    std::vector<int32_t> h_res(kNE);
    for (int e = 0; e < kNE; ++e) h_res[e] = (e * 17 + 3) % kNE;
    if (test_nonres) h_res[ref_ids[0]] = -1;

    constexpr long long kFakeBlob = 4096ll;
    const uint8_t* const fake_cache_base = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(0x10000000ull));

    GuardedDevBuf d_x, d_w, d_waux, d_y, d_yaux, d_ids, d_wts, d_res, d_pl, d_perr, d_ctr, d_rcf;
    d_x.alloc(h_x.size() * sizeof(float));
    d_w.alloc(h_w.size() * sizeof(uint16_t));
    d_waux.alloc(h_waux.size() * sizeof(uint16_t));
    d_y.alloc(static_cast<size_t>(n_tok) * kNE * sizeof(float));
    d_yaux.alloc(static_cast<size_t>(n_tok) * sizeof(float));
    d_ids.alloc(static_cast<size_t>(n_ent) * sizeof(int32_t));
    d_wts.alloc(static_cast<size_t>(n_ent) * sizeof(float));
    d_res.alloc(kNE * sizeof(int32_t));
    d_pl.alloc(plan_i32 * sizeof(int32_t));
    d_perr.alloc(sizeof(uint32_t));
    d_ctr.alloc(sizeof(uint32_t));
    d_rcf.alloc(h_row_copy.size() * sizeof(int32_t));

    CK(cudaMemcpy(d_x.ptr(), h_x.data(), d_x.payload_bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_w.ptr(), h_w.data(), d_w.payload_bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_waux.ptr(), h_waux.data(), d_waux.payload_bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_res.ptr(), h_res.data(), d_res.payload_bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_rcf.ptr(), h_row_copy.data(), d_rcf.payload_bytes, cudaMemcpyHostToDevice));
    CK(cudaStreamSynchronize(nullptr));

    CHECK(try_router_gemv_and_plan_wide_agx(
              static_cast<const float*>(d_x.ptr()), kEmbd,
              static_cast<const uint16_t*>(d_w.ptr()), static_cast<float*>(d_y.ptr()), kNE,
              with_aux ? static_cast<const uint16_t*>(d_waux.ptr()) : nullptr,
              with_aux ? static_cast<float*>(d_yaux.ptr()) : nullptr, 1,
              static_cast<int32_t*>(d_ids.ptr()), static_cast<float*>(d_wts.ptr()),
              n_tok, want_plan,
              want_plan ? static_cast<const int32_t*>(d_res.ptr()) : nullptr,
              fake_cache_base, nullptr, kFakeBlob,
              static_cast<int32_t*>(d_pl.ptr()), capx,
              static_cast<volatile uint32_t*>(d_perr.ptr()),
              static_cast<uint32_t*>(d_ctr.ptr()), stream,
              with_row_copy ? static_cast<const int32_t*>(d_rcf.ptr()) : nullptr,
              fast_math, true),
          "try_router_gemv_and_plan_wide_agx failed (n_tok=%d plan=%d fm=%d)", n_tok, want_plan ? 1 : 0, fast_math ? 1 : 0);
    CK(cudaStreamSynchronize(stream));

    uint32_t h_ctr = 99u, h_perr = 99u;
    CK(cudaMemcpy(&h_ctr, d_ctr.ptr(), sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&h_perr, d_perr.ptr(), sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CHECK(h_ctr == 0u, "router ctr failed to self-reset to 0 (got %u)", h_ctr);

    std::vector<int32_t> h_ids(static_cast<size_t>(n_ent));
    std::vector<float> h_wts(static_cast<size_t>(n_ent));
    std::vector<int32_t> h_pl(plan_i32);
    CK(cudaMemcpy(h_ids.data(), d_ids.ptr(), d_ids.payload_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_wts.data(), d_wts.ptr(), d_wts.payload_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_pl.data(), d_pl.ptr(), d_pl.payload_bytes, cudaMemcpyDeviceToHost));

    if (test_nonres) {
        CHECK(h_perr == 1u && h_pl[0] == 0 && h_pl[1] == 0 && h_pl[2] == 0,
              "router non-resident plan_err check failed (perr=%u counts=%d,%d,%d)",
              h_perr, h_pl[0], h_pl[1], h_pl[2]);
        std::printf("  [PASS] router_wide nonres n=%2d -> plan_err=1 counts=(0,0,0)\n", n_tok);
        return;
    }

    CHECK(h_perr == 0u, "unexpected plan_err=%u", h_perr);
    CHECK(std::memcmp(h_ids.data(), ref_ids.data(), h_ids.size() * sizeof(int32_t)) == 0,
          "router ids mismatch (n=%d plan=%d fm=%d tie=%d rc=%d)",
          n_tok, want_plan ? 1 : 0, fast_math ? 1 : 0, tie_mode ? 1 : 0, with_row_copy ? 1 : 0);

    const Metrics mw = compare_f32(h_wts.data(), ref_weights.data(), ref_weights.size());
    CHECK(mw.nonfinite == 0 && mw.max_abs <= (fast_math ? 5e-5 : 1e-5),
          "router weights mismatch (n=%d fm=%d): max_abs=%.3e nf=%d", n_tok, fast_math ? 1 : 0, mw.max_abs, mw.nonfinite);

    if (with_aux) {
        std::vector<float> h_yaux(static_cast<size_t>(n_tok));
        CK(cudaMemcpy(h_yaux.data(), d_yaux.ptr(), d_yaux.payload_bytes, cudaMemcpyDeviceToHost));
        const Metrics ma = compare_f32(h_yaux.data(), ref_aux.data(), ref_aux.size());
        CHECK(ma.nonfinite == 0 && ma.max_abs <= 1e-4, "router aux mismatch: max_abs=%.3e", ma.max_abs);
    }

    if (want_plan) {
        // Build exact deterministic first-appearance plan on CPU and verify BIT-EXACT match.
        std::vector<int32_t> first(kNE, 256);
        for (int i = 0; i < n_ent; ++i) first[ref_ids[i]] = std::min(first[ref_ids[i]], i);
        std::vector<int32_t> grp_firsts;
        for (int i = 0; i < n_ent; ++i) {
            if (first[ref_ids[i]] == i) grp_firsts.push_back(i);
        }
        const int n_grp = static_cast<int>(grp_firsts.size());
        CHECK(h_pl[0] == n_grp && h_pl[1] == n_ent && h_pl[2] == 0,
              "router plan counts mismatch: got (%d,%d,%d) ref (%d,%d,0)", h_pl[0], h_pl[1], h_pl[2], n_grp, n_ent);
        const int32_t* p_start = h_pl.data() + 4;
        const int32_t* p_dst   = p_start + capx + 1;
        const int32_t* p_tok   = p_dst + capx;
        const unsigned long long* p_ptr = reinterpret_cast<const unsigned long long*>(h_pl.data() + ptr_off);
        const int32_t* p_start2 = h_pl.data() + ptr_off + 4 * capx;
        CHECK(p_start[n_grp] == n_ent && p_start2[0] == n_ent, "router plan sentinel mismatch");
        int exp_pos = 0;
        for (int g = 0; g < n_grp; ++g) {
            const int eid = ref_ids[grp_firsts[g]];
            CHECK(p_start[g] == exp_pos, "router plan start[%d] mismatch: got %d ref %d", g, p_start[g], exp_pos);
            const unsigned long long exp_ptr = static_cast<unsigned long long>(
                reinterpret_cast<uintptr_t>(fake_cache_base) + static_cast<size_t>(h_res[eid]) * static_cast<size_t>(kFakeBlob));
            CHECK(p_ptr[g] == exp_ptr, "router plan ptr[%d] mismatch", g);
            for (int i = 0; i < n_ent; ++i) {
                if (ref_ids[i] == eid) {
                    CHECK(p_dst[exp_pos] == i && p_tok[exp_pos] == (i >> 3),
                          "router plan entry[%d] mismatch: got (%d,%d) ref (%d,%d)",
                          exp_pos, p_dst[exp_pos], p_tok[exp_pos], i, i >> 3);
                    ++exp_pos;
                }
            }
        }
        CHECK(exp_pos == n_ent, "router plan total entries mismatch");

        // CUDA Graph capture + 2x replay bit-exact memcmp == 0.
        if (n_tok == 17 || n_tok == 32) {
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t gexec = nullptr;
            CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
            CHECK(try_router_gemv_and_plan_wide_agx(
                      static_cast<const float*>(d_x.ptr()), kEmbd,
                      static_cast<const uint16_t*>(d_w.ptr()), static_cast<float*>(d_y.ptr()), kNE,
                      with_aux ? static_cast<const uint16_t*>(d_waux.ptr()) : nullptr,
                      with_aux ? static_cast<float*>(d_yaux.ptr()) : nullptr, 1,
                      static_cast<int32_t*>(d_ids.ptr()), static_cast<float*>(d_wts.ptr()),
                      n_tok, true, static_cast<const int32_t*>(d_res.ptr()),
                      fake_cache_base, nullptr, kFakeBlob,
                      static_cast<int32_t*>(d_pl.ptr()), capx,
                      static_cast<volatile uint32_t*>(d_perr.ptr()),
                      static_cast<uint32_t*>(d_ctr.ptr()), stream,
                      with_row_copy ? static_cast<const int32_t*>(d_rcf.ptr()) : nullptr,
                      fast_math, true),
                  "router graph capture failed");
            CK(cudaStreamEndCapture(stream, &graph));
            CK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));
            CK(cudaMemsetAsync(d_pl.ptr(), 0, d_pl.payload_bytes, stream));
            CK(cudaGraphLaunch(gexec, stream));
            CK(cudaStreamSynchronize(stream));
            std::vector<int32_t> h_pl_g1(plan_i32), h_pl_g2(plan_i32);
            CK(cudaMemcpy(h_pl_g1.data(), d_pl.ptr(), d_pl.payload_bytes, cudaMemcpyDeviceToHost));
            CK(cudaMemsetAsync(d_pl.ptr(), 0, d_pl.payload_bytes, stream));
            CK(cudaGraphLaunch(gexec, stream));
            CK(cudaStreamSynchronize(stream));
            CK(cudaMemcpy(h_pl_g2.data(), d_pl.ptr(), d_pl.payload_bytes, cudaMemcpyDeviceToHost));
            CHECK(std::memcmp(h_pl_g1.data(), h_pl.data(), d_pl.payload_bytes) == 0 &&
                  std::memcmp(h_pl_g1.data(), h_pl_g2.data(), d_pl.payload_bytes) == 0,
                  "router plan CUDA Graph replay non-deterministic (n=%d)", n_tok);
            CK(cudaGraphExecDestroy(gexec));
            CK(cudaGraphDestroy(graph));
        }
    }

    d_y.check_canaries("router y");
    d_ids.check_canaries("router ids");
    d_wts.check_canaries("router wts");
    d_pl.check_canaries("router pl");

    std::printf("  [PASS] router_wide n=%2d plan=%d fm=%d aux=%d rc=%d tie=%d | ids=exact plan=memcmp0 w_max=%.2e\n",
                n_tok, want_plan ? 1 : 0, fast_math ? 1 : 0, with_aux ? 1 : 0,
                with_row_copy ? 1 : 0, tie_mode ? 1 : 0, mw.max_abs);
}

void suite_4_router_wide(cudaStream_t stream) {
    std::printf("=== Suite 4: STRATA_ROUTER_FUSED_WIDE=1 (n=1..32 Deterministic Plan + Ties) ===\n");
    for (int n : {1, 5, 8, 12, 16, 17, 24, 31, 32}) {
        run_router_wide_case(n, true,  false, true,  false, false, false, stream);
        run_router_wide_case(n, false, true,  false, false, false, false, stream);
    }
    run_router_wide_case(17, true, true,  true, true,  false, false, stream);  // fast_math + row_copy_from
    run_router_wide_case(16, true, false, true, false, true,  false, stream);  // +0.0f/-0.0f & lowest-ID ties
    run_router_wide_case(17, true, false, true, false, false, true,  stream);  // non-resident plan_err=1
}

// =================================================================================================
// Suite 5: STRATA_PF_HC_DOWN_SILU_BF16=1 & STRATA_PF_HC_IMMA=1 (AoS Q8_0, SoA128 Q8_0, BF16)
//          Verifies 0-ULP memcmp==0 between SoA128 (w_layout=1) and AoS (w_layout=0), ldx != D,
//          odd T tails, dual canaries, and FP32 SiLU(xn @ W^T) reference accuracy.
// =================================================================================================

void repack_hc_down_aos_to_soa128_cpu(const uint8_t* src_aos, uint8_t* dst_soa, int LR, int D) {
    constexpr int Q8B = 34;
    constexpr int Q8_KC = 1024;
    const int Q8_NKC = D / Q8_KC;
    std::memset(dst_soa, 0, static_cast<size_t>(LR) * static_cast<size_t>(D) +
                            static_cast<size_t>(LR) * static_cast<size_t>(D / 32) * sizeof(uint16_t));
    uint16_t* const d_out_base = reinterpret_cast<uint16_t*>(dst_soa + static_cast<size_t>(LR) * static_cast<size_t>(D));
    for (int r = 0; r < LR; ++r) {
        for (int kc = 0; kc < Q8_NKC; ++kc) {
            const uint8_t* src_kc = src_aos + (static_cast<size_t>(r) * (D / 32) + static_cast<size_t>(kc) * 32u) * Q8B;
            uint32_t* dst4 = reinterpret_cast<uint32_t*>(dst_soa + static_cast<size_t>(r) * D + static_cast<size_t>(kc) * Q8_KC);
            uint16_t* dst_d = d_out_base + static_cast<size_t>(r) * (D / 32) + static_cast<size_t>(kc) * 32u;
            for (int lane = 0; lane < 32; ++lane) {
                const int sub = lane & 7;
                const int bl = lane >> 3;
                for (int s = 0; s < 8; ++s) {
                    const uint8_t* blk = src_kc + static_cast<size_t>(4 * s + bl) * Q8B;
                    uint32_t word = 0u;
                    std::memcpy(&word, blk + 2 + 4 * sub, 4);
                    dst4[static_cast<size_t>(((s >> 2) * 32 + lane) * 4 + (s & 3))] = word;
                }
                uint16_t d16 = 0u;
                std::memcpy(&d16, src_kc + static_cast<size_t>(lane) * Q8B, 2);
                dst_d[lane] = d16;
            }
        }
    }
}

void suite_5_hc_down_silu_agx(cudaStream_t stream) {
    constexpr int kHcN = static_cast<int>(strata::core::kCompiledGeometry.n_embd);
    constexpr int kHc  = static_cast<int>(strata::core::kCompiledGeometry.hc);
    constexpr int D    = kHcN * kHc;  // 8192
    constexpr int LR   = static_cast<int>(strata::core::kCompiledGeometry.hc_lr);  // 256
    std::printf("=== Suite 5: HC Down+SiLU (BF16 & IMMA AoS=0 / SoA128=1 / BF16=2, ldx != D) ===\n");
    if (kHcN % 1024 != 0) {
        std::printf("  [SKIP] kHcN=%d not divisible by 1024\n", kHcN);
        return;
    }

    std::mt19937 rng(20261227u);
    std::normal_distribution<float> nd(0.0f, 0.35f);

    // Build shared AoS Q8_0, SoA128 Q8_0, and dequantized BF16 weights [LR, D].
    auto h_w_aos = make_random_quant_blocks(T_Q8_0, static_cast<size_t>(LR) * (D / 32), 9911u);
    const size_t soa_bytes = static_cast<size_t>(LR) * D + static_cast<size_t>(LR) * (D / 32) * sizeof(uint16_t);
    std::vector<uint8_t> h_w_soa(soa_bytes);
    repack_hc_down_aos_to_soa128_cpu(h_w_aos.data(), h_w_soa.data(), LR, D);

    std::vector<float> h_w_f32(static_cast<size_t>(LR) * D);
    std::vector<uint16_t> h_w_bf16(static_cast<size_t>(LR) * D);
    for (int r = 0; r < LR; ++r) {
        for (int b = 0; b < D / 32; ++b) {
            const uint8_t* blk = h_w_aos.data() + (static_cast<size_t>(r) * (D / 32) + b) * 34u;
            uint16_t d16 = 0u;
            std::memcpy(&d16, blk, 2);
            const float d = fp16_bits_to_f32(d16);
            for (int i = 0; i < 32; ++i) {
                const float v = d * static_cast<float>(static_cast<int8_t>(blk[2 + i]));
                const size_t idx = static_cast<size_t>(r) * D + b * 32 + i;
                h_w_f32[idx] = v;
                h_w_bf16[idx] = f32_to_bf16_bits(v);
            }
        }
    }

    GuardedDevBuf d_w_aos, d_w_soa, d_w_bf16;
    d_w_aos.alloc(h_w_aos.size());
    d_w_soa.alloc(h_w_soa.size());
    d_w_bf16.alloc(h_w_bf16.size() * sizeof(uint16_t));
    CK(cudaMemcpy(d_w_aos.ptr(), h_w_aos.data(), h_w_aos.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_w_soa.ptr(), h_w_soa.data(), h_w_soa.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_w_bf16.ptr(), h_w_bf16.data(), h_w_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice));
    CK(cudaStreamSynchronize(nullptr));

    for (int T : {256, 257}) {
        for (int ldx : {D, D + 64}) {
            std::vector<uint16_t> h_x_bf16(static_cast<size_t>(T) * ldx, 0u);
            std::vector<float> h_x_f32(static_cast<size_t>(T) * D);
            for (int t = 0; t < T; ++t) {
                for (int c = 0; c < D; ++c) {
                    const uint16_t b16 = f32_to_bf16_bits(nd(rng));
                    h_x_bf16[static_cast<size_t>(t) * ldx + c] = b16;
                    h_x_f32[static_cast<size_t>(t) * D + c] = bf16_bits_to_f32(b16);
                }
            }
            // Spot-check CPU FP32 reference on 8 rows (0, 1, 15, 16, 127, 128, T-2, T-1) for fast runtime.
            const std::vector<int> check_rows = {0, 1, 15, 16, 127, 128, T - 2, T - 1};
            std::vector<float> ref_rows(check_rows.size() * LR, 0.0f);
            for (size_t ri = 0; ri < check_rows.size(); ++ri) {
                const int t = check_rows[ri];
                const float* xr = h_x_f32.data() + static_cast<size_t>(t) * D;
                for (int r = 0; r < LR; ++r) {
                    const float* wr = h_w_f32.data() + static_cast<size_t>(r) * D;
                    double s = 0.0;
                    for (int c = 0; c < D; ++c) s += static_cast<double>(xr[c]) * static_cast<double>(wr[c]);
                    const float y = static_cast<float>(s) / static_cast<float>(kHc);
                    ref_rows[ri * LR + r] = y / (1.0f + std::exp(-y));
                }
            }

            GuardedDevBuf d_x, d_o_bf16, d_o_aos, d_o_soa, d_o_wbf;
            d_x.alloc(h_x_bf16.size() * sizeof(uint16_t));
            const size_t out_b = static_cast<size_t>(T) * LR * sizeof(uint16_t);
            d_o_bf16.alloc(out_b);
            d_o_aos.alloc(out_b);
            d_o_soa.alloc(out_b);
            d_o_wbf.alloc(out_b);
            CK(cudaMemcpy(d_x.ptr(), h_x_bf16.data(), d_x.payload_bytes, cudaMemcpyHostToDevice));
            CK(cudaStreamSynchronize(nullptr));

            CHECK(try_pf_hc_down_silu_bf16_direct_agx(
                      static_cast<const uint16_t*>(d_x.ptr()), ldx,
                      static_cast<const uint16_t*>(d_w_bf16.ptr()),
                      static_cast<uint16_t*>(d_o_bf16.ptr()), T, D, LR, stream),
                  "hc_down_silu_bf16 failed");
            CHECK(try_pf_hc_down_silu_q8_imma_direct_agx(
                      static_cast<const uint16_t*>(d_x.ptr()), ldx, d_w_aos.ptr(), 0,
                      static_cast<uint16_t*>(d_o_aos.ptr()), T, D, LR, stream),
                  "hc_down_silu_q8_imma w_layout=0 (AoS) failed");
            CHECK(try_pf_hc_down_silu_q8_imma_direct_agx(
                      static_cast<const uint16_t*>(d_x.ptr()), ldx, d_w_soa.ptr(), 1,
                      static_cast<uint16_t*>(d_o_soa.ptr()), T, D, LR, stream),
                  "hc_down_silu_q8_imma w_layout=1 (SoA128) failed");
            CHECK(try_pf_hc_down_silu_q8_imma_direct_agx(
                      static_cast<const uint16_t*>(d_x.ptr()), ldx, d_w_bf16.ptr(), 2,
                      static_cast<uint16_t*>(d_o_wbf.ptr()), T, D, LR, stream),
                  "hc_down_silu_q8_imma w_layout=2 (BF16) failed");
            CK(cudaStreamSynchronize(stream));

            d_o_bf16.check_canaries("hc bf16");
            d_o_aos.check_canaries("hc imma aos");
            d_o_soa.check_canaries("hc imma soa128");
            d_o_wbf.check_canaries("hc imma wbf");

            std::vector<uint16_t> h_bf16(T * LR), h_aos(T * LR), h_soa(T * LR), h_wbf(T * LR);
            CK(cudaMemcpy(h_bf16.data(), d_o_bf16.ptr(), out_b, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_aos.data(),  d_o_aos.ptr(),  out_b, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_soa.data(),  d_o_soa.ptr(),  out_b, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_wbf.data(),  d_o_wbf.ptr(),  out_b, cudaMemcpyDeviceToHost));

            // Strict 0-ULP contract: native SoA128 (w_layout=1) MUST match AoS (w_layout=0) bit-for-bit.
            CHECK(std::memcmp(h_aos.data(), h_soa.data(), out_b) == 0,
                  "hc_down_silu_q8_imma SoA128 (layout=1) != AoS (layout=0) memcmp mismatch (T=%d ldx=%d)", T, ldx);

            auto eval_sub = [&](const std::vector<uint16_t>& out16) -> Metrics {
                std::vector<float> sub(check_rows.size() * LR);
                for (size_t ri = 0; ri < check_rows.size(); ++ri) {
                    const int t = check_rows[ri];
                    for (int r = 0; r < LR; ++r) sub[ri * LR + r] = bf16_bits_to_f32(out16[static_cast<size_t>(t) * LR + r]);
                }
                return compare_f32(sub.data(), ref_rows.data(), ref_rows.size());
            };
            const Metrics m_bf  = eval_sub(h_bf16);
            const Metrics m_soa = eval_sub(h_soa);
            const Metrics m_wbf = eval_sub(h_wbf);
            CHECK(m_bf.nonfinite == 0 && m_bf.cos_sim > 0.9999 && m_bf.rel_rmse < 0.015,
                  "hc_down_silu_bf16 parity FAIL (T=%d ldx=%d): cos=%.6f rmse=%.4f", T, ldx, m_bf.cos_sim, m_bf.rel_rmse);
            CHECK(m_soa.nonfinite == 0 && m_soa.cos_sim > 0.999 && m_soa.rel_rmse < 0.03,
                  "hc_down_silu_imma SoA128 parity FAIL (T=%d ldx=%d): cos=%.6f rmse=%.4f", T, ldx, m_soa.cos_sim, m_soa.rel_rmse);
            CHECK(m_wbf.nonfinite == 0 && m_wbf.cos_sim > 0.999 && m_wbf.rel_rmse < 0.03,
                  "hc_down_silu_imma BF16 parity FAIL (T=%d ldx=%d): cos=%.6f rmse=%.4f", T, ldx, m_wbf.cos_sim, m_wbf.rel_rmse);
            std::printf("  [PASS] hc_down_silu T=%3d ldx=%4d | SoA128==AoS memcmp=0 | bf16 cos=%.6f | soa cos=%.6f | wbf cos=%.6f\n",
                        T, ldx, m_bf.cos_sim, m_soa.cos_sim, m_wbf.cos_sim);
        }
    }
}

// =================================================================================================
// Optional Cold-L2 Microbenchmark (--bench): kscalar v3 vs kscalar v2 on T=2048 (16,384 routed rows)
// =================================================================================================

void run_bench_kscalar_v3(cudaStream_t stream) {
    std::printf("=== Bench: Cold-L2 kscalar v3 vs kscalar v2 (T=2048, top_k=8, 256 experts, 40/40 quants) ===\n");
    constexpr int T = 2048;
    constexpr int n_exp = 256;
    constexpr int64_t n_rows = static_cast<int64_t>(T) * 8;

    // 96 MiB L2 flush buffer (> 72 MiB AD102 L2).
    void* d_flush = nullptr;
    constexpr size_t kFlushBytes = 96u * 1024u * 1024u;
    CK(cudaMalloc(&d_flush, kFlushBytes));

    for (int wt : {T_IQ4_XS, T_Q4_K, T_Q3_K, T_Q2_K}) {
        const size_t gu_row = static_cast<size_t>(kEmbd / 256) * quant_block_bytes(wt);
        const size_t d_row  = static_cast<size_t>(kFF / 256) * quant_block_bytes(wt);
        const size_t up_off   = static_cast<size_t>(kFF) * gu_row;
        const size_t down_off = 2u * up_off;
        const size_t blob_b   = down_off + static_cast<size_t>(kEmbd) * d_row;

        void* d_blobs_arena = nullptr;
        CK(cudaMalloc(&d_blobs_arena, static_cast<size_t>(n_exp) * blob_b));
        CK(cudaMemset(d_blobs_arena, 0x11, static_cast<size_t>(n_exp) * blob_b));
        std::vector<const uint8_t*> ptrs(n_exp);
        for (int e = 0; e < n_exp; ++e) {
            ptrs[e] = static_cast<const uint8_t*>(d_blobs_arena) + static_cast<size_t>(e) * blob_b;
        }
        std::vector<int32_t> h_off(n_exp + 1), h_src(static_cast<size_t>(n_rows));
        for (int e = 0; e <= n_exp; ++e) h_off[e] = e * 64;
        for (int64_t i = 0; i < n_rows; ++i) h_src[static_cast<size_t>(i)] = static_cast<int32_t>(i % T);

        void *d_xa = nullptr, *d_ha = nullptr, *d_dm = nullptr;
        int32_t *d_off = nullptr, *d_src = nullptr;
        CK(cudaMalloc(&d_xa, static_cast<size_t>(T) * (kEmbd / 64) * 80u));
        CK(cudaMalloc(&d_ha, static_cast<size_t>(n_rows) * (kFF / 64) * 80u));
        CK(cudaMalloc(&d_dm, static_cast<size_t>(n_rows) * kEmbd * sizeof(float)));
        CK(cudaMalloc(&d_off, h_off.size() * sizeof(int32_t)));
        CK(cudaMalloc(&d_src, h_src.size() * sizeof(int32_t)));
        CK(cudaMemset(d_xa, 1, static_cast<size_t>(T) * (kEmbd / 64) * 80u));
        CK(cudaMemcpy(d_off, h_off.data(), h_off.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_src, h_src.data(), h_src.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaStreamSynchronize(nullptr));

        AgxMoeNativeArgs args{0, n_exp, ptrs.data(), wt, wt, gu_row, d_row, up_off, down_off,
                              n_exp, n_rows, d_off, d_xa, d_src, d_ha, static_cast<float*>(d_dm),
                              false, nullptr, false, stream, nullptr};

        auto measure = [&](auto fn) -> double {
            for (int w = 0; w < 2; ++w) fn();
            CK(cudaStreamSynchronize(stream));
            std::vector<float> times;
            cudaEvent_t ev0, ev1;
            CK(cudaEventCreate(&ev0));
            CK(cudaEventCreate(&ev1));
            for (int it = 0; it < 7; ++it) {
                CK(cudaMemsetAsync(d_flush, it, kFlushBytes, stream));
                CK(cudaEventRecord(ev0, stream));
                fn();
                CK(cudaEventRecord(ev1, stream));
                CK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CK(cudaEventElapsedTime(&ms, ev0, ev1));
                times.push_back(ms);
            }
            CK(cudaEventDestroy(ev0));
            CK(cudaEventDestroy(ev1));
            std::sort(times.begin(), times.end());
            return static_cast<double>(times[times.size() / 2]);
        };

        const double ms_v2 = measure([&]() {
            (void) try_moe_prefill_kscalar_gu_stage_agx(args);
            (void) try_moe_prefill_kscalar_down_stage_agx(args, false);
        });
        const double ms_v3 = measure([&]() {
            (void) try_moe_prefill_kscalar_v3_gu_stage_agx(args);
            (void) try_moe_prefill_kscalar_v3_down_stage_agx(args, false);
        });
        // Total FLOPs: 3 * 2 * n_rows * kEmbd * kFF = 3 * 2 * 16384 * 2048 * 512 = 103.079 GFLOPs
        const double gops = 6.0 * static_cast<double>(n_rows) * kEmbd * kFF * 1e-9;
        std::printf("  wt=%2d | v2: %.3f ms (%.1f TOPS) | v3: %.3f ms (%.1f TOPS) | speedup=%.3fx\n",
                    wt, ms_v2, gops / ms_v2, ms_v3, gops / ms_v3, ms_v2 / ms_v3);

        CK(cudaFree(d_blobs_arena));
        CK(cudaFree(d_xa));
        CK(cudaFree(d_ha));
        CK(cudaFree(d_dm));
        CK(cudaFree(d_off));
        CK(cudaFree(d_src));
    }

    // Cold-L2 HC Down+SiLU bench (T=2048, D=8192, LR=256, ldx=8256): BF16 TC vs IMMA AoS vs IMMA SoA128.
    {
        constexpr int D = kEmbd * static_cast<int>(strata::core::kCompiledGeometry.hc);
        constexpr int LR = static_cast<int>(strata::core::kCompiledGeometry.hc_lr);
        constexpr int ldx = D + 64;
        uint16_t *d_x = nullptr, *d_wbf = nullptr, *d_o = nullptr;
        uint8_t *d_waos = nullptr, *d_wsoa = nullptr;
        CK(cudaMalloc(&d_x, static_cast<size_t>(T) * ldx * 2u));
        CK(cudaMalloc(&d_wbf, static_cast<size_t>(LR) * D * 2u));
        CK(cudaMalloc(&d_waos, static_cast<size_t>(LR) * (D / 32) * 34u));
        CK(cudaMalloc(&d_wsoa, static_cast<size_t>(LR) * D + static_cast<size_t>(LR) * (D / 32) * 2u));
        CK(cudaMalloc(&d_o, static_cast<size_t>(T) * LR * 2u));
        CK(cudaMemset(d_x, 0x3C, static_cast<size_t>(T) * ldx * 2u));
        CK(cudaMemset(d_wbf, 0x3C, static_cast<size_t>(LR) * D * 2u));
        CK(cudaMemset(d_waos, 0x11, static_cast<size_t>(LR) * (D / 32) * 34u));
        CK(cudaMemset(d_wsoa, 0x11, static_cast<size_t>(LR) * D + static_cast<size_t>(LR) * (D / 32) * 2u));
        auto meas_hc = [&](auto fn) -> double {
            for (int w = 0; w < 3; ++w) fn();
            CK(cudaStreamSynchronize(stream));
            std::vector<float> ts;
            cudaEvent_t ev0, ev1;
            CK(cudaEventCreate(&ev0));
            CK(cudaEventCreate(&ev1));
            for (int it = 0; it < 9; ++it) {
                CK(cudaMemsetAsync(d_flush, it, kFlushBytes, stream));
                CK(cudaEventRecord(ev0, stream));
                fn();
                CK(cudaEventRecord(ev1, stream));
                CK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CK(cudaEventElapsedTime(&ms, ev0, ev1));
                ts.push_back(ms * 1000.0f);
            }
            CK(cudaEventDestroy(ev0));
            CK(cudaEventDestroy(ev1));
            std::sort(ts.begin(), ts.end());
            return static_cast<double>(ts[ts.size() / 2]);
        };
        const double us_bf16 = meas_hc([&]() { (void) try_pf_hc_down_silu_bf16_direct_agx(d_x, ldx, d_wbf, d_o, T, D, LR, stream); });
        const double us_aos  = meas_hc([&]() { (void) try_pf_hc_down_silu_q8_imma_direct_agx(d_x, ldx, d_waos, 0, d_o, T, D, LR, stream); });
        const double us_soa  = meas_hc([&]() { (void) try_pf_hc_down_silu_q8_imma_direct_agx(d_x, ldx, d_wsoa, 1, d_o, T, D, LR, stream); });
        std::printf("  HC Down+SiLU T=%d ldx=%d | BF16=%.1f us | IMMA-AoS=%.1f us | IMMA-SoA128=%.1f us (%.2fx vs BF16)\n",
                    T, ldx, us_bf16, us_aos, us_soa, us_bf16 / us_soa);
        CK(cudaFree(d_x)); CK(cudaFree(d_wbf)); CK(cudaFree(d_waos)); CK(cudaFree(d_wsoa)); CK(cudaFree(d_o));
    }
    CK(cudaFree(d_flush));
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
    }

    int dev = 0;
    cudaDeviceProp prop{};
    CK(cudaGetDevice(&dev));
    CK(cudaGetDeviceProperties(&prop, dev));
    std::printf("agx_kscalar_v3_test: device=%d (%s, sm_%d%d, sms=%d)\n",
                dev, prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    cudaStream_t stream = nullptr;
    CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    suite_1_kscalar_v3(stream);
    suite_2_marlin_splitk2(stream);
    suite_3_dense_nospill(stream);
    suite_4_router_wide(stream);
    suite_5_hc_down_silu_agx(stream);
    if (do_bench) run_bench_kscalar_v3(stream);

    CK(cudaStreamSynchronize(stream));
    CK(cudaStreamDestroy(stream));
    std::printf("ALL SUITES PASSED (agx_kscalar_v3_test)\n");
    return 0;
}
