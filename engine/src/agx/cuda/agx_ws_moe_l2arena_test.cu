// src/agx/cuda/agx_ws_moe_l2arena_test.cu - Standalone CUDA Parity, Occupancy, Sanitizer,
// Dual-Canary & CUDA-Graph Replay Suite for L2-hot-arena (Slices 2 & 3):
//   - Suite 1 (Slice 3): 2P/8C (320T) Warp-Specialized MoE Prefill (`STRATA_PF_MOE_WS=1`)
//       * Default-OFF check & fail-closed occ >= 2 check across ALL 4 quants (IQ4_XS, Q4_K, Q3_K, Q2_K)
//       * Bit-exact 0-ULP (memcmp == 0) parity vs kscalar_v3 across all 4 quant types,
//         odd tails T in {1, 3, 4, 5, 31, 32, 33, 63, 64, 65}, subnormal FP16 d, non-16B edge fixup,
//         DM16=0 & DM16=1, 4 KiB dual head/tail guard canaries, and 3x CUDA Graph capture/replay.
//   - Suite 2 (Slice 2): sm_89-only Contiguous <= 48.0 MiB L2HotArena (`STRATA_L2_HOT_ARENA=1`)
//       * On sm_89: allocates <= 48.0 MiB slab, verifies 256B non-overlapping relocation pointers,
//         verifies live cudaStreamGetAttribute hitRatio==1.0, hitProp==Persisting, missProp==Normal,
//         and verifies CUDA Graph capture/replay with L2 arbiter window active (0 errors, 0-ULP).
//       * On sm_86 / WDDM: verifies clean zero-allocation no-op (cudaSuccess).

#include "strata/agx/cuda/moe_prefill_types.hpp"
#include "strata/agx/cuda/moe_wide_tc_agx.hpp"
#include "strata/agx/l2_hot_arena.hpp"
#include "strata/agx/l2_policy_arbiter.hpp"
#include "strata/agx/marlin_repack_agx.hpp"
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
#include <random>
#include <string>
#include <vector>

namespace {

using namespace strata::agx;
using namespace strata::agx::cuda;

constexpr int kEmbd    = static_cast<int>(strata::core::kCompiledGeometry.n_embd);  // 2048
constexpr int kFF      = static_cast<int>(strata::core::kCompiledGeometry.n_ff);    // 512
constexpr int T_Q2_K   = static_cast<int>(strata::quant::Type::Q2_K);    // 10
constexpr int T_Q3_K   = static_cast<int>(strata::quant::Type::Q3_K);    // 11
constexpr int T_Q4_K   = static_cast<int>(strata::quant::Type::Q4_K);    // 12
constexpr int T_IQ4_XS = static_cast<int>(strata::quant::Type::IQ4_XS);  // 23

#define CK(expr) do { \
    const cudaError_t _e = (expr); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA FAIL [%s:%d]: %s (%s)\n", \
                     __FILE__, __LINE__, #expr, cudaGetErrorString(_e)); \
        std::exit(2); \
    } \
} while (0)

#define CHECK(cond, msg, ...) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        std::exit(1); \
    } \
} while (0)

bool quick_san_mode(int argc, char** argv) {
    const char* s1 = std::getenv("STRATA_TEST_QUICK_SAN");
    const char* s2 = std::getenv("AGX_TEST_QUICK_SAN");
    if ((s1 && s1[0] == '1') || (s2 && s2[0] == '1')) return true;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--quick") == 0) return true;
    }
    return false;
}

struct GuardedDevBuf {
    static constexpr size_t kCanaryBytes = 4096u;
    static constexpr uint8_t kCanaryByte = 0xA5u;
    uint8_t* raw = nullptr;
    size_t payload_bytes = 0;

    void alloc(size_t bytes) {
        free_buf();
        payload_bytes = bytes;
        CK(cudaMalloc(&raw, kCanaryBytes + bytes + kCanaryBytes));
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
            CHECK(head[i] == kCanaryByte, "%s head canary corrupted at +%zu (0x%02x)", tag, i, head[i]);
            CHECK(tail[i] == kCanaryByte, "%s tail canary corrupted at +%zu (0x%02x)", tag, i, tail[i]);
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

uint16_t f32_to_fp16_bits(float v) {
    const __half h = __float2half_rn(v);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, 2);
    return bits;
}

size_t quant_block_bytes(int t) {
    switch (t) {
        case T_Q2_K:   return 84u;
        case T_Q3_K:   return 110u;
        case T_Q4_K:   return 144u;
        case T_IQ4_XS: return 136u;
        default:       return 0u;
    }
}

std::vector<uint8_t> make_random_quant_blocks(int t, size_t n_blocks, uint32_t seed, bool subnormal_d) {
    const size_t bs = quant_block_bytes(t);
    std::vector<uint8_t> buf(n_blocks * bs, 0u);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> u8(0, 255);
    std::uniform_real_distribution<float> fsc(0.002f, 0.025f);
    std::uniform_int_distribution<int> sub_d(0x0010, 0x03FF);
    for (size_t b = 0; b < n_blocks; ++b) {
        uint8_t* p = buf.data() + b * bs;
        for (size_t i = 0; i < bs; ++i) p[i] = static_cast<uint8_t>(u8(rng));
        if (t == T_Q4_K) {
            const uint16_t d  = f32_to_fp16_bits(fsc(rng) * 0.4f);
            const uint16_t dm = f32_to_fp16_bits(fsc(rng) * 0.25f);
            std::memcpy(p, &d, 2);
            std::memcpy(p + 2, &dm, 2);
        } else if (t == T_Q2_K) {
            const uint16_t d  = subnormal_d ? static_cast<uint16_t>(sub_d(rng)) : f32_to_fp16_bits(fsc(rng) * 0.45f);
            const uint16_t dm = f32_to_fp16_bits(fsc(rng) * 0.25f);
            std::memcpy(p + 80, &d, 2);
            std::memcpy(p + 82, &dm, 2);
        } else if (t == T_Q3_K) {
            const uint16_t d = subnormal_d ? static_cast<uint16_t>(sub_d(rng)) : f32_to_fp16_bits(fsc(rng) * 0.35f);
            std::memcpy(p + 108, &d, 2);
        } else if (t == T_IQ4_XS) {
            const uint16_t d = subnormal_d ? static_cast<uint16_t>(sub_d(rng)) : f32_to_fp16_bits(fsc(rng) * 0.08f);
            std::memcpy(p, &d, 2);
        }
    }
    return buf;
}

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

// =================================================================================================
// Suite 1: 2P/8C Warp-Specialized MoE Prefill (STRATA_PF_MOE_WS=1) 0-ULP Parity vs kscalar_v3
// =================================================================================================

void run_ws_vs_ksv3_case(int gu_type, int d_type, int T, int n_exp, bool dm16,
                         bool subnormal_d, bool odd_align_off, bool test_graph_3x,
                         cudaStream_t stream) {
    const size_t gu_row = static_cast<size_t>(kEmbd / 256) * quant_block_bytes(gu_type);
    const size_t d_row  = static_cast<size_t>(kFF / 256)   * quant_block_bytes(d_type);
    const size_t pad_off = !odd_align_off ? 0u
        : (gu_type == T_IQ4_XS && d_type == T_IQ4_XS) ? 8u
        : (gu_type == T_Q2_K   && (d_type == T_Q2_K || d_type == T_IQ4_XS)) ? 4u
        : (gu_type == T_Q3_K   && (d_type == T_Q3_K || d_type == T_IQ4_XS)) ? 2u
        : 0u;
    const size_t up_off   = static_cast<size_t>(kFF) * gu_row + pad_off;
    const size_t down_off = (up_off + static_cast<size_t>(kFF) * gu_row + (d_type == T_IQ4_XS ? 7u : 0u)) &
                            ~(d_type == T_IQ4_XS ? size_t(7) : size_t(0));
    const size_t blob_bytes = down_off + static_cast<size_t>(kEmbd) * d_row;

    std::mt19937 rng(static_cast<uint32_t>(20261228u + T * 41 + gu_type * 17 + d_type * 11 + (subnormal_d ? 131 : 0)));
    std::normal_distribution<float> nd(0.0f, 0.75f);

    std::vector<float> h_x_f32(static_cast<size_t>(T) * static_cast<size_t>(kEmbd));
    for (float& v : h_x_f32) v = nd(rng);
    std::vector<MarlinActQ81Block64> h_xa(static_cast<size_t>(T) * static_cast<size_t>(kEmbd / 64));
    CHECK(marlin_quantize_act_f32_to_q8_1_cpu(h_x_f32.data(), h_xa.data(), T, kEmbd), "quantize_act failed");

    // Ragged routing with empty experts, tiny tails (1..32), and multi-tile (>64) experts.
    const int top_k = 4;
    const int64_t n_rows = static_cast<int64_t>(T) * top_k;
    std::vector<std::vector<int32_t>> exp_rows(static_cast<size_t>(n_exp));
    std::uniform_int_distribution<int> edist(0, n_exp - 1);
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < top_k; ++k) {
            int ex = (n_exp >= 4 && (t % 3 == 0) && k == 0) ? 0 : edist(rng);
            if (n_exp >= 4 && ex == n_exp - 1 && (t & 1)) ex = 1;  // keep expert n_exp-1 sparse/tiny
            exp_rows[static_cast<size_t>(ex)].push_back(t);
        }
    }
    std::vector<int32_t> h_off(static_cast<size_t>(n_exp + 1), 0);
    std::vector<int32_t> h_src;
    h_src.reserve(static_cast<size_t>(n_rows));
    for (int e = 0; e < n_exp; ++e) {
        h_off[static_cast<size_t>(e)] = static_cast<int32_t>(h_src.size());
        for (int32_t r : exp_rows[static_cast<size_t>(e)]) h_src.push_back(r);
    }
    h_off[static_cast<size_t>(n_exp)] = static_cast<int32_t>(h_src.size());

    std::vector<uint8_t*> d_blobs(static_cast<size_t>(n_exp), nullptr);
    std::vector<const uint8_t*> blob_ptrs(static_cast<size_t>(n_exp), nullptr);
    for (int e = 0; e < n_exp; ++e) {
        std::vector<uint8_t> h_blob(blob_bytes, 0u);
        const auto g_blk = make_random_quant_blocks(gu_type, static_cast<size_t>(kFF) * (kEmbd / 256), 100u + e * 3u, subnormal_d);
        const auto u_blk = make_random_quant_blocks(gu_type, static_cast<size_t>(kFF) * (kEmbd / 256), 200u + e * 3u, subnormal_d);
        const auto d_blk = make_random_quant_blocks(d_type,  static_cast<size_t>(kEmbd) * (kFF / 256), 300u + e * 3u, subnormal_d);
        std::memcpy(h_blob.data(), g_blk.data(), g_blk.size());
        std::memcpy(h_blob.data() + up_off, u_blk.data(), u_blk.size());
        std::memcpy(h_blob.data() + down_off, d_blk.data(), d_blk.size());
        CK(cudaMalloc(&d_blobs[static_cast<size_t>(e)], blob_bytes));
        CK(cudaMemcpyAsync(d_blobs[static_cast<size_t>(e)], h_blob.data(), blob_bytes, cudaMemcpyHostToDevice, stream));
        blob_ptrs[static_cast<size_t>(e)] = d_blobs[static_cast<size_t>(e)];
    }

    int32_t* d_off = nullptr;
    int32_t* d_src = nullptr;
    void*    d_xa  = nullptr;
    CK(cudaMalloc(&d_off, h_off.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_src, h_src.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_xa,  h_xa.size() * sizeof(MarlinActQ81Block64)));
    CK(cudaMemcpyAsync(d_off, h_off.data(), h_off.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CK(cudaMemcpyAsync(d_src, h_src.data(), h_src.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CK(cudaMemcpyAsync(d_xa,  h_xa.data(),  h_xa.size() * sizeof(MarlinActQ81Block64), cudaMemcpyHostToDevice, stream));

    const size_t ha_bytes = static_cast<size_t>(n_rows) * static_cast<size_t>(kFF / 64) * 80u;
    const size_t dm_bytes = static_cast<size_t>(n_rows) * static_cast<size_t>(kEmbd) * (dm16 ? 2u : 4u);

    GuardedDevBuf d_ha_ref, d_dm_ref, d_ha_ws, d_dm_ws;
    d_ha_ref.alloc(ha_bytes);
    d_dm_ref.alloc(dm_bytes);
    d_ha_ws.alloc(ha_bytes);
    d_dm_ws.alloc(dm_bytes);

    AgxMoeNativeArgs a_ref{};
    a_ref.gu_type   = gu_type;
    a_ref.d_type    = d_type;
    a_ref.e0        = 0;
    a_ref.e1        = n_exp;
    a_ref.n_rows    = n_rows;
    a_ref.gu_row    = gu_row;
    a_ref.d_row     = d_row;
    a_ref.up_off    = up_off;
    a_ref.down_off  = down_off;
    a_ref.blobs     = blob_ptrs.data();
    a_ref.off       = d_off;
    a_ref.xa        = d_xa;
    a_ref.src       = d_src;
    a_ref.ha        = d_ha_ref.ptr();
    a_ref.dm        = static_cast<float*>(d_dm_ref.ptr());
    a_ref.stream    = stream;
    a_ref.dm16_want = dm16;

    AgxMoeNativeArgs a_ws = a_ref;
    a_ws.ha = d_ha_ws.ptr();
    a_ws.dm = static_cast<float*>(d_dm_ws.ptr());

    CHECK(try_moe_prefill_kscalar_v3_gu_stage_agx(a_ref), "kscalar_v3 gu stage failed");
    CHECK(try_moe_prefill_kscalar_v3_down_stage_agx(a_ref, dm16), "kscalar_v3 down stage failed");

    CHECK(try_moe_prefill_ws_gu_stage_agx(a_ws), "ws gu stage failed");
    CHECK(try_moe_prefill_ws_down_stage_agx(a_ws, dm16), "ws down stage failed");
    CK(cudaStreamSynchronize(stream));

    d_ha_ws.check_canaries("ws ha");
    d_dm_ws.check_canaries("ws dm");

    std::vector<uint8_t> h_ha_ref(ha_bytes), h_ha_ws(ha_bytes);
    std::vector<uint8_t> h_dm_ref(dm_bytes), h_dm_ws(dm_bytes);
    CK(cudaMemcpy(h_ha_ref.data(), d_ha_ref.ptr(), ha_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_ha_ws.data(),  d_ha_ws.ptr(),  ha_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_dm_ref.data(), d_dm_ref.ptr(), dm_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_dm_ws.data(),  d_dm_ws.ptr(),  dm_bytes, cudaMemcpyDeviceToHost));

    // Exact 0-ULP memcmp == 0 on BOTH GU (Q8_1 ha[]) AND Down (FP32 / DM16 dm[])
    const bool ha_exact = (std::memcmp(h_ha_ref.data(), h_ha_ws.data(), ha_bytes) == 0);
    const bool dm_exact = (std::memcmp(h_dm_ref.data(), h_dm_ws.data(), dm_bytes) == 0);
    uint32_t max_ulp = 0u;
    if (!dm16) {
        const float* pr = reinterpret_cast<const float*>(h_dm_ref.data());
        const float* pw = reinterpret_cast<const float*>(h_dm_ws.data());
        const size_t nf = dm_bytes / 4u;
        for (size_t i = 0; i < nf; ++i) {
            max_ulp = std::max(max_ulp, f32_ulp_diff(pr[i], pw[i]));
        }
    }
    CHECK(ha_exact, "WS GU Q8_1 ha[] != kscalar_v3 (gu=%d d=%d T=%d)", gu_type, d_type, T);
    CHECK(dm_exact && max_ulp == 0u,
          "WS Down dm[] != kscalar_v3 (gu=%d d=%d T=%d dm16=%d max_ulp=%u)", gu_type, d_type, T, dm16 ? 1 : 0, max_ulp);

    // 3x CUDA Graph capture + replay check (zero cudaMemset, changing inputs on every replay)
    if (test_graph_3x) {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        CHECK(try_moe_prefill_ws_gu_stage_agx(a_ws), "graph ws gu failed");
        CHECK(try_moe_prefill_ws_down_stage_agx(a_ws, dm16), "graph ws down failed");
        CK(cudaStreamEndCapture(stream, &graph));
        CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        for (int rep = 0; rep < 3; ++rep) {
            for (float& v : h_x_f32) v = nd(rng);
            CHECK(marlin_quantize_act_f32_to_q8_1_cpu(h_x_f32.data(), h_xa.data(), T, kEmbd), "rep quantize failed");
            CK(cudaMemcpyAsync(d_xa, h_xa.data(), h_xa.size() * sizeof(MarlinActQ81Block64), cudaMemcpyHostToDevice, stream));
            CHECK(try_moe_prefill_kscalar_v3_gu_stage_agx(a_ref), "rep ref gu failed");
            CHECK(try_moe_prefill_kscalar_v3_down_stage_agx(a_ref, dm16), "rep ref down failed");
            CK(cudaGraphLaunch(exec, stream));
            CK(cudaStreamSynchronize(stream));
            CK(cudaMemcpy(h_dm_ref.data(), d_dm_ref.ptr(), dm_bytes, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_dm_ws.data(),  d_dm_ws.ptr(),  dm_bytes, cudaMemcpyDeviceToHost));
            CHECK(std::memcmp(h_dm_ref.data(), h_dm_ws.data(), dm_bytes) == 0,
                  "3x CUDA graph replay memcmp != 0 on rep=%d (gu=%d d=%d)", rep, gu_type, d_type);
        }
        d_ha_ws.check_canaries("graph3x ws ha");
        d_dm_ws.check_canaries("graph3x ws dm");
        CK(cudaGraphExecDestroy(exec));
        CK(cudaGraphDestroy(graph));
    }

    for (uint8_t* p : d_blobs) (void) cudaFree(p);
    (void) cudaFree(d_xa);
    (void) cudaFree(d_src);
    (void) cudaFree(d_off);

    std::printf("  [PASS] ws_moe gu=%2d d=%2d T=%3d dm16=%d sub=%d odd=%d graph3x=%d | 0-ULP memcmp==0\n",
                gu_type, d_type, T, dm16 ? 1 : 0, subnormal_d ? 1 : 0, odd_align_off ? 1 : 0, test_graph_3x ? 1 : 0);
}

void suite_1_ws_moe(cudaStream_t stream, bool quick) {
    std::printf("=== Suite 1: 2P/8C Warp-Specialized MoE Prefill (STRATA_PF_MOE_WS=1) ===\n");
    CHECK(!moe_prefill_ws_supported_agx(T_IQ4_XS, T_IQ4_XS, false), "STRATA_PF_MOE_WS default=0 violated");
    CHECK(moe_prefill_ws_supported_agx(T_IQ4_XS, T_IQ4_XS, true), "WS IQ4_XS not supported");
    CHECK(moe_prefill_ws_supported_agx(T_Q4_K,   T_Q4_K,   true), "WS Q4_K not supported");
    CHECK(moe_prefill_ws_supported_agx(T_Q3_K,   T_IQ4_XS, true), "WS Q3_K/IQ4_XS not supported");
    CHECK(moe_prefill_ws_supported_agx(T_Q2_K,   T_IQ4_XS, true), "WS Q2_K/IQ4_XS not supported");

    const int occ_iq4 = moe_prefill_ws_occ_for_agx(T_IQ4_XS);
    const int occ_q4k = moe_prefill_ws_occ_for_agx(T_Q4_K);
    const int occ_q3k = moe_prefill_ws_occ_for_agx(T_Q3_K);
    const int occ_q2k = moe_prefill_ws_occ_for_agx(T_Q2_K);
    std::printf("  [INFO] fail-closed occupancy: IQ4_XS=%d Q4_K=%d Q3_K=%d Q2_K=%d CTAs/SM\n",
                occ_iq4, occ_q4k, occ_q3k, occ_q2k);
    CHECK(occ_iq4 >= 2 && occ_q4k >= 2 && occ_q3k >= 2 && occ_q2k >= 2,
          "WS MoE occupancy must be >= 2 CTAs/SM across all 4 quant types");

    if (quick) {
        // Fast compute-sanitizer sweep: all 4 quant types + odd tails (T=1, 33, 65) + edge fixup + DM16
        run_ws_vs_ksv3_case(T_IQ4_XS, T_IQ4_XS, 33, 4, false, true,  true,  true,  stream);
        run_ws_vs_ksv3_case(T_Q4_K,   T_Q4_K,   65, 4, true,  false, false, false, stream);
        run_ws_vs_ksv3_case(T_Q3_K,   T_Q3_K,   33, 4, false, true,  true,  false, stream);
        run_ws_vs_ksv3_case(T_Q2_K,   T_Q2_K,   33, 4, false, true,  true,  false, stream);
        run_ws_vs_ksv3_case(T_IQ4_XS, T_Q4_K,    1, 2, false, false, false, false, stream);
        return;
    }

    // Full odd-tail matrix across all 4 quant formats: T in {1, 3, 4, 5, 31, 32, 33, 63, 64, 65}
    for (int T : {1, 3, 4, 5, 31, 32, 33, 63, 64, 65}) {
        run_ws_vs_ksv3_case(T_IQ4_XS, T_IQ4_XS, T, 6, false, false, false, (T == 65), stream);
        run_ws_vs_ksv3_case(T_Q4_K,   T_Q4_K,   T, 6, false, false, false, (T == 65), stream);
        run_ws_vs_ksv3_case(T_Q3_K,   T_IQ4_XS, T, 6, false, false, false, (T == 33), stream);
        run_ws_vs_ksv3_case(T_Q2_K,   T_IQ4_XS, T, 6, false, false, false, (T == 33), stream);
    }

    // Cross-quant + DM16 + subnormal FP16 d + non-16B edge fixup
    run_ws_vs_ksv3_case(T_IQ4_XS, T_Q4_K,   65, 6, true,  false, false, true,  stream);
    run_ws_vs_ksv3_case(T_Q4_K,   T_IQ4_XS, 65, 6, true,  false, false, false, stream);
    run_ws_vs_ksv3_case(T_Q3_K,   T_Q3_K,   65, 6, true,  true,  true,  false, stream);
    run_ws_vs_ksv3_case(T_Q2_K,   T_Q2_K,   65, 6, true,  true,  true,  false, stream);
    run_ws_vs_ksv3_case(T_IQ4_XS, T_IQ4_XS, 65, 6, false, true,  true,  false, stream);
}

// =================================================================================================
// Suite 2: sm_89-only Contiguous <= 48.0 MiB L2HotArena Live CUDA Verification
// =================================================================================================

__global__ void __launch_bounds__(256)
l2_hot_checksum_kernel(const uint32_t* __restrict__ ptr, size_t n_u32, uint32_t* __restrict__ out) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint32_t acc = 0u;
    for (size_t i = gid; i < n_u32; i += stride) {
        acc ^= (ptr[i] + static_cast<uint32_t>(i * 2654435761u));
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc ^= __shfl_down_sync(0xFFFFFFFFu, acc, off);
    }
    if ((threadIdx.x & 31) == 0) {
        atomicXor(out, acc);
    }
}

void suite_2_l2_hot_arena(int dev, cudaStream_t stream) {
    std::printf("=== Suite 2: sm_89-only Contiguous <= 48.0 MiB L2HotArena ===\n");
    int maj = 0, mnr = 0, l2 = 0, max_p = 0;
    CK(cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev));
    CK(cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev));
    CK(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev));
    CK(cudaDeviceGetAttribute(&max_p, cudaDevAttrMaxPersistingL2CacheSize, dev));

    std::vector<L2HotCandidate> cands;
    for (int64_t l = 0; l < 12; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        cands.push_back({p + "ffn_gate_shexp.weight", 1114112ull, L2HotSourceKind::kNativeData});
        cands.push_back({p + "ffn_up_shexp.weight",   1114112ull, L2HotSourceKind::kNativeData});
        cands.push_back({p + "ffn_down_shexp.weight", 1114112ull, L2HotSourceKind::kNativeData});
        cands.push_back({p + "ffn_gate_inp.weight",   1048576ull, L2HotSourceKind::kWeightTable});
        cands.push_back({p + "hc_attn_norm.weight",   8192ull,    L2HotSourceKind::kWeightTable});
        cands.push_back({p + "hc_attn_down.weight",   8912896ull, L2HotSourceKind::kWeightTable});
    }

    const bool expect_sm89 =
        (maj == 8 && mnr == 9 &&
         static_cast<size_t>(l2) >= kL2HotArenaAd102MinL2 &&
         static_cast<size_t>(max_p) >= kL2HotArenaHardCapBytes);
    CHECK(l2_hot_arena_device_eligible_agx(dev) == expect_sm89, "device eligibility matches sm_89 contract");

    const bool ok = l2_hot_arena_prepare_from_candidates_agx(dev, 0, 12, cands, /*force_enable=*/true);
    if (!expect_sm89) {
        CHECK(!ok, "sm_86 / WDDM must cleanly no-op L2HotArena");
        const void* b = nullptr;
        size_t sz = 0u;
        CHECK(!l2_hot_arena_query_device_agx(dev, b, sz), "no L2HotArena allocated on sm_86/WDDM");
        CHECK(cudaGetLastError() == cudaSuccess, "clean cudaSuccess after sm_86/WDDM no-op");
        std::printf("  [PASS] sm_%d%d (L2=%.1f MiB, max_persist=%.2f MiB): clean zero-VRAM no-op\n",
                    maj, mnr, static_cast<double>(l2) / 1048576.0, static_cast<double>(max_p) / 1048576.0);
        return;
    }

    CHECK(ok, "sm_89 L2HotArena allocation succeeded");
    const void* base = nullptr;
    size_t bytes = 0u, count = 0u;
    CHECK(l2_hot_arena_query_device_agx(dev, base, bytes, &count), "query active L2HotArena");
    CHECK(base != nullptr && bytes > 0u && bytes <= kL2HotArenaHardCapBytes,
          "L2HotArena contiguous span strictly <= 48.000 MiB");
    CHECK(l2_hot_arena_has_native_tensor_agx("blk.0.ffn_gate_shexp.weight", false), "shexp admitted");
    CHECK(l2_hot_arena_has_wt_tensor_agx("blk.0.ffn_gate_inp.weight"), "router 0 admitted");
    CHECK(!l2_hot_arena_has_wt_tensor_agx("blk.11.ffn_gate_inp.weight"), "12L router 11 stays outside 48 MiB cap");
    CHECK(!l2_hot_arena_has_wt_tensor_agx("blk.0.hc_attn_down.weight"), "hc_attn_down excluded");

    void* p_shexp = l2_hot_arena_native_ptr_agx("blk.0.ffn_gate_shexp.weight", 1114112ull, false);
    void* p_rtr   = l2_hot_arena_wt_ptr_agx("blk.0.ffn_gate_inp.weight", 1048576ull);
    CHECK(p_shexp != nullptr && p_rtr != nullptr && p_shexp != p_rtr, "distinct valid hot pointers");
    const uintptr_t lo = reinterpret_cast<uintptr_t>(base);
    const uintptr_t hi = lo + bytes;
    CHECK(reinterpret_cast<uintptr_t>(p_shexp) >= lo && reinterpret_cast<uintptr_t>(p_shexp) + 1114112ull <= hi,
          "shexp inside contiguous L2HotArena");
    CHECK(reinterpret_cast<uintptr_t>(p_rtr) >= lo && reinterpret_cast<uintptr_t>(p_rtr) + 1048576ull <= hi,
          "router inside contiguous L2HotArena");

    // Arm unified L2 arbiter outside capture and assert live hitRatio==1.0, hitProp==Persisting, missProp==Normal.
    l2_arbiter_teardown_device_agx(dev);
    const size_t armed_sa = l2_arbiter_init_device_agx(dev, /*split_l2_enable=*/true, /*split_l2_req_mib=*/48);
    CHECK(armed_sa >= bytes && armed_sa <= kL2ArbiterAd102CapBytes, "arbiter armed >= slab bytes and <= 49.5 MiB");
    CHECK(l2_arbiter_apply_window_agx(dev, stream, base, bytes, true, 48), "apply L2HotArena window");

    cudaStreamAttrValue live_attr{};
    CK(cudaStreamGetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &live_attr));
    CHECK(live_attr.accessPolicyWindow.base_ptr == const_cast<void*>(base), "window base_ptr matches L2HotArena");
    CHECK(live_attr.accessPolicyWindow.num_bytes == bytes, "window num_bytes matches exact slab bytes");
    CHECK(std::fabs(live_attr.accessPolicyWindow.hitRatio - 1.0f) < 1e-6f, "window hitRatio == 1.0000f");
    CHECK(live_attr.accessPolicyWindow.hitProp == cudaAccessPropertyPersisting, "window hitProp == Persisting");
    CHECK(live_attr.accessPolicyWindow.missProp == cudaAccessPropertyNormal, "window missProp == Normal (never Streaming)");
    l2_arbiter_reset_window_agx(dev, stream);

    // CUDA Graph capture + 3x replay with L2HotArena window active inside capture.
    CK(cudaMemsetAsync(const_cast<void*>(base), 0x3Cu, bytes, stream));
    uint32_t* d_sum_ref = nullptr;
    uint32_t* d_sum_grp = nullptr;
    CK(cudaMalloc(&d_sum_ref, sizeof(uint32_t)));
    CK(cudaMalloc(&d_sum_grp, sizeof(uint32_t)));
    CK(cudaMemsetAsync(d_sum_ref, 0, sizeof(uint32_t), stream));
    l2_hot_checksum_kernel<<<128, 256, 0, stream>>>(static_cast<const uint32_t*>(base), bytes / 4u, d_sum_ref);
    uint32_t h_ref = 0u;
    CK(cudaMemcpyAsync(&h_ref, d_sum_ref, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
    CK(cudaStreamSynchronize(stream));

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    CK(cudaMemsetAsync(d_sum_grp, 0, sizeof(uint32_t), stream));
    CHECK(l2_arbiter_apply_window_agx(dev, stream, base, bytes, true, 48),
          "l2_arbiter_apply_window_agx succeeds inside CUDA Graph capture when pre-armed");
    l2_hot_checksum_kernel<<<128, 256, 0, stream>>>(static_cast<const uint32_t*>(base), bytes / 4u, d_sum_grp);
    l2_arbiter_reset_window_agx(dev, stream);
    CK(cudaStreamEndCapture(stream, &graph));
    CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    for (int rep = 0; rep < 3; ++rep) {
        CK(cudaGraphLaunch(exec, stream));
        uint32_t h_got = 0u;
        CK(cudaMemcpyAsync(&h_got, d_sum_grp, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
        CK(cudaStreamSynchronize(stream));
        CHECK(h_got == h_ref && h_got != 0u, "CUDA Graph L2HotArena replay checksum match");
    }

    CK(cudaGraphExecDestroy(exec));
    CK(cudaGraphDestroy(graph));
    (void) cudaFree(d_sum_grp);
    (void) cudaFree(d_sum_ref);
    l2_hot_arena_release_device_agx(dev);
    l2_arbiter_teardown_device_agx(dev);

    std::printf("  [PASS] sm_89 L2HotArena slab=%.3f MiB (<=48.000 MiB) tensors=%zu hitRatio=1.0000 missProp=Normal graph3x=OK\n",
                static_cast<double>(bytes) / 1048576.0, count);
}

}  // namespace

int main(int argc, char** argv) {
    const bool quick = quick_san_mode(argc, argv);
    int ndev = 0;
    const cudaError_t e = cudaGetDeviceCount(&ndev);
    if (e != cudaSuccess || ndev <= 0) {
        std::fprintf(stderr, "agx_ws_moe_l2arena_test: no CUDA device (%s)\n", cudaGetErrorString(e));
        return 1;
    }
    int dev = 0;
    CK(cudaGetDevice(&dev));
    cudaStream_t stream = nullptr;
    CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    suite_1_ws_moe(stream, quick);
    suite_2_l2_hot_arena(dev, stream);

    CK(cudaStreamSynchronize(stream));
    CK(cudaStreamDestroy(stream));
    std::printf("agx_ws_moe_l2arena_test: ALL PASS\n");
    return 0;
}
