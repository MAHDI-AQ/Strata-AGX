// src/agx/cuda/agx_decode_w32_parity_test.cu - Standalone 0-ULP CUDA parity,
// odd-tail dual-canary, fail-closed contract, and CUDA Graph capture/replay test suite for:
//   1. STRATA_MOE_SH9_W32=1|2      (`try_moe_sh9_w32_agx`)
//   2. STRATA_ROUTER_FUSED_WIDE=1  (`try_router_gemv_and_plan_wide_agx`)
//   3. STRATA_DENSE_Q6K_NOSPILL=1  (`try_dense_exact_nospill_cuda_agx`)
//   4. STRATA_T32_DENSE_2CTA=1     (`try_t32_dense_2cta_{q8_multi,q6_single}_agx`)

#include "strata/agx/cuda/moe_wide_tc_agx.hpp"
#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/moe_kqp_marlin_env.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

constexpr int kTypeQ8_0 = 8;
constexpr int kTypeQ6_K = 14;
constexpr size_t kCanaryBytes = 4096u;
constexpr uint32_t kCanaryMagic = 0xDEADBEEFu;

int g_fail = 0;

void check_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "[FAIL] CUDA %s: %s\n", what, cudaGetErrorString(e));
        ++g_fail;
        std::exit(1);
    }
}

void set_env_var(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v ? v : "");
#else
    if (v) setenv(k, v, 1);
    else unsetenv(k);
#endif
}

struct GuardedBuf {
    uint8_t* raw = nullptr;
    size_t payload_bytes = 0;

    void alloc(size_t bytes) {
        free_buf();
        payload_bytes = bytes;
        const size_t aligned = (bytes + 255u) & ~size_t(255u);
        check_cuda(cudaMalloc(&raw, kCanaryBytes + aligned + kCanaryBytes), "GuardedBuf::alloc");
        std::vector<uint32_t> pat(kCanaryBytes / 4u, kCanaryMagic);
        check_cuda(cudaMemcpy(raw, pat.data(), kCanaryBytes, cudaMemcpyHostToDevice), "canary_lo");
        check_cuda(cudaMemcpy(raw + kCanaryBytes + aligned, pat.data(), kCanaryBytes, cudaMemcpyHostToDevice), "canary_hi");
        check_cuda(cudaMemset(raw + kCanaryBytes, 0, aligned), "payload_zero");
        check_cuda(cudaStreamSynchronize(nullptr), "alloc_sync");
    }

    void* ptr() const { return raw + kCanaryBytes; }

    bool check_canaries(const char* lbl) const {
        const size_t aligned = (payload_bytes + 255u) & ~size_t(255u);
        std::vector<uint32_t> lo(kCanaryBytes / 4u, 0u);
        std::vector<uint32_t> hi(kCanaryBytes / 4u, 0u);
        check_cuda(cudaMemcpy(lo.data(), raw, kCanaryBytes, cudaMemcpyDeviceToHost), "check_lo");
        check_cuda(cudaMemcpy(hi.data(), raw + kCanaryBytes + aligned, kCanaryBytes, cudaMemcpyDeviceToHost), "check_hi");
        for (size_t i = 0; i < lo.size(); ++i) {
            if (lo[i] != kCanaryMagic) {
                std::fprintf(stderr, "[FAIL] %s underflow canary corrupted at word %zu (0x%08x)\n", lbl, i, lo[i]);
                ++g_fail;
                return false;
            }
            if (hi[i] != kCanaryMagic) {
                std::fprintf(stderr, "[FAIL] %s overflow canary corrupted at word %zu (0x%08x)\n", lbl, i, hi[i]);
                ++g_fail;
                return false;
            }
        }
        return true;
    }

    void free_buf() {
        if (raw) {
            (void) cudaFree(raw);
            raw = nullptr;
            payload_bytes = 0;
        }
    }
    ~GuardedBuf() { free_buf(); }
};

bool expect_bytes_eq(const void* ref, const void* got, size_t nbytes, const char* lbl) {
    if (std::memcmp(ref, got, nbytes) == 0) return true;
    const auto* a = static_cast<const uint8_t*>(ref);
    const auto* b = static_cast<const uint8_t*>(got);
    for (size_t i = 0; i < nbytes; ++i) {
        if (a[i] != b[i]) {
            std::fprintf(stderr, "[FAIL] %s byte mismatch at [%zu]: ref=0x%02x got=0x%02x\n", lbl, i, a[i], b[i]);
            break;
        }
    }
    ++g_fail;
    return false;
}

bool expect_f32_eq(const float* ref, const float* got, size_t count, const char* lbl) {
    if (std::memcmp(ref, got, count * sizeof(float)) == 0) return true;
    for (size_t i = 0; i < count; ++i) {
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, ref + i, 4);
        std::memcpy(&ub, got + i, 4);
        if (ua != ub) {
            std::fprintf(stderr, "[FAIL] %s float[%zu] mismatch: ref=%.9g (0x%08x) vs got=%.9g (0x%08x)\n",
                         lbl, i, ref[i], ua, got[i], ub);
            break;
        }
    }
    ++g_fail;
    return false;
}

uint16_t f32_to_bf16_rn(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t bias = ((u >> 16) & 1u) + 0x7fffu;
    return static_cast<uint16_t>((u + bias) >> 16);
}

uint16_t f32_to_fp16_bits(float f) {
    const __half h = __float2half_rn(f);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, 2);
    return bits;
}

void fill_f32_vec(std::vector<float>& v, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    for (size_t i = 0; i < v.size(); ++i) {
        if (i % 67u == 0u) v[i] = -0.0f;
        else if (i % 71u == 0u) v[i] = 0.0f;
        else v[i] = dist(rng);
    }
}

void fill_q8_0_weights(std::vector<uint8_t>& buf, int n_in, int n_out, uint32_t seed, bool inject_neg_zero_row = false) {
    const size_t n_blocks = static_cast<size_t>(n_out) * static_cast<size_t>(n_in / 32);
    buf.assign(n_blocks * 34u, 0u);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d_dist(-0.08f, 0.08f);
    std::uniform_int_distribution<int> q_dist(-127, 127);
    for (int r = 0; r < n_out; ++r) {
        const bool zero_row = inject_neg_zero_row && (r == 0 || r == n_out - 1);
        for (int b = 0; b < n_in / 32; ++b) {
            uint8_t* blk = buf.data() + (static_cast<size_t>(r) * (n_in / 32) + b) * 34u;
            const uint16_t db = f32_to_fp16_bits(zero_row ? -0.05f : d_dist(rng));
            std::memcpy(blk, &db, 2);
            for (int j = 0; j < 32; ++j) {
                blk[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(zero_row ? 0 : q_dist(rng)));
            }
        }
    }
}

void fill_q6_k_weights(std::vector<uint8_t>& buf, int n_in, int n_out, uint32_t seed, bool inject_neg_zero_row = false) {
    const int n_sb = n_in / 256;
    buf.assign(static_cast<size_t>(n_out) * static_cast<size_t>(n_sb) * 210u, 0u);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d_dist(-0.04f, 0.04f);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> sc_dist(-32, 31);
    for (int r = 0; r < n_out; ++r) {
        const bool zero_row = inject_neg_zero_row && (r == 0 || r == n_out - 1);
        for (int sb = 0; sb < n_sb; ++sb) {
            uint8_t* blk = buf.data() + (static_cast<size_t>(r) * n_sb + sb) * 210u;
            for (int i = 0; i < 128; ++i) blk[i] = zero_row ? 0u : static_cast<uint8_t>(byte_dist(rng));
            for (int i = 0; i < 64; ++i)  blk[128 + i] = zero_row ? 0xAAu : static_cast<uint8_t>(byte_dist(rng));
            for (int i = 0; i < 16; ++i)  blk[192 + i] = static_cast<uint8_t>(static_cast<int8_t>(zero_row ? 0 : sc_dist(rng)));
            const uint16_t db = f32_to_fp16_bits(zero_row ? -0.03f : d_dist(rng));
            std::memcpy(blk + 208, &db, 2);
        }
    }
}

// Chunk upstream native_q8_0_mmvq / native_q6_k_mmvq into <= 16-column passes (MAX_NCOLS == 16
// under STRATA_WINDOW_MAX_T=32, matching native_mmvq.cu:6318) for bit-exact reference generation.
void ref_q8_0_mmvq(const void* w, const void* x_q8_1, float* y, int n_in, int n_out, int T, cudaStream_t cs) {
    const size_t col_bytes = strata::kernels::native_q8_1_bytes(n_in, 1);
    for (int j = 0; j < T; j += 16) {
        const int nj = (T - j < 16) ? (T - j) : 16;
        strata::kernels::native_q8_0_mmvq(
            w, static_cast<const uint8_t*>(x_q8_1) + static_cast<size_t>(j) * col_bytes,
            y + static_cast<size_t>(j) * static_cast<size_t>(n_out), n_in, n_out, nj, cs);
    }
}

void ref_q6_k_mmvq(const void* w, const void* x_q8_1, float* y, int n_in, int n_out, int T, cudaStream_t cs) {
    const size_t col_bytes = strata::kernels::native_q8_1_bytes(n_in, 1);
    for (int j = 0; j < T; j += 16) {
        const int nj = (T - j < 16) ? (T - j) : 16;
        strata::kernels::native_q6_k_mmvq(
            w, static_cast<const uint8_t*>(x_q8_1) + static_cast<size_t>(j) * col_bytes,
            y + static_cast<size_t>(j) * static_cast<size_t>(n_out), n_in, n_out, nj, cs);
    }
}

// ============================================================================
// Suite 1: STRATA_MOE_SH9_W32=1|2 (0-ULP vs native_q8_0_mmvq + swiglu_q8_1)
// ============================================================================
void test_sh9_w32(cudaStream_t cs) {
    std::printf("[SUITE 1] STRATA_MOE_SH9_W32=1|2 0-ULP parity + graph replay...\n");
    constexpr int kN = 2048;
    constexpr int kFF = 512;
    constexpr int kMaxT = 32;

    std::vector<uint8_t> h_gate, h_up, h_down;
    fill_q8_0_weights(h_gate, kN, kFF, 101u, true);
    fill_q8_0_weights(h_up,   kN, kFF, 102u, false);
    fill_q8_0_weights(h_down, kFF, kN, 103u, true);

    std::vector<float> h_x(static_cast<size_t>(kMaxT) * kN);
    fill_f32_vec(h_x, 104u);

    GuardedBuf d_gate, d_up, d_down, d_xf, d_xq;
    GuardedBuf d_ref_g, d_ref_u, d_ref_hq, d_ref_out;
    GuardedBuf d_agx_hq, d_agx_out;
    d_gate.alloc(h_gate.size());
    d_up.alloc(h_up.size());
    d_down.alloc(h_down.size());
    d_xf.alloc(h_x.size() * sizeof(float));
    d_xq.alloc(strata::kernels::native_q8_1_bytes(kN, kMaxT));
    d_ref_g.alloc(static_cast<size_t>(kMaxT) * kFF * sizeof(float));
    d_ref_u.alloc(static_cast<size_t>(kMaxT) * kFF * sizeof(float));
    d_ref_hq.alloc(strata::kernels::native_q8_1_bytes(kFF, kMaxT));
    d_ref_out.alloc(static_cast<size_t>(kMaxT) * kN * sizeof(float));
    d_agx_hq.alloc(strata::kernels::native_q8_1_bytes(kFF, kMaxT));
    d_agx_out.alloc(static_cast<size_t>(kMaxT) * kN * sizeof(float));

    check_cuda(cudaMemcpy(d_gate.ptr(), h_gate.data(), h_gate.size(), cudaMemcpyHostToDevice), "sh9_gate");
    check_cuda(cudaMemcpy(d_up.ptr(),   h_up.data(),   h_up.size(),   cudaMemcpyHostToDevice), "sh9_up");
    check_cuda(cudaMemcpy(d_down.ptr(), h_down.data(), h_down.size(), cudaMemcpyHostToDevice), "sh9_down");
    check_cuda(cudaMemcpy(d_xf.ptr(),   h_x.data(),    h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "sh9_x");
    check_cuda(cudaStreamSynchronize(nullptr), "sh9_h2d_sync");
    strata::kernels::native_quantize_q8_1(static_cast<const float*>(d_xf.ptr()), d_xq.ptr(), kN, kMaxT, cs);
    check_cuda(cudaStreamSynchronize(cs), "sh9_q8_sync");

    // Mode 0 fail-closed check
    set_env_var("STRATA_MOE_SH9_W32", "0");
    strata::agx::reset_moe_kqp_marlin_env_for_tests();
    if (strata::agx::cuda::try_moe_sh9_w32_agx(24, d_xq.ptr(), d_gate.ptr(), d_up.ptr(), d_down.ptr(),
                                               d_agx_hq.ptr(), static_cast<float*>(d_agx_out.ptr()), kN, kFF, cs)) {
        std::fprintf(stderr, "[FAIL] sh9_w32 ran when mode=0\n");
        ++g_fail;
    }

    // Mode 1 must decline T<=16 and accept T=17..32
    set_env_var("STRATA_MOE_SH9_W32", "1");
    strata::agx::reset_moe_kqp_marlin_env_for_tests();
    if (strata::agx::cuda::try_moe_sh9_w32_agx(16, d_xq.ptr(), d_gate.ptr(), d_up.ptr(), d_down.ptr(),
                                               d_agx_hq.ptr(), static_cast<float*>(d_agx_out.ptr()), kN, kFF, cs)) {
        std::fprintf(stderr, "[FAIL] sh9_w32 mode=1 accepted T=16\n");
        ++g_fail;
    }

    // Mode 2 covers T=1..32; also verify alias guard (x_q8_1 == sh_hq_q8_1) declines
    set_env_var("STRATA_MOE_SH9_W32", "2");
    strata::agx::reset_moe_kqp_marlin_env_for_tests();
    if (strata::agx::cuda::try_moe_sh9_w32_agx(17, d_xq.ptr(), d_gate.ptr(), d_up.ptr(), d_down.ptr(),
                                               d_xq.ptr(), static_cast<float*>(d_agx_out.ptr()), kN, kFF, cs)) {
        std::fprintf(stderr, "[FAIL] sh9_w32 failed to reject aliased x_q8_1 == sh_hq_q8_1\n");
        ++g_fail;
    }

    const int kTs[] = {1, 5, 8, 12, 16, 17, 24, 31, 32};
    for (int T : kTs) {
        const size_t hq_bytes = strata::kernels::native_q8_1_bytes(kFF, T);
        const size_t out_cnt  = static_cast<size_t>(T) * kN;

        // Exact upstream reference: SmallTraits<Q80Block, 8> + native_swiglu_quantize_q8_1 + Down
        strata::kernels::native_mmvq_set_multi_exact(true);
        ref_q8_0_mmvq(d_gate.ptr(), d_xq.ptr(), static_cast<float*>(d_ref_g.ptr()), kN, kFF, T, cs);
        ref_q8_0_mmvq(d_up.ptr(),   d_xq.ptr(), static_cast<float*>(d_ref_u.ptr()), kN, kFF, T, cs);
        strata::kernels::native_swiglu_quantize_q8_1(static_cast<const float*>(d_ref_g.ptr()),
                                                     static_cast<const float*>(d_ref_u.ptr()),
                                                     d_ref_hq.ptr(), kFF, T, cs);
        ref_q8_0_mmvq(d_down.ptr(), d_ref_hq.ptr(), static_cast<float*>(d_ref_out.ptr()), kFF, kN, T, cs);

        check_cuda(cudaMemsetAsync(d_agx_hq.ptr(), 0x5A, hq_bytes, cs), "sh9_clr_hq");
        check_cuda(cudaMemsetAsync(d_agx_out.ptr(), 0x5A, out_cnt * sizeof(float), cs), "sh9_clr_out");

        const bool ok = strata::agx::cuda::try_moe_sh9_w32_agx(
            T, d_xq.ptr(), d_gate.ptr(), d_up.ptr(), d_down.ptr(),
            d_agx_hq.ptr(), static_cast<float*>(d_agx_out.ptr()), kN, kFF, cs);
        check_cuda(cudaStreamSynchronize(cs), "sh9_sync");
        if (!ok) {
            std::fprintf(stderr, "[FAIL] sh9_w32 returned false for T=%d\n", T);
            ++g_fail;
            continue;
        }

        std::vector<uint8_t> r_hq(hq_bytes), g_hq(hq_bytes);
        std::vector<float> r_out(out_cnt), g_out(out_cnt);
        check_cuda(cudaMemcpy(r_hq.data(),  d_ref_hq.ptr(),  hq_bytes, cudaMemcpyDeviceToHost), "d2h_rhq");
        check_cuda(cudaMemcpy(g_hq.data(),  d_agx_hq.ptr(),  hq_bytes, cudaMemcpyDeviceToHost), "d2h_ghq");
        check_cuda(cudaMemcpy(r_out.data(), d_ref_out.ptr(), out_cnt * sizeof(float), cudaMemcpyDeviceToHost), "d2h_rout");
        check_cuda(cudaMemcpy(g_out.data(), d_agx_out.ptr(), out_cnt * sizeof(float), cudaMemcpyDeviceToHost), "d2h_gout");

        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "sh9_w32_hq_T%d", T);
        expect_bytes_eq(r_hq.data(), g_hq.data(), hq_bytes, lbl);
        std::snprintf(lbl, sizeof(lbl), "sh9_w32_out_T%d", T);
        expect_f32_eq(r_out.data(), g_out.data(), out_cnt, lbl);
    }

    // CUDA Graph capture + 2x replay check at T=31
    {
        constexpr int T = 31;
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        check_cuda(cudaStreamBeginCapture(cs, cudaStreamCaptureModeGlobal), "sh9_cap_begin");
        const bool ok = strata::agx::cuda::try_moe_sh9_w32_agx(
            T, d_xq.ptr(), d_gate.ptr(), d_up.ptr(), d_down.ptr(),
            d_agx_hq.ptr(), static_cast<float*>(d_agx_out.ptr()), kN, kFF, cs);
        check_cuda(cudaStreamEndCapture(cs, &graph), "sh9_cap_end");
        if (!ok) {
            std::fprintf(stderr, "[FAIL] sh9_w32 failed during graph capture\n");
            ++g_fail;
        }
        check_cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "sh9_inst");
        std::vector<float> r0(static_cast<size_t>(T) * kN), r1(static_cast<size_t>(T) * kN);
        for (int rep = 0; rep < 2; ++rep) {
            check_cuda(cudaMemsetAsync(d_agx_out.ptr(), 0, static_cast<size_t>(T) * kN * sizeof(float), cs), "sh9_rep_clr");
            check_cuda(cudaGraphLaunch(exec, cs), "sh9_launch");
            check_cuda(cudaStreamSynchronize(cs), "sh9_rep_sync");
            check_cuda(cudaMemcpy(rep == 0 ? r0.data() : r1.data(), d_agx_out.ptr(),
                                  static_cast<size_t>(T) * kN * sizeof(float), cudaMemcpyDeviceToHost), "sh9_rep_d2h");
        }
        expect_f32_eq(r0.data(), r1.data(), r0.size(), "sh9_w32_graph_replay_T31");
        check_cuda(cudaGraphExecDestroy(exec), "sh9_exec_destroy");
        check_cuda(cudaGraphDestroy(graph), "sh9_graph_destroy");
    }

    d_agx_hq.check_canaries("sh9_w32_hq");
    d_agx_out.check_canaries("sh9_w32_out");
    set_env_var("STRATA_MOE_SH9_W32", "0");
    strata::agx::reset_moe_kqp_marlin_env_for_tests();
}

// ============================================================================
// Suite 2: STRATA_ROUTER_FUSED_WIDE=1 (0-ULP GEMV+aux+top8+LPT plan, n=1..32)
// ============================================================================
void cpu_topk_256x8_ieee(const float* logits, int32_t* ids_out, float* w_out) {
    float vals[256];
    for (int i = 0; i < 256; ++i) vals[i] = std::isnan(logits[i]) ? -3.402823466e+38f : logits[i];
    float sel[8];
    float top0 = -3.402823466e+38f;
    for (int r = 0; r < 8; ++r) {
        float best = vals[0];
        int eid = 0;
        for (int i = 1; i < 256; ++i) {
            if (vals[i] > best || (vals[i] == best && i < eid)) { best = vals[i]; eid = i; }
        }
        if (r == 0) top0 = best;
        vals[eid] = -std::numeric_limits<float>::infinity();
        sel[r] = best;
        ids_out[r] = eid;
    }
    float w_raw[8];
    float sum = 0.0f;
    for (int r = 0; r < 8; ++r) {
        w_raw[r] = std::exp(sel[r] - top0);
        sum += w_raw[r];
    }
    sum = std::fmax(sum, 6.103515625e-5f);
    for (int r = 0; r < 8; ++r) w_out[r] = w_raw[r] / sum;
}

void test_router_fused_wide(cudaStream_t cs) {
    std::printf("[SUITE 2] STRATA_ROUTER_FUSED_WIDE=1 0-ULP parity + LPT plan + graph replay...\n");
    constexpr int kN = 2048;
    constexpr int kNE = 256;
    constexpr int kK = 8;
    constexpr int kMaxT = 32;
    constexpr long long kCapx = kMaxT * kK;
    constexpr long long kPtrOff = ((4 + (kCapx + 1) + 2 * kCapx) + 1) & ~1ll;
    constexpr long long kPlanI32 = kPtrOff + 4 * kCapx + 4;
    constexpr long long kBlob = 4096;

    std::vector<float> h_x(static_cast<size_t>(kMaxT) * kN);
    fill_f32_vec(h_x, 201u);

    std::mt19937 rng(202u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<uint16_t> h_w(static_cast<size_t>(kNE) * kN);
    std::vector<uint16_t> h_waux(kN);
    for (size_t i = 0; i < h_w.size(); ++i) h_w[i] = f32_to_bf16_rn(dist(rng));
    for (size_t i = 0; i < h_waux.size(); ++i) h_waux[i] = f32_to_bf16_rn(dist(rng));
    // Force identical rows 3 and 17 to exercise exact lowest-ID tie-breaking.
    std::memcpy(&h_w[17u * kN], &h_w[3u * kN], kN * sizeof(uint16_t));

    std::vector<int32_t> h_res(kNE);
    for (int e = 0; e < kNE; ++e) h_res[e] = (e * 7 + 3) % kNE;

    GuardedBuf d_x, d_w, d_waux, d_ref_logits, d_ref_aux, d_agx_logits, d_agx_aux;
    GuardedBuf d_ids, d_weights, d_res, d_plan, d_ctr, d_perr;
    d_x.alloc(h_x.size() * sizeof(float));
    d_w.alloc(h_w.size() * sizeof(uint16_t));
    d_waux.alloc(h_waux.size() * sizeof(uint16_t));
    d_ref_logits.alloc(static_cast<size_t>(kMaxT) * kNE * sizeof(float));
    d_ref_aux.alloc(static_cast<size_t>(kMaxT) * sizeof(float));
    d_agx_logits.alloc(static_cast<size_t>(kMaxT) * kNE * sizeof(float));
    d_agx_aux.alloc(static_cast<size_t>(kMaxT) * sizeof(float));
    d_ids.alloc(static_cast<size_t>(kMaxT) * kK * sizeof(int32_t));
    d_weights.alloc(static_cast<size_t>(kMaxT) * kK * sizeof(float));
    d_res.alloc(kNE * sizeof(int32_t));
    d_plan.alloc(static_cast<size_t>(kPlanI32 + 16) * sizeof(int32_t));
    d_ctr.alloc(sizeof(uint32_t));
    d_perr.alloc(sizeof(uint32_t));

    check_cuda(cudaMemcpy(d_x.ptr(),    h_x.data(),    h_x.size() * sizeof(float),    cudaMemcpyHostToDevice), "rfw_x");
    check_cuda(cudaMemcpy(d_w.ptr(),    h_w.data(),    h_w.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "rfw_w");
    check_cuda(cudaMemcpy(d_waux.ptr(), h_waux.data(), h_waux.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "rfw_waux");
    check_cuda(cudaMemcpy(d_res.ptr(),  h_res.data(),  kNE * sizeof(int32_t),         cudaMemcpyHostToDevice), "rfw_res");
    check_cuda(cudaStreamSynchronize(nullptr), "rfw_h2d_sync");

    const uint8_t* fake_cache = reinterpret_cast<const uint8_t*>(uintptr_t(0x10000000ull));

    set_env_var("STRATA_ROUTER_FUSED_WIDE", "1");
    strata::agx::reset_moe_kqp_marlin_env_for_tests();

    const int kTs[] = {1, 5, 8, 12, 16, 17, 24, 31, 32};
    for (int T : kTs) {
        // Upstream BF16 MMVF reference (token-by-token is bitwise identical to multi)
        for (int t = 0; t < T; ++t) {
            strata::kernels::bf16_gemv_fp32_mmvf(
                static_cast<const float*>(d_x.ptr()) + static_cast<size_t>(t) * kN,
                static_cast<const uint16_t*>(d_w.ptr()),
                static_cast<float*>(d_ref_logits.ptr()) + static_cast<size_t>(t) * kNE,
                kN, kNE, cs);
            strata::kernels::bf16_gemv_fp32_mmvf(
                static_cast<const float*>(d_x.ptr()) + static_cast<size_t>(t) * kN,
                static_cast<const uint16_t*>(d_waux.ptr()),
                static_cast<float*>(d_ref_aux.ptr()) + t,
                kN, 1, cs);
        }

        for (int want_plan = 0; want_plan <= 1; ++want_plan) {
            for (int fm = 0; fm <= 1; ++fm) {
                check_cuda(cudaMemsetAsync(d_agx_logits.ptr(), 0, static_cast<size_t>(T) * kNE * sizeof(float), cs), "rfw_clr_l");
                check_cuda(cudaMemsetAsync(d_agx_aux.ptr(),    0, static_cast<size_t>(T) * sizeof(float), cs), "rfw_clr_a");
                check_cuda(cudaMemsetAsync(d_perr.ptr(),       0, sizeof(uint32_t), cs), "rfw_clr_e");

                const bool ok = strata::agx::try_router_gemv_and_plan_wide_agx(
                    static_cast<const float*>(d_x.ptr()), kN,
                    static_cast<const uint16_t*>(d_w.ptr()),
                    static_cast<float*>(d_agx_logits.ptr()), kNE,
                    static_cast<const uint16_t*>(d_waux.ptr()),
                    static_cast<float*>(d_agx_aux.ptr()), 1,
                    static_cast<int32_t*>(d_ids.ptr()),
                    static_cast<float*>(d_weights.ptr()),
                    T, want_plan != 0,
                    want_plan ? static_cast<const int32_t*>(d_res.ptr()) : nullptr,
                    fake_cache, nullptr, kBlob,
                    static_cast<int32_t*>(d_plan.ptr()), kCapx,
                    static_cast<volatile uint32_t*>(d_perr.ptr()),
                    static_cast<uint32_t*>(d_ctr.ptr()), cs,
                    nullptr, fm != 0, false);
                check_cuda(cudaStreamSynchronize(cs), "rfw_sync");
                if (!ok) {
                    std::fprintf(stderr, "[FAIL] router_fused_wide returned false T=%d plan=%d fm=%d\n", T, want_plan, fm);
                    ++g_fail;
                    continue;
                }

                std::vector<float> ref_l(static_cast<size_t>(T) * kNE), got_l(static_cast<size_t>(T) * kNE);
                std::vector<float> ref_a(T), got_a(T);
                std::vector<int32_t> got_ids(static_cast<size_t>(T) * kK);
                std::vector<float> got_w(static_cast<size_t>(T) * kK);
                uint32_t ctr_after = 999u, perr_after = 999u;
                check_cuda(cudaMemcpy(ref_l.data(),   d_ref_logits.ptr(), ref_l.size() * sizeof(float), cudaMemcpyDeviceToHost), "rfw_d2h_rl");
                check_cuda(cudaMemcpy(got_l.data(),   d_agx_logits.ptr(), got_l.size() * sizeof(float), cudaMemcpyDeviceToHost), "rfw_d2h_gl");
                check_cuda(cudaMemcpy(ref_a.data(),   d_ref_aux.ptr(),    ref_a.size() * sizeof(float), cudaMemcpyDeviceToHost), "rfw_d2h_ra");
                check_cuda(cudaMemcpy(got_a.data(),   d_agx_aux.ptr(),    got_a.size() * sizeof(float), cudaMemcpyDeviceToHost), "rfw_d2h_ga");
                check_cuda(cudaMemcpy(got_ids.data(), d_ids.ptr(),        got_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "rfw_d2h_ids");
                check_cuda(cudaMemcpy(got_w.data(),   d_weights.ptr(),    got_w.size() * sizeof(float), cudaMemcpyDeviceToHost), "rfw_d2h_w");
                check_cuda(cudaMemcpy(&ctr_after,     d_ctr.ptr(),        sizeof(uint32_t), cudaMemcpyDeviceToHost), "rfw_d2h_ctr");
                check_cuda(cudaMemcpy(&perr_after,    d_perr.ptr(),       sizeof(uint32_t), cudaMemcpyDeviceToHost), "rfw_d2h_err");

                char lbl[64];
                std::snprintf(lbl, sizeof(lbl), "rfw_logits_T%d_p%d_fm%d", T, want_plan, fm);
                expect_f32_eq(ref_l.data(), got_l.data(), ref_l.size(), lbl);
                std::snprintf(lbl, sizeof(lbl), "rfw_aux_T%d_p%d_fm%d", T, want_plan, fm);
                expect_f32_eq(ref_a.data(), got_a.data(), ref_a.size(), lbl);
                if (ctr_after != 0u || perr_after != 0u) {
                    std::fprintf(stderr, "[FAIL] rfw T=%d plan=%d fm=%d ctr=%u perr=%u\n", T, want_plan, fm, ctr_after, perr_after);
                    ++g_fail;
                }

                // Verify exact top-8 ids & softmax weights vs CPU reference
                for (int t = 0; t < T; ++t) {
                    int32_t ref_ids[8];
                    float ref_w[8];
                    cpu_topk_256x8_ieee(ref_l.data() + static_cast<size_t>(t) * kNE, ref_ids, ref_w);
                    std::snprintf(lbl, sizeof(lbl), "rfw_ids_T%d_t%d_p%d_fm%d", T, t, want_plan, fm);
                    expect_bytes_eq(ref_ids, got_ids.data() + static_cast<size_t>(t) * kK, 8 * sizeof(int32_t), lbl);
                    const float tol = fm ? 2e-5f : 2e-6f;
                    for (int r = 0; r < 8; ++r) {
                        const float diff = std::fabs(ref_w[r] - got_w[t * 8 + r]);
                        if (!(diff <= tol)) {
                            std::fprintf(stderr, "[FAIL] rfw_w T=%d t=%d r=%d fm=%d ref=%.9g got=%.9g\n",
                                         T, t, r, fm, ref_w[r], got_w[t * 8 + r]);
                            ++g_fail;
                            break;
                        }
                    }
                }

                if (want_plan) {
                    // Build exact deterministic first-occurrence reference plan matching router_gemv_and_plan_256x8
                    const int n_ent = T * kK;
                    std::vector<int32_t> ref_start, ref_dst, ref_tok;
                    std::vector<unsigned long long> ref_ptr;
                    std::vector<int> first_seen(kNE, -1);
                    std::vector<int> grp_eids;
                    for (int i = 0; i < n_ent; ++i) {
                        const int e = got_ids[i];
                        if (first_seen[e] < 0) {
                            first_seen[e] = i;
                            grp_eids.push_back(e);
                        }
                    }
                    int cur_ent = 0;
                    for (int e : grp_eids) {
                        ref_start.push_back(cur_ent);
                        ref_ptr.push_back(reinterpret_cast<unsigned long long>(
                            fake_cache + static_cast<size_t>(h_res[e]) * static_cast<size_t>(kBlob)));
                        for (int i = 0; i < n_ent; ++i) {
                            if (got_ids[i] == e) {
                                ref_dst.push_back(i);
                                ref_tok.push_back(i >> 3);
                                ++cur_ent;
                            }
                        }
                    }
                    ref_start.push_back(n_ent);

                    std::vector<int32_t> h_pl(static_cast<size_t>(kPlanI32));
                    check_cuda(cudaMemcpy(h_pl.data(), d_plan.ptr(), h_pl.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "rfw_d2h_pl");
                    const int n_grp = static_cast<int>(grp_eids.size());
                    const int32_t* p_start = h_pl.data() + 4;
                    const int32_t* p_dst   = p_start + kCapx + 1;
                    const int32_t* p_tok   = p_dst + kCapx;
                    const unsigned long long* p_ptr = reinterpret_cast<const unsigned long long*>(h_pl.data() + kPtrOff);
                    const int32_t* p_start2 = h_pl.data() + kPtrOff + 4 * kCapx;
                    if (h_pl[0] != n_grp || h_pl[1] != n_ent || h_pl[2] != 0 || p_start2[0] != n_ent) {
                        std::fprintf(stderr, "[FAIL] rfw plan header T=%d fm=%d got=(%d,%d,%d,%d) exp=(%d,%d,0,%d)\n",
                                     T, fm, h_pl[0], h_pl[1], h_pl[2], p_start2[0], n_grp, n_ent, n_ent);
                        ++g_fail;
                    } else {
                        std::snprintf(lbl, sizeof(lbl), "rfw_plan_start_T%d_fm%d", T, fm);
                        expect_bytes_eq(ref_start.data(), p_start, static_cast<size_t>(n_grp + 1) * sizeof(int32_t), lbl);
                        std::snprintf(lbl, sizeof(lbl), "rfw_plan_ptr_T%d_fm%d", T, fm);
                        expect_bytes_eq(ref_ptr.data(), p_ptr, static_cast<size_t>(n_grp) * sizeof(unsigned long long), lbl);
                        std::snprintf(lbl, sizeof(lbl), "rfw_plan_dst_T%d_fm%d", T, fm);
                        expect_bytes_eq(ref_dst.data(), p_dst, static_cast<size_t>(n_ent) * sizeof(int32_t), lbl);
                        std::snprintf(lbl, sizeof(lbl), "rfw_plan_tok_T%d_fm%d", T, fm);
                        expect_bytes_eq(ref_tok.data(), p_tok, static_cast<size_t>(n_ent) * sizeof(int32_t), lbl);
                    }
                }
            }
        }
    }

    // CUDA Graph capture + 2x replay check at T=32 (verifies self-resetting ctr across replays)
    {
        constexpr int T = 32;
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        check_cuda(cudaStreamBeginCapture(cs, cudaStreamCaptureModeGlobal), "rfw_cap_begin");
        const bool ok = strata::agx::try_router_gemv_and_plan_wide_agx(
            static_cast<const float*>(d_x.ptr()), kN,
            static_cast<const uint16_t*>(d_w.ptr()),
            static_cast<float*>(d_agx_logits.ptr()), kNE,
            static_cast<const uint16_t*>(d_waux.ptr()),
            static_cast<float*>(d_agx_aux.ptr()), 1,
            static_cast<int32_t*>(d_ids.ptr()),
            static_cast<float*>(d_weights.ptr()),
            T, true,
            static_cast<const int32_t*>(d_res.ptr()),
            fake_cache, nullptr, kBlob,
            static_cast<int32_t*>(d_plan.ptr()), kCapx,
            static_cast<volatile uint32_t*>(d_perr.ptr()),
            static_cast<uint32_t*>(d_ctr.ptr()), cs);
        check_cuda(cudaStreamEndCapture(cs, &graph), "rfw_cap_end");
        if (!ok) {
            std::fprintf(stderr, "[FAIL] router_fused_wide failed during graph capture\n");
            ++g_fail;
        }
        check_cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "rfw_inst");
        std::vector<int32_t> p0(static_cast<size_t>(kPlanI32)), p1(static_cast<size_t>(kPlanI32));
        for (int rep = 0; rep < 2; ++rep) {
            check_cuda(cudaGraphLaunch(exec, cs), "rfw_launch");
            check_cuda(cudaStreamSynchronize(cs), "rfw_rep_sync");
            check_cuda(cudaMemcpy(rep == 0 ? p0.data() : p1.data(), d_plan.ptr(),
                                  p0.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "rfw_rep_d2h");
        }
        expect_bytes_eq(p0.data(), p1.data(), p0.size() * sizeof(int32_t), "rfw_graph_replay_T32");
        check_cuda(cudaGraphExecDestroy(exec), "rfw_exec_destroy");
        check_cuda(cudaGraphDestroy(graph), "rfw_graph_destroy");
    }

    // Suite 2b: Fused VerifyMoeTruncDesc (pad + tau + G==2 tb>0 cross-tile) + R=2 vs R=4
    // 0-ULP memcmp==0 parity vs upstream (piped_moe_trunc_mask + resident_plan) + Dynamic Graph Replay.
    {
        std::printf("[SUITE 2b] STRATA_ROUTER_FUSED_WIDE=1 fused VerifyMoeTruncDesc (R=2 & R=4, pad/tau/tb>0 + dynamic graph replay)...\n");
        void* h_trunc_raw = nullptr;
        void* m_trunc_raw = nullptr;
        check_cuda(cudaHostAlloc(&h_trunc_raw, sizeof(strata::agx::cuda::VerifyMoeTruncDesc),
                                 cudaHostAllocMapped | cudaHostAllocPortable), "rfw_trunc_alloc");
        check_cuda(cudaHostGetDevicePointer(&m_trunc_raw, h_trunc_raw, 0), "rfw_trunc_devptr");
        auto* h_trunc = static_cast<strata::agx::cuda::VerifyMoeTruncDesc*>(h_trunc_raw);
        auto* m_trunc = static_cast<strata::agx::cuda::VerifyMoeTruncDesc*>(m_trunc_raw);

        GuardedBuf d_ref_ids, d_ref_plan, d_agx_ids_r2, d_agx_w_r2, d_agx_plan_r2;
        d_ref_ids.alloc(static_cast<size_t>(kMaxT) * kK * sizeof(int32_t));
        d_ref_plan.alloc(static_cast<size_t>(kPlanI32 + 16) * sizeof(int32_t));
        d_agx_ids_r2.alloc(static_cast<size_t>(kMaxT) * kK * sizeof(int32_t));
        d_agx_w_r2.alloc(static_cast<size_t>(kMaxT) * kK * sizeof(float));
        d_agx_plan_r2.alloc(static_cast<size_t>(kPlanI32 + 16) * sizeof(int32_t));

        auto stage_desc = [&](int T, bool use_pad, float tau_val, bool cross_tile_straddle) {
            std::memset(h_trunc, 0, sizeof(*h_trunc));
            h_trunc->tau = tau_val;
            h_trunc->total_rows = T;
            h_trunc->has_pad_rows = use_pad ? 1 : 0;
            for (int r = 0; r < strata::agx::cuda::kMoeTruncMaxRows; ++r) h_trunc->draft_prob[r] = 1.0f;
            if (!use_pad && !(tau_val > 0.0f)) {
                h_trunc->n_slots = 0;
                h_trunc->total_rows = 0;
            } else if (cross_tile_straddle && T == 24) {
                // 6 slots covering 24 rows, with slot 2 straddling tb=12 boundary (rows 10..13, real_len=2 -> rows 12,13 copy row 11 across tiles).
                const int16_t starts[6] = {0, 4, 10, 14, 18, 21};
                const int16_t lens[6]   = {4, 6,  4,  4,  3,  3};
                const int16_t rlens[6]  = {4, 3,  2,  1,  3,  2};
                h_trunc->n_slots = 6;
                for (int s = 0; s < 6; ++s) {
                    h_trunc->slot_first[s] = starts[s];
                    h_trunc->slot_len[s] = lens[s];
                    h_trunc->slot_real_len[s] = use_pad ? rlens[s] : lens[s];
                    if (tau_val > 0.0f && lens[s] > 2) {
                        h_trunc->draft_prob[starts[s] + 1] = (s % 2 == 0) ? 0.30f : 0.90f;
                        for (int j = 2; j < lens[s]; ++j) {
                            h_trunc->draft_prob[starts[s] + j] = (s % 2 == 0) ? 0.25f : 0.95f;
                        }
                    }
                }
            } else {
                // Partition T rows into realistic multi-slot layout (slots of len 2..4, odd remainder safe).
                int ns = 0;
                int pos = 0;
                const int base_w = (T >= 18) ? 3 : ((T >= 6) ? 3 : T);
                while (pos < T && ns < strata::agx::cuda::kMoeTruncMaxSlots) {
                    const int w = std::min(base_w, T - pos);
                    h_trunc->slot_first[ns] = static_cast<int16_t>(pos);
                    h_trunc->slot_len[ns] = static_cast<int16_t>(w);
                    int rl = w;
                    if (use_pad && w > 1) {
                        rl = (ns % 3 == 0) ? 1 : ((ns % 3 == 1 && w >= 3) ? 2 : w);
                    }
                    h_trunc->slot_real_len[ns] = static_cast<int16_t>(rl);
                    if (tau_val > 0.0f && w > 2) {
                        h_trunc->draft_prob[pos + 1] = (ns % 2 == 0) ? 0.25f : 0.90f;
                        for (int j = 2; j < w; ++j) {
                            h_trunc->draft_prob[pos + j] = (ns % 2 == 0) ? 0.25f : 0.92f;
                        }
                    }
                    pos += w;
                    ++ns;
                }
                h_trunc->n_slots = ns;
            }
            std::atomic_thread_fence(std::memory_order_release);
        };

        // 2b.1: Sweep n_tok in {1, 2, 4, 6, 8, 12, 18, 24, 32} across {unpadded, pad, tau=0.12, pad+tau}
        //       and verify BOTH R=4 (cta_rows=4) AND R=2 (cta_rows=2) match upstream piped_moe_trunc_mask + resident_plan bit-for-bit.
        const int kTruncTs[] = {1, 2, 4, 6, 8, 12, 18, 24, 32};
        for (int T : kTruncTs) {
            for (int mode = 0; mode < 4; ++mode) {
                const bool use_pad = (mode == 1 || mode == 3);
                const float tau_val = (mode == 2 || mode == 3) ? 0.12f : 0.0f;
                stage_desc(T, use_pad, tau_val, false);

                // Reference: unmasked router_fused_wide(m_trunc=nullptr) -> upstream try_piped_moe_trunc_mask_agx -> upstream resident_plan.
                check_cuda(cudaMemsetAsync(d_perr.ptr(), 0, sizeof(uint32_t), cs), "rfw2b_clr_e0");
                const bool ok_base = strata::agx::try_router_gemv_and_plan_wide_agx(
                    static_cast<const float*>(d_x.ptr()), kN,
                    static_cast<const uint16_t*>(d_w.ptr()),
                    static_cast<float*>(d_ref_logits.ptr()), kNE,
                    static_cast<const uint16_t*>(d_waux.ptr()),
                    static_cast<float*>(d_ref_aux.ptr()), 1,
                    static_cast<int32_t*>(d_ref_ids.ptr()),
                    static_cast<float*>(d_weights.ptr()),
                    T, false, nullptr, fake_cache, nullptr, kBlob,
                    nullptr, kCapx, static_cast<volatile uint32_t*>(d_perr.ptr()),
                    static_cast<uint32_t*>(d_ctr.ptr()), cs,
                    nullptr, true, false, nullptr, 0, nullptr, 4);
                if (!ok_base) { std::fprintf(stderr, "[FAIL] rfw2b base T=%d\n", T); ++g_fail; continue; }
                if (T > 1 && (use_pad || tau_val > 0.0f)) {
                    const bool ok_tm = strata::agx::cuda::try_piped_moe_trunc_mask_agx(
                        m_trunc, static_cast<int32_t*>(d_ref_ids.ptr()), 0, T, kK, cs);
                    if (!ok_tm) { std::fprintf(stderr, "[FAIL] rfw2b ref trunc_mask T=%d\n", T); ++g_fail; continue; }
                }
                check_cuda(cudaMemsetAsync(d_ref_plan.ptr(), 0, static_cast<size_t>(kPlanI32) * sizeof(int32_t), cs), "rfw2b_clr_rp");
                strata::kernels::resident_plan(
                    static_cast<const int32_t*>(d_ref_ids.ptr()), T * kK, kK,
                    static_cast<const int32_t*>(d_res.ptr()), kNE,
                    fake_cache, nullptr, kBlob,
                    static_cast<int32_t*>(d_ref_plan.ptr()), kCapx,
                    nullptr, 0u, cs, static_cast<uint32_t*>(d_perr.ptr()));

                for (int r_cfg : {4, 2}) {
                    void* dst_ids  = (r_cfg == 2) ? d_agx_ids_r2.ptr()  : d_ids.ptr();
                    void* dst_w    = (r_cfg == 2) ? d_agx_w_r2.ptr()    : d_weights.ptr();
                    void* dst_plan = (r_cfg == 2) ? d_agx_plan_r2.ptr() : d_plan.ptr();
                    check_cuda(cudaMemsetAsync(dst_plan, 0, static_cast<size_t>(kPlanI32) * sizeof(int32_t), cs), "rfw2b_clr_ap");
                    check_cuda(cudaMemsetAsync(d_perr.ptr(), 0, sizeof(uint32_t), cs), "rfw2b_clr_ae");
                    const bool ok_f = strata::agx::try_router_gemv_and_plan_wide_agx(
                        static_cast<const float*>(d_x.ptr()), kN,
                        static_cast<const uint16_t*>(d_w.ptr()),
                        static_cast<float*>(d_agx_logits.ptr()), kNE,
                        static_cast<const uint16_t*>(d_waux.ptr()),
                        static_cast<float*>(d_agx_aux.ptr()), 1,
                        static_cast<int32_t*>(dst_ids),
                        static_cast<float*>(dst_w),
                        T, true, static_cast<const int32_t*>(d_res.ptr()),
                        fake_cache, nullptr, kBlob,
                        static_cast<int32_t*>(dst_plan), kCapx,
                        static_cast<volatile uint32_t*>(d_perr.ptr()),
                        static_cast<uint32_t*>(d_ctr.ptr()), cs,
                        nullptr, true, false, m_trunc, 0, static_cast<int32_t*>(dst_ids), r_cfg);
                    check_cuda(cudaStreamSynchronize(cs), "rfw2b_sync");
                    if (!ok_f) {
                        std::fprintf(stderr, "[FAIL] rfw2b T=%d mode=%d R=%d returned false\n", T, mode, r_cfg);
                        ++g_fail;
                        continue;
                    }

                    std::vector<int32_t> ref_ids_h(static_cast<size_t>(T) * kK), got_ids_h(static_cast<size_t>(T) * kK);
                    std::vector<int32_t> ref_pl_h(static_cast<size_t>(kPlanI32)), got_pl_h(static_cast<size_t>(kPlanI32));
                    check_cuda(cudaMemcpy(ref_ids_h.data(), d_ref_ids.ptr(), ref_ids_h.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "rfw2b_d2h_ri");
                    check_cuda(cudaMemcpy(got_ids_h.data(), dst_ids,         got_ids_h.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "rfw2b_d2h_gi");
                    check_cuda(cudaMemcpy(ref_pl_h.data(),  d_ref_plan.ptr(), ref_pl_h.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "rfw2b_d2h_rp");
                    check_cuda(cudaMemcpy(got_pl_h.data(),  dst_plan,         got_pl_h.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "rfw2b_d2h_gp");

                    char lbl[96];
                    std::snprintf(lbl, sizeof(lbl), "rfw2b_ids_T%d_m%d_R%d", T, mode, r_cfg);
                    expect_bytes_eq(ref_ids_h.data(), got_ids_h.data(), ref_ids_h.size() * sizeof(int32_t), lbl);
                    // Compare exact plan header + active entries (start[0..ng], dst[0..ne), tok[0..ne), ptr[0..ng), start2[0]).
                    const int ng = ref_pl_h[0];
                    const int ne = ref_pl_h[1];
                    if (got_pl_h[0] != ng || got_pl_h[1] != ne || got_pl_h[2] != ref_pl_h[2]) {
                        std::fprintf(stderr, "[FAIL] rfw2b plan hdr T=%d m=%d R=%d got=(%d,%d,%d) exp=(%d,%d,%d)\n",
                                     T, mode, r_cfg, got_pl_h[0], got_pl_h[1], got_pl_h[2], ng, ne, ref_pl_h[2]);
                        ++g_fail;
                    } else {
                        const int32_t* rs = ref_pl_h.data() + 4;
                        const int32_t* gs = got_pl_h.data() + 4;
                        std::snprintf(lbl, sizeof(lbl), "rfw2b_pl_start_T%d_m%d_R%d", T, mode, r_cfg);
                        expect_bytes_eq(rs, gs, static_cast<size_t>(ng + 1) * sizeof(int32_t), lbl);
                        std::snprintf(lbl, sizeof(lbl), "rfw2b_pl_dst_T%d_m%d_R%d", T, mode, r_cfg);
                        expect_bytes_eq(rs + kCapx + 1, gs + kCapx + 1, static_cast<size_t>(ne) * sizeof(int32_t), lbl);
                        std::snprintf(lbl, sizeof(lbl), "rfw2b_pl_tok_T%d_m%d_R%d", T, mode, r_cfg);
                        expect_bytes_eq(rs + kCapx + 1 + kCapx, gs + kCapx + 1 + kCapx, static_cast<size_t>(ne) * sizeof(int32_t), lbl);
                        std::snprintf(lbl, sizeof(lbl), "rfw2b_pl_ptr_T%d_m%d_R%d", T, mode, r_cfg);
                        expect_bytes_eq(ref_pl_h.data() + kPtrOff, got_pl_h.data() + kPtrOff,
                                        static_cast<size_t>(ng) * sizeof(unsigned long long), lbl);
                    }
                }
                // R=2 vs R=4 bitwise identical weights.
                std::vector<float> w_r4(static_cast<size_t>(T) * kK), w_r2(static_cast<size_t>(T) * kK);
                check_cuda(cudaMemcpy(w_r4.data(), d_weights.ptr(),  w_r4.size() * sizeof(float), cudaMemcpyDeviceToHost), "rfw2b_w4");
                check_cuda(cudaMemcpy(w_r2.data(), d_agx_w_r2.ptr(), w_r2.size() * sizeof(float), cudaMemcpyDeviceToHost), "rfw2b_w2");
                char wlbl[64];
                std::snprintf(wlbl, sizeof(wlbl), "rfw2b_w_R2_vs_R4_T%d_m%d", T, mode);
                expect_f32_eq(w_r4.data(), w_r2.data(), w_r4.size(), wlbl);

                // P0 #2 regression: PLAN=false (want_plan=false, e.g. STRATA_AR_ROUTER_EXACT=2) MUST ALSO apply m_trunc.
                if (mode == 3 && (T == 6 || T == 12 || T == 18 || T == 32)) {
                    for (int r_cfg : {4, 2}) {
                        check_cuda(cudaMemsetAsync(d_agx_ids_r2.ptr(), 0, static_cast<size_t>(T) * kK * sizeof(int32_t), cs), "rfw2b_np_clr");
                        const bool ok_np = strata::agx::try_router_gemv_and_plan_wide_agx(
                            static_cast<const float*>(d_x.ptr()), kN,
                            static_cast<const uint16_t*>(d_w.ptr()),
                            static_cast<float*>(d_agx_logits.ptr()), kNE,
                            static_cast<const uint16_t*>(d_waux.ptr()),
                            static_cast<float*>(d_agx_aux.ptr()), 1,
                            static_cast<int32_t*>(d_agx_ids_r2.ptr()),
                            static_cast<float*>(d_agx_w_r2.ptr()),
                            T, /*want_plan=*/false, nullptr, fake_cache, nullptr, kBlob,
                            nullptr, kCapx, static_cast<volatile uint32_t*>(d_perr.ptr()),
                            static_cast<uint32_t*>(d_ctr.ptr()), cs,
                            nullptr, true, false, m_trunc, 0, static_cast<int32_t*>(d_agx_ids_r2.ptr()), r_cfg);
                        check_cuda(cudaStreamSynchronize(cs), "rfw2b_np_sync");
                        if (!ok_np) {
                            std::fprintf(stderr, "[FAIL] rfw2b PLAN=false T=%d R=%d returned false\n", T, r_cfg);
                            ++g_fail;
                            continue;
                        }
                        std::vector<int32_t> ri(static_cast<size_t>(T) * kK), gi(static_cast<size_t>(T) * kK);
                        check_cuda(cudaMemcpy(ri.data(), d_ref_ids.ptr(),    ri.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "rfw2b_np_ri");
                        check_cuda(cudaMemcpy(gi.data(), d_agx_ids_r2.ptr(), gi.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "rfw2b_np_gi");
                        char nplbl[64];
                        std::snprintf(nplbl, sizeof(nplbl), "rfw2b_noplan_mtrunc_ids_T%d_R%d", T, r_cfg);
                        expect_bytes_eq(ri.data(), gi.data(), ri.size() * sizeof(int32_t), nplbl);
                    }
                }
            }
        }

        // 2b.2: G==2 cross-tile tb>0 test (T=24 -> grp0 tb=0 n=12, grp1 tb=12 n=12; slot 2 straddles tb=12)
        {
            constexpr int Ttot = 24;
            constexpr int Half = 12;
            stage_desc(Ttot, /*use_pad=*/true, /*tau_val=*/0.12f, /*cross_tile_straddle=*/true);
            for (int r_cfg : {4, 2}) {
                // Reference: base ids for all 24 rows -> piped_moe_trunc_mask(tb=0,12) + (tb=12,12) -> resident_plan(grp1)
                const bool ok_ref0 = strata::agx::try_router_gemv_and_plan_wide_agx(
                    static_cast<const float*>(d_x.ptr()), kN,
                    static_cast<const uint16_t*>(d_w.ptr()),
                    static_cast<float*>(d_ref_logits.ptr()), kNE,
                    static_cast<const uint16_t*>(d_waux.ptr()),
                    static_cast<float*>(d_ref_aux.ptr()), 1,
                    static_cast<int32_t*>(d_ref_ids.ptr()),
                    static_cast<float*>(d_weights.ptr()),
                    Ttot, false, nullptr, fake_cache, nullptr, kBlob,
                    nullptr, kCapx, static_cast<volatile uint32_t*>(d_perr.ptr()),
                    static_cast<uint32_t*>(d_ctr.ptr()), cs, nullptr, true, false, nullptr, 0, nullptr, 4);
                const bool ok_tm0 = strata::agx::cuda::try_piped_moe_trunc_mask_agx(m_trunc, static_cast<int32_t*>(d_ref_ids.ptr()), 0, Half, kK, cs);
                const bool ok_tm1 = strata::agx::cuda::try_piped_moe_trunc_mask_agx(m_trunc, static_cast<int32_t*>(d_ref_ids.ptr()), Half, Half, kK, cs);
                check_cuda(cudaMemsetAsync(d_ref_plan.ptr(), 0, static_cast<size_t>(kPlanI32) * sizeof(int32_t), cs), "rfw2b_g2_rp");
                strata::kernels::resident_plan(
                    static_cast<const int32_t*>(d_ref_ids.ptr()) + Half * kK, Half * kK, kK,
                    static_cast<const int32_t*>(d_res.ptr()), kNE, fake_cache, nullptr, kBlob,
                    static_cast<int32_t*>(d_ref_plan.ptr()), kCapx, nullptr, 0u, cs, static_cast<uint32_t*>(d_perr.ptr()));

                // Fused grp0 (tb=0, n=12) then grp1 (tb=12, n=12) on same stream, passing ids_window_base = d_ids.
                auto* base_ids = static_cast<int32_t*>(d_ids.ptr());
                check_cuda(cudaMemsetAsync(d_plan.ptr(), 0, static_cast<size_t>(kPlanI32) * sizeof(int32_t), cs), "rfw2b_g2_ap0");
                const bool ok_fg0 = strata::agx::try_router_gemv_and_plan_wide_agx(
                    static_cast<const float*>(d_x.ptr()), kN,
                    static_cast<const uint16_t*>(d_w.ptr()),
                    static_cast<float*>(d_agx_logits.ptr()), kNE,
                    static_cast<const uint16_t*>(d_waux.ptr()),
                    static_cast<float*>(d_agx_aux.ptr()), 1,
                    base_ids, static_cast<float*>(d_weights.ptr()),
                    Half, true, static_cast<const int32_t*>(d_res.ptr()),
                    fake_cache, nullptr, kBlob, static_cast<int32_t*>(d_plan.ptr()), kCapx,
                    static_cast<volatile uint32_t*>(d_perr.ptr()), static_cast<uint32_t*>(d_ctr.ptr()), cs,
                    nullptr, true, false, m_trunc, 0, base_ids, r_cfg);
                check_cuda(cudaMemsetAsync(d_agx_plan_r2.ptr(), 0, static_cast<size_t>(kPlanI32) * sizeof(int32_t), cs), "rfw2b_g2_ap1");
                const bool ok_fg1 = strata::agx::try_router_gemv_and_plan_wide_agx(
                    static_cast<const float*>(d_x.ptr()) + static_cast<size_t>(Half) * kN, kN,
                    static_cast<const uint16_t*>(d_w.ptr()),
                    static_cast<float*>(d_agx_logits.ptr()) + static_cast<size_t>(Half) * kNE, kNE,
                    static_cast<const uint16_t*>(d_waux.ptr()),
                    static_cast<float*>(d_agx_aux.ptr()) + Half, 1,
                    base_ids + Half * kK, static_cast<float*>(d_weights.ptr()) + Half * kK,
                    Half, true, static_cast<const int32_t*>(d_res.ptr()),
                    fake_cache, nullptr, kBlob, static_cast<int32_t*>(d_agx_plan_r2.ptr()), kCapx,
                    static_cast<volatile uint32_t*>(d_perr.ptr()), static_cast<uint32_t*>(d_ctr.ptr()), cs,
                    nullptr, true, false, m_trunc, Half, base_ids, r_cfg);
                check_cuda(cudaStreamSynchronize(cs), "rfw2b_g2_sync");
                if (!ok_ref0 || !ok_tm0 || !ok_tm1 || !ok_fg0 || !ok_fg1) {
                    std::fprintf(stderr, "[FAIL] rfw2b_g2_cross_tile_R%d launch failed (ref=%d tm0=%d tm1=%d fg0=%d fg1=%d)\n",
                                 r_cfg, int(ok_ref0), int(ok_tm0), int(ok_tm1), int(ok_fg0), int(ok_fg1));
                    ++g_fail;
                    continue;
                }

                std::vector<int32_t> ri(Ttot * kK), gi(Ttot * kK), rp(static_cast<size_t>(kPlanI32)), gp(static_cast<size_t>(kPlanI32));
                check_cuda(cudaMemcpy(ri.data(), d_ref_ids.ptr(), ri.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "g2_ri");
                check_cuda(cudaMemcpy(gi.data(), base_ids,        gi.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "g2_gi");
                check_cuda(cudaMemcpy(rp.data(), d_ref_plan.ptr(), rp.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "g2_rp");
                check_cuda(cudaMemcpy(gp.data(), d_agx_plan_r2.ptr(), gp.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "g2_gp");
                char lbl[64];
                std::snprintf(lbl, sizeof(lbl), "rfw2b_g2_cross_tile_ids_R%d", r_cfg);
                expect_bytes_eq(ri.data(), gi.data(), ri.size() * sizeof(int32_t), lbl);
                const int ng = rp[0], ne = rp[1];
                if (gp[0] != ng || gp[1] != ne) {
                    std::fprintf(stderr, "[FAIL] rfw2b_g2_cross_tile_plan_R%d got=(%d,%d) exp=(%d,%d)\n", r_cfg, gp[0], gp[1], ng, ne);
                    ++g_fail;
                } else {
                    std::snprintf(lbl, sizeof(lbl), "rfw2b_g2_cross_tile_dst_R%d", r_cfg);
                    expect_bytes_eq(rp.data() + 4 + kCapx + 1, gp.data() + 4 + kCapx + 1, static_cast<size_t>(ne) * sizeof(int32_t), lbl);
                    std::snprintf(lbl, sizeof(lbl), "rfw2b_g2_cross_tile_ptr_R%d", r_cfg);
                    expect_bytes_eq(rp.data() + kPtrOff, gp.data() + kPtrOff, static_cast<size_t>(ng) * sizeof(unsigned long long), lbl);
                }
            }
        }

        // 2b.3: Dynamic CUDA Graph Replay (0 recaptures) — capture T=18 unpadded, replay {unpadded, pad, tau=0.12, unpadded}!
        {
            constexpr int T = 18;
            stage_desc(T, false, 0.0f, false);
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            check_cuda(cudaStreamBeginCapture(cs, cudaStreamCaptureModeGlobal), "rfw2b_gcap_b");
            const bool ok_c = strata::agx::try_router_gemv_and_plan_wide_agx(
                static_cast<const float*>(d_x.ptr()), kN,
                static_cast<const uint16_t*>(d_w.ptr()),
                static_cast<float*>(d_agx_logits.ptr()), kNE,
                static_cast<const uint16_t*>(d_waux.ptr()),
                static_cast<float*>(d_agx_aux.ptr()), 1,
                static_cast<int32_t*>(d_ids.ptr()),
                static_cast<float*>(d_weights.ptr()),
                T, true, static_cast<const int32_t*>(d_res.ptr()),
                fake_cache, nullptr, kBlob,
                static_cast<int32_t*>(d_plan.ptr()), kCapx,
                static_cast<volatile uint32_t*>(d_perr.ptr()),
                static_cast<uint32_t*>(d_ctr.ptr()), cs,
                nullptr, true, false, m_trunc, 0, static_cast<int32_t*>(d_ids.ptr()), 2);
            check_cuda(cudaStreamEndCapture(cs, &graph), "rfw2b_gcap_e");
            if (!ok_c) {
                std::fprintf(stderr, "[FAIL] rfw2b dynamic graph capture T=18\n");
                ++g_fail;
                if (graph != nullptr) check_cuda(cudaGraphDestroy(graph), "rfw2b_gcap_gdest_fail");
            } else {
                check_cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "rfw2b_gcap_inst");

                std::vector<int32_t> unpad_ids_0(T * kK), unpad_pl_0(static_cast<size_t>(kPlanI32));
                for (int step = 0; step < 4; ++step) {
                    const bool use_pad = (step == 1);
                    const float tau_val = (step == 2) ? 0.12f : 0.0f;
                    stage_desc(T, use_pad, tau_val, false);
                    check_cuda(cudaMemsetAsync(d_plan.ptr(), 0, static_cast<size_t>(kPlanI32) * sizeof(int32_t), cs), "rfw2b_gcap_clr_ap");
                    check_cuda(cudaGraphLaunch(exec, cs), "rfw2b_gcap_launch");
                    check_cuda(cudaStreamSynchronize(cs), "rfw2b_gcap_sync");

                    // Compute eager upstream reference for this step's dynamic h_trunc state
                    const bool ok_gr = strata::agx::try_router_gemv_and_plan_wide_agx(
                        static_cast<const float*>(d_x.ptr()), kN,
                        static_cast<const uint16_t*>(d_w.ptr()),
                        static_cast<float*>(d_ref_logits.ptr()), kNE,
                        static_cast<const uint16_t*>(d_waux.ptr()),
                        static_cast<float*>(d_ref_aux.ptr()), 1,
                        static_cast<int32_t*>(d_ref_ids.ptr()),
                        static_cast<float*>(d_agx_w_r2.ptr()),
                        T, false, nullptr, fake_cache, nullptr, kBlob,
                        nullptr, kCapx, static_cast<volatile uint32_t*>(d_perr.ptr()),
                        static_cast<uint32_t*>(d_ctr.ptr()), cs, nullptr, true, false, nullptr, 0, nullptr, 4);
                    bool ok_gtm = true;
                    if (use_pad || tau_val > 0.0f) {
                        ok_gtm = strata::agx::cuda::try_piped_moe_trunc_mask_agx(
                            m_trunc, static_cast<int32_t*>(d_ref_ids.ptr()), 0, T, kK, cs);
                    }
                    if (!ok_gr || !ok_gtm) {
                        std::fprintf(stderr, "[FAIL] rfw2b_dyn_graph_T18_step%d ref launch failed (gr=%d gtm=%d)\n",
                                     step, int(ok_gr), int(ok_gtm));
                        ++g_fail;
                        continue;
                    }
                    check_cuda(cudaMemsetAsync(d_ref_plan.ptr(), 0, static_cast<size_t>(kPlanI32) * sizeof(int32_t), cs), "rfw2b_gcap_rp");
                    strata::kernels::resident_plan(
                        static_cast<const int32_t*>(d_ref_ids.ptr()), T * kK, kK,
                        static_cast<const int32_t*>(d_res.ptr()), kNE, fake_cache, nullptr, kBlob,
                        static_cast<int32_t*>(d_ref_plan.ptr()), kCapx, nullptr, 0u, cs, static_cast<uint32_t*>(d_perr.ptr()));
                    check_cuda(cudaStreamSynchronize(cs), "rfw2b_gcap_rsync");

                    std::vector<int32_t> ri(T * kK), gi(T * kK), rp(static_cast<size_t>(kPlanI32)), gp(static_cast<size_t>(kPlanI32));
                    check_cuda(cudaMemcpy(ri.data(), d_ref_ids.ptr(),  ri.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "gcap_ri");
                    check_cuda(cudaMemcpy(gi.data(), d_ids.ptr(),      gi.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "gcap_gi");
                    check_cuda(cudaMemcpy(rp.data(), d_ref_plan.ptr(), rp.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "gcap_rp");
                    check_cuda(cudaMemcpy(gp.data(), d_plan.ptr(),     gp.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "gcap_gp");
                    char lbl[64];
                    std::snprintf(lbl, sizeof(lbl), "rfw2b_dyn_graph_T18_step%d_ids", step);
                    expect_bytes_eq(ri.data(), gi.data(), ri.size() * sizeof(int32_t), lbl);
                    if (gp[0] != rp[0] || gp[1] != rp[1]) {
                        std::fprintf(stderr, "[FAIL] rfw2b_dyn_graph_T18_step%d plan hdr got=(%d,%d) exp=(%d,%d)\n",
                                     step, gp[0], gp[1], rp[0], rp[1]);
                        ++g_fail;
                    } else {
                        std::snprintf(lbl, sizeof(lbl), "rfw2b_dyn_graph_T18_step%d_dst", step);
                        expect_bytes_eq(rp.data() + 4 + kCapx + 1, gp.data() + 4 + kCapx + 1, static_cast<size_t>(rp[1]) * sizeof(int32_t), lbl);
                    }
                    if (step == 0) {
                        unpad_ids_0 = gi;
                        unpad_pl_0 = gp;
                    } else if (step == 3) {
                        expect_bytes_eq(unpad_ids_0.data(), gi.data(), gi.size() * sizeof(int32_t), "rfw2b_dyn_graph_disarm_ids");
                        expect_bytes_eq(unpad_pl_0.data(),  gp.data(), 4 * sizeof(int32_t), "rfw2b_dyn_graph_disarm_hdr");
                    }
                }
                check_cuda(cudaGraphExecDestroy(exec), "rfw2b_gcap_edest");
                check_cuda(cudaGraphDestroy(graph), "rfw2b_gcap_gdest");
            }
        }

        d_ref_ids.check_canaries("rfw2b_ref_ids");
        d_ref_plan.check_canaries("rfw2b_ref_plan");
        d_agx_ids_r2.check_canaries("rfw2b_agx_ids_r2");
        d_agx_w_r2.check_canaries("rfw2b_agx_w_r2");
        d_agx_plan_r2.check_canaries("rfw2b_agx_plan_r2");
        check_cuda(cudaFreeHost(h_trunc_raw), "rfw_trunc_free");
    }

    d_agx_logits.check_canaries("rfw_logits");
    d_agx_aux.check_canaries("rfw_aux");
    d_ids.check_canaries("rfw_ids");
    d_weights.check_canaries("rfw_weights");
    d_plan.check_canaries("rfw_plan");
    set_env_var("STRATA_ROUTER_FUSED_WIDE", "0");
    strata::agx::reset_moe_kqp_marlin_env_for_tests();
}

// ============================================================================
// Suite 2c (--bench-rfw): Cold-L2 us A/B (R=2 vs R=4 vs Upstream 4L & 2L)
// ============================================================================
void bench_router_fused_wide_cold_l2(cudaStream_t cs) {
    std::printf("\n[BENCH --bench-rfw] Cold-L2 (96 MiB flush) router+plan+trunc A/B (median us, 20 reps):\n");
    constexpr int kN = 2048;
    constexpr int kNE = 256;
    constexpr int kK = 8;
    constexpr int kMaxT = 32;
    constexpr long long kCapx = kMaxT * kK;
    constexpr long long kPtrOff = ((4 + (kCapx + 1) + 2 * kCapx) + 1) & ~1ll;
    constexpr long long kPlanI32 = kPtrOff + 4 * kCapx + 4;
    constexpr long long kBlob = 4096;
    constexpr size_t kL2FlushBytes = 96u << 20;

    std::vector<float> h_x(static_cast<size_t>(kMaxT) * kN);
    fill_f32_vec(h_x, 301u);
    std::mt19937 rng(302u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<uint16_t> h_w(static_cast<size_t>(kNE) * kN), h_waux(kN);
    for (size_t i = 0; i < h_w.size(); ++i) h_w[i] = f32_to_bf16_rn(dist(rng));
    for (size_t i = 0; i < h_waux.size(); ++i) h_waux[i] = f32_to_bf16_rn(dist(rng));
    std::vector<int32_t> h_res(kNE);
    for (int e = 0; e < kNE; ++e) h_res[e] = (e * 7 + 3) % kNE;

    GuardedBuf d_x, d_w, d_waux, d_logits, d_aux, d_ids, d_weights, d_res, d_plan, d_ctr, d_perr;
    d_x.alloc(h_x.size() * sizeof(float));
    d_w.alloc(h_w.size() * sizeof(uint16_t));
    d_waux.alloc(h_waux.size() * sizeof(uint16_t));
    d_logits.alloc(static_cast<size_t>(kMaxT) * kNE * sizeof(float));
    d_aux.alloc(static_cast<size_t>(kMaxT) * sizeof(float));
    d_ids.alloc(static_cast<size_t>(kMaxT) * kK * sizeof(int32_t));
    d_weights.alloc(static_cast<size_t>(kMaxT) * kK * sizeof(float));
    d_res.alloc(kNE * sizeof(int32_t));
    d_plan.alloc(static_cast<size_t>(kPlanI32 + 16) * sizeof(int32_t));
    d_ctr.alloc(sizeof(uint32_t));
    d_perr.alloc(sizeof(uint32_t));
    void* d_flush = nullptr;
    check_cuda(cudaMalloc(&d_flush, kL2FlushBytes), "rfw_bench_l2");

    check_cuda(cudaMemcpy(d_x.ptr(), h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "b_x");
    check_cuda(cudaMemcpy(d_w.ptr(), h_w.data(), h_w.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "b_w");
    check_cuda(cudaMemcpy(d_waux.ptr(), h_waux.data(), h_waux.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "b_wa");
    check_cuda(cudaMemcpy(d_res.ptr(), h_res.data(), kNE * sizeof(int32_t), cudaMemcpyHostToDevice), "b_res");

    void* h_trunc_raw = nullptr;
    void* m_trunc_raw = nullptr;
    check_cuda(cudaHostAlloc(&h_trunc_raw, sizeof(strata::agx::cuda::VerifyMoeTruncDesc),
                             cudaHostAllocMapped | cudaHostAllocPortable), "b_tr_alloc");
    check_cuda(cudaHostGetDevicePointer(&m_trunc_raw, h_trunc_raw, 0), "b_tr_dev");
    auto* h_trunc = static_cast<strata::agx::cuda::VerifyMoeTruncDesc*>(h_trunc_raw);
    auto* m_trunc = static_cast<strata::agx::cuda::VerifyMoeTruncDesc*>(m_trunc_raw);

    const uint8_t* fake_cache = reinterpret_cast<const uint8_t*>(uintptr_t(0x10000000ull));
    set_env_var("STRATA_ROUTER_FUSED_WIDE", "1");
    strata::agx::reset_moe_kqp_marlin_env_for_tests();

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    check_cuda(cudaEventCreate(&ev0), "b_ev0");
    check_cuda(cudaEventCreate(&ev1), "b_ev1");

    auto measure_cold_us = [&](auto&& fn) -> float {
        for (int w = 0; w < 3; ++w) {
            check_cuda(cudaMemsetAsync(d_flush, w & 0xFF, kL2FlushBytes, cs), "b_fl_w");
            fn();
        }
        check_cuda(cudaStreamSynchronize(cs), "b_wsync");
        std::vector<float> samples;
        samples.reserve(20);
        for (int r = 0; r < 20; ++r) {
            check_cuda(cudaMemsetAsync(d_flush, (r + 7) & 0xFF, kL2FlushBytes, cs), "b_fl");
            check_cuda(cudaEventRecord(ev0, cs), "b_e0");
            fn();
            check_cuda(cudaEventRecord(ev1, cs), "b_e1");
            check_cuda(cudaEventSynchronize(ev1), "b_esync");
            float ms = 0.0f;
            check_cuda(cudaEventElapsedTime(&ms, ev0, ev1), "b_et");
            samples.push_back(ms * 1000.0f);
        }
        std::sort(samples.begin(), samples.end());
        return samples[samples.size() / 2u];
    };

    std::printf("  n_tok | Up-4L(pad) us | Up-2L(unp) us | AGX-R4(65) us | AGX-R2(129) us | Best (R2 vs R4) | 40L save(ms)\n");
    std::printf("  ------+---------------+---------------+---------------+----------------+-----------------+-------------\n");
    const int kBenchTs[] = {1, 2, 4, 6, 8, 12, 16, 18, 24, 32};
    for (int T : kBenchTs) {
        std::memset(h_trunc, 0, sizeof(*h_trunc));
        h_trunc->total_rows = T;
        h_trunc->has_pad_rows = (T >= 4) ? 1 : 0;
        int ns = 0, pos = 0;
        const int w = (T >= 18) ? 3 : ((T >= 4) ? 2 : T);
        while (pos < T && ns < strata::agx::cuda::kMoeTruncMaxSlots) {
            const int sl = std::min(w, T - pos);
            h_trunc->slot_first[ns] = static_cast<int16_t>(pos);
            h_trunc->slot_len[ns] = static_cast<int16_t>(sl);
            h_trunc->slot_real_len[ns] = static_cast<int16_t>((h_trunc->has_pad_rows && ns % 3 == 0 && sl > 1) ? 1 : sl);
            pos += sl;
            ++ns;
        }
        h_trunc->n_slots = h_trunc->has_pad_rows ? ns : 0;
        std::atomic_thread_fence(std::memory_order_release);

        auto run_up2 = [&]() {
            bool aux_ok = strata::kernels::bf16_gemv_fp32_mmvf_multi_aux(
                static_cast<const float*>(d_x.ptr()), kN,
                static_cast<const uint16_t*>(d_w.ptr()),
                static_cast<float*>(d_logits.ptr()), kNE, kN, kNE, T,
                static_cast<const uint16_t*>(d_waux.ptr()),
                static_cast<float*>(d_aux.ptr()), 1, cs);
            if (!aux_ok) {
                strata::kernels::bf16_gemv_fp32_mmvf_multi(
                    static_cast<const float*>(d_x.ptr()), kN,
                    static_cast<const uint16_t*>(d_w.ptr()),
                    static_cast<float*>(d_logits.ptr()), kNE, kN, kNE, T, cs);
                strata::kernels::bf16_gemv_fp32_mmvf_multi(
                    static_cast<const float*>(d_x.ptr()), kN,
                    static_cast<const uint16_t*>(d_waux.ptr()),
                    static_cast<float*>(d_aux.ptr()), 1, kN, 1, T, cs);
            }
#ifdef STRATA_Q4_OPT
            strata::kernels::route_and_plan_256x8(
                static_cast<const float*>(d_logits.ptr()),
                static_cast<int32_t*>(d_ids.ptr()),
                static_cast<float*>(d_weights.ptr()), T,
                static_cast<const int32_t*>(d_res.ptr()),
                fake_cache, nullptr, kBlob,
                static_cast<int32_t*>(d_plan.ptr()), kCapx, cs,
                static_cast<uint32_t*>(d_perr.ptr()));
#endif
        };
        auto run_up4 = [&]() {
            run_up2();
            (void) strata::agx::cuda::try_piped_moe_trunc_mask_agx(
                m_trunc, static_cast<int32_t*>(d_ids.ptr()), 0, T, kK, cs);
            strata::kernels::resident_plan(
                static_cast<const int32_t*>(d_ids.ptr()), T * kK, kK,
                static_cast<const int32_t*>(d_res.ptr()), kNE,
                fake_cache, nullptr, kBlob,
                static_cast<int32_t*>(d_plan.ptr()), kCapx,
                nullptr, 0u, cs, static_cast<uint32_t*>(d_perr.ptr()));
        };
        auto run_agx = [&](int r_cfg) {
            (void) strata::agx::try_router_gemv_and_plan_wide_agx(
                static_cast<const float*>(d_x.ptr()), kN,
                static_cast<const uint16_t*>(d_w.ptr()),
                static_cast<float*>(d_logits.ptr()), kNE,
                static_cast<const uint16_t*>(d_waux.ptr()),
                static_cast<float*>(d_aux.ptr()), 1,
                static_cast<int32_t*>(d_ids.ptr()),
                static_cast<float*>(d_weights.ptr()),
                T, true, static_cast<const int32_t*>(d_res.ptr()),
                fake_cache, nullptr, kBlob,
                static_cast<int32_t*>(d_plan.ptr()), kCapx,
                static_cast<volatile uint32_t*>(d_perr.ptr()),
                static_cast<uint32_t*>(d_ctr.ptr()), cs,
                nullptr, true, false, m_trunc, 0, static_cast<int32_t*>(d_ids.ptr()), r_cfg);
        };

        const float us_up4 = measure_cold_us(run_up4);
        const float us_up2 = measure_cold_us(run_up2);
        const float us_r4  = measure_cold_us([&]() { run_agx(4); });
        const float us_r2  = measure_cold_us([&]() { run_agx(2); });
        const float best_us = std::min(us_r4, us_r2);
        const char* winner = (us_r2 < us_r4) ? "R2" : "R4";
        const float save40_ms = (us_up4 - best_us) * 40.0f / 1000.0f;
        std::printf("  %5d | %13.2f | %13.2f | %13.2f | %14.2f | %s (%+.2f us) | %+10.3f ms\n",
                    T, us_up4, us_up2, us_r4, us_r2, winner, us_r2 - us_r4, save40_ms);
    }

    check_cuda(cudaEventDestroy(ev0), "b_ev0_d");
    check_cuda(cudaEventDestroy(ev1), "b_ev1_d");
    check_cuda(cudaFree(d_flush), "b_fl_free");
    check_cuda(cudaFreeHost(h_trunc_raw), "b_tr_free");
    set_env_var("STRATA_ROUTER_FUSED_WIDE", "0");
    strata::agx::reset_moe_kqp_marlin_env_for_tests();
}

// ============================================================================
// Suite 3: STRATA_DENSE_Q6K_NOSPILL=1 (0-ULP Q6_K T=9..32 & Q8_0 T=17..32)
// ============================================================================
void test_dense_q6k_nospill(cudaStream_t cs) {
    std::printf("[SUITE 3] STRATA_DENSE_Q6K_NOSPILL=1 0-ULP parity (Q6_K & Q8_0 odd-tail)...\n");
    constexpr int kMaxT = 32;
    strata::kernels::native_mmvq_set_multi_exact(true);

    set_env_var("STRATA_DENSE_Q6K_NOSPILL", "1");
    strata::agx::reset_moe_kqp_marlin_env_for_tests();

    // 3A. Q6_K K=2048, odd n_out=257 & 513 (including 2B-unaligned base offset +2)
    {
        constexpr int kN = 2048;
        const int kOuts[] = {257, 513};
        const int kTs[]   = {9, 12, 16, 17, 24, 31, 32};

        std::vector<float> h_x(static_cast<size_t>(kMaxT) * kN);
        fill_f32_vec(h_x, 301u);
        GuardedBuf d_xf, d_xq;
        d_xf.alloc(h_x.size() * sizeof(float));
        d_xq.alloc(strata::kernels::native_q8_1_bytes(kN, kMaxT));
        check_cuda(cudaMemcpy(d_xf.ptr(), h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "dq6_x");
        check_cuda(cudaStreamSynchronize(nullptr), "dq6_x_h2d_sync");
        strata::kernels::native_quantize_q8_1(static_cast<const float*>(d_xf.ptr()), d_xq.ptr(), kN, kMaxT, cs);
        check_cuda(cudaStreamSynchronize(cs), "dq6_q8_sync");

        for (int n_out : kOuts) {
            std::vector<uint8_t> h_w;
            fill_q6_k_weights(h_w, kN, n_out, 310u + static_cast<uint32_t>(n_out), true);
            GuardedBuf d_w, d_w_aligned, d_ref, d_agx;
            d_w.alloc(h_w.size() + 2u);
            d_w_aligned.alloc(h_w.size());
            d_ref.alloc(static_cast<size_t>(kMaxT) * n_out * sizeof(float));
            d_agx.alloc(static_cast<size_t>(kMaxT) * n_out * sizeof(float));
            const size_t align_off = (n_out == 257) ? 2u : 0u;  // test unaligned 2B Q6_K edge on AGX.
            check_cuda(cudaMemcpy(static_cast<uint8_t*>(d_w.ptr()) + align_off, h_w.data(), h_w.size(), cudaMemcpyHostToDevice), "dq6_w");
            check_cuda(cudaMemcpy(d_w_aligned.ptr(), h_w.data(), h_w.size(), cudaMemcpyHostToDevice), "dq6_wa");
            check_cuda(cudaStreamSynchronize(nullptr), "dq6_w_h2d_sync");
            const void* w_ptr = static_cast<const uint8_t*>(d_w.ptr()) + align_off;

            for (int T : kTs) {
                ref_q6_k_mmvq(d_w_aligned.ptr(), d_xq.ptr(), static_cast<float*>(d_ref.ptr()), kN, n_out, T, cs);
                check_cuda(cudaMemsetAsync(d_agx.ptr(), 0x5A, static_cast<size_t>(T) * n_out * sizeof(float), cs), "dq6_clr");
                const bool ok = strata::agx::try_dense_exact_nospill_cuda_agx(
                    kTypeQ6_K, w_ptr, d_xq.ptr(), static_cast<float*>(d_agx.ptr()), kN, n_out, T, cs);
                check_cuda(cudaStreamSynchronize(cs), "dq6_sync");
                if (!ok) {
                    std::fprintf(stderr, "[FAIL] dense_q6k_nospill Q6_K returned false n_out=%d T=%d\n", n_out, T);
                    ++g_fail;
                    continue;
                }
                std::vector<float> ref(static_cast<size_t>(T) * n_out), got(static_cast<size_t>(T) * n_out);
                check_cuda(cudaMemcpy(ref.data(), d_ref.ptr(), ref.size() * sizeof(float), cudaMemcpyDeviceToHost), "dq6_d2h_r");
                check_cuda(cudaMemcpy(got.data(), d_agx.ptr(), got.size() * sizeof(float), cudaMemcpyDeviceToHost), "dq6_d2h_g");
                char lbl[64];
                std::snprintf(lbl, sizeof(lbl), "dq6_nospill_q6k_N%d_T%d", n_out, T);
                expect_f32_eq(ref.data(), got.data(), ref.size(), lbl);
            }
            d_agx.check_canaries("dq6_q6k_out");
        }
    }

    // 3B. Q8_0 K={512, 2048, 4096}, odd n_out=259, T={8, 9, 12, 16, 17, 24, 31, 32}
    //     K=4096 declines T=9..16 to avoid grid.y=(T+7)/8=2 (2x HBM weight reads),
    //     while K={512, 2048} (T=9..16) and K=4096 (T=8, 17..32) stay active at 0-ULP.
    {
        const int kIns[] = {512, 2048, 4096};
        const int kTs[]  = {8, 9, 12, 16, 17, 24, 31, 32};
        constexpr int kOut = 259;

        for (int n_in : kIns) {
            std::vector<float> h_x(static_cast<size_t>(kMaxT) * n_in);
            fill_f32_vec(h_x, 350u + static_cast<uint32_t>(n_in));
            std::vector<uint8_t> h_w;
            fill_q8_0_weights(h_w, n_in, kOut, 360u + static_cast<uint32_t>(n_in), true);

            GuardedBuf d_xf, d_xq, d_w, d_ref, d_agx;
            d_xf.alloc(h_x.size() * sizeof(float));
            d_xq.alloc(strata::kernels::native_q8_1_bytes(n_in, kMaxT));
            d_w.alloc(h_w.size());
            d_ref.alloc(static_cast<size_t>(kMaxT) * kOut * sizeof(float));
            d_agx.alloc(static_cast<size_t>(kMaxT) * kOut * sizeof(float));

            check_cuda(cudaMemcpy(d_xf.ptr(), h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "dq8_x");
            check_cuda(cudaMemcpy(d_w.ptr(),  h_w.data(), h_w.size(), cudaMemcpyHostToDevice), "dq8_w");
            check_cuda(cudaStreamSynchronize(nullptr), "dq8_h2d_sync");
            strata::kernels::native_quantize_q8_1(static_cast<const float*>(d_xf.ptr()), d_xq.ptr(), n_in, kMaxT, cs);
            check_cuda(cudaStreamSynchronize(cs), "dq8_q8_sync");

            for (int T : kTs) {
                const int chunks = n_in >> 8;
                const bool expect_ok = (T >= 9 || (chunks > 4 && chunks != 8)) &&
                                       !(chunks > 4 && chunks != 8 && T > 8 && T <= 16);
                ref_q8_0_mmvq(d_w.ptr(), d_xq.ptr(), static_cast<float*>(d_ref.ptr()), n_in, kOut, T, cs);
                check_cuda(cudaMemsetAsync(d_agx.ptr(), 0x5A, static_cast<size_t>(T) * kOut * sizeof(float), cs), "dq8_clr");
                const bool ok = strata::agx::try_dense_exact_nospill_cuda_agx(
                    kTypeQ8_0, d_w.ptr(), d_xq.ptr(), static_cast<float*>(d_agx.ptr()), n_in, kOut, T, cs);
                check_cuda(cudaStreamSynchronize(cs), "dq8_sync");
                if (ok != expect_ok) {
                    std::fprintf(stderr, "[FAIL] dense_q6k_nospill Q8_0 returned %s (expected %s) K=%d T=%d\n",
                                 ok ? "true" : "false", expect_ok ? "true" : "false", n_in, T);
                    ++g_fail;
                    continue;
                }
                if (!expect_ok) continue;
                std::vector<float> ref(static_cast<size_t>(T) * kOut), got(static_cast<size_t>(T) * kOut);
                check_cuda(cudaMemcpy(ref.data(), d_ref.ptr(), ref.size() * sizeof(float), cudaMemcpyDeviceToHost), "dq8_d2h_r");
                check_cuda(cudaMemcpy(got.data(), d_agx.ptr(), got.size() * sizeof(float), cudaMemcpyDeviceToHost), "dq8_d2h_g");
                char lbl[64];
                std::snprintf(lbl, sizeof(lbl), "dq6_nospill_q8_K%d_T%d", n_in, T);
                expect_f32_eq(ref.data(), got.data(), ref.size(), lbl);
            }
            d_agx.check_canaries("dq6_q8_out");
        }
    }

    set_env_var("STRATA_DENSE_Q6K_NOSPILL", "0");
    strata::agx::reset_moe_kqp_marlin_env_for_tests();
}

// ============================================================================
// Suite 4: STRATA_T32_DENSE_2CTA=1 (True 2-CTA/SM 0-ULP Q8_0 1/2/3-mat & Q6_K)
// ============================================================================
void test_t32_dense_2cta(cudaStream_t cs) {
    std::printf("[SUITE 4] STRATA_T32_DENSE_2CTA=1 0-ULP parity (Q8 1/2/3-mat & Q6_K + graph replay)...\n");
    constexpr int kMaxT = 32;
    strata::kernels::native_mmvq_set_multi_exact(true);

    set_env_var("STRATA_T32_DENSE_2CTA", "1");
    strata::agx::reset_moe_kqp_marlin_env_for_tests();

    // 4A. Q8_0 multi-matrix (1-mat, 2-mat, 3-mat) across K={256, 512, 2048} and T={17, 24, 31, 32}
    {
        const int kIns[] = {256, 512, 2048};
        const int kTs[]  = {17, 24, 31, 32};
        constexpr int kN0 = 257, kN1 = 385, kN2 = 513;

        for (int n_in : kIns) {
            std::vector<float> h_x(static_cast<size_t>(kMaxT) * n_in);
            fill_f32_vec(h_x, 400u + static_cast<uint32_t>(n_in));
            std::vector<uint8_t> h_w0, h_w1, h_w2;
            fill_q8_0_weights(h_w0, n_in, kN0, 410u + static_cast<uint32_t>(n_in), true);
            fill_q8_0_weights(h_w1, n_in, kN1, 420u + static_cast<uint32_t>(n_in), true);
            fill_q8_0_weights(h_w2, n_in, kN2, 430u + static_cast<uint32_t>(n_in), true);

            GuardedBuf d_xf, d_xq, d_w0, d_w1, d_w2;
            GuardedBuf d_r0, d_r1, d_r2, d_g0, d_g1, d_g2;
            d_xf.alloc(h_x.size() * sizeof(float));
            d_xq.alloc(strata::kernels::native_q8_1_bytes(n_in, kMaxT));
            d_w0.alloc(h_w0.size()); d_w1.alloc(h_w1.size()); d_w2.alloc(h_w2.size());
            d_r0.alloc(static_cast<size_t>(kMaxT) * kN0 * sizeof(float));
            d_r1.alloc(static_cast<size_t>(kMaxT) * kN1 * sizeof(float));
            d_r2.alloc(static_cast<size_t>(kMaxT) * kN2 * sizeof(float));
            d_g0.alloc(static_cast<size_t>(kMaxT) * kN0 * sizeof(float));
            d_g1.alloc(static_cast<size_t>(kMaxT) * kN1 * sizeof(float));
            d_g2.alloc(static_cast<size_t>(kMaxT) * kN2 * sizeof(float));

            check_cuda(cudaMemcpy(d_xf.ptr(), h_x.data(),  h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "t2c_x");
            check_cuda(cudaMemcpy(d_w0.ptr(), h_w0.data(), h_w0.size(), cudaMemcpyHostToDevice), "t2c_w0");
            check_cuda(cudaMemcpy(d_w1.ptr(), h_w1.data(), h_w1.size(), cudaMemcpyHostToDevice), "t2c_w1");
            check_cuda(cudaMemcpy(d_w2.ptr(), h_w2.data(), h_w2.size(), cudaMemcpyHostToDevice), "t2c_w2");
            check_cuda(cudaStreamSynchronize(nullptr), "t2c_q8_h2d_sync");
            strata::kernels::native_quantize_q8_1(static_cast<const float*>(d_xf.ptr()), d_xq.ptr(), n_in, kMaxT, cs);
            check_cuda(cudaStreamSynchronize(cs), "t2c_q8_sync");

            // Fail-closed gate checks (eligible_gate=false, T=16)
            if (strata::agx::cuda::try_t32_dense_2cta_q8_multi_agx(
                    false, d_xq.ptr(), n_in, 24, d_w0.ptr(), static_cast<float*>(d_g0.ptr()), kN0,
                    nullptr, nullptr, 0, nullptr, nullptr, 0, cs)) {
                std::fprintf(stderr, "[FAIL] t32_2cta Q8 ignored eligible_gate=false\n");
                ++g_fail;
            }
            if (strata::agx::cuda::try_t32_dense_2cta_q8_multi_agx(
                    true, d_xq.ptr(), n_in, 16, d_w0.ptr(), static_cast<float*>(d_g0.ptr()), kN0,
                    nullptr, nullptr, 0, nullptr, nullptr, 0, cs)) {
                std::fprintf(stderr, "[FAIL] t32_2cta Q8 accepted T=16\n");
                ++g_fail;
            }

            for (int T : kTs) {
                ref_q8_0_mmvq(d_w0.ptr(), d_xq.ptr(), static_cast<float*>(d_r0.ptr()), n_in, kN0, T, cs);
                ref_q8_0_mmvq(d_w1.ptr(), d_xq.ptr(), static_cast<float*>(d_r1.ptr()), n_in, kN1, T, cs);
                ref_q8_0_mmvq(d_w2.ptr(), d_xq.ptr(), static_cast<float*>(d_r2.ptr()), n_in, kN2, T, cs);

                for (int nmat = 1; nmat <= 3; ++nmat) {
                    check_cuda(cudaMemsetAsync(d_g0.ptr(), 0x5A, static_cast<size_t>(T) * kN0 * sizeof(float), cs), "t2c_c0");
                    if (nmat >= 2) check_cuda(cudaMemsetAsync(d_g1.ptr(), 0x5A, static_cast<size_t>(T) * kN1 * sizeof(float), cs), "t2c_c1");
                    if (nmat >= 3) check_cuda(cudaMemsetAsync(d_g2.ptr(), 0x5A, static_cast<size_t>(T) * kN2 * sizeof(float), cs), "t2c_c2");

                    const bool ok = strata::agx::cuda::try_t32_dense_2cta_q8_multi_agx(
                        true, d_xq.ptr(), n_in, T,
                        d_w0.ptr(), static_cast<float*>(d_g0.ptr()), kN0,
                        nmat >= 2 ? d_w1.ptr() : nullptr, nmat >= 2 ? static_cast<float*>(d_g1.ptr()) : nullptr, nmat >= 2 ? kN1 : 0,
                        nmat >= 3 ? d_w2.ptr() : nullptr, nmat >= 3 ? static_cast<float*>(d_g2.ptr()) : nullptr, nmat >= 3 ? kN2 : 0,
                        cs);
                    check_cuda(cudaStreamSynchronize(cs), "t2c_q8_sync_run");
                    if (!ok) {
                        std::fprintf(stderr, "[FAIL] t32_2cta Q8 returned false K=%d T=%d nmat=%d\n", n_in, T, nmat);
                        ++g_fail;
                        continue;
                    }

                    auto check_mat = [&](const GuardedBuf& rb, const GuardedBuf& gb, int rows, int mid) {
                        std::vector<float> r(static_cast<size_t>(T) * rows), g(static_cast<size_t>(T) * rows);
                        check_cuda(cudaMemcpy(r.data(), rb.ptr(), r.size() * sizeof(float), cudaMemcpyDeviceToHost), "t2c_d2h_r");
                        check_cuda(cudaMemcpy(g.data(), gb.ptr(), g.size() * sizeof(float), cudaMemcpyDeviceToHost), "t2c_d2h_g");
                        char lbl[64];
                        std::snprintf(lbl, sizeof(lbl), "t32_2cta_q8_K%d_T%d_m%d_%d", n_in, T, nmat, mid);
                        expect_f32_eq(r.data(), g.data(), r.size(), lbl);
                    };
                    check_mat(d_r0, d_g0, kN0, 0);
                    if (nmat >= 2) check_mat(d_r1, d_g1, kN1, 1);
                    if (nmat >= 3) check_mat(d_r2, d_g2, kN2, 2);
                }
            }
            d_g0.check_canaries("t2c_q8_g0");
            d_g1.check_canaries("t2c_q8_g1");
            d_g2.check_canaries("t2c_q8_g2");
        }
    }

    // 4B. Q6_K single-matrix across K={256, 512, 2048}, odd n_out=259 (+2B unaligned base), T={17, 24, 31, 32}
    {
        const int kIns[] = {256, 512, 2048};
        const int kTs[]  = {17, 24, 31, 32};
        constexpr int kOut = 259;

        for (int n_in : kIns) {
            std::vector<float> h_x(static_cast<size_t>(kMaxT) * n_in);
            fill_f32_vec(h_x, 450u + static_cast<uint32_t>(n_in));
            std::vector<uint8_t> h_w;
            fill_q6_k_weights(h_w, n_in, kOut, 460u + static_cast<uint32_t>(n_in), true);

            GuardedBuf d_xf, d_xq, d_w, d_w_aligned, d_ref, d_agx;
            d_xf.alloc(h_x.size() * sizeof(float));
            d_xq.alloc(strata::kernels::native_q8_1_bytes(n_in, kMaxT));
            d_w.alloc(h_w.size() + 2u);
            d_w_aligned.alloc(h_w.size());
            d_ref.alloc(static_cast<size_t>(kMaxT) * kOut * sizeof(float));
            d_agx.alloc(static_cast<size_t>(kMaxT) * kOut * sizeof(float));

            check_cuda(cudaMemcpy(d_xf.ptr(), h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "t2c_q6_x");
            check_cuda(cudaMemcpy(static_cast<uint8_t*>(d_w.ptr()) + 2u, h_w.data(), h_w.size(), cudaMemcpyHostToDevice), "t2c_q6_w");
            check_cuda(cudaMemcpy(d_w_aligned.ptr(), h_w.data(), h_w.size(), cudaMemcpyHostToDevice), "t2c_q6_wa");
            const void* w_ptr = static_cast<const uint8_t*>(d_w.ptr()) + 2u;  // 2B-aligned edge stress on AGX.
            check_cuda(cudaStreamSynchronize(nullptr), "t2c_q6_h2d_sync");
            strata::kernels::native_quantize_q8_1(static_cast<const float*>(d_xf.ptr()), d_xq.ptr(), n_in, kMaxT, cs);
            check_cuda(cudaStreamSynchronize(cs), "t2c_q6_q8_sync");

            for (int T : kTs) {
                ref_q6_k_mmvq(d_w_aligned.ptr(), d_xq.ptr(), static_cast<float*>(d_ref.ptr()), n_in, kOut, T, cs);
                check_cuda(cudaMemsetAsync(d_agx.ptr(), 0x5A, static_cast<size_t>(T) * kOut * sizeof(float), cs), "t2c_q6_clr");
                const bool ok = strata::agx::cuda::try_t32_dense_2cta_q6_single_agx(
                    true, w_ptr, d_xq.ptr(), static_cast<float*>(d_agx.ptr()), n_in, kOut, T, cs);
                check_cuda(cudaStreamSynchronize(cs), "t2c_q6_sync");
                if (!ok) {
                    std::fprintf(stderr, "[FAIL] t32_2cta Q6_K returned false K=%d T=%d\n", n_in, T);
                    ++g_fail;
                    continue;
                }
                std::vector<float> ref(static_cast<size_t>(T) * kOut), got(static_cast<size_t>(T) * kOut);
                check_cuda(cudaMemcpy(ref.data(), d_ref.ptr(), ref.size() * sizeof(float), cudaMemcpyDeviceToHost), "t2c_q6_d2h_r");
                check_cuda(cudaMemcpy(got.data(), d_agx.ptr(), got.size() * sizeof(float), cudaMemcpyDeviceToHost), "t2c_q6_d2h_g");
                char lbl[64];
                std::snprintf(lbl, sizeof(lbl), "t32_2cta_q6_K%d_T%d", n_in, T);
                expect_f32_eq(ref.data(), got.data(), ref.size(), lbl);
            }

            // CUDA Graph capture + 2x replay check for Q6_K at K=2048, T=31
            if (n_in == 2048) {
                constexpr int T = 31;
                cudaGraph_t graph = nullptr;
                cudaGraphExec_t exec = nullptr;
                check_cuda(cudaStreamBeginCapture(cs, cudaStreamCaptureModeGlobal), "t2c_cap_begin");
                const bool ok = strata::agx::cuda::try_t32_dense_2cta_q6_single_agx(
                    true, w_ptr, d_xq.ptr(), static_cast<float*>(d_agx.ptr()), n_in, kOut, T, cs);
                check_cuda(cudaStreamEndCapture(cs, &graph), "t2c_cap_end");
                if (!ok) {
                    std::fprintf(stderr, "[FAIL] t32_2cta Q6_K failed during graph capture\n");
                    ++g_fail;
                }
                check_cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "t2c_inst");
                std::vector<float> r0(static_cast<size_t>(T) * kOut), r1(static_cast<size_t>(T) * kOut);
                for (int rep = 0; rep < 2; ++rep) {
                    check_cuda(cudaMemsetAsync(d_agx.ptr(), 0, r0.size() * sizeof(float), cs), "t2c_rep_clr");
                    check_cuda(cudaGraphLaunch(exec, cs), "t2c_launch");
                    check_cuda(cudaStreamSynchronize(cs), "t2c_rep_sync");
                    check_cuda(cudaMemcpy(rep == 0 ? r0.data() : r1.data(), d_agx.ptr(),
                                          r0.size() * sizeof(float), cudaMemcpyDeviceToHost), "t2c_rep_d2h");
                }
                expect_f32_eq(r0.data(), r1.data(), r0.size(), "t32_2cta_q6_graph_replay_T31");
                check_cuda(cudaGraphExecDestroy(exec), "t2c_exec_destroy");
                check_cuda(cudaGraphDestroy(graph), "t2c_graph_destroy");
            }
            d_agx.check_canaries("t2c_q6_out");
        }
    }

    set_env_var("STRATA_T32_DENSE_2CTA", "0");
    strata::agx::reset_moe_kqp_marlin_env_for_tests();
}

}  // namespace

int main(int argc, char** argv) {
    bool run_bench_rfw = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench-rfw") == 0) run_bench_rfw = true;
    }
    int dev = 0;
    check_cuda(cudaGetDevice(&dev), "cudaGetDevice");
    cudaDeviceProp prop{};
    check_cuda(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties");
    std::printf("[INFO] agx_decode_w32_parity_test on GPU %d: %s (sm_%d%d)\n",
                dev, prop.name, prop.major, prop.minor);
    if (prop.major * 10 + prop.minor < 80) {
        std::printf("[SKIP] sm_%d%d < sm_80\n", prop.major, prop.minor);
        return 0;
    }

    cudaStream_t cs = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking), "stream_create");

    if (run_bench_rfw) {
        bench_router_fused_wide_cold_l2(cs);
        check_cuda(cudaStreamDestroy(cs), "stream_destroy");
        return g_fail == 0 ? 0 : 1;
    }

    test_sh9_w32(cs);
    test_router_fused_wide(cs);
    test_dense_q6k_nospill(cs);
    test_t32_dense_2cta(cs);

    check_cuda(cudaStreamDestroy(cs), "stream_destroy");

    if (g_fail == 0) {
        std::printf("[PASS] agx_decode_w32_parity_test: ALL 4 SUITES 0-ULP + CANARIES + GRAPH REPLAY PASSED\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] agx_decode_w32_parity_test: %d failure(s)\n", g_fail);
    return 1;
}
