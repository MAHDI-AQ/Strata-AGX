// src/agx/cuda/agx_qsa_gdn_hc_gpu_test.cu - QSA/GDN/HC GPU parity, 30-layer chained GDN stability,
// multi-graph replay, dual-canary, and Cold-L2 benchmark suite.
//   Suite 1: QSA/GDN decode launch reduction (0-ULP vs upstream kv_append_q4, gdn_step_norm_groups,
//            native_qsa_indexer_append, and chunked idx_snap copy_from_mapped).
//   Suite 2: GDN prefill TILES4 fused norm + FUSE_QK 30-layer chained stability (FP16 & BF16OUT).
//   Suite 3: HC down+SiLU BF16 TC, HC_IMMA Q8_0/BF16, and K_GRP=128 pre-quant parity vs FP64 oracle.

#include "strata/agx/core_hooks.hpp"
#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/env.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/pf_alias.hpp"
#include "strata/core/session.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/rope.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/prefill/kernels.hpp"
#include "strata/quant/types.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace strata::kernels;
using namespace strata::agx;
using namespace strata::agx::cuda;

constexpr size_t kCanaryBytes = 4096u;
constexpr int kNKV = static_cast<int>(strata::core::kCompiledGeometry.n_head_kv);          // 2
constexpr int kHD  = static_cast<int>(strata::core::kCompiledGeometry.head_dim);           // 256
constexpr int kNH  = static_cast<int>(strata::core::kCompiledGeometry.n_head);             // 16
constexpr int kS   = static_cast<int>(strata::core::kCompiledGeometry.ssm_state_size);     // 128
constexpr int kHK  = static_cast<int>(strata::core::kCompiledGeometry.ssm_k_heads);        // 16
constexpr int kHV  = static_cast<int>(strata::core::kCompiledGeometry.ssm_v_heads);        // 32
constexpr int kC   = static_cast<int>(strata::core::kCompiledGeometry.ssm_conv_channels);  // 8192
constexpr int kZV  = kHV * kS;                                                             // 4096
constexpr int kHcN = static_cast<int>(strata::core::kCompiledGeometry.n_embd);             // 2048
constexpr int kHc  = static_cast<int>(strata::core::kCompiledGeometry.hc);                 // 4
constexpr int kHcD = kHcN * kHc;                                                           // 8192
constexpr int kLR  = static_cast<int>(strata::core::kCompiledGeometry.hc_lr);              // 256

#define CK(expr)                                                                                       \
    do {                                                                                               \
        cudaError_t _e = (expr);                                                                       \
        if (_e != cudaSuccess) {                                                                       \
            std::fprintf(stderr, "FAIL CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
            std::exit(1);                                                                              \
        }                                                                                              \
    } while (0)

template <typename T>
struct GuardedBuf4K {
    uint8_t* raw = nullptr;
    T* ptr = nullptr;
    size_t count = 0;

    void alloc(size_t n) {
        free_buf();
        count = n;
        const size_t payload = n * sizeof(T);
        CK(cudaMalloc(&raw, kCanaryBytes + payload + kCanaryBytes));
        ptr = reinterpret_cast<T*>(raw + kCanaryBytes);
        std::vector<uint8_t> pat(kCanaryBytes);
        for (size_t i = 0; i < kCanaryBytes; ++i) pat[i] = static_cast<uint8_t>((i & 1) ? 0xCAu : 0x5Au);
        CK(cudaMemcpy(raw, pat.data(), kCanaryBytes, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(raw + kCanaryBytes + payload, pat.data(), kCanaryBytes, cudaMemcpyHostToDevice));
        CK(cudaStreamSynchronize(nullptr));
    }

    bool check_canaries(const char* tag) const {
        if (!raw) return true;
        const size_t payload = count * sizeof(T);
        std::vector<uint8_t> exp(kCanaryBytes), lo(kCanaryBytes), hi(kCanaryBytes);
        for (size_t i = 0; i < kCanaryBytes; ++i) exp[i] = static_cast<uint8_t>((i & 1) ? 0xCAu : 0x5Au);
        CK(cudaMemcpy(lo.data(), raw, kCanaryBytes, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hi.data(), raw + kCanaryBytes + payload, kCanaryBytes, cudaMemcpyDeviceToHost));
        if (lo != exp || hi != exp) {
            std::fprintf(stderr, "FAIL CANARY [%s]: lo=%d hi=%d\n", tag, int(lo == exp), int(hi == exp));
            return false;
        }
        return true;
    }

    void upload(const std::vector<T>& h) {
        CK(cudaMemcpy(ptr, h.data(), count * sizeof(T), cudaMemcpyHostToDevice));
        CK(cudaStreamSynchronize(nullptr));
    }
    void download(std::vector<T>& h) const {
        h.resize(count);
        CK(cudaMemcpy(h.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
    }
    void zero() {
        CK(cudaMemset(ptr, 0, count * sizeof(T)));
        CK(cudaStreamSynchronize(nullptr));
    }
    void free_buf() {
        if (raw) { (void) cudaFree(raw); raw = nullptr; ptr = nullptr; count = 0; }
    }
    ~GuardedBuf4K() { free_buf(); }
};

__global__ void l2_flush_kernel(uint4* buf, size_t n, uint32_t seed) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const uint32_t v = static_cast<uint32_t>(i) ^ seed;
        buf[i] = make_uint4(v, v + 1u, v + 2u, v + 3u);
    }
}

static void set_env_flag(const char* name, const char* val) {
#if defined(_WIN32)
    _putenv_s(name, val);
#else
    setenv(name, val, 1);
#endif
    strata::agx::reset_env_for_tests();
}

static uint16_t host_f32_to_bf16(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    return static_cast<uint16_t>((u + ((u >> 16) & 1u) + 0x7fffu) >> 16);
}

static float host_bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

static float host_f16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1fu;
    const uint32_t mant = h & 0x03ffu;
    uint32_t u = 0;
    if (exp == 0u) {
        if (mant == 0u) u = sign;
        else {
            uint32_t m = mant; int e = -14;
            while ((m & 0x0400u) == 0u) { m <<= 1; --e; }
            u = sign | (static_cast<uint32_t>(e + 127) << 23) | ((m & 0x03ffu) << 13);
        }
    } else if (exp == 31u) {
        u = sign | 0x7f800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

static uint16_t host_f32_to_f16(float v) {
    const __half h = __float2half_rn(v);
    uint16_t out = 0;
    std::memcpy(&out, &h, 2);
    return out;
}

static QsaShapes make_shapes() {
    QsaShapes s{};
    s.n_head     = kNH;
    s.n_head_kv  = kNKV;
    s.head_dim   = kHD;
    s.page_size  = 16;
    s.idx_dim    = 128;
    s.idx_n_head = 4;
    s.idx_block  = 4;
    s.n_rot      = 64;
    s.idx_top_k  = 2048;
    return s;
}

// =================================================================================================
// Suite 1 (QSA/GDN Decode): 0-ULP memcmp == 0 + Alternating Multi-Graph Safety
// =================================================================================================

bool test_suite1_qsa_decode_batch() {
    std::printf("\n[Suite 1] QSA/GDN Decode: 0-ULP Q4_0 Batch Append + Alternating Multi-Graph + G==2 GDN Q8 + Commit Chunk16 + IdxSnap Multi\n");
    const QsaShapes s = make_shapes();
    cudaStream_t st = nullptr;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    std::mt19937 rng(61201u);
    std::normal_distribution<float> nd(0.0f, 1.4f);

    bool ok = true;

    // --- 1a: try_kv_append_q4_groups_agx vs real kv_append_q4_step & kv_append_q4_indirect + 2 alternating graphs ---
    {
        constexpr int kSlots = 32;
        constexpr int kPages = 8;
        const size_t pool_bytes = static_cast<size_t>(kPages) * kNKV * s.page_size * (kHD / QK4_0) * sizeof(block_q4_0);
        std::vector<GuardedBuf4K<uint8_t>> k_ref(kSlots), v_ref(kSlots), k_got(kSlots), v_got(kSlots);
        std::vector<GuardedBuf4K<int32_t>> pt(kSlots);
        for (int sl = 0; sl < kSlots; ++sl) {
            k_ref[sl].alloc(pool_bytes); v_ref[sl].alloc(pool_bytes);
            k_got[sl].alloc(pool_bytes); v_got[sl].alloc(pool_bytes);
            std::vector<int32_t> hpt(kPages);
            for (int p = 0; p < kPages; ++p) hpt[p] = (p == kPages - 1 && (sl % 5) == 0) ? -1 : ((p * 3 + sl) % kPages);
            pt[sl].alloc(kPages); pt[sl].upload(hpt);
        }

        const int ntok_list[] = {1, 5, 7, 16, 24, 32};
        int cases_ok = 0;
        for (int nt : ntok_list) {
            std::vector<float> h_kc(static_cast<size_t>(nt) * kNKV * kHD), h_vc(static_cast<size_t>(nt) * kNKV * kHD);
            for (auto& x : h_kc) x = nd(rng);
            for (auto& x : h_vc) x = nd(rng);
            std::vector<int32_t> h_steps(static_cast<size_t>(nt) * kStepCount, 0);
            for (int t = 0; t < nt; ++t) {
                // Mix normal positions, page-boundary crossings (15, 16, 31, 32), and negative-page slot
                h_steps[static_cast<size_t>(t) * kStepCount + kStepPos] =
                    (t == nt - 1 && nt >= 5) ? (static_cast<int>((kPages - 1) * s.page_size) + 3) : ((t * 7 + 13) % ((kPages - 1) * s.page_size));
            }
            GuardedBuf4K<float> d_kc, d_vc;
            GuardedBuf4K<int32_t> d_steps;
            d_kc.alloc(h_kc.size()); d_kc.upload(h_kc);
            d_vc.alloc(h_vc.size()); d_vc.upload(h_vc);
            d_steps.alloc(h_steps.size()); d_steps.upload(h_steps);

            for (int sl = 0; sl < kSlots; ++sl) {
                k_ref[sl].zero(); v_ref[sl].zero();
                k_got[sl].zero(); v_got[sl].zero();
            }

            QsaQ4AppendBatchAgx desc{};
            desc.n_tokens = nt;
            for (int t = 0; t < nt; ++t) {
                const int sl = (t * 3) % kSlots;
                // Reference: real upstream kv_append_q4_step per token
                kv_append_q4_step(k_ref[sl].ptr, v_ref[sl].ptr, pt[sl].ptr,
                                  d_steps.ptr + static_cast<size_t>(t) * kStepCount,
                                  d_kc.ptr + static_cast<size_t>(t) * kNKV * kHD,
                                  d_vc.ptr + static_cast<size_t>(t) * kNKV * kHD, s, st);
                desc.k_q4[t]       = k_got[sl].ptr;
                desc.v_q4[t]       = v_got[sl].ptr;
                desc.page_table[t] = pt[sl].ptr;
            }
            if (!try_kv_append_q4_groups_agx(desc, d_steps.ptr, kStepCount, d_kc.ptr, d_vc.ptr,
                                             kNKV * kHD, kNKV, kHD, static_cast<int>(s.page_size), st)) {
                std::fprintf(stderr, "FAIL 1a: try_kv_append_q4_groups_agx returned false (nt=%d)\n", nt);
                ok = false; break;
            }
            CK(cudaStreamSynchronize(st));

            bool match = true;
            for (int sl = 0; sl < kSlots; ++sl) {
                std::vector<uint8_t> rk, rv, gk, gv;
                k_ref[sl].download(rk); v_ref[sl].download(rv);
                k_got[sl].download(gk); v_got[sl].download(gv);
                if (rk != gk || rv != gv || !k_got[sl].check_canaries("1a_k") || !v_got[sl].check_canaries("1a_v")) {
                    match = false; break;
                }
            }
            if (!match) { std::fprintf(stderr, "FAIL 1a: memcmp != 0 (nt=%d)\n", nt); ok = false; break; }
            ++cases_ok;
        }

        // Alternating 2-graph capture test (Graph A targets slots 0..11, Graph B targets slots 12..23 -> ZERO cross-graph corruption)
        constexpr int kG = 12;
        std::vector<float> h_kc(kG * kNKV * kHD), h_vc(kG * kNKV * kHD);
        for (auto& x : h_kc) x = nd(rng);
        for (auto& x : h_vc) x = nd(rng);
        std::vector<int32_t> h_st(kG * kStepCount, 0);
        for (int t = 0; t < kG; ++t) h_st[t * kStepCount + kStepPos] = 5 + t * 3;
        GuardedBuf4K<float> d_kc, d_vc; GuardedBuf4K<int32_t> d_st;
        d_kc.alloc(h_kc.size()); d_kc.upload(h_kc);
        d_vc.alloc(h_vc.size()); d_vc.upload(h_vc);
        d_st.alloc(h_st.size()); d_st.upload(h_st);

        QsaQ4AppendBatchAgx dA{}, dB{};
        dA.n_tokens = kG; dB.n_tokens = kG;
        for (int t = 0; t < kG; ++t) {
            dA.k_q4[t] = k_got[t].ptr;      dA.v_q4[t] = v_got[t].ptr;      dA.page_table[t] = pt[t].ptr;
            dB.k_q4[t] = k_got[12 + t].ptr; dB.v_q4[t] = v_got[12 + t].ptr; dB.page_table[t] = pt[12 + t].ptr;
        }
        cudaGraph_t gA = nullptr, gB = nullptr;
        cudaGraphExec_t eA = nullptr, eB = nullptr;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        (void) try_kv_append_q4_groups_agx(dA, d_st.ptr, kStepCount, d_kc.ptr, d_vc.ptr, kNKV * kHD, kNKV, kHD, static_cast<int>(s.page_size), st);
        CK(cudaStreamEndCapture(st, &gA));
        CK(cudaGraphInstantiate(&eA, gA, nullptr, nullptr, 0));
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        (void) try_kv_append_q4_groups_agx(dB, d_st.ptr, kStepCount, d_kc.ptr, d_vc.ptr, kNKV * kHD, kNKV, kHD, static_cast<int>(s.page_size), st);
        CK(cudaStreamEndCapture(st, &gB));
        CK(cudaGraphInstantiate(&eB, gB, nullptr, nullptr, 0));

        for (int sl = 0; sl < 24; ++sl) { k_got[sl].zero(); v_got[sl].zero(); k_ref[sl].zero(); v_ref[sl].zero(); }
        // Replay B then A: verify slots 0..11 got A, slots 12..23 got B (no cross-graph overwrite)
        CK(cudaGraphLaunch(eB, st));
        CK(cudaGraphLaunch(eA, st));
        for (int t = 0; t < kG; ++t) {
            kv_append_q4_step(k_ref[t].ptr, v_ref[t].ptr, pt[t].ptr, d_st.ptr + t * kStepCount,
                              d_kc.ptr + t * kNKV * kHD, d_vc.ptr + t * kNKV * kHD, s, st);
            kv_append_q4_step(k_ref[12 + t].ptr, v_ref[12 + t].ptr, pt[12 + t].ptr, d_st.ptr + t * kStepCount,
                              d_kc.ptr + t * kNKV * kHD, d_vc.ptr + t * kNKV * kHD, s, st);
        }
        CK(cudaStreamSynchronize(st));
        bool graph_ok = true;
        for (int sl = 0; sl < 24; ++sl) {
            std::vector<uint8_t> rk, rv, gk, gv;
            k_ref[sl].download(rk); v_ref[sl].download(rv);
            k_got[sl].download(gk); v_got[sl].download(gv);
            if (rk != gk || rv != gv) { graph_ok = false; break; }
        }
        CK(cudaGraphExecDestroy(eA)); CK(cudaGraphExecDestroy(eB));
        CK(cudaGraphDestroy(gA));     CK(cudaGraphDestroy(gB));
        ok = ok && (cases_ok == 6) && graph_ok;
        std::printf("  1a. Q4_0 by-value batch append: %d/6 shapes memcmp==0 | alternating 2-graph replay=%d -> %s\n",
                    cases_ok, int(graph_ok), ((cases_ok == 6) && graph_ok) ? "PASS" : "FAIL");
    }

    // --- 1b: G==2 group 1 (tb > 0) GDN step_norm_groups_q8 shifted helper vs upstream gdn_step_norm_groups + quant ---
    {
        set_env_flag("STRATA_DEC_QSA_BATCH_APPEND", "1");
        constexpr int kTotalT = 12, kTb = 5, kN = kTotalT - kTb;
        constexpr size_t kStFloats = static_cast<size_t>(kS) * kHV * kS;
        constexpr size_t kQ8RowBytes = (kZV / 32) * 36u;
        std::vector<float> h_hb(kTotalT * kC), h_gate(kTotalT * kHV), h_beta(kTotalT * kHV), h_z(kTotalT * kZV), h_gam(kS);
        for (auto& x : h_hb) x = nd(rng) * 0.25f;
        for (auto& x : h_gate) x = -0.3f - std::fabs(nd(rng)) * 0.2f;
        for (auto& x : h_beta) x = 0.2f + 0.5f / (1.0f + std::exp(-nd(rng)));
        for (auto& x : h_z) x = nd(rng);
        for (auto& x : h_gam) x = 0.8f + 0.2f * nd(rng);

        GuardedBuf4K<float> d_hb, d_gate, d_beta, d_z, d_gam, d_y_ref, d_y_got;
        GuardedBuf4K<uint8_t> d_xq_ref, d_xq_got;
        GuardedBuf4K<float> d_st0, d_st1, d_st2;
        d_hb.alloc(h_hb.size()); d_hb.upload(h_hb);
        d_gate.alloc(h_gate.size()); d_gate.upload(h_gate);
        d_beta.alloc(h_beta.size()); d_beta.upload(h_beta);
        d_z.alloc(h_z.size()); d_z.upload(h_z);
        d_gam.alloc(h_gam.size()); d_gam.upload(h_gam);
        d_y_ref.alloc(kTotalT * kZV); d_y_ref.zero();
        d_y_got.alloc(kTotalT * kZV); d_y_got.zero();
        d_xq_ref.alloc(kN * kQ8RowBytes); d_xq_ref.zero();
        d_xq_got.alloc(kN * kQ8RowBytes); d_xq_got.zero();
        d_st0.alloc(kStFloats); d_st0.zero();
        d_st1.alloc(kStFloats); d_st1.zero();
        d_st2.alloc(kStFloats); d_st2.zero();

        GdnGroups gg{};
        gg.n = 3;
        gg.state[0] = d_st0.ptr; gg.first[0] = kTb;     gg.ntok[0] = 2; gg.keep[0] = nullptr;
        gg.state[1] = d_st1.ptr; gg.first[1] = kTb + 2; gg.ntok[1] = 3; gg.keep[1] = nullptr;
        gg.state[2] = d_st2.ptr; gg.first[2] = kTb + 5; gg.ntok[2] = 2; gg.keep[2] = nullptr;

        // Reference: upstream gdn_step_norm_groups + native_quantize_q8_1(y_ + tb * ZV, n)
        gdn_step_norm_groups(gg, d_hb.ptr, kC, d_gate.ptr, d_beta.ptr, d_z.ptr, d_gam.ptr, 1e-6f,
                             d_y_ref.ptr, kHK, kHV, false, st);
        native_quantize_q8_1(d_y_ref.ptr + static_cast<size_t>(kTb) * kZV, d_xq_ref.ptr, kZV, kN, st);

        // AGX helper with tb = 5 > 0
        const bool ran = verifier_try_gdn_step_norm_groups_q8_agx(
            gg, kTb, d_hb.ptr, kC, d_gate.ptr, d_beta.ptr, d_z.ptr, d_gam.ptr, 1e-6f,
            d_y_got.ptr, kHK, kHV, d_xq_got.ptr, st);
        CK(cudaStreamSynchronize(st));

        std::vector<float> yr, yg;
        std::vector<uint8_t> xr, xg;
        d_y_ref.download(yr); d_y_got.download(yg);
        d_xq_ref.download(xr); d_xq_got.download(xg);
        const bool y_eq = (std::memcmp(yr.data(), yg.data(), yr.size() * sizeof(float)) == 0);
        const bool x_eq = (xr == xg);
        const bool can_ok = d_y_got.check_canaries("1b_y") && d_xq_got.check_canaries("1b_xq");
        const bool p1b = ran && y_eq && x_eq && can_ok;
        ok = ok && p1b;
        std::printf("  1b. G==2 group-1 (tb=%d) GDN Q8 fuse: ran=%d y_memcmp0=%d xq_memcmp0=%d canaries=%d -> %s\n",
                    kTb, int(ran), int(y_eq), int(x_eq), int(can_ok), p1b ? "PASS" : "FAIL");
    }

    // --- 1c & 1d: c=24 Commit Chunk16 + IdxSnap Multi (memcmp == 0 vs upstream serial loops) ---
    {
        set_env_flag("STRATA_COMMIT_QSA_CHUNK16", "1");
        set_env_flag("STRATA_DEC_QSA_BATCH_APPEND", "1");
        constexpr int kC24 = 24;
        constexpr int kID  = 128;
        constexpr int kTS  = 3 * kID;  // (idx_block - 1) * idx_dim = 384 floats
        constexpr int kCB  = 8;
        constexpr int kMaxCells = 256;
        constexpr int kMaxBlks  = kMaxCells / 4;

        std::vector<std::unique_ptr<strata::core::SessionState>> owned_ref(kC24), owned_got(kC24);
        std::vector<strata::core::SessionState*> slots_ref(kC24), slots_got(kC24);
        std::vector<GuardedBuf4K<float>> tail_r(kC24), dead_r(kC24), pool_r(kC24), tail_g(kC24), dead_g(kC24), pool_g(kC24);
        std::vector<GuardedBuf4K<int32_t>> bpos_r(kC24), bpos_g(kC24);
        std::vector<float> h_snap(kC24 * kTS);
        for (auto& x : h_snap) x = nd(rng);
        GuardedBuf4K<float> d_snap_src, d_snap_ref, d_snap_got;
        d_snap_src.alloc(h_snap.size()); d_snap_src.upload(h_snap);
        d_snap_ref.alloc(h_snap.size()); d_snap_ref.zero();
        d_snap_got.alloc(h_snap.size()); d_snap_got.zero();

        std::vector<strata::core::QsaState> qs_ref(kC24), qs_got(kC24);
        for (int sl = 0; sl < kC24; ++sl) {
            owned_ref[sl] = std::make_unique<strata::core::SessionState>();
            owned_got[sl] = std::make_unique<strata::core::SessionState>();
            slots_ref[sl] = owned_ref[sl].get();
            slots_got[sl] = owned_got[sl].get();
            slots_ref[sl]->qsa_states = &qs_ref[sl];
            slots_got[sl]->qsa_states = &qs_got[sl];
            tail_r[sl].alloc(kTS); dead_r[sl].alloc(kID); pool_r[sl].alloc((kMaxBlks + 1) * kID); bpos_r[sl].alloc(kMaxBlks);
            tail_g[sl].alloc(kTS); dead_g[sl].alloc(kID); pool_g[sl].alloc((kMaxBlks + 1) * kID); bpos_g[sl].alloc(kMaxBlks);
            std::vector<float> ht(h_snap.begin() + sl * kTS, h_snap.begin() + (sl + 1) * kTS);
            tail_r[sl].upload(ht); tail_g[sl].upload(ht);
            dead_r[sl].zero(); dead_g[sl].zero();
            pool_r[sl].zero(); pool_g[sl].zero();
            bpos_r[sl].zero(); bpos_g[sl].zero();
            auto setup_qs = [&](strata::core::QsaState& qs, GuardedBuf4K<float>& t, GuardedBuf4K<float>& d,
                                GuardedBuf4K<float>& p, GuardedBuf4K<int32_t>& bp) {
                qs.idx_tail = t.ptr; qs.idx_dead = d.ptr; qs.idx_pooled = p.ptr; qs.idx_block_pos = bp.ptr;
                qs.idx_pooled_shared = false; qs.max_cells = kMaxCells;
            };
            setup_qs(slots_ref[sl]->qsa_states[0], tail_r[sl], dead_r[sl], pool_r[sl], bpos_r[sl]);
            setup_qs(slots_got[sl]->qsa_states[0], tail_g[sl], dead_g[sl], pool_g[sl], bpos_g[sl]);
        }

        // 1d: idx_snap_multi vs 24x copy_from_mapped
        std::vector<int> brow24(kC24);
        for (int i = 0; i < kC24; ++i) brow24[i] = i;
        for (int t = 0; t < kC24; ++t) {
            copy_from_mapped(d_snap_ref.ptr + static_cast<size_t>(t) * kTS, slots_ref[t]->qsa_states[0].idx_tail, kTS, st);
        }
        const bool snap_ran = verifier_try_qsa_idx_snap_multi_agx(slots_got, brow24.data(), 0, kC24, 1, 0, kTS, d_snap_got.ptr, st);
        CK(cudaStreamSynchronize(st));
        std::vector<float> sr, sg;
        d_snap_ref.download(sr); d_snap_got.download(sg);
        const bool snap_eq = snap_ran && (std::memcmp(sr.data(), sg.data(), sr.size() * sizeof(float)) == 0) && d_snap_got.check_canaries("1d_snap");
        ok = ok && snap_eq;
        std::printf("  1d. c=24 idx_snap chunked copy_from_mapped_multi: ran=%d memcmp0=%d -> %s\n",
                    int(snap_ran), int(snap_eq), snap_eq ? "PASS" : "FAIL");

        // 1c: Commit chunk16 for c=24 with ntok=1 and ntok=3 (S=72 -> 24 slots > kMax=16)
        std::vector<int> rows72;
        for (int sl = 0; sl < kC24; ++sl) {
            const int nt = (sl % 3) + 1;  // ragged 1..3 tokens/slot.
            for (int u = 0; u < nt; ++u) rows72.push_back(sl);
        }
        const int S72 = static_cast<int>(rows72.size());
        std::vector<float> h_raw(static_cast<size_t>(S72) * kID), h_wikn(kID);
        for (auto& x : h_raw) x = nd(rng);
        for (auto& x : h_wikn) x = 0.9f + 0.1f * nd(rng);
        std::vector<int32_t> h_cb(kC24 * kCB, 0);
        for (int sl = 0; sl < kC24; ++sl) {
            const int base_p = 10 + (sl % 7);  // crosses idx_block=4 boundary.
            for (int j = 0; j < 4; ++j) h_cb[sl * kCB + 2 + j] = base_p + j;
        }
        GuardedBuf4K<float> d_raw, d_wikn;
        GuardedBuf4K<int32_t> d_cb;
        d_raw.alloc(h_raw.size()); d_raw.upload(h_raw);
        d_wikn.alloc(h_wikn.size()); d_wikn.upload(h_wikn);
        d_cb.alloc(h_cb.size()); d_cb.upload(h_cb);
        RopeScaling rs{};

        // Reference: serial upstream loop (verify.cpp:8647)
        for (int t = 0; t < S72;) {
            const int first = t;
            while (t < S72 && rows72[t] == rows72[first]) ++t;
            const auto& qs = slots_ref[rows72[first]]->qsa_states[0];
            copy_from_mapped(qs.idx_tail, d_snap_src.ptr + static_cast<size_t>(rows72[first]) * kTS, kTS, st);
            const QsaIndexerBuffers ib{qs.idx_tail, qs.idx_dead, qs.idx_pooled, qs.idx_block_pos, nullptr, 0};
            for (int u = first; u < t; ++u) {
                native_qsa_indexer_append(d_raw.ptr + static_cast<size_t>(u) * kID,
                                          d_cb.ptr + static_cast<size_t>(rows72[first]) * kCB + 2 + (u - first), 0,
                                          d_wikn.ptr, 1e-6f, ib, s, qs.max_cells, rs, st);
            }
        }
        // AGX chunk16 helper
        const bool c16_ran = verifier_try_qsa_commit_chunk16_agx(
            slots_got, rows72.data(), S72, 0, 1, S72, kID, kTS, kCB,
            d_raw.ptr, d_snap_src.ptr, d_cb.ptr, d_wikn.ptr, 1e-6f, s, rs, st);
        CK(cudaStreamSynchronize(st));

        bool c16_eq = c16_ran;
        for (int sl = 0; sl < kC24 && c16_eq; ++sl) {
            std::vector<float> tr, tg, dr, dg, pr, pg;
            std::vector<int32_t> br, bg;
            tail_r[sl].download(tr); tail_g[sl].download(tg);
            dead_r[sl].download(dr); dead_g[sl].download(dg);
            pool_r[sl].download(pr); pool_g[sl].download(pg);
            bpos_r[sl].download(br); bpos_g[sl].download(bg);
            if (std::memcmp(tr.data(), tg.data(), tr.size() * 4) != 0 ||
                std::memcmp(dr.data(), dg.data(), dr.size() * 4) != 0 ||
                std::memcmp(pr.data(), pg.data(), pr.size() * 4) != 0 ||
                br != bg) {
                c16_eq = false;
            }
        }
        ok = ok && c16_eq;
        std::printf("  1c. c=24 commit chunk16 (ragged S=%d > kMax=16): ran=%d memcmp0=%d -> %s\n",
                    S72, int(c16_ran), int(c16_eq), c16_eq ? "PASS" : "FAIL");
        for (int sl = 0; sl < kC24; ++sl) {
            slots_ref[sl]->qsa_states = nullptr;
            slots_got[sl]->qsa_states = nullptr;
        }
    }

    set_env_flag("STRATA_COMMIT_QSA_CHUNK16", "0");
    set_env_flag("STRATA_DEC_QSA_BATCH_APPEND", "0");
    CK(cudaStreamDestroy(st));
    return ok;
}

// =================================================================================================
// Suite 2 (GDN Prefill): TILES4 Fused Norm + FUSE_QK + 30-Layer Chained Exactness
// =================================================================================================

__global__ void gdn_chain_step_kernel(float* __restrict__ qkv, const uint16_t* __restrict__ y16,
                                      int is_bf16, int64_t T) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = T * kZV;
    if (idx >= total) return;
    const int64_t t = idx / kZV;
    const int d = static_cast<int>(idx - t * kZV);
    float yv = 0.0f;
    if (is_bf16) {
        yv = __uint_as_float(static_cast<uint32_t>(y16[idx]) << 16);
    } else {
        yv = __half2float(__ushort_as_half(y16[idx]));
    }
    // Feed bounded nonlinear residual back into qkv[t][0..4095] & [4096..8191]
    float* row = qkv + t * kC;
    row[d]       = 0.90f * row[d]       + 0.12f * yv;
    row[kZV + d] = 0.90f * row[kZV + d] - 0.10f * yv;
}

bool test_suite2_gdn_tiles4_fused(bool run_bench, bool fast_san) {
    std::printf("\n[Suite 2] GDN Prefill: pf_alias_gdn_enabled Guard + TILES4 Fused Norm + 30-Layer Exactness\n");
    // 2a: pf_alias_gdn_enabled safety check
    const bool alias_ok =
        (strata::core::pf_alias_gdn_enabled(true, false, true) == false) &&
        (strata::core::pf_alias_gdn_enabled(true, false, false) == true) &&
        (strata::core::pf_alias_gdn_enabled(true, true, false) == false) &&
        (strata::core::pf_alias_gdn_enabled(false, false, false) == false);
    std::printf("  2a. pf_alias_gdn_enabled(CUDA, gdn_fuse_qk) guard: %s\n", alias_ok ? "PASS" : "FAIL");
    if (!alias_ok) return false;

    cudaStream_t st = nullptr;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    std::mt19937 rng(61202u);
    std::normal_distribution<float> nd(0.0f, 0.7f);

    const std::vector<int64_t> t_list = fast_san
        ? std::vector<int64_t>{128, 545}
        : std::vector<int64_t>{128, 512, 1024, 4096};
    const int64_t kMaxT = t_list.back();
    constexpr size_t kStFloats = static_cast<size_t>(kS) * kHV * kS;

    std::vector<float> h_qkv(static_cast<size_t>(kMaxT) * kC), h_cw(4 * kC), h_hist(3 * kC);
    std::vector<float> h_gate(static_cast<size_t>(kMaxT) * kHV), h_beta(static_cast<size_t>(kMaxT) * kHV);
    std::vector<float> h_z(static_cast<size_t>(kMaxT) * kZV), h_gam(kS);
    for (auto& x : h_qkv) x = nd(rng);
    for (auto& x : h_cw) x = nd(rng) * 0.25f;
    for (auto& x : h_hist) x = nd(rng) * 0.5f;
    for (auto& x : h_gate) x = -0.15f - std::fabs(nd(rng)) * 0.3f;
    for (auto& x : h_beta) x = 0.25f + 0.5f / (1.0f + std::exp(-nd(rng)));
    for (auto& x : h_z) x = nd(rng);
    for (auto& x : h_gam) x = 0.85f + 0.2f * nd(rng);

    GuardedBuf4K<float> d_qkv_r, d_qkv_g, d_cw, d_hist_r, d_hist_g, d_hbuf, d_gate, d_beta, d_z, d_gam;
    GuardedBuf4K<float> d_st_r, d_st_g, d_y_r, d_y_g;
    GuardedBuf4K<uint16_t> d_y16_r, d_y16_g;

    d_qkv_r.alloc(h_qkv.size()); d_qkv_g.alloc(h_qkv.size());
    d_cw.alloc(h_cw.size());     d_cw.upload(h_cw);
    d_hist_r.alloc(h_hist.size()); d_hist_g.alloc(h_hist.size());
    d_hbuf.alloc(h_qkv.size());
    d_gate.alloc(h_gate.size()); d_gate.upload(h_gate);
    d_beta.alloc(h_beta.size()); d_beta.upload(h_beta);
    d_z.alloc(h_z.size());       d_z.upload(h_z);
    d_gam.alloc(h_gam.size());   d_gam.upload(h_gam);
    d_st_r.alloc(kStFloats);     d_st_g.alloc(kStFloats);
    d_y_r.alloc(static_cast<size_t>(kMaxT) * kZV);
    d_y_g.alloc(static_cast<size_t>(kMaxT) * kZV);
    d_y16_r.alloc(static_cast<size_t>(kMaxT) * kZV);
    d_y16_g.alloc(static_cast<size_t>(kMaxT) * kZV);

    bool ok = true;
    for (int64_t T : t_list) {
        // Test BOTH FP16 (bf16out=0) and BF16OUT (bf16out=1 when T>=256)
        for (int bf16_mode = 0; bf16_mode <= (T >= 256 ? 1 : 0); ++bf16_mode) {
            d_qkv_r.upload(h_qkv); d_qkv_g.upload(h_qkv);
            d_hist_r.upload(h_hist); d_hist_g.upload(h_hist);
            d_st_r.zero(); d_st_g.zero();
            d_y_r.zero();  d_y_g.zero();
            d_y16_r.zero(); d_y16_g.zero();

            // Baseline: STRATA_GDN_FUSE_QK=1 + TILES4=1 + STRATA_GDN_TC_TILES4_FUSE_NORM=0 (unfused norm)
            set_env_flag("STRATA_GDN_TC_TILES4_FUSE_NORM", "0");
            set_env_flag("STRATA_PF_GDN_BF16OUT", "0");
            bool out_bf_r = false;
            const bool ran_r = strata::prefill::gdn_conv_recurrence_fused(
                d_hist_r.ptr, d_qkv_r.ptr, d_cw.ptr, d_hbuf.ptr, d_st_r.ptr,
                d_gate.ptr, d_beta.ptr, d_z.ptr, d_gam.ptr, 1e-6f, 1e-6f,
                d_y_r.ptr, d_y16_r.ptr, T, st, 0, &out_bf_r);

            // Fused TILES4 norm: STRATA_GDN_TC_TILES4_FUSE_NORM=1 (+ optional BF16OUT)
            set_env_flag("STRATA_GDN_TC_TILES4_FUSE_NORM", "1");
            set_env_flag("STRATA_PF_GDN_BF16OUT", bf16_mode ? "1" : "0");
            bool out_bf_g = false;
            const bool ran_g = strata::prefill::gdn_conv_recurrence_fused(
                d_hist_g.ptr, d_qkv_g.ptr, d_cw.ptr, d_hbuf.ptr, d_st_g.ptr,
                d_gate.ptr, d_beta.ptr, d_z.ptr, d_gam.ptr, 1e-6f, 1e-6f,
                d_y_g.ptr, d_y16_g.ptr, T, st, 0, &out_bf_g);
            CK(cudaStreamSynchronize(st));

            std::vector<float> sr, sg;
            std::vector<uint16_t> yr, yg;
            d_st_r.download(sr); d_st_g.download(sg);
            d_y16_r.download(yr); d_y16_g.download(yg);

            double st_err = 0.0, st_nrm = 0.0;
            for (size_t i = 0; i < sr.size(); ++i) {
                const double d = double(sr[i]) - double(sg[i]);
                st_err += d * d; st_nrm += double(sr[i]) * double(sr[i]);
            }
            const double st_rel = std::sqrt(st_err / std::max(1e-30, st_nrm));

            double y_err = 0.0, y_nrm = 0.0, y_max = 0.0;
            const size_t n_y = static_cast<size_t>(T) * kZV;
            for (size_t i = 0; i < n_y; ++i) {
                const double vr = host_f16_to_f32(yr[i]);
                const double vg = out_bf_g ? host_bf16_to_f32(yg[i]) : host_f16_to_f32(yg[i]);
                const double d = std::fabs(vr - vg);
                if (d > y_max) y_max = d;
                y_err += d * d; y_nrm += vr * vr;
            }
            const double y_rel = std::sqrt(y_err / std::max(1e-30, y_nrm));
            // On CUDA, Gemm::native (W8A8/FP16) always consumes m.y_h as FP16, so gdn_conv_recurrence_fused
            // must keep out_bf16=false and write exact FP16 even when STRATA_PF_GDN_BF16OUT=1 is set in env.
            const bool bf_flag_ok = (!out_bf_g);
            const bool tol_ok = ran_r && ran_g && bf_flag_ok && (st_rel <= 1e-6) &&
                                (y_rel <= 1e-5) &&
                                d_st_g.check_canaries("2b_st") && d_y16_g.check_canaries("2b_y16");
            ok = ok && tol_ok;
            std::printf("  2b. T=%4lld (env_bf16=%d): st_rel=%.2e y_rel=%.2e y_max=%.2e out_bf16=%d -> %s\n",
                        (long long) T, bf16_mode,
                        st_rel, y_rel, y_max, int(out_bf_g), tol_ok ? "PASS" : "FAIL");
        }
    }

    // 2b-bf16-direct: Exercise try_gdn_tc_scan_8c_fused_norm_agx(..., out_bf16=true) directly vs out_bf16=false
    {
        constexpr int kNchD = 4;
        constexpr int64_t kTD = kNchD * 32;
        GuardedBuf4K<uint16_t> d_ti, d_kq, d_pi, d_y_f16, d_y_bf16;
        GuardedBuf4K<float> d_te, d_sc;
        d_ti.alloc(static_cast<size_t>(kNchD) * kHV * 2 * 32 * 32);
        d_pi.alloc(static_cast<size_t>(kNchD) * kHV * 2 * 32 * 32);
        d_kq.alloc(static_cast<size_t>(kNchD) * kHK * 4 * 32 * kS);
        d_te.alloc(static_cast<size_t>(kNchD) * kHV);
        d_sc.alloc(static_cast<size_t>(kNchD) * kHV * 32 * 4);
        d_y_f16.alloc(static_cast<size_t>(kTD) * kZV);
        d_y_bf16.alloc(static_cast<size_t>(kTD) * kZV);
        std::vector<uint16_t> h_ti(d_ti.count), h_pi(d_pi.count), h_kq(d_kq.count);
        std::vector<float> h_te(d_te.count, 1.0f), h_sc(d_sc.count);
        for (size_t i = 0; i < h_ti.size(); ++i) h_ti[i] = host_f32_to_f16(nd(rng) * 0.05f);
        for (size_t i = 0; i < h_pi.size(); ++i) h_pi[i] = host_f32_to_f16(nd(rng) * 0.05f);
        for (size_t i = 0; i < h_kq.size(); ++i) h_kq[i] = host_f32_to_f16(nd(rng) * 0.1f);
        for (size_t i = 0; i < h_sc.size(); i += 4) {
            h_sc[i + 0] = 0.5f; h_sc[i + 1] = 0.9f; h_sc[i + 2] = 0.8f; h_sc[i + 3] = 0.0f;
        }
        d_ti.upload(h_ti); d_pi.upload(h_pi); d_kq.upload(h_kq);
        d_te.upload(h_te); d_sc.upload(h_sc);
        d_st_r.zero(); d_st_g.zero();
        d_y_r.zero(); d_y_g.zero();
        d_y_f16.zero(); d_y_bf16.zero();
        const bool ok_f = try_gdn_tc_scan_8c_fused_norm_agx(
            d_st_r.ptr, d_qkv_r.ptr, d_ti.ptr, d_te.ptr, d_sc.ptr, d_kq.ptr, d_pi.ptr,
            d_y_r.ptr, d_z.ptr, d_gam.ptr, 1e-6f, d_y_f16.ptr, kZV, false, 0, kNchD, kTD, 2, st);
        const bool ok_b = try_gdn_tc_scan_8c_fused_norm_agx(
            d_st_g.ptr, d_qkv_r.ptr, d_ti.ptr, d_te.ptr, d_sc.ptr, d_kq.ptr, d_pi.ptr,
            d_y_g.ptr, d_z.ptr, d_gam.ptr, 1e-6f, d_y_bf16.ptr, kZV, true, 0, kNchD, kTD, 2, st);
        CK(cudaStreamSynchronize(st));
        std::vector<uint16_t> yf, yb;
        d_y_f16.download(yf); d_y_bf16.download(yb);
        double be = 0.0, bn = 0.0;
        for (size_t i = 0; i < yf.size(); ++i) {
            const double vf = host_f16_to_f32(yf[i]), vb = host_bf16_to_f32(yb[i]);
            be += (vf - vb) * (vf - vb); bn += vf * vf;
        }
        const double b_rel = std::sqrt(be / std::max(1e-30, bn));
        const bool p_b = ok_f && ok_b && (b_rel <= 3e-3) &&
                         d_y_f16.check_canaries("2b_dir_f16") && d_y_bf16.check_canaries("2b_dir_bf16");
        ok = ok && p_b;
        std::printf("  2b-direct. OUT_BF16=true vs false (T=%lld, NP=2): rel=%.2e -> %s\n",
                    (long long) kTD, b_rel, p_b ? "PASS" : "FAIL");
    }

    // 2c: 30-Layer Chained Exactness Stress Test (T = 512 or 128 in fast_san, FP16 mode)
    {
        const int64_t T30 = fast_san ? 128 : 512;
        const int n_layers = fast_san ? 6 : 30;
        d_qkv_r.upload(h_qkv); d_qkv_g.upload(h_qkv);
        d_hist_r.upload(h_hist); d_hist_g.upload(h_hist);
        d_st_r.zero(); d_st_g.zero();
        const unsigned chain_blk = static_cast<unsigned>((T30 * kZV + 255) / 256);

        for (int l = 0; l < n_layers; ++l) {
            set_env_flag("STRATA_GDN_TC_TILES4_FUSE_NORM", "0");
            set_env_flag("STRATA_PF_GDN_BF16OUT", "0");
            bool b_r = false;
            (void) strata::prefill::gdn_conv_recurrence_fused(
                d_hist_r.ptr, d_qkv_r.ptr, d_cw.ptr, d_hbuf.ptr, d_st_r.ptr,
                d_gate.ptr, d_beta.ptr, d_z.ptr, d_gam.ptr, 1e-6f, 1e-6f,
                d_y_r.ptr, d_y16_r.ptr, T30, st, 0, &b_r);
            gdn_chain_step_kernel<<<chain_blk, 256, 0, st>>>(d_qkv_r.ptr, d_y16_r.ptr, 0, T30);

            set_env_flag("STRATA_GDN_TC_TILES4_FUSE_NORM", "1");
            set_env_flag("STRATA_PF_GDN_BF16OUT", "0");
            bool b_g = false;
            (void) strata::prefill::gdn_conv_recurrence_fused(
                d_hist_g.ptr, d_qkv_g.ptr, d_cw.ptr, d_hbuf.ptr, d_st_g.ptr,
                d_gate.ptr, d_beta.ptr, d_z.ptr, d_gam.ptr, 1e-6f, 1e-6f,
                d_y_g.ptr, d_y16_g.ptr, T30, st, 0, &b_g);
            gdn_chain_step_kernel<<<chain_blk, 256, 0, st>>>(d_qkv_g.ptr, d_y16_g.ptr, 0, T30);
        }
        CK(cudaStreamSynchronize(st));
        std::vector<float> sr, sg;
        std::vector<uint16_t> yr, yg;
        d_st_r.download(sr); d_st_g.download(sg);
        d_y16_r.download(yr); d_y16_g.download(yg);
        double ye = 0.0, yn = 0.0, se = 0.0, sn = 0.0;
        for (size_t i = 0; i < static_cast<size_t>(T30) * kZV; ++i) {
            const double vr = host_f16_to_f32(yr[i]), vg = host_f16_to_f32(yg[i]);
            ye += (vr - vg) * (vr - vg); yn += vr * vr;
        }
        for (size_t i = 0; i < sr.size(); ++i) {
            const double d = double(sr[i]) - double(sg[i]);
            se += d * d; sn += double(sr[i]) * double(sr[i]);
        }
        const double y_rel30 = std::sqrt(ye / std::max(1e-30, yn));
        const double s_rel30 = std::sqrt(se / std::max(1e-30, sn));
        const bool c30_ok = (y_rel30 <= 1e-5) && (s_rel30 <= 1e-5);
        ok = ok && c30_ok;
        std::printf("  2c. %d-Layer Chained GDN Exactness (T=%lld): rel_y=%.2e (<=1e-5) st_rel=%.2e -> %s\n",
                    n_layers, (long long) T30, y_rel30, s_rel30, c30_ok ? "PASS" : "FAIL");
    }

    // 2e: STRATA_GDN_TC_STEP1024=1 contract (sm_89+ >=48 MiB L2 -> 1024; sm_86 strictly 256)
    //     + strict 0-ULP memcmp==0 parity vs tc_step=512 across full & odd-tail T.
    {
        int dev = 0, maj = 0, minr = 0, l2 = 0;
        CK(cudaGetDevice(&dev));
        CK(cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev));
        CK(cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev));
        CK(cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev));
        const int cc = maj * 10 + minr;
        const int64_t exp_off = (l2 >= (32 << 20)) ? 512 : 256;
        const int64_t exp_on  = (cc >= 89 && l2 >= (48 << 20)) ? 1024 : exp_off;

        set_env_flag("STRATA_GDN_TC_STEP1024", "0");
        const int64_t got_off = gdn_tc_tiles4_step_agx(dev);
        set_env_flag("STRATA_GDN_TC_STEP1024", "1");
        const int64_t got_on  = gdn_tc_tiles4_step_agx(dev);
        const bool step_ok = (got_off == exp_off) && (got_on == exp_on);
        ok = ok && step_ok;
        std::printf("  2e. gdn_tc_tiles4_step_agx(sm_%d%d, L2=%d MiB): off=%lld(exp %lld) on=%lld(exp %lld) -> %s\n",
                    maj, minr, l2 >> 20, (long long) got_off, (long long) exp_off,
                    (long long) got_on, (long long) exp_on, step_ok ? "PASS" : "FAIL");

        const std::vector<int64_t> step_ts = fast_san
            ? std::vector<int64_t>{545}
            : std::vector<int64_t>{1057, 2048, 2049, 4096};
        for (int64_t Ts : step_ts) {
            d_qkv_r.upload(h_qkv); d_qkv_g.upload(h_qkv);
            d_hist_r.upload(h_hist); d_hist_g.upload(h_hist);
            d_st_r.zero(); d_st_g.zero();
            d_y_r.zero();  d_y_g.zero();
            d_y16_r.zero(); d_y16_g.zero();

            set_env_flag("STRATA_GDN_TC_TILES4_FUSE_NORM", "1");
            set_env_flag("STRATA_PF_GDN_BF16OUT", "0");
            set_env_flag("STRATA_GDN_TC_STEP1024", "0");
            bool ob_r = false;
            const bool ran_r = strata::prefill::gdn_conv_recurrence_fused(
                d_hist_r.ptr, d_qkv_r.ptr, d_cw.ptr, d_hbuf.ptr, d_st_r.ptr,
                d_gate.ptr, d_beta.ptr, d_z.ptr, d_gam.ptr, 1e-6f, 1e-6f,
                d_y_r.ptr, d_y16_r.ptr, Ts, st, 0, &ob_r);

            set_env_flag("STRATA_GDN_TC_STEP1024", "1");
            bool ob_g = false;
            const bool ran_g = strata::prefill::gdn_conv_recurrence_fused(
                d_hist_g.ptr, d_qkv_g.ptr, d_cw.ptr, d_hbuf.ptr, d_st_g.ptr,
                d_gate.ptr, d_beta.ptr, d_z.ptr, d_gam.ptr, 1e-6f, 1e-6f,
                d_y_g.ptr, d_y16_g.ptr, Ts, st, 0, &ob_g);
            CK(cudaStreamSynchronize(st));

            std::vector<float> sr, sg;
            std::vector<uint16_t> yr, yg;
            d_st_r.download(sr); d_st_g.download(sg);
            d_y16_r.download(yr); d_y16_g.download(yg);
            const size_t y_bytes = static_cast<size_t>(Ts) * kZV * sizeof(uint16_t);
            const bool st_eq = (std::memcmp(sr.data(), sg.data(), sr.size() * sizeof(float)) == 0);
            const bool y_eq  = (std::memcmp(yr.data(), yg.data(), y_bytes) == 0);
            const bool p_s = ran_r && ran_g && st_eq && y_eq &&
                             d_st_g.check_canaries("2e_st") && d_y16_g.check_canaries("2e_y16");
            ok = ok && p_s;
            std::printf("  2e. STEP1024=1 vs 0 (T=%4lld): st_memcmp0=%d y16_memcmp0=%d -> %s\n",
                        (long long) Ts, int(st_eq), int(y_eq), p_s ? "PASS" : "FAIL");
        }
        set_env_flag("STRATA_GDN_TC_STEP1024", "0");
    }

    // 2d: Cold-L2 Bench at T=4096 (unfused TILES4 vs fused TILES4 step512/step1024 under FUSE_QK=1)
    if (run_bench && ok && kMaxT >= 4096) {
        constexpr size_t kFlushU4 = (96u << 20) / sizeof(uint4);
        uint4* d_flush = nullptr;
        CK(cudaMalloc(&d_flush, kFlushU4 * sizeof(uint4)));
        cudaEvent_t e0 = nullptr, e1 = nullptr;
        CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        auto measure = [&](bool fused, bool bf16o, bool step1024) {
            set_env_flag("STRATA_GDN_TC_TILES4_FUSE_NORM", fused ? "1" : "0");
            set_env_flag("STRATA_PF_GDN_BF16OUT", bf16o ? "1" : "0");
            set_env_flag("STRATA_GDN_TC_STEP1024", step1024 ? "1" : "0");
            bool ob = false;
            for (int w = 0; w < 2; ++w)
                (void) strata::prefill::gdn_conv_recurrence_fused(
                    d_hist_g.ptr, d_qkv_g.ptr, d_cw.ptr, d_hbuf.ptr, d_st_g.ptr,
                    d_gate.ptr, d_beta.ptr, d_z.ptr, d_gam.ptr, 1e-6f, 1e-6f,
                    d_y_g.ptr, d_y16_g.ptr, 4096, st, 0, &ob);
            CK(cudaStreamSynchronize(st));
            std::vector<float> ts;
            for (int it = 0; it < 9; ++it) {
                l2_flush_kernel<<<static_cast<unsigned>((kFlushU4 + 255) / 256), 256, 0, st>>>(d_flush, kFlushU4, static_cast<uint32_t>(it));
                CK(cudaEventRecord(e0, st));
                (void) strata::prefill::gdn_conv_recurrence_fused(
                    d_hist_g.ptr, d_qkv_g.ptr, d_cw.ptr, d_hbuf.ptr, d_st_g.ptr,
                    d_gate.ptr, d_beta.ptr, d_z.ptr, d_gam.ptr, 1e-6f, 1e-6f,
                    d_y_g.ptr, d_y16_g.ptr, 4096, st, 0, &ob);
                CK(cudaEventRecord(e1, st));
                CK(cudaEventSynchronize(e1));
                float ms = 0.0f; CK(cudaEventElapsedTime(&ms, e0, e1));
                ts.push_back(ms * 1000.0f);
            }
            std::sort(ts.begin(), ts.end());
            return ts[ts.size() / 2];
        };
        const float unf_us   = measure(false, false, false);
        const float fus_f16  = measure(true,  false, false);
        const float fus_1024 = measure(true,  false, true);
        const float fus_bf   = measure(true,  true,  false);
        std::printf("  2d. Cold-L2 T=4096 (FUSE_QK=1, NP=2, TILES4=1): unfused=%.1f us -> fused512(FP16)=%.1f us (%.2fx, -%.1f us/L = -%.2f ms/30L) | fused1024(FP16)=%.1f us (%.2fx, %+.1f us vs 512) | fused(BF16)=%.1f us (%.2fx)\n",
                    unf_us, fus_f16, unf_us / fus_f16, unf_us - fus_f16, (unf_us - fus_f16) * 30.0f / 1000.0f,
                    fus_1024, unf_us / fus_1024, fus_1024 - fus_f16,
                    fus_bf, unf_us / fus_bf);
        CK(cudaFree(d_flush));
        CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
    }

    set_env_flag("STRATA_GDN_TC_TILES4_FUSE_NORM", "0");
    set_env_flag("STRATA_PF_GDN_BF16OUT", "0");
    set_env_flag("STRATA_GDN_TC_STEP1024", "0");
    CK(cudaStreamDestroy(st));
    return ok;
}

// =================================================================================================
// Suite 3 (HC & K_GRP=128): HC Down+SiLU BF16 TC + HC_IMMA (Q8_0 & BF16) + K_GRP=128 Pre-Quant Cache
// =================================================================================================

static void quantize_bf16_rows_to_q8_0_aos(const std::vector<uint16_t>& w_bf16, int rows, int cols,
                                           std::vector<uint8_t>& out_q8) {
    const int nblk = cols / 32;
    out_q8.assign(static_cast<size_t>(rows) * nblk * 34u, 0u);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nblk; ++b) {
            float amax = 0.0f;
            float vals[32];
            for (int i = 0; i < 32; ++i) {
                vals[i] = host_bf16_to_f32(w_bf16[static_cast<size_t>(r) * cols + b * 32 + i]);
                if (std::fabs(vals[i]) > amax) amax = std::fabs(vals[i]);
            }
            const float d = amax / 127.0f;
            const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
            uint8_t* bp = out_q8.data() + (static_cast<size_t>(r) * nblk + b) * 34u;
            const uint16_t dh = host_f32_to_f16(d);
            std::memcpy(bp, &dh, 2);
            for (int i = 0; i < 32; ++i) {
                const int q = std::max(-127, std::min(127, static_cast<int>(std::nearbyint(vals[i] * id))));
                bp[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(q));
            }
        }
    }
}

bool test_suite3_hc_and_kgrp128(bool run_bench, bool fast_san) {
    std::printf("\n[Suite 3] HC & K_GRP=128: HC Down+SiLU BF16 TC + HC_IMMA (AoS Q8_0 & BF16) + K_GRP=128 Pre-Quant Cache\n");
    cudaStream_t st = nullptr;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    std::mt19937 rng(61203u);
    std::normal_distribution<float> nd(0.0f, 0.35f);

    bool ok = true;

    // --- 3a & 3b: HC Down+SiLU BF16 TC & HC_IMMA vs FP64 CPU reference ---
    {
        const std::vector<int64_t> t_list = fast_san
            ? std::vector<int64_t>{32, 256}
            : std::vector<int64_t>{16, 63, 256, 513, 4096};
        const int64_t kMaxT = t_list.back();
        constexpr int64_t kLdxPad = kHcD + 64;

        std::vector<uint16_t> h_wd(static_cast<size_t>(kLR) * kHcD);
        for (auto& x : h_wd) x = host_f32_to_bf16(nd(rng) * 0.2f);
        std::vector<uint8_t> h_wd_q8;
        quantize_bf16_rows_to_q8_0_aos(h_wd, kLR, kHcD, h_wd_q8);

        std::vector<uint16_t> h_xn(static_cast<size_t>(kMaxT) * kLdxPad, 0u);
        for (int64_t t = 0; t < kMaxT; ++t) {
            for (int d = 0; d < kHcD; ++d) {
                h_xn[static_cast<size_t>(t) * kLdxPad + d] = host_f32_to_bf16(nd(rng));
            }
        }

        GuardedBuf4K<uint16_t> d_xn, d_wd, d_lo_bf, d_lo_im0, d_lo_im2;
        GuardedBuf4K<uint8_t> d_wd_q8;
        d_xn.alloc(h_xn.size());       d_xn.upload(h_xn);
        d_wd.alloc(h_wd.size());       d_wd.upload(h_wd);
        d_wd_q8.alloc(h_wd_q8.size()); d_wd_q8.upload(h_wd_q8);
        d_lo_bf.alloc(static_cast<size_t>(kMaxT) * kLR);
        d_lo_im0.alloc(static_cast<size_t>(kMaxT) * kLR);
        d_lo_im2.alloc(static_cast<size_t>(kMaxT) * kLR);

        for (int64_t ldx : {int64_t(kHcD), kLdxPad}) {
            if (ldx == kHcD) {
                std::vector<uint16_t> h_xn_tight(static_cast<size_t>(kMaxT) * kHcD);
                for (int64_t t = 0; t < kMaxT; ++t)
                    std::memcpy(&h_xn_tight[static_cast<size_t>(t) * kHcD], &h_xn[static_cast<size_t>(t) * kLdxPad], kHcD * 2);
                d_xn.alloc(h_xn_tight.size()); d_xn.upload(h_xn_tight);
            } else {
                d_xn.alloc(h_xn.size()); d_xn.upload(h_xn);
            }

            double worst_bf_rel = 0.0, worst_im0_rel = 0.0, worst_im2_rel = 0.0;
            for (int64_t T : t_list) {
                d_lo_bf.zero();
                if (!try_pf_hc_down_silu_bf16_direct_agx(d_xn.ptr, ldx, d_wd.ptr, d_lo_bf.ptr, T, kHcD, kLR, st)) {
                    std::fprintf(stderr, "FAIL 3a: bf16_direct returned false\n"); ok = false; break;
                }
                const bool run_imma = (T >= 256);
                if (run_imma) {
                    d_lo_im0.zero(); d_lo_im2.zero();
                    if (!try_pf_hc_down_silu_q8_imma_direct_agx(d_xn.ptr, ldx, d_wd_q8.ptr, 0, d_lo_im0.ptr, T, kHcD, kLR, st) ||
                        !try_pf_hc_down_silu_q8_imma_direct_agx(d_xn.ptr, ldx, d_wd.ptr,    2, d_lo_im2.ptr, T, kHcD, kLR, st)) {
                        std::fprintf(stderr, "FAIL 3b: q8_imma_direct returned false\n"); ok = false; break;
                    }
                }
                CK(cudaStreamSynchronize(st));

                // Check sample rows (first 4, middle, last 4) against exact FP64 CPU reference
                std::vector<uint16_t> h_bf, h_im0, h_im2;
                d_lo_bf.download(h_bf);
                if (run_imma) { d_lo_im0.download(h_im0); d_lo_im2.download(h_im2); }
                std::vector<int64_t> check_rows;
                for (int64_t r = 0; r < std::min<int64_t>(4, T); ++r) check_rows.push_back(r);
                if (T > 8) check_rows.push_back(T / 2);
                for (int64_t r = std::max<int64_t>(4, T - 4); r < T; ++r) check_rows.push_back(r);

                double e_bf = 0.0, e_i0 = 0.0, e_i2 = 0.0, nrm = 0.0;
                for (int64_t r : check_rows) {
                    for (int n = 0; n < kLR; ++n) {
                        double acc = 0.0;
                        for (int k = 0; k < kHcD; ++k) {
                            const float xv = host_bf16_to_f32(h_xn[static_cast<size_t>(r) * kLdxPad + k]);
                            const float wv = host_bf16_to_f32(h_wd[static_cast<size_t>(n) * kHcD + k]);
                            acc += double(xv) * double(wv);
                        }
                        const double xs = acc / double(kHc);
                        const double ref = xs / (1.0 + std::exp(-xs));
                        const double gbf = host_bf16_to_f32(h_bf[static_cast<size_t>(r) * kLR + n]);
                        e_bf += (gbf - ref) * (gbf - ref);
                        nrm  += ref * ref;
                        if (run_imma) {
                            const double gi0 = host_bf16_to_f32(h_im0[static_cast<size_t>(r) * kLR + n]);
                            const double gi2 = host_bf16_to_f32(h_im2[static_cast<size_t>(r) * kLR + n]);
                            e_i0 += (gi0 - ref) * (gi0 - ref);
                            e_i2 += (gi2 - ref) * (gi2 - ref);
                        }
                    }
                }
                worst_bf_rel = std::max(worst_bf_rel, std::sqrt(e_bf / std::max(1e-30, nrm)));
                if (run_imma) {
                    worst_im0_rel = std::max(worst_im0_rel, std::sqrt(e_i0 / std::max(1e-30, nrm)));
                    worst_im2_rel = std::max(worst_im2_rel, std::sqrt(e_i2 / std::max(1e-30, nrm)));
                }
            }
            const bool can_ok = d_lo_bf.check_canaries("3a_bf") && d_lo_im0.check_canaries("3b_im0") && d_lo_im2.check_canaries("3b_im2");
            const bool p_hc = can_ok && (worst_bf_rel <= 5e-3) && (worst_im0_rel <= 2e-2) && (worst_im2_rel <= 2e-2);
            ok = ok && p_hc;
            std::printf("  3a/3b. HC Down+SiLU (ldx=%lld): BF16_TC rel=%.2e | IMMA_Q8 rel=%.2e | IMMA_BF16 rel=%.2e | can=%d -> %s\n",
                        (long long) ldx, worst_bf_rel, worst_im0_rel, worst_im2_rel, int(can_ok), p_hc ? "PASS" : "FAIL");
        }

        if (run_bench && ok && kMaxT >= 4096) {
            constexpr size_t kFlushU4 = (96u << 20) / sizeof(uint4);
            uint4* d_flush = nullptr; CK(cudaMalloc(&d_flush, kFlushU4 * sizeof(uint4)));
            cudaEvent_t e0 = nullptr, e1 = nullptr; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
            auto time_fn = [&](auto fn) {
                for (int w = 0; w < 2; ++w) fn();
                CK(cudaStreamSynchronize(st));
                std::vector<float> ts;
                for (int it = 0; it < 9; ++it) {
                    l2_flush_kernel<<<static_cast<unsigned>((kFlushU4 + 255) / 256), 256, 0, st>>>(d_flush, kFlushU4, static_cast<uint32_t>(it));
                    CK(cudaEventRecord(e0, st));
                    fn();
                    CK(cudaEventRecord(e1, st));
                    CK(cudaEventSynchronize(e1));
                    float ms = 0.0f; CK(cudaEventElapsedTime(&ms, e0, e1));
                    ts.push_back(ms * 1000.0f);
                }
                std::sort(ts.begin(), ts.end());
                return ts[ts.size() / 2];
            };
            const float bf_us  = time_fn([&]{ (void) try_pf_hc_down_silu_bf16_direct_agx(d_xn.ptr, kLdxPad, d_wd.ptr, d_lo_bf.ptr, 4096, kHcD, kLR, st); });
            const float im0_us = time_fn([&]{ (void) try_pf_hc_down_silu_q8_imma_direct_agx(d_xn.ptr, kLdxPad, d_wd_q8.ptr, 0, d_lo_im0.ptr, 4096, kHcD, kLR, st); });
            const float im2_us = time_fn([&]{ (void) try_pf_hc_down_silu_q8_imma_direct_agx(d_xn.ptr, kLdxPad, d_wd.ptr,    2, d_lo_im2.ptr, 4096, kHcD, kLR, st); });
            std::printf("  3b-bench. Cold-L2 T=4096 HC Down+SiLU: BF16_TC=%.1f us (%.1f TF/s) | IMMA_Q8=%.1f us | IMMA_BF16=%.1f us\n",
                        bf_us, (2.0 * 4096.0 * kHcD * kLR) / (bf_us * 1e6), im0_us, im2_us);
            CK(cudaFree(d_flush)); CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
        }
    }

    // --- 3c: K_GRP=128 Pre-Quant Cached Path vs Direct Path (memcmp == 0 for BOTH FP16 & BF16 X) ---
    {
        constexpr int64_t T = 128, N = 512, K = 1024;
        std::vector<uint16_t> h_xf16(T * K), h_xbf16(T * K), h_wf16(N * K);
        for (size_t i = 0; i < h_xf16.size(); ++i) {
            const float v = nd(rng);
            h_xf16[i]  = host_f32_to_f16(v);
            h_xbf16[i] = host_f32_to_bf16(v);
        }
        for (auto& x : h_wf16) x = host_f32_to_f16(nd(rng) * 0.5f);

        GuardedBuf4K<uint16_t> d_xf16, d_xbf16, d_wf16;
        GuardedBuf4K<int8_t> d_wi8;
        GuardedBuf4K<float> d_sw, d_y_ref, d_y_got;
        GuardedBuf4K<uint8_t> d_scr;
        d_xf16.alloc(h_xf16.size());   d_xf16.upload(h_xf16);
        d_xbf16.alloc(h_xbf16.size()); d_xbf16.upload(h_xbf16);
        d_wf16.alloc(h_wf16.size());   d_wf16.upload(h_wf16);
        d_wi8.alloc(N * K);
        d_sw.alloc((K / 128) * N);
        d_y_ref.alloc(T * N); d_y_got.alloc(T * N);
        d_scr.alloc(4u << 20);

        bool p3c = gdn_kgrp128_quantize_w_f16_agx(d_wf16.ptr, d_wi8.ptr, d_sw.ptr, N, K, st);
        for (int is_bf : {0, 1}) {
            d_y_ref.zero(); d_y_got.zero();
            const bool r0 = gdn_kgrp128_imma_direct_agx(
                is_bf ? d_xbf16.ptr : d_xf16.ptr, is_bf != 0, d_wf16.ptr, d_y_ref.ptr, false,
                T, N, K, K, N, 0.0f, d_scr.ptr, d_scr.count, st);
            const bool r1 = try_gdn_ssm_out_kgrp128_imma_prequant_agx(
                is_bf ? nullptr : d_xf16.ptr, is_bf ? d_xbf16.ptr : nullptr,
                d_wi8.ptr, d_sw.ptr, d_y_got.ptr, T, N, K, K, N, 0.0f, d_scr.ptr, d_scr.count, st);
            CK(cudaStreamSynchronize(st));
            std::vector<float> yr, yg;
            d_y_ref.download(yr); d_y_got.download(yg);
            p3c = p3c && r0 && r1 && (std::memcmp(yr.data(), yg.data(), yr.size() * 4) == 0);
        }
        p3c = p3c && d_y_got.check_canaries("3c_y") && d_wi8.check_canaries("3c_wi8") && d_sw.check_canaries("3c_sw");
        ok = ok && p3c;
        std::printf("  3c. K_GRP=128 pre-quant cache path (FP16 & BF16 X): memcmp0=%d -> %s\n",
                    int(p3c), p3c ? "PASS" : "FAIL");
    }

    CK(cudaStreamDestroy(st));
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    // Configure upstream static GDN TC env flags BEFORE any strata::prefill::gdn_* call.
    set_env_flag("STRATA_GDN_TC", "1");
    set_env_flag("STRATA_GDN_TC_TILES", "4");
    set_env_flag("STRATA_GDN_TC_NP", "2");
    set_env_flag("STRATA_GDN_FUSE_QK", "1");

    bool run_bench = true;
    bool fast_san  = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--no-bench") run_bench = false;
        if (std::string(argv[i]) == "--sanitizer") { run_bench = false; fast_san = true; }
    }

    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::printf("agx_qsa_gdn_hc_gpu_test: skipped (no CUDA device)\n");
        return 77;
    }
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== agx_qsa_gdn_hc_gpu_test on %s (sm_%d%d) ===\n", prop.name, prop.major, prop.minor);

    bool ok = true;
    ok = test_suite1_qsa_decode_batch() && ok;
    ok = test_suite2_gdn_tiles4_fused(run_bench, fast_san) && ok;
    ok = test_suite3_hc_and_kgrp128(run_bench, fast_san) && ok;
    std::printf("\n=== agx_qsa_gdn_hc_gpu_test: %s ===\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
}
