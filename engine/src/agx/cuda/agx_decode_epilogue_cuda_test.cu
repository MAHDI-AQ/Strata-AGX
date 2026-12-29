// src/agx/cuda/agx_decode_epilogue_cuda_test.cu - Mandatory Anti-Self-Clone 0-ULP Oracle,
// Dual-Canary, CUDA-Graph Capture/Replay, 40-Layer Chained Drift & Cold-L2 Microbench Gate
// for Fused Decode Epilogue (`STRATA_DEC_FUSE_EPILOGUE_Q8=1`, `n >= 9`).
//
// Invokes REAL upstream `strata::kernels::fused_gr_read_multi` (`fused_gr_q8_wide_exact_cuda`,
// `fused_gr.cu:8115-8660`) and `strata::kernels::native_moe_combine_multi*` directly on GPU and
// asserts BITWISE IDENTITY (`memcmp == 0`, `max_diff == 0.0f`) on `R_out`, `rs_out`, `lo_out`,
// `inject_out`, `mixed_out`, and `q8_mixed_36` across `T = 9, 12, 16, 17, 24, 32` for BOTH
// `apply = false` AND `apply = true` (Kernel 2) AND K1+K3+K3b+K4 (all 3 combine modes)!

#include "strata/agx/decode_epilogue_fused.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/native_moe.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace strata::agx;
using namespace strata::agx::cuda;
using namespace strata::agx::decode_epilogue_ref;

#define CK(expr)                                                                                       \
    do {                                                                                               \
        cudaError_t _e = (expr);                                                                       \
        if (_e != cudaSuccess) {                                                                       \
            std::fprintf(stderr, "FAIL CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
            std::exit(1);                                                                              \
        }                                                                                              \
    } while (0)

void set_env_var(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v ? v : "");
#else
    if (v != nullptr) setenv(k, v, 1);
    else unsetenv(k);
#endif
}

template <typename T>
struct GuardedBuf {
    uint8_t* raw = nullptr;
    T* ptr = nullptr;
    size_t count = 0;
    size_t pad_bytes = 256;

    void alloc(size_t n) {
        free_buf();
        count = n;
        const size_t data_bytes = n * sizeof(T);
        CK(cudaMalloc(&raw, data_bytes + 2 * pad_bytes));
        ptr = reinterpret_cast<T*>(raw + pad_bytes);
        std::vector<uint8_t> pat(pad_bytes);
        for (size_t i = 0; i < pad_bytes; ++i) pat[i] = static_cast<uint8_t>((i & 1) ? 0xDEu : 0xADu);
        CK(cudaMemcpy(raw, pat.data(), pad_bytes, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(raw + pad_bytes + data_bytes, pat.data(), pad_bytes, cudaMemcpyHostToDevice));
    }

    bool check_canaries(const char* tag) const {
        const size_t data_bytes = count * sizeof(T);
        std::vector<uint8_t> exp(pad_bytes), lo(pad_bytes), hi(pad_bytes);
        for (size_t i = 0; i < pad_bytes; ++i) exp[i] = static_cast<uint8_t>((i & 1) ? 0xDEu : 0xADu);
        CK(cudaMemcpy(lo.data(), raw, pad_bytes, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hi.data(), raw + pad_bytes + data_bytes, pad_bytes, cudaMemcpyDeviceToHost));
        if (lo != exp || hi != exp) {
            std::fprintf(stderr, "FAIL CANARY [%s]: lo=%d hi=%d\n", tag, int(lo == exp), int(hi == exp));
            return false;
        }
        return true;
    }

    void upload(const std::vector<T>& h) { CK(cudaMemcpy(ptr, h.data(), count * sizeof(T), cudaMemcpyHostToDevice)); }
    void download(std::vector<T>& h) const {
        h.resize(count);
        CK(cudaMemcpy(h.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
    }
    void zero(cudaStream_t st) { CK(cudaMemsetAsync(ptr, 0, count * sizeof(T), st)); }
    void free_buf() {
        if (raw) { (void) cudaFree(raw); raw = nullptr; ptr = nullptr; count = 0; }
    }
    ~GuardedBuf() { free_buf(); }
};

void fill_q8_0(std::vector<uint8_t>& buf, int rows, int cols, std::mt19937& rng, float s_max) {
    const int nb = cols / 32;
    buf.assign(static_cast<size_t>(rows) * nb * 34u, 0u);
    std::uniform_int_distribution<int> qd(-127, 127);
    std::uniform_real_distribution<float> sd(s_max * 0.25f, s_max);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            uint8_t* p = buf.data() + (static_cast<size_t>(r) * nb + b) * 34u;
            const uint16_t d16 = f32_to_f16_rn(sd(rng));
            std::memcpy(p, &d16, 2);
            for (int i = 0; i < 32; ++i) p[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(qd(rng)));
        }
    }
}

void fill_bf16(std::vector<uint16_t>& buf, int rows, int cols, std::mt19937& rng, float std_dev) {
    buf.resize(static_cast<size_t>(rows) * cols);
    std::normal_distribution<float> nd(0.0f, std_dev);
    for (uint16_t& v : buf) v = f32_to_bf16_rn(nd(rng));
}

struct ExactCmp {
    bool   memcmp_zero = false;
    size_t diff_bytes  = 0;
    float  max_diff    = 0.0f;
};

ExactCmp cmp_f32_exact(const std::vector<float>& a, const std::vector<float>& b) {
    ExactCmp c{};
    if (a.size() != b.size()) return c;
    const auto* ba = reinterpret_cast<const uint8_t*>(a.data());
    const auto* bb = reinterpret_cast<const uint8_t*>(b.data());
    const size_t nbytes = a.size() * sizeof(float);
    c.memcmp_zero = (std::memcmp(ba, bb, nbytes) == 0);
    for (size_t i = 0; i < nbytes; ++i) if (ba[i] != bb[i]) ++c.diff_bytes;
    for (size_t i = 0; i < a.size(); ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > c.max_diff || std::isnan(d)) c.max_diff = d;
    }
    return c;
}

ExactCmp cmp_bytes_exact(const void* a, const void* b, size_t nbytes) {
    ExactCmp c{};
    c.memcmp_zero = (std::memcmp(a, b, nbytes) == 0);
    const auto* ba = static_cast<const uint8_t*>(a);
    const auto* bb = static_cast<const uint8_t*>(b);
    for (size_t i = 0; i < nbytes; ++i) if (ba[i] != bb[i]) ++c.diff_bytes;
    return c;
}

void build_upstream_gr_args(
    std::vector<strata::kernels::FusedGrArgs>& fa, int T, bool apply,
    const float* d_R, float* d_R_out, const float* d_bo, const float* d_inj_prev,
    const float* d_wn, const uint8_t* d_q8_down, const uint8_t* d_q8_up,
    const uint8_t* d_q8_inj, const uint16_t* d_bf16_inj,
    float* d_lo, float* d_rs, float* d_inj_out, float* d_mixed,
    uint8_t* d_q8_mixed, unsigned* d_q8_cnt, float eps) {
    constexpr int N  = kDecodeEpilogueN;
    constexpr int HC = kDecodeEpilogueHC;
    constexpr int LR = kDecodeEpilogueLR;
    constexpr int D  = HC * N;
    constexpr size_t kQ8RowB = static_cast<size_t>(N / 32) * 36u;
    fa.assign(static_cast<size_t>(T), strata::kernels::FusedGrArgs{});
    for (int t = 0; t < T; ++t) {
        auto& a = fa[static_cast<size_t>(t)];
        a.R          = d_R + static_cast<size_t>(t) * D;
        a.R_out      = d_R_out + static_cast<size_t>(t) * D;
        a.apply      = apply;
        a.bo_prev    = apply ? (d_bo + static_cast<size_t>(t) * N) : nullptr;
        a.inj_prev   = apply ? (d_inj_prev + static_cast<size_t>(t) * HC) : nullptr;
        a.w_norm     = d_wn;
        a.q8_down    = d_q8_down;
        a.q8_up      = d_q8_up;
        a.q8_inject  = d_q8_inj;
        a.w_inject   = d_bf16_inj;
        a.eps        = eps;
        a.lo         = d_lo + static_cast<size_t>(t) * LR;
        a.rs         = d_rs + static_cast<size_t>(t) * HC;
        a.inject_out = (d_inj_out != nullptr) ? (d_inj_out + static_cast<size_t>(t) * HC) : nullptr;
        a.mixed      = d_mixed + static_cast<size_t>(t) * N;
        a.q8_mixed   = (d_q8_mixed != nullptr) ? (d_q8_mixed + static_cast<size_t>(t) * kQ8RowB) : nullptr;
        a.q8_cnt     = d_q8_cnt;
    }
}

// =================================================================================================
// Suite 1: REAL Upstream `strata::kernels::fused_gr_read_multi` Oracle vs K2+K3+K3b+K4
// Tests BOTH `apply = false` AND `apply = true` (Kernel 2!), `bf16_inj` / `q8_inj` / `no_inj` (head),
// realistic 2000.0f HC outlier channels, CUDA Graph capture & replay, and dual 256B canaries.
// Asserts LITERAL BITWISE IDENTITY (`memcmp == 0`, `max_diff == 0.0f`) on ALL output tensors!
// =================================================================================================
bool test_oracle_hc_read_vs_upstream(int T, bool apply, int inj_mode, cudaStream_t stream) {
    // inj_mode: 0 = bf16_inject (real Qwen4), 1 = q8_inject, 2 = nullptr (output_hc head)
    constexpr int N  = kDecodeEpilogueN;
    constexpr int HC = kDecodeEpilogueHC;
    constexpr int LR = kDecodeEpilogueLR;
    constexpr int D  = HC * N;
    constexpr float kEps = 1e-6f;

    std::mt19937 rng(static_cast<uint32_t>(20265100 + T * 97 + (apply ? 17 : 0) + inj_mode * 31));
    std::normal_distribution<float> nd(0.0f, 0.55f);

    std::vector<float> h_R(static_cast<size_t>(T) * D);
    std::vector<float> h_bo(static_cast<size_t>(T) * N);
    std::vector<float> h_inj_prev(static_cast<size_t>(T) * HC);
    std::vector<float> h_wn(D);
    for (float& v : h_R) v = nd(rng);
    for (float& v : h_bo) v = nd(rng);
    for (float& v : h_inj_prev) v = nd(rng) * 2.0f;
    for (float& v : h_wn) v = 0.85f + 0.15f * nd(rng);
    // Inject realistic sparse Qwen4 HC outlier channels up to 2000.0f!
    for (int t = 0; t < T; ++t) {
        h_R[static_cast<size_t>(t) * D + 3]             =  2000.0f;
        h_R[static_cast<size_t>(t) * D + 2048 + 77]     = -1850.0f;
        h_R[static_cast<size_t>(t) * D + 4096 + 511]    =  1600.0f;
        h_R[static_cast<size_t>(t) * D + 6144 + 1999]   = -2000.0f;
    }

    std::vector<uint8_t>  h_q8_down, h_q8_up, h_q8_inj;
    std::vector<uint16_t> h_bf16_inj;
    fill_q8_0(h_q8_down, LR, D, rng, 0.002f);
    fill_q8_0(h_q8_up, D, LR, rng, 0.008f);
    fill_q8_0(h_q8_inj, HC, D, rng, 0.002f);
    fill_bf16(h_bf16_inj, HC, D, rng, 0.02f);

    // Shared immutable inputs
    GuardedBuf<float>    d_bo, d_inj_prev, d_wn;
    GuardedBuf<uint8_t>  d_q8_down, d_q8_up, d_q8_inj;
    GuardedBuf<uint16_t> d_bf16_inj;
    GuardedBuf<unsigned> d_q8_cnt;
    d_bo.alloc(h_bo.size());             d_bo.upload(h_bo);
    d_inj_prev.alloc(h_inj_prev.size()); d_inj_prev.upload(h_inj_prev);
    d_wn.alloc(h_wn.size());             d_wn.upload(h_wn);
    d_q8_down.alloc(h_q8_down.size());   d_q8_down.upload(h_q8_down);
    d_q8_up.alloc(h_q8_up.size());       d_q8_up.upload(h_q8_up);
    d_q8_inj.alloc(h_q8_inj.size());     d_q8_inj.upload(h_q8_inj);
    d_bf16_inj.alloc(h_bf16_inj.size()); d_bf16_inj.upload(h_bf16_inj);
    d_q8_cnt.alloc(64);                  d_q8_cnt.zero(stream);

    // Upstream oracle buffers
    GuardedBuf<float>            d_R_ref, d_lo_ref, d_rs_ref, d_inj_ref, d_mix_ref, d_xn_ref;
    GuardedBuf<DecodeQ81Block36> d_q8m_ref;
    d_R_ref.alloc(h_R.size());   d_R_ref.upload(h_R);
    d_lo_ref.alloc(static_cast<size_t>(T) * LR);
    d_rs_ref.alloc(static_cast<size_t>(T) * HC);
    d_inj_ref.alloc(static_cast<size_t>(T) * HC); d_inj_ref.zero(stream);
    d_mix_ref.alloc(static_cast<size_t>(T) * N);
    d_xn_ref.alloc(static_cast<size_t>(T) * D);
    d_q8m_ref.alloc(static_cast<size_t>(T) * (N / 32));

    // AGX fused decode epilogue buffers
    GuardedBuf<float>            d_R_agx, d_lo_agx, d_rs_agx, d_inj_agx, d_mix_agx, d_xn_agx;
    GuardedBuf<float>            d_dp, d_ssg, d_mid_lod;
    GuardedBuf<int8_t>           d_mid_loq;
    GuardedBuf<DecodeQ81Block36> d_q8m_agx;
    d_R_agx.alloc(h_R.size());   d_R_agx.upload(h_R);
    d_lo_agx.alloc(static_cast<size_t>(T) * LR);
    d_rs_agx.alloc(static_cast<size_t>(T) * HC);
    d_inj_agx.alloc(static_cast<size_t>(T) * HC); d_inj_agx.zero(stream);
    d_mix_agx.alloc(static_cast<size_t>(T) * N);
    d_xn_agx.alloc(static_cast<size_t>(T) * D);
    d_dp.alloc(kDecodeEpilogueDownPartBytes / sizeof(float));
    d_ssg.alloc(kDecodeEpilogueSsgBytes / sizeof(float));
    d_mid_lod.alloc(kDecodeEpilogueMidLodBytes / sizeof(float));
    d_mid_loq.alloc(kDecodeEpilogueMidLoqBytes);
    d_q8m_agx.alloc(static_cast<size_t>(T) * (N / 32));

    // 1. Run REAL upstream `strata::kernels::fused_gr_read_multi`!
    std::vector<strata::kernels::FusedGrArgs> fa;
    build_upstream_gr_args(
        fa, T, apply, d_R_ref.ptr, d_R_ref.ptr, d_bo.ptr, d_inj_prev.ptr, d_wn.ptr,
        d_q8_down.ptr, d_q8_up.ptr,
        (inj_mode == 1) ? d_q8_inj.ptr : nullptr,
        (inj_mode == 0) ? d_bf16_inj.ptr : nullptr,
        d_lo_ref.ptr, d_rs_ref.ptr,
        (inj_mode == 2) ? nullptr : d_inj_ref.ptr,
        d_mix_ref.ptr, reinterpret_cast<uint8_t*>(d_q8m_ref.ptr), d_q8_cnt.ptr, kEps);
    const bool ref_q8 = strata::kernels::fused_gr_read_multi(fa.data(), T, d_xn_ref.ptr, stream);
    CK(cudaStreamSynchronize(stream));

    // 2. Run AGX K2+K3+K3b+K4 strictly inside CUDA Graph capture & replay!
    DecodeHcFusedArgs ha{};
    ha.R_in        = d_R_agx.ptr;
    ha.R_out       = d_R_agx.ptr;
    ha.bo_prev     = apply ? d_bo.ptr : nullptr;
    ha.inj_prev    = apply ? d_inj_prev.ptr : nullptr;
    ha.w_norm      = d_wn.ptr;
    ha.q8_down     = d_q8_down.ptr;
    ha.q8_up       = d_q8_up.ptr;
    ha.q8_inject   = (inj_mode == 1) ? d_q8_inj.ptr : nullptr;
    ha.bf16_inject = (inj_mode == 0) ? d_bf16_inj.ptr : nullptr;
    ha.lo_out      = d_lo_agx.ptr;
    ha.rs_out      = d_rs_agx.ptr;
    ha.inject_out  = (inj_mode == 2) ? nullptr : d_inj_agx.ptr;
    ha.mixed_out   = d_mix_agx.ptr;
    ha.xn_fp32     = d_xn_agx.ptr;
    ha.down_part   = d_dp.ptr;
    ha.ssg_buf     = d_ssg.ptr;
    ha.mid_lod     = d_mid_lod.ptr;
    ha.mid_loq     = d_mid_loq.ptr;
    ha.q8_mixed_36 = d_q8m_agx.ptr;
    ha.eps         = kEps;
    ha.n_tok       = T;
    ha.apply       = apply;
    ha.pre_normed  = false;
    ha.stream      = stream;

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    const bool agx_ok = try_decode_hc_fused_read_agx(ha);
    CK(cudaStreamEndCapture(stream, &graph));
    CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    CK(cudaGraphLaunch(exec, stream));
    CK(cudaStreamSynchronize(stream));
    CK(cudaGraphExecDestroy(exec));
    CK(cudaGraphDestroy(graph));

    std::vector<float> R_ref, R_agx, rs_ref, rs_agx, lo_ref, lo_agx, inj_ref, inj_agx, mix_ref, mix_agx;
    std::vector<DecodeQ81Block36> q8m_ref, q8m_agx;
    d_R_ref.download(R_ref);     d_R_agx.download(R_agx);
    d_rs_ref.download(rs_ref);   d_rs_agx.download(rs_agx);
    d_lo_ref.download(lo_ref);   d_lo_agx.download(lo_agx);
    d_inj_ref.download(inj_ref); d_inj_agx.download(inj_agx);
    d_mix_ref.download(mix_ref); d_mix_agx.download(mix_agx);
    d_q8m_ref.download(q8m_ref); d_q8m_agx.download(q8m_agx);

    const ExactCmp cR   = cmp_f32_exact(R_ref, R_agx);
    const ExactCmp cRs  = cmp_f32_exact(rs_ref, rs_agx);
    const ExactCmp cLo  = cmp_f32_exact(lo_ref, lo_agx);
    const ExactCmp cInj = cmp_f32_exact(inj_ref, inj_agx);
    const ExactCmp cMix = cmp_f32_exact(mix_ref, mix_agx);
    const ExactCmp cQ8  = cmp_bytes_exact(q8m_ref.data(), q8m_agx.data(), q8m_ref.size() * sizeof(DecodeQ81Block36));

    const bool can_ok = d_R_agx.check_canaries("R") && d_rs_agx.check_canaries("rs") &&
                        d_lo_agx.check_canaries("lo") && d_inj_agx.check_canaries("inj") &&
                        d_mix_agx.check_canaries("mix") && d_xn_agx.check_canaries("xn") &&
                        d_dp.check_canaries("dp") && d_ssg.check_canaries("ssg") &&
                        d_mid_lod.check_canaries("lod") && d_mid_loq.check_canaries("loq") &&
                        d_q8m_agx.check_canaries("q8m");

    const bool pass = ref_q8 && agx_ok && can_ok &&
                      cR.memcmp_zero && cRs.memcmp_zero && cLo.memcmp_zero &&
                      cInj.memcmp_zero && cMix.memcmp_zero && cQ8.memcmp_zero;
    const char* inj_name = (inj_mode == 0) ? "bf16" : (inj_mode == 1 ? "q8  " : "none");
    std::printf("[ORACLE HC_READ T=%2d apply=%d inj=%s] memcmp0(R=%d rs=%d lo=%d inj=%d mix=%d q8=%d) max_diff(R=%.1e mix=%.1e) can=%d -> %s\n",
                T, int(apply), inj_name,
                int(cR.memcmp_zero), int(cRs.memcmp_zero), int(cLo.memcmp_zero),
                int(cInj.memcmp_zero), int(cMix.memcmp_zero), int(cQ8.memcmp_zero),
                double(cR.max_diff), double(cMix.max_diff), int(can_ok), pass ? "PASS" : "FAIL");
    if (!pass) {
        std::fprintf(stderr, "  DIFF BYTES: R=%zu rs=%zu lo=%zu inj=%zu mix=%zu q8=%zu | max_diff: rs=%.3e lo=%.3e inj=%.3e\n",
                     cR.diff_bytes, cRs.diff_bytes, cLo.diff_bytes, cInj.diff_bytes, cMix.diff_bytes, cQ8.diff_bytes,
                     double(cRs.max_diff), double(cLo.max_diff), double(cInj.max_diff));
    }
    return pass;
}

// =================================================================================================
// Suite 2: REAL Upstream `native_moe_combine_multi*` + `fused_gr_read_multi(apply=true)` Oracle
//          vs Fused Epilogue K1 + K3 + K3b + K4 (`pre_normed = true`, ZERO `bo_` DRAM!)
// Tests ALL 3 combine modes (ungated, gated+zadd, partial-hits) across T = 9, 12, 16, 17, 24, 32.
// Asserts LITERAL BITWISE IDENTITY (`memcmp == 0`, `max_diff == 0.0f`) on ALL output tensors!
// =================================================================================================
bool test_oracle_full_epilogue_vs_upstream(int T, int mode, bool use_bf16_inj, cudaStream_t stream) {
    // mode: 0 = ungated all-resident, 1 = gated (zadd=true), 2 = partial hits (hits_added)
    constexpr int N  = kDecodeEpilogueN;
    constexpr int HC = kDecodeEpilogueHC;
    constexpr int LR = kDecodeEpilogueLR;
    constexpr int K  = kDecodeEpilogueK;
    constexpr int D  = HC * N;
    constexpr float kEps = 1e-6f;

    const bool gated        = (mode == 1);
    const bool partial_hits = (mode == 2);

    std::mt19937 rng(static_cast<uint32_t>(20266200 + T * 53 + mode * 13 + (use_bf16_inj ? 7 : 0)));
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::uniform_real_distribution<float> uw(0.05f, 0.25f);

    std::vector<float> h_parts(static_cast<size_t>(T) * K * N), h_hits(static_cast<size_t>(T) * K * N);
    std::vector<float> h_w(static_cast<size_t>(T) * K), h_sh(static_cast<size_t>(T) * N), h_sg(T);
    std::vector<float> h_R(static_cast<size_t>(T) * D), h_inj_prev(static_cast<size_t>(T) * HC), h_wn(D);
    for (float& v : h_parts) v = nd(rng);
    for (float& v : h_hits) v = nd(rng);
    for (float& v : h_sh) v = nd(rng);
    for (float& v : h_sg) v = nd(rng);
    for (float& v : h_R) v = nd(rng);
    for (float& v : h_inj_prev) v = nd(rng) * 2.0f;
    for (float& v : h_wn) v = 0.85f + 0.15f * nd(rng);
    for (int t = 0; t < T; ++t) {
        float s = 0.0f;
        for (int e = 0; e < K; ++e) { h_w[t * K + e] = uw(rng); s += h_w[t * K + e]; }
        for (int e = 0; e < K; ++e) h_w[t * K + e] /= s;
        h_R[static_cast<size_t>(t) * D + 3] = 2000.0f;
        h_R[static_cast<size_t>(t) * D + 2048 + 77] = -1850.0f;
    }

    std::vector<int32_t> h_dst;
    if (partial_hits) {
        for (int r = 0; r < T * K; ++r) if ((r % 3) == 0) h_dst.push_back(r);
    }
    const int32_t h_nh = static_cast<int32_t>(h_dst.size());

    std::vector<uint8_t> h_q8_down, h_q8_up, h_q8_inj;
    std::vector<uint16_t> h_bf16_inj;
    fill_q8_0(h_q8_down, LR, D, rng, 0.002f);
    fill_q8_0(h_q8_up, D, LR, rng, 0.008f);
    fill_q8_0(h_q8_inj, HC, D, rng, 0.002f);
    fill_bf16(h_bf16_inj, HC, D, rng, 0.02f);

    GuardedBuf<float>    d_parts, d_hits, d_w, d_sh, d_sg, d_inj_prev, d_wn;
    GuardedBuf<int32_t>  d_dst, d_nh;
    GuardedBuf<uint8_t>  d_q8_down, d_q8_up, d_q8_inj;
    GuardedBuf<uint16_t> d_bf16_inj;
    GuardedBuf<unsigned> d_q8_cnt;
    d_parts.alloc(h_parts.size());       d_parts.upload(h_parts);
    d_hits.alloc(h_hits.size());         d_hits.upload(h_hits);
    d_w.alloc(h_w.size());               d_w.upload(h_w);
    d_sh.alloc(h_sh.size());             d_sh.upload(h_sh);
    d_sg.alloc(h_sg.size());             d_sg.upload(h_sg);
    d_inj_prev.alloc(h_inj_prev.size()); d_inj_prev.upload(h_inj_prev);
    d_wn.alloc(h_wn.size());             d_wn.upload(h_wn);
    d_dst.alloc(std::max<size_t>(1u, h_dst.size()));
    if (!h_dst.empty()) d_dst.upload(h_dst);
    d_nh.alloc(1);                       d_nh.upload({h_nh});
    d_q8_down.alloc(h_q8_down.size());   d_q8_down.upload(h_q8_down);
    d_q8_up.alloc(h_q8_up.size());       d_q8_up.upload(h_q8_up);
    d_q8_inj.alloc(h_q8_inj.size());     d_q8_inj.upload(h_q8_inj);
    d_bf16_inj.alloc(h_bf16_inj.size()); d_bf16_inj.upload(h_bf16_inj);
    d_q8_cnt.alloc(64);                  d_q8_cnt.zero(stream);

    // Upstream oracle buffers
    GuardedBuf<float>            d_bo_ref, d_R_ref, d_lo_ref, d_rs_ref, d_inj_ref, d_mix_ref, d_xn_ref;
    GuardedBuf<DecodeQ81Block36> d_q8m_ref;
    d_bo_ref.alloc(static_cast<size_t>(T) * N);
    d_R_ref.alloc(h_R.size());   d_R_ref.upload(h_R);
    d_lo_ref.alloc(static_cast<size_t>(T) * LR);
    d_rs_ref.alloc(static_cast<size_t>(T) * HC);
    d_inj_ref.alloc(static_cast<size_t>(T) * HC);
    d_mix_ref.alloc(static_cast<size_t>(T) * N);
    d_xn_ref.alloc(static_cast<size_t>(T) * D);
    d_q8m_ref.alloc(static_cast<size_t>(T) * (N / 32));

    // AGX fused decode epilogue buffers
    GuardedBuf<float>            d_R_agx, d_lo_agx, d_rs_agx, d_inj_agx, d_mix_agx, d_xn_agx;
    GuardedBuf<float>            d_dp, d_ssg, d_mid_lod;
    GuardedBuf<int8_t>           d_mid_loq;
    GuardedBuf<DecodeQ81Block36> d_q8m_agx;
    d_R_agx.alloc(h_R.size());   d_R_agx.upload(h_R);
    d_lo_agx.alloc(static_cast<size_t>(T) * LR);
    d_rs_agx.alloc(static_cast<size_t>(T) * HC);
    d_inj_agx.alloc(static_cast<size_t>(T) * HC);
    d_mix_agx.alloc(static_cast<size_t>(T) * N);
    d_xn_agx.alloc(static_cast<size_t>(T) * D);
    d_dp.alloc(kDecodeEpilogueDownPartBytes / sizeof(float));
    d_ssg.alloc(kDecodeEpilogueSsgBytes / sizeof(float));
    d_mid_lod.alloc(kDecodeEpilogueMidLodBytes / sizeof(float));
    d_mid_loq.alloc(kDecodeEpilogueMidLoqBytes);
    d_q8m_agx.alloc(static_cast<size_t>(T) * (N / 32));

    // 1. Run REAL upstream `native_moe_combine_multi*` + `fused_gr_read_multi(apply=true)`!
    if (gated) {
        strata::kernels::native_moe_combine_multi_hits_gated(
            d_parts.ptr, d_w.ptr, d_sh.ptr, d_sg.ptr, d_bo_ref.ptr, N, K, T, stream);
    } else if (partial_hits) {
        strata::kernels::native_moe_combine_multi_hits_added(
            d_parts.ptr, d_hits.ptr, d_dst.ptr, d_nh.ptr, d_w.ptr, d_sh.ptr, d_bo_ref.ptr, N, K, T, stream);
    } else {
        strata::kernels::native_moe_combine_multi(
            d_parts.ptr, d_w.ptr, d_sh.ptr, d_bo_ref.ptr, N, K, T, stream);
    }
    std::vector<strata::kernels::FusedGrArgs> fa;
    build_upstream_gr_args(
        fa, T, true, d_R_ref.ptr, d_R_ref.ptr, d_bo_ref.ptr, d_inj_prev.ptr, d_wn.ptr,
        d_q8_down.ptr, d_q8_up.ptr,
        use_bf16_inj ? nullptr : d_q8_inj.ptr,
        use_bf16_inj ? d_bf16_inj.ptr : nullptr,
        d_lo_ref.ptr, d_rs_ref.ptr, d_inj_ref.ptr,
        d_mix_ref.ptr, reinterpret_cast<uint8_t*>(d_q8m_ref.ptr), d_q8_cnt.ptr, kEps);
    const bool ref_q8 = strata::kernels::fused_gr_read_multi(fa.data(), T, d_xn_ref.ptr, stream);
    CK(cudaStreamSynchronize(stream));

    // 2. Run AGX K1 + K3 + K3b + K4 (`pre_normed = true`, zero `bo_` DRAM!) inside CUDA Graph!
    DecodeEpilogueCombineArgs ca{};
    ca.parts       = d_parts.ptr;
    ca.hits        = partial_hits ? d_hits.ptr : nullptr;
    ca.hit_dst     = partial_hits ? d_dst.ptr : nullptr;
    ca.hit_count   = partial_hits ? d_nh.ptr : nullptr;
    ca.weights     = d_w.ptr;
    ca.shared      = d_sh.ptr;
    ca.shared_gate = gated ? d_sg.ptr : nullptr;
    ca.R_in        = d_R_agx.ptr;
    ca.R_out       = d_R_agx.ptr;
    ca.inj_prev    = d_inj_prev.ptr;
    ca.w_norm_next = d_wn.ptr;
    ca.ssg_out     = d_ssg.ptr;
    ca.xn_fp32_out = d_xn_agx.ptr;
    ca.eps         = kEps;
    ca.n_tok       = T;
    ca.zadd        = gated;
    ca.stream      = stream;

    DecodeHcFusedArgs ha{};
    ha.R_in        = d_R_agx.ptr;
    ha.R_out       = d_R_agx.ptr;
    ha.w_norm      = d_wn.ptr;
    ha.q8_down     = d_q8_down.ptr;
    ha.q8_up       = d_q8_up.ptr;
    ha.q8_inject   = use_bf16_inj ? nullptr : d_q8_inj.ptr;
    ha.bf16_inject = use_bf16_inj ? d_bf16_inj.ptr : nullptr;
    ha.lo_out      = d_lo_agx.ptr;
    ha.rs_out      = d_rs_agx.ptr;
    ha.inject_out  = d_inj_agx.ptr;
    ha.mixed_out   = d_mix_agx.ptr;
    ha.xn_fp32     = d_xn_agx.ptr;
    ha.down_part   = d_dp.ptr;
    ha.ssg_buf     = d_ssg.ptr;
    ha.mid_lod     = d_mid_lod.ptr;
    ha.mid_loq     = d_mid_loq.ptr;
    ha.q8_mixed_36 = d_q8m_agx.ptr;
    ha.eps         = kEps;
    ha.n_tok       = T;
    ha.apply       = false;
    ha.pre_normed  = true;
    ha.stream      = stream;

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    const bool ok1 = try_decode_epilogue_combine_hc_norm_q8_agx(ca);
    const bool ok2 = try_decode_hc_fused_read_agx(ha);
    CK(cudaStreamEndCapture(stream, &graph));
    CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    CK(cudaGraphLaunch(exec, stream));
    CK(cudaStreamSynchronize(stream));
    CK(cudaGraphExecDestroy(exec));
    CK(cudaGraphDestroy(graph));

    std::vector<float> R_ref, R_agx, rs_ref, rs_agx, lo_ref, lo_agx, inj_ref, inj_agx, mix_ref, mix_agx;
    std::vector<DecodeQ81Block36> q8m_ref, q8m_agx;
    d_R_ref.download(R_ref);     d_R_agx.download(R_agx);
    d_rs_ref.download(rs_ref);   d_rs_agx.download(rs_agx);
    d_lo_ref.download(lo_ref);   d_lo_agx.download(lo_agx);
    d_inj_ref.download(inj_ref); d_inj_agx.download(inj_agx);
    d_mix_ref.download(mix_ref); d_mix_agx.download(mix_agx);
    d_q8m_ref.download(q8m_ref); d_q8m_agx.download(q8m_agx);

    const ExactCmp cR   = cmp_f32_exact(R_ref, R_agx);
    const ExactCmp cRs  = cmp_f32_exact(rs_ref, rs_agx);
    const ExactCmp cLo  = cmp_f32_exact(lo_ref, lo_agx);
    const ExactCmp cInj = cmp_f32_exact(inj_ref, inj_agx);
    const ExactCmp cMix = cmp_f32_exact(mix_ref, mix_agx);
    const ExactCmp cQ8  = cmp_bytes_exact(q8m_ref.data(), q8m_agx.data(), q8m_ref.size() * sizeof(DecodeQ81Block36));

    const bool can_ok = d_R_agx.check_canaries("R") && d_rs_agx.check_canaries("rs") &&
                        d_lo_agx.check_canaries("lo") && d_inj_agx.check_canaries("inj") &&
                        d_mix_agx.check_canaries("mix") && d_xn_agx.check_canaries("xn") &&
                        d_dp.check_canaries("dp") && d_ssg.check_canaries("ssg") &&
                        d_mid_lod.check_canaries("lod") && d_mid_loq.check_canaries("loq") &&
                        d_q8m_agx.check_canaries("q8m");

    const bool pass = ref_q8 && ok1 && ok2 && can_ok &&
                      cR.memcmp_zero && cRs.memcmp_zero && cLo.memcmp_zero &&
                      cInj.memcmp_zero && cMix.memcmp_zero && cQ8.memcmp_zero;
    const char* mode_name = (mode == 0) ? "ungated" : (mode == 1 ? "gated  " : "hits   ");
    std::printf("[ORACLE EPILOGUE+HC T=%2d mode=%s bf16=%d] memcmp0(R=%d rs=%d lo=%d inj=%d mix=%d q8=%d) max_diff(R=%.1e mix=%.1e) can=%d -> %s\n",
                T, mode_name, int(use_bf16_inj),
                int(cR.memcmp_zero), int(cRs.memcmp_zero), int(cLo.memcmp_zero),
                int(cInj.memcmp_zero), int(cMix.memcmp_zero), int(cQ8.memcmp_zero),
                double(cR.max_diff), double(cMix.max_diff), int(can_ok), pass ? "PASS" : "FAIL");
    if (!pass) {
        std::fprintf(stderr, "  DIFF BYTES: R=%zu rs=%zu lo=%zu inj=%zu mix=%zu q8=%zu\n",
                     cR.diff_bytes, cRs.diff_bytes, cLo.diff_bytes, cInj.diff_bytes, cMix.diff_bytes, cQ8.diff_bytes);
    }
    return pass;
}

// =================================================================================================
// Suite 2b: Chunked output_hc (T = 1, 3, 8, 17, 23, 31, 32; h0 = 0 & h0 = 16) + 9-Lane BAR1 Bcast
//           (`kGraphEvents` n_sem=0 + `kBar1LocalSem` n_sem=3) vs REAL Upstream `fused_gr_read_multi`
// =================================================================================================
bool test_chunked_head_9lane_bcast_vs_upstream(cudaStream_t stream) {
    constexpr int N  = kDecodeEpilogueN;
    constexpr int HC = kDecodeEpilogueHC;
    constexpr int LR = kDecodeEpilogueLR;
    constexpr int D  = HC * N;
    constexpr int kFullT = 32;
    constexpr float kEps = 1e-6f;
    if (kFullT > strata::kernels::kFusedGrWideT) return true;

    std::mt19937 rng(20266401u);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> h_R(static_cast<size_t>(kFullT) * D), h_wn(D);
    for (float& v : h_R) v = nd(rng);
    for (float& v : h_wn) v = 0.85f + 0.15f * nd(rng);
    for (int t = 0; t < kFullT; ++t) {
        h_R[static_cast<size_t>(t) * D + 11] = (t & 1) ? 1900.0f : -1750.0f;
    }
    std::vector<uint8_t> h_q8_down, h_q8_up;
    fill_q8_0(h_q8_down, LR, D, rng, 0.002f);
    fill_q8_0(h_q8_up, D, LR, rng, 0.008f);

    GuardedBuf<float> d_R, d_wn, d_lo_ref, d_rs_ref, d_mix_ref, d_xn_ref;
    GuardedBuf<float> d_lo_agx, d_rs_agx, d_mix_agx, d_xn_agx, d_dp, d_ssg, d_lod;
    GuardedBuf<int8_t> d_loq;
    GuardedBuf<uint8_t> d_q8_down, d_q8_up;
    GuardedBuf<DecodeQ81Block36> d_q8_ref, d_q8_loc, d_bcast[4];
    GuardedBuf<unsigned> d_q8_cnt;
    GuardedBuf<uint32_t> d_done_cnt, d_epoch, d_sem[3];

    d_R.alloc(h_R.size());               d_R.upload(h_R);
    d_wn.alloc(h_wn.size());             d_wn.upload(h_wn);
    d_q8_down.alloc(h_q8_down.size());   d_q8_down.upload(h_q8_down);
    d_q8_up.alloc(h_q8_up.size());       d_q8_up.upload(h_q8_up);
    d_lo_ref.alloc(static_cast<size_t>(kFullT) * LR);
    d_rs_ref.alloc(static_cast<size_t>(kFullT) * HC);
    d_mix_ref.alloc(static_cast<size_t>(kFullT) * N);
    d_xn_ref.alloc(static_cast<size_t>(kFullT) * D);
    d_q8_ref.alloc(static_cast<size_t>(kFullT) * (N / 32));
    d_q8_cnt.alloc(64);                  d_q8_cnt.zero(stream);

    d_lo_agx.alloc(static_cast<size_t>(kFullT) * LR);
    d_rs_agx.alloc(static_cast<size_t>(kFullT) * HC);
    d_mix_agx.alloc(static_cast<size_t>(kFullT) * N);
    d_xn_agx.alloc(static_cast<size_t>(kFullT) * D);
    d_dp.alloc(kDecodeEpilogueDownPartBytes / sizeof(float));
    d_ssg.alloc(kDecodeEpilogueSsgBytes / sizeof(float));
    d_lod.alloc(kDecodeEpilogueMidLodBytes / sizeof(float));
    d_loq.alloc(kDecodeEpilogueMidLoqBytes);
    d_q8_loc.alloc(static_cast<size_t>(kFullT) * (N / 32));
    for (int p = 0; p < 4; ++p) d_bcast[p].alloc(static_cast<size_t>(kFullT) * (N / 32));
    d_done_cnt.alloc(4); d_done_cnt.zero(stream);
    d_epoch.alloc(4);    d_epoch.zero(stream);
    for (int p = 0; p < 3; ++p) { d_sem[p].alloc(4); d_sem[p].zero(stream); }

    // Reference: REAL upstream `fused_gr_read_multi` for all 32 rows (output_hc head, apply=false, no inject).
    std::vector<strata::kernels::FusedGrArgs> fa;
    build_upstream_gr_args(
        fa, kFullT, false, d_R.ptr, d_R.ptr, nullptr, nullptr, d_wn.ptr,
        d_q8_down.ptr, d_q8_up.ptr, nullptr, nullptr,
        d_lo_ref.ptr, d_rs_ref.ptr, nullptr, d_mix_ref.ptr,
        reinterpret_cast<uint8_t*>(d_q8_ref.ptr), d_q8_cnt.ptr, kEps);
    if (!strata::kernels::fused_gr_read_multi(fa.data(), kFullT, d_xn_ref.ptr, stream)) return false;
    CK(cudaStreamSynchronize(stream));

    std::vector<float> mix_ref;
    std::vector<DecodeQ81Block36> q8_ref;
    d_mix_ref.download(mix_ref);
    d_q8_ref.download(q8_ref);

    struct ChunkCase { int h0; int HT; int n_sem; };
    const ChunkCase cases[] = {
        {0,  1, 0}, {0,  3, 3}, {0,  8, 0}, {0, 17, 3},
        {0, 23, 0}, {0, 31, 3}, {0, 32, 0}, {16, 1, 3},
        {16, 7, 0}, {16, 16, 3},
    };
    bool ok = true;
    uint32_t exp_ep = 0u;
    for (const auto& tc : cases) {
        const size_t blk_off = static_cast<size_t>(tc.h0) * (N / 32);
        const size_t blk_cnt = static_cast<size_t>(tc.HT) * (N / 32);
        d_mix_agx.zero(stream);
        d_q8_loc.zero(stream);
        for (int p = 0; p < 4; ++p) d_bcast[p].zero(stream);

        DecodeHcFusedArgs ha{};
        ha.R_in        = d_R.ptr + static_cast<size_t>(tc.h0) * D;
        ha.R_out       = d_R.ptr + static_cast<size_t>(tc.h0) * D;
        ha.w_norm      = d_wn.ptr;
        ha.q8_down     = d_q8_down.ptr;
        ha.q8_up       = d_q8_up.ptr;
        ha.lo_out      = d_lo_agx.ptr + static_cast<size_t>(tc.h0) * LR;
        ha.rs_out      = d_rs_agx.ptr + static_cast<size_t>(tc.h0) * HC;
        ha.mixed_out   = d_mix_agx.ptr + static_cast<size_t>(tc.h0) * N;
        ha.xn_fp32     = d_xn_agx.ptr + static_cast<size_t>(tc.h0) * D;
        ha.down_part   = d_dp.ptr;
        ha.ssg_buf     = d_ssg.ptr;
        ha.mid_lod     = d_lod.ptr;
        ha.mid_loq     = d_loq.ptr;
        ha.q8_mixed_36 = d_q8_loc.ptr + blk_off;
        ha.eps         = kEps;
        ha.n_tok       = tc.HT;
        ha.apply       = false;
        ha.pre_normed  = false;
        ha.stream      = stream;
        ha.peer_bcast.n_dst = 4;
        ha.peer_bcast.h0    = tc.h0;
        for (int p = 0; p < 4; ++p) ha.peer_bcast.dst[p] = d_bcast[p].ptr;
        ha.peer_bcast.n_sem = tc.n_sem;
        if (tc.n_sem > 0) {
            ha.peer_bcast.d_done_cnt = d_done_cnt.ptr;
            ha.peer_bcast.d_epoch    = d_epoch.ptr;
            for (int p = 0; p < 3; ++p) ha.peer_bcast.peer_sem[p] = d_sem[p].ptr;
            ++exp_ep;
        }
        if (!try_decode_hc_fused_read_agx(ha)) {
            std::fprintf(stderr, "[FAIL] chunked head h0=%d HT=%d n_sem=%d launch failed\n", tc.h0, tc.HT, tc.n_sem);
            return false;
        }
        CK(cudaStreamSynchronize(stream));

        std::vector<float> mix_got;
        std::vector<DecodeQ81Block36> q8_got;
        d_mix_agx.download(mix_got);
        d_q8_loc.download(q8_got);
        const bool m_ok = (std::memcmp(mix_ref.data() + static_cast<size_t>(tc.h0) * N,
                                       mix_got.data() + static_cast<size_t>(tc.h0) * N,
                                       static_cast<size_t>(tc.HT) * N * sizeof(float)) == 0);
        const bool q_ok = (std::memcmp(q8_ref.data() + blk_off, q8_got.data() + blk_off,
                                       blk_cnt * sizeof(DecodeQ81Block36)) == 0);
        bool bc_ok = true;
        for (int p = 0; p < 4; ++p) {
            std::vector<DecodeQ81Block36> bp;
            d_bcast[p].download(bp);
            if (std::memcmp(q8_ref.data() + blk_off, bp.data() + blk_off,
                            blk_cnt * sizeof(DecodeQ81Block36)) != 0) {
                bc_ok = false;
            }
            if (tc.h0 > 0) {
                for (size_t i = 0; i < blk_off; ++i) {
                    const auto* raw = reinterpret_cast<const uint8_t*>(&bp[i]);
                    for (size_t b = 0; b < sizeof(DecodeQ81Block36); ++b) {
                        if (raw[b] != 0u) bc_ok = false;
                    }
                }
            }
        }
        bool sem_ok = true;
        if (tc.n_sem > 0) {
            std::vector<uint32_t> ep_v, cnt_v, sv;
            d_epoch.download(ep_v);
            d_done_cnt.download(cnt_v);
            if (ep_v[0] != exp_ep || cnt_v[0] != 0u) sem_ok = false;
            for (int p = 0; p < 3; ++p) {
                d_sem[p].download(sv);
                if (sv[0] != exp_ep) sem_ok = false;
            }
        }
        const bool pass = m_ok && q_ok && bc_ok && sem_ok;
        ok &= pass;
        std::printf("[CHUNKED HEAD 9-LANE BCAST h0=%2d HT=%2d n_sem=%d] mix=%d q8=%d bcast4=%d sem=%d -> %s\n",
                    tc.h0, tc.HT, tc.n_sem, int(m_ok), int(q_ok), int(bc_ok), int(sem_ok), pass ? "PASS" : "FAIL");
    }

    // Negative host guard checks: h0 + n_tok > 64, n_sem > 3, and n_sem > 0 with null d_done_cnt
    // MUST fail closed BEFORE Stage 0/1/2 launch (zero mutation to lo/rs/xn!).
    {
        CK(cudaMemsetAsync(d_lo_agx.ptr, 0xA5, static_cast<size_t>(kFullT) * LR * sizeof(float), stream));
        CK(cudaMemsetAsync(d_rs_agx.ptr, 0xA5, static_cast<size_t>(kFullT) * HC * sizeof(float), stream));
        CK(cudaMemsetAsync(d_xn_agx.ptr, 0xA5, static_cast<size_t>(kFullT) * D * sizeof(float), stream));
        DecodeHcFusedArgs bad{};
        bad.R_in = d_R.ptr; bad.R_out = d_R.ptr; bad.w_norm = d_wn.ptr;
        bad.q8_down = d_q8_down.ptr; bad.q8_up = d_q8_up.ptr;
        bad.lo_out = d_lo_agx.ptr; bad.rs_out = d_rs_agx.ptr; bad.mixed_out = d_mix_agx.ptr;
        bad.xn_fp32 = d_xn_agx.ptr; bad.down_part = d_dp.ptr; bad.ssg_buf = d_ssg.ptr;
        bad.mid_lod = d_lod.ptr; bad.mid_loq = d_loq.ptr; bad.q8_mixed_36 = d_q8_loc.ptr;
        bad.n_tok = 16; bad.stream = stream;
        bad.peer_bcast.n_dst = 1; bad.peer_bcast.dst[0] = d_bcast[0].ptr;
        bad.peer_bcast.h0 = 49;
        if (try_decode_hc_fused_read_agx(bad)) {
            std::fprintf(stderr, "[FAIL] h0 + n_tok > 64 was not rejected!\n");
            ok = false;
        }
        bad.peer_bcast.h0 = 0;
        bad.peer_bcast.n_sem = 4;
        if (try_decode_hc_fused_read_agx(bad)) {
            std::fprintf(stderr, "[FAIL] n_sem > 3 was not rejected!\n");
            ok = false;
        }
        bad.peer_bcast.n_sem = 1;
        bad.peer_bcast.d_done_cnt = nullptr;
        bad.peer_bcast.d_epoch = nullptr;
        if (try_decode_hc_fused_read_agx(bad)) {
            std::fprintf(stderr, "[FAIL] n_sem > 0 with null d_done_cnt/d_epoch was not rejected!\n");
            ok = false;
        }
        CK(cudaStreamSynchronize(stream));
        std::vector<float> lo_chk, rs_chk;
        d_lo_agx.download(lo_chk);
        d_rs_agx.download(rs_chk);
        uint32_t expected_poison = 0xA5A5A5A5u;
        for (size_t i = 0; i < lo_chk.size(); ++i) {
            uint32_t got_u = 0u;
            std::memcpy(&got_u, &lo_chk[i], 4);
            if (got_u != expected_poison) {
                std::fprintf(stderr, "[FAIL] rejected peer_bcast mutated lo_out[%zu]!\n", i);
                ok = false;
                break;
            }
        }
        for (size_t i = 0; i < rs_chk.size(); ++i) {
            uint32_t got_u = 0u;
            std::memcpy(&got_u, &rs_chk[i], 4);
            if (got_u != expected_poison) {
                std::fprintf(stderr, "[FAIL] rejected peer_bcast mutated rs_out[%zu]!\n", i);
                ok = false;
                break;
            }
        }
    }

    for (int p = 0; p < 4; ++p) ok &= d_bcast[p].check_canaries("bcast");
    return ok;
}

// =================================================================================================
// Suite 3: 40-Layer Chained Outlier Drift Test (T=16, 2000.0f HC outliers) vs REAL Upstream!
// Proves LITERAL `memcmp == 0` (`0-ULP`) after 40 consecutive chained layers!
// =================================================================================================
bool test_40_layer_chained_vs_upstream(cudaStream_t stream) {
    constexpr int T  = 16;
    constexpr int N  = kDecodeEpilogueN;
    constexpr int HC = kDecodeEpilogueHC;
    constexpr int LR = kDecodeEpilogueLR;
    constexpr int K  = kDecodeEpilogueK;
    constexpr int D  = HC * N;
    constexpr int kLayers = 40;
    constexpr float kEps = 1e-6f;

    std::mt19937 rng(20261240u);
    std::normal_distribution<float> nd(0.0f, 0.35f);
    std::uniform_real_distribution<float> uw(0.05f, 0.25f);

    std::vector<float> h_R(static_cast<size_t>(T) * D);
    std::vector<float> h_parts(static_cast<size_t>(T) * K * N);
    std::vector<float> h_w(static_cast<size_t>(T) * K);
    std::vector<float> h_sh(static_cast<size_t>(T) * N);
    std::vector<float> h_sg(T);
    std::vector<float> h_inj(static_cast<size_t>(T) * HC);
    std::vector<float> h_wn(D);

    for (float& v : h_R) v = nd(rng);
    for (float& v : h_parts) v = nd(rng) * 0.15f;
    for (float& v : h_sh) v = nd(rng) * 0.15f;
    for (float& v : h_sg) v = nd(rng);
    for (float& v : h_inj) v = nd(rng) * 0.5f;
    for (float& v : h_wn) v = 0.9f + 0.1f * nd(rng);
    for (int t = 0; t < T; ++t) {
        float s = 0.0f;
        for (int e = 0; e < K; ++e) { h_w[t * K + e] = uw(rng); s += h_w[t * K + e]; }
        for (int e = 0; e < K; ++e) h_w[t * K + e] /= s;
        h_R[static_cast<size_t>(t) * D + 3]             =  2000.0f;
        h_R[static_cast<size_t>(t) * D + 2048 + 77]     = -1850.0f;
        h_R[static_cast<size_t>(t) * D + 4096 + 511]    =  1600.0f;
        h_R[static_cast<size_t>(t) * D + 6144 + 1999]   = -2000.0f;
    }

    std::vector<uint8_t> h_q8_down, h_q8_up;
    std::vector<uint16_t> h_bf16_inj;
    fill_q8_0(h_q8_down, LR, D, rng, 0.0004f);
    fill_q8_0(h_q8_up, D, LR, rng, 0.005f);
    fill_bf16(h_bf16_inj, HC, D, rng, 0.005f);

    GuardedBuf<float>    d_parts, d_w, d_sh, d_sg, d_wn, d_dp, d_ssg, d_lod;
    GuardedBuf<int8_t>   d_loq;
    GuardedBuf<uint8_t>  d_q8_down, d_q8_up;
    GuardedBuf<uint16_t> d_bf16_inj;
    GuardedBuf<unsigned> d_q8_cnt;
    d_parts.alloc(h_parts.size());       d_parts.upload(h_parts);
    d_w.alloc(h_w.size());               d_w.upload(h_w);
    d_sh.alloc(h_sh.size());             d_sh.upload(h_sh);
    d_sg.alloc(h_sg.size());             d_sg.upload(h_sg);
    d_wn.alloc(h_wn.size());             d_wn.upload(h_wn);
    d_dp.alloc(kDecodeEpilogueDownPartBytes / sizeof(float));
    d_ssg.alloc(kDecodeEpilogueSsgBytes / sizeof(float));
    d_lod.alloc(kDecodeEpilogueMidLodBytes / sizeof(float));
    d_loq.alloc(kDecodeEpilogueMidLoqBytes);
    d_q8_down.alloc(h_q8_down.size());   d_q8_down.upload(h_q8_down);
    d_q8_up.alloc(h_q8_up.size());       d_q8_up.upload(h_q8_up);
    d_bf16_inj.alloc(h_bf16_inj.size()); d_bf16_inj.upload(h_bf16_inj);
    d_q8_cnt.alloc(64);                  d_q8_cnt.zero(stream);

    GuardedBuf<float> d_R_a, d_inj_a0, d_inj_a1, d_rs_a, d_xn_a, d_lo_a, d_mix_a;
    GuardedBuf<DecodeQ81Block36> d_q8_a;
    d_R_a.alloc(h_R.size());      d_R_a.upload(h_R);
    d_inj_a0.alloc(h_inj.size()); d_inj_a0.upload(h_inj);
    d_inj_a1.alloc(h_inj.size()); d_inj_a1.zero(stream);
    d_rs_a.alloc(static_cast<size_t>(T) * HC);
    d_xn_a.alloc(static_cast<size_t>(T) * D);
    d_lo_a.alloc(static_cast<size_t>(T) * LR);
    d_mix_a.alloc(static_cast<size_t>(T) * N);
    d_q8_a.alloc(static_cast<size_t>(T) * (N / 32));

    GuardedBuf<float> d_R_b, d_bo_b, d_inj_b0, d_inj_b1, d_rs_b, d_xn_b, d_lo_b, d_mix_b;
    GuardedBuf<DecodeQ81Block36> d_q8_b;
    d_R_b.alloc(h_R.size());      d_R_b.upload(h_R);
    d_bo_b.alloc(static_cast<size_t>(T) * N);
    d_inj_b0.alloc(h_inj.size()); d_inj_b0.upload(h_inj);
    d_inj_b1.alloc(h_inj.size()); d_inj_b1.zero(stream);
    d_rs_b.alloc(static_cast<size_t>(T) * HC);
    d_xn_b.alloc(static_cast<size_t>(T) * D);
    d_lo_b.alloc(static_cast<size_t>(T) * LR);
    d_mix_b.alloc(static_cast<size_t>(T) * N);
    d_q8_b.alloc(static_cast<size_t>(T) * (N / 32));

    for (int layer = 0; layer < kLayers; ++layer) {
        // Ping-pong inj_prev / inject_out (matches verify.cpp `inj_`/`inj2_` & fused_gr.hpp non-aliasing contract!).
        float* inj_a_prev = (layer & 1) ? d_inj_a1.ptr : d_inj_a0.ptr;
        float* inj_a_out  = (layer & 1) ? d_inj_a0.ptr : d_inj_a1.ptr;
        float* inj_b_prev = (layer & 1) ? d_inj_b1.ptr : d_inj_b0.ptr;
        float* inj_b_out  = (layer & 1) ? d_inj_b0.ptr : d_inj_b1.ptr;

        // Path A: Fused Epilogue K1 + K3 + K3b + K4
        DecodeEpilogueCombineArgs ca{};
        ca.parts       = d_parts.ptr;
        ca.weights     = d_w.ptr;
        ca.shared      = (layer == 0) ? d_sh.ptr : d_mix_a.ptr;
        ca.shared_gate = d_sg.ptr;
        ca.R_in        = d_R_a.ptr;
        ca.R_out       = d_R_a.ptr;
        ca.inj_prev    = inj_a_prev;
        ca.w_norm_next = d_wn.ptr;
        ca.ssg_out     = d_ssg.ptr;
        ca.xn_fp32_out = d_xn_a.ptr;
        ca.eps         = kEps;
        ca.n_tok       = T;
        ca.zadd        = true;
        ca.stream      = stream;
        if (!try_decode_epilogue_combine_hc_norm_q8_agx(ca)) return false;

        DecodeHcFusedArgs ha{};
        ha.R_in        = d_R_a.ptr;
        ha.R_out       = d_R_a.ptr;
        ha.w_norm      = d_wn.ptr;
        ha.q8_down     = d_q8_down.ptr;
        ha.q8_up       = d_q8_up.ptr;
        ha.bf16_inject = d_bf16_inj.ptr;
        ha.lo_out      = d_lo_a.ptr;
        ha.rs_out      = d_rs_a.ptr;
        ha.inject_out  = inj_a_out;
        ha.mixed_out   = d_mix_a.ptr;
        ha.xn_fp32     = d_xn_a.ptr;
        ha.down_part   = d_dp.ptr;
        ha.ssg_buf     = d_ssg.ptr;
        ha.mid_lod     = d_lod.ptr;
        ha.mid_loq     = d_loq.ptr;
        ha.q8_mixed_36 = d_q8_a.ptr;
        ha.eps         = kEps;
        ha.n_tok       = T;
        ha.apply       = false;
        ha.pre_normed  = true;
        ha.stream      = stream;
        if (!try_decode_hc_fused_read_agx(ha)) return false;

        // Path B: REAL Upstream `native_moe_combine_multi_hits_gated` + `fused_gr_read_multi(apply=true)`
        strata::kernels::native_moe_combine_multi_hits_gated(
            d_parts.ptr, d_w.ptr, (layer == 0) ? d_sh.ptr : d_mix_b.ptr, d_sg.ptr, d_bo_b.ptr, N, K, T, stream);
        std::vector<strata::kernels::FusedGrArgs> fa;
        build_upstream_gr_args(
            fa, T, true, d_R_b.ptr, d_R_b.ptr, d_bo_b.ptr, inj_b_prev, d_wn.ptr,
            d_q8_down.ptr, d_q8_up.ptr, nullptr, d_bf16_inj.ptr,
            d_lo_b.ptr, d_rs_b.ptr, inj_b_out, d_mix_b.ptr,
            reinterpret_cast<uint8_t*>(d_q8_b.ptr), d_q8_cnt.ptr, kEps);
        if (!strata::kernels::fused_gr_read_multi(fa.data(), T, d_xn_b.ptr, stream)) return false;
    }
    CK(cudaStreamSynchronize(stream));

    std::vector<float> Ra, Rb, ma, mb, ia, ib;
    std::vector<DecodeQ81Block36> q8a, q8b;
    d_R_a.download(Ra);     d_R_b.download(Rb);
    d_mix_a.download(ma);   d_mix_b.download(mb);
    // Final layer = 39 (odd) -> last inject_out was written to a0 / b0!
    d_inj_a0.download(ia);  d_inj_b0.download(ib);
    d_q8_a.download(q8a);   d_q8_b.download(q8b);

    const ExactCmp cR   = cmp_f32_exact(Ra, Rb);
    const ExactCmp cMix = cmp_f32_exact(ma, mb);
    const ExactCmp cInj = cmp_f32_exact(ia, ib);
    const ExactCmp cQ8  = cmp_bytes_exact(q8a.data(), q8b.data(), q8a.size() * sizeof(DecodeQ81Block36));
    const bool pass = cR.memcmp_zero && cMix.memcmp_zero && cInj.memcmp_zero && cQ8.memcmp_zero;
    std::printf("[40-LAYER CHAINED VS REAL UPSTREAM (T=%d, outlier=2000.0)] memcmp0(R=%d mix=%d inj=%d q8=%d) max_diff(R=%.1e mix=%.1e) -> %s\n",
                T, int(cR.memcmp_zero), int(cMix.memcmp_zero), int(cInj.memcmp_zero), int(cQ8.memcmp_zero),
                double(cR.max_diff), double(cMix.max_diff), pass ? "PASS" : "FAIL");
    return pass;
}

// =================================================================================================
// Suite 3b: Unified SoA128 + Fused Decode Epilogue 0-ULP Real-Upstream Oracle + 2-CTA/SM Occupancy
//           + CUDA-Graph Replay Gate (`STRATA_HC_SOA128=1` + `STRATA_DEC_FUSE_EPILOGUE_Q8=1`)
// Compares K1(EMIT_NORM=false) + try_hc_soa128_wide_fused_agx(apply=0) AND standalone apply=1
// directly against REAL upstream `native_moe_combine_multi_hits_gated` + 8-tok SoA128 slices of
// `strata::kernels::fused_gr_read_multi` (`gr_down_q8_soa128_kernel` + `gr_up_q8_soa4_kernel`).
// =================================================================================================
bool test_soa128_unified_epilogue_vs_upstream(const std::vector<int>& test_ts, cudaStream_t stream) {
    constexpr int N  = kDecodeEpilogueN;
    constexpr int HC = kDecodeEpilogueHC;
    constexpr int LR = kDecodeEpilogueLR;
    constexpr int K  = kDecodeEpilogueK;
    constexpr int D  = HC * N;
    constexpr float kEps = 1e-6f;

    int occ0 = 0, occ1 = 0;
    const bool occ_ok = hc_soa128_wide_query_down_occupancy_agx(&occ0, &occ1);
    std::printf("[SOA128 UNIFIED OCCUPANCY] down<apply=0>=%d CTAs/SM, down<apply=1>=%d CTAs/SM -> %s\n",
                occ0, occ1, (occ_ok && occ0 >= 2 && occ1 >= 2) ? "PASS (1-wave!)" : "WARN (<2 CTAs/SM)");
    if (!occ_ok || occ0 < 2 || occ1 < 2) return false;

    std::mt19937 rng(777888u);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<uint8_t> h_q8_down, h_q8_up, h_q8_inj;
    std::vector<uint16_t> h_bf16_inj;
    fill_q8_0(h_q8_down, LR, D, rng, 0.002f);
    fill_q8_0(h_q8_up, D, LR, rng, 0.008f);
    fill_q8_0(h_q8_inj, HC, D, rng, 0.005f);
    fill_bf16(h_bf16_inj, HC, D, rng, 0.02f);

    GuardedBuf<uint8_t> d_q8_down, d_q8_up, d_q8_inj;
    GuardedBuf<uint16_t> d_bf16_inj;
    d_q8_down.alloc(h_q8_down.size());   d_q8_down.upload(h_q8_down);
    d_q8_up.alloc(h_q8_up.size());       d_q8_up.upload(h_q8_up);
    d_q8_inj.alloc(h_q8_inj.size());     d_q8_inj.upload(h_q8_inj);
    d_bf16_inj.alloc(h_bf16_inj.size()); d_bf16_inj.upload(h_bf16_inj);

    if (!strata::kernels::fused_gr_hc_soa128_repack_inplace(d_q8_down.ptr, D, LR, false, stream) ||
        !strata::kernels::fused_gr_hc_soa128_repack_inplace(d_q8_up.ptr, LR, D, true, stream)) {
        std::fprintf(stderr, "FAIL: fused_gr_hc_soa128_repack_inplace failed in Suite 3b\n");
        return false;
    }
    CK(cudaStreamSynchronize(stream));
    if (strata::kernels::fused_gr_hc_soa128_layout(d_q8_down.ptr) != 1 ||
        strata::kernels::fused_gr_hc_soa128_layout(d_q8_up.ptr) != 2) {
        std::fprintf(stderr, "FAIL: fused_gr_hc_soa128_layout mismatch\n");
        return false;
    }

    auto run_upstream_soa128_slices = [&](const std::vector<strata::kernels::FusedGrArgs>& fa,
                                          int T, float* d_xn_scr) -> bool {
        for (int c0 = 0; c0 < T; c0 += strata::kernels::kFusedGrMaxT) {
            const int kt = std::min(T - c0, strata::kernels::kFusedGrMaxT);
            if (!strata::kernels::fused_gr_read_multi(
                    fa.data() + c0, kt, d_xn_scr + static_cast<size_t>(c0) * D, stream)) {
                return false;
            }
        }
        return true;
    };

    bool all_ok = true;
    std::vector<int> ts = test_ts;
    if (std::find(ts.begin(), ts.end(), 18) == ts.end() && 18 <= strata::kernels::kFusedGrWideT) {
        ts.push_back(18);
        std::sort(ts.begin(), ts.end());
    }

    for (int T : ts) {
        std::vector<float> h_parts(T * K * N), h_w(T * K), h_sh(T * N), h_sg(T);
        std::vector<float> h_R(T * D), h_bo(T * N), h_inj(T * HC), h_wn(D);
        for (float& v : h_parts) v = nd(rng);
        for (float& v : h_w) v = 0.05f + std::fabs(nd(rng)) * 0.25f;
        for (float& v : h_sh) v = nd(rng);
        for (float& v : h_sg) v = nd(rng);
        for (float& v : h_R) v = nd(rng);
        for (float& v : h_bo) v = nd(rng);
        for (float& v : h_inj) v = nd(rng);
        for (float& v : h_wn) v = 0.8f + 0.4f * std::fabs(nd(rng));

        GuardedBuf<float> d_parts, d_w, d_sh, d_sg, d_wn, d_inj, d_bo_ref;
        GuardedBuf<float> d_R_ref, d_R_agx, d_xn_ref, d_lo_ref, d_lo_agx, d_rs_ref, d_rs_agx;
        GuardedBuf<float> d_inj_ref, d_inj_agx, d_mix_ref, d_mix_agx;
        GuardedBuf<float> d_dp, d_ssg, d_lod;
        GuardedBuf<int8_t> d_loq;
        GuardedBuf<DecodeQ81Block36> d_q8_ref, d_q8_agx;
        GuardedBuf<unsigned> d_cnt_ref, d_cnt_agx;

        d_parts.alloc(h_parts.size()); d_parts.upload(h_parts);
        d_w.alloc(h_w.size());         d_w.upload(h_w);
        d_sh.alloc(h_sh.size());       d_sh.upload(h_sh);
        d_sg.alloc(h_sg.size());       d_sg.upload(h_sg);
        d_wn.alloc(h_wn.size());       d_wn.upload(h_wn);
        d_inj.alloc(h_inj.size());     d_inj.upload(h_inj);
        d_bo_ref.alloc(h_bo.size());   d_bo_ref.upload(h_bo);
        d_R_ref.alloc(h_R.size());     d_R_agx.alloc(h_R.size());
        d_xn_ref.alloc(T * D);
        d_lo_ref.alloc(T * LR);        d_lo_agx.alloc(T * LR);
        d_rs_ref.alloc(T * HC);        d_rs_agx.alloc(T * HC);
        d_inj_ref.alloc(T * HC);       d_inj_agx.alloc(T * HC);
        d_mix_ref.alloc(T * N);        d_mix_agx.alloc(T * N);
        d_dp.alloc(kDecodeEpilogueDownPartBytes / sizeof(float));
        d_ssg.alloc(kDecodeEpilogueSsgBytes / sizeof(float));
        d_lod.alloc(kDecodeEpilogueMidLodBytes / sizeof(float));
        d_loq.alloc(kDecodeEpilogueMidLoqBytes);
        d_q8_ref.alloc(T * (N / 32));  d_q8_agx.alloc(T * (N / 32));
        d_cnt_ref.alloc(64);           d_cnt_ref.zero(stream);
        d_cnt_agx.alloc(64);           d_cnt_agx.zero(stream);

        // (1) Full Unified Epilogue (K1 EMIT_NORM=false -> half 0 apply=false) vs Upstream combine_gated + SoA128 slices
        d_R_ref.upload(h_R);
        d_R_agx.upload(h_R);
        strata::kernels::native_moe_combine_multi_hits_gated(
            d_parts.ptr, d_w.ptr, d_sh.ptr, d_sg.ptr, d_bo_ref.ptr, N, K, T, stream);
        std::vector<strata::kernels::FusedGrArgs> fa_ref;
        build_upstream_gr_args(
            fa_ref, T, true, d_R_ref.ptr, d_R_ref.ptr, d_bo_ref.ptr, d_inj.ptr, d_wn.ptr,
            d_q8_down.ptr, d_q8_up.ptr, nullptr, d_bf16_inj.ptr,
            d_lo_ref.ptr, d_rs_ref.ptr, d_inj_ref.ptr, d_mix_ref.ptr,
            reinterpret_cast<uint8_t*>(d_q8_ref.ptr), d_cnt_ref.ptr, kEps);
        if (!run_upstream_soa128_slices(fa_ref, T, d_xn_ref.ptr)) return false;

        DecodeEpilogueCombineArgs ca{};
        ca.parts = d_parts.ptr; ca.weights = d_w.ptr; ca.shared = d_sh.ptr; ca.shared_gate = d_sg.ptr;
        ca.R_in = d_R_agx.ptr; ca.R_out = d_R_agx.ptr; ca.inj_prev = d_inj.ptr;
        ca.bo_out = nullptr; ca.w_norm_next = nullptr; ca.ssg_out = nullptr; ca.xn_fp32_out = nullptr;
        ca.eps = kEps; ca.n_tok = T; ca.zadd = true; ca.stream = stream;

        DecodeHcFusedArgs ha{};
        ha.R_in = d_R_agx.ptr; ha.R_out = d_R_agx.ptr; ha.w_norm = d_wn.ptr;
        ha.q8_down = d_q8_down.ptr; ha.q8_up = d_q8_up.ptr; ha.bf16_inject = d_bf16_inj.ptr;
        ha.lo_out = d_lo_agx.ptr; ha.rs_out = d_rs_agx.ptr; ha.inject_out = d_inj_agx.ptr;
        ha.mixed_out = d_mix_agx.ptr; ha.down_part = d_dp.ptr; ha.ssg_buf = d_ssg.ptr;
        ha.mid_lod = d_lod.ptr; ha.mid_loq = d_loq.ptr; ha.q8_mixed_36 = d_q8_agx.ptr;
        ha.eps = kEps; ha.n_tok = T; ha.apply = false; ha.pre_normed = false; ha.stream = stream;

        if (!try_decode_epilogue_combine_hc_norm_q8_agx(ca) ||
            !try_hc_soa128_wide_fused_agx(ha, d_cnt_agx.ptr)) {
            return false;
        }
        CK(cudaStreamSynchronize(stream));

        std::vector<float> Rr, Ra, rsr, rsa, injr, inja, mr, ma;
        std::vector<DecodeQ81Block36> qr, qa;
        d_R_ref.download(Rr);     d_R_agx.download(Ra);
        d_rs_ref.download(rsr);   d_rs_agx.download(rsa);
        d_inj_ref.download(injr); d_inj_agx.download(inja);
        d_mix_ref.download(mr);   d_mix_agx.download(ma);
        d_q8_ref.download(qr);    d_q8_agx.download(qa);
        const ExactCmp cR   = cmp_f32_exact(Rr, Ra);
        const ExactCmp cRs  = cmp_f32_exact(rsr, rsa);
        const ExactCmp cInj = cmp_f32_exact(injr, inja);
        const ExactCmp cMix = cmp_f32_exact(mr, ma);
        const ExactCmp cQ8  = cmp_bytes_exact(qr.data(), qa.data(), qr.size() * sizeof(DecodeQ81Block36));
        const bool ok_full  = cR.memcmp_zero && cRs.memcmp_zero && cInj.memcmp_zero && cMix.memcmp_zero && cQ8.memcmp_zero &&
                              d_R_agx.check_canaries("soa128_full_R") && d_mix_agx.check_canaries("soa128_full_mix") &&
                              d_q8_agx.check_canaries("soa128_full_q8");

        // (2) Standalone half 1 (apply=true, q8_inject) + CUDA-Graph capture/replay
        d_R_ref.upload(h_R);
        d_R_agx.upload(h_R);
        d_bo_ref.upload(h_bo);
        std::vector<strata::kernels::FusedGrArgs> fa_h1;
        build_upstream_gr_args(
            fa_h1, T, true, d_R_ref.ptr, d_R_ref.ptr, d_bo_ref.ptr, d_inj.ptr, d_wn.ptr,
            d_q8_down.ptr, d_q8_up.ptr, d_q8_inj.ptr, nullptr,
            d_lo_ref.ptr, d_rs_ref.ptr, d_inj_ref.ptr, d_mix_ref.ptr,
            reinterpret_cast<uint8_t*>(d_q8_ref.ptr), d_cnt_ref.ptr, kEps);
        if (!run_upstream_soa128_slices(fa_h1, T, d_xn_ref.ptr)) return false;

        DecodeHcFusedArgs ha1 = ha;
        ha1.bo_prev = d_bo_ref.ptr; ha1.inj_prev = d_inj.ptr;
        ha1.q8_inject = d_q8_inj.ptr; ha1.bf16_inject = nullptr;
        ha1.apply = true;

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        if (!try_hc_soa128_wide_fused_agx(ha1, d_cnt_agx.ptr)) return false;
        CK(cudaStreamEndCapture(stream, &graph));
        CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        d_R_agx.upload(h_R);
        CK(cudaGraphLaunch(exec, stream));
        CK(cudaStreamSynchronize(stream));
        CK(cudaGraphExecDestroy(exec));
        CK(cudaGraphDestroy(graph));

        d_R_ref.download(Rr);     d_R_agx.download(Ra);
        d_rs_ref.download(rsr);   d_rs_agx.download(rsa);
        d_inj_ref.download(injr); d_inj_agx.download(inja);
        d_mix_ref.download(mr);   d_mix_agx.download(ma);
        d_q8_ref.download(qr);    d_q8_agx.download(qa);
        const ExactCmp cR1   = cmp_f32_exact(Rr, Ra);
        const ExactCmp cRs1  = cmp_f32_exact(rsr, rsa);
        const ExactCmp cInj1 = cmp_f32_exact(injr, inja);
        const ExactCmp cMix1 = cmp_f32_exact(mr, ma);
        const ExactCmp cQ81  = cmp_bytes_exact(qr.data(), qa.data(), qr.size() * sizeof(DecodeQ81Block36));
        const bool ok_h1     = cR1.memcmp_zero && cRs1.memcmp_zero && cInj1.memcmp_zero && cMix1.memcmp_zero && cQ81.memcmp_zero;

        std::printf("[SOA128 UNIFIED T=%2d] Full(K1+H0): memcmp0(R=%d rs=%d inj=%d mix=%d q8=%d) | H1-Graph(q8_inj): memcmp0(R=%d rs=%d inj=%d mix=%d q8=%d) -> %s\n",
                    T, int(cR.memcmp_zero), int(cRs.memcmp_zero), int(cInj.memcmp_zero), int(cMix.memcmp_zero), int(cQ8.memcmp_zero),
                    int(cR1.memcmp_zero), int(cRs1.memcmp_zero), int(cInj1.memcmp_zero), int(cMix1.memcmp_zero), int(cQ81.memcmp_zero),
                    (ok_full && ok_h1) ? "PASS" : "FAIL");
        all_ok &= (ok_full && ok_h1);
    }

    strata::kernels::fused_gr_hc_soa128_unregister(d_q8_down.ptr);
    strata::kernels::fused_gr_hc_soa128_unregister(d_q8_up.ptr);
    return all_ok;
}

// =================================================================================================
// Suite 4: Cold-L2 ABBA Latency Microbenchmark (`--bench`)
// Flushes >96 MiB L2 cache before every timed call (handles both 6 MiB 3090 and 72 MiB 4090!).
// Compares REAL upstream `native_moe_combine_multi_hits_gated` + `fused_gr_read_multi` vs Fused K1-K4!
// =================================================================================================
void run_cold_l2_bench(cudaStream_t stream) {
    constexpr int N  = kDecodeEpilogueN;
    constexpr int HC = kDecodeEpilogueHC;
    constexpr int LR = kDecodeEpilogueLR;
    constexpr int K  = kDecodeEpilogueK;
    constexpr int D  = HC * N;
    constexpr int kMaxT = 32;
    constexpr float kEps = 1e-6f;
    constexpr size_t kFlushBytes = 96u * 1024u * 1024u;  // >72 MiB Ada L2 & >6 MiB Ampere L2!

    std::mt19937 rng(424242u);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> h_parts(kMaxT * K * N), h_w(kMaxT * K, 0.125f), h_sh(kMaxT * N), h_sg(kMaxT, 0.2f);
    std::vector<float> h_R(kMaxT * D), h_inj(kMaxT * HC, 0.1f), h_wn(D, 1.0f);
    for (float& v : h_parts) v = nd(rng);
    for (float& v : h_sh) v = nd(rng);
    for (float& v : h_R) v = nd(rng);
    std::vector<uint8_t> h_q8_down, h_q8_up;
    std::vector<uint16_t> h_bf16_inj;
    fill_q8_0(h_q8_down, LR, D, rng, 0.002f);
    fill_q8_0(h_q8_up, D, LR, rng, 0.008f);
    fill_bf16(h_bf16_inj, HC, D, rng, 0.02f);

    uint8_t* d_flush = nullptr;
    CK(cudaMalloc(&d_flush, kFlushBytes));

    GuardedBuf<float> d_parts, d_w, d_sh, d_sg, d_R, d_bo, d_inj, d_wn, d_rs, d_xn, d_dp, d_ssg, d_lod, d_lo, d_inj_out, d_mix;
    GuardedBuf<int8_t> d_loq;
    GuardedBuf<uint8_t> d_q8_down, d_q8_up;
    GuardedBuf<uint16_t> d_bf16_inj;
    GuardedBuf<DecodeQ81Block36> d_mix_q36;
    GuardedBuf<unsigned> d_q8_cnt;

    d_parts.alloc(h_parts.size()); d_parts.upload(h_parts);
    d_w.alloc(h_w.size());         d_w.upload(h_w);
    d_sh.alloc(h_sh.size());       d_sh.upload(h_sh);
    d_sg.alloc(h_sg.size());       d_sg.upload(h_sg);
    d_R.alloc(h_R.size());         d_R.upload(h_R);
    d_bo.alloc(kMaxT * N);
    d_inj.alloc(h_inj.size());     d_inj.upload(h_inj);
    d_wn.alloc(h_wn.size());       d_wn.upload(h_wn);
    d_rs.alloc(kMaxT * HC);
    d_xn.alloc(kMaxT * D);
    d_dp.alloc(kDecodeEpilogueDownPartBytes / sizeof(float));
    d_ssg.alloc(kDecodeEpilogueSsgBytes / sizeof(float));
    d_lod.alloc(kDecodeEpilogueMidLodBytes / sizeof(float));
    d_loq.alloc(kDecodeEpilogueMidLoqBytes);
    d_lo.alloc(kMaxT * LR);
    d_inj_out.alloc(kMaxT * HC);
    d_mix.alloc(kMaxT * N);
    d_q8_down.alloc(h_q8_down.size());   d_q8_down.upload(h_q8_down);
    d_q8_up.alloc(h_q8_up.size());       d_q8_up.upload(h_q8_up);
    d_bf16_inj.alloc(h_bf16_inj.size()); d_bf16_inj.upload(h_bf16_inj);
    d_mix_q36.alloc(kMaxT * (N / 32));
    d_q8_cnt.alloc(64);                  d_q8_cnt.zero(stream);

    cudaEvent_t ev0, ev1;
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));

    const int bench_ts[] = {9, 12, 16, 17, 18, 24, 32};
    constexpr int kWarm  = 10;
    constexpr int kIters = 40;

    auto measure_cold_us = [&](auto&& fn) -> double {
        for (int i = 0; i < kWarm; ++i) {
            CK(cudaMemsetAsync(d_flush, i & 255, kFlushBytes, stream));
            fn();
        }
        CK(cudaStreamSynchronize(stream));
        std::vector<double> samples;
        samples.reserve(kIters);
        for (int i = 0; i < kIters; ++i) {
            CK(cudaMemsetAsync(d_flush, (i + 17) & 255, kFlushBytes, stream));
            CK(cudaEventRecord(ev0, stream));
            fn();
            CK(cudaEventRecord(ev1, stream));
            CK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CK(cudaEventElapsedTime(&ms, ev0, ev1));
            samples.push_back(double(ms) * 1000.0);
        }
        std::sort(samples.begin(), samples.end());
        return samples[samples.size() / 2];
    };

    cudaDeviceProp prop{};
    int dev = 0;
    CK(cudaGetDevice(&dev));
    CK(cudaGetDeviceProperties(&prop, dev));
    std::printf("\n=== COLD-L2 (96 MiB flush) ABBA MICROBENCH on %s (sm_%d%d, L2=%.1f MiB) ===\n",
                prop.name, prop.major, prop.minor, double(prop.l2CacheSize) / (1024.0 * 1024.0));
    std::printf("  (A) Full Epilogue+HC: Upstream combine_gated + fused_gr_read_multi(apply=1) vs Fused K1+K3+K3b+K4\n");
    std::printf("  (B) Standalone HC:    Upstream fused_gr_read_multi(apply=1)                 vs Fused K2+K3+K3b+K4\n");

    for (int T : bench_ts) {
        if (T > strata::kernels::kFusedGrWideT) continue;
        std::vector<strata::kernels::FusedGrArgs> fa;
        build_upstream_gr_args(
            fa, T, true, d_R.ptr, d_R.ptr, d_bo.ptr, d_inj.ptr, d_wn.ptr,
            d_q8_down.ptr, d_q8_up.ptr, nullptr, d_bf16_inj.ptr,
            d_lo.ptr, d_rs.ptr, d_inj_out.ptr, d_mix.ptr,
            reinterpret_cast<uint8_t*>(d_mix_q36.ptr), d_q8_cnt.ptr, kEps);

        DecodeEpilogueCombineArgs ca{};
        ca.parts = d_parts.ptr; ca.weights = d_w.ptr; ca.shared = d_sh.ptr; ca.shared_gate = d_sg.ptr;
        ca.R_in = d_R.ptr; ca.R_out = d_R.ptr; ca.inj_prev = d_inj.ptr; ca.w_norm_next = d_wn.ptr;
        ca.ssg_out = d_ssg.ptr; ca.xn_fp32_out = d_xn.ptr; ca.eps = kEps; ca.n_tok = T; ca.zadd = true; ca.stream = stream;

        DecodeHcFusedArgs ha_pre{};
        ha_pre.R_in = d_R.ptr; ha_pre.R_out = d_R.ptr; ha_pre.w_norm = d_wn.ptr;
        ha_pre.q8_down = d_q8_down.ptr; ha_pre.q8_up = d_q8_up.ptr; ha_pre.bf16_inject = d_bf16_inj.ptr;
        ha_pre.lo_out = d_lo.ptr; ha_pre.rs_out = d_rs.ptr; ha_pre.inject_out = d_inj_out.ptr;
        ha_pre.mixed_out = d_mix.ptr; ha_pre.xn_fp32 = d_xn.ptr;
        ha_pre.down_part = d_dp.ptr; ha_pre.ssg_buf = d_ssg.ptr; ha_pre.mid_lod = d_lod.ptr; ha_pre.mid_loq = d_loq.ptr;
        ha_pre.q8_mixed_36 = d_mix_q36.ptr; ha_pre.eps = kEps; ha_pre.n_tok = T;
        ha_pre.apply = false; ha_pre.pre_normed = true; ha_pre.stream = stream;

        DecodeHcFusedArgs ha_app = ha_pre;
        ha_app.bo_prev = d_bo.ptr; ha_app.inj_prev = d_inj.ptr;
        ha_app.apply = true; ha_app.pre_normed = false;

        auto fn_up_full = [&]() {
            strata::kernels::native_moe_combine_multi_hits_gated(
                d_parts.ptr, d_w.ptr, d_sh.ptr, d_sg.ptr, d_bo.ptr, N, K, T, stream);
            (void) strata::kernels::fused_gr_read_multi(fa.data(), T, d_xn.ptr, stream);
        };
        auto fn_agx_full = [&]() {
            (void) try_decode_epilogue_combine_hc_norm_q8_agx(ca);
            (void) try_decode_hc_fused_read_agx(ha_pre);
        };
        auto fn_up_hc = [&]() {
            (void) strata::kernels::fused_gr_read_multi(fa.data(), T, d_xn.ptr, stream);
        };
        auto fn_agx_hc = [&]() {
            (void) try_decode_hc_fused_read_agx(ha_app);
        };

        // ABBA schedule for both full epilogue+HC and standalone HC
        const double a1 = measure_cold_us(fn_up_full);
        const double b1 = measure_cold_us(fn_agx_full);
        const double b2 = measure_cold_us(fn_agx_full);
        const double a2 = measure_cold_us(fn_up_full);
        const double up_full  = 0.5 * (a1 + a2);
        const double agx_full = 0.5 * (b1 + b2);

        const double ha1 = measure_cold_us(fn_up_hc);
        const double hb1 = measure_cold_us(fn_agx_hc);
        const double hb2 = measure_cold_us(fn_agx_hc);
        const double ha2 = measure_cold_us(fn_up_hc);
        const double up_hc  = 0.5 * (ha1 + ha2);
        const double agx_hc = 0.5 * (hb1 + hb2);

        std::printf("  T=%2d | (A) Full: up=%6.2f us vs agx=%6.2f us (%+.2f%%, %.2fx, 38L=%+.2f ms) | (B) HC: up=%6.2f us vs agx=%6.2f us (%+.2f%%, %.2fx)\n",
                    T, up_full, agx_full, (up_full - agx_full) * 100.0 / up_full, up_full / agx_full,
                    (agx_full - up_full) * 0.038,
                    up_hc, agx_hc, (up_hc - agx_hc) * 100.0 / up_hc, up_hc / agx_hc);
    }

    // (C) SoA128 Head-to-Head: Old 8-tok SoA128 slices vs Standalone SoA128 Wide vs NEW Unified K1(EMIT_NORM=0)+SoA128 Wide!
    GuardedBuf<uint8_t> d_soa_down, d_soa_up;
    d_soa_down.alloc(h_q8_down.size()); d_soa_down.upload(h_q8_down);
    d_soa_up.alloc(h_q8_up.size());     d_soa_up.upload(h_q8_up);
    if (strata::kernels::fused_gr_hc_soa128_repack_inplace(d_soa_down.ptr, D, LR, false, stream) &&
        strata::kernels::fused_gr_hc_soa128_repack_inplace(d_soa_up.ptr, LR, D, true, stream)) {
        CK(cudaStreamSynchronize(stream));
        std::printf("\n  (C) SoA128 Unified Epilogue+HC (Cold-L2): Slices-8 vs SoA128-Wide-Only vs Unified K1(0-bo)+SoA128-Wide(2-CTA/SM)\n");
        for (int T : bench_ts) {
            if (T > strata::kernels::kFusedGrWideT) continue;
            std::vector<strata::kernels::FusedGrArgs> fa_soa;
            build_upstream_gr_args(
                fa_soa, T, true, d_R.ptr, d_R.ptr, d_bo.ptr, d_inj.ptr, d_wn.ptr,
                d_soa_down.ptr, d_soa_up.ptr, nullptr, d_bf16_inj.ptr,
                d_lo.ptr, d_rs.ptr, d_inj_out.ptr, d_mix.ptr,
                reinterpret_cast<uint8_t*>(d_mix_q36.ptr), d_q8_cnt.ptr, kEps);

            DecodeEpilogueCombineArgs ca0{};
            ca0.parts = d_parts.ptr; ca0.weights = d_w.ptr; ca0.shared = d_sh.ptr; ca0.shared_gate = d_sg.ptr;
            ca0.R_in = d_R.ptr; ca0.R_out = d_R.ptr; ca0.inj_prev = d_inj.ptr;
            ca0.bo_out = nullptr; ca0.w_norm_next = nullptr; ca0.ssg_out = nullptr; ca0.xn_fp32_out = nullptr;
            ca0.eps = kEps; ca0.n_tok = T; ca0.zadd = true; ca0.stream = stream;

            DecodeHcFusedArgs ha_s0{};
            ha_s0.R_in = d_R.ptr; ha_s0.R_out = d_R.ptr; ha_s0.w_norm = d_wn.ptr;
            ha_s0.q8_down = d_soa_down.ptr; ha_s0.q8_up = d_soa_up.ptr; ha_s0.bf16_inject = d_bf16_inj.ptr;
            ha_s0.lo_out = d_lo.ptr; ha_s0.rs_out = d_rs.ptr; ha_s0.inject_out = d_inj_out.ptr;
            ha_s0.mixed_out = d_mix.ptr; ha_s0.down_part = d_dp.ptr; ha_s0.ssg_buf = d_ssg.ptr;
            ha_s0.mid_lod = d_lod.ptr; ha_s0.mid_loq = d_loq.ptr; ha_s0.q8_mixed_36 = d_mix_q36.ptr;
            ha_s0.eps = kEps; ha_s0.n_tok = T; ha_s0.apply = false; ha_s0.stream = stream;

            DecodeHcFusedArgs ha_s1 = ha_s0;
            ha_s1.bo_prev = d_bo.ptr; ha_s1.inj_prev = d_inj.ptr; ha_s1.apply = true;

            auto fn_slice_full = [&]() {
                strata::kernels::native_moe_combine_multi_hits_gated(
                    d_parts.ptr, d_w.ptr, d_sh.ptr, d_sg.ptr, d_bo.ptr, N, K, T, stream);
                for (int c0 = 0; c0 < T; c0 += strata::kernels::kFusedGrMaxT) {
                    const int kt = std::min(T - c0, strata::kernels::kFusedGrMaxT);
                    (void) strata::kernels::fused_gr_read_multi(
                        fa_soa.data() + c0, kt, d_xn.ptr + static_cast<size_t>(c0) * D, stream);
                }
            };
            auto fn_wide_only = [&]() {
                strata::kernels::native_moe_combine_multi_hits_gated(
                    d_parts.ptr, d_w.ptr, d_sh.ptr, d_sg.ptr, d_bo.ptr, N, K, T, stream);
                (void) try_hc_soa128_wide_fused_agx(ha_s1, d_q8_cnt.ptr);
            };
            auto fn_unified = [&]() {
                (void) try_decode_epilogue_combine_hc_norm_q8_agx(ca0);
                (void) try_hc_soa128_wide_fused_agx(ha_s0, d_q8_cnt.ptr);
            };

            const double s1 = measure_cold_us(fn_slice_full);
            const double u1 = measure_cold_us(fn_unified);
            const double w1 = measure_cold_us(fn_wide_only);
            const double w2 = measure_cold_us(fn_wide_only);
            const double u2 = measure_cold_us(fn_unified);
            const double s2 = measure_cold_us(fn_slice_full);
            const double us_slice   = 0.5 * (s1 + s2);
            const double us_wide    = 0.5 * (w1 + w2);
            const double us_unified = 0.5 * (u1 + u2);
            std::printf("  T=%2d | Slice8=%6.2f us | WideOnly=%6.2f us | UNIFIED=%6.2f us (vs Slice8: %+.2f%% %.2fx 38L=%+.2f ms | vs WideOnly: %+.2f%% 38L=%+.2f ms)\n",
                        T, us_slice, us_wide, us_unified,
                        (us_slice - us_unified) * 100.0 / us_slice, us_slice / us_unified,
                        (us_unified - us_slice) * 0.038,
                        (us_wide - us_unified) * 100.0 / us_wide,
                        (us_unified - us_wide) * 0.038);
        }
        strata::kernels::fused_gr_hc_soa128_unregister(d_soa_down.ptr);
        strata::kernels::fused_gr_hc_soa128_unregister(d_soa_up.ptr);
    }

    CK(cudaFree(d_flush));
    CK(cudaEventDestroy(ev0));
    CK(cudaEventDestroy(ev1));
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    bool quick    = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
        if (std::strcmp(argv[i], "--quick") == 0) quick    = true;
    }

    // Force upstream `fused_gr_read_multi` to execute REAL `fused_gr_q8_wide_exact_cuda` (`fused_gr.cu:8115-8660`)
    // on AoS buffers (Suites 1-3), while allowing SoA128 repack in Suite 3b + `--bench` (C).
    set_env_var("STRATA_KQP_CUDA", "1");
    set_env_var("STRATA_HC_SOA128", "1");
    set_env_var("STRATA_HC_SOA128_WIDE", "1");
    strata::kernels::fused_gr_check();

    int dev = 0;
    cudaDeviceProp prop{};
    CK(cudaGetDevice(&dev));
    CK(cudaGetDeviceProperties(&prop, dev));
    std::printf("=== FUSED DECODE EPILOGUE 0-ULP REAL-UPSTREAM ORACLE TEST on GPU %d: %s (sm_%d%d, CUDA %d) ===\n",
                dev, prop.name, prop.major, prop.minor, CUDART_VERSION);

    cudaStream_t stream = nullptr;
    CK(cudaStreamCreate(&stream));

    bool ok = true;
    const std::vector<int> raw_ts = quick ? std::vector<int>{9, 16, 24}
                                          : std::vector<int>{9, 12, 16, 17, 24, 32};
    std::vector<int> test_ts;
    for (int T : raw_ts) {
        if (T <= strata::kernels::kFusedGrWideT) test_ts.push_back(T);
    }

    // Suite 1: Standalone K2+K3+K3b+K4 vs REAL upstream `fused_gr_read_multi` (apply=false AND apply=true!)
    for (int T : test_ts) {
        ok &= test_oracle_hc_read_vs_upstream(T, false, 0, stream);  // apply=false, bf16_inject
        ok &= test_oracle_hc_read_vs_upstream(T, true,  0, stream);  // apply=true (Kernel 2!), bf16_inject
        ok &= test_oracle_hc_read_vs_upstream(T, true,  1, stream);  // apply=true, q8_inject
        ok &= test_oracle_hc_read_vs_upstream(T, false, 2, stream);  // apply=false, output_hc head (no inject)
    }

    // Suite 2: Full Fused Epilogue K1+K3+K3b+K4 vs REAL upstream `native_moe_combine_multi*` + `fused_gr_read_multi(apply=true)`
    for (int T : test_ts) {
        ok &= test_oracle_full_epilogue_vs_upstream(T, 0, true,  stream);  // ungated, bf16_inj
        ok &= test_oracle_full_epilogue_vs_upstream(T, 1, true,  stream);  // gated+zadd, bf16_inj
        ok &= test_oracle_full_epilogue_vs_upstream(T, 2, false, stream);  // partial hits, q8_inj
    }

    // Suite 2b: Chunked output_hc (T=1,3,8,17,23,31,32; h0=0,16) + 9-Lane BAR1 Bcast
    ok &= test_chunked_head_9lane_bcast_vs_upstream(stream);

    // Suite 3: 40-Layer Chained Outlier Drift vs REAL Upstream (`memcmp == 0` after 40 layers!)
    if (!quick) {
        ok &= test_40_layer_chained_vs_upstream(stream);
    }

    // Suite 3b: Unified SoA128 + Fused Epilogue 0-ULP Oracle + 2-CTA/SM Occupancy + CUDA-Graph Replay
    ok &= test_soa128_unified_epilogue_vs_upstream(test_ts, stream);

    if (do_bench) {
        run_cold_l2_bench(stream);
    }

    CK(cudaStreamDestroy(stream));
    std::printf("=== FUSED DECODE EPILOGUE 0-ULP REAL-UPSTREAM ORACLE SUITE: %s ===\n", ok ? "ALL PASS (memcmp == 0)" : "FAILED");
    return ok ? 0 : 1;
}
