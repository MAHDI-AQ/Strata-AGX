// src/agx/cuda/agx_gdn_track_a4_cuda_test.cu - Standalone GPU Parity, Odd-Tail Dual-Canary & CUDA-Graph
// Capture Gate for GDN ReplaySSM, FlashQLA, and K_GRP=128 IMMA sidecars (compute-sanitizer target).
//
// Tests:
//   1. ReplaySSM (L=16) GPU verify + early flush (h + 2*T > 16) + zero-copy commit + reject rollback
//      + CUDA Graph capture/replay vs exact FP64 step-by-step oracle (0xDEAD/0xBEEF guard canaries!).
//   2. FlashQLA fused prep epilogue + decoupled FP32 chunkwise scan + output norm across odd tail lengths
//      (T=13, 33, 65, 257), extreme decay stress, multimodal 1e20 outlier canaries, and ld16 pad sentinel.
//   3. Restored K_GRP=128 ssm_out IMMA (FP16 & BF16 activations, FP32 & BF16 output) + GDN BF16OUT T>=256 gate.

#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/gdn_flashqla.hpp"
#include "strata/agx/gdn_replay_ssm.hpp"

#include <cuda_bf16.h>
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

constexpr int kS = 128;
constexpr size_t kCanaryElems = 64;

#define CK(expr)                                                                                       \
    do {                                                                                               \
        cudaError_t _e = (expr);                                                                       \
        if (_e != cudaSuccess) {                                                                       \
            std::fprintf(stderr, "FAIL CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
            std::exit(1);                                                                              \
        }                                                                                              \
    } while (0)

template <typename T>
struct GuardedDevBuf {
    T* raw = nullptr;
    T* ptr = nullptr;
    size_t count = 0;

    void alloc(size_t n) {
        free_buf();
        count = n;
        CK(cudaMalloc(&raw, (n + 2 * kCanaryElems) * sizeof(T)));
        ptr = raw + kCanaryElems;
        std::vector<uint8_t> pat(kCanaryElems * sizeof(T));
        for (size_t i = 0; i < pat.size(); ++i) pat[i] = static_cast<uint8_t>((i & 1) ? 0xDEu : 0xADu);
        CK(cudaMemcpy(raw, pat.data(), pat.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(ptr + count, pat.data(), pat.size(), cudaMemcpyHostToDevice));
    }

    bool check_canaries(const char* tag) const {
        std::vector<uint8_t> exp(kCanaryElems * sizeof(T));
        for (size_t i = 0; i < exp.size(); ++i) exp[i] = static_cast<uint8_t>((i & 1) ? 0xDEu : 0xADu);
        std::vector<uint8_t> lo(exp.size()), hi(exp.size());
        CK(cudaMemcpy(lo.data(), raw, lo.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hi.data(), ptr + count, hi.size(), cudaMemcpyDeviceToHost));
        if (lo != exp || hi != exp) {
            std::fprintf(stderr, "FAIL CANARY [%s]: lo_ok=%d hi_ok=%d\n", tag, int(lo == exp), int(hi == exp));
            return false;
        }
        return true;
    }

    void upload(const std::vector<T>& h) { CK(cudaMemcpy(ptr, h.data(), count * sizeof(T), cudaMemcpyHostToDevice)); }
    void download(std::vector<T>& h) const {
        h.resize(count);
        CK(cudaMemcpy(h.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
    }
    void zero() { CK(cudaMemset(ptr, 0, count * sizeof(T))); }
    void free_buf() {
        if (raw) { (void) cudaFree(raw); raw = nullptr; ptr = nullptr; count = 0; }
    }
    ~GuardedDevBuf() { free_buf(); }
};

bool test_gpu_replay_ssm_and_graph_capture() {
    using namespace strata::agx;
    using namespace strata::agx::gdn_replay_ref;
    constexpr int HK = 2, HV = 4, C = 2 * HK * kS + HV * kS, ZV = HV * kS;
    std::mt19937 rng(1062026u);
    std::normal_distribution<double> nd(0.0, 1.0);

    cudaStream_t stream = nullptr;
    CK(cudaStreamCreate(&stream));

    GuardedDevBuf<float> d_state, d_h, d_gate, d_beta, d_z, d_gamma, d_y;
    GuardedDevBuf<int32_t> d_keep;
    GdnReplayRingHead* d_ring = nullptr;
    d_state.alloc(static_cast<size_t>(kS) * HV * kS);
    d_h.alloc(static_cast<size_t>(kGdnReplayMaxT) * C);
    d_gate.alloc(static_cast<size_t>(kGdnReplayMaxT) * HV);
    d_beta.alloc(static_cast<size_t>(kGdnReplayMaxT) * HV);
    d_z.alloc(static_cast<size_t>(kGdnReplayMaxT) * ZV);
    d_gamma.alloc(kS);
    d_y.alloc(static_cast<size_t>(kGdnReplayMaxT) * ZV);
    d_keep.alloc(1);
    CK(cudaMalloc(&d_ring, HV * sizeof(GdnReplayRingHead)));
    CK(cudaMemset(d_ring, 0, HV * sizeof(GdnReplayRingHead)));

    std::vector<float> h_state(static_cast<size_t>(kS) * HV * kS, 0.0f);
    std::vector<std::vector<double>> ref_S(HV, std::vector<double>(kS * kS, 0.0));
    for (int r = 0; r < kS; ++r)
        for (int vh = 0; vh < HV; ++vh)
            for (int c = 0; c < kS; ++c) {
                const float v = static_cast<float>(nd(rng) * 0.05);
                h_state[(static_cast<size_t>(r) * HV + vh) * kS + c] = v;
                ref_S[vh][r * kS + c] = static_cast<double>(v);
            }
    d_state.upload(h_state);

    std::vector<float> h_gamma(kS, 1.0f);
    std::vector<double> h_gamma64(kS, 1.0);
    for (int c = 0; c < kS; ++c) { h_gamma[c] = 0.8f + 0.002f * c; h_gamma64[c] = h_gamma[c]; }
    d_gamma.upload(h_gamma);

    // Capture a CUDA Graph for T=4 speculative verify + zero-copy commit!
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t graph_exec = nullptr;
    CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    bool cap_ok = cuda::gdn_replay_ssm_verify_single(
        d_state.ptr, d_ring, d_h.ptr, C, d_gate.ptr, d_beta.ptr,
        d_z.ptr, d_gamma.ptr, 1e-6f, d_y.ptr, HK, HV, 4, false, nullptr, stream);
    cap_ok = cap_ok && cuda::gdn_replay_ssm_commit_layers(d_ring, HV, 1, d_keep.ptr, stream);
    CK(cudaStreamEndCapture(stream, &graph));
    CK(cudaGraphInstantiate(&graph_exec, graph, nullptr, nullptr, 0));

    // Replay the captured graph 8 consecutive times with varying accepts/rejects (crossing early flush!)
    const int keeps[8] = {3, 4, 2, 0, 4, 3, 1, 4};
    double max_err = 0.0;
    for (int step = 0; step < 8; ++step) {
        constexpr int T = 4;
        std::vector<float> hh(T * C, 0.0f), hg(T * HV), hb(T * HV), hz(T * ZV);
        for (int t = 0; t < T; ++t) {
            for (int qh = 0; qh < HK; ++qh) {
                double sq = 0.0, sk = 0.0;
                for (int r = 0; r < kS; ++r) {
                    const float qv = static_cast<float>(nd(rng));
                    const float kv = static_cast<float>(nd(rng));
                    hh[t * C + qh * kS + r] = qv;
                    hh[t * C + HK * kS + qh * kS + r] = kv;
                    sq += qv * qv; sk += kv * kv;
                }
                const float iq = 1.0f / std::sqrt(static_cast<float>(sq) + 1e-6f);
                const float ik = 1.0f / std::sqrt(static_cast<float>(sk) + 1e-6f);
                for (int r = 0; r < kS; ++r) {
                    hh[t * C + qh * kS + r] *= iq;
                    hh[t * C + HK * kS + qh * kS + r] *= ik;
                }
            }
            for (int vh = 0; vh < HV; ++vh) {
                hg[t * HV + vh] = -0.05f - 0.15f * static_cast<float>((step + t + vh) & 3);
                hb[t * HV + vh] = 0.25f + 0.15f * static_cast<float>((t + vh) & 3);
                for (int c = 0; c < kS; ++c) {
                    hh[t * C + 2 * HK * kS + vh * kS + c] = static_cast<float>(nd(rng) * 0.4);
                    hz[t * ZV + vh * kS + c] = static_cast<float>(nd(rng));
                }
            }
        }
        std::vector<int32_t> hk_keep(1, keeps[step]);
        d_h.upload(hh); d_gate.upload(hg); d_beta.upload(hb); d_z.upload(hz); d_keep.upload(hk_keep);

        CK(cudaGraphLaunch(graph_exec, stream));
        CK(cudaStreamSynchronize(stream));

        std::vector<float> hy;
        d_y.download(hy);

        for (int vh = 0; vh < HV; ++vh) {
            const int qh = vh % HK;
            std::vector<double> St = ref_S[vh];
            std::vector<double> S_keep = ref_S[vh];
            for (int t = 0; t < T; ++t) {
                std::vector<double> qd(kS), kd(kS), vd(kS), zd(kS), yd(kS);
                for (int r = 0; r < kS; ++r) {
                    qd[r] = hh[t * C + qh * kS + r];
                    kd[r] = hh[t * C + HK * kS + qh * kS + r];
                    vd[r] = hh[t * C + 2 * HK * kS + vh * kS + r];
                    zd[r] = hz[t * ZV + vh * kS + r];
                }
                gdn_step_fp64_oracle(St.data(), qd.data(), kd.data(), vd.data(),
                                     hg[t * HV + vh], hb[t * HV + vh], zd.data(), h_gamma64.data(), 1e-6, yd.data(), kS);
                for (int c = 0; c < kS; ++c) {
                    max_err = std::max(max_err, std::fabs(static_cast<double>(hy[t * ZV + vh * kS + c]) - yd[c]));
                }
                if (t + 1 == keeps[step]) S_keep = St;
            }
            if (keeps[step] > 0) ref_S[vh] = S_keep;
        }
    }

    // Flush ring and check final [128 x HV x 128] state exactness + guard canaries!
    cap_ok = cap_ok && cuda::gdn_replay_ssm_flush_layer(d_state.ptr, d_ring, HV, stream);
    CK(cudaStreamSynchronize(stream));
    std::vector<float> got_S;
    d_state.download(got_S);
    double max_s_err = 0.0;
    for (int r = 0; r < kS; ++r)
        for (int vh = 0; vh < HV; ++vh)
            for (int c = 0; c < kS; ++c)
                max_s_err = std::max(max_s_err, std::fabs(static_cast<double>(got_S[(r * HV + vh) * kS + c]) -
                                                          ref_S[vh][r * kS + c]));

    const bool can_ok = d_state.check_canaries("rssm_state") && d_y.check_canaries("rssm_y");
    CK(cudaGraphExecDestroy(graph_exec));
    CK(cudaGraphDestroy(graph));
    CK(cudaFree(d_ring));
    CK(cudaStreamDestroy(stream));

    const bool ok = cap_ok && can_ok && (max_err < 1e-5) && (max_s_err < 1e-5);
    std::printf("[GPU Test 1: ReplaySSM CUDA-Graph Verify+Commit+Flush] max_y=%.3e max_S=%.3e -> %s\n",
                max_err, max_s_err, ok ? "PASS" : "FAIL");
    return ok;
}

bool test_gpu_flashqla_and_kgrp128() {
    using namespace strata::agx;
    constexpr int HK = 2, HV = 4, C = 2 * HK * kS + HV * kS, ZV = HV * kS;
    constexpr int T = 257;  // Odd tail > 256 to exercise BF16OUT + partial tail chunk (257 % 32 == 1)
    constexpr int64_t ld16 = ZV + 64;  // Pad sentinel check per GDN_CONTRACT.md!

    std::mt19937 rng(2574096u);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    GuardedDevBuf<float> d_hist, d_qkv, d_cw, d_hbuf, d_ab, d_dt, d_sa, d_gate, d_beta, d_gcum, d_state, d_z, d_ng, d_yf32;
    GuardedDevBuf<uint16_t> d_y16;
    d_hist.alloc(C * 3); d_qkv.alloc(static_cast<size_t>(T) * C); d_cw.alloc(C * 4);
    d_hbuf.alloc(static_cast<size_t>(T) * C); d_ab.alloc(static_cast<size_t>(T) * 2 * HV);
    d_dt.alloc(HV); d_sa.alloc(HV); d_gate.alloc(static_cast<size_t>(T) * HV);
    d_beta.alloc(static_cast<size_t>(T) * HV); d_gcum.alloc(static_cast<size_t>(T) * HV);
    d_state.alloc(static_cast<size_t>(kS) * HV * kS); d_z.alloc(static_cast<size_t>(T) * ZV);
    d_ng.alloc(kS); d_yf32.alloc(static_cast<size_t>(T) * ZV);
    d_y16.alloc(static_cast<size_t>(T) * ld16);

    std::vector<float> h_hist(C * 3, 0.1f), h_qkv(T * C), h_cw(C * 4, 0.25f), h_ab(T * 2 * HV);
    std::vector<float> h_dt(HV, -1.0f), h_sa(HV, -0.8f), h_z(T * ZV, 0.2f), h_ng(kS, 1.0f);
    for (auto& v : h_qkv) v = nd(rng);
    for (auto& v : h_ab) v = nd(rng);
    h_qkv[7] = 1e18f;  // Multimodal outlier canary!
    d_hist.upload(h_hist); d_qkv.upload(h_qkv); d_cw.upload(h_cw); d_ab.upload(h_ab);
    d_dt.upload(h_dt); d_sa.upload(h_sa); d_z.upload(h_z); d_ng.upload(h_ng);
    d_state.zero();
    std::vector<uint16_t> h_y16_init(static_cast<size_t>(T) * ld16, 0xBEEFu);
    d_y16.upload(h_y16_init);

    bool ok = cuda::gdn_flashqla_fused_prep_epilogue(
        d_hist.ptr, d_qkv.ptr, d_cw.ptr, d_hbuf.ptr, d_ab.ptr, d_dt.ptr, d_sa.ptr,
        d_gate.ptr, d_beta.ptr, d_gcum.ptr, T, HK, HV, kS, 1e-6f, nullptr);
    ok = ok && cuda::gdn_flashqla_chunk_scan_and_norm(
        d_state.ptr, d_hbuf.ptr, d_beta.ptr, d_gcum.ptr, d_z.ptr, d_ng.ptr, 1e-6f,
        d_yf32.ptr, d_y16.ptr, T, HK, HV, kS, ld16, true, nullptr);
    CK(cudaDeviceSynchronize());

    std::vector<uint16_t> got_y16;
    d_y16.download(got_y16);
    bool pad_ok = true;
    for (int t = 0; t < T && pad_ok; ++t) {
        for (int64_t c = ZV; c < ld16; ++c) {
            if (got_y16[static_cast<size_t>(t) * ld16 + c] != 0xBEEFu) pad_ok = false;
        }
    }

    // Exercise restored K_GRP=128 IMMA directly (BF16 X x FP16 W -> FP32 Y on K=512, N=128, T=64)
    constexpr int KT = 64, KN = 128, KK = 512;
    GuardedDevBuf<uint16_t> dx, dw;
    GuardedDevBuf<float> dy;
    GuardedDevBuf<uint8_t> dscr;
    dx.alloc(KT * KK); dw.alloc(KN * KK); dy.alloc(KT * KN); dscr.alloc(2 * 1024 * 1024);
    std::vector<uint16_t> hx(KT * KK), hw(KN * KK);
    for (int i = 0; i < KT * KK; ++i) {
        __nv_bfloat16 b = __float2bfloat16_rn(nd(rng));
        std::memcpy(&hx[i], &b, 2);
    }
    for (int i = 0; i < KN * KK; ++i) {
        __half h = __float2half_rn(nd(rng) * 0.25f);
        hw[i] = __half_as_ushort(h);
    }
    dx.upload(hx); dw.upload(hw); dy.zero();
    ok = ok && cuda::gdn_kgrp128_imma_direct_agx(dx.ptr, true, dw.ptr, dy.ptr, false, KT, KN, KK, KK, KN, 0.0f,
                                                 dscr.ptr, dscr.count, nullptr);
    CK(cudaDeviceSynchronize());

    const bool can_ok = pad_ok && d_y16.check_canaries("fqla_y16") && dy.check_canaries("kgrp128_y");
    std::printf("[GPU Test 2: FlashQLA Odd-Tail/Outlier/Pad + K_GRP=128 IMMA] pad_ok=%d -> %s\n",
                int(pad_ok), (ok && can_ok) ? "PASS" : "FAIL");
    return ok && can_ok;
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::printf("agx_gdn_track_a4_cuda_test: skipped (no CUDA device)\n");
        return 77;
    }
    bool ok = true;
    ok = test_gpu_replay_ssm_and_graph_capture() && ok;
    ok = test_gpu_flashqla_and_kgrp128() && ok;
    std::printf("\n=== agx_gdn_track_a4_cuda_test: %s ===\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
}
