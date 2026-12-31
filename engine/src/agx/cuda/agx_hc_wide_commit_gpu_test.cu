// src/agx/cuda/agx_hc_wide_commit_gpu_test.cu - Standalone real-upstream GPU parity (`memcmp == 0`),
// 4 KiB dual-canary, CUDA Graph capture + multi-replay, and Cold-L2 A/B benchmark test for:
//   - Suite 1: `hc_soa128_wide_direct_agx` / `try_hc_soa128_wide_agx` vs upstream `fused_gr_read_multi`
//              (repacked via `fused_gr_hc_soa128_repack_inplace`) across T = {9, 12, 16, 17, 24, 32},
//              covering `apply={false,true}`, BF16 & Q8_0 inject, and `q8_mixed={false,true}`.
//   - Suite 2: `commit_mega_stage_direct_agx` vs upstream `copy_i32_from_mapped` + `gdn_conv_commit` +
//              `gdn_step_norm_groups(..., commit=true, state_only=true)` + `copy_from_mapped(tail)` +
//              `native_qsa_indexer_append` + `copy_indexed(ple_hist)` across 3 GDN + 2 QSA + PLE,
//              6 slot runs (`keep = {0, 1, 2, 3, 4}`, paged & unpaged QSA, None & YaRN RoPE scaling).
//   - Suite 3: CUDA Graph capture + mutated-mapped multi-replay parity (`cudaStreamNonBlocking`) +
//              Cold-L2 (128 MiB flush) ABBA microbenchmark (skipped when `AGX_TEST_QUICK_SAN=1`).

#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/env.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/rope_scaling.hpp"
#include "strata/kernels/verify_kernels.hpp"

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
#include <string>
#include <vector>

namespace {

using namespace strata::kernels;
using namespace strata::agx;
using namespace strata::agx::cuda;

constexpr size_t kCanaryBytes = 4096u;
constexpr int kN   = static_cast<int>(strata::core::kCompiledGeometry.n_embd);             // 2048
constexpr int kHC  = static_cast<int>(strata::core::kCompiledGeometry.hc);                 // 4
constexpr int kD   = kN * kHC;                                                             // 8192
constexpr int kLR  = static_cast<int>(strata::core::kCompiledGeometry.hc_lr);              // 256
constexpr int kS   = static_cast<int>(strata::core::kCompiledGeometry.ssm_state_size);     // 128
constexpr int kHK  = static_cast<int>(strata::core::kCompiledGeometry.ssm_k_heads);        // 16
constexpr int kHV  = static_cast<int>(strata::core::kCompiledGeometry.ssm_v_heads);        // 32
constexpr int kC   = static_cast<int>(strata::core::kCompiledGeometry.ssm_conv_channels);  // 8192
constexpr int kID  = static_cast<int>(strata::core::kCompiledGeometry.idx_key_dim);        // 128
constexpr int kIR  = static_cast<int>(strata::core::kCompiledGeometry.idx_block);          // 4
constexpr int kRot = static_cast<int>(strata::core::kCompiledGeometry.n_rot);              // 64

#define CK(expr)                                                                                       \
    do {                                                                                               \
        cudaError_t _e = (expr);                                                                       \
        if (_e != cudaSuccess) {                                                                       \
            std::fprintf(stderr, "FAIL CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
            std::exit(1);                                                                              \
        }                                                                                              \
    } while (0)

void set_env_portable(const char* key, const char* val) {
#if defined(_WIN32)
    _putenv_s(key, val ? val : "");
#else
    if (val) setenv(key, val, 1);
    else unsetenv(key);
#endif
}

template <typename T>
struct GuardedBuf4K {
    uint8_t* raw   = nullptr;
    T*       ptr   = nullptr;
    size_t   count = 0;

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

    void upload(const std::vector<T>& h) {
        if (h.size() != count) alloc(h.size());
        if (!h.empty()) {
            CK(cudaMemcpy(ptr, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
            CK(cudaStreamSynchronize(nullptr));
        }
    }

    void zero() {
        if (ptr && count > 0) {
            CK(cudaMemset(ptr, 0, count * sizeof(T)));
            CK(cudaStreamSynchronize(nullptr));
        }
    }

    std::vector<T> download() const {
        std::vector<T> out(count);
        if (count > 0) CK(cudaMemcpy(out.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
        return out;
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

    void free_buf() {
        if (raw) {
            (void) cudaFree(raw);
            raw = nullptr;
            ptr = nullptr;
            count = 0;
        }
    }

    ~GuardedBuf4K() { free_buf(); }
    GuardedBuf4K() = default;
    GuardedBuf4K(const GuardedBuf4K&) = delete;
    GuardedBuf4K& operator=(const GuardedBuf4K&) = delete;
};

template <typename T>
bool check_memcmp_eq(const std::vector<T>& ref, const std::vector<T>& got, const char* tag) {
    if (ref.size() != got.size()) {
        std::fprintf(stderr, "FAIL SIZE [%s]: ref=%zu got=%zu\n", tag, ref.size(), got.size());
        return false;
    }
    if (ref.empty()) return true;
    if (std::memcmp(ref.data(), got.data(), ref.size() * sizeof(T)) == 0) return true;
    size_t diffs = 0;
    size_t first_idx = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (std::memcmp(&ref[i], &got[i], sizeof(T)) != 0) {
            if (diffs == 0) first_idx = i;
            ++diffs;
        }
    }
    std::fprintf(stderr, "FAIL MEMCMP [%s]: diffs=%zu/%zu first_idx=%zu\n", tag, diffs, ref.size(), first_idx);
    if constexpr (std::is_same_v<T, float>) {
        uint32_t rb = 0, gb = 0;
        std::memcpy(&rb, &ref[first_idx], 4);
        std::memcpy(&gb, &got[first_idx], 4);
        std::fprintf(stderr, "  first diff: ref=%.8g (0x%08x) got=%.8g (0x%08x)\n",
                     ref[first_idx], rb, got[first_idx], gb);
    } else if constexpr (std::is_same_v<T, int32_t>) {
        std::fprintf(stderr, "  first diff: ref=%d got=%d\n", ref[first_idx], got[first_idx]);
    } else if constexpr (std::is_same_v<T, uint8_t>) {
        std::fprintf(stderr, "  first diff: ref=0x%02x got=0x%02x\n",
                     static_cast<unsigned>(ref[first_idx]), static_cast<unsigned>(got[first_idx]));
    }
    return false;
}

std::vector<float> make_rand_f32(size_t n, uint32_t seed, float lo = -1.5f, float hi = 1.5f) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = dist(rng);
    return out;
}

std::vector<uint16_t> make_rand_bf16(size_t n, uint32_t seed, float scale = 0.25f) {
    auto f = make_rand_f32(n, seed, -scale, scale);
    std::vector<uint16_t> out(n);
    for (size_t i = 0; i < n; ++i) {
        uint32_t u = 0;
        std::memcpy(&u, &f[i], 4);
        out[i] = static_cast<uint16_t>(u >> 16);
    }
    return out;
}

__global__ void l2_flush_kernel(uint4* __restrict__ buf, size_t n4, uint32_t salt) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n4) {
        buf[i] = make_uint4(salt, salt ^ 0x55555555u, salt + 1u, salt ^ 0xAAAAAAAAu);
    }
}

void flush_l2(uint4* d_flush, size_t n4, uint32_t salt, cudaStream_t st) {
    const unsigned blocks = static_cast<unsigned>((n4 + 255u) / 256u);
    l2_flush_kernel<<<blocks, 256u, 0, st>>>(d_flush, n4, salt);
    CK(cudaGetLastError());
}

// =================================================================================================
// Suite 1: SoA128 Wide Hyper-Connection Parity (`hc_soa128_wide_direct_agx` vs `fused_gr_read_multi`)
// =================================================================================================
struct HcSoaFixture {
    static constexpr int kMaxT = 32;
    static constexpr size_t kQ8RowBytes = static_cast<size_t>(kN / 32) * 36u;

    uint8_t*  d_q8_down = nullptr;
    uint8_t*  d_q8_up   = nullptr;
    uint8_t*  d_q8_inj  = nullptr;
    uint16_t* d_w_inj   = nullptr;
    float*    d_w_norm  = nullptr;

    std::vector<float> h_R_init;
    std::vector<float> h_bo_prev;
    std::vector<float> h_inj_prev;

    GuardedBuf4K<float>    d_R_ref, d_R_got;
    GuardedBuf4K<float>    d_bo_prev, d_inj_prev;
    GuardedBuf4K<float>    d_lo_ref, d_lo_got;
    GuardedBuf4K<float>    d_rs_ref, d_rs_got;
    GuardedBuf4K<float>    d_inj_out_ref, d_inj_out_got;
    GuardedBuf4K<float>    d_mixed_ref, d_mixed_got;
    GuardedBuf4K<uint8_t>  d_q8_mixed_ref, d_q8_mixed_got;
    GuardedBuf4K<unsigned> d_q8_cnt_ref, d_q8_cnt_got;
    GuardedBuf4K<float>    d_scratch_ref, d_scratch_got;

    void init(cudaStream_t st) {
        const size_t down_nb = static_cast<size_t>(kLR) * (kD / 32);
        const size_t up_nb   = static_cast<size_t>(kD) * (kLR / 32);
        const size_t inj_nb  = static_cast<size_t>(kHC) * (kD / 32);

        auto h_down_bf16 = make_rand_bf16(static_cast<size_t>(kLR) * kD, 101u, 0.35f);
        auto h_up_bf16   = make_rand_bf16(static_cast<size_t>(kD) * kLR, 102u, 0.35f);
        auto h_inj_bf16  = make_rand_bf16(static_cast<size_t>(kHC) * kD, 103u, 0.35f);
        auto h_wnorm     = make_rand_f32(static_cast<size_t>(kD), 104u, 0.5f, 1.5f);

        uint16_t* d_down_bf = nullptr;
        uint16_t* d_up_bf   = nullptr;
        CK(cudaMalloc(&d_down_bf, h_down_bf16.size() * 2u));
        CK(cudaMalloc(&d_up_bf, h_up_bf16.size() * 2u));
        CK(cudaMalloc(&d_w_inj, h_inj_bf16.size() * 2u));
        CK(cudaMalloc(&d_w_norm, h_wnorm.size() * 4u));
        CK(cudaMalloc(&d_q8_down, down_nb * 34u));
        CK(cudaMalloc(&d_q8_up, up_nb * 34u));
        CK(cudaMalloc(&d_q8_inj, inj_nb * 34u));

        CK(cudaMemcpy(d_down_bf, h_down_bf16.data(), h_down_bf16.size() * 2u, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_up_bf, h_up_bf16.data(), h_up_bf16.size() * 2u, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_w_inj, h_inj_bf16.data(), h_inj_bf16.size() * 2u, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_w_norm, h_wnorm.data(), h_wnorm.size() * 4u, cudaMemcpyHostToDevice));
        CK(cudaStreamSynchronize(nullptr));

        fused_gr_quantize_q8_0(d_down_bf, d_q8_down, static_cast<int64_t>(down_nb), st);
        fused_gr_quantize_q8_0(d_up_bf, d_q8_up, static_cast<int64_t>(up_nb), st);
        fused_gr_quantize_q8_0(d_w_inj, d_q8_inj, static_cast<int64_t>(inj_nb), st);
        CK(cudaStreamSynchronize(st));
        CK(cudaFree(d_down_bf));
        CK(cudaFree(d_up_bf));

        if (!fused_gr_hc_soa128_repack_inplace(d_q8_down, kD, kLR, /*is_up=*/false, st) ||
            !fused_gr_hc_soa128_repack_inplace(d_q8_up, kLR, kD, /*is_up=*/true, st)) {
            std::fprintf(stderr, "FAIL: fused_gr_hc_soa128_repack_inplace returned false\n");
            std::exit(1);
        }

        h_R_init   = make_rand_f32(static_cast<size_t>(kMaxT) * kD, 201u, -2.0f, 2.0f);
        h_bo_prev  = make_rand_f32(static_cast<size_t>(kMaxT) * kN, 202u, -1.0f, 1.0f);
        h_inj_prev = make_rand_f32(static_cast<size_t>(kMaxT) * kHC, 203u, -2.0f, 2.0f);

        d_bo_prev.upload(h_bo_prev);
        d_inj_prev.upload(h_inj_prev);
        d_R_ref.alloc(static_cast<size_t>(kMaxT) * kD);
        d_R_got.alloc(static_cast<size_t>(kMaxT) * kD);
        d_lo_ref.alloc(static_cast<size_t>(kMaxT) * kLR);
        d_lo_got.alloc(static_cast<size_t>(kMaxT) * kLR);
        d_rs_ref.alloc(static_cast<size_t>(kMaxT) * kHC);
        d_rs_got.alloc(static_cast<size_t>(kMaxT) * kHC);
        d_inj_out_ref.alloc(static_cast<size_t>(kMaxT) * kHC);
        d_inj_out_got.alloc(static_cast<size_t>(kMaxT) * kHC);
        d_mixed_ref.alloc(static_cast<size_t>(kMaxT) * kN);
        d_mixed_got.alloc(static_cast<size_t>(kMaxT) * kN);
        d_q8_mixed_ref.alloc(static_cast<size_t>(kMaxT) * kQ8RowBytes);
        d_q8_mixed_got.alloc(static_cast<size_t>(kMaxT) * kQ8RowBytes);
        d_q8_cnt_ref.alloc(static_cast<size_t>(kN / 32));
        d_q8_cnt_got.alloc(static_cast<size_t>(kN / 32));
        d_scratch_ref.alloc(static_cast<size_t>(kMaxT) * kD);
        d_scratch_got.alloc(static_cast<size_t>(kMaxT) * kD);
    }

    std::vector<FusedGrArgs> build_args(int T, bool apply, int inj_mode, bool want_q8, bool is_ref) {
        std::vector<FusedGrArgs> args(static_cast<size_t>(T));
        float*    r_ptr   = is_ref ? d_R_ref.ptr : d_R_got.ptr;
        float*    lo_ptr  = is_ref ? d_lo_ref.ptr : d_lo_got.ptr;
        float*    rs_ptr  = is_ref ? d_rs_ref.ptr : d_rs_got.ptr;
        float*    io_ptr  = is_ref ? d_inj_out_ref.ptr : d_inj_out_got.ptr;
        float*    mx_ptr  = is_ref ? d_mixed_ref.ptr : d_mixed_got.ptr;
        uint8_t*  q8_ptr  = is_ref ? d_q8_mixed_ref.ptr : d_q8_mixed_got.ptr;
        unsigned* cnt_ptr = is_ref ? d_q8_cnt_ref.ptr : d_q8_cnt_got.ptr;

        for (int t = 0; t < T; ++t) {
            FusedGrArgs a{};
            a.R          = r_ptr + static_cast<size_t>(t) * kD;
            a.R_out      = apply ? (r_ptr + static_cast<size_t>(t) * kD) : nullptr;
            a.apply      = apply;
            a.bo_prev    = apply ? (d_bo_prev.ptr + static_cast<size_t>(t) * kN) : nullptr;
            a.inj_prev   = apply ? (d_inj_prev.ptr + static_cast<size_t>(t) * kHC) : nullptr;
            a.w_norm     = d_w_norm;
            a.q8_down    = d_q8_down;
            a.q8_up      = d_q8_up;
            a.w_inject   = (inj_mode == 1) ? d_w_inj : nullptr;
            a.q8_inject  = (inj_mode == 2) ? d_q8_inj : nullptr;
            a.inject_out = (inj_mode > 0) ? (io_ptr + static_cast<size_t>(t) * kHC) : nullptr;
            a.eps        = 1e-6f;
            a.lo         = lo_ptr + static_cast<size_t>(t) * kLR;
            a.rs         = rs_ptr + static_cast<size_t>(t) * kHC;
            a.mixed      = mx_ptr + static_cast<size_t>(t) * kN;
            a.q8_mixed   = want_q8 ? (q8_ptr + static_cast<size_t>(t) * kQ8RowBytes) : nullptr;
            a.q8_cnt     = want_q8 ? cnt_ptr : nullptr;
            args[static_cast<size_t>(t)] = a;
        }
        return args;
    }

    bool verify_case(int T, bool apply, int inj_mode, bool want_q8, bool via_hook, cudaStream_t st) {
        d_R_ref.upload(h_R_init);
        d_R_got.upload(h_R_init);
        d_rs_ref.zero();
        d_rs_got.zero();
        d_inj_out_ref.zero();
        d_inj_out_got.zero();
        d_mixed_ref.zero();
        d_mixed_got.zero();
        d_q8_mixed_ref.zero();
        d_q8_mixed_got.zero();
        d_q8_cnt_ref.zero();
        d_q8_cnt_got.zero();
        d_scratch_ref.zero();
        d_scratch_got.zero();

        auto args_ref = build_args(T, apply, inj_mode, want_q8, /*is_ref=*/true);
        auto args_got = build_args(T, apply, inj_mode, want_q8, /*is_ref=*/false);

        set_env_portable("STRATA_HC_SOA128_WIDE", "0");
        reset_env_for_tests();
        const bool ref_q8 = fused_gr_read_multi(args_ref.data(), T, d_scratch_ref.ptr, st);

        bool got_q8 = false;
        if (via_hook) {
            set_env_portable("STRATA_HC_SOA128_WIDE", "1");
            reset_env_for_tests();
            got_q8 = fused_gr_read_multi(args_got.data(), T, d_scratch_got.ptr, st);
        } else {
            const bool ok = hc_soa128_wide_direct_agx(args_got.data(), T, d_scratch_got.ptr, st, &got_q8);
            if (!ok) {
                std::fprintf(stderr, "FAIL: hc_soa128_wide_direct_agx returned false for T=%d\n", T);
                return false;
            }
        }
        CK(cudaStreamSynchronize(st));

        char tag[128];
        std::snprintf(tag, sizeof(tag), "HC T=%d apply=%d inj=%d q8=%d hook=%d",
                      T, int(apply), inj_mode, int(want_q8), int(via_hook));
        if (ref_q8 != got_q8) {
            std::fprintf(stderr, "FAIL Q8_RET [%s]: ref=%d got=%d\n", tag, int(ref_q8), int(got_q8));
            return false;
        }
        bool ok = true;
        ok = ok && check_memcmp_eq(d_mixed_ref.download(), d_mixed_got.download(), tag);
        ok = ok && check_memcmp_eq(d_rs_ref.download(), d_rs_got.download(), tag);
        ok = ok && check_memcmp_eq(d_R_ref.download(), d_R_got.download(), tag);
        if (inj_mode > 0) ok = ok && check_memcmp_eq(d_inj_out_ref.download(), d_inj_out_got.download(), tag);
        if (want_q8) {
            ok = ok && check_memcmp_eq(d_q8_mixed_ref.download(), d_q8_mixed_got.download(), tag);
            ok = ok && check_memcmp_eq(d_q8_cnt_ref.download(), d_q8_cnt_got.download(), tag);
        }
        ok = ok && d_R_got.check_canaries(tag) && d_rs_got.check_canaries(tag) &&
             d_inj_out_got.check_canaries(tag) && d_mixed_got.check_canaries(tag) &&
             d_q8_mixed_got.check_canaries(tag) && d_q8_cnt_got.check_canaries(tag) &&
             d_scratch_got.check_canaries(tag);
        return ok;
    }

    ~HcSoaFixture() {
        if (d_q8_down) { fused_gr_hc_soa128_unregister(d_q8_down); (void) cudaFree(d_q8_down); }
        if (d_q8_up)   { fused_gr_hc_soa128_unregister(d_q8_up); (void) cudaFree(d_q8_up); }
        if (d_q8_inj)  (void) cudaFree(d_q8_inj);
        if (d_w_inj)   (void) cudaFree(d_w_inj);
        if (d_w_norm)  (void) cudaFree(d_w_norm);
    }
};

// =================================================================================================
// Suite 2: Commit Mega-Kernel Parity (`commit_mega_stage_direct_agx` vs real upstream kernels)
// =================================================================================================
struct CommitMegaFixture {
    static constexpr int kRuns = 6;
    static constexpr int kGdn  = 3;
    static constexpr int kQsa  = 2;
    static constexpr int kMaxT = 8;
    static constexpr int kCB   = 2 + kMaxT;      // 10
    static constexpr int kLayerRows = 24;
    static constexpr int kHbase = 4;
    static constexpr int kMaxCells = 64;
    static constexpr int kPooledPages = 32;
    static constexpr int kTS = (kIR - 1) * kID;  // 384
    static constexpr int kHS = 3 * 256;          // 768
    static constexpr uint64_t kGdnConvOff = static_cast<uint64_t>(kS) * kHV * kS;
    static constexpr uint64_t kGdnFloats  = kGdnConvOff + static_cast<uint64_t>(kC) * 3u;

    int first[kRuns] = {0, 3, 6, 8, 12, 15};
    int ntok[kRuns]  = {3, 3, 2, 4, 3, 2};

    int32_t* h_mcommit = nullptr;
    int32_t* m_commit  = nullptr;

    GuardedBuf4K<float>   d_qkv, d_h, d_gate, d_beta, d_idx_raw, d_ple_src, d_z_dummy, d_y_dummy;
    GuardedBuf4K<float>   d_gdn_gamma, d_qsa_wikn[kQsa];
    GuardedBuf4K<float>   d_gdn_ref[kRuns], d_gdn_got[kRuns];
    GuardedBuf4K<int32_t> d_commit_ref[kRuns], d_commit_got[kRuns];
    GuardedBuf4K<float>   d_ple_ref[kRuns], d_ple_got[kRuns];
    GuardedBuf4K<float>   d_tail_src[kQsa * kRuns];
    GuardedBuf4K<float>   d_tail_ref[kQsa * kRuns], d_tail_got[kQsa * kRuns];
    GuardedBuf4K<float>   d_dead_ref[kQsa * kRuns], d_dead_got[kQsa * kRuns];
    GuardedBuf4K<float>   d_pooled_ref[kQsa * kRuns], d_pooled_got[kQsa * kRuns];
    GuardedBuf4K<int32_t> d_bpos_ref[kQsa * kRuns], d_bpos_got[kQsa * kRuns];
    GuardedBuf4K<int32_t> d_ptable[kQsa * kRuns];

    std::vector<float>   init_gdn[kRuns];
    std::vector<float>   init_ple[kRuns];
    std::vector<float>   init_tail[kQsa * kRuns];
    std::vector<float>   init_dead[kQsa * kRuns];
    std::vector<float>   init_pooled[kQsa * kRuns];
    std::vector<int32_t> init_bpos[kQsa * kRuns];

    void init() {
        CK(cudaHostAlloc(&h_mcommit, static_cast<size_t>(kRuns * kCB) * sizeof(int32_t),
                         cudaHostAllocMapped | cudaHostAllocPortable));
        CK(cudaHostGetDevicePointer(&m_commit, h_mcommit, 0));

        d_qkv.upload(make_rand_f32(static_cast<size_t>(kGdn) * kLayerRows * kC, 301u, -1.0f, 1.0f));
        d_h.upload(make_rand_f32(static_cast<size_t>(kGdn) * kLayerRows * kC, 302u, -0.5f, 0.5f));
        d_gate.upload(make_rand_f32(static_cast<size_t>(kGdn) * kLayerRows * kHV, 303u, -1.5f, -0.05f));
        d_beta.upload(make_rand_f32(static_cast<size_t>(kGdn) * kLayerRows * kHV, 304u, 0.05f, 0.95f));
        d_idx_raw.upload(make_rand_f32(static_cast<size_t>(kQsa) * kLayerRows * kID, 305u, -2.0f, 2.0f));
        d_ple_src.upload(make_rand_f32(static_cast<size_t>(kLayerRows) * kHS, 306u, -1.0f, 1.0f));
        d_gdn_gamma.upload(make_rand_f32(static_cast<size_t>(kS), 307u, 0.5f, 1.5f));
        d_z_dummy.alloc(static_cast<size_t>(kLayerRows) * kHV * kS);
        d_y_dummy.alloc(static_cast<size_t>(kLayerRows) * kHV * kS);
        d_z_dummy.zero();
        d_y_dummy.zero();

        for (int ql = 0; ql < kQsa; ++ql) {
            d_qsa_wikn[ql].upload(make_rand_f32(static_cast<size_t>(kID), 310u + ql, 0.5f, 1.5f));
        }

        for (int r = 0; r < kRuns; ++r) {
            init_gdn[r] = make_rand_f32(static_cast<size_t>(kGdn) * kGdnFloats, 400u + r, -0.5f, 0.5f);
            init_ple[r] = make_rand_f32(static_cast<size_t>(kHS), 420u + r, -1.0f, 1.0f);
            d_commit_ref[r].alloc(kCB);
            d_commit_got[r].alloc(kCB);
        }

        for (int ql = 0; ql < kQsa; ++ql) {
            for (int r = 0; r < kRuns; ++r) {
                const int idx = ql * kRuns + r;
                d_tail_src[idx].upload(make_rand_f32(kTS, 500u + idx, -1.5f, 1.5f));
                init_tail[idx]   = make_rand_f32(kTS, 550u + idx, -1.0f, 1.0f);
                init_dead[idx]   = make_rand_f32(kID, 600u + idx, -1.0f, 1.0f);
                init_pooled[idx] = make_rand_f32(static_cast<size_t>(kPooledPages) * kID, 650u + idx, -0.25f, 0.25f);
                init_bpos[idx]   = std::vector<int32_t>{-7};
                std::vector<int32_t> pt(kMaxCells / kIR);
                for (size_t b = 0; b < pt.size(); ++b) {
                    pt[b] = static_cast<int32_t>((b * 3u + static_cast<size_t>(r) + 1u) % kPooledPages);
                }
                d_ptable[idx].upload(pt);
            }
        }
    }

    void reset_state() {
        for (int r = 0; r < kRuns; ++r) {
            d_gdn_ref[r].upload(init_gdn[r]);
            d_gdn_got[r].upload(init_gdn[r]);
            d_ple_ref[r].upload(init_ple[r]);
            d_ple_got[r].upload(init_ple[r]);
            d_commit_ref[r].zero();
            d_commit_got[r].zero();
        }
        for (int idx = 0; idx < kQsa * kRuns; ++idx) {
            d_tail_ref[idx].upload(init_tail[idx]);
            d_tail_got[idx].upload(init_tail[idx]);
            d_dead_ref[idx].upload(init_dead[idx]);
            d_dead_got[idx].upload(init_dead[idx]);
            d_pooled_ref[idx].upload(init_pooled[idx]);
            d_pooled_got[idx].upload(init_pooled[idx]);
            d_bpos_ref[idx].upload(init_bpos[idx]);
            d_bpos_got[idx].upload(init_bpos[idx]);
        }
    }

    void fill_commit_pattern(int pattern_id) {
        std::memset(h_mcommit, 0, static_cast<size_t>(kRuns * kCB) * sizeof(int32_t));
        // Covers keep=0, keep=1, keep=2, keep=3, keep=4, pos=0 spare creation, pos=3 block flush,
        // pos=7/11/15 completions, negative rejected steps, and negative ple_idx.
        const int keeps_a[kRuns] = {0, 1, 2, 4, 3, 1};
        const int keeps_b[kRuns] = {3, 0, 1, 2, 1, 2};
        const int base_pos_a[kRuns] = {0, 2, 6, 0, 9, 15};
        const int base_pos_b[kRuns] = {5, 12, 3, 14, 0, 18};
        const int* keeps = (pattern_id == 0) ? keeps_a : keeps_b;
        const int* bpos  = (pattern_id == 0) ? base_pos_a : base_pos_b;

        for (int r = 0; r < kRuns; ++r) {
            int32_t* row = h_mcommit + r * kCB;
            const int kp = std::min(keeps[r], ntok[r]);
            row[0] = kp;
            row[1] = (kp > 0) ? (kp - 1) : -1;
            for (int u = 0; u < ntok[r]; ++u) {
                row[2 + u] = (u < kp) ? (bpos[r] + u) : -1;
            }
        }
    }

    CommitMegaParamAgx build_param(const RopeScaling& rs) {
        CommitMegaParamAgx p{};
        p.gdn_floats      = kGdnFloats;
        p.gdn_conv_off    = kGdnConvOff;
        p.gdn_layer_rows  = kLayerRows;
        p.qsa_layer_rows  = kLayerRows;
        p.commit_stride   = kCB;
        p.idx_block       = kIR;
        p.idx_key_dim     = kID;
        p.idx_rot_dim     = kRot;
        p.page_size       = kIR;
        p.ple_hist_floats = kHS;
        p.eps             = 1e-6f;
        const auto rka    = rs.kernel_args(kRot);
        p.rope_freq_base   = static_cast<float>(rs.freq_base);
        p.rope_freq_scale  = rka.freq_scale;
        p.rope_corr_low    = rka.corr_low;
        p.rope_corr_high   = rka.corr_high;
        p.rope_ext_factor  = rka.ext_factor;
        p.rope_attn_factor = rka.attn_factor;
        p.conv_channels   = kC;
        p.h_k             = kHK;
        p.h_v             = kHV;
        p.n_runs          = kRuns;
        p.n_gdn           = kGdn;
        p.n_qsa           = kQsa;
        p.n_qsa_entries   = kQsa * kRuns;
        p.has_ple         = 1;
        p.mirror_commit   = 1;

        p.qkv_base     = d_qkv.ptr + static_cast<size_t>(kHbase) * kC;
        p.h_base       = d_h.ptr + static_cast<size_t>(kHbase) * kC;
        p.gate_base    = d_gate.ptr + static_cast<size_t>(kHbase) * kHV;
        p.beta_base    = d_beta.ptr + static_cast<size_t>(kHbase) * kHV;
        p.idx_raw_base = d_idx_raw.ptr + static_cast<size_t>(kHbase) * kID;
        p.ple_hist_src = d_ple_src.ptr;

        for (int r = 0; r < kRuns; ++r) {
            auto& rd = p.runs[r];
            rd.gdn_state_base = d_gdn_got[r].ptr;
            rd.commit_dst     = d_commit_got[r].ptr;
            rd.commit_src     = m_commit + r * kCB;
            rd.ple_hist_dst   = d_ple_got[r].ptr;
            rd.first          = first[r];
            rd.ntok           = ntok[r];
            rd.ple_row_off    = kHbase + first[r];
        }

        int ei = 0;
        for (int ql = 0; ql < kQsa; ++ql) {
            p.qsa_wikn[ql] = d_qsa_wikn[ql].ptr;
            for (int r = 0; r < kRuns; ++r) {
                const int idx = ql * kRuns + r;
                const bool paged = ((ql + r) & 1) != 0;  // mix paged and unpaged.
                auto& e = p.qsa[ei++];
                e.tail        = d_tail_got[idx].ptr;
                e.dead        = d_dead_got[idx].ptr;
                e.pooled      = d_pooled_got[idx].ptr;
                e.block_pos   = d_bpos_got[idx].ptr;
                e.page_table  = paged ? d_ptable[idx].ptr : nullptr;
                e.tail_src    = d_tail_src[idx].ptr;
                e.total_pages = paged ? kPooledPages : 0;
                e.max_cells   = kMaxCells;
                e.qsa_layer   = static_cast<int16_t>(ql);
                e.run_idx     = static_cast<int16_t>(r);
            }
        }
        return p;
    }

    void run_upstream_ref(const RopeScaling& rs, cudaStream_t st) {
        QsaShapes qs{};
        qs.idx_dim   = kID;
        qs.idx_block = kIR;
        qs.n_rot     = kRot;
        qs.page_size = kIR;

        for (int r = 0; r < kRuns; ++r) {
            copy_i32_from_mapped(d_commit_ref[r].ptr, m_commit + r * kCB, kCB, st);
        }

        for (int gl = 0; gl < kGdn; ++gl) {
            const size_t row0 = static_cast<size_t>(gl) * kLayerRows + kHbase;
            GdnGroups gg{};
            gg.n = kRuns;
            for (int r = 0; r < kRuns; ++r) {
                float* st_l = d_gdn_ref[r].ptr + static_cast<size_t>(gl) * kGdnFloats;
                gdn_conv_commit(st_l + kGdnConvOff,
                                d_qkv.ptr + (row0 + static_cast<size_t>(first[r])) * kC,
                                kC, d_commit_ref[r].ptr, st);
                gg.state[r] = st_l;
                gg.keep[r]  = d_commit_ref[r].ptr;
                gg.first[r] = first[r];
                gg.ntok[r]  = ntok[r];
            }
            gdn_step_norm_groups(gg,
                                 d_h.ptr + row0 * kC, kC,
                                 d_gate.ptr + row0 * kHV,
                                 d_beta.ptr + row0 * kHV,
                                 d_z_dummy.ptr, d_gdn_gamma.ptr, 1e-6f, d_y_dummy.ptr,
                                 kHK, kHV, /*commit=*/true, st, /*state_only=*/true);
        }

        for (int ql = 0; ql < kQsa; ++ql) {
            const size_t qrow0 = static_cast<size_t>(ql) * kLayerRows + kHbase;
            for (int r = 0; r < kRuns; ++r) {
                const int idx = ql * kRuns + r;
                const bool paged = ((ql + r) & 1) != 0;
                copy_from_mapped(d_tail_ref[idx].ptr, d_tail_src[idx].ptr, kTS, st);
                QsaIndexerBuffers ib{};
                ib.tail         = d_tail_ref[idx].ptr;
                ib.dead         = d_dead_ref[idx].ptr;
                ib.pooled       = d_pooled_ref[idx].ptr;
                ib.block_pos    = d_bpos_ref[idx].ptr;
                ib.page_table   = paged ? d_ptable[idx].ptr : nullptr;
                ib.pooled_pages = paged ? kPooledPages : 0;
                for (int u = 0; u < ntok[r]; ++u) {
                    native_qsa_indexer_append(
                        d_idx_raw.ptr + (qrow0 + static_cast<size_t>(first[r] + u)) * kID,
                        d_commit_ref[r].ptr + 2 + u, 0,
                        d_qsa_wikn[ql].ptr, 1e-6f, ib, qs, kMaxCells, rs, st);
                }
            }
        }

        for (int r = 0; r < kRuns; ++r) {
            copy_indexed(d_ple_ref[r].ptr,
                         d_ple_src.ptr + static_cast<size_t>(kHbase + first[r]) * kHS,
                         kHS, d_commit_ref[r].ptr + 1, kHS, st);
        }
    }

    bool compare_all(const char* tag) const {
        bool ok = true;
        for (int r = 0; r < kRuns; ++r) {
            char sub[128];
            std::snprintf(sub, sizeof(sub), "%s commit[r=%d]", tag, r);
            ok = ok && check_memcmp_eq(d_commit_ref[r].download(), d_commit_got[r].download(), sub);
            ok = ok && d_commit_got[r].check_canaries(sub);

            std::snprintf(sub, sizeof(sub), "%s gdn[r=%d]", tag, r);
            ok = ok && check_memcmp_eq(d_gdn_ref[r].download(), d_gdn_got[r].download(), sub);
            ok = ok && d_gdn_got[r].check_canaries(sub);

            std::snprintf(sub, sizeof(sub), "%s ple[r=%d]", tag, r);
            ok = ok && check_memcmp_eq(d_ple_ref[r].download(), d_ple_got[r].download(), sub);
            ok = ok && d_ple_got[r].check_canaries(sub);
        }
        for (int idx = 0; idx < kQsa * kRuns; ++idx) {
            char sub[128];
            std::snprintf(sub, sizeof(sub), "%s qsa_tail[%d]", tag, idx);
            ok = ok && check_memcmp_eq(d_tail_ref[idx].download(), d_tail_got[idx].download(), sub);
            ok = ok && d_tail_got[idx].check_canaries(sub);

            std::snprintf(sub, sizeof(sub), "%s qsa_dead[%d]", tag, idx);
            ok = ok && check_memcmp_eq(d_dead_ref[idx].download(), d_dead_got[idx].download(), sub);
            ok = ok && d_dead_got[idx].check_canaries(sub);

            std::snprintf(sub, sizeof(sub), "%s qsa_pooled[%d]", tag, idx);
            ok = ok && check_memcmp_eq(d_pooled_ref[idx].download(), d_pooled_got[idx].download(), sub);
            ok = ok && d_pooled_got[idx].check_canaries(sub);

            std::snprintf(sub, sizeof(sub), "%s qsa_bpos[%d]", tag, idx);
            ok = ok && check_memcmp_eq(d_bpos_ref[idx].download(), d_bpos_got[idx].download(), sub);
            ok = ok && d_bpos_got[idx].check_canaries(sub);
        }
        return ok;
    }

    ~CommitMegaFixture() {
        if (h_mcommit) (void) cudaFreeHost(h_mcommit);
    }
};

}  // namespace

int main() {
    set_env_portable("STRATA_HC_SOA128", "1");
    set_env_portable("STRATA_HC_WIDE", "0");
    set_env_portable("STRATA_HC_WIDE_FUSED", "0");
    set_env_portable("STRATA_HC_SOA128_WIDE", "0");
    set_env_portable("STRATA_FUSE_COMMIT_MEGA", "0");
    reset_env_for_tests();

    int dev = 0;
    CK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, dev));
    std::printf("[agx_hc_wide_commit_gpu_test] device=%d (%s, sm_%d%d)\n",
                dev, prop.name, prop.major, prop.minor);

    cudaStream_t st = nullptr;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    const bool quick_san = (std::getenv("AGX_TEST_QUICK_SAN") != nullptr &&
                            std::atoi(std::getenv("AGX_TEST_QUICK_SAN")) != 0);

    // ---- Suite 1: SoA128 Wide HC Parity ----
    if (hc_soa128_wide_enabled_agx()) {
        std::fprintf(stderr, "FAIL: hc_soa128_wide_enabled_agx() must default to false\n");
        return 1;
    }
    HcSoaFixture hc;
    hc.init(st);
    const int test_ts[] = {9, 12, 16, 17, 24, 32};
    for (int T : test_ts) {
        if (!hc.verify_case(T, /*apply=*/true,  /*inj=*/1, /*q8=*/true,  /*hook=*/false, st)) return 1;
        if (!hc.verify_case(T, /*apply=*/false, /*inj=*/0, /*q8=*/false, /*hook=*/false, st)) return 1;
    }
    if (!hc.verify_case(16, /*apply=*/true, /*inj=*/2, /*q8=*/true, /*hook=*/false, st)) return 1;
    if (!hc.verify_case(24, /*apply=*/true, /*inj=*/1, /*q8=*/true, /*hook=*/true,  st)) return 1;
    std::printf("[PASS] Suite 1: hc_soa128_wide_direct_agx + hook (T=9,12,16,17,24,32, BF16/Q8 inj, Q8_1) memcmp == 0\n");

    // ---- Suite 2: Commit Mega-Kernel Parity ----
    CommitMegaFixture cm;
    cm.init();

    RopeScaling rs_none{};
    rs_none.type = RopeScalingType::None;
    rs_none.freq_base = 1e7;

    RopeScaling rs_yarn{};
    rs_yarn.type = RopeScalingType::YaRN;
    rs_yarn.freq_base = 1e7;
    rs_yarn.factor = 4.0;
    rs_yarn.orig_ctx = 65536.0;
    rs_yarn.ext_factor = 1.0;
    rs_yarn.attn_factor = 1.0;
    rs_yarn.beta_fast = 32.0;
    rs_yarn.beta_slow = 1.0;

    for (int mode = 0; mode < 2; ++mode) {
        const RopeScaling& rs = (mode == 0) ? rs_none : rs_yarn;
        cm.reset_state();
        cm.fill_commit_pattern(mode);
        auto param = cm.build_param(rs);
        if (mode == 0) {
            set_env_portable("STRATA_FUSE_COMMIT_MEGA", "0");
            reset_env_for_tests();
            if (try_commit_mega_stage_agx(param, st)) {
                std::fprintf(stderr, "FAIL: try_commit_mega_stage_agx must return false when flag=0\n");
                return 1;
            }
        }
        cm.run_upstream_ref(rs, st);
        if (mode == 1) {
            set_env_portable("STRATA_FUSE_COMMIT_MEGA", "1");
            reset_env_for_tests();
            if (!try_commit_mega_stage_agx(param, st)) {
                std::fprintf(stderr, "FAIL: try_commit_mega_stage_agx returned false when flag=1\n");
                return 1;
            }
        } else if (!commit_mega_stage_direct_agx(param, st)) {
            std::fprintf(stderr, "FAIL: commit_mega_stage_direct_agx returned false (mode=%d)\n", mode);
            return 1;
        }
        CK(cudaStreamSynchronize(st));
        if (!cm.compare_all(mode == 0 ? "CommitMega-None" : "CommitMega-YaRN")) return 1;
    }
    std::printf("[PASS] Suite 2: commit_mega_stage_direct_agx (3 GDN + 2 QSA paged/unpaged + PLE, 6 runs, None+YaRN) memcmp == 0\n");

    // ---- Suite 3a: CUDA Graph Capture + Multi-Replay Parity ----
    {
        // HC Wide Graph Capture (T=24)
        const int T = 24;
        hc.d_R_ref.upload(hc.h_R_init);
        hc.d_R_got.upload(hc.h_R_init);
        hc.d_q8_cnt_ref.zero();
        hc.d_q8_cnt_got.zero();
        auto args_ref = hc.build_args(T, true, 1, true, true);
        auto args_got = hc.build_args(T, true, 1, true, false);

        cudaGraph_t g_hc = nullptr;
        cudaGraphExec_t ge_hc = nullptr;
        bool q8_cap = false;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        const bool ok_cap = hc_soa128_wide_direct_agx(args_got.data(), T, hc.d_scratch_got.ptr, st, &q8_cap);
        CK(cudaStreamEndCapture(st, &g_hc));
        if (!ok_cap || !q8_cap) {
            std::fprintf(stderr, "FAIL: HC wide graph capture failed\n");
            return 1;
        }
        CK(cudaGraphInstantiate(&ge_hc, g_hc, nullptr, nullptr, 0));

        set_env_portable("STRATA_HC_SOA128_WIDE", "0");
        reset_env_for_tests();
        for (int rep = 0; rep < 2; ++rep) {
            hc.d_R_ref.upload(hc.h_R_init);
            hc.d_R_got.upload(hc.h_R_init);
            hc.d_mixed_ref.zero();
            hc.d_mixed_got.zero();
            hc.d_q8_mixed_ref.zero();
            hc.d_q8_mixed_got.zero();
            fused_gr_read_multi(args_ref.data(), T, hc.d_scratch_ref.ptr, st);
            CK(cudaGraphLaunch(ge_hc, st));
            CK(cudaStreamSynchronize(st));
            if (!check_memcmp_eq(hc.d_mixed_ref.download(), hc.d_mixed_got.download(), "HC-Graph-mixed") ||
                !check_memcmp_eq(hc.d_R_ref.download(), hc.d_R_got.download(), "HC-Graph-R") ||
                !check_memcmp_eq(hc.d_q8_mixed_ref.download(), hc.d_q8_mixed_got.download(), "HC-Graph-q8")) {
                return 1;
            }
        }
        CK(cudaGraphExecDestroy(ge_hc));
        CK(cudaGraphDestroy(g_hc));

        // Commit Mega Graph Capture + Mutated Mapped-Host Replay #1 & #2
        auto param = cm.build_param(rs_none);
        cudaGraph_t g_cm = nullptr;
        cudaGraphExec_t ge_cm = nullptr;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        const bool ok_cm_cap = commit_mega_stage_direct_agx(param, st);
        CK(cudaStreamEndCapture(st, &g_cm));
        if (!ok_cm_cap) {
            std::fprintf(stderr, "FAIL: CommitMega graph capture failed\n");
            return 1;
        }
        CK(cudaGraphInstantiate(&ge_cm, g_cm, nullptr, nullptr, 0));

        for (int rep = 0; rep < 2; ++rep) {
            cm.reset_state();
            cm.fill_commit_pattern(rep);
            cm.run_upstream_ref(rs_none, st);
            CK(cudaGraphLaunch(ge_cm, st));
            CK(cudaStreamSynchronize(st));
            if (!cm.compare_all(rep == 0 ? "CommitMega-Graph-Rep0" : "CommitMega-Graph-Rep1")) return 1;
        }
        CK(cudaGraphExecDestroy(ge_cm));
        CK(cudaGraphDestroy(g_cm));
        std::printf("[PASS] Suite 3a: CUDA Graph capture + multi-replay parity (HC Wide + Commit Mega) memcmp == 0\n");
    }

    // ---- Suite 3b: Cold-L2 ABBA Microbenchmark ----
    if (!quick_san) {
        constexpr size_t kFlushBytes = 128ull * 1024ull * 1024ull;
        constexpr size_t kFlushN4    = kFlushBytes / sizeof(uint4);
        uint4* d_flush = nullptr;
        CK(cudaMalloc(&d_flush, kFlushBytes));
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        CK(cudaEventCreate(&ev0));
        CK(cudaEventCreate(&ev1));

        auto measure_us = [&](auto fn, int iters, uint32_t salt_base) -> float {
            std::vector<float> times;
            times.reserve(static_cast<size_t>(iters));
            for (int it = 0; it < iters; ++it) {
                flush_l2(d_flush, kFlushN4, salt_base + static_cast<uint32_t>(it), st);
                CK(cudaEventRecord(ev0, st));
                fn();
                CK(cudaEventRecord(ev1, st));
                CK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CK(cudaEventElapsedTime(&ms, ev0, ev1));
                times.push_back(ms * 1000.0f);
            }
            std::sort(times.begin(), times.end());
            return times[times.size() / 2];
        };

        set_env_portable("STRATA_HC_SOA128_WIDE", "0");
        reset_env_for_tests();
        for (int T : {16, 32}) {
            auto a_ref = hc.build_args(T, true, 1, true, true);
            auto a_got = hc.build_args(T, true, 1, true, false);
            bool q8 = false;
            const float a1 = measure_us([&]() { fused_gr_read_multi(a_ref.data(), T, hc.d_scratch_ref.ptr, st); }, 11, 10u);
            const float b1 = measure_us([&]() { hc_soa128_wide_direct_agx(a_got.data(), T, hc.d_scratch_got.ptr, st, &q8); }, 11, 30u);
            const float b2 = measure_us([&]() { hc_soa128_wide_direct_agx(a_got.data(), T, hc.d_scratch_got.ptr, st, &q8); }, 11, 50u);
            const float a2 = measure_us([&]() { fused_gr_read_multi(a_ref.data(), T, hc.d_scratch_ref.ptr, st); }, 11, 70u);
            const float base_us = 0.5f * (a1 + a2);
            const float opt_us  = 0.5f * (b1 + b2);
            std::printf("[BENCH Cold-L2] HC SoA128 Wide T=%d: upstream=%.2f us, wide=%.2f us, speedup=%.2fx\n",
                        T, base_us, opt_us, base_us / std::max(opt_us, 0.01f));
        }

        cm.fill_commit_pattern(0);
        auto cm_param = cm.build_param(rs_none);
        const float ca1 = measure_us([&]() { cm.run_upstream_ref(rs_none, st); }, 11, 110u);
        const float cb1 = measure_us([&]() { commit_mega_stage_direct_agx(cm_param, st); }, 11, 130u);
        const float cb2 = measure_us([&]() { commit_mega_stage_direct_agx(cm_param, st); }, 11, 150u);
        const float ca2 = measure_us([&]() { cm.run_upstream_ref(rs_none, st); }, 11, 170u);
        const float cm_base = 0.5f * (ca1 + ca2);
        const float cm_opt  = 0.5f * (cb1 + cb2);
        std::printf("[BENCH Cold-L2] Commit Mega (3 GDN + 2 QSA + PLE, 6 runs): upstream=%.2f us, mega=%.2f us, speedup=%.2fx\n",
                    cm_base, cm_opt, cm_base / std::max(cm_opt, 0.01f));

        CK(cudaEventDestroy(ev0));
        CK(cudaEventDestroy(ev1));
        CK(cudaFree(d_flush));
    } else {
        std::printf("[SKIP] Suite 3b Cold-L2 microbenchmark skipped under AGX_TEST_QUICK_SAN=1\n");
    }

    CK(cudaStreamDestroy(st));
    std::printf("[ALL PASS] agx_hc_wide_commit_gpu_test\n");
    return 0;
}
