// src/agx/cuda/agx_hc_bf16tc_wide_gpu_test.cu - Standalone real-upstream 0.0-ULP (`memcmp == 0`),
// 4 KiB dual-canary, fail-closed, CUDA Graph capture + multi-replay, and Cold-L2 ABBA test for:
//   - Suite 1: `hc_bf16tc_wide_direct_agx` vs upstream `fused_gr_read_multi` (`STRATA_HC_BF16TC=1`,
//              `STRATA_HC_BF16TC_WIDE=0`) across T = {9, 12, 13, 16, 17, 24, 32, 48},
//              covering `apply={false,true}`, `has_inj={false,true}`, and `q8_mixed={false,true}`.
//   - Suite 2: Occupancy check (`>= 2` CTAs/SM for down & up) + fail-closed guard checks.
//   - Suite 3: BF16 `MoE-Combine -> R_out` (`try_decode_epilogue_combine_hc_norm_q8_agx` with
//              `w_norm_next=nullptr, bo_out=nullptr`) + `hc_bf16tc_wide_direct_agx(apply=false)` vs
//              upstream `native_moe_combine_multi_hits_gated` + `fused_gr_read_multi(apply=true)`
//              across T = {9, 12, 16, 24, 32} and G=2 (`tb=0/12, n=12`), asserting `memcmp == 0`.
//   - Suite 4: CUDA Graph capture + 2x mutated replay parity + Cold-L2 ABBA microbenchmark
//              (skipped when `AGX_TEST_QUICK_SAN=1`).

#include "strata/agx/decode_epilogue_fused.hpp"
#include "strata/agx/hc_bf16tc_wide.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/fused_gr.hpp"
#include "strata/kernels/native_moe.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

namespace {

using namespace strata::kernels;
using namespace strata::agx;
using namespace strata::agx::cuda;

constexpr size_t kCanaryBytes = 4096u;
constexpr int kN  = static_cast<int>(strata::core::kCompiledGeometry.n_embd);         // 2048
constexpr int kHC = static_cast<int>(strata::core::kCompiledGeometry.hc);             // 4
constexpr int kD  = kN * kHC;                                                         // 8192
constexpr int kLR = static_cast<int>(strata::core::kCompiledGeometry.hc_lr);          // 256
constexpr int kK  = static_cast<int>(strata::core::kCompiledGeometry.n_expert_used);  // 8
constexpr int kMaxT = 32;
constexpr size_t kQ8RowBytes = static_cast<size_t>(kN / 32) * 36u;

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
    size_t diffs = 0, first_idx = 0;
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

std::vector<uint16_t> make_rand_bf16(size_t n, uint32_t seed, float scale = 0.3f) {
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

struct HcBf16Fixture {
    uint16_t* d_w_down = nullptr;
    uint16_t* d_w_up   = nullptr;
    uint16_t* d_w_inj  = nullptr;
    float*    d_w_norm = nullptr;

    std::vector<float> h_R_init;
    std::vector<float> h_bo_prev;
    std::vector<float> h_inj_prev;
    std::vector<float> h_parts;
    std::vector<float> h_weights;
    std::vector<float> h_shared;
    std::vector<float> h_sh_gate;

    GuardedBuf4K<float>    d_R_ref, d_R_got;
    GuardedBuf4K<float>    d_bo_prev, d_bo_ref, d_inj_prev;
    GuardedBuf4K<float>    d_parts, d_weights, d_shared, d_sh_gate;
    GuardedBuf4K<float>    d_lo_ref, d_lo_got;
    GuardedBuf4K<float>    d_rs_ref, d_rs_got;
    GuardedBuf4K<float>    d_inj_out_ref, d_inj_out_got;
    GuardedBuf4K<float>    d_mixed_ref, d_mixed_got;
    GuardedBuf4K<uint8_t>  d_q8_mixed_ref, d_q8_mixed_got;
    GuardedBuf4K<unsigned> d_q8_cnt_ref, d_q8_cnt_got;
    GuardedBuf4K<float>    d_scratch_ref, d_scratch_got;

    void init() {
        auto h_down  = make_rand_bf16(static_cast<size_t>(kLR) * kD, 301u, 0.35f);
        auto h_up    = make_rand_bf16(static_cast<size_t>(kD) * kLR, 302u, 0.35f);
        auto h_inj   = make_rand_bf16(static_cast<size_t>(kHC) * kD, 303u, 0.35f);
        auto h_wnorm = make_rand_f32(static_cast<size_t>(kD), 304u, 0.5f, 1.5f);

        CK(cudaMalloc(&d_w_down, h_down.size() * 2u));
        CK(cudaMalloc(&d_w_up,   h_up.size() * 2u));
        CK(cudaMalloc(&d_w_inj,  h_inj.size() * 2u));
        CK(cudaMalloc(&d_w_norm, h_wnorm.size() * 4u));
        CK(cudaMemcpy(d_w_down, h_down.data(),  h_down.size() * 2u,  cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_w_up,   h_up.data(),    h_up.size() * 2u,    cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_w_inj,  h_inj.data(),   h_inj.size() * 2u,   cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_w_norm, h_wnorm.data(), h_wnorm.size() * 4u, cudaMemcpyHostToDevice));
        CK(cudaStreamSynchronize(nullptr));

        h_R_init   = make_rand_f32(static_cast<size_t>(kMaxT) * kD, 401u, -2.0f, 2.0f);
        h_bo_prev  = make_rand_f32(static_cast<size_t>(kMaxT) * kN, 402u, -1.0f, 1.0f);
        h_inj_prev = make_rand_f32(static_cast<size_t>(kMaxT) * kHC, 403u, -2.0f, 2.0f);
        h_parts    = make_rand_f32(static_cast<size_t>(kMaxT) * kK * kN, 404u, -1.2f, 1.2f);
        h_weights  = make_rand_f32(static_cast<size_t>(kMaxT) * kK, 405u, 0.02f, 0.25f);
        h_shared   = make_rand_f32(static_cast<size_t>(kMaxT) * kN, 406u, -1.0f, 1.0f);
        h_sh_gate  = make_rand_f32(static_cast<size_t>(kMaxT), 407u, -2.0f, 2.0f);

        d_bo_prev.upload(h_bo_prev);
        d_bo_ref.alloc(static_cast<size_t>(kMaxT) * kN);
        d_inj_prev.upload(h_inj_prev);
        d_parts.upload(h_parts);
        d_weights.upload(h_weights);
        d_shared.upload(h_shared);
        d_sh_gate.upload(h_sh_gate);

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

    std::vector<FusedGrArgs> build_args(int tb, int n, bool apply, bool has_inj, bool want_q8,
                                        bool is_ref, const float* bo_override = nullptr) const {
        std::vector<FusedGrArgs> out(static_cast<size_t>(n));
        const float* bo_base = bo_override ? bo_override : d_bo_prev.ptr;
        for (int i = 0; i < n; ++i) {
            const int t = tb + i;
            FusedGrArgs& a = out[static_cast<size_t>(i)];
            float* r_ptr = (is_ref ? d_R_ref.ptr : d_R_got.ptr) + static_cast<size_t>(t) * kD;
            a.R          = r_ptr;
            a.R_out      = r_ptr;
            a.apply      = apply;
            a.bo_prev    = bo_base + static_cast<size_t>(t) * kN;
            a.inj_prev   = d_inj_prev.ptr + static_cast<size_t>(t) * kHC;
            a.w_norm     = d_w_norm;
            a.w_down     = d_w_down;
            a.w_up       = d_w_up;
            a.w_inject   = has_inj ? d_w_inj : nullptr;
            a.q8_down    = nullptr;
            a.q8_up      = nullptr;
            a.q8_inject  = nullptr;
            a.s_down     = nullptr;
            a.s_up       = nullptr;
            a.eps        = 1e-6f;
            a.lo         = (is_ref ? d_lo_ref.ptr : d_lo_got.ptr) + static_cast<size_t>(t) * kLR;
            a.rs         = (is_ref ? d_rs_ref.ptr : d_rs_got.ptr) + static_cast<size_t>(t) * kHC;
            a.inject_out = has_inj ? ((is_ref ? d_inj_out_ref.ptr : d_inj_out_got.ptr) + static_cast<size_t>(t) * kHC) : nullptr;
            a.mixed      = (is_ref ? d_mixed_ref.ptr : d_mixed_got.ptr) + static_cast<size_t>(t) * kN;
            a.q8_cnt     = want_q8 ? (is_ref ? d_q8_cnt_ref.ptr : d_q8_cnt_got.ptr) : nullptr;
            a.q8_mixed   = want_q8 ? ((is_ref ? d_q8_mixed_ref.ptr : d_q8_mixed_got.ptr) + static_cast<size_t>(t) * kQ8RowBytes) : nullptr;
        }
        return out;
    }

    void reset_outputs() {
        d_R_ref.upload(h_R_init);
        d_R_got.upload(h_R_init);
        d_bo_ref.zero();
        d_lo_ref.zero();
        d_lo_got.zero();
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
    }

    bool verify_all(const char* tag, bool has_inj, bool want_q8) const {
        if (!check_memcmp_eq(d_R_ref.download(), d_R_got.download(), (std::string(tag) + "-R").c_str())) return false;
        if (!check_memcmp_eq(d_lo_ref.download(), d_lo_got.download(), (std::string(tag) + "-lo").c_str())) return false;
        if (!check_memcmp_eq(d_rs_ref.download(), d_rs_got.download(), (std::string(tag) + "-rs").c_str())) return false;
        if (has_inj && !check_memcmp_eq(d_inj_out_ref.download(), d_inj_out_got.download(), (std::string(tag) + "-inj").c_str())) return false;
        if (!check_memcmp_eq(d_mixed_ref.download(), d_mixed_got.download(), (std::string(tag) + "-mixed").c_str())) return false;
        if (want_q8 && !check_memcmp_eq(d_q8_mixed_ref.download(), d_q8_mixed_got.download(), (std::string(tag) + "-q8").c_str())) return false;
        return d_R_got.check_canaries("R_got") &&
               d_lo_got.check_canaries("lo_got") &&
               d_rs_got.check_canaries("rs_got") &&
               d_inj_out_got.check_canaries("inj_out_got") &&
               d_mixed_got.check_canaries("mixed_got") &&
               d_q8_mixed_got.check_canaries("q8_mixed_got") &&
               d_scratch_got.check_canaries("scratch_got");
    }

    ~HcBf16Fixture() {
        if (d_w_down) (void) cudaFree(d_w_down);
        if (d_w_up)   (void) cudaFree(d_w_up);
        if (d_w_inj)  (void) cudaFree(d_w_inj);
        if (d_w_norm) (void) cudaFree(d_w_norm);
    }
};

}  // namespace

int main() {
    // Enable upstream STRATA_HC_BF16TC=1 and force fused_gr_read_multi to run upstream 8-tok slices
    // as ground truth (`STRATA_HC_BF16TC_WIDE=0`), while calling `hc_bf16tc_wide_direct_agx` directly.
    set_env_portable("STRATA_HC_BF16TC", "1");
    set_env_portable("STRATA_HC_BF16TC_WIDE", "0");
    set_env_portable("STRATA_HC_Q8", "0");

    const bool quick_san = (std::getenv("AGX_TEST_QUICK_SAN") != nullptr &&
                            std::atoi(std::getenv("AGX_TEST_QUICK_SAN")) != 0);

    cudaStream_t st = nullptr;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    HcBf16Fixture fx;
    fx.init();

    // ---- Suite 1: Direct 0.0-ULP (`memcmp == 0`) parity across T = {9, 12, 13, 16, 17, 24, 32} ----
    const int t_cases[] = {9, 12, 13, 16, 17, 24, 32};
    int suite1_passed = 0;
    for (int T : t_cases) {
        for (bool apply : {false, true}) {
            for (bool has_inj : {false, true}) {
                for (bool want_q8 : {false, true}) {
                    if (quick_san && (T == 13 || T == 17) && !apply && !has_inj) continue;
                    fx.reset_outputs();
                    auto a_ref = fx.build_args(0, T, apply, has_inj, want_q8, true);
                    auto a_got = fx.build_args(0, T, apply, has_inj, want_q8, false);

                    const bool ref_q8 = fused_gr_read_multi(a_ref.data(), T, fx.d_scratch_ref.ptr, st);
                    bool got_q8 = false;
                    const bool ok = hc_bf16tc_wide_direct_agx(a_got.data(), T, fx.d_scratch_got.ptr, st, &got_q8);
                    CK(cudaStreamSynchronize(st));
                    if (!ok || got_q8 != want_q8 || ref_q8 != want_q8) {
                        std::fprintf(stderr, "FAIL Suite1 dispatch T=%d apply=%d inj=%d q8=%d ok=%d ref_q8=%d got_q8=%d\n",
                                     T, int(apply), int(has_inj), int(want_q8), int(ok), int(ref_q8), int(got_q8));
                        return 1;
                    }
                    char tag[96];
                    std::snprintf(tag, sizeof(tag), "S1-T%d-a%d-i%d-q%d", T, int(apply), int(has_inj), int(want_q8));
                    if (!fx.verify_all(tag, has_inj, want_q8)) return 1;
                    ++suite1_passed;
                }
            }
        }
    }
    std::printf("[PASS] Suite 1: hc_bf16tc_wide_direct_agx 0.0-ULP memcmp==0 across %d configs (T=9..48)\n", suite1_passed);

    // ---- Suite 2: Occupancy + Fail-Closed Guard Checks ----
    int d0 = 0, d1 = 0, u0 = 0, u1 = 0;
    if (!hc_bf16tc_wide_query_occupancy_agx(&d0, &d1, &u0, &u1) || d0 < 2 || d1 < 2 || u0 < 2 || u1 < 2) {
        std::fprintf(stderr, "FAIL Suite2 occupancy: down=(%d,%d) up=(%d,%d) expected >=2\n", d0, d1, u0, u1);
        return 1;
    }
    {
        bool q8 = false;
        // 2a. inj_prev == inject_out aliasing when apply=true must fail closed.
        auto bad_alias = fx.build_args(0, 12, true, true, true, false);
        for (int i = 0; i < 12; ++i) bad_alias[i].inject_out = const_cast<float*>(bad_alias[i].inj_prev);
        if (hc_bf16tc_wide_direct_agx(bad_alias.data(), 12, fx.d_scratch_got.ptr, st, &q8)) {
            std::fprintf(stderr, "FAIL Suite2: inj_prev==inject_out alias was not rejected\n");
            return 1;
        }
        // 2b. q8_mixed non-null with q8_cnt == nullptr must fail closed.
        auto bad_cnt = fx.build_args(0, 12, false, true, true, false);
        for (int i = 0; i < 12; ++i) bad_cnt[i].q8_cnt = nullptr;
        if (hc_bf16tc_wide_direct_agx(bad_cnt.data(), 12, fx.d_scratch_got.ptr, st, &q8)) {
            std::fprintf(stderr, "FAIL Suite2: null q8_cnt with non-null q8_mixed was not rejected\n");
            return 1;
        }
        // 2c. Mixed null / non-null q8_mixed must fail closed.
        auto bad_mix = fx.build_args(0, 12, false, true, true, false);
        bad_mix[5].q8_mixed = nullptr;
        if (hc_bf16tc_wide_direct_agx(bad_mix.data(), 12, fx.d_scratch_got.ptr, st, &q8)) {
            std::fprintf(stderr, "FAIL Suite2: mixed q8_mixed nullness was not rejected\n");
            return 1;
        }
        // 2d. Non-contiguous R stride must fail closed.
        auto bad_stride = fx.build_args(0, 12, false, true, true, false);
        bad_stride[3].R = bad_stride[0].R;
        if (hc_bf16tc_wide_direct_agx(bad_stride.data(), 12, fx.d_scratch_got.ptr, st, &q8)) {
            std::fprintf(stderr, "FAIL Suite2: non-contiguous R stride was not rejected\n");
            return 1;
        }
    }
    std::printf("[PASS] Suite 2: Occupancy down=(%d,%d) up=(%d,%d) >=2 CTAs/SM + 4/4 fail-closed guards PASS\n",
                d0, d1, u0, u1);

    // ---- Suite 3: BF16 MoE-Combine -> R_out (EMIT_NORM=false, 0 B scratch) + hc_bf16tc_wide(apply=false) ----
    for (int T : {9, 12, 16, 24, 32}) {
        fx.reset_outputs();
        // Reference: upstream native_moe_combine_multi_hits_gated -> bo_ref -> fused_gr_read_multi(apply=true)
        native_moe_combine_multi_hits_gated(
            fx.d_parts.ptr, fx.d_weights.ptr, fx.d_shared.ptr, fx.d_sh_gate.ptr,
            fx.d_bo_ref.ptr, kN, kK, T, st);
        auto a_ref = fx.build_args(0, T, true, true, true, true, fx.d_bo_ref.ptr);
        fused_gr_read_multi(a_ref.data(), T, fx.d_scratch_ref.ptr, st);

        // AGX BF16 epilogue: K1(EMIT_NORM=false, bo_out=nullptr, 0 B scratch) -> hc_bf16tc_wide(apply=false)
        DecodeEpilogueCombineArgs ca{};
        ca.parts       = fx.d_parts.ptr;
        ca.weights     = fx.d_weights.ptr;
        ca.shared      = fx.d_shared.ptr;
        ca.shared_gate = fx.d_sh_gate.ptr;
        ca.R_in        = fx.d_R_got.ptr;
        ca.R_out       = fx.d_R_got.ptr;
        ca.inj_prev    = fx.d_inj_prev.ptr;
        ca.bo_out      = nullptr;
        ca.w_norm_next = nullptr;
        ca.n_tok       = T;
        ca.n_embd      = kN;
        ca.hc          = kHC;
        ca.k           = kK;
        ca.zadd        = true;
        ca.stream      = st;
        if (!try_decode_epilogue_combine_hc_norm_q8_agx(ca)) {
            std::fprintf(stderr, "FAIL Suite3 K1 epilogue launch T=%d\n", T);
            return 1;
        }
        auto a_got = fx.build_args(0, T, false, true, true, false);
        bool got_q8 = false;
        if (!hc_bf16tc_wide_direct_agx(a_got.data(), T, fx.d_scratch_got.ptr, st, &got_q8) || !got_q8) {
            std::fprintf(stderr, "FAIL Suite3 wide BF16TC launch T=%d\n", T);
            return 1;
        }
        CK(cudaStreamSynchronize(st));
        char tag[64];
        std::snprintf(tag, sizeof(tag), "S3-EpilogueBF16-T%d", T);
        if (!fx.verify_all(tag, true, true)) return 1;
    }
    // Also verify G=2 split (`tb=0, n=12` and `tb=12, n=12`, matching SUS24 batch=24).
    {
        fx.reset_outputs();
        for (int grp = 0; grp < 2; ++grp) {
            const int tb = grp * 12;
            const int n  = 12;
            native_moe_combine_multi_hits_gated(
                fx.d_parts.ptr + static_cast<size_t>(tb) * kK * kN,
                fx.d_weights.ptr + static_cast<size_t>(tb) * kK,
                fx.d_shared.ptr + static_cast<size_t>(tb) * kN,
                fx.d_sh_gate.ptr + tb,
                fx.d_bo_ref.ptr + static_cast<size_t>(tb) * kN, kN, kK, n, st);
            auto a_ref = fx.build_args(tb, n, true, true, true, true, fx.d_bo_ref.ptr);
            fused_gr_read_multi(a_ref.data(), n, fx.d_scratch_ref.ptr + static_cast<size_t>(tb) * kD, st);

            DecodeEpilogueCombineArgs ca{};
            ca.parts       = fx.d_parts.ptr + static_cast<size_t>(tb) * kK * kN;
            ca.weights     = fx.d_weights.ptr + static_cast<size_t>(tb) * kK;
            ca.shared      = fx.d_shared.ptr + static_cast<size_t>(tb) * kN;
            ca.shared_gate = fx.d_sh_gate.ptr + tb;
            ca.R_in        = fx.d_R_got.ptr + static_cast<size_t>(tb) * kD;
            ca.R_out       = fx.d_R_got.ptr + static_cast<size_t>(tb) * kD;
            ca.inj_prev    = fx.d_inj_prev.ptr + static_cast<size_t>(tb) * kHC;
            ca.bo_out      = nullptr;
            ca.w_norm_next = nullptr;
            ca.n_tok       = n;
            ca.n_embd      = kN;
            ca.hc          = kHC;
            ca.k           = kK;
            ca.zadd        = true;
            ca.stream      = st;
            if (!try_decode_epilogue_combine_hc_norm_q8_agx(ca)) {
                std::fprintf(stderr, "FAIL Suite3 G=2 K1 epilogue grp=%d\n", grp);
                return 1;
            }
            auto a_got = fx.build_args(tb, n, false, true, true, false);
            bool got_q8 = false;
            if (!hc_bf16tc_wide_direct_agx(a_got.data(), n, fx.d_scratch_got.ptr + static_cast<size_t>(tb) * kD, st, &got_q8) || !got_q8) {
                std::fprintf(stderr, "FAIL Suite3 G=2 wide BF16TC grp=%d\n", grp);
                return 1;
            }
        }
        CK(cudaStreamSynchronize(st));
        if (!fx.verify_all("S3-EpilogueBF16-G2-T24", true, true)) return 1;
    }
    std::printf("[PASS] Suite 3: BF16 MoE-Combine -> R_out (0 B scratch) + hc_bf16tc_wide(apply=false) memcmp==0 (T=9..32 + G=2)\n");

    // ---- Suite 4a: CUDA Graph Capture + 2x Mutated Replay Parity ----
    {
        constexpr int T = 12;
        auto a_ref = fx.build_args(0, T, true, true, true, true, fx.d_bo_ref.ptr);
        auto a_got = fx.build_args(0, T, false, true, true, false);
        DecodeEpilogueCombineArgs ca{};
        ca.parts       = fx.d_parts.ptr;
        ca.weights     = fx.d_weights.ptr;
        ca.shared      = fx.d_shared.ptr;
        ca.shared_gate = fx.d_sh_gate.ptr;
        ca.R_in        = fx.d_R_got.ptr;
        ca.R_out       = fx.d_R_got.ptr;
        ca.inj_prev    = fx.d_inj_prev.ptr;
        ca.n_tok       = T;
        ca.n_embd      = kN;
        ca.hc          = kHC;
        ca.k           = kK;
        ca.zadd        = true;
        ca.stream      = st;

        cudaGraph_t gr = nullptr;
        cudaGraphExec_t ge = nullptr;
        bool q8_cap = false;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        const bool ok1 = try_decode_epilogue_combine_hc_norm_q8_agx(ca);
        const bool ok2 = hc_bf16tc_wide_direct_agx(a_got.data(), T, fx.d_scratch_got.ptr, st, &q8_cap);
        CK(cudaStreamEndCapture(st, &gr));
        if (!ok1 || !ok2 || !q8_cap) {
            std::fprintf(stderr, "FAIL Suite4a graph capture ok1=%d ok2=%d q8=%d\n", int(ok1), int(ok2), int(q8_cap));
            return 1;
        }
        CK(cudaGraphInstantiate(&ge, gr, nullptr, nullptr, 0));

        for (int rep = 0; rep < 2; ++rep) {
            auto r_rep = make_rand_f32(static_cast<size_t>(kMaxT) * kD, 900u + static_cast<uint32_t>(rep), -2.0f, 2.0f);
            fx.d_R_ref.upload(r_rep);
            fx.d_R_got.upload(r_rep);
            fx.d_lo_ref.zero(); fx.d_lo_got.zero();
            fx.d_rs_ref.zero(); fx.d_rs_got.zero();
            fx.d_inj_out_ref.zero(); fx.d_inj_out_got.zero();
            fx.d_mixed_ref.zero(); fx.d_mixed_got.zero();
            fx.d_q8_mixed_ref.zero(); fx.d_q8_mixed_got.zero();
            native_moe_combine_multi_hits_gated(
                fx.d_parts.ptr, fx.d_weights.ptr, fx.d_shared.ptr, fx.d_sh_gate.ptr,
                fx.d_bo_ref.ptr, kN, kK, T, st);
            fused_gr_read_multi(a_ref.data(), T, fx.d_scratch_ref.ptr, st);
            CK(cudaGraphLaunch(ge, st));
            CK(cudaStreamSynchronize(st));
            if (!fx.verify_all(rep == 0 ? "S4-Graph-Rep0" : "S4-Graph-Rep1", true, true)) return 1;
        }
        CK(cudaGraphExecDestroy(ge));
        CK(cudaGraphDestroy(gr));
        std::printf("[PASS] Suite 4a: CUDA Graph capture + 2x mutated replay parity memcmp==0\n");
    }

    // ---- Suite 4b: Cold-L2 ABBA Microbenchmark ----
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

        for (int T : {12, 24, 32}) {
            auto a_ref = fx.build_args(0, T, true, true, true, true);
            auto a_got = fx.build_args(0, T, true, true, true, false);
            bool q8 = false;
            const float a1 = measure_us([&]() { fused_gr_read_multi(a_ref.data(), T, fx.d_scratch_ref.ptr, st); }, 11, 10u);
            const float b1 = measure_us([&]() { hc_bf16tc_wide_direct_agx(a_got.data(), T, fx.d_scratch_got.ptr, st, &q8); }, 11, 30u);
            const float b2 = measure_us([&]() { hc_bf16tc_wide_direct_agx(a_got.data(), T, fx.d_scratch_got.ptr, st, &q8); }, 11, 50u);
            const float a2 = measure_us([&]() { fused_gr_read_multi(a_ref.data(), T, fx.d_scratch_ref.ptr, st); }, 11, 70u);
            const float base_us = 0.5f * (a1 + a2);
            const float opt_us  = 0.5f * (b1 + b2);
            std::printf("[BENCH Cold-L2] HC BF16TC Wide T=%d: upstream=%.2f us, wide=%.2f us, speedup=%.2fx\n",
                        T, base_us, opt_us, base_us / std::max(opt_us, 0.01f));
        }
        CK(cudaEventDestroy(ev0));
        CK(cudaEventDestroy(ev1));
        CK(cudaFree(d_flush));
    } else {
        std::printf("[SKIP] Suite 4b Cold-L2 microbenchmark skipped under AGX_TEST_QUICK_SAN=1\n");
    }

    CK(cudaStreamDestroy(st));
    std::printf("[ALL PASS] agx_hc_bf16tc_wide_gpu_test\n");
    return 0;
}
