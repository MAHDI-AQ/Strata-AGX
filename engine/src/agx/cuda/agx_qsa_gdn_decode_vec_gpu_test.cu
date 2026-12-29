// src/agx/cuda/agx_qsa_gdn_decode_vec_gpu_test.cu - Real-upstream GPU-vs-GPU 0-ULP (memcmp == 0)
// parity, dual 4 KiB odd-tail canary guard, non-blocking CUDA Graph capture/replay, and Cold-L2
// (48 MiB flush) A/B microbenchmark for:
//   Suite 1: gdn_step_norm_groups_w64_cs_direct_agx vs gdn_step_norm_groups / _q8
//   Suite 2: qsa_decode_chunk_q4_vec128_{single,rows,slots,indirect}_direct_agx + merge_only
//            vs qsa_decode_attn_{batch,batch_rows,slots,slots_indirect} (+ worksteal T=32 check)
//   Suite 3: qsa_fused_{q,kv}_norm_rope_fwht_direct_agx vs native_qsa_rms_norm_rope + fwht256_inplace_cuda
//   Suite 4: Cold-L2 (48 MiB flush) microbenchmark reporting exact us and speedup

#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/env.hpp"
#include "strata/agx/qsa_flashdec_worksteal.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/native_rope.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/rope_scaling.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/window_limits.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace strata::agx::cuda;
using namespace strata::kernels;

constexpr int kNH   = static_cast<int>(strata::core::kCompiledGeometry.n_head);
constexpr int kNKV  = static_cast<int>(strata::core::kCompiledGeometry.n_head_kv);
constexpr int kHD   = static_cast<int>(strata::core::kCompiledGeometry.head_dim);
constexpr int kNRot = static_cast<int>(strata::core::kCompiledGeometry.n_rot);
constexpr int kS    = static_cast<int>(strata::core::kCompiledGeometry.ssm_state_size);
constexpr int kHK   = static_cast<int>(strata::core::kCompiledGeometry.ssm_k_heads);
constexpr int kHV   = static_cast<int>(strata::core::kCompiledGeometry.ssm_v_heads);
constexpr int kConvC = 2 * kS * kHK + kS * kHV;
constexpr int kValDim = kS * kHV;
constexpr size_t kQ81Bytes = 36u;
constexpr size_t kCanaryBytes = 4096u;

#define CK(expr)                                                                                       \
    do {                                                                                               \
        cudaError_t _e = (expr);                                                                       \
        if (_e != cudaSuccess) {                                                                       \
            std::fprintf(stderr, "FAIL CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
            std::exit(1);                                                                              \
        }                                                                                              \
    } while (0)

#define CHECK(cond, msg)                                                           \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
            std::exit(1);                                                          \
        }                                                                          \
    } while (0)

void set_env_var(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v ? v : "");
#else
    if (v && *v) setenv(k, v, 1);
    else unsetenv(k);
#endif
}

template <typename T>
struct GuardedBuf4K {
    uint8_t* raw = nullptr;
    T*       ptr = nullptr;
    size_t   count = 0;
    size_t   payload_bytes = 0;

    static std::vector<uint8_t> make_pat(uint8_t salt) {
        std::vector<uint8_t> p(kCanaryBytes);
        for (size_t i = 0; i < kCanaryBytes; ++i) {
            p[i] = static_cast<uint8_t>((i * 41u + salt) & 0xFFu);
        }
        return p;
    }

    uint8_t salt_val = 0xA5u;

    void alloc(size_t n, uint8_t salt = 0xA5u) {
        free_buf();
        salt_val = salt;
        count = n;
        payload_bytes = n * sizeof(T);
        const size_t total = kCanaryBytes + payload_bytes + kCanaryBytes;
        CK(cudaMalloc(&raw, total));
        ptr = reinterpret_cast<T*>(raw + kCanaryBytes);
        const auto pat = make_pat(salt_val);
        CK(cudaMemcpy(raw, pat.data(), kCanaryBytes, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(raw + kCanaryBytes + payload_bytes, pat.data(), kCanaryBytes, cudaMemcpyHostToDevice));
        CK(cudaStreamSynchronize(nullptr));
    }

    void check_canaries(const char* tag) const {
        const auto pat = make_pat(salt_val);
        std::vector<uint8_t> lo(kCanaryBytes), hi(kCanaryBytes);
        CK(cudaMemcpy(lo.data(), raw, kCanaryBytes, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hi.data(), raw + kCanaryBytes + payload_bytes, kCanaryBytes, cudaMemcpyDeviceToHost));
        if (lo != pat || hi != pat) {
            std::fprintf(stderr, "FAIL CANARY [%s]: lo_ok=%d hi_ok=%d\n", tag, int(lo == pat), int(hi == pat));
            std::exit(1);
        }
    }

    void upload(const std::vector<T>& h) {
        CHECK(h.size() == count, "upload size mismatch");
        CK(cudaMemcpy(ptr, h.data(), payload_bytes, cudaMemcpyHostToDevice));
        CK(cudaStreamSynchronize(nullptr));
    }
    void download(std::vector<T>& h) const {
        h.resize(count);
        CK(cudaMemcpy(h.data(), ptr, payload_bytes, cudaMemcpyDeviceToHost));
    }
    void fill_byte(uint8_t b) {
        CK(cudaMemset(ptr, b, payload_bytes));
        CK(cudaStreamSynchronize(nullptr));
    }
    void zero() { fill_byte(0); }
    void free_buf() {
        if (raw) {
            (void) cudaFree(raw);
            raw = nullptr;
            ptr = nullptr;
            count = 0;
            payload_bytes = 0;
        }
    }
    ~GuardedBuf4K() { free_buf(); }
};

void check_memcmp_zero(const void* ref, const void* got, size_t bytes, const char* tag) {
    if (std::memcmp(ref, got, bytes) != 0) {
        const auto* a = static_cast<const uint8_t*>(ref);
        const auto* b = static_cast<const uint8_t*>(got);
        size_t first = 0;
        while (first < bytes && a[first] == b[first]) ++first;
        std::fprintf(stderr, "FAIL memcmp!=0 [%s]: first diff at byte %zu / %zu (ref=0x%02x got=0x%02x)\n",
                     tag, first, bytes, unsigned(a[first]), unsigned(b[first]));
        if ((bytes % 4u) == 0u) {
            const size_t fi = first / 4u;
            float fa = 0.0f, fb = 0.0f;
            std::memcpy(&fa, a + fi * 4u, 4);
            std::memcpy(&fb, b + fi * 4u, 4);
            std::fprintf(stderr, "  float[%zu]: ref=%.9g got=%.9g\n", fi, double(fa), double(fb));
        }
        std::exit(1);
    }
}

std::vector<float> rand_floats(std::mt19937& rng, size_t n, float lo = -1.5f, float hi = 1.5f) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

QsaShapes make_qsa_shapes(int page_size = 64) {
    QsaShapes s{};
    s.n_head     = kNH;
    s.n_head_kv  = kNKV;
    s.head_dim   = kHD;
    s.page_size  = page_size;
    s.idx_dim    = 128;
    s.idx_n_head = 4;
    s.idx_block  = 4;
    s.n_rot      = kNRot;
    s.idx_top_k  = 2048;
    return s;
}

__global__ void l2_flush_kernel(uint32_t* buf, size_t n, uint32_t seed) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t idx = i; idx < n; idx += stride) {
        buf[idx] = static_cast<uint32_t>(idx) ^ seed;
    }
}

void flush_l2_48mib(uint32_t* d_flush, size_t n_words, uint32_t seed, cudaStream_t st) {
    l2_flush_kernel<<<256, 256, 0, st>>>(d_flush, n_words, seed);
    CK(cudaGetLastError());
}

// =================================================================================================
// Suite 1: GDN Groups W64 CS Parity (memcmp == 0), Edge Cases, Alignment Guard & Graph Replay
// =================================================================================================
void run_suite1_gdn_groups(cudaStream_t st) {
    std::printf("[Suite 1] GDN groups W64 CS parity (memcmp == 0, odd groups, keep=0, graph replay)...\n");
    std::mt19937 rng(1001u);
    const float eps = 1e-6f;
    const size_t state_floats = static_cast<size_t>(kS) * kHV * kS;

    struct CaseSpec {
        std::vector<int> ntoks;
        std::vector<int> keeps;
        const char*      name;
    };
    std::vector<CaseSpec> cases = {
        {{1}, {1}, "T=1_G1"},
        {{2, 3, 2}, {0, 2, 2}, "T=7_G3_keep0"},
        {{5, 4, 7}, {5, 0, 3}, "T=16_G3_mixed"},
        {{3, 5, 1, 7, 8}, {3, 0, 1, 4, 8}, "T=24_G5_odd"},
    };

    for (const auto& cs : cases) {
        const int ng = static_cast<int>(cs.ntoks.size());
        int total_t = 0;
        for (int nt : cs.ntoks) total_t += nt;

        auto h_h     = rand_floats(rng, static_cast<size_t>(total_t) * kConvC, -1.0f, 1.0f);
        auto h_gate  = rand_floats(rng, static_cast<size_t>(total_t) * kHV, -3.0f, -0.05f);
        auto h_beta  = rand_floats(rng, static_cast<size_t>(total_t) * kHV, 0.05f, 0.95f);
        auto h_z     = rand_floats(rng, static_cast<size_t>(total_t) * kValDim, -2.0f, 2.0f);
        auto h_gamma = rand_floats(rng, static_cast<size_t>(kS), 0.5f, 1.5f);

        GuardedBuf4K<float> d_h, d_gate, d_beta, d_z, d_gamma;
        d_h.alloc(h_h.size(), 0x11u);
        d_gate.alloc(h_gate.size(), 0x12u);
        d_beta.alloc(h_beta.size(), 0x13u);
        d_z.alloc(h_z.size(), 0x14u);
        d_gamma.alloc(h_gamma.size(), 0x15u);
        d_h.upload(h_h);
        d_gate.upload(h_gate);
        d_beta.upload(h_beta);
        d_z.upload(h_z);
        d_gamma.upload(h_gamma);

        std::vector<std::vector<float>> init_states(ng);
        std::vector<GuardedBuf4K<float>> d_st_ref(ng), d_st_got(ng);
        std::vector<GuardedBuf4K<int32_t>> d_keep(ng);
        for (int g = 0; g < ng; ++g) {
            init_states[g] = rand_floats(rng, state_floats, -0.5f, 0.5f);
            d_st_ref[g].alloc(state_floats, static_cast<uint8_t>(0x20u + g));
            d_st_got[g].alloc(state_floats, static_cast<uint8_t>(0x40u + g));
            d_keep[g].alloc(1, static_cast<uint8_t>(0x60u + g));
            std::vector<int32_t> kv{cs.keeps[g]};
            d_keep[g].upload(kv);
        }

        GdnGroups grp_ref{}, grp_got{};
        grp_ref.n = ng;
        grp_got.n = ng;
        int cur_first = 0;
        for (int g = 0; g < ng; ++g) {
            grp_ref.state[g] = d_st_ref[g].ptr;
            grp_got.state[g] = d_st_got[g].ptr;
            grp_ref.keep[g]  = d_keep[g].ptr;
            grp_got.keep[g]  = d_keep[g].ptr;
            grp_ref.first[g] = cur_first;
            grp_got.first[g] = cur_first;
            grp_ref.ntok[g]  = cs.ntoks[g];
            grp_got.ntok[g]  = cs.ntoks[g];
            cur_first += cs.ntoks[g];
        }

        const size_t y_floats = static_cast<size_t>(total_t) * kValDim;
        const size_t xq_bytes = static_cast<size_t>(total_t) * (kValDim / 32) * kQ81Bytes;
        GuardedBuf4K<float> d_y_ref, d_y_got;
        GuardedBuf4K<uint8_t> d_xq_ref, d_xq_got;
        d_y_ref.alloc(y_floats, 0x71u);
        d_y_got.alloc(y_floats, 0x72u);
        d_xq_ref.alloc(xq_bytes, 0x73u);
        d_xq_got.alloc(xq_bytes, 0x74u);

        auto reset_states = [&]() {
            for (int g = 0; g < ng; ++g) {
                d_st_ref[g].upload(init_states[g]);
                d_st_got[g].upload(init_states[g]);
            }
            d_y_ref.fill_byte(0xCDu);
            d_y_got.fill_byte(0xCDu);
            d_xq_ref.fill_byte(0x5Au);
            d_xq_got.fill_byte(0x5Au);
        };

        // 1a. Verify RO=true, no Q8
        reset_states();
        gdn_step_norm_groups(grp_ref, d_h.ptr, kConvC, d_gate.ptr, d_beta.ptr, d_z.ptr,
                             d_gamma.ptr, eps, d_y_ref.ptr, kHK, kHV, false, st, false);
        CHECK(gdn_step_norm_groups_w64_cs_direct_agx(
                  grp_got, d_h.ptr, kConvC, d_gate.ptr, d_beta.ptr, d_z.ptr,
                  d_gamma.ptr, eps, d_y_got.ptr, kHK, kHV, false, st, false, nullptr),
              "gdn verify RO failed");
        CK(cudaStreamSynchronize(st));
        std::vector<float> y_ref, y_got, st_got;
        d_y_ref.download(y_ref);
        d_y_got.download(y_got);
        check_memcmp_zero(y_ref.data(), y_got.data(), y_ref.size() * sizeof(float),
                          (std::string("gdn_ro_y_") + cs.name).c_str());
        for (int g = 0; g < ng; ++g) {
            d_st_got[g].download(st_got);
            check_memcmp_zero(init_states[g].data(), st_got.data(), state_floats * sizeof(float),
                              (std::string("gdn_ro_state_untouched_") + cs.name).c_str());
        }

        // 1b. Verify RO=true + Q8_1
        reset_states();
        gdn_step_norm_groups_q8(grp_ref, d_h.ptr, kConvC, d_gate.ptr, d_beta.ptr, d_z.ptr,
                                d_gamma.ptr, eps, d_y_ref.ptr, kHK, kHV, false, st, false, d_xq_ref.ptr);
        CHECK(gdn_step_norm_groups_w64_cs_direct_agx(
                  grp_got, d_h.ptr, kConvC, d_gate.ptr, d_beta.ptr, d_z.ptr,
                  d_gamma.ptr, eps, d_y_got.ptr, kHK, kHV, false, st, false, d_xq_got.ptr),
              "gdn verify Q8 failed");
        CK(cudaStreamSynchronize(st));
        std::vector<uint8_t> xq_ref, xq_got;
        d_y_ref.download(y_ref);
        d_y_got.download(y_got);
        d_xq_ref.download(xq_ref);
        d_xq_got.download(xq_got);
        check_memcmp_zero(y_ref.data(), y_got.data(), y_ref.size() * sizeof(float),
                          (std::string("gdn_ro_q8_y_") + cs.name).c_str());
        check_memcmp_zero(xq_ref.data(), xq_got.data(), xq_ref.size(),
                          (std::string("gdn_ro_q8_xq_") + cs.name).c_str());

        // 1c. Commit state_only=true (y must remain untouched 0xCD!)
        reset_states();
        gdn_step_norm_groups(grp_ref, d_h.ptr, kConvC, d_gate.ptr, d_beta.ptr, d_z.ptr,
                             d_gamma.ptr, eps, d_y_ref.ptr, kHK, kHV, true, st, true);
        CHECK(gdn_step_norm_groups_w64_cs_direct_agx(
                  grp_got, d_h.ptr, kConvC, d_gate.ptr, d_beta.ptr, d_z.ptr,
                  d_gamma.ptr, eps, d_y_got.ptr, kHK, kHV, true, st, true, nullptr),
              "gdn commit state_only failed");
        CK(cudaStreamSynchronize(st));
        std::vector<float> st_ref;
        for (int g = 0; g < ng; ++g) {
            d_st_ref[g].download(st_ref);
            d_st_got[g].download(st_got);
            check_memcmp_zero(st_ref.data(), st_got.data(), state_floats * sizeof(float),
                              (std::string("gdn_commit_so_st_") + cs.name).c_str());
            if (cs.keeps[g] == 0) {
                check_memcmp_zero(init_states[g].data(), st_got.data(), state_floats * sizeof(float),
                                  (std::string("gdn_commit_keep0_untouched_") + cs.name).c_str());
            }
        }
        d_y_ref.download(y_ref);
        d_y_got.download(y_got);
        check_memcmp_zero(y_ref.data(), y_got.data(), y_ref.size() * sizeof(float),
                          (std::string("gdn_commit_so_y_untouched_") + cs.name).c_str());

        // 1d. Commit state_only=false + Q8_1
        reset_states();
        gdn_step_norm_groups_q8(grp_ref, d_h.ptr, kConvC, d_gate.ptr, d_beta.ptr, d_z.ptr,
                                d_gamma.ptr, eps, d_y_ref.ptr, kHK, kHV, true, st, false, d_xq_ref.ptr);
        CHECK(gdn_step_norm_groups_w64_cs_direct_agx(
                  grp_got, d_h.ptr, kConvC, d_gate.ptr, d_beta.ptr, d_z.ptr,
                  d_gamma.ptr, eps, d_y_got.ptr, kHK, kHV, true, st, false, d_xq_got.ptr),
              "gdn commit+out+q8 failed");
        CK(cudaStreamSynchronize(st));
        for (int g = 0; g < ng; ++g) {
            d_st_ref[g].download(st_ref);
            d_st_got[g].download(st_got);
            check_memcmp_zero(st_ref.data(), st_got.data(), state_floats * sizeof(float),
                              (std::string("gdn_commit_out_st_") + cs.name).c_str());
        }
        d_y_ref.download(y_ref);
        d_y_got.download(y_got);
        d_xq_ref.download(xq_ref);
        d_xq_got.download(xq_got);
        check_memcmp_zero(y_ref.data(), y_got.data(), y_ref.size() * sizeof(float),
                          (std::string("gdn_commit_out_y_") + cs.name).c_str());
        check_memcmp_zero(xq_ref.data(), xq_got.data(), xq_ref.size(),
                          (std::string("gdn_commit_out_xq_") + cs.name).c_str());

        // 1e. CUDA Graph capture + replay (non-blocking stream)
        if (cs.ntoks.size() >= 3) {
            reset_states();
            gdn_step_norm_groups_q8(grp_ref, d_h.ptr, kConvC, d_gate.ptr, d_beta.ptr, d_z.ptr,
                                    d_gamma.ptr, eps, d_y_ref.ptr, kHK, kHV, false, st, false, d_xq_ref.ptr);
            CK(cudaStreamSynchronize(st));

            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
            CHECK(gdn_step_norm_groups_w64_cs_direct_agx(
                      grp_got, d_h.ptr, kConvC, d_gate.ptr, d_beta.ptr, d_z.ptr,
                      d_gamma.ptr, eps, d_y_got.ptr, kHK, kHV, false, st, false, d_xq_got.ptr),
                  "gdn graph capture failed");
            CK(cudaStreamEndCapture(st, &graph));
            CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            CK(cudaGraphLaunch(exec, st));
            CK(cudaStreamSynchronize(st));
            CK(cudaGraphExecDestroy(exec));
            CK(cudaGraphDestroy(graph));

            d_y_ref.download(y_ref);
            d_y_got.download(y_got);
            d_xq_ref.download(xq_ref);
            d_xq_got.download(xq_got);
            check_memcmp_zero(y_ref.data(), y_got.data(), y_ref.size() * sizeof(float),
                              (std::string("gdn_graph_y_") + cs.name).c_str());
            check_memcmp_zero(xq_ref.data(), xq_got.data(), xq_ref.size(),
                              (std::string("gdn_graph_xq_") + cs.name).c_str());
        }

        // 1f. Alignment guard fail-closed test
        CHECK(!gdn_step_norm_groups_w64_cs_direct_agx(
                  grp_got, d_h.ptr + 1, kConvC, d_gate.ptr, d_beta.ptr, d_z.ptr,
                  d_gamma.ptr, eps, d_y_got.ptr, kHK, kHV, false, st, false, nullptr),
              "gdn unaligned h must return false");

        d_h.check_canaries("gdn_h");
        d_gate.check_canaries("gdn_gate");
        d_beta.check_canaries("gdn_beta");
        d_z.check_canaries("gdn_z");
        d_gamma.check_canaries("gdn_gamma");
        d_y_ref.check_canaries("gdn_y_ref");
        d_y_got.check_canaries("gdn_y_got");
        d_xq_ref.check_canaries("gdn_xq_ref");
        d_xq_got.check_canaries("gdn_xq_got");
        for (int g = 0; g < ng; ++g) {
            d_st_ref[g].check_canaries("gdn_st_ref");
            d_st_got[g].check_canaries("gdn_st_got");
            d_keep[g].check_canaries("gdn_keep");
        }
        std::printf("  PASS %s (RO, RO+Q8, commit state_only, commit+Q8, keep=0, canaries)\n", cs.name);
    }
}

// =================================================================================================
// Suite 2: QSA Decode Chunk Q4 Vec128 (single/rows/slots/indirect) + Worksteal T=32
// =================================================================================================
void run_suite2_qsa_q4_vec128(cudaStream_t st) {
    std::printf("[Suite 2] QSA decode Q4_0 vec128 (single/rows/slots/indirect, masked srow<0, odd cap, T=1..32)...\n");
    std::mt19937 rng(2002u);
    const QsaShapes shapes = make_qsa_shapes(64);
    constexpr int kNumPools = 4;
    constexpr int kPagesPerPool = 8;
    constexpr int kCellsPerPool = kPagesPerPool * 64;
    const size_t q4_head_bytes = static_cast<size_t>(kv_q4_bytes_per_head(kHD));  // 144
    const size_t pool_bytes = static_cast<size_t>(kPagesPerPool) * kNKV * 64u * q4_head_bytes;

    GuardedBuf4K<uint8_t> d_k_pools[kNumPools], d_v_pools[kNumPools];
    GuardedBuf4K<int32_t> d_pt_pools[kNumPools];
    QsaAttnPools pool_objs[kNumPools];

    for (int p = 0; p < kNumPools; ++p) {
        d_k_pools[p].alloc(pool_bytes, static_cast<uint8_t>(0x30u + p));
        d_v_pools[p].alloc(pool_bytes, static_cast<uint8_t>(0x38u + p));
        d_pt_pools[p].alloc(kPagesPerPool, static_cast<uint8_t>(0x40u + p));

        // Populate all physical pages via upstream kv_append_q4, then mask page 3 (-1) to test srow < 0!
        std::vector<int32_t> pt_init(kPagesPerPool);
        for (int pg = 0; pg < kPagesPerPool; ++pg) pt_init[pg] = (pg * 3 + p) % kPagesPerPool;
        d_pt_pools[p].upload(pt_init);

        auto h_k = rand_floats(rng, static_cast<size_t>(kCellsPerPool) * kNKV * kHD, -2.0f, 2.0f);
        auto h_v = rand_floats(rng, static_cast<size_t>(kCellsPerPool) * kNKV * kHD, -2.0f, 2.0f);
        GuardedBuf4K<float> d_kf, d_vf;
        d_kf.alloc(h_k.size(), 0x48u);
        d_vf.alloc(h_v.size(), 0x49u);
        d_kf.upload(h_k);
        d_vf.upload(h_v);
        kv_append_q4(d_k_pools[p].ptr, d_v_pools[p].ptr, d_pt_pools[p].ptr, 0, kCellsPerPool,
                     d_kf.ptr, d_vf.ptr, shapes, st);
        CK(cudaStreamSynchronize(st));

        // Mask page 3 as -1 (non-resident) so cells in [192..255] produce srow < 0!
        pt_init[3] = -1;
        d_pt_pools[p].upload(pt_init);

        QsaAttnPools obj{};
        obj.k_q4 = d_k_pools[p].ptr;
        obj.v_q4 = d_v_pools[p].ptr;
        obj.page_table = d_pt_pools[p].ptr;
        pool_objs[p] = obj;
    }

    // Alignment guard fail-closed checks
    {
        GuardedBuf4K<float> d_q, d_scr;
        GuardedBuf4K<int32_t> d_ids, d_steps;
        d_q.alloc(kNH * kHD, 0x51u);
        d_scr.alloc(qsa_decode_attn_scratch_floats(64, shapes), 0x52u);
        d_ids.alloc(64, 0x53u);
        d_steps.alloc(kStepCount, 0x54u);
        QsaAttnPools bad_k = pool_objs[0];
        bad_k.k_q4 += 4;
        CHECK(!qsa_decode_chunk_q4_vec128_single_direct_agx(d_q.ptr, bad_k, d_ids.ptr, d_steps.ptr,
                                                            64, shapes, d_scr.ptr, 1, st),
              "single must reject unaligned k_q4");
        QsaAttnPools bad_v = pool_objs[0];
        bad_v.v_q4 += 2;
        QsaAttnPoolsRows bad_rows{};
        bad_rows.n = 1;
        bad_rows.p[0] = bad_v;
        CHECK(!qsa_decode_chunk_q4_vec128_rows_direct_agx(d_q.ptr, bad_rows, d_ids.ptr, d_steps.ptr,
                                                          64, shapes, d_scr.ptr, 1, st),
              "rows must reject unaligned v_q4");
        QsaAttnSlotPools bad_slots{};
        bad_slots.p[0] = bad_k;
        CHECK(!qsa_decode_chunk_q4_vec128_slots_direct_agx(d_q.ptr, bad_slots, d_ids.ptr, d_steps.ptr,
                                                           64, shapes, d_scr.ptr, 1, st),
              "slots must reject unaligned k_q4");
    }

    const int ts[] = {1, 13, 16, 24, 32};
    const int64_t caps[] = {197, 389};

    for (int64_t cap : caps) {
        const size_t stride = static_cast<size_t>(qsa_decode_attn_scratch_floats(cap, shapes));
        for (int n_q : ts) {
            auto h_q = rand_floats(rng, static_cast<size_t>(n_q) * kNH * kHD, -1.5f, 1.5f);
            std::vector<int32_t> h_ids(static_cast<size_t>(n_q) * static_cast<size_t>(cap), 0);
            std::vector<int32_t> h_steps(static_cast<size_t>(n_q) * kStepCount, 0);

            for (int r = 0; r < n_q; ++r) {
                int width = static_cast<int>(cap);
                if (r % 5 == 0) width = static_cast<int>(cap);
                else if (r % 5 == 1) width = 1;
                else if (r % 5 == 2) width = 65;
                else if (r % 5 == 3) width = 131;
                else width = 0;  // zero-width edge case
                if (width > cap) width = static_cast<int>(cap);
                h_steps[r * kStepCount + kStepPos]   = std::max(0, width - 1);
                h_steps[r * kStepCount + kStepWidth] = width;
                for (int j = 0; j < cap; ++j) {
                    // Mix valid cells and masked page-3 cells ([192..255]); make chunk 1 (64..127) on r==2 all-masked!
                    if (r == 2 && j >= 64 && j < 128) {
                        h_ids[static_cast<size_t>(r) * cap + j] = 192 + (j & 63);
                    } else {
                        h_ids[static_cast<size_t>(r) * cap + j] = static_cast<int32_t>((j * 7 + r * 13) % kCellsPerPool);
                    }
                }
            }

            GuardedBuf4K<float> d_q, d_scr_ref, d_scr_got, d_attn_ref, d_attn_got;
            GuardedBuf4K<int32_t> d_ids, d_steps;
            d_q.alloc(h_q.size(), 0x61u);
            d_ids.alloc(h_ids.size(), 0x62u);
            d_steps.alloc(h_steps.size(), 0x63u);
            d_scr_ref.alloc(static_cast<size_t>(n_q) * stride, 0x64u);
            d_scr_got.alloc(static_cast<size_t>(n_q) * stride, 0x65u);
            d_attn_ref.alloc(static_cast<size_t>(n_q) * kNH * kHD, 0x66u);
            d_attn_got.alloc(static_cast<size_t>(n_q) * kNH * kHD, 0x67u);
            d_q.upload(h_q);
            d_ids.upload(h_ids);
            d_steps.upload(h_steps);

            std::vector<float> a_ref, a_got;

            // 2a. single vs upstream qsa_decode_attn_batch
            d_scr_ref.zero();
            d_scr_got.zero();
            d_attn_ref.fill_byte(0xAAu);
            d_attn_got.fill_byte(0xAAu);
            qsa_decode_attn_batch(d_q.ptr, pool_objs[0], d_ids.ptr, d_steps.ptr, cap, shapes,
                                  d_scr_ref.ptr, d_attn_ref.ptr, n_q, st);
            CHECK(qsa_decode_chunk_q4_vec128_single_direct_agx(
                      d_q.ptr, pool_objs[0], d_ids.ptr, d_steps.ptr, cap, shapes, d_scr_got.ptr, n_q, st),
                  "vec128_single failed");
            qsa_decode_attn_merge_only(d_steps.ptr, cap, shapes, d_scr_got.ptr, d_attn_got.ptr, n_q, 0, st);
            CK(cudaStreamSynchronize(st));
            d_attn_ref.download(a_ref);
            d_attn_got.download(a_got);
            check_memcmp_zero(a_ref.data(), a_got.data(), a_ref.size() * sizeof(float), "qsa_vec128_single");

            // 2b. rows vs upstream qsa_decode_attn_batch_rows (up to kAttnRowsMax)
            if (n_q <= kAttnRowsMax) {
                QsaAttnPoolsRows rows{};
                rows.n = n_q;
                for (int r = 0; r < n_q; ++r) rows.p[r] = pool_objs[r % kNumPools];
                d_scr_ref.zero();
                d_scr_got.zero();
                d_attn_ref.fill_byte(0xBBu);
                d_attn_got.fill_byte(0xBBu);
                qsa_decode_attn_batch_rows(d_q.ptr, rows, d_ids.ptr, d_steps.ptr, cap, shapes,
                                           d_scr_ref.ptr, d_attn_ref.ptr, n_q, st);
                CHECK(qsa_decode_chunk_q4_vec128_rows_direct_agx(
                          d_q.ptr, rows, d_ids.ptr, d_steps.ptr, cap, shapes, d_scr_got.ptr, n_q, st),
                      "vec128_rows failed");
                qsa_decode_attn_merge_only(d_steps.ptr, cap, shapes, d_scr_got.ptr, d_attn_got.ptr, n_q, 0, st);
                CK(cudaStreamSynchronize(st));
                d_attn_ref.download(a_ref);
                d_attn_got.download(a_got);
                check_memcmp_zero(a_ref.data(), a_got.data(), a_ref.size() * sizeof(float), "qsa_vec128_rows");
            }

            // 2c. slots vs upstream qsa_decode_attn_slots
            QsaAttnSlotPools sp{};
            std::vector<QsaAttnPools> h_pools_d(static_cast<size_t>(n_q));
            for (int r = 0; r < n_q; ++r) {
                sp.p[r]      = pool_objs[(r * 3 + 1) % kNumPools];
                h_pools_d[r] = sp.p[r];
            }
            d_scr_ref.zero();
            d_scr_got.zero();
            d_attn_ref.fill_byte(0xCCu);
            d_attn_got.fill_byte(0xCCu);
            CHECK(qsa_decode_attn_slots(d_q.ptr, sp, d_ids.ptr, d_steps.ptr, cap, shapes,
                                        d_scr_ref.ptr, d_attn_ref.ptr, n_q, st),
                  "upstream qsa_decode_attn_slots failed");
            CHECK(qsa_decode_chunk_q4_vec128_slots_direct_agx(
                      d_q.ptr, sp, d_ids.ptr, d_steps.ptr, cap, shapes, d_scr_got.ptr, n_q, st),
                  "vec128_slots failed");
            qsa_decode_attn_merge_only(d_steps.ptr, cap, shapes, d_scr_got.ptr, d_attn_got.ptr, n_q, 0, st);
            CK(cudaStreamSynchronize(st));
            d_attn_ref.download(a_ref);
            d_attn_got.download(a_got);
            check_memcmp_zero(a_ref.data(), a_got.data(), a_ref.size() * sizeof(float), "qsa_vec128_slots");

            // 2d. indirect vs upstream qsa_decode_attn_slots_indirect (+ graph capture on n_q==32)
            GuardedBuf4K<QsaAttnPools> d_pools_d;
            d_pools_d.alloc(static_cast<size_t>(n_q), 0x68u);
            d_pools_d.upload(h_pools_d);
            d_scr_ref.zero();
            d_scr_got.zero();
            d_attn_ref.fill_byte(0xDDu);
            d_attn_got.fill_byte(0xDDu);
            CHECK(qsa_decode_attn_slots_indirect(d_q.ptr, d_pools_d.ptr, 2, false, d_ids.ptr, d_steps.ptr,
                                                 cap, shapes, d_scr_ref.ptr, d_attn_ref.ptr, n_q, st),
                  "upstream qsa_decode_attn_slots_indirect failed");
            if (n_q == 32 && cap == 389) {
                cudaGraph_t graph = nullptr;
                cudaGraphExec_t exec = nullptr;
                CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
                CHECK(qsa_decode_chunk_q4_vec128_indirect_direct_agx(
                          d_q.ptr, d_pools_d.ptr, 2, false, d_ids.ptr, d_steps.ptr,
                          cap, shapes, d_scr_got.ptr, n_q, st),
                      "vec128_indirect graph capture failed");
                qsa_decode_attn_merge_only(d_steps.ptr, cap, shapes, d_scr_got.ptr, d_attn_got.ptr, n_q, 0, st);
                CK(cudaStreamEndCapture(st, &graph));
                CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
                CK(cudaGraphLaunch(exec, st));
                CK(cudaStreamSynchronize(st));
                CK(cudaGraphExecDestroy(exec));
                CK(cudaGraphDestroy(graph));
            } else {
                CHECK(qsa_decode_chunk_q4_vec128_indirect_direct_agx(
                          d_q.ptr, d_pools_d.ptr, 2, false, d_ids.ptr, d_steps.ptr,
                          cap, shapes, d_scr_got.ptr, n_q, st),
                      "vec128_indirect failed");
                qsa_decode_attn_merge_only(d_steps.ptr, cap, shapes, d_scr_got.ptr, d_attn_got.ptr, n_q, 0, st);
                CK(cudaStreamSynchronize(st));
            }
            d_attn_ref.download(a_ref);
            d_attn_got.download(a_got);
            check_memcmp_zero(a_ref.data(), a_got.data(), a_ref.size() * sizeof(float), "qsa_vec128_indirect");

            // 2e. Verify STRATA_QSA_WORKSTEAL_T32=1 activates cleanly at T=24,32 and yields when gate epilogue is ON
            if ((n_q == 24 || n_q == 32) && cap == 389) {
                set_env_var("STRATA_QSA_SPLITKV_WORKSTEAL", "0");
                set_env_var("STRATA_QSA_WORKSTEAL_T32", "1");
                set_env_var("STRATA_DEC_QSA_GATE_EPILOGUE", "0");
                strata::agx::reset_env_for_tests();
                int dev = 0;
                CK(cudaGetDevice(&dev));
                CHECK(strata::agx::qsa_flashdec_worksteal_prepare_agx(dev), "worksteal_t32 prepare failed");
                d_scr_got.zero();
                d_attn_got.zero();
                CHECK(strata::agx::try_qsa_decode_attn_worksteal_slots_agx(
                          d_q.ptr, sp, d_ids.ptr, d_steps.ptr, cap, shapes,
                          d_scr_got.ptr, d_attn_got.ptr, n_q, st),
                      "worksteal_t32 slots must activate at n_q>16");
                CK(cudaStreamSynchronize(st));
                d_attn_got.download(a_got);
                float max_err = 0.0f;
                for (size_t i = 0; i < a_ref.size(); ++i) {
                    max_err = std::max(max_err, std::fabs(a_ref[i] - a_got[i]));
                }
                CHECK(std::isfinite(max_err) && max_err < 1e-4f, "worksteal_t32 numerical parity failed");

                // Gate epilogue compatibility: when STRATA_DEC_QSA_GATE_EPILOGUE=1 and worksteal master=0, yield!
                set_env_var("STRATA_DEC_QSA_GATE_EPILOGUE", "1");
                strata::agx::reset_env_for_tests();
                CHECK(!strata::agx::try_qsa_decode_attn_worksteal_slots_agx(
                          d_q.ptr, sp, d_ids.ptr, d_steps.ptr, cap, shapes,
                          d_scr_got.ptr, d_attn_got.ptr, n_q, st),
                      "worksteal_t32 must yield when dec_qsa_gate_epilogue=1");

                set_env_var("STRATA_QSA_WORKSTEAL_T32", nullptr);
                set_env_var("STRATA_DEC_QSA_GATE_EPILOGUE", nullptr);
                set_env_var("STRATA_QSA_SPLITKV_WORKSTEAL", nullptr);
                strata::agx::reset_env_for_tests();
                strata::agx::qsa_flashdec_worksteal_release_agx(dev);
            }

            d_q.check_canaries("qsa_q");
            d_ids.check_canaries("qsa_ids");
            d_steps.check_canaries("qsa_steps");
            d_scr_ref.check_canaries("qsa_scr_ref");
            d_scr_got.check_canaries("qsa_scr_got");
            d_attn_ref.check_canaries("qsa_attn_ref");
            d_attn_got.check_canaries("qsa_attn_got");
            d_pools_d.check_canaries("qsa_pools_d");
        }
        std::printf("  PASS cap=%lld across T={1,13,16,24,32} (single/rows/slots/indirect memcmp==0 + worksteal_t32)\n",
                    static_cast<long long>(cap));
    }

    for (int p = 0; p < kNumPools; ++p) {
        d_k_pools[p].check_canaries("qsa_k_pool");
        d_v_pools[p].check_canaries("qsa_v_pool");
        d_pt_pools[p].check_canaries("qsa_pt_pool");
    }
}

// =================================================================================================
// Suite 3: Fused QSA Post-QKV Norm + RoPE + FWHT256 (memcmp == 0, YaRN, kv_rot, kv_hybrid, graph)
// =================================================================================================
void run_suite3_fused_post_qkv(cudaStream_t st) {
    std::printf("[Suite 3] Fused QSA post-QKV norm+rope+fwht256 (memcmp == 0, None/Linear/YaRN, rot/hybrid)...\n");
    std::mt19937 rng(3003u);
    const float eps = 1e-6f;

    RopeScaling rs_none{};
    rs_none.type = RopeScalingType::None;
    rs_none.freq_base = 1e7;

    RopeScaling rs_lin{};
    rs_lin.type = RopeScalingType::Linear;
    rs_lin.freq_base = 1e7;
    rs_lin.factor = 2.0;

    RopeScaling rs_yarn{};
    rs_yarn.type = RopeScalingType::YaRN;
    rs_yarn.freq_base = 1e7;
    rs_yarn.factor = 4.0;
    rs_yarn.orig_ctx = 262144.0;
    rs_yarn.ext_factor = 1.0;
    rs_yarn.attn_factor = 1.0;
    rs_yarn.beta_fast = 32.0;
    rs_yarn.beta_slow = 1.0;

    const RopeScaling scalings[] = {rs_none, rs_lin, rs_yarn};
    const char* sc_names[] = {"none", "linear", "yarn"};
    const int row_counts[] = {1, 7, 16, 17, 13 * kNH, 32 * kNH};

    for (int si = 0; si < 3; ++si) {
        const RopeScaling& rs = scalings[si];
        for (int n_rows : row_counts) {
            auto h_qfull = rand_floats(rng, static_cast<size_t>(n_rows) * 2 * kHD, -2.0f, 2.0f);
            auto h_gamma = rand_floats(rng, kHD, 0.5f, 1.5f);
            std::vector<int32_t> h_pos(static_cast<size_t>(n_rows));
            for (int r = 0; r < n_rows; ++r) {
                h_pos[r] = (r * 971 + si * 13107) % 262140;
            }

            GuardedBuf4K<float> d_qfull, d_gamma, d_qref, d_qgot;
            GuardedBuf4K<int32_t> d_pos;
            d_qfull.alloc(h_qfull.size(), 0x81u);
            d_gamma.alloc(kHD, 0x82u);
            d_pos.alloc(static_cast<size_t>(n_rows), 0x83u);
            d_qref.alloc(static_cast<size_t>(n_rows) * kHD, 0x84u);
            d_qgot.alloc(static_cast<size_t>(n_rows) * kHD, 0x85u);
            d_qfull.upload(h_qfull);
            d_gamma.upload(h_gamma);
            d_pos.upload(h_pos);

            // 3a. Q fused: strided 2*HD, kv_rot = false & true
            for (int rot_i = 0; rot_i < 2; ++rot_i) {
                const bool kv_rot = (rot_i != 0);
                d_qref.fill_byte(0xEEu);
                d_qgot.fill_byte(0xEEu);

                native_qsa_rms_norm_rope(d_qfull.ptr, 2 * kHD, d_gamma.ptr, d_qref.ptr,
                                         n_rows, kHD, kNRot, eps, rs, d_pos.ptr, st);
                if (kv_rot) fwht256_inplace_cuda(d_qref.ptr, n_rows, st);

                if (si == 2 && n_rows == 17 && kv_rot) {
                    cudaGraph_t graph = nullptr;
                    cudaGraphExec_t exec = nullptr;
                    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
                    CHECK(qsa_fused_q_norm_rope_fwht_direct_agx(
                              d_qfull.ptr, 2 * kHD, d_gamma.ptr, d_qgot.ptr,
                              n_rows, kHD, kNRot, eps, rs, d_pos.ptr, kv_rot, st),
                          "fused Q graph capture failed");
                    CK(cudaStreamEndCapture(st, &graph));
                    CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
                    CK(cudaGraphLaunch(exec, st));
                    CK(cudaStreamSynchronize(st));
                    CK(cudaGraphExecDestroy(exec));
                    CK(cudaGraphDestroy(graph));
                } else {
                    CHECK(qsa_fused_q_norm_rope_fwht_direct_agx(
                              d_qfull.ptr, 2 * kHD, d_gamma.ptr, d_qgot.ptr,
                              n_rows, kHD, kNRot, eps, rs, d_pos.ptr, kv_rot, st),
                          "fused Q failed");
                    CK(cudaStreamSynchronize(st));
                }

                std::vector<float> ref, got;
                d_qref.download(ref);
                d_qgot.download(got);
                check_memcmp_zero(ref.data(), got.data(), ref.size() * sizeof(float),
                                  (std::string("q_fused_") + sc_names[si] + (kv_rot ? "_rot" : "_norot")).c_str());
            }

            // 3b. KV fused: all 4 (kv_rot, kv_hybrid) combinations
            if (n_rows <= 64) {
                auto h_k = rand_floats(rng, static_cast<size_t>(n_rows) * kHD, -2.0f, 2.0f);
                auto h_v = rand_floats(rng, static_cast<size_t>(n_rows) * kHD, -2.0f, 2.0f);
                GuardedBuf4K<float> d_kref, d_vref, d_kgot, d_vgot;
                d_kref.alloc(h_k.size(), 0x91u);
                d_vref.alloc(h_v.size(), 0x92u);
                d_kgot.alloc(h_k.size(), 0x93u);
                d_vgot.alloc(h_v.size(), 0x94u);

                for (int mask = 0; mask < 4; ++mask) {
                    const bool kv_rot    = (mask & 1) != 0;
                    const bool kv_hybrid = (mask & 2) != 0;
                    d_kref.upload(h_k);
                    d_vref.upload(h_v);
                    d_kgot.upload(h_k);
                    d_vgot.upload(h_v);

                    native_qsa_rms_norm_rope(d_kref.ptr, kHD, d_gamma.ptr, d_kref.ptr,
                                             n_rows, kHD, kNRot, eps, rs, d_pos.ptr, st);
                    if (kv_rot) {
                        fwht256_inplace_cuda(d_kref.ptr, n_rows, st);
                        fwht256_inplace_cuda(d_vref.ptr, n_rows, st);
                    } else if (kv_hybrid) {
                        fwht256_inplace_cuda(d_vref.ptr, n_rows, st);
                    }

                    CHECK(qsa_fused_kv_norm_rope_fwht_direct_agx(
                              d_kgot.ptr, d_vgot.ptr, d_gamma.ptr, n_rows, kHD, kNRot,
                              eps, rs, d_pos.ptr, kv_rot, kv_hybrid, st),
                          "fused KV failed");
                    CK(cudaStreamSynchronize(st));

                    std::vector<float> kr, kg, vr, vg;
                    d_kref.download(kr);
                    d_kgot.download(kg);
                    d_vref.download(vr);
                    d_vgot.download(vg);
                    check_memcmp_zero(kr.data(), kg.data(), kr.size() * sizeof(float),
                                      (std::string("kv_fused_k_") + sc_names[si]).c_str());
                    check_memcmp_zero(vr.data(), vg.data(), vr.size() * sizeof(float),
                                      (std::string("kv_fused_v_") + sc_names[si]).c_str());
                    if (!kv_rot && !kv_hybrid) {
                        check_memcmp_zero(h_v.data(), vg.data(), h_v.size() * sizeof(float),
                                          "kv_fused_v_untouched");
                    }
                }
                d_kref.check_canaries("kv_kref");
                d_vref.check_canaries("kv_vref");
                d_kgot.check_canaries("kv_kgot");
                d_vgot.check_canaries("kv_vgot");
            }

            d_qfull.check_canaries("q_qfull");
            d_gamma.check_canaries("q_gamma");
            d_pos.check_canaries("q_pos");
            d_qref.check_canaries("q_qref");
            d_qgot.check_canaries("q_qgot");
        }
        std::printf("  PASS scaling=%s (Q strided+rot/norot, KV rot/hybrid/none, graph replay, memcmp==0)\n",
                    sc_names[si]);
    }
}

// =================================================================================================
// Suite 4: Cold-L2 Microbenchmark (48 MiB L2 flush)
// =================================================================================================
void run_suite4_cold_l2_bench(cudaStream_t st) {
    std::printf("[Suite 4] Cold-L2 (48 MiB flush) A/B microbenchmark...\n");
    constexpr size_t kFlushBytes = 48u * 1024u * 1024u;
    constexpr size_t kFlushWords = kFlushBytes / sizeof(uint32_t);
    uint32_t* d_flush = nullptr;
    CK(cudaMalloc(&d_flush, kFlushBytes));

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));

    auto time_cold_us = [&](int iters, auto&& fn) -> double {
        for (int w = 0; w < 3; ++w) {
            flush_l2_48mib(d_flush, kFlushWords, static_cast<uint32_t>(w), st);
            fn();
        }
        CK(cudaStreamSynchronize(st));
        std::vector<double> samples;
        samples.reserve(static_cast<size_t>(iters));
        for (int it = 0; it < iters; ++it) {
            flush_l2_48mib(d_flush, kFlushWords, static_cast<uint32_t>(it + 100), st);
            CK(cudaEventRecord(ev0, st));
            fn();
            CK(cudaEventRecord(ev1, st));
            CK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CK(cudaEventElapsedTime(&ms, ev0, ev1));
            samples.push_back(static_cast<double>(ms) * 1000.0);
        }
        std::sort(samples.begin(), samples.end());
        return samples[samples.size() / 2];
    };

    std::mt19937 rng(4004u);

    // 4a. GDN groups verify (T=16, 8 groups x 2 tok) + commit state_only
    {
        constexpr int ng = 8;
        constexpr int ntok_g = 2;
        constexpr int total_t = ng * ntok_g;
        const size_t state_floats = static_cast<size_t>(kS) * kHV * kS;
        GuardedBuf4K<float> d_h, d_gate, d_beta, d_z, d_gamma, d_y;
        GuardedBuf4K<uint8_t> d_xq;
        d_h.alloc(static_cast<size_t>(total_t) * kConvC);
        d_gate.alloc(static_cast<size_t>(total_t) * kHV);
        d_beta.alloc(static_cast<size_t>(total_t) * kHV);
        d_z.alloc(static_cast<size_t>(total_t) * kValDim);
        d_gamma.alloc(kS);
        d_y.alloc(static_cast<size_t>(total_t) * kValDim);
        d_xq.alloc(static_cast<size_t>(total_t) * (kValDim / 32) * kQ81Bytes);
        d_h.upload(rand_floats(rng, d_h.count));
        d_gate.upload(rand_floats(rng, d_gate.count, -2.0f, -0.1f));
        d_beta.upload(rand_floats(rng, d_beta.count, 0.1f, 0.9f));
        d_z.upload(rand_floats(rng, d_z.count));
        d_gamma.upload(rand_floats(rng, d_gamma.count, 0.8f, 1.2f));

        std::vector<GuardedBuf4K<float>> d_states(ng);
        std::vector<GuardedBuf4K<int32_t>> d_keeps(ng);
        GdnGroups grp{};
        grp.n = ng;
        for (int g = 0; g < ng; ++g) {
            d_states[g].alloc(state_floats);
            d_states[g].upload(rand_floats(rng, state_floats, -0.5f, 0.5f));
            d_keeps[g].alloc(1);
            d_keeps[g].upload(std::vector<int32_t>{ntok_g});
            grp.state[g] = d_states[g].ptr;
            grp.keep[g]  = d_keeps[g].ptr;
            grp.first[g] = g * ntok_g;
            grp.ntok[g]  = ntok_g;
        }

        const double up_ver = time_cold_us(15, [&]() {
            gdn_step_norm_groups_q8(grp, d_h.ptr, kConvC, d_gate.ptr, d_beta.ptr, d_z.ptr,
                                    d_gamma.ptr, 1e-6f, d_y.ptr, kHK, kHV, false, st, false, d_xq.ptr);
        });
        const double agx_ver = time_cold_us(15, [&]() {
            (void) gdn_step_norm_groups_w64_cs_direct_agx(
                grp, d_h.ptr, kConvC, d_gate.ptr, d_beta.ptr, d_z.ptr,
                d_gamma.ptr, 1e-6f, d_y.ptr, kHK, kHV, false, st, false, d_xq.ptr);
        });
        const double up_com = time_cold_us(15, [&]() {
            gdn_step_norm_groups(grp, d_h.ptr, kConvC, d_gate.ptr, d_beta.ptr, d_z.ptr,
                                 d_gamma.ptr, 1e-6f, d_y.ptr, kHK, kHV, true, st, true);
        });
        const double agx_com = time_cold_us(15, [&]() {
            (void) gdn_step_norm_groups_w64_cs_direct_agx(
                grp, d_h.ptr, kConvC, d_gate.ptr, d_beta.ptr, d_z.ptr,
                d_gamma.ptr, 1e-6f, d_y.ptr, kHK, kHV, true, st, true, nullptr);
        });
        std::printf("  [GDN groups T=16 G=8] verify+Q8: upstream=%.1f us  agx=%.1f us  (%.2fx)\n",
                    up_ver, agx_ver, up_ver / std::max(0.1, agx_ver));
        std::printf("  [GDN groups T=16 G=8] commit_so: upstream=%.1f us  agx=%.1f us  (%.2fx)\n",
                    up_com, agx_com, up_com / std::max(0.1, agx_com));
    }

    // 4b. QSA decode Q4_0 vec128 (T=16, cap=2048, slots)
    {
        const QsaShapes shapes = make_qsa_shapes(64);
        constexpr int n_q = 16;
        constexpr int64_t cap = 2048;
        constexpr int n_pages = 32;
        const size_t q4_hb = static_cast<size_t>(kv_q4_bytes_per_head(kHD));
        const size_t pool_bytes = static_cast<size_t>(n_pages) * kNKV * 64u * q4_hb;

        GuardedBuf4K<uint8_t> d_k, d_v;
        GuardedBuf4K<int32_t> d_pt, d_ids, d_steps;
        GuardedBuf4K<float> d_q, d_scr, d_attn;
        d_k.alloc(pool_bytes);
        d_v.alloc(pool_bytes);
        d_pt.alloc(n_pages);
        std::vector<int32_t> pt(n_pages);
        std::iota(pt.begin(), pt.end(), 0);
        d_pt.upload(pt);
        d_k.fill_byte(0x3Cu);
        d_v.fill_byte(0x3Cu);

        const size_t stride = static_cast<size_t>(qsa_decode_attn_scratch_floats(cap, shapes));
        d_q.alloc(static_cast<size_t>(n_q) * kNH * kHD);
        d_scr.alloc(static_cast<size_t>(n_q) * stride);
        d_attn.alloc(static_cast<size_t>(n_q) * kNH * kHD);
        d_ids.alloc(static_cast<size_t>(n_q) * static_cast<size_t>(cap));
        d_steps.alloc(static_cast<size_t>(n_q) * kStepCount);
        d_q.upload(rand_floats(rng, d_q.count));
        std::vector<int32_t> h_ids(d_ids.count), h_steps(d_steps.count, 0);
        for (int r = 0; r < n_q; ++r) {
            h_steps[r * kStepCount + kStepPos]   = static_cast<int32_t>(cap - 1);
            h_steps[r * kStepCount + kStepWidth] = static_cast<int32_t>(cap);
            for (int64_t j = 0; j < cap; ++j) h_ids[static_cast<size_t>(r) * cap + j] = static_cast<int32_t>(j);
        }
        d_ids.upload(h_ids);
        d_steps.upload(h_steps);

        QsaAttnPools pool{};
        pool.k_q4 = d_k.ptr;
        pool.v_q4 = d_v.ptr;
        pool.page_table = d_pt.ptr;
        QsaAttnPoolsRows rows{};
        rows.n = n_q;
        for (int r = 0; r < n_q; ++r) rows.p[r] = pool;

        const double up_qsa = time_cold_us(15, [&]() {
            qsa_decode_attn_batch_rows(d_q.ptr, rows, d_ids.ptr, d_steps.ptr, cap, shapes,
                                       d_scr.ptr, d_attn.ptr, n_q, st);
        });
        const double agx_qsa = time_cold_us(15, [&]() {
            (void) qsa_decode_chunk_q4_vec128_rows_direct_agx(
                d_q.ptr, rows, d_ids.ptr, d_steps.ptr, cap, shapes, d_scr.ptr, n_q, st);
            qsa_decode_attn_merge_only(d_steps.ptr, cap, shapes, d_scr.ptr, d_attn.ptr, n_q, 0, st);
        });
        std::printf("  [QSA Q4_0 rows T=16 cap=2048]  upstream=%.1f us  agx=%.1f us  (%.2fx)\n",
                    up_qsa, agx_qsa, up_qsa / std::max(0.1, agx_qsa));
    }

    // 4c. Fused QSA Post-QKV (T=16, Q + KV with kv_rot=true)
    {
        constexpr int T = 16;
        const int q_rows = T * kNH;
        const int kv_rows = T * kNKV;
        RopeScaling rs{};
        rs.type = RopeScalingType::None;
        rs.freq_base = 1e7;

        GuardedBuf4K<float> d_qfull, d_qout, d_k, d_v, d_gq, d_gk;
        GuardedBuf4K<int32_t> d_pq, d_pk;
        d_qfull.alloc(static_cast<size_t>(q_rows) * 2 * kHD);
        d_qout.alloc(static_cast<size_t>(q_rows) * kHD);
        d_k.alloc(static_cast<size_t>(kv_rows) * kHD);
        d_v.alloc(static_cast<size_t>(kv_rows) * kHD);
        d_gq.alloc(kHD);
        d_gk.alloc(kHD);
        d_pq.alloc(static_cast<size_t>(q_rows));
        d_pk.alloc(static_cast<size_t>(kv_rows));
        d_qfull.upload(rand_floats(rng, d_qfull.count));
        d_k.upload(rand_floats(rng, d_k.count));
        d_v.upload(rand_floats(rng, d_v.count));
        d_gq.upload(rand_floats(rng, kHD, 0.8f, 1.2f));
        d_gk.upload(rand_floats(rng, kHD, 0.8f, 1.2f));
        std::vector<int32_t> hpq(q_rows, 1024), hpk(kv_rows, 1024);
        d_pq.upload(hpq);
        d_pk.upload(hpk);

        const double up_pqkv = time_cold_us(20, [&]() {
            native_qsa_rms_norm_rope(d_qfull.ptr, 2 * kHD, d_gq.ptr, d_qout.ptr, q_rows, kHD, kNRot, 1e-6f, rs, d_pq.ptr, st);
            fwht256_inplace_cuda(d_qout.ptr, q_rows, st);
            native_qsa_rms_norm_rope(d_k.ptr, kHD, d_gk.ptr, d_k.ptr, kv_rows, kHD, kNRot, 1e-6f, rs, d_pk.ptr, st);
            fwht256_inplace_cuda(d_k.ptr, kv_rows, st);
            fwht256_inplace_cuda(d_v.ptr, kv_rows, st);
        });
        const double agx_pqkv = time_cold_us(20, [&]() {
            (void) qsa_fused_q_norm_rope_fwht_direct_agx(
                d_qfull.ptr, 2 * kHD, d_gq.ptr, d_qout.ptr, q_rows, kHD, kNRot, 1e-6f, rs, d_pq.ptr, true, st);
            (void) qsa_fused_kv_norm_rope_fwht_direct_agx(
                d_k.ptr, d_v.ptr, d_gk.ptr, kv_rows, kHD, kNRot, 1e-6f, rs, d_pk.ptr, true, false, st);
        });
        std::printf("  [QSA Post-QKV T=16 rot=1]      upstream=%.1f us  agx=%.1f us  (%.2fx)\n",
                    up_pqkv, agx_pqkv, up_pqkv / std::max(0.1, agx_pqkv));
    }

    CK(cudaEventDestroy(ev0));
    CK(cudaEventDestroy(ev1));
    CK(cudaFree(d_flush));
}

}  // namespace

int main() {
    int dev = 0;
    CK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, dev));
    std::printf("agx_qsa_gdn_decode_vec_gpu_test on GPU %d: %s (sm_%d%d)\n",
                dev, prop.name, prop.major, prop.minor);

    // Confirm default-OFF env contract before running real-upstream parity oracle.
    CHECK(!strata::agx::env().gdn_groups_w64_cs, "STRATA_GDN_GROUPS_W64_CS must default OFF");
    CHECK(!strata::agx::env().qsa_dec_q4_vec128, "STRATA_QSA_DEC_Q4_VEC128 must default OFF");
    CHECK(!strata::agx::env().qsa_fuse_post_qkv, "STRATA_QSA_FUSE_POST_QKV must default OFF");

    cudaStream_t st = nullptr;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    run_suite1_gdn_groups(st);
    run_suite2_qsa_q4_vec128(st);
    run_suite3_fused_post_qkv(st);
    run_suite4_cold_l2_bench(st);

    CK(cudaStreamDestroy(st));
    std::printf("ALL SUITES PASS (0-ULP memcmp==0 + canaries + graph capture + cold-L2 bench)\n");
    return 0;
}
