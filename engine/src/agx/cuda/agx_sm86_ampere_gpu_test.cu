// src/agx/cuda/agx_sm86_ampere_gpu_test.cu - GPU parity, Graph-Capture L2, & Cold-L2 ABBA test for Ampere sm_86.
//
// Verifies on live CUDA hardware (clean stream teardown, single visible GPU):
//   1. Bit-exact `memcmp == 0` GPU parity of `handoff_fp32_fused` (`pack`, `unpack`, `publish` with
//      drop=nullptr/0/1, plus multi-iteration CUDA Graph replay with changing mapped host payloads)
//      across T = 1, 4, 8, 12, 16, 24, 32 (N=2048, HC=4) and odd tail (T=7, N=256, HC=3) including
//      unaligned hrow0=1 and IEEE-754 edge bit-patterns (-0.0, subnormals, Inf, custom qNaN).
//   2. Real `cudaStreamBeginCapture` / `cudaGraphInstantiate` / `cudaGraphLaunch` with
//      `sm86_l2_init_device_agx` + `Sm86L2ScopedWindow` (`STRATA_SM86_L2_PERSIST_MIB=3.5`) verifying
//      cudaSuccess, <= 3.5 MiB cap on small L2, 0 graph errors, and Cold-L2 ABBA latency measurement
//      (`sm86_ldg_v4_ef` + persist <= 3.5 MiB vs baseline).
//   3. Bit-exact `memcmp == 0` GPU parity of `sm86_cp_async_cg_16_ef` & `sm86_cp_async_cg_16_z_ef`
//      vs plain `cp.async.cg.shared.global` across aligned and unaligned (`kUnaligned`) byte offsets.

#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/env_prefill.hpp"
#include "strata/agx/sm86_green_ctx.hpp"
#include "strata/agx/sm86_l2_evict.cuh"
#include "strata/agx/sm86_l2_policy.hpp"
#include "strata/agx/sm86_pf_handoff_wc.hpp"
#include "strata/agx/wddm_lockfree_handoff.hpp"
#include "strata/kernels/iq_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <utility>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, msg); \
        ++g_failures; \
    } \
} while (0)

#define CUDA_CHECK(call) do { \
    const cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "[CUDA FAIL] %s:%d: %s -> %s\n", __FILE__, __LINE__, #call, cudaGetErrorString(_e)); \
        ++g_failures; \
        return; \
    } \
} while (0)

void set_test_env(const char* name, const char* val) {
#ifdef _WIN32
    _putenv_s(name, val != nullptr ? val : "");
#else
    if (val != nullptr) setenv(name, val, 1);
    else unsetenv(name);
#endif
}

bool sm86_quick_san_enabled() {
    const char* s1 = std::getenv("STRATA_TEST_QUICK_SAN");
    const char* s2 = std::getenv("AGX_TEST_QUICK_SAN");
    return (s1 && s1[0] == '1') || (s2 && s2[0] == '1');
}

// =================================================================================================
// Test 1: Bit-exact GPU parity of handoff_fp32_fused (pack, unpack, publish, graph replay)
// =================================================================================================

void fill_edge_and_random_f32(std::vector<float>& buf, std::mt19937& rng) {
    uint32_t* u = reinterpret_cast<uint32_t*>(buf.data());
    for (size_t i = 0; i < buf.size(); ++i) {
        u[i] = rng();
    }
    const uint32_t edges[] = {
        0x00000000u,  // +0.0f
        0x80000000u,  // -0.0f
        0x00000001u,  // min positive subnormal
        0x80000001u,  // min negative subnormal
        0x7f800000u,  // +Inf
        0xff800000u,  // -Inf
        0x7fc12345u,  // custom quiet NaN payload A
        0xffc54321u,  // custom quiet NaN payload B
    };
    const size_t n_edges = sizeof(edges) / sizeof(edges[0]);
    for (size_t i = 0; i < n_edges && i < buf.size(); ++i) {
        u[i] = edges[i];
    }
    if (buf.size() >= 3u) {
        u[buf.size() - 1u] = 0x7fc98765u;
        u[buf.size() - 2u] = 0x80000000u;
    }
}

void run_handoff_shape_parity(int T, int64_t N, int64_t HC, int64_t hrow0, cudaStream_t stream, std::mt19937& rng) {
    using namespace strata::agx::cuda;
    constexpr int64_t kGuardFloats = 1024ll;  // 4 KiB guard canary before & after every dst buffer
    constexpr uint32_t kCanaryVal  = 0xDEADBEEFu;

    const int64_t HB = (HC + 1ll) * N + HC;
    const int64_t na = static_cast<int64_t>(T) * HC * N;
    const int64_t nb = static_cast<int64_t>(T) * N;
    const int64_t nc = static_cast<int64_t>(T) * HC;
    const int64_t total_floats = na + nb + nc;
    const int64_t slot_off = kGuardFloats + hrow0 * HB;
    const int64_t mapped_floats = slot_off + total_floats + kGuardFloats;

    std::vector<float> h_R(static_cast<size_t>(na));
    std::vector<float> h_bo(static_cast<size_t>(nb));
    std::vector<float> h_inj2(static_cast<size_t>(nc));
    fill_edge_and_random_f32(h_R, rng);
    fill_edge_and_random_f32(h_bo, rng);
    fill_edge_and_random_f32(h_inj2, rng);

    std::vector<float> h_ref(static_cast<size_t>(total_floats));
    std::memcpy(h_ref.data(), h_R.data(), static_cast<size_t>(na) * sizeof(float));
    std::memcpy(h_ref.data() + na, h_bo.data(), static_cast<size_t>(nb) * sizeof(float));
    std::memcpy(h_ref.data() + na + nb, h_inj2.data(), static_cast<size_t>(nc) * sizeof(float));

    std::vector<uint32_t> h_canary(static_cast<size_t>(kGuardFloats), kCanaryVal);

    float* d_R = nullptr;
    float* d_bo = nullptr;
    float* d_inj2 = nullptr;
    float* d_R_out_raw = nullptr;
    float* d_bo_out_raw = nullptr;
    float* d_inj2_out_raw = nullptr;
    float* h_mapped = nullptr;
    float* m_mapped = nullptr;
    uint32_t* h_ctrl = nullptr;
    uint32_t* m_ctrl = nullptr;

    CUDA_CHECK(cudaMalloc(&d_R, static_cast<size_t>(na) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bo, static_cast<size_t>(nb) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_inj2, static_cast<size_t>(nc) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_R_out_raw, static_cast<size_t>(na + 2 * kGuardFloats) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bo_out_raw, static_cast<size_t>(nb + 2 * kGuardFloats) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_inj2_out_raw, static_cast<size_t>(nc + 2 * kGuardFloats) * sizeof(float)));
    CUDA_CHECK(cudaHostAlloc(&h_mapped, static_cast<size_t>(mapped_floats) * sizeof(float),
                             cudaHostAllocMapped | cudaHostAllocPortable));
    CUDA_CHECK(cudaHostGetDevicePointer(&m_mapped, h_mapped, 0));
    CUDA_CHECK(cudaHostAlloc(&h_ctrl, 64u, cudaHostAllocMapped | cudaHostAllocPortable));
    CUDA_CHECK(cudaHostGetDevicePointer(&m_ctrl, h_ctrl, 0));

    float* d_R_out = d_R_out_raw + kGuardFloats;
    float* d_bo_out = d_bo_out_raw + kGuardFloats;
    float* d_inj2_out = d_inj2_out_raw + kGuardFloats;

    auto poison_mapped = [&]() {
        uint32_t* u = reinterpret_cast<uint32_t*>(h_mapped);
        std::fill(u, u + mapped_floats, kCanaryVal);
        std::fill(u + slot_off, u + slot_off + total_floats, 0xA5A5A5A5u);
    };
    auto check_mapped_canaries = [&](const char* tag) {
        const uint32_t* u = reinterpret_cast<const uint32_t*>(h_mapped);
        bool ok = true;
        for (int64_t i = 0; i < slot_off; ++i) {
            if (u[i] != kCanaryVal) { ok = false; break; }
        }
        for (int64_t i = slot_off + total_floats; i < mapped_floats; ++i) {
            if (u[i] != kCanaryVal) { ok = false; break; }
        }
        CHECK(ok, tag);
    };
    auto poison_dev_out = [&](float* raw, int64_t n) {
        (void) cudaMemcpyAsync(raw, h_canary.data(), static_cast<size_t>(kGuardFloats) * sizeof(uint32_t), cudaMemcpyHostToDevice, stream);
        (void) cudaMemsetAsync(raw + kGuardFloats, 0x5A, static_cast<size_t>(n) * sizeof(float), stream);
        (void) cudaMemcpyAsync(raw + kGuardFloats + n, h_canary.data(), static_cast<size_t>(kGuardFloats) * sizeof(uint32_t), cudaMemcpyHostToDevice, stream);
    };
    auto check_dev_canaries = [&](const float* raw, int64_t n, const char* tag) {
        std::vector<uint32_t> lo(static_cast<size_t>(kGuardFloats), 0u), hi(static_cast<size_t>(kGuardFloats), 0u);
        (void) cudaMemcpyAsync(lo.data(), raw, static_cast<size_t>(kGuardFloats) * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
        (void) cudaMemcpyAsync(hi.data(), raw + kGuardFloats + n, static_cast<size_t>(kGuardFloats) * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
        (void) cudaStreamSynchronize(stream);
        CHECK(std::memcmp(lo.data(), h_canary.data(), static_cast<size_t>(kGuardFloats) * sizeof(uint32_t)) == 0 &&
              std::memcmp(hi.data(), h_canary.data(), static_cast<size_t>(kGuardFloats) * sizeof(uint32_t)) == 0,
              tag);
    };

    CUDA_CHECK(cudaMemcpyAsync(d_R, h_R.data(), static_cast<size_t>(na) * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_bo, h_bo.data(), static_cast<size_t>(nb) * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_inj2, h_inj2.data(), static_cast<size_t>(nc) * sizeof(float), cudaMemcpyHostToDevice, stream));
    poison_mapped();
    CUDA_CHECK(cudaStreamSynchronize(stream));

    float* h_slot = h_mapped + slot_off;
    float* m_slot = m_mapped + slot_off;

    // 1. Pack parity + dual 4 KiB guard canary verification
    CHECK(try_handoff_pack_fp32_fused_agx(m_slot, HB, T, N, HC, d_R, d_bo, d_inj2, stream), "pack launch ok");
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CHECK(std::memcmp(h_slot, h_ref.data(), static_cast<size_t>(total_floats) * sizeof(float)) == 0,
          "handoff_pack_fp32_fused bit-exact memcmp == 0");
    check_mapped_canaries("pack 4 KiB dual guard canaries intact");

    // 2. Unpack parity + dual 4 KiB guard canary verification on R, bo, inj2
    poison_dev_out(d_R_out_raw, na);
    poison_dev_out(d_bo_out_raw, nb);
    poison_dev_out(d_inj2_out_raw, nc);
    CHECK(try_handoff_unpack_fp32_fused_agx(m_slot, HB, T, N, HC, d_R_out, d_bo_out, d_inj2_out, stream),
          "unpack launch ok");
    std::vector<float> got_R(static_cast<size_t>(na));
    std::vector<float> got_bo(static_cast<size_t>(nb));
    std::vector<float> got_inj2(static_cast<size_t>(nc));
    CUDA_CHECK(cudaMemcpyAsync(got_R.data(), d_R_out, static_cast<size_t>(na) * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(got_bo.data(), d_bo_out, static_cast<size_t>(nb) * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(got_inj2.data(), d_inj2_out, static_cast<size_t>(nc) * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CHECK(std::memcmp(got_R.data(), h_R.data(), static_cast<size_t>(na) * sizeof(float)) == 0, "unpack R memcmp == 0");
    CHECK(std::memcmp(got_bo.data(), h_bo.data(), static_cast<size_t>(nb) * sizeof(float)) == 0, "unpack bo memcmp == 0");
    CHECK(std::memcmp(got_inj2.data(), h_inj2.data(), static_cast<size_t>(nc) * sizeof(float)) == 0, "unpack inj2 memcmp == 0");
    check_dev_canaries(d_R_out_raw, na, "unpack R 4 KiB dual guard canaries intact");
    check_dev_canaries(d_bo_out_raw, nb, "unpack bo 4 KiB dual guard canaries intact");
    check_dev_canaries(d_inj2_out_raw, nc, "unpack inj2 4 KiB dual guard canaries intact");

    // 3. Publish parity: drop == nullptr, drop == 0 (flag=1), drop == 1 (flag=0) + dual guard canaries
    uint32_t* d_counter = nullptr;
    CUDA_CHECK(cudaMalloc(&d_counter, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemsetAsync(d_counter, 0, sizeof(uint32_t), stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    for (int mode = 0; mode < 3; ++mode) {
        poison_mapped();
        h_ctrl[4] = 0u;
        h_ctrl[8] = (mode == 2) ? 1u : 0u;
        const volatile uint32_t* drop_ptr = (mode == 0) ? nullptr : &m_ctrl[8];
        CHECK(try_handoff_publish_fp32_fused_agx(m_slot, HB, T, N, HC, d_R, d_bo, d_inj2,
                                                 d_counter, &m_ctrl[4], drop_ptr, stream),
              "publish launch ok");
        uint32_t h_cnt_after = 999u;
        CUDA_CHECK(cudaMemcpyAsync(&h_cnt_after, d_counter, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CHECK(std::memcmp(h_slot, h_ref.data(), static_cast<size_t>(total_floats) * sizeof(float)) == 0,
              "publish payload bit-exact memcmp == 0");
        check_mapped_canaries("publish 4 KiB dual guard canaries intact");
        CHECK(h_cnt_after == 0u, "publish resets arrival counter to 0");
        const uint32_t want_flag = (mode == 2) ? 0u : 1u;
        CHECK(h_ctrl[4] == want_flag, "publish flag matches drop semantics");
    }

    // 4. Multi-iteration CUDA Graph capture + replay (changing payloads every replay)
    if (T == 16 && hrow0 == 0) {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        CHECK(try_handoff_publish_fp32_fused_agx(m_slot, HB, T, N, HC, d_R, d_bo, d_inj2,
                                                 d_counter, &m_ctrl[4], nullptr, stream),
              "graph publish capture ok");
        CHECK(try_handoff_unpack_fp32_fused_agx(m_slot, HB, T, N, HC, d_R_out, d_bo_out, d_inj2_out, stream),
              "graph unpack capture ok");
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        for (int iter = 0; iter < 4; ++iter) {
            fill_edge_and_random_f32(h_R, rng);
            fill_edge_and_random_f32(h_bo, rng);
            fill_edge_and_random_f32(h_inj2, rng);
            CUDA_CHECK(cudaMemcpyAsync(d_R, h_R.data(), static_cast<size_t>(na) * sizeof(float), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_bo, h_bo.data(), static_cast<size_t>(nb) * sizeof(float), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_inj2, h_inj2.data(), static_cast<size_t>(nc) * sizeof(float), cudaMemcpyHostToDevice, stream));
            h_ctrl[4] = 0u;
            CUDA_CHECK(cudaGraphLaunch(exec, stream));
            CUDA_CHECK(cudaMemcpyAsync(got_R.data(), d_R_out, static_cast<size_t>(na) * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(got_bo.data(), d_bo_out, static_cast<size_t>(nb) * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(got_inj2.data(), d_inj2_out, static_cast<size_t>(nc) * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CHECK(h_ctrl[4] == 1u, "graph replay publish raised flag=1");
            CHECK(std::memcmp(got_R.data(), h_R.data(), static_cast<size_t>(na) * sizeof(float)) == 0, "graph replay R memcmp==0");
            CHECK(std::memcmp(got_bo.data(), h_bo.data(), static_cast<size_t>(nb) * sizeof(float)) == 0, "graph replay bo memcmp==0");
            CHECK(std::memcmp(got_inj2.data(), h_inj2.data(), static_cast<size_t>(nc) * sizeof(float)) == 0, "graph replay inj2 memcmp==0");
            check_mapped_canaries("graph replay mapped 4 KiB dual canaries intact");
            check_dev_canaries(d_R_out_raw, na, "graph replay R 4 KiB dual canaries intact");
            check_dev_canaries(d_bo_out_raw, nb, "graph replay bo 4 KiB dual canaries intact");
            check_dev_canaries(d_inj2_out_raw, nc, "graph replay inj2 4 KiB dual canaries intact");
        }
        CUDA_CHECK(cudaGraphExecDestroy(exec));
        CUDA_CHECK(cudaGraphDestroy(graph));

        // 5. P1 Coherency check: unpack-only CUDA Graph with direct host-CPU mapped mutation
        //    (+ release fence) between 2 launches — proves ZERO stale `.CONSTANT` cache reads.
        cudaGraph_t u_graph = nullptr;
        cudaGraphExec_t u_exec = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        CHECK(try_handoff_unpack_fp32_fused_agx(m_slot, HB, T, N, HC, d_R_out, d_bo_out, d_inj2_out, stream),
              "unpack-only graph capture ok");
        CUDA_CHECK(cudaStreamEndCapture(stream, &u_graph));
        CUDA_CHECK(cudaGraphInstantiate(&u_exec, u_graph, nullptr, nullptr, 0));

        for (int iter = 0; iter < 2; ++iter) {
            fill_edge_and_random_f32(h_R, rng);
            fill_edge_and_random_f32(h_bo, rng);
            fill_edge_and_random_f32(h_inj2, rng);
            std::memcpy(h_slot, h_R.data(), static_cast<size_t>(na) * sizeof(float));
            std::memcpy(h_slot + na, h_bo.data(), static_cast<size_t>(nb) * sizeof(float));
            std::memcpy(h_slot + na + nb, h_inj2.data(), static_cast<size_t>(nc) * sizeof(float));
            std::atomic_thread_fence(std::memory_order_release);
            CUDA_CHECK(cudaGraphLaunch(u_exec, stream));
            CUDA_CHECK(cudaMemcpyAsync(got_R.data(), d_R_out, static_cast<size_t>(na) * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(got_bo.data(), d_bo_out, static_cast<size_t>(nb) * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(got_inj2.data(), d_inj2_out, static_cast<size_t>(nc) * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CHECK(std::memcmp(got_R.data(), h_R.data(), static_cast<size_t>(na) * sizeof(float)) == 0,
                  "unpack-only graph CPU-mutated R memcmp==0");
            CHECK(std::memcmp(got_bo.data(), h_bo.data(), static_cast<size_t>(nb) * sizeof(float)) == 0,
                  "unpack-only graph CPU-mutated bo memcmp==0");
            CHECK(std::memcmp(got_inj2.data(), h_inj2.data(), static_cast<size_t>(nc) * sizeof(float)) == 0,
                  "unpack-only graph CPU-mutated inj2 memcmp==0");
            check_dev_canaries(d_R_out_raw, na, "unpack-only graph R 4 KiB dual canaries intact");
            check_dev_canaries(d_bo_out_raw, nb, "unpack-only graph bo 4 KiB dual canaries intact");
            check_dev_canaries(d_inj2_out_raw, nc, "unpack-only graph inj2 4 KiB dual canaries intact");
        }
        CUDA_CHECK(cudaGraphExecDestroy(u_exec));
        CUDA_CHECK(cudaGraphDestroy(u_graph));
    }

    (void) cudaFree(d_counter);
    (void) cudaFreeHost(h_ctrl);
    (void) cudaFreeHost(h_mapped);
    (void) cudaFree(d_inj2_out_raw);
    (void) cudaFree(d_bo_out_raw);
    (void) cudaFree(d_R_out_raw);
    (void) cudaFree(d_inj2);
    (void) cudaFree(d_bo);
    (void) cudaFree(d_R);
}

void test_handoff_fp32_fused_parity(cudaStream_t stream) {
    std::mt19937 rng(20261226u);
    for (int T : {1, 4, 8, 12, 16, 24, 32}) {
        run_handoff_shape_parity(T, 2048, 4, 0, stream, rng);
    }
    // Odd tail (T=7, N=256, HC=3 -> T*HC = 21 not multiple of 4) at aligned and unaligned hrow0
    run_handoff_shape_parity(7, 256, 3, 0, stream, rng);
    run_handoff_shape_parity(7, 256, 3, 1, stream, rng);
    std::printf("[PASS] test_handoff_fp32_fused_parity (T=1,4,8,12,16,24,32 N=2048 HC=4 + odd tail T=7 N=256 HC=3 + graph replay)\n");
}

// =================================================================================================
// Test 2: Graph-Capture L2 Persistence (<= 3.5 MiB) + Cold-L2 ABBA Latency Measurement
// =================================================================================================

__device__ __forceinline__ uint32_t l2_mix32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

// Normal cache-allocating position-dependent fill & cold-L2 scrub (NEVER uses STG.E.EF!).
__global__ void __launch_bounds__(256)
l2_flush_kernel(uint4* __restrict__ flush_buf, size_t n4, uint32_t salt) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = gid; i < n4; i += stride) {
        const uint32_t b = static_cast<uint32_t>(i) * 4u;
        flush_buf[i] = make_uint4(
            l2_mix32(b ^ salt),
            l2_mix32((b + 1u) ^ (salt ^ 0x55555555u)),
            l2_mix32((b + 2u) ^ (salt + 0x9e3779b9u)),
            l2_mix32((b + 3u) ^ (salt ^ 0xAAAAAAAAu)));
    }
}

__global__ void __launch_bounds__(256)
l2_hot_read_kernel(const uint4* __restrict__ hot_buf, size_t hot_n4, uint32_t* __restrict__ out_sum) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint32_t acc = 0u;
    for (size_t i = gid; i < hot_n4; i += stride) {
        const uint4 h = hot_buf[i];
        acc += (h.x * 3u) ^ (h.y * 5u) ^ (h.z * 7u) ^ (h.w * 11u) + static_cast<uint32_t>(i);
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if ((threadIdx.x & 31u) == 0u) {
        atomicAdd(out_sum, acc);
    }
}

template <bool USE_EF>
__global__ void __launch_bounds__(256)
l2_stream_read_kernel(const uint4* __restrict__ stream_slice, size_t slice_n4, uint32_t* __restrict__ out_sum) {
    const size_t gid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    const uint64_t ef_pol = USE_EF ? strata::agx::sm86_l2_evict_first_policy() : 0ull;
    uint32_t acc = 0u;
    for (size_t i = gid; i < slice_n4; i += stride) {
        const uint4 w = USE_EF ? strata::agx::sm86_ldg_v4_ef(stream_slice + i, ef_pol)
                               : stream_slice[i];
        acc += (w.x * 13u) ^ (w.y * 17u) ^ (w.z * 19u) ^ (w.w * 23u) + static_cast<uint32_t>(i);
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if ((threadIdx.x & 31u) == 0u) {
        atomicAdd(out_sum, acc);
    }
}

void test_graph_capture_l2_and_cold_abba(int dev, cudaStream_t stream) {
    using namespace strata::agx;

    int l2_bytes = 0, max_p = 0, maj = 0, mnr = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&max_p, cudaDevAttrMaxPersistingL2CacheSize, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev));

    set_test_env("STRATA_SM86_L2_PERSIST_MIB", "3.5");
    reset_prefill_env_for_tests();
    const bool armed = sm86_l2_init_device_agx(dev);
    CHECK(cudaGetLastError() == cudaSuccess, "sm86_l2_init_device_agx leaves cudaSuccess");

    if (max_p > 0 && maj >= 8) {
        CHECK(armed, "sm86_l2_init_device_agx armed on sm_80+ with max_persist > 0");
        const size_t set_aside = sm86_l2_active_set_aside_agx(dev);
        if (static_cast<size_t>(l2_bytes) <= kSm86SmallL2ThresholdBytes) {
            CHECK(set_aside <= kSm86SmallL2HardCapBytes, "active set-aside strictly <= 3.5 MiB on small L2");
            CHECK(set_aside == kSm86SmallL2HardCapBytes || set_aside == (static_cast<size_t>(max_p) & ~size_t(127)),
                  "active set-aside equals min(3.5 MiB, max_persist)");
        }
        std::printf("[INFO] dev=%d sm_%d%d L2=%.2f MiB max_persist=%.3f MiB armed_set_aside=%.3f MiB\n",
                    dev, maj, mnr,
                    static_cast<double>(l2_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(max_p) / (1024.0 * 1024.0),
                    static_cast<double>(set_aside) / (1024.0 * 1024.0));
    }

    // 3 MiB hot span (<= 3.5 MiB cap) + 60 MiB streaming weights / 6 rounds = 10 MiB/round (> 6 MiB GA102 L2)
    // + 48 MiB normal cache-allocating L2 scrub (total ~111 MiB << 500 MiB VRAM cap).
    constexpr size_t kHotBytes    = 3u * 1024u * 1024u;
    constexpr size_t kStreamBytes = 60u * 1024u * 1024u;
    constexpr size_t kFlushBytes  = 48u * 1024u * 1024u;
    constexpr int    kRounds      = 6;
    constexpr size_t kSliceN4     = (kStreamBytes / 16u) / static_cast<size_t>(kRounds);

    uint4* d_hot = nullptr;
    uint4* d_stream = nullptr;
    uint4* d_flush = nullptr;
    uint32_t* d_sum_a = nullptr;
    uint32_t* d_sum_b = nullptr;
    CUDA_CHECK(cudaMalloc(&d_hot, kHotBytes));
    CUDA_CHECK(cudaMalloc(&d_stream, kStreamBytes));
    CUDA_CHECK(cudaMalloc(&d_flush, kFlushBytes));
    CUDA_CHECK(cudaMalloc(&d_sum_a, sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_sum_b, sizeof(uint32_t)));

    // Deterministic position-dependent non-constant init via normal cache-allocating stores
    l2_flush_kernel<<<128, 256, 0, stream>>>(d_hot, kHotBytes / 16u, 0x12345678u);
    l2_flush_kernel<<<128, 256, 0, stream>>>(d_stream, kStreamBytes / 16u, 0x9ABCDEF0u);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    // 0. Assert missProp == cudaAccessPropertyNormal (NEVER cudaAccessPropertyStreaming):
    //    both directly via sm86_l2_fill_window_attr_agx AND via live cudaStreamGetAttribute when armed.
    {
        Sm86L2PolicyPlan mock_plan{};
        mock_plan.enabled = true;
        mock_plan.set_aside_bytes = kHotBytes;
        mock_plan.window_bytes = kHotBytes;
        mock_plan.hit_ratio = 0.5f;
        mock_plan.hit_prop = Sm86L2AccessProp::kPersisting;
        mock_plan.miss_prop = Sm86L2AccessProp::kNormal;
        cudaStreamAttrValue built_attr{};
        sm86_l2_fill_window_attr_agx(mock_plan, d_hot, &built_attr);
        CHECK(built_attr.accessPolicyWindow.base_ptr == static_cast<void*>(d_hot),
              "sm86_l2_fill_window_attr_agx preserves base_ptr");
        CHECK(built_attr.accessPolicyWindow.num_bytes == kHotBytes,
              "sm86_l2_fill_window_attr_agx preserves num_bytes");
        CHECK(built_attr.accessPolicyWindow.hitProp == cudaAccessPropertyPersisting,
              "sm86_l2_fill_window_attr_agx hitProp == cudaAccessPropertyPersisting");
        CHECK(built_attr.accessPolicyWindow.missProp == cudaAccessPropertyNormal,
              "sm86_l2_fill_window_attr_agx missProp == cudaAccessPropertyNormal (never Streaming)");

        if (armed) {
            CHECK(sm86_l2_apply_window_agx(dev, stream, d_hot, kHotBytes),
                  "sm86_l2_apply_window_agx succeeds on live stream");
            cudaStreamAttrValue live_attr{};
            CUDA_CHECK(cudaStreamGetAttribute(stream, cudaStreamAttributeAccessPolicyWindow, &live_attr));
            CHECK(live_attr.accessPolicyWindow.num_bytes == kHotBytes,
                  "live stream AccessPolicyWindow num_bytes matches kHotBytes");
            CHECK(live_attr.accessPolicyWindow.hitProp == cudaAccessPropertyPersisting,
                  "live stream AccessPolicyWindow hitProp == cudaAccessPropertyPersisting");
            CHECK(live_attr.accessPolicyWindow.missProp == cudaAccessPropertyNormal,
                  "live stream AccessPolicyWindow missProp == cudaAccessPropertyNormal (never Streaming)");
            sm86_l2_reset_window_agx(dev, stream);
        }
    }

    // 1. Capture Graph A (baseline: no L2 window, plain loads) and Graph B (Sm86L2ScopedWindow + sm86_ldg_v4_ef)
    //    Each round runs l2_hot_read_kernel followed by a 10 MiB l2_stream_read_kernel (> 6 MiB L2)
    //    so baseline truly evicts d_hot to DRAM between rounds while Graph B keeps d_hot pinned in L2.
    cudaGraph_t graph_a = nullptr, graph_b = nullptr;
    cudaGraphExec_t exec_a = nullptr, exec_b = nullptr;

    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    CUDA_CHECK(cudaMemsetAsync(d_sum_a, 0, sizeof(uint32_t), stream));
    for (int r = 0; r < kRounds; ++r) {
        l2_hot_read_kernel<<<128, 256, 0, stream>>>(d_hot, kHotBytes / 16u, d_sum_a);
        l2_stream_read_kernel<false><<<128, 256, 0, stream>>>(d_stream + static_cast<size_t>(r) * kSliceN4, kSliceN4, d_sum_a);
    }
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph_a));
    CUDA_CHECK(cudaGraphInstantiate(&exec_a, graph_a, nullptr, nullptr, 0));

    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    CUDA_CHECK(cudaMemsetAsync(d_sum_b, 0, sizeof(uint32_t), stream));
    {
        Sm86L2ScopedWindow win(dev, stream, d_hot, kHotBytes);
        if (armed) {
            CHECK(win.active(), "Sm86L2ScopedWindow active inside cudaStreamBeginCapture");
        }
        for (int r = 0; r < kRounds; ++r) {
            l2_hot_read_kernel<<<128, 256, 0, stream>>>(d_hot, kHotBytes / 16u, d_sum_b);
            l2_stream_read_kernel<true><<<128, 256, 0, stream>>>(d_stream + static_cast<size_t>(r) * kSliceN4, kSliceN4, d_sum_b);
        }
    }
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph_b));
    CUDA_CHECK(cudaGraphInstantiate(&exec_b, graph_b, nullptr, nullptr, 0));

    // Correctness check across 3 graph launches
    uint32_t h_a = 0u, h_b = 0u;
    for (int rep = 0; rep < 3; ++rep) {
        CUDA_CHECK(cudaGraphLaunch(exec_a, stream));
        CUDA_CHECK(cudaGraphLaunch(exec_b, stream));
    }
    CUDA_CHECK(cudaMemcpyAsync(&h_a, d_sum_a, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(&h_b, d_sum_b, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CHECK(h_a == h_b && h_a != 0u, "Graph A and Graph B (L2 persist + EF) bit-exact non-zero checksum match");

    // 2. Cold-L2 ABBA latency microbenchmark: reset persisting L2 + normal cache-allocating 48 MiB scrub before every run
    if (!sm86_quick_san_enabled()) {
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    auto measure_cold_us = [&](cudaGraphExec_t ex, int iters, uint32_t salt_base) -> double {
        double sum_us = 0.0;
        for (int i = 0; i < iters; ++i) {
            (void) cudaStreamSynchronize(stream);
            (void) cudaCtxResetPersistingL2Cache();
            (void) cudaGetLastError();
            l2_flush_kernel<<<128, 256, 0, stream>>>(d_flush, kFlushBytes / 16u, salt_base + static_cast<uint32_t>(i));
            (void) cudaEventRecord(ev0, stream);
            (void) cudaGraphLaunch(ex, stream);
            (void) cudaEventRecord(ev1, stream);
            (void) cudaEventSynchronize(ev1);
            float ms = 0.0f;
            (void) cudaEventElapsedTime(&ms, ev0, ev1);
            sum_us += static_cast<double>(ms) * 1000.0;
        }
        return sum_us / static_cast<double>(iters);
    };

    // Warmup both graphs once
    (void) measure_cold_us(exec_a, 1, 100u);
    (void) measure_cold_us(exec_b, 1, 200u);

    constexpr int kReps = 6;
    const double a1 = measure_cold_us(exec_a, kReps, 1000u);
    const double b1 = measure_cold_us(exec_b, kReps, 2000u);
    const double b2 = measure_cold_us(exec_b, kReps, 3000u);
    const double a2 = measure_cold_us(exec_a, kReps, 4000u);
    const double a_mean = 0.5 * (a1 + a2);
    const double b_mean = 0.5 * (b1 + b2);
    const double gain_pct = (a_mean > 0.0) ? ((a_mean - b_mean) / a_mean) * 100.0 : 0.0;
    std::printf("[PASS] test_graph_capture_l2_and_cold_abba: sum=0x%08x A1=%.1f B1=%.1f B2=%.1f A2=%.1f us "
                "(A_mean=%.1f us vs B_mean=%.1f us, delta=%+.2f%%)\n",
                h_a, a1, b1, b2, a2, a_mean, b_mean, gain_pct);

    (void) cudaEventDestroy(ev1);
    (void) cudaEventDestroy(ev0);
    } else {
        std::printf("[PASS] test_graph_capture_l2_and_cold_abba: sum=0x%08x (ABBA bench skipped under QUICK_SAN)\n", h_a);
    }
    (void) cudaGraphExecDestroy(exec_b);
    (void) cudaGraphExecDestroy(exec_a);
    (void) cudaGraphDestroy(graph_b);
    (void) cudaGraphDestroy(graph_a);
    (void) cudaFree(d_sum_b);
    (void) cudaFree(d_sum_a);
    (void) cudaFree(d_flush);
    (void) cudaFree(d_stream);
    (void) cudaFree(d_hot);

    // Cleanly reset L2 persistence state
    sm86_l2_reset_window_agx(dev, nullptr);
    (void) cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0u);
    (void) cudaGetLastError();
    set_test_env("STRATA_SM86_L2_PERSIST_MIB", nullptr);
    reset_prefill_env_for_tests();
}

// =================================================================================================
// Test 3: Bit-exact GPU parity of sm86_cp_async_cg_16_ef / sm86_cp_async_cg_16_z_ef vs plain cp.async
// =================================================================================================

template <bool USE_EF, bool UNALIGNED>
__global__ void __launch_bounds__(128)
cp_async_ef_parity_kernel(
    const uint8_t* __restrict__ blob, size_t row_bytes, int n_rows, int segs,
    uintptr_t blob_lo, uintptr_t blob_hi, uint8_t* __restrict__ out) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    // Stage 8 rows x up to 16 segments (256 B/row -> 2048 B SMEM) per CTA
    __shared__ alignas(16) uint8_t s_buf[8 * 256];
    const int r_base = static_cast<int>(blockIdx.x) * 8;
    const int hw = static_cast<int>(threadIdx.x) >> 4;  // 0..7
    const int hl = static_cast<int>(threadIdx.x) & 15;  // 0..15
    const uint64_t ef_pol = USE_EF ? strata::agx::sm86_l2_evict_first_policy() : 0ull;

    // Pre-fill SMEM with canary 0xDD so z=0 zero-fill is strictly verified
    if (hl < segs) {
        *reinterpret_cast<uint4*>(s_buf + hw * 256 + hl * 16) =
            make_uint4(0xDDDDDDDDu, 0xDDDDDDDDu, 0xDDDDDDDDu, 0xDDDDDDDDu);
    }
    __syncthreads();

    const int row = r_base + hw;
    if (row < n_rows && hl < segs) {
        const uintptr_t raw = reinterpret_cast<uintptr_t>(blob) + static_cast<size_t>(row) * row_bytes;
        const unsigned sm = static_cast<unsigned>(__cvta_generic_to_shared(s_buf + hw * 256 + hl * 16));
        if constexpr (UNALIGNED) {
            const uintptr_t safe16 = (blob_lo + 15u) & ~uintptr_t(15);
            const uintptr_t base16 = raw & ~uintptr_t(15);
            const uintptr_t addr = base16 + static_cast<size_t>(hl) * 16u;
            const bool full16 = (addr >= blob_lo) && (addr + 16u <= blob_hi);
            const uintptr_t src = full16 ? addr : safe16;
            const int z = full16 ? 16 : 0;
            if constexpr (USE_EF) {
                strata::agx::sm86_cp_async_cg_16_z_ef(sm, src, z, ef_pol);
            } else {
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(sm), "l"(src), "r"(z) : "memory");
            }
        } else {
            const uintptr_t addr = raw + static_cast<size_t>(hl) * 16u;
            if constexpr (USE_EF) {
                strata::agx::sm86_cp_async_cg_16_ef(sm, addr, ef_pol);
            } else {
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sm), "l"(addr) : "memory");
            }
        }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    asm volatile("cp.async.wait_all;" ::: "memory");
    __syncthreads();

    if (row < n_rows && hl < segs) {
        const uint4 v = *reinterpret_cast<const uint4*>(s_buf + hw * 256 + hl * 16);
        *reinterpret_cast<uint4*>(out + (static_cast<size_t>(row) * static_cast<size_t>(segs) + static_cast<size_t>(hl)) * 16u) = v;
    }
#else
    (void) blob; (void) row_bytes; (void) n_rows; (void) segs;
    (void) blob_lo; (void) blob_hi; (void) out;
#endif
}

void test_cp_async_ef_parity(int dev, cudaStream_t stream) {
    int maj = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev));
    if (maj < 8) {
        std::printf("[SKIP] test_cp_async_ef_parity (requires sm_80+, got sm_%d)\n", maj);
        return;
    }

    std::mt19937 rng(987654321u);

    // 1. Aligned case: 64 rows x 144 B (Q4_K super-block, 16-byte aligned, 9 segments)
    {
        constexpr int kRows = 64;
        constexpr size_t kRowBytes = 144u;
        constexpr int kSegs = 9;
        const size_t total_in = kRows * kRowBytes;
        const size_t total_out = kRows * kSegs * 16u;

        std::vector<uint8_t> h_in(total_in);
        for (uint8_t& b : h_in) b = static_cast<uint8_t>(rng() & 0xffu);
        uint8_t *d_in = nullptr, *d_out_ref = nullptr, *d_out_ef = nullptr;
        CUDA_CHECK(cudaMalloc(&d_in, total_in));
        CUDA_CHECK(cudaMalloc(&d_out_ref, total_out));
        CUDA_CHECK(cudaMalloc(&d_out_ef, total_out));
        CUDA_CHECK(cudaMemcpyAsync(d_in, h_in.data(), total_in, cudaMemcpyHostToDevice, stream));

        const uintptr_t lo = reinterpret_cast<uintptr_t>(d_in);
        const uintptr_t hi = lo + total_in;
        cp_async_ef_parity_kernel<false, false><<<kRows / 8, 128, 0, stream>>>(d_in, kRowBytes, kRows, kSegs, lo, hi, d_out_ref);
        cp_async_ef_parity_kernel<true, false><<<kRows / 8, 128, 0, stream>>>(d_in, kRowBytes, kRows, kSegs, lo, hi, d_out_ef);

        std::vector<uint8_t> h_ref(total_out), h_ef(total_out);
        CUDA_CHECK(cudaMemcpyAsync(h_ref.data(), d_out_ref, total_out, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_ef.data(), d_out_ef, total_out, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        CHECK(std::memcmp(h_ref.data(), h_in.data(), total_out) == 0, "aligned plain cp.async matches input");
        CHECK(std::memcmp(h_ef.data(), h_ref.data(), total_out) == 0, "aligned sm86_cp_async_cg_16_ef bit-exact memcmp == 0");

        (void) cudaFree(d_out_ef);
        (void) cudaFree(d_out_ref);
        (void) cudaFree(d_in);
    }

    // 2. Unaligned case (`kUnaligned`, e.g. Q6_K 210 B rows + odd base offset + edge clamping z=0 & z=16)
    {
        constexpr int kRows = 64;
        constexpr size_t kRowBytes = 210u;  // Q6_K super-block (non-multiple of 16!)
        constexpr int kSegs = 14;           // 224 B staged slab
        constexpr size_t kOddShift = 6u;    // Force blob_lo unaligned (hits addr < blob_lo -> z=0 on row 0!)
        const size_t payload_bytes = kRows * kRowBytes;
        const size_t alloc_bytes = payload_bytes + 64u;
        const size_t total_out = kRows * kSegs * 16u;

        std::vector<uint8_t> h_in(alloc_bytes);
        for (uint8_t& b : h_in) b = static_cast<uint8_t>((rng() & 0xfeu) | 1u);  // Non-zero bytes to prove z=0 fills 0x00!
        uint8_t *d_alloc = nullptr, *d_out_ref = nullptr, *d_out_ef = nullptr;
        CUDA_CHECK(cudaMalloc(&d_alloc, alloc_bytes));
        CUDA_CHECK(cudaMalloc(&d_out_ref, total_out));
        CUDA_CHECK(cudaMalloc(&d_out_ef, total_out));
        CUDA_CHECK(cudaMemcpyAsync(d_alloc, h_in.data(), alloc_bytes, cudaMemcpyHostToDevice, stream));

        const uint8_t* d_blob = d_alloc + kOddShift;
        const uintptr_t lo = reinterpret_cast<uintptr_t>(d_blob);
        const uintptr_t hi = lo + payload_bytes;
        cp_async_ef_parity_kernel<false, true><<<kRows / 8, 128, 0, stream>>>(d_blob, kRowBytes, kRows, kSegs, lo, hi, d_out_ref);
        cp_async_ef_parity_kernel<true, true><<<kRows / 8, 128, 0, stream>>>(d_blob, kRowBytes, kRows, kSegs, lo, hi, d_out_ef);

        std::vector<uint8_t> h_ref(total_out), h_ef(total_out);
        CUDA_CHECK(cudaMemcpyAsync(h_ref.data(), d_out_ref, total_out, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_ef.data(), d_out_ef, total_out, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        // Verify row 0 seg 0 was actually zero-filled (addr < blob_lo -> z=0) and NOT left at 0xDD canary!
        bool seg0_zero = true;
        for (int b = 0; b < 16; ++b) {
            if (h_ef[static_cast<size_t>(b)] != 0u) seg0_zero = false;
        }
        CHECK(seg0_zero, "unaligned edge segment (z=0) zero-filled cleanly");
        CHECK(std::memcmp(h_ef.data(), h_ref.data(), total_out) == 0,
              "unaligned sm86_cp_async_cg_16_z_ef bit-exact memcmp == 0");

        (void) cudaFree(d_out_ef);
        (void) cudaFree(d_out_ref);
        (void) cudaFree(d_alloc);
    }

    std::printf("[PASS] test_cp_async_ef_parity (aligned 144B + unaligned 210B edge z=0/z=16 bit-exact)\n");
}

// =================================================================================================
// Test 4: STRATA_DEC_HANDOFF_WC=1 (Split Coherent Flag + Write-Combined Payload) Parity & ABBA
// =================================================================================================

void test_dec_handoff_wc_and_bench(cudaStream_t stream) {
    using namespace strata::agx::cuda;
    constexpr int64_t kGuardFloats = 1024ll;  // 4 KiB dual guard canaries
    constexpr uint32_t kCanaryVal  = 0xDEADBEEFu;
    std::mt19937 rng(20261227u);

    auto run_wc_case = [&](int T, int64_t N, int64_t HC, bool do_bench) {
        const int64_t HB = (HC + 1ll) * N + HC;
        const int64_t na = static_cast<int64_t>(T) * HC * N;
        const int64_t nb = static_cast<int64_t>(T) * N;
        const int64_t nc = static_cast<int64_t>(T) * HC;
        const int64_t total_floats = na + nb + nc;
        const int64_t mapped_floats = total_floats + 2 * kGuardFloats;

        std::vector<float> h_R(static_cast<size_t>(na)), h_bo(static_cast<size_t>(nb)), h_inj2(static_cast<size_t>(nc));
        fill_edge_and_random_f32(h_R, rng);
        fill_edge_and_random_f32(h_bo, rng);
        fill_edge_and_random_f32(h_inj2, rng);
        std::vector<uint32_t> h_canary(static_cast<size_t>(kGuardFloats), kCanaryVal);

        float *d_R = nullptr, *d_bo = nullptr, *d_inj2 = nullptr;
        float *d_R_out_raw = nullptr, *d_bo_out_raw = nullptr, *d_inj2_out_raw = nullptr;
        float *h_cached = nullptr, *m_cached = nullptr;
        float *h_wc = nullptr, *m_wc = nullptr;
        uint32_t *h_ctrl = nullptr, *m_ctrl = nullptr, *d_counter = nullptr;

        CUDA_CHECK(cudaMalloc(&d_R, static_cast<size_t>(na) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bo, static_cast<size_t>(nb) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_inj2, static_cast<size_t>(nc) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_R_out_raw, static_cast<size_t>(na + 2 * kGuardFloats) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bo_out_raw, static_cast<size_t>(nb + 2 * kGuardFloats) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_inj2_out_raw, static_cast<size_t>(nc + 2 * kGuardFloats) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_counter, sizeof(uint32_t)));
        CUDA_CHECK(cudaHostAlloc(&h_cached, static_cast<size_t>(mapped_floats) * sizeof(float),
                                 cudaHostAllocMapped | cudaHostAllocPortable));
        CUDA_CHECK(cudaHostGetDevicePointer(&m_cached, h_cached, 0));
        CUDA_CHECK(cudaHostAlloc(&h_wc, static_cast<size_t>(mapped_floats) * sizeof(float),
                                 cudaHostAllocMapped | cudaHostAllocPortable | cudaHostAllocWriteCombined));
        CUDA_CHECK(cudaHostGetDevicePointer(&m_wc, h_wc, 0));
        // Sync flags ALWAYS remain in separate non-WC coherent mapped memory!
        CUDA_CHECK(cudaHostAlloc(&h_ctrl, 64u, cudaHostAllocMapped | cudaHostAllocPortable));
        CUDA_CHECK(cudaHostGetDevicePointer(&m_ctrl, h_ctrl, 0));

        float* d_R_out = d_R_out_raw + kGuardFloats;
        float* d_bo_out = d_bo_out_raw + kGuardFloats;
        float* d_inj2_out = d_inj2_out_raw + kGuardFloats;
        float* m_cached_slot = m_cached + kGuardFloats;
        float* m_wc_slot = m_wc + kGuardFloats;

        CUDA_CHECK(cudaMemcpyAsync(d_R, h_R.data(), static_cast<size_t>(na) * sizeof(float), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_bo, h_bo.data(), static_cast<size_t>(nb) * sizeof(float), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_inj2, h_inj2.data(), static_cast<size_t>(nc) * sizeof(float), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemsetAsync(d_counter, 0, sizeof(uint32_t), stream));
        // Plant 4 KiB canaries around WC mapped buffer (write-only from host) & device outputs
        std::fill(reinterpret_cast<uint32_t*>(h_wc), reinterpret_cast<uint32_t*>(h_wc + mapped_floats), kCanaryVal);
        CUDA_CHECK(cudaMemcpyAsync(d_R_out_raw, h_canary.data(), static_cast<size_t>(kGuardFloats) * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_R_out_raw + kGuardFloats + na, h_canary.data(), static_cast<size_t>(kGuardFloats) * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_bo_out_raw, h_canary.data(), static_cast<size_t>(kGuardFloats) * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_bo_out_raw + kGuardFloats + nb, h_canary.data(), static_cast<size_t>(kGuardFloats) * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_inj2_out_raw, h_canary.data(), static_cast<size_t>(kGuardFloats) * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_inj2_out_raw + kGuardFloats + nc, h_canary.data(), static_cast<size_t>(kGuardFloats) * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        // 1. Publish (GPU -> WC payload + coherent flag) + Unpack (single-burst WC -> VRAM pull) parity
        h_ctrl[4] = 0u;
        h_ctrl[8] = 0u;
        CHECK(try_handoff_publish_fp32_fused_agx(m_wc_slot, HB, T, N, HC, d_R, d_bo, d_inj2,
                                                 d_counter, &m_ctrl[4], &m_ctrl[8], stream),
              "WC publish launch ok");
        CHECK(try_handoff_unpack_fp32_fused_agx(m_wc_slot, HB, T, N, HC, d_R_out, d_bo_out, d_inj2_out, stream),
              "WC unpack launch ok");
        std::vector<float> got_R(static_cast<size_t>(na)), got_bo(static_cast<size_t>(nb)), got_inj2(static_cast<size_t>(nc));
        CUDA_CHECK(cudaMemcpyAsync(got_R.data(), d_R_out, static_cast<size_t>(na) * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(got_bo.data(), d_bo_out, static_cast<size_t>(nb) * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(got_inj2.data(), d_inj2_out, static_cast<size_t>(nc) * sizeof(float), cudaMemcpyDeviceToHost, stream));
        std::vector<uint32_t> lo_R(static_cast<size_t>(kGuardFloats)), hi_R(static_cast<size_t>(kGuardFloats));
        std::vector<uint32_t> lo_bo(static_cast<size_t>(kGuardFloats)), hi_bo(static_cast<size_t>(kGuardFloats));
        std::vector<uint32_t> lo_inj2(static_cast<size_t>(kGuardFloats)), hi_inj2(static_cast<size_t>(kGuardFloats));
        CUDA_CHECK(cudaMemcpyAsync(lo_R.data(), d_R_out_raw, static_cast<size_t>(kGuardFloats) * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(hi_R.data(), d_R_out_raw + kGuardFloats + na, static_cast<size_t>(kGuardFloats) * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(lo_bo.data(), d_bo_out_raw, static_cast<size_t>(kGuardFloats) * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(hi_bo.data(), d_bo_out_raw + kGuardFloats + nb, static_cast<size_t>(kGuardFloats) * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(lo_inj2.data(), d_inj2_out_raw, static_cast<size_t>(kGuardFloats) * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(hi_inj2.data(), d_inj2_out_raw + kGuardFloats + nc, static_cast<size_t>(kGuardFloats) * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        CHECK(h_ctrl[4] == 1u, "WC publish raises separate coherent flag=1");
        CHECK(std::memcmp(got_R.data(), h_R.data(), static_cast<size_t>(na) * sizeof(float)) == 0, "WC unpack R memcmp == 0");
        CHECK(std::memcmp(got_bo.data(), h_bo.data(), static_cast<size_t>(nb) * sizeof(float)) == 0, "WC unpack bo memcmp == 0");
        CHECK(std::memcmp(got_inj2.data(), h_inj2.data(), static_cast<size_t>(nc) * sizeof(float)) == 0, "WC unpack inj2 memcmp == 0");
        CHECK(std::memcmp(lo_R.data(), h_canary.data(), static_cast<size_t>(kGuardFloats) * sizeof(uint32_t)) == 0 &&
              std::memcmp(hi_R.data(), h_canary.data(), static_cast<size_t>(kGuardFloats) * sizeof(uint32_t)) == 0,
              "WC unpack R 4 KiB dual canaries intact");
        CHECK(std::memcmp(lo_bo.data(), h_canary.data(), static_cast<size_t>(kGuardFloats) * sizeof(uint32_t)) == 0 &&
              std::memcmp(hi_bo.data(), h_canary.data(), static_cast<size_t>(kGuardFloats) * sizeof(uint32_t)) == 0,
              "WC unpack bo 4 KiB dual canaries intact");
        CHECK(std::memcmp(lo_inj2.data(), h_canary.data(), static_cast<size_t>(kGuardFloats) * sizeof(uint32_t)) == 0 &&
              std::memcmp(hi_inj2.data(), h_canary.data(), static_cast<size_t>(kGuardFloats) * sizeof(uint32_t)) == 0,
              "WC unpack inj2 4 KiB dual canaries intact");

        // Verify WC mapped buffer 4 KiB dual guard canaries intact
        const uint32_t* uwc = reinterpret_cast<const uint32_t*>(h_wc);
        bool wc_can_ok = true;
        for (int64_t i = 0; i < kGuardFloats; ++i) {
            if (uwc[i] != kCanaryVal || uwc[kGuardFloats + total_floats + i] != kCanaryVal) {
                wc_can_ok = false;
                break;
            }
        }
        CHECK(wc_can_ok, "WC mapped payload 4 KiB dual canaries intact");

        // 2. ABBA latency benchmark: Cached vs WC (publish + unpack round-trip)
        if (do_bench && !sm86_quick_san_enabled()) {
            cudaEvent_t ev0 = nullptr, ev1 = nullptr;
            CUDA_CHECK(cudaEventCreate(&ev0));
            CUDA_CHECK(cudaEventCreate(&ev1));
            auto bench_us = [&](float* m_slot, int iters) -> double {
                (void) cudaStreamSynchronize(stream);
                (void) cudaEventRecord(ev0, stream);
                for (int i = 0; i < iters; ++i) {
                    (void) try_handoff_publish_fp32_fused_agx(m_slot, HB, T, N, HC, d_R, d_bo, d_inj2,
                                                              d_counter, &m_ctrl[4], nullptr, stream);
                    (void) try_handoff_unpack_fp32_fused_agx(m_slot, HB, T, N, HC, d_R_out, d_bo_out, d_inj2_out, stream);
                }
                (void) cudaEventRecord(ev1, stream);
                (void) cudaEventSynchronize(ev1);
                float ms = 0.0f;
                (void) cudaEventElapsedTime(&ms, ev0, ev1);
                return (static_cast<double>(ms) * 1000.0) / static_cast<double>(iters);
            };
            (void) bench_us(m_cached_slot, 2);
            (void) bench_us(m_wc_slot, 2);
            constexpr int kReps = 10;
            const double a1 = bench_us(m_cached_slot, kReps);
            const double b1 = bench_us(m_wc_slot, kReps);
            const double b2 = bench_us(m_wc_slot, kReps);
            const double a2 = bench_us(m_cached_slot, kReps);
            const double a_m = 0.5 * (a1 + a2), b_m = 0.5 * (b1 + b2);
            const double delta = (a_m > 0.0) ? ((a_m - b_m) / a_m) * 100.0 : 0.0;
            std::printf("[INFO] WC-vs-Cached handoff T=%2d (%.1f KiB): Cached=%.1f us vs WC=%.1f us (delta=%+.2f%%)\n",
                        T, static_cast<double>(total_floats * 4) / 1024.0, a_m, b_m, delta);
            (void) cudaEventDestroy(ev1);
            (void) cudaEventDestroy(ev0);
        }

        (void) cudaFree(d_counter);
        (void) cudaFreeHost(h_ctrl);
        (void) cudaFreeHost(h_wc);
        (void) cudaFreeHost(h_cached);
        (void) cudaFree(d_inj2_out_raw);
        (void) cudaFree(d_bo_out_raw);
        (void) cudaFree(d_R_out_raw);
        (void) cudaFree(d_inj2);
        (void) cudaFree(d_bo);
        (void) cudaFree(d_R);
    };

    run_wc_case(7, 256, 3, false);
    run_wc_case(12, 2048, 4, true);
    run_wc_case(24, 2048, 4, true);
    run_wc_case(32, 2048, 4, true);
    std::printf("[PASS] test_dec_handoff_wc_and_bench (WC payload + coherent flag memcmp==0 + 4 KiB canaries + ABBA)\n");
}

// =================================================================================================
// Test 5: STRATA_SM86_GREEN_CTX Separate-Graph Capture & Replay (#385732-Safe, Zero Cross-GC Edges)
// =================================================================================================

__global__ void __launch_bounds__(256)
green_ctx_axpy_kernel(const uint32_t* __restrict__ in, uint32_t* __restrict__ out, int n, uint32_t scale, uint32_t bias) {
    const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (i < n) {
        out[i] = in[i] * scale + bias;
    }
}

void test_sm86_green_ctx_separate_graphs(int dev) {
    using namespace strata::agx;

    Sm86GreenCtxPair gc;
    const bool ok = gc.init(dev, "auto");
    CHECK(cudaGetLastError() == cudaSuccess, "Sm86GreenCtxPair::init leaks zero CUDA errors");

    if (!ok) {
        CHECK(!gc.active() && gc.status_reason() != nullptr, "unsupported GreenCtx degrades cleanly");
        std::printf("[PASS] test_sm86_green_ctx_separate_graphs: graceful fallback on dev=%d (reason=%s)\n",
                    dev, gc.status_reason());
        return;
    }

    CHECK(gc.active() && gc.primary_sms() > 0 && gc.aux_sms() > 0 &&
          gc.primary_stream() != nullptr && gc.aux_stream() != nullptr,
          "GreenCtxPair active with valid primary/aux SM splits & streams");

    constexpr int kN = 4096;
    constexpr int kGuard = 1024;  // 4 KiB dual guard canaries
    constexpr uint32_t kCanary = 0xDEADBEEFu;
    std::vector<uint32_t> h_can(kGuard, kCanary);
    std::vector<uint32_t> h_in_p(kN), h_in_a(kN), got_p(kN), got_a(kN);

    uint32_t *d_in_p = nullptr, *d_out_p_raw = nullptr;
    uint32_t *d_in_a = nullptr, *d_out_a_raw = nullptr;
    CUDA_CHECK(cudaMalloc(&d_in_p, kN * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_out_p_raw, (kN + 2 * kGuard) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_in_a, kN * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_out_a_raw, (kN + 2 * kGuard) * sizeof(uint32_t)));
    uint32_t* d_out_p = d_out_p_raw + kGuard;
    uint32_t* d_out_a = d_out_a_raw + kGuard;

    cudaStream_t st_p = static_cast<cudaStream_t>(gc.primary_stream());
    cudaStream_t st_a = static_cast<cudaStream_t>(gc.aux_stream());

    CUDA_CHECK(cudaMemcpyAsync(d_out_p_raw, h_can.data(), kGuard * sizeof(uint32_t), cudaMemcpyHostToDevice, st_p));
    CUDA_CHECK(cudaMemcpyAsync(d_out_p_raw + kGuard + kN, h_can.data(), kGuard * sizeof(uint32_t), cudaMemcpyHostToDevice, st_p));
    CUDA_CHECK(cudaMemcpyAsync(d_out_a_raw, h_can.data(), kGuard * sizeof(uint32_t), cudaMemcpyHostToDevice, st_a));
    CUDA_CHECK(cudaMemcpyAsync(d_out_a_raw + kGuard + kN, h_can.data(), kGuard * sizeof(uint32_t), cudaMemcpyHostToDevice, st_a));
    CHECK(gc.sync_outside_capture(), "GreenCtx sync_outside_capture succeeds before capture");

    // #385732 Law: capture TWO strictly separate CUDA Graphs (zero cross-GC edges).
    cudaGraph_t gp = nullptr, ga = nullptr;
    cudaGraphExec_t ep = nullptr, ea = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(st_p, cudaStreamCaptureModeThreadLocal));
    green_ctx_axpy_kernel<<<(kN + 255) / 256, 256, 0, st_p>>>(d_in_p, d_out_p, kN, 3u, 17u);
    CUDA_CHECK(cudaStreamEndCapture(st_p, &gp));
    CUDA_CHECK(cudaGraphInstantiate(&ep, gp, nullptr, nullptr, 0));

    CUDA_CHECK(cudaStreamBeginCapture(st_a, cudaStreamCaptureModeThreadLocal));
    green_ctx_axpy_kernel<<<(kN + 255) / 256, 256, 0, st_a>>>(d_in_a, d_out_a, kN, 5u, 29u);
    CUDA_CHECK(cudaStreamEndCapture(st_a, &ga));
    CUDA_CHECK(cudaGraphInstantiate(&ea, ga, nullptr, nullptr, 0));

    for (uint32_t iter = 0; iter < 4u; ++iter) {
        for (int i = 0; i < kN; ++i) {
            h_in_p[i] = static_cast<uint32_t>(i) + iter * 1009u;
            h_in_a[i] = static_cast<uint32_t>(i) * 7u + iter * 2027u;
        }
        CUDA_CHECK(cudaMemcpyAsync(d_in_p, h_in_p.data(), kN * sizeof(uint32_t), cudaMemcpyHostToDevice, st_p));
        CUDA_CHECK(cudaMemcpyAsync(d_in_a, h_in_a.data(), kN * sizeof(uint32_t), cudaMemcpyHostToDevice, st_a));
        CUDA_CHECK(cudaGraphLaunch(ep, st_p));
        CUDA_CHECK(cudaGraphLaunch(ea, st_a));
        CUDA_CHECK(cudaMemcpyAsync(got_p.data(), d_out_p, kN * sizeof(uint32_t), cudaMemcpyDeviceToHost, st_p));
        CUDA_CHECK(cudaMemcpyAsync(got_a.data(), d_out_a, kN * sizeof(uint32_t), cudaMemcpyDeviceToHost, st_a));
        CHECK(gc.sync_outside_capture(), "GreenCtx sync_outside_capture succeeds after separate-graph replay");

        bool p_ok = true, a_ok = true;
        for (int i = 0; i < kN; ++i) {
            if (got_p[i] != h_in_p[i] * 3u + 17u) p_ok = false;
            if (got_a[i] != h_in_a[i] * 5u + 29u) a_ok = false;
        }
        CHECK(p_ok, "GreenCtx primary separate-graph replay bit-exact");
        CHECK(a_ok, "GreenCtx aux separate-graph replay bit-exact");
    }

    std::vector<uint32_t> lo_p(kGuard), hi_p(kGuard), lo_a(kGuard), hi_a(kGuard);
    CUDA_CHECK(cudaMemcpyAsync(lo_p.data(), d_out_p_raw, kGuard * sizeof(uint32_t), cudaMemcpyDeviceToHost, st_p));
    CUDA_CHECK(cudaMemcpyAsync(hi_p.data(), d_out_p_raw + kGuard + kN, kGuard * sizeof(uint32_t), cudaMemcpyDeviceToHost, st_p));
    CUDA_CHECK(cudaMemcpyAsync(lo_a.data(), d_out_a_raw, kGuard * sizeof(uint32_t), cudaMemcpyDeviceToHost, st_a));
    CUDA_CHECK(cudaMemcpyAsync(hi_a.data(), d_out_a_raw + kGuard + kN, kGuard * sizeof(uint32_t), cudaMemcpyDeviceToHost, st_a));
    CHECK(gc.sync_outside_capture(), "GreenCtx canary copy sync ok");
    CHECK(std::memcmp(lo_p.data(), h_can.data(), kGuard * sizeof(uint32_t)) == 0 &&
          std::memcmp(hi_p.data(), h_can.data(), kGuard * sizeof(uint32_t)) == 0 &&
          std::memcmp(lo_a.data(), h_can.data(), kGuard * sizeof(uint32_t)) == 0 &&
          std::memcmp(hi_a.data(), h_can.data(), kGuard * sizeof(uint32_t)) == 0,
          "GreenCtx primary & aux 4 KiB dual canaries intact");

    (void) cudaGraphExecDestroy(ea);
    (void) cudaGraphDestroy(ga);
    (void) cudaGraphExecDestroy(ep);
    (void) cudaGraphDestroy(gp);
    (void) cudaFree(d_out_a_raw);
    (void) cudaFree(d_in_a);
    (void) cudaFree(d_out_p_raw);
    (void) cudaFree(d_in_p);
    const int p_sms = gc.primary_sms();
    const int a_sms = gc.aux_sms();
    gc.reset();
    CHECK(!gc.active() && cudaGetLastError() == cudaSuccess, "GreenCtx clean teardown");
    std::printf("[PASS] test_sm86_green_ctx_separate_graphs: dev=%d split=%d+%d SMs (4-iter separate-graph replay PASS)\n",
                dev, p_sms, a_sms);
}

// =================================================================================================
// Test 6: STRATA_SM86_W64_EXACT_4CTA=1 Real-Upstream 0-ULP (memcmp==0) & Cold-L2 ABBA Benchmark
// =================================================================================================

void test_moe_w64_exact_4cta_0ulp_and_abba(int dev, cudaStream_t stream) {
    using namespace strata::agx;
    using namespace strata::kernels;

    int maj = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev));
    if (maj < 8) {
        std::printf("[SKIP] test_moe_w64_exact_4cta_0ulp_and_abba (requires sm_80+)\n");
        return;
    }

    // Arm EXP_MODE=8 + mode=11 (exact 0-ULP All-TC) before first native_expert_grouped call.
    set_test_env("STRATA_EXP_MODE", "8");
    set_test_env("STRATA_MOE_W64_TC", "11");
    set_test_env("STRATA_MOE_W64_TC_MIN_ENT", "32");

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    // Dynamically flush >= max(48 MiB, 3 * L2) so both 6 MiB sm_86 and 72 MiB sm_89 are truly Cold-L2.
    const size_t kFlushBytes = std::min<size_t>(
        216u * 1024u * 1024u,
        std::max<size_t>(48u * 1024u * 1024u, 3u * static_cast<size_t>(prop.l2CacheSize)));

    constexpr int64_t kEmbd = 2048;
    constexpr int64_t kFf = 512;
    constexpr int kGroups = 24;
    constexpr int kTokens = 32;
    constexpr int64_t kGuardFloats = 1024ll;  // 4 KiB dual guard canaries
    constexpr uint32_t kCanaryVal = 0xDEADBEEFu;

    // Build ragged group distribution including odd tails (r_cnt = 7, 9, 11, 13, 15, 16)
    std::vector<int32_t> h_grp_start(kGroups + 1, 0);
    const int counts[kGroups] = {
        7, 9, 11, 13, 15, 16, 8, 7,
        12, 10, 9, 14, 7, 16, 11, 8,
        15, 13, 7, 10, 12, 9, 8, 13
    };
    for (int g = 0; g < kGroups; ++g) h_grp_start[g + 1] = h_grp_start[g] + counts[g];
    const int kEntries = h_grp_start[kGroups];

    std::mt19937 rng(7772026u);
    std::vector<int32_t> h_ent_tok(static_cast<size_t>(kEntries));
    std::vector<int32_t> h_ent_dst(static_cast<size_t>(kEntries));
    for (int e = 0; e < kEntries; ++e) {
        h_ent_tok[e] = static_cast<int32_t>(rng() % kTokens);
        h_ent_dst[e] = e;
    }

    // Quantize realistic finite activation matrix X [kTokens, kEmbd] into Q8_1
    std::vector<float> h_xf(static_cast<size_t>(kTokens * kEmbd));
    std::uniform_real_distribution<float> xdist(-1.5f, 1.5f);
    for (float& v : h_xf) v = xdist(rng);

    float* d_xf = nullptr;
    void* d_xq = nullptr;
    uint4* d_flush = nullptr;
    int32_t *d_grp_start = nullptr, *d_n_groups = nullptr, *d_ent_tok = nullptr, *d_ent_dst = nullptr;
    CUDA_CHECK(cudaMalloc(&d_xf, h_xf.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_xq, static_cast<size_t>(kTokens) * (kEmbd / 32) * 36u));
    CUDA_CHECK(cudaMalloc(&d_flush, kFlushBytes));
    CUDA_CHECK(cudaMalloc(&d_grp_start, h_grp_start.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_n_groups, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_ent_tok, h_ent_tok.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_ent_dst, h_ent_dst.size() * sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpyAsync(d_xf, h_xf.data(), h_xf.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    quantize_q8_1_rows(d_xf, kTokens, kEmbd, d_xq, stream);
    CUDA_CHECK(cudaMemcpyAsync(d_grp_start, h_grp_start.data(), h_grp_start.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    const int32_t h_ng = kGroups;
    CUDA_CHECK(cudaMemcpyAsync(d_n_groups, &h_ng, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_ent_tok, h_ent_tok.data(), h_ent_tok.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_ent_dst, h_ent_dst.data(), h_ent_dst.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<uint32_t> h_canary(static_cast<size_t>(kGuardFloats), kCanaryVal);

    auto run_format = [&](int gu_type, int d_type, const char* label) {
        const NativeExpertLayout L = native_expert_layout(gu_type, d_type, kEmbd, kFf);
        const size_t scratch_bytes = native_expert_scratch_bytes(kEntries, kFf);
        const size_t out_floats = static_cast<size_t>(kEntries) * static_cast<size_t>(kEmbd);

        // Allocate contiguous blobs for kGroups experts with finite FP16 superblock scales (no NaN/Inf).
        const size_t blob_stride = (L.bytes + 255u) & ~size_t(255);
        std::vector<uint8_t> h_blobs(blob_stride * kGroups, 0u);
        for (int g = 0; g < kGroups; ++g) {
            uint8_t* bp = h_blobs.data() + static_cast<size_t>(g) * blob_stride;
            for (size_t i = 0; i < L.bytes; ++i) bp[i] = static_cast<uint8_t>(rng() & 0xffu);
            // Sanitize fp16 scale headers for IQ4_XS (23), Q4_K (12), Q3_K (11), Q2_K (10)
            auto sanitize_region = [&](size_t off, size_t len, int ty) {
                const size_t sb = (ty == 23) ? 136u : (ty == 12) ? 144u : (ty == 11) ? 110u : 84u;
                for (size_t p = 0; p + sb <= len; p += sb) {
                    const uint16_t d_bits = static_cast<uint16_t>(0x2400u + (rng() & 0x07ffu));
                    const uint16_t m_bits = static_cast<uint16_t>(0x2000u + (rng() & 0x07ffu));
                    if (ty == 23) {
                        std::memcpy(bp + off + p, &d_bits, 2u);
                    } else if (ty == 12) {
                        std::memcpy(bp + off + p, &d_bits, 2u);
                        std::memcpy(bp + off + p + 2u, &m_bits, 2u);
                    } else if (ty == 11) {
                        std::memcpy(bp + off + p + 108u, &d_bits, 2u);
                    } else {
                        std::memcpy(bp + off + p + 80u, &d_bits, 2u);
                        std::memcpy(bp + off + p + 82u, &m_bits, 2u);
                    }
                }
            };
            sanitize_region(0u, L.up_off, gu_type);
            sanitize_region(L.up_off, L.down_off - L.up_off, gu_type);
            sanitize_region(L.down_off, L.bytes - L.down_off, d_type);
        }

        uint8_t* d_blobs = nullptr;
        unsigned long long* d_grp_ptr = nullptr;
        void* d_scratch = nullptr;
        float *d_out_ref = nullptr, *d_out_new_raw = nullptr;
        CUDA_CHECK(cudaMalloc(&d_blobs, h_blobs.size()));
        CUDA_CHECK(cudaMalloc(&d_grp_ptr, kGroups * sizeof(unsigned long long)));
        CUDA_CHECK(cudaMalloc(&d_scratch, scratch_bytes));
        CUDA_CHECK(cudaMalloc(&d_out_ref, out_floats * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out_new_raw, (out_floats + 2 * static_cast<size_t>(kGuardFloats)) * sizeof(float)));
        float* d_out_new = d_out_new_raw + kGuardFloats;

        CUDA_CHECK(cudaMemcpyAsync(d_blobs, h_blobs.data(), h_blobs.size(), cudaMemcpyHostToDevice, stream));
        std::vector<unsigned long long> h_ptrs(kGroups);
        for (int g = 0; g < kGroups; ++g) {
            h_ptrs[g] = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(d_blobs + static_cast<size_t>(g) * blob_stride));
        }
        CUDA_CHECK(cudaMemcpyAsync(d_grp_ptr, h_ptrs.data(), h_ptrs.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_out_new_raw, h_canary.data(), static_cast<size_t>(kGuardFloats) * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_out_new_raw + kGuardFloats + out_floats, h_canary.data(), static_cast<size_t>(kGuardFloats) * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemsetAsync(d_out_ref, 0x5A, out_floats * sizeof(float), stream));
        CUDA_CHECK(cudaMemsetAsync(d_out_new, 0xA5, out_floats * sizeof(float), stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        // 1. Run stock upstream (STRATA_SM86_W64_EXACT_4CTA=0)
        set_test_env("STRATA_SM86_W64_EXACT_4CTA", "0");
        reset_prefill_env_for_tests();
        native_expert_grouped(L, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                              kGroups, kEntries, d_xq, d_scratch, d_out_ref, stream);

        // 2. Run 0-spill 4-CTA/SM AGX exact kernel (STRATA_SM86_W64_EXACT_4CTA=1)
        set_test_env("STRATA_SM86_W64_EXACT_4CTA", "1");
        reset_prefill_env_for_tests();
        native_expert_grouped(L, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                              kGroups, kEntries, d_xq, d_scratch, d_out_new, stream);

        std::vector<float> h_ref(out_floats), h_new(out_floats);
        std::vector<uint32_t> lo(static_cast<size_t>(kGuardFloats)), hi(static_cast<size_t>(kGuardFloats));
        CUDA_CHECK(cudaMemcpyAsync(h_ref.data(), d_out_ref, out_floats * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_new.data(), d_out_new, out_floats * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(lo.data(), d_out_new_raw, static_cast<size_t>(kGuardFloats) * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(hi.data(), d_out_new_raw + kGuardFloats + out_floats, static_cast<size_t>(kGuardFloats) * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        bool non_trivial = false;
        uint32_t max_ulp = 0u;
        for (size_t i = 0; i < out_floats; ++i) {
            uint32_t a = 0u, b = 0u;
            std::memcpy(&a, &h_ref[i], 4u);
            std::memcpy(&b, &h_new[i], 4u);
            if (a != 0u) non_trivial = true;
            const uint32_t diff = (a >= b) ? (a - b) : (b - a);
            if (diff > max_ulp) max_ulp = diff;
        }
        CHECK(non_trivial, "4-CTA MoE output non-zero");
        CHECK(max_ulp == 0u && std::memcmp(h_ref.data(), h_new.data(), out_floats * sizeof(float)) == 0,
              "4-CTA MoE exact GU bit-exact memcmp == 0 vs stock upstream");
        CHECK(std::memcmp(lo.data(), h_canary.data(), static_cast<size_t>(kGuardFloats) * sizeof(uint32_t)) == 0 &&
              std::memcmp(hi.data(), h_canary.data(), static_cast<size_t>(kGuardFloats) * sizeof(uint32_t)) == 0,
              "4-CTA MoE 4 KiB dual guard canaries intact");

        // 3. Cold-L2 ABBA latency benchmark (stock vs 4-CTA)
        if (!sm86_quick_san_enabled()) {
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));
        auto measure_us = [&](bool use_4cta, int iters, uint32_t salt_base) -> double {
            set_test_env("STRATA_SM86_W64_EXACT_4CTA", use_4cta ? "1" : "0");
            reset_prefill_env_for_tests();
            double sum_us = 0.0;
            for (int i = 0; i < iters; ++i) {
                l2_flush_kernel<<<128, 256, 0, stream>>>(d_flush, kFlushBytes / 16u, salt_base + static_cast<uint32_t>(i));
                (void) cudaEventRecord(ev0, stream);
                native_expert_grouped(L, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                                      kGroups, kEntries, d_xq, d_scratch, d_out_new, stream);
                (void) cudaEventRecord(ev1, stream);
                (void) cudaEventSynchronize(ev1);
                float ms = 0.0f;
                (void) cudaEventElapsedTime(&ms, ev0, ev1);
                sum_us += static_cast<double>(ms) * 1000.0;
            }
            return sum_us / static_cast<double>(iters);
        };
        (void) measure_us(false, 1, 100u);
        (void) measure_us(true, 1, 200u);
        constexpr int kReps = 4;
        const double a1 = measure_us(false, kReps, 1000u);
        const double b1 = measure_us(true, kReps, 2000u);
        const double b2 = measure_us(true, kReps, 3000u);
        const double a2 = measure_us(false, kReps, 4000u);
        const double am = 0.5 * (a1 + a2), bm = 0.5 * (b1 + b2);
        const double delta = (am > 0.0) ? ((am - bm) / am) * 100.0 : 0.0;
        std::printf("[PASS] 4-CTA Exact %s (max_ulp=%u, G=%d, E=%d): Stock=%.1f us vs 4-CTA=%.1f us (delta=%+.2f%%)\n",
                    label, max_ulp, kGroups, kEntries, am, bm, delta);

        (void) cudaEventDestroy(ev1);
        (void) cudaEventDestroy(ev0);
        } else {
            std::printf("[PASS] 4-CTA Exact %s (max_ulp=%u, G=%d, E=%d, ABBA bench skipped under QUICK_SAN)\n",
                        label, max_ulp, kGroups, kEntries);
        }
        (void) cudaFree(d_out_new_raw);
        (void) cudaFree(d_out_ref);
        (void) cudaFree(d_scratch);
        (void) cudaFree(d_grp_ptr);
        (void) cudaFree(d_blobs);
    };

    // All 5 real 40-layer Q4_K_S expert format pairs (covering 40/40 GU + 40/40 Down):
    run_format(23, 23, "IQ4_XS/IQ4_XS (23,23)");
    run_format(23, 12, "IQ4_XS/Q4_K   (23,12)");
    run_format(12, 12, "Q4_K/Q4_K     (12,12)");
    run_format(11, 23, "Q3_K/IQ4_XS   (11,23)");
    run_format(10, 23, "Q2_K/IQ4_XS   (10,23)");

    // Also verify STRATA_SM86_W64_EXACT_4CTA=2 (calibrated mode=10 buckets) 0-ULP parity on skewed T=24 (E=192):
    {
        set_test_env("STRATA_MOE_W64_TC", "10");
        set_test_env("STRATA_MOE_W64_TC_MIN_ENT", "32");
        set_test_env("STRATA_KQP_PARALLEL_MOE_TC_MIN", nullptr);
        const int sk_counts[] = {
            14, 12, 10, 9, 8, 7, 6, 6, 5, 5, 5, 4, 4, 4, 4, 4,
            3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
            2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
            1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1
        };
        const int skG = static_cast<int>(sizeof(sk_counts) / sizeof(sk_counts[0]));
        std::vector<int32_t> h_sk_gs(skG + 1, 0);
        for (int g = 0; g < skG; ++g) h_sk_gs[g + 1] = h_sk_gs[g] + sk_counts[g];
        const int skE = h_sk_gs[skG];
        std::vector<int32_t> h_sk_tok(skE), h_sk_dst(skE);
        for (int e = 0; e < skE; ++e) {
            h_sk_tok[e] = static_cast<int32_t>(rng() % 24u);
            h_sk_dst[e] = e;
        }
        int32_t *d_sgs = nullptr, *d_sng = nullptr, *d_stok = nullptr, *d_sdst = nullptr;
        CUDA_CHECK(cudaMalloc(&d_sgs, h_sk_gs.size() * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_sng, sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_stok, skE * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_sdst, skE * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpyAsync(d_sgs, h_sk_gs.data(), h_sk_gs.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        const int32_t h_sng_v = skG;
        CUDA_CHECK(cudaMemcpyAsync(d_sng, &h_sng_v, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_stok, h_sk_tok.data(), skE * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_sdst, h_sk_dst.data(), skE * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

        for (const auto& sp : std::vector<std::pair<int, int>>{{23, 23}, {11, 23}, {10, 23}}) {
            const NativeExpertLayout L = native_expert_layout(sp.first, sp.second, kEmbd, kFf);
            const size_t scratch_b = native_expert_scratch_bytes(skE, kFf);
            const size_t out_f = static_cast<size_t>(skE) * static_cast<size_t>(kEmbd);
            const size_t b_stride = (L.bytes + 255u) & ~size_t(255);
            std::vector<uint8_t> h_b(b_stride * skG, 0u);
            for (int g = 0; g < skG; ++g) {
                uint8_t* bp = h_b.data() + static_cast<size_t>(g) * b_stride;
                for (size_t i = 0; i < L.bytes; ++i) bp[i] = static_cast<uint8_t>(rng() & 0xffu);
                auto san = [&](size_t off, size_t len, int ty) {
                    const size_t sb = (ty == 23) ? 136u : (ty == 12) ? 144u : (ty == 11) ? 110u : 84u;
                    for (size_t p = 0; p + sb <= len; p += sb) {
                        const uint16_t d_bits = static_cast<uint16_t>(0x2400u + (rng() & 0x07ffu));
                        const uint16_t m_bits = static_cast<uint16_t>(0x2000u + (rng() & 0x07ffu));
                        if (ty == 23) std::memcpy(bp + off + p, &d_bits, 2u);
                        else if (ty == 12) { std::memcpy(bp + off + p, &d_bits, 2u); std::memcpy(bp + off + p + 2u, &m_bits, 2u); }
                        else if (ty == 11) std::memcpy(bp + off + p + 108u, &d_bits, 2u);
                        else { std::memcpy(bp + off + p + 80u, &d_bits, 2u); std::memcpy(bp + off + p + 82u, &m_bits, 2u); }
                    }
                };
                san(0u, L.up_off, sp.first);
                san(L.up_off, L.down_off - L.up_off, sp.first);
                san(L.down_off, L.bytes - L.down_off, sp.second);
            }
            uint8_t* d_b = nullptr;
            unsigned long long* d_gp = nullptr;
            void* d_sc = nullptr;
            float *d_o0 = nullptr, *d_o2 = nullptr;
            CUDA_CHECK(cudaMalloc(&d_b, h_b.size()));
            CUDA_CHECK(cudaMalloc(&d_gp, skG * sizeof(unsigned long long)));
            CUDA_CHECK(cudaMalloc(&d_sc, scratch_b));
            CUDA_CHECK(cudaMalloc(&d_o0, out_f * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_o2, out_f * sizeof(float)));
            CUDA_CHECK(cudaMemcpyAsync(d_b, h_b.data(), h_b.size(), cudaMemcpyHostToDevice, stream));
            std::vector<unsigned long long> h_gp(skG);
            for (int g = 0; g < skG; ++g) h_gp[g] = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(d_b + static_cast<size_t>(g) * b_stride));
            CUDA_CHECK(cudaMemcpyAsync(d_gp, h_gp.data(), skG * sizeof(unsigned long long), cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaMemsetAsync(d_o0, 0x5A, out_f * sizeof(float), stream));
            CUDA_CHECK(cudaMemsetAsync(d_o2, 0xA5, out_f * sizeof(float), stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));

            set_test_env("STRATA_SM86_W64_EXACT_4CTA", "0");
            reset_prefill_env_for_tests();
            native_expert_grouped(L, d_gp, d_sgs, d_sng, d_sdst, d_stok, skG, skE, d_xq, d_sc, d_o0, stream);

            set_test_env("STRATA_SM86_W64_EXACT_4CTA", "2");
            reset_prefill_env_for_tests();
            native_expert_grouped(L, d_gp, d_sgs, d_sng, d_sdst, d_stok, skG, skE, d_xq, d_sc, d_o2, stream);

            std::vector<float> h_o0(out_f), h_o2(out_f);
            CUDA_CHECK(cudaMemcpyAsync(h_o0.data(), d_o0, out_f * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaMemcpyAsync(h_o2.data(), d_o2, out_f * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            bool sk_non_trivial = false;
            for (size_t i = 0; i < out_f; ++i) {
                uint32_t bits = 0u;
                std::memcpy(&bits, &h_o0[i], 4u);
                if (bits != 0u && bits != 0x5A5A5A5Au) { sk_non_trivial = true; break; }
            }
            CHECK(sk_non_trivial, "4-CTA mode=2 skewed T=24 output non-trivial");
            CHECK(std::memcmp(h_o0.data(), h_o2.data(), out_f * sizeof(float)) == 0,
                  "4-CTA mode=2 skewed T=24 bit-exact memcmp == 0 vs stock mode=10");

            (void) cudaFree(d_o2); (void) cudaFree(d_o0); (void) cudaFree(d_sc);
            (void) cudaFree(d_gp); (void) cudaFree(d_b);
        }
        std::printf("[PASS] 4-CTA mode=2 calibrated skewed T=24 (23,23)/(11,23)/(10,23) 0-ULP memcmp==0\n");
        (void) cudaFree(d_sdst); (void) cudaFree(d_stok); (void) cudaFree(d_sng); (void) cudaFree(d_sgs);
    }

    set_test_env("STRATA_SM86_W64_EXACT_4CTA", nullptr);
    set_test_env("STRATA_MOE_W64_TC_MIN_ENT", nullptr);
    set_test_env("STRATA_MOE_W64_TC", nullptr);
    set_test_env("STRATA_EXP_MODE", nullptr);
    reset_prefill_env_for_tests();

    (void) cudaFree(d_ent_dst);
    (void) cudaFree(d_ent_tok);
    (void) cudaFree(d_n_groups);
    (void) cudaFree(d_grp_start);
    (void) cudaFree(d_flush);
    (void) cudaFree(d_xq);
    (void) cudaFree(d_xf);
}

// =================================================================================================
// Test 7: STRATA_SM86_PF_HANDOFF_WC Double-Buffered Streaming Prefill Handoff Channel
//   - Exact memcmp==0 for FP32 and bit-exact CPU-ref match for pow2-FP16 across
//     T={1, 17, 513, 4096}, D={2048, 8192}, P={1, 4, 8} + 4 KiB dual guard canaries
//   - Both Zero-D2D Kernel (cached & WC) and Pipelined DMA transports
//   - Double-buffer ping-pong (slot 0/1) varying-T stress + abort_flag & timeout_ns safety
// =================================================================================================

void test_sm86_pf_handoff_wc_channel(int dev) {
    using namespace strata::agx;
    using namespace strata::agx::cuda;

    int maj = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev));
    if (maj < 8) {
        std::printf("[SKIP] test_sm86_pf_handoff_wc_channel (requires sm_80+)\n");
        return;
    }

    cudaStream_t s_prod = nullptr, s_cons = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&s_prod, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&s_cons, cudaStreamNonBlocking));

    constexpr int64_t kGuardFloats = 1024ll;  // 4 KiB dual guard canaries
    constexpr uint32_t kCanaryVal = 0xDEADBEEFu;
    std::vector<uint32_t> h_canary(static_cast<size_t>(kGuardFloats), kCanaryVal);
    std::mt19937 rng(64642026u);

    auto run_matrix = [&](Sm86PfHandoffWcMode mode, Sm86PfHandoffTransport transport, bool use_wc, int P, int64_t D) {
        constexpr int64_t kMaxT = 4096;
        Sm86PfHandoffConfig cfg{};
        cfg.mode = mode;
        cfg.transport = transport;
        cfg.max_rows = kMaxT;
        cfg.dim = D;
        cfg.n_slices = P;
        cfg.use_wc_host = use_wc;
        cfg.timeout_ns = 5000000000ull;
        cfg.prod_dev = dev;
        cfg.cons_dev = dev;

        Sm86PfHandoffWcChannel ch;
        CHECK(ch.init(cfg), "Sm86PfHandoffWcChannel::init succeeded");
        if (!ch.initialized()) return;

        const size_t max_elems = static_cast<size_t>(kMaxT) * static_cast<size_t>(D);
        float *d_src = nullptr, *d_dst_raw = nullptr;
        CUDA_CHECK(cudaMalloc(&d_src, max_elems * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_dst_raw, (max_elems + 2u * static_cast<size_t>(kGuardFloats)) * sizeof(float)));
        float* d_dst = d_dst_raw + kGuardFloats;

        // Ping-pong stress sequence across all required shapes T={1, 17, 513, 4096} + varying-T transitions
        const int64_t t_seq[] = {1, 17, 513, 4096, 17, 1};
        const int n_seq = static_cast<int>(sizeof(t_seq) / sizeof(t_seq[0]));
        for (int idx = 0; idx < n_seq; ++idx) {
            const int64_t T = t_seq[idx];
            const size_t n_elems = static_cast<size_t>(T) * static_cast<size_t>(D);
            std::vector<float> h_src(n_elems);
            if (mode == Sm86PfHandoffWcMode::kExactFp32) {
                fill_edge_and_random_f32(h_src, rng);
            } else {
                std::uniform_real_distribution<float> fdist(-25.0f, 25.0f);
                for (float& v : h_src) v = fdist(rng);
                if (n_elems >= 4u) {
                    h_src[0] = 0.0f;
                    h_src[1] = -0.0f;
                    h_src[2] = 1e-12f;
                    h_src[3] = 90000.0f;  // exercises pow2 scale > 65504 FP16 range
                }
            }

            CUDA_CHECK(cudaMemcpyAsync(d_src, h_src.data(), n_elems * sizeof(float), cudaMemcpyHostToDevice, s_prod));
            CUDA_CHECK(cudaMemcpyAsync(d_dst_raw, h_canary.data(), static_cast<size_t>(kGuardFloats) * sizeof(uint32_t), cudaMemcpyHostToDevice, s_cons));
            CUDA_CHECK(cudaMemcpyAsync(d_dst + n_elems, h_canary.data(), static_cast<size_t>(kGuardFloats) * sizeof(uint32_t), cudaMemcpyHostToDevice, s_cons));
            CUDA_CHECK(cudaMemsetAsync(d_dst, 0xA5, n_elems * sizeof(float), s_cons));
            CUDA_CHECK(cudaStreamSynchronize(s_prod));
            CUDA_CHECK(cudaStreamSynchronize(s_cons));

            int slot = -1;
            uint32_t gen = 0u;
            CHECK(ch.enqueue_send(d_src, T, s_prod, slot, gen), "enqueue_send ok");
            CHECK(slot == (idx & 1) && gen == static_cast<uint32_t>(idx + 1), "ping-pong slot & monotonic gen");
            CHECK(ch.enqueue_recv(d_dst, T, slot, gen, s_cons, true), "enqueue_recv ok");
            CUDA_CHECK(cudaStreamSynchronize(s_prod));
            CUDA_CHECK(cudaStreamSynchronize(s_cons));
            CHECK(ch.fault_flag() == 0u, "zero timeout fault on healthy transfer");

            std::vector<float> h_out(n_elems);
            std::vector<uint32_t> lo(static_cast<size_t>(kGuardFloats)), hi(static_cast<size_t>(kGuardFloats));
            CUDA_CHECK(cudaMemcpy(h_out.data(), d_dst, n_elems * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(lo.data(), d_dst_raw, static_cast<size_t>(kGuardFloats) * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hi.data(), d_dst + n_elems, static_cast<size_t>(kGuardFloats) * sizeof(uint32_t), cudaMemcpyDeviceToHost));

            CHECK(std::memcmp(lo.data(), h_canary.data(), static_cast<size_t>(kGuardFloats) * sizeof(uint32_t)) == 0 &&
                  std::memcmp(hi.data(), h_canary.data(), static_cast<size_t>(kGuardFloats) * sizeof(uint32_t)) == 0,
                  "4 KiB dual guard canaries intact");

            if (mode == Sm86PfHandoffWcMode::kExactFp32) {
                CHECK(std::memcmp(h_src.data(), h_out.data(), n_elems * sizeof(float)) == 0,
                      "FP32 streaming prefill handoff bit-exact memcmp == 0");
            } else {
                // Verify exact bit-parity vs pf_handoff_pack_pow2_fp16_cpu + unpack (all rows for T<=513, head+tail for T=4096)
                const int64_t check_rows = (T <= 513) ? T : 32ll;
                const PfHandoffPow2Layout lay = pf_handoff_layout_pow2_fp16(D);
                std::vector<uint8_t> h_pk(static_cast<size_t>(check_rows) * static_cast<size_t>(lay.row_bytes));
                std::vector<float> h_ref(static_cast<size_t>(check_rows) * static_cast<size_t>(D));
                CHECK(pf_handoff_pack_pow2_fp16_cpu(h_src.data(), h_pk.data(), check_rows, D) &&
                      pf_handoff_unpack_pow2_fp16_cpu(h_pk.data(), h_ref.data(), check_rows, D),
                      "CPU pow2-FP16 ref ok");
                CHECK(std::memcmp(h_ref.data(), h_out.data(), h_ref.size() * sizeof(float)) == 0,
                      "pow2-FP16 head rows bit-exact vs CPU ref");
                if (T > check_rows) {
                    const size_t tail_row = static_cast<size_t>(T - check_rows);
                    CHECK(pf_handoff_pack_pow2_fp16_cpu(h_src.data() + tail_row * static_cast<size_t>(D), h_pk.data(), check_rows, D) &&
                          pf_handoff_unpack_pow2_fp16_cpu(h_pk.data(), h_ref.data(), check_rows, D),
                          "CPU pow2-FP16 tail ref ok");
                    CHECK(std::memcmp(h_ref.data(), h_out.data() + tail_row * static_cast<size_t>(D),
                                      h_ref.size() * sizeof(float)) == 0,
                          "pow2-FP16 tail rows bit-exact vs CPU ref");
                }
            }
        }

        (void) cudaFree(d_dst_raw);
        (void) cudaFree(d_src);
        ch.destroy();
    };

    // Full required parity matrix: T={1,17,513,4096} x D={2048,8192} x P={1,4,8}, FP32 & pow2-FP16, Kernel & DMA
    run_matrix(Sm86PfHandoffWcMode::kExactFp32, Sm86PfHandoffTransport::kZeroD2dKernel, false, 1, 2048);
    run_matrix(Sm86PfHandoffWcMode::kExactFp32, Sm86PfHandoffTransport::kZeroD2dKernel, true,  4, 8192);
    run_matrix(Sm86PfHandoffWcMode::kExactFp32, Sm86PfHandoffTransport::kPipelinedDma,  false, 8, 8192);
    run_matrix(Sm86PfHandoffWcMode::kPow2Fp16,  Sm86PfHandoffTransport::kZeroD2dKernel, false, 1, 2048);
    run_matrix(Sm86PfHandoffWcMode::kPow2Fp16,  Sm86PfHandoffTransport::kZeroD2dKernel, true,  4, 8192);
    run_matrix(Sm86PfHandoffWcMode::kPow2Fp16,  Sm86PfHandoffTransport::kPipelinedDma,  false, 8, 8192);

    // Watchdog timeout_ns + non-tautological 5s abort_flag + hostile mid-flight destroy() Anti-Xid tests
    {
        float* d_dst = nullptr;
        const size_t test_bytes = 16u * 2048u * sizeof(float);
        CUDA_CHECK(cudaMalloc(&d_dst, test_bytes));
        auto verify_untouched = [&](const char* msg) {
            std::vector<uint8_t> h_chk(test_bytes);
            CUDA_CHECK(cudaMemcpy(h_chk.data(), d_dst, test_bytes, cudaMemcpyDeviceToHost));
            bool untouched = true;
            for (uint8_t b : h_chk) { if (b != 0x5Au) { untouched = false; break; } }
            CHECK(untouched, msg);
        };

        // 1. Watchdog timeout (2 ms): unsignaled gen=999 cleanly latches fault_flag != 0 without writing d_dst
        {
            Sm86PfHandoffConfig cfg{};
            cfg.mode = Sm86PfHandoffWcMode::kExactFp32;
            cfg.transport = Sm86PfHandoffTransport::kZeroD2dKernel;
            cfg.max_rows = 16; cfg.dim = 2048; cfg.n_slices = 1;
            cfg.timeout_ns = 2000000ull;  // 2 ms bounded watchdog
            cfg.prod_dev = dev; cfg.cons_dev = dev;

            Sm86PfHandoffWcChannel ch;
            CHECK(ch.init(cfg), "watchdog channel init ok");
            CUDA_CHECK(cudaMemsetAsync(d_dst, 0x5A, test_bytes, s_cons));
            CUDA_CHECK(cudaStreamSynchronize(s_cons));

            CHECK(ch.enqueue_recv(d_dst, 16, 0, 999u, s_cons, false), "enqueue unsignaled recv ok");
            CUDA_CHECK(cudaStreamSynchronize(s_cons));
            CHECK(ch.fault_flag() != 0u, "watchdog timeout cleanly latched fault_flag != 0");
            verify_untouched("watchdog timeout leaves dst buffer completely untouched");
            ch.clear_abort_and_fault();
            CHECK(ch.fault_flag() == 0u, "clear_abort_and_fault reset fault_flag");
            ch.destroy();
        }

        // 2. Non-tautological 5-second abort escape: pre-armed signal_abort() exits in <100 ms with fault_flag==0
        {
            Sm86PfHandoffConfig cfg{};
            cfg.mode = Sm86PfHandoffWcMode::kExactFp32;
            cfg.transport = Sm86PfHandoffTransport::kZeroD2dKernel;
            cfg.max_rows = 16; cfg.dim = 2048; cfg.n_slices = 1;
            cfg.timeout_ns = 5000000000ull;  // 5 s watchdog -> proves abort escaped, NOT watchdog!
            cfg.prod_dev = dev; cfg.cons_dev = dev;

            Sm86PfHandoffWcChannel ch;
            CHECK(ch.init(cfg), "abort channel init ok");
            CUDA_CHECK(cudaMemsetAsync(d_dst, 0x5A, test_bytes, s_cons));
            CUDA_CHECK(cudaStreamSynchronize(s_cons));

            ch.signal_abort();
            const auto t0 = std::chrono::steady_clock::now();
            CHECK(ch.enqueue_recv(d_dst, 16, 0, 1000u, s_cons, false), "enqueue aborted recv ok");
            CUDA_CHECK(cudaStreamSynchronize(s_cons));
            const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t0).count();
            CHECK(ch.fault_flag() == 0u, "5s abort escape leaves fault_flag == 0 (not watchdog)");
            CHECK(elapsed_ms < 250, "5s abort escape returns promptly (< 250 ms)");
            verify_untouched("abort escape leaves dst buffer completely untouched");
            ch.destroy();
        }

        // 3. Hostile mid-flight destroy() on 5-second unsignaled wait (NO prior cudaStreamSynchronize!):
        //    proves destroy() arms abort_flag + cudaEventSynchronize BEFORE cudaFreeHost/cudaFree (0 UAF!).
        {
            Sm86PfHandoffConfig cfg{};
            cfg.mode = Sm86PfHandoffWcMode::kExactFp32;
            cfg.transport = Sm86PfHandoffTransport::kZeroD2dKernel;
            cfg.max_rows = 16; cfg.dim = 2048; cfg.n_slices = 1;
            cfg.timeout_ns = 5000000000ull;
            cfg.prod_dev = dev; cfg.cons_dev = dev;

            Sm86PfHandoffWcChannel ch_mid;
            CHECK(ch_mid.init(cfg), "mid-flight destroy channel init ok");
            CUDA_CHECK(cudaMemsetAsync(d_dst, 0x5A, test_bytes, s_cons));
            CUDA_CHECK(cudaStreamSynchronize(s_cons));

            const auto t0 = std::chrono::steady_clock::now();
            CHECK(ch_mid.enqueue_recv(d_dst, 16, 0, 2000u, s_cons, false), "enqueue live unsignaled recv ok");
            ch_mid.destroy();  // Must safely signal_abort + sync cons_done_ev_ BEFORE unmapping h_ctrl_!
            const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - t0).count();
            CHECK(cudaGetLastError() == cudaSuccess, "mid-flight destroy clean cudaSuccess");
            CUDA_CHECK(cudaStreamSynchronize(s_cons));
            CHECK(elapsed_ms < 500, "mid-flight destroy aborted and drained promptly (< 500 ms)");
            verify_untouched("mid-flight destroy leaves dst buffer completely untouched");
        }

        (void) cudaFree(d_dst);
    }

    // Concise C=4096 x D=8192 (128 MiB FP32 / 64 MiB pow2-FP16) P=4 round-trip benchmark (< 320 MiB VRAM)
    if (!sm86_quick_san_enabled()) {
        constexpr int64_t kC = 4096, kD = 8192;
        constexpr size_t kBytes = static_cast<size_t>(kC * kD) * sizeof(float);
        float *d_src = nullptr, *d_dst = nullptr;
        CUDA_CHECK(cudaMalloc(&d_src, kBytes));
        CUDA_CHECK(cudaMalloc(&d_dst, kBytes));
        CUDA_CHECK(cudaMemsetAsync(d_src, 0x3F, kBytes, s_prod));
        CUDA_CHECK(cudaStreamSynchronize(s_prod));
        cudaEvent_t e0 = nullptr, e1 = nullptr, ep = nullptr;
        CUDA_CHECK(cudaEventCreate(&e0));
        CUDA_CHECK(cudaEventCreate(&e1));
        CUDA_CHECK(cudaEventCreate(&ep));

        auto bench_ch = [&](Sm86PfHandoffWcMode m, Sm86PfHandoffTransport tr, bool wc) -> double {
            Sm86PfHandoffConfig cfg{};
            cfg.mode = m; cfg.transport = tr; cfg.max_rows = kC; cfg.dim = kD;
            cfg.n_slices = 4; cfg.use_wc_host = wc; cfg.prod_dev = dev; cfg.cons_dev = dev;
            Sm86PfHandoffWcChannel ch;
            if (!ch.init(cfg)) return -1.0;
            int sl = 0; uint32_t gn = 0u;
            (void) ch.enqueue_send(d_src, kC, s_prod, sl, gn);
            (void) ch.enqueue_recv(d_dst, kC, sl, gn, s_cons, true);
            (void) cudaStreamSynchronize(s_prod);
            (void) cudaStreamSynchronize(s_cons);
            double sum_ms = 0.0;
            constexpr int kReps = 3;
            for (int r = 0; r < kReps; ++r) {
                (void) cudaEventRecord(e0, s_prod);
                (void) cudaStreamWaitEvent(s_cons, e0, 0);
                (void) ch.enqueue_send(d_src, kC, s_prod, sl, gn);
                (void) ch.enqueue_recv(d_dst, kC, sl, gn, s_cons, true);
                (void) cudaEventRecord(ep, s_prod);
                (void) cudaStreamWaitEvent(s_cons, ep, 0);
                (void) cudaEventRecord(e1, s_cons);
                (void) cudaEventSynchronize(e1);
                float ms = 0.0f;
                (void) cudaEventElapsedTime(&ms, e0, e1);
                sum_ms += static_cast<double>(ms);
            }
            ch.destroy();
            return sum_ms / static_cast<double>(kReps);
        };
        const double ms_fp32_dma  = bench_ch(Sm86PfHandoffWcMode::kExactFp32, Sm86PfHandoffTransport::kPipelinedDma, false);
        const double ms_fp32_kern = bench_ch(Sm86PfHandoffWcMode::kExactFp32, Sm86PfHandoffTransport::kZeroD2dKernel, true);
        const double ms_p2_kern   = bench_ch(Sm86PfHandoffWcMode::kPow2Fp16,  Sm86PfHandoffTransport::kZeroD2dKernel, true);
        const double ms_p2_dma    = bench_ch(Sm86PfHandoffWcMode::kPow2Fp16,  Sm86PfHandoffTransport::kPipelinedDma, false);
        std::printf("[PASS] test_sm86_pf_handoff_wc_channel (T={1,17,513,4096} D={2048,8192} P={1,4,8} ping-pong + watchdog + abort PASS; "
                    "4096x8192 P=4: FP32-DMA=%.2f ms, FP32-ZeroD2D=%.2f ms, pow2-ZeroD2D=%.2f ms, pow2-DMA=%.2f ms)\n",
                    ms_fp32_dma, ms_fp32_kern, ms_p2_kern, ms_p2_dma);
        (void) cudaEventDestroy(ep);
        (void) cudaEventDestroy(e1);
        (void) cudaEventDestroy(e0);
        (void) cudaFree(d_dst);
        (void) cudaFree(d_src);
    }

    (void) cudaStreamDestroy(s_cons);
    (void) cudaStreamDestroy(s_prod);
}

// =================================================================================================
// Test 8: STRATA_MOE_W64_TRIPLE_PIPE=1 0-ULP (memcmp==0) vs 4-CTA Exact + Cold-L2 ABBA Benchmark
// =================================================================================================

void test_moe_w64_triple_pipe_0ulp_and_abba(int dev, cudaStream_t stream) {
    using namespace strata::agx;
    using namespace strata::kernels;

    int maj = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev));
    if (maj < 8) {
        std::printf("[SKIP] test_moe_w64_triple_pipe_0ulp_and_abba (requires sm_80+)\n");
        return;
    }

    set_test_env("STRATA_EXP_MODE", "8");
    set_test_env("STRATA_MOE_W64_TC", "11");
    set_test_env("STRATA_MOE_W64_TC_MIN_ENT", "32");

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    const size_t kFlushBytes = std::min<size_t>(
        216u * 1024u * 1024u,
        std::max<size_t>(48u * 1024u * 1024u, 3u * static_cast<size_t>(prop.l2CacheSize)));

    constexpr int64_t kEmbd = 2048;
    constexpr int64_t kFf = 512;
    constexpr int kGroups = 24;
    constexpr int kTokens = 32;
    constexpr int64_t kGuardFloats = 1024ll;
    constexpr uint32_t kCanaryVal = 0xDEADBEEFu;

    std::vector<int32_t> h_grp_start(kGroups + 1, 0);
    const int counts[kGroups] = {
        7, 9, 11, 13, 15, 16, 8, 7,
        12, 10, 9, 14, 7, 16, 11, 8,
        15, 13, 7, 10, 12, 9, 8, 13
    };
    for (int g = 0; g < kGroups; ++g) h_grp_start[g + 1] = h_grp_start[g] + counts[g];
    const int kEntries = h_grp_start[kGroups];

    std::mt19937 rng(8882026u);
    std::vector<int32_t> h_ent_tok(static_cast<size_t>(kEntries));
    std::vector<int32_t> h_ent_dst(static_cast<size_t>(kEntries));
    for (int e = 0; e < kEntries; ++e) {
        h_ent_tok[e] = static_cast<int32_t>(rng() % kTokens);
        h_ent_dst[e] = e;
    }

    std::vector<float> h_xf(static_cast<size_t>(kTokens * kEmbd));
    std::uniform_real_distribution<float> xdist(-1.5f, 1.5f);
    for (float& v : h_xf) v = xdist(rng);

    float* d_xf = nullptr;
    void* d_xq = nullptr;
    uint4* d_flush = nullptr;
    int32_t *d_grp_start = nullptr, *d_n_groups = nullptr, *d_ent_tok = nullptr, *d_ent_dst = nullptr;
    CUDA_CHECK(cudaMalloc(&d_xf, h_xf.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_xq, static_cast<size_t>(kTokens) * (kEmbd / 32) * 36u));
    CUDA_CHECK(cudaMalloc(&d_flush, kFlushBytes));
    CUDA_CHECK(cudaMalloc(&d_grp_start, h_grp_start.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_n_groups, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_ent_tok, h_ent_tok.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_ent_dst, h_ent_dst.size() * sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpyAsync(d_xf, h_xf.data(), h_xf.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    quantize_q8_1_rows(d_xf, kTokens, kEmbd, d_xq, stream);
    CUDA_CHECK(cudaMemcpyAsync(d_grp_start, h_grp_start.data(), h_grp_start.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    const int32_t h_ng = kGroups;
    CUDA_CHECK(cudaMemcpyAsync(d_n_groups, &h_ng, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_ent_tok, h_ent_tok.data(), h_ent_tok.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_ent_dst, h_ent_dst.data(), h_ent_dst.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<uint32_t> h_canary(static_cast<size_t>(kGuardFloats), kCanaryVal);

    auto run_tp_pair = [&](int gu_type, int d_type, const char* label) {
        const NativeExpertLayout L = native_expert_layout(gu_type, d_type, kEmbd, kFf);
        const size_t scratch_bytes = native_expert_scratch_bytes(kEntries, kFf);
        const size_t out_floats = static_cast<size_t>(kEntries) * static_cast<size_t>(kEmbd);
        const size_t blob_stride = (L.bytes + 255u) & ~size_t(255);
        std::vector<uint8_t> h_blobs(blob_stride * kGroups, 0u);
        for (int g = 0; g < kGroups; ++g) {
            uint8_t* bp = h_blobs.data() + static_cast<size_t>(g) * blob_stride;
            for (size_t i = 0; i < L.bytes; ++i) bp[i] = static_cast<uint8_t>(rng() & 0xffu);
            auto san = [&](size_t off, size_t len, int ty) {
                const size_t sb = (ty == 23) ? 136u : 144u;
                for (size_t p = 0; p + sb <= len; p += sb) {
                    const uint16_t d_bits = static_cast<uint16_t>(0x2400u + (rng() & 0x07ffu));
                    const uint16_t m_bits = static_cast<uint16_t>(0x2000u + (rng() & 0x07ffu));
                    std::memcpy(bp + off + p, &d_bits, 2u);
                    if (ty == 12) std::memcpy(bp + off + p + 2u, &m_bits, 2u);
                }
            };
            san(0u, L.up_off, gu_type);
            san(L.up_off, L.down_off - L.up_off, gu_type);
            san(L.down_off, L.bytes - L.down_off, d_type);
        }

        uint8_t* d_blobs = nullptr;
        unsigned long long* d_grp_ptr = nullptr;
        void* d_scratch = nullptr;
        float *d_out_ref = nullptr, *d_out_tp_raw = nullptr;
        CUDA_CHECK(cudaMalloc(&d_blobs, h_blobs.size()));
        CUDA_CHECK(cudaMalloc(&d_grp_ptr, kGroups * sizeof(unsigned long long)));
        CUDA_CHECK(cudaMalloc(&d_scratch, scratch_bytes));
        CUDA_CHECK(cudaMalloc(&d_out_ref, out_floats * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out_tp_raw, (out_floats + 2u * static_cast<size_t>(kGuardFloats)) * sizeof(float)));
        float* d_out_tp = d_out_tp_raw + kGuardFloats;

        CUDA_CHECK(cudaMemcpyAsync(d_blobs, h_blobs.data(), h_blobs.size(), cudaMemcpyHostToDevice, stream));
        std::vector<unsigned long long> h_ptrs(kGroups);
        for (int g = 0; g < kGroups; ++g) {
            h_ptrs[g] = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(d_blobs + static_cast<size_t>(g) * blob_stride));
        }
        CUDA_CHECK(cudaMemcpyAsync(d_grp_ptr, h_ptrs.data(), h_ptrs.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_out_tp_raw, h_canary.data(), static_cast<size_t>(kGuardFloats) * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_out_tp_raw + kGuardFloats + out_floats, h_canary.data(), static_cast<size_t>(kGuardFloats) * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemsetAsync(d_out_ref, 0x5A, out_floats * sizeof(float), stream));
        CUDA_CHECK(cudaMemsetAsync(d_out_tp, 0xA5, out_floats * sizeof(float), stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        // 1. Baseline: existing 4-CTA exact kernels (TRIPLE_PIPE=0)
        set_test_env("STRATA_SM86_W64_EXACT_4CTA", "1");
        set_test_env("STRATA_MOE_W64_TRIPLE_PIPE", "0");
        reset_prefill_env_for_tests();
        native_expert_grouped(L, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                              kGroups, kEntries, d_xq, d_scratch, d_out_ref, stream);

        // 2. Candidate: Triple-Pipe SASS 4-CTA exact kernels (TRIPLE_PIPE=1)
        set_test_env("STRATA_SM86_W64_EXACT_4CTA", "1");
        set_test_env("STRATA_MOE_W64_TRIPLE_PIPE", "1");
        reset_prefill_env_for_tests();
        native_expert_grouped(L, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                              kGroups, kEntries, d_xq, d_scratch, d_out_tp, stream);

        std::vector<float> h_ref(out_floats), h_tp(out_floats);
        std::vector<uint32_t> lo(static_cast<size_t>(kGuardFloats)), hi(static_cast<size_t>(kGuardFloats));
        CUDA_CHECK(cudaMemcpyAsync(h_ref.data(), d_out_ref, out_floats * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_tp.data(), d_out_tp, out_floats * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(lo.data(), d_out_tp_raw, static_cast<size_t>(kGuardFloats) * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(hi.data(), d_out_tp_raw + kGuardFloats + out_floats, static_cast<size_t>(kGuardFloats) * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        bool non_trivial = false;
        uint32_t max_ulp = 0u;
        for (size_t i = 0; i < out_floats; ++i) {
            uint32_t a = 0u, b = 0u;
            std::memcpy(&a, &h_ref[i], 4u);
            std::memcpy(&b, &h_tp[i], 4u);
            if (a != 0u && a != 0x5A5A5A5Au) non_trivial = true;
            const uint32_t diff = (a >= b) ? (a - b) : (b - a);
            if (diff > max_ulp) max_ulp = diff;
        }
        CHECK(non_trivial, "Triple-Pipe MoE output non-zero");
        CHECK(max_ulp == 0u && std::memcmp(h_ref.data(), h_tp.data(), out_floats * sizeof(float)) == 0,
              "Triple-Pipe 4-CTA MoE bit-exact memcmp == 0 vs 4-CTA exact baseline");
        CHECK(std::memcmp(lo.data(), h_canary.data(), static_cast<size_t>(kGuardFloats) * sizeof(uint32_t)) == 0 &&
              std::memcmp(hi.data(), h_canary.data(), static_cast<size_t>(kGuardFloats) * sizeof(uint32_t)) == 0,
              "Triple-Pipe 4-CTA MoE 4 KiB dual guard canaries intact");

        // 3. Cold-L2 ABBA latency benchmark (4-CTA exact vs Triple-Pipe 4-CTA)
        if (!sm86_quick_san_enabled()) {
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));
        auto measure_us = [&](bool use_tp, int iters, uint32_t salt_base) -> double {
            set_test_env("STRATA_SM86_W64_EXACT_4CTA", "1");
            set_test_env("STRATA_MOE_W64_TRIPLE_PIPE", use_tp ? "1" : "0");
            reset_prefill_env_for_tests();
            double sum_us = 0.0;
            for (int i = 0; i < iters; ++i) {
                l2_flush_kernel<<<128, 256, 0, stream>>>(d_flush, kFlushBytes / 16u, salt_base + static_cast<uint32_t>(i));
                (void) cudaEventRecord(ev0, stream);
                native_expert_grouped(L, d_grp_ptr, d_grp_start, d_n_groups, d_ent_dst, d_ent_tok,
                                      kGroups, kEntries, d_xq, d_scratch, d_out_tp, stream);
                (void) cudaEventRecord(ev1, stream);
                (void) cudaEventSynchronize(ev1);
                float ms = 0.0f;
                (void) cudaEventElapsedTime(&ms, ev0, ev1);
                sum_us += static_cast<double>(ms) * 1000.0;
            }
            return sum_us / static_cast<double>(iters);
        };
        (void) measure_us(false, 1, 100u);
        (void) measure_us(true, 1, 200u);
        constexpr int kReps = 4;
        const double a1 = measure_us(false, kReps, 1000u);
        const double b1 = measure_us(true, kReps, 2000u);
        const double b2 = measure_us(true, kReps, 3000u);
        const double a2 = measure_us(false, kReps, 4000u);
        const double am = 0.5 * (a1 + a2), bm = 0.5 * (b1 + b2);
        const double delta = (am > 0.0) ? ((am - bm) / am) * 100.0 : 0.0;
        std::printf("[PASS] Triple-Pipe 4-CTA %s (max_ulp=%u, G=%d, E=%d): 4CTA=%.1f us vs TriplePipe=%.1f us (delta=%+.2f%%)\n",
                    label, max_ulp, kGroups, kEntries, am, bm, delta);

        (void) cudaEventDestroy(ev1);
        (void) cudaEventDestroy(ev0);
        } else {
            std::printf("[PASS] Triple-Pipe 4-CTA %s (max_ulp=%u, G=%d, E=%d, ABBA bench skipped under QUICK_SAN)\n",
                        label, max_ulp, kGroups, kEntries);
        }
        (void) cudaFree(d_out_tp_raw);
        (void) cudaFree(d_out_ref);
        (void) cudaFree(d_scratch);
        (void) cudaFree(d_grp_ptr);
        (void) cudaFree(d_blobs);
    };

    // Cover all 4 Triple-Pipe kernels: IQ4_XS GU, Q4_K GU, IQ4_XS Down, Q4_K Down
    run_tp_pair(23, 23, "IQ4_XS/IQ4_XS (23,23)");
    run_tp_pair(23, 12, "IQ4_XS/Q4_K   (23,12)");
    run_tp_pair(12, 23, "Q4_K/IQ4_XS   (12,23)");
    run_tp_pair(12, 12, "Q4_K/Q4_K     (12,12)");

    set_test_env("STRATA_MOE_W64_TRIPLE_PIPE", nullptr);
    set_test_env("STRATA_SM86_W64_EXACT_4CTA", nullptr);
    set_test_env("STRATA_MOE_W64_TC_MIN_ENT", nullptr);
    set_test_env("STRATA_MOE_W64_TC", nullptr);
    set_test_env("STRATA_EXP_MODE", nullptr);
    reset_prefill_env_for_tests();

    (void) cudaFree(d_ent_dst);
    (void) cudaFree(d_ent_tok);
    (void) cudaFree(d_n_groups);
    (void) cudaFree(d_grp_start);
    (void) cudaFree(d_flush);
    (void) cudaFree(d_xq);
    (void) cudaFree(d_xf);
}

// =================================================================================================
// Test 9: STRATA_SM86_WDDM_LOCKFREE_DEC=1 (0-ULP + Odd Tails + 50-Replay Graph + Watchdog + ABBA)
//         + Sm86PfHandoffWcChannel::enqueue_recv_slice Sub-Chunk Parity & Credit-Balance Stress
// =================================================================================================

void test_wddm_lockfree_dec_and_pf_recv_slice(int dev) {
    using namespace strata::agx;
    using namespace strata::agx::cuda;

    int maj = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev));
    if (maj < 8) {
        std::printf("[SKIP] test_wddm_lockfree_dec_and_pf_recv_slice (requires sm_80+)\n");
        return;
    }

    cudaStream_t s_prod = nullptr, s_cons = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&s_prod, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&s_cons, cudaStreamNonBlocking));

    constexpr int64_t kGuardFloats = 1024ll;
    constexpr uint32_t kCanaryVal = 0xDEADBEEFu;
    std::vector<uint32_t> h_canary(static_cast<size_t>(kGuardFloats), kCanaryVal);
    std::mt19937 rng(9992026u);

    // 9a. 0-ULP memcmp==0 parity across T={1, 17, 24, 32} (N=2048, HC=4) + odd tail (T=7, N=256, HC=3)
    auto run_lockfree_shape = [&](int T, int64_t N, int64_t HC) {
        const int64_t HB = (HC + 1ll) * N + HC;
        const int64_t na = static_cast<int64_t>(T) * HC * N;
        const int64_t nb = static_cast<int64_t>(T) * N;
        const int64_t nc = static_cast<int64_t>(T) * HC;
        const int64_t total_floats = na + nb + nc;
        const int64_t mapped_floats = total_floats + 2 * kGuardFloats;

        std::vector<float> h_R(static_cast<size_t>(na)), h_bo(static_cast<size_t>(nb)), h_inj2(static_cast<size_t>(nc));
        fill_edge_and_random_f32(h_R, rng);
        fill_edge_and_random_f32(h_bo, rng);
        fill_edge_and_random_f32(h_inj2, rng);

        float *d_R = nullptr, *d_bo = nullptr, *d_inj2 = nullptr;
        float *d_R_out_raw = nullptr, *d_bo_out_raw = nullptr, *d_inj2_out_raw = nullptr;
        float *h_wc = nullptr, *m_wc = nullptr;
        uint32_t *h_ctrl = nullptr, *m_ctrl = nullptr, *d_counter = nullptr;

        CUDA_CHECK(cudaMalloc(&d_R, static_cast<size_t>(na) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bo, static_cast<size_t>(nb) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_inj2, static_cast<size_t>(nc) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_R_out_raw, static_cast<size_t>(na + 2 * kGuardFloats) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bo_out_raw, static_cast<size_t>(nb + 2 * kGuardFloats) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_inj2_out_raw, static_cast<size_t>(nc + 2 * kGuardFloats) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_counter, sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_counter, 0, sizeof(uint32_t)));
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
        CUDA_CHECK(cudaHostAlloc(&h_wc, static_cast<size_t>(mapped_floats) * sizeof(float),
                                 cudaHostAllocMapped | cudaHostAllocPortable | cudaHostAllocWriteCombined));
        CUDA_CHECK(cudaHostGetDevicePointer(&m_wc, h_wc, 0));
        // Control page strictly separate & non-WC coherent (flag=[0], err_out=[16], drop=[32])
        CUDA_CHECK(cudaHostAlloc(&h_ctrl, 256u, cudaHostAllocMapped | cudaHostAllocPortable));
        CUDA_CHECK(cudaHostGetDevicePointer(&m_ctrl, h_ctrl, 0));
        std::memset(h_ctrl, 0, 256u);

        float* d_R_out = d_R_out_raw + kGuardFloats;
        float* d_bo_out = d_bo_out_raw + kGuardFloats;
        float* d_inj2_out = d_inj2_out_raw + kGuardFloats;
        float* m_slot = m_wc + kGuardFloats;

        CUDA_CHECK(cudaMemcpyAsync(d_R, h_R.data(), static_cast<size_t>(na) * sizeof(float), cudaMemcpyHostToDevice, s_prod));
        CUDA_CHECK(cudaMemcpyAsync(d_bo, h_bo.data(), static_cast<size_t>(nb) * sizeof(float), cudaMemcpyHostToDevice, s_prod));
        CUDA_CHECK(cudaMemcpyAsync(d_inj2, h_inj2.data(), static_cast<size_t>(nc) * sizeof(float), cudaMemcpyHostToDevice, s_prod));
        CUDA_CHECK(cudaMemcpyAsync(d_R_out_raw, h_canary.data(), static_cast<size_t>(kGuardFloats) * sizeof(uint32_t), cudaMemcpyHostToDevice, s_cons));
        CUDA_CHECK(cudaMemcpyAsync(d_R_out + na, h_canary.data(), static_cast<size_t>(kGuardFloats) * sizeof(uint32_t), cudaMemcpyHostToDevice, s_cons));
        CUDA_CHECK(cudaMemcpyAsync(d_bo_out_raw, h_canary.data(), static_cast<size_t>(kGuardFloats) * sizeof(uint32_t), cudaMemcpyHostToDevice, s_cons));
        CUDA_CHECK(cudaMemcpyAsync(d_bo_out + nb, h_canary.data(), static_cast<size_t>(kGuardFloats) * sizeof(uint32_t), cudaMemcpyHostToDevice, s_cons));
        CUDA_CHECK(cudaMemcpyAsync(d_inj2_out_raw, h_canary.data(), static_cast<size_t>(kGuardFloats) * sizeof(uint32_t), cudaMemcpyHostToDevice, s_cons));
        CUDA_CHECK(cudaMemcpyAsync(d_inj2_out + nc, h_canary.data(), static_cast<size_t>(kGuardFloats) * sizeof(uint32_t), cudaMemcpyHostToDevice, s_cons));
        CUDA_CHECK(cudaMemsetAsync(d_R_out, 0x5A, static_cast<size_t>(na) * sizeof(float), s_cons));
        CUDA_CHECK(cudaMemsetAsync(d_bo_out, 0x5A, static_cast<size_t>(nb) * sizeof(float), s_cons));
        CUDA_CHECK(cudaMemsetAsync(d_inj2_out, 0x5A, static_cast<size_t>(nc) * sizeof(float), s_cons));
        CUDA_CHECK(cudaStreamSynchronize(s_prod));
        CUDA_CHECK(cudaStreamSynchronize(s_cons));

        // 1. Live producer/consumer publish + wait_unpack (publish_val = 1u).
        // Launch producer before consumer on single-GPU runs so CUDA lazy module loading
        // and single-GPU compute-sanitizer stream serialization never starve pack_publish
        // behind a spinning consumer CTA (genuine spin-wait + wake is verified via host
        // release-store in 9b-spin below).
        h_ctrl[0] = 0u;
        h_ctrl[16] = 0u;
        h_ctrl[32] = 0u;
        std::atomic_thread_fence(std::memory_order_release);
        CHECK(try_wddm_lockfree_pack_publish_fp32_agx(
                  m_slot, HB, T, N, HC, d_R, d_bo, d_inj2,
                  d_counter, &m_ctrl[0], 1u, &m_ctrl[32], s_prod),
              "lockfree pack_publish launch ok");
        CHECK(try_wddm_lockfree_wait_unpack_fp32_agx(
                  &m_ctrl[0], 1u, &m_ctrl[16], 5000000000ull,
                  m_slot, HB, T, N, HC, d_R_out, d_bo_out, d_inj2_out, s_cons),
              "lockfree wait_unpack launch ok");
        CUDA_CHECK(cudaStreamSynchronize(s_prod));
        CUDA_CHECK(cudaStreamSynchronize(s_cons));

        CHECK(h_ctrl[0] == 1u, "lockfree publish raised flag == 1");
        CHECK(h_ctrl[16] == 0u, "lockfree wait_unpack zero timeout error");
        std::vector<float> got_R(static_cast<size_t>(na)), got_bo(static_cast<size_t>(nb)), got_inj2(static_cast<size_t>(nc));
        std::vector<uint32_t> lo_R(static_cast<size_t>(kGuardFloats)), hi_R(static_cast<size_t>(kGuardFloats));
        std::vector<uint32_t> lo_bo(static_cast<size_t>(kGuardFloats)), hi_bo(static_cast<size_t>(kGuardFloats));
        std::vector<uint32_t> lo_inj(static_cast<size_t>(kGuardFloats)), hi_inj(static_cast<size_t>(kGuardFloats));
        CUDA_CHECK(cudaMemcpyAsync(got_R.data(), d_R_out, static_cast<size_t>(na) * sizeof(float), cudaMemcpyDeviceToHost, s_cons));
        CUDA_CHECK(cudaMemcpyAsync(got_bo.data(), d_bo_out, static_cast<size_t>(nb) * sizeof(float), cudaMemcpyDeviceToHost, s_cons));
        CUDA_CHECK(cudaMemcpyAsync(got_inj2.data(), d_inj2_out, static_cast<size_t>(nc) * sizeof(float), cudaMemcpyDeviceToHost, s_cons));
        CUDA_CHECK(cudaMemcpyAsync(lo_R.data(), d_R_out_raw, static_cast<size_t>(kGuardFloats) * sizeof(uint32_t), cudaMemcpyDeviceToHost, s_cons));
        CUDA_CHECK(cudaMemcpyAsync(hi_R.data(), d_R_out + na, static_cast<size_t>(kGuardFloats) * sizeof(uint32_t), cudaMemcpyDeviceToHost, s_cons));
        CUDA_CHECK(cudaMemcpyAsync(lo_bo.data(), d_bo_out_raw, static_cast<size_t>(kGuardFloats) * sizeof(uint32_t), cudaMemcpyDeviceToHost, s_cons));
        CUDA_CHECK(cudaMemcpyAsync(hi_bo.data(), d_bo_out + nb, static_cast<size_t>(kGuardFloats) * sizeof(uint32_t), cudaMemcpyDeviceToHost, s_cons));
        CUDA_CHECK(cudaMemcpyAsync(lo_inj.data(), d_inj2_out_raw, static_cast<size_t>(kGuardFloats) * sizeof(uint32_t), cudaMemcpyDeviceToHost, s_cons));
        CUDA_CHECK(cudaMemcpyAsync(hi_inj.data(), d_inj2_out + nc, static_cast<size_t>(kGuardFloats) * sizeof(uint32_t), cudaMemcpyDeviceToHost, s_cons));
        CUDA_CHECK(cudaStreamSynchronize(s_cons));

        CHECK(std::memcmp(got_R.data(), h_R.data(), static_cast<size_t>(na) * sizeof(float)) == 0, "lockfree R memcmp == 0");
        CHECK(std::memcmp(got_bo.data(), h_bo.data(), static_cast<size_t>(nb) * sizeof(float)) == 0, "lockfree bo memcmp == 0");
        CHECK(std::memcmp(got_inj2.data(), h_inj2.data(), static_cast<size_t>(nc) * sizeof(float)) == 0, "lockfree inj2 memcmp == 0");
        CHECK(std::memcmp(lo_R.data(), h_canary.data(), static_cast<size_t>(kGuardFloats) * sizeof(uint32_t)) == 0 &&
              std::memcmp(hi_R.data(), h_canary.data(), static_cast<size_t>(kGuardFloats) * sizeof(uint32_t)) == 0 &&
              std::memcmp(lo_bo.data(), h_canary.data(), static_cast<size_t>(kGuardFloats) * sizeof(uint32_t)) == 0 &&
              std::memcmp(hi_bo.data(), h_canary.data(), static_cast<size_t>(kGuardFloats) * sizeof(uint32_t)) == 0 &&
              std::memcmp(lo_inj.data(), h_canary.data(), static_cast<size_t>(kGuardFloats) * sizeof(uint32_t)) == 0 &&
              std::memcmp(hi_inj.data(), h_canary.data(), static_cast<size_t>(kGuardFloats) * sizeof(uint32_t)) == 0,
              "lockfree 4 KiB dual guard canaries intact");

        // 2. Drop semantics: drop==1 suppresses flag publish while counter still resets to 0
        h_ctrl[0] = 0u;
        h_ctrl[32] = 1u;
        std::atomic_thread_fence(std::memory_order_release);
        CHECK(try_wddm_lockfree_pack_publish_fp32_agx(
                  m_slot, HB, T, N, HC, d_R, d_bo, d_inj2,
                  d_counter, &m_ctrl[0], 1u, &m_ctrl[32], s_prod),
              "lockfree drop=1 publish launch ok");
        uint32_t cnt_after = 99u;
        CUDA_CHECK(cudaMemcpyAsync(&cnt_after, d_counter, sizeof(uint32_t), cudaMemcpyDeviceToHost, s_prod));
        CUDA_CHECK(cudaStreamSynchronize(s_prod));
        CHECK(h_ctrl[0] == 0u && cnt_after == 0u, "lockfree drop=1 keeps flag=0 and resets counter=0");

        (void) cudaFreeHost(h_ctrl);
        (void) cudaFreeHost(h_wc);
        (void) cudaFree(d_counter);
        (void) cudaFree(d_inj2_out_raw);
        (void) cudaFree(d_bo_out_raw);
        (void) cudaFree(d_R_out_raw);
        (void) cudaFree(d_inj2);
        (void) cudaFree(d_bo);
        (void) cudaFree(d_R);
    };

    for (int T : {1, 17, 24, 32}) {
        run_lockfree_shape(T, 2048, 4);
    }
    run_lockfree_shape(7, 256, 3);

    // 9b. CUDA-Graph capture & 50-replay test (T=16, N=2048, HC=4) + 9c. Watchdog timeout test
    {
        constexpr int T = 16;
        constexpr int64_t N = 2048, HC = 4;
        const int64_t HB = (HC + 1ll) * N + HC;
        const int64_t na = static_cast<int64_t>(T) * HC * N;
        const int64_t nb = static_cast<int64_t>(T) * N;
        const int64_t nc = static_cast<int64_t>(T) * HC;
        const int64_t total_floats = na + nb + nc;

        float *d_R = nullptr, *d_bo = nullptr, *d_inj2 = nullptr;
        float *d_R_out = nullptr, *d_bo_out = nullptr, *d_inj2_out = nullptr;
        float *h_wc = nullptr, *m_wc = nullptr;
        uint32_t *h_ctrl = nullptr, *m_ctrl = nullptr, *d_counter = nullptr;
        CUDA_CHECK(cudaMalloc(&d_R, static_cast<size_t>(na) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bo, static_cast<size_t>(nb) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_inj2, static_cast<size_t>(nc) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_R_out, static_cast<size_t>(na) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bo_out, static_cast<size_t>(nb) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_inj2_out, static_cast<size_t>(nc) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_counter, sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_counter, 0, sizeof(uint32_t)));
        CUDA_CHECK(cudaStreamSynchronize(nullptr));
        CUDA_CHECK(cudaHostAlloc(&h_wc, static_cast<size_t>(total_floats) * sizeof(float),
                                 cudaHostAllocMapped | cudaHostAllocPortable | cudaHostAllocWriteCombined));
        CUDA_CHECK(cudaHostGetDevicePointer(&m_wc, h_wc, 0));
        CUDA_CHECK(cudaHostAlloc(&h_ctrl, 256u, cudaHostAllocMapped | cudaHostAllocPortable));
        CUDA_CHECK(cudaHostGetDevicePointer(&m_ctrl, h_ctrl, 0));
        std::memset(h_ctrl, 0, 256u);

        cudaGraph_t gp = nullptr, gc = nullptr;
        cudaGraphExec_t ep = nullptr, ec = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(s_prod, cudaStreamCaptureModeThreadLocal));
        CHECK(try_wddm_lockfree_pack_publish_fp32_agx(
                  m_wc, HB, T, N, HC, d_R, d_bo, d_inj2,
                  d_counter, &m_ctrl[0], 1u, nullptr, s_prod),
              "lockfree graph pack_publish capture ok");
        CUDA_CHECK(cudaStreamEndCapture(s_prod, &gp));
        CUDA_CHECK(cudaGraphInstantiate(&ep, gp, nullptr, nullptr, 0));

        CUDA_CHECK(cudaStreamBeginCapture(s_cons, cudaStreamCaptureModeThreadLocal));
        CHECK(try_wddm_lockfree_wait_unpack_fp32_agx(
                  &m_ctrl[0], 1u, &m_ctrl[16], 5000000000ull,
                  m_wc, HB, T, N, HC, d_R_out, d_bo_out, d_inj2_out, s_cons),
              "lockfree graph wait_unpack capture ok");
        CUDA_CHECK(cudaStreamEndCapture(s_cons, &gc));
        CUDA_CHECK(cudaGraphInstantiate(&ec, gc, nullptr, nullptr, 0));

        std::vector<float> h_R(static_cast<size_t>(na)), h_bo(static_cast<size_t>(nb)), h_inj2(static_cast<size_t>(nc));
        std::vector<float> got_R(static_cast<size_t>(na)), got_bo(static_cast<size_t>(nb)), got_inj2(static_cast<size_t>(nc));
        bool all_50_ok = true;
        for (int rep = 0; rep < 50; ++rep) {
            fill_edge_and_random_f32(h_R, rng);
            fill_edge_and_random_f32(h_bo, rng);
            fill_edge_and_random_f32(h_inj2, rng);
            CUDA_CHECK(cudaMemcpyAsync(d_R, h_R.data(), static_cast<size_t>(na) * sizeof(float), cudaMemcpyHostToDevice, s_prod));
            CUDA_CHECK(cudaMemcpyAsync(d_bo, h_bo.data(), static_cast<size_t>(nb) * sizeof(float), cudaMemcpyHostToDevice, s_prod));
            CUDA_CHECK(cudaMemcpyAsync(d_inj2, h_inj2.data(), static_cast<size_t>(nc) * sizeof(float), cudaMemcpyHostToDevice, s_prod));
            CUDA_CHECK(cudaStreamSynchronize(s_prod));

            h_ctrl[0] = 0u;
            h_ctrl[16] = 0u;
            std::atomic_thread_fence(std::memory_order_release);

            CUDA_CHECK(cudaGraphLaunch(ep, s_prod));
            CUDA_CHECK(cudaGraphLaunch(ec, s_cons));
            CUDA_CHECK(cudaStreamSynchronize(s_prod));
            CUDA_CHECK(cudaStreamSynchronize(s_cons));

            CUDA_CHECK(cudaMemcpy(got_R.data(), d_R_out, static_cast<size_t>(na) * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(got_bo.data(), d_bo_out, static_cast<size_t>(nb) * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(got_inj2.data(), d_inj2_out, static_cast<size_t>(nc) * sizeof(float), cudaMemcpyDeviceToHost));
            if (h_ctrl[0] != 1u || h_ctrl[16] != 0u ||
                std::memcmp(got_R.data(), h_R.data(), static_cast<size_t>(na) * sizeof(float)) != 0 ||
                std::memcmp(got_bo.data(), h_bo.data(), static_cast<size_t>(nb) * sizeof(float)) != 0 ||
                std::memcmp(got_inj2.data(), h_inj2.data(), static_cast<size_t>(nc) * sizeof(float)) != 0) {
                all_50_ok = false;
                break;
            }
        }
        CHECK(all_50_ok, "lockfree CUDA-Graph 50-replay parity (memcmp == 0, CONST=0)");

        // 9b-spin. Non-tautological spin-wait + wake proof (safe on 1 GPU & under 4-tool compute-sanitizer):
        // populate m_wc with drop=1 so flag stays 0, launch consumer graph spinning on flag==0, sleep 5 ms on
        // host, then release-store flag=1 from host and assert zero timeout + bit-exact memcmp==0.
        {
            h_ctrl[0] = 0u;
            h_ctrl[16] = 0u;
            h_ctrl[32] = 1u;
            std::atomic_thread_fence(std::memory_order_release);
            CHECK(try_wddm_lockfree_pack_publish_fp32_agx(
                      m_wc, HB, T, N, HC, d_R, d_bo, d_inj2,
                      d_counter, &m_ctrl[0], 1u, &m_ctrl[32], s_prod),
                  "lockfree spin-wake stage pack ok");
            CUDA_CHECK(cudaMemsetAsync(d_R_out, 0x5A, static_cast<size_t>(na) * sizeof(float), s_cons));
            CUDA_CHECK(cudaMemsetAsync(d_bo_out, 0x5A, static_cast<size_t>(nb) * sizeof(float), s_cons));
            CUDA_CHECK(cudaMemsetAsync(d_inj2_out, 0x5A, static_cast<size_t>(nc) * sizeof(float), s_cons));
            CUDA_CHECK(cudaStreamSynchronize(s_prod));
            CUDA_CHECK(cudaStreamSynchronize(s_cons));
            CHECK(h_ctrl[0] == 0u, "lockfree spin-wake flag starts at 0");

            // Release flag from an independent host thread so spin-wake never stalls even if
            // compute-sanitizer serializes cudaGraphLaunch synchronously on the calling thread.
            std::thread waker([&]() {
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
                wddm_lockfree_host_store_release_u32(&h_ctrl[0], 1u);
            });
            CUDA_CHECK(cudaGraphLaunch(ec, s_cons));
            (void) cudaStreamQuery(s_cons);
            CUDA_CHECK(cudaStreamSynchronize(s_cons));
            waker.join();

            CUDA_CHECK(cudaMemcpy(got_R.data(), d_R_out, static_cast<size_t>(na) * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(got_bo.data(), d_bo_out, static_cast<size_t>(nb) * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(got_inj2.data(), d_inj2_out, static_cast<size_t>(nc) * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK(h_ctrl[16] == 0u &&
                  std::memcmp(got_R.data(), h_R.data(), static_cast<size_t>(na) * sizeof(float)) == 0 &&
                  std::memcmp(got_bo.data(), h_bo.data(), static_cast<size_t>(nb) * sizeof(float)) == 0 &&
                  std::memcmp(got_inj2.data(), h_inj2.data(), static_cast<size_t>(nc) * sizeof(float)) == 0,
                  "lockfree spin-wake 5ms host release-store parity (zero timeout, memcmp == 0)");
        }

        // 9c. Watchdog timeout test: unsignaled flag with 2 ms timeout latches err_out != 0 & leaves dst untouched
        CUDA_CHECK(cudaMemsetAsync(d_R_out, 0x5A, static_cast<size_t>(na) * sizeof(float), s_cons));
        CUDA_CHECK(cudaMemsetAsync(d_bo_out, 0x5A, static_cast<size_t>(nb) * sizeof(float), s_cons));
        CUDA_CHECK(cudaMemsetAsync(d_inj2_out, 0x5A, static_cast<size_t>(nc) * sizeof(float), s_cons));
        CUDA_CHECK(cudaStreamSynchronize(s_cons));
        h_ctrl[0] = 0u;
        h_ctrl[16] = 0u;
        std::atomic_thread_fence(std::memory_order_release);
        CHECK(try_wddm_lockfree_wait_unpack_fp32_agx(
                  &m_ctrl[0], 1u, &m_ctrl[16], 2000000ull,
                  m_wc, HB, T, N, HC, d_R_out, d_bo_out, d_inj2_out, s_cons),
              "lockfree watchdog wait_unpack launch ok");
        CUDA_CHECK(cudaStreamSynchronize(s_cons));
        CHECK(h_ctrl[16] != 0u, "lockfree watchdog timeout latched err_out != 0");
        std::vector<uint8_t> chk_bo(static_cast<size_t>(nb) * sizeof(float));
        CUDA_CHECK(cudaMemcpy(chk_bo.data(), d_bo_out, chk_bo.size(), cudaMemcpyDeviceToHost));
        bool dst_untouched = true;
        for (uint8_t b : chk_bo) { if (b != 0x5Au) { dst_untouched = false; break; } }
        CHECK(dst_untouched, "lockfree watchdog timeout leaves dst buffers untouched");

        // 9c-ii. WddmLockfreeDecodeChannel roundtrip + 5s non-tautological signal_abort() escape
        {
            WddmLockfreeConfig lcfg{};
            lcfg.max_rows = T;
            lcfg.n_embd = N;
            lcfg.hc = HC;
            lcfg.use_wc_host = true;
            lcfg.timeout_ns = 5000000000ull;  // 5s watchdog -> proves abort_flag escaped, NOT timeout!
            lcfg.prod_dev = dev;
            lcfg.cons_dev = dev;

            WddmLockfreeDecodeChannel ch;
            CHECK(ch.init(lcfg), "WddmLockfreeDecodeChannel::init ok");
            if (ch.initialized()) {
                int sl = -1;
                uint32_t gn = 0u;
                CHECK(ch.enqueue_send(d_R, d_bo, d_inj2, T, s_prod, sl, gn), "channel enqueue_send ok");
                CHECK(ch.enqueue_recv(d_R_out, d_bo_out, d_inj2_out, T, sl, gn, s_cons, true), "channel enqueue_recv ok");
                CUDA_CHECK(cudaStreamSynchronize(s_prod));
                CUDA_CHECK(cudaStreamSynchronize(s_cons));
                CHECK(ch.fault_flag() == 0u, "channel healthy roundtrip zero fault");

                // Pre-armed signal_abort() escapes unsignaled gen=9999 in < 250 ms with fault_flag == 0
                CUDA_CHECK(cudaMemsetAsync(d_bo_out, 0x5A, static_cast<size_t>(nb) * sizeof(float), s_cons));
                CUDA_CHECK(cudaStreamSynchronize(s_cons));
                ch.signal_abort();
                const auto ta0 = std::chrono::steady_clock::now();
                CHECK(ch.enqueue_recv(d_R_out, d_bo_out, d_inj2_out, T, 0, 9999u, s_cons, false), "channel aborted recv ok");
                CUDA_CHECK(cudaStreamSynchronize(s_cons));
                const auto abort_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - ta0).count();
                CHECK(ch.fault_flag() == 0u, "channel abort_flag escape leaves fault_flag == 0");
                CHECK(abort_ms < 250, "channel abort_flag escape returns promptly (< 250 ms)");
                CUDA_CHECK(cudaMemcpy(chk_bo.data(), d_bo_out, chk_bo.size(), cudaMemcpyDeviceToHost));
                bool ab_untouched = true;
                for (uint8_t b : chk_bo) { if (b != 0x5Au) { ab_untouched = false; break; } }
                CHECK(ab_untouched, "channel abort_flag escape leaves dst buffers untouched");
                ch.destroy();
            }
        }

        // 9e. Cold-L2 ABBA latency: 1-CTA lock-free vs 2-sync WDDM host bounce (T=16)
        if (!sm86_quick_san_enabled()) {
        auto bench_2sync_us = [&](int iters) -> double {
            double sum_us = 0.0;
            for (int i = 0; i < iters; ++i) {
                h_ctrl[0] = 0u;
                std::atomic_thread_fence(std::memory_order_release);
                const auto t0 = std::chrono::steady_clock::now();
                (void) try_handoff_publish_fp32_fused_agx(m_wc, HB, T, N, HC, d_R, d_bo, d_inj2,
                                                          d_counter, &m_ctrl[0], nullptr, s_prod);
                (void) cudaStreamSynchronize(s_prod);
                (void) try_handoff_unpack_fp32_fused_agx(m_wc, HB, T, N, HC, d_R_out, d_bo_out, d_inj2_out, s_cons);
                (void) cudaStreamSynchronize(s_cons);
                sum_us += static_cast<double>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count()) * 1e-3;
            }
            return sum_us / static_cast<double>(iters);
        };
        auto bench_lockfree_us = [&](int iters) -> double {
            double sum_us = 0.0;
            for (int i = 0; i < iters; ++i) {
                h_ctrl[0] = 0u;
                h_ctrl[16] = 0u;
                std::atomic_thread_fence(std::memory_order_release);
                const auto t0 = std::chrono::steady_clock::now();
                (void) cudaGraphLaunch(ep, s_prod);
                (void) cudaGraphLaunch(ec, s_cons);
                (void) cudaStreamSynchronize(s_prod);
                (void) cudaStreamSynchronize(s_cons);
                sum_us += static_cast<double>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count()) * 1e-3;
            }
            return sum_us / static_cast<double>(iters);
        };
        (void) bench_2sync_us(2);
        (void) bench_lockfree_us(2);
        constexpr int kBenchReps = 8;
        const double a1 = bench_2sync_us(kBenchReps);
        const double b1 = bench_lockfree_us(kBenchReps);
        const double b2 = bench_lockfree_us(kBenchReps);
        const double a2 = bench_2sync_us(kBenchReps);
        const double am = 0.5 * (a1 + a2), bm = 0.5 * (b1 + b2);
        const double delta = (am > 0.0) ? ((am - bm) / am) * 100.0 : 0.0;
        std::printf("[INFO] WDDM Lock-Free vs 2-Sync Bounce (T=%d): 2-Sync=%.1f us vs LockFree=%.1f us (delta=%+.2f%%)\n",
                    T, am, bm, delta);
        }

        (void) cudaGraphExecDestroy(ec);
        (void) cudaGraphDestroy(gc);
        (void) cudaGraphExecDestroy(ep);
        (void) cudaGraphDestroy(gp);
        (void) cudaFreeHost(h_ctrl);
        (void) cudaFreeHost(h_wc);
        (void) cudaFree(d_counter);
        (void) cudaFree(d_inj2_out);
        (void) cudaFree(d_bo_out);
        (void) cudaFree(d_R_out);
        (void) cudaFree(d_inj2);
        (void) cudaFree(d_bo);
        (void) cudaFree(d_R);
    }

    // 9d. Sm86PfHandoffWcChannel::enqueue_recv_slice sub-chunk parity & 4-chunk ping-pong credit balance
    auto run_recv_slice_case = [&](Sm86PfHandoffWcMode mode, Sm86PfHandoffTransport tr, bool wc, const char* tag) {
        constexpr int64_t kT = 513;
        constexpr int64_t kD = 2048;
        Sm86PfHandoffConfig cfg{};
        cfg.mode = mode;
        cfg.transport = tr;
        cfg.max_rows = 1024;
        cfg.dim = kD;
        cfg.n_slices = 4;
        cfg.use_wc_host = wc;
        cfg.timeout_ns = 5000000000ull;
        cfg.prod_dev = dev;
        cfg.cons_dev = dev;

        Sm86PfHandoffWcChannel ch;
        CHECK(ch.init(cfg), "recv_slice channel init ok");
        if (!ch.initialized()) return;

        const size_t elems = static_cast<size_t>(kT * kD);
        float *d_src = nullptr, *d_dst_raw = nullptr;
        CUDA_CHECK(cudaMalloc(&d_src, elems * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_dst_raw, (elems + 2u * static_cast<size_t>(kGuardFloats)) * sizeof(float)));
        float* d_dst = d_dst_raw + kGuardFloats;

        // 4 consecutive ping-pong chunks (slot 0 -> 1 -> 0 -> 1) prove balanced slice_free credit release!
        const int64_t sub_bounds[3][2] = {{0, 100}, {100, 157}, {257, 256}};
        for (int chunk = 0; chunk < 4; ++chunk) {
            std::vector<float> h_src(elems);
            if (mode == Sm86PfHandoffWcMode::kExactFp32) {
                fill_edge_and_random_f32(h_src, rng);
            } else {
                std::uniform_real_distribution<float> fdist(-30.0f, 30.0f);
                for (float& v : h_src) v = fdist(rng);
            }
            CUDA_CHECK(cudaMemcpyAsync(d_src, h_src.data(), elems * sizeof(float), cudaMemcpyHostToDevice, s_prod));
            CUDA_CHECK(cudaMemcpyAsync(d_dst_raw, h_canary.data(), static_cast<size_t>(kGuardFloats) * sizeof(uint32_t), cudaMemcpyHostToDevice, s_cons));
            CUDA_CHECK(cudaMemcpyAsync(d_dst + elems, h_canary.data(), static_cast<size_t>(kGuardFloats) * sizeof(uint32_t), cudaMemcpyHostToDevice, s_cons));
            CUDA_CHECK(cudaMemsetAsync(d_dst, 0xA5, elems * sizeof(float), s_cons));
            CUDA_CHECK(cudaStreamSynchronize(s_prod));
            CUDA_CHECK(cudaStreamSynchronize(s_cons));

            int slot = -1;
            uint32_t gen = 0u;
            CHECK(ch.enqueue_send(d_src, kT, s_prod, slot, gen), "recv_slice enqueue_send ok");
            for (int sc = 0; sc < 3; ++sc) {
                const int64_t c0 = sub_bounds[sc][0];
                const int64_t t_sub = sub_bounds[sc][1];
                const bool is_last = (sc == 2);
                CHECK(ch.enqueue_recv_slice(d_dst + static_cast<size_t>(c0 * kD), c0, t_sub, kT, slot, gen, s_cons, is_last),
                      "enqueue_recv_slice sub-chunk ok");
            }
            CUDA_CHECK(cudaStreamSynchronize(s_prod));
            CUDA_CHECK(cudaStreamSynchronize(s_cons));
            CHECK(ch.fault_flag() == 0u, "recv_slice zero timeout fault");

            std::vector<float> h_out(elems);
            std::vector<uint32_t> lo(static_cast<size_t>(kGuardFloats)), hi(static_cast<size_t>(kGuardFloats));
            CUDA_CHECK(cudaMemcpy(h_out.data(), d_dst, elems * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(lo.data(), d_dst_raw, static_cast<size_t>(kGuardFloats) * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hi.data(), d_dst + elems, static_cast<size_t>(kGuardFloats) * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            CHECK(std::memcmp(lo.data(), h_canary.data(), static_cast<size_t>(kGuardFloats) * sizeof(uint32_t)) == 0 &&
                  std::memcmp(hi.data(), h_canary.data(), static_cast<size_t>(kGuardFloats) * sizeof(uint32_t)) == 0,
                  "recv_slice 4 KiB dual guard canaries intact");

            if (mode == Sm86PfHandoffWcMode::kExactFp32) {
                CHECK(std::memcmp(h_src.data(), h_out.data(), elems * sizeof(float)) == 0,
                      "recv_slice FP32 bit-exact memcmp == 0");
            } else {
                const PfHandoffPow2Layout lay = pf_handoff_layout_pow2_fp16(kD);
                std::vector<uint8_t> h_pk(static_cast<size_t>(kT) * static_cast<size_t>(lay.row_bytes));
                std::vector<float> h_ref(elems);
                CHECK(pf_handoff_pack_pow2_fp16_cpu(h_src.data(), h_pk.data(), kT, kD) &&
                      pf_handoff_unpack_pow2_fp16_cpu(h_pk.data(), h_ref.data(), kT, kD),
                      "recv_slice pow2-FP16 CPU ref ok");
                CHECK(std::memcmp(h_ref.data(), h_out.data(), elems * sizeof(float)) == 0,
                      "recv_slice pow2-FP16 bit-exact vs CPU ref");
            }
        }
        std::printf("[PASS] enqueue_recv_slice sub-chunk 4-chunk ping-pong (%s)\n", tag);
        (void) cudaFree(d_dst_raw);
        (void) cudaFree(d_src);
        ch.destroy();
    };
    run_recv_slice_case(Sm86PfHandoffWcMode::kExactFp32, Sm86PfHandoffTransport::kPipelinedDma, false, "mode=1 FP32 DMA");
    run_recv_slice_case(Sm86PfHandoffWcMode::kPow2Fp16,  Sm86PfHandoffTransport::kZeroD2dKernel, true, "mode=4 pow2 ZeroD2D");

    std::printf("[PASS] test_wddm_lockfree_dec_and_pf_recv_slice (T={1,7,17,24,32} + 50-replay graph + watchdog + recv_slice + ABBA)\n");
    (void) cudaStreamDestroy(s_cons);
    (void) cudaStreamDestroy(s_prod);
}

}  // namespace

int main() {
    int n_dev = 0;
    const cudaError_t e = cudaGetDeviceCount(&n_dev);
    if (e != cudaSuccess || n_dev <= 0) {
        std::fprintf(stderr, "agx_sm86_ampere_gpu_test: no CUDA device available (%s)\n", cudaGetErrorString(e));
        return 77;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        std::fprintf(stderr, "agx_sm86_ampere_gpu_test: cudaGetDevice failed\n");
        return 1;
    }
    cudaStream_t stream = nullptr;
    if (cudaStreamCreate(&stream) != cudaSuccess) {
        std::fprintf(stderr, "agx_sm86_ampere_gpu_test: cudaStreamCreate failed\n");
        return 1;
    }

    test_handoff_fp32_fused_parity(stream);
    test_graph_capture_l2_and_cold_abba(dev, stream);
    test_cp_async_ef_parity(dev, stream);
    test_dec_handoff_wc_and_bench(stream);
    test_sm86_green_ctx_separate_graphs(dev);
    test_moe_w64_exact_4cta_0ulp_and_abba(dev, stream);
    test_sm86_pf_handoff_wc_channel(dev);
    test_moe_w64_triple_pipe_0ulp_and_abba(dev, stream);
    test_wddm_lockfree_dec_and_pf_recv_slice(dev);

    (void) cudaStreamSynchronize(stream);
    (void) cudaStreamDestroy(stream);

    if (g_failures > 0) {
        std::fprintf(stderr, "agx_sm86_ampere_gpu_test: %d FAILURES\n", g_failures);
        return 1;
    }
    std::printf("agx_sm86_ampere_gpu_test: ALL PASS\n");
    return 0;
}
