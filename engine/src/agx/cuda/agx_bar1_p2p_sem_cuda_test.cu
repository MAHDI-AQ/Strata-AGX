// src/agx/cuda/agx_bar1_p2p_sem_cuda_test.cu - Standalone GPU Parity, CUDA-Graph Capture/Replay,
// Anti-Xid Abort/Watchdog Safety & Microbench Gate for Native BAR1-P2P Direct-Store + Device-Memory
// Release/Acquire Semaphores (`STRATA_PF_P2P_DIRECT=1|2` & upgraded 128-bit/1-fence Pow2-FP16 handoff).
//
// Runs strictly on a single GPU (<= 1.0 GiB VRAM) using independent non-blocking CUDA streams to
// verify all producer/consumer PTX paths, Anti-Xid abort/timeout safety, dual canaries, and benchmarks.

#include "strata/agx/bar1_p2p_sem.hpp"
#include "strata/agx/cuda_dispatch.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace strata::agx::cuda {
bool try_bar1_p2p_push_fp32_publish_agx(const float* src_fp32, float* peer_dst_fp32,
                                        int64_t n_elems, uint32_t* local_cta_ctr,
                                        uint32_t* peer_ready_sem, uint32_t gen,
                                        const uint32_t* d_abort, void* stream) noexcept;
bool try_bar1_p2p_wait_copy_fp32_agx(const uint32_t* local_ready_sem, uint32_t target_gen,
                                     const float* local_src_fp32, float* dst_fp32,
                                     int64_t n_elems, uint32_t* local_cta_ctr,
                                     uint32_t* prev_free_sem, uint32_t free_gen,
                                     const uint32_t* d_abort, uint32_t* d_fault,
                                     uint64_t timeout_ns, void* stream) noexcept;
}  // namespace strata::agx::cuda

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
#include <vector>

namespace {

using namespace strata::agx;
using namespace strata::agx::cuda;

#define CK(expr)                                                                                       \
    do {                                                                                               \
        cudaError_t _e = (expr);                                                                       \
        if (_e != cudaSuccess) {                                                                       \
            std::fprintf(stderr, "FAIL CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
            std::exit(1);                                                                              \
        }                                                                                              \
    } while (0)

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
        for (size_t i = 0; i < pad_bytes; ++i) pat[i] = static_cast<uint8_t>((i & 1) ? 0xCEu : 0xFAu);
        CK(cudaMemcpy(raw, pat.data(), pad_bytes, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(raw + pad_bytes + data_bytes, pat.data(), pad_bytes, cudaMemcpyHostToDevice));
    }

    bool check_canaries(const char* tag) const {
        const size_t data_bytes = count * sizeof(T);
        std::vector<uint8_t> exp(pad_bytes), lo(pad_bytes), hi(pad_bytes);
        for (size_t i = 0; i < pad_bytes; ++i) exp[i] = static_cast<uint8_t>((i & 1) ? 0xCEu : 0xFAu);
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
    void free_buf() {
        if (raw) { (void) cudaFree(raw); raw = nullptr; ptr = nullptr; count = 0; }
    }
    ~GuardedBuf() { free_buf(); }
};

uint16_t host_f32_to_bf16_rn(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    const uint32_t bias = ((u >> 16) & 1u) + 0x7fffu;
    return static_cast<uint16_t>((u + bias) >> 16);
}

float host_bf16_to_f32(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

__global__ void simulated_compute_kernel(float* __restrict__ buf, int64_t n, int iters) {
    const int64_t gid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = gid; i < n; i += stride) {
        float v = buf[i];
        for (int k = 0; k < iters; ++k) v = fmaf(v, 1.00001f, 0.00001f);
        buf[i] = v;
    }
}

// Test (a): Bit-exact BF16 pack-push (mode=1 & mode=2) + release/acquire semaphores + unpack + reverse free credit + dual canaries.
bool test_bf16_direct_push_and_semaphores(cudaStream_t prod_s, cudaStream_t cons_s) {
    constexpr int64_t kT = 513;  // Odd tail row count!
    constexpr int64_t kD = 8192;
    constexpr int64_t kN = kT * kD;  // ~8.4 MiB BF16, ~16.8 MiB FP32

    std::mt19937 rng(20260701u);
    std::normal_distribution<float> nd(0.0f, 3.5f);
    std::vector<float> h_src(static_cast<size_t>(kN));
    std::vector<uint32_t> h_exp_bits(static_cast<size_t>(kN));
    for (size_t i = 0; i < h_src.size(); ++i) {
        h_src[i] = nd(rng);
        const float r = host_bf16_to_f32(host_f32_to_bf16_rn(h_src[i]));
        std::memcpy(&h_exp_bits[i], &r, 4);
    }

    GuardedBuf<float> d_src, d_dst1, d_dst2;
    GuardedBuf<uint16_t> d_bf16_out, d_bf16_in;
    GuardedBuf<uint32_t> d_ready_sem, d_free_sem, d_prod_ctr, d_cons_ctr;
    d_src.alloc(kN); d_src.upload(h_src);
    d_dst1.alloc(kN);
    d_dst2.alloc(kN);
    d_bf16_out.alloc(kN);
    d_bf16_in.alloc(kN);
    d_ready_sem.alloc(1); d_ready_sem.upload({0u});
    d_free_sem.alloc(1);  d_free_sem.upload({0u});
    d_prod_ctr.alloc(1);  d_prod_ctr.upload({0u});
    d_cons_ctr.alloc(1);  d_cons_ctr.upload({0u});

    Bar1P2pHostCtrl* h_ctrl = nullptr;
    Bar1P2pHostCtrl* d_ctrl = nullptr;
    CK(cudaHostAlloc(&h_ctrl, sizeof(Bar1P2pHostCtrl), cudaHostAllocMapped | cudaHostAllocPortable));
    CK(cudaHostGetDevicePointer(&d_ctrl, h_ctrl, 0));
    std::memset(h_ctrl, 0, sizeof(Bar1P2pHostCtrl));
    const uint32_t* d_abort = const_cast<const uint32_t*>(&d_ctrl->abort_flag);
    uint32_t* d_fault = const_cast<uint32_t*>(&d_ctrl->fault_flag);
    const uint64_t timeout_ns = bar1_p2p_timeout_ms_to_ns(2000);

    // Mode 1: pack -> push+publish(gen=1) -> wait(gen=1)+unpack+signal_free(gen=1)
    bool ok = true;
    ok &= try_handoff_pack_bf16(d_src.ptr, d_bf16_out.ptr, kN, prod_s);
    ok &= try_bar1_p2p_push_bf16_publish_agx(d_bf16_out.ptr, d_bf16_in.ptr, kN, d_prod_ctr.ptr, d_ready_sem.ptr, 1u, d_abort, prod_s);
    ok &= try_bar1_p2p_wait_unpack_bf16_agx(d_ready_sem.ptr, 1u, d_bf16_in.ptr, d_dst1.ptr, kN, d_cons_ctr.ptr, d_free_sem.ptr, 1u, d_abort, d_fault, timeout_ns, cons_s);

    // Mode 2 (Zero-Copy): producer waits on reverse free_sem >= 1 -> direct FP32->BF16 pack-push+publish(gen=2) -> wait(gen=2)+unpack+signal_free(gen=2)
    ok &= try_bar1_p2p_sem_wait_agx(d_free_sem.ptr, 1u, d_abort, d_fault, timeout_ns, prod_s);
    ok &= try_bar1_p2p_pack_push_bf16_direct_agx(d_src.ptr, d_bf16_in.ptr, kN, d_prod_ctr.ptr, d_ready_sem.ptr, 2u, d_abort, prod_s);
    ok &= try_bar1_p2p_wait_unpack_bf16_agx(d_ready_sem.ptr, 2u, d_bf16_in.ptr, d_dst2.ptr, kN, d_cons_ctr.ptr, d_free_sem.ptr, 2u, d_abort, d_fault, timeout_ns, cons_s);

    CK(cudaStreamSynchronize(prod_s));
    CK(cudaStreamSynchronize(cons_s));

    std::vector<float> got1, got2;
    std::vector<uint32_t> ready_end, free_end;
    d_dst1.download(got1);
    d_dst2.download(got2);
    d_ready_sem.download(ready_end);
    d_free_sem.download(free_end);

    size_t bit_diffs1 = 0, bit_diffs2 = 0;
    for (size_t i = 0; i < got1.size(); ++i) {
        uint32_t b1 = 0, b2 = 0;
        std::memcpy(&b1, &got1[i], 4);
        std::memcpy(&b2, &got2[i], 4);
        if (b1 != h_exp_bits[i]) ++bit_diffs1;
        if (b2 != h_exp_bits[i]) ++bit_diffs2;
    }

    const bool can_ok = d_src.check_canaries("src") && d_dst1.check_canaries("dst1") &&
                        d_dst2.check_canaries("dst2") && d_bf16_out.check_canaries("bf16_out") &&
                        d_bf16_in.check_canaries("bf16_in") && d_ready_sem.check_canaries("ready_sem") &&
                        d_free_sem.check_canaries("free_sem") && d_prod_ctr.check_canaries("prod_ctr") &&
                        d_cons_ctr.check_canaries("cons_ctr");
    const bool pass = ok && can_ok && (bit_diffs1 == 0) && (bit_diffs2 == 0) &&
                      (ready_end[0] == 2u) && (free_end[0] == 2u) && (h_ctrl->fault_flag == 0u);
    std::printf("[Test A: BAR1-P2P BF16 Mode=1 & Mode=2 Zero-Copy Parity + Reverse Credit] diffs1=%zu diffs2=%zu ready=%u free=%u fault=%u can=%d -> %s\n",
                bit_diffs1, bit_diffs2, ready_end[0], free_end[0], static_cast<unsigned>(h_ctrl->fault_flag),
                int(can_ok), pass ? "PASS" : "FAIL");
    CK(cudaFreeHost(h_ctrl));
    return pass;
}

// Test (a2): Pow2-FP16 Prefill BAR1-P2P Mode=1 (pack -> push -> wait+unpack) & Mode=2 (zero-copy direct
// pack-push -> wait+unpack) bit-exactness vs CPU reference, odd-tail D=4099, extreme dynamic range, AND
// concurrent multi-stream split-counter (`d_push_ctr` || `d_unpack_ctr`) stress test.
bool test_pow2_fp16_prefill_bar1_p2p_and_split_ctrs(cudaStream_t prod_s, cudaStream_t p2p_s, cudaStream_t cons_s) {
    struct Case {
        int64_t T;
        int64_t D;
        const char* label;
    };
    const Case cases[] = {
        {513, 8192, "odd-T=513 D=8192 (4x2048 fast_2048 16B BAR1)"},
        {37,  4099, "odd-tail T=37 D=4099 (non-mult-4/2048)"},
        {17,  1024, "T=17 D=1024 (can_vec8 16B BAR1)"},
    };

    Bar1P2pHostCtrl* h_ctrl = nullptr;
    Bar1P2pHostCtrl* d_ctrl = nullptr;
    CK(cudaHostAlloc(&h_ctrl, sizeof(Bar1P2pHostCtrl), cudaHostAllocMapped | cudaHostAllocPortable));
    CK(cudaHostGetDevicePointer(&d_ctrl, h_ctrl, 0));
    std::memset(h_ctrl, 0, sizeof(Bar1P2pHostCtrl));
    const uint32_t* d_abort = const_cast<const uint32_t*>(&d_ctrl->abort_flag);
    uint32_t* d_fault = const_cast<uint32_t*>(&d_ctrl->fault_flag);
    const uint64_t timeout_ns = bar1_p2p_timeout_ms_to_ns(2000);

    bool all_ok = true;
    for (const auto& tc : cases) {
        const PfHandoffPow2Layout lay = pf_handoff_layout_pow2_fp16(tc.D);
        const size_t n_elems = static_cast<size_t>(tc.T) * static_cast<size_t>(tc.D);
        const size_t total_bytes = static_cast<size_t>(tc.T) * static_cast<size_t>(lay.row_bytes);

        std::mt19937 rng(20260705u + static_cast<uint32_t>(tc.D));
        std::uniform_real_distribution<float> ud(-1.0f, 1.0f);
        const float stream_scales[4] = {1.0e-28f, 3.5f, 95000.0f, 1.0e34f};
        std::vector<float> h_src(n_elems);
        for (int64_t t = 0; t < tc.T; ++t) {
            for (int64_t c = 0; c < tc.D; ++c) {
                const int64_t g = c / lay.group_dim;
                const float mag = stream_scales[(g + t) & 3];
                h_src[static_cast<size_t>(t * tc.D + c)] = ud(rng) * mag;
            }
        }
        std::vector<uint8_t> h_pack_ref(total_bytes, 0u);
        std::vector<float> h_exp(n_elems, 0.0f);
        if (!pf_handoff_pack_pow2_fp16_cpu(h_src.data(), h_pack_ref.data(), tc.T, tc.D) ||
            !pf_handoff_unpack_pow2_fp16_cpu(h_pack_ref.data(), h_exp.data(), tc.T, tc.D)) {
            std::fprintf(stderr, "FAIL CPU ref [%s]\n", tc.label);
            all_ok = false;
            continue;
        }

        GuardedBuf<float> d_src, d_dst1, d_dst2;
        GuardedBuf<uint8_t> d_out, d_in;
        GuardedBuf<uint32_t> d_ready_sem, d_free_sem, d_push_ctr, d_unpack_ctr;
        d_src.alloc(n_elems); d_src.upload(h_src);
        d_dst1.alloc(n_elems);
        d_dst2.alloc(n_elems);
        d_out.alloc(total_bytes);
        d_in.alloc(total_bytes);
        d_ready_sem.alloc(1);  d_ready_sem.upload({0u});
        d_free_sem.alloc(1);   d_free_sem.upload({0u});
        d_push_ctr.alloc(1);   d_push_ctr.upload({0u});
        d_unpack_ctr.alloc(1); d_unpack_ctr.upload({0u});

        cudaEvent_t pack_ev = nullptr;
        CK(cudaEventCreateWithFlags(&pack_ev, cudaEventDisableTiming));

        // Mode 1 (STRATA_PF_P2P_DIRECT=1 default pow2-FP16): pack on prod_s -> push+publish(total_bytes/2) on p2p_s -> wait+unpack+signal_free on cons_s
        bool ok = true;
        ok &= try_handoff_pack_pow2_fp16_prefill(d_src.ptr, d_out.ptr, tc.T, tc.D, prod_s);
        CK(cudaEventRecord(pack_ev, prod_s));
        CK(cudaStreamWaitEvent(p2p_s, pack_ev, 0));
        ok &= try_bar1_p2p_push_bf16_publish_agx(
            reinterpret_cast<const uint16_t*>(d_out.ptr),
            reinterpret_cast<uint16_t*>(d_in.ptr),
            static_cast<int64_t>(total_bytes / sizeof(uint16_t)),
            d_push_ctr.ptr, d_ready_sem.ptr, 1u, d_abort, p2p_s);
        ok &= try_bar1_p2p_wait_unpack_pow2_fp16_prefill_agx(
            d_ready_sem.ptr, 1u, d_in.ptr, d_dst1.ptr, tc.T, tc.D,
            d_unpack_ctr.ptr, d_free_sem.ptr, 1u, d_abort, d_fault, timeout_ns, cons_s);

        // Mode 2 (STRATA_PF_P2P_DIRECT=2 default pow2-FP16): wait(free>=1) -> direct pack-push+publish(gen=2) -> wait+unpack+signal_free(gen=2)
        ok &= try_bar1_p2p_sem_wait_agx(d_free_sem.ptr, 1u, d_abort, d_fault, timeout_ns, prod_s);
        ok &= try_bar1_p2p_pack_push_pow2_fp16_prefill_direct_agx(
            d_src.ptr, d_in.ptr, tc.T, tc.D,
            d_push_ctr.ptr, d_ready_sem.ptr, 2u, d_abort, prod_s);
        ok &= try_bar1_p2p_wait_unpack_pow2_fp16_prefill_agx(
            d_ready_sem.ptr, 2u, d_in.ptr, d_dst2.ptr, tc.T, tc.D,
            d_unpack_ctr.ptr, d_free_sem.ptr, 2u, d_abort, d_fault, timeout_ns, cons_s);

        CK(cudaStreamSynchronize(prod_s));
        CK(cudaStreamSynchronize(p2p_s));
        CK(cudaStreamSynchronize(cons_s));
        CK(cudaEventDestroy(pack_ev));

        std::vector<float> got1, got2;
        std::vector<uint32_t> ready_end, free_end, push_ctr_end, unpack_ctr_end;
        d_dst1.download(got1);
        d_dst2.download(got2);
        d_ready_sem.download(ready_end);
        d_free_sem.download(free_end);
        d_push_ctr.download(push_ctr_end);
        d_unpack_ctr.download(unpack_ctr_end);

        size_t diffs1 = 0, diffs2 = 0;
        for (size_t i = 0; i < n_elems; ++i) {
            uint32_t b1 = 0, b2 = 0, be = 0;
            std::memcpy(&b1, &got1[i], 4);
            std::memcpy(&b2, &got2[i], 4);
            std::memcpy(&be, &h_exp[i], 4);
            if (b1 != be) ++diffs1;
            if (b2 != be) ++diffs2;
        }
        const bool can_ok = d_src.check_canaries("p2_src") && d_dst1.check_canaries("p2_dst1") &&
                            d_dst2.check_canaries("p2_dst2") && d_out.check_canaries("p2_out") &&
                            d_in.check_canaries("p2_in") && d_ready_sem.check_canaries("p2_ready") &&
                            d_free_sem.check_canaries("p2_free") && d_push_ctr.check_canaries("p2_push_ctr") &&
                            d_unpack_ctr.check_canaries("p2_unpack_ctr");
        const bool pass = ok && can_ok && (diffs1 == 0) && (diffs2 == 0) &&
                          (ready_end[0] == 2u) && (free_end[0] == 2u) &&
                          (push_ctr_end[0] == 0u) && (unpack_ctr_end[0] == 0u) &&
                          (h_ctrl->fault_flag == 0u);
        std::printf("[Test A2: Pow2-FP16 BAR1-P2P Mode=1&2 (%s)] diffs=(%zu,%zu) ready=%u free=%u ctrs=(%u,%u) can=%d -> %s\n",
                    tc.label, diffs1, diffs2, ready_end[0], free_end[0],
                    push_ctr_end[0], unpack_ctr_end[0], int(can_ok), pass ? "PASS" : "FAIL");
        all_ok &= pass;
    }

    // Concurrent intermediate-stage split-counter stress (simulating Stage 1/2 running outgoing p2p_push
    // on p2p_s using d_push_ctr AT THE SAME TIME as incoming unpack_signal_free on cons_s using d_unpack_ctr).
    {
        constexpr int64_t kT = 256;
        constexpr int64_t kD = 8192;
        const PfHandoffPow2Layout lay = pf_handoff_layout_pow2_fp16(kD);
        const size_t total_bytes = static_cast<size_t>(kT) * static_cast<size_t>(lay.row_bytes);

        GuardedBuf<uint8_t> d_in_prev, d_out_self, d_in_next;
        GuardedBuf<float> d_dst_self;
        GuardedBuf<uint32_t> d_ready_self, d_ready_next, d_free_prev, d_push_ctr, d_unpack_ctr;
        d_in_prev.alloc(total_bytes);
        d_out_self.alloc(total_bytes);
        d_in_next.alloc(total_bytes);
        d_dst_self.alloc(static_cast<size_t>(kT * kD));
        CK(cudaMemset(d_in_prev.ptr, 0, total_bytes));
        CK(cudaMemset(d_out_self.ptr, 0, total_bytes));
        d_ready_self.alloc(1); d_ready_self.upload({64u});
        d_ready_next.alloc(1); d_ready_next.upload({0u});
        d_free_prev.alloc(1);  d_free_prev.upload({0u});
        d_push_ctr.alloc(1);   d_push_ctr.upload({0u});
        d_unpack_ctr.alloc(1); d_unpack_ctr.upload({0u});

        bool stress_ok = true;
        for (uint32_t iter = 1u; iter <= 32u; ++iter) {
            // Concurrent launches on p2p_s (outgoing push, 128 CTAs) and cons_s (incoming unpack, 128 CTAs).
            stress_ok &= try_bar1_p2p_push_bf16_publish_agx(
                reinterpret_cast<const uint16_t*>(d_out_self.ptr),
                reinterpret_cast<uint16_t*>(d_in_next.ptr),
                static_cast<int64_t>(total_bytes / sizeof(uint16_t)),
                d_push_ctr.ptr, d_ready_next.ptr, iter, d_abort, p2p_s);
            stress_ok &= try_bar1_p2p_wait_unpack_pow2_fp16_prefill_agx(
                d_ready_self.ptr, iter, d_in_prev.ptr, d_dst_self.ptr, kT, kD,
                d_unpack_ctr.ptr, d_free_prev.ptr, iter, d_abort, d_fault, timeout_ns, cons_s);
        }
        CK(cudaStreamSynchronize(p2p_s));
        CK(cudaStreamSynchronize(cons_s));

        std::vector<uint32_t> rn, fp, pc, uc;
        d_ready_next.download(rn);
        d_free_prev.download(fp);
        d_push_ctr.download(pc);
        d_unpack_ctr.download(uc);
        const bool pass = stress_ok && (rn[0] == 32u) && (fp[0] == 32u) &&
                          (pc[0] == 0u) && (uc[0] == 0u) && (h_ctrl->fault_flag == 0u);
        std::printf("[Test A3: Concurrent Split-Counter Stress (32x 128-CTA p2p_s || cons_s)] ready_next=%u free_prev=%u ctrs=(%u,%u) -> %s\n",
                    rn[0], fp[0], pc[0], uc[0], pass ? "PASS" : "FAIL");
        all_ok &= pass;
    }

    CK(cudaFreeHost(h_ctrl));
    return all_ok;
}

// Test (a4): 0-ULP Exact FP32 BAR1-P2P direct push (Mode=1 async & Mode=2 zero-copy) +
// wait/copy/signal-free (`memcmp == 0` bit-exact across odd T=513 D=8192, T=37 D=4099, unaligned sub-slice,
// edge IEEE-754 bit patterns including -0/subnormals/Inf/NaN payloads, dual canaries, 32x concurrent
// 128-CTA split-counter stress, and fast Anti-Xid abort escape).
bool test_fp32_0ulp_bar1_p2p_direct_and_stress(cudaStream_t prod_s, cudaStream_t p2p_s, cudaStream_t cons_s) {
    struct Case {
        int64_t T;
        int64_t D;
        int64_t slice_c0;  // optional non-zero sub-slice offset to test unaligned fallback too
        const char* label;
    };
    const Case cases[] = {
        {513, 8192, 0, "odd-T=513 D=8192 (16B STG.E.128.CS)"},
        {37,  4099, 0, "odd-tail T=37 D=4099 (n%4=3 tail)"},
        {17,  4099, 1, "unaligned sub-slice c0=1 T=16 D=4099"},
    };

    Bar1P2pHostCtrl* h_ctrl = nullptr;
    Bar1P2pHostCtrl* d_ctrl = nullptr;
    CK(cudaHostAlloc(&h_ctrl, sizeof(Bar1P2pHostCtrl), cudaHostAllocMapped | cudaHostAllocPortable));
    CK(cudaHostGetDevicePointer(&d_ctrl, h_ctrl, 0));
    std::memset(h_ctrl, 0, sizeof(Bar1P2pHostCtrl));
    const uint32_t* d_abort = const_cast<const uint32_t*>(&d_ctrl->abort_flag);
    uint32_t* d_fault = const_cast<uint32_t*>(&d_ctrl->fault_flag);
    const uint64_t timeout_ns = bar1_p2p_timeout_ms_to_ns(2000);

    bool all_ok = true;
    for (const auto& tc : cases) {
        const size_t n_total = static_cast<size_t>(tc.T) * static_cast<size_t>(tc.D);
        const size_t slice_off = static_cast<size_t>(tc.slice_c0) * static_cast<size_t>(tc.D);
        const size_t slice_n = n_total - slice_off;

        std::mt19937 rng(20261226u + static_cast<uint32_t>(tc.D) + static_cast<uint32_t>(tc.slice_c0));
        std::vector<float> h_src(n_total);
        for (size_t i = 0; i < n_total; ++i) {
            uint32_t bits = rng();
            std::memcpy(&h_src[i], &bits, sizeof(uint32_t));
        }
        // Inject tricky IEEE-754 bit patterns to verify strict bitwise memcmp == 0 (never canonicalized/flushed).
        const uint32_t edge_bits[] = {
            0x00000000u, 0x80000000u, 0x00000001u, 0x007FFFFFu,
            0x80000001u, 0x7F800000u, 0xFF800000u, 0x7FC01234u, 0xFFC0ABCDu,
        };
        for (size_t k = 0; k < sizeof(edge_bits) / sizeof(edge_bits[0]) && (slice_off + k) < n_total; ++k) {
            std::memcpy(&h_src[slice_off + k], &edge_bits[k], sizeof(uint32_t));
            std::memcpy(&h_src[n_total - 1u - k], &edge_bits[k], sizeof(uint32_t));
        }

        GuardedBuf<float> d_src, d_out, d_in, d_dst1, d_dst2;
        GuardedBuf<uint32_t> d_ready_sem, d_free_sem, d_push_ctr, d_unpack_ctr;
        d_src.alloc(n_total);  d_src.upload(h_src);
        d_out.alloc(n_total);
        d_in.alloc(n_total);
        d_dst1.alloc(slice_n);
        d_dst2.alloc(slice_n);
        d_ready_sem.alloc(1);  d_ready_sem.upload({0u});
        d_free_sem.alloc(1);   d_free_sem.upload({0u});
        d_push_ctr.alloc(1);   d_push_ctr.upload({0u});
        d_unpack_ctr.alloc(1); d_unpack_ctr.upload({0u});

        cudaEvent_t pack_ev = nullptr;
        CK(cudaEventCreateWithFlags(&pack_ev, cudaEventDisableTiming));

        // Mode 1 (STRATA_PF_P2P_DIRECT=1, 0-ULP FP32): local D2D -> async p2p_s push+publish -> cons_s wait+copy+free
        bool ok = true;
        CK(cudaMemcpyAsync(d_out.ptr, d_src.ptr, n_total * sizeof(float), cudaMemcpyDeviceToDevice, prod_s));
        CK(cudaEventRecord(pack_ev, prod_s));
        CK(cudaStreamWaitEvent(p2p_s, pack_ev, 0));
        ok &= try_bar1_p2p_push_fp32_publish_agx(
            d_out.ptr, d_in.ptr, static_cast<int64_t>(n_total),
            d_push_ctr.ptr, d_ready_sem.ptr, 1u, d_abort, p2p_s);
        ok &= try_bar1_p2p_wait_copy_fp32_agx(
            d_ready_sem.ptr, 1u, d_in.ptr + slice_off, d_dst1.ptr, static_cast<int64_t>(slice_n),
            d_unpack_ctr.ptr, d_free_sem.ptr, 1u, d_abort, d_fault, timeout_ns, cons_s);

        // Mode 2 (STRATA_PF_P2P_DIRECT=2, 0-ULP FP32 zero-copy): wait(free>=1) -> direct push from d_src -> wait+copy+free
        ok &= try_bar1_p2p_sem_wait_agx(d_free_sem.ptr, 1u, d_abort, d_fault, timeout_ns, prod_s);
        ok &= try_bar1_p2p_push_fp32_publish_agx(
            d_src.ptr + slice_off, d_in.ptr + slice_off, static_cast<int64_t>(slice_n),
            d_push_ctr.ptr, d_ready_sem.ptr, 2u, d_abort, prod_s);
        ok &= try_bar1_p2p_wait_copy_fp32_agx(
            d_ready_sem.ptr, 2u, d_in.ptr + slice_off, d_dst2.ptr, static_cast<int64_t>(slice_n),
            d_unpack_ctr.ptr, d_free_sem.ptr, 2u, d_abort, d_fault, timeout_ns, cons_s);

        CK(cudaStreamSynchronize(prod_s));
        CK(cudaStreamSynchronize(p2p_s));
        CK(cudaStreamSynchronize(cons_s));
        CK(cudaEventDestroy(pack_ev));

        std::vector<float> got1, got2;
        std::vector<uint32_t> ready_end, free_end, push_ctr_end, unpack_ctr_end;
        d_dst1.download(got1);
        d_dst2.download(got2);
        d_ready_sem.download(ready_end);
        d_free_sem.download(free_end);
        d_push_ctr.download(push_ctr_end);
        d_unpack_ctr.download(unpack_ctr_end);

        const int mc1 = std::memcmp(got1.data(), h_src.data() + slice_off, slice_n * sizeof(float));
        const int mc2 = std::memcmp(got2.data(), h_src.data() + slice_off, slice_n * sizeof(float));
        const bool can_ok = d_src.check_canaries("fp32_src") && d_out.check_canaries("fp32_out") &&
                            d_in.check_canaries("fp32_in") && d_dst1.check_canaries("fp32_dst1") &&
                            d_dst2.check_canaries("fp32_dst2") && d_ready_sem.check_canaries("fp32_ready") &&
                            d_free_sem.check_canaries("fp32_free") && d_push_ctr.check_canaries("fp32_push_ctr") &&
                            d_unpack_ctr.check_canaries("fp32_unpack_ctr");
        const bool pass = ok && can_ok && (mc1 == 0) && (mc2 == 0) &&
                          (ready_end[0] == 2u) && (free_end[0] == 2u) &&
                          (push_ctr_end[0] == 0u) && (unpack_ctr_end[0] == 0u) &&
                          (h_ctrl->fault_flag == 0u);
        std::printf("[Test A4: 0-ULP FP32 BAR1-P2P Mode=1&2 (%s)] memcmp=(%d,%d) ready=%u free=%u ctrs=(%u,%u) can=%d -> %s\n",
                    tc.label, mc1, mc2, ready_end[0], free_end[0],
                    push_ctr_end[0], unpack_ctr_end[0], int(can_ok), pass ? "PASS" : "FAIL");
        all_ok &= pass;
    }

    // 32x concurrent 128-CTA split-counter stress (p2p_s outgoing push || cons_s incoming wait+copy+free).
    {
        constexpr int64_t kT = 256;
        constexpr int64_t kD = 8192;
        constexpr size_t kN = static_cast<size_t>(kT) * static_cast<size_t>(kD);  // 8 MiB FP32 -> 128 CTAs!

        std::mt19937 rng(20261227u);
        std::vector<float> h_in_prev(kN), h_out_self(kN);
        for (size_t i = 0; i < kN; ++i) {
            uint32_t a = rng(), b = rng();
            std::memcpy(&h_in_prev[i], &a, sizeof(uint32_t));
            std::memcpy(&h_out_self[i], &b, sizeof(uint32_t));
        }

        GuardedBuf<float> d_in_prev, d_out_self, d_in_next, d_dst_self;
        GuardedBuf<uint32_t> d_ready_self, d_ready_next, d_free_prev, d_push_ctr, d_unpack_ctr;
        d_in_prev.alloc(kN);  d_in_prev.upload(h_in_prev);
        d_out_self.alloc(kN); d_out_self.upload(h_out_self);
        d_in_next.alloc(kN);
        d_dst_self.alloc(kN);
        d_ready_self.alloc(1); d_ready_self.upload({64u});
        d_ready_next.alloc(1); d_ready_next.upload({0u});
        d_free_prev.alloc(1);  d_free_prev.upload({0u});
        d_push_ctr.alloc(1);   d_push_ctr.upload({0u});
        d_unpack_ctr.alloc(1); d_unpack_ctr.upload({0u});

        bool stress_ok = true;
        for (uint32_t iter = 1u; iter <= 32u; ++iter) {
            stress_ok &= try_bar1_p2p_push_fp32_publish_agx(
                d_out_self.ptr, d_in_next.ptr, static_cast<int64_t>(kN),
                d_push_ctr.ptr, d_ready_next.ptr, iter, d_abort, p2p_s);
            stress_ok &= try_bar1_p2p_wait_copy_fp32_agx(
                d_ready_self.ptr, iter, d_in_prev.ptr, d_dst_self.ptr, static_cast<int64_t>(kN),
                d_unpack_ctr.ptr, d_free_prev.ptr, iter, d_abort, d_fault, timeout_ns, cons_s);
        }
        CK(cudaStreamSynchronize(p2p_s));
        CK(cudaStreamSynchronize(cons_s));

        std::vector<float> got_next, got_self;
        std::vector<uint32_t> rn, fp, pc, uc;
        d_in_next.download(got_next);
        d_dst_self.download(got_self);
        d_ready_next.download(rn);
        d_free_prev.download(fp);
        d_push_ctr.download(pc);
        d_unpack_ctr.download(uc);

        const int mc_next = std::memcmp(got_next.data(), h_out_self.data(), kN * sizeof(float));
        const int mc_self = std::memcmp(got_self.data(), h_in_prev.data(), kN * sizeof(float));
        const bool can_ok = d_in_prev.check_canaries("s_in_prev") && d_out_self.check_canaries("s_out_self") &&
                            d_in_next.check_canaries("s_in_next") && d_dst_self.check_canaries("s_dst_self") &&
                            d_ready_self.check_canaries("s_rself") && d_ready_next.check_canaries("s_rnext") &&
                            d_free_prev.check_canaries("s_fprev") && d_push_ctr.check_canaries("s_pctr") &&
                            d_unpack_ctr.check_canaries("s_uctr");
        const bool pass = stress_ok && can_ok && (mc_next == 0) && (mc_self == 0) &&
                          (rn[0] == 32u) && (fp[0] == 32u) &&
                          (pc[0] == 0u) && (uc[0] == 0u) && (h_ctrl->fault_flag == 0u);
        std::printf("[Test A4-Stress: 0-ULP FP32 32x 128-CTA Split-Counter (p2p_s || cons_s)] memcmp=(%d,%d) ready_next=%u free_prev=%u ctrs=(%u,%u) can=%d -> %s\n",
                    mc_next, mc_self, rn[0], fp[0], pc[0], uc[0], int(can_ok), pass ? "PASS" : "FAIL");
        all_ok &= pass;
    }

    // Anti-Xid mapped abortFlag immediate escape on wait_copy_fp32 (proves wait escapes cleanly and
    // copy_fp32_signal_free early-outs without modifying dst or signaling free_sem!).
    {
        constexpr size_t kN = 4096;
        std::vector<float> h_src(kN, 123.456f);
        std::vector<float> h_sentinel(kN, -777.25f);
        GuardedBuf<float> d_src, d_dst;
        GuardedBuf<uint32_t> d_never_ready, d_free_sem, d_unpack_ctr;
        d_src.alloc(kN);        d_src.upload(h_src);
        d_dst.alloc(kN);        d_dst.upload(h_sentinel);
        d_never_ready.alloc(1); d_never_ready.upload({0u});
        d_free_sem.alloc(1);    d_free_sem.upload({0u});
        d_unpack_ctr.alloc(1);  d_unpack_ctr.upload({0u});

        std::memset(h_ctrl, 0, sizeof(Bar1P2pHostCtrl));
        const bool launch_ok = try_bar1_p2p_wait_copy_fp32_agx(
            d_never_ready.ptr, 1u, d_src.ptr, d_dst.ptr, static_cast<int64_t>(kN),
            d_unpack_ctr.ptr, d_free_sem.ptr, 1u, d_abort, d_fault, bar1_p2p_timeout_ms_to_ns(5000), cons_s);
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        const auto t0 = std::chrono::steady_clock::now();
        h_ctrl->abort_flag = 1u;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        CK(cudaStreamSynchronize(cons_s));
        const double abort_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        std::vector<float> got_dst;
        std::vector<uint32_t> got_free;
        d_dst.download(got_dst);
        d_free_sem.download(got_free);
        const bool dst_untouched = (std::memcmp(got_dst.data(), h_sentinel.data(), kN * sizeof(float)) == 0);
        const bool can_ok = d_src.check_canaries("ab_src") && d_dst.check_canaries("ab_dst") &&
                            d_never_ready.check_canaries("ab_ready") && d_free_sem.check_canaries("ab_free") &&
                            d_unpack_ctr.check_canaries("ab_ctr");
        const bool pass = launch_ok && can_ok && dst_untouched && (got_free[0] == 0u) &&
                          (h_ctrl->fault_flag == 0u) && (abort_ms < 5.0);
        std::printf("[Test A4-Abort: 0-ULP FP32 Anti-Xid Abort Escape] exit_latency=%.4f ms dst_untouched=%d free=%u fault=%u can=%d -> %s\n",
                    abort_ms, int(dst_untouched), got_free[0], static_cast<unsigned>(h_ctrl->fault_flag),
                    int(can_ok), pass ? "PASS" : "FAIL");
        all_ok &= pass;
    }

    CK(cudaFreeHost(h_ctrl));
    return all_ok;
}

// Test (b): Upgraded 128-bit/1-fence Decode Pow2-FP16 Publish + Wait Semaphore Parity & CUDA-Graph Capture/Replay.
bool test_pow2_fp16_decode_128bit_and_graph(cudaStream_t stream) {
    constexpr int T = 16;
    constexpr int64_t N = 2048;
    constexpr int64_t HC = 4;
    const auto lay = dec_handoff_layout_pow2_fp16(N, HC);
    const int64_t hb_floats = lay.row_bytes / 4;

    std::mt19937 rng(20260702u);
    std::normal_distribution<float> nd(0.0f, 1.5f);
    std::vector<float> h_R(static_cast<size_t>(T) * HC * N), h_bo(static_cast<size_t>(T) * N), h_inj(static_cast<size_t>(T) * HC);
    for (float& v : h_R) v = nd(rng);
    for (float& v : h_bo) v = nd(rng);
    for (float& v : h_inj) v = nd(rng);
    // Include extreme magnitude streams to verify pow2 scaling with 128-bit coalesced stores!
    h_R[0] = 50000.0f;
    h_R[2048 + 7] = 1e-6f;
    h_bo[31] = -90000.0f;

    GuardedBuf<float> d_R_in, d_bo_in, d_inj_in, d_R_out, d_bo_out, d_inj_out;
    GuardedBuf<uint8_t> d_hand;
    GuardedBuf<uint32_t> d_ctr, d_flag;
    d_R_in.alloc(h_R.size());     d_R_in.upload(h_R);
    d_bo_in.alloc(h_bo.size());   d_bo_in.upload(h_bo);
    d_inj_in.alloc(h_inj.size()); d_inj_in.upload(h_inj);
    d_R_out.alloc(h_R.size());
    d_bo_out.alloc(h_bo.size());
    d_inj_out.alloc(h_inj.size());
    d_hand.alloc(static_cast<size_t>(T) * static_cast<size_t>(lay.row_bytes));
    d_ctr.alloc(1);  d_ctr.upload({0u});
    d_flag.alloc(1); d_flag.upload({0u});

    Bar1P2pHostCtrl* h_ctrl = nullptr;
    Bar1P2pHostCtrl* d_ctrl = nullptr;
    CK(cudaHostAlloc(&h_ctrl, sizeof(Bar1P2pHostCtrl), cudaHostAllocMapped | cudaHostAllocPortable));
    CK(cudaHostGetDevicePointer(&d_ctrl, h_ctrl, 0));
    std::memset(h_ctrl, 0, sizeof(Bar1P2pHostCtrl));
    const uint32_t* d_abort = const_cast<const uint32_t*>(&d_ctrl->abort_flag);
    uint32_t* d_fault = const_cast<uint32_t*>(&d_ctrl->fault_flag);

    // Capture publish(gen=7) -> wait_bar1_sem(gen=7) -> unpack inside a single CUDA Graph and replay!
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    const bool ok1 = try_handoff_publish_pow2_fp16_gen_agx(
        d_hand.ptr, hb_floats, 0, T, N, HC, d_R_in.ptr, d_bo_in.ptr, d_inj_in.ptr,
        d_ctr.ptr, d_flag.ptr, 7u, nullptr, stream);
    const bool ok2 = try_handoff_wait_bar1_sem_agx(
        d_flag.ptr, 7u, d_abort, d_fault, bar1_p2p_timeout_ms_to_ns(2000), stream);
    const bool ok3 = try_handoff_unpack_pow2_fp16_agx(
        d_hand.ptr, hb_floats, 0, T, N, HC, d_R_out.ptr, d_bo_out.ptr, d_inj_out.ptr, stream);
    CK(cudaStreamEndCapture(stream, &graph));
    CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    CK(cudaGraphLaunch(exec, stream));
    CK(cudaStreamSynchronize(stream));
    CK(cudaGraphExecDestroy(exec));
    CK(cudaGraphDestroy(graph));

    std::vector<float> got_R, got_bo, got_inj;
    std::vector<uint32_t> got_flag;
    d_R_out.download(got_R);
    d_bo_out.download(got_bo);
    d_inj_out.download(got_inj);
    d_flag.download(got_flag);

    // Compare against exact host pow2-FP16 reference (0-bit diff!) AND verify <= 5e-4 relative accuracy on normal range!
    auto host_pow2_scale = [](const float* vec, int64_t len) noexcept -> std::pair<float, float> {
        float amax = 0.0f;
        for (int64_t i = 0; i < len; ++i) amax = std::fmax(amax, std::fabs(vec[i]));
        if (!std::isfinite(amax) || amax == 0.0f || (amax >= 1.0f && amax <= 32768.0f)) return {1.0f, 1.0f};
        uint32_t u = 0;
        std::memcpy(&u, &amax, 4);
        int k = static_cast<int>((u >> 23) & 0xffu) - 127 - 14;
        k = std::max(-120, std::min(120, k));
        uint32_t us = static_cast<uint32_t>(k + 127) << 23;
        uint32_t ui = static_cast<uint32_t>(-k + 127) << 23;
        float sc = 1.0f, isc = 1.0f;
        std::memcpy(&sc, &us, 4);
        std::memcpy(&isc, &ui, 4);
        return {sc, isc};
    };
    auto host_fp16_rt = [](float x) noexcept -> float {
        __half h = __float2half_rn(x);
        return __half2float(h);
    };

    size_t r_bit_diffs = 0, bo_bit_diffs = 0;
    double max_rel_R = 0.0, max_rel_bo = 0.0, max_abs_inj = 0.0;
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < HC; ++c) {
            const float* src_v = &h_R[(static_cast<size_t>(t) * HC + c) * N];
            const float* got_v = &got_R[(static_cast<size_t>(t) * HC + c) * N];
            const auto [sc, isc] = host_pow2_scale(src_v, N);
            for (int64_t d = 0; d < N; ++d) {
                const float exp_v = host_fp16_rt(src_v[d] * isc) * sc;
                uint32_t bg = 0, be = 0;
                std::memcpy(&bg, &got_v[d], 4);
                std::memcpy(&be, &exp_v, 4);
                if (bg != be) ++r_bit_diffs;
                if (std::fabs(src_v[d]) >= sc * 1e-3f) {
                    max_rel_R = std::max(max_rel_R, std::fabs(double(got_v[d]) - double(src_v[d])) / std::fabs(double(src_v[d])));
                }
            }
        }
        const float* src_b = &h_bo[static_cast<size_t>(t) * N];
        const float* got_b = &got_bo[static_cast<size_t>(t) * N];
        const auto [sc, isc] = host_pow2_scale(src_b, N);
        for (int64_t d = 0; d < N; ++d) {
            const float exp_v = host_fp16_rt(src_b[d] * isc) * sc;
            uint32_t bg = 0, be = 0;
            std::memcpy(&bg, &got_b[d], 4);
            std::memcpy(&be, &exp_v, 4);
            if (bg != be) ++bo_bit_diffs;
            if (std::fabs(src_b[d]) >= sc * 1e-3f) {
                max_rel_bo = std::max(max_rel_bo, std::fabs(double(got_b[d]) - double(src_b[d])) / std::fabs(double(src_b[d])));
            }
        }
    }
    for (size_t i = 0; i < h_inj.size(); ++i) {
        max_abs_inj = std::max(max_abs_inj, std::fabs(double(got_inj[i]) - double(h_inj[i])));
    }

    const bool can_ok = d_R_out.check_canaries("R_out") && d_bo_out.check_canaries("bo_out") &&
                        d_inj_out.check_canaries("inj_out") && d_hand.check_canaries("hand") &&
                        d_ctr.check_canaries("ctr") && d_flag.check_canaries("flag");
    const bool pass = ok1 && ok2 && ok3 && can_ok && (got_flag[0] == 7u) && (h_ctrl->fault_flag == 0u) &&
                      (r_bit_diffs == 0) && (bo_bit_diffs == 0) &&
                      (max_rel_R < 6e-4) && (max_rel_bo < 6e-4) && (max_abs_inj == 0.0);
    std::printf("[Test B: Pow2-FP16 128-bit Publish + Sem Wait + Unpack CUDA-Graph T=%d] bit_diffs=(%zu,%zu) max_rel_R=%.2e max_rel_bo=%.2e max_inj=%.1e flag=%u can=%d -> %s\n",
                T, r_bit_diffs, bo_bit_diffs, max_rel_R, max_rel_bo, max_abs_inj, got_flag[0], int(can_ok), pass ? "PASS" : "FAIL");
    CK(cudaFreeHost(h_ctrl));
    return pass;
}

// Test (c) & (d): Anti-Xid abortFlag immediate escape (< 5 ms clean exit!) and %globaltimer watchdog timeout (`d_fault == 1`)!
bool test_anti_xid_abort_and_watchdog_timeout(cudaStream_t stream) {
    GuardedBuf<uint32_t> d_never_signaled;
    d_never_signaled.alloc(1);
    d_never_signaled.upload({0u});

    Bar1P2pHostCtrl* h_ctrl = nullptr;
    Bar1P2pHostCtrl* d_ctrl = nullptr;
    CK(cudaHostAlloc(&h_ctrl, sizeof(Bar1P2pHostCtrl), cudaHostAllocMapped | cudaHostAllocPortable));
    CK(cudaHostGetDevicePointer(&d_ctrl, h_ctrl, 0));
    const uint32_t* d_abort = const_cast<const uint32_t*>(&d_ctrl->abort_flag);
    uint32_t* d_fault = const_cast<uint32_t*>(&d_ctrl->fault_flag);

    // (c) Anti-Xid host-mapped abortFlag immediate escape test (< 5 ms clean exit, 0 hang!).
    std::memset(h_ctrl, 0, sizeof(Bar1P2pHostCtrl));
    const bool ok_launch_abort = try_bar1_p2p_sem_wait_agx(
        d_never_signaled.ptr, 1u, d_abort, d_fault, bar1_p2p_timeout_ms_to_ns(5000), stream);
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    const auto t_abort0 = std::chrono::steady_clock::now();
    h_ctrl->abort_flag = 1u;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    CK(cudaStreamSynchronize(stream));
    const double abort_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_abort0).count();
    const bool abort_ok = ok_launch_abort && (abort_ms < 5.0) && (h_ctrl->fault_flag == 0u);
    std::printf("[Test C: Anti-Xid Mapped abortFlag Escape] exit_latency=%.3f ms (< 5.0 ms) fault=%u -> %s\n",
                abort_ms, static_cast<unsigned>(h_ctrl->fault_flag), abort_ok ? "PASS" : "FAIL");

    // (d) %globaltimer watchdog timeout test (`timeout_ms = 10 ms`, `d_fault == 1`, clean exit!).
    std::memset(h_ctrl, 0, sizeof(Bar1P2pHostCtrl));
    const auto t_to0 = std::chrono::steady_clock::now();
    const bool ok_launch_to = try_bar1_p2p_sem_wait_agx(
        d_never_signaled.ptr, 1u, d_abort, d_fault, bar1_p2p_timeout_ms_to_ns(10), stream);
    CK(cudaStreamSynchronize(stream));
    const double to_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_to0).count();
    const bool to_ok = ok_launch_to && (h_ctrl->fault_flag == 1u) && (to_ms >= 8.0) && (to_ms < 250.0);
    std::printf("[Test D: %%globaltimer Watchdog Timeout (10 ms)] elapsed=%.2f ms d_fault=%u -> %s\n",
                to_ms, static_cast<unsigned>(h_ctrl->fault_flag), to_ok ? "PASS" : "FAIL");

    const bool can_ok = d_never_signaled.check_canaries("never_signaled");
    CK(cudaFreeHost(h_ctrl));
    return abort_ok && to_ok && can_ok;
}

void run_bench(cudaStream_t main_s, cudaStream_t p2p_s, cudaStream_t cons_s) {
    // (i) 64 MiB Prefill Chunk (4096 x 8192 BF16 = 64 MiB; FP32 = 128 MiB)
    constexpr int64_t kT = 4096;
    constexpr int64_t kD = 8192;
    constexpr int64_t kN = kT * kD;  // 33,554,432 elems -> 64 MiB BF16, 128 MiB FP32
    constexpr double kMiB = 64.0;

    GuardedBuf<float> d_R, d_dst_R, d_work;
    GuardedBuf<uint16_t> d_bf16_out, d_bf16_in;
    GuardedBuf<uint32_t> d_ready_sem, d_free_sem, d_p_ctr, d_c_ctr;
    d_R.alloc(kN);
    d_dst_R.alloc(kN);
    d_work.alloc(2 * 1024 * 1024);  // 8 MiB simulated compute working buffer
    d_bf16_out.alloc(kN);
    d_bf16_in.alloc(kN);
    d_ready_sem.alloc(1); d_ready_sem.upload({0u});
    d_free_sem.alloc(1);  d_free_sem.upload({0u});
    d_p_ctr.alloc(1);     d_p_ctr.upload({0u});
    d_c_ctr.alloc(1);     d_c_ctr.upload({0u});
    CK(cudaMemset(d_R.ptr, 0, static_cast<size_t>(kN) * sizeof(float)));
    CK(cudaMemset(d_work.ptr, 0, 2u * 1024u * 1024u * sizeof(float)));

    cudaEvent_t ev0, ev1, pack_ev, copy_ev;
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));
    CK(cudaEventCreateWithFlags(&pack_ev, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&copy_ev, cudaEventDisableTiming));

    constexpr int kWarm = 10;
    constexpr int kIters = 50;
    const uint64_t timeout_ns = bar1_p2p_timeout_ms_to_ns(5000);

    // Measure simulated compute duration alone (mimicking ~0.5 ms next-chunk compute on m.cs)
    for (int i = 0; i < kWarm; ++i) simulated_compute_kernel<<<128, 256, 0, main_s>>>(d_work.ptr, 2 * 1024 * 1024, 24);
    CK(cudaStreamSynchronize(main_s));
    CK(cudaEventRecord(ev0, main_s));
    for (int i = 0; i < kIters; ++i) simulated_compute_kernel<<<128, 256, 0, main_s>>>(d_work.ptr, 2 * 1024 * 1024, 24);
    CK(cudaEventRecord(ev1, main_s));
    CK(cudaEventSynchronize(ev1));
    float ms_comp_only = 0.0f;
    CK(cudaEventElapsedTime(&ms_comp_only, ev0, ev1));
    ms_comp_only /= kIters;

    // 1. Baseline Serial: pack + cudaMemcpyAsync + event + simulated next-chunk compute on main_s (+ unpack on cons_s)
    for (int i = 0; i < kWarm; ++i) {
        (void) try_handoff_pack_bf16(d_R.ptr, d_bf16_out.ptr, kN, main_s);
        CK(cudaMemcpyAsync(d_bf16_in.ptr, d_bf16_out.ptr, static_cast<size_t>(kN) * 2u, cudaMemcpyDeviceToDevice, main_s));
        CK(cudaEventRecord(copy_ev, main_s));
        CK(cudaStreamWaitEvent(cons_s, copy_ev, 0));
        (void) try_handoff_unpack_bf16(d_bf16_in.ptr, d_dst_R.ptr, kN, cons_s);
        simulated_compute_kernel<<<128, 256, 0, main_s>>>(d_work.ptr, 2 * 1024 * 1024, 24);
    }
    CK(cudaDeviceSynchronize());
    CK(cudaEventRecord(ev0, main_s));
    for (int i = 0; i < kIters; ++i) {
        (void) try_handoff_pack_bf16(d_R.ptr, d_bf16_out.ptr, kN, main_s);
        CK(cudaMemcpyAsync(d_bf16_in.ptr, d_bf16_out.ptr, static_cast<size_t>(kN) * 2u, cudaMemcpyDeviceToDevice, main_s));
        CK(cudaEventRecord(copy_ev, main_s));
        CK(cudaStreamWaitEvent(cons_s, copy_ev, 0));
        (void) try_handoff_unpack_bf16(d_bf16_in.ptr, d_dst_R.ptr, kN, cons_s);
        simulated_compute_kernel<<<128, 256, 0, main_s>>>(d_work.ptr, 2 * 1024 * 1024, 24);
    }
    CK(cudaEventRecord(ev1, main_s));
    CK(cudaEventSynchronize(ev1));
    CK(cudaStreamSynchronize(cons_s));
    float ms_serial = 0.0f;
    CK(cudaEventElapsedTime(&ms_serial, ev0, ev1));
    ms_serial /= kIters;

    // 2. STRATA_PF_P2P_DIRECT=1: Async p2p_stream overlapped with simulated m.cs compute + semaphores
    uint32_t gen = 0u;
    for (int i = 0; i < kWarm; ++i) {
        ++gen;
        (void) try_handoff_pack_bf16(d_R.ptr, d_bf16_out.ptr, kN, main_s);
        CK(cudaEventRecord(pack_ev, main_s));
        CK(cudaStreamWaitEvent(p2p_s, pack_ev, 0));
        if (gen > 1u) (void) try_bar1_p2p_sem_wait_agx(d_free_sem.ptr, gen - 1u, nullptr, nullptr, timeout_ns, p2p_s);
        (void) try_bar1_p2p_push_bf16_publish_agx(d_bf16_out.ptr, d_bf16_in.ptr, kN, d_p_ctr.ptr, d_ready_sem.ptr, gen, nullptr, p2p_s);
        (void) try_bar1_p2p_wait_unpack_bf16_agx(d_ready_sem.ptr, gen, d_bf16_in.ptr, d_dst_R.ptr, kN, d_c_ctr.ptr, d_free_sem.ptr, gen, nullptr, nullptr, timeout_ns, cons_s);
        simulated_compute_kernel<<<128, 256, 0, main_s>>>(d_work.ptr, 2 * 1024 * 1024, 24);
    }
    CK(cudaDeviceSynchronize());
    CK(cudaEventRecord(ev0, main_s));
    for (int i = 0; i < kIters; ++i) {
        ++gen;
        (void) try_handoff_pack_bf16(d_R.ptr, d_bf16_out.ptr, kN, main_s);
        CK(cudaEventRecord(pack_ev, main_s));
        CK(cudaStreamWaitEvent(p2p_s, pack_ev, 0));
        (void) try_bar1_p2p_sem_wait_agx(d_free_sem.ptr, gen - 1u, nullptr, nullptr, timeout_ns, p2p_s);
        (void) try_bar1_p2p_push_bf16_publish_agx(d_bf16_out.ptr, d_bf16_in.ptr, kN, d_p_ctr.ptr, d_ready_sem.ptr, gen, nullptr, p2p_s);
        (void) try_bar1_p2p_wait_unpack_bf16_agx(d_ready_sem.ptr, gen, d_bf16_in.ptr, d_dst_R.ptr, kN, d_c_ctr.ptr, d_free_sem.ptr, gen, nullptr, nullptr, timeout_ns, cons_s);
        simulated_compute_kernel<<<128, 256, 0, main_s>>>(d_work.ptr, 2 * 1024 * 1024, 24);
    }
    CK(cudaEventRecord(ev1, main_s));
    CK(cudaEventSynchronize(ev1));
    CK(cudaStreamSynchronize(p2p_s));
    CK(cudaStreamSynchronize(cons_s));
    float ms_direct1 = 0.0f;
    CK(cudaEventElapsedTime(&ms_direct1, ev0, ev1));
    ms_direct1 /= kIters;

    // 3. STRATA_PF_P2P_DIRECT=2: Zero-copy fused pack_bf16_p2p_direct_publish (no d_bf16_out, -64 MiB VRAM!)
    // Pure transfer+pack comparison (pack + copy vs fused pack_push_direct):
    for (int i = 0; i < kWarm; ++i) {
        (void) try_handoff_pack_bf16(d_R.ptr, d_bf16_out.ptr, kN, main_s);
        CK(cudaMemcpyAsync(d_bf16_in.ptr, d_bf16_out.ptr, static_cast<size_t>(kN) * 2u, cudaMemcpyDeviceToDevice, main_s));
    }
    CK(cudaStreamSynchronize(main_s));
    CK(cudaEventRecord(ev0, main_s));
    for (int i = 0; i < kIters; ++i) {
        (void) try_handoff_pack_bf16(d_R.ptr, d_bf16_out.ptr, kN, main_s);
        CK(cudaMemcpyAsync(d_bf16_in.ptr, d_bf16_out.ptr, static_cast<size_t>(kN) * 2u, cudaMemcpyDeviceToDevice, main_s));
    }
    CK(cudaEventRecord(ev1, main_s));
    CK(cudaEventSynchronize(ev1));
    float ms_pack_plus_copy = 0.0f;
    CK(cudaEventElapsedTime(&ms_pack_plus_copy, ev0, ev1));
    ms_pack_plus_copy /= kIters;

    for (int i = 0; i < kWarm; ++i) {
        ++gen;
        (void) try_bar1_p2p_pack_push_bf16_direct_agx(d_R.ptr, d_bf16_in.ptr, kN, d_p_ctr.ptr, d_ready_sem.ptr, gen, nullptr, main_s);
    }
    CK(cudaStreamSynchronize(main_s));
    CK(cudaEventRecord(ev0, main_s));
    for (int i = 0; i < kIters; ++i) {
        ++gen;
        (void) try_bar1_p2p_pack_push_bf16_direct_agx(d_R.ptr, d_bf16_in.ptr, kN, d_p_ctr.ptr, d_ready_sem.ptr, gen, nullptr, main_s);
    }
    CK(cudaEventRecord(ev1, main_s));
    CK(cudaEventSynchronize(ev1));
    float ms_direct2_pure = 0.0f;
    CK(cudaEventElapsedTime(&ms_direct2_pure, ev0, ev1));
    ms_direct2_pure /= kIters;

    // (ii) 320 KiB Decode Pow2-FP16 (T=16) Publish + Semaphore Wait + Unpack Latency
    constexpr int kDecT = 16;
    const auto lay = dec_handoff_layout_pow2_fp16(2048, 4);
    const int64_t hb_floats = lay.row_bytes / 4;
    GuardedBuf<float> d_dec_R, d_dec_bo, d_dec_inj, d_dec_Ro, d_dec_boo, d_dec_injo;
    GuardedBuf<uint8_t> d_dec_hand;
    d_dec_R.alloc(kDecT * 4 * 2048); d_dec_bo.alloc(kDecT * 2048); d_dec_inj.alloc(kDecT * 4);
    d_dec_Ro.alloc(kDecT * 4 * 2048); d_dec_boo.alloc(kDecT * 2048); d_dec_injo.alloc(kDecT * 4);
    d_dec_hand.alloc(static_cast<size_t>(kDecT) * static_cast<size_t>(lay.row_bytes));
    CK(cudaMemset(d_dec_R.ptr, 0, kDecT * 4 * 2048 * sizeof(float)));
    CK(cudaMemset(d_dec_bo.ptr, 0, kDecT * 2048 * sizeof(float)));
    CK(cudaMemset(d_dec_inj.ptr, 0, kDecT * 4 * sizeof(float)));

    constexpr int kDecIters = 400;
    for (int i = 0; i < 50; ++i) {
        ++gen;
        (void) try_handoff_publish_pow2_fp16_gen_agx(d_dec_hand.ptr, hb_floats, 0, kDecT, 2048, 4, d_dec_R.ptr, d_dec_bo.ptr, d_dec_inj.ptr, d_p_ctr.ptr, d_ready_sem.ptr, gen, nullptr, main_s);
        (void) try_handoff_wait_bar1_sem_agx(d_ready_sem.ptr, gen, nullptr, nullptr, timeout_ns, main_s);
        (void) try_handoff_unpack_pow2_fp16_agx(d_dec_hand.ptr, hb_floats, 0, kDecT, 2048, 4, d_dec_Ro.ptr, d_dec_boo.ptr, d_dec_injo.ptr, main_s);
    }
    CK(cudaStreamSynchronize(main_s));
    CK(cudaEventRecord(ev0, main_s));
    for (int i = 0; i < kDecIters; ++i) {
        ++gen;
        (void) try_handoff_publish_pow2_fp16_gen_agx(d_dec_hand.ptr, hb_floats, 0, kDecT, 2048, 4, d_dec_R.ptr, d_dec_bo.ptr, d_dec_inj.ptr, d_p_ctr.ptr, d_ready_sem.ptr, gen, nullptr, main_s);
        (void) try_handoff_wait_bar1_sem_agx(d_ready_sem.ptr, gen, nullptr, nullptr, timeout_ns, main_s);
        (void) try_handoff_unpack_pow2_fp16_agx(d_dec_hand.ptr, hb_floats, 0, kDecT, 2048, 4, d_dec_Ro.ptr, d_dec_boo.ptr, d_dec_injo.ptr, main_s);
    }
    CK(cudaEventRecord(ev1, main_s));
    CK(cudaEventSynchronize(ev1));
    float ms_dec = 0.0f;
    CK(cudaEventElapsedTime(&ms_dec, ev0, ev1));
    const double us_dec = (double(ms_dec) * 1000.0) / kDecIters;

    const double gbs_pack_copy = (kMiB * 1024.0 * 1024.0) / (double(ms_pack_plus_copy) * 1e6);
    const double gbs_direct2   = (kMiB * 1024.0 * 1024.0) / (double(ms_direct2_pure) * 1e6);
    std::printf("\n=== BAR1-P2P DIRECT-STORE & SEMAPHORE MICROBENCH (Solo GPU) ===\n");
    std::printf("  [64 MiB Prefill + Sim Compute] comp_only=%.3f ms | serial(pack+copy+comp)=%.3f ms | direct=1(async p2p_stream)=%.3f ms (%.2fx vs serial)\n",
                ms_comp_only, ms_serial, ms_direct1, ms_serial / ms_direct1);
    std::printf("  [64 MiB Pure Pack+Send]        pack+D2D=%.3f ms (%.1f GB/s) | direct=2(zero-copy fused pack-push, -64 MiB VRAM)=%.3f ms (%.1f GB/s, %.2fx)\n",
                ms_pack_plus_copy, gbs_pack_copy, ms_direct2_pure, gbs_direct2, ms_pack_plus_copy / ms_direct2_pure);
    std::printf("  [320 KiB Decode Pow2-FP16 T=16] 128-bit publish + 1-fence sem wait + unpack = %.2f us/hop (wire=%.1f KiB)\n",
                us_dec, double(kDecT * lay.row_bytes) / 1024.0);

    CK(cudaEventDestroy(ev0));
    CK(cudaEventDestroy(ev1));
    CK(cudaEventDestroy(pack_ev));
    CK(cudaEventDestroy(copy_ev));
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) do_bench = true;
    }

    cudaStream_t prod_s = nullptr, cons_s = nullptr, p2p_s = nullptr;
    CK(cudaStreamCreateWithFlags(&prod_s, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&cons_s, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&p2p_s,  cudaStreamNonBlocking));

    bool ok = true;
    ok &= test_bf16_direct_push_and_semaphores(prod_s, cons_s);
    ok &= test_pow2_fp16_prefill_bar1_p2p_and_split_ctrs(prod_s, p2p_s, cons_s);
    ok &= test_fp32_0ulp_bar1_p2p_direct_and_stress(prod_s, p2p_s, cons_s);
    ok &= test_pow2_fp16_decode_128bit_and_graph(prod_s);
    ok &= test_anti_xid_abort_and_watchdog_timeout(cons_s);

    if (do_bench) {
        run_bench(prod_s, p2p_s, cons_s);
    }

    CK(cudaStreamDestroy(prod_s));
    CK(cudaStreamDestroy(cons_s));
    CK(cudaStreamDestroy(p2p_s));
    std::printf("=== BAR1-P2P SEMAPHORE CUDA PARITY & SAFETY: %s ===\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
}
