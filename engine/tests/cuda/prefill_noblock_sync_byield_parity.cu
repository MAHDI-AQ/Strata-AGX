// tests/cuda/prefill_noblock_sync_byield_parity.cu
// Verification & sanitizer test suite for Qwen4 non-blocking prefill sync (STRATA_QWEN4_PF_NOBLOCK_SYNC=1)
// and Opt-in (STRATA_QWEN4_ADAPTIVE_BYIELD=1 + STRATA_QWEN4_PF_MICRO_CHUNK_ACTIVE=1024).
#include "strata/core/q4_opt.hpp"
#include "strata/core/verify.hpp"
#include "strata/prefill/prefill.hpp"
#include "strata/kernels/cuda/handoff_bf16.cuh"

#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace {

static void set_env(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v ? v : "");
#else
    if (v == nullptr) unsetenv(k);
    else setenv(k, v, 1);
#endif
}

#define CHECK_CUDA(call)                                                                  \
    do {                                                                                  \
        cudaError_t _e = (call);                                                          \
        if (_e != cudaSuccess) {                                                          \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,         \
                         cudaGetErrorString(_e));                                         \
            return false;                                                                 \
        }                                                                                 \
    } while (0)

// Deterministic causal recurrent GDN-like state update + KV write kernel (used to prove
// 0-ULP bit-exactness of yielded [0, C_eff) + drained + resumed [C_eff, N) vs continuous [0, N)).
__global__ void synthetic_gdn_qsa_chunk_kernel(const float* __restrict__ in_tok,
                                               float* __restrict__ gdn_state,
                                               float* __restrict__ kv_cache,
                                               float* __restrict__ out_rows,
                                               int64_t pos0,
                                               int64_t T,
                                               int64_t D) {
    const int64_t d = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float s = gdn_state[d];
    const float decay = 0.9921875f;  // exact power-of-2-friendly fp32 constant
    for (int64_t t = 0; t < T; ++t) {
        const int64_t pos = pos0 + t;
        const float x = in_tok[pos * D + d];
        s = fmaf(s, decay, x);
        kv_cache[pos * D + d] = s;
        out_rows[pos * D + d] = s + 0.125f * x;
    }
    gdn_state[d] = s;
}

__global__ void fill_pattern_kernel(float* dst, int64_t n, float seed) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = seed + 0.0009765625f * (float) (i % 251);
    }
}

__global__ void verify_read_kernel(const float* src, float* out, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = src[i];
    }
}

#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)

// Test 1: non-blocking sync env parsing + 3-slot q8_host ring with ev_h2d_consumed cudaEventQuery guard
static bool test_noblock_three_slot_q8_ring() {
    set_env("STRATA_QWEN4_PF_NOBLOCK_SYNC", nullptr);
    if (strata::prefill::Prefill::pf_noblock_sync_env()) {
        std::fprintf(stderr, "FAIL: STRATA_QWEN4_PF_NOBLOCK_SYNC must default to 0\n");
        return false;
    }
    set_env("STRATA_QWEN4_PF_NOBLOCK_SYNC", "0");
    if (strata::prefill::Prefill::pf_noblock_sync_env()) {
        std::fprintf(stderr, "FAIL: STRATA_QWEN4_PF_NOBLOCK_SYNC=0 must be false\n");
        return false;
    }
    set_env("STRATA_QWEN4_PF_NOBLOCK_SYNC", "1");
    if (!strata::prefill::Prefill::pf_noblock_sync_env()) {
        std::fprintf(stderr, "FAIL: STRATA_QWEN4_PF_NOBLOCK_SYNC=1 must be true\n");
        return false;
    }
    set_env("STRATA_QWEN4_PF_NOBLOCK_SYNC", nullptr);

    constexpr int kSlots = strata::prefill::Prefill::kLmRingSlots;
    static_assert(kSlots == 3, "Non-blocking sync requires 3-slot q8_host ring");

    constexpr int64_t kRows = 256;
    constexpr int64_t kD = 512;
    constexpr int64_t kElems = kRows * kD;
    const size_t q8_bytes = (size_t) kRows * strata::kernels::cuda::handoff_q8_row_bytes(kD);

    cudaStream_t s_prod = nullptr, s_cons = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&s_prod, cudaStreamNonBlocking));
    CHECK_CUDA(cudaStreamCreateWithFlags(&s_cons, cudaStreamNonBlocking));

    float* d_in = nullptr;
    float* d_out = nullptr;
    float* d_ref = nullptr;
    uint8_t* d_q8_send = nullptr;
    uint8_t* d_q8_recv = nullptr;
    CHECK_CUDA(cudaMalloc(&d_in, (size_t) kElems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_out, (size_t) kElems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_ref, (size_t) kElems * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_q8_send, q8_bytes));
    CHECK_CUDA(cudaMalloc(&d_q8_recv, q8_bytes));

    uint8_t* q8_host[kSlots] = {};
    cudaEvent_t ev_d2h_ready[kSlots] = {};
    cudaEvent_t ev_h2d_consumed[kSlots] = {};
    bool consumed_recorded[kSlots] = {};
    for (int s = 0; s < kSlots; ++s) {
        CHECK_CUDA(cudaHostAlloc((void**) &q8_host[s], q8_bytes, cudaHostAllocPortable));
        CHECK_CUDA(cudaEventCreateWithFlags(&ev_d2h_ready[s], cudaEventDisableTiming));
        CHECK_CUDA(cudaEventCreateWithFlags(&ev_h2d_consumed[s], cudaEventDisableTiming));
    }

    std::vector<float> h_out((size_t) kElems), h_ref((size_t) kElems);
    bool ok = true;
    constexpr int kSteps = 12;
    for (int step = 0; step < kSteps && ok; ++step) {
        const int slot = step % kSlots;
        // Producer MUST verify cudaEventQuery(ev_h2d_consumed[slot]) == cudaSuccess before overwriting q8_host[slot]
        if (consumed_recorded[slot]) {
            for (;;) {
                const cudaError_t q = cudaEventQuery(ev_h2d_consumed[slot]);
                if (q == cudaSuccess) break;
                if (q != cudaErrorNotReady) { ok = false; break; }
                std::this_thread::yield();
            }
            consumed_recorded[slot] = false;
        }
        if (!ok) break;
        // Simulate CPU touching/poisoning q8_host[slot] before D2H (would corrupt in-flight H2D if fence were missing!)
        std::memset(q8_host[slot], 0xA5, 64);

        const int blocks = (int) ((kElems + 255) / 256);
        fill_pattern_kernel<<<blocks, 256, 0, s_prod>>>(d_in, kElems, (float) (step + 1) * 0.25f);
        strata::kernels::cuda::pack_activations_q8_0(d_in, d_q8_send, kElems, s_prod);
        CHECK_CUDA(cudaMemcpyAsync(q8_host[slot], d_q8_send, q8_bytes, cudaMemcpyDeviceToHost, s_prod));
        CHECK_CUDA(cudaEventRecord(ev_d2h_ready[slot], s_prod));

        // Consumer waits GPU-side on ev_d2h_ready[slot], runs H2D + unpack, then records ev_h2d_consumed[slot]
        CHECK_CUDA(cudaStreamWaitEvent(s_cons, ev_d2h_ready[slot], 0));
        CHECK_CUDA(cudaMemcpyAsync(d_q8_recv, q8_host[slot], q8_bytes, cudaMemcpyHostToDevice, s_cons));
        CHECK_CUDA(cudaEventRecord(ev_h2d_consumed[slot], s_cons));
        consumed_recorded[slot] = true;
        strata::kernels::cuda::unpack_activations_q8_0(d_q8_recv, d_out, kElems, s_cons);

        // Synchronous reference for 0-ULP check on final step
        if (step == kSteps - 1) {
            CHECK_CUDA(cudaStreamSynchronize(s_prod));
            CHECK_CUDA(cudaStreamSynchronize(s_cons));
            strata::kernels::cuda::unpack_activations_q8_0(d_q8_send, d_ref, kElems, s_prod);
            CHECK_CUDA(cudaStreamSynchronize(s_prod));
            CHECK_CUDA(cudaMemcpy(h_out.data(), d_out, (size_t) kElems * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(h_ref.data(), d_ref, (size_t) kElems * sizeof(float), cudaMemcpyDeviceToHost));
            if (std::memcmp(h_out.data(), h_ref.data(), (size_t) kElems * sizeof(float)) != 0) {
                std::fprintf(stderr, "FAIL: 3-slot q8_host ring bit-exact mismatch!\n");
                ok = false;
            }
        }
    }

    CHECK_CUDA(cudaStreamSynchronize(s_prod));
    CHECK_CUDA(cudaStreamSynchronize(s_cons));
    for (int s = 0; s < kSlots; ++s) {
        cudaFreeHost(q8_host[s]);
        cudaEventDestroy(ev_d2h_ready[s]);
        cudaEventDestroy(ev_h2d_consumed[s]);
    }
    cudaFree(d_in);
    cudaFree(d_out);
    cudaFree(d_ref);
    cudaFree(d_q8_send);
    cudaFree(d_q8_recv);
    cudaStreamDestroy(s_prod);
    cudaStreamDestroy(s_cons);
    if (ok) std::printf("[PASS] test_noblock_three_slot_q8_ring (3 slots, ev_h2d_consumed cudaEventQuery, 0-ULP)\n");
    return ok;
}

// Test 2: double-buffered Sn < 128 host routing scratch across 40 stage layers
static bool test_noblock_double_buf_sn_lt_128() {
    constexpr int64_t kSn = 64;
    constexpr int64_t kK = 8;
    constexpr int64_t kRows = kSn * kK;

    cudaStream_t cs = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking));

    int32_t* d_ids = nullptr;
    float* d_w = nullptr;
    CHECK_CUDA(cudaMalloc(&d_ids, (size_t) kRows * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_w, (size_t) kRows * sizeof(float)));

    int32_t* idsw_db[2] = {};
    cudaEvent_t ev_ready[2] = {};
    for (int b = 0; b < 2; ++b) {
        CHECK_CUDA(cudaHostAlloc((void**) &idsw_db[b], (size_t) (2 * kRows) * sizeof(int32_t), cudaHostAllocDefault));
        CHECK_CUDA(cudaEventCreateWithFlags(&ev_ready[b], cudaEventDisableTiming));
    }

    std::vector<int32_t> h_ids_src((size_t) kRows);
    std::vector<float> h_w_src((size_t) kRows);
    int db_slot = 0;
    bool ok = true;
    for (int layer = 0; layer < 40 && ok; ++layer) {
        for (int64_t i = 0; i < kRows; ++i) {
            h_ids_src[(size_t) i] = (int32_t) ((layer * 17 + i) % 256);
            h_w_src[(size_t) i] = 0.0625f * (float) ((layer + i) % 16);
        }
        CHECK_CUDA(cudaMemcpyAsync(d_ids, h_ids_src.data(), (size_t) kRows * sizeof(int32_t), cudaMemcpyHostToDevice, cs));
        CHECK_CUDA(cudaMemcpyAsync(d_w, h_w_src.data(), (size_t) kRows * sizeof(float), cudaMemcpyHostToDevice, cs));

        const int db = db_slot;
        db_slot ^= 1;
        CHECK_CUDA(cudaMemcpyAsync(idsw_db[db], d_ids, (size_t) kRows * sizeof(int32_t), cudaMemcpyDeviceToHost, cs));
        CHECK_CUDA(cudaMemcpyAsync(idsw_db[db] + kRows, d_w, (size_t) kRows * sizeof(float), cudaMemcpyDeviceToHost, cs));
        CHECK_CUDA(cudaEventRecord(ev_ready[db], cs));
        for (;;) {
            const cudaError_t q = cudaEventQuery(ev_ready[db]);
            if (q == cudaSuccess) break;
            if (q != cudaErrorNotReady) { ok = false; break; }
            std::this_thread::yield();
        }
        if (!ok) break;
        if (std::memcmp(idsw_db[db], h_ids_src.data(), (size_t) kRows * sizeof(int32_t)) != 0 ||
            std::memcmp(idsw_db[db] + kRows, h_w_src.data(), (size_t) kRows * sizeof(float)) != 0) {
            std::fprintf(stderr, "FAIL: Sn<128 double-buffered idsw scratch mismatch at layer %d\n", layer);
            ok = false;
        }
    }

    CHECK_CUDA(cudaStreamSynchronize(cs));
    for (int b = 0; b < 2; ++b) {
        cudaFreeHost(idsw_db[b]);
        cudaEventDestroy(ev_ready[b]);
    }
    cudaFree(d_ids);
    cudaFree(d_w);
    cudaStreamDestroy(cs);
    if (ok) std::printf("[PASS] test_noblock_double_buf_sn_lt_128 (40 layers, Sn=64, 0-ULP)\n");
    return ok;
}

// Test 3: 2-phase lock-free READY_PENDING_GPU + 4-stage event polling
static bool test_noblock_two_phase_slot_ready() {
    enum State : int { IDLE = 0, READY_PENDING_GPU = 1, DECODING = 2 };
    constexpr int kStages = 4;
    constexpr int64_t kN = 4096;

    cudaStream_t pf_streams[kStages] = {};
    cudaEvent_t ev_done[kStages] = {};
    float* d_kv[kStages] = {};
    float* d_verify[kStages] = {};
    cudaStream_t dec_stream = nullptr;
    CHECK_CUDA(cudaStreamCreateWithFlags(&dec_stream, cudaStreamNonBlocking));
    for (int k = 0; k < kStages; ++k) {
        CHECK_CUDA(cudaStreamCreateWithFlags(&pf_streams[k], cudaStreamNonBlocking));
        CHECK_CUDA(cudaEventCreateWithFlags(&ev_done[k], cudaEventDisableTiming));
        CHECK_CUDA(cudaMalloc(&d_kv[k], (size_t) kN * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_verify[k], (size_t) kN * sizeof(float)));
    }

    struct SlotMeta {
        int64_t pos = 0;
        int32_t x = 0;
        bool active = false;
    } meta{};
    std::atomic<int> slot_state{IDLE};
    std::atomic<bool> prod_err{false};

    std::thread reader([&] {
        // 1. Enqueue GPU prefill/copy writes on all 4 stage streams & record ev_prefill_done[0..3]
        for (int k = 0; k < kStages; ++k) {
            fill_pattern_kernel<<<(int) ((kN + 255) / 256), 256, 0, pf_streams[k]>>>(
                d_kv[k], kN, (float) (k + 1) * 1.5f);
            if (cudaEventRecord(ev_done[k], pf_streams[k]) != cudaSuccess) {
                prod_err.store(true, std::memory_order_release);
                return;
            }
        }
        // 2. Complete ALL CPU metadata mutations BEFORE release publish
        meta.pos = 2048;
        meta.x = 4242;
        meta.active = false;
        slot_state.store(READY_PENDING_GPU, std::memory_order_release);
    });

    // Consumer (pump) polls without blocking until READY_PENDING_GPU and all 4 events complete
    bool verified = false;
    while (!verified && !prod_err.load(std::memory_order_acquire)) {
        if (slot_state.load(std::memory_order_acquire) == READY_PENDING_GPU) {
            bool all_done = true;
            for (int k = 0; k < kStages; ++k) {
                const cudaError_t q = cudaEventQuery(ev_done[k]);
                if (q == cudaErrorNotReady) { all_done = false; break; }
                if (q != cudaSuccess) { prod_err.store(true, std::memory_order_release); break; }
            }
            if (all_done && !prod_err.load(std::memory_order_acquire)) {
                meta.active = true;
                slot_state.store(DECODING, std::memory_order_release);
                for (int k = 0; k < kStages; ++k) {
                    verify_read_kernel<<<(int) ((kN + 255) / 256), 256, 0, dec_stream>>>(d_kv[k], d_verify[k], kN);
                }
                verified = true;
            }
        }
        if (!verified) std::this_thread::yield();
    }
    reader.join();

    bool ok = verified && !prod_err.load() && meta.active && meta.pos == 2048 && meta.x == 4242 &&
              slot_state.load() == DECODING;
    CHECK_CUDA(cudaStreamSynchronize(dec_stream));
    std::vector<float> h_buf((size_t) kN);
    for (int k = 0; k < kStages && ok; ++k) {
        CHECK_CUDA(cudaMemcpy(h_buf.data(), d_verify[k], (size_t) kN * sizeof(float), cudaMemcpyDeviceToHost));
        for (int64_t i = 0; i < kN; ++i) {
            const float expect = (float) (k + 1) * 1.5f + 0.0009765625f * (float) (i % 251);
            if (h_buf[(size_t) i] != expect) {
                std::fprintf(stderr, "FAIL: 2-phase slot ready mismatch stage=%d i=%lld\n", k, (long long) i);
                ok = false;
                break;
            }
        }
    }

    for (int k = 0; k < kStages; ++k) {
        cudaEventDestroy(ev_done[k]);
        cudaStreamDestroy(pf_streams[k]);
        cudaFree(d_kv[k]);
        cudaFree(d_verify[k]);
    }
    cudaStreamDestroy(dec_stream);
    if (ok) std::printf("[PASS] test_noblock_two_phase_slot_ready (release/acquire + 4-event cudaEventQuery)\n");
    return ok;
}

// Test 4: adaptive micro-chunk resolution, %256 alignment, <256 tail-merge, and stream priorities
static bool test_byield_adaptive_chunking_and_priorities() {
    using strata::prefill::Prefill;

    // Default=0 invariant
    set_env("STRATA_QWEN4_ADAPTIVE_BYIELD", nullptr);
    set_env("STRATA_QWEN4_PF_MICRO_CHUNK_ACTIVE", nullptr);
    if (Prefill::adaptive_byield_env() || Prefill::pf_micro_chunk_active_env() != 0) {
        std::fprintf(stderr, "FAIL: Adaptive BYIELD flags must default to 0\n");
        return false;
    }
    // When adaptive_byield=0, n=2048 stays unchunked (4096)
    if (Prefill::resolve_adaptive_pf_micro_chunk(2048, 4096, 2048, 1024, 8, false, true, true, false, 0, 0) != 4096) {
        std::fprintf(stderr, "FAIL: adaptive_byield=0 must preserve n<4096 guard\n");
        return false;
    }

    set_env("STRATA_QWEN4_ADAPTIVE_BYIELD", "1");
    set_env("STRATA_QWEN4_PF_MICRO_CHUNK_ACTIVE", "1024");
    if (!Prefill::adaptive_byield_env() || Prefill::pf_micro_chunk_active_env() != 1024) {
        std::fprintf(stderr, "FAIL: Adaptive BYIELD flags failed to parse\n");
        return false;
    }
    // Reject <512 active micro-chunk (Carbon guard)
    set_env("STRATA_QWEN4_PF_MICRO_CHUNK_ACTIVE", "256");
    if (Prefill::pf_micro_chunk_active_env() != 0) {
        std::fprintf(stderr, "FAIL: PF_MICRO_CHUNK_ACTIVE < 512 must be rejected\n");
        return false;
    }
    // Round non-256 down to %256 == 0
    set_env("STRATA_QWEN4_PF_MICRO_CHUNK_ACTIVE", "1100");
    if (Prefill::pf_micro_chunk_active_env() != 1024) {
        std::fprintf(stderr, "FAIL: PF_MICRO_CHUNK_ACTIVE must align to multiple of 256\n");
        return false;
    }
    set_env("STRATA_QWEN4_PF_MICRO_CHUNK_ACTIVE", "1024");

    // n < 2048 stays unchunked
    if (Prefill::resolve_adaptive_pf_micro_chunk(1536, 4096, 2048, 1024, 8, false, true, true, false, 0, 0) != 4096) {
        std::fprintf(stderr, "FAIL: n < 2048 should not micro-chunk\n");
        return false;
    }
    // n >= 2048 with active_decode >= 4 -> C_eff = 1024 (%256 == 0)
    const int64_t c_active = Prefill::resolve_adaptive_pf_micro_chunk(2048, 4096, 2048, 1024, 4, false, true, true, false, 0, 0);
    if (c_active != 1024 || (c_active % 256) != 0) {
        std::fprintf(stderr, "FAIL: expected C_eff=1024 for n=2048 active_decode=4, got %lld\n", (long long) c_active);
        return false;
    }
    // n = 4096 with active_decode < 4 & !want_yield -> C_eff = 2048
    const int64_t c_idle = Prefill::resolve_adaptive_pf_micro_chunk(4096, 4096, 2048, 1024, 2, false, true, true, false, 0, 0);
    if (c_idle != 2048) {
        std::fprintf(stderr, "FAIL: expected C_eff=2048 for active_decode=2, got %lld\n", (long long) c_idle);
        return false;
    }
    // Tail-merge <256 remainder into <=1280 final chunk
    if (Prefill::resolve_adaptive_chunk_step(1080, 1024, 4096) != 1080) {
        std::fprintf(stderr, "FAIL: 1080 should merge into single 1080-tok chunk\n");
        return false;
    }
    if (Prefill::resolve_adaptive_chunk_step(2100, 1024, 4096) != 1024 ||
        Prefill::resolve_adaptive_chunk_step(1076, 1024, 4096) != 1076) {
        std::fprintf(stderr, "FAIL: 2100 should split into 1024 + 1076 (no <256 tail!)\n");
        return false;
    }
    if (Prefill::resolve_adaptive_chunk_step(1300, 1024, 4096) != 1024) {
        std::fprintf(stderr, "FAIL: 1300 (tail=276 >= 256) should split into 1024 + 276\n");
        return false;
    }

    // Stream priorities: decode highest (hi), prefill lowest (lo)
    int lo = 0, hi = 0;
    CHECK_CUDA(cudaDeviceGetStreamPriorityRange(&lo, &hi));
    cudaStream_t s_dec = nullptr, s_pf = nullptr;
    CHECK_CUDA(cudaStreamCreateWithPriority(&s_dec, cudaStreamNonBlocking, hi));
    CHECK_CUDA(cudaStreamCreateWithPriority(&s_pf, cudaStreamNonBlocking, lo));
    int p_dec = 0, p_pf = 0;
    CHECK_CUDA(cudaStreamGetPriority(s_dec, &p_dec));
    CHECK_CUDA(cudaStreamGetPriority(s_pf, &p_pf));
    cudaStreamDestroy(s_dec);
    cudaStreamDestroy(s_pf);
    if (lo != hi && !(p_dec < p_pf)) {
        std::fprintf(stderr, "FAIL: decode stream priority (%d) not higher than prefill (%d)\n", p_dec, p_pf);
        return false;
    }

    set_env("STRATA_QWEN4_ADAPTIVE_BYIELD", nullptr);
    set_env("STRATA_QWEN4_PF_MICRO_CHUNK_ACTIVE", nullptr);
    std::printf("[PASS] test_byield_adaptive_chunking_and_priorities (n>=2048, %%256, tail-merge<=1280, prio %d<%d)\n", p_dec, p_pf);
    return true;
}

// Test 5: Yielded lm_run super-chunk (4-stage drain at stop_at_chunk + resume) vs continuous prefill 0-ULP parity
static bool test_byield_yielded_superchunk_zero_ulp() {
    using strata::prefill::Prefill;

    constexpr int kStages = 4;
    constexpr int64_t kN = 2100;   // Splits into [0, 1024) -> YIELD + 4-stage drain -> resume [1024, 2100) (1076 tail-merged!)
    constexpr int64_t kD = 256;
    constexpr int64_t kTotalElems = kN * kD;

    cudaStream_t stage_s[kStages] = {};
    for (int k = 0; k < kStages; ++k)
        CHECK_CUDA(cudaStreamCreateWithFlags(&stage_s[k], cudaStreamNonBlocking));

    std::vector<float> h_in((size_t) kTotalElems);
    for (int64_t i = 0; i < kTotalElems; ++i) {
        h_in[(size_t) i] = 0.001953125f * (float) (((i * 37) % 199) - 99);
    }

    auto run_4stage = [&](bool with_yield, std::vector<float>& out_state, std::vector<float>& out_kv,
                          std::vector<float>& out_final_rows) -> bool {
        float* d_in = nullptr;
        float* d_rows[kStages + 1] = {};
        float* d_gdn[kStages] = {};
        float* d_kv[kStages] = {};
        CHECK_CUDA(cudaMalloc(&d_in, (size_t) kTotalElems * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_in, h_in.data(), (size_t) kTotalElems * sizeof(float), cudaMemcpyHostToDevice));
        d_rows[0] = d_in;
        for (int k = 0; k < kStages; ++k) {
            CHECK_CUDA(cudaMalloc(&d_rows[k + 1], (size_t) kTotalElems * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_gdn[k], (size_t) kD * sizeof(float)));
            CHECK_CUDA(cudaMalloc(&d_kv[k], (size_t) kTotalElems * sizeof(float)));
            CHECK_CUDA(cudaMemset(d_gdn[k], 0, (size_t) kD * sizeof(float)));
            CHECK_CUDA(cudaMemset(d_kv[k], 0, (size_t) kTotalElems * sizeof(float)));
        }

        const int blocks = (int) ((kD + 255) / 256);
        if (!with_yield) {
            // Continuous 4-stage execution over [0, kN)
            for (int k = 0; k < kStages; ++k) {
                synthetic_gdn_qsa_chunk_kernel<<<blocks, 256, 0, stage_s[k]>>>(
                    d_rows[k], d_gdn[k], d_kv[k], d_rows[k + 1], 0, kN, kD);
                CHECK_CUDA(cudaStreamSynchronize(stage_s[k]));
            }
        } else {
            // Super-chunked execution using resolve_adaptive_chunk_step (1024 + 1076) with stop_at_chunk yield & full 4-stage drain
            std::vector<std::pair<int64_t, int64_t>> chunks;
            for (int64_t pos = 0; pos < kN;) {
                const int64_t step = Prefill::resolve_adaptive_chunk_step(kN - pos, 1024, 4096);
                chunks.push_back({pos, step});
                pos += step;
            }
            if (chunks.size() != 2 || chunks[0].second != 1024 || chunks[1].second != 1076) {
                std::fprintf(stderr, "FAIL: unexpected chunk split for kN=2100\n");
                return false;
            }
            // Leg 1: execute chunk 0 across all 4 stages, then stop_at_chunk triggers full 4-stage drain (skipping logits)
            for (int k = 0; k < kStages; ++k) {
                synthetic_gdn_qsa_chunk_kernel<<<blocks, 256, 0, stage_s[k]>>>(
                    d_rows[k], d_gdn[k], d_kv[k], d_rows[k + 1], chunks[0].first, chunks[0].second, kD);
                CHECK_CUDA(cudaStreamSynchronize(stage_s[k]));
            }
            // Leg 2: resume from stopped_at_=1024 across all 4 stages for tail-merged chunk 1 (1076 tokens)
            for (int k = 0; k < kStages; ++k) {
                synthetic_gdn_qsa_chunk_kernel<<<blocks, 256, 0, stage_s[k]>>>(
                    d_rows[k], d_gdn[k], d_kv[k], d_rows[k + 1], chunks[1].first, chunks[1].second, kD);
                CHECK_CUDA(cudaStreamSynchronize(stage_s[k]));
            }
        }

        out_state.resize((size_t) (kStages * kD));
        out_kv.resize((size_t) (kStages * kTotalElems));
        out_final_rows.resize((size_t) kTotalElems);
        for (int k = 0; k < kStages; ++k) {
            CHECK_CUDA(cudaMemcpy(out_state.data() + k * kD, d_gdn[k], (size_t) kD * sizeof(float), cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(out_kv.data() + k * kTotalElems, d_kv[k], (size_t) kTotalElems * sizeof(float), cudaMemcpyDeviceToHost));
        }
        CHECK_CUDA(cudaMemcpy(out_final_rows.data(), d_rows[kStages], (size_t) kTotalElems * sizeof(float), cudaMemcpyDeviceToHost));

        cudaFree(d_in);
        for (int k = 0; k < kStages; ++k) {
            cudaFree(d_rows[k + 1]);
            cudaFree(d_gdn[k]);
            cudaFree(d_kv[k]);
        }
        return true;
    };

    std::vector<float> s_cont, kv_cont, r_cont;
    std::vector<float> s_yld, kv_yld, r_yld;
    bool ok = run_4stage(false, s_cont, kv_cont, r_cont) &&
              run_4stage(true, s_yld, kv_yld, r_yld);
    if (ok) {
        const bool state_eq = std::memcmp(s_cont.data(), s_yld.data(), s_cont.size() * sizeof(float)) == 0;
        const bool kv_eq = std::memcmp(kv_cont.data(), kv_yld.data(), kv_cont.size() * sizeof(float)) == 0;
        const bool rows_eq = std::memcmp(r_cont.data(), r_yld.data(), r_cont.size() * sizeof(float)) == 0;
        if (!state_eq || !kv_eq || !rows_eq) {
            std::fprintf(stderr, "FAIL: yielded super-chunk != continuous (state=%d kv=%d rows=%d)\n",
                         state_eq ? 1 : 0, kv_eq ? 1 : 0, rows_eq ? 1 : 0);
            ok = false;
        }
    }

    for (int k = 0; k < kStages; ++k) cudaStreamDestroy(stage_s[k]);
    if (ok) std::printf("[PASS] test_byield_yielded_superchunk_zero_ulp (4-stage GDN+QSA+R 0-ULP exact)\n");
    return ok;
}

// Test 6: run_chunk_len single source of truth — main loop T == PLE lookahead T1 across adaptive tail-merge & Merkle boundaries
static bool test_byield_run_chunk_len_ple_parity() {
    using strata::prefill::Prefill;
    const std::vector<int64_t> no_roots;
    auto verify_schedule = [&](const char* label, int64_t pos0, int64_t n, int64_t C, int64_t base_C,
                               bool adaptive_micro, bool merkle_active, int64_t merkle_step,
                               const std::vector<int64_t>& roots,
                               bool fused_bufs, int64_t stream_all_min_tok, int64_t tail_room_tok,
                               const std::vector<int64_t>& expected) -> bool {
        auto chunk_len = [&](int64_t off) -> int64_t {
            return Prefill::resolve_run_chunk_len(pos0, off, n, C, base_C,
                                                  /*is_first=*/true, adaptive_micro,
                                                  merkle_active, merkle_step, roots,
                                                  fused_bufs, stream_all_min_tok, tail_room_tok);
        };
        std::vector<int64_t> got;
        int64_t prefetched_T1 = -1;
        for (int64_t c0 = 0; c0 < n;) {
            const int64_t T = chunk_len(c0);
            if (T <= 0 || c0 + T > n) {
                std::fprintf(stderr, "FAIL [%s]: invalid T=%lld at c0=%lld n=%lld\n",
                             label, (long long) T, (long long) c0, (long long) n);
                return false;
            }
            if (fused_bufs && T < stream_all_min_tok && T > tail_room_tok) {
                std::fprintf(stderr, "FAIL [%s]: fused_bufs tail-room violation T=%lld at c0=%lld (min=%lld tail=%lld)\n",
                             label, (long long) T, (long long) c0,
                             (long long) stream_all_min_tok, (long long) tail_room_tok);
                return false;
            }
            if (prefetched_T1 >= 0 && prefetched_T1 != T) {
                std::fprintf(stderr, "FAIL [%s]: PLE lookahead mismatch at c0=%lld: T=%lld != T1=%lld\n",
                             label, (long long) c0, (long long) T, (long long) prefetched_T1);
                return false;
            }
            got.push_back(T);
            prefetched_T1 = (c0 + T < n) ? chunk_len(c0 + T) : -1;
            c0 += T;
        }
        if (got != expected) {
            std::fprintf(stderr, "FAIL [%s]: unexpected chunk schedule (got %zu chunks, expected %zu)\n",
                         label, got.size(), expected.size());
            return false;
        }
        return true;
    };

    // 1) n=4155, C=2048, base_C=4096 (non-Merkle adaptive tail-merge: 2048 + 2107; T == T1 == 2107 at c0=2048)
    if (!verify_schedule("non_merkle_4155", 0, 4155, 2048, 4096, true, false, 2048, no_roots,
                         false, 0, 0, {2048, 2107})) return false;
    // 2) n=4155, C=2048, base_C=4096 (Merkle active, step=2048: hits 4096 boundary -> 2048 + 2048 + 59; T == T1)
    if (!verify_schedule("merkle_4155", 0, 4155, 2048, 4096, true, true, 2048, no_roots,
                         false, 0, 0, {2048, 2048, 59})) return false;
    // 3) n=3128, C=1024, base_C=4096 (Merkle active, step=2048: hits 2048 boundary, tail-merges final 1024+56=1080)
    if (!verify_schedule("merkle_3128_tail", 0, 3128, 1024, 4096, true, true, 2048, no_roots,
                         false, 0, 0, {1024, 1024, 1080})) return false;
    // 4) n=4155, C=2048, base_C=4096 (adaptive off: 2048 + 2048 + 59; T == T1)
    if (!verify_schedule("no_adaptive_4155", 0, 4155, 2048, 4096, false, false, 2048, no_roots,
                         false, 0, 0, {2048, 2048, 59})) return false;
    // 5) n=4155, C=2048, base_C=4096 (Merkle + fused_bufs where tail=59 is forbidden -> 2048 + 2107; T == T1)
    if (!verify_schedule("merkle_fused_4155", 0, 4155, 2048, 4096, true, true, 2048, no_roots,
                         true, 128, 32, {2048, 2107})) return false;
    // 6) Non-2K-aligned resumed pos0 with fused_bufs where merkle_cap=32 < merkle_T=2048 -> must merge tail (2155)
    if (!verify_schedule("merkle_fused_resumed_2016", 2016, 2155, 2048, 4096, true, true, 2048, no_roots,
                         true, 128, 32, {2155})) return false;
    if (!verify_schedule("merkle_fused_resumed_2016_1536", 2016, 2155, 2048, 4096, true, true, 2048, no_roots,
                         true, 1536, 64, {2155})) return false;
    // 7) Cold prompt with <2K semantic root={32} and fused_bufs -> merkle_cap=32 < merkle_T=2048 -> merge tail (2155)
    const std::vector<int64_t> root32 = {32};
    if (!verify_schedule("merkle_fused_root32_2155", 0, 2155, 2048, 4096, true, true, 2048, root32,
                         true, 128, 32, {2155})) return false;
    // 8) Multi-chunk C=1024 from pos0=2016 with n=5200 and fused_bufs -> tail 80 merged into final 1104 (zero violation)
    if (!verify_schedule("merkle_fused_resumed_5200_c1024", 2016, 5200, 1024, 4096, true, true, 2048, no_roots,
                         true, 128, 32, {1024, 1024, 1024, 1024, 1104})) return false;
    // 9) Non-2K-aligned pos0=960, n=5200, C=1024 with fused_bufs where merkle_T <= merkle_cap < rem -> tail 80 merged into 1104
    if (!verify_schedule("merkle_fused_resumed_960_5200_c1024", 960, 5200, 1024, 4096, true, true, 2048, no_roots,
                         true, 128, 32, {1024, 1024, 1024, 1024, 1104})) return false;
    // 10) Non-2K-aligned pos0=1967, n=2155, C=1024 with fused_bufs where merkle_T <= merkle_cap < rem -> tail 107 merged into 1131
    if (!verify_schedule("merkle_fused_resumed_1967_2155_c1024", 1967, 2155, 1024, 4096, true, true, 2048, no_roots,
                         true, 128, 32, {1024, 1131})) return false;

    std::printf("[PASS] test_byield_run_chunk_len_ple_parity (T == T1 + fused_bufs tail-room across adaptive & Merkle)\n");
    return true;
}

bool test_merkle_per_chunk_sync_gating() {
    using strata::prefill::Prefill;
    const std::vector<int64_t> no_roots;
    const std::vector<int64_t> sem_roots = {512, 1536};
    const std::function<bool(int64_t)> no_pred;
    const std::function<bool(int64_t)> cold_pred = [](int64_t) { return false; };
    const std::function<bool(int64_t)> capture_at_4096 = [](int64_t mdone) { return mdone == 4096 || mdone == 512; };

    // 1) merkle_active == false -> never forces sync
    if (Prefill::merkle_chunk_needs_sync(false, 2048, 2048, no_roots, no_pred)) {
        std::fprintf(stderr, "FAIL merkle_sync: merkle_active=false returned true\n");
        return false;
    }
    // 2) Non-boundary chunks NEVER force sync (even with null predicate or capture-all predicate)
    for (int64_t mdone : {(int64_t) 512, (int64_t) 1024, (int64_t) 3072, (int64_t) 172093}) {
        if (Prefill::merkle_chunk_needs_sync(true, mdone, 2048, no_roots, no_pred)) {
            std::fprintf(stderr, "FAIL merkle_sync: non-boundary %lld forced sync\n", (long long) mdone);
            return false;
        }
    }
    // 3) Cold 131K prefill: every 2048-tok chunk is a Merkle boundary, but cold_pred returns false -> 0 syncs!
    int syncs_cold = 0;
    for (int64_t c = 1; c <= 84; ++c) {
        if (Prefill::merkle_chunk_needs_sync(true, c * 2048, 2048, no_roots, cold_pred)) ++syncs_cold;
    }
    if (syncs_cold != 0) {
        std::fprintf(stderr, "FAIL merkle_sync: cold 131K forced %d syncs (expected 0)\n", syncs_cold);
        return false;
    }
    // 4) Conservative default (no predicate): boundary forces sync, non-boundary does not
    if (!Prefill::merkle_chunk_needs_sync(true, 2048, 2048, no_roots, no_pred) ||
        !Prefill::merkle_chunk_needs_sync(true, 4096, 2048, no_roots, no_pred)) {
        std::fprintf(stderr, "FAIL merkle_sync: null predicate did not sync at 2K boundary\n");
        return false;
    }
    // 5) Selective warm/follower capture + semantic root: ONLY matching capture boundaries force sync
    if (Prefill::merkle_chunk_needs_sync(true, 2048, 2048, sem_roots, capture_at_4096) ||
        !Prefill::merkle_chunk_needs_sync(true, 4096, 2048, sem_roots, capture_at_4096) ||
        !Prefill::merkle_chunk_needs_sync(true, 512, 2048, sem_roots, capture_at_4096) ||
        Prefill::merkle_chunk_needs_sync(true, 1536, 2048, sem_roots, capture_at_4096)) {
        std::fprintf(stderr, "FAIL merkle_sync: selective capture gating mismatch\n");
        return false;
    }
    std::printf("[PASS] test_merkle_per_chunk_sync_gating (0 cold syncs, exact boundary+capture gating)\n");
    return true;
}

__global__ void test_spin_wait_flag_ge_kernel(const volatile uint32_t* flag, uint32_t want,
                                              uint32_t* out_done) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        while (*flag < want) {
        }
        if (out_done != nullptr) *out_done = 1u;
    }
}

static bool test_verify_ple_flag_before_launch_and_noblock_sync() {
    using strata::core::Verifier;
    // 1) Exhaustive 16-case truth table for Verifier::should_publish_ar_ple_before_launch.
    for (int mask = 0; mask < 16; ++mask) {
        const bool ar = (mask & 1) != 0;
        const bool ple_ready = (mask & 2) != 0;
        const bool ple_stage = (mask & 4) != 0;
        const bool ple_pending = (mask & 8) != 0;
        const bool expect = ar && ple_ready && ple_stage && !ple_pending;
        if (Verifier::should_publish_ar_ple_before_launch(ar, ple_ready, ple_stage, ple_pending) != expect) {
            std::fprintf(stderr, "FAIL verify_ple_flag: truth table mismatch at mask=%d\n", mask);
            return false;
        }
    }

    // 2) Real CUDA graph wait_flag_ge(m_flag, 1) on a non-blocking ver_stream reproducing the
    //    concurrent multi-request deadlock pattern (BADMIT pump(true) -> BGENB under PF_NOBLOCK_SYNC=1).
    uint32_t* h_flag = nullptr;
    uint32_t* m_flag = nullptr;
    uint32_t* d_done = nullptr;
    uint32_t* d_aux = nullptr;
    cudaStream_t ver_stream = nullptr;
    cudaStream_t main_stream = nullptr;
    CHECK_CUDA(cudaHostAlloc(&h_flag, 64, cudaHostAllocMapped));
    CHECK_CUDA(cudaHostGetDevicePointer(&m_flag, h_flag, 0));
    CHECK_CUDA(cudaMalloc(&d_done, sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_aux, 4096));
    CHECK_CUDA(cudaStreamCreateWithFlags(&ver_stream, cudaStreamNonBlocking));
    CHECK_CUDA(cudaStreamCreateWithFlags(&main_stream, cudaStreamNonBlocking));

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CHECK_CUDA(cudaStreamBeginCapture(ver_stream, cudaStreamCaptureModeThreadLocal));
    test_spin_wait_flag_ge_kernel<<<1, 1, 0, ver_stream>>>(m_flag, 1u, d_done);
    CHECK_CUDA(cudaStreamEndCapture(ver_stream, &graph));
    CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    // Case A: Publishing *h_flag = 1 BEFORE cudaGraphLaunch allows immediate cudaDeviceSynchronize() with 0 stall.
    *(volatile uint32_t*) h_flag = 0u;
    CHECK_CUDA(cudaMemsetAsync(d_done, 0, sizeof(uint32_t), ver_stream));
    CHECK_CUDA(cudaStreamSynchronize(ver_stream));
    std::atomic<bool> wd_done{false};
    std::atomic<bool> wd_tripped{false};
    std::thread wd_a([&] {
        for (int i = 0; i < 1000 && !wd_done.load(std::memory_order_acquire); ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        if (!wd_done.load(std::memory_order_acquire)) {
            wd_tripped.store(true, std::memory_order_release);
            *(volatile uint32_t*) h_flag = 1u;
        }
    });
    if (Verifier::should_publish_ar_ple_before_launch(true, true, true, false)) {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        *(volatile uint32_t*) h_flag = 1u;
    }
    CHECK_CUDA(cudaGraphLaunch(exec, ver_stream));
    CHECK_CUDA(cudaDeviceSynchronize());
    wd_done.store(true, std::memory_order_release);
    wd_a.join();
    uint32_t h_done = 0u;
    CHECK_CUDA(cudaMemcpy(&h_done, d_done, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    if (wd_tripped.load() || h_done != 1u) {
        std::fprintf(stderr, "FAIL verify_ple_flag: Case A pre-launch publish stalled/incomplete\n");
        return false;
    }

    // Case B: While ver_stream is HELD spinning (*h_flag == 0), non-blocking main_stream work + sync
    //         completes immediately without deadlocking against ver_stream.
    *(volatile uint32_t*) h_flag = 0u;
    CHECK_CUDA(cudaMemsetAsync(d_done, 0, sizeof(uint32_t), ver_stream));
    CHECK_CUDA(cudaStreamSynchronize(ver_stream));
    wd_done.store(false, std::memory_order_release);
    wd_tripped.store(false, std::memory_order_release);
    std::thread wd_b([&] {
        for (int i = 0; i < 1000 && !wd_done.load(std::memory_order_acquire); ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        if (!wd_done.load(std::memory_order_acquire)) {
            wd_tripped.store(true, std::memory_order_release);
            *(volatile uint32_t*) h_flag = 1u;
        }
    });
    CHECK_CUDA(cudaGraphLaunch(exec, ver_stream));
    CHECK_CUDA(cudaMemsetAsync(d_aux, 0x5A, 4096, main_stream));
    CHECK_CUDA(cudaStreamSynchronize(main_stream));
    const bool still_held = (*(volatile uint32_t*) h_flag == 0u);
    std::atomic_thread_fence(std::memory_order_seq_cst);
    *(volatile uint32_t*) h_flag = 1u;
    CHECK_CUDA(cudaStreamSynchronize(ver_stream));
    wd_done.store(true, std::memory_order_release);
    wd_b.join();

    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(main_stream);
    cudaStreamDestroy(ver_stream);
    cudaFree(d_aux);
    cudaFree(d_done);
    cudaFreeHost(h_flag);
    if (wd_tripped.load() || !still_held) {
        std::fprintf(stderr, "FAIL verify_ple_flag: Case B main_stream blocked on held ver_stream\n");
        return false;
    }
    std::printf("[PASS] test_verify_ple_flag_before_launch_and_noblock_sync (16/16 truth table + graph pre-launch publish + concurrent main_stream)\n");
    return true;
}

#endif

}  // namespace

int main() {
    int dev_cnt = 0;
    if (cudaGetDeviceCount(&dev_cnt) != cudaSuccess || dev_cnt <= 0) {
        std::fprintf(stderr, "prefill_noblock_sync_byield_parity: no CUDA device available\n");
        return 1;
    }
    bool all_ok = true;
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    all_ok &= test_noblock_three_slot_q8_ring();
    all_ok &= test_noblock_double_buf_sn_lt_128();
    all_ok &= test_noblock_two_phase_slot_ready();
    all_ok &= test_byield_adaptive_chunking_and_priorities();
    all_ok &= test_byield_yielded_superchunk_zero_ulp();
    all_ok &= test_byield_run_chunk_len_ple_parity();
    all_ok &= test_merkle_per_chunk_sync_gating();
    all_ok &= test_verify_ple_flag_before_launch_and_noblock_sync();
#else
    std::printf("prefill_noblock_sync_byield_parity: non-Qwen4 build (preprocessor-identical no-op)\n");
#endif
    std::printf("prefill_noblock_sync_byield_parity: %s\n", all_ok ? "OK" : "FAILED");
    return all_ok ? 0 : 1;
}
