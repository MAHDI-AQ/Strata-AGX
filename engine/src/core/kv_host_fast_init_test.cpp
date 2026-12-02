// kv_host_fast_init_test: CPU-only parity & concurrency tests for STRATA_KV_HOST_FAST_INIT
// (kv_host_backfill_blocks math across -1 / 0 / from_token / nb==0 and pin_budget.hpp
// unlocked parallel cudaHostAlloc + reserve/error/exception re-lock safety).
// Guards <cuda_runtime.h> via STRATA_PIN_BUDGET_MOCK_CUDA so CUDA-less CI runners build & run cleanly.

#define STRATA_PIN_BUDGET_MOCK_CUDA 1

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <set>
#include <stdexcept>
#include <thread>
#include <vector>

enum cudaError_t : int {
    cudaSuccess = 0,
    cudaErrorMemoryAllocation = 2,
    cudaErrorInvalidValue = 11,
};

static constexpr unsigned cudaHostAllocPortable = 1u;
static constexpr unsigned cudaHostAllocMapped = 2u;
static constexpr unsigned cudaHostRegisterPortable = 1u;

namespace mock_cuda {
std::atomic<int> inflight{0};
std::atomic<int> peak_inflight{0};
std::atomic<int> get_last_err_calls{0};
std::atomic<int> alloc_calls{0};
std::atomic<int> free_calls{0};
std::atomic<int> fail_next{0};
std::atomic<bool> throw_next{false};
std::atomic<int> barrier_target{0};
std::atomic<int> hold_ms{0};
std::atomic<uint64_t> next_handle{0x10000000ULL};

std::mutex live_mu;
std::set<uintptr_t> live_handles;

std::mutex bar_mu;
std::condition_variable bar_cv;
int bar_arrived = 0;
int bar_generation = 0;

void reset() {
    inflight.store(0);
    peak_inflight.store(0);
    get_last_err_calls.store(0);
    alloc_calls.store(0);
    free_calls.store(0);
    fail_next.store(0);
    throw_next.store(false);
    barrier_target.store(0);
    hold_ms.store(0);
    {
        std::lock_guard<std::mutex> lk(live_mu);
        live_handles.clear();
    }
    {
        std::lock_guard<std::mutex> lk(bar_mu);
        bar_arrived = 0;
        ++bar_generation;
    }
}

size_t live_count() {
    std::lock_guard<std::mutex> lk(live_mu);
    return live_handles.size();
}
}  // namespace mock_cuda

inline cudaError_t cudaHostAlloc(void** p, size_t /*bytes*/, unsigned /*flags*/) {
    mock_cuda::alloc_calls.fetch_add(1);
    const int cur = mock_cuda::inflight.fetch_add(1) + 1;
    int prev_peak = mock_cuda::peak_inflight.load();
    while (cur > prev_peak && !mock_cuda::peak_inflight.compare_exchange_weak(prev_peak, cur)) {}

    struct InflightDec {
        ~InflightDec() { mock_cuda::inflight.fetch_sub(1); }
    } dec;

    const int target = mock_cuda::barrier_target.load();
    if (target > 1) {
        std::unique_lock<std::mutex> lk(mock_cuda::bar_mu);
        const int gen = mock_cuda::bar_generation;
        if (++mock_cuda::bar_arrived >= target) {
            mock_cuda::bar_arrived = 0;
            ++mock_cuda::bar_generation;
            mock_cuda::bar_cv.notify_all();
        } else {
            mock_cuda::bar_cv.wait_for(lk, std::chrono::milliseconds(1500),
                                       [&] { return mock_cuda::bar_generation != gen; });
        }
    }

    const int ms = mock_cuda::hold_ms.load();
    if (ms > 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(ms));
    }

    if (mock_cuda::throw_next.exchange(false)) {
        throw std::runtime_error("injected mock cudaHostAlloc exception");
    }

    int fn = mock_cuda::fail_next.load();
    while (fn > 0) {
        if (mock_cuda::fail_next.compare_exchange_weak(fn, fn - 1)) {
            return cudaErrorMemoryAllocation;
        }
    }

    if (p == nullptr) return cudaErrorInvalidValue;
    const uintptr_t h = (uintptr_t) mock_cuda::next_handle.fetch_add(0x1000ULL);
    {
        std::lock_guard<std::mutex> lk(mock_cuda::live_mu);
        mock_cuda::live_handles.insert(h);
    }
    *p = reinterpret_cast<void*>(h);
    return cudaSuccess;
}

inline cudaError_t cudaFreeHost(void* p) {
    if (p != nullptr) {
        mock_cuda::free_calls.fetch_add(1);
        const uintptr_t h = reinterpret_cast<uintptr_t>(p);
        std::lock_guard<std::mutex> lk(mock_cuda::live_mu);
        if (mock_cuda::live_handles.erase(h) != 1) return cudaErrorInvalidValue;
    }
    return cudaSuccess;
}

inline cudaError_t cudaHostRegister(void* p, size_t /*bytes*/, unsigned /*flags*/) {
    return p != nullptr ? cudaSuccess : cudaErrorInvalidValue;
}

inline cudaError_t cudaHostUnregister(void* /*p*/) {
    return cudaSuccess;
}

inline cudaError_t cudaGetLastError() {
    mock_cuda::get_last_err_calls.fetch_add(1);
    return cudaSuccess;
}

#include "strata/core/pin_budget.hpp"
#include "strata/core/conversation_stage_guard.hpp"

#ifdef _WIN32
#define SETENV(k, v) _putenv_s(k, v)
#else
#define SETENV(k, v) setenv(k, v, 1)
#endif

static int g_fail = 0;
#define CHECK(c)                                                                                      \
    do {                                                                                              \
        if (!(c)) {                                                                                   \
            std::fprintf(stderr, "FAIL %s:%d  %s\n", __FILE__, __LINE__, #c);                         \
            ++g_fail;                                                                                 \
        }                                                                                             \
    } while (0)

static void test_backfill_blocks_parity() {
    using strata::core::kv_host_backfill_blocks;
    // Production 8x512k_288k QSA geometry: max_cells = 524288, n_slots = 73728 (294912 / 4), page_size = 4.
    const int64_t max_cells = 524288;
    const int64_t n_slots = 73728;
    const int64_t page_size = 4;

    // 1. flag = 0 (fast_init = false): ignores backfill_upto completely, byte-identical to upto.
    CHECK(kv_host_backfill_blocks(max_cells, n_slots, page_size, 400000, -1, false) == 73728);
    CHECK(kv_host_backfill_blocks(max_cells, n_slots, page_size, 400000, 0, false) == 73728);
    CHECK(kv_host_backfill_blocks(max_cells, n_slots, page_size, 400000, 1024, false) == 73728);
    CHECK(kv_host_backfill_blocks(max_cells, n_slots, page_size, 100, 0, false) == 25);
    CHECK(kv_host_backfill_blocks(max_cells, n_slots, page_size, 101, 0, false) == 26);
    CHECK(kv_host_backfill_blocks(max_cells, n_slots, page_size, 0, -1, false) == 0);

    // 2. flag = 1 (fast_init = true):
    // - backfill_upto = -1 preserves full upto backfill (e.g. live source session or active decode crossing 294K).
    CHECK(kv_host_backfill_blocks(max_cells, n_slots, page_size, 400000, -1, true) == 73728);
    CHECK(kv_host_backfill_blocks(max_cells, n_slots, page_size, 100, -1, true) == 25);

    // - backfill_upto = 0 produces nb == 0 (skips sync/stream/backfill on cold & full-snapshot overwrite sites).
    CHECK(kv_host_backfill_blocks(max_cells, n_slots, page_size, 400000, 0, true) == 0);
    CHECK(kv_host_backfill_blocks(max_cells, n_slots, page_size, 294913, 0, true) == 0);

    // - backfill_upto = from_token (copy_to_slot / warm BADMIT t.pfx / segmented read `at`):
    CHECK(kv_host_backfill_blocks(max_cells, n_slots, page_size, 400000, 0, true) == 0);
    CHECK(kv_host_backfill_blocks(max_cells, n_slots, page_size, 300000, 100, true) == 25);
    CHECK(kv_host_backfill_blocks(max_cells, n_slots, page_size, 300000, 101, true) == 26);
    CHECK(kv_host_backfill_blocks(max_cells, n_slots, page_size, 300000, 290000, true) == 72500);
    // Clamped to n_slots when from_token >= n_slots * page_size.
    CHECK(kv_host_backfill_blocks(max_cells, n_slots, page_size, 400000, 350000, true) == 73728);
    // Clamped to upto if caller passes backfill_upto > upto.
    CHECK(kv_host_backfill_blocks(max_cells, n_slots, page_size, 1000, 500000, true) == 250);
    // Degenerate geometry guards.
    CHECK(kv_host_backfill_blocks(0, n_slots, page_size, 400000, -1, true) == 0);
    CHECK(kv_host_backfill_blocks(max_cells, 0, page_size, 400000, -1, true) == 0);
    CHECK(kv_host_backfill_blocks(max_cells, n_slots, 0, 400000, -1, true) == 0);
}

static void test_pin_budget_concurrency_and_safety() {
    using namespace strata::core;
    auto& s = pin_detail::st();

    {
        std::lock_guard<std::mutex> lk(s.mu);
        s.sim_budget = 0;
        s.sim_used = 0;
        s.sim_peak = 0;
        s.sim_ptrs.clear();
        s.soft = nullptr;
        s.soft_bytes = 0;
        s.hard = nullptr;
        s.hard_bytes = 0;
        s.hard_retries = 0;
    }

    // 1. Default flag = 0: s.mu stays locked around cudaHostAlloc (peak_inflight == 1).
    SETENV("STRATA_KV_HOST_FAST_INIT", "0");
    CHECK(!kv_host_fast_init_enabled());
    mock_cuda::reset();
    mock_cuda::hold_ms.store(15);
    {
        std::vector<void*> ptrs(4, nullptr);
        std::vector<std::thread> ts;
        for (size_t i = 0; i < 4; ++i) {
            ts.emplace_back([&, i] {
                CHECK(host_alloc_guarded(&ptrs[i], 4096, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess);
            });
        }
        for (auto& t : ts) t.join();
        CHECK(mock_cuda::peak_inflight.load() == 1);
        for (void* p : ptrs) {
            CHECK(p != nullptr);
            CHECK(cudaFreeHost(p) == cudaSuccess);
        }
        CHECK(mock_cuda::live_count() == 0);
    }

    // 2. STRATA_KV_HOST_FAST_INIT = 1 with sim_budget == 0 && !soft && !hard:
    //    4 threads enter cudaHostAlloc simultaneously (barrier_target = 4 => peak_inflight == 4).
    SETENV("STRATA_KV_HOST_FAST_INIT", "1");
    CHECK(kv_host_fast_init_enabled());
    mock_cuda::reset();
    mock_cuda::barrier_target.store(4);
    {
        std::vector<void*> ptrs(4, nullptr);
        std::vector<std::thread> ts;
        for (size_t i = 0; i < 4; ++i) {
            ts.emplace_back([&, i] {
                CHECK(host_alloc_guarded(&ptrs[i], 8192, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess);
            });
        }
        for (auto& t : ts) t.join();
        CHECK(mock_cuda::peak_inflight.load() == 4);
        for (void* p : ptrs) {
            CHECK(p != nullptr);
            CHECK(cudaFreeHost(p) == cudaSuccess);
        }
        CHECK(mock_cuda::live_count() == 0);
    }

    // 3. Error & exception safety on unlocked path (mutex re-locked and released cleanly, zero deadlock).
    mock_cuda::reset();
    mock_cuda::fail_next.store(1);
    {
        void* p = nullptr;
        CHECK(host_alloc_guarded(&p, 4096, cudaHostAllocMapped) == cudaErrorMemoryAllocation);
        CHECK(p == nullptr);
        CHECK(mock_cuda::get_last_err_calls.load() >= 1);
        CHECK(mock_cuda::live_count() == 0);
    }
    mock_cuda::reset();
    mock_cuda::throw_next.store(true);
    {
        void* p = nullptr;
        bool caught = false;
        try {
            (void) host_alloc_guarded(&p, 4096, cudaHostAllocMapped);
        } catch (const std::runtime_error&) {
            caught = true;
        }
        CHECK(caught);
        // Verify s.mu is NOT left locked after stack unwinding.
        CHECK(host_alloc_guarded(&p, 4096, cudaHostAllocMapped) == cudaSuccess);
        CHECK(p != nullptr);
        CHECK(cudaFreeHost(p) == cudaSuccess);
        CHECK(mock_cuda::live_count() == 0);
    }

    // 4. When sim_budget != 0 or reserves exist, STRATA_KV_HOST_FAST_INIT=1 stays serialized & exact.
    mock_cuda::reset();
    {
        std::lock_guard<std::mutex> lk(s.mu);
        s.sim_budget = 64u << 20;
        s.sim_used = 0;
        s.sim_peak = 0;
        s.sim_ptrs.clear();
        void* hres = nullptr;
        CHECK(pin_detail::alloc_locked(s, &hres, 16u << 20, cudaHostAllocPortable) == cudaSuccess);
        s.hard = hres;
        s.hard_bytes = 16u << 20;
    }
    {
        void* big = nullptr;
        CHECK(host_alloc_guarded(&big, 56u << 20, cudaHostAllocMapped) == cudaSuccess);
        CHECK(big != nullptr);
        CHECK(s.hard == nullptr);
        CHECK(s.hard_retries == 1);
        CHECK(s.sim_used == (56u << 20));
        {
            std::lock_guard<std::mutex> lk(s.mu);
            pin_detail::free_locked(s, big);
            CHECK(s.sim_used == 0);
            s.sim_budget = 0;
        }
        CHECK(mock_cuda::live_count() == 0);
    }
    SETENV("STRATA_KV_HOST_FAST_INIT", "0");
}

static void test_multistage_restore_prefix_guard() {
    using strata::core::SavedConversation;
    using strata::core::conversation_stage_split_allowed;

    // Single-GPU snapshot (empty stage_images): allowed on both reference and pointer overloads.
    SavedConversation single_img;
    single_img.live.ids = {1, 2, 3, 4};
    std::string err;
    CHECK(conversation_stage_split_allowed(single_img, true, err));
    CHECK(err.empty());
    CHECK(conversation_stage_split_allowed(single_img, false, err));
    CHECK(err.empty());

    // Multi-stage Stage 0 root image (non-empty stage_images):
    // - Pointer-draft per-stage overload (single_session_form = false) MUST pass!
    // - Single-session reference overload (single_session_form = true) MUST reject!
    SavedConversation stage0_img;
    stage0_img.live.ids = {10, 20, 30, 40};
    stage0_img.stage_images.resize(3);
    err.clear();
    CHECK(conversation_stage_split_allowed(stage0_img, false, err));
    CHECK(err.empty());
    CHECK(!conversation_stage_split_allowed(stage0_img, true, err));
    CHECK(err.find("a layer split's image restored as a single session") != std::string::npos);
}

int main() {
    test_backfill_blocks_parity();
    test_pin_budget_concurrency_and_safety();
    test_multistage_restore_prefix_guard();
    if (g_fail != 0) {
        std::fprintf(stderr, "kv_host_fast_init_test: %d FAILED\n", g_fail);
        return 1;
    }
    std::printf("kv_host_fast_init_test: OK\n");
    return 0;
}
