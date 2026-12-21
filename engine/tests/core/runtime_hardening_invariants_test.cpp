// Host CPU-only unit tests for runtime hardening invariants:
//   1. SlotQsaPtrs full dirty-check & copy invariance (including resident VRAM pool rebinds
//      and padding-byte immunity).
//   2. Multi-layer GDN ping-pong sync host_cur_buf clearing policy.
//   3. OnDevice TLS CUDA device cache invariance & forced resynchronization.
//   4. ScopedCaptureRelaxed RAII capture-mode exchange, nv8211_device capture safety,
//      and cuda_is_capture_error classification.

#include <cuda_runtime.h>

#include "strata/core/cuda_capture_guard.hpp"
#include "strata/core/nv8211.hpp"
#include "strata/core/on_device.hpp"
#include "strata/kernels/batch_meta.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>

namespace {

int g_fails = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fails;
    }
}

template <typename T>
T* fake_ptr(uintptr_t v) noexcept {
    return reinterpret_cast<T*>(v);
}

strata::kernels::SlotQsaPtrs make_base_slot_qsa_ptrs() noexcept {
    strata::kernels::SlotQsaPtrs p{};
    p.attn_pools.k_pool = fake_ptr<const uint16_t>(0x1000);
    p.attn_pools.v_pool = fake_ptr<const uint16_t>(0x1100);
    p.attn_pools.k_q = fake_ptr<const int8_t>(0x1200);
    p.attn_pools.v_q = fake_ptr<const int8_t>(0x1300);
    p.attn_pools.k_scale = fake_ptr<const uint16_t>(0x1400);
    p.attn_pools.v_scale = fake_ptr<const uint16_t>(0x1500);
    p.attn_pools.k_q4 = fake_ptr<const uint8_t>(0x1600);
    p.attn_pools.v_q4 = fake_ptr<const uint8_t>(0x1700);
    p.attn_pools.page_table = fake_ptr<const int32_t>(0x1800);
#if defined(STRATA_KV_FP8)
    p.attn_pools.fp8 = false;
#endif
    p.map.page_table = fake_ptr<int32_t>(0x2000);
    p.map.slot_block = fake_ptr<int32_t>(0x2100);
    p.map.slot_stamp = fake_ptr<int32_t>(0x2200);
    p.map.slot_ref = fake_ptr<int32_t>(0x2300);
    p.map.ctl = fake_ptr<int32_t>(0x2400);
    p.map.miss_block = fake_ptr<int32_t>(0x2500);
    p.map.miss_slot = fake_ptr<int32_t>(0x2600);
    p.map.n_blocks = 1024;
    p.map.n_slots = 512;
    p.host.k_pool = nullptr;
    p.host.v_pool = nullptr;
    p.host.k_q = nullptr;
    p.host.v_q = nullptr;
    p.host.k_scale = nullptr;
    p.host.v_scale = nullptr;
    p.host.k_q4 = nullptr;
    p.host.v_q4 = nullptr;
    p.idx_pooled = fake_ptr<const float>(0x3000);
    p.idx_dead = fake_ptr<const float>(0x3100);
    p.idx_tail = fake_ptr<float>(0x3200);
    p.idx_block_pos = fake_ptr<int32_t>(0x3300);
    p.tail_snap = fake_ptr<float>(0x3400);
    p.max_cells = 32768;
    p.idx_pooled_fp16 = 0;
    p.kv_hybrid = 0;
    p.kv_mode = 0;  // resident VRAM (host.* == nullptr)
#ifdef STRATA_Q4_OPT
    p.idx_pooled_paged = 0;
    p.idx_pooled_fp8 = 0;
#endif
    return p;
}

void test_slot_qsa_ptrs_sync() {
    using strata::kernels::SlotQsaPtrs;
    using strata::kernels::slot_qsa_ptrs_equal;
    using strata::kernels::slot_qsa_ptrs_sync_entry;

    const SlotQsaPtrs base = make_base_slot_qsa_ptrs();

    // 1. Padding-byte immunity: differing raw storage bytes before field assignment must compare equal.
    alignas(SlotQsaPtrs) unsigned char storage_a[sizeof(SlotQsaPtrs)];
    alignas(SlotQsaPtrs) unsigned char storage_b[sizeof(SlotQsaPtrs)];
    std::memset(storage_a, 0xAA, sizeof(storage_a));
    std::memset(storage_b, 0x55, sizeof(storage_b));
    SlotQsaPtrs* pad_a = ::new (static_cast<void*>(storage_a)) SlotQsaPtrs{};
    SlotQsaPtrs* pad_b = ::new (static_cast<void*>(storage_b)) SlotQsaPtrs{};
    *pad_a = base;
    *pad_b = base;
    check(slot_qsa_ptrs_equal(*pad_a, *pad_b), "SlotQsaPtrs equal ignores struct padding bytes");
    check(!slot_qsa_ptrs_sync_entry(*pad_a, *pad_b), "SlotQsaPtrs identical sync returns false");
    pad_a->~SlotQsaPtrs();
    pad_b->~SlotQsaPtrs();

    // 2. Mutating EVERY single field one by one (starting from resident VRAM kv_mode == 0, host == null)
    //    must trigger dirty=true, update cur completely, and then return dirty=false on repeat sync.
    auto check_mut = [&](const char* label, auto mutate) {
        SlotQsaPtrs cur = base;
        SlotQsaPtrs next = base;
        mutate(next);
        const bool dirty1 = slot_qsa_ptrs_sync_entry(cur, next);
        check(dirty1, label);
        check(slot_qsa_ptrs_equal(cur, next), label);
        const bool dirty2 = slot_qsa_ptrs_sync_entry(cur, next);
        check(!dirty2, label);
    };

    // Resident VRAM attn_pools rebinds (all host.* remain nullptr, kv_mode remains 0)
    check_mut("attn_pools.k_pool rebind", [](SlotQsaPtrs& p) { p.attn_pools.k_pool = fake_ptr<const uint16_t>(0x9000); });
    check_mut("attn_pools.v_pool rebind", [](SlotQsaPtrs& p) { p.attn_pools.v_pool = fake_ptr<const uint16_t>(0x9100); });
    check_mut("attn_pools.k_q rebind", [](SlotQsaPtrs& p) { p.attn_pools.k_q = fake_ptr<const int8_t>(0x9200); });
    check_mut("attn_pools.v_q rebind", [](SlotQsaPtrs& p) { p.attn_pools.v_q = fake_ptr<const int8_t>(0x9300); });
    check_mut("attn_pools.k_scale rebind", [](SlotQsaPtrs& p) { p.attn_pools.k_scale = fake_ptr<const uint16_t>(0x9400); });
    check_mut("attn_pools.v_scale rebind", [](SlotQsaPtrs& p) { p.attn_pools.v_scale = fake_ptr<const uint16_t>(0x9500); });
    check_mut("attn_pools.k_q4 rebind", [](SlotQsaPtrs& p) { p.attn_pools.k_q4 = fake_ptr<const uint8_t>(0x9600); });
    check_mut("attn_pools.v_q4 rebind", [](SlotQsaPtrs& p) { p.attn_pools.v_q4 = fake_ptr<const uint8_t>(0x9700); });
    check_mut("attn_pools.page_table rebind", [](SlotQsaPtrs& p) { p.attn_pools.page_table = fake_ptr<const int32_t>(0x9800); });
#if defined(STRATA_KV_FP8)
    check_mut("attn_pools.fp8 change", [](SlotQsaPtrs& p) { p.attn_pools.fp8 = true; });
#endif

    // Streaming map fields
    check_mut("map.page_table rebind", [](SlotQsaPtrs& p) { p.map.page_table = fake_ptr<int32_t>(0xA000); });
    check_mut("map.slot_block rebind", [](SlotQsaPtrs& p) { p.map.slot_block = fake_ptr<int32_t>(0xA100); });
    check_mut("map.slot_stamp rebind", [](SlotQsaPtrs& p) { p.map.slot_stamp = fake_ptr<int32_t>(0xA200); });
    check_mut("map.slot_ref rebind", [](SlotQsaPtrs& p) { p.map.slot_ref = fake_ptr<int32_t>(0xA300); });
    check_mut("map.ctl rebind", [](SlotQsaPtrs& p) { p.map.ctl = fake_ptr<int32_t>(0xA400); });
    check_mut("map.miss_block rebind", [](SlotQsaPtrs& p) { p.map.miss_block = fake_ptr<int32_t>(0xA500); });
    check_mut("map.miss_slot rebind", [](SlotQsaPtrs& p) { p.map.miss_slot = fake_ptr<int32_t>(0xA600); });
    check_mut("map.n_blocks grow", [](SlotQsaPtrs& p) { p.map.n_blocks = 2048; });
    check_mut("map.n_slots grow", [](SlotQsaPtrs& p) { p.map.n_slots = 1024; });

    // Host pool fields
    check_mut("host.k_pool rebind", [](SlotQsaPtrs& p) { p.host.k_pool = fake_ptr<uint16_t>(0xB000); });
    check_mut("host.v_pool rebind", [](SlotQsaPtrs& p) { p.host.v_pool = fake_ptr<uint16_t>(0xB100); });
    check_mut("host.k_q rebind", [](SlotQsaPtrs& p) { p.host.k_q = fake_ptr<int8_t>(0xB200); });
    check_mut("host.v_q rebind", [](SlotQsaPtrs& p) { p.host.v_q = fake_ptr<int8_t>(0xB300); });
    check_mut("host.k_scale rebind", [](SlotQsaPtrs& p) { p.host.k_scale = fake_ptr<uint16_t>(0xB400); });
    check_mut("host.v_scale rebind", [](SlotQsaPtrs& p) { p.host.v_scale = fake_ptr<uint16_t>(0xB500); });
    check_mut("host.k_q4 rebind", [](SlotQsaPtrs& p) { p.host.k_q4 = fake_ptr<uint8_t>(0xB600); });
    check_mut("host.v_q4 rebind", [](SlotQsaPtrs& p) { p.host.v_q4 = fake_ptr<uint8_t>(0xB700); });

    // Indexer buffers, capacity, and format flags
    check_mut("idx_pooled rebind", [](SlotQsaPtrs& p) { p.idx_pooled = fake_ptr<const float>(0xC000); });
    check_mut("idx_dead rebind", [](SlotQsaPtrs& p) { p.idx_dead = fake_ptr<const float>(0xC100); });
    check_mut("idx_tail rebind", [](SlotQsaPtrs& p) { p.idx_tail = fake_ptr<float>(0xC200); });
    check_mut("idx_block_pos rebind", [](SlotQsaPtrs& p) { p.idx_block_pos = fake_ptr<int32_t>(0xC300); });
    check_mut("tail_snap rebind", [](SlotQsaPtrs& p) { p.tail_snap = fake_ptr<float>(0xC400); });
    check_mut("max_cells grow", [](SlotQsaPtrs& p) { p.max_cells = 65536; });
    check_mut("idx_pooled_fp16 change", [](SlotQsaPtrs& p) { p.idx_pooled_fp16 = 1; });
    check_mut("kv_hybrid change", [](SlotQsaPtrs& p) { p.kv_hybrid = 1; });
    check_mut("kv_mode change", [](SlotQsaPtrs& p) { p.kv_mode = 1; });
#ifdef STRATA_Q4_OPT
    check_mut("idx_pooled_paged change", [](SlotQsaPtrs& p) { p.idx_pooled_paged = 1; });
    check_mut("idx_pooled_fp8 change", [](SlotQsaPtrs& p) { p.idx_pooled_fp8 = 1; });
#endif
}

void test_gdn_multilayer_sync_policy() {
#ifdef STRATA_Q4_OPT
    using strata::kernels::gdn_sync_should_clear_host_cur_buf;

    // Multi-layer stage (e.g. 36 GDN layers): single-layer sync on layer 0 MUST NOT clear host_cur_buf.
    check(!gdn_sync_should_clear_host_cur_buf(0, 1, 36, false),
          "GDN multi-layer: single-layer sync on layer 0 must preserve host_cur_buf");
    check(!gdn_sync_should_clear_host_cur_buf(0, 18, 36, false),
          "GDN multi-layer: partial stage sync must preserve host_cur_buf");
    check(!gdn_sync_should_clear_host_cur_buf(1, 36, 36, false),
          "GDN multi-layer: non-zero start layer must preserve host_cur_buf");
    check(!gdn_sync_should_clear_host_cur_buf(0, 36, 36, true),
          "GDN multi-layer: whole-stage sync inside graph capture must preserve host_cur_buf");
    check(gdn_sync_should_clear_host_cur_buf(0, 36, 36, false),
          "GDN multi-layer: whole-stage sync outside capture clears host_cur_buf");

    // 1-layer slot: single-layer sync covers the entire slot, so outside capture it clears host_cur_buf.
    check(gdn_sync_should_clear_host_cur_buf(0, 1, 1, false),
          "GDN 1-layer slot: single-layer sync outside capture clears host_cur_buf");
    check(!gdn_sync_should_clear_host_cur_buf(0, 1, 1, true),
          "GDN 1-layer slot: single-layer sync inside capture preserves host_cur_buf");

    // Degenerate / out-of-range inputs
    check(!gdn_sync_should_clear_host_cur_buf(0, 0, 0, false), "GDN zero layers never clears");
    check(!gdn_sync_should_clear_host_cur_buf(-1, 4, 4, false), "GDN negative layer index never clears");
    check(!gdn_sync_should_clear_host_cur_buf(0, 0, 4, false), "GDN zero synced layers never clears");
#endif
}

void test_tls_cuda_device_invariance() {
    using strata::core::OnDevice;
    strata_fake_cuda::reset();
    auto& st = strata_fake_cuda::state();
    st.active_device = 0;

#ifdef STRATA_Q4_OPT
    using strata::core::tls_cuda_dev_invalidate;
    using strata::core::tls_cuda_dev_slot;
    using strata::core::tls_cuda_dev_verify_now;
    using strata::core::tls_cuda_set_device;
    using strata::core::tls_cuda_set_device_force;

    tls_cuda_dev_invalidate();
    check(tls_cuda_dev_slot() == -1, "TLS dev starts invalidated (-1)");

    // First OnDevice(0) queries cudaGetDevice once, populates TLS=0, skips cudaSetDevice.
    {
        OnDevice d0(0);
        check(st.active_device == 0, "OnDevice(0) keeps device 0");
        check(tls_cuda_dev_slot() == 0, "OnDevice(0) populates TLS slot to 0");
        check(st.get_device_calls == 1, "OnDevice(0) queried cudaGetDevice once");
        check(st.set_device_calls == 0, "OnDevice(0) did not call cudaSetDevice");

        // Nested OnDevice(0) hits TLS cache with zero driver calls.
        {
            OnDevice d0_nested(0);
            check(st.get_device_calls == 1, "Nested OnDevice(0) elides cudaGetDevice");
            check(st.set_device_calls == 0, "Nested OnDevice(0) elides cudaSetDevice");
        }

        // Switching to GPU 2 calls cudaSetDevice(2) and updates TLS=2; dtor restores GPU 0 and TLS=0.
        {
            OnDevice d2(2);
            check(st.active_device == 2, "OnDevice(2) switches active device to 2");
            check(tls_cuda_dev_slot() == 2, "OnDevice(2) updates TLS slot to 2");
            check(st.set_device_calls == 1, "OnDevice(2) issued 1 cudaSetDevice");
        }
        check(st.active_device == 0, "OnDevice(2) dtor restores active device to 0");
        check(tls_cuda_dev_slot() == 0, "OnDevice(2) dtor restores TLS slot to 0");
        check(st.set_device_calls == 2, "OnDevice(2) dtor issued restore cudaSetDevice");
    }

    // tls_cuda_set_device elides same-device call and updates TLS on switch.
    const int calls_before = st.set_device_calls;
    check(tls_cuda_set_device(0) == cudaSuccess, "tls_cuda_set_device(0) succeeds");
    check(st.set_device_calls == calls_before, "tls_cuda_set_device(0) elides redundant call");
    check(tls_cuda_set_device(3) == cudaSuccess, "tls_cuda_set_device(3) succeeds");
    check(st.active_device == 3 && tls_cuda_dev_slot() == 3, "tls_cuda_set_device(3) updates active & TLS");
    check(st.set_device_calls == calls_before + 1, "tls_cuda_set_device(3) calls cudaSetDevice once");

    // Simulate an external raw cudaSetDevice desynchronizing active_device (1) from TLS (3).
    // tls_cuda_set_device_force(3) MUST still issue cudaSetDevice(3) and re-synchronize TLS!
    st.active_device = 1;
    int cached = -1, actual = -1;
    check(!tls_cuda_dev_verify_now(&cached, &actual) && cached == 3 && actual == 1,
          "tls_cuda_dev_verify_now detects external raw cudaSetDevice desync");
    const int calls_before_force = st.set_device_calls;
    check(tls_cuda_set_device_force(3) == cudaSuccess, "tls_cuda_set_device_force(3) succeeds");
    check(st.set_device_calls == calls_before_force + 1, "tls_cuda_set_device_force(3) never elides switch");
    check(st.active_device == 3 && tls_cuda_dev_slot() == 3, "tls_cuda_set_device_force(3) resyncs active & TLS");
    check(tls_cuda_dev_verify_now(&cached, &actual) && cached == 3 && actual == 3,
          "tls_cuda_dev_verify_now passes after forced switch");

    // Failed cudaSetDevice invalidates TLS slot instead of leaving stale/bogus device id.
    st.fail_next_set_device_target = 5;
    check(tls_cuda_set_device(5) == cudaErrorInvalidDevice, "tls_cuda_set_device propagates error");
    check(tls_cuda_dev_slot() == -1, "Failed tls_cuda_set_device invalidates TLS slot");
    check(tls_cuda_set_device_force(5) == cudaErrorInvalidDevice, "tls_cuda_set_device_force propagates error");
    check(tls_cuda_dev_slot() == -1, "Failed tls_cuda_set_device_force invalidates TLS slot");
    st.fail_next_set_device_target = -999;

    // OnDevice recovers cleanly after invalidation.
    {
        OnDevice d1(1);
        check(st.active_device == 1 && tls_cuda_dev_slot() == 1, "OnDevice(1) recovers after invalidation");
    }
    check(st.active_device == 3 && tls_cuda_dev_slot() == 3, "OnDevice(1) dtor restores previous device 3");
#else
    // Baseline (non-STRATA_Q4_OPT): OnDevice switches and restores cleanly.
    {
        OnDevice d2(2);
        check(st.active_device == 2, "Baseline OnDevice(2) switches active device to 2");
        {
            OnDevice d2_same(2);
            check(st.active_device == 2, "Baseline OnDevice(2) same-device is no-op");
        }
    }
    check(st.active_device == 0, "Baseline OnDevice(2) dtor restores device 0");
#endif
}

void test_scoped_capture_relaxed() {
    using strata::core::ScopedCaptureRelaxed;
    strata_fake_cuda::reset();
    auto& st = strata_fake_cuda::state();
    st.capture_mode = cudaStreamCaptureModeThreadLocal;

#if STRATA_CUDA_CAPTURE_RELAXED_AVAILABLE
    {
        ScopedCaptureRelaxed outer;
        check(st.capture_mode == cudaStreamCaptureModeRelaxed,
              "ScopedCaptureRelaxed enters Relaxed mode from ThreadLocal");
        {
            ScopedCaptureRelaxed inner;
            check(st.capture_mode == cudaStreamCaptureModeRelaxed,
                  "Nested ScopedCaptureRelaxed stays in Relaxed mode");
        }
        check(st.capture_mode == cudaStreamCaptureModeRelaxed,
              "Nested ScopedCaptureRelaxed restores outer Relaxed mode");
    }
    check(st.capture_mode == cudaStreamCaptureModeThreadLocal,
          "Outer ScopedCaptureRelaxed restores original ThreadLocal mode");

    // Verify nv8211_device() executes cudaGetDeviceProperties under Relaxed capture mode and restores ThreadLocal.
    st.capture_mode = cudaStreamCaptureModeThreadLocal;
    st.get_props_calls = 0;
    const bool is_nv8211 = strata::nv8211_device(0);
    check(!is_nv8211, "nv8211_device(0) stays opt-in (false) when STRATA_SM89_PERF/STRATA_NV8211 are unset");
    check(st.get_props_calls == 1, "nv8211_device(0) probed device properties once");
    check(st.last_get_props_capture_mode == cudaStreamCaptureModeRelaxed,
          "nv8211_device(0) ran cudaGetDeviceProperties under cudaStreamCaptureModeRelaxed");
    check(st.capture_mode == cudaStreamCaptureModeThreadLocal,
          "nv8211_device(0) restored ThreadLocal capture mode after probe");
    // Second call hits PerDeviceFlag cache with zero additional driver probes.
    (void) strata::nv8211_device(0);
    check(st.get_props_calls == 1, "nv8211_device(0) caches probe result per device");

    // Failed mode exchange does not crash or attempt bogus restore.
    st.capture_mode = cudaStreamCaptureModeGlobal;
    st.fail_next_exchange = true;
    const int before_ex = st.exchange_mode_calls;
    {
        ScopedCaptureRelaxed fail_guard;
        check(st.capture_mode == cudaStreamCaptureModeGlobal,
              "Failed ScopedCaptureRelaxed leaves capture mode untouched");
    }
    check(st.exchange_mode_calls == before_ex + 1,
          "Failed ScopedCaptureRelaxed does not issue restore exchange");
    check(st.last_error == cudaSuccess, "Failed ScopedCaptureRelaxed clears sticky CUDA error");

    // cuda_is_capture_error classification
    int dummy_stream_obj = 0;
    cudaStream_t dummy_stream = &dummy_stream_obj;
    check(strata::core::cuda_is_capture_error(cudaErrorStreamCaptureInvalidated, nullptr),
          "cuda_is_capture_error recognizes cudaErrorStreamCaptureInvalidated");
    check(strata::core::cuda_is_capture_error(cudaErrorStreamCaptureUnjoined, nullptr),
          "cuda_is_capture_error recognizes cudaErrorStreamCaptureUnjoined");
    check(!strata::core::cuda_is_capture_error(cudaErrorInvalidValue, dummy_stream),
          "cuda_is_capture_error returns false outside active capture");
    st.capturing_stream = dummy_stream;
    st.capturing_status = cudaStreamCaptureStatusActive;
    check(strata::core::cuda_is_capture_error(cudaErrorInvalidValue, dummy_stream),
          "cuda_is_capture_error detects active stream capture via cudaStreamIsCapturing");
    st.capturing_status = cudaStreamCaptureStatusInvalidated;
    check(strata::core::cuda_is_capture_error(cudaErrorInvalidValue, dummy_stream),
          "cuda_is_capture_error detects invalidated stream capture via cudaStreamIsCapturing");
#else
    // Non-CUDA builds: ScopedCaptureRelaxed compiles cleanly as a no-op.
    {
        ScopedCaptureRelaxed noop_guard;
        (void) noop_guard;
    }
#endif
}

}  // namespace

int main() {
#if defined(_WIN32)
    _putenv_s("STRATA_THREAD_LOCAL_CUDA_DEV", "1");
    _putenv_s("STRATA_Q4_OPT", "1");
#else
    setenv("STRATA_THREAD_LOCAL_CUDA_DEV", "1", 1);
    setenv("STRATA_Q4_OPT", "1", 1);
#endif

    test_slot_qsa_ptrs_sync();
    test_gdn_multilayer_sync_policy();
    test_tls_cuda_device_invariance();
    test_scoped_capture_relaxed();

    if (g_fails == 0) {
        std::printf("runtime_hardening_invariants_test: ALL PASSED\n");
        return 0;
    }
    std::fprintf(stderr, "runtime_hardening_invariants_test: %d FAILED\n", g_fails);
    return 1;
}
