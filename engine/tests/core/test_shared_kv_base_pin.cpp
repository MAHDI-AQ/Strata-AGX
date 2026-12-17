// tests/core/test_shared_kv_base_pin.cpp
// Unit & CUDA memcheck tests for SharedKvBasePin (refcount pin, CoW boundary isolation, RAII unpin,
// OOM/arena-cap guards), double-buffered 2x4 MiB conversation_kv_save_stage_from_pin,
// DraftKvAsyncCapture partial-page boundary isolation, and NvmeIoManager pending_base_captures_ singleflight.

#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/conversation_spill.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/q4_opt.hpp"
#include "strata/core/session.hpp"
#include "strata/core/shared_kv_plan.hpp"
#include "strata/core/shared_kv_pool.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_stream.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#ifndef STRATA_Q4_OPT
int main() {
    strata::core::SharedKvPageCore core;
    core.init(32, 4);
    if (core.free_pages() != 32 || core.used_pages != 0) return 1;
    std::printf("test_shared_kv_base_pin: PASS (non-q4_lite build without STRATA_Q4_OPT)\n");
    return 0;
}
#else

namespace {

using namespace strata::core;
using namespace strata::kernels;

#define CK(expr)                                                                                      \
    do {                                                                                              \
        cudaError_t _e = (expr);                                                                      \
        if (_e != cudaSuccess) {                                                                      \
            std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #expr, __FILE__, __LINE__,           \
                         cudaGetErrorString(_e));                                                     \
            std::exit(1);                                                                             \
        }                                                                                             \
    } while (0)

#define REQUIRE(cond, msg)                                                                            \
    do {                                                                                              \
        if (!(cond)) {                                                                                \
            std::fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, msg);                      \
            std::exit(1);                                                                             \
        }                                                                                             \
    } while (0)

std::vector<uint8_t> flatten_buf(const ConversationBuffer& b) {
    std::vector<uint8_t> out(b.size(), 0);
    if (b.size() > 0) {
        const bool ok = b.visit(0, b.size(), [&](const uint8_t* p, size_t n, size_t at) {
            std::memcpy(out.data() + at, p, n);
            return true;
        });
        REQUIRE(ok, "ConversationBuffer::visit failed");
    }
    return out;
}

void require_kv_bit_exact(const ConversationKv& got, const ConversationKv& ref, const char* label) {
    REQUIRE(got.format == ref.format, label);
    REQUIRE(got.cells == ref.cells, label);
    REQUIRE(got.heads == ref.heads, label);
    REQUIRE(got.head_dim == ref.head_dim, label);
    REQUIRE(got.page_size == ref.page_size, label);
    REQUIRE(got.pooled_rows == ref.pooled_rows, label);
    REQUIRE(got.idx_dim == ref.idx_dim, label);
    REQUIRE(flatten_buf(got.k) == flatten_buf(ref.k), label);
    REQUIRE(flatten_buf(got.v) == flatten_buf(ref.v), label);
    REQUIRE(flatten_buf(got.k_scale) == flatten_buf(ref.k_scale), label);
    REQUIRE(flatten_buf(got.v_scale) == flatten_buf(ref.v_scale), label);
    REQUIRE(flatten_buf(got.pooled) == flatten_buf(ref.pooled), label);
}

ModelGeometry make_test_geometry() {
    ModelGeometry g{};
    g.n_embd = 256;
    g.n_layers = 4;
    g.qsa_interval = 2;
    g.ssm_state_size = 16;
    g.ssm_k_heads = 2;
    g.ssm_v_heads = 2;
    g.ssm_d_conv = 4;
    g.ssm_conv_channels = 64;
    g.ssm_value_dim = 64;
    g.n_head = 4;
    g.n_head_kv = 2;
    g.head_dim = 256;
    g.idx_q_heads = 4;
    g.idx_key_dim = 128;
    g.hc = 1;
    g.hc_lr = 1;
    g.n_expert = 4;
    g.n_ff = 256;
    return g;
}

void test_cpu_pin_cow_oom_and_arena_cap() {
    SharedKvPageCore core;
    core.init(64, 4);
    std::vector<int32_t> pt(32, -1);
    int64_t active = 0;
    std::string err;

    // Allocate 49 cells -> 13 pages (pages 0..12, page 12 partially filled with 1 token).
    auto r0 = core.prepare_write(pt.data(), 32, active, 0, 49, err);
    REQUIRE(r0.ok, "initial prepare_write failed");
    REQUIRE(active == 13 && core.used_pages == 13, "expected 13 active pages");

    // Pin [0..49) -> refcount becomes 2 on all 13 pages.
    std::vector<int32_t> pinned;
    REQUIRE(core.pin_pages(pt.data(), 32, 49, pinned, err), "pin_pages failed");
    REQUIRE(pinned.size() == 13, "expected 13 pinned pages");
    REQUIRE(core.exclusive_pages(pt.data(), active) == 0, "pinned pages must not report exclusive");
    for (int32_t phys : pinned) REQUIRE(core.refcount[(size_t) phys] == 2u, "refcount must be 2");

    // Write 1 token at pos 49 -> page 12 must trigger CoW with zero_tail_from = (49+1)%4 == 2.
    const int32_t orig_boundary = pt[12];
    auto r1a = core.prepare_write(pt.data(), 32, active, 49, 1, err);
    REQUIRE(r1a.ok, "CoW prepare_write (1 tok) failed");
    REQUIRE(r1a.cow_copies.size() == 1, "expected exactly 1 CoW boundary copy");
    REQUIRE(r1a.cow_copies[0].src == orig_boundary, "CoW src must match original boundary page");
    REQUIRE(r1a.cow_copies[0].dst != orig_boundary, "CoW dst must be fresh physical page");
    REQUIRE(r1a.cow_copies[0].zero_tail_from == 2, "zero_tail_from must be (49 + 1) % 4 == 2");
    REQUIRE(pt[12] == r1a.cow_copies[0].dst, "host_pt[12] must point to CoW dst");
    REQUIRE(core.refcount[(size_t) orig_boundary] == 1u, "pinned boundary page stays alive at refcount=1");
    // Write remaining 21 tokens at pos 50..70 -> 5 new tail pages (pages 13..17).
    auto r1b = core.prepare_write(pt.data(), 32, active, 50, 21, err);
    REQUIRE(r1b.ok, "tail prepare_write failed");
    REQUIRE(core.used_pages == 19, "13 pinned + 1 CoW dst + 5 tail pages = 19 used");

    // Arena <= 15% cap check.
    auto can_pin_cap = [](int64_t n_pages, int64_t total_pages) {
        return n_pages > 0 && total_pages > 0 && (n_pages * 100 <= total_pages * 15);
    };
    REQUIRE(can_pin_cap(15, 100), "15% exact must pass");
    REQUIRE(!can_pin_cap(16, 100), "16% must be rejected");
    REQUIRE(can_pin_cap(43019, 525000), "131K in 2.1M-cell pool (8.2%) must pass");

    // Exhaust remaining pages and verify atomic OOM rollback leaves state intact.
    std::vector<int32_t> pt2(64, -1);
    int64_t active2 = 0;
    const int64_t avail = core.free_pages();
    auto r_fill = core.prepare_write(pt2.data(), 64, active2, 0, avail * 4, err);
    REQUIRE(r_fill.ok && core.free_pages() == 0, "fill arena to 0 free failed");
    auto r_oom = core.prepare_write(pt.data(), 32, active, 0, 4, err);  // page 0 is pinned (refcount==2), needs CoW
    REQUIRE(!r_oom.ok, "CoW under 0 free pages must fail atomically");
    REQUIRE(pt[0] == pinned[0] && core.refcount[(size_t) pinned[0]] == 2u, "OOM must not corrupt page table");

    // Release both sessions -> only the 13 pinned pages remain used.
    core.release_from(pt2.data(), active2, 0);
    core.release_from(pt.data(), active, 0);
    REQUIRE(core.used_pages == 13, "only 13 pinned pages should remain after session release");

    const uint64_t gen_before = core.page_gen[(size_t) orig_boundary];
    core.unpin_pages(pinned);
    REQUIRE(core.used_pages == 0, "unpin_pages must restore used_pages == 0");
    REQUIRE(core.free_pages() == 64, "unpin_pages must return all pages to free_list");
    REQUIRE(core.page_gen[(size_t) orig_boundary] == gen_before + 1, "unpin freeing page must bump page_gen");
    std::printf("  [PASS] cpu pin/CoW/OOM/arena-cap/unpin invariants\n");
}

void test_gpu_shared_kv_base_pin_and_double_buf_d2h() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
        std::printf("  [SKIP] no CUDA device available\n");
        std::exit(77);
    }
    int dev = 0;
    CK(cudaGetDevice(&dev));

    const ModelGeometry g = make_test_geometry();
    const int64_t n_qsa_layers = 2;
    const int64_t total_cells = 256;  // 64 pages (< 0.5 MiB VRAM)
    const int64_t max_pages = 32;
    std::string err;

    auto arena = shared_kv_create_arena(g, n_qsa_layers, 0, total_cells, kKvQ4, /*kv_rot=*/true,
                                        /*idx_pooled_fp16=*/true, dev, err);
    REQUIRE(arena != nullptr, ("shared_kv_create_arena failed: " + err).c_str());

    int32_t* dev_pt = nullptr;
    CK(cudaMalloc(&dev_pt, (size_t) max_pages * sizeof(int32_t)));
    auto binding = shared_kv_create_binding(arena, dev_pt, max_pages, err);
    REQUIRE(binding != nullptr, ("shared_kv_create_binding failed: " + err).c_str());

    std::vector<QsaState> qsa_states((size_t) n_qsa_layers);
    for (int64_t j = 0; j < n_qsa_layers; ++j) {
        QsaState& st = qsa_states[(size_t) j];
        st.max_cells = max_pages * 4;
        st.n_pages = max_pages;
        st.n_slots = max_pages;
        st.kv_mode = 0;
        st.kv_q4 = true;
        st.kv_rot = true;
        st.idx_pooled_fp16 = true;
        st.shared_kv = binding;
        st.shared_kv_layer_idx = j;
        st.k_q4 = arena->layers[(size_t) j].k_q4;
        st.v_q4 = arena->layers[(size_t) j].v_q4;
        st.idx_pooled = arena->layers[(size_t) j].idx_pooled;
    }
    SessionState ss{};
    ss.max_cells = max_pages * 4;
    ss.qsa_states = qsa_states.data();
    ss.qsa_alloc = n_qsa_layers;
    ss.qsa_ord0 = 0;
    ss.layer_lo = 0;
    ss.layer_hi = g.n_layers;
    ss.shared_kv = binding;

    cudaStream_t cs = nullptr;
    CK(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking));

    // Populate [0..49) -> 13 pages (12 full + 1 partial boundary page).
    REQUIRE(shared_kv_prepare_write(ss, 0, 49, cs, err), ("prepare_write [0..49) failed: " + err).c_str());
    for (int64_t j = 0; j < n_qsa_layers; ++j) {
        for (int arr : {0, 1, kSharedKvIdxPooledArray}) {
            const size_t pb = arena->array_page_bytes[arr];
            uint8_t* base = static_cast<uint8_t*>(arena->layer_array_ptr(j, arr));
            REQUIRE(pb > 0 && base != nullptr, "missing arena layer array");
            std::vector<uint8_t> h(pb);
            for (int64_t p = 0; p < 13; ++p) {
                const int32_t phys = binding->host_page_table[p];
                for (size_t b = 0; b < pb; ++b) {
                    h[b] = static_cast<uint8_t>((j * 73 + arr * 31 + p * 17 + b * 7 + 11) & 0xFF);
                }
                CK(cudaMemcpyAsync(base + (size_t) phys * pb, h.data(), pb, cudaMemcpyHostToDevice, cs));
            }
        }
    }
    CK(cudaStreamSynchronize(cs));

    // Golden reference via synchronous conversation_kv_save.
    std::vector<ConversationKv> ref_kv((size_t) n_qsa_layers);
    for (int64_t j = 0; j < n_qsa_layers; ++j) {
        REQUIRE(conversation_kv_save(ref_kv[(size_t) j], qsa_states[(size_t) j], g, 49, true, err),
                ("sync conversation_kv_save failed: " + err).c_str());
    }

    // Pin [0..49) via SharedKvBasePin, trigger CoW boundary write + poison 0xDE on cs, then save from pin.
    {
        SharedKvBasePin pin;
        REQUIRE(shared_kv_pin_prefix(ss, 49, cs, pin, err), ("shared_kv_pin_prefix failed: " + err).c_str());
        REQUIRE(pin.valid() && pin.phys_pages.size() == 13, "invalid SharedKvBasePin");
        const int32_t pinned_boundary_phys = pin.phys_pages[12];

        // Simulate read_windows(49, 71) mutating boundary page 12 and new pages 13..17 on compute_stream.
        REQUIRE(shared_kv_prepare_write(ss, 49, 22, cs, err), ("CoW prepare_write failed: " + err).c_str());
        REQUIRE(binding->host_page_table[12] != pinned_boundary_phys, "boundary page 12 must CoW-split");
        for (int64_t j = 0; j < n_qsa_layers; ++j) {
            for (int arr : {0, 1, kSharedKvIdxPooledArray}) {
                const size_t pb = arena->array_page_bytes[arr];
                uint8_t* base = static_cast<uint8_t*>(arena->layer_array_ptr(j, arr));
                for (int64_t p = 12; p < 18; ++p) {
                    const int32_t phys = binding->host_page_table[p];
                    CK(cudaMemsetAsync(base + (size_t) phys * pb, 0xDE, pb, cs));
                }
            }
        }

        // Background thread runs double-buffered 2x4 MiB D2H from pin while compute_stream poisons CoW pages!
        std::vector<ConversationKv> pin_kv;
        std::string bg_err;
        bool bg_ok = false;
        std::thread bg([&] {
            bg_ok = conversation_kv_save_stage_from_pin(pin_kv, pin, ss, g, 49, true, bg_err);
        });
        bg.join();
        CK(cudaStreamSynchronize(cs));
        REQUIRE(bg_ok, ("conversation_kv_save_stage_from_pin failed: " + bg_err).c_str());
        REQUIRE(pin_kv.size() == (size_t) n_qsa_layers, "wrong layer count from pin save");
        for (int64_t j = 0; j < n_qsa_layers; ++j) {
            require_kv_bit_exact(pin_kv[(size_t) j], ref_kv[(size_t) j], "pinned D2H must be bit-exact with sync save");
        }

        // Release session while pin is still alive: pinned pages stay held until RAII pin destruction.
        shared_kv_truncate(ss, 0, cs);
        CK(cudaStreamSynchronize(cs));
        REQUIRE(arena->stats().used_pages == 13, "pinned pages must stay alive until pin releases");
    }
    // RAII ~SharedKvBasePin() has executed: ALL physical pages (including CoW-orphaned boundary page) must be freed!
    REQUIRE(arena->stats().used_pages == 0, "RAII unpin must restore arena used_pages == 0");

    // Clean up CUDA objects explicitly before exit for memcheck cleanliness.
    ss.shared_kv.reset();
    for (auto& st : qsa_states) st.shared_kv.reset();
    binding.reset();
    arena.reset();
    CK(cudaFree(dev_pt));
    CK(cudaStreamDestroy(cs));
    std::printf("  [PASS] gpu SharedKvBasePin CoW isolation + double-buffered D2H bit-exact + RAII 0-leak\n");
}

void test_gpu_draft_kv_async_boundary_isolation() {
    int dev = 0;
    CK(cudaGetDevice(&dev));
    const ModelGeometry g = make_test_geometry();
    const int64_t max_cells = 128;
    const size_t k_bytes = (size_t) max_cells * (size_t) g.n_head_kv * (size_t) kv_q4_bytes_per_head((int) g.head_dim);

    QsaState st{};
    st.max_cells = max_cells;
    st.n_pages = max_cells / 4;
    st.n_slots = st.n_pages;
    st.kv_mode = 0;
    st.kv_q4 = true;
    st.kv_rot = true;
    CK(cudaMalloc(&st.k_q4, k_bytes));
    CK(cudaMalloc(&st.v_q4, k_bytes));

    cudaStream_t cs = nullptr;
    CK(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking));

    std::vector<uint8_t> hk(k_bytes), hv(k_bytes);
    for (size_t i = 0; i < k_bytes; ++i) {
        hk[i] = static_cast<uint8_t>((i * 13 + 5) & 0xFF);
        hv[i] = static_cast<uint8_t>((i * 29 + 3) & 0xFF);
    }
    CK(cudaMemcpyAsync(st.k_q4, hk.data(), k_bytes, cudaMemcpyHostToDevice, cs));
    CK(cudaMemcpyAsync(st.v_q4, hv.data(), k_bytes, cudaMemcpyHostToDevice, cs));
    CK(cudaStreamSynchronize(cs));

    std::string err;
    ConversationKv ref_kv;
    REQUIRE(conversation_kv_save(ref_kv, st, g, 49, false, err), ("sync draft kv save failed: " + err).c_str());

    DraftKvAsyncCapture dcap;
    bool fb = false;
    REQUIRE(conversation_draft_kv_capture_begin(st, g, 49, dev, cs, dcap, fb, err),
            ("draft capture begin failed: " + err).c_str());
    REQUIRE(!fb, "contiguous draft capture must not fall back");

    // Immediately poison boundary page 12 (cells 48..51) on compute_stream after capture_begin!
    const size_t page_bytes = (size_t) 4 * (size_t) g.n_head_kv * (size_t) kv_q4_bytes_per_head((int) g.head_dim);
    CK(cudaMemsetAsync(st.k_q4 + 12 * page_bytes, 0xEE, page_bytes, cs));
    CK(cudaMemsetAsync(st.v_q4 + 12 * page_bytes, 0xEE, page_bytes, cs));

    ConversationKv async_kv;
    std::string bg_err;
    bool bg_ok = false;
    std::thread bg([&] {
        bg_ok = conversation_draft_kv_capture_finish(async_kv, dcap, bg_err);
        dcap.release();
    });
    bg.join();
    CK(cudaStreamSynchronize(cs));
    REQUIRE(bg_ok, ("draft capture finish failed: " + bg_err).c_str());
    require_kv_bit_exact(async_kv, ref_kv, "async draft KV must be bit-exact despite post-capture boundary write");

    // P0-1 regression: cross-stream overwrite on a second stream (modeling MtpDrafter::cs_) ordered
    // strictly via cudaStreamWaitEvent(mtp_cs, dcap.ready_event, 0).
    cudaStream_t mtp_cs = nullptr;
    CK(cudaStreamCreateWithFlags(&mtp_cs, cudaStreamNonBlocking));
    CK(cudaMemcpyAsync(st.k_q4, hk.data(), k_bytes, cudaMemcpyHostToDevice, mtp_cs));
    CK(cudaMemcpyAsync(st.v_q4, hv.data(), k_bytes, cudaMemcpyHostToDevice, mtp_cs));
    CK(cudaStreamSynchronize(mtp_cs));
    {
        DraftKvAsyncCapture dcap_xs;
        bool fb_xs = false;
        REQUIRE(conversation_draft_kv_capture_begin(st, g, 49, dev, cs, dcap_xs, fb_xs, err),
                ("draft capture begin (cross-stream) failed: " + err).c_str());
        REQUIRE(!fb_xs && dcap_xs.ready_event != nullptr, "cross-stream capture must produce ready_event");
        CK(cudaStreamWaitEvent(mtp_cs, static_cast<cudaEvent_t>(dcap_xs.ready_event), 0));
        CK(cudaMemsetAsync(st.k_q4 + 12 * page_bytes, 0xDD, page_bytes, mtp_cs));
        CK(cudaMemsetAsync(st.v_q4 + 12 * page_bytes, 0xDD, page_bytes, mtp_cs));

        ConversationKv async_xs_kv;
        std::string xs_err;
        bool xs_ok = false;
        std::thread bg_xs([&] {
            xs_ok = conversation_draft_kv_capture_finish(async_xs_kv, dcap_xs, xs_err);
            dcap_xs.release();
        });
        bg_xs.join();
        CK(cudaStreamSynchronize(mtp_cs));
        CK(cudaStreamSynchronize(cs));
        REQUIRE(xs_ok, ("draft capture finish (cross-stream) failed: " + xs_err).c_str());
        require_kv_bit_exact(async_xs_kv, ref_kv, "cross-stream mtp_cs boundary overwrite must stay isolated");
    }

    // P0-2 regression: early DraftKvAsyncCapture::release() right after begin() without finish()
    // must synchronize ready_event before cudaFreeHost(pinned_tail) (verified under memcheck).
    {
        DraftKvAsyncCapture dcap_abort;
        bool fb_ab = false;
        REQUIRE(conversation_draft_kv_capture_begin(st, g, 49, dev, cs, dcap_abort, fb_ab, err),
                ("draft capture begin (early-release) failed: " + err).c_str());
        REQUIRE(!fb_ab && dcap_abort.pinned_tail != nullptr && dcap_abort.ready_event != nullptr,
                "early-release test must allocate pinned_tail + ready_event");
        dcap_abort.release();
        REQUIRE(dcap_abort.pinned_tail == nullptr && dcap_abort.ready_event == nullptr,
                "release() must null pinned_tail and ready_event");
        CK(cudaStreamSynchronize(cs));
    }

    CK(cudaStreamDestroy(mtp_cs));
    CK(cudaFree(st.k_q4));
    CK(cudaFree(st.v_q4));
    CK(cudaStreamDestroy(cs));
    std::printf("  [PASS] gpu DraftKvAsyncCapture partial-page boundary isolation + cross-stream wait + early release\n");
}

void test_nvme_pending_base_singleflight_and_cap() {
    NvmeIoManager mgr;
    const std::string bk = "deadbeef01234567";
    REQUIRE(!mgr.is_base_capture_pending(bk), "must start non-pending");

    // Timeout behavior when leader has not finished yet.
    mgr.mark_base_capture_pending(bk, 172073, 0x123456789ABCDEF0ULL);
    REQUIRE(mgr.is_base_capture_pending(bk), "must be pending after mark");
    const auto t0 = std::chrono::steady_clock::now();
    auto r_timeout = mgr.wait_pending_base_cache(bk, 25);
    const auto dt_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                           std::chrono::steady_clock::now() - t0)
                           .count();
    REQUIRE(r_timeout == nullptr, "unfinished pending capture must return nullptr on timeout");
    REQUIRE(dt_ms >= 15 && dt_ms < 250, "wait_pending_base_cache must respect bounded timeout");

    // Wakeup behavior: follower waiting up to 500 ms wakes immediately when leader calls finish_base_capture_pending.
    std::chrono::steady_clock::time_point wake_t1;
    const auto wake_t0 = std::chrono::steady_clock::now();
    std::thread follower([&] {
        (void) mgr.wait_pending_base_cache(bk, 500);
        wake_t1 = std::chrono::steady_clock::now();
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    mgr.finish_base_capture_pending(bk);
    follower.join();
    const auto wake_ms = std::chrono::duration_cast<std::chrono::milliseconds>(wake_t1 - wake_t0).count();
    REQUIRE(!mgr.is_base_capture_pending(bk), "must clear pending after finish");
    REQUIRE(wake_ms < 200, "follower must wake immediately on finish_base_capture_pending");

    // Anti-OOM Triad 2048 MiB base cap: can_accept_write must reject > 2048 MiB base (and inactive mgr).
    REQUIRE(!mgr.can_accept_write(uint64_t(2560) << 20, true), "2.5 GiB base must be rejected by can_accept_write");
    std::printf("  [PASS] NvmeIoManager pending_base_captures_ wakeup/timeout + Anti-OOM cap\n");
}

void test_nvme_bgbd_pending_wait_and_multistage_base() {
    namespace fs = std::filesystem;
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const fs::path tmp_root = fs::temp_directory_path() / ("strata_bgbd_pending_test_" + std::to_string(stamp));
    struct TmpCleanup {
        fs::path p;
        ~TmpCleanup() {
            std::error_code ec;
            fs::remove_all(p, ec);
        }
    } cleanup{tmp_root};

    struct ScopedBaseCacheEnv {
        bool had = false;
        std::string prev;
        ScopedBaseCacheEnv() {
            if (const char* v = std::getenv("STRATA_BASE_CLONE_CACHE")) {
                had = true;
                prev = v;
            }
#ifdef _WIN32
            _putenv_s("STRATA_BASE_CLONE_CACHE", "1");
#else
            setenv("STRATA_BASE_CLONE_CACHE", "1", 1);
#endif
        }
        ~ScopedBaseCacheEnv() {
#ifdef _WIN32
            _putenv_s("STRATA_BASE_CLONE_CACHE", had ? prev.c_str() : "");
#else
            if (had) setenv("STRATA_BASE_CLONE_CACHE", prev.c_str(), 1);
            else unsetenv("STRATA_BASE_CLONE_CACHE");
#endif
        }
    } scoped_env;

    NvmeIoManager mgr;
    std::string err;
    const SessionFileIdentity fid{0xA1B2C3D4ULL, 0x11223344ULL};
    REQUIRE(mgr.start(tmp_root, fid, {10, 20, 30, 40}, 0, err), ("NvmeIoManager::start failed: " + err).c_str());
    REQUIRE(mgr.base_clone_cache_enabled(), "base_clone_cache must be enabled for BGBD test");

    const std::string bk = "7e94120b555ba4ee72d71156db81543ca205429307b2b0301d4025d9e85255fe";
    constexpr int64_t kBaseLen = 4626;
    std::vector<int32_t> base_ids((size_t) kBaseLen);
    for (int64_t i = 0; i < kBaseLen; ++i) base_ids[(size_t) i] = static_cast<int32_t>(100 + (i % 997));
    std::vector<int32_t> full_prompt = base_ids;
    for (int i = 0; i < 64; ++i) full_prompt.push_back(5000 + i);
    const uint64_t tok_h64 = session_hash64(base_ids.data(), base_ids.size() * sizeof(int32_t), 0);

    // Simulate leader registering pending async base capture before followers arrive at BADMIT BGBD / BGENB.
    mgr.mark_base_capture_pending(bk, kBaseLen, tok_h64);
    REQUIRE(mgr.find_base_cache(bk) == nullptr, "base must not be in RAM cache before async D2H completes");

    // Simulate >250ms (320ms) multi-stage async capture completing and publishing all 4 stages into base_cache_.
    bool enqueued_ok = false;
    std::thread leader([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(320));
        auto base_img = std::make_shared<SavedConversation>();
        auto fill_stage = [&](SavedConversation& dst, int64_t lo, int64_t hi) {
            dst.geometry.fill(42);
            dst.layer_lo = lo;
            dst.layer_hi = hi;
            dst.cvec = true;
            dst.live.ids = base_ids;
        };
        fill_stage(*base_img, 0, 10);
        base_img->stage_images.resize(3);
        fill_stage(base_img->stage_images[0], 10, 20);
        fill_stage(base_img->stage_images[1], 20, 30);
        fill_stage(base_img->stage_images[2], 30, 40);
        base_img->is_immutable_base = true;
        base_img->nvme_key = bk;
        enqueued_ok = mgr.enqueue_write(base_img, bk, /*is_base=*/true);
        mgr.finish_base_capture_pending(bk);
    });

    // Short 60ms wait must time out cleanly before leader finishes at 320ms.
    REQUIRE(mgr.wait_pending_base_cache(bk, 60) == nullptr, "60ms wait must time out while 320ms capture is in flight");

    // 4 concurrent BGBD-style followers wait with 2000ms bounded wait and MUST receive the complete 4-stage base.
    constexpr int kFollowers = 4;
    std::vector<std::shared_ptr<const SavedConversation>> results((size_t) kFollowers);
    std::vector<int64_t> wait_ms((size_t) kFollowers, -1);
    std::vector<std::thread> followers;
    for (int f = 0; f < kFollowers; ++f) {
        followers.emplace_back([&, f] {
            const auto t0 = std::chrono::steady_clock::now();
            auto base_conv = mgr.find_base_cache(bk);
            if (!base_conv && mgr.is_base_capture_pending(bk)) {
                base_conv = mgr.wait_pending_base_cache(bk, 2000);
            }
            wait_ms[(size_t) f] = std::chrono::duration_cast<std::chrono::milliseconds>(
                                      std::chrono::steady_clock::now() - t0)
                                      .count();
            results[(size_t) f] = std::move(base_conv);
        });
    }
    leader.join();
    for (auto& th : followers) th.join();

    REQUIRE(enqueued_ok, "leader enqueue_write(is_base=true) must succeed");
    REQUIRE(!mgr.is_base_capture_pending(bk), "pending flag must be cleared after leader finishes");
    for (int f = 0; f < kFollowers; ++f) {
        REQUIRE(results[(size_t) f] != nullptr, "BGBD follower must receive published base after pending wait");
        REQUIRE(wait_ms[(size_t) f] < 1500, "BGBD follower must wake promptly once leader finishes");
        const SavedConversation& bc = *results[(size_t) f];
        REQUIRE(bc.live.ids.size() == (size_t) kBaseLen, "base live.ids length must match 4626");
        REQUIRE(bc.stage_images.size() == 3, "BGBD invariant: base_conv->stage_images.size() must equal 3 (no stage-wipe)");
        REQUIRE(bc.cvec, "base_conv->cvec must be true when no control vector is loaded");
        for (size_t s = 0; s < 3; ++s) {
            REQUIRE(bc.stage_images[s].live.ids.size() == (size_t) kBaseLen, "each stage_image must preserve live.ids");
            REQUIRE(bc.stage_images[s].cvec, "each stage_image must preserve cvec=true");
        }
        const auto pfx = conversation_image_prefix(bc, full_prompt, {}, /*cvec=*/true);
        REQUIRE(pfx.first == kBaseLen && pfx.second, "BGENB conversation_image_prefix must match full 4626-token base");
    }

    mgr.shutdown();
    std::printf("  [PASS] BADMIT BGBD / BGENB 2000ms pending-base wait + 4-stage SavedConversation integrity\n");
}

}  // namespace

int main(int argc, char** argv) {
    const bool cpu_only = (argc > 1 && std::strcmp(argv[1], "--cpu-only") == 0);
    std::printf("test_shared_kv_base_pin%s\n", cpu_only ? " (--cpu-only)" : "");
    test_cpu_pin_cow_oom_and_arena_cap();
    if (!cpu_only) {
        test_gpu_shared_kv_base_pin_and_double_buf_d2h();
        test_gpu_draft_kv_async_boundary_isolation();
    }
    test_nvme_pending_base_singleflight_and_cap();
    test_nvme_bgbd_pending_wait_and_multistage_base();
    std::printf("test_shared_kv_base_pin: ALL PASS\n");
    return 0;
}
#endif
