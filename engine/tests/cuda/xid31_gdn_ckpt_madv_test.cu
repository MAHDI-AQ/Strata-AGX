// Regression & compute-sanitizer test for Xid 31 (HUBCLIENT_FE @ 0x0) + SIGSEGV in cuStreamSynchronize:
//   1. ConversationBuffer::DefaultInit::deallocate with STRATA_CONV_MADV_DONTNEED=1 must NEVER zero-wipe
//      live neighboring heap objects (jemalloc slabs / glibc chunks) or live CUDA stream handles.
//   2. SegmentPool IoExtentPin must NEVER see MADV_DONTNEED while pinned when freeing sibling buffers.
//   3. Multi-threaded conversation_checkpoint_save (STRATA_CKPT_ASYNC=0) with STRATA_QWEN4_GDN_PINGPONG=1,
//      STRATA_PARK_ASYNC=1, STRATA_PARK_STAGE_POOL=1, STRATA_ZERO_COPY_CKPT=1, STRATA_THREAD_LOCAL_CUDA_DEV=1:
//      0-ULP exact active S + conv4 extraction across parity {0, 1}, zero memcheck/racecheck errors, and
//      tls_cuda_set_device_force recovery after stale TLS device cache.

#include "strata/core/conversation_buffer.hpp"
#include "strata/core/conversation_cache.hpp"
#include "strata/core/conversation_segment_pool.hpp"
#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/session.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_checks = 0;
int g_fails = 0;

void check(bool ok, const char* label) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", label);
    }
}

__global__ void k_write_tag(uint32_t* out, uint32_t tag) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *out = tag;
}

void test_conversation_buffer_madv_neighbor_and_stream_safety() {
    // Sub-512 KiB sizes fall through SegmentPool::min_alloc to ::operator new (jemalloc slabs / glibc heap).
    const size_t sizes[] = {128, 256, 512, 1024, 2048, 4352, 5376, 6400, 7168, 12288, 20096};

    constexpr int kStreams = 16;
    std::vector<cudaStream_t> streams(kStreams, nullptr);
    uint32_t* d_tags = nullptr;
    check(cudaMalloc(&d_tags, kStreams * sizeof(uint32_t)) == cudaSuccess, "test1: cudaMalloc d_tags");
    check(cudaMemset(d_tags, 0, kStreams * sizeof(uint32_t)) == cudaSuccess, "test1: cudaMemset d_tags");

    for (int i = 0; i < kStreams; ++i) {
        check(cudaStreamCreateWithFlags(&streams[(size_t) i], cudaStreamNonBlocking) == cudaSuccess,
              "test1: cudaStreamCreateWithFlags");
    }

    size_t corrupted_neighbors = 0;
    for (size_t sz : sizes) {
        std::vector<strata::core::ConversationBuffer> bufs;
        std::vector<uint8_t*> neighbors;
        bufs.reserve(32);
        neighbors.reserve(32);

        for (int i = 0; i < 32; ++i) {
            strata::core::ConversationBuffer cb;
            cb.resize_for_overwrite(sz);
            cb.visit(0, sz, [&](uint8_t* p, size_t n, size_t) {
                std::memset(p, 0x5A, n);
                return true;
            });
            bufs.push_back(std::move(cb));

            uint8_t* nb = static_cast<uint8_t*>(::operator new(sz));
            std::memset(nb, 0xA5, sz);
            neighbors.push_back(nb);
        }

        // Trigger ConversationBuffer::DefaultInit::deallocate() under STRATA_CONV_MADV_DONTNEED=1.
        bufs.clear();

        for (uint8_t* nb : neighbors) {
            bool intact = true;
            for (size_t b = 0; b < sz; ++b) {
                if (nb[b] != 0xA5) {
                    intact = false;
                    break;
                }
            }
            if (!intact) ++corrupted_neighbors;
            ::operator delete(nb);
        }
    }
    check(corrupted_neighbors == 0, "test1: zero live heap neighbors zero-wiped by ConversationBuffer deallocate");

    // Verify every live CUDA stream still executes and synchronizes cleanly (no zeroed libcuda semaphore).
    for (int i = 0; i < kStreams; ++i) {
        k_write_tag<<<1, 32, 0, streams[(size_t) i]>>>(d_tags + i, (uint32_t) (0xBEEF0000u + (uint32_t) i));
        check(cudaGetLastError() == cudaSuccess, "test1: kernel launch on live stream");
        check(cudaStreamSynchronize(streams[(size_t) i]) == cudaSuccess, "test1: cudaStreamSynchronize on live stream");
    }
    std::vector<uint32_t> h_tags(kStreams, 0);
    check(cudaMemcpy(h_tags.data(), d_tags, kStreams * sizeof(uint32_t), cudaMemcpyDeviceToHost) == cudaSuccess,
          "test1: D2H tag verify");
    bool all_tags_ok = true;
    for (int i = 0; i < kStreams; ++i) {
        if (h_tags[(size_t) i] != (uint32_t) (0xBEEF0000u + (uint32_t) i)) all_tags_ok = false;
    }
    check(all_tags_ok, "test1: all CUDA stream tags written accurately");

    for (cudaStream_t s : streams) {
        if (s) (void) cudaStreamDestroy(s);
    }
    if (d_tags) (void) cudaFree(d_tags);
}

void test_segment_pool_io_pin_preserved() {
#if defined(__linux__)
    strata::core::LinuxSegmentPoolOs os(/*no_hugepage=*/true);
    strata::core::SegmentPool pool(os, size_t(8) << 20);
    if (!pool.active()) {
        check(true, "test2: SegmentPool inactive (skipped)");
        return;
    }
    // Allocate two 512 KiB blocks sharing the same 2 MiB extent.
    const size_t sz = size_t(512) << 10;
    strata::core::SegmentPool* prev_pool = strata::core::segment_pool();
    check(prev_pool == nullptr, "expected no pre-installed segment pool in unit test");
    check(strata::core::segment_pool_install(&pool), "segment_pool_install(&pool)");

    strata::core::ConversationBuffer cb_pinned;
    strata::core::ConversationBuffer cb_sibling;
    cb_pinned.resize_for_overwrite(sz);
    cb_sibling.resize_for_overwrite(sz);

    uint8_t* p_pinned = nullptr;
    cb_pinned.visit(0, sz, [&](uint8_t* p, size_t n, size_t) {
        p_pinned = p;
        std::memset(p, 0x3C, n);
        return true;
    });
    cb_sibling.visit(0, sz, [&](uint8_t* p, size_t n, size_t) {
        std::memset(p, 0xC3, n);
        return true;
    });

    {
        strata::core::SegmentPool::IoExtentPin pin(&pool, p_pinned, sz);
        check(pin.active(), "test2: IoExtentPin active on SegmentPool extent");
        // Free sibling while extent is pinned: must NOT issue MADV_DONTNEED behind SegmentPool's back.
        cb_sibling = strata::core::ConversationBuffer{};
        (void) pool.shrink(0);
        bool pinned_intact = true;
        cb_pinned.visit(0, sz, [&](const uint8_t* p, size_t n, size_t) {
            for (size_t i = 0; i < n; ++i) {
                if (p[i] != 0x3C) { pinned_intact = false; return false; }
            }
            return true;
        });
        check(pinned_intact, "test2: pinned SegmentPool buffer intact after sibling deallocate + shrink");
        check(pool.madv_dontneed_while_pinned_violations() == 0, "test2: zero MADV_DONTNEED violations while pinned");
    }

    cb_pinned = strata::core::ConversationBuffer{};
    strata::core::segment_pool_uninstall_for_test();
#endif
}

void test_gdn_t2_multithread_ckpt_save_and_tls_force() {
#ifdef STRATA_Q4_OPT
    int dev = 0;
    check(cudaGetDevice(&dev) == cudaSuccess, "test3: cudaGetDevice");

    // Verify tls_cuda_set_device_force recovers from a poisoned TLS device cache.
    if (strata::core::thread_local_cuda_dev_enabled()) {
        strata::core::tls_cuda_dev_slot() = 99;
        check(strata::core::tls_cuda_set_device_force(dev) == cudaSuccess, "test3: tls_cuda_set_device_force");
        int actual = -1;
        check(cudaGetDevice(&actual) == cudaSuccess && actual == dev, "test3: actual CUDA device matches");
        check(strata::core::tls_cuda_dev_slot() == dev, "test3: TLS cache resynchronized");
    }

    const strata::core::ModelGeometry g = strata::core::kCompiledGeometry;
    const int64_t n_gdn = 2;
    const size_t ssm_elems = (size_t) g.ssm_state_size * (size_t) g.ssm_v_heads * (size_t) g.ssm_state_size;
    const size_t conv_elems = (size_t) g.ssm_conv_channels * (size_t) (g.ssm_d_conv - 1);
    const size_t layer_stride = ssm_elems + conv_elems;

    std::vector<float> h_primary((size_t) n_gdn * layer_stride, 0.0f);
    std::vector<float> h_alt_s((size_t) n_gdn * ssm_elems, 0.0f);
    std::vector<float> h_alt_c((size_t) n_gdn * conv_elems, 0.0f);
    std::vector<int32_t> h_parity = {0, 1};  // layer 0 in primary, layer 1 in alt!

    for (size_t l = 0; l < (size_t) n_gdn; ++l) {
        for (size_t i = 0; i < layer_stride; ++i) {
            h_primary[l * layer_stride + i] = (float) ((l + 1) * 100.0 + (double) (i % 97) * 0.125);
        }
        for (size_t i = 0; i < ssm_elems; ++i) {
            h_alt_s[l * ssm_elems + i] = (float) ((l + 1) * 500.0 + (double) (i % 89) * 0.25);
        }
        for (size_t i = 0; i < conv_elems; ++i) {
            h_alt_c[l * conv_elems + i] = (float) ((l + 1) * 900.0 + (double) (i % 53) * 0.5);
        }
    }

    strata::core::SessionState ss{};
    ss.max_cells = 128;
    ss.layer_lo = 0;
    ss.layer_hi = 2;
    ss.gdn_ord0 = 0;
    ss.gdn_alloc = n_gdn;
    ss.qsa_ord0 = 0;
    ss.qsa_alloc = 0;
    ss.ple_hist = nullptr;

    check(cudaMalloc(&ss.gdn_state, h_primary.size() * sizeof(float)) == cudaSuccess, "test3: malloc gdn_state");
    check(cudaMalloc(&ss.gdn_state_alt, h_alt_s.size() * sizeof(float)) == cudaSuccess, "test3: malloc gdn_state_alt");
    check(cudaMalloc(&ss.gdn_conv_alt, h_alt_c.size() * sizeof(float)) == cudaSuccess, "test3: malloc gdn_conv_alt");
    check(cudaMalloc(&ss.gdn_t2_parity, h_parity.size() * sizeof(int32_t)) == cudaSuccess, "test3: malloc gdn_t2_parity");

    check(cudaMemcpy(ss.gdn_state, h_primary.data(), h_primary.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "test3: H2D gdn_state");
    check(cudaMemcpy(ss.gdn_state_alt, h_alt_s.data(), h_alt_s.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "test3: H2D gdn_state_alt");
    check(cudaMemcpy(ss.gdn_conv_alt, h_alt_c.data(), h_alt_c.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess, "test3: H2D gdn_conv_alt");
    check(cudaMemcpy(ss.gdn_t2_parity, h_parity.data(), h_parity.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess, "test3: H2D gdn_t2_parity");

    strata::kernels::gdn_pingpong_register_slot(
        ss.gdn_state_alt, ss.gdn_conv_alt, n_gdn, (int64_t) ssm_elems, (int64_t) conv_elems, &ss.gdn_host_cur_buf);

    // Prewarm CopyHandlePool on this device as PF-7 does.
    strata::core::conversation_prewarm_copy_handles(dev, 4);

    // Run 4 concurrent threads performing conversation_checkpoint_save (gdn_t2_save_to_host -> gdn_t2_save_to_dev)
    // and interleaved ConversationBuffer alloc/free with STRATA_CONV_MADV_DONTNEED=1.
    constexpr int kThreads = 4;
    std::atomic<int> ok_threads{0};
    std::vector<std::thread> workers;
    workers.reserve(kThreads);
    for (int ti = 0; ti < kThreads; ++ti) {
        workers.emplace_back([&, ti] {
            const strata::core::OnDevice on_d(dev);
            bool all_ok = true;
            for (int iter = 0; iter < 3; ++iter) {
                strata::core::ConversationBuffer scratch;
                scratch.resize_for_overwrite(4352 + (size_t) ti * 256);

                strata::core::ConversationCheckpoint ck;
                ck.ids = {1, 2, 3, 4};
                std::string err;
                if (!strata::core::conversation_checkpoint_save(ck, ss, g, err)) {
                    std::fprintf(stderr, "thread %d iter %d checkpoint_save failed: %s\n", ti, iter, err.c_str());
                    all_ok = false;
                    break;
                }
                if (ck.gdn.size() != (size_t) n_gdn * layer_stride * sizeof(float)) {
                    all_ok = false;
                    break;
                }
                const float* got = reinterpret_cast<const float*>(ck.gdn.data());
                // Layer 0 (parity 0): must match h_primary bit-for-bit.
                if (std::memcmp(got, h_primary.data(), layer_stride * sizeof(float)) != 0) {
                    all_ok = false;
                    break;
                }
                // Layer 1 (parity 1): SSM part must match h_alt_s[1], conv part must match h_alt_c[1].
                const float* got_l1 = got + layer_stride;
                if (std::memcmp(got_l1, h_alt_s.data() + ssm_elems, ssm_elems * sizeof(float)) != 0 ||
                    std::memcmp(got_l1 + ssm_elems, h_alt_c.data() + conv_elems, conv_elems * sizeof(float)) != 0) {
                    all_ok = false;
                    break;
                }
            }
            if (all_ok) ok_threads.fetch_add(1, std::memory_order_relaxed);
        });
    }
    for (auto& w : workers) w.join();
    check(ok_threads.load() == kThreads, "test3: all 4 concurrent GDN ping-pong checkpoint_save threads 0-ULP exact");

    // Verify conversation_park_join and conversation_park_join_device are safe across devices.
    strata::core::conversation_park_join_device(dev);
    strata::core::conversation_park_join();

    strata::kernels::gdn_pingpong_unregister_slot(ss.gdn_state_alt);
    (void) cudaFree(ss.gdn_state);
    (void) cudaFree(ss.gdn_state_alt);
    (void) cudaFree(ss.gdn_conv_alt);
    (void) cudaFree(ss.gdn_t2_parity);
#endif
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::printf("xid31_gdn_ckpt_madv_test: skipped (no CUDA device)\n");
        return 77;
    }
    test_conversation_buffer_madv_neighbor_and_stream_safety();
    test_segment_pool_io_pin_preserved();
    test_gdn_t2_multithread_ckpt_save_and_tls_force();

    std::printf("xid31_gdn_ckpt_madv_test: %d checks, %d failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
