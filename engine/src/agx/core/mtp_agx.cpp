// src/agx/core/mtp_agx.cpp - Strata-AGX Lane C MTP sidecar (B-06, B-10).
//
// Implements:
//   - B-06 (Xid 31 Eradication):
//       * Non-blocking cudaMemsetAsync(..., cs_) + cudaStreamSynchronize(cs_) replacing legacy
//         stream-0 cudaMemset on non-blocking MTP arenas.
//       * Persistent portable pinned host-bounce buffer (h_bounce_pin_) pre-reserved in
//         reserve_prefill() with dedicated non-blocking bounce_d2h_stream_ / bounce_d2h_ev_
//         on r_src_dev and strict OnDevice cleanup on teardown.
//       * Round-7b BADMIT + GROUP_DISTRIBUTED_MTP concurrency race fix: enqueue wait_ev /
//         slot_wait_evs strictly AFTER ensure_*_buffers() and capture_*_chain().
//   - B-10: Opt-in predicates for MTP_Q4_SHARED, MTP_ATTN_CHUNK256, MTP_CHAIN_WIDE, QUAD_FAST.
#include "strata/agx/dispatch_conv_mtp.hpp"

#include <algorithm>
#include <cstring>
#include <vector>

#if defined(__has_include)
#if __has_include(<cuda_runtime.h>) && !defined(STRATA_AGX_CPU_ONLY) && !defined(STRATA_GPU_METAL)
#include <cuda_runtime.h>
#define STRATA_AGX_HAVE_CUDA_RT 1
#endif
#endif

namespace strata::agx::lane_c {
namespace {

#ifdef STRATA_AGX_HAVE_CUDA_RT
struct ScopedCudaDev {
    int prev = 0;
    bool switched = false;
    explicit ScopedCudaDev(int dev) {
        if (dev >= 0 && cudaGetDevice(&prev) == cudaSuccess && prev != dev) {
            if (cudaSetDevice(dev) == cudaSuccess) switched = true;
        }
    }
    ~ScopedCudaDev() {
        if (switched) (void) cudaSetDevice(prev);
    }
};

void destroy_bounce_resources(MtpLaneCExt& ext) noexcept {
    if (ext.bounce_d2h_dev >= 0 && (ext.bounce_d2h_stream != nullptr || ext.bounce_d2h_ev != nullptr)) {
        const ScopedCudaDev on(ext.bounce_d2h_dev);
        auto* s = static_cast<cudaStream_t>(ext.bounce_d2h_stream);
        auto* ev = static_cast<cudaEvent_t>(ext.bounce_d2h_ev);
        if (s != nullptr) (void) cudaStreamSynchronize(s);
        if (ev != nullptr) {
            (void) cudaEventDestroy(ev);
            ext.bounce_d2h_ev = nullptr;
        }
        if (s != nullptr) {
            (void) cudaStreamDestroy(s);
            ext.bounce_d2h_stream = nullptr;
        }
    }
    ext.bounce_d2h_dev = -1;
    if (ext.h_bounce_pin != nullptr) {
        (void) cudaFreeHost(ext.h_bounce_pin);
        ext.h_bounce_pin = nullptr;
        ext.h_bounce_pin_bytes = 0;
    }
}
#endif

}  // namespace

void mtp_on_destroy(const strata::core::MtpDrafter& drafter) noexcept {
    auto ext = mtp_ext_table().erase(&drafter);
    if (!ext) return;
#ifdef STRATA_AGX_HAVE_CUDA_RT
    destroy_bounce_resources(*ext);
#endif
}

bool mtp_memset_arena_async(const strata::core::MtpDrafter& drafter,
                            void* dev_ptr,
                            int value,
                            size_t bytes,
                            void* stream,
                            bool sync_after) noexcept {
    if (dev_ptr == nullptr || bytes == 0) return true;
#ifdef STRATA_AGX_HAVE_CUDA_RT
    if (stream == nullptr) return false;
    auto* cs = static_cast<cudaStream_t>(stream);
    if (cudaMemsetAsync(dev_ptr, value, bytes, cs) != cudaSuccess) return false;
    if (sync_after && cudaStreamSynchronize(cs) != cudaSuccess) return false;
    if (auto ext = mtp_ext_table().get_or_create(&drafter)) {
        ++ext->async_memset_count;
    }
    return true;
#else
    (void) drafter;
    (void) value;
    (void) stream;
    (void) sync_after;
    return false;
#endif
}

bool mtp_reserve_persistent_bounce(const strata::core::MtpDrafter& drafter,
                                   int64_t hc_x_embd,
                                   int64_t chunk_rows,
                                   std::string& err) {
    if (!flags().group_distributed_mtp || hc_x_embd <= 0 || chunk_rows <= 0) return true;
#ifdef STRATA_AGX_HAVE_CUDA_RT
    auto ext = mtp_ext_table().get_or_create(&drafter);
    const size_t req_bytes = static_cast<size_t>(chunk_rows) * static_cast<size_t>(hc_x_embd) * sizeof(float);
    if (ext->h_bounce_pin != nullptr && ext->h_bounce_pin_bytes >= req_bytes) return true;

    if (ext->h_bounce_pin != nullptr) {
        if (ext->bounce_d2h_stream != nullptr && ext->bounce_d2h_dev >= 0) {
            const ScopedCudaDev on_old(ext->bounce_d2h_dev);
            (void) cudaStreamSynchronize(static_cast<cudaStream_t>(ext->bounce_d2h_stream));
        }
        (void) cudaFreeHost(ext->h_bounce_pin);
        ext->h_bounce_pin = nullptr;
        ext->h_bounce_pin_bytes = 0;
    }

    float* new_pin = nullptr;
    const cudaError_t ce = cudaHostAlloc(reinterpret_cast<void**>(&new_pin), req_bytes, cudaHostAllocPortable);
    if (ce != cudaSuccess || new_pin == nullptr) {
        (void) cudaGetLastError();
        err = std::string("mtp_agx: persistent bounce cudaHostAlloc failed: ") + cudaGetErrorString(ce);
        return false;
    }
    ext->h_bounce_pin = new_pin;
    ext->h_bounce_pin_bytes = req_bytes;
    return true;
#else
    (void) drafter;
    (void) err;
    return true;
#endif
}

bool mtp_prefill_host_bounce_transfer(const strata::core::MtpDrafter& drafter,
                                      int r_src_dev,
                                      int dst_dev,
                                      const float* r_src_dev_ptr,
                                      float* dst_dev_ptr,
                                      int64_t n_rows,
                                      int64_t row_floats,
                                      void* dst_stream,
                                      std::string& err) {
    if (n_rows <= 0 || row_floats <= 0 || r_src_dev_ptr == nullptr || dst_dev_ptr == nullptr) return true;
#ifdef STRATA_AGX_HAVE_CUDA_RT
    constexpr int64_t kBounceChunkRows = 256;
    const int64_t chunk_cap = std::min<int64_t>(n_rows, kBounceChunkRows);
    const size_t need_bytes = static_cast<size_t>(chunk_cap) * static_cast<size_t>(row_floats) * sizeof(float);

    auto ext = mtp_ext_table().get_or_create(&drafter);
    std::vector<float> fallback_vec;
    if (ext->h_bounce_pin == nullptr || ext->h_bounce_pin_bytes < need_bytes) {
        std::string alloc_err;
        if (!mtp_reserve_persistent_bounce(drafter, row_floats, kBounceChunkRows, alloc_err)) {
            fallback_vec.resize(static_cast<size_t>(chunk_cap) * static_cast<size_t>(row_floats));
        }
    }
    float* const h_bounce = (ext->h_bounce_pin != nullptr && ext->h_bounce_pin_bytes >= need_bytes)
        ? ext->h_bounce_pin
        : fallback_vec.data();

    // Ensure dedicated non-blocking D2H stream + event on r_src_dev (never legacy stream 0).
    if (ext->bounce_d2h_dev != r_src_dev && (ext->bounce_d2h_stream != nullptr || ext->bounce_d2h_ev != nullptr)) {
        if (ext->bounce_d2h_dev >= 0) {
            const ScopedCudaDev on_old(ext->bounce_d2h_dev);
            auto* old_s = static_cast<cudaStream_t>(ext->bounce_d2h_stream);
            auto* old_ev = static_cast<cudaEvent_t>(ext->bounce_d2h_ev);
            if (old_s) (void) cudaStreamSynchronize(old_s);
            if (old_ev) { (void) cudaEventDestroy(old_ev); ext->bounce_d2h_ev = nullptr; }
            if (old_s) { (void) cudaStreamDestroy(old_s); ext->bounce_d2h_stream = nullptr; }
        }
        ext->bounce_d2h_dev = -1;
    }
    if (ext->bounce_d2h_stream == nullptr || ext->bounce_d2h_ev == nullptr) {
        const ScopedCudaDev on_src(r_src_dev);
        cudaStream_t s = static_cast<cudaStream_t>(ext->bounce_d2h_stream);
        cudaEvent_t ev = static_cast<cudaEvent_t>(ext->bounce_d2h_ev);
        if ((s == nullptr && cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) ||
            (ev == nullptr && cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess)) {
            const cudaError_t ce = cudaGetLastError();
            if (ev) (void) cudaEventDestroy(ev);
            if (s) (void) cudaStreamDestroy(s);
            ext->bounce_d2h_stream = nullptr;
            ext->bounce_d2h_ev = nullptr;
            err = std::string("mtp_agx: bounce stream/event create failed: ") + cudaGetErrorString(ce);
            return false;
        }
        ext->bounce_d2h_stream = s;
        ext->bounce_d2h_ev = ev;
        ext->bounce_d2h_dev = r_src_dev;
    }

    auto* d2h_s = static_cast<cudaStream_t>(ext->bounce_d2h_stream);
    auto* d2h_ev = static_cast<cudaEvent_t>(ext->bounce_d2h_ev);
    auto* dst_s = static_cast<cudaStream_t>(dst_stream);

    for (int64_t off = 0; off < n_rows; off += chunk_cap) {
        const int64_t take = std::min<int64_t>(chunk_cap, n_rows - off);
        const size_t bytes = static_cast<size_t>(take) * static_cast<size_t>(row_floats) * sizeof(float);
        {
            const ScopedCudaDev on_src(r_src_dev);
            cudaError_t ce = cudaMemcpyAsync(h_bounce,
                                             r_src_dev_ptr + off * row_floats,
                                             bytes,
                                             cudaMemcpyDeviceToHost,
                                             d2h_s);
            if (ce == cudaSuccess) ce = cudaEventRecord(d2h_ev, d2h_s);
            if (ce != cudaSuccess) {
                err = std::string("mtp_agx: bounce D2H failed: ") + cudaGetErrorString(ce);
                return false;
            }
        }
        {
            const ScopedCudaDev on_dst(dst_dev);
            cudaError_t ce = cudaStreamWaitEvent(dst_s, d2h_ev, 0);
            if (ce == cudaSuccess) {
                ce = cudaMemcpyAsync(dst_dev_ptr + off * row_floats,
                                     h_bounce,
                                     bytes,
                                     cudaMemcpyHostToDevice,
                                     dst_s);
            }
            if (ce == cudaSuccess && (off + take < n_rows)) {
                // Ensure h_bounce is consumed before next chunk overwrites it.
                ce = cudaStreamSynchronize(dst_s);
            }
            if (ce != cudaSuccess) {
                err = std::string("mtp_agx: bounce H2D failed: ") + cudaGetErrorString(ce);
                return false;
            }
        }
    }
    return true;
#else
    (void) drafter;
    (void) r_src_dev;
    (void) dst_dev;
    (void) dst_stream;
    (void) err;
    return true;
#endif
}

bool mtp_enqueue_wait_events_post_capture(const strata::core::MtpDrafter& drafter,
                                          void* cs_stream,
                                          void* const* wait_evs,
                                          int n_evs,
                                          std::string& err) {
    if (wait_evs == nullptr || n_evs <= 0 || cs_stream == nullptr) return true;
#ifdef STRATA_AGX_HAVE_CUDA_RT
    auto* cs = static_cast<cudaStream_t>(cs_stream);
    for (int i = 0; i < n_evs; ++i) {
        if (wait_evs[i] == nullptr) continue;
        const cudaError_t ce = cudaStreamWaitEvent(cs, static_cast<cudaEvent_t>(wait_evs[i]), 0);
        if (ce != cudaSuccess) {
            err = std::string("mtp_agx: post-capture cudaStreamWaitEvent failed: ") + cudaGetErrorString(ce);
            return false;
        }
    }
    if (auto ext = mtp_ext_table().get_or_create(&drafter)) {
        ext->wait_event_post_capture_count += static_cast<uint64_t>(n_evs);
    }
    return true;
#else
    (void) drafter;
    (void) err;
    return true;
#endif
}

bool mtp_q4_shared_enabled() noexcept { return flags().mtp_q4_shared; }
bool mtp_attn_chunk256_enabled() noexcept { return flags().mtp_attn_chunk256; }
bool mtp_chain_wide_enabled() noexcept { return flags().mtp_chain_wide; }
bool mtp_quad_fast_enabled() noexcept { return flags().mtp_quad_fast; }

}  // namespace strata::agx::lane_c
