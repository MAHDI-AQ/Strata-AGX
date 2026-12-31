// src/agx/core/dflash2_agx.cpp - Strata-AGX DFlash2 multi-GPU ctx_exec_[n] overlap, doom-skip guard,
// and split-head (`STRATA_SPLIT_HEAD_TP4=1` / `STRATA_PEER_HEAD_SPLIT=1`) shortlist gather support.

#include "strata/core/dflash2.hpp"
#include "strata/core/native_head.hpp"
#include "strata/core/on_device.hpp"
#include "strata/kernels/dflash2.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace strata::core {

#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && \
    !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && defined(CUDART_VERSION) && CUDART_VERSION >= 11010
void Dflash2Drafter::spec_ctx_launch_ready(int n, int64_t pos0) {
    if (!spec_ctx_ready_ || spec_ctx_in_flight_ || ctx_pending_ || launched_ || has_deferred() ||
        tree_mode_ || tree16_mode_ ||
        prof_ != nullptr || pos0 < 0 || n < 1 || n > kRows ||
        ctx_exec_[n] == nullptr || exec_[0] == nullptr) {
        return;
    }
    const OnDevice on_device(device_);
    for (int i = 0; i < kRows; ++i) h_ctx_meta_[i] = static_cast<int32_t>(pos0 + std::min(i, n - 1));
    h_ctx_meta_[18] = epoch_;
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (cudaGraphLaunch(ctx_exec_[n], cs2_) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    if (cudaEventRecord(ev_spec_ctx_done_, cs2_) != cudaSuccess) {
        (void) cudaGetLastError();
        (void) cudaStreamQuery(cs2_);
        spec_ctx_in_flight_ = true;
        spec_ctx_ev_valid_ = false;
        spec_ctx_n_ = n;
        spec_ctx_pos0_ = pos0;
        spec_ctx_epoch_ = epoch_;
        return;
    }
    (void) cudaStreamQuery(cs2_);
    spec_ctx_in_flight_ = true;
    spec_ctx_ev_valid_ = true;
    spec_ctx_n_ = n;
    spec_ctx_pos0_ = pos0;
    spec_ctx_epoch_ = epoch_;
}
#endif

void Dflash2Drafter::invalidate_ring_range(int64_t pos0, int count) {
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && \
    !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && defined(CUDART_VERSION) && CUDART_VERSION >= 11010
    spec_ctx_cancel();
#endif
    if (pos0 < 0 || count <= 0) return;
    const int n = std::min<int>(count, kRing);
    for (int i = 0; i < n; ++i) {
        slot_pos_[static_cast<size_t>((pos0 + i) % kRing)] = -1;
    }
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL)
    if (tag_ != nullptr && cs_ != nullptr && device_ >= 0) {
        const OnDevice on_device(device_);
        const int64_t start = pos0 % kRing;
        const int first = static_cast<int>(std::min<int64_t>(n, kRing - start));
        if (cudaMemsetAsync(tag_ + start, 0xff, static_cast<size_t>(first) * sizeof(int64_t), cs_) != cudaSuccess) {
            (void) cudaGetLastError();
        }
        if (first < n) {
            if (cudaMemsetAsync(tag_, 0xff, static_cast<size_t>(n - first) * sizeof(int64_t), cs_) != cudaSuccess) {
                (void) cudaGetLastError();
            }
        }
    }
#endif
}

void Dflash2Drafter::init_split_shortlist_agx(const NativeHead* head, const std::vector<int32_t>& vocab) {
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && \
    !defined(STRATA_DF2_NO_BIND)
    constexpr int kGgmlQ4_0 = 2;
    constexpr int kGgmlQ8_0 = 8;
    constexpr int kGgmlQ6_K = 14;
    if (head == nullptr || !head->is_split() || short_i8_ != nullptr) return;
    if (N_ < 64 || (N_ % 64) != 0) return;
    const int htype = head->type();
    if (htype != kGgmlQ4_0 && htype != kGgmlQ8_0 && htype != kGgmlQ6_K) return;

    const OnDevice on_device(device_);
    int maj = 0;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, device_) != cudaSuccess || maj < 8) {
        (void) cudaGetLastError();
        return;
    }

    const size_t rb = head->row_bytes();
    const int64_t full_rows = rb > 0 ? static_cast<int64_t>(head->weight_bytes() / static_cast<uint64_t>(rb)) : 0;
    if (full_rows <= 0) return;

    static const int short_base_cap = [] {
        const char* e = std::getenv("STRATA_DF2_SHORTLIST_BASE");
        const int v = (e && e[0]) ? std::atoi(e) : 16384;
        return std::max(4096, std::min(65536, v));
    }();

    std::vector<int32_t> base_ids;
    if (!vocab.empty()) {
        const size_t lim = std::min<size_t>(vocab.size(), static_cast<size_t>(short_base_cap));
        base_ids.assign(vocab.begin(), vocab.begin() + static_cast<ptrdiff_t>(lim));
    } else {
        const int64_t lim = std::min<int64_t>(full_rows, static_cast<int64_t>(short_base_cap));
        base_ids.resize(static_cast<size_t>(lim));
        for (int64_t i = 0; i < lim; ++i) base_ids[static_cast<size_t>(i)] = static_cast<int32_t>(i);
    }

    const int n_base = static_cast<int>(base_ids.size());
    if (n_base <= 0) return;
    const int cap_rows = n_base + kShortlistLiveMax;
    const size_t i8_bytes = static_cast<size_t>(cap_rows) * static_cast<size_t>(N_);
    const size_t sc_bytes = static_cast<size_t>(cap_rows) * sizeof(float);
    const size_t voc_bytes = static_cast<size_t>(cap_rows) * sizeof(int32_t);
    const size_t n_blk_s = static_cast<size_t>((cap_rows + 63) / 64);
    const size_t scr_bytes = static_cast<size_t>(kDrafts) * n_blk_s * 16u * 8u + static_cast<size_t>(8) * static_cast<size_t>(N_) + 2048u;
    const size_t gather_bytes = static_cast<size_t>(n_base) * rb;
    size_t fb = 0, tb = 0;
    if (cudaMemGetInfo(&fb, &tb) != cudaSuccess ||
        fb <= i8_bytes + sc_bytes + voc_bytes + scr_bytes + gather_bytes + (512ull << 20)) {
        (void) cudaGetLastError();
        return;
    }

    uint8_t* tmp_raw = nullptr;
    bool ok = cudaMalloc(reinterpret_cast<void**>(&short_i8_), i8_bytes) == cudaSuccess &&
              cudaMalloc(reinterpret_cast<void**>(&short_sc_), sc_bytes) == cudaSuccess &&
              cudaMalloc(reinterpret_cast<void**>(&short_vocab_), voc_bytes) == cudaSuccess &&
              cudaMalloc(reinterpret_cast<void**>(&short_live_ids_dev_), static_cast<size_t>(kShortlistLiveMax) * sizeof(int32_t)) == cudaSuccess &&
              cudaMalloc(reinterpret_cast<void**>(&short_n_dev_), sizeof(int32_t)) == cudaSuccess &&
              cudaMalloc(reinterpret_cast<void**>(&short_scratch_), scr_bytes) == cudaSuccess &&
              cudaMalloc(reinterpret_cast<void**>(&tmp_raw), gather_bytes) == cudaSuccess;
    std::string gerr;
    if (ok) {
        ok = cudaMemcpy(short_vocab_, base_ids.data(), static_cast<size_t>(n_base) * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess &&
             cudaMemcpy(short_n_dev_, &n_base, sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess &&
             head->gather_rows(base_ids.data(), static_cast<int64_t>(n_base), device_, tmp_raw, gerr) &&
             kernels::df2_head_repack_i8(htype, tmp_raw, nullptr, n_base, N_, short_i8_, short_sc_, cs_) &&
             cudaStreamSynchronize(cs_) == cudaSuccess;
    }
    if (tmp_raw != nullptr) (void) cudaFree(tmp_raw);

    if (ok) {
        split_head_agx_ = head;
        full_head_w_ = nullptr;
        full_head_type_ = htype;
        full_head_rows_ = full_rows;
        short_base_ = n_base;
        short_live_ = 0;
        short_live_on_ = true;
        short_in_base_.assign(static_cast<size_t>(full_rows), 0u);
        short_in_live_.assign(static_cast<size_t>(full_rows), 0u);
        for (int32_t id : base_ids) {
            if (id >= 0 && id < full_rows) short_in_base_[static_cast<size_t>(id)] = 1u;
        }
        vram_ += i8_bytes + sc_bytes + voc_bytes + scr_bytes +
                 static_cast<size_t>(kShortlistLiveMax) * sizeof(int32_t) + sizeof(int32_t);
        std::fprintf(stderr,
                     "strata dflash2: fused INT8 MMA top-16 shortlist head active via split-head gather_rows "
                     "(%d base + %d live, %.1f MiB)\n",
                     n_base, kShortlistLiveMax,
                     static_cast<double>(i8_bytes + sc_bytes + voc_bytes + scr_bytes) / 1048576.0);
    } else {
        (void) cudaGetLastError();
        if (short_i8_) (void) cudaFree(short_i8_);
        if (short_sc_) (void) cudaFree(short_sc_);
        if (short_vocab_) (void) cudaFree(short_vocab_);
        if (short_live_ids_dev_) (void) cudaFree(short_live_ids_dev_);
        if (short_n_dev_) (void) cudaFree(short_n_dev_);
        if (short_scratch_) (void) cudaFree(short_scratch_);
        short_i8_ = nullptr; short_sc_ = nullptr; short_vocab_ = nullptr;
        short_live_ids_dev_ = nullptr; short_n_dev_ = nullptr; short_scratch_ = nullptr;
        split_head_agx_ = nullptr;
        short_base_ = 0; short_live_ = 0; short_live_on_ = false;
    }
#else
    (void) head; (void) vocab;
#endif
}

bool Dflash2Drafter::observe_split_shortlist_agx(const int32_t* add, int n_add, int dst_off) {
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && \
    !defined(STRATA_DF2_NO_BIND)
    if (split_head_agx_ == nullptr || add == nullptr || n_add <= 0 || short_i8_ == nullptr || short_sc_ == nullptr) return false;
    const int cap_rows = short_base_ + kShortlistLiveMax;
    if (dst_off < 0 || dst_off > cap_rows || n_add > cap_rows - dst_off) return false;
    const size_t rb = split_head_agx_->row_bytes();
    if (rb == 0) return false;
    const OnDevice on_device(device_);
    if (cs_ != nullptr) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(cs_, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
            (void) cudaGetLastError();
            return false;
        }
    }
    uint8_t* tmp_raw = nullptr;
    const size_t gather_bytes = static_cast<size_t>(n_add) * rb;
    if (cudaMalloc(reinterpret_cast<void**>(&tmp_raw), gather_bytes) != cudaSuccess || tmp_raw == nullptr) {
        (void) cudaGetLastError();
        return false;
    }
    bool ok = false;
    std::string gerr;
    if (split_head_agx_->gather_rows(add, static_cast<int64_t>(n_add), device_, tmp_raw, gerr)) {
        const bool repacked = kernels::df2_head_repack_i8(
            full_head_type_, tmp_raw, nullptr, n_add, N_,
            short_i8_ + static_cast<size_t>(dst_off) * static_cast<size_t>(N_),
            short_sc_ + dst_off, cs_);
        const cudaError_t se = cudaStreamSynchronize(cs_);
        if (repacked && se == cudaSuccess) {
            ok = true;
        } else {
            (void) cudaGetLastError();
        }
    } else {
        (void) cudaGetLastError();
    }
    (void) cudaFree(tmp_raw);
    return ok;
#else
    (void) add; (void) n_add; (void) dst_off;
    return false;
#endif
}

}  // namespace strata::core
