// src/agx/core/native_head_ple_agx.cpp - Lane B WeightTable L2_PERSIST (B-02), Boot CRC host bridge (A-17),
// NativeHead Zero-DRAM BM=64 Top-64 / DIST_TOPK orchestration (B-08), and PleVramCache controller (A-15).
#ifdef STRATA_AGX_EXT

#include "strata/agx/dispatch_decode.hpp"
#include "strata/agx/env_decode.hpp"
#include "strata/agx/ext_decode.hpp"
#include "strata/agx/core/boot_weight_crc.hpp"
#include "strata/agx/core/cuda_capture_guard.hpp"
#include "strata/agx/cuda/topk64_types.hpp"
#include "strata/core/native_head.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/weights.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::agx::decode {
namespace {

SidecarRegistry<strata::core::WeightTable, WeightTableDecodeExt>& wt_registry() {
    static SidecarRegistry<strata::core::WeightTable, WeightTableDecodeExt> reg;
    return reg;
}

SidecarRegistry<strata::core::NativeHead, NativeHeadDecodeExt>& head_registry() {
    static SidecarRegistry<strata::core::NativeHead, NativeHeadDecodeExt> reg;
    return reg;
}

struct ZdPeerSync {
    int device = -1;
    int peer_device = -1;
    cudaStream_t peer_stream = nullptr;
    cudaEvent_t ev_in = nullptr;
    cudaEvent_t ev_done = nullptr;
    uint8_t* peer_xq = nullptr;
    size_t peer_xq_bytes = 0;
    uint32_t* nf1_dev0 = nullptr;
    size_t nf1_elems = 0;

    ~ZdPeerSync() {
        if (peer_xq != nullptr) {
            strata::core::OnDevice on(peer_device >= 0 ? peer_device : 0);
            (void) cudaFree(peer_xq);
            peer_xq = nullptr;
        }
        if (nf1_dev0 != nullptr) {
            strata::core::OnDevice on(device >= 0 ? device : 0);
            (void) cudaFree(nf1_dev0);
            nf1_dev0 = nullptr;
        }
        if (ev_done != nullptr) {
            strata::core::OnDevice on(peer_device >= 0 ? peer_device : 0);
            (void) cudaEventDestroy(ev_done);
            ev_done = nullptr;
        }
        if (peer_stream != nullptr) {
            strata::core::OnDevice on(peer_device >= 0 ? peer_device : 0);
            (void) cudaStreamDestroy(peer_stream);
            peer_stream = nullptr;
        }
        if (ev_in != nullptr) {
            strata::core::OnDevice on(device >= 0 ? device : 0);
            (void) cudaEventDestroy(ev_in);
            ev_in = nullptr;
        }
    }
};

std::mutex& zd_sync_mu() {
    static std::mutex mu;
    return mu;
}

std::unordered_map<const strata::core::NativeHead*, std::unique_ptr<ZdPeerSync>>& zd_sync_map() {
    static std::unordered_map<const strata::core::NativeHead*, std::unique_ptr<ZdPeerSync>> m;
    return m;
}

ZdPeerSync* zd_sync_get_or_create(const strata::core::NativeHead& head) {
    std::lock_guard<std::mutex> lk(zd_sync_mu());
    auto& slot = zd_sync_map()[&head];
    if (!slot) {
        slot = std::make_unique<ZdPeerSync>();
        slot->device = head.device();
        slot->peer_device = head.peer_device();
    }
    return slot.get();
}

void zd_sync_erase(const strata::core::NativeHead* head) {
    std::unique_ptr<ZdPeerSync> dead;
    {
        std::lock_guard<std::mutex> lk(zd_sync_mu());
        auto it = zd_sync_map().find(head);
        if (it != zd_sync_map().end()) {
            dead = std::move(it->second);
            zd_sync_map().erase(it);
        }
    }
}

size_t zd_head_n_in(const strata::core::NativeHead& head) noexcept {
    const size_t rb = head.row_bytes();
    if (rb == 0) return 0;
    if (head.type() == 14) return (rb / 210u) * 256u;
    if (head.type() == 13) return (rb / 176u) * 256u;
    return 0;
}

bool zd_ensure_cand_buffers(NativeHeadDecodeExt& ext, const strata::core::NativeHead& head,
                            int n_rows, int nb0, int nb1) {
    if (n_rows <= 0 || nb0 <= 0 || nb1 <= 0) return false;
    if (ext.cand0_dev != nullptr && ext.cand1_peer != nullptr && ext.cand1_dev0 != nullptr &&
        ext.rows_dev0 != nullptr && ext.rows_peer != nullptr &&
        ext.dist_cap_rows >= n_rows && ext.dist_cap_nb0 >= nb0 && ext.dist_cap_nb1 >= nb1) {
        return true;
    }
    const int cap_r = std::max(n_rows, ext.dist_cap_rows);
    const int cap_nb0 = std::max(nb0, ext.dist_cap_nb0);
    const int cap_nb1 = std::max(nb1, ext.dist_cap_nb1);
    const size_t b0 = static_cast<size_t>(cap_r) * static_cast<size_t>(cap_nb0) * strata::kernels::kDistSplitMaxK * sizeof(int2);
    const size_t b1 = static_cast<size_t>(cap_r) * static_cast<size_t>(cap_nb1) * strata::kernels::kDistSplitMaxK * sizeof(int2);
    const size_t br = static_cast<size_t>(cap_r) * sizeof(strata::kernels::SamplerSlotRow);
    const size_t bnf = static_cast<size_t>(cap_r) * static_cast<size_t>(strata::kernels::kNonfiniteBlocks) * sizeof(uint32_t);
    auto realloc_dev = [](int dev, void*& ptr, size_t bytes) -> bool {
        strata::core::OnDevice on(dev >= 0 ? dev : 0);
        if (ptr != nullptr) { (void) cudaFree(ptr); ptr = nullptr; }
        if (cudaMalloc(&ptr, bytes) != cudaSuccess) { (void) cudaGetLastError(); return false; }
        return true;
    };
    if (!realloc_dev(head.device(), ext.cand0_dev, b0) ||
        !realloc_dev(head.device(), ext.cand1_dev0, b1) ||
        !realloc_dev(head.device(), ext.rows_dev0, br) ||
        !realloc_dev(head.peer_device(), ext.cand1_peer, b1) ||
        !realloc_dev(head.peer_device(), ext.rows_peer, br)) {
        return false;
    }
    {
        strata::core::OnDevice on0(head.device());
        if (ext.zd_nf0 != nullptr) { (void) cudaFree(ext.zd_nf0); ext.zd_nf0 = nullptr; }
        if (cudaMalloc(&ext.zd_nf0, bnf) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    }
    {
        strata::core::OnDevice on1(head.peer_device());
        if (ext.zd_nf1_peer != nullptr) { (void) cudaFree(ext.zd_nf1_peer); ext.zd_nf1_peer = nullptr; }
        if (cudaMalloc(&ext.zd_nf1_peer, bnf) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    }
    ext.dist_cap_rows = cap_r;
    ext.dist_cap_nb0 = cap_nb0;
    ext.dist_cap_nb1 = cap_nb1;
    return true;
}

bool zd_ensure_sync(ZdPeerSync* sy, size_t q8_bytes, size_t nf_elems) {
    if (sy == nullptr) return false;
    if (sy->ev_in == nullptr) {
        strata::core::OnDevice on0(sy->device);
        if (cudaEventCreateWithFlags(&sy->ev_in, cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    if (sy->peer_stream == nullptr) {
        strata::core::OnDevice on1(sy->peer_device);
        if (cudaStreamCreateWithFlags(&sy->peer_stream, cudaStreamNonBlocking) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    if (sy->ev_done == nullptr) {
        strata::core::OnDevice on1(sy->peer_device);
        if (cudaEventCreateWithFlags(&sy->ev_done, cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    if (q8_bytes > sy->peer_xq_bytes) {
        strata::core::OnDevice on1(sy->peer_device);
        if (sy->peer_xq != nullptr) { (void) cudaFree(sy->peer_xq); sy->peer_xq = nullptr; sy->peer_xq_bytes = 0; }
        if (cudaMalloc(&sy->peer_xq, q8_bytes) != cudaSuccess) { (void) cudaGetLastError(); return false; }
        sy->peer_xq_bytes = q8_bytes;
    }
    if (nf_elems > sy->nf1_elems) {
        strata::core::OnDevice on0(sy->device);
        if (sy->nf1_dev0 != nullptr) { (void) cudaFree(sy->nf1_dev0); sy->nf1_dev0 = nullptr; sy->nf1_elems = 0; }
        if (cudaMalloc(&sy->nf1_dev0, nf_elems * sizeof(uint32_t)) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        sy->nf1_elems = nf_elems;
    }
    return true;
}

bool zd_stream_capturing(void* stream) noexcept {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(static_cast<cudaStream_t>(stream), &st) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return st != cudaStreamCaptureStatusNone;
}

}  // namespace

// ---- WeightTable L2_PERSIST (B-02) & Boot CRC bridge (A-17) ----
WeightTableDecodeExt::~WeightTableDecodeExt() {
#ifndef _WIN32
    if (l2_slab != nullptr) {
        (void) cudaFree(l2_slab);
        l2_slab = nullptr;
        l2_bytes = 0;
    }
#endif
}

WeightTableDecodeExt& weight_table_ext(const strata::core::WeightTable* self) {
    return wt_registry().get_or_create(self);
}

WeightTableDecodeExt* weight_table_ext_if_present(const strata::core::WeightTable* self) {
    return wt_registry().find(self);
}

void on_weight_table_destroy(const strata::core::WeightTable* self) {
    wt_registry().erase(self);
}

void weight_table_release_l2_persist(strata::core::WeightTable& wt) {
    on_weight_table_destroy(&wt);
}

bool weight_table_crc_enabled() {
    return strata::core::boot_weight_crc_enabled();
}

void weight_table_crc_record(int dev, const char* kind, const char* tag, const void* dev_ptr,
                             uint64_t bytes, const void* host_ptr) {
    if (!strata::core::boot_weight_crc_enabled()) return;
    if (dev < 0) {
        if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return; }
    }
    strata::core::boot_crc_record(dev, kind, tag, dev_ptr, bytes, host_ptr);
}

bool weight_table_pack_l2_persist(strata::core::WeightTable& wt, int dev, std::string& err) {
#ifdef _WIN32
    (void) wt; (void) dev; (void) err;
    return true;
#else
    (void) err;
    if (!strata::agx::decode_env::l2_persist()) return true;
    WeightTableDecodeExt& ext = weight_table_ext(&wt);
    if (ext.l2_slab != nullptr) return true;
    int major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return true;
    }
    if (major != 8 || minor != 9) return true;
    int l2_max = 0, max_win = 0;
    (void) cudaDeviceGetAttribute(&l2_max, cudaDevAttrMaxPersistingL2CacheSize, dev);
    (void) cudaDeviceGetAttribute(&max_win, cudaDevAttrMaxAccessPolicyWindowSize, dev);
    if (l2_max <= 0 || max_win <= 0) return true;
    const size_t budget = std::min<size_t>(
        static_cast<size_t>(44) << 20,
        std::min<size_t>(static_cast<size_t>(l2_max) * 85 / 100, static_cast<size_t>(max_win)));
    auto is_hot_small = [](const std::string& k) -> bool {
        return k.find("hc_attn_norm") != std::string::npos ||
               k.find("hc_ffn_norm") != std::string::npos ||
               k.find("hc_attn_inject") != std::string::npos ||
               k.find("hc_ffn_inject") != std::string::npos ||
               k.find("ffn_gate_inp.weight") != std::string::npos ||
               k.find("ffn_gate_inp_shexp.weight") != std::string::npos ||
               k.find("ssm_a") != std::string::npos ||
               k.find("ssm_dt.bias") != std::string::npos ||
               k.find("ssm_norm.weight") != std::string::npos ||
               k.find("ssm_conv1d.weight") != std::string::npos ||
               k.find("ssm_alpha.weight") != std::string::npos ||
               k.find("ssm_beta.weight") != std::string::npos ||
               k.find("indexer.k_proj.weight") != std::string::npos ||
               k.find("output_norm.weight") != std::string::npos;
    };
    auto align256 = [](size_t n) { return (n + 255) & ~static_cast<size_t>(255); };
    std::vector<std::pair<std::string, strata::core::WeightRef*>> candidates;
    for (const auto& kv : wt.all()) {
        if (!kv.second.resident || kv.second.data == nullptr || kv.second.bytes == 0 || kv.second.q8_scale != nullptr) {
            continue;
        }
        if (!is_hot_small(kv.first)) continue;
        candidates.emplace_back(kv.first, const_cast<strata::core::WeightRef*>(&kv.second));
    }
    std::sort(candidates.begin(), candidates.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    std::vector<strata::core::WeightRef*> picks;
    size_t total = 0;
    for (const auto& c : candidates) {
        const size_t ab = align256(c.second->bytes);
        if (total + ab > budget) continue;
        picks.push_back(c.second);
        total += ab;
    }
    if (picks.empty() || total == 0) return true;
    void* slab = nullptr;
    if (const cudaError_t cerr = cudaMalloc(&slab, total); cerr != cudaSuccess) {
        std::fprintf(stderr, "strata: STRATA_L2_PERSIST=1 GPU%d: cudaMalloc(%zu) failed: %s\n",
                     dev, total, cudaGetErrorString(cerr));
        (void) cudaGetLastError();
        return true;
    }
    std::vector<const void*> staged_ptrs(picks.size(), nullptr);
    size_t off = 0;
    for (size_t i = 0; i < picks.size(); ++i) {
        strata::core::WeightRef* w = picks[i];
        void* dst = static_cast<uint8_t*>(slab) + off;
        if (const cudaError_t cerr = cudaMemcpy(dst, w->data, w->bytes, cudaMemcpyDeviceToDevice); cerr != cudaSuccess) {
            std::fprintf(stderr, "strata: STRATA_L2_PERSIST=1 GPU%d: cudaMemcpy(%zu) failed: %s\n",
                         dev, static_cast<size_t>(w->bytes), cudaGetErrorString(cerr));
            (void) cudaFree(slab);
            (void) cudaGetLastError();
            return true;
        }
        staged_ptrs[i] = dst;
        off += align256(w->bytes);
    }
    for (size_t i = 0; i < picks.size(); ++i) picks[i]->data = staged_ptrs[i];
    ext.l2_slab = slab;
    ext.l2_bytes = total;
    ext.l2_dev = dev;
    std::fprintf(stderr, "strata: STRATA_L2_PERSIST=1 GPU%d: packed %zu hot tensors (%.2f MiB, L2 max %.2f MiB)\n",
                 dev, picks.size(), static_cast<double>(total) / (1024.0 * 1024.0),
                 static_cast<double>(l2_max) / (1024.0 * 1024.0));
    return true;
#endif
}

// ---- NativeHead Zero-DRAM BM=64 Top-64 & DIST_TOPK (B-08) ----
NativeHeadDecodeExt::~NativeHeadDecodeExt() {
    auto free_dev = [](int d, void*& p) {
        if (p == nullptr) return;
        strata::core::OnDevice on(d >= 0 ? d : 0);
        (void) cudaFree(p);
        p = nullptr;
    };
    free_dev(device, cand0_dev);
    free_dev(device, cand1_dev0);
    free_dev(device, rows_dev0);
    free_dev(peer_device, cand1_peer);
    free_dev(peer_device, rows_peer);
    if (hist_dev0 != nullptr) { strata::core::OnDevice on(device >= 0 ? device : 0); (void) cudaFree(hist_dev0); hist_dev0 = nullptr; }
    if (hist_peer != nullptr) { strata::core::OnDevice on(peer_device >= 0 ? peer_device : 0); (void) cudaFree(hist_peer); hist_peer = nullptr; }
    if (zd_nf0 != nullptr) { strata::core::OnDevice on(device >= 0 ? device : 0); (void) cudaFree(zd_nf0); zd_nf0 = nullptr; }
    if (zd_nf1_peer != nullptr) { strata::core::OnDevice on(peer_device >= 0 ? peer_device : 0); (void) cudaFree(zd_nf1_peer); zd_nf1_peer = nullptr; }
    if (d_pen_table0 != nullptr) { strata::core::OnDevice on(device >= 0 ? device : 0); (void) cudaFree(d_pen_table0); d_pen_table0 = nullptr; }
    if (d_pen_table1 != nullptr) { strata::core::OnDevice on(peer_device >= 0 ? peer_device : 0); (void) cudaFree(d_pen_table1); d_pen_table1 = nullptr; }
    if (h_pen_table != nullptr) { (void) cudaFreeHost(h_pen_table); h_pen_table = nullptr; }
    if (h_hist_pin != nullptr) { (void) cudaFreeHost(h_hist_pin); h_hist_pin = nullptr; }
    if (h_xq != nullptr) { (void) cudaFreeHost(h_xq); h_xq = nullptr; }
    if (h_meta_buf != nullptr) { (void) cudaFreeHost(h_meta_buf); h_meta_buf = nullptr; }
}

NativeHeadDecodeExt& native_head_ext(const strata::core::NativeHead* self) {
    return head_registry().get_or_create(self);
}

NativeHeadDecodeExt* native_head_ext_if_present(const strata::core::NativeHead* self) {
    return head_registry().find(self);
}

void on_native_head_destroy(const strata::core::NativeHead* self) {
    zd_sync_erase(self);
    head_registry().erase(self);
}

bool native_head_supports_zero_dram_topk(const strata::core::NativeHead& head) noexcept {
    if (!head.is_split() || head.peer_device() < 0) return false;
    const int t = head.type();
    return (t == 14 /* Q6_K */ || t == 13 /* Q5_K */) &&
           head.split_rows0() > 0 && head.split_rows1() > 0;
}

bool native_head_prepare_zero_dram_topk(const strata::core::NativeHead& head, int max_t) {
    if (!strata::agx::decode_env::split_head_zero_dram() || !native_head_supports_zero_dram_topk(head)) return false;
    const int want_t = std::min(std::max(1, max_t), strata::kernels::kTopk64MaxPenRows);
    const int nb0 = (head.split_rows0() + strata::kernels::kDistSplitBlockSpan - 1) / strata::kernels::kDistSplitBlockSpan;
    const int nb1 = (head.split_rows1() + strata::kernels::kDistSplitBlockSpan - 1) / strata::kernels::kDistSplitBlockSpan;
    if (nb0 + nb1 > strata::kernels::kDistSplitMaxBlocks) return false;
    NativeHeadDecodeExt& ext = native_head_ext(&head);
    ext.device = head.device();
    ext.peer_device = head.peer_device();
    if (ext.h_pen_table == nullptr) {
        if (cudaHostAlloc(&ext.h_pen_table, sizeof(strata::kernels::Topk64PenaltyTable), cudaHostAllocDefault) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        std::memset(ext.h_pen_table, 0, sizeof(strata::kernels::Topk64PenaltyTable));
    }
    if (ext.d_pen_table0 == nullptr) {
        strata::core::OnDevice on(head.device());
        if (cudaMalloc(&ext.d_pen_table0, sizeof(strata::kernels::Topk64PenaltyTable)) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    if (ext.d_pen_table1 == nullptr) {
        strata::core::OnDevice on(head.peer_device());
        if (cudaMalloc(&ext.d_pen_table1, sizeof(strata::kernels::Topk64PenaltyTable)) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    const size_t n_in = zd_head_n_in(head);
    if (n_in == 0) return false;
    {
        strata::core::OnDevice on(head.device());
        if (!dense_bm64_topk64_prepare_agx(head.type(), static_cast<int>(n_in), head.split_rows0(), want_t)) return false;
    }
    {
        strata::core::OnDevice on(head.peer_device());
        if (!dense_bm64_topk64_prepare_agx(head.type(), static_cast<int>(n_in), head.split_rows1(), want_t)) return false;
    }
    if (!zd_ensure_cand_buffers(ext, head, want_t, nb0, nb1)) return false;
    const size_t q8_bytes = strata::kernels::native_q8_1_bytes(static_cast<int>(n_in), want_t);
    const size_t nf_elems = static_cast<size_t>(want_t) * static_cast<size_t>(strata::kernels::kNonfiniteBlocks);
    if (!zd_ensure_sync(zd_sync_get_or_create(head), q8_bytes, nf_elems)) return false;
    ext.zero_dram_prepared = true;
    return true;
}

bool native_head_stage_zero_dram_penalties(const strata::core::NativeHead& head,
                                           const strata::kernels::SamplerParams* params_host,
                                           const int32_t* const* hist_host_ptrs,
                                           const int* hist_lens, int T, void* stream0) {
    NativeHeadDecodeExt* ext = native_head_ext_if_present(&head);
    if (ext == nullptr || !ext->zero_dram_prepared || ext->h_pen_table == nullptr) return false;
    const int n = std::min(std::max(0, T), strata::kernels::kTopk64MaxPenRows);
    const int full_vocab = head.split_rows0() + head.split_rows1();
    ext->h_pen_table->active_mask = 0u;
    for (int t = 0; t < n; ++t) {
        if (params_host == nullptr || hist_host_ptrs == nullptr || hist_lens == nullptr) continue;
        const auto& sp = params_host[t];
        if (strata::kernels::pack_topk64_penalty_row(
                hist_host_ptrs[t], hist_lens[t], sp.penalty_last_n,
                sp.penalty_repeat, sp.penalty_freq, sp.penalty_present,
                full_vocab, ext->h_pen_table->rows[t])) {
            ext->h_pen_table->active_mask |= (1u << t);
        }
    }
    auto cs = static_cast<cudaStream_t>(stream0);
    if (ext->d_pen_table0 != nullptr) {
        (void) cudaMemcpyAsync(ext->d_pen_table0, ext->h_pen_table,
                               sizeof(strata::kernels::Topk64PenaltyTable),
                               cudaMemcpyHostToDevice, cs);
    }
    if (ext->d_pen_table1 != nullptr) {
        ZdPeerSync* sy = zd_sync_get_or_create(head);
        cudaStream_t ps = (sy != nullptr) ? sy->peer_stream : nullptr;
        strata::core::OnDevice on1(head.peer_device());
        (void) cudaMemcpyAsync(ext->d_pen_table1, ext->h_pen_table,
                               sizeof(strata::kernels::Topk64PenaltyTable),
                               cudaMemcpyHostToDevice, ps);
    }
    return true;
}

bool native_head_stage_zero_dram_penalties_from_dev_hist(
    const strata::core::NativeHead& head, const strata::kernels::SamplerParams& sp,
    const int32_t* dev0_hist, int hist_len, int T, void* stream0) {
    (void) dev0_hist;
    const bool pen = sp.penalty_last_n > 0 &&
                     (sp.penalty_repeat != 1.0f || sp.penalty_freq != 0.0f || sp.penalty_present != 0.0f);
    if (!pen || hist_len <= 0) {
        return native_head_stage_zero_dram_penalties(head, nullptr, nullptr, nullptr, T, stream0);
    }
    return false;
}

bool native_head_try_verify_split_zero_dram(const strata::core::NativeHead& head, const void* xq, void*,
                                            float*, int h0, int HT, bool, void*, int32_t*, uint32_t* m_nf_row,
                                            void* stream0, bool skip_argmax, bool zero_dram_topk,
                                            bool* zero_dram_used) {
    if (zero_dram_used != nullptr) *zero_dram_used = false;
    if (!zero_dram_topk || !skip_argmax) return false;
    if (!strata::agx::decode_env::split_head_zero_dram() || !native_head_supports_zero_dram_topk(head)) return false;
    if (xq == nullptr || h0 < 0 || HT < 1 || HT > strata::kernels::kTopk64MaxPenRows ||
        (h0 + HT) > head.max_split_t()) {
        return false;
    }
    const int nb0 = (head.split_rows0() + strata::kernels::kDistSplitBlockSpan - 1) / strata::kernels::kDistSplitBlockSpan;
    const int nb1 = (head.split_rows1() + strata::kernels::kDistSplitBlockSpan - 1) / strata::kernels::kDistSplitBlockSpan;
    if (nb0 <= 0 || nb1 <= 0 || nb0 + nb1 > strata::kernels::kDistSplitMaxBlocks) return false;
    const size_t n_in = zd_head_n_in(head);
    if (n_in == 0) return false;
    const bool capturing = zd_stream_capturing(stream0);
    NativeHeadDecodeExt& ext = native_head_ext(&head);
    ext.device = head.device();
    ext.peer_device = head.peer_device();
    bool kern_ok = false;
    {
        strata::core::OnDevice on0(head.device());
        kern_ok = dense_bm64_topk64_ready_agx(head.type(), static_cast<int>(n_in), head.split_rows0(), HT);
    }
    if (kern_ok) {
        strata::core::OnDevice on1(head.peer_device());
        kern_ok = dense_bm64_topk64_ready_agx(head.type(), static_cast<int>(n_in), head.split_rows1(), HT);
    }
    if ((!ext.zero_dram_prepared || !kern_ok) && !capturing) {
        if (!native_head_prepare_zero_dram_topk(head, h0 + HT)) return false;
        kern_ok = true;
    }
    if (!ext.zero_dram_prepared || !kern_ok) return false;
    if (!capturing && !zd_ensure_cand_buffers(ext, head, h0 + HT, nb0, nb1)) return false;
    if (ext.cand0_dev == nullptr || ext.cand1_peer == nullptr || ext.cand1_dev0 == nullptr ||
        ext.dist_cap_rows < h0 + HT || ext.dist_cap_nb0 < nb0 || ext.dist_cap_nb1 < nb1) {
        return false;
    }
    const size_t q8_bytes = strata::kernels::native_q8_1_bytes(static_cast<int>(n_in), HT);
    const size_t nf_elems = static_cast<size_t>(HT) * static_cast<size_t>(strata::kernels::kNonfiniteBlocks);
    ZdPeerSync* sy = zd_sync_get_or_create(head);
    if (!capturing && !zd_ensure_sync(sy, q8_bytes, nf_elems)) return false;
    if (sy == nullptr || sy->peer_stream == nullptr || sy->ev_in == nullptr || sy->ev_done == nullptr ||
        sy->peer_xq == nullptr || sy->peer_xq_bytes < q8_bytes ||
        (m_nf_row != nullptr && (sy->nf1_dev0 == nullptr || sy->nf1_elems < nf_elems))) {
        return false;
    }

    auto cs0 = static_cast<cudaStream_t>(stream0);
    auto ps = sy->peer_stream;
    const int k_stride = strata::kernels::kDistSplitMaxK;
    const int full_vocab = head.split_rows0() + head.split_rows1();
    auto* c0 = static_cast<int2*>(ext.cand0_dev) + static_cast<size_t>(h0) * static_cast<size_t>(nb0) * k_stride;
    auto* pc = static_cast<int2*>(ext.cand1_peer) + static_cast<size_t>(h0) * static_cast<size_t>(nb1) * k_stride;
    auto* c1 = static_cast<int2*>(ext.cand1_dev0) + static_cast<size_t>(h0) * static_cast<size_t>(nb1) * k_stride;
    const size_t peer_cand_bytes = static_cast<size_t>(HT) * static_cast<size_t>(nb1) * k_stride * sizeof(int2);
    const bool same_dev = (head.device() == head.peer_device());

    if (cudaEventRecord(sy->ev_in, cs0) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    {
        strata::core::OnDevice on1(head.peer_device());
        if (cudaStreamWaitEvent(ps, sy->ev_in, 0) != cudaSuccess ||
            cudaMemcpyAsync(sy->peer_xq, xq, q8_bytes, cudaMemcpyDefault, ps) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        if (!dense_bm64_topk64_mmvq_agx(
                head.type(), head.peer_weights(), sy->peer_xq, pc,
                m_nf_row != nullptr ? ext.zd_nf1_peer : nullptr,
                static_cast<int>(n_in), head.split_rows1(), head.split_rows0(),
                HT, k_stride, ps, full_vocab, ext.d_pen_table1, h0)) {
            return false;
        }
        if (cudaMemcpyAsync(c1, pc, peer_cand_bytes, cudaMemcpyDefault, ps) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        if (m_nf_row != nullptr &&
            cudaMemcpyAsync(sy->nf1_dev0, ext.zd_nf1_peer, nf_elems * sizeof(uint32_t), cudaMemcpyDefault, ps) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        if (cudaEventRecord(sy->ev_done, ps) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    }
    if (same_dev) {
        if (cudaStreamWaitEvent(cs0, sy->ev_done, 0) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    }
    if (!dense_bm64_topk64_mmvq_agx(
            head.type(), head.weights(), xq, c0, m_nf_row,
            static_cast<int>(n_in), head.split_rows0(), 0,
            HT, k_stride, cs0, full_vocab, ext.d_pen_table0, h0)) {
        return false;
    }
    if (!same_dev) {
        if (cudaStreamWaitEvent(cs0, sy->ev_done, 0) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    }
    if (m_nf_row != nullptr) {
        strata::kernels::or_u32_rows(m_nf_row, sy->nf1_dev0, static_cast<int>(nf_elems), cs0);
    }
    if (zero_dram_used != nullptr) *zero_dram_used = true;
    return true;
}

bool native_head_sample_split_dist_topk_slots(
    const strata::core::NativeHead& head, const float*, int T,
    const strata::kernels::SamplerSlotRow* rows_host, int n_rows, const int32_t*,
    const int32_t*, int, int32_t* out_dev, void* stream0, void* merged_topk_out) {
    if (!head.is_split() || rows_host == nullptr || out_dev == nullptr || n_rows <= 0 || T <= 0) return false;
    NativeHeadDecodeExt* ext = native_head_ext_if_present(&head);
    if (ext == nullptr || ext->cand0_dev == nullptr || ext->cand1_dev0 == nullptr || ext->rows_dev0 == nullptr) {
        return false;
    }
    int nb0 = 0, nb1 = 0, k_stride = 0;
    if (!sampler_dist_split_supported_agx(head.split_rows0(), head.split_rows1(), rows_host, n_rows,
                                          nb0, nb1, k_stride, stream0)) {
        return false;
    }
    if (ext->dist_cap_rows < n_rows || ext->dist_cap_nb0 < nb0 || ext->dist_cap_nb1 < nb1) return false;
    auto cs0 = static_cast<cudaStream_t>(stream0);
    if (cudaMemcpyAsync(ext->rows_dev0, rows_host,
                        static_cast<size_t>(n_rows) * sizeof(strata::kernels::SamplerSlotRow),
                        cudaMemcpyHostToDevice, cs0) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    const int full_vocab = head.split_rows0() + head.split_rows1();
    return sampler_dist_split_merge_slots_agx(
        ext->cand0_dev, nb0, ext->cand1_dev0, nb1, strata::kernels::kDistSplitMaxK, full_vocab,
        static_cast<const strata::kernels::SamplerSlotRow*>(ext->rows_dev0), n_rows,
        out_dev, stream0, merged_topk_out);
}

bool native_head_sample_split_dist_topk_uniform(
    const strata::core::NativeHead& head, const float* head_logits_dev0, int T,
    const int32_t* dev0_hist, int hist_len, const strata::kernels::SamplerParams& p,
    int32_t* out_dev, void* stream0, void* merged_topk_out) {
    if (T <= 0 || T > strata::kernels::kDistSplitMaxRows) return false;
    std::vector<strata::kernels::SamplerSlotRow> rows(static_cast<size_t>(T));
    for (int t = 0; t < T; ++t) {
        rows[static_cast<size_t>(t)].params = p;
        rows[static_cast<size_t>(t)].params.counter = p.counter + static_cast<uint64_t>(t);
        rows[static_cast<size_t>(t)].history = (dev0_hist != nullptr && hist_len > 0)
            ? (dev0_hist + static_cast<size_t>(t) * static_cast<size_t>(hist_len)) : nullptr;
        rows[static_cast<size_t>(t)].history_len = (dev0_hist != nullptr && hist_len > 0) ? hist_len : 0;
        rows[static_cast<size_t>(t)].logits_row = t;
        rows[static_cast<size_t>(t)].out_idx = t;
    }
    return native_head_sample_split_dist_topk_slots(
        head, head_logits_dev0, T, rows.data(), T, nullptr, dev0_hist, hist_len,
        out_dev, stream0, merged_topk_out);
}

bool native_head_sample_split_dist_topk_spec(
    const strata::core::NativeHead& head, const float*, int T,
    const strata::kernels::SamplerParams& p, const int32_t* dtok, const int32_t* qbuf, int n_q,
    bool augmented, int32_t* out_dev, void* stream0) {
    if (!head.is_split() || out_dev == nullptr || T <= 0 || T > strata::kernels::kDistSplitMaxRows) return false;
    NativeHeadDecodeExt* ext = native_head_ext_if_present(&head);
    if (ext == nullptr || ext->cand0_dev == nullptr || ext->cand1_dev0 == nullptr) return false;
    const int nb0 = (head.split_rows0() + strata::kernels::kDistSplitBlockSpan - 1) / strata::kernels::kDistSplitBlockSpan;
    const int nb1 = (head.split_rows1() + strata::kernels::kDistSplitBlockSpan - 1) / strata::kernels::kDistSplitBlockSpan;
    if (ext->dist_cap_rows < T || ext->dist_cap_nb0 < nb0 || ext->dist_cap_nb1 < nb1) return false;
    const int full_vocab = head.split_rows0() + head.split_rows1();
    return sampler_dist_split_merge_spec_agx(
        ext->cand0_dev, nb0, ext->cand1_dev0, nb1, strata::kernels::kDistSplitMaxK, full_vocab,
        p, T, dtok, qbuf, n_q, augmented, out_dev, stream0);
}

}  // namespace strata::agx::decode

// ---- PleVramCache host controller (A-15) ----
namespace strata::kernels {

struct PleVramCache::Impl {
    PleTable* table = nullptr;
    int device = 0;
    bool active = false;
    std::vector<void*> uva_reg_ptrs;
    const uint8_t* host_raw = nullptr;
    uint64_t table_bytes = 0;
    uint64_t pool_bytes = 0;
    uint64_t tag_bytes = 0;
    PleVramCacheDev dev_desc{};
    PleVramCacheDir dir;

    // Device allocations on Stage 0
    uint32_t* d_tag4 = nullptr;
    uint8_t*  d_vram_pool = nullptr;
    uint32_t* d_miss_head = nullptr;
    uint8_t*  d_prom_rows = nullptr;
    uint32_t* d_prom_set = nullptr;
    uint8_t*  d_prom_way = nullptr;
    uint32_t* d_prom_tag4 = nullptr;

    // Mapped / pinned host allocations
    uint32_t* h_miss_ring = nullptr;
    uint32_t* m_miss_ring = nullptr;
    uint32_t* h_miss_head = nullptr;
    uint8_t*  h_prom_rows[2] = {};
    uint32_t* h_prom_set[2] = {};
    uint8_t*  h_prom_way[2] = {};
    uint32_t* h_prom_tag4[2] = {};
    uint32_t  prom_count[2] = {};
    cudaEvent_t ev_prom_done[2] = {};
    static constexpr int kBufIdle = 0;
    static constexpr int kBufReady = 1;
    static constexpr int kBufInFlight = 2;

    std::atomic<int> buf_state[2]{};   // kBufIdle -> kBufReady -> kBufInFlight -> kBufIdle
    std::atomic<int> ready_buf{-1};    // -1 or buffer index strictly in kBufReady

    // Promoter thread synchronization & telemetry
    std::mutex mu;
    std::mutex dir_mu;
    std::condition_variable cv;
    bool wake_req = false;
    std::atomic<bool> stop_promoter{false};
    std::thread promoter;
    uint32_t miss_tail = 0;
    uint32_t step_counter = 0;
    std::atomic<uint64_t> promoted_rows{0};
    std::atomic<uint64_t> misses_observed{0};
    std::mutex shutdown_mu;

    static void pre_close_trampoline(void* ctx) {
        if (ctx != nullptr) {
            static_cast<PleVramCache::Impl*>(ctx)->shutdown_internal(true);
        }
    }

    void stage_items_to_buf(int b, const std::vector<PleVramPromoteItem>& items) noexcept {
        const uint32_t rb_h = dev_desc.rb_host;
        const uint32_t rb_d = dev_desc.rb_dev;
        const uint32_t pad = rb_d - rb_h;
        for (size_t i = 0; i < items.size(); ++i) {
            const auto& it = items[i];
            uint8_t* dst = h_prom_rows[b] + i * static_cast<size_t>(rb_d);
            std::memcpy(dst, host_raw + static_cast<size_t>(it.row_id) * static_cast<size_t>(rb_h),
                        static_cast<size_t>(rb_h));
            if (pad > 0u) std::memset(dst + rb_h, 0, pad);
            h_prom_set[b][i] = it.set;
            h_prom_way[b][i] = it.way;
            h_prom_tag4[b][i] = it.new_tag4;
        }
        prom_count[b] = static_cast<uint32_t>(items.size());
    }

    void promoter_loop() {
        std::vector<uint32_t> cands;
        cands.reserve(2048);
        std::vector<PleVramPromoteItem> items;
        items.reserve(kPleVramPromoteMax);
        while (!stop_promoter.load(std::memory_order_acquire)) {
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait_for(lk, std::chrono::milliseconds(2), [&] {
                    return stop_promoter.load(std::memory_order_acquire) || wake_req;
                });
                wake_req = false;
            }
            if (stop_promoter.load(std::memory_order_acquire)) break;

            // Strict 1-pending-batch FIFO invariant: never mutate host `dir` or stage a new batch
            // while an earlier batch is still waiting in `ready_buf` to be installed on GPU.
            if (ready_buf.load(std::memory_order_acquire) >= 0) continue;

            int free_b = -1;
            for (int b = 0; b < 2; ++b) {
                if (buf_state[b].load(std::memory_order_acquire) == kBufIdle) {
                    free_b = b;
                    break;
                }
            }
            if (free_b < 0) continue;

            cands.clear();
            const uint32_t head_snap = h_miss_head ? *reinterpret_cast<volatile uint32_t*>(h_miss_head) : miss_tail;
            // Signed delta avoids uint32_t underflow when `miss_tail` runs ahead of lagged `h_miss_head`.
            const int32_t signed_delta = static_cast<int32_t>(head_snap - miss_tail);
            if (signed_delta > static_cast<int32_t>(kPleVramMissRingCap)) {
                miss_tail = head_snap - 2048u;
            }
            constexpr uint32_t kDrainMax = 2048u;
            volatile uint32_t* const ring = h_miss_ring;
            uint32_t scanned = 0u;
            for (; scanned < kDrainMax; ++scanned) {
                const uint32_t idx = (miss_tail + scanned) & (kPleVramMissRingCap - 1u);
                const uint32_t r = ring[idx];
                if (r == kPleVramMissEmpty) break;
                ring[idx] = kPleVramMissEmpty;
                cands.push_back(r);
            }
            miss_tail += scanned;
            if (cands.empty()) continue;
            misses_observed.fetch_add(cands.size(), std::memory_order_relaxed);
            {
                std::lock_guard<std::mutex> dlk(dir_mu);
                if (stop_promoter.load(std::memory_order_acquire)) break;
                if (ready_buf.load(std::memory_order_acquire) >= 0) continue;
                free_b = -1;
                for (int b = 0; b < 2; ++b) {
                    if (buf_state[b].load(std::memory_order_acquire) == kBufIdle) {
                        free_b = b;
                        break;
                    }
                }
                if (free_b < 0) continue;
                dir.pack_promote_batch(cands.data(), cands.size(), items, kPleVramPromoteMax, false);
                if (items.empty()) continue;
                stage_items_to_buf(free_b, items);
                buf_state[free_b].store(kBufReady, std::memory_order_release);
                ready_buf.store(free_b, std::memory_order_release);
            }
        }
    }

    // Caller MUST hold `dir_mu` and have `OnDevice(device)` active.
    bool submit_buf_locked(int b, cudaStream_t cs, bool sync_stream, std::string* err) {
        const uint32_t k = prom_count[b];
        if (k == 0u) {
            ready_buf.store(-1, std::memory_order_release);
            buf_state[b].store(kBufIdle, std::memory_order_release);
            return true;
        }
        const int other = 1 - b;
        if (buf_state[other].load(std::memory_order_acquire) == kBufInFlight && ev_prom_done[other] != nullptr) {
            if (sync_stream) {
                (void) cudaEventSynchronize(ev_prom_done[other]);
                int exp = kBufInFlight;
                (void) buf_state[other].compare_exchange_strong(exp, kBufIdle, std::memory_order_acq_rel);
            } else {
                const cudaError_t we = cudaStreamWaitEvent(cs, ev_prom_done[other], 0);
                if (we != cudaSuccess) {
                    (void) cudaGetLastError();
                    if (err) *err = std::string("ple_vram_cache: stream wait failed: ") + cudaGetErrorString(we);
                    return false;
                }
            }
        }
        const uint32_t rb_d = dev_desc.rb_dev;
        const bool copy_ok =
            cudaMemcpyAsync(d_prom_rows, h_prom_rows[b], static_cast<size_t>(k) * static_cast<size_t>(rb_d),
                            cudaMemcpyHostToDevice, cs) == cudaSuccess &&
            cudaMemcpyAsync(d_prom_set, h_prom_set[b], static_cast<size_t>(k) * sizeof(uint32_t),
                            cudaMemcpyHostToDevice, cs) == cudaSuccess &&
            cudaMemcpyAsync(d_prom_way, h_prom_way[b], static_cast<size_t>(k) * sizeof(uint8_t),
                            cudaMemcpyHostToDevice, cs) == cudaSuccess &&
            cudaMemcpyAsync(d_prom_tag4, h_prom_tag4[b], static_cast<size_t>(k) * sizeof(uint32_t),
                            cudaMemcpyHostToDevice, cs) == cudaSuccess;
        if (!copy_ok) {
            const cudaError_t e = cudaGetLastError();
            if (err) *err = std::string("ple_vram_cache: promote H2D failed: ") + cudaGetErrorString(e);
            return false;
        }
        ple_install_promoted(d_prom_rows, d_prom_set, d_prom_way, d_prom_tag4,
                             d_vram_pool, d_tag4, rb_d, k, static_cast<void*>(cs));
        const cudaError_t launch_e = cudaGetLastError();
        if (launch_e != cudaSuccess) {
            if (err) *err = std::string("ple_vram_cache: install kernel launch failed: ") + cudaGetErrorString(launch_e);
            return false;
        }
        if (sync_stream) {
            const cudaError_t se = cudaStreamSynchronize(cs);
            if (se != cudaSuccess) {
                (void) cudaGetLastError();
                if (err) *err = std::string("ple_vram_cache: sync promote stream sync failed: ") + cudaGetErrorString(se);
                return false;
            }
            ready_buf.store(-1, std::memory_order_release);
            buf_state[b].store(kBufIdle, std::memory_order_release);
        } else {
            const cudaError_t re = cudaEventRecord(ev_prom_done[b], cs);
            if (re != cudaSuccess) {
                (void) cudaGetLastError();
                (void) cudaStreamSynchronize(cs);
                ready_buf.store(-1, std::memory_order_release);
                buf_state[b].store(kBufIdle, std::memory_order_release);
                promoted_rows.fetch_add(k, std::memory_order_relaxed);
                return true;
            }
            buf_state[b].store(kBufInFlight, std::memory_order_release);
            ready_buf.store(-1, std::memory_order_release);
        }
        promoted_rows.fetch_add(k, std::memory_order_relaxed);
        return true;
    }

    void shutdown_internal(bool from_table_hook) {
        std::lock_guard<std::mutex> slk(shutdown_mu);
        stop_promoter.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mu);
            wake_req = true;
        }
        cv.notify_all();
        if (promoter.joinable()) promoter.join();

        active = false;
        const bool had_resources =
            d_tag4 || d_vram_pool || d_miss_head || d_prom_rows || d_prom_set || d_prom_way || d_prom_tag4 ||
            h_miss_ring || h_miss_head || h_prom_rows[0] || h_prom_rows[1] || ev_prom_done[0] || ev_prom_done[1] ||
            !uva_reg_ptrs.empty();
        if (had_resources) {
            const strata::core::OnDevice on_dev(device);
            // Anti-Xid teardown guard: drain ALL streams on this device before freeing GPU buffers or unregistering UVA.
            (void) cudaDeviceSynchronize();
            for (int b = 0; b < 2; ++b) {
                if (ev_prom_done[b] != nullptr) {
                    (void) cudaEventDestroy(ev_prom_done[b]);
                    ev_prom_done[b] = nullptr;
                }
                buf_state[b].store(kBufIdle, std::memory_order_relaxed);
                if (h_prom_rows[b]) { (void) cudaFreeHost(h_prom_rows[b]); h_prom_rows[b] = nullptr; }
                if (h_prom_set[b])  { (void) cudaFreeHost(h_prom_set[b]);  h_prom_set[b] = nullptr; }
                if (h_prom_way[b])  { (void) cudaFreeHost(h_prom_way[b]);  h_prom_way[b] = nullptr; }
                if (h_prom_tag4[b]) { (void) cudaFreeHost(h_prom_tag4[b]); h_prom_tag4[b] = nullptr; }
                prom_count[b] = 0;
            }
            if (d_tag4)      { (void) cudaFree(d_tag4);      d_tag4 = nullptr; }
            if (d_vram_pool) { (void) cudaFree(d_vram_pool); d_vram_pool = nullptr; }
            if (d_miss_head) { (void) cudaFree(d_miss_head); d_miss_head = nullptr; }
            if (d_prom_rows) { (void) cudaFree(d_prom_rows); d_prom_rows = nullptr; }
            if (d_prom_set)  { (void) cudaFree(d_prom_set);  d_prom_set = nullptr; }
            if (d_prom_way)  { (void) cudaFree(d_prom_way);  d_prom_way = nullptr; }
            if (d_prom_tag4) { (void) cudaFree(d_prom_tag4); d_prom_tag4 = nullptr; }
            if (h_miss_ring) { (void) cudaFreeHost(h_miss_ring); h_miss_ring = nullptr; m_miss_ring = nullptr; }
            if (h_miss_head) { (void) cudaFreeHost(h_miss_head); h_miss_head = nullptr; }
            for (void* p : uva_reg_ptrs) {
                if (p != nullptr) (void) cudaHostUnregister(p);
            }
            uva_reg_ptrs.clear();
            (void) cudaGetLastError();
        }
        if (!from_table_hook && table != nullptr) {
            table->set_pre_close_hook(nullptr, nullptr);
        }
        table = nullptr;
        host_raw = nullptr;
        dev_desc = {};
        ready_buf.store(-1, std::memory_order_relaxed);
    }

    bool try_register_uva_flags(uintptr_t reg_start, size_t reg_bytes, unsigned int flags,
                                void*& out_base_dev_ptr, cudaError_t& out_err) {
        out_base_dev_ptr = nullptr;
        out_err = cudaSuccess;
        auto cleanup_partial = [&] {
            for (void* p : uva_reg_ptrs) {
                if (p != nullptr) (void) cudaHostUnregister(p);
            }
            uva_reg_ptrs.clear();
            (void) cudaGetLastError();
        };

        cudaError_t e = cudaHostRegister(reinterpret_cast<void*>(reg_start), reg_bytes, flags);
        if (e == cudaSuccess) {
            uva_reg_ptrs.push_back(reinterpret_cast<void*>(reg_start));
            void* dp = nullptr;
            const cudaError_t dp_e = cudaHostGetDevicePointer(&dp, reinterpret_cast<void*>(reg_start), 0);
            if (dp_e == cudaSuccess && dp != nullptr) {
                out_base_dev_ptr = dp;
                return true;
            }
            out_err = (dp_e != cudaSuccess) ? dp_e : cudaErrorInvalidValue;
            cleanup_partial();
            return false;
        }
        out_err = e;
        (void) cudaGetLastError();

        constexpr size_t kChunkBytes = size_t(1) << 30;
        if (reg_bytes <= kChunkBytes) return false;
        void* dp0 = nullptr;
        for (size_t off = 0; off < reg_bytes; off += kChunkBytes) {
            const size_t chunk = std::min<size_t>(kChunkBytes, reg_bytes - off);
            void* cptr = reinterpret_cast<void*>(reg_start + off);
            const cudaError_t ce = cudaHostRegister(cptr, chunk, flags);
            if (ce != cudaSuccess) {
                out_err = ce;
                cleanup_partial();
                return false;
            }
            uva_reg_ptrs.push_back(cptr);
            void* dpi = nullptr;
            const cudaError_t dpe = cudaHostGetDevicePointer(&dpi, cptr, 0);
            if (dpe != cudaSuccess || dpi == nullptr) {
                out_err = (dpe != cudaSuccess) ? dpe : cudaErrorInvalidValue;
                cleanup_partial();
                return false;
            }
            if (off == 0) dp0 = dpi;
            else if (reinterpret_cast<uintptr_t>(dpi) != reinterpret_cast<uintptr_t>(dp0) + off) {
                out_err = cudaErrorInvalidValue;
                cleanup_partial();
                return false;
            }
        }
        out_base_dev_ptr = dp0;
        return dp0 != nullptr;
    }

    bool init_common(const uint8_t* raw_ptr, uint64_t n_rows, PleVramFormat fmt, int dev_idx,
                     uint32_t log2_s, uint64_t bigram_end, PleTable* table_ptr, bool register_uva,
                     std::string& err) {
        const uint32_t rb_host = ple_vram_row_stride_host(fmt);
        const uint32_t rb_dev = ple_vram_row_stride_dev(fmt);
        if (raw_ptr == nullptr || n_rows == 0 || log2_s == 0u || !ple_vram_bijective_ok(n_rows, log2_s)) {
            err = "ple_vram_cache: invalid geometry or non-bijective set count";
            return false;
        }
        if (fmt == PleVramFormat::BF16 && (reinterpret_cast<uintptr_t>(raw_ptr) & 7u) != 0u) {
            err = "ple_vram_cache: BF16 table base is not 8-byte aligned for uint2 UVA loads";
            return false;
        }
        const uint64_t tbl_bytes = n_rows * static_cast<uint64_t>(rb_host);
        const uint64_t n_sets = 1ull << log2_s;
        const uint64_t p_bytes = static_cast<uint64_t>(kPleVramWays) * n_sets * static_cast<uint64_t>(rb_dev);
        const uint64_t t_bytes = n_sets * sizeof(uint32_t);

        const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(raw_ptr);
        const uintptr_t reg_start = raw_addr & ~static_cast<uintptr_t>(4095u);
        const uintptr_t reg_end = (raw_addr + static_cast<uintptr_t>(tbl_bytes) + 4095u) & ~static_cast<uintptr_t>(4095u);
        const size_t reg_bytes = static_cast<size_t>(reg_end - reg_start);
        const size_t subpage_off = static_cast<size_t>(raw_addr - reg_start);

        const strata::core::OnDevice on_dev(dev_idx);
        void* base_dev_ptr = nullptr;
        if (register_uva) {
            if (table_ptr != nullptr) (void) table_ptr->prepare_uva_writable();
            cudaError_t last_e = cudaSuccess;
            bool reg_ok = try_register_uva_flags(
                reg_start, reg_bytes, cudaHostRegisterPortable | cudaHostRegisterMapped, base_dev_ptr, last_e);
            int ro_supported = 0;
#ifdef cudaHostRegisterReadOnly
            if (!reg_ok) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11010
                if (cudaDeviceGetAttribute(&ro_supported, cudaDevAttrHostRegisterReadOnlySupported, dev_idx) != cudaSuccess) {
                    (void) cudaGetLastError();
                    ro_supported = 0;
                }
#else
                ro_supported = 1;
#endif
                if (ro_supported != 0) {
                    reg_ok = try_register_uva_flags(
                        reg_start, reg_bytes,
                        cudaHostRegisterReadOnly | cudaHostRegisterPortable | cudaHostRegisterMapped,
                        base_dev_ptr, last_e);
                    if (!reg_ok) {
                        reg_ok = try_register_uva_flags(
                            reg_start, reg_bytes,
                            cudaHostRegisterReadOnly | cudaHostRegisterPortable,
                            base_dev_ptr, last_e);
                    }
                }
            }
#endif
            if (!reg_ok || base_dev_ptr == nullptr) {
                (void) cudaGetLastError();
                const char* tier = (table_ptr != nullptr) ? table_ptr->ram_backing_tier() : "raw";
                char msg[256];
                std::snprintf(msg, sizeof msg,
                              "ple_vram_cache: cudaHostRegister UVA failed (%s; tier=%s, bytes=%zu, ro_attr=%d)",
                              cudaGetErrorString(last_e), tier, reg_bytes, ro_supported);
                err = msg;
                return false;
            }
        } else {
            const cudaError_t dp_e = cudaHostGetDevicePointer(&base_dev_ptr, reinterpret_cast<void*>(reg_start), 0);
            if (dp_e != cudaSuccess || base_dev_ptr == nullptr) {
                (void) cudaGetLastError();
                err = std::string("ple_vram_cache: cudaHostGetDevicePointer failed: ") + cudaGetErrorString(dp_e);
                return false;
            }
        }

        device = dev_idx;
        table = table_ptr;
        host_raw = raw_ptr;
        table_bytes = tbl_bytes;
        pool_bytes = p_bytes;
        tag_bytes = t_bytes;

        const uint8_t* uva_dev_ptr = static_cast<const uint8_t*>(base_dev_ptr) + subpage_off;
        if (!dir.init(log2_s, n_rows, bigram_end)) {
            err = "ple_vram_cache: host directory initialization failed";
            shutdown_internal(false);
            return false;
        }

        const size_t prom_rows_bytes = static_cast<size_t>(kPleVramPromoteMax) * static_cast<size_t>(rb_dev);
        const size_t prom_u32_bytes = static_cast<size_t>(kPleVramPromoteMax) * sizeof(uint32_t);
        const size_t prom_u8_bytes = static_cast<size_t>(kPleVramPromoteMax) * sizeof(uint8_t);
        const size_t ring_bytes = static_cast<size_t>(kPleVramMissRingCap) * sizeof(uint32_t);

        bool ok = cudaMalloc(reinterpret_cast<void**>(&d_tag4), static_cast<size_t>(t_bytes)) == cudaSuccess &&
                  cudaMemset(d_tag4, 0xFF, static_cast<size_t>(t_bytes)) == cudaSuccess &&
                  cudaMalloc(reinterpret_cast<void**>(&d_vram_pool), static_cast<size_t>(p_bytes)) == cudaSuccess &&
                  cudaMalloc(reinterpret_cast<void**>(&d_miss_head), sizeof(uint32_t)) == cudaSuccess &&
                  cudaMemset(d_miss_head, 0, sizeof(uint32_t)) == cudaSuccess &&
                  cudaMalloc(reinterpret_cast<void**>(&d_prom_rows), prom_rows_bytes) == cudaSuccess &&
                  cudaMalloc(reinterpret_cast<void**>(&d_prom_set), prom_u32_bytes) == cudaSuccess &&
                  cudaMalloc(reinterpret_cast<void**>(&d_prom_way), prom_u8_bytes) == cudaSuccess &&
                  cudaMalloc(reinterpret_cast<void**>(&d_prom_tag4), prom_u32_bytes) == cudaSuccess &&
                  cudaHostAlloc(reinterpret_cast<void**>(&h_miss_ring), ring_bytes,
                                cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
                  cudaHostGetDevicePointer(reinterpret_cast<void**>(&m_miss_ring), h_miss_ring, 0) == cudaSuccess &&
                  cudaHostAlloc(reinterpret_cast<void**>(&h_miss_head), sizeof(uint32_t),
                                cudaHostAllocPortable) == cudaSuccess;

        for (int b = 0; ok && b < 2; ++b) {
            ok = cudaHostAlloc(reinterpret_cast<void**>(&h_prom_rows[b]), prom_rows_bytes, cudaHostAllocPortable) == cudaSuccess &&
                 cudaHostAlloc(reinterpret_cast<void**>(&h_prom_set[b]), prom_u32_bytes, cudaHostAllocPortable) == cudaSuccess &&
                 cudaHostAlloc(reinterpret_cast<void**>(&h_prom_way[b]), prom_u8_bytes, cudaHostAllocPortable) == cudaSuccess &&
                 cudaHostAlloc(reinterpret_cast<void**>(&h_prom_tag4[b]), prom_u32_bytes, cudaHostAllocPortable) == cudaSuccess &&
                 cudaEventCreateWithFlags(&ev_prom_done[b], cudaEventDisableTiming) == cudaSuccess;
            buf_state[b].store(kBufIdle, std::memory_order_relaxed);
        }

        if (!ok) {
            err = std::string("ple_vram_cache: CUDA allocation failed: ") + cudaGetErrorString(cudaGetLastError());
            shutdown_internal(false);
            return false;
        }

        std::memset(h_miss_ring, 0xFF, ring_bytes);
        *h_miss_head = 0u;
        miss_tail = 0u;
        step_counter = 0u;
        ready_buf.store(-1, std::memory_order_relaxed);
        promoted_rows.store(0, std::memory_order_relaxed);
        misses_observed.store(0, std::memory_order_relaxed);

        dev_desc.tag4 = d_tag4;
        dev_desc.vram_pool = d_vram_pool;
        dev_desc.host_uva_ple = uva_dev_ptr;
        dev_desc.miss_ring = m_miss_ring;
        dev_desc.miss_head = d_miss_head;
        dev_desc.set_mask = static_cast<uint32_t>(n_sets - 1ull);
        dev_desc.log2_sets = log2_s;
        dev_desc.n_rows = n_rows;
        dev_desc.rb_dev = rb_dev;
        dev_desc.rb_host = rb_host;
        dev_desc.fmt = fmt;

        if (table_ptr != nullptr) {
            table_ptr->set_pre_close_hook(&PleVramCache::Impl::pre_close_trampoline, this);
        }
        stop_promoter.store(false, std::memory_order_relaxed);
        active = true;
        promoter = std::thread([p = this] { p->promoter_loop(); });
        return true;
    }
};

PleVramCache::PleVramCache() : impl_(new Impl()) {}
PleVramCache::~PleVramCache() { shutdown(); delete impl_; }

bool PleVramCache::init(PleTable& table, int device, uint64_t budget_mib, const PleConsts& consts,
                        std::string& err, uint64_t vram_headroom_bytes) {
    shutdown();
    if (budget_mib == 0) return false;
    if (!table.is_open() || table.mode() != PleIo::Mmap || table.raw_data_ptr() == nullptr) {
        err = "ple_vram_cache: requires an open in-memory (--ple-io ram / mmap) PLE table";
        return false;
    }
    const PleFormat fid = table.format_id();
    if (fid != PleFormat::BF16 && fid != PleFormat::Q8_0) {
        err = std::string("ple_vram_cache: format ") + table.format() + " not supported (BF16 and Q8_0 only)";
        return false;
    }
    const PleVramFormat fmt = (fid == PleFormat::BF16) ? PleVramFormat::BF16 : PleVramFormat::Q8_0;
    const uint32_t rb_host = ple_vram_row_stride_host(fmt);
    const uint32_t rb_dev = ple_vram_row_stride_dev(fmt);
    if (table.raw_row_bytes() != rb_host) {
        err = "ple_vram_cache: row byte stride mismatch";
        return false;
    }
    const uint64_t n_rows = table.rows();
    uint32_t log2_s = ple_vram_select_log2_sets(budget_mib, fmt, n_rows);
    if (log2_s == 0u) {
        err = "ple_vram_cache: budget too small for bijective 4-way quotient tagging";
        return false;
    }

    const strata::core::OnDevice on_dev(device);
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        while (log2_s > 0u) {
            const uint64_t n_sets = 1ull << log2_s;
            const uint64_t p_bytes = static_cast<uint64_t>(kPleVramWays) * n_sets * static_cast<uint64_t>(rb_dev);
            const uint64_t t_bytes = n_sets * sizeof(uint32_t);
            if (p_bytes + t_bytes + vram_headroom_bytes <= static_cast<uint64_t>(free_b)) break;
            if (!ple_vram_bijective_ok(n_rows, log2_s - 1u)) {
                log2_s = 0u;
                break;
            }
            --log2_s;
        }
        if (log2_s == 0u) {
            err = "ple_vram_cache: insufficient Stage-0 free VRAM headroom";
            return false;
        }
    } else {
        (void) cudaGetLastError();
    }

    if (table.is_hugetlb_backed()) {
        std::fprintf(stderr,
                     "strata ple_vram_cache: note: PLE table uses MAP_HUGETLB; attempting cudaHostRegister "
                     "(falls back cleanly if kernel rejects hugetlb pinning)\n");
    }
    const uint64_t bigram_end = (PLE_N_HEADS > HEADS_PER_NGRAM) ? consts.offset[HEADS_PER_NGRAM] : (n_rows / 2ull);
    return impl_->init_common(table.raw_data_ptr(), n_rows, fmt, device, log2_s, bigram_end, &table, true, err);
}

bool PleVramCache::init_raw_for_test(const uint8_t* raw_ptr, uint64_t n_rows, PleVramFormat fmt,
                                     int device, uint32_t log2_sets, uint64_t bigram_end,
                                     std::string& err, bool register_uva) {
    shutdown();
    return impl_->init_common(raw_ptr, n_rows, fmt, device, log2_sets, bigram_end, nullptr, register_uva, err);
}

void PleVramCache::shutdown() {
    if (impl_ != nullptr) impl_->shutdown_internal(false);
}

bool PleVramCache::active() const noexcept {
    return impl_ != nullptr && impl_->active;
}

const PleVramCacheDev& PleVramCache::dev() const noexcept {
    return impl_->dev_desc;
}

void PleVramCache::maybe_install_promoted(void* stream) {
    if (!active() || stream == nullptr) return;
    if (strata::agx::decode_env::parse_flag_01("STRATA_SHARED_KV_BATCH_PREP")) {
        const bool has_pending =
            impl_->ready_buf.load(std::memory_order_acquire) >= 0 ||
            impl_->buf_state[0].load(std::memory_order_acquire) == Impl::kBufInFlight ||
            impl_->buf_state[1].load(std::memory_order_acquire) == Impl::kBufInFlight;
        if (!has_pending && (impl_->step_counter & 7u) != 0u) {
            ++impl_->step_counter;
            return;
        }
    }
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cs, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        (void) cudaGetLastError();
        return;
    }
    const strata::core::OnDevice on_dev(impl_->device);

    for (int b = 0; b < 2; ++b) {
        if (impl_->buf_state[b].load(std::memory_order_acquire) == Impl::kBufInFlight) {
            const cudaError_t q = cudaEventQuery(impl_->ev_prom_done[b]);
            if (q == cudaSuccess) {
                int exp = Impl::kBufInFlight;
                (void) impl_->buf_state[b].compare_exchange_strong(exp, Impl::kBufIdle, std::memory_order_acq_rel);
            } else if (q != cudaErrorNotReady) {
                (void) cudaGetLastError();
                int exp = Impl::kBufInFlight;
                (void) impl_->buf_state[b].compare_exchange_strong(exp, Impl::kBufIdle, std::memory_order_acq_rel);
            }
        }
    }

    bool installed = false;
    if (impl_->ready_buf.load(std::memory_order_acquire) >= 0) {
        std::unique_lock<std::mutex> dlk(impl_->dir_mu, std::try_to_lock);
        if (dlk.owns_lock()) {
            const int b = impl_->ready_buf.load(std::memory_order_acquire);
            if (b >= 0 && impl_->buf_state[b].load(std::memory_order_acquire) == Impl::kBufReady) {
                installed = impl_->submit_buf_locked(b, cs, false, nullptr);
            }
        }
    }

    if ((impl_->step_counter++ & 7u) == 0u || installed) {
        (void) cudaMemcpyAsync(impl_->h_miss_head, impl_->d_miss_head, sizeof(uint32_t),
                               cudaMemcpyDeviceToHost, cs);
        std::unique_lock<std::mutex> lk(impl_->mu, std::try_to_lock);
        if (lk.owns_lock()) {
            impl_->wake_req = true;
            lk.unlock();
            impl_->cv.notify_one();
        }
    }
}

bool PleVramCache::promote_rows_sync(const uint32_t* row_ids, size_t count, void* stream,
                                     std::string& err, bool force_admit) {
    if (!active()) { err = "ple_vram_cache: not active"; return false; }
    if (row_ids == nullptr || count == 0) return true;
    const strata::core::OnDevice on_dev(impl_->device);
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    std::vector<PleVramPromoteItem> items;
    items.reserve(kPleVramPromoteMax);

    size_t pos = 0;
    while (pos < count) {
        const size_t chunk = std::min<size_t>(count - pos, kPleVramPromoteMax);
        std::lock_guard<std::mutex> dlk(impl_->dir_mu);

        const int pend = impl_->ready_buf.load(std::memory_order_acquire);
        if (pend >= 0 && !impl_->submit_buf_locked(pend, cs, true, &err)) {
            return false;
        }
        for (int b = 0; b < 2; ++b) {
            if (impl_->buf_state[b].load(std::memory_order_acquire) == Impl::kBufInFlight) {
                if (impl_->ev_prom_done[b] != nullptr) {
                    (void) cudaEventSynchronize(impl_->ev_prom_done[b]);
                }
                int exp = Impl::kBufInFlight;
                (void) impl_->buf_state[b].compare_exchange_strong(exp, Impl::kBufIdle, std::memory_order_acq_rel);
            }
        }

        impl_->dir.pack_promote_batch(row_ids + pos, chunk, items, kPleVramPromoteMax, force_admit);
        pos += chunk;
        if (items.empty()) continue;

        impl_->stage_items_to_buf(0, items);
        impl_->buf_state[0].store(Impl::kBufReady, std::memory_order_release);
        impl_->ready_buf.store(0, std::memory_order_release);
        if (!impl_->submit_buf_locked(0, cs, true, &err)) {
            return false;
        }
    }
    return true;
}

uint32_t PleVramCache::log2_sets() const noexcept { return active() ? impl_->dev_desc.log2_sets : 0u; }
uint64_t PleVramCache::cached_capacity_rows() const noexcept {
    return active() ? (static_cast<uint64_t>(kPleVramWays) << impl_->dev_desc.log2_sets) : 0ull;
}
uint64_t PleVramCache::pool_bytes() const noexcept { return active() ? impl_->pool_bytes : 0ull; }
uint64_t PleVramCache::tag_bytes() const noexcept { return active() ? impl_->tag_bytes : 0ull; }
PleVramFormat PleVramCache::format() const noexcept { return impl_->dev_desc.fmt; }
uint64_t PleVramCache::promoted_rows() const noexcept {
    return impl_ ? impl_->promoted_rows.load(std::memory_order_relaxed) : 0ull;
}
uint64_t PleVramCache::total_misses_observed() const noexcept {
    return impl_ ? impl_->misses_observed.load(std::memory_order_relaxed) : 0ull;
}

}  // namespace strata::kernels

#endif  // STRATA_AGX_EXT
