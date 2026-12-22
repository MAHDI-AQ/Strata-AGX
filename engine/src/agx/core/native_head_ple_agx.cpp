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
#include "strata/kernels/ple.hpp"
#include "strata/kernels/sampler.hpp"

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
    const size_t n_in = (head.row_bytes() > 0 && head.type() == 14) ? ((head.row_bytes() / 210u) * 256u)
                                                                      : ((head.row_bytes() / 176u) * 256u);
    {
        strata::core::OnDevice on(head.device());
        if (!dense_bm64_topk64_prepare_agx(head.type(), static_cast<int>(n_in), head.split_rows0(), want_t)) return false;
    }
    {
        strata::core::OnDevice on(head.peer_device());
        if (!dense_bm64_topk64_prepare_agx(head.type(), static_cast<int>(n_in), head.split_rows1(), want_t)) return false;
    }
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

bool native_head_try_verify_split_zero_dram(const strata::core::NativeHead&, const void*, void*, float*,
                                            int, int, bool, void*, int32_t*, uint32_t*, void*,
                                            bool, bool, bool* zero_dram_used) {
    if (zero_dram_used != nullptr) *zero_dram_used = false;
    return false;
}

bool native_head_sample_split_dist_topk_slots(
    const strata::core::NativeHead&, const float*, int, const strata::kernels::SamplerSlotRow*, int,
    const int32_t*, const int32_t*, int, int32_t*, void*, void*) {
    return false;
}

bool native_head_sample_split_dist_topk_uniform(
    const strata::core::NativeHead&, const float*, int, const int32_t*, int,
    const strata::kernels::SamplerParams&, int32_t*, void*, void*) {
    return false;
}

bool native_head_sample_split_dist_topk_spec(
    const strata::core::NativeHead&, const float*, int, const strata::kernels::SamplerParams&,
    const int32_t*, const int32_t*, int, bool, int32_t*, void*) {
    return false;
}

}  // namespace strata::agx::decode

// ---- PleVramCache host controller (A-15) ----
namespace strata::kernels {

struct PleVramCache::Impl {
    int device = 0;
    bool active = false;
    PleVramCacheDev dev_desc{};
    PleVramCacheDir dir;
    uint64_t pool_bytes = 0;
    uint64_t tag_bytes = 0;
    std::atomic<uint64_t> promoted_rows{0};
    std::atomic<uint64_t> misses_observed{0};
    std::atomic<int> ready_buf{-1};
    uint32_t* d_tag4 = nullptr;
    uint8_t* d_vram_pool = nullptr;
    uint32_t* d_miss_head = nullptr;
    uint32_t* h_miss_ring = nullptr;
    uint32_t* m_miss_ring = nullptr;
    uint32_t* h_miss_head = nullptr;
    std::vector<void*> uva_reg_ptrs;

    void shutdown() {
        if (!active) return;
        strata::core::OnDevice on(device);
        (void) cudaDeviceSynchronize();
        for (void* p : uva_reg_ptrs) (void) cudaHostUnregister(p);
        uva_reg_ptrs.clear();
        if (d_tag4) { (void) cudaFree(d_tag4); d_tag4 = nullptr; }
        if (d_vram_pool) { (void) cudaFree(d_vram_pool); d_vram_pool = nullptr; }
        if (d_miss_head) { (void) cudaFree(d_miss_head); d_miss_head = nullptr; }
        if (h_miss_ring) { (void) cudaFreeHost(h_miss_ring); h_miss_ring = nullptr; m_miss_ring = nullptr; }
        if (h_miss_head) { (void) cudaFreeHost(h_miss_head); h_miss_head = nullptr; }
        active = false;
    }
};

PleVramCache::PleVramCache() : impl_(new Impl()) {}
PleVramCache::~PleVramCache() { shutdown(); delete impl_; }

bool PleVramCache::init(PleTable& table, int device, uint64_t budget_mib, const PleConsts& consts,
                        std::string& err, uint64_t vram_headroom_bytes) {
    (void) consts;
    if (budget_mib == 0 || !table.is_open()) return false;
    const PleFormat fid = table.format_id();
    if (fid != PleFormat::BF16 && fid != PleFormat::Q8_0) {
        err = "ple_vram_cache: requires BF16 or Q8_0 PLE table";
        return false;
    }
    const PleVramFormat vfmt = (fid == PleFormat::BF16) ? PleVramFormat::BF16 : PleVramFormat::Q8_0;
    const uint32_t log2_s = ple_vram_select_log2_sets(budget_mib, vfmt, table.rows());
    if (log2_s == 0u) return false;
    const uint32_t rb_d = ple_vram_row_stride_dev(vfmt);
    const uint64_t need_pool = (static_cast<uint64_t>(kPleVramWays) << log2_s) * rb_d;
    const uint64_t need_tags = (1ull << log2_s) * sizeof(uint32_t);
    strata::core::OnDevice on(device);
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || free_b < need_pool + need_tags + vram_headroom_bytes) {
        (void) cudaGetLastError();
        err = "ple_vram_cache: insufficient free VRAM";
        return false;
    }
    if (!table.prepare_uva_writable()) {
        err = "ple_vram_cache: prepare_uva_writable failed";
        return false;
    }
    return init_raw_for_test(table.raw_data_ptr(), table.rows(), vfmt, device, log2_s, 0, err, true);
}

bool PleVramCache::init_raw_for_test(const uint8_t* raw_ptr, uint64_t n_rows, PleVramFormat fmt,
                                     int device, uint32_t log2_sets, uint64_t bigram_end,
                                     std::string& err, bool register_uva) {
    shutdown();
    if (raw_ptr == nullptr || !ple_vram_bijective_ok(n_rows, log2_sets)) {
        err = "ple_vram_cache: invalid raw buffer or bijection check failed";
        return false;
    }
    if (!impl_->dir.init(log2_sets, n_rows, bigram_end)) {
        err = "ple_vram_cache: directory init failed";
        return false;
    }
    const uint32_t rb_h = ple_vram_row_stride_host(fmt);
    const uint32_t rb_d = ple_vram_row_stride_dev(fmt);
    const uint64_t n_sets = 1ull << log2_sets;
    const uint64_t tag_bytes = n_sets * sizeof(uint32_t);
    const uint64_t pool_bytes = n_sets * kPleVramWays * rb_d;
    strata::core::OnDevice on(device);
    impl_->device = device;
    if (register_uva) {
        const uint64_t bytes = n_rows * rb_h;
        if (cudaHostRegister(const_cast<uint8_t*>(raw_ptr), bytes,
                             cudaHostRegisterPortable | cudaHostRegisterMapped) == cudaSuccess) {
            impl_->uva_reg_ptrs.push_back(const_cast<uint8_t*>(raw_ptr));
        } else {
            (void) cudaGetLastError();
        }
    }
    if (cudaMalloc(&impl_->d_tag4, tag_bytes) != cudaSuccess ||
        cudaMalloc(&impl_->d_vram_pool, pool_bytes) != cudaSuccess ||
        cudaMalloc(&impl_->d_miss_head, sizeof(uint32_t)) != cudaSuccess) {
        (void) cudaGetLastError();
        impl_->shutdown();
        err = "ple_vram_cache: device allocation failed";
        return false;
    }
    (void) cudaMemset(impl_->d_tag4, 0xFF, tag_bytes);
    (void) cudaMemset(impl_->d_miss_head, 0, sizeof(uint32_t));
    impl_->pool_bytes = pool_bytes;
    impl_->tag_bytes = tag_bytes;
    impl_->dev_desc.tag4 = impl_->d_tag4;
    impl_->dev_desc.vram_pool = impl_->d_vram_pool;
    impl_->dev_desc.host_uva_ple = raw_ptr;
    impl_->dev_desc.miss_ring = impl_->m_miss_ring;
    impl_->dev_desc.miss_head = impl_->d_miss_head;
    impl_->dev_desc.set_mask = static_cast<uint32_t>(n_sets - 1ull);
    impl_->dev_desc.log2_sets = log2_sets;
    impl_->dev_desc.n_rows = n_rows;
    impl_->dev_desc.rb_dev = rb_d;
    impl_->dev_desc.rb_host = rb_h;
    impl_->dev_desc.fmt = fmt;
    impl_->active = true;
    return true;
}

void PleVramCache::shutdown() { impl_->shutdown(); }
bool PleVramCache::active() const noexcept { return impl_->active; }
const PleVramCacheDev& PleVramCache::dev() const noexcept { return impl_->dev_desc; }

void PleVramCache::maybe_install_promoted(void*) {
    if (!impl_->active) return;
    if (impl_->ready_buf.load(std::memory_order_acquire) < 0) return;
}

bool PleVramCache::promote_rows_sync(const uint32_t* row_ids, size_t count, void* stream,
                                     std::string& err, bool force_admit) {
    if (!impl_->active || row_ids == nullptr || count == 0) return true;
    std::vector<PleVramPromoteItem> items;
    impl_->dir.pack_promote_batch(row_ids, count, items, kPleVramPromoteMax, force_admit);
    if (items.empty()) return true;
    const uint32_t k = static_cast<uint32_t>(items.size());
    const uint32_t rb_h = impl_->dev_desc.rb_host;
    const uint32_t rb_d = impl_->dev_desc.rb_dev;
    std::vector<uint8_t> rows(static_cast<size_t>(k) * rb_d, 0);
    std::vector<uint32_t> sets(k), tags(k);
    std::vector<uint8_t> ways(k);
    for (uint32_t i = 0; i < k; ++i) {
        std::memcpy(rows.data() + static_cast<size_t>(i) * rb_d,
                    impl_->dev_desc.host_uva_ple + static_cast<size_t>(items[i].row_id) * rb_h, rb_h);
        sets[i] = items[i].set;
        ways[i] = items[i].way;
        tags[i] = items[i].new_tag4;
    }
    strata::core::OnDevice on(impl_->device);
    uint8_t *d_r = nullptr, *d_w = nullptr;
    uint32_t *d_s = nullptr, *d_t = nullptr;
    bool ok = cudaMalloc(&d_r, rows.size()) == cudaSuccess &&
              cudaMalloc(&d_s, k * sizeof(uint32_t)) == cudaSuccess &&
              cudaMalloc(&d_w, k * sizeof(uint8_t)) == cudaSuccess &&
              cudaMalloc(&d_t, k * sizeof(uint32_t)) == cudaSuccess;
    if (ok) {
        auto cs = static_cast<cudaStream_t>(stream);
        ok = cudaMemcpyAsync(d_r, rows.data(), rows.size(), cudaMemcpyHostToDevice, cs) == cudaSuccess &&
             cudaMemcpyAsync(d_s, sets.data(), k * sizeof(uint32_t), cudaMemcpyHostToDevice, cs) == cudaSuccess &&
             cudaMemcpyAsync(d_w, ways.data(), k * sizeof(uint8_t), cudaMemcpyHostToDevice, cs) == cudaSuccess &&
             cudaMemcpyAsync(d_t, tags.data(), k * sizeof(uint32_t), cudaMemcpyHostToDevice, cs) == cudaSuccess;
        if (ok) {
            ple_install_promoted(d_r, d_s, d_w, d_t, impl_->d_vram_pool, impl_->d_tag4, rb_d, k, stream);
            ok = cudaStreamSynchronize(cs) == cudaSuccess;
        }
    }
    if (d_r) (void) cudaFree(d_r);
    if (d_s) (void) cudaFree(d_s);
    if (d_w) (void) cudaFree(d_w);
    if (d_t) (void) cudaFree(d_t);
    if (!ok) {
        (void) cudaGetLastError();
        err = "ple_vram_cache: promote_rows_sync failed";
        return false;
    }
    impl_->promoted_rows.fetch_add(k, std::memory_order_relaxed);
    return true;
}

uint32_t PleVramCache::log2_sets() const noexcept { return impl_->dir.log2_sets(); }
uint64_t PleVramCache::cached_capacity_rows() const noexcept { return static_cast<uint64_t>(impl_->dir.n_sets()) * kPleVramWays; }
uint64_t PleVramCache::pool_bytes() const noexcept { return impl_->pool_bytes; }
uint64_t PleVramCache::tag_bytes() const noexcept { return impl_->tag_bytes; }
PleVramFormat PleVramCache::format() const noexcept { return impl_->dev_desc.fmt; }
uint64_t PleVramCache::promoted_rows() const noexcept { return impl_->promoted_rows.load(std::memory_order_relaxed); }
uint64_t PleVramCache::total_misses_observed() const noexcept { return impl_->misses_observed.load(std::memory_order_relaxed); }

}  // namespace strata::kernels

#endif  // STRATA_AGX_EXT
