// src/agx/core/kv_lookahead_prefetch_agx.cpp - 3-GDN-Layer Lookahead PCIe KV Prefetcher implementation.
//
// Strictly sidecar-isolated (`STRATA_KV_GDN_LOOKAHEAD_PREFETCH=1`, default 0 = zero overhead).
// Zero `__global__` CUDA kernels; uses dedicated `cudaStreamNonBlocking` H2D stream, double-buffered
// bounded VRAM staging cache (`STRATA_KV_PREFETCH_STAGING_MIB`, default 64 MiB/GPU), per-block &
// per-bank GPU event fences (`cudaStreamWaitEvent` — zero host blocking), strict CUDA Graph capture
// guards, WSL2 `/dev/dxg`-safe small pinned host staging ring (`<= 16-32 MiB`, NEVER `cudaHostRegister`
// on giant host KV slabs), and Anti-Xid teardown.

#include "strata/agx/kv_lookahead_prefetch.hpp"
#include "strata/agx/core_hooks.hpp"
#include "strata/agx/cuda_capture_guard.hpp"
#include "strata/agx/env.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/host_ranges.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/session.hpp"

#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && \
    !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && \
    __has_include(<cuda_runtime.h>)
#include <cuda_runtime.h>
#define STRATA_AGX_KV_PREFETCH_HAS_CUDA 1
#else
#define STRATA_AGX_KV_PREFETCH_HAS_CUDA 0
#endif

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <unordered_set>

namespace strata::agx {

namespace {

constexpr size_t kMaxEventsPerBank = 512u;
constexpr size_t kDefaultReadbackCapCells = 2048u;

#if STRATA_AGX_KV_PREFETCH_HAS_CUDA
class CudaKvPrefetchBackend final : public IKvPrefetchBackend {
public:
    bool detect_wsl2_dxg() const noexcept override {
#if defined(__linux__)
        std::error_code ec;
        return std::filesystem::exists("/dev/dxg", ec);
#else
        return false;
#endif
    }

    void* alloc_device(int device, size_t bytes) noexcept override {
        if (bytes == 0) return nullptr;
        const strata::core::OnDevice on(device);
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            return nullptr;
        }
        return p;
    }

    void free_device(int device, void* ptr) noexcept override {
        if (ptr == nullptr) return;
        const strata::core::OnDevice on(device);
        (void) cudaFree(ptr);
        (void) cudaGetLastError();
    }

    void* alloc_pinned_host(int device, size_t bytes) noexcept override {
        if (bytes == 0) return nullptr;
        const strata::core::OnDevice on(device);
        void* p = nullptr;
        // Small bounded portable pinned host staging slabs ONLY — NEVER calls cudaHostRegister!
        if (cudaHostAlloc(&p, bytes, cudaHostAllocPortable) != cudaSuccess) {
            (void) cudaGetLastError();
            return nullptr;
        }
        return p;
    }

    void free_pinned_host(int device, void* ptr) noexcept override {
        if (ptr == nullptr) return;
        const strata::core::OnDevice on(device);
        (void) cudaFreeHost(ptr);
        (void) cudaGetLastError();
    }

    void* create_stream(int device) noexcept override {
        const strata::core::OnDevice on(device);
        cudaStream_t st = nullptr;
        if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) != cudaSuccess) {
            (void) cudaGetLastError();
            return nullptr;
        }
        return static_cast<void*>(st);
    }

    void destroy_stream(int device, void* stream) noexcept override {
        if (stream == nullptr) return;
        const strata::core::OnDevice on(device);
        (void) cudaStreamDestroy(static_cast<cudaStream_t>(stream));
        (void) cudaGetLastError();
    }

    bool sync_stream(int device, void* stream) noexcept override {
        if (stream == nullptr) return true;
        const strata::core::OnDevice on(device);
        const cudaError_t e = cudaStreamSynchronize(static_cast<cudaStream_t>(stream));
        if (e != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        return true;
    }

    void* create_event(int device) noexcept override {
        const strata::core::OnDevice on(device);
        cudaEvent_t ev = nullptr;
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            return nullptr;
        }
        return static_cast<void*>(ev);
    }

    void destroy_event(int device, void* ev) noexcept override {
        if (ev == nullptr) return;
        const strata::core::OnDevice on(device);
        (void) cudaEventDestroy(static_cast<cudaEvent_t>(ev));
        (void) cudaGetLastError();
    }

    bool record_event(int device, void* ev, void* stream) noexcept override {
        if (ev == nullptr || stream == nullptr) return false;
        const strata::core::OnDevice on(device);
        const cudaError_t e = cudaEventRecord(static_cast<cudaEvent_t>(ev), static_cast<cudaStream_t>(stream));
        if (e != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        return true;
    }

    bool query_event_ready(int device, void* ev) noexcept override {
        if (ev == nullptr) return true;
        const strata::core::OnDevice on(device);
        const cudaError_t e = cudaEventQuery(static_cast<cudaEvent_t>(ev));
        if (e == cudaSuccess) return true;
        if (e != cudaErrorNotReady) (void) cudaGetLastError();
        return false;
    }

    bool sync_event(int device, void* ev) noexcept override {
        if (ev == nullptr) return true;
        const strata::core::OnDevice on(device);
        const cudaError_t e = cudaEventSynchronize(static_cast<cudaEvent_t>(ev));
        if (e != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        return true;
    }

    bool stream_wait_event(int device, void* stream, void* ev) noexcept override {
        if (stream == nullptr || ev == nullptr) return false;
        const strata::core::OnDevice on(device);
        const cudaError_t e = cudaStreamWaitEvent(static_cast<cudaStream_t>(stream),
                                                  static_cast<cudaEvent_t>(ev), 0);
        if (e != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        return true;
    }

    bool is_stream_capturing(void* stream) noexcept override {
        if (stream == nullptr) return false;
        ScopedCaptureRelaxed relaxed;
        cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(static_cast<cudaStream_t>(stream), &st) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        return st != cudaStreamCaptureStatusNone;
    }

    bool memcpy_h2d_async(int device, void* dst_dev, const void* src_host,
                          size_t bytes, void* stream) noexcept override {
        if (dst_dev == nullptr || src_host == nullptr || bytes == 0 || stream == nullptr) return false;
        const strata::core::OnDevice on(device);
        // Uses copy_split_async so native bare-metal kv_lazy multi-range host copies never span registrations.
        const cudaError_t e = strata::core::copy_split_async(dst_dev, src_host, bytes,
                                                             static_cast<cudaStream_t>(stream));
        if (e != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        return true;
    }

    bool memcpy_d2h_async(int device, void* dst_host, const void* src_dev,
                          size_t bytes, void* stream) noexcept override {
        if (dst_host == nullptr || src_dev == nullptr || bytes == 0 || stream == nullptr) return false;
        const strata::core::OnDevice on(device);
        const cudaError_t e = cudaMemcpyAsync(dst_host, src_dev, bytes, cudaMemcpyDeviceToHost,
                                              static_cast<cudaStream_t>(stream));
        if (e != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        return true;
    }
};
#else
class NullKvPrefetchBackend final : public IKvPrefetchBackend {
public:
    bool  detect_wsl2_dxg() const noexcept override { return false; }
    void* alloc_device(int, size_t) noexcept override { return nullptr; }
    void  free_device(int, void*) noexcept override {}
    void* alloc_pinned_host(int, size_t) noexcept override { return nullptr; }
    void  free_pinned_host(int, void*) noexcept override {}
    void* create_stream(int) noexcept override { return nullptr; }
    void  destroy_stream(int, void*) noexcept override {}
    bool  sync_stream(int, void*) noexcept override { return true; }
    void* create_event(int) noexcept override { return nullptr; }
    void  destroy_event(int, void*) noexcept override {}
    bool  record_event(int, void*, void*) noexcept override { return false; }
    bool  query_event_ready(int, void*) noexcept override { return true; }
    bool  sync_event(int, void*) noexcept override { return true; }
    bool  stream_wait_event(int, void*, void*) noexcept override { return false; }
    bool  is_stream_capturing(void*) noexcept override { return false; }
    bool  memcpy_h2d_async(int, void*, const void*, size_t, void*) noexcept override { return false; }
    bool  memcpy_d2h_async(int, void*, const void*, size_t, void*) noexcept override { return false; }
};
#endif

KvPrefetchConfig config_from_env(int device) noexcept {
    const EnvFlags& f = env();
    KvPrefetchConfig c{};
    c.enabled = f.kv_gdn_lookahead_prefetch;
    c.device = device;
    c.staging_mib = f.kv_prefetch_staging_mib;
    c.pinned_ring_mib = f.kv_prefetch_pinned_ring_mib;
    c.recency_blocks = f.kv_prefetch_recency_blocks;
    return c.normalized();
}

KvHostBlockSource build_host_source_from_qsa_state(const strata::core::QsaState& st,
                                                   const strata::core::ModelGeometry& g,
                                                   int32_t qsa_ordinal,
                                                   int64_t pos_cell) noexcept {
    KvHostBlockSource src{};
    src.state_id = reinterpret_cast<uint64_t>(&st);
    src.qsa_ordinal = qsa_ordinal;
    src.kv_format = strata::core::qsa_kv_format(st);
    src.n_blocks = st.n_pages;
    src.pinned_blocks_limit = st.n_pages;
    src.page_size = g.idx_block > 0 ? g.idx_block : 4;
    src.last_pos_cell = pos_cell;
    // If host_cpu_base is set and equals host_device_base (bare-metal UVA), host slab is pinned.
    // Under WSL2 /dev/dxg, KvLookaheadPrefetcher forces the small pinned staging ring regardless!
    src.host_is_pinned = (st.host_cpu_base != nullptr && st.host_device_base == st.host_cpu_base);
    src.layout = kv_prefetch_run_layout(g.n_head_kv, g.head_dim, src.page_size, src.kv_format);

    // Compute CPU-accessible pointers from st.host (adjusting by host_cpu_base - host_device_base if WDDM remapped).
    const ptrdiff_t cpu_delta = (st.host_cpu_base != nullptr && st.host_device_base != nullptr)
        ? (st.host_cpu_base - st.host_device_base)
        : 0;
    auto to_cpu = [&](const void* dev_alias) -> const uint8_t* {
        if (dev_alias == nullptr) return nullptr;
        return static_cast<const uint8_t*>(dev_alias) + cpu_delta;
    };

    if (src.kv_format == kKvPrefetchKvHybrid) {
        src.host_runs[0] = to_cpu(st.host.k_q);
        src.host_runs[1] = to_cpu(st.host.k_scale);
        src.host_runs[2] = to_cpu(st.host.v_q4);
    } else if (src.kv_format == kKvPrefetchKvQ4) {
        src.host_runs[0] = to_cpu(st.host.k_q4);
        src.host_runs[1] = to_cpu(st.host.v_q4);
    } else if (src.kv_format == kKvPrefetchKvInt8) {
        src.host_runs[0] = to_cpu(st.host.k_q);
        src.host_runs[1] = to_cpu(st.host.v_q);
        src.host_runs[2] = to_cpu(st.host.k_scale);
        src.host_runs[3] = to_cpu(st.host.v_scale);
    } else {
        src.host_runs[0] = to_cpu(st.host.k_pool);
        src.host_runs[1] = to_cpu(st.host.v_pool);
    }
    return src;
}

struct GlobalPrefetchRegistry {
    std::mutex mu;
    std::unordered_map<int, std::unique_ptr<KvLookaheadPrefetcher>> per_device;
    std::unordered_map<const void*, int> verifier_device;
    std::unordered_map<uint64_t, int32_t> state_to_qsa_ord;
    std::unordered_map<const void*, std::unordered_set<uint64_t>> binding_to_states;

    KvLookaheadPrefetcher* get_or_create(int device) {
        if (!env().kv_gdn_lookahead_prefetch) return nullptr;
        std::lock_guard<std::mutex> lk(mu);
        auto it = per_device.find(device);
        if (it != per_device.end()) return it->second.get();
        auto pf = std::make_unique<KvLookaheadPrefetcher>(config_from_env(device));
        KvLookaheadPrefetcher* raw = pf.get();
        per_device.emplace(device, std::move(pf));
        return raw;
    }

    void register_state_meta(const void* verifier_key, int dev, uint64_t state_id,
                             int32_t qsa_ord, const void* shared_binding) {
        std::lock_guard<std::mutex> lk(mu);
        if (verifier_key != nullptr) verifier_device[verifier_key] = dev;
        state_to_qsa_ord[state_id] = qsa_ord;
        if (shared_binding != nullptr) {
            binding_to_states[shared_binding].insert(state_id);
        }
    }

    int32_t resolve_qsa_ord(uint64_t state_id, int32_t fallback_ord) {
        std::lock_guard<std::mutex> lk(mu);
        auto it = state_to_qsa_ord.find(state_id);
        return it != state_to_qsa_ord.end() ? it->second : fallback_ord;
    }

    void invalidate_state_all_devices(uint64_t state_id) {
        std::lock_guard<std::mutex> lk(mu);
        for (auto& kv : per_device) {
            if (kv.second) kv.second->invalidate_state(state_id);
        }
    }

    void invalidate_from_block_all_devices(uint64_t state_id, int32_t first_block) {
        std::lock_guard<std::mutex> lk(mu);
        for (auto& kv : per_device) {
            if (kv.second) kv.second->invalidate_state_from_block(state_id, first_block);
        }
    }

    void shutdown_device_if_unreferenced(const void* verifier_key) {
        std::lock_guard<std::mutex> lk(mu);
        auto vit = verifier_device.find(verifier_key);
        if (vit == verifier_device.end()) return;
        const int dev = vit->second;
        verifier_device.erase(vit);
        for (const auto& kv : verifier_device) {
            if (kv.second == dev) return;
        }
        auto dit = per_device.find(dev);
        if (dit != per_device.end()) {
            if (dit->second) dit->second->shutdown();
            per_device.erase(dit);
        }
    }

    void shutdown_all() {
        std::lock_guard<std::mutex> lk(mu);
        for (auto& kv : per_device) {
            if (kv.second) kv.second->shutdown();
        }
        per_device.clear();
        verifier_device.clear();
        state_to_qsa_ord.clear();
        binding_to_states.clear();
    }
};

GlobalPrefetchRegistry& global_prefetch_registry() {
    static GlobalPrefetchRegistry reg;
    return reg;
}

}  // namespace

std::shared_ptr<IKvPrefetchBackend> make_cuda_kv_prefetch_backend() {
#if STRATA_AGX_KV_PREFETCH_HAS_CUDA
    return std::make_shared<CudaKvPrefetchBackend>();
#else
    return std::make_shared<NullKvPrefetchBackend>();
#endif
}

// =================================================================================================
// KvLookaheadPrefetcher Implementation
// =================================================================================================

KvLookaheadPrefetcher::KvLookaheadPrefetcher(KvPrefetchConfig cfg,
                                             std::shared_ptr<IKvPrefetchBackend> backend)
    : cfg_(cfg.normalized()),
      backend_(backend ? std::move(backend) : make_cuda_kv_prefetch_backend()) {
    if (cfg_.force_dxg_mode == 1) {
        dxg_mode_ = true;
    } else if (cfg_.force_dxg_mode == 0) {
        dxg_mode_ = false;
    } else {
        dxg_mode_ = backend_->detect_wsl2_dxg();
    }
}

KvLookaheadPrefetcher::~KvLookaheadPrefetcher() {
    shutdown();
}

size_t KvLookaheadPrefetcher::cached_block_count() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return banks_[0].index.size() + banks_[1].index.size();
}

KvPrefetchStats KvLookaheadPrefetcher::stats() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return stats_;
}

void KvLookaheadPrefetcher::reset_stats() noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    stats_ = KvPrefetchStats{};
}

bool KvLookaheadPrefetcher::ensure_initialized(uint32_t block_bytes) {
    std::lock_guard<std::mutex> lk(mu_);
    return ensure_initialized_locked(block_bytes);
}

bool KvLookaheadPrefetcher::ensure_initialized_locked(uint32_t block_bytes) {
    if (!cfg_.enabled || block_bytes == 0 || !backend_) return false;
    const uint32_t aligned_stride = static_cast<uint32_t>(kv_prefetch_align_up(block_bytes));
    if (initialized_) {
        // Already initialized with sufficient slot stride for this KV format.
        return aligned_stride <= slot_stride_bytes_;
    }

    const uint64_t total_staging_bytes = cfg_.staging_mib << 20;
    const uint64_t half_bytes = total_staging_bytes / 2ull;
    const size_t slots_per_bank = static_cast<size_t>(half_bytes / aligned_stride);
    if (slots_per_bank == 0) return false;

    prefetch_stream_ = backend_->create_stream(cfg_.device);
    if (prefetch_stream_ == nullptr) return false;

    slot_stride_bytes_ = aligned_stride;
    bank_bytes_ = half_bytes;
    bank_slot_cap_ = slots_per_bank;

    auto cleanup_on_fail = [&]() {
        // Strict Anti-Xid teardown on partial init failure
        if (prefetch_stream_ != nullptr) {
            (void) backend_->sync_stream(cfg_.device, prefetch_stream_);
        }
        for (auto& b : banks_) {
            for (void* ev : b.event_pool) {
                if (ev != nullptr) backend_->destroy_event(cfg_.device, ev);
            }
            b.event_pool.clear();
            if (b.bank_ready_event != nullptr) {
                backend_->destroy_event(cfg_.device, b.bank_ready_event);
                b.bank_ready_event = nullptr;
            }
            if (b.device_buf != nullptr) {
                backend_->free_device(cfg_.device, b.device_buf);
                b.device_buf = nullptr;
            }
            b.slots.clear();
            b.lru_order.clear();
            b.index.clear();
        }
        for (auto& s : ring_slabs_) {
            if (s.done_event != nullptr) backend_->destroy_event(cfg_.device, s.done_event);
            if (s.host_ptr != nullptr) backend_->free_pinned_host(cfg_.device, s.host_ptr);
        }
        ring_slabs_.clear();
        ring_slab_bytes_ = 0;
        if (prefetch_stream_ != nullptr) {
            backend_->destroy_stream(cfg_.device, prefetch_stream_);
            prefetch_stream_ = nullptr;
        }
        bank_bytes_ = 0;
        bank_slot_cap_ = 0;
        slot_stride_bytes_ = 0;
        initialized_ = false;
    };

    const size_t ev_pool_n = std::min(slots_per_bank, kMaxEventsPerBank);
    for (int bi = 0; bi < 2; ++bi) {
        StagingBank& b = banks_[static_cast<size_t>(bi)];
        b.device_buf = backend_->alloc_device(cfg_.device, static_cast<size_t>(half_bytes));
        b.bank_ready_event = backend_->create_event(cfg_.device);
        if (b.device_buf == nullptr || b.bank_ready_event == nullptr) {
            cleanup_on_fail();
            return false;
        }
        b.event_pool.resize(ev_pool_n, nullptr);
        for (size_t e = 0; e < ev_pool_n; ++e) {
            b.event_pool[e] = backend_->create_event(cfg_.device);
            if (b.event_pool[e] == nullptr) {
                cleanup_on_fail();
                return false;
            }
        }
        b.event_cursor = 0;
        b.bank_has_pending_dma = false;
        b.last_qsa_ordinal = -1;
        b.slots.resize(slots_per_bank);
        b.lru_order.clear();
        b.index.clear();
        b.index.reserve(slots_per_bank);
        for (size_t s = 0; s < slots_per_bank; ++s) {
            b.slots[s].slot_index = s;
            b.slots[s].byte_offset = s * static_cast<size_t>(aligned_stride);
            b.slots[s].valid = false;
            b.slots[s].pinned_round = false;
            b.slots[s].ready_event = nullptr;
            b.lru_order.push_back(s);
            b.slots[s].lru_it = std::prev(b.lru_order.end());
        }
    }

    // Small bounded pre-allocated pinned host staging ring (<= 16-32 MiB, WSL2 /dev/dxg safe!).
    // Allocated in both dxg and native modes so pageable/unpinned host slabs always have a fast safe path
    // without ever calling cudaHostRegister!
    const uint64_t ring_total = cfg_.pinned_ring_mib << 20;
    const uint64_t slab_bytes = std::max<uint64_t>(kv_prefetch_align_up(aligned_stride, 4096ull),
                                                   ring_total / kKvPrefetchPinnedRingSlabs);
    const size_t n_slabs = std::max<size_t>(2u, static_cast<size_t>(ring_total / slab_bytes));
    ring_slab_bytes_ = slab_bytes;
    ring_slabs_.resize(n_slabs);
    ring_cursor_ = 0;
    for (size_t i = 0; i < n_slabs; ++i) {
        ring_slabs_[i].host_ptr = backend_->alloc_pinned_host(cfg_.device, static_cast<size_t>(slab_bytes));
        ring_slabs_[i].done_event = backend_->create_event(cfg_.device);
        ring_slabs_[i].in_flight = false;
        if (ring_slabs_[i].host_ptr == nullptr || ring_slabs_[i].done_event == nullptr) {
            cleanup_on_fail();
            return false;
        }
    }

    initialized_ = true;
    return true;
}

void KvLookaheadPrefetcher::shutdown() noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    if (!backend_) {
        initialized_ = false;
        return;
    }

    // Strict Anti-Xid teardown order:
    //   1. Synchronize prefetch_stream_ so all in-flight DMA completes before freeing any memory or events.
    if (prefetch_stream_ != nullptr) {
        (void) backend_->sync_stream(cfg_.device, prefetch_stream_);
    }

    //   2. Destroy per-layer async readback events (keep pinned buffers alive until stream is destroyed).
    for (auto& skv : states_) {
        for (auto& lkv : skv.second.layers) {
            LayerHistory& lh = lkv.second;
            if (lh.ev_sel_ready != nullptr) {
                backend_->destroy_event(cfg_.device, lh.ev_sel_ready);
                lh.ev_sel_ready = nullptr;
            }
            if (lh.ev_d2h_done != nullptr) {
                backend_->destroy_event(cfg_.device, lh.ev_d2h_done);
                lh.ev_d2h_done = nullptr;
            }
            lh.readback_pending = false;
        }
    }

    //   3. Destroy bank events and ring slab events.
    for (auto& b : banks_) {
        for (void* ev : b.event_pool) {
            if (ev != nullptr) backend_->destroy_event(cfg_.device, ev);
        }
        b.event_pool.clear();
        b.event_cursor = 0;
        if (b.bank_ready_event != nullptr) {
            backend_->destroy_event(cfg_.device, b.bank_ready_event);
            b.bank_ready_event = nullptr;
        }
        b.bank_has_pending_dma = false;
        b.last_qsa_ordinal = -1;
        b.slots.clear();
        b.lru_order.clear();
        b.index.clear();
    }
    for (auto& s : ring_slabs_) {
        if (s.done_event != nullptr) {
            backend_->destroy_event(cfg_.device, s.done_event);
            s.done_event = nullptr;
        }
        s.in_flight = false;
    }

    //   4. Destroy dedicated prefetch stream.
    if (prefetch_stream_ != nullptr) {
        backend_->destroy_stream(cfg_.device, prefetch_stream_);
        prefetch_stream_ = nullptr;
    }

    //   5. Free VRAM staging banks, small pinned host ring slabs, and per-layer pinned readback buffers.
    for (auto& b : banks_) {
        if (b.device_buf != nullptr) {
            backend_->free_device(cfg_.device, b.device_buf);
            b.device_buf = nullptr;
        }
    }
    for (auto& s : ring_slabs_) {
        if (s.host_ptr != nullptr) {
            backend_->free_pinned_host(cfg_.device, s.host_ptr);
            s.host_ptr = nullptr;
        }
    }
    for (auto& skv : states_) {
        for (auto& lkv : skv.second.layers) {
            LayerHistory& lh = lkv.second;
            if (lh.h_readback_ids != nullptr) {
                backend_->free_pinned_host(cfg_.device, lh.h_readback_ids);
                lh.h_readback_ids = nullptr;
            }
            lh.readback_cap = 0;
        }
    }
    ring_slabs_.clear();
    ring_slab_bytes_ = 0;
    ring_cursor_ = 0;
    bank_bytes_ = 0;
    bank_slot_cap_ = 0;
    slot_stride_bytes_ = 0;
    initialized_ = false;
}

uint64_t KvLookaheadPrefetcher::state_epoch_locked(uint64_t state_id) {
    StateRecord& rec = states_[state_id];
    if (rec.epoch == 0) rec.epoch = 1;
    return rec.epoch;
}

void KvLookaheadPrefetcher::observe_qsa_selected_cells(uint64_t state_id, int32_t qsa_ordinal,
                                                       const int32_t* cell_ids, size_t n_cells,
                                                       int64_t page_size, int64_t pos_cell) {
    if (cell_ids == nullptr || n_cells == 0 || page_size <= 0) return;
    std::vector<int32_t> blocks;
    blocks.reserve(std::min<size_t>(n_cells, 1024u));
    std::unordered_set<int32_t> seen;
    seen.reserve(std::min<size_t>(n_cells, 1024u));
    for (size_t i = 0; i < n_cells; ++i) {
        const int32_t cell = cell_ids[i];
        if (cell < 0) continue;
        const int32_t blk = static_cast<int32_t>(cell / page_size);
        if (seen.insert(blk).second) {
            blocks.push_back(blk);
        }
    }
    observe_qsa_selected_blocks(state_id, qsa_ordinal, blocks.data(), blocks.size(), pos_cell, page_size);
}

void KvLookaheadPrefetcher::observe_qsa_selected_blocks(uint64_t state_id, int32_t qsa_ordinal,
                                                        const int32_t* block_ids, size_t n_blocks,
                                                        int64_t pos_cell, int64_t page_size) {
    std::lock_guard<std::mutex> lk(mu_);
    StateRecord& rec = states_[state_id];
    if (rec.epoch == 0) rec.epoch = 1;
    LayerHistory& lh = rec.layers[qsa_ordinal];

    // Deduplicate incoming block set while measuring temporal overlap against previous prediction/round.
    std::vector<int32_t> dedup;
    dedup.reserve(n_blocks);
    std::unordered_set<int32_t> cur_seen;
    cur_seen.reserve(n_blocks * 2u + 8u);
    for (size_t i = 0; i < n_blocks; ++i) {
        const int32_t b = block_ids[i];
        if (b < 0) continue;
        if (cur_seen.insert(b).second) {
            dedup.push_back(b);
        }
    }

    if (!lh.prev_topk_blocks.empty() && !dedup.empty()) {
        std::unordered_set<int32_t> prev_set(lh.prev_topk_blocks.begin(), lh.prev_topk_blocks.end());
        for (int32_t b : lh.last_predicted_blocks) prev_set.insert(b);
        for (int32_t b : dedup) {
            ++stats_.temporal_eval_blocks;
            if (prev_set.find(b) != prev_set.end()) {
                ++stats_.temporal_overlap_hits;
            }
        }
    }

    lh.prev_topk_blocks = std::move(dedup);
    if (pos_cell >= 0) {
        const int64_t ps = page_size > 0 ? page_size : 4;
        lh.last_pos_block = pos_cell / ps;
    }
}

bool KvLookaheadPrefetcher::poll_async_sel_readback(uint64_t state_id, int32_t qsa_ordinal) {
    std::lock_guard<std::mutex> lk(mu_);
    return poll_async_sel_readback_locked(state_id, qsa_ordinal);
}

bool KvLookaheadPrefetcher::poll_async_sel_readback_locked(uint64_t state_id, int32_t qsa_ordinal) {
    auto sit = states_.find(state_id);
    if (sit == states_.end()) return false;
    auto lit = sit->second.layers.find(qsa_ordinal);
    if (lit == sit->second.layers.end()) return false;
    LayerHistory& lh = lit->second;
    if (!lh.readback_pending || lh.ev_d2h_done == nullptr || lh.h_readback_ids == nullptr) return false;
    if (!backend_->query_event_ready(cfg_.device, lh.ev_d2h_done)) return false;

    const int32_t* cells = static_cast<const int32_t*>(lh.h_readback_ids);
    const size_t n_cells = lh.pending_n_cells;
    const int64_t ps = lh.pending_page_size > 0 ? lh.pending_page_size : 4;
    const int64_t pos_cell = lh.pending_pos_cell;
    lh.readback_pending = false;

    std::vector<int32_t> dedup;
    dedup.reserve(std::min<size_t>(n_cells, 1024u));
    std::unordered_set<int32_t> seen;
    seen.reserve(std::min<size_t>(n_cells, 1024u));
    for (size_t i = 0; i < n_cells; ++i) {
        const int32_t c = cells[i];
        if (c < 0) continue;
        const int32_t b = static_cast<int32_t>(c / ps);
        if (seen.insert(b).second) dedup.push_back(b);
    }

    if (!lh.prev_topk_blocks.empty() && !dedup.empty()) {
        std::unordered_set<int32_t> prev_set(lh.prev_topk_blocks.begin(), lh.prev_topk_blocks.end());
        for (int32_t b : lh.last_predicted_blocks) prev_set.insert(b);
        for (int32_t b : dedup) {
            ++stats_.temporal_eval_blocks;
            if (prev_set.find(b) != prev_set.end()) ++stats_.temporal_overlap_hits;
        }
    }
    lh.prev_topk_blocks = std::move(dedup);
    if (pos_cell >= 0) lh.last_pos_block = pos_cell / ps;
    return true;
}

void KvLookaheadPrefetcher::schedule_async_sel_readback(uint64_t state_id, int32_t qsa_ordinal,
                                                        const int32_t* d_sel_ids, size_t n_cells,
                                                        int64_t page_size, int64_t pos_cell,
                                                        void* compute_stream) {
    if (!cfg_.enabled || d_sel_ids == nullptr || n_cells == 0 || compute_stream == nullptr) return;
    std::lock_guard<std::mutex> lk(mu_);
    if (!initialized_ || prefetch_stream_ == nullptr) return;
    if (backend_->is_stream_capturing(compute_stream)) {
        ++stats_.capture_guarded_skips;
        return;
    }

    StateRecord& rec = states_[state_id];
    LayerHistory& lh = rec.layers[qsa_ordinal];
    // Never overwrite a readback buffer still being written by a previous D2H DMA.
    if (lh.readback_pending && !poll_async_sel_readback_locked(state_id, qsa_ordinal)) {
        return;
    }

    const size_t clamped_cells = std::min(n_cells, kDefaultReadbackCapCells);
    if (lh.h_readback_ids == nullptr) {
        lh.h_readback_ids = backend_->alloc_pinned_host(cfg_.device, kDefaultReadbackCapCells * sizeof(int32_t));
        lh.ev_sel_ready = backend_->create_event(cfg_.device);
        lh.ev_d2h_done = backend_->create_event(cfg_.device);
        if (lh.h_readback_ids == nullptr || lh.ev_sel_ready == nullptr || lh.ev_d2h_done == nullptr) {
            if (lh.ev_sel_ready) backend_->destroy_event(cfg_.device, lh.ev_sel_ready);
            if (lh.ev_d2h_done) backend_->destroy_event(cfg_.device, lh.ev_d2h_done);
            if (lh.h_readback_ids) backend_->free_pinned_host(cfg_.device, lh.h_readback_ids);
            lh.ev_sel_ready = nullptr;
            lh.ev_d2h_done = nullptr;
            lh.h_readback_ids = nullptr;
            return;
        }
        lh.readback_cap = kDefaultReadbackCapCells;
    }

    if (backend_->record_event(cfg_.device, lh.ev_sel_ready, compute_stream) &&
        backend_->stream_wait_event(cfg_.device, prefetch_stream_, lh.ev_sel_ready) &&
        backend_->memcpy_d2h_async(cfg_.device, lh.h_readback_ids, d_sel_ids,
                                   clamped_cells * sizeof(int32_t), prefetch_stream_) &&
        backend_->record_event(cfg_.device, lh.ev_d2h_done, prefetch_stream_)) {
        lh.pending_n_cells = clamped_cells;
        lh.pending_page_size = page_size > 0 ? page_size : 4;
        lh.pending_pos_cell = pos_cell;
        lh.readback_pending = true;
    }
}

std::vector<int32_t> KvLookaheadPrefetcher::predict_hot_blocks(const KvHostBlockSource& src,
                                                               size_t max_blocks_override) {
    std::lock_guard<std::mutex> lk(mu_);
    (void) poll_async_sel_readback_locked(src.state_id, src.qsa_ordinal);

    std::vector<int32_t> result;
    const int64_t limit = std::min(src.n_blocks,
                                   src.pinned_blocks_limit > 0 ? src.pinned_blocks_limit : src.n_blocks);
    if (limit <= 0) return result;

    const size_t cap = max_blocks_override > 0 ? max_blocks_override : cfg_.max_blocks_per_kick;
    result.reserve(std::min<size_t>(cap, 1024u));
    std::unordered_set<int32_t> seen;
    seen.reserve(std::min<size_t>(cap, 1024u) * 2u + 16u);

    auto try_add = [&](int32_t blk) {
        if (blk < 0 || static_cast<int64_t>(blk) >= limit) return;
        if (!seen.insert(blk).second) {
            ++stats_.blocks_dedup_dropped;
            return;
        }
        if (src.is_resident_fn && src.is_resident_fn(blk)) {
            ++stats_.blocks_resident_skipped;
            return;
        }
        if (result.size() >= cap) {
            ++stats_.blocks_budget_capped;
            return;
        }
        result.push_back(blk);
    };

    // 1. Sliding-window recency blocks [last_pos_block - recency + 1 .. last_pos_block] (highest priority)
    const int64_t ps = src.page_size > 0 ? src.page_size : 4;
    int64_t last_blk = (src.last_pos_cell >= 0) ? (src.last_pos_cell / ps) : -1;

    auto sit = states_.find(src.state_id);
    LayerHistory* lh = nullptr;
    if (sit != states_.end()) {
        auto lit = sit->second.layers.find(src.qsa_ordinal);
        if (lit != sit->second.layers.end()) {
            lh = &lit->second;
            if (last_blk < 0) last_blk = lh->last_pos_block;
        }
    }

    if (last_blk >= 0 && cfg_.recency_blocks > 0) {
        const int64_t first_recent = std::max<int64_t>(0, last_blk - cfg_.recency_blocks + 1);
        for (int64_t b = last_blk; b >= first_recent; --b) {
            try_add(static_cast<int32_t>(b));
        }
    }

    // 2. Previous round's Top-K selected block set (>85-95% temporal overlap across consecutive tokens)
    if (lh != nullptr) {
        for (int32_t b : lh->prev_topk_blocks) {
            try_add(b);
        }
        lh->last_predicted_blocks = result;
    }

    stats_.blocks_predicted += result.size();
    return result;
}

size_t KvLookaheadPrefetcher::acquire_bank_slot_locked(StagingBank& bank, const KvBlockKey& key,
                                                       uint64_t epoch, uint32_t block_bytes,
                                                       bool& was_hit) {
    auto it = bank.index.find(key);
    if (it != bank.index.end()) {
        const size_t idx = it->second;
        StagingSlot& sl = bank.slots[idx];
        if (sl.valid && sl.state_epoch == epoch && sl.block_bytes == block_bytes) {
            // Cache hit: move to MRU front and pin for this round.
            bank.lru_order.splice(bank.lru_order.begin(), bank.lru_order, sl.lru_it);
            sl.pinned_round = true;
            was_hit = true;
            ++stats_.staging_cache_hits;
            return idx;
        }
        // Stale epoch or changed format: reuse this exact slot cleanly.
        bank.lru_order.splice(bank.lru_order.begin(), bank.lru_order, sl.lru_it);
        sl.state_epoch = epoch;
        sl.block_bytes = block_bytes;
        sl.valid = false;
        sl.pinned_round = true;
        was_hit = false;
        return idx;
    }

    // Miss: pick the least-recently-used UNPINNED slot from the tail of lru_order.
    size_t victim = SIZE_MAX;
    for (auto rit = bank.lru_order.rbegin(); rit != bank.lru_order.rend(); ++rit) {
        const size_t cand = *rit;
        if (!bank.slots[cand].pinned_round) {
            victim = cand;
            break;
        }
    }
    if (victim == SIZE_MAX) {
        // Every slot is pinned in the current kick (request exceeded bank capacity): do not self-evict.
        was_hit = false;
        return SIZE_MAX;
    }

    StagingSlot& sl = bank.slots[victim];
    if (sl.valid) {
        bank.index.erase(sl.key);
        ++stats_.staging_lru_evictions;
    }
    sl.key = key;
    sl.state_epoch = epoch;
    sl.block_bytes = block_bytes;
    sl.valid = false;
    sl.pinned_round = true;
    bank.lru_order.splice(bank.lru_order.begin(), bank.lru_order, sl.lru_it);
    bank.index[key] = victim;
    was_hit = false;
    return victim;
}

bool KvLookaheadPrefetcher::acquire_ring_slab_locked(size_t& active_ring_slab, size_t& active_ring_used) {
    if (ring_slabs_.empty()) return false;
    active_ring_slab = ring_cursor_;
    active_ring_used = 0;
    PinnedRingSlab& slab = ring_slabs_[active_ring_slab];
    if (slab.in_flight) {
        if (!backend_->query_event_ready(cfg_.device, slab.done_event)) {
            ++stats_.dxg_ring_wrap_waits;
            if (!backend_->sync_event(cfg_.device, slab.done_event)) return false;
        }
        slab.in_flight = false;
    }
    return true;
}

void KvLookaheadPrefetcher::finalize_ring_slab_locked(size_t& active_ring_slab, size_t& active_ring_used) {
    if (active_ring_slab == SIZE_MAX || active_ring_used == 0 || ring_slabs_.empty()) return;
    PinnedRingSlab& slab = ring_slabs_[active_ring_slab];
    if (backend_->record_event(cfg_.device, slab.done_event, prefetch_stream_)) {
        slab.in_flight = true;
    }
    ring_cursor_ = (active_ring_slab + 1u) % ring_slabs_.size();
    active_ring_slab = SIZE_MAX;
    active_ring_used = 0;
}

bool KvLookaheadPrefetcher::transfer_block_h2d_locked(const KvHostBlockSource& src, int32_t block_id,
                                                      uint8_t* dst_dev_slot, uint32_t total_block_bytes,
                                                      size_t& active_ring_slab, size_t& active_ring_used) {
    if (src.layout.n_runs <= 0 || total_block_bytes == 0) return false;
    for (int a = 0; a < src.layout.n_runs; ++a) {
        if (src.host_runs[static_cast<size_t>(a)] == nullptr || src.layout.run_bytes[static_cast<size_t>(a)] == 0) {
            return false;
        }
    }

    // Under WSL2 `/dev/dxg` OR whenever the host KV slab is not pre-pinned, ALWAYS route through the
    // small pre-allocated pinned host staging ring (<= 16-32 MiB) — NEVER call cudaHostRegister!
    const bool use_pinned_ring = dxg_mode_ || !src.host_is_pinned;
    if (use_pinned_ring) {
        if (total_block_bytes > ring_slab_bytes_) return false;
        if (active_ring_slab == SIZE_MAX || active_ring_used + total_block_bytes > ring_slab_bytes_) {
            finalize_ring_slab_locked(active_ring_slab, active_ring_used);
            if (!acquire_ring_slab_locked(active_ring_slab, active_ring_used)) return false;
        }
        uint8_t* ring_dst = static_cast<uint8_t*>(ring_slabs_[active_ring_slab].host_ptr) + active_ring_used;
        size_t off = 0;
        for (int a = 0; a < src.layout.n_runs; ++a) {
            const uint32_t rlen = src.layout.run_bytes[static_cast<size_t>(a)];
            const uint8_t* rsrc = src.host_runs[static_cast<size_t>(a)] +
                                  static_cast<size_t>(block_id) * static_cast<size_t>(rlen);
            std::memcpy(ring_dst + off, rsrc, rlen);
            off += rlen;
        }
        active_ring_used += total_block_bytes;
        if (!backend_->memcpy_h2d_async(cfg_.device, dst_dev_slot, ring_dst, total_block_bytes, prefetch_stream_)) {
            return false;
        }
        ++stats_.dxg_ring_bounces;
        return true;
    }

    // Bare-metal Linux with pre-pinned host KV copy: zero-copy direct async H2D DMA per run!
    size_t dst_off = 0;
    for (int a = 0; a < src.layout.n_runs; ++a) {
        const uint32_t rlen = src.layout.run_bytes[static_cast<size_t>(a)];
        const uint8_t* rsrc = src.host_runs[static_cast<size_t>(a)] +
                              static_cast<size_t>(block_id) * static_cast<size_t>(rlen);
        if (!backend_->memcpy_h2d_async(cfg_.device, dst_dev_slot + dst_off, rsrc, rlen, prefetch_stream_)) {
            return false;
        }
        dst_off += rlen;
    }
    ++stats_.direct_pinned_h2d_copies;
    return true;
}

size_t KvLookaheadPrefetcher::kick_prefetch(const KvHostBlockSource& src, void* compute_stream) {
    if (!cfg_.enabled) return 0;
    if (compute_stream != nullptr && backend_ && backend_->is_stream_capturing(compute_stream)) {
        std::lock_guard<std::mutex> lk(mu_);
        ++stats_.capture_guarded_skips;
        return 0;
    }

    const uint32_t block_bytes = src.layout.total_bytes;
    if (block_bytes == 0 || src.n_blocks <= 0) return 0;

    // Predict outside the staging mutation lock? `predict_hot_blocks` locks `mu_` cleanly.
    const std::vector<int32_t> candidates = predict_hot_blocks(src);
    if (candidates.empty()) return 0;

    std::lock_guard<std::mutex> lk(mu_);
    if (!ensure_initialized_locked(block_bytes)) return 0;

    const int bank_idx = static_cast<int>(src.qsa_ordinal & 1);
    StagingBank& bank = banks_[static_cast<size_t>(bank_idx)];
    // Unpin previous round's active markers in this ping-pong bank before populating the new target QSA layer.
    for (auto& sl : bank.slots) sl.pinned_round = false;

    const uint64_t epoch = state_epoch_locked(src.state_id);
    size_t active_ring_slab = SIZE_MAX;
    size_t active_ring_used = 0;
    size_t prefetched_now = 0;

    for (int32_t blk : candidates) {
        const KvBlockKey key{src.state_id, src.qsa_ordinal, blk};
        bool was_hit = false;
        const size_t slot_idx = acquire_bank_slot_locked(bank, key, epoch, block_bytes, was_hit);
        if (slot_idx == SIZE_MAX) {
            ++stats_.blocks_budget_capped;
            break;
        }
        if (was_hit) continue;

        StagingSlot& sl = bank.slots[slot_idx];
        uint8_t* dst_dev = static_cast<uint8_t*>(bank.device_buf) + sl.byte_offset;
        if (!transfer_block_h2d_locked(src, blk, dst_dev, block_bytes, active_ring_slab, active_ring_used)) {
            // Roll back unfilled slot cleanly
            bank.index.erase(key);
            sl.valid = false;
            sl.pinned_round = false;
            continue;
        }

        // Per-block GPU completion fence recorded on prefetch_stream_ right behind this block's H2D DMA.
        void* blk_ev = bank.event_pool[bank.event_cursor];
        bank.event_cursor = (bank.event_cursor + 1u) % bank.event_pool.size();
        if (backend_->record_event(cfg_.device, blk_ev, prefetch_stream_)) {
            sl.ready_event = blk_ev;
        } else {
            sl.ready_event = bank.bank_ready_event;
        }
        sl.valid = true;
        ++prefetched_now;
        ++stats_.blocks_h2d_prefetched;
        stats_.bytes_h2d_prefetched += block_bytes;
    }

    finalize_ring_slab_locked(active_ring_slab, active_ring_used);

    if (prefetched_now > 0) {
        if (backend_->record_event(cfg_.device, bank.bank_ready_event, prefetch_stream_)) {
            bank.bank_has_pending_dma = true;
            bank.last_qsa_ordinal = src.qsa_ordinal;
        }
    }
    ++stats_.prefetch_kicks;
    return prefetched_now;
}

size_t KvLookaheadPrefetcher::on_gdn_layer(int64_t cur_layer, int64_t stage_lb, int64_t stage_le,
                                           int64_t n_layers, int64_t qsa_interval,
                                           const KvHostBlockSource& upcoming_qsa_src,
                                           void* compute_stream) {
    if (!cfg_.enabled) return 0;
    const KvLookaheadTrigger trig = kv_lookahead_trigger_for_layer(cur_layer, stage_lb, stage_le,
                                                                   n_layers, qsa_interval);
    if (!trig.should_trigger) return 0;
    if (upcoming_qsa_src.qsa_ordinal != trig.target_qsa_ordinal) return 0;

    {
        std::lock_guard<std::mutex> lk(mu_);
        ++stats_.gdn_triggers;
    }
    return kick_prefetch(upcoming_qsa_src, compute_stream);
}

bool KvLookaheadPrefetcher::await_qsa_ready(int32_t qsa_ordinal, void* compute_stream) {
    if (!cfg_.enabled || compute_stream == nullptr) return false;
    std::lock_guard<std::mutex> lk(mu_);
    if (!initialized_) return false;
    if (backend_->is_stream_capturing(compute_stream)) {
        ++stats_.capture_guarded_skips;
        return false;
    }
    const int bank_idx = static_cast<int>(qsa_ordinal & 1);
    StagingBank& bank = banks_[static_cast<size_t>(bank_idx)];
    if (!bank.bank_has_pending_dma || bank.bank_ready_event == nullptr) return false;
    // Non-blocking GPU-side stream wait (ZERO host blocking!).
    const bool ok = backend_->stream_wait_event(cfg_.device, compute_stream, bank.bank_ready_event);
    if (ok) {
        ++stats_.qsa_event_waits;
        bank.bank_has_pending_dma = false;
    }
    return ok;
}

bool KvLookaheadPrefetcher::await_block_ready(uint64_t state_id, int32_t qsa_ordinal,
                                              int32_t block_id, void* compute_stream) {
    if (!cfg_.enabled || compute_stream == nullptr) return false;
    std::lock_guard<std::mutex> lk(mu_);
    if (!initialized_) return false;
    if (backend_->is_stream_capturing(compute_stream)) {
        ++stats_.capture_guarded_skips;
        return false;
    }
    const int bank_idx = static_cast<int>(qsa_ordinal & 1);
    StagingBank& bank = banks_[static_cast<size_t>(bank_idx)];
    const KvBlockKey key{state_id, qsa_ordinal, block_id};
    auto it = bank.index.find(key);
    if (it == bank.index.end()) return false;
    const StagingSlot& sl = bank.slots[it->second];
    if (!sl.valid || sl.state_epoch != state_epoch_locked(state_id) || sl.ready_event == nullptr) {
        return false;
    }
    const bool ok = backend_->stream_wait_event(cfg_.device, compute_stream, sl.ready_event);
    if (ok) ++stats_.qsa_event_waits;
    return ok;
}

StagedBlockView KvLookaheadPrefetcher::lookup_staged_block(uint64_t state_id, int32_t qsa_ordinal,
                                                           int32_t block_id) {
    StagedBlockView out{};
    std::lock_guard<std::mutex> lk(mu_);
    if (!initialized_) return out;
    const uint64_t epoch = state_epoch_locked(state_id);
    const KvBlockKey key{state_id, qsa_ordinal, block_id};
    const int preferred = static_cast<int>(qsa_ordinal & 1);
    for (int pass = 0; pass < 2; ++pass) {
        const int bi = (pass == 0) ? preferred : (preferred ^ 1);
        StagingBank& bank = banks_[static_cast<size_t>(bi)];
        auto it = bank.index.find(key);
        if (it == bank.index.end()) continue;
        StagingSlot& sl = bank.slots[it->second];
        if (!sl.valid || sl.state_epoch != epoch) continue;
        bank.lru_order.splice(bank.lru_order.begin(), bank.lru_order, sl.lru_it);
        out.found = true;
        out.bank_idx = bi;
        out.device_ptr = static_cast<uint8_t*>(bank.device_buf) + sl.byte_offset;
        out.ready_event = sl.ready_event;
        out.block_bytes = sl.block_bytes;
        out.state_epoch = sl.state_epoch;
        return out;
    }
    return out;
}

void KvLookaheadPrefetcher::invalidate_state(uint64_t state_id) {
    std::lock_guard<std::mutex> lk(mu_);
    StateRecord& rec = states_[state_id];
    ++rec.epoch;
    for (auto& lkv : rec.layers) {
        lkv.second.prev_topk_blocks.clear();
        lkv.second.last_predicted_blocks.clear();
        lkv.second.last_pos_block = -1;
        lkv.second.readback_pending = false;
    }
    for (auto& bank : banks_) {
        for (auto it = bank.index.begin(); it != bank.index.end();) {
            if (it->first.state_id == state_id) {
                StagingSlot& sl = bank.slots[it->second];
                sl.valid = false;
                sl.pinned_round = false;
                sl.ready_event = nullptr;
                bank.lru_order.splice(bank.lru_order.end(), bank.lru_order, sl.lru_it);
                it = bank.index.erase(it);
            } else {
                ++it;
            }
        }
    }
    ++stats_.state_invalidations;
}

void KvLookaheadPrefetcher::invalidate_state_from_block(uint64_t state_id, int32_t first_logical_page) {
    if (first_logical_page <= 0) {
        invalidate_state(state_id);
        return;
    }
    std::lock_guard<std::mutex> lk(mu_);
    auto sit = states_.find(state_id);
    if (sit != states_.end()) {
        for (auto& lkv : sit->second.layers) {
            auto& v = lkv.second.prev_topk_blocks;
            v.erase(std::remove_if(v.begin(), v.end(),
                                   [&](int32_t b) { return b >= first_logical_page; }),
                    v.end());
            if (lkv.second.last_pos_block >= first_logical_page) {
                lkv.second.last_pos_block = first_logical_page - 1;
            }
        }
    }
    for (auto& bank : banks_) {
        for (auto it = bank.index.begin(); it != bank.index.end();) {
            if (it->first.state_id == state_id && it->first.block_id >= first_logical_page) {
                StagingSlot& sl = bank.slots[it->second];
                sl.valid = false;
                sl.pinned_round = false;
                sl.ready_event = nullptr;
                bank.lru_order.splice(bank.lru_order.end(), bank.lru_order, sl.lru_it);
                it = bank.index.erase(it);
            } else {
                ++it;
            }
        }
    }
    ++stats_.partial_invalidations;
}

void KvLookaheadPrefetcher::invalidate_all() {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& skv : states_) {
        ++skv.second.epoch;
        for (auto& lkv : skv.second.layers) {
            lkv.second.prev_topk_blocks.clear();
            lkv.second.last_predicted_blocks.clear();
            lkv.second.last_pos_block = -1;
            lkv.second.readback_pending = false;
        }
    }
    for (auto& bank : banks_) {
        bank.index.clear();
        bank.bank_has_pending_dma = false;
        for (auto& sl : bank.slots) {
            sl.valid = false;
            sl.pinned_round = false;
            sl.ready_event = nullptr;
        }
    }
    ++stats_.state_invalidations;
}

// =================================================================================================
// Thin Sidecar Hook Entry Points (called via <=1-5 line hooks in verify.cpp/layer.cpp/shared_kv_pool.cpp)
// =================================================================================================

bool kv_lookahead_enabled_agx() noexcept {
    return env().kv_gdn_lookahead_prefetch;
}

void kv_lookahead_invalidate_state_agx(const void* state_ptr) noexcept {
    if (!env().kv_gdn_lookahead_prefetch || state_ptr == nullptr) return;
    global_prefetch_registry().invalidate_state_all_devices(reinterpret_cast<uint64_t>(state_ptr));
}

void kv_lookahead_invalidate_shared_kv_agx(const void* binding_ptr, int64_t first_logical_page) noexcept {
    if (!env().kv_gdn_lookahead_prefetch || binding_ptr == nullptr) return;
    auto& reg = global_prefetch_registry();
    std::vector<uint64_t> mapped_states;
    {
        std::lock_guard<std::mutex> lk(reg.mu);
        auto it = reg.binding_to_states.find(binding_ptr);
        if (it != reg.binding_to_states.end()) {
            mapped_states.assign(it->second.begin(), it->second.end());
        }
    }
    const int32_t blk = first_logical_page > 0 ? static_cast<int32_t>(first_logical_page) : 0;
    if (!mapped_states.empty()) {
        for (uint64_t sid : mapped_states) {
            reg.invalidate_from_block_all_devices(sid, blk);
        }
    } else if (blk <= 0) {
        std::lock_guard<std::mutex> lk(reg.mu);
        for (auto& kv : reg.per_device) {
            if (kv.second) kv.second->invalidate_all();
        }
    }
}

void kv_lookahead_on_qsa_resolve_agx(const strata::core::QsaState& st,
                                     const strata::core::ModelGeometry& g,
                                     const int32_t* ids, const int32_t* steps,
                                     int64_t n_q, int64_t cap, void* stream) noexcept {
    if (!env().kv_gdn_lookahead_prefetch || st.kv_mode != 1 || !st.host.present()) return;
    (void) steps;
    int dev = 0;
#if STRATA_AGX_KV_PREFETCH_HAS_CUDA
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        dev = 0;
    }
#endif
    auto& reg = global_prefetch_registry();
    KvLookaheadPrefetcher* pf = reg.get_or_create(dev);
    if (pf == nullptr) return;

    const uint64_t state_id = reinterpret_cast<uint64_t>(&st);
    const int32_t qsa_ord = reg.resolve_qsa_ord(state_id, st.shared_kv_layer_idx >= 0 ? st.shared_kv_layer_idx : 0);
    // 1. Non-blocking GPU fence wait before QSA resolve/attention reads prefetched blocks (capture-guarded).
    (void) pf->await_qsa_ready(qsa_ord, stream);

    // 2. Non-blocking async D2H harvest of the latest query's Top-K cell IDs for next round's predictor.
    if (ids != nullptr && n_q > 0 && cap > 0) {
        const int64_t last_q_off = (n_q - 1) * cap;
        const int64_t pos_cell = (st.host_step != nullptr) ? static_cast<int64_t>(st.host_step[0]) : -1;
        pf->schedule_async_sel_readback(state_id, qsa_ord,
                                        ids + last_q_off, static_cast<size_t>(cap),
                                        g.idx_block > 0 ? g.idx_block : 4, pos_cell, stream);
    }
}

void verifier_kv_lookahead_on_layer_agx(const ExtPtr<VerifierExt>& ext,
                                        const strata::core::ModelGeometry& g,
                                        const strata::core::SessionState& ss,
                                        int64_t layer, int64_t lb, int64_t le,
                                        void* compute_stream) noexcept {
    if (!env().kv_gdn_lookahead_prefetch || ss.qsa_states == nullptr) return;
    const KvLookaheadTrigger trig = kv_lookahead_trigger_for_layer(layer, lb, le, g.n_layers, g.qsa_interval);
    if (!trig.should_trigger) return;
    if (trig.target_qsa_ordinal < ss.qsa_ord0 ||
        trig.target_qsa_ordinal >= ss.qsa_ord0 + ss.qsa_alloc) {
        return;
    }

    const strata::core::QsaState& st = ss.qsa_states[trig.target_qsa_ordinal];
    if (st.kv_mode != 1 || !st.host.present()) return;

    int dev = 0;
#if STRATA_AGX_KV_PREFETCH_HAS_CUDA
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        dev = 0;
    }
#endif
    auto& reg = global_prefetch_registry();
    reg.register_state_meta(ext.get(), dev, reinterpret_cast<uint64_t>(&st),
                            static_cast<int32_t>(trig.target_qsa_ordinal),
                            st.shared_kv ? st.shared_kv.get() : nullptr);
    KvLookaheadPrefetcher* pf = reg.get_or_create(dev);
    if (pf == nullptr) return;

    const int64_t pos_cell = (st.host_step != nullptr) ? static_cast<int64_t>(st.host_step[0]) : -1;
    const KvHostBlockSource src = build_host_source_from_qsa_state(
        st, g, static_cast<int32_t>(trig.target_qsa_ordinal), pos_cell);
    (void) pf->on_gdn_layer(layer, lb, le, g.n_layers, g.qsa_interval, src, compute_stream);
}

void verifier_kv_lookahead_on_window_agx(const ExtPtr<VerifierExt>& ext,
                                         const strata::core::ModelGeometry& g,
                                         const strata::core::SessionState& ss,
                                         int64_t lb, int64_t le, int64_t pos0, int T,
                                         void* compute_stream) noexcept {
    if (!env().kv_gdn_lookahead_prefetch || ss.qsa_states == nullptr || g.qsa_interval < 2) return;
    // Kick off lookahead prefetch for the stage's first streamed QSA layer right before cudaGraphLaunch,
    // overlapping PCIe H2D transfer on prefetch_stream_ with the 3 leading GDN layers inside the graph.
    const int64_t pos_cell = pos0 + (T > 0 ? (T - 1) : 0);
    for (int64_t l = lb; l < le && l < g.n_layers; ++l) {
        if (!kv_is_qsa_layer(l, g.qsa_interval)) continue;
        const int64_t qi = kv_qsa_ordinal(l, g.qsa_interval);
        if (qi < ss.qsa_ord0 || qi >= ss.qsa_ord0 + ss.qsa_alloc) continue;
        const strata::core::QsaState& st = ss.qsa_states[qi];
        if (st.kv_mode != 1 || !st.host.present()) continue;

        int dev = 0;
#if STRATA_AGX_KV_PREFETCH_HAS_CUDA
        if (cudaGetDevice(&dev) != cudaSuccess) {
            (void) cudaGetLastError();
            dev = 0;
        }
#endif
        auto& reg = global_prefetch_registry();
        reg.register_state_meta(ext.get(), dev, reinterpret_cast<uint64_t>(&st),
                                static_cast<int32_t>(qi),
                                st.shared_kv ? st.shared_kv.get() : nullptr);
        KvLookaheadPrefetcher* pf = reg.get_or_create(dev);
        if (pf == nullptr) return;
        const KvHostBlockSource src = build_host_source_from_qsa_state(
            st, g, static_cast<int32_t>(qi), pos_cell);
        (void) pf->kick_prefetch(src, compute_stream);
        break;  // Kick the leading upcoming QSA layer; subsequent QSA layers trigger at L-3.
    }
}

void verifier_kv_lookahead_on_batch_agx(const ExtPtr<VerifierExt>& ext,
                                        const strata::core::ModelGeometry& g,
                                        strata::core::SessionState* const* slots, int n_slots,
                                        const int* rows, int S, const int64_t* pos,
                                        int64_t lb, int64_t le, void* compute_stream) noexcept {
    if (!env().kv_gdn_lookahead_prefetch || slots == nullptr || rows == nullptr || pos == nullptr ||
        S <= 0 || g.qsa_interval < 2) {
        return;
    }
    // Kick unique active slots' leading streamed QSA layer before batch cudaGraphLaunch.
    std::unordered_set<int> kicked_slots;
    kicked_slots.reserve(static_cast<size_t>(S) * 2u);
    for (int t = 0; t < S; ++t) {
        const int sid = rows[t];
        if (sid < 0 || sid >= n_slots || slots[sid] == nullptr) continue;
        if (!kicked_slots.insert(sid).second) continue;
        verifier_kv_lookahead_on_window_agx(ext, g, *slots[sid], lb, le, pos[t], 1, compute_stream);
    }
}

void kv_lookahead_release_verifier_agx(const void* verifier_key) noexcept {
    if (verifier_key == nullptr) return;
    global_prefetch_registry().shutdown_device_if_unreferenced(verifier_key);
}

void kv_lookahead_shutdown_global_agx() noexcept {
    global_prefetch_registry().shutdown_all();
}

}  // namespace strata::agx
