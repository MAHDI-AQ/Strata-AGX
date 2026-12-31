// src/agx/core/vision_shm_ipc_agx.cpp - Engine-side zero-copy POSIX shared-memory consumer,
// optional same-GPU `cudaIpcMemHandle_t` fast path (fail-closed across GPUs & under WSL2 /dev/dxg),
// and direct pinned/async H2D + D2D Stage-0 upload path for `GENI`/`BGENI` prompts.

#include "strata/agx/core_hooks.hpp"
#include "strata/agx/vision_shm_ipc.hpp"
#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/on_device.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::agx {

namespace {

inline uint64_t vision_fnv1a(const void* data, size_t n, uint64_t h = 1469598103934665603ull) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ull;
    }
    return h;
}

struct CachedConsumerRing {
    std::shared_ptr<VisionShmRing> ring;
    bool host_pinned = false;
    bool pin_attempted = false;

    ~CachedConsumerRing() {
        int cur_dev = -1;
        if (cudaGetDevice(&cur_dev) == cudaErrorCudartUnloading) return;
        if (host_pinned && ring && ring->raw_base() != nullptr) {
            (void) cudaHostUnregister(ring->raw_base());
            host_pinned = false;
        }
    }
};

class ConsumerRingCache {
public:
    static ConsumerRingCache& instance() {
        static ConsumerRingCache cache;
        return cache;
    }

    std::shared_ptr<CachedConsumerRing> get_or_attach(const std::string& ring_spec,
                                                      bool try_cuda_pin,
                                                      std::string& err) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = rings_.find(ring_spec);
        if (it != rings_.end() && it->second && it->second->ring && it->second->ring->valid()) {
            return it->second;
        }
        auto ring = VisionShmRing::attach(ring_spec, err);
        if (!ring) return nullptr;

        if (rings_.size() >= 8u) {
            // Bound cached mappings; existing active leases keep their own shared_ptr alive until release().
            rings_.clear();
        }
        auto entry = std::make_shared<CachedConsumerRing>();
        entry->ring = std::move(ring);

        if (try_cuda_pin && !vision_cuda_ipc_wsl2_dxg_present()) {
            entry->pin_attempted = true;
            int ndev = 0;
            if (cudaGetDeviceCount(&ndev) == cudaSuccess && ndev > 0) {
                int cur_dev = 0;
                if (cudaGetDevice(&cur_dev) == cudaSuccess && cur_dev >= 0) {
                    if (vision_cuda_ipc_enabled()) {
                        char pci[16] {};
                        if (cudaDeviceGetPCIBusId(pci, sizeof pci, cur_dev) == cudaSuccess && pci[0] != '\0') {
                            auto* hdr = entry->ring->header_mut();
                            if (hdr->consumer_pci_bus_id[0] == '\0') {
                                std::memcpy(hdr->consumer_pci_bus_id, pci, sizeof hdr->consumer_pci_bus_id);
                                hdr->consumer_pci_bus_id[sizeof(hdr->consumer_pci_bus_id) - 1u] = '\0';
                            }
                        }
                    }
                    const cudaError_t pe = cudaHostRegister(
                        entry->ring->raw_base(),
                        static_cast<size_t>(entry->ring->total_bytes()),
                        cudaHostRegisterPortable | cudaHostRegisterReadOnly);
                    if (pe == cudaSuccess) {
                        entry->host_pinned = true;
                    } else {
                        (void) cudaGetLastError();  // clear non-fatal pin error; mmap fallback stays active
                    }
                }
            } else {
                (void) cudaGetLastError();
            }
        }
        rings_[ring_spec] = entry;
        return entry;
    }

    void clear() {
        std::lock_guard<std::mutex> lk(mu_);
        rings_.clear();
    }

private:
    std::mutex mu_;
    std::unordered_map<std::string, std::shared_ptr<CachedConsumerRing>> rings_;
};

struct LeaseUploadTracker {
    std::mutex mu;
    std::vector<std::pair<int, cudaStream_t>> streams;

    void record(int dev, cudaStream_t stream) noexcept {
        try {
            std::lock_guard<std::mutex> lk(mu);
            for (const auto& p : streams) {
                if (p.first == dev && p.second == stream) return;
            }
            streams.emplace_back(dev, stream);
        } catch (...) {
        }
    }

    void sync_all() noexcept {
        std::vector<std::pair<int, cudaStream_t>> pending;
        {
            std::lock_guard<std::mutex> lk(mu);
            pending.swap(streams);
        }
        for (const auto& p : pending) {
            if (p.first >= 0) {
                const strata::core::OnDevice on(p.first);
                (void) cudaStreamSynchronize(p.second);
            } else {
                (void) cudaStreamSynchronize(p.second);
            }
            (void) cudaGetLastError();
        }
    }
};

struct StreamingSlotState {
    std::mutex mu;
    std::atomic<bool> verified{false};
    bool failed = false;
    void* lazy_cuda_ipc_raw = nullptr;
    const float* lazy_cuda_ipc_floats = nullptr;
    int lazy_cuda_ipc_dev = -1;
    bool lazy_cuda_ipc_only = false;
};

struct ActiveSlotRange {
    const float* shm_lo = nullptr;
    const float* shm_hi = nullptr;
    const float* cuda_ipc_base = nullptr;
    int          cuda_ipc_dev = -1;
    bool         host_pinned = false;
    bool         cuda_ipc_only = false;
    bool         streaming_slot = false;
    uint32_t     slot_idx = 0u;
    uint64_t     generation = 0ull;
    int32_t      expected_n_tokens = 0;
    int32_t      expected_nx = 0;
    int32_t      expected_ny = 0;
    int32_t      expected_n_embd = 0;
    std::shared_ptr<CachedConsumerRing> cached_ring;
    std::shared_ptr<StreamingSlotState> stream_state;
    std::shared_ptr<LeaseUploadTracker> upload_tracker;
};

class ActiveLeaseRegistry {
public:
    static ActiveLeaseRegistry& instance() {
        static ActiveLeaseRegistry reg;
        return reg;
    }

    bool has_active() const noexcept {
        return count_.load(std::memory_order_relaxed) != 0u;
    }

    void add(const ActiveSlotRange& r) {
        std::lock_guard<std::mutex> lk(mu_);
        ranges_.push_back(r);
        count_.store(static_cast<uint32_t>(ranges_.size()), std::memory_order_release);
    }

    void remove_batch(const std::vector<const float*>& los) {
        if (los.empty()) return;
        std::lock_guard<std::mutex> lk(mu_);
        for (const float* lo : los) {
            for (size_t i = 0; i < ranges_.size(); ++i) {
                if (ranges_[i].shm_lo == lo) {
                    ranges_[i] = ranges_.back();
                    ranges_.pop_back();
                    break;
                }
            }
        }
        count_.store(static_cast<uint32_t>(ranges_.size()), std::memory_order_release);
    }

    bool lookup(const float* first_row, const float* last_row_end, ActiveSlotRange& out) const noexcept {
        if (!has_active()) return false;
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& r : ranges_) {
            if (first_row >= r.shm_lo && last_row_end <= r.shm_hi) {
                out = r;
                return true;
            }
        }
        return false;
    }

private:
    mutable std::mutex mu_;
    std::vector<ActiveSlotRange> ranges_;
    std::atomic<uint32_t> count_{0u};
};

/// Try to open a same-GPU `cudaIpcMemHandle_t` for a leased slot.
/// Fails closed (returns nullptr with zero error propagation) across devices or under WSL2 `/dev/dxg`.
void* try_open_same_gpu_cuda_ipc(const VisionShmReadView& view, int& out_dev) noexcept {
    out_dev = -1;
    if (!vision_cuda_ipc_enabled()) return nullptr;
    if ((view.slot_flags & kVisionSlotFlagHasCudaIpc) == 0u) return nullptr;
    if (vision_cuda_ipc_wsl2_dxg_present()) return nullptr;
    if (view.cuda_pci_bus_id[0] == '\0') return nullptr;
    if (view.cuda_ipc_pid != 0u && !vision_shm_pid_alive(view.cuda_ipc_pid)) return nullptr;

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) {
        (void) cudaGetLastError();
        return nullptr;
    }
    int cur_dev = -1;
    if (cudaGetDevice(&cur_dev) != cudaSuccess || cur_dev < 0) {
        (void) cudaGetLastError();
        return nullptr;
    }
    char my_pci[16] {};
    if (cudaDeviceGetPCIBusId(my_pci, sizeof my_pci, cur_dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    if (!vision_cuda_ipc_same_gpu_allowed(true, false, view.cuda_pci_bus_id, my_pci)) {
        return nullptr;
    }
    cudaIpcMemHandle_t handle {};
    std::memcpy(&handle, view.cuda_ipc_handle, sizeof handle);
    void* dev_ptr = nullptr;
    const cudaError_t err = cudaIpcOpenMemHandle(&dev_ptr, handle, cudaIpcMemLazyEnablePeerAccess);
    if (err != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    out_dev = cur_dev;
    return dev_ptr;
}

}  // namespace

struct VisionShmRequestLease::Impl {
    struct Item {
        std::shared_ptr<CachedConsumerRing> cached;
        VisionShmReadView view {};
        void* cuda_ipc_base_raw = nullptr;
        const float* cuda_ipc_floats = nullptr;
        int cuda_ipc_dev = -1;
        std::shared_ptr<StreamingSlotState> stream_state;
    };
    std::vector<Item> items;
    std::vector<const float*> registered_los;
    std::shared_ptr<LeaseUploadTracker> upload_tracker = std::make_shared<LeaseUploadTracker>();

    ~Impl() { clear(); }

    void clear() noexcept {
        if (!registered_los.empty()) {
            ActiveLeaseRegistry::instance().remove_batch(registered_los);
            registered_los.clear();
        }
        // Synchronize every Stage-0 stream that launched async D2D (CUDA IPC) or pinned H2D DMA
        // BEFORE closing CUDA IPC handles or releasing SHM ring slots back to the producer.
        if (upload_tracker) {
            upload_tracker->sync_all();
        }
        for (auto& it : items) {
            if (it.stream_state) {
                std::lock_guard<std::mutex> lk(it.stream_state->mu);
                if (it.stream_state->lazy_cuda_ipc_raw != nullptr) {
                    if (it.stream_state->lazy_cuda_ipc_dev >= 0) {
                        const strata::core::OnDevice on(it.stream_state->lazy_cuda_ipc_dev);
                        (void) cudaIpcCloseMemHandle(it.stream_state->lazy_cuda_ipc_raw);
                    } else {
                        (void) cudaIpcCloseMemHandle(it.stream_state->lazy_cuda_ipc_raw);
                    }
                    (void) cudaGetLastError();
                    it.stream_state->lazy_cuda_ipc_raw = nullptr;
                    it.stream_state->lazy_cuda_ipc_floats = nullptr;
                    it.stream_state->lazy_cuda_ipc_dev = -1;
                }
            }
            if (it.cuda_ipc_base_raw != nullptr) {
                if (it.cuda_ipc_dev >= 0) {
                    const strata::core::OnDevice on(it.cuda_ipc_dev);
                    (void) cudaIpcCloseMemHandle(it.cuda_ipc_base_raw);
                } else {
                    (void) cudaIpcCloseMemHandle(it.cuda_ipc_base_raw);
                }
                (void) cudaGetLastError();
                it.cuda_ipc_base_raw = nullptr;
                it.cuda_ipc_floats = nullptr;
                it.cuda_ipc_dev = -1;
            }
            if (it.cached && it.cached->ring) {
                it.cached->ring->release_read(it.view.slot_idx);
            }
        }
        items.clear();
    }
};

VisionShmRequestLease::VisionShmRequestLease() = default;
VisionShmRequestLease::~VisionShmRequestLease() { release(); }
VisionShmRequestLease::VisionShmRequestLease(VisionShmRequestLease&& o) noexcept : impl_(o.impl_) { o.impl_ = nullptr; }
VisionShmRequestLease& VisionShmRequestLease::operator=(VisionShmRequestLease&& o) noexcept {
    if (this != &o) {
        release();
        impl_ = o.impl_;
        o.impl_ = nullptr;
    }
    return *this;
}

void VisionShmRequestLease::release() noexcept {
    if (impl_ != nullptr) {
        impl_->clear();
        delete impl_;
        impl_ = nullptr;
    }
}

size_t VisionShmRequestLease::image_count() const noexcept {
    return impl_ ? impl_->items.size() : 0u;
}

bool VisionShmRequestLease::has_cuda_ipc() const noexcept {
    if (!impl_) return false;
    for (const auto& it : impl_->items) {
        if (it.cuda_ipc_floats != nullptr) return true;
    }
    return false;
}

bool VisionShmRequestLease::has_pinned_shm() const noexcept {
    if (!impl_) return false;
    for (const auto& it : impl_->items) {
        if (it.cached && it.cached->host_pinned) return true;
    }
    return false;
}

bool vision_shm_load_request_agx(VisionShmRequestLease& lease,
                                 const std::string& emb_path,
                                 int64_t n_embd,
                                 const std::vector<int64_t>& ids,
                                 int64_t image_pad_id,
                                 int64_t mrope_cells,
                                 const std::vector<uint64_t>& req_img_keys,
                                 std::vector<int32_t>& mrope_host,
                                 std::vector<const float*>& row_ptr,
                                 std::vector<strata::core::ConversationImageKey>& req_imgs,
                                 std::string& ve) noexcept {
    if (!is_vision_shm_uri(emb_path)) return false;
    if (!vision_shm_ipc_enabled()) return false;

    lease.release();
    ve.clear();

    std::vector<VisionShmSlotUri> refs;
    if (!parse_vision_shm_uri(emb_path, refs, ve)) {
        return true;
    }

    auto* impl = new VisionShmRequestLease::Impl();
    const bool allow_pin = !vision_cuda_ipc_wsl2_dxg_present();
    for (const auto& ref : refs) {
        std::string aerr;
        auto cached = ConsumerRingCache::instance().get_or_attach(ref.ring_spec, allow_pin, aerr);
        if (!cached) {
            ve = aerr;
            break;
        }
        VisionShmReadView view{};
        if (!cached->ring->acquire_read(ref.slot_idx, ref.generation, static_cast<int32_t>(n_embd), view, aerr)) {
            ve = aerr;
            break;
        }
        VisionShmRequestLease::Impl::Item item{};
        item.cached = std::move(cached);
        item.view = view;
        if (view.streaming_pending) {
            item.stream_state = std::make_shared<StreamingSlotState>();
        }
        int ipc_dev = -1;
        void* ipc_raw = view.streaming_pending ? nullptr : try_open_same_gpu_cuda_ipc(view, ipc_dev);
        if (ipc_raw != nullptr) {
            item.cuda_ipc_base_raw = ipc_raw;
            item.cuda_ipc_floats = reinterpret_cast<const float*>(
                static_cast<const uint8_t*>(ipc_raw) + view.cuda_byte_offset);
            item.cuda_ipc_dev = ipc_dev;
        }
        const bool ipc_only = !view.streaming_pending && ((view.slot_flags & kVisionSlotFlagCudaIpcOnly) != 0u);
        impl->items.push_back(std::move(item));
        if (ipc_only && ipc_raw == nullptr) {
            ve = "vision shm CUDA-IPC-only slot requires same-GPU CUDA IPC";
            break;
        }
    }

    if (!ve.empty()) {
        delete impl;
        return true;
    }

    const int64_t n = static_cast<int64_t>(ids.size());
    row_ptr.assign(static_cast<size_t>(n), nullptr);
    auto put = [&](int64_t c, int64_t t, int64_t h, int64_t w) noexcept {
        mrope_host[static_cast<size_t>(c) * 3u]      = static_cast<int32_t>(t);
        mrope_host[static_cast<size_t>(c) * 3u + 1u] = static_cast<int32_t>(h);
        mrope_host[static_cast<size_t>(c) * 3u + 2u] = static_cast<int32_t>(w);
    };

    int64_t p = 0, i = 0;
    size_t k = 0;
    while (ve.empty() && i < n) {
        if (ids[static_cast<size_t>(i)] != image_pad_id) {
            put(i, p, p, p);
            ++p;
            ++i;
            continue;
        }
        if (k >= impl->items.size()) {
            ve = "the prompt has more images than the embeddings descriptor";
            break;
        }
        const auto& im = impl->items[k++].view;
        {
            const int64_t grid[3] = {im.n_tokens, im.nx, im.ny};
            uint64_t h = vision_fnv1a(grid, sizeof grid);
            if (req_img_keys.size() == impl->items.size()) {
                h = vision_fnv1a(&req_img_keys[k - 1u], sizeof(uint64_t), h);
            } else if (im.streaming_pending || (im.slot_flags & kVisionSlotFlagCudaIpcOnly) != 0u) {
                // Never hash unwritten host SHM bytes on a streaming or CUDA-IPC-only slot.
                const uint64_t ipc_meta[4] = {
                    static_cast<uint64_t>(im.slot_idx),
                    im.generation,
                    static_cast<uint64_t>(im.cuda_ipc_pid),
                    im.cuda_byte_offset,
                };
                h = vision_fnv1a(ipc_meta, sizeof ipc_meta, h);
            } else {
                h = vision_fnv1a(im.floats, static_cast<size_t>(im.n_tokens) * static_cast<size_t>(n_embd) * sizeof(float), h);
            }
            req_imgs.push_back({i, h});
        }
        for (int64_t j = 0; j < im.n_tokens && ve.empty(); ++j) {
            if (i + j >= n || ids[static_cast<size_t>(i + j)] != image_pad_id) {
                ve = "image " + std::to_string(k) + " has " + std::to_string(im.n_tokens) +
                     " rows but fewer <|image_pad|> tokens";
            }
        }
        for (int64_t j = 0; j < im.n_tokens && ve.empty(); ++j) {
            const int64_t y = j / im.nx;
            const int64_t x = j % im.nx;
            put(i + j, p, p + y, p + x);
            row_ptr[static_cast<size_t>(i + j)] = im.floats + static_cast<size_t>(j) * static_cast<size_t>(n_embd);
        }
        i += im.n_tokens;
        p += std::max<int64_t>(im.nx, im.ny);
    }
    if (ve.empty() && k != impl->items.size()) {
        ve = "the embeddings descriptor has more images than the prompt";
    }
    if (ve.empty() && n > 0 && ids[static_cast<size_t>(n - 1)] == image_pad_id) {
        ve = "the prompt cannot end in an image";
    }
    for (int64_t c = n; ve.empty() && c < mrope_cells; ++c) {
        put(c, p + (c - n), p + (c - n), p + (c - n));
    }

    if (!ve.empty()) {
        delete impl;
        return true;
    }

    // Register active zero-copy SHM / CUDA-IPC / streaming-pending pointer ranges for Stage-0 direct DMA in prefill.cpp.
    for (const auto& it : impl->items) {
        const size_t n_floats = static_cast<size_t>(it.view.n_tokens) * static_cast<size_t>(it.view.n_embd);
        ActiveSlotRange r{};
        r.shm_lo = it.view.floats;
        r.shm_hi = it.view.floats + n_floats;
        r.cuda_ipc_base = it.cuda_ipc_floats;
        r.cuda_ipc_dev = it.cuda_ipc_dev;
        r.host_pinned = it.cached && it.cached->host_pinned;
        r.cuda_ipc_only = !it.view.streaming_pending && ((it.view.slot_flags & kVisionSlotFlagCudaIpcOnly) != 0u);
        r.streaming_slot = it.view.streaming_pending;
        r.slot_idx = it.view.slot_idx;
        r.generation = it.view.generation;
        r.expected_n_tokens = it.view.n_tokens;
        r.expected_nx = it.view.nx;
        r.expected_ny = it.view.ny;
        r.expected_n_embd = it.view.n_embd;
        r.cached_ring = it.cached;
        r.stream_state = it.stream_state;
        r.upload_tracker = impl->upload_tracker;
        if (r.cuda_ipc_base != nullptr || r.host_pinned || r.streaming_slot) {
            ActiveLeaseRegistry::instance().add(r);
            impl->registered_los.push_back(r.shm_lo);
        }
    }

    lease.impl_ = impl;
    return true;
}

bool vision_shm_zero_copy_out_env_agx() noexcept {
    const char* v = std::getenv("STRATA_VISION_ZERO_COPY_OUT");
    if (v == nullptr || *v == '\0') return false;
    return (v[0] == '1' && v[1] == '\0') || std::strcmp(v, "true") == 0 ||
           std::strcmp(v, "TRUE") == 0 || std::strcmp(v, "on") == 0 || std::strcmp(v, "ON") == 0;
}

template <typename RangeT>
bool vision_shm_range_forbids_host_fallback_agx(const RangeT& r,
                                                bool zc_env,
                                                bool eff_ipc_base_present,
                                                bool eff_ipc_only) noexcept {
    return !vision_pack_host_fallback_allowed_agx(
        /*in_shm_registry=*/true, eff_ipc_only, zc_env, eff_ipc_base_present, r.host_pinned);
}

template <typename RangeT>
bool vision_shm_range_forbids_host_fallback_agx(const RangeT& r, bool zc_env) noexcept {
    bool ipc_base_present = (r.cuda_ipc_base != nullptr);
    bool ipc_only = false;
    if constexpr (requires(const RangeT& x) { x.cuda_ipc_only; }) {
        ipc_only = r.cuda_ipc_only;
    }
    if constexpr (requires(const RangeT& x) { x.streaming_slot; x.stream_state; }) {
        if (r.streaming_slot && r.stream_state) {
            std::lock_guard<std::mutex> lk(r.stream_state->mu);
            if (r.stream_state->lazy_cuda_ipc_floats != nullptr) ipc_base_present = true;
            ipc_only = ipc_only || r.stream_state->lazy_cuda_ipc_only;
        }
    }
    return vision_shm_range_forbids_host_fallback_agx(r, zc_env, ipc_base_present, ipc_only);
}

bool prefill_try_upload_vision_shm_run_agx(float* dst_dev,
                                           const float* const* rows,
                                           int64_t count,
                                           int64_t n_embd,
                                           void* stream,
                                           bool* out_fatal) noexcept {
    if (out_fatal != nullptr) *out_fatal = false;
    if (dst_dev == nullptr || rows == nullptr || count <= 0 || n_embd <= 0) return false;
    if (!ActiveLeaseRegistry::instance().has_active()) return false;

    // Partition rows[0..count-1] into contiguous sub-runs clamped to each slot's
    // [shm_lo, shm_hi) range so adjacent multi-image spans (including CUDA-IPC-only
    // slots with zero separator tokens or mixed IPC/host spans) never fall back to
    // reading unwritten host SHM bytes.
    struct UploadSeg {
        int64_t         seg0 = 0;
        int64_t         seg_count = 0;
        const float*    base = nullptr;
        bool            in_registry = false;
        ActiveSlotRange range{};
    };
    std::vector<UploadSeg> segs;
    bool any_registered = false;
    bool any_ipc_only = false;
    const size_t row_floats = static_cast<size_t>(n_embd);
    for (int64_t seg0 = 0; seg0 < count;) {
        const float* base = rows[seg0];
        if (base == nullptr) return false;
        ActiveSlotRange range{};
        const bool in_reg = ActiveLeaseRegistry::instance().lookup(base, base + row_floats, range);
        int64_t seg1 = seg0 + 1;
        if (in_reg) {
            any_registered = true;
            if (range.cuda_ipc_only) any_ipc_only = true;
            while (seg1 < count &&
                   rows[seg1] == base + static_cast<size_t>(seg1 - seg0) * row_floats &&
                   rows[seg1] + row_floats <= range.shm_hi) {
                ++seg1;
            }
        } else {
            ActiveSlotRange probe{};
            while (seg1 < count &&
                   rows[seg1] == base + static_cast<size_t>(seg1 - seg0) * row_floats &&
                   !ActiveLeaseRegistry::instance().lookup(rows[seg1], rows[seg1] + row_floats, probe)) {
                ++seg1;
            }
        }
        segs.push_back(UploadSeg{seg0, seg1 - seg0, base, in_reg, range});
        seg0 = seg1;
    }
    if (!any_registered) return false;

    auto* cu_stream = static_cast<cudaStream_t>(stream);
    int cur_dev = -1;
    if (cudaGetDevice(&cur_dev) != cudaSuccess) {
        (void) cudaGetLastError();
        cur_dev = -1;
    }

    for (const UploadSeg& s : segs) {
        float* dst_seg = dst_dev + static_cast<size_t>(s.seg0) * row_floats;
        const size_t n_bytes = static_cast<size_t>(s.seg_count) * row_floats * sizeof(float);
        const float* eff_ipc_base = s.range.cuda_ipc_base;
        int eff_ipc_dev = s.range.cuda_ipc_dev;
        bool eff_ipc_only = s.range.cuda_ipc_only;

        // streaming streaming ViT-to-LLM overlap: await READY + verify CRC32 once per in-flight slot before DMA.
        if (s.in_registry && s.range.streaming_slot && s.range.stream_state && s.range.cached_ring &&
            s.range.cached_ring->ring) {
            auto& ss = *s.range.stream_state;
            if (!ss.verified.load(std::memory_order_acquire)) {
                std::lock_guard<std::mutex> lk(ss.mu);
                if (!ss.verified.load(std::memory_order_relaxed)) {
                    if (ss.failed) {
                        if (out_fatal != nullptr) *out_fatal = true;
                        return false;
                    }
                    VisionShmReadView ready_view{};
                    std::string werr;
                    if (!s.range.cached_ring->ring->wait_streaming_slot_ready(
                            s.range.slot_idx, s.range.generation,
                            s.range.expected_n_tokens, s.range.expected_nx,
                            s.range.expected_ny, s.range.expected_n_embd,
                            vision_stream_wait_timeout_ms(), ready_view, werr)) {
                        ss.failed = true;
                        std::fprintf(stderr,
                                     "[strata-agx] vision_shm_ipc: ERROR streaming slot %u failed: %s\n",
                                     s.range.slot_idx, werr.c_str());
                        if (out_fatal != nullptr) *out_fatal = true;
                        return false;
                    }
                    int ipc_dev = -1;
                    void* ipc_raw = try_open_same_gpu_cuda_ipc(ready_view, ipc_dev);
                    if (ipc_raw != nullptr) {
                        ss.lazy_cuda_ipc_raw = ipc_raw;
                        ss.lazy_cuda_ipc_floats = reinterpret_cast<const float*>(
                            static_cast<const uint8_t*>(ipc_raw) + ready_view.cuda_byte_offset);
                        ss.lazy_cuda_ipc_dev = ipc_dev;
                    }
                    ss.lazy_cuda_ipc_only = (ready_view.slot_flags & kVisionSlotFlagCudaIpcOnly) != 0u;
                    if (ss.lazy_cuda_ipc_only && ipc_raw == nullptr) {
                        ss.failed = true;
                        std::fprintf(stderr,
                                     "[strata-agx] vision_shm_ipc: ERROR streaming CUDA-IPC-only slot %u failed IPC open\n",
                                     s.range.slot_idx);
                        if (out_fatal != nullptr) *out_fatal = true;
                        return false;
                    }
                    ss.verified.store(true, std::memory_order_release);
                }
            }
            if (ss.lazy_cuda_ipc_floats != nullptr) {
                eff_ipc_base = ss.lazy_cuda_ipc_floats;
                eff_ipc_dev = ss.lazy_cuda_ipc_dev;
            }
            eff_ipc_only = eff_ipc_only || ss.lazy_cuda_ipc_only;
        }

        bool uploaded = false;
        if (s.in_registry && eff_ipc_base != nullptr) {
            const ptrdiff_t elem_off = s.base - s.range.shm_lo;
            const float* d_src = eff_ipc_base + elem_off;
            if (eff_ipc_dev < 0 || cur_dev == eff_ipc_dev) {
                if (cudaMemcpyAsync(dst_seg, d_src, n_bytes, cudaMemcpyDeviceToDevice, cu_stream) == cudaSuccess) {
                    if (s.range.upload_tracker) s.range.upload_tracker->record(cur_dev, cu_stream);
                    uploaded = true;
                } else {
                    (void) cudaGetLastError();
                }
            } else if (eff_ipc_only && cur_dev >= 0 && eff_ipc_dev >= 0) {
                if (cudaMemcpyPeerAsync(dst_seg, cur_dev, d_src, eff_ipc_dev, n_bytes, cu_stream) == cudaSuccess) {
                    if (s.range.upload_tracker) s.range.upload_tracker->record(cur_dev, cu_stream);
                    uploaded = true;
                } else {
                    (void) cudaGetLastError();
                }
            }
        }
        if (uploaded) continue;
        if (s.in_registry && (eff_ipc_only ||
                              vision_shm_range_forbids_host_fallback_agx(
                                  s.range, vision_shm_zero_copy_out_env_agx(), eff_ipc_base != nullptr, eff_ipc_only))) {
            // Never fall back to unwritten host SHM bytes on a CUDA-IPC-only slot.
            std::fprintf(stderr,
                         "[strata-agx] vision_shm_ipc: ERROR CUDA-IPC-only D2D upload failed (cur_dev=%d, ipc_dev=%d)\n",
                         cur_dev, eff_ipc_dev);
            if (out_fatal != nullptr) *out_fatal = true;
            return false;
        }
        if ((s.in_registry && (s.range.host_pinned || s.range.streaming_slot || any_ipc_only)) ||
            (!s.in_registry && any_ipc_only)) {
            if (cudaMemcpyAsync(dst_seg, s.base, n_bytes, cudaMemcpyHostToDevice, cu_stream) == cudaSuccess) {
                if (s.in_registry && s.range.upload_tracker) s.range.upload_tracker->record(cur_dev, cu_stream);
                continue;
            }
            (void) cudaGetLastError();
        }
        if (out_fatal != nullptr &&
            (any_ipc_only ||
             (s.in_registry && (eff_ipc_only ||
                                vision_shm_range_forbids_host_fallback_agx(
                                    s.range, vision_shm_zero_copy_out_env_agx(), eff_ipc_base != nullptr, eff_ipc_only))))) {
            *out_fatal = true;
        }
        return false;
    }
    return true;
}

void vision_shm_clear_consumer_cache_agx() noexcept {
    ConsumerRingCache::instance().clear();
}

bool prefill_upload_seg_vision_rows_agx(float* dst_dev,
                                        const float* const* seg_embd_rows,
                                        int64_t p0,
                                        int64_t T,
                                        int64_t n_embd,
                                        void* stream,
                                        std::string& err) noexcept {
    if (seg_embd_rows == nullptr || T <= 0) return true;
    if (!env().badmit_vision_pack) {
        err = "prefill: vision pack disabled";
        return false;
    }
    if (dst_dev == nullptr || p0 < 0 || n_embd <= 0) {
        err = "prefill: invalid vision pack embedding target";
        return false;
    }
    auto* cu_stream = static_cast<cudaStream_t>(stream);
    const size_t row_bytes = static_cast<size_t>(n_embd) * sizeof(float);
    for (int64_t t = 0; t < T;) {
        if (seg_embd_rows[p0 + t] == nullptr) {
            ++t;
            continue;
        }
        int64_t t1 = t + 1;
        while (t1 < T && seg_embd_rows[p0 + t1] != nullptr) ++t1;
        bool fatal_shm = false;
        if (!prefill_try_upload_vision_shm_run_agx(
                dst_dev + t * n_embd, seg_embd_rows + p0 + t, t1 - t, n_embd, stream, &fatal_shm)) {
            if (fatal_shm) {
                err = "prefill: vision pack CUDA-IPC-only upload failed";
                return false;
            }
            const bool zc_env = vision_shm_zero_copy_out_env_agx();
            for (int64_t r = t; r < t1; ++r) {
                ActiveSlotRange probe{};
                const bool in_reg = ActiveLeaseRegistry::instance().lookup(
                    seg_embd_rows[p0 + r],
                    seg_embd_rows[p0 + r] + static_cast<size_t>(n_embd),
                    probe);
                if (in_reg && vision_shm_range_forbids_host_fallback_agx(probe, zc_env)) {
                    err = "prefill: vision pack CUDA-IPC-only upload failed";
                    return false;
                }
                if (cudaMemcpyAsync(dst_dev + r * n_embd, seg_embd_rows[p0 + r],
                                    row_bytes, cudaMemcpyHostToDevice, cu_stream) != cudaSuccess) {
                    (void) cudaGetLastError();
                    err = "prefill: vision pack row H2D copy failed";
                    return false;
                }
            }
        }
        t = t1;
    }
    return true;
}

}  // namespace strata::agx
