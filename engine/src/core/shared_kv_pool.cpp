// src/core/shared_kv_pool.cpp - Opt-in Shared Paged KV Pool, Co-Paged idx_pooled, CoW, and Tier-0 H_k Index.
#include "strata/core/shared_kv_pool.hpp"

#include "strata/core/device.hpp"
#include "strata/core/layer.hpp"
#ifdef STRATA_Q4_OPT
#include "strata/core/on_device.hpp"
#include "strata/core/q4_opt.hpp"
#include "strata/kernels/batch_meta.hpp"
#include "strata/kernels/verify_kernels.hpp"
#endif
#include "strata/core/session.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::core {
namespace {

uint64_t align256(uint64_t n) { return (n + 255ull) & ~255ull; }

struct ScopedDevice {
#ifdef STRATA_Q4_OPT
    OnDevice on;
    explicit ScopedDevice(int dev) : on(dev) {}
#else
    int prev = 0;
    bool switched = false;
    explicit ScopedDevice(int dev) {
        if (cudaGetDevice(&prev) == cudaSuccess && prev != dev) {
            if (cudaSetDevice(dev) == cudaSuccess) switched = true;
        }
    }
    ~ScopedDevice() {
        if (switched) (void) cudaSetDevice(prev);
    }
#endif
};

bool env_flag_set(const char* name, bool& val) {
    const char* e = std::getenv(name);
    if (e == nullptr || e[0] == '\0') return false;
    val = (e[0] != '0');
    return true;
}

uint64_t gdn_state_bytes_for_stage(const SessionState& s, const ModelGeometry& g) {
    const uint64_t floats_per_layer =
        (uint64_t) g.ssm_state_size * (uint64_t) g.ssm_v_heads * (uint64_t) g.ssm_state_size +
        (uint64_t) g.ssm_conv_channels * (uint64_t) (g.ssm_d_conv - 1);
    return (uint64_t) s.gdn_alloc * floats_per_layer * sizeof(float);
}

uint64_t ple_hist_bytes_for_stage() {
    return (uint64_t) strata::kernels::NG_HIST * (uint64_t) strata::kernels::NG_HC_DIM * sizeof(float);
}

bool copy_physical_page_d2d(SharedKvArena& a, int32_t src_phys, int32_t dst_phys, cudaStream_t cs,
                            std::string& err) {
    for (int64_t l = 0; l < a.n_qsa_layers; ++l) {
        for (int arr = 0; arr < 5; ++arr) {
            const size_t pb = a.array_page_bytes[arr];
            if (pb == 0) continue;
            uint8_t* base = static_cast<uint8_t*>(a.layer_array_ptr(l, arr));
            if (base == nullptr) continue;
            const cudaError_t ce = cudaMemcpyAsync(base + (size_t) dst_phys * pb, base + (size_t) src_phys * pb, pb,
                                                   cudaMemcpyDeviceToDevice, cs);
            if (ce != cudaSuccess) {
                err = std::string("shared_kv_pool: CoW page copy failed: ") + cudaGetErrorString(ce);
                return false;
            }
        }
    }
    return true;
}

bool zero_physical_runs(SharedKvArena& a, const std::vector<SharedKvPhysRun>& runs, cudaStream_t cs,
                        std::string& err) {
    if (runs.empty()) return true;
    for (int64_t l = 0; l < a.n_qsa_layers; ++l) {
        for (int arr = 0; arr < 5; ++arr) {
            const size_t pb = a.array_page_bytes[arr];
            if (pb == 0) continue;
            uint8_t* base = static_cast<uint8_t*>(a.layer_array_ptr(l, arr));
            if (base == nullptr) continue;
            for (const SharedKvPhysRun& r : runs) {
                const cudaError_t ce = cudaMemsetAsync(base + (size_t) r.phys_start * pb, 0,
                                                       (size_t) r.count * pb, cs);
                if (ce != cudaSuccess) {
                    err = std::string("shared_kv_pool: fresh page zero failed: ") + cudaGetErrorString(ce);
                    return false;
                }
            }
        }
    }
    return true;
}

bool zero_physical_page_tail(SharedKvArena& a, int32_t phys, int64_t rem, cudaStream_t cs, std::string& err) {
    const int64_t ps = a.page_size;
    if (phys < 0 || rem <= 0 || rem >= ps) return true;
    const int64_t kh = a.n_head_kv;
    const size_t page_rows = (size_t) kh * (size_t) ps;
    const size_t idx_pb = a.array_page_bytes[kSharedKvIdxPooledArray];
    for (int64_t l = 0; l < a.n_qsa_layers; ++l) {
        for (int arr = 0; arr < a.n_kv_arrays; ++arr) {
            const size_t pb = a.array_page_bytes[arr];
            if (pb == 0 || page_rows == 0) continue;
            const size_t row_bytes = pb / page_rows;
            uint8_t* base = static_cast<uint8_t*>(a.layer_array_ptr(l, arr));
            if (base == nullptr) continue;
            for (int64_t h = 0; h < kh; ++h) {
                const size_t row = (size_t) ((phys * kh + h) * ps + rem);
                const cudaError_t ce = cudaMemsetAsync(base + row * row_bytes, 0,
                                                       (size_t) (ps - rem) * row_bytes, cs);
                if (ce != cudaSuccess) {
                    err = std::string("shared_kv_pool: CoW partial tail zero failed: ") + cudaGetErrorString(ce);
                    return false;
                }
            }
        }
        if (idx_pb > 0) {
            uint8_t* idx_base = static_cast<uint8_t*>(a.layer_array_ptr(l, kSharedKvIdxPooledArray));
            if (idx_base != nullptr) {
                const cudaError_t ce = cudaMemsetAsync(idx_base + (size_t) phys * idx_pb, 0, idx_pb, cs);
                if (ce != cudaSuccess) {
                    err = std::string("shared_kv_pool: CoW partial idx_pooled zero failed: ") + cudaGetErrorString(ce);
                    return false;
                }
            }
        }
    }
    return true;
}

}  // namespace

bool shared_kv_pool_enabled() {
#if defined(STRATA_GPU_METAL)
    // Metal's window and slot copies do not use the shared page table.
    return false;
#else
    static const bool on = [] {
        bool v = false;
        return env_flag_set("STRATA_SHARED_KV_POOL", v) && v;
    }();
#ifdef STRATA_Q4_OPT
    return q4_opt_enabled() && on;
#else
    return on;
#endif
#endif
}

bool prefix_cow_enabled() {
#if defined(STRATA_GPU_METAL)
    return false;
#else
    static const bool on = [] {
        bool v = false;
        if (env_flag_set("STRATA_PREFIX_COW", v)) return v;
        return shared_kv_pool_enabled();
    }();
    return shared_kv_pool_enabled() && on;
#endif
}

int64_t shared_kv_pool_cells_env() {
    static const int64_t n = [] {
        const char* e = std::getenv("STRATA_SHARED_KV_CELLS");
        if (e == nullptr || e[0] == '\0') return (int64_t) 0;
        const long long v = std::atoll(e);
        return v > 0 ? (int64_t) v : (int64_t) 0;
    }();
    return n;
}

SharedKvArena::~SharedKvArena() {
    if (device_buf != nullptr) {
        const ScopedDevice on(device);
        (void) cudaFree(device_buf);
        device_buf = nullptr;
    }
}

SharedKvStats SharedKvArena::stats() {
    std::lock_guard<std::mutex> lk(mu);
    SharedKvStats s;
    s.total_pages = core.total_pages;
    s.used_pages = core.used_pages;
    s.peak_used_pages = core.peak_used_pages;
    s.page_size = core.page_size;
    s.pool_bytes = device_bytes;
    s.bytes_per_page_per_layer = page_bytes_per_layer();
    s.alloc_ops = core.alloc_ops;
    s.free_ops = core.free_ops;
    s.cow_page_copies = core.cow_page_copies;
    s.prefix_share_calls = core.prefix_share_calls;
    s.prefix_shared_pages = core.prefix_shared_pages;
    s.tier0_attach_hits = core.tier0_attach_hits;
    s.tier0_attach_pages = core.tier0_attach_pages;
    s.tier0_attach_misses = core.tier0_attach_misses;
    s.evict_ops = core.evict_ops;
    s.evicted_pages = core.evicted_pages;
    return s;
}

int64_t SharedKvArena::free_pages() {
    std::lock_guard<std::mutex> lk(mu);
    return core.free_pages();
}

void SharedKvArena::note_eviction(int64_t pages_freed) {
    std::lock_guard<std::mutex> lk(mu);
    ++core.evict_ops;
    if (pages_freed > 0) core.evicted_pages += (uint64_t) pages_freed;
}

void* SharedKvArena::layer_array_ptr(int64_t local_layer, int array_idx) const {
    if (local_layer < 0 || local_layer >= (int64_t) layers.size()) return nullptr;
    const SharedKvLayer& ly = layers[(size_t) local_layer];
    if (array_idx == kSharedKvIdxPooledArray) return ly.idx_pooled;
    if (kv_format == strata::kernels::kKvHybrid) {
        if (array_idx == 0) return ly.k_q;
        if (array_idx == 1) return ly.v_q4;
        if (array_idx == 2) return ly.k_scale;
        return nullptr;
    }
    if (kv_format == strata::kernels::kKvQ4) {
        if (array_idx == 0) return ly.k_q4;
        if (array_idx == 1) return ly.v_q4;
        return nullptr;
    }
    if (kv_format == strata::kernels::kKvInt8) {
        if (array_idx == 0) return ly.k_q;
        if (array_idx == 1) return ly.v_q;
        if (array_idx == 2) return ly.k_scale;
        if (array_idx == 3) return ly.v_scale;
        return nullptr;
    }
    if (array_idx == 0) return ly.k_pool;
    if (array_idx == 1) return ly.v_pool;
    return nullptr;
}

size_t SharedKvArena::page_bytes_per_layer() const {
    size_t sum = 0;
    for (int i = 0; i < 5; ++i) sum += array_page_bytes[i];
    return sum;
}

SharedKvBinding::~SharedKvBinding() {
    if (arena && host_page_table != nullptr) {
        shared_kv_release_from(*this, 0, nullptr);
        const ScopedDevice on(arena->device);
        (void) cudaStreamSynchronize(nullptr);
    }
    if (host_page_table != nullptr) {
        if (host_pinned) {
            (void) cudaFreeHost(host_page_table);
        } else {
            delete[] host_page_table;
        }
        host_page_table = nullptr;
    }
}

// SharedKvTier0Index methods are defined inline in shared_kv_pool.hpp under STRATA_Q4_OPT.

std::shared_ptr<SharedKvArena> shared_kv_create_arena(const ModelGeometry& g, int64_t n_qsa_layers, int64_t qsa_ord0,
                                                      int64_t total_cells, int kv_format, bool kv_rot, int device,
                                                      std::string& err) {
    return shared_kv_create_arena(g, n_qsa_layers, qsa_ord0, total_cells, kv_format, kv_rot,
                                  /*idx_pooled_fp16=*/false, device, err);
}

#ifdef STRATA_Q4_OPT
std::shared_ptr<SharedKvArena> shared_kv_create_arena(const ModelGeometry& g, int64_t n_qsa_layers, int64_t qsa_ord0,
                                                      int64_t total_cells, int kv_format, bool kv_rot,
                                                      bool idx_pooled_fp16, int device, std::string& err,
                                                      bool idx_pooled_fp8) {
#else
std::shared_ptr<SharedKvArena> shared_kv_create_arena(const ModelGeometry& g, int64_t n_qsa_layers, int64_t qsa_ord0,
                                                      int64_t total_cells, int kv_format, bool kv_rot,
                                                      bool idx_pooled_fp16, int device, std::string& err) {
#endif
    if (n_qsa_layers <= 0 || total_cells <= 0) {
        err = "shared_kv_pool: invalid layer count or cell capacity";
        return nullptr;
    }
    const strata::kernels::QsaShapes s = qsa_shapes(g);
    const int64_t total_pages = (total_cells + s.page_size - 1) / s.page_size;
    auto arena = std::make_shared<SharedKvArena>();
    arena->device = device;
    arena->kv_format = kv_format;
    arena->kv_rot = kv_rot;
#ifdef STRATA_Q4_OPT
    arena->idx_pooled_fp8 = idx_pooled_fp8;
    arena->idx_pooled_fp16 = idx_pooled_fp8 ? false : idx_pooled_fp16;
#else
    arena->idx_pooled_fp16 = idx_pooled_fp16;
#endif
    arena->n_qsa_layers = n_qsa_layers;
    arena->qsa_ord0 = qsa_ord0;
    arena->total_pages = total_pages;
    arena->page_size = s.page_size;
    arena->n_head_kv = s.n_head_kv;
    arena->head_dim = s.head_dim;
    arena->idx_dim = s.idx_dim;

    const size_t page_rows = (size_t) s.n_head_kv * (size_t) s.page_size;
    const size_t q8_codes = page_rows * (size_t) s.head_dim;
    const size_t q8_scales = page_rows * (size_t) (s.head_dim / strata::kernels::KV_Q8_GROUP) * 2;
    const size_t q4_bytes = page_rows * (size_t) strata::kernels::kv_q4_bytes_per_head((int) s.head_dim);
    const size_t f16_bytes = page_rows * (size_t) s.head_dim * 2;
#ifdef STRATA_Q4_OPT
    const size_t idx_bytes = (size_t) s.idx_dim * (arena->idx_pooled_fp8 ? sizeof(uint8_t)
                                                  : (arena->idx_pooled_fp16 ? sizeof(uint16_t) : sizeof(float)));
#else
    const size_t idx_bytes = (size_t) s.idx_dim * (idx_pooled_fp16 ? sizeof(uint16_t) : sizeof(float));
#endif

    if (kv_format == strata::kernels::kKvHybrid) {
        arena->n_kv_arrays = 3;
        arena->array_page_bytes[0] = q8_codes;
        arena->array_page_bytes[1] = q4_bytes;
        arena->array_page_bytes[2] = q8_scales;
    } else if (kv_format == strata::kernels::kKvQ4) {
        arena->n_kv_arrays = 2;
        arena->array_page_bytes[0] = q4_bytes;
        arena->array_page_bytes[1] = q4_bytes;
    } else if (kv_format == strata::kernels::kKvInt8) {
        arena->n_kv_arrays = 4;
        arena->array_page_bytes[0] = q8_codes;
        arena->array_page_bytes[1] = q8_codes;
        arena->array_page_bytes[2] = q8_scales;
        arena->array_page_bytes[3] = q8_scales;
    } else {
        arena->n_kv_arrays = 2;
        arena->array_page_bytes[0] = f16_bytes;
        arena->array_page_bytes[1] = f16_bytes;
    }
    arena->array_page_bytes[kSharedKvIdxPooledArray] = idx_bytes;

    uint64_t per_layer_bytes = 0;
    for (int a = 0; a < 5; ++a) {
        if (arena->array_page_bytes[a] > 0)
            per_layer_bytes += align256((uint64_t) total_pages * (uint64_t) arena->array_page_bytes[a]);
    }
    const uint64_t total_bytes = per_layer_bytes * (uint64_t) n_qsa_layers;

    const ScopedDevice on(device);
    cudaError_t ce = cudaMalloc(&arena->device_buf, (size_t) total_bytes);
    if (ce != cudaSuccess) {
        err = std::string("shared_kv_pool: cudaMalloc failed (") +
              std::to_string((double) total_bytes / (1024.0 * 1024.0)) + " MiB): " + cudaGetErrorString(ce);
        return nullptr;
    }
    ce = cudaMemset(arena->device_buf, 0, (size_t) total_bytes);
    if (ce != cudaSuccess) {
        err = std::string("shared_kv_pool: cudaMemset failed: ") + cudaGetErrorString(ce);
        return nullptr;
    }
    arena->device_bytes = total_bytes;
    arena->layers.resize((size_t) n_qsa_layers);

    uint8_t* p = static_cast<uint8_t*>(arena->device_buf);
    auto take = [&](uint64_t bytes) -> uint8_t* {
        uint8_t* r = p;
        p += align256(bytes);
        return r;
    };
    for (int64_t l = 0; l < n_qsa_layers; ++l) {
        SharedKvLayer& ly = arena->layers[(size_t) l];
        if (kv_format == strata::kernels::kKvHybrid) {
            ly.k_q = reinterpret_cast<int8_t*>(take((uint64_t) total_pages * q8_codes));
            ly.v_q4 = take((uint64_t) total_pages * q4_bytes);
            ly.k_scale = reinterpret_cast<uint16_t*>(take((uint64_t) total_pages * q8_scales));
        } else if (kv_format == strata::kernels::kKvQ4) {
            ly.k_q4 = take((uint64_t) total_pages * q4_bytes);
            ly.v_q4 = take((uint64_t) total_pages * q4_bytes);
        } else if (kv_format == strata::kernels::kKvInt8) {
            ly.k_q = reinterpret_cast<int8_t*>(take((uint64_t) total_pages * q8_codes));
            ly.v_q = reinterpret_cast<int8_t*>(take((uint64_t) total_pages * q8_codes));
            ly.k_scale = reinterpret_cast<uint16_t*>(take((uint64_t) total_pages * q8_scales));
            ly.v_scale = reinterpret_cast<uint16_t*>(take((uint64_t) total_pages * q8_scales));
        } else {
            ly.k_pool = reinterpret_cast<uint16_t*>(take((uint64_t) total_pages * f16_bytes));
            ly.v_pool = reinterpret_cast<uint16_t*>(take((uint64_t) total_pages * f16_bytes));
        }
        ly.idx_pooled = reinterpret_cast<float*>(take((uint64_t) total_pages * idx_bytes));
    }

    arena->core.init(total_pages, s.page_size);
    return arena;
}

std::shared_ptr<SharedKvBinding> shared_kv_create_binding(const std::shared_ptr<SharedKvArena>& arena,
                                                          int32_t* dev_page_table, int64_t max_pages,
                                                          std::string& err) {
    if (!arena || dev_page_table == nullptr || max_pages <= 0) {
        err = "shared_kv_pool: invalid binding arguments";
        return nullptr;
    }
    auto b = std::make_shared<SharedKvBinding>();
    b->arena = arena;
    b->dev_page_table = dev_page_table;
    b->max_pages = max_pages;
    b->active_pages = 0;
    const size_t bytes = (size_t) max_pages * sizeof(int32_t);
    const ScopedDevice on(arena->device);
    if (cudaHostAlloc(reinterpret_cast<void**>(&b->host_page_table), bytes, cudaHostAllocPortable) == cudaSuccess) {
        b->host_pinned = true;
    } else {
        (void) cudaGetLastError();
        b->host_page_table = new int32_t[(size_t) max_pages];
        b->host_pinned = false;
    }
    for (int64_t i = 0; i < max_pages; ++i) b->host_page_table[i] = -1;
    const cudaError_t ce = cudaMemcpy(b->dev_page_table, b->host_page_table, bytes, cudaMemcpyHostToDevice);
    if (ce != cudaSuccess) {
        err = std::string("shared_kv_pool: init page_table upload failed: ") + cudaGetErrorString(ce);
        return nullptr;
    }
    return b;
}

void shared_kv_release_from(SharedKvBinding& b, int64_t first_logical_page, void* stream) {
    if (!b.arena || b.host_page_table == nullptr) return;
    SharedKvArena& a = *b.arena;
    int64_t old_active = 0;
    {
        std::lock_guard<std::mutex> lk(a.mu);
        old_active = b.active_pages;
        a.core.release_from(b.host_page_table, b.active_pages, first_logical_page);
#ifdef STRATA_Q4_OPT
        const int64_t lo_safe = first_logical_page < 0 ? 0 : first_logical_page;
        if (lo_safe < b.cow_safe_prefix_pages) b.cow_safe_prefix_pages = lo_safe;
        ++b.pt_epoch;
        ++a.prefix_cache_epoch;
#endif
    }
    // Clear released dev_page_table entries to -1 so any out-of-range paged read observes unmapped safely.
    const int64_t lo = first_logical_page < 0 ? 0 : first_logical_page;
    if (b.dev_page_table != nullptr && lo < old_active && lo < b.max_pages) {
        const int64_t hi = std::min<int64_t>(old_active, b.max_pages);
        const ScopedDevice on(a.device);
        (void) cudaMemcpyAsync(b.dev_page_table + lo, b.host_page_table + lo,
                               (size_t) (hi - lo) * sizeof(int32_t), cudaMemcpyHostToDevice,
                               static_cast<cudaStream_t>(stream));
    }
}

void shared_kv_truncate(SessionState& s, int64_t upto_cells, void* stream) {
    if (!s.shared_kv || !s.shared_kv->arena) return;
    const int64_t ps = s.shared_kv->arena->page_size;
    const int64_t keep_pages = upto_cells > 0 ? (upto_cells + ps - 1) / ps : 0;
    shared_kv_release_from(*s.shared_kv, keep_pages, stream);
}

int64_t shared_kv_estimate_write_pages(const SessionState& s, int64_t pos0, int64_t n_tokens) {
    if (!s.shared_kv || !s.shared_kv->arena || n_tokens <= 0) return 0;
    SharedKvBinding& b = *s.shared_kv;
    SharedKvArena& a = *b.arena;
    std::lock_guard<std::mutex> lk(a.mu);
    return a.core.estimate_write_pages(b.host_page_table, b.max_pages, pos0, n_tokens);
}

int64_t shared_kv_exclusive_pages(const SessionState& s) {
    if (!s.shared_kv || !s.shared_kv->arena) return 0;
    SharedKvBinding& b = *s.shared_kv;
    SharedKvArena& a = *b.arena;
    std::lock_guard<std::mutex> lk(a.mu);
    return a.core.exclusive_pages(b.host_page_table, b.active_pages);
}

bool shared_kv_prepare_write(SharedKvBinding& b, int64_t pos0, int64_t n_tokens, void* stream, std::string& err) {
    if (n_tokens <= 0 || !b.arena) return true;
    SharedKvArena& a = *b.arena;
    SharedKvPrepareResult res;
    {
        std::lock_guard<std::mutex> lk(a.mu);
        res = a.core.prepare_write(b.host_page_table, b.max_pages, b.active_pages, pos0, n_tokens, err);
#ifdef STRATA_Q4_OPT
        if (res.ok) {
            const int64_t p0 = pos0 / a.page_size;
            const bool clamped = (p0 < b.cow_safe_prefix_pages);
            if (clamped) b.cow_safe_prefix_pages = p0;
            if (clamped || !res.cow_copies.empty() || res.dirty_hi >= res.dirty_lo || !res.fresh_pages.empty()) {
                ++b.pt_epoch;
                if (clamped || !res.cow_copies.empty()) ++a.prefix_cache_epoch;
            }
        }
#endif
    }
    if (!res.ok) return false;
    if (res.dirty_hi < res.dirty_lo && res.cow_copies.empty() && res.fresh_pages.empty()) return true;

    const ScopedDevice on(a.device);
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (!res.fresh_pages.empty()) {
        std::vector<SharedKvPhysRun> zero_runs;
        shared_kv_coalesce_phys_runs(std::move(res.fresh_pages), zero_runs);
        if (!zero_physical_runs(a, zero_runs, cs, err)) return false;
    }
    for (const SharedKvCowCopy& cc : res.cow_copies) {
        if (!copy_physical_page_d2d(a, cc.src, cc.dst, cs, err)) return false;
        if (cc.zero_tail_from > 0 && cc.zero_tail_from < a.page_size) {
            if (!zero_physical_page_tail(a, cc.dst, cc.zero_tail_from, cs, err)) return false;
        }
    }
    if (res.dirty_hi >= res.dirty_lo) {
        const size_t n_upload = (size_t) (res.dirty_hi - res.dirty_lo + 1);
        const cudaError_t ce = cudaMemcpyAsync(b.dev_page_table + res.dirty_lo, b.host_page_table + res.dirty_lo,
                                               n_upload * sizeof(int32_t), cudaMemcpyHostToDevice, cs);
        if (ce != cudaSuccess) {
            err = std::string("shared_kv_pool: page_table H2D failed: ") + cudaGetErrorString(ce);
            return false;
        }
    }
    return true;
}

bool shared_kv_prepare_write(SessionState& s, int64_t pos0, int64_t n_tokens, void* stream, std::string& err) {
    if (!s.shared_kv) return true;
    return shared_kv_prepare_write(*s.shared_kv, pos0, n_tokens, stream, err);
}

bool shared_kv_share_prefix(SharedKvBinding& from, SharedKvBinding& to, int64_t upto_cells, void* stream,
                            std::string& err) {
    if (!from.arena || !to.arena || from.arena != to.arena) {
        err = "shared_kv_pool: share_prefix requires bindings on the same arena";
        return false;
    }
    if (&from == &to) return true;
    SharedKvArena& a = *from.arena;
    int64_t n_pages = 0;
    int64_t old_to_active = 0;
    {
        std::lock_guard<std::mutex> lk(a.mu);
        old_to_active = to.active_pages;
        if (!a.core.share_prefix(from.host_page_table, from.max_pages, to.host_page_table, to.max_pages,
                                 to.active_pages, upto_cells, n_pages, err))
            return false;
#ifdef STRATA_Q4_OPT
        // Floor to complete pages only: any partial boundary page (upto_cells % page_size != 0)
        // is strictly excluded from cross-slot shared-prefix dedup.
        const int64_t full_pages = upto_cells > 0 ? (upto_cells / a.page_size) : 0;
        to.cow_safe_prefix_pages = full_pages;
        if (full_pages > from.cow_safe_prefix_pages) from.cow_safe_prefix_pages = full_pages;
        ++from.pt_epoch;
        ++to.pt_epoch;
        ++a.prefix_cache_epoch;
#endif
    }
    const int64_t upload_pages = std::max<int64_t>(n_pages, old_to_active);
    if (upload_pages > 0) {
        const ScopedDevice on(a.device);
        const cudaError_t ce = cudaMemcpyAsync(to.dev_page_table, to.host_page_table,
                                               (size_t) std::min<int64_t>(upload_pages, to.max_pages) * sizeof(int32_t),
                                               cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream));
        if (ce != cudaSuccess) {
            err = std::string("shared_kv_pool: share_prefix page_table upload failed: ") + cudaGetErrorString(ce);
            return false;
        }
    }
    return true;
}

bool shared_kv_clone_prefix(SharedKvBinding& from, SharedKvBinding& to, int64_t upto_cells, void* stream,
                            std::string& err) {
    if (!from.arena || !to.arena || from.arena != to.arena) {
        err = "shared_kv_pool: clone_prefix requires bindings on the same arena";
        return false;
    }
    if (&from == &to) return true;
    SharedKvArena& a = *from.arena;
    std::vector<int32_t> src_pages, dst_pages;
    int64_t old_to_active = 0;
    {
        std::lock_guard<std::mutex> lk(a.mu);
        old_to_active = to.active_pages;
        if (!a.core.clone_prefix(from.host_page_table, from.max_pages, to.host_page_table, to.max_pages,
                                 to.active_pages, upto_cells, src_pages, dst_pages, err))
            return false;
#ifdef STRATA_Q4_OPT
        to.cow_safe_prefix_pages = 0;
        ++to.pt_epoch;
        ++a.prefix_cache_epoch;
#endif
    }
    const int64_t n_pages = (int64_t) src_pages.size();
    std::vector<SharedKvCopyRun> runs;
    shared_kv_coalesce_copy_runs(src_pages, dst_pages, runs);

    const ScopedDevice on(a.device);
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    for (int64_t l = 0; l < a.n_qsa_layers; ++l) {
        for (int arr = 0; arr < 5; ++arr) {
            const size_t pb = a.array_page_bytes[arr];
            if (pb == 0) continue;
            uint8_t* base = static_cast<uint8_t*>(a.layer_array_ptr(l, arr));
            if (base == nullptr) continue;
            for (const SharedKvCopyRun& r : runs) {
                const cudaError_t ce = cudaMemcpyAsync(base + (size_t) r.dst_start * pb,
                                                       base + (size_t) r.src_start * pb,
                                                       (size_t) r.count * pb, cudaMemcpyDeviceToDevice, cs);
                if (ce != cudaSuccess) {
                    err = std::string("shared_kv_pool: clone_prefix D2D failed: ") + cudaGetErrorString(ce);
                    return false;
                }
            }
        }
    }
    const int64_t upload_pages = std::max<int64_t>(n_pages, old_to_active);
    if (upload_pages > 0) {
        const cudaError_t ce = cudaMemcpyAsync(to.dev_page_table, to.host_page_table,
                                               (size_t) std::min<int64_t>(upload_pages, to.max_pages) * sizeof(int32_t),
                                               cudaMemcpyHostToDevice, cs);
        if (ce != cudaSuccess) {
            err = std::string("shared_kv_pool: clone_prefix page_table upload failed: ") + cudaGetErrorString(ce);
            return false;
        }
    }
    return true;
}

#ifdef STRATA_Q4_OPT
int32_t shared_kv_exclusive_phys_page(const SharedKvBinding& b, int64_t logical_page) {
    if (!b.arena || b.host_page_table == nullptr || logical_page < 0 || logical_page >= b.max_pages) return -1;
    SharedKvArena& a = *b.arena;
    std::lock_guard<std::mutex> lk(a.mu);
    const int32_t cand = b.host_page_table[logical_page];
    if (cand >= 0 && (size_t) cand < a.core.refcount.size() && a.core.refcount[(size_t) cand] == 1u) {
        return cand;
    }
    return -1;
}

void shared_kv_fill_prefix_dedup_meta(const std::vector<SessionState*>& slots,
                                      const int64_t* row_pos,
                                      strata::kernels::BatchStepMeta& m,
                                      int64_t min_blocks) {
    m.n_prefix_groups = 0;
    for (int t = 0; t < strata::kernels::kBatchMaxRows; ++t) m.row_shared_blocks[t] = 0;
    if (m.n_runs < 2 || slots.empty() || row_pos == nullptr) return;
    if (min_blocks < 1) min_blocks = 1;

    struct RunCand {
        int run_idx = -1;
        int slot = -1;
        SharedKvArena* arena = nullptr;
        const SharedKvBinding* bind = nullptr;
        int32_t p0_phys = -1;
        int64_t b_comm = 0;
    };
    RunCand cands[strata::kernels::kBatchMaxRuns]{};
    int n_cand = 0;
    const int n_runs = std::min<int>(m.n_runs, strata::kernels::kBatchMaxRuns);
    for (int r = 0; r < n_runs; ++r) {
        const int si = m.run_slot[r];
        const int first = m.run_first[r];
        const int ntok = m.run_ntok[r];
        if (si < 0 || si >= (int) slots.size() || slots[(size_t) si] == nullptr || ntok <= 0) continue;
        const SessionState& sx = *slots[(size_t) si];
        if (!sx.shared_kv || !sx.shared_kv->arena || sx.shared_kv->host_page_table == nullptr) continue;
        const SharedKvBinding& b = *sx.shared_kv;
        if (b.active_pages < min_blocks || b.cow_safe_prefix_pages < min_blocks) continue;
        const int64_t b_comm = row_pos[first] / b.arena->page_size;
        if (b_comm < min_blocks) continue;
        const int32_t p0 = b.host_page_table[0];
        if (p0 < 0) continue;
        cands[n_cand++] = {r, si, b.arena.get(), &b, p0, b_comm};
    }
    if (n_cand < 2) return;

    bool used[strata::kernels::kBatchMaxRuns]{};
    int flat_off = 0;
    for (int i = 0; i < n_cand && m.n_prefix_groups < strata::kernels::kBatchMaxRuns; ++i) {
        if (used[i]) continue;
        int grp[strata::kernels::kBatchMaxRuns];
        int g_n = 0;
        grp[g_n++] = i;
        for (int j = i + 1; j < n_cand; ++j) {
            if (!used[j] && cands[j].arena == cands[i].arena && cands[j].p0_phys == cands[i].p0_phys) {
                bool dup_slot = false;
                for (int k = 0; k < g_n; ++k) {
                    if (cands[grp[k]].slot == cands[j].slot) {
                        dup_slot = true;
                        break;
                    }
                }
                if (!dup_slot) grp[g_n++] = j;
            }
        }
        if (g_n < 2) continue;
        for (int k = 0; k < g_n; ++k) used[grp[k]] = true;

        SharedKvArena& arena = *cands[i].arena;
        int64_t shared_blocks = 0;
        {
            std::lock_guard<std::mutex> lk(arena.mu);
            int64_t l_cap = INT64_MAX;
            uint64_t sig = 14695981039346656037ull;
            auto mix = [&](uint64_t v) {
                sig ^= v;
                sig *= 1099511628211ull;
            };
            mix(arena.prefix_cache_epoch);
            mix((uint64_t) g_n);
            for (int k = 0; k < g_n; ++k) {
                const RunCand& rc = cands[grp[k]];
                const int64_t lim = std::min<int64_t>({rc.bind->cow_safe_prefix_pages, rc.bind->active_pages, rc.b_comm});
                if (lim < l_cap) l_cap = lim;
                mix((uint64_t) rc.slot);
                mix(rc.bind->pt_epoch);
                mix((uint64_t) lim);
            }
            if (l_cap >= min_blocks) {
                bool hit = false;
                for (size_t ci = 0; ci < SharedKvArena::kPrefixLenCacheSize; ++ci) {
                    if (arena.prefix_len_cache[ci].sig == sig) {
                        shared_blocks = arena.prefix_len_cache[ci].len;
                        hit = true;
                        break;
                    }
                }
                if (!hit) {
                    const int32_t* leader_pt = cands[grp[0]].bind->host_page_table;
                    const size_t rc_sz = arena.core.refcount.size();
                    const uint32_t min_rc = (uint32_t) g_n;
                    int64_t p = 0;
                    for (; p < l_cap; ++p) {
                        const int32_t phys = leader_pt[p];
                        if (phys < 0 || (size_t) phys >= rc_sz || arena.core.refcount[(size_t) phys] < min_rc) break;
                        bool all_match = true;
                        for (int k = 1; k < g_n; ++k) {
                            if (cands[grp[k]].bind->host_page_table[p] != phys) {
                                all_match = false;
                                break;
                            }
                        }
                        if (!all_match) break;
                    }
                    shared_blocks = p;
                    arena.prefix_len_cache[arena.prefix_len_cache_next] = {sig, shared_blocks};
                    arena.prefix_len_cache_next = (arena.prefix_len_cache_next + 1) % SharedKvArena::kPrefixLenCacheSize;
                }
            }
        }
        if (shared_blocks < min_blocks) continue;

        const int g_idx = m.n_prefix_groups++;
        m.pgrp_leader_slot[g_idx] = cands[grp[0]].slot;
        m.pgrp_shared_blocks[g_idx] = (int32_t) shared_blocks;
        m.pgrp_row_off[g_idx] = flat_off;
        int n_rows_g = 0;
        for (int k = 0; k < g_n; ++k) {
            const int r = cands[grp[k]].run_idx;
            const int first = m.run_first[r];
            const int ntok = m.run_ntok[r];
            for (int t = first; t < first + ntok && flat_off < strata::kernels::kBatchMaxRows; ++t) {
                m.pgrp_rows[flat_off++] = t;
                m.row_shared_blocks[t] = (int32_t) shared_blocks;
                ++n_rows_g;
            }
        }
        m.pgrp_n_rows[g_idx] = n_rows_g;
    }
}
#endif

bool shared_kv_zero_partial_page_tail(const SharedKvBinding& b, int64_t local_layer, int64_t L, void* stream,
                                      std::string& err) {
    if (!b.arena || L < 0) return true;
    SharedKvArena& a = *b.arena;
    const int64_t ps = a.page_size;
    const int64_t rem = L % ps;
    if (rem == 0) return true;
    const int64_t logical_p = L / ps;
    if (logical_p >= b.max_pages) return true;

    int32_t phys = -1;
    {
        std::lock_guard<std::mutex> lk(a.mu);
        const int32_t cand = b.host_page_table[logical_p];
        // Never mutate a page shared with another slot (refcount > 1).
        if (cand >= 0 && (size_t) cand < a.core.refcount.size() && a.core.refcount[(size_t) cand] == 1u) {
            phys = cand;
        }
    }
    if (phys < 0) return true;

    const ScopedDevice on(a.device);
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const int64_t kh = a.n_head_kv;
    const size_t page_rows = (size_t) kh * (size_t) ps;
    for (int arr = 0; arr < a.n_kv_arrays; ++arr) {
        const size_t pb = a.array_page_bytes[arr];
        if (pb == 0 || page_rows == 0) continue;
        const size_t row_bytes = pb / page_rows;
        uint8_t* base = static_cast<uint8_t*>(a.layer_array_ptr(local_layer, arr));
        if (base == nullptr) continue;
        for (int64_t h = 0; h < kh; ++h) {
            const size_t row = (size_t) ((phys * kh + h) * ps + rem);
            const cudaError_t ce = cudaMemsetAsync(base + row * row_bytes, 0,
                                                   (size_t) (ps - rem) * row_bytes, cs);
            if (ce != cudaSuccess) {
                err = std::string("shared_kv_pool: partial tail zero failed: ") + cudaGetErrorString(ce);
                return false;
            }
        }
    }
    // Clear incomplete block's co-paged idx_pooled row on exclusively owned page.
    const size_t idx_pb = a.array_page_bytes[kSharedKvIdxPooledArray];
    if (idx_pb > 0) {
        uint8_t* idx_base = static_cast<uint8_t*>(a.layer_array_ptr(local_layer, kSharedKvIdxPooledArray));
        if (idx_base != nullptr) {
            const cudaError_t ce = cudaMemsetAsync(idx_base + (size_t) phys * idx_pb, 0, idx_pb, cs);
            if (ce != cudaSuccess) {
                err = std::string("shared_kv_pool: partial idx_pooled zero failed: ") + cudaGetErrorString(ce);
                return false;
            }
        }
    }
    return true;
}

bool shared_kv_upload_gdn_paced(void* dev_dst, const void* host_src, size_t total_bytes, void* stream,
                                std::string& err, size_t max_slice_bytes) {
    if (total_bytes == 0) return true;
    if (dev_dst == nullptr || host_src == nullptr) {
        err = "shared_kv_pool: null buffer in paced GDN upload";
        return false;
    }
    const size_t slice = max_slice_bytes > 0 ? max_slice_bytes : kSharedKvGdnPacedSliceBytes;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    uint8_t* dst = static_cast<uint8_t*>(dev_dst);
    const uint8_t* src = static_cast<const uint8_t*>(host_src);
    size_t off = 0;
    while (off < total_bytes) {
        const size_t n = std::min<size_t>(slice, total_bytes - off);
        const cudaError_t ce = cudaMemcpyAsync(dst + off, src + off, n, cudaMemcpyHostToDevice, cs);
        if (ce != cudaSuccess) {
            err = std::string("shared_kv_pool: paced GDN H2D failed: ") + cudaGetErrorString(ce);
            return false;
        }
        off += n;
    }
    return true;
}

bool shared_kv_tier0_capture_stage(const SessionState& s, const ModelGeometry& g, int64_t prefix_tokens, int device,
                                   void* stream, SharedKvTier0StageAnchor& out, std::string& err) {
    if (!s.shared_kv || !s.shared_kv->arena || prefix_tokens <= 0) {
        err = "shared_kv_pool: tier0 capture requires active shared_kv binding";
        return false;
    }
    SharedKvBinding& b = *s.shared_kv;
    SharedKvArena& a = *b.arena;
    out = SharedKvTier0StageAnchor{};
    out.device = device;
    out.prefix_tokens = prefix_tokens;
    {
        std::lock_guard<std::mutex> lk(a.mu);
        if (!a.core.snapshot_pages(b.host_page_table, b.max_pages, prefix_tokens,
                                   out.phys_pages, out.page_gens, err)) {
            return false;
        }
    }

    const ScopedDevice on(device);
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const uint64_t gdn_bytes = gdn_state_bytes_for_stage(s, g);
    if (gdn_bytes > 0 && s.gdn_state != nullptr) {
        out.gdn_state.resize((size_t) gdn_bytes);
#ifdef STRATA_Q4_OPT
        if (s.gdn_alloc > 0 && s.gdn_bf16_parity == nullptr &&
            s.gdn_t2_parity != nullptr && s.gdn_state_alt != nullptr) {
            void* tmp_dev = nullptr;
            const cudaError_t ae = cudaMalloc(&tmp_dev, (size_t) gdn_bytes);
            if (ae != cudaSuccess) {
                err = std::string("shared_kv_pool: tier0 GDN active temp alloc failed: ") + cudaGetErrorString(ae);
                return false;
            }
            const int64_t ssm_elems = (int64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
            const int64_t layer_stride = ssm_elems + (int64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
            strata::kernels::gdn_state_t2_active_copy(
                s.gdn_state, s.gdn_state_alt, s.gdn_t2_parity, static_cast<float*>(tmp_dev),
                s.gdn_alloc, ssm_elems, layer_stride, cs);
            const cudaError_t ke = cudaGetLastError();
            cudaError_t ce = (ke == cudaSuccess)
                ? cudaMemcpyAsync(out.gdn_state.data(), tmp_dev, (size_t) gdn_bytes, cudaMemcpyDeviceToHost, cs)
                : ke;
            if (ce == cudaSuccess) ce = cudaStreamSynchronize(cs);
            (void) cudaFree(tmp_dev);
            if (ce != cudaSuccess) {
                err = std::string("shared_kv_pool: tier0 GDN active D2H failed: ") + cudaGetErrorString(ce);
                return false;
            }
        } else {
            const cudaError_t ce = cudaMemcpyAsync(out.gdn_state.data(), s.gdn_state, (size_t) gdn_bytes,
                                                   cudaMemcpyDeviceToHost, cs);
            if (ce != cudaSuccess) {
                err = std::string("shared_kv_pool: tier0 GDN D2H failed: ") + cudaGetErrorString(ce);
                return false;
            }
        }
#else
        const cudaError_t ce = cudaMemcpyAsync(out.gdn_state.data(), s.gdn_state, (size_t) gdn_bytes,
                                               cudaMemcpyDeviceToHost, cs);
        if (ce != cudaSuccess) {
            err = std::string("shared_kv_pool: tier0 GDN D2H failed: ") + cudaGetErrorString(ce);
            return false;
        }
#endif
    }
    const strata::kernels::QsaShapes qs = qsa_shapes(g);
    const size_t tail_bytes = (size_t) (qs.idx_block - 1) * (size_t) qs.idx_dim * sizeof(float);
    const size_t dead_bytes = (size_t) qs.idx_dim * sizeof(float);
    out.qsa_idx_tail.resize((size_t) s.qsa_alloc);
    out.qsa_idx_dead.resize((size_t) s.qsa_alloc);
    out.qsa_idx_block_pos.resize((size_t) s.qsa_alloc, 0);
    for (int64_t j = 0; j < s.qsa_alloc; ++j) {
        const QsaState& st = s.qsa_states[s.qsa_ord0 + j];
        if (st.idx_tail != nullptr) {
            out.qsa_idx_tail[(size_t) j].resize(tail_bytes);
            const cudaError_t ce = cudaMemcpyAsync(out.qsa_idx_tail[(size_t) j].data(), st.idx_tail, tail_bytes,
                                                   cudaMemcpyDeviceToHost, cs);
            if (ce != cudaSuccess) {
                err = std::string("shared_kv_pool: tier0 idx_tail D2H failed: ") + cudaGetErrorString(ce);
                return false;
            }
        }
        if (st.idx_dead != nullptr) {
            out.qsa_idx_dead[(size_t) j].resize(dead_bytes);
            const cudaError_t ce = cudaMemcpyAsync(out.qsa_idx_dead[(size_t) j].data(), st.idx_dead, dead_bytes,
                                                   cudaMemcpyDeviceToHost, cs);
            if (ce != cudaSuccess) {
                err = std::string("shared_kv_pool: tier0 idx_dead D2H failed: ") + cudaGetErrorString(ce);
                return false;
            }
        }
        if (st.idx_block_pos != nullptr) {
            const cudaError_t ce = cudaMemcpyAsync(&out.qsa_idx_block_pos[(size_t) j], st.idx_block_pos,
                                                   sizeof(int32_t), cudaMemcpyDeviceToHost, cs);
            if (ce != cudaSuccess) {
                err = std::string("shared_kv_pool: tier0 idx_block_pos D2H failed: ") + cudaGetErrorString(ce);
                return false;
            }
        }
    }
    if (s.ple_hist != nullptr) {
        const uint64_t pb = ple_hist_bytes_for_stage();
        out.ple_hist.resize((size_t) pb);
        const cudaError_t ce = cudaMemcpyAsync(out.ple_hist.data(), s.ple_hist, (size_t) pb,
                                               cudaMemcpyDeviceToHost, cs);
        if (ce != cudaSuccess) {
            err = std::string("shared_kv_pool: tier0 ple_hist D2H failed: ") + cudaGetErrorString(ce);
            return false;
        }
    }
    const cudaError_t se = cudaStreamSynchronize(cs);
    if (se != cudaSuccess) {
        err = std::string("shared_kv_pool: tier0 capture sync failed: ") + cudaGetErrorString(se);
        return false;
    }
    return true;
}

#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
SharedKvBasePin::SharedKvBasePin(SharedKvBasePin&& o) noexcept
    : arena(std::move(o.arena)),
      phys_pages(std::move(o.phys_pages)),
      prefix_tokens(o.prefix_tokens),
      device(o.device),
      ready_event(o.ready_event) {
    o.prefix_tokens = 0;
    o.device = -1;
    o.ready_event = nullptr;
}

SharedKvBasePin& SharedKvBasePin::operator=(SharedKvBasePin&& o) noexcept {
    if (this == &o) return *this;
    release();
    arena = std::move(o.arena);
    phys_pages = std::move(o.phys_pages);
    prefix_tokens = o.prefix_tokens;
    device = o.device;
    ready_event = o.ready_event;
    o.prefix_tokens = 0;
    o.device = -1;
    o.ready_event = nullptr;
    return *this;
}

void SharedKvBasePin::release() noexcept {
    if (ready_event != nullptr) {
        if (device >= 0) {
            const ScopedDevice on(device);
            (void) cudaEventDestroy(static_cast<cudaEvent_t>(ready_event));
            (void) cudaGetLastError();
        } else {
            (void) cudaEventDestroy(static_cast<cudaEvent_t>(ready_event));
            (void) cudaGetLastError();
        }
        ready_event = nullptr;
    }
    if (arena != nullptr && !phys_pages.empty()) {
        std::lock_guard<std::mutex> lk(arena->mu);
        arena->core.unpin_pages(phys_pages);
    }
    phys_pages.clear();
    arena.reset();
    prefix_tokens = 0;
    device = -1;
}

bool shared_kv_pin_prefix(const SessionState& s, int64_t prefix_tokens, void* compute_stream,
                          SharedKvBasePin& out, std::string& err) {
    out.release();
    if (!s.shared_kv || !s.shared_kv->arena || prefix_tokens <= 0) {
        err = "shared_kv_pool: pin_prefix requires active shared_kv binding and positive prefix_tokens";
        return false;
    }
    const SharedKvBinding& b = *s.shared_kv;
    std::shared_ptr<SharedKvArena> arena = b.arena;
    std::vector<int32_t> pinned;
    {
        std::lock_guard<std::mutex> lk(arena->mu);
        if (!arena->core.pin_pages(b.host_page_table, b.max_pages, prefix_tokens, pinned, err)) {
            return false;
        }
    }
    out.arena = std::move(arena);
    out.phys_pages = std::move(pinned);
    out.prefix_tokens = prefix_tokens;
    out.device = out.arena->device;

    const ScopedDevice on(out.device);
    cudaEvent_t ev = nullptr;
    cudaError_t ce = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
    if (ce != cudaSuccess) {
        err = std::string("shared_kv_pool: pin_prefix event create failed: ") + cudaGetErrorString(ce);
        out.release();
        return false;
    }
    ce = cudaEventRecord(ev, static_cast<cudaStream_t>(compute_stream));
    if (ce != cudaSuccess) {
        (void) cudaEventDestroy(ev);
        (void) cudaGetLastError();
        err = std::string("shared_kv_pool: pin_prefix event record failed: ") + cudaGetErrorString(ce);
        out.release();
        return false;
    }
    out.ready_event = static_cast<void*>(ev);
    return true;
}

bool shared_kv_save_pinned_layer_array(
    const SharedKvArena& arena, const std::vector<int32_t>& phys_pages, int64_t local_layer,
    int array_idx, int64_t n_pages,
    const std::function<bool(size_t logical_off, const void* dev_src, size_t bytes)>& emit,
    std::string& err) {
    if (array_idx < 0 || array_idx >= 5 || n_pages <= 0) return true;
    if ((int64_t) phys_pages.size() < n_pages) {
        err = "shared_kv_pool: pinned page table shorter than requested n_pages";
        return false;
    }
    const size_t pb = arena.array_page_bytes[array_idx];
    const uint8_t* base = static_cast<const uint8_t*>(arena.layer_array_ptr(local_layer, array_idx));
    if (pb == 0 || base == nullptr) return true;
    std::vector<SharedKvPageRun> runs;
    if (!shared_kv_coalesce_runs(phys_pages.data(), n_pages, runs, err)) return false;
    for (const SharedKvPageRun& r : runs) {
        if (!emit((size_t) r.logical_start * pb, base + (size_t) r.phys_start * pb, (size_t) r.count * pb))
            return false;
    }
    return true;
}
#endif

bool shared_kv_tier0_attach_stage(const SharedKvTier0StageAnchor& anchor, SessionState& dst, const ModelGeometry& g,
                                  void* stream, std::string& err, size_t max_slice_bytes) {
    if (!dst.shared_kv || !dst.shared_kv->arena || anchor.phys_pages.empty()) {
        return false;
    }
    const uint64_t gdn_bytes = gdn_state_bytes_for_stage(dst, g);
    if (gdn_bytes > 0 && (dst.gdn_state == nullptr || anchor.gdn_state.size() != (size_t) gdn_bytes)) {
        err = "shared_kv_pool: tier0 anchor GDN state size mismatch (expected " +
              std::to_string(gdn_bytes) + ", got " + std::to_string(anchor.gdn_state.size()) + ")";
        return false;
    }
    SharedKvBinding& b = *dst.shared_kv;
    SharedKvArena& a = *b.arena;
    int64_t n_pages = 0;
    int64_t old_active = 0;
    {
        std::lock_guard<std::mutex> lk(a.mu);
        old_active = b.active_pages;
        if (!a.core.attach_snapshot_pages(anchor.phys_pages, anchor.page_gens,
                                          b.host_page_table, b.max_pages, b.active_pages, n_pages, err)) {
            return false;
        }
#ifdef STRATA_Q4_OPT
        b.cow_safe_prefix_pages = anchor.prefix_tokens > 0 ? (anchor.prefix_tokens / a.page_size) : 0;
        ++b.pt_epoch;
        ++a.prefix_cache_epoch;
#endif
    }
    const ScopedDevice on(a.device);
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const int64_t upload_pages = std::max<int64_t>(n_pages, old_active);
    if (upload_pages > 0) {
        const cudaError_t ce = cudaMemcpyAsync(b.dev_page_table, b.host_page_table,
                                               (size_t) std::min<int64_t>(upload_pages, b.max_pages) * sizeof(int32_t),
                                               cudaMemcpyHostToDevice, cs);
        if (ce != cudaSuccess) {
            err = std::string("shared_kv_pool: tier0 page_table upload failed: ") + cudaGetErrorString(ce);
            return false;
        }
    }
    // H2D-DMA ONLY the stage's private GDN Anchor Snapshot (paced <= 8 MiB slices) + QSA idx metadata.
    if (gdn_bytes > 0) {
        if (!shared_kv_upload_gdn_paced(dst.gdn_state, anchor.gdn_state.data(), (size_t) gdn_bytes, cs, err,
                                        max_slice_bytes)) {
            return false;
        }
#ifdef STRATA_Q4_OPT
        if (dst.gdn_t2_parity != nullptr && dst.gdn_alloc > 0) {
            const cudaError_t pe = cudaMemsetAsync(dst.gdn_t2_parity, 0,
                                                   (size_t) dst.gdn_alloc * sizeof(int32_t), cs);
            if (pe != cudaSuccess) {
                err = std::string("shared_kv_pool: tier0 GDN parity zero failed: ") + cudaGetErrorString(pe);
                return false;
            }
        }
        dst.gdn_host_cur_buf = 0;
#endif
    }
    for (int64_t j = 0; j < dst.qsa_alloc && (size_t) j < anchor.qsa_idx_tail.size(); ++j) {
        QsaState& st = dst.qsa_states[dst.qsa_ord0 + j];
        if (st.idx_tail != nullptr && !anchor.qsa_idx_tail[(size_t) j].empty()) {
            const cudaError_t ce = cudaMemcpyAsync(st.idx_tail, anchor.qsa_idx_tail[(size_t) j].data(),
                                                   anchor.qsa_idx_tail[(size_t) j].size(), cudaMemcpyHostToDevice, cs);
            if (ce != cudaSuccess) {
                err = std::string("shared_kv_pool: tier0 idx_tail H2D failed: ") + cudaGetErrorString(ce);
                return false;
            }
        }
        if (st.idx_dead != nullptr && (size_t) j < anchor.qsa_idx_dead.size() &&
            !anchor.qsa_idx_dead[(size_t) j].empty()) {
            const cudaError_t ce = cudaMemcpyAsync(st.idx_dead, anchor.qsa_idx_dead[(size_t) j].data(),
                                                   anchor.qsa_idx_dead[(size_t) j].size(), cudaMemcpyHostToDevice, cs);
            if (ce != cudaSuccess) {
                err = std::string("shared_kv_pool: tier0 idx_dead H2D failed: ") + cudaGetErrorString(ce);
                return false;
            }
        }
        if (st.idx_block_pos != nullptr && (size_t) j < anchor.qsa_idx_block_pos.size()) {
            const int32_t bp = anchor.qsa_idx_block_pos[(size_t) j];
            const cudaError_t ce = cudaMemcpyAsync(st.idx_block_pos, &bp, sizeof(int32_t), cudaMemcpyHostToDevice, cs);
            if (ce != cudaSuccess) {
                err = std::string("shared_kv_pool: tier0 idx_block_pos H2D failed: ") + cudaGetErrorString(ce);
                return false;
            }
        }
    }
    if (dst.ple_hist != nullptr && !anchor.ple_hist.empty()) {
        const cudaError_t ce = cudaMemcpyAsync(dst.ple_hist, anchor.ple_hist.data(), anchor.ple_hist.size(),
                                               cudaMemcpyHostToDevice, cs);
        if (ce != cudaSuccess) {
            err = std::string("shared_kv_pool: tier0 ple_hist H2D failed: ") + cudaGetErrorString(ce);
            return false;
        }
    }
    return true;
}

bool shared_kv_save_layer_array(const SharedKvBinding& b, int64_t local_layer, int array_idx, int64_t n_pages,
                                const std::function<bool(size_t logical_off, const void* dev_src, size_t bytes)>& emit,
                                std::string& err) {
    if (!b.arena || array_idx < 0 || array_idx >= 5) return true;
    const SharedKvArena& a = *b.arena;
    const size_t pb = a.array_page_bytes[array_idx];
    const uint8_t* base = static_cast<const uint8_t*>(a.layer_array_ptr(local_layer, array_idx));
    if (pb == 0 || base == nullptr || n_pages <= 0) return true;
    std::vector<SharedKvPageRun> runs;
    if (!shared_kv_coalesce_runs(b.host_page_table, n_pages, runs, err)) return false;
    for (const SharedKvPageRun& r : runs) {
        if (!emit((size_t) r.logical_start * pb, base + (size_t) r.phys_start * pb, (size_t) r.count * pb))
            return false;
    }
    return true;
}

bool shared_kv_restore_layer_array(const SharedKvBinding& b, int64_t local_layer, int array_idx, int64_t n_pages,
                                   const std::function<bool(size_t logical_off, void* dev_dst, size_t bytes)>& fill,
                                   std::string& err) {
    if (!b.arena || array_idx < 0 || array_idx >= 5) return true;
    const SharedKvArena& a = *b.arena;
    const size_t pb = a.array_page_bytes[array_idx];
    uint8_t* base = static_cast<uint8_t*>(a.layer_array_ptr(local_layer, array_idx));
    if (pb == 0 || base == nullptr || n_pages <= 0) return true;
    std::vector<SharedKvPageRun> runs;
    if (!shared_kv_coalesce_runs(b.host_page_table, n_pages, runs, err)) return false;
    for (const SharedKvPageRun& r : runs) {
        if (!fill((size_t) r.logical_start * pb, base + (size_t) r.phys_start * pb, (size_t) r.count * pb))
            return false;
    }
    return true;
}

bool shared_kv_check_vram_headroom(const std::vector<int>& devices, uint64_t min_free_bytes,
                                   int& worst_dev, uint64_t& worst_free_bytes, std::string& err) {
    worst_dev = -1;
    worst_free_bytes = UINT64_MAX;
    for (const int dev : devices) {
        const ScopedDevice on(dev);
        size_t fb = 0, tb = 0;
        const cudaError_t ce = cudaMemGetInfo(&fb, &tb);
        if (ce != cudaSuccess) {
            err = std::string("shared_kv_pool: cudaMemGetInfo failed on CUDA") + std::to_string(dev) + ": " +
                  cudaGetErrorString(ce);
            return false;
        }
        if ((uint64_t) fb < worst_free_bytes) {
            worst_free_bytes = (uint64_t) fb;
            worst_dev = dev;
        }
    }
    if (worst_dev >= 0 && worst_free_bytes < min_free_bytes) {
        err = "shared_kv_pool: post-boot VRAM headroom on CUDA" + std::to_string(worst_dev) + " is " +
              std::to_string(worst_free_bytes >> 20) + " MiB (< " + std::to_string(min_free_bytes >> 20) + " MiB floor)";
        return false;
    }
    return true;
}

}  // namespace strata::core
