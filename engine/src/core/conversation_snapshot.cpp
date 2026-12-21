#include "strata/core/conversation_snapshot.hpp"
#ifdef STRATA_Q4_OPT
#include "strata/core/on_device.hpp"
#include "strata/core/q4_opt.hpp"
#include "strata/core/conversation_spill.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#if defined(__linux__)
#include <dlfcn.h>
#endif
namespace strata::core {
int64_t mtp_kv_sink_tokens_env();
int64_t mtp_kv_sink_sanitize_tokens(int64_t raw_sink, int64_t ring_tokens, int64_t page_size);
int64_t mtp_ring_phys_page(int64_t logical_page, int64_t n_slots, int64_t sink_pages);
bool mtp_ring_get_fields(const QsaState& st, int64_t* ring_tokens, int64_t* sink_tokens, int64_t* valid_floor,
                         int64_t* high_water, bool* vram_only, bool* sink_populated);
void mtp_ring_set_restored(const QsaState& st, int64_t upto, int64_t valid_floor, bool sink_populated,
                           int64_t cell_floor);
}  // namespace strata::core
#endif
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_fp8.hpp"
#include "conversation_checked.hpp"
#include "conversation_copy.hpp"
#include "conversation_trace.hpp"
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace strata::core {
namespace {
struct Layout {
    int format;
    int64_t cells, pooled_rows, page_size;
    size_t data, scales, pooled, value_data, value_scales;
};

bool valid_extent(const QsaState& st, int64_t upto, std::string& error) {
    const int64_t page = strata::kernels::qsa_real_shapes().page_size;
    if (upto < 0 || upto > st.max_cells || upto > std::numeric_limits<int64_t>::max() - (page - 1)) {
        error = "conversation snapshot: invalid K/V extent";
        return false;
    }
    return true;
}

bool layout(const QsaState& st, const ModelGeometry& g, int64_t upto, bool index, Layout& l, std::string& error) {
    if (!valid_extent(st, upto, error)) return false;
    if (st.kv_hybrid && (st.kv_mode == 2 || st.kv_q4 || st.kv_int8)) {   // a streamed one reads its host copy
        error = "conversation snapshot: hybrid K8V4 cannot be a ring and needs distinct format flags";
        return false;
    }
    const auto s = strata::kernels::qsa_real_shapes();
    const bool int8_keys = st.kv_int8 || st.kv_hybrid;
    if (g.n_head_kv <= 0 || g.head_dim <= 0 || g.head_dim > INT32_MAX || g.idx_key_dim <= 0 ||
        (st.kv_q4 && g.head_dim % 32) || (int8_keys && !st.kv_q4 && g.head_dim % 64)) {
        error = "conversation snapshot: invalid K/V geometry";
        return false;
    }
    const int64_t cells = ((upto + s.page_size - 1) / s.page_size) * s.page_size;
    const size_t per = st.kv_q4 ? (size_t) strata::kernels::kv_q4_bytes_per_head((int) g.head_dim)
                              : (size_t) g.head_dim * (int8_keys ? 1 : 2);
    // Include the moving spare row, not only completed blocks. The checkpoint
    // restore reconstructs that row when rewinding to an earlier prefix.
    const int64_t pooled = index && upto > 0 ? upto / s.idx_block + 1 : 0;
    // Format 3 identifies snapshot K8V4 only; never pass it to the block movers.  Rotated INT8 K/V (#293,
    // STRATA_KV_ROT=1) is another format too (+16): its bytes mean nothing to a state that does not rotate, so a
    // snapshot or prompt checkpoint taken with the rotation never restores into one without it, nor the reverse.
    // (Q4_0 is always rotated: nothing to tell apart; without the rotation the format is the one it always was.)
    const int rotated = st.kv_rot && !st.kv_q4 && !st.kv_hybrid ? 16 : 0;
#if defined(STRATA_KV_FP8)
    // --kv fp8 (E4M3 bytes in the INT8 layout) is a format of its own (+32): an INT8 state never restores an FP8 image, nor the reverse
    const int fp8 = st.kv_int8 && strata::kernels::kv_fp8_enabled() ? 32 : 0;
#else
    const int fp8 = 0;
#endif
    l = {(st.kv_hybrid ? 3 : qsa_kv_format(st)) + rotated + fp8, cells, pooled, s.page_size, 0, 0, 0, 0, 0};
    using conversation_detail::product;
    if (!product(l.data, {(uint64_t) cells, (uint64_t) g.n_head_kv, per}) ||
        !product(l.scales, {(uint64_t) cells, (uint64_t) g.n_head_kv,
                           int8_keys && !st.kv_q4 ? (uint64_t) (g.head_dim / 64) * 2 : 0}) ||
#ifdef STRATA_Q4_OPT
        !product(l.pooled, {(uint64_t) pooled, (uint64_t) g.idx_key_dim, st.idx_pooled_fp8 ? sizeof(uint8_t) : (st.idx_pooled_fp16 ? sizeof(uint16_t) : sizeof(float))})) {
#else
        !product(l.pooled, {(uint64_t) pooled, (uint64_t) g.idx_key_dim, st.idx_pooled_fp16 ? sizeof(uint16_t) : sizeof(float)})) {
#endif
        error = "conversation snapshot: K/V byte count overflow";
        return false;
    }
    l.value_data = l.data;
    l.value_scales = l.scales;
    if (st.kv_hybrid) {
        if (!product(l.value_data, {(uint64_t) cells, (uint64_t) g.n_head_kv,
                                   (uint64_t) strata::kernels::kv_q4_bytes_per_head((int) g.head_dim)})) {
            error = "conversation snapshot: hybrid V byte count overflow";
            return false;
        }
        l.value_scales = 0;
    }
    return true;
}

std::array<void*, 5> pools(const QsaState& st, bool resident = false) {
    const bool host = st.kv_mode != 0 && !resident && st.host.present();
    if (st.kv_hybrid)
        return {host ? st.host.k_q : st.k_q, host ? st.host.v_q4 : st.v_q4, host ? st.host.k_scale : st.k_scale,
                nullptr, st.idx_pooled};
    if (st.kv_q4)
        return {host ? st.host.k_q4 : st.k_q4, host ? st.host.v_q4 : st.v_q4, nullptr, nullptr, st.idx_pooled};
    if (st.kv_int8)
        return {host ? st.host.k_q : st.k_q, host ? st.host.v_q : st.v_q,
                host ? st.host.k_scale : st.k_scale, host ? st.host.v_scale : st.v_scale, st.idx_pooled};
    return {host ? st.host.k_pool : st.k_pool, host ? st.host.v_pool : st.v_pool, nullptr, nullptr, st.idx_pooled};
}

#ifdef STRATA_Q4_OPT
constexpr int kFormatCompactMtpRing = 64;
constexpr uint64_t kCompactMtpRingMagic = 0x5354524d54505231ull;   // "STRMTPR1"
constexpr uint32_t kCompactMtpRingVersion = 1u;
constexpr uint32_t kCompactMtpRingFlagSinkPopulated = 1u;

struct CompactMtpRingMetaV1 {
    uint64_t magic = kCompactMtpRingMagic;
    uint32_t version = kCompactMtpRingVersion;
    uint32_t flags = 0;
    int64_t upto_cells = 0;
    int64_t valid_floor = 0;
    int64_t sink_tokens = 0;
    int64_t ring_tokens = 0;
    int64_t roll_begin_page = 0;
    int64_t roll_pages = 0;
};
static_assert(sizeof(CompactMtpRingMetaV1) == 64, "CompactMtpRingMetaV1 must be 64 bytes");

inline bool is_vram_only_mtp_ring(const QsaState& st) {
    return st.kv_mode == 2 && !st.host.present();
}

inline bool is_compact_mtp_ring_image(const ConversationKv& image) {
    return (image.format & kFormatCompactMtpRing) != 0;
}

inline void resolve_mtp_ring_params(const QsaState& st, int64_t page_size, int64_t upto,
                                    int64_t& ring_tokens, int64_t& sink_tokens,
                                    int64_t& valid_floor, bool& sink_populated) {
    ring_tokens = st.n_slots * page_size;
    sink_tokens = 0;
    valid_floor = 0;
    sink_populated = (upto > 0);
    if (mtp_ring_get_fields(st, &ring_tokens, &sink_tokens, &valid_floor, nullptr, nullptr, &sink_populated)) {
        if (ring_tokens <= 0) ring_tokens = st.n_slots * page_size;
        return;
    }
    sink_tokens = mtp_kv_sink_sanitize_tokens(mtp_kv_sink_tokens_env(), ring_tokens, page_size);
    const int64_t roll_tokens = ring_tokens - sink_tokens;
    valid_floor = (upto > ring_tokens && roll_tokens > 0) ? (upto - roll_tokens) : 0;
}

inline std::array<size_t, 4> compact_part_page_bytes(const QsaState& st, const ModelGeometry& g, int64_t page_size) {
    const bool int8_keys = st.kv_int8 || st.kv_hybrid;
    const size_t per = st.kv_q4 ? (size_t) strata::kernels::kv_q4_bytes_per_head((int) g.head_dim)
                                : (size_t) g.head_dim * (int8_keys ? 1u : 2u);
    const size_t cell_heads = (size_t) page_size * (size_t) g.n_head_kv;
    const size_t data_pg = cell_heads * per;
    const size_t scale_pg = (int8_keys && !st.kv_q4) ? cell_heads * (size_t) (g.head_dim / 64) * 2u : 0u;
    const size_t v_data_pg = st.kv_hybrid ? cell_heads * (size_t) strata::kernels::kv_q4_bytes_per_head((int) g.head_dim)
                                          : data_pg;
    const size_t v_scale_pg = st.kv_hybrid ? 0u : scale_pg;
    return {data_pg, v_data_pg, scale_pg, v_scale_pg};
}

inline bool encode_compact_meta(ConversationBuffer& pooled_buf, const CompactMtpRingMetaV1& meta) {
    pooled_buf.resize_for_overwrite(sizeof(CompactMtpRingMetaV1));
    const auto* raw = reinterpret_cast<const uint8_t*>(&meta);
    return pooled_buf.visit(0, sizeof(CompactMtpRingMetaV1), [&](uint8_t* p, size_t n, size_t at) {
        std::memcpy(p, raw + at, n);
        return true;
    });
}

inline bool decode_compact_meta(const ConversationBuffer& pooled_buf, CompactMtpRingMetaV1& meta, std::string& error) {
    if (pooled_buf.size() != sizeof(CompactMtpRingMetaV1)) {
        error = "conversation snapshot: invalid compact MTP ring metadata size";
        return false;
    }
    uint8_t raw[sizeof(CompactMtpRingMetaV1)]{};
    if (!pooled_buf.visit(0, sizeof(CompactMtpRingMetaV1), [&](const uint8_t* p, size_t n, size_t at) {
            std::memcpy(raw + at, p, n);
            return true;
        })) {
        error = "conversation snapshot: failed reading compact MTP ring metadata";
        return false;
    }
    std::memcpy(&meta, raw, sizeof(CompactMtpRingMetaV1));
    if (meta.magic != kCompactMtpRingMagic || meta.version != kCompactMtpRingVersion) {
        error = "conversation snapshot: unrecognized compact MTP ring metadata header";
        return false;
    }
    if (meta.upto_cells < 0 || meta.valid_floor < 0 || meta.sink_tokens < 0 || meta.ring_tokens <= 0 ||
        meta.roll_begin_page < 0 || meta.roll_pages < 0) {
        error = "conversation snapshot: invalid compact MTP ring metadata fields";
        return false;
    }
    return true;
}

inline void compute_compact_ring_pages(int64_t upto, int64_t page_size, int64_t n_slots, int64_t sink_pages,
                                       int64_t& total_pages, int64_t& saved_sink_pages,
                                       int64_t& roll_begin_page, int64_t& saved_roll_pages) {
    total_pages = upto > 0 ? ((upto + page_size - 1) / page_size) : 0;
    const int64_t eff_sink = (sink_pages > 0 && sink_pages < n_slots) ? sink_pages : 0;
    saved_sink_pages = std::min<int64_t>(total_pages, eff_sink);
    const int64_t roll_avail = total_pages - saved_sink_pages;
    const int64_t max_roll = n_slots - eff_sink;
    saved_roll_pages = std::min<int64_t>(roll_avail, max_roll);
    roll_begin_page = saved_roll_pages > 0 ? (total_pages - saved_roll_pages) : saved_sink_pages;
}
#endif
bool valid(const QsaState& st, const Layout& l, int64_t upto, std::string& error) {
    if (upto < 0 || upto > st.max_cells || st.n_pages < 0 || l.cells / l.page_size > st.n_pages ||
        st.kv_mode < 0 || st.kv_mode > 2 || st.n_slots <= 0 ||
        (st.kv_mode == 0 && !st.shared_kv && st.n_slots < st.n_pages) ||
        (!st.shared_kv && l.pooled_rows > st.idx_pooled_rows) ||
#ifndef STRATA_Q4_OPT
        (st.kv_mode == 2 && !st.host.present()) ||
#endif
        (st.kv_mode == 1 && !st.host.present() && l.cells / l.page_size > st.n_slots)) {
        error = "conversation snapshot: invalid K/V extent or missing authoritative host pool";
        return false;
    }
    if (st.kv_mode == 1) {
        const auto& m = st.map;
        if (m.n_blocks != st.n_pages || m.n_slots != st.n_slots || !m.page_table || !m.slot_block ||
            !m.slot_stamp || !m.slot_ref || !m.ctl || !m.miss_block || !m.miss_slot) {
            error = "conversation snapshot: invalid streaming map";
            return false;
        }
    }
    if (st.kv_mode == 2 && (!st.page_table ||
        (st.kv_q4 ? !st.k_q4 || !st.v_q4 : st.kv_int8 ? !st.k_q || !st.v_q || !st.k_scale || !st.v_scale
                                                    : !st.k_pool || !st.v_pool))) {
        error = "conversation snapshot: invalid draft ring";
        return false;
    }
    return true;
}

// STRATA_PARK_VRAM_MIB=N (with STRATA_PARK_ASYNC): a park also keeps the whole K/V of its image in VRAM, in a slot
// of its own, while the slots' total stays within N MiB; a restore of that image copies from the slot device to
// device (~1 ms) instead of from the host buffers over PCIe, and needs no wait for the background copy.  A slot is
// released with the image or its K/V layers (their tokens), or all at once under VRAM pressure
// (conversation_park_vram_release_all).  Host thread only; the background copy only reads a slot's bytes, and every
// reuse or free of one comes after a join (conversation_park_async_begin, release_all).
struct VramKvSlot {
    void* p = nullptr;
    size_t cap = 0, used = 0;
    uint64_t tag = 0;   // 0: free (kept for reuse by size)
    int dev = -1;
    struct Part { uint64_t tag; size_t part, offset, bytes; };   // one layer's part (k, v, k_scale, v_scale, pooled)
    std::vector<Part> parts;
};
struct VramKv {
    std::mutex mu;
    std::vector<std::unique_ptr<VramKvSlot>> slots;
    std::atomic<uint64_t> next_tag{1};   // slot and layer tags, never reused
};
VramKv& vram_kv() { static VramKv v; return v; }
size_t park_vram_budget() {
    static const size_t b = [] {
        const char* v = std::getenv("STRATA_PARK_VRAM_MIB");
        const long long mib = v != nullptr ? std::atoll(v) : 0;
        return mib > 0 ? (size_t) mib << 20 : (size_t) 0;
    }();
    return b;
}
bool park_trace() { static const bool on = std::getenv("STRATA_PARK_TRACE") != nullptr; return on; }
void vram_kv_free(VramKvSlot& s) {
    int cur = s.dev;
    (void) cudaGetDevice(&cur);
#ifdef STRATA_Q4_OPT
    if (cur != s.dev) (void) tls_cuda_set_device_force(s.dev);
#else
    if (cur != s.dev) (void) cudaSetDevice(s.dev);
#endif
    (void) cudaFree(s.p);
#ifdef STRATA_Q4_OPT
    if (cur != s.dev) (void) tls_cuda_set_device_force(cur);
#else
    if (cur != s.dev) (void) cudaSetDevice(cur);
#endif
    (void) cudaGetLastError();
    s.p = nullptr; s.cap = 0;
}
void vram_kv_release_locked(VramKvSlot& s) { s.tag = 0; s.used = 0; s.parts.clear(); }   // caller holds vram_kv().mu
void vram_kv_release(VramKvSlot& s) {
    std::lock_guard<std::mutex> lk(vram_kv().mu);
    vram_kv_release_locked(s);
}
// A slot of `need` bytes on `dev`: the best-fitting free one, else (the free ones freed first) a new one, rounded up
// to 64 MiB so a growing conversation's next parks reuse it, while the slots' total stays within the budget and
// 1.5 GB of VRAM stays free beside it.  nullptr, with `why`, otherwise.
VramKvSlot* vram_kv_take(size_t need, int dev, const char*& why) {
    const size_t budget = park_vram_budget();
    if (budget == 0) { why = "off"; return nullptr; }
    VramKv& v = vram_kv();
    std::lock_guard<std::mutex> lk(v.mu);
    VramKvSlot* best = nullptr;
    for (auto& s : v.slots)
        if (s->tag == 0 && s->dev == dev && s->cap >= need && (best == nullptr || s->cap < best->cap)) best = s.get();
    if (best == nullptr) {
        size_t held = 0;
        for (size_t i = 0; i < v.slots.size();) {
            if (v.slots[i]->tag != 0) { held += v.slots[i]->cap; ++i; continue; }
            vram_kv_free(*v.slots[i]);
            v.slots.erase(v.slots.begin() + (std::ptrdiff_t) i);
        }
        const size_t want = (need + ((size_t) 64 << 20) - 1) & ~(((size_t) 64 << 20) - 1);
        if (held > budget || want > budget - held) { why = "budget"; return nullptr; }
        size_t fr = 0, tot = 0;
        if (cudaMemGetInfo(&fr, &tot) != cudaSuccess || fr < want + ((size_t) 3 << 29)) {
            (void) cudaGetLastError();
            why = "vram";
            return nullptr;
        }
        void* p = nullptr;
        if (cudaMalloc(&p, want) != cudaSuccess) { (void) cudaGetLastError(); why = "cudaMalloc"; return nullptr; }
        auto s = std::make_unique<VramKvSlot>();
        s->p = p; s->cap = want; s->dev = dev;
        best = s.get();
        v.slots.push_back(std::move(s));
    }
    best->tag = v.next_tag.fetch_add(1, std::memory_order_relaxed);
    best->used = 0;
    best->parts.clear();
    return best;
}
// The live slot on the current device holding parts under `tag` (nullptr: none, or tag 0)
const VramKvSlot* vram_kv_find(uint64_t tag) {
    if (tag == 0) return nullptr;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return nullptr; }
    VramKv& v = vram_kv();
    std::lock_guard<std::mutex> lk(v.mu);
    for (const auto& s : v.slots) {
        if (s->tag == 0 || s->dev != dev) continue;
        for (const auto& p : s->parts)
            if (p.tag == tag) return s.get();
    }
    return nullptr;
}
// Whether the slot holds, under `tag`, at least sizes[i] bytes of every part i that has any; `at` gets the offsets
bool vram_kv_locate(const VramKvSlot& s, uint64_t tag, const std::array<size_t,5>& sizes, std::array<size_t,5>& at) {
    std::array<bool,5> have{};
    for (const auto& p : s.parts)
        if (p.tag == tag && p.part < at.size() && p.bytes >= sizes[p.part]) { have[p.part] = true; at[p.part] = p.offset; }
    for (size_t i = 0; i < sizes.size(); ++i)
        if (sizes[i] > 0 && !have[i]) return false;
    return true;
}

struct ParkAsync {
    std::mutex mu;
    std::future<cudaError_t> pending;
    struct Item { uint8_t* dst; size_t n, at; };
    std::vector<Item> items;
    uint8_t* stage = nullptr;
    size_t cap = 0, used = 0;
    void* host[2] = {nullptr, nullptr};   // pinned, 4 MiB each
    cudaStream_t stream = nullptr;
    int dev = -1;
    bool active = false;
    VramKvSlot* slot = nullptr;   // STRATA_PARK_VRAM_MIB: the begun park's slot (the stage is not used then)
    uint64_t slot_tag = 0;        // its tag, kept past launch for the image's and its layers' tokens
};
bool park_async_per_dev() {
#if defined(STRATA_GPU_METAL)
    return false;
#else
    return true;
#endif
}
ParkAsync& park_async_slot(int dev) {
    static ParkAsync a[16];
    if (!park_async_per_dev()) return a[0];
    if (dev < 0 || dev >= 16) dev = 0;
    return a[dev];
}
ParkAsync& park_async() {
    if (!park_async_per_dev()) return park_async_slot(0);
#if defined(STRATA_GPU_METAL)
    return park_async_slot(0);
#else
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) dev = 0;
    return park_async_slot(dev);
#endif
}
constexpr size_t kParkPiece = (size_t) 4 << 20;
bool park_async_on() {
#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || defined(STRATA_GPU_METAL)
    return false;
#else
    static const bool on = [] { const char* v = std::getenv("STRATA_PARK_ASYNC"); return v != nullptr && v[0] == '1'; }();
    return on;
#endif
}
std::atomic<uint64_t>& stage_guard_hits_counter() noexcept {
    static std::atomic<uint64_t> c{0};
    return c;
}
void note_stage_guard_hit() noexcept {
    stage_guard_hits_counter().fetch_add(1, std::memory_order_relaxed);
}

#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
bool query_ptr_attrs(const void* p, int& out_dev, cudaMemoryType& out_type,
                     void** out_host_ptr = nullptr) noexcept {
    if (out_host_ptr) *out_host_ptr = nullptr;
    if (p == nullptr) return false;
    cudaPointerAttributes at{};
    if (cudaPointerGetAttributes(&at, p) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    out_dev = at.device;
    out_type = at.type;
    if (out_host_ptr) *out_host_ptr = at.hostPointer;
    return true;
}

int infer_state_device(const QsaState& st, int fallback_dev, const void*& validated_anchor) noexcept {
    validated_anchor = nullptr;
    const void* const primary = st.page_table != nullptr ? static_cast<const void*>(st.page_table)
                                                         : static_cast<const void*>(st.idx_pooled);
    int dev = -1;
    cudaMemoryType ty = cudaMemoryTypeUnregistered;
    if (primary != nullptr && query_ptr_attrs(primary, dev, ty) && ty == cudaMemoryTypeDevice && dev >= 0) {
        validated_anchor = primary;
        return dev;
    }
    const void* const fallbacks[] = {st.k_q4, st.v_q4, st.k_q, st.k_pool, st.step, st.pos_dev};
    for (const void* p : fallbacks) {
        if (query_ptr_attrs(p, dev, ty) && ty == cudaMemoryTypeDevice && dev >= 0) {
            validated_anchor = p;
            return dev;
        }
    }
    return fallback_dev;
}

struct ScopedCudaDevice {
    int prev = -1;
    bool switched = false;
    explicit ScopedCudaDevice(int target_dev, bool count_mismatch = true) noexcept {
        if (target_dev < 0) return;
        int cur = -1;
        if (cudaGetDevice(&cur) != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
        prev = cur;
        if (cur != target_dev) {
#ifdef STRATA_Q4_OPT
            if (tls_cuda_set_device_force(target_dev) == cudaSuccess) {
#else
            if (cudaSetDevice(target_dev) == cudaSuccess) {
#endif
                switched = true;
                if (count_mismatch) note_stage_guard_hit();
            } else {
                (void) cudaGetLastError();
            }
        }
    }
    ~ScopedCudaDevice() {
        if (switched && prev >= 0) {
#ifdef STRATA_Q4_OPT
            if (tls_cuda_set_device_force(prev) != cudaSuccess) (void) cudaGetLastError();
#else
            if (cudaSetDevice(prev) != cudaSuccess) (void) cudaGetLastError();
#endif
        }
    }
    ScopedCudaDevice(const ScopedCudaDevice&) = delete;
    ScopedCudaDevice& operator=(const ScopedCudaDevice&) = delete;
};
#endif

size_t slot_part_capacity_bytes(const QsaState& st, const ModelGeometry& g, const Layout& l, size_t part) noexcept {
    if (st.n_slots <= 0 || l.page_size <= 0 || g.n_head_kv <= 0 || g.head_dim <= 0) return 0;
    const uint64_t slot_cells = (uint64_t) st.n_slots * (uint64_t) l.page_size;
    const bool int8_keys = st.kv_int8 || st.kv_hybrid;
    const uint64_t per = st.kv_q4 ? (uint64_t) strata::kernels::kv_q4_bytes_per_head((int) g.head_dim)
                                  : (uint64_t) g.head_dim * (int8_keys ? 1u : 2u);
    size_t out = 0;
    if (part == 0) {
        return conversation_detail::product(out, {slot_cells, (uint64_t) g.n_head_kv, per}) ? out : 0;
    }
    if (part == 1) {
        const uint64_t v_per = st.kv_hybrid ? (uint64_t) strata::kernels::kv_q4_bytes_per_head((int) g.head_dim) : per;
        return conversation_detail::product(out, {slot_cells, (uint64_t) g.n_head_kv, v_per}) ? out : 0;
    }
    if (part == 2) {
        if (!int8_keys || st.kv_q4) return 0;
        return conversation_detail::product(out, {slot_cells, (uint64_t) g.n_head_kv, (uint64_t) (g.head_dim / 64) * 2u}) ? out : 0;
    }
    if (part == 3) {
        if (!int8_keys || st.kv_q4 || st.kv_hybrid) return 0;
        return conversation_detail::product(out, {slot_cells, (uint64_t) g.n_head_kv, (uint64_t) (g.head_dim / 64) * 2u}) ? out : 0;
    }
    if (part == 4) {
        if (st.idx_pooled_rows <= 0 || g.idx_key_dim <= 0) return 0;
#ifdef STRATA_Q4_OPT
        const uint64_t elem = st.idx_pooled_fp8 ? sizeof(uint8_t) : (st.idx_pooled_fp16 ? sizeof(uint16_t) : sizeof(float));
#else
        const uint64_t elem = st.idx_pooled_fp16 ? sizeof(uint16_t) : sizeof(float);
#endif
        return conversation_detail::product(out, {(uint64_t) st.idx_pooled_rows, (uint64_t) g.idx_key_dim, elem}) ? out : 0;
    }
    return 0;
}

const uint8_t* host_pool_origin(const QsaState& st) noexcept {
    if (st.kv_hybrid) return reinterpret_cast<const uint8_t*>(st.host.k_q);
    if (st.kv_q4) return reinterpret_cast<const uint8_t*>(st.host.k_q4);
    if (st.kv_int8) return reinterpret_cast<const uint8_t*>(st.host.k_q);
    return reinterpret_cast<const uint8_t*>(st.host.k_pool);
}

// Translate a device-mapped host alias (from pools(st)[0..3], carved from st.host_device_base)
// back to its CPU virtual address (st.host_cpu_base + offset).  On WSL2/WDDM (/dev/dxg) with
// cudaHostRegister (and in distinct-alias test fixtures), st.host_device_base != st.host_cpu_base
// and the device alias is not mapped in CPU virtual address space: dereferencing it directly with
// std::memcpy triggers SIGSEGV.  Returns nullptr when st is not host-backed, part >= 4, the CPU
// mapping bounds are unavailable, or [pool_ptr + at, pool_ptr + at + n) falls outside the allocation.
uint8_t* resolve_host_cpu_ptr(const QsaState& st, size_t part, const void* pool_ptr,
                              size_t at, size_t n) noexcept {
    if (part >= 4 || st.kv_mode == 0 || !st.host.present() || pool_ptr == nullptr) return nullptr;
    uint8_t* const cpu_base = st.host_cpu_base != nullptr ? st.host_cpu_base : st.host_base;
    const uint8_t* const dev_base = st.host_device_base != nullptr ? st.host_device_base : host_pool_origin(st);
    const size_t alloc_bytes = st.host_allocation_bytes > 0 ? st.host_allocation_bytes
                                                            : static_cast<size_t>(st.host_bytes);
    if (cpu_base == nullptr || dev_base == nullptr || alloc_bytes == 0) return nullptr;
    const uintptr_t alias = reinterpret_cast<uintptr_t>(pool_ptr);
    const uintptr_t base = reinterpret_cast<uintptr_t>(dev_base);
    if (alias < base) return nullptr;
    const size_t pool_off = static_cast<size_t>(alias - base);
    if (pool_off > alloc_bytes || at > alloc_bytes - pool_off || n > alloc_bytes - pool_off - at) {
        return nullptr;
    }
    return cpu_base + pool_off + at;
}

bool valid_device_source(const QsaState& st, const ModelGeometry& g, const Layout& l,
                         size_t part, const void* p, size_t need_bytes,
                         int caller_dev, int expected_dev, const void* validated_anchor) noexcept {
#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || defined(STRATA_GPU_METAL)
    (void) st; (void) g; (void) l; (void) part; (void) p; (void) need_bytes;
    (void) caller_dev; (void) expected_dev; (void) validated_anchor;
    return false;
#else
    if (p == nullptr || need_bytes == 0) return false;
    // 1. Pure-CPU checks first (zero CUDA runtime lock traffic):
    if (part < 4 && st.kv_mode != 0 && st.host.present()) {
        note_stage_guard_hit();
        return false;
    }
    const size_t logical_cap = slot_part_capacity_bytes(st, g, l, part);
    if (need_bytes > logical_cap) {
        note_stage_guard_hit();
        return false;
    }
    // 2. Warm kv_mode == 0 fast path: when caller_dev == expected_dev, !st.host.present(), and `p` sits
    //    within the same device VA region (<= 4 GiB) as `validated_anchor` from infer_state_device, skip
    //    redundant per-part cudaPointerGetAttributes calls; copy_nonblocking != cudaSuccess catches any
    //    truncated allocation deterministically.
    const uint8_t* bytes_ptr = static_cast<const uint8_t*>(p);
    if (st.kv_mode == 0 && !st.host.present() && caller_dev == expected_dev && validated_anchor != nullptr) {
        const uintptr_t up = reinterpret_cast<uintptr_t>(bytes_ptr);
        const uintptr_t ua = reinterpret_cast<uintptr_t>(validated_anchor);
        const uintptr_t dist = up >= ua ? (up - ua) : (ua - up);
        if (dist <= (4ull << 30)) return true;
    }
    // 3. Single pointer-attribute query for streamed/ring/foreign pointers:
    int dev0 = -1;
    cudaMemoryType ty0 = cudaMemoryTypeUnregistered;
    if (!query_ptr_attrs(bytes_ptr, dev0, ty0) || ty0 != cudaMemoryTypeDevice || dev0 != expected_dev) {
        note_stage_guard_hit();
        return false;
    }
    return true;
#endif
}
// STRATA_PARK_TRACE: where conversation_kv_save's time goes since the park's begin (ms): the pointer-attribute
// queries, the host buffer resizes and the copies (into the stage, or the synchronous ones).  Read by the park trace.
struct KvSaveTrace { double attrs = 0, resize = 0, copy = 0; long resize_faults = 0; };
std::mutex& kv_save_trace_mu() { static std::mutex m; return m; }
KvSaveTrace& kv_save_trace() { static KvSaveTrace t; return t; }
bool park_trace_on() {
    static const bool on = std::getenv("STRATA_PARK_TRACE") != nullptr;
    return on;
}
struct SharedKvPinnedPool {
    static constexpr size_t kSlabBytes = size_t(4) << 20;
    std::mutex mu;
    uint8_t* buf = nullptr;
    bool failed = false;
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    uint8_t* buf2 = nullptr;
    cudaStream_t d2h_stream = nullptr;
    cudaEvent_t ev[2] = {nullptr, nullptr};
    bool dbl_failed = false;
    bool ensure_double(int dev) {
        if (ensure(dev) == nullptr) return false;
        if (buf2 != nullptr && d2h_stream != nullptr && ev[0] != nullptr && ev[1] != nullptr) return true;
        if (dbl_failed) return false;
        ScopedCudaDevice on(dev, false);
        if (buf2 == nullptr &&
            cudaHostAlloc(reinterpret_cast<void**>(&buf2), kSlabBytes, cudaHostAllocPortable) != cudaSuccess) {
            (void) cudaGetLastError();
            buf2 = nullptr;
            dbl_failed = true;
            return false;
        }
        if (d2h_stream == nullptr) {
            int lo = 0, hi = 0;
            cudaError_t se = cudaSuccess;
            if (cudaDeviceGetStreamPriorityRange(&lo, &hi) == cudaSuccess && lo != hi) {
                se = cudaStreamCreateWithPriority(&d2h_stream, cudaStreamNonBlocking, lo);
            } else {
                se = cudaStreamCreateWithFlags(&d2h_stream, cudaStreamNonBlocking);
            }
            if (se != cudaSuccess) {
                (void) cudaGetLastError();
                d2h_stream = nullptr;
                dbl_failed = true;
                return false;
            }
        }
        for (int s = 0; s < 2; ++s) {
            if (ev[s] == nullptr && cudaEventCreateWithFlags(&ev[s], cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                dbl_failed = true;
                return false;
            }
        }
        return true;
    }
#endif
    uint8_t* ensure(int dev) {
        if (buf != nullptr) return buf;
        if (failed) return nullptr;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
        ScopedCudaDevice on(dev, false);
#else
        (void) dev;
#endif
        if (cudaHostAlloc(reinterpret_cast<void**>(&buf), kSlabBytes, cudaHostAllocPortable) != cudaSuccess) {
            (void) cudaGetLastError();
            buf = nullptr;
            failed = true;
        }
        return buf;
    }
};

SharedKvPinnedPool& shared_kv_pinned_pool(int dev) {
    static SharedKvPinnedPool* pools = new SharedKvPinnedPool[16];
    return pools[(dev >= 0 && dev < 16) ? dev : 0];
}

class SharedKvPinnedD2hBatch {
public:
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    explicit SharedKvPinnedD2hBatch(int dev, bool force_double_buf = false) noexcept
        : dev_(dev), want_double_(force_double_buf || strata::core::async_base_save_enabled()) {}
#else
    explicit SharedKvPinnedD2hBatch(int dev) noexcept : dev_(dev) {}
#endif
    ~SharedKvPinnedD2hBatch() {
        if (raw_queued_) (void) conversation_detail::sync_private_stream();
        if (locked_) {
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
            if (use_double_) {
                if (pending_[0] || pending_[1] || !dbl_items_[0].empty() || !dbl_items_[1].empty()) {
                    ScopedCudaDevice on(dev_, false);
                    (void) cudaStreamSynchronize(pool_->d2h_stream);
                    (void) cudaGetLastError();
                }
                pending_[0] = pending_[1] = false;
                dbl_items_[0].clear();
                dbl_items_[1].clear();
                dbl_fill_[0] = dbl_fill_[1] = 0;
            } else
#endif
            if (!items_.empty()) (void) conversation_detail::sync_private_stream();
            pool_->mu.unlock();
            locked_ = false;
        }
    }
    SharedKvPinnedD2hBatch(const SharedKvPinnedD2hBatch&) = delete;
    SharedKvPinnedD2hBatch& operator=(const SharedKvPinnedD2hBatch&) = delete;

#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    /// Order all subsequent D2H copies on this batch's copy stream after `ready_ev` without host sync.
    bool wait_event(void* ready_ev, std::string& error) {
        if (ready_ev == nullptr) return true;
        if (!ensure_locked()) {
            cudaStream_t s = nullptr;
            cudaError_t se = conversation_detail::private_stream(s);
            if (se == cudaSuccess) se = cudaStreamWaitEvent(s, static_cast<cudaEvent_t>(ready_ev), 0);
            if (se != cudaSuccess) {
                error = std::string("conversation snapshot shared_kv wait_event: ") + cudaGetErrorString(se);
                return false;
            }
            return true;
        }
        ScopedCudaDevice on(dev_, false);
        cudaStream_t s = nullptr;
        if (use_double_) {
            s = pool_->d2h_stream;
        } else {
            cudaError_t se = conversation_detail::private_stream(s);
            if (se != cudaSuccess) {
                error = std::string("conversation snapshot shared_kv stream: ") + cudaGetErrorString(se);
                return false;
            }
        }
        const cudaError_t we = cudaStreamWaitEvent(s, static_cast<cudaEvent_t>(ready_ev), 0);
        if (we != cudaSuccess) {
            error = std::string("conversation snapshot shared_kv wait_event: ") + cudaGetErrorString(we);
            return false;
        }
        return true;
    }
#endif

    bool enqueue_d2h(uint8_t* dst_host, const void* src_dev, size_t n, std::string& error) {
        if (n == 0) return true;
        if (dst_host == nullptr || src_dev == nullptr) {
            error = "conversation snapshot: missing shared_kv buffer";
            return false;
        }
        if (conversation_detail::test_copy_fail_at() > 0) {
            const cudaError_t e = conversation_detail::copy_nonblocking(dst_host, src_dev, n, true);
            if (e != cudaSuccess) {
                error = std::string("conversation snapshot shared_kv D2H: ") + cudaGetErrorString(e);
                return false;
            }
            raw_queued_ = true;
            return true;
        }
        if (!ensure_locked()) {
            const cudaError_t e = conversation_detail::copy_nonblocking(dst_host, src_dev, n, true);
            if (e != cudaSuccess) {
                error = std::string("conversation snapshot shared_kv D2H: ") + cudaGetErrorString(e);
                return false;
            }
            raw_queued_ = true;
            return true;
        }
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
        if (use_double_) {
            ScopedCudaDevice on(dev_, false);
            cudaStream_t s = pool_->d2h_stream;
            const auto* src = static_cast<const uint8_t*>(src_dev);
            size_t off = 0;
            while (off < n) {
                if (dbl_fill_[cur_] >= SharedKvPinnedPool::kSlabBytes && !submit_and_swap(error)) return false;
                const size_t piece = std::min(n - off, SharedKvPinnedPool::kSlabBytes - dbl_fill_[cur_]);
                const cudaError_t ce = cudaMemcpyAsync(dbl_bufs_[cur_] + dbl_fill_[cur_], src + off, piece,
                                                       cudaMemcpyDeviceToHost, s);
                if (ce != cudaSuccess) {
                    error = std::string("conversation snapshot shared_kv D2H: ") + cudaGetErrorString(ce);
                    return false;
                }
                dbl_items_[cur_].push_back({dst_host + off, dbl_fill_[cur_], piece});
                dbl_fill_[cur_] += piece;
                off += piece;
            }
            return true;
        }
#endif
        cudaStream_t s = nullptr;
        cudaError_t se = conversation_detail::private_stream(s);
        if (se != cudaSuccess) {
            error = std::string("conversation snapshot shared_kv D2H stream: ") + cudaGetErrorString(se);
            return false;
        }
        const auto* src = static_cast<const uint8_t*>(src_dev);
        size_t off = 0;
        while (off < n) {
            if (fill_ >= SharedKvPinnedPool::kSlabBytes && !flush(error)) return false;
            const size_t piece = std::min(n - off, SharedKvPinnedPool::kSlabBytes - fill_);
            const cudaError_t ce = cudaMemcpyAsync(buf_ + fill_, src + off, piece, cudaMemcpyDeviceToHost, s);
            if (ce != cudaSuccess) {
                error = std::string("conversation snapshot shared_kv D2H: ") + cudaGetErrorString(ce);
                return false;
            }
            items_.push_back({dst_host + off, fill_, piece});
            fill_ += piece;
            off += piece;
        }
        return true;
    }

    bool finish(std::string& error) {
        if (raw_queued_) {
            raw_queued_ = false;
            const cudaError_t e = conversation_detail::sync_private_stream();
            if (e != cudaSuccess) {
                error = std::string("conversation snapshot shared_kv D2H sync: ") + cudaGetErrorString(e);
                return false;
            }
            core::progress_beat();
        }
        if (!locked_) return true;
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
        bool ok = true;
        if (use_double_) {
            ScopedCudaDevice on(dev_, false);
            if (!dbl_items_[cur_].empty()) {
                const cudaError_t re = cudaEventRecord(pool_->ev[cur_], pool_->d2h_stream);
                if (re != cudaSuccess) {
                    error = std::string("conversation snapshot shared_kv D2H event: ") + cudaGetErrorString(re);
                    ok = false;
                } else {
                    pending_[cur_] = true;
                }
            }
            const int other = cur_ ^ 1;
            if (ok && pending_[other]) ok = drain_slot(other, error);
            if (ok && pending_[cur_]) ok = drain_slot(cur_, error);
            if (!ok) {
                (void) cudaStreamSynchronize(pool_->d2h_stream);
                (void) cudaGetLastError();
                pending_[0] = pending_[1] = false;
                dbl_items_[0].clear();
                dbl_items_[1].clear();
                dbl_fill_[0] = dbl_fill_[1] = 0;
            }
        } else {
            ok = flush(error);
        }
#else
        const bool ok = flush(error);
#endif
        pool_->mu.unlock();
        locked_ = false;
        return ok;
    }

private:
    bool ensure_locked() {
        if (locked_) return true;
        if (fallback_) return false;
        pool_ = &shared_kv_pinned_pool(dev_);
        pool_->mu.lock();
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
        if (want_double_ && pool_->ensure_double(dev_)) {
            dbl_bufs_[0] = pool_->buf;
            dbl_bufs_[1] = pool_->buf2;
            buf_ = pool_->buf;
            use_double_ = true;
            locked_ = true;
            return true;
        }
#endif
        buf_ = pool_->ensure(dev_);
        if (buf_ == nullptr) {
            pool_->mu.unlock();
            pool_ = nullptr;
            fallback_ = true;
            return false;
        }
        locked_ = true;
        return true;
    }

#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    bool drain_slot(int slot, std::string& error) {
        if (!pending_[slot]) return true;
        const cudaError_t se = cudaEventSynchronize(pool_->ev[slot]);
        pending_[slot] = false;
        if (se != cudaSuccess) {
            dbl_items_[slot].clear();
            dbl_fill_[slot] = 0;
            error = std::string("conversation snapshot shared_kv D2H sync: ") + cudaGetErrorString(se);
            return false;
        }
        for (const Item& it : dbl_items_[slot]) {
            std::memcpy(it.dst, dbl_bufs_[slot] + it.off, it.len);
        }
        dbl_items_[slot].clear();
        dbl_fill_[slot] = 0;
        core::progress_beat();
        return true;
    }

    bool submit_and_swap(std::string& error) {
        if (!dbl_items_[cur_].empty()) {
            const cudaError_t re = cudaEventRecord(pool_->ev[cur_], pool_->d2h_stream);
            if (re != cudaSuccess) {
                error = std::string("conversation snapshot shared_kv D2H event: ") + cudaGetErrorString(re);
                return false;
            }
            pending_[cur_] = true;
        }
        cur_ ^= 1;
        return drain_slot(cur_, error);
    }
#endif

    bool flush(std::string& error) {
        if (items_.empty()) return true;
        const cudaError_t e = conversation_detail::sync_private_stream();
        if (e != cudaSuccess) {
            items_.clear();
            fill_ = 0;
            error = std::string("conversation snapshot shared_kv D2H sync: ") + cudaGetErrorString(e);
            return false;
        }
        for (const Item& it : items_) {
            std::memcpy(it.dst, buf_ + it.off, it.len);
        }
        items_.clear();
        fill_ = 0;
        core::progress_beat();
        return true;
    }

    struct Item {
        uint8_t* dst;
        size_t off;
        size_t len;
    };
    int dev_ = 0;
    SharedKvPinnedPool* pool_ = nullptr;
    uint8_t* buf_ = nullptr;
    size_t fill_ = 0;
    std::vector<Item> items_;
    bool locked_ = false;
    bool fallback_ = false;
    bool raw_queued_ = false;
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    bool want_double_ = false;
    bool use_double_ = false;
    uint8_t* dbl_bufs_[2] = {nullptr, nullptr};
    size_t dbl_fill_[2] = {0, 0};
    std::vector<Item> dbl_items_[2];
    bool pending_[2] = {false, false};
    int cur_ = 0;
#endif
};

class SharedKvPinnedH2dBatch {
public:
    explicit SharedKvPinnedH2dBatch(int dev, bool external_queued = false) noexcept
        : dev_(dev), external_queued_(external_queued) {}
    ~SharedKvPinnedH2dBatch() {
        if (raw_queued_ || external_queued_ || (locked_ && fill_ > 0)) {
            (void) conversation_detail::sync_private_stream();
        }
        if (locked_) {
            pool_->mu.unlock();
            locked_ = false;
        }
    }
    SharedKvPinnedH2dBatch(const SharedKvPinnedH2dBatch&) = delete;
    SharedKvPinnedH2dBatch& operator=(const SharedKvPinnedH2dBatch&) = delete;

    bool enqueue_h2d(void* dst_dev, const uint8_t* src_host, size_t n, std::string& error) {
        if (n == 0) return true;
        if (dst_dev == nullptr || src_host == nullptr) {
            error = "conversation snapshot: missing shared_kv buffer";
            return false;
        }
        if (conversation_detail::test_copy_fail_at() > 0) {
            const cudaError_t e = conversation_detail::copy_nonblocking(dst_dev, src_host, n, true);
            if (e != cudaSuccess) {
                error = std::string("conversation snapshot shared_kv H2D: ") + cudaGetErrorString(e);
                return false;
            }
            raw_queued_ = true;
            return true;
        }
        if (!ensure_locked()) {
            const cudaError_t e = conversation_detail::copy_nonblocking(dst_dev, src_host, n, true);
            if (e != cudaSuccess) {
                error = std::string("conversation snapshot shared_kv H2D: ") + cudaGetErrorString(e);
                return false;
            }
            raw_queued_ = true;
            return true;
        }
        cudaStream_t s = nullptr;
        cudaError_t se = conversation_detail::private_stream(s);
        if (se != cudaSuccess) {
            error = std::string("conversation snapshot shared_kv H2D stream: ") + cudaGetErrorString(se);
            return false;
        }
        auto* dst = static_cast<uint8_t*>(dst_dev);
        size_t off = 0;
        while (off < n) {
            if (fill_ >= SharedKvPinnedPool::kSlabBytes && !flush(error)) return false;
            const size_t piece = std::min(n - off, SharedKvPinnedPool::kSlabBytes - fill_);
            std::memcpy(buf_ + fill_, src_host + off, piece);
            const cudaError_t ce = cudaMemcpyAsync(dst + off, buf_ + fill_, piece, cudaMemcpyHostToDevice, s);
            if (ce != cudaSuccess) {
                error = std::string("conversation snapshot shared_kv H2D: ") + cudaGetErrorString(ce);
                return false;
            }
            fill_ += piece;
            off += piece;
        }
        return true;
    }

    bool finish(std::string& error) {
        if (raw_queued_) {
            raw_queued_ = false;
            external_queued_ = false;
            const cudaError_t e = conversation_detail::sync_private_stream();
            if (e != cudaSuccess) {
                error = std::string("conversation snapshot shared_kv H2D sync: ") + cudaGetErrorString(e);
                return false;
            }
            core::progress_beat();
        }
        if (locked_) {
            const bool ok = flush(error);
            pool_->mu.unlock();
            locked_ = false;
            if (!ok) return false;
        }
        if (external_queued_) {
            external_queued_ = false;
            const cudaError_t e = conversation_detail::sync_private_stream();
            if (e != cudaSuccess) {
                error = std::string("conversation snapshot shared_kv prep sync: ") + cudaGetErrorString(e);
                return false;
            }
        }
        return true;
    }

private:
    bool ensure_locked() {
        if (locked_) return true;
        if (fallback_) return false;
        pool_ = &shared_kv_pinned_pool(dev_);
        pool_->mu.lock();
        buf_ = pool_->ensure(dev_);
        if (buf_ == nullptr) {
            pool_->mu.unlock();
            pool_ = nullptr;
            fallback_ = true;
            return false;
        }
        locked_ = true;
        return true;
    }

    bool flush(std::string& error) {
        if (fill_ == 0) return true;
        const cudaError_t e = conversation_detail::sync_private_stream();
        fill_ = 0;
        external_queued_ = false;
        if (e != cudaSuccess) {
            error = std::string("conversation snapshot shared_kv H2D sync: ") + cudaGetErrorString(e);
            return false;
        }
        core::progress_beat();
        return true;
    }

    int dev_ = 0;
    SharedKvPinnedPool* pool_ = nullptr;
    uint8_t* buf_ = nullptr;
    size_t fill_ = 0;
    bool locked_ = false;
    bool fallback_ = false;
    bool raw_queued_ = false;
    bool external_queued_ = false;
};

#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
namespace {

struct StreamHydrateCudaPinRegistrar {
    StreamHydrateCudaPinRegistrar() {
        auto& hooks = stream_hydrate_host_pin_hooks();
        hooks.register_portable = [](void* ptr, size_t bytes) -> bool {
            if (!ptr || bytes == 0) return false;
            const cudaError_t ce = cudaHostRegister(ptr, bytes, cudaHostRegisterPortable);
            if (ce != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            return true;
        };
        hooks.unregister = [](void* ptr) {
            if (!ptr) return;
            (void) cudaHostUnregister(ptr);
            (void) cudaGetLastError();
        };
    }
};
static StreamHydrateCudaPinRegistrar g_stream_hydrate_pin_registrar;

// Pure Host-C++ PTX 7.0 page-scatter engine loaded once per GPU via libcuda.so.1 (0 .cu edits, 0 spills).
// Eliminates the 26K per-page cudaMemcpyAsync driver cliff on fragmented SharedKvArena restores.
struct SharedKvBulkScatterEngine {
    using CuResult = int;
    using CuModule = void*;
    using CuFunction = void*;
    using CuStream = void*;
    using CuModuleLoadDataFn = CuResult (*)(CuModule*, const void*);
    using CuModuleGetFunctionFn = CuResult (*)(CuFunction*, CuModule, const char*);
    using CuLaunchKernelFn = CuResult (*)(CuFunction,
                                          unsigned int, unsigned int, unsigned int,
                                          unsigned int, unsigned int, unsigned int,
                                          unsigned int, CuStream, void**, void**);

    struct PerDev {
        std::mutex mu;
        bool attempted = false;
        bool ready = false;
        CuModule mod = nullptr;
        CuFunction fn = nullptr;
    };

    static PerDev& per_dev(int dev) {
        static PerDev* arr = new PerDev[16];
        return arr[(dev >= 0 && dev < 16) ? dev : 0];
    }

    static bool resolve_driver_fns(CuModuleLoadDataFn& load_fn,
                                   CuModuleGetFunctionFn& get_fn,
                                   CuLaunchKernelFn& launch_fn) {
#if defined(__linux__)
        static std::once_flag once;
        static CuModuleLoadDataFn s_load = nullptr;
        static CuModuleGetFunctionFn s_get = nullptr;
        static CuLaunchKernelFn s_launch = nullptr;
        std::call_once(once, [] {
            void* lib = ::dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
            if (!lib) lib = ::dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
            if (!lib) return;
            s_load = reinterpret_cast<CuModuleLoadDataFn>(::dlsym(lib, "cuModuleLoadData"));
            s_get = reinterpret_cast<CuModuleGetFunctionFn>(::dlsym(lib, "cuModuleGetFunction"));
            s_launch = reinterpret_cast<CuLaunchKernelFn>(::dlsym(lib, "cuLaunchKernel"));
        });
        load_fn = s_load;
        get_fn = s_get;
        launch_fn = s_launch;
        return load_fn && get_fn && launch_fn;
#else
        (void) load_fn; (void) get_fn; (void) launch_fn;
        return false;
#endif
    }

    static bool ensure_kernel(int dev, CuFunction& out_fn, CuLaunchKernelFn& out_launch) {
        CuModuleLoadDataFn load_fn = nullptr;
        CuModuleGetFunctionFn get_fn = nullptr;
        if (!resolve_driver_fns(load_fn, get_fn, out_launch)) return false;
        PerDev& d = per_dev(dev);
        std::lock_guard<std::mutex> lk(d.mu);
        if (d.attempted) {
            out_fn = d.fn;
            return d.ready;
        }
        d.attempted = true;
        ScopedCudaDevice on(dev, false);
        // Ensure primary CUDA runtime context is initialized on `dev` before cuModuleLoadData.
        if (cudaFree(nullptr) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        static const char kScatterPtx[] =
            ".version 7.0\n"
            ".target sm_70\n"
            ".address_size 64\n"
            ".visible .entry strata_scatter_kv_pages(\n"
            "    .param .u64 p_src,\n"
            "    .param .u64 p_dst_base,\n"
            "    .param .u64 p_page_table,\n"
            "    .param .u64 p_logical_start,\n"
            "    .param .u32 p_n_pages,\n"
            "    .param .u32 p_page_bytes\n"
            ") {\n"
            "    .reg .pred %p<7>;\n"
            "    .reg .s32 %s<2>;\n"
            "    .reg .u32 %r<12>;\n"
            "    .reg .u64 %rd<16>;\n"
            "    .reg .u32 %v<4>;\n"
            "    mov.u32 %r0, %ctaid.x;\n"
            "    ld.param.u32 %r1, [p_n_pages];\n"
            "    setp.ge.u32 %p0, %r0, %r1;\n"
            "    @%p0 bra DONE;\n"
            "    ld.param.u64 %rd0, [p_page_table];\n"
            "    ld.param.u64 %rd1, [p_logical_start];\n"
            "    cvt.u64.u32 %rd2, %r0;\n"
            "    add.u64 %rd3, %rd1, %rd2;\n"
            "    mul.lo.u64 %rd4, %rd3, 4;\n"
            "    add.u64 %rd5, %rd0, %rd4;\n"
            "    ld.global.s32 %s0, [%rd5];\n"
            "    setp.lt.s32 %p1, %s0, 0;\n"
            "    @%p1 bra DONE;\n"
            "    ld.param.u32 %r3, [p_page_bytes];\n"
            "    ld.param.u64 %rd6, [p_src];\n"
            "    ld.param.u64 %rd7, [p_dst_base];\n"
            "    cvt.u64.u32 %rd8, %r3;\n"
            "    mul.lo.u64 %rd9, %rd2, %rd8;\n"
            "    cvt.u64.s32 %rd10, %s0;\n"
            "    mul.lo.u64 %rd11, %rd10, %rd8;\n"
            "    add.u64 %rd6, %rd6, %rd9;\n"
            "    add.u64 %rd7, %rd7, %rd11;\n"
            "    rem.u32 %r4, %r3, 16;\n"
            "    setp.ne.u32 %p2, %r4, 0;\n"
            "    @%p2 bra BYTE_LOOP_INIT;\n"
            "    rem.u64 %rd12, %rd6, 16;\n"
            "    setp.ne.u64 %p3, %rd12, 0;\n"
            "    @%p3 bra BYTE_LOOP_INIT;\n"
            "    rem.u64 %rd13, %rd7, 16;\n"
            "    setp.ne.u64 %p4, %rd13, 0;\n"
            "    @%p4 bra BYTE_LOOP_INIT;\n"
            "    div.u32 %r5, %r3, 16;\n"
            "    mov.u32 %r6, %tid.x;\n"
            "    mov.u32 %r7, %ntid.x;\n"
            "VEC16_LOOP:\n"
            "    setp.ge.u32 %p5, %r6, %r5;\n"
            "    @%p5 bra DONE;\n"
            "    cvt.u64.u32 %rd12, %r6;\n"
            "    mul.lo.u64 %rd13, %rd12, 16;\n"
            "    add.u64 %rd14, %rd6, %rd13;\n"
            "    add.u64 %rd15, %rd7, %rd13;\n"
            "    ld.global.v4.u32 {%v0, %v1, %v2, %v3}, [%rd14];\n"
            "    st.global.v4.u32 [%rd15], {%v0, %v1, %v2, %v3};\n"
            "    add.u32 %r6, %r6, %r7;\n"
            "    bra VEC16_LOOP;\n"
            "BYTE_LOOP_INIT:\n"
            "    mov.u32 %r6, %tid.x;\n"
            "    mov.u32 %r7, %ntid.x;\n"
            "BYTE_LOOP:\n"
            "    setp.ge.u32 %p6, %r6, %r3;\n"
            "    @%p6 bra DONE;\n"
            "    cvt.u64.u32 %rd12, %r6;\n"
            "    add.u64 %rd14, %rd6, %rd12;\n"
            "    add.u64 %rd15, %rd7, %rd12;\n"
            "    ld.global.u8 %r8, [%rd14];\n"
            "    st.global.u8 [%rd15], %r8;\n"
            "    add.u32 %r6, %r6, %r7;\n"
            "    bra BYTE_LOOP;\n"
            "DONE:\n"
            "    ret;\n"
            "}\n";
        if (load_fn(&d.mod, kScatterPtx) != 0 || d.mod == nullptr) {
            d.mod = nullptr;
            return false;
        }
        if (get_fn(&d.fn, d.mod, "strata_scatter_kv_pages") != 0 || d.fn == nullptr) {
            d.fn = nullptr;
            return false;
        }
        d.ready = true;
        out_fn = d.fn;
        return true;
    }

    static bool launch_scatter(int dev, const void* dev_src, void* dev_dst_base, const int32_t* dev_page_table,
                               int64_t logical_start, uint32_t n_pages, uint32_t page_bytes,
                               cudaStream_t stream, std::string& err) {
        if (n_pages == 0 || page_bytes == 0) return true;
        ScopedCudaDevice on(dev, false);
        CuFunction fn = nullptr;
        CuLaunchKernelFn launch_fn = nullptr;
        if (!ensure_kernel(dev, fn, launch_fn)) {
            err = "shared_kv scatter: PTX kernel unavailable";
            return false;
        }
        uint64_t src_addr = reinterpret_cast<uint64_t>(dev_src);
        uint64_t dst_addr = reinterpret_cast<uint64_t>(dev_dst_base);
        uint64_t pt_addr = reinterpret_cast<uint64_t>(dev_page_table);
        uint64_t lstart = static_cast<uint64_t>(logical_start);
        uint32_t np = n_pages;
        uint32_t pb = page_bytes;
        void* params[6] = {&src_addr, &dst_addr, &pt_addr, &lstart, &np, &pb};
        const unsigned int block_x = (page_bytes >= 1024u) ? 128u : 64u;
        const CuResult cr = launch_fn(fn, np, 1u, 1u, block_x, 1u, 1u, 0u,
                                      reinterpret_cast<CuStream>(stream), params, nullptr);
        if (cr != 0) {
            err = "shared_kv scatter: cuLaunchKernel failed (" + std::to_string(cr) + ")";
            return false;
        }
        return true;
    }
};

/// Bulk-H2D + PTX GPU page-scatter helper for fragmented SharedKvArena (>64 runs) from a ConversationBuffer.
bool restore_shared_kv_array_bulk_scatter(const SharedKvBinding& b, int64_t local_layer, int arr_idx,
                                          int64_t arr_pages, const ConversationBuffer& src_buf,
                                          int arena_dev, std::string& error) {
    if (!b.arena || !b.dev_page_table || arr_pages <= 0) return true;
    const size_t pb = b.arena->array_page_bytes[arr_idx];
    void* dst_base = b.arena->layer_array_ptr(local_layer, arr_idx);
    if (pb == 0 || !dst_base) return true;

    SharedKvBulkScatterEngine::CuFunction fn = nullptr;
    SharedKvBulkScatterEngine::CuLaunchKernelFn lfn = nullptr;
    if (!SharedKvBulkScatterEngine::ensure_kernel(arena_dev, fn, lfn)) return false;

    cudaStream_t ps = nullptr;
    const cudaError_t se = conversation_detail::private_stream(ps);
    if (se != cudaSuccess) {
        error = std::string("conversation snapshot scatter stream: ") + cudaGetErrorString(se);
        return false;
    }

    const size_t total_bytes = static_cast<size_t>(arr_pages) * pb;
    const size_t max_scratch = std::min<size_t>(total_bytes, size_t(16) << 20);
    const size_t batch_pages = std::max<size_t>(1, max_scratch / pb);
    const size_t batch_bytes = batch_pages * pb;

    void* dev_scratch = nullptr;
    if (cudaMalloc(&dev_scratch, batch_bytes) != cudaSuccess || !dev_scratch) {
        (void) cudaGetLastError();
        return false;
    }
    struct DevGuard { void* p; ~DevGuard() { if (p) (void) cudaFree(p); } } dguard{dev_scratch};

    SharedKvPinnedPool& pool = shared_kv_pinned_pool(arena_dev);
    std::lock_guard<std::mutex> plk(pool.mu);
    uint8_t* hbuf = pool.ensure(arena_dev);
    const size_t host_cap = hbuf ? SharedKvPinnedPool::kSlabBytes : 0;
    const bool use_pinned = (hbuf != nullptr && host_cap >= pb);
    const size_t step_pages = use_pinned ? std::min(batch_pages, host_cap / pb) : batch_pages;
    std::vector<uint8_t> fallback_host;
    if (!use_pinned) fallback_host.resize(step_pages * pb);

    int64_t page_cur = 0;
    while (page_cur < arr_pages) {
        const size_t np = static_cast<size_t>(std::min<int64_t>(static_cast<int64_t>(step_pages), arr_pages - page_cur));
        const size_t nb = np * pb;
        uint8_t* hdst = use_pinned ? hbuf : fallback_host.data();
        if (!src_buf.read(hdst, static_cast<size_t>(page_cur) * pb, nb)) {
            error = "conversation snapshot scatter: host read failed";
            return false;
        }
        const cudaError_t ce = cudaMemcpyAsync(dev_scratch, hdst, nb, cudaMemcpyHostToDevice, ps);
        if (ce != cudaSuccess) {
            error = std::string("conversation snapshot scatter H2D: ") + cudaGetErrorString(ce);
            return false;
        }
        if (!SharedKvBulkScatterEngine::launch_scatter(
                arena_dev, dev_scratch, dst_base, b.dev_page_table, page_cur,
                static_cast<uint32_t>(np), static_cast<uint32_t>(pb), ps, error)) {
            return false;
        }
        const cudaError_t sy = cudaStreamSynchronize(ps);
        if (sy != cudaSuccess) {
            error = std::string("conversation snapshot scatter sync: ") + cudaGetErrorString(sy);
            return false;
        }
        page_cur += static_cast<int64_t>(np);
        core::progress_beat();
    }
    return true;
}

}  // namespace
#endif

bool transfer(void* dst, const void* src, size_t n, std::string& error) {
    if (!n) return true;
    if (!src || !dst) { error = "conversation snapshot: missing state buffer"; return false; }
    // Default handles both device allocations and device-mapped host pool aliases.
    const cudaError_t e = conversation_detail::copy_nonblocking(dst, src, n);
    if (e == cudaSuccess) return true;
    error = std::string("conversation snapshot copy: ") + cudaGetErrorString(e);
    return false;
}

bool host_staged_fallback_copy(uint8_t* dst, const QsaState& st, size_t part, const void* part_base,
                               size_t at, size_t n, int expected_dev, std::string& error) {
    if (n == 0) return true;
    if (dst == nullptr || part_base == nullptr) {
        error = "conversation snapshot: missing state buffer";
        return false;
    }
    const uint8_t* src = static_cast<const uint8_t*>(part_base) + at;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    if (conversation_detail::test_copy_fail_at() <= 0) {
        // 1. Pinned host pool (kv_mode != 0 && st.host.present()): translate device alias to CPU mapping.
        if (const uint8_t* hsrc = resolve_host_cpu_ptr(st, part, part_base, at, n)) {
            constexpr size_t kSlice = (size_t) 1 << 20;
            for (size_t off = 0; off < n; off += kSlice) {
                const size_t chunk = std::min(kSlice, n - off);
                std::memcpy(dst + off, hsrc + off, chunk);
                progress_beat();
            }
            return true;
        }
        // 2. Inspect actual pointer residency: handles cross-device VRAM (non-P2P) and UVA/unregistered host buffers.
        int src_dev = -1;
        cudaMemoryType src_ty = cudaMemoryTypeUnregistered;
        void* src_host_ptr = nullptr;
        if (query_ptr_attrs(src, src_dev, src_ty, &src_host_ptr)) {
            const uint8_t* cpu_src = nullptr;
            if (src_ty == cudaMemoryTypeHost) {
                cpu_src = static_cast<const uint8_t*>(src_host_ptr);
            } else if (src_ty == cudaMemoryTypeUnregistered) {
                cpu_src = src;
            }
            if (cpu_src != nullptr) {
                constexpr size_t kSlice = (size_t) 1 << 20;
                for (size_t off = 0; off < n; off += kSlice) {
                    const size_t chunk = std::min(kSlice, n - off);
                    std::memcpy(dst + off, cpu_src + off, chunk);
                    progress_beat();
                }
                return true;
            }
            if (src_ty == cudaMemoryTypeDevice && src_dev >= 0) {
                ScopedCudaDevice on_src(src_dev, src_dev != expected_dev);
                cudaStream_t cs = nullptr;
                cudaError_t se = conversation_detail::private_stream(cs);
                if (se != cudaSuccess) {
                    error = std::string("conversation snapshot fallback stream: ") + cudaGetErrorString(se);
                    return false;
                }
                constexpr size_t kStageChunk = (size_t) 4 << 20;
                thread_local std::vector<uint8_t> bounce;
                const size_t want_bounce = std::min(kStageChunk, n);
                if (bounce.size() < want_bounce) bounce.resize(want_bounce);
                for (size_t off = 0; off < n; off += kStageChunk) {
                    const size_t chunk = std::min(kStageChunk, n - off);
                    cudaError_t ce = cudaMemcpyAsync(bounce.data(), src + off, chunk, cudaMemcpyDeviceToHost, cs);
                    if (ce == cudaSuccess) ce = cudaStreamSynchronize(cs);
                    if (ce != cudaSuccess) {
                        error = std::string("conversation snapshot fallback D2H: ") + cudaGetErrorString(ce);
                        return false;
                    }
                    std::memcpy(dst + off, bounce.data(), chunk);
                    progress_beat();
                }
                return true;
            }
        }
    }
#else
    (void) st; (void) part; (void) expected_dev;
#endif
    return transfer(dst, src, n, error);
}
// STRATA_PARK_HOST_MEMCPY=1 (opt-in, default OFF): for kv_mode != 0 (streamed/draft-ring K/V whose parts 0..3 live
// in pinned host memory st.host.*), use resize_for_overwrite() and multi-threaded host std::memcpy instead of
// zero-filling resize() plus per-segment synchronous CUDA/WDDM copy calls.
bool park_host_memcpy_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PARK_HOST_MEMCPY");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    return on;
}

int park_copy_threads() {
    static const int n = [] {
        const char* v = std::getenv("STRATA_PARK_COPY_THREADS");
        const int parsed = v != nullptr ? std::atoi(v) : 8;
        return std::max(1, std::min(16, parsed > 0 ? parsed : 8));
    }();
    return n;
}

struct HostCopySpan {
    uint8_t* dst;
    const uint8_t* src;
    size_t n;
};

// Persistent worker pool for parallel host-to-host K/V copies (leaked intentionally on process exit so Windows CRT
// teardown never deadlocks on parked threads; 0% CPU while idle).
class HostCopyPool {
public:
    explicit HostCopyPool(int total_threads) : n_workers_(std::max(0, total_threads - 1)) {
        workers_.reserve((size_t) n_workers_);
        for (int i = 0; i < n_workers_; ++i) {
            workers_.emplace_back([this] {
                conversation_detail::background_thread_placement();
                uint64_t seen = 0;
                for (;;) {
                    const std::vector<HostCopySpan>* tasks = nullptr;
                    {
                        std::unique_lock<std::mutex> lk(mu_);
                        cv_start_.wait(lk, [&] { return gen_ != seen; });
                        seen = gen_;
                        tasks = cur_tasks_;
                    }
                    if (tasks != nullptr) drain(*tasks);
                    if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                        std::lock_guard<std::mutex> lk(mu_);
                        cv_done_.notify_one();
                    }
                }
            });
        }
    }

    void run(const std::vector<HostCopySpan>& tasks) {
        if (tasks.empty()) return;
        if (n_workers_ <= 0 || tasks.size() <= 1) {
            for (const auto& t : tasks) {
                std::memcpy(t.dst, t.src, t.n);
                core::progress_beat();
            }
            return;
        }
        std::lock_guard<std::mutex> run_lk(run_mu_);
        {
            std::lock_guard<std::mutex> lk(mu_);
            cur_tasks_ = &tasks;
            next_idx_.store(0, std::memory_order_relaxed);
            remaining_.store(n_workers_, std::memory_order_release);
            ++gen_;
        }
        cv_start_.notify_all();
        drain(tasks);
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&] { return remaining_.load(std::memory_order_acquire) == 0; });
        cur_tasks_ = nullptr;
    }

private:
    void drain(const std::vector<HostCopySpan>& tasks) {
        const size_t total = tasks.size();
        for (;;) {
            const size_t idx = next_idx_.fetch_add(1, std::memory_order_relaxed);
            if (idx >= total) return;
            const HostCopySpan& t = tasks[idx];
            std::memcpy(t.dst, t.src, t.n);
            core::progress_beat();
        }
    }

    int n_workers_ = 0;
    std::mutex run_mu_;
    std::mutex mu_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    uint64_t gen_ = 0;
    const std::vector<HostCopySpan>* cur_tasks_ = nullptr;
    std::atomic<size_t> next_idx_{0};
    std::atomic<int> remaining_{0};
    std::vector<std::thread> workers_;
};

void parallel_host_memcpy(const std::vector<HostCopySpan>& spans) {
    if (spans.empty()) return;
    static HostCopyPool* pool = new HostCopyPool(park_copy_threads());
    constexpr size_t kChunk = (size_t) 4 << 20;   // 4 MiB sub-spans for even thread load balancing
    std::vector<HostCopySpan> chunks;
    chunks.reserve(spans.size() * 2);
    for (const auto& s : spans) {
        if (s.n == 0) continue;
        size_t off = 0;
        while (off < s.n) {
            const size_t piece = std::min(kChunk, s.n - off);
            chunks.push_back({s.dst + off, s.src + off, piece});
            off += piece;
        }
    }
    pool->run(chunks);
}
} // namespace

bool conversation_kv_capture_bytes(const ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                                   int64_t upto, bool index, size_t& bytes, std::string& error) {
    Layout l{};
    if (!layout(st, g, upto, index, l, error) || !valid(st, l, upto, error)) return false;
#ifdef STRATA_Q4_OPT
    std::array<size_t,5> sizes = {l.data, l.value_data, l.scales, l.value_scales, l.pooled};
    if (!index && is_vram_only_mtp_ring(st)) {
        int64_t ring_tok = 0, sink_tok = 0, vf = 0;
        bool sink_pop = false;
        resolve_mtp_ring_params(st, l.page_size, upto, ring_tok, sink_tok, vf, sink_pop);
        int64_t tot_p = 0, s_p = 0, r_b = 0, r_p = 0;
        compute_compact_ring_pages(upto, l.page_size, st.n_slots, sink_tok / l.page_size, tot_p, s_p, r_b, r_p);
        const int64_t saved_pages = s_p + r_p;
        const auto pg_bytes = compact_part_page_bytes(st, g, l.page_size);
        sizes = {
            (size_t) saved_pages * pg_bytes[0],
            (size_t) saved_pages * pg_bytes[1],
            (size_t) saved_pages * pg_bytes[2],
            (size_t) saved_pages * pg_bytes[3],
            sizeof(CompactMtpRingMetaV1)
        };
    }
#else
    const std::array<size_t,5> sizes = {l.data, l.value_data, l.scales, l.value_scales, l.pooled};
#endif
    const std::array<const ConversationBuffer*,5> buffers = {&image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled};
    bytes = 0;
    for (size_t i = 0; i < buffers.size(); ++i) {
        const size_t n = buffers[i]->allocation_peak(sizes[i]);
        if (n == SIZE_MAX || !conversation_detail::add(bytes, n)) {
            error = "conversation snapshot: segmented K/V allocation overflow";
            return false;
        }
    }
    return true;
}

size_t conversation_kv_bytes(const QsaState& st, const ModelGeometry& g, int64_t upto, bool index) {
    size_t bytes = 0;
    std::string error;
    return conversation_kv_capture_bytes({}, st, g, upto, index, bytes, error) ? bytes : 0;
}

bool conversation_kv_save(ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                          int64_t upto, bool index, std::string& error,
                          int64_t unchanged_tokens, size_t* reused_bytes,
                          int bounce_slot) {
    Layout l{};
    if (!layout(st, g, upto, index, l, error)) return false;
    if (!valid(st, l, upto, error)) return false;
#ifdef STRATA_Q4_OPT
    if (!index && is_vram_only_mtp_ring(st)) {
        if (unchanged_tokens < 0 || unchanged_tokens > upto) {
            error = "conversation snapshot: invalid unchanged prefix";
            return false;
        }
        int64_t ring_tok = 0, sink_tok = 0, vf = 0;
        bool sink_pop = false;
        resolve_mtp_ring_params(st, l.page_size, upto, ring_tok, sink_tok, vf, sink_pop);
        const int64_t sink_pages = sink_tok / l.page_size;
        int64_t total_pages = 0, saved_sink_pages = 0, roll_begin_page = 0, saved_roll_pages = 0;
        compute_compact_ring_pages(upto, l.page_size, st.n_slots, sink_pages,
                                   total_pages, saved_sink_pages, roll_begin_page, saved_roll_pages);
        const int64_t saved_pages = saved_sink_pages + saved_roll_pages;
        const auto pg_bytes = compact_part_page_bytes(st, g, l.page_size);
        const auto src = pools(st, true);
        const std::array<ConversationBuffer*, 4> dst = {&image.k, &image.v, &image.k_scale, &image.v_scale};
        image.format = l.format | kFormatCompactMtpRing;
        image.cells = saved_pages * l.page_size;
        image.heads = g.n_head_kv;
        image.head_dim = g.head_dim;
        image.page_size = l.page_size;
        image.pooled_rows = 0;
        image.idx_dim = g.idx_key_dim;
        image.dev_tag = 0;

        CompactMtpRingMetaV1 meta{};
        meta.magic = kCompactMtpRingMagic;
        meta.version = kCompactMtpRingVersion;
        meta.flags = sink_pop ? kCompactMtpRingFlagSinkPopulated : 0u;
        meta.upto_cells = upto;
        meta.valid_floor = vf;
        meta.sink_tokens = sink_tok;
        meta.ring_tokens = ring_tok;
        meta.roll_begin_page = roll_begin_page;
        meta.roll_pages = saved_roll_pages;
        if (!encode_compact_meta(image.pooled, meta)) {
            error = "conversation snapshot: failed encoding compact MTP ring metadata";
            return false;
        }

        int caller_dev = 0;
        if (cudaGetDevice(&caller_dev) != cudaSuccess) { (void) cudaGetLastError(); caller_dev = 0; }
        const void* anchor = nullptr;
        const int expected_dev = infer_state_device(st, caller_dev, anchor);
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
        ScopedCudaDevice dev_guard(expected_dev, false);
#endif
        SharedKvPinnedD2hBatch d2h_batch(expected_dev);
        for (size_t i = 0; i < 4; ++i) {
            if (dst[i]->has_shared_prefix()) dst[i]->clear_shared_prefix();
            const size_t total_b = (size_t) saved_pages * pg_bytes[i];
            dst[i]->resize_for_overwrite(total_b);
            if (total_b == 0) continue;
            if (src[i] == nullptr) {
                error = "conversation snapshot: missing VRAM ring buffer";
                return false;
            }
            const auto* sbase = static_cast<const uint8_t*>(src[i]);
            // Segment 0: pinned sink pages [0 .. saved_sink_pages) at physical [0 .. saved_sink_pages)
            if (saved_sink_pages > 0) {
                const size_t sink_b = (size_t) saved_sink_pages * pg_bytes[i];
                if (!dst[i]->visit(0, sink_b, [&](uint8_t* p, size_t n, size_t at) {
                        return d2h_batch.enqueue_d2h(p, sbase + at, n, error);
                    })) return false;
            }
            // Segment 1: rolling pages [roll_begin_page .. total_pages) in <= 2 contiguous physical runs
            int64_t done = 0;
            while (done < saved_roll_pages) {
                const int64_t lp = roll_begin_page + done;
                const int64_t phys = mtp_ring_phys_page(lp, st.n_slots, sink_pages);
                const int64_t run = std::min<int64_t>(saved_roll_pages - done, st.n_slots - phys);
                const size_t dst_off = (size_t) (saved_sink_pages + done) * pg_bytes[i];
                const size_t run_b = (size_t) run * pg_bytes[i];
                const uint8_t* run_src = sbase + (size_t) phys * pg_bytes[i];
                if (!dst[i]->visit(dst_off, run_b, [&](uint8_t* p, size_t n, size_t at) {
                        return d2h_batch.enqueue_d2h(p, run_src + (at - dst_off), n, error);
                    })) return false;
                done += run;
            }
        }
        return d2h_batch.finish(error);
    }
#endif
    if (unchanged_tokens < 0 || unchanged_tokens > upto || unchanged_tokens > image.cells) {
        error = "conversation snapshot: invalid unchanged prefix";
        return false;
    }
    int64_t whole_cells = (unchanged_tokens / l.page_size) * l.page_size;
    // K21 defense-in-depth: a retained prefix lost to eviction / segment-pool reclaim / a re-carved state is a
    // cache miss, not a fatal error.  Validate EVERY part (and the retained geometry, still the captured one here)
    // before the metadata overwrite and the copy loop; the per-part guard below would otherwise return false and
    // the serve loop exit(1) on "missing reusable prefix".  On any loss degrade this layer to a full cold re-park
    // (unchanged_tokens = 0).  One concise line, rate-limited across layers and parks (no per-layer spam).  The
    // healthy retained path is unchanged: the predicate returns true and the copy proceeds byte-identically.
    if (unchanged_tokens > 0) {
        ConversationKvPrefixLayout nl;
        nl.sizes = {l.data, l.value_data, l.scales, l.value_scales, l.pooled};
        nl.cells = l.cells; nl.whole_cells = whole_cells; nl.page_size = l.page_size;
        nl.idx_block = strata::kernels::qsa_real_shapes().idx_block;
        nl.format = l.format; nl.heads = g.n_head_kv; nl.head_dim = g.head_dim; nl.idx_dim = g.idx_key_dim;
        nl.index = index; nl.unchanged_tokens = unchanged_tokens;
        nl.idx_fp16 = st.idx_pooled_fp16;
#ifdef STRATA_Q4_OPT
        nl.idx_fp8 = st.idx_pooled_fp8;
#endif
        std::string why;
        if (!conversation_kv_prefix_holds(image, nl, why)) {
            unchanged_tokens = 0; whole_cells = 0;
            static std::atomic<uint64_t> cold_falls{0};
            const uint64_t n = cold_falls.fetch_add(1, std::memory_order_relaxed) + 1;
            if (n == 1 || (n & (n - 1)) == 0)
                std::fprintf(stderr, "strata park: retained K/V prefix lost (%s); cold re-park [%llu]\n",
                             why.c_str(), (unsigned long long) n);
        }
    }
    image.format = l.format;
    image.cells = l.cells;
    image.heads = g.n_head_kv;
    image.head_dim = g.head_dim;
    image.page_size = l.page_size;
    image.pooled_rows = l.pooled_rows;
    image.idx_dim = g.idx_key_dim;
    const auto src = pools(st);
    const std::array<size_t,5> sizes = {l.data, l.value_data, l.scales, l.value_scales, l.pooled};
    const std::array<ConversationBuffer*,5> dst = {&image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled};
    if (st.shared_kv) {
        const int arena_dev = st.shared_kv->arena ? st.shared_kv->arena->device : 0;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
        ScopedCudaDevice shared_dev_guard(arena_dev, false);
#endif
        ParkAsync& a = park_async();
        image.dev_tag = (a.slot != nullptr && a.slot->dev == arena_dev) ? vram_kv().next_tag.fetch_add(1, std::memory_order_relaxed) : 0;
        const int64_t n_pages = l.cells / l.page_size;
        const int64_t n_idx_pages = std::min<int64_t>(l.pooled_rows, n_pages);
#ifdef STRATA_Q4_OPT
        const size_t row_bytes = (size_t) g.idx_key_dim * (st.idx_pooled_fp8 ? sizeof(uint8_t) : (st.idx_pooled_fp16 ? sizeof(uint16_t) : sizeof(float)));
#else
        const size_t row_bytes = (size_t) g.idx_key_dim * (st.idx_pooled_fp16 ? sizeof(uint16_t) : sizeof(float));
#endif
        const size_t idx_saved_bytes = (size_t) n_idx_pages * row_bytes;
        SharedKvPinnedD2hBatch d2h_batch(arena_dev);
        for (size_t i = 0; i < 5; ++i) {
#ifdef STRATA_Q4_OPT
            if (unchanged_tokens == 0 && dst[i]->has_shared_prefix()) dst[i]->clear_shared_prefix();
#endif
            dst[i]->resize_for_overwrite(sizes[i]);
            if (sizes[i] == 0) continue;
            const int arr_idx = (i == 4) ? kSharedKvIdxPooledArray : (int) i;
            const int64_t arr_pages = (i == 4) ? n_idx_pages : n_pages;
            const size_t copy_bytes = (i == 4) ? std::min(sizes[4], idx_saved_bytes) : sizes[i];
            bool async_queued = false;
            if (a.slot != nullptr && a.slot->dev == arena_dev && a.slot->used + sizes[i] <= a.slot->cap) {
                VramKvSlot& s = *a.slot;
                const size_t at0 = s.used;
                if (!shared_kv_save_layer_array(*st.shared_kv, st.shared_kv_layer_idx, arr_idx, arr_pages,
                        [&](size_t logical_off, const void* dev_src, size_t bytes) {
                            const cudaError_t e = conversation_detail::copy_nonblocking(
                                static_cast<uint8_t*>(s.p) + at0 + logical_off, dev_src, bytes, true);
                            if (e == cudaSuccess) return true;
                            error = std::string("conversation snapshot shared_kv slot copy: ") + cudaGetErrorString(e);
                            return false;
                        }, error)) return false;
                if (i == 4 && sizes[4] > idx_saved_bytes) {
                    cudaStream_t ps = nullptr;
                    cudaError_t se = conversation_detail::private_stream(ps);
                    if (se == cudaSuccess)
                        se = cudaMemsetAsync(static_cast<uint8_t*>(s.p) + at0 + idx_saved_bytes, 0,
                                             sizes[4] - idx_saved_bytes, ps);
                    if (se != cudaSuccess) {
                        error = std::string("conversation snapshot shared_kv slot tail zero: ") + cudaGetErrorString(se);
                        return false;
                    }
                }
                s.parts.push_back({image.dev_tag, i, at0, sizes[i]});
                s.used += sizes[i];
                if (!dst[i]->visit(0, sizes[i], [&](uint8_t* p, size_t n, size_t at) {
                        a.items.push_back({p, n, at0 + at});
                        return true;
                    })) return false;
                async_queued = true;
            } else if (a.active && a.slot == nullptr && a.dev == arena_dev && a.stage != nullptr &&
                       a.used + copy_bytes <= a.cap) {
                const size_t base_off = a.used;
                if (!shared_kv_save_layer_array(*st.shared_kv, st.shared_kv_layer_idx, arr_idx, arr_pages,
                        [&](size_t logical_off, const void* dev_src, size_t bytes) {
                            const cudaError_t e = conversation_detail::copy_nonblocking(
                                a.stage + base_off + logical_off, dev_src, bytes, true);
                            if (e == cudaSuccess) return true;
                            error = std::string("conversation snapshot shared_kv stage copy: ") + cudaGetErrorString(e);
                            return false;
                        }, error)) return false;
                a.used += copy_bytes;
                if (!dst[i]->visit(0, copy_bytes, [&](uint8_t* p, size_t n, size_t at) {
                        a.items.push_back({p, n, base_off + at});
                        return true;
                    })) return false;
                if (i == 4 && sizes[4] > idx_saved_bytes) {
                    if (!dst[4]->visit(idx_saved_bytes, sizes[4] - idx_saved_bytes, [&](uint8_t* p, size_t n, size_t) {
                            std::memset(p, 0, n);
                            return true;
                        })) return false;
                }
                async_queued = true;
            }
            if (!async_queued) {
#ifdef STRATA_Q4_OPT
                const size_t pfx_skip = (unchanged_tokens > 0 && dst[i]->has_shared_prefix())
                    ? std::min(dst[i]->shared_prefix_bytes(), copy_bytes)
                    : 0;
                if (pfx_skip > 0 && reused_bytes != nullptr) *reused_bytes += pfx_skip;
                if (!shared_kv_save_layer_array(*st.shared_kv, st.shared_kv_layer_idx, arr_idx, arr_pages,
                        [&](size_t logical_off, const void* dev_src, size_t bytes) {
                            if (pfx_skip > 0) {
                                if (logical_off + bytes <= pfx_skip) return true;
                                if (logical_off < pfx_skip) {
                                    const size_t adv = pfx_skip - logical_off;
                                    logical_off += adv;
                                    dev_src = static_cast<const uint8_t*>(dev_src) + adv;
                                    bytes -= adv;
                                }
                            }
                            return dst[i]->visit(logical_off, bytes, [&](uint8_t* p, size_t n, size_t at) {
                                return d2h_batch.enqueue_d2h(
                                    p, static_cast<const uint8_t*>(dev_src) + (at - logical_off), n, error);
                            });
                        }, error)) return false;
#else
                if (!shared_kv_save_layer_array(*st.shared_kv, st.shared_kv_layer_idx, arr_idx, arr_pages,
                        [&](size_t logical_off, const void* dev_src, size_t bytes) {
                            return dst[i]->visit(logical_off, bytes, [&](uint8_t* p, size_t n, size_t at) {
                                return d2h_batch.enqueue_d2h(
                                    p, static_cast<const uint8_t*>(dev_src) + (at - logical_off), n, error);
                            });
                        }, error)) return false;
#endif
                if (i == 4 && sizes[4] > idx_saved_bytes) {
                    if (!dst[4]->visit(idx_saved_bytes, sizes[4] - idx_saved_bytes, [&](uint8_t* p, size_t n, size_t) {
                            std::memset(p, 0, n);
                            return true;
                        })) return false;
                }
            }
        }
        return d2h_batch.finish(error);
    }
    const bool use_kv_ring = conversation_detail::kv_park_ring_on();
    const bool stage_or_ring_enabled = park_async_on() || park_vram_budget() != 0 || use_kv_ring;
    int expected_dev = 0;
    int caller_dev = 0;
    const void* validated_anchor = nullptr;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
#ifdef STRATA_Q4_OPT
    if (cudaGetDevice(&caller_dev) != cudaSuccess) { (void) cudaGetLastError(); caller_dev = 0; }
    expected_dev = infer_state_device(st, caller_dev, validated_anchor);
    ScopedCudaDevice stage_dev_guard(expected_dev, stage_or_ring_enabled);
#else
    if (stage_or_ring_enabled) {
        if (cudaGetDevice(&caller_dev) != cudaSuccess) { (void) cudaGetLastError(); caller_dev = 0; }
        expected_dev = infer_state_device(st, caller_dev, validated_anchor);
    }
    ScopedCudaDevice stage_dev_guard(stage_or_ring_enabled ? expected_dev : -1, true);
#endif
#endif
    // STRATA_PARK_VRAM_MIB: this layer's parts go into the park's slot under a fresh tag (0: no slot this park)
    image.dev_tag = park_async().slot != nullptr ? vram_kv().next_tag.fetch_add(1, std::memory_order_relaxed) : 0;
    int ring_dev = expected_dev;
    if (use_kv_ring && !stage_or_ring_enabled) (void) cudaGetDevice(&ring_dev);
    conversation_detail::DmaRingBatch ring_batch(ring_dev, bounce_slot);
    const bool fast_host = park_host_memcpy_on() && st.kv_mode != 0 && st.host.present() &&
                           conversation_detail::test_copy_fail_at() <= 0;
    std::vector<HostCopySpan> host_spans;
    for (size_t i = 0; i < dst.size(); ++i) {
        // Recopy the partial page and the indexer's moving spare row. Completed
        // pages/rows strictly before the first rewritten token remain identical.
#ifdef STRATA_Q4_OPT
        const size_t keep = i == 4 ? (index ? size_t(unchanged_tokens / strata::kernels::qsa_real_shapes().idx_block) * g.idx_key_dim * (st.idx_pooled_fp8 ? 1 : (st.idx_pooled_fp16 ? 2 : 4)) : 0)
#else
        const size_t keep = i == 4 ? (index ? size_t(unchanged_tokens / strata::kernels::qsa_real_shapes().idx_block) * g.idx_key_dim * (st.idx_pooled_fp16 ? 2 : 4) : 0)
#endif
                                  : l.cells ? (sizes[i] / size_t(l.cells)) * size_t(whole_cells) : 0;
        if (keep > dst[i]->size()) { error = "conversation snapshot: missing reusable prefix"; return false; }
#ifdef STRATA_Q4_OPT
        if (unchanged_tokens == 0 && dst[i]->has_shared_prefix()) dst[i]->clear_shared_prefix();
#endif
        const uint8_t* const fast_host_src = (fast_host && i < 4 && sizes[i] > keep)
            ? resolve_host_cpu_ptr(st, i, src[i], keep, sizes[i] - keep)
            : nullptr;
        if (fast_host && i < 4 && (sizes[i] == keep || fast_host_src != nullptr)) {
            if (sizes[i] > keep && src[i] == nullptr) { error = "conversation snapshot: missing state buffer"; return false; }
            const bool trace = park_trace_on();
            const auto t1 = trace ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            const long rf0 = trace ? conversation_trace::thread_minflt() : 0;
            dst[i]->resize_for_overwrite(sizes[i]);
            if (trace) {
                kv_save_trace().resize += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
                kv_save_trace().resize_faults += conversation_trace::thread_minflt() - rf0;
            }
            if (sizes[i] > keep && !dst[i]->visit(keep, sizes[i] - keep, [&](uint8_t* p, size_t n, size_t at) {
                    host_spans.push_back({p, fast_host_src + (at - keep), n});
                    return true;
                })) return false;
            if (reused_bytes) *reused_bytes += keep;
            continue;
        }
        {   // STRATA_PARK_VRAM_MIB: with a slot, the whole part goes device to device into it (a restore of this image
            // reads it from there) and the host buffer gets only the bytes past the kept prefix, read from the slot on
            // the background thread; a part the slot cannot take is copied synchronously - never through the stage,
            // whose offsets launch would read from the slot
            ParkAsync& a = park_async();
            if (a.slot != nullptr) {
                VramKvSlot& s = *a.slot;
                if (s.dev != expected_dev) note_stage_guard_hit();
                const bool slot_dev_src = sizes[i] > 0 &&
                                          valid_device_source(st, g, l, i, src[i], sizes[i], caller_dev, expected_dev, validated_anchor);
                const bool fits = s.dev == expected_dev && slot_dev_src && s.used + sizes[i] <= s.cap;
                bool slot_queued = false;
                bool slot_copy_failed = false;
                if (fits) {
                    const size_t at0 = s.used;
                    const cudaError_t e = conversation_detail::copy_nonblocking(static_cast<uint8_t*>(s.p) + at0, src[i], sizes[i], true);
                    if (e == cudaSuccess) {
                        s.parts.push_back({image.dev_tag, i, at0, sizes[i]});
                        s.used += sizes[i];
                        dst[i]->resize_for_overwrite(sizes[i]);
                        if (!dst[i]->visit(keep, sizes[i] - keep, [&](uint8_t* p, size_t n, size_t at) {
                                a.items.push_back({p, n, at0 + at});
                                return true;
                            })) return false;
                        slot_queued = true;
                    } else if (conversation_detail::test_copy_fail_at() > 0) {
                        error = std::string("conversation snapshot slot copy: ") + cudaGetErrorString(e);
                        return false;
                    } else {
                        (void) cudaGetLastError();
                        note_stage_guard_hit();
                        slot_copy_failed = true;
                    }
                }
                if (!slot_queued) {
                    dst[i]->resize(sizes[i]);
                    const bool use_slot_fallback = !slot_dev_src || slot_copy_failed;
                    if (!dst[i]->visit(keep, sizes[i] - keep, [&](uint8_t* p, size_t n, size_t at) {
                            if (use_slot_fallback) {
                                return host_staged_fallback_copy(p, st, i, src[i], at, n, expected_dev, error);
                            }
                            return transfer(p, src[i] ? static_cast<const uint8_t*>(src[i]) + at : nullptr, n, error);
                        })) return false;
                }
                if (reused_bytes) *reused_bytes += keep;
                continue;
            }
        }
        // STRATA_PARK_ASYNC: device bytes go to the VRAM stage now and into the buffer on the background thread
        ParkAsync& a = park_async();
        const bool trace = park_trace_on();
        auto tick = [trace] { return trace ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{}; };
        const auto t0 = tick();
        if (stage_or_ring_enabled && a.active && a.dev != expected_dev && sizes[i] > keep) {
            note_stage_guard_hit();
        }
        const bool dev_src = stage_or_ring_enabled && sizes[i] > keep &&
                             valid_device_source(st, g, l, i, src[i], sizes[i], caller_dev, expected_dev, validated_anchor);
        const bool staged = a.active && a.dev == expected_dev && dev_src && a.used + (sizes[i] - keep) <= a.cap;
        const bool ringed = !staged && use_kv_ring && ring_dev == expected_dev && dev_src && !ring_batch.fallback_needed();
        const auto t1 = tick();
        const long rf0 = trace ? conversation_trace::thread_minflt() : 0;
        if (staged || ringed) dst[i]->resize_for_overwrite(sizes[i]);
        else dst[i]->resize(sizes[i]);
        const auto t2 = tick();
        if (trace) {
            const long df = conversation_trace::thread_minflt() - rf0;
            std::lock_guard<std::mutex> lk(kv_save_trace_mu());
            kv_save_trace().resize_faults += df;
        }
        const size_t items_mark = a.items.size();
        const size_t used_mark = a.used;
        bool need_stage_fallback = false;
        const bool use_non_dev_fallback = stage_or_ring_enabled && sizes[i] > keep && !dev_src;
        bool copied = dst[i]->visit(keep, sizes[i] - keep, [&](uint8_t* p, size_t n, size_t at) {
                const uint8_t* s = src[i] ? static_cast<const uint8_t*>(src[i]) + at : nullptr;
                if (staged) {
                    const cudaError_t e = conversation_detail::copy_nonblocking(a.stage + a.used, s, n, true);
                    if (e != cudaSuccess) {
                        if (conversation_detail::test_copy_fail_at() > 0) {
                            error = std::string("conversation snapshot stage copy: ") + cudaGetErrorString(e);
                            return false;
                        }
                        (void) cudaGetLastError();
                        note_stage_guard_hit();
                        need_stage_fallback = true;
                        return false;
                    }
                    a.items.push_back({p, n, a.used});
                    a.used += n;
                    return true;
                }
                if (ringed) {
                    if (ring_batch.enqueue_d2h(p, s, n, error)) return true;
                    if (!ring_batch.fallback_needed()) return false;
                }
                if (use_non_dev_fallback) {
                    return host_staged_fallback_copy(p, st, i, src[i], at, n, expected_dev, error);
                }
                return transfer(p, s, n, error);
            });
        if (!copied && need_stage_fallback) {
            (void) conversation_detail::sync_private_stream();
            (void) cudaGetLastError();
            a.items.resize(items_mark);
            a.used = used_mark;
            copied = dst[i]->visit(keep, sizes[i] - keep, [&](uint8_t* p, size_t n, size_t at) {
                    return host_staged_fallback_copy(p, st, i, src[i], at, n, expected_dev, error);
                });
        }
        if (trace) {
            auto ms = [](std::chrono::steady_clock::time_point x, std::chrono::steady_clock::time_point y) {
                return std::chrono::duration<double, std::milli>(y - x).count(); };
            const auto t3 = tick();
            std::lock_guard<std::mutex> lk(kv_save_trace_mu());
            KvSaveTrace& t = kv_save_trace();
            t.attrs += ms(t0, t1); t.resize += ms(t1, t2); t.copy += ms(t2, t3);
        }
        if (!copied) return false;
        if (reused_bytes) *reused_bytes += keep;
    }
    if (!ring_batch.finish(error)) return false;
    if (!host_spans.empty()) {
        const bool trace = park_trace_on();
        const auto tc0 = trace ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        parallel_host_memcpy(host_spans);
        if (trace)
            kv_save_trace().copy += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
    }
    return true;
}

bool conversation_kv_validate(const ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                              int64_t upto, bool index, std::string& error) {
    Layout l{};
    if (!layout(st, g, upto, index, l, error)) return false;
    if (!valid(st, l, upto, error)) return false;
#ifdef STRATA_Q4_OPT
    if (is_compact_mtp_ring_image(image)) {
        if (index || st.shared_kv) {
            error = "conversation snapshot: compact MTP ring image cannot restore into indexed/shared state";
            return false;
        }
        CompactMtpRingMetaV1 meta{};
        if (!decode_compact_meta(image.pooled, meta, error)) return false;
        const int base_fmt = image.format & ~kFormatCompactMtpRing;
        if (base_fmt != l.format || image.heads != g.n_head_kv || image.head_dim != g.head_dim ||
            image.page_size != l.page_size || image.pooled_rows != 0 || image.idx_dim != g.idx_key_dim) {
            error = "conversation snapshot: incompatible compact MTP ring geometry";
            return false;
        }
        if (meta.upto_cells != upto || image.cells < 0 || (image.cells % image.page_size) != 0) {
            error = "conversation snapshot: incompatible compact MTP ring extent";
            return false;
        }
        if ((meta.sink_tokens % l.page_size) != 0) {
            error = "conversation snapshot: compact MTP ring sink_tokens not page-aligned";
            return false;
        }
        const int64_t total_pages = upto > 0 ? ((upto + l.page_size - 1) / l.page_size) : 0;
        const int64_t saved_pages = image.cells / image.page_size;
        const int64_t meta_sink_pages = meta.sink_tokens / l.page_size;
        const int64_t saved_sink_pages = std::min<int64_t>(total_pages, meta_sink_pages);
        if (saved_pages > total_pages ||
            meta.roll_pages > total_pages ||
            meta.roll_begin_page > total_pages ||
            meta.roll_pages > total_pages - saved_sink_pages ||
            saved_sink_pages + meta.roll_pages != saved_pages ||
            (meta.roll_pages > 0 && (meta.roll_begin_page < saved_sink_pages ||
                                     meta.roll_begin_page > total_pages - meta.roll_pages ||
                                     meta.roll_begin_page + meta.roll_pages != total_pages))) {
            error = "conversation snapshot: inconsistent compact MTP ring page ranges";
            return false;
        }
        const auto pg_bytes = compact_part_page_bytes(st, g, l.page_size);
        const std::array<const ConversationBuffer*, 4> src4 = {&image.k, &image.v, &image.k_scale, &image.v_scale};
        const auto dst = pools(st);
        for (size_t i = 0; i < 4; ++i) {
            const size_t want = (size_t) saved_pages * pg_bytes[i];
            if (src4[i]->size() != want) {
                error = "conversation snapshot: invalid compact MTP ring payload size";
                return false;
            }
            if (want > 0 && !dst[i]) {
                error = "conversation snapshot: missing target state buffer";
                return false;
            }
        }
        return true;
    }
#endif
    const std::array<size_t,5> sizes = {l.data, l.value_data, l.scales, l.value_scales, l.pooled};
    const std::array<const ConversationBuffer*,5> src = {&image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled};
    if (image.format != l.format || image.cells != l.cells || image.heads != g.n_head_kv ||
        image.head_dim != g.head_dim || image.page_size != l.page_size || image.pooled_rows != l.pooled_rows ||
        image.idx_dim != g.idx_key_dim) {
        error = "conversation snapshot: incompatible K/V geometry";
        return false;
    }
    for (size_t i = 0; i < src.size(); ++i)
        if (src[i]->size() != sizes[i]) { error = "conversation snapshot: invalid K/V payload size"; return false; }
    const auto dst = pools(st);
    for (size_t i = 0; i < src.size(); ++i)
        if (sizes[i] && !dst[i]) { error = "conversation snapshot: missing target state buffer"; return false; }
    return true;
}

// K21: whole-session prevalidation of a retained K/V prefix before incremental reuse.  Computes the new layout
// (no CUDA, no destination write, like conversation_kv_validate) and delegates to the header-only predicate.
// False (with `why`) when a layer's retained buffers no longer hold the kept extent or the layout/mode changed:
// the caller degrades the whole park to a cold re-park (unchanged_tokens = 0) rather than failing fatally.
bool conversation_kv_prefix_reusable(const ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                                     int64_t upto, bool index, int64_t unchanged_tokens, std::string& why) {
    if (unchanged_tokens <= 0) return true;
#ifdef STRATA_Q4_OPT
    if (is_compact_mtp_ring_image(image) || (!index && is_vram_only_mtp_ring(st))) {
        why = "compact mtp ring snapshot";
        return false;
    }
#endif
    Layout l{};
    if (!layout(st, g, upto, index, l, why)) return false;
    ConversationKvPrefixLayout nl;
    nl.sizes = {l.data, l.value_data, l.scales, l.value_scales, l.pooled};
    nl.cells = l.cells; nl.whole_cells = (unchanged_tokens / l.page_size) * l.page_size; nl.page_size = l.page_size;
    nl.idx_block = strata::kernels::qsa_real_shapes().idx_block;
    nl.format = l.format; nl.heads = g.n_head_kv; nl.head_dim = g.head_dim; nl.idx_dim = g.idx_key_dim;
    nl.index = index; nl.unchanged_tokens = unchanged_tokens;
    nl.idx_fp16 = st.idx_pooled_fp16;
#ifdef STRATA_Q4_OPT
    nl.idx_fp8 = st.idx_pooled_fp8;
#endif
    return conversation_kv_prefix_holds(image, nl, why);
}

namespace {
// After the authoritative pools were rewritten: the VRAM slots of a streamed state still hold the outgoing
// conversation, so resolve must refill them before any attention reads (shared by restore and direct copy).
bool kv_partial_invalidate_on() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_KV_PARTIAL_INVALIDATE");
        return v != nullptr && std::atoi(v) > 0;
    }();
    return on;
}

bool refresh_residency_from(const QsaState& st, const ModelGeometry& g, int64_t upto, int64_t from_token, std::string& error) {
    auto shapes = strata::kernels::qsa_real_shapes();
    if (st.kv_mode == 1) {
        if (!st.host.present()) {
            strata::kernels::kv_stream_init_identity(st.map, nullptr);
        } else if (from_token > 0 && kv_partial_invalidate_on()) {
            strata::kernels::kv_stream_invalidate_from(st.map, from_token / shapes.page_size, nullptr);
        } else {
            strata::kernels::kv_stream_reset(st.map, nullptr);
        }
    }
    if (st.kv_mode == 2 && upto > 0) {
#ifdef STRATA_Q4_OPT
        if (!st.host.present()) {
            // VRAM-only ring: VRAM slots are already authoritative.
        } else {
            int64_t ring_tok = 0, sink_tok = 0, vf = 0;
            bool sink_pop = false;
            resolve_mtp_ring_params(st, shapes.page_size, upto, ring_tok, sink_tok, vf, sink_pop);
            const int64_t sink_pages = sink_tok / shapes.page_size;
            if (sink_pages > 0 && sink_pages < st.n_slots) {
                const int64_t end = (upto + shapes.page_size - 1) / shapes.page_size;
                const int64_t roll_pages = st.n_slots - sink_pages;
                const auto pg_bytes = compact_part_page_bytes(st, g, shapes.page_size);
                const auto src_h = pools(st, false);
                const auto dst_v = pools(st, true);
                auto copy_logical_range = [&](int64_t lp_begin, int64_t lp_end) -> bool {
                    if (lp_begin >= lp_end) return true;
                    for (size_t i = 0; i < 4; ++i) {
                        if (pg_bytes[i] == 0 || !src_h[i] || !dst_v[i]) continue;
                        for (int64_t b = lp_begin; b < lp_end;) {
                            const int64_t phys = mtp_ring_phys_page(b, st.n_slots, sink_pages);
                            const int64_t seg_end = (b < sink_pages) ? std::min(lp_end, sink_pages) : lp_end;
                            const int64_t contig = (b < sink_pages) ? (seg_end - b)
                                                                    : std::min<int64_t>(seg_end - b, st.n_slots - phys);
                            const cudaError_t e = cudaMemcpyAsync(
                                static_cast<uint8_t*>(dst_v[i]) + (size_t) phys * pg_bytes[i],
                                static_cast<const uint8_t*>(src_h[i]) + (size_t) b * pg_bytes[i],
                                (size_t) contig * pg_bytes[i], cudaMemcpyDefault, nullptr);
                            if (e != cudaSuccess) {
                                error = std::string("conversation snapshot sink-ring refresh: ") + cudaGetErrorString(e);
                                return false;
                            }
                            b += contig;
                        }
                    }
                    return true;
                };
                if (!copy_logical_range(0, std::min<int64_t>(end, sink_pages))) return false;
                if (end > sink_pages) {
                    int64_t rstart = std::max<int64_t>(sink_pages, end - roll_pages);
                    if (from_token > 0 && kv_partial_invalidate_on()) {
                        rstart = std::max<int64_t>(rstart, from_token / shapes.page_size);
                    }
                    if (!copy_logical_range(rstart, end)) return false;
                }
            } else {
                shapes.n_head_kv = g.n_head_kv; shapes.head_dim = g.head_dim;
                const int64_t end = (upto + shapes.page_size - 1) / shapes.page_size;
                int64_t start = std::max<int64_t>(0, end - st.n_slots);
                if (from_token > 0 && kv_partial_invalidate_on()) {
                    start = std::max<int64_t>(start, from_token / shapes.page_size);
                }
                if (start < end) {
                    strata::kernels::kv_ring_restore(qsa_attn_pools(st), st.host, qsa_kv_format(st),
                                                    start, end, st.n_slots, shapes, nullptr);
                }
            }
        }
#else
        shapes.n_head_kv = g.n_head_kv; shapes.head_dim = g.head_dim;
        const int64_t end = (upto + shapes.page_size - 1) / shapes.page_size;
        int64_t start = std::max<int64_t>(0, end - st.n_slots);
        if (from_token > 0 && kv_partial_invalidate_on()) {
            start = std::max<int64_t>(start, from_token / shapes.page_size);
        }
        if (start < end) {
            strata::kernels::kv_ring_restore(qsa_attn_pools(st), st.host, qsa_kv_format(st),
                                            start, end, st.n_slots, shapes, nullptr);
        }
#endif
    }
#ifdef STRATA_Q4_OPT
    if (qwen4_frontier_zero_enabled() && st.kv_mode == 0) {
        qsa_state_zero_frontier(st, g, upto, nullptr, /*preserve_idx_tail=*/true, /*force_guard=*/true);
    }
#endif
    const auto status = cudaGetLastError();
    if (status == cudaSuccess) return true;
    error = std::string("conversation snapshot residency restore: ") + cudaGetErrorString(status);
    return false;
}

// A direct copy between two streamed states that are carved alike on one device (a batch slot's and the solo
// session's) can take the source's residency with it: the VRAM slots' pages and the map, device to device.  The
// reset above empties them, and the copied conversation then reads every block it attends to from the host copy
// again, a page at a time: measured on 2x RTX 3090 (1M context, 32K cells in VRAM, a 35K-token conversation), the
// windows behind an admission took 23 + 19 ms where the same windows take 12 + 10 once their blocks are in, and a
// solo request behind a slot's hand-back read 11% of 175K block reads from RAM (0.4% in a session that was never
// copied).  The pages are the source's view of the same bytes the host copy just received: a writer updates the
// host copy always and a slot's page when its block is resident, on either state, so a page copied here says what
// its block says in the target's host copy for every cell the conversation holds.  The call counters stay the
// target's.  Opt-in (#5864, off until the two-card measurement): STRATA_KV_COPY_RESIDENT=1; unset, the reset, as
// before.  False: not applicable (the caller resets).
bool copy_residency(const QsaState& from, const QsaState& to, const ModelGeometry& g, bool queued, bool& copied,
                    std::string& error) {
    copied = false;
    static const bool on = [] { const char* e = std::getenv("STRATA_KV_COPY_RESIDENT"); return e != nullptr && e[0] != '\0' && e[0] != '0'; }();
    const auto& mf = from.map;
    const auto& mt = to.map;
    if (!on || !from.host.present() || !to.host.present() || from.kv_mode != 1 || to.kv_mode != 1 || from.n_slots != to.n_slots || mf.n_slots != mt.n_slots ||
        mf.n_blocks != mt.n_blocks || mf.n_slots <= 0 || !mf.page_table || !mt.page_table || !mf.slot_block ||
        !mt.slot_block || !mf.slot_stamp || !mt.slot_stamp || !mf.slot_ref || !mt.slot_ref || !mf.ctl || !mt.ctl)
        return true;
    const auto s = strata::kernels::qsa_real_shapes();
    Layout lr{};
    if (!layout(from, g, from.n_slots * s.page_size, false, lr, error)) return false;   // the slots' pages: n_slots pages a pool
    const auto src = pools(from, true);
    const auto dst = pools(to, true);
    const std::array<size_t,4> sizes = {lr.data, lr.value_data, lr.scales, lr.value_scales};
    for (size_t i = 0; i < sizes.size(); ++i)
        if (sizes[i] && (!src[i] || !dst[i])) return true;   // (a pool this format does not have in VRAM: the reset)
    auto put = [&](void* d, const void* f, size_t bytes) {
        const cudaError_t e = conversation_detail::copy_nonblocking(d, f, bytes, queued);
        if (e == cudaSuccess) return true;
        error = std::string("conversation snapshot residency copy: ") + cudaGetErrorString(e);
        return false;
    };
    for (size_t i = 0; i < sizes.size(); ++i)
        if (sizes[i] && !put(dst[i], src[i], sizes[i])) return false;
    const size_t per_slot = (size_t) mf.n_slots * sizeof(int32_t);
    if (!put(mt.page_table, mf.page_table, (size_t) mf.n_blocks * sizeof(int32_t)) ||
        !put(mt.slot_block, mf.slot_block, per_slot) || !put(mt.slot_stamp, mf.slot_stamp, per_slot) ||
        !put(mt.slot_ref, mf.slot_ref, per_slot) ||
        !put(mt.ctl, mf.ctl, 4 * sizeof(int32_t)))   // the epoch, the clock hand, the last call's misses and overflow
        return false;
    copied = true;
    return true;
}
bool refresh_residency(const QsaState& st, const ModelGeometry& g, int64_t upto, std::string& error) {
    return refresh_residency_from(st, g, upto, 0, error);
}
} // namespace

bool conversation_kv_copy(const QsaState& from, const QsaState& to, const ModelGeometry& g,
                          int64_t upto, bool index, std::string& error, bool queued, int64_t from_token) {
    Layout lf{}, lt{};
    if (!layout(from, g, upto, index, lf, error) || !valid(from, lf, upto, error) ||
        !layout(to, g, upto, index, lt, error) || !valid(to, lt, upto, error)) return false;
    if (lf.format != lt.format || lf.cells != lt.cells || lf.page_size != lt.page_size ||
        lf.pooled_rows != lt.pooled_rows || lf.data != lt.data || lf.value_data != lt.value_data ||
        lf.scales != lt.scales || lf.value_scales != lt.value_scales || lf.pooled != lt.pooled) {
        error = "conversation snapshot: direct K/V copy between different layouts";
        return false;
    }
    Layout l0{};
    if (from_token > 0 && from_token <= upto) {
        const auto s = strata::kernels::qsa_real_shapes();
        const int64_t f_tok_floor = (from_token / s.page_size) * s.page_size;
        if (f_tok_floor > 0) {
            if (!layout(from, g, f_tok_floor, index, l0, error)) return false;
            if (index && f_tok_floor > 0) {
                const int64_t p_block = f_tok_floor / s.idx_block;
#ifdef STRATA_Q4_OPT
                l0.pooled = (uint64_t) p_block * (uint64_t) g.idx_key_dim * (from.idx_pooled_fp8 ? sizeof(uint8_t) : (from.idx_pooled_fp16 ? sizeof(uint16_t) : sizeof(float)));
#else
                l0.pooled = (uint64_t) p_block * (uint64_t) g.idx_key_dim * (from.idx_pooled_fp16 ? sizeof(uint16_t) : sizeof(float));
#endif
            }
        }
    }
    // The same bytes conversation_kv_save + conversation_kv_restore move, without the host image: each part
    // straight from the source's authoritative pool into the target's (device or mapped host memory), through the
    // private non-blocking stream the other snapshot copies use (complete on return, before the residency refresh).
    // `queued`: the copies are only queued, and a streamed state's refresh waits for them on the device (an event).
    if (from.shared_kv && to.shared_kv && from.shared_kv->arena == to.shared_kv->arena) {
        cudaStream_t cs = nullptr;
        const cudaError_t se = conversation_detail::private_stream(cs);
        if (se != cudaSuccess) { error = std::string("shared_kv_copy stream: ") + cudaGetErrorString(se); return false; }
        if (from.shared_kv_layer_idx == 0) {
            const bool ok = prefix_cow_enabled()
                ? shared_kv_share_prefix(*from.shared_kv, *to.shared_kv, upto, (void*) cs, error)
                : shared_kv_clone_prefix(*from.shared_kv, *to.shared_kv, upto, (void*) cs, error);
            if (!ok) return false;
        }
        // Co-paged idx_pooled lives inside SharedKvArena (0 QSA/idx D2D bytes under STRATA_PREFIX_COW=1).
        if (!queued) {
            const cudaError_t ce = cudaStreamSynchronize(cs);
            if (ce != cudaSuccess) { error = std::string("shared_kv_copy sync: ") + cudaGetErrorString(ce); return false; }
        }
        return true;
    }
#ifdef STRATA_Q4_OPT
    if (!index && (is_vram_only_mtp_ring(from) || is_vram_only_mtp_ring(to))) {
        const auto pg_bytes = compact_part_page_bytes(from, g, lf.page_size);
        const int64_t end_page = upto > 0 ? ((upto + lf.page_size - 1) / lf.page_size) : 0;
        int64_t f_ring = 0, f_sink = 0, f_vf = 0;
        bool f_spop = false;
        resolve_mtp_ring_params(from, lf.page_size, upto, f_ring, f_sink, f_vf, f_spop);
        int64_t t_ring = 0, t_sink = 0, t_vf_unused = 0;
        bool t_spop_unused = false;
        resolve_mtp_ring_params(to, lt.page_size, upto, t_ring, t_sink, t_vf_unused, t_spop_unused);
        const int64_t f_sink_p = f_sink / lf.page_size;
        const int64_t t_sink_p = t_sink / lt.page_size;
        const auto src_p = pools(from, is_vram_only_mtp_ring(from));
        const auto dst_p = pools(to, is_vram_only_mtp_ring(to));
        if (is_vram_only_mtp_ring(from) && is_vram_only_mtp_ring(to) &&
            from.n_slots == to.n_slots && f_sink_p == t_sink_p) {
            const int64_t copy_pages = std::min<int64_t>(end_page, from.n_slots);
            for (size_t i = 0; i < 4; ++i) {
                if (pg_bytes[i] == 0 || copy_pages == 0) continue;
                if (!src_p[i] || !dst_p[i]) { error = "conversation snapshot: missing VRAM ring buffer"; return false; }
                const cudaError_t e = conversation_detail::copy_nonblocking(
                    dst_p[i], src_p[i], (size_t) copy_pages * pg_bytes[i], queued);
                if (e != cudaSuccess) {
                    error = std::string("conversation snapshot VRAM ring copy: ") + cudaGetErrorString(e);
                    return false;
                }
            }
        } else {
            auto copy_logical = [&](int64_t lp) -> bool {
                const int64_t sp = is_vram_only_mtp_ring(from) ? mtp_ring_phys_page(lp, from.n_slots, f_sink_p) : lp;
                const int64_t dp = is_vram_only_mtp_ring(to) ? mtp_ring_phys_page(lp, to.n_slots, t_sink_p) : lp;
                for (size_t i = 0; i < 4; ++i) {
                    if (pg_bytes[i] == 0) continue;
                    if (!src_p[i] || !dst_p[i]) { error = "conversation snapshot: missing ring buffer"; return false; }
                    const cudaError_t e = conversation_detail::copy_nonblocking(
                        static_cast<uint8_t*>(dst_p[i]) + (size_t) dp * pg_bytes[i],
                        static_cast<const uint8_t*>(src_p[i]) + (size_t) sp * pg_bytes[i],
                        pg_bytes[i], queued);
                    if (e != cudaSuccess) {
                        error = std::string("conversation snapshot ring remap copy: ") + cudaGetErrorString(e);
                        return false;
                    }
                }
                return true;
            };
            const int64_t sink_end = std::min<int64_t>(end_page, std::max(f_sink_p, t_sink_p));
            for (int64_t lp = 0; lp < sink_end; ++lp) if (!copy_logical(lp)) return false;
            const int64_t roll_cap = std::min<int64_t>(
                is_vram_only_mtp_ring(from) ? (from.n_slots - f_sink_p) : end_page,
                is_vram_only_mtp_ring(to) ? (to.n_slots - t_sink_p) : end_page);
            const int64_t rlo = std::max<int64_t>(sink_end, end_page - roll_cap);
            for (int64_t lp = rlo; lp < end_page; ++lp) if (!copy_logical(lp)) return false;
            if (!is_vram_only_mtp_ring(to) && to.kv_mode == 2) {
                if (queued) {
                    const cudaError_t e = conversation_detail::order_after_queued();
                    if (e != cudaSuccess) { error = std::string("conversation snapshot ring order: ") + cudaGetErrorString(e); return false; }
                }
                if (!refresh_residency_from(to, g, upto, 0, error)) return false;
            }
        }
        int64_t new_vf = f_vf;
        const int64_t t_roll = t_ring - t_sink;
        if (upto > t_ring && t_roll > 0) new_vf = std::max<int64_t>(new_vf, upto - t_roll);
        if (upto <= 0) new_vf = 0;
        else if (upto < new_vf) new_vf = std::max<int64_t>(t_sink, upto);
        mtp_ring_set_restored(to, upto, new_vf, f_spop && upto > 0, 0);
        return true;
    }
#endif
    const auto src = pools(from);
    const auto dst = pools(to);
    const std::array<size_t,5> sizes = {
        lf.data > l0.data ? lf.data - l0.data : 0,
        lf.value_data > l0.value_data ? lf.value_data - l0.value_data : 0,
        lf.scales > l0.scales ? lf.scales - l0.scales : 0,
        lf.value_scales > l0.value_scales ? lf.value_scales - l0.value_scales : 0,
        lf.pooled > l0.pooled ? lf.pooled - l0.pooled : 0
    };
    const std::array<size_t,5> offsets = {
        l0.data, l0.value_data, l0.scales, l0.value_scales, l0.pooled
    };
    for (size_t i = 0; i < sizes.size(); ++i) {
        if (!sizes[i]) continue;
        if (!src[i] || !dst[i]) { error = "conversation snapshot: missing state buffer"; return false; }
        const uint8_t* s_ptr = static_cast<const uint8_t*>(src[i]) + offsets[i];
        uint8_t* d_ptr = static_cast<uint8_t*>(dst[i]) + offsets[i];
        const cudaError_t e = conversation_detail::copy_nonblocking(d_ptr, s_ptr, sizes[i], queued);
        if (e != cudaSuccess) { error = std::string("conversation snapshot direct copy: ") + cudaGetErrorString(e); return false; }
    }
    if (queued && to.kv_mode != 0) {
        const cudaError_t e = conversation_detail::order_after_queued();
        if (e != cudaSuccess) { error = std::string("conversation snapshot direct copy: ") + cudaGetErrorString(e); return false; }
    }
    bool resident = false;
    if (from_token == 0 && !copy_residency(from, to, g, queued, resident, error)) return false;
    if (resident) {
        const auto status = cudaGetLastError();
        if (status == cudaSuccess) return true;
        error = std::string("conversation snapshot residency copy: ") + cudaGetErrorString(status);
        return false;
    }
    return refresh_residency_from(to, g, upto, from_token, error);
}

#ifdef STRATA_Q4_OPT
namespace {
// Restore either a compact MTP ring snapshot (kFormatCompactMtpRing) OR a legacy v1 full linear
// snapshot into a VRAM-only MTP ring (or a compact snapshot into a host-backed state).
// Applies exact non-power-of-two sink-pinned modulo mapping and persists/restores valid_floor_
// with the truncate_to floor invariant on prefix rewind below valid_floor_.
bool restore_mtp_ring_snapshot(const ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                               int64_t captured, int64_t upto, std::string& error) {
    const auto shapes = strata::kernels::qsa_real_shapes();
    const int64_t P = shapes.page_size;
    const int64_t end_page = upto > 0 ? ((upto + P - 1) / P) : 0;
    const auto pg_bytes = compact_part_page_bytes(st, g, P);
    const std::array<const ConversationBuffer*, 4> src4 = {&image.k, &image.v, &image.k_scale, &image.v_scale};
    const bool dst_vram_ring = is_vram_only_mtp_ring(st);
    const auto dst4 = pools(st, dst_vram_ring);

    int64_t target_ring_tok = 0, target_sink_tok = 0, unused_vf = 0;
    bool unused_sp = false;
    if (st.kv_mode == 2) {
        resolve_mtp_ring_params(st, P, upto, target_ring_tok, target_sink_tok, unused_vf, unused_sp);
    } else {
        target_ring_tok = st.max_cells;
        target_sink_tok = 0;
    }
    const int64_t target_sink_pages = (st.kv_mode == 2 && target_sink_tok > 0) ? (target_sink_tok / P) : 0;
    const int64_t target_roll_pages = (st.kv_mode == 2) ? (st.n_slots - target_sink_pages) : (st.n_pages);

    int caller_dev = 0;
    if (cudaGetDevice(&caller_dev) != cudaSuccess) { (void) cudaGetLastError(); caller_dev = 0; }
    const void* anchor = nullptr;
    const int expected_dev = infer_state_device(st, caller_dev, anchor);
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    ScopedCudaDevice dev_guard(expected_dev, false);
#endif

    // Helper: copy logical pages [lp_begin .. lp_end) from image buffer starting at `buf_page0`
    // into target state (VRAM ring via exact non-pow2 mtp_ring_phys_page, or linear logical offset).
    auto copy_range = [&](int64_t lp_begin, int64_t lp_end, int64_t buf_page0) -> bool {
        if (lp_begin >= lp_end) return true;
        for (size_t i = 0; i < 4; ++i) {
            if (pg_bytes[i] == 0) continue;
            if (!dst4[i]) { error = "conversation snapshot: missing target ring buffer"; return false; }
            auto* dbase = static_cast<uint8_t*>(dst4[i]);
            int64_t b = lp_begin;
            while (b < lp_end) {
                int64_t phys = b;
                int64_t run = lp_end - b;
                if (dst_vram_ring) {
                    phys = mtp_ring_phys_page(b, st.n_slots, target_sink_pages);
                    if (b < target_sink_pages) {
                        run = std::min<int64_t>(lp_end, target_sink_pages) - b;
                    } else {
                        run = std::min<int64_t>(lp_end - b, st.n_slots - phys);
                    }
                }
                const size_t src_off = (size_t) (buf_page0 + (b - lp_begin)) * pg_bytes[i];
                const size_t dst_off = (size_t) phys * pg_bytes[i];
                const size_t bytes = (size_t) run * pg_bytes[i];
                if (!src4[i]->visit(src_off, bytes, [&](const uint8_t* p, size_t n, size_t at) {
                        return transfer(dbase + dst_off + (at - src_off), p, n, error);
                    })) return false;
                b += run;
            }
        }
        return true;
    };

    if (is_compact_mtp_ring_image(image)) {
        CompactMtpRingMetaV1 meta{};
        if (!decode_compact_meta(image.pooled, meta, error)) return false;
        const int64_t cap_pages = captured > 0 ? ((captured + P - 1) / P) : 0;
        const int64_t src_sink_pages = std::min<int64_t>(cap_pages, meta.sink_tokens / P);
        const int64_t src_roll_begin = meta.roll_begin_page;
        const int64_t src_roll_end = meta.roll_begin_page + meta.roll_pages;

        // 1. Copy target sink pages [0 .. min(end_page, target_sink_pages)) from source sink or rolling segment.
        const int64_t want_sink_end = std::min<int64_t>(end_page, target_sink_pages);
        if (want_sink_end > 0) {
            const int64_t from_src_sink = std::min<int64_t>(want_sink_end, src_sink_pages);
            if (!copy_range(0, from_src_sink, 0)) return false;
            if (want_sink_end > from_src_sink && meta.roll_pages > 0) {
                const int64_t ov_lo = std::max<int64_t>(from_src_sink, src_roll_begin);
                const int64_t ov_hi = std::min<int64_t>(want_sink_end, src_roll_end);
                if (ov_lo < ov_hi) {
                    if (!copy_range(ov_lo, ov_hi, src_sink_pages + (ov_lo - src_roll_begin))) return false;
                }
            }
        }

        // 2. Copy target rolling pages [want_roll_lo .. end_page) overlapping source sink and rolling segments.
        const int64_t want_roll_lo = dst_vram_ring
            ? std::max<int64_t>(target_sink_pages, end_page - target_roll_pages)
            : target_sink_pages;
        if (want_roll_lo < end_page) {
            if (want_roll_lo < src_sink_pages) {
                const int64_t ov_hi = std::min<int64_t>(end_page, src_sink_pages);
                if (!copy_range(want_roll_lo, ov_hi, want_roll_lo)) return false;
            }
            if (meta.roll_pages > 0) {
                const int64_t ov_lo = std::max<int64_t>(want_roll_lo, src_roll_begin);
                const int64_t ov_hi = std::min<int64_t>(end_page, src_roll_end);
                if (ov_lo < ov_hi) {
                    if (!copy_range(ov_lo, ov_hi, src_sink_pages + (ov_lo - src_roll_begin))) return false;
                }
            }
        }

        if (!dst_vram_ring && !refresh_residency(st, g, upto, error)) return false;

        // 3. Reconstruct exact valid_floor_ with the truncate_to floor invariant on deep prefix rewinds.
        int64_t vf = meta.valid_floor;
        if (meta.roll_pages == 0) {
            if (src_sink_pages < end_page) vf = std::max<int64_t>(vf, std::max<int64_t>(target_sink_tok, src_sink_pages * P));
        } else if (src_roll_begin > src_sink_pages) {
            vf = std::max<int64_t>(vf, src_roll_begin * P);
        }
        const int64_t target_roll_tok = target_ring_tok - target_sink_tok;
        if (st.kv_mode == 2 && upto > target_ring_tok && target_roll_tok > 0) {
            vf = std::max<int64_t>(vf, upto - target_roll_tok);
        }
        if (upto <= 0) {
            vf = 0;
        } else if (upto < vf) {
            vf = std::max<int64_t>(target_sink_tok, upto);
        }
        const bool sink_pop = (upto > 0) &&
            (((meta.flags & kCompactMtpRingFlagSinkPopulated) != 0) ||
             (src_sink_pages >= want_sink_end));
        if (st.kv_mode == 2) mtp_ring_set_restored(st, upto, vf, sink_pop, 0);
        return true;
    }

    // Legacy v1 full linear snapshot -> VRAM-only MTP ring (100% backward-compatible!)
    const int64_t want_sink_end = std::min<int64_t>(end_page, target_sink_pages);
    if (!copy_range(0, want_sink_end, 0)) return false;
    const int64_t want_roll_lo = std::max<int64_t>(target_sink_pages, end_page - target_roll_pages);
    if (want_roll_lo < end_page) {
        if (!copy_range(want_roll_lo, end_page, want_roll_lo)) return false;
    }
    const int64_t target_roll_tok = target_ring_tok - target_sink_tok;
    const int64_t vf = (upto > target_ring_tok && target_roll_tok > 0) ? (upto - target_roll_tok) : 0;
    mtp_ring_set_restored(st, upto, vf, upto > 0, 0);
    return true;
}
}  // namespace
#endif
bool conversation_kv_restore(const ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                             int64_t upto, bool index, std::string& error) {
    // STRATA_PARK_VRAM_MIB: from the image's VRAM slot when it holds every part (no host buffer is read: no join)
    const VramKvSlot* slot = vram_kv_find(image.dev_tag);
    if (slot == nullptr) conversation_park_join();
    if (!conversation_kv_validate(image, st, g, upto, index, error)) return false;
#ifdef STRATA_Q4_OPT
    if (!index && (is_compact_mtp_ring_image(image) || is_vram_only_mtp_ring(st))) {
        return restore_mtp_ring_snapshot(image, st, g, upto, upto, error);
    }
#endif
    const std::array<const ConversationBuffer*,5> src = {&image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled};
    const auto dst = pools(st);
    if (st.shared_kv) {
        const int arena_dev = st.shared_kv->arena ? st.shared_kv->arena->device : 0;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
        ScopedCudaDevice shared_dev_guard(arena_dev, false);
#endif
        std::array<size_t, 5> sizes{}, off{};
        for (size_t i = 0; i < src.size(); ++i) sizes[i] = src[i]->size();
        if (slot != nullptr && (slot->dev != arena_dev || !vram_kv_locate(*slot, image.dev_tag, sizes, off))) {
            slot = nullptr;
            conversation_park_join();
        }
        bool prep_queued = false;
        if (st.shared_kv_layer_idx == 0) {
            cudaStream_t ps = nullptr;
            const cudaError_t pe = conversation_detail::private_stream(ps);
            if (pe != cudaSuccess) {
                error = std::string("conversation snapshot shared_kv stream: ") + cudaGetErrorString(pe);
                return false;
            }
            shared_kv_release_from(*st.shared_kv, 0, static_cast<void*>(ps));
            prep_queued = true;
            if (upto > 0 && !shared_kv_prepare_write(*st.shared_kv, 0, upto, static_cast<void*>(ps), error)) {
                (void) conversation_detail::sync_private_stream();
                return false;
            }
        }
        const int64_t n_pages = upto > 0 ? (upto + image.page_size - 1) / image.page_size : 0;
        const int64_t n_idx_pages = std::min<int64_t>(n_pages, image.pooled_rows);
        if (slot != nullptr) {
            for (size_t i = 0; i < 5; ++i) {
                if (sizes[i] == 0) continue;
                const int arr_idx = (i == 4) ? kSharedKvIdxPooledArray : (int) i;
                const int64_t arr_pages = (i == 4) ? n_idx_pages : n_pages;
                if (arr_pages <= 0) continue;
                if (!shared_kv_restore_layer_array(*st.shared_kv, st.shared_kv_layer_idx, arr_idx, arr_pages,
                        [&](size_t logical_off, void* dev_dst, size_t bytes) {
                            const cudaError_t e = conversation_detail::copy_nonblocking(
                                dev_dst, static_cast<const uint8_t*>(slot->p) + off[i] + logical_off, bytes, true);
                            if (e == cudaSuccess) return true;
                            error = std::string("conversation snapshot shared_kv slot restore: ") + cudaGetErrorString(e);
                            return false;
                        }, error)) {
                    (void) conversation_detail::sync_private_stream();
                    return false;
                }
            }
            const cudaError_t se = conversation_detail::sync_private_stream();
            if (se != cudaSuccess) {
                error = std::string("conversation snapshot shared_kv slot restore sync: ") + cudaGetErrorString(se);
                return false;
            }
            return true;
        }
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
        bool use_bulk_scatter = false;
        if (nvme_stream_hydrate_enabled() && n_pages > 64 && st.shared_kv->host_page_table != nullptr) {
            std::vector<SharedKvPageRun> runs;
            std::string ignore_err;
            if (shared_kv_coalesce_runs(st.shared_kv->host_page_table, n_pages, runs, ignore_err) && runs.size() > 64) {
                use_bulk_scatter = true;
            }
        }
        if (use_bulk_scatter) {
            bool all_scattered = true;
            for (size_t i = 0; i < 5; ++i) {
                if (sizes[i] == 0) continue;
                const int arr_idx = (i == 4) ? kSharedKvIdxPooledArray : (int) i;
                const int64_t arr_pages = (i == 4) ? n_idx_pages : n_pages;
                if (arr_pages <= 0) continue;
                if (!restore_shared_kv_array_bulk_scatter(
                        *st.shared_kv, st.shared_kv_layer_idx, arr_idx, arr_pages, *src[i], arena_dev, error)) {
                    if (!error.empty()) return false;
                    all_scattered = false;
                    break;
                }
            }
            if (all_scattered) return true;
        }
#endif
        SharedKvPinnedH2dBatch h2d_batch(arena_dev, prep_queued);
        for (size_t i = 0; i < 5; ++i) {
            if (sizes[i] == 0) continue;
            const int arr_idx = (i == 4) ? kSharedKvIdxPooledArray : (int) i;
            const int64_t arr_pages = (i == 4) ? n_idx_pages : n_pages;
            if (arr_pages <= 0) continue;
            if (!shared_kv_restore_layer_array(*st.shared_kv, st.shared_kv_layer_idx, arr_idx, arr_pages,
                    [&](size_t logical_off, void* dev_dst, size_t bytes) {
                        return src[i]->visit(logical_off, bytes, [&](const uint8_t* p, size_t n, size_t at) {
                            return h2d_batch.enqueue_h2d(
                                static_cast<uint8_t*>(dev_dst) + (at - logical_off), p, n, error);
                        });
                    }, error)) return false;
        }
        return h2d_batch.finish(error);
    }
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    int restore_caller_dev = 0;
    if (cudaGetDevice(&restore_caller_dev) != cudaSuccess) { (void) cudaGetLastError(); restore_caller_dev = 0; }
    const void* restore_anchor = nullptr;
    const int restore_expected_dev = infer_state_device(st, restore_caller_dev, restore_anchor);
    ScopedCudaDevice restore_dev_guard(restore_expected_dev, false);
#endif
    std::array<size_t,5> sizes{}, off{};
    for (size_t i = 0; i < src.size(); ++i) sizes[i] = src[i]->size();
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    if (slot != nullptr && (slot->dev != restore_expected_dev || !vram_kv_locate(*slot, image.dev_tag, sizes, off))) { slot = nullptr; conversation_park_join(); }
#else
    if (slot != nullptr && !vram_kv_locate(*slot, image.dev_tag, sizes, off)) { slot = nullptr; conversation_park_join(); }
#endif
    if (slot != nullptr) {
        for (size_t i = 0; i < src.size(); ++i)
            if (!transfer(dst[i], static_cast<const uint8_t*>(slot->p) + off[i], sizes[i], error)) return false;
        return refresh_residency(st, g, upto, error);
    }
    const bool dst_is_host = (st.kv_mode != 0 && st.host.present() && conversation_detail::test_copy_fail_at() <= 0);
    std::array<uint8_t*, 4> host_dst{};
    bool all_host_cpu_mapped = dst_is_host;
    for (size_t i = 0; i < 4; ++i) {
        if (sizes[i] == 0) continue;
        host_dst[i] = dst_is_host ? resolve_host_cpu_ptr(st, i, dst[i], 0, sizes[i]) : nullptr;
        if (host_dst[i] == nullptr) all_host_cpu_mapped = false;
    }
    if (park_host_memcpy_on() && all_host_cpu_mapped) {
        std::vector<HostCopySpan> host_spans;
        for (size_t i = 0; i < 4; ++i) {
            if (sizes[i] > 0 && !host_dst[i]) { error = "conversation snapshot: missing state buffer"; return false; }
            if (!src[i]->visit(0, sizes[i], [&](const uint8_t* p, size_t n, size_t at) {
                    host_spans.push_back({host_dst[i] + at, p, n});
                    return true;
                })) return false;
        }
        parallel_host_memcpy(host_spans);
        if (!src[4]->visit(0, sizes[4], [&](const uint8_t* p, size_t n, size_t at) {
                return transfer(static_cast<uint8_t*>(dst[4]) + at, p, n, error);
            })) return false;
        return refresh_residency(st, g, upto, error);
    }
    for (size_t i = 0; i < src.size(); ++i) {
        uint8_t* const cpu_dst = (i < 4) ? host_dst[i] : nullptr;
        if (!src[i]->visit(0, sizes[i], [&](const uint8_t* p, size_t n, size_t at) {
                if (cpu_dst != nullptr && p != nullptr) {
                    if (n) std::memcpy(cpu_dst + at, p, n);
                    progress_beat();
                    return true;
                }
                return transfer(static_cast<uint8_t*>(dst[i]) + at, p, n, error);
            })) return false;
    }
    return refresh_residency(st, g, upto, error);
}

bool conversation_kv_restore_prefix(const ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                                    int64_t captured, int64_t upto, bool index, std::string& error) {
    const VramKvSlot* slot = vram_kv_find(image.dev_tag);   // (STRATA_PARK_VRAM_MIB, as in conversation_kv_restore)
    if (slot == nullptr) conversation_park_join();
    if (upto < 0 || upto > captured) {
        error = "conversation snapshot: prefix beyond the captured K/V";
        return false;
    }
    if (!conversation_kv_validate(image, st, g, captured, index, error)) return false;
#ifdef STRATA_Q4_OPT
    if (!index && (is_compact_mtp_ring_image(image) || is_vram_only_mtp_ring(st))) {
        return restore_mtp_ring_snapshot(image, st, g, captured, upto, error);
    }
#endif
    Layout l{};   // the prefix's extent; validation above checked the image against the captured one
    if (!layout(st, g, upto, index, l, error) || !valid(st, l, upto, error)) return false;
    const std::array<size_t,5> sizes = {l.data, l.value_data, l.scales, l.value_scales, l.pooled};
    const std::array<const ConversationBuffer*,5> src = {&image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled};
    for (size_t i = 0; i < src.size(); ++i)
        if (sizes[i] > src[i]->size()) { error = "conversation snapshot: prefix beyond the K/V payload"; return false; }
    const auto dst = pools(st);
    if (st.shared_kv) {
        const int arena_dev = st.shared_kv->arena ? st.shared_kv->arena->device : 0;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
        ScopedCudaDevice shared_dev_guard(arena_dev, false);
#endif
        std::array<size_t, 5> off{};
        if (slot != nullptr && (slot->dev != arena_dev || !vram_kv_locate(*slot, image.dev_tag, sizes, off))) {
            slot = nullptr;
            conversation_park_join();
        }
        bool prep_queued = false;
        if (st.shared_kv_layer_idx == 0) {
            cudaStream_t ps = nullptr;
            const cudaError_t pe = conversation_detail::private_stream(ps);
            if (pe != cudaSuccess) {
                error = std::string("conversation snapshot shared_kv stream: ") + cudaGetErrorString(pe);
                return false;
            }
            shared_kv_release_from(*st.shared_kv, 0, static_cast<void*>(ps));
            prep_queued = true;
            if (upto > 0 && !shared_kv_prepare_write(*st.shared_kv, 0, upto, static_cast<void*>(ps), error)) {
                (void) conversation_detail::sync_private_stream();
                return false;
            }
        }
        const int64_t n_pages = l.cells / l.page_size;
        const int64_t n_idx_pages = std::min<int64_t>(n_pages, l.pooled_rows);
        if (slot != nullptr) {
            for (size_t i = 0; i < 5; ++i) {
                if (sizes[i] == 0) continue;
                const int arr_idx = (i == 4) ? kSharedKvIdxPooledArray : (int) i;
                const int64_t arr_pages = (i == 4) ? n_idx_pages : n_pages;
                if (arr_pages <= 0) continue;
                if (!shared_kv_restore_layer_array(*st.shared_kv, st.shared_kv_layer_idx, arr_idx, arr_pages,
                        [&](size_t logical_off, void* dev_dst, size_t bytes) {
                            const cudaError_t e = conversation_detail::copy_nonblocking(
                                dev_dst, static_cast<const uint8_t*>(slot->p) + off[i] + logical_off, bytes, true);
                            if (e == cudaSuccess) return true;
                            error = std::string("conversation snapshot shared_kv slot prefix restore: ") + cudaGetErrorString(e);
                            return false;
                        }, error)) {
                    (void) conversation_detail::sync_private_stream();
                    return false;
                }
            }
            const cudaError_t se = conversation_detail::sync_private_stream();
            if (se != cudaSuccess) {
                error = std::string("conversation snapshot shared_kv slot prefix restore sync: ") + cudaGetErrorString(se);
                return false;
            }
            return true;
        }
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
        bool use_bulk_scatter = false;
        if (nvme_stream_hydrate_enabled() && n_pages > 64 && st.shared_kv->host_page_table != nullptr) {
            std::vector<SharedKvPageRun> runs;
            std::string ignore_err;
            if (shared_kv_coalesce_runs(st.shared_kv->host_page_table, n_pages, runs, ignore_err) && runs.size() > 64) {
                use_bulk_scatter = true;
            }
        }
        if (use_bulk_scatter) {
            bool all_scattered = true;
            for (size_t i = 0; i < 5; ++i) {
                if (sizes[i] == 0) continue;
                const int arr_idx = (i == 4) ? kSharedKvIdxPooledArray : (int) i;
                const int64_t arr_pages = (i == 4) ? n_idx_pages : n_pages;
                if (arr_pages <= 0) continue;
                if (!restore_shared_kv_array_bulk_scatter(
                        *st.shared_kv, st.shared_kv_layer_idx, arr_idx, arr_pages, *src[i], arena_dev, error)) {
                    if (!error.empty()) return false;
                    all_scattered = false;
                    break;
                }
            }
            if (all_scattered) return true;
        }
#endif
        SharedKvPinnedH2dBatch h2d_batch(arena_dev, prep_queued);
        for (size_t i = 0; i < 5; ++i) {
            if (sizes[i] == 0) continue;
            const int arr_idx = (i == 4) ? kSharedKvIdxPooledArray : (int) i;
            const int64_t arr_pages = (i == 4) ? n_idx_pages : n_pages;
            if (arr_pages <= 0) continue;
            if (!shared_kv_restore_layer_array(*st.shared_kv, st.shared_kv_layer_idx, arr_idx, arr_pages,
                    [&](size_t logical_off, void* dev_dst, size_t bytes) {
                        return src[i]->visit(logical_off, bytes, [&](const uint8_t* p, size_t n, size_t at) {
                            return h2d_batch.enqueue_h2d(
                                static_cast<uint8_t*>(dev_dst) + (at - logical_off), p, n, error);
                        });
                    }, error)) return false;
        }
        return h2d_batch.finish(error);
    }
    // STRATA_PARK_VRAM_MIB: the prefix is the leading bytes of each part in the slot too
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    int prefix_caller_dev = 0;
    if (cudaGetDevice(&prefix_caller_dev) != cudaSuccess) { (void) cudaGetLastError(); prefix_caller_dev = 0; }
    const void* prefix_anchor = nullptr;
    const int prefix_expected_dev = infer_state_device(st, prefix_caller_dev, prefix_anchor);
    ScopedCudaDevice prefix_dev_guard(prefix_expected_dev, false);
#endif
    std::array<size_t,5> off{};
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    if (slot != nullptr && (slot->dev != prefix_expected_dev || !vram_kv_locate(*slot, image.dev_tag, sizes, off))) { slot = nullptr; conversation_park_join(); }
#else
    if (slot != nullptr && !vram_kv_locate(*slot, image.dev_tag, sizes, off)) { slot = nullptr; conversation_park_join(); }
#endif
    if (slot != nullptr) {
        for (size_t i = 0; i < src.size(); ++i)
            if (!transfer(dst[i], static_cast<const uint8_t*>(slot->p) + off[i], sizes[i], error)) return false;
        return refresh_residency(st, g, upto, error);
    }
    const bool dst_is_host = (st.kv_mode != 0 && st.host.present() && conversation_detail::test_copy_fail_at() <= 0);
    std::array<uint8_t*, 4> host_dst{};
    bool all_host_cpu_mapped = dst_is_host;
    for (size_t i = 0; i < 4; ++i) {
        if (sizes[i] == 0) continue;
        host_dst[i] = dst_is_host ? resolve_host_cpu_ptr(st, i, dst[i], 0, sizes[i]) : nullptr;
        if (host_dst[i] == nullptr) all_host_cpu_mapped = false;
    }
    if (park_host_memcpy_on() && all_host_cpu_mapped) {
        std::vector<HostCopySpan> host_spans;
        for (size_t i = 0; i < 4; ++i) {
            if (sizes[i] > 0 && !host_dst[i]) { error = "conversation snapshot: missing state buffer"; return false; }
            if (!src[i]->visit(0, sizes[i], [&](const uint8_t* p, size_t n, size_t at) {
                    host_spans.push_back({host_dst[i] + at, p, n});
                    return true;
                })) return false;
        }
        parallel_host_memcpy(host_spans);
        if (!src[4]->visit(0, sizes[4], [&](const uint8_t* p, size_t n, size_t at) {
                return transfer(static_cast<uint8_t*>(dst[4]) + at, p, n, error);
            })) return false;
        return refresh_residency(st, g, upto, error);
    }
    for (size_t i = 0; i < src.size(); ++i) {
        uint8_t* const cpu_dst = (i < 4) ? host_dst[i] : nullptr;
        if (!src[i]->visit(0, sizes[i], [&](const uint8_t* p, size_t n, size_t at) {
                if (cpu_dst != nullptr && p != nullptr) {
                    if (n) std::memcpy(cpu_dst + at, p, n);
                    progress_beat();
                    return true;
                }
                return transfer(static_cast<uint8_t*>(dst[i]) + at, p, n, error);
            })) return false;
    }
    return refresh_residency(st, g, upto, error);
}

bool conversation_kv_part_sizes(const QsaState& st, const ModelGeometry& g, int64_t upto, bool index,
                                std::array<uint64_t, 5>& sizes, std::string& error) {
    Layout l{};
    if (!layout(st, g, upto, index, l, error)) return false;
#ifdef STRATA_Q4_OPT
    if (!index && is_vram_only_mtp_ring(st)) {
        int64_t ring_tok = 0, sink_tok = 0, vf = 0;
        bool sink_pop = false;
        resolve_mtp_ring_params(st, l.page_size, upto, ring_tok, sink_tok, vf, sink_pop);
        int64_t tot_p = 0, s_p = 0, r_b = 0, r_p = 0;
        compute_compact_ring_pages(upto, l.page_size, st.n_slots, sink_tok / l.page_size, tot_p, s_p, r_b, r_p);
        const int64_t saved_pages = s_p + r_p;
        const auto pg_bytes = compact_part_page_bytes(st, g, l.page_size);
        sizes = {
            (uint64_t) saved_pages * pg_bytes[0],
            (uint64_t) saved_pages * pg_bytes[1],
            (uint64_t) saved_pages * pg_bytes[2],
            (uint64_t) saved_pages * pg_bytes[3],
            (uint64_t) sizeof(CompactMtpRingMetaV1)
        };
        return true;
    }
#endif
    sizes = {l.data, l.value_data, l.scales, l.value_scales, l.pooled};
    return true;
}

namespace {
std::array<ConversationBuffer*, 5> swap_buffers(ConversationKv& kv) {
    return {&kv.k, &kv.v, &kv.k_scale, &kv.v_scale, &kv.pooled};
}

bool swap_range(const void* p, size_t n) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    return n == 0 || (p != nullptr && n <= UINTPTR_MAX - a);
}

bool swap_overlap(const void* a, size_t an, const void* b, size_t bn) {
    if (!an || !bn) return false;
    const uintptr_t x = reinterpret_cast<uintptr_t>(a), y = reinterpret_cast<uintptr_t>(b);
    return x < y + bn && y < x + an;
}

// Check full allocated segment capacities, not merely the currently used bytes.
// Device aliases are compared in their own address space; they may have the
// same numeric value as their corresponding CPU mapping on a UVA platform.
bool swap_ranges_valid(const ConversationSwapPlan& plan, const uint8_t* scratch, size_t scratch_bytes,
                       std::string& error) {
    auto bad = [&] { error = "conversation swap: overlapping or invalid address range"; return false; };
    if (scratch_bytes && !swap_range(scratch, scratch_bytes)) return bad();
    for (size_t l = 0; l < plan.layers.size(); ++l) {
        const auto& x = plan.layers[l];
        const auto xd = pools(*x.state);
        for (size_t p = 0; p < 5; ++p) {
            const size_t n = std::max(x.active_bytes[p], x.incoming_bytes[p]);
            if (!swap_range(xd[p], n) || (p < 4 && !swap_range(x.active[p], n))) return bad();
            if (scratch_bytes && (swap_overlap(xd[p], n, scratch, scratch_bytes) ||
                                  (p < 4 && swap_overlap(x.active[p], n, scratch, scratch_bytes)))) return bad();
            for (size_t m = 0; m < plan.layers.size(); ++m) {
                const auto& y = plan.layers[m];
                const auto yd = pools(*y.state);
                for (size_t q = 0; q < 5; ++q) {
                    const size_t z = std::max(y.active_bytes[q], y.incoming_bytes[q]);
                    if ((l != m || p != q) && swap_overlap(xd[p], n, yd[q], z)) return bad();
                    if (p < 4 && q < 4 && (l != m || p != q) &&
                        swap_overlap(x.active[p], n, y.active[q], z)) return bad();
                    if (p < 4 && q == 4 && swap_overlap(x.active[p], n, yd[q], z)) return bad();
                }
            }
        }
    }
    // Include the new outgoing pooled buffers as well as every incoming part.
    for (size_t l = 0; l < plan.layers.size(); ++l) {
        const auto xb = swap_buffers(*plan.layers[l].image);
        for (size_t p = 0; p < 6; ++p) {
            const ConversationBuffer& a = p == 5 ? plan.layers[l].pooled : *xb[p];
            if (!a.visit_allocations([&](const uint8_t* ap, size_t an, size_t ai) {
                strata::core::progress_beat();
                if (!swap_range(ap, an) || swap_overlap(ap, an, scratch, scratch_bytes)) return false;
                for (size_t m = 0; m < plan.layers.size(); ++m) {
                    const auto& y = plan.layers[m];
                    const auto yd = pools(*y.state);
                    const auto yb = swap_buffers(*y.image);
                    for (size_t q = 0; q < 5; ++q) {
                        const size_t n = std::max(y.active_bytes[q], y.incoming_bytes[q]);
                        if (swap_overlap(ap, an, yd[q], n) ||
                            (q < 4 && swap_overlap(ap, an, y.active[q], n))) return false;
                    }
                    for (size_t q = 0; q < 6; ++q) {
                        const ConversationBuffer& b = q == 5 ? y.pooled : *yb[q];
                        if (!b.visit_allocations([&](const uint8_t* bp, size_t bn, size_t bi) {
                            if (!swap_range(bp, bn)) return false;
                            return (l == m && p == q && ai == bi) || !swap_overlap(ap, an, bp, bn);
                        })) return false;
                    }
                }
                return true;
            })) return bad();
        }
    }
    return true;
}
} // namespace

bool conversation_kv_swap_prepare(ConversationSwapPlan& plan, SavedConversation& incoming,
                                  const SessionState& ss, const ModelGeometry& g,
                                  const QsaState* draft, int64_t active_tokens, std::string& error) {
#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || defined(STRATA_GPU_METAL)
    (void) plan; (void) incoming; (void) ss; (void) g; (void) draft; (void) active_tokens;
    error = "conversation swap: host mapping is not verified on this backend";
    return false;
#else
    const size_t main_layers = (size_t) std::max<int64_t>(ss.qsa_alloc, 0);
    if (!main_layers || incoming.kv.size() != main_layers + (draft ? 1 : 0)) {
        error = "conversation swap: incompatible layer count";
        return false;
    }
    plan.layers.clear();
    plan.layers.reserve(incoming.kv.size());
    const int64_t incoming_tokens = (int64_t) incoming.live.ids.size();
    for (size_t j = 0; j < incoming.kv.size(); ++j) {
        const bool index = j < main_layers;
        const QsaState& st = index ? ss.qsa_states[(size_t) ss.qsa_ord0 + j] : *draft;
        ConversationKv& image = incoming.kv[j];
        Layout a{}, b{};
#ifdef STRATA_Q4_OPT
        if (image.k.has_shared_prefix() || image.v.has_shared_prefix() || image.k_scale.has_shared_prefix() ||
            image.v_scale.has_shared_prefix() || image.pooled.has_shared_prefix()) {
            error = "conversation swap: shared prefix image";
            return false;
        }
        if (is_compact_mtp_ring_image(image) || is_vram_only_mtp_ring(st)) {
            error = "conversation swap: compact or VRAM-only MTP ring not supported";
            return false;
        }
#endif
        if ((index && st.kv_mode != 1) || (!index && st.kv_mode != 1 && st.kv_mode != 2) ||
            image.dev_tag || image.pending || !st.host_cpu_base || !st.host_device_base || !st.host_allocation_bytes ||
            !layout(st, g, active_tokens, index, a, error) || !valid(st, a, active_tokens, error) ||
            !layout(st, g, incoming_tokens, index, b, error) || !valid(st, b, incoming_tokens, error) ||
            !conversation_kv_validate(image, st, g, incoming_tokens, index, error)) {
            if (error.empty()) error = "conversation swap: unsupported host K/V";
            return false;
        }
        ConversationKvSwapLayer layer;
        layer.state = &st;
        layer.image = &image;
        layer.active_bytes = {a.data, a.value_data, a.scales, a.value_scales, a.pooled};
        layer.incoming_bytes = {b.data, b.value_data, b.scales, b.value_scales, b.pooled};
        if (index && (st.idx_pooled != st.idx_pooled_allocation ||
                      std::max(a.pooled, b.pooled) > st.idx_pooled_allocation_bytes ||
                      !swap_range(st.idx_pooled_allocation, st.idx_pooled_allocation_bytes))) {
            error = "conversation swap: device index outside its allocation";
            return false;
        }
        layer.format = a.format; layer.cells = a.cells; layer.pooled_rows = a.pooled_rows; layer.page_size = a.page_size;
        const auto aliases = pools(st);
        const uintptr_t cpu = reinterpret_cast<uintptr_t>(st.host_cpu_base);
        const uintptr_t base = reinterpret_cast<uintptr_t>(st.host_device_base);
        if (!swap_range(st.host_cpu_base, st.host_allocation_bytes) ||
            !swap_range(st.host_device_base, st.host_allocation_bytes)) {
            error = "conversation swap: invalid mapped allocation";
            return false;
        }
        for (size_t i = 0; i < 4; ++i) {
            const size_t n = std::max(layer.active_bytes[i], layer.incoming_bytes[i]);
            if (!n) continue;
            const uintptr_t alias = reinterpret_cast<uintptr_t>(aliases[i]);
            if (alias < base || alias - base > st.host_allocation_bytes ||
                n > st.host_allocation_bytes - (alias - base)) {
                error = "conversation swap: host alias outside its allocation";
                return false;
            }
            layer.active[i] = reinterpret_cast<uint8_t*>(cpu + (alias - base));
        }
        plan.layers.push_back(std::move(layer));
    }
    return swap_ranges_valid(plan, nullptr, 0, error);
#endif
}

bool conversation_kv_swap_reserve(ConversationSwapPlan& plan, uint8_t* scratch, size_t block_bytes,
                                  bool& transfer_failed, std::string& error) {
    transfer_failed = false;
    if (!scratch || !block_bytes) { error = "conversation swap: no scratch block"; return false; }
    plan.final_additional_bytes = block_bytes;
    for (auto& layer : plan.layers) {
        const auto buffers = swap_buffers(*layer.image);
        for (size_t i = 0; i < 4; ++i) {
            ConversationBuffer& buffer = *buffers[i];
            const size_t old_size = buffer.size(), old_bytes = buffer.bytes();
            const size_t target = std::max(layer.active_bytes[i], layer.incoming_bytes[i]);
            size_t old_capacity = 0;
            if (target > old_size && !buffer.visit_allocations([&](const uint8_t*, size_t n, size_t) {
                    return conversation_detail::add(old_capacity, n);
                })) {
                error = "conversation swap: growth capacity overflow";
                return false;
            }
            buffer.resize_for_overwrite(target);
            const size_t new_bytes = buffer.bytes();
            // Existing spare capacity may not have been touched by B. Charge it
            // when A grows into it, as well as every newly reserved allocation.
            if (new_bytes < old_bytes || (target > old_size && old_capacity < old_size) ||
                !conversation_detail::add(plan.final_additional_bytes, new_bytes - old_bytes) ||
                (target > old_size && !conversation_detail::add(plan.final_additional_bytes, old_capacity - old_size))) {
                error = "conversation swap: growth byte count overflow";
                return false;
            }
        }
        layer.pooled.resize_for_overwrite(layer.active_bytes[4]);
        // The subsequent synchronous transfer populates pooled.size() bytes.
        // Its unused capacity and directory need not have been resident.
        if (layer.pooled.bytes() < layer.pooled.size() ||
            !conversation_detail::add(plan.final_additional_bytes, layer.pooled.bytes() - layer.pooled.size())) {
            error = "conversation swap: index capacity overflow";
            return false;
        }
    }
    if (!swap_ranges_valid(plan, scratch, block_bytes, error)) return false;
    // Save the outgoing device index, including its moving spare row, before
    // restoring any of the incoming pooled rows or checkpoint state.
    for (auto& layer : plan.layers) {
        const void* source = pools(*layer.state)[4];
        if (!layer.pooled.visit(0, layer.pooled.size(), [&](uint8_t* p, size_t n, size_t at) {
                return transfer(p, source ? static_cast<const uint8_t*>(source) + at : nullptr, n, error);
            })) {
            transfer_failed = true;
            return false;
        }
    }
    return true;
}

void conversation_kv_swap_rollback(ConversationSwapPlan& plan) {
    for (auto& layer : plan.layers) {
        const auto buffers = swap_buffers(*layer.image);
        for (size_t i = 0; i < 4; ++i) buffers[i]->resize_for_overwrite(layer.incoming_bytes[i]);
    }
}

bool conversation_kv_swap_exchange(ConversationSwapPlan& plan, const ModelGeometry& g,
                                   int64_t incoming_tokens, uint8_t* scratch, size_t block_bytes,
                                   bool& written, std::string& error) {
    for (auto& layer : plan.layers) {
        const auto buffers = swap_buffers(*layer.image);
        for (size_t i = 0; i < 4; ++i) {
            if (!conversation_buffer_exchange(*buffers[i], layer.active[i], layer.active_bytes[i],
                                              layer.incoming_bytes[i], scratch, block_bytes, written)) {
                error = "conversation swap: host exchange failed";
                return false;
            }
        }
    }
    // The device index is not a CPU mapping. Restore it using the existing
    // transfer path, then invalidate streaming slots or refill the draft ring.
    for (auto& layer : plan.layers) {
        void* target = pools(*layer.state)[4];
        if (!layer.image->pooled.visit(0, layer.incoming_bytes[4], [&](const uint8_t* p, size_t n, size_t at) {
                return transfer(target ? static_cast<uint8_t*>(target) + at : nullptr, p, n, error);
            }) || !refresh_residency(*layer.state, g, incoming_tokens, error)) return false;
    }
    return true;
}

void conversation_kv_swap_publish(ConversationSwapPlan& plan, SavedConversation& incoming,
                                 SavedConversation& outgoing, const ModelGeometry& g) {
    for (auto& layer : plan.layers) {
        auto& kv = *layer.image;
        const auto buffers = swap_buffers(kv);
        for (size_t i = 0; i < 4; ++i) buffers[i]->resize_for_overwrite(layer.active_bytes[i]);
        kv.pooled = std::move(layer.pooled);
        kv.format = layer.format; kv.cells = layer.cells; kv.heads = g.n_head_kv; kv.head_dim = g.head_dim;
        kv.page_size = layer.page_size; kv.pooled_rows = layer.pooled_rows; kv.idx_dim = g.idx_key_dim;
        kv.dev_tag = 0;
    }
    outgoing.kv = std::move(incoming.kv);
}

bool conversation_kv_source(SessionKvSource& out, const QsaState& st, const ModelGeometry& g,
                            int64_t upto, bool index, std::string& error) {
#ifdef STRATA_Q4_OPT
    if (is_vram_only_mtp_ring(st)) {
        error = "conversation snapshot: VRAM-only MTP ring does not support linear K/V source";
        return false;
    }
#endif
    Layout l{};
    if (!layout(st, g, upto, index, l, error) || !valid(st, l, upto, error)) return false;
    SessionKvSource s;
    s.format = l.format; s.cells = l.cells; s.heads = g.n_head_kv; s.head_dim = g.head_dim;
    s.page_size = l.page_size; s.pooled_rows = l.pooled_rows; s.idx_dim = g.idx_key_dim;
    s.sizes = {l.data, l.value_data, l.scales, l.value_scales, l.pooled};
    const auto src = pools(st);
    const auto sizes = s.sizes;
    auto why = std::make_shared<std::string>();
    s.read = [src, sizes, why](size_t part, size_t offset, void* dst, size_t n) {
        if (part >= 5 || offset > sizes[part] || n > sizes[part] - offset) { *why = "K/V read out of range"; return false; }
        return transfer(dst, src[part] ? static_cast<const uint8_t*>(src[part]) + offset : nullptr, n, *why);
    };
    s.error = [why] { return *why; };
    out = std::move(s);
    return true;
}

bool conversation_kv_verify(const ConversationKv& image, const QsaState& st, const ModelGeometry& g,
                            int64_t upto, bool index, uint64_t& fingerprint, std::string& error) {
    conversation_park_join();
    if (!conversation_kv_validate(image, st, g, upto, index, error)) return false;
    std::array<uint8_t, 65536> buffer;
    uint64_t hash = 1469598103934665603ull;
    auto compare = [&](const void* device, const uint8_t* expected, size_t bytes, bool include_hash) {
        for (size_t offset = 0; offset < bytes;) {
            const size_t n = std::min(buffer.size(), bytes - offset);
            if (!transfer(buffer.data(), static_cast<const uint8_t*>(device) + offset, n, error)) return false;
            if (std::memcmp(buffer.data(), expected + offset, n) != 0) {
                error = "conversation snapshot: restored K/V bytes differ";
                return false;
            }
            if (include_hash) for (size_t i = 0; i < n; ++i) { hash ^= buffer[i]; hash *= 1099511628211ull; }
            offset += n;
        }
        return true;
    };
    const std::array<const ConversationBuffer*, 5> saved = {&image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled};
#ifdef STRATA_Q4_OPT
    if (!index && (is_compact_mtp_ring_image(image) || is_vram_only_mtp_ring(st))) {
        const auto resident = pools(st, true);
        int64_t ring_tok = 0, sink_tok = 0, vf = 0;
        bool sink_pop = false;
        resolve_mtp_ring_params(st, image.page_size, upto, ring_tok, sink_tok, vf, sink_pop);
        const int64_t sink_pages = sink_tok / image.page_size;
        const auto pg_bytes = compact_part_page_bytes(st, g, image.page_size);
        if (is_compact_mtp_ring_image(image)) {
            CompactMtpRingMetaV1 meta{};
            if (!decode_compact_meta(image.pooled, meta, error)) return false;
            const int64_t tot_pages = upto > 0 ? ((upto + image.page_size - 1) / image.page_size) : 0;
            const int64_t src_sink_pages = std::min<int64_t>(tot_pages, meta.sink_tokens / image.page_size);
            for (size_t i = 0; i < 4; ++i) {
                if (saved[i]->empty() || pg_bytes[i] == 0) continue;
                for (int64_t lp = 0; lp < src_sink_pages; ++lp) {
                    const int64_t phys = mtp_ring_phys_page(lp, st.n_slots, sink_pages);
                    if (!saved[i]->visit((size_t) lp * pg_bytes[i], pg_bytes[i],
                            [&](const uint8_t* p, size_t n, size_t at) {
                                const size_t offset = (size_t) phys * pg_bytes[i] + (at - (size_t) lp * pg_bytes[i]);
                                return compare(static_cast<const uint8_t*>(resident[i]) + offset, p, n, true);
                            })) return false;
                }
                for (int64_t r = 0; r < meta.roll_pages; ++r) {
                    const int64_t lp = meta.roll_begin_page + r;
                    const int64_t phys = mtp_ring_phys_page(lp, st.n_slots, sink_pages);
                    const size_t buf_off = (size_t) (src_sink_pages + r) * pg_bytes[i];
                    if (!saved[i]->visit(buf_off, pg_bytes[i],
                            [&](const uint8_t* p, size_t n, size_t at) {
                                const size_t offset = (size_t) phys * pg_bytes[i] + (at - buf_off);
                                return compare(static_cast<const uint8_t*>(resident[i]) + offset, p, n, true);
                            })) return false;
                }
            }
            fingerprint = hash;
            return true;
        }
        // Legacy v1 full linear image verified against VRAM-only ring
        const int64_t end = image.cells / image.page_size;
        const int64_t roll_pages = st.n_slots - sink_pages;
        for (size_t i = 0; i < 4; ++i) {
            if (saved[i]->empty() || pg_bytes[i] == 0) continue;
            const int64_t sink_end = std::min<int64_t>(end, sink_pages);
            for (int64_t lp = 0; lp < sink_end; ++lp) {
                if (!saved[i]->visit((size_t) lp * pg_bytes[i], pg_bytes[i],
                        [&](const uint8_t* p, size_t n, size_t at) {
                            const size_t offset = (size_t) lp * pg_bytes[i] + (at - (size_t) lp * pg_bytes[i]);
                            return compare(static_cast<const uint8_t*>(resident[i]) + offset, p, n, true);
                        })) return false;
            }
            const int64_t rbegin = std::max<int64_t>(sink_pages, end - roll_pages);
            for (int64_t lp = rbegin; lp < end; ++lp) {
                const int64_t phys = mtp_ring_phys_page(lp, st.n_slots, sink_pages);
                if (!saved[i]->visit((size_t) lp * pg_bytes[i], pg_bytes[i],
                        [&](const uint8_t* p, size_t n, size_t at) {
                            const size_t offset = (size_t) phys * pg_bytes[i] + (at - (size_t) lp * pg_bytes[i]);
                            return compare(static_cast<const uint8_t*>(resident[i]) + offset, p, n, true);
                        })) return false;
            }
        }
        fingerprint = hash;
        return true;
    }
#endif
    const auto authoritative = pools(st);
    for (size_t i = 0; i < saved.size(); ++i)
        if (!saved[i]->visit(0, saved[i]->size(), [&](const uint8_t* p, size_t n, size_t at) {
                return compare(static_cast<const uint8_t*>(authoritative[i]) + at, p, n, true);
            })) return false;
    if (st.kv_mode == 2 && image.cells > 0) {
        const auto resident = pools(st, true);
        const int64_t end = image.cells / image.page_size;
#ifdef STRATA_Q4_OPT
        int64_t ring_tok = 0, sink_tok = 0, vf = 0;
        bool sink_pop = false;
        resolve_mtp_ring_params(st, image.page_size, upto, ring_tok, sink_tok, vf, sink_pop);
        const int64_t sink_pages = sink_tok / image.page_size;
        const int64_t roll_pages = st.n_slots - sink_pages;
        const int64_t begin = (sink_pages > 0 && sink_pages < st.n_slots)
            ? std::max<int64_t>(sink_pages, end - roll_pages)
            : std::max<int64_t>(0, end - st.n_slots);
        for (size_t i = 0; i < 4; ++i) {
            if (saved[i]->empty()) continue;
            const size_t page_bytes = saved[i]->size() / size_t(end);
            if (sink_pages > 0 && sink_pages < st.n_slots) {
                const int64_t sink_end = std::min<int64_t>(end, sink_pages);
                for (int64_t page = 0; page < sink_end; ++page)
                    if (!saved[i]->visit(size_t(page) * page_bytes, page_bytes,
                            [&](const uint8_t* p, size_t n, size_t at) {
                                const size_t offset = size_t(page) * page_bytes + at - size_t(page) * page_bytes;
                                return compare(static_cast<const uint8_t*>(resident[i]) + offset, p, n, false);
                            })) return false;
            }
            for (int64_t page = begin; page < end; ++page)
                if (!saved[i]->visit(size_t(page) * page_bytes, page_bytes,
                        [&](const uint8_t* p, size_t n, size_t at) {
                            const int64_t phys = mtp_ring_phys_page(page, st.n_slots, sink_pages);
                            const size_t offset = size_t(phys) * page_bytes + at - size_t(page) * page_bytes;
                            return compare(static_cast<const uint8_t*>(resident[i]) + offset, p, n, false);
                        })) return false;
        }
#else
        const int64_t begin = std::max<int64_t>(0, end - st.n_slots);
        for (size_t i = 0; i < 4; ++i) {
            if (saved[i]->empty()) continue;
            const size_t page_bytes = saved[i]->size() / size_t(end);
            for (int64_t page = begin; page < end; ++page)
                if (!saved[i]->visit(size_t(page) * page_bytes, page_bytes,
                        [&](const uint8_t* p, size_t n, size_t at) {
                            const size_t offset = size_t(page % st.n_slots) * page_bytes + at - size_t(page) * page_bytes;
                            return compare(static_cast<const uint8_t*>(resident[i]) + offset, p, n, false);
                        })) return false;
        }
#endif
    }
    fingerprint = hash;
    return true;
}

void conversation_park_join_device(int dev) {
    ParkAsync& a = park_async_slot(dev);
    std::lock_guard<std::mutex> lk(a.mu);
    if (a.pending.valid()) {
        const cudaError_t e = a.pending.get();
        if (e != cudaSuccess) std::fprintf(stderr, "strata: STRATA_PARK_ASYNC: a parked K/V copy failed (%s)\n", cudaGetErrorString(e));
    }
}

void conversation_park_join() {
    if (!park_async_per_dev()) {
        conversation_park_join_device(0);
        return;
    }
    for (int d = 0; d < 16; ++d) {
        conversation_park_join_device(d);
    }
}

void conversation_kv_save_trace(double& attrs_ms, double& resize_ms, double& copy_ms) {
    std::lock_guard<std::mutex> lk(kv_save_trace_mu());
    const KvSaveTrace& t = kv_save_trace();
    attrs_ms = t.attrs; resize_ms = t.resize; copy_ms = t.copy;
}

long conversation_kv_save_trace_faults() {
    std::lock_guard<std::mutex> lk(kv_save_trace_mu());
    return kv_save_trace().resize_faults;
}

bool conversation_park_async_begin(size_t need) {
    if (park_trace_on()) {
        std::lock_guard<std::mutex> lk(kv_save_trace_mu());
        kv_save_trace() = {};   // (the sums cover this park's saves)
    }
    int dev = 0;
    const bool have_dev = (cudaGetDevice(&dev) == cudaSuccess);
    if (!have_dev) { (void) cudaGetLastError(); dev = 0; }
    conversation_park_join_device(dev);   // (only this device's stage is reused)
    ParkAsync& a = park_async_slot(dev);
    a.active = false;
    a.items.clear();
    a.used = 0;
    a.slot = nullptr;
    a.slot_tag = 0;
    if (!park_async_on() || need == 0 || !have_dev) return false;
    // STRATA_PARK_VRAM_MIB: a slot of the whole K/V instead of the stage, while the budget allows - taken before the
    // stage would be re-allocated, so a growing conversation's park pays no cudaFree (a device sync) when it gets one
    const char* why = "";
    a.slot = vram_kv_take(need, dev, why);
    a.slot_tag = a.slot != nullptr ? a.slot->tag : 0;
    if (park_trace() && park_vram_budget() != 0) {
        if (a.slot != nullptr)
            std::fprintf(stderr, "strata parktrace: kv slot %zu MB tag %llu\n", need >> 20, (unsigned long long) a.slot_tag);
        else
            std::fprintf(stderr, "strata parktrace: kv slot: none (%s)\n", why);
    }
    if (a.stage != nullptr && ((a.slot == nullptr && a.cap < need) || a.dev != dev)) {
        const int cur = dev;
#ifdef STRATA_Q4_OPT
        (void) tls_cuda_set_device_force(a.dev); (void) cudaFree(a.stage); (void) tls_cuda_set_device_force(cur);
#else
        (void) cudaSetDevice(a.dev); (void) cudaFree(a.stage); (void) cudaSetDevice(cur);
#endif
        a.stage = nullptr; a.cap = 0;
    }
    if (a.stream != nullptr && a.dev != dev) {
        const int cur = dev;
#ifdef STRATA_Q4_OPT
        (void) tls_cuda_set_device_force(a.dev); (void) cudaStreamDestroy(a.stream);
#else
        (void) cudaSetDevice(a.dev); (void) cudaStreamDestroy(a.stream);
#endif
#ifdef STRATA_Q4_OPT
        (void) cudaFreeHost(a.host[0]); (void) cudaFreeHost(a.host[1]); (void) tls_cuda_set_device_force(cur);
#else
        (void) cudaFreeHost(a.host[0]); (void) cudaFreeHost(a.host[1]); (void) cudaSetDevice(cur);
#endif
        a.stream = nullptr; a.host[0] = a.host[1] = nullptr;
    }
    a.dev = dev;
    if (a.stream == nullptr &&
        (cudaStreamCreateWithFlags(&a.stream, cudaStreamNonBlocking) != cudaSuccess ||
         cudaMallocHost(&a.host[0], kParkPiece) != cudaSuccess || cudaMallocHost(&a.host[1], kParkPiece) != cudaSuccess)) {
        if (a.host[0]) (void) cudaFreeHost(a.host[0]);
        if (a.host[1]) (void) cudaFreeHost(a.host[1]);
        if (a.stream) (void) cudaStreamDestroy(a.stream);
        a.stream = nullptr; a.host[0] = a.host[1] = nullptr;
        (void) cudaGetLastError();
        if (a.slot != nullptr) { vram_kv_release(*a.slot); a.slot = nullptr; a.slot_tag = 0; }   // (STRATA_PARK_VRAM_MIB)
        return false;
    }
    if (a.slot != nullptr) {   // STRATA_PARK_VRAM_MIB: the slot stands in for the stage this park
        a.active = true;
        return true;
    }
    if (a.stage == nullptr) {
        // rounded up to 64 MiB: the next parks of a growing conversation reuse it instead of re-allocating (a cudaFree
        // synchronizes the device, and the checkpoint DMA is in flight at this point)
        const size_t want = (need + ((size_t) 64 << 20) - 1) & ~(((size_t) 64 << 20) - 1);
        size_t fr = 0, tot = 0;
        if (cudaMemGetInfo(&fr, &tot) != cudaSuccess || fr < want + ((size_t) 3 << 29) ||
            cudaMalloc((void**) &a.stage, want) != cudaSuccess) {
            a.stage = nullptr;
            (void) cudaGetLastError();
            return false;
        }
        a.cap = want;
    }
    a.active = true;
    return true;
}

void conversation_park_async_abandon() {
    ParkAsync& a = park_async();
    if (!a.active) return;
    a.active = false;
    a.items.clear();
    cudaStream_t s = nullptr;
    if (conversation_detail::private_stream(s) == cudaSuccess) (void) cudaStreamSynchronize(s);   // nothing reads the stage after
    (void) cudaGetLastError();
    if (a.slot != nullptr) { vram_kv_release(*a.slot); a.slot = nullptr; a.slot_tag = 0; }   // (STRATA_PARK_VRAM_MIB)
}

bool conversation_park_async_launch(std::string& error) {
    ParkAsync& a = park_async();
    if (!a.active) return true;
    a.active = false;
    cudaStream_t s = nullptr;
    cudaError_t e = conversation_detail::private_stream(s);
    if (e == cudaSuccess) e = cudaStreamSynchronize(s);   // the device-to-device copies into the stage
    if (e != cudaSuccess) {
        a.items.clear();
        if (a.slot != nullptr) { vram_kv_release(*a.slot); a.slot = nullptr; a.slot_tag = 0; }   // (STRATA_PARK_VRAM_MIB)
        error = std::string("conversation snapshot stage: ") + cudaGetErrorString(e);
        return false;
    }
    // STRATA_PARK_VRAM_MIB: the host copies read the slot; it stays until the image and its K/V layers go (their tokens)
    const uint8_t* stage = a.slot != nullptr ? static_cast<const uint8_t*>(a.slot->p) : a.stage;
    a.slot = nullptr;
    if (a.items.empty()) return true;
    std::vector<ParkAsync::Item> items;
    items.swap(a.items);
    void* host[2] = {a.host[0], a.host[1]};
    cudaStream_t st = a.stream;
    const int dev = a.dev;
    std::lock_guard<std::mutex> lk(a.mu);
    // two pinned pieces in turn: the next piece's DMA runs while this one is copied into its segment
    a.pending = std::async(std::launch::async, [items = std::move(items), stage, host, st, dev] {
        conversation_detail::background_thread_placement();
#ifdef STRATA_Q4_OPT
        (void) tls_cuda_set_device_force(dev);
#else
        (void) cudaSetDevice(dev);
#endif
        cudaEvent_t done[2] = {nullptr, nullptr};
        cudaError_t e = cudaEventCreateWithFlags(&done[0], cudaEventDisableTiming | cudaEventBlockingSync);
        if (e == cudaSuccess) e = cudaEventCreateWithFlags(&done[1], cudaEventDisableTiming | cudaEventBlockingSync);
        struct Piece { uint8_t* dst; size_t n; };
        Piece held[2] = {{nullptr, 0}, {nullptr, 0}};
        int b = 0;
        auto land = [&](int k) {
            if (held[k].dst == nullptr || e != cudaSuccess) return;
            e = cudaEventSynchronize(done[k]);
            if (e == cudaSuccess) std::memcpy(held[k].dst, host[k], held[k].n);
            held[k] = {nullptr, 0};
        };
        for (const auto& it : items)
            for (size_t o = 0; e == cudaSuccess && o < it.n; o += kParkPiece) {
                const size_t n = std::min(kParkPiece, it.n - o);
                land(b);
                if (e == cudaSuccess) e = cudaMemcpyAsync(host[b], stage + it.at + o, n, cudaMemcpyDeviceToHost, st);
                if (e == cudaSuccess) e = cudaEventRecord(done[b], st);
                if (e == cudaSuccess) held[b] = {it.dst + o, n};
                b ^= 1;
            }
        land(b);
        land(b ^ 1);
        for (cudaEvent_t d : done) if (d) (void) cudaEventDestroy(d);
        return e;
    });
    return true;
}

uint64_t conversation_park_slot_tag() { return park_async().slot_tag; }

void conversation_park_slot_release(uint64_t tag) {
    if (tag == 0) return;
    VramKv& v = vram_kv();
    std::lock_guard<std::mutex> lk(v.mu);
    for (auto& s : v.slots)
        if (s->tag == tag) { vram_kv_release_locked(*s); return; }
}

size_t conversation_park_vram_release_all() {
    if (park_vram_budget() == 0) return 0;   // off: nothing was taken, and the stage stays as it was
    conversation_park_join();   // the background copy may be reading a slot or the stage
    VramKv& v = vram_kv();
    size_t freed = 0;
    const int n_slots = park_async_per_dev() ? 16 : 1;
    {
        std::lock_guard<std::mutex> lk(v.mu);
        for (size_t i = 0; i < v.slots.size();) {
            bool in_use = false;
            for (int d = 0; d < n_slots; ++d) {
                ParkAsync& ad = park_async_slot(d);
                if (ad.active && v.slots[i].get() == ad.slot) { in_use = true; break; }
            }
            if (in_use) { ++i; continue; }   // a park in progress keeps its own
            freed += v.slots[i]->cap;
            vram_kv_free(*v.slots[i]);
            v.slots.erase(v.slots.begin() + (std::ptrdiff_t) i);
        }
    }
    for (int d = 0; d < n_slots; ++d) {
        ParkAsync& a = park_async_slot(d);
        if (a.stage != nullptr && !a.active) {
            int cur = a.dev;
            (void) cudaGetDevice(&cur);
#ifdef STRATA_Q4_OPT
            if (cur != a.dev) (void) tls_cuda_set_device_force(a.dev);
#else
            if (cur != a.dev) (void) cudaSetDevice(a.dev);
#endif
            (void) cudaFree(a.stage);
#ifdef STRATA_Q4_OPT
            if (cur != a.dev) (void) tls_cuda_set_device_force(cur);
#else
            if (cur != a.dev) (void) cudaSetDevice(cur);
#endif
            (void) cudaGetLastError();
            freed += a.cap;
            a.stage = nullptr; a.cap = 0;
        }
    }
    return freed;
}

uint64_t conversation_snapshot_stage_guard_hits() noexcept {
    return stage_guard_hits_counter().load(std::memory_order_relaxed);
}

void conversation_snapshot_reset_stage_guard_hits() noexcept {
    stage_guard_hits_counter().store(0, std::memory_order_relaxed);
}

void conversation_park_join_for(const SavedConversation& image) {
    size_t hits = 0;
    for (const auto& k : image.kv) hits += vram_kv_find(k.dev_tag) != nullptr ? 1 : 0;
    if (park_trace() && park_vram_budget() != 0)
        std::fprintf(stderr, "strata parktrace: kv restore: %zu of %zu layers from the slot\n", hits, image.kv.size());
    if (hits < image.kv.size()) conversation_park_join();
}


#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
namespace {

bool save_single_pinned_layer(ConversationKv& image, const SharedKvBasePin& pin, int64_t local_layer,
                              const QsaState& st_meta, const ModelGeometry& g, int64_t upto, bool index,
                              SharedKvPinnedD2hBatch& d2h_batch, std::string& error) {
    if (!pin.arena) {
        error = "conversation snapshot: invalid SharedKvBasePin arena";
        return false;
    }
    Layout l{};
    if (!layout(st_meta, g, upto, index, l, error)) return false;
    if (!valid(st_meta, l, upto, error)) return false;
    image.format = l.format;
    image.cells = l.cells;
    image.heads = g.n_head_kv;
    image.head_dim = g.head_dim;
    image.page_size = l.page_size;
    image.pooled_rows = l.pooled_rows;
    image.idx_dim = g.idx_key_dim;
    image.dev_tag = 0;

    const std::array<size_t, 5> sizes = {l.data, l.value_data, l.scales, l.value_scales, l.pooled};
    const std::array<ConversationBuffer*, 5> dst = {&image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled};
    const int64_t n_pages = l.cells / l.page_size;
    const int64_t n_idx_pages = std::min<int64_t>(l.pooled_rows, n_pages);
#ifdef STRATA_Q4_OPT
    const size_t row_bytes = (size_t) g.idx_key_dim * (st_meta.idx_pooled_fp8 ? sizeof(uint8_t) : (st_meta.idx_pooled_fp16 ? sizeof(uint16_t) : sizeof(float)));
#else
    const size_t row_bytes = (size_t) g.idx_key_dim * (st_meta.idx_pooled_fp16 ? sizeof(uint16_t) : sizeof(float));
#endif
    const size_t idx_saved_bytes = (size_t) n_idx_pages * row_bytes;

    for (size_t i = 0; i < 5; ++i) {
        dst[i]->resize_for_overwrite(sizes[i]);
        if (sizes[i] == 0) continue;
        const int arr_idx = (i == 4) ? kSharedKvIdxPooledArray : (int) i;
        const int64_t arr_pages = (i == 4) ? n_idx_pages : n_pages;
        if (!shared_kv_save_pinned_layer_array(
                *pin.arena, pin.phys_pages, local_layer, arr_idx, arr_pages,
                [&](size_t logical_off, const void* dev_src, size_t bytes) {
                    return dst[i]->visit(logical_off, bytes, [&](uint8_t* p, size_t n, size_t at) {
                        return d2h_batch.enqueue_d2h(
                            p, static_cast<const uint8_t*>(dev_src) + (at - logical_off), n, error);
                    });
                },
                error)) {
            return false;
        }
        if (i == 4 && sizes[4] > idx_saved_bytes) {
            if (!dst[4]->visit(idx_saved_bytes, sizes[4] - idx_saved_bytes, [&](uint8_t* p, size_t n, size_t) {
                    std::memset(p, 0, n);
                    return true;
                })) {
                return false;
            }
        }
    }
    return true;
}

}  // namespace

bool conversation_kv_save_from_pin(ConversationKv& image, const SharedKvBasePin& pin, int64_t local_layer,
                                   const QsaState& st_meta, const ModelGeometry& g, int64_t upto, bool index,
                                   std::string& error) {
    if (!pin.arena) {
        error = "conversation snapshot: invalid SharedKvBasePin arena";
        return false;
    }
    const int arena_dev = pin.arena->device;
    ScopedCudaDevice shared_dev_guard(arena_dev, false);
    SharedKvPinnedD2hBatch d2h_batch(arena_dev, /*force_double_buf=*/true);
    if (!d2h_batch.wait_event(pin.ready_event, error)) return false;
    if (!save_single_pinned_layer(image, pin, local_layer, st_meta, g, upto, index, d2h_batch, error)) return false;
    return d2h_batch.finish(error);
}

bool conversation_kv_save_stage_from_pin(std::vector<ConversationKv>& out_kv, const SharedKvBasePin& pin,
                                         const SessionState& ss_meta, const ModelGeometry& g, int64_t upto,
                                         bool index, std::string& error) {
    if (!pin.arena) {
        error = "conversation snapshot: invalid SharedKvBasePin arena";
        return false;
    }
    const size_t layers = ss_meta.qsa_alloc > 0 ? (size_t) ss_meta.qsa_alloc : 0;
    out_kv.resize(layers);
    if (layers == 0) return true;
    const int arena_dev = pin.arena->device;
    ScopedCudaDevice shared_dev_guard(arena_dev, false);
    SharedKvPinnedD2hBatch d2h_batch(arena_dev, /*force_double_buf=*/true);
    if (!d2h_batch.wait_event(pin.ready_event, error)) return false;
    for (size_t j = 0; j < layers; ++j) {
        const QsaState& st_meta = ss_meta.qsa_states[ss_meta.qsa_ord0 + (int64_t) j];
        if (!save_single_pinned_layer(out_kv[j], pin, st_meta.shared_kv_layer_idx, st_meta, g, upto, index,
                                      d2h_batch, error)) {
            return false;
        }
    }
    return d2h_batch.finish(error);
}

DraftKvAsyncCapture::DraftKvAsyncCapture(DraftKvAsyncCapture&& o) noexcept
    : device(o.device),
      upto(o.upto),
      format(o.format),
      cells(o.cells),
      heads(o.heads),
      head_dim(o.head_dim),
      page_size(o.page_size),
      idx_dim(o.idx_dim),
      src_ptrs(o.src_ptrs),
      total_bytes(o.total_bytes),
      prefix_bytes(o.prefix_bytes),
      tail_bytes(o.tail_bytes),
      tail_offsets(o.tail_offsets),
      ready_event(o.ready_event),
      pinned_tail(o.pinned_tail),
      pinned_tail_bytes(o.pinned_tail_bytes) {
    o.device = -1;
    o.upto = 0;
    o.ready_event = nullptr;
    o.pinned_tail = nullptr;
    o.pinned_tail_bytes = 0;
}

DraftKvAsyncCapture& DraftKvAsyncCapture::operator=(DraftKvAsyncCapture&& o) noexcept {
    if (this == &o) return *this;
    release();
    device = o.device;
    upto = o.upto;
    format = o.format;
    cells = o.cells;
    heads = o.heads;
    head_dim = o.head_dim;
    page_size = o.page_size;
    idx_dim = o.idx_dim;
    src_ptrs = o.src_ptrs;
    total_bytes = o.total_bytes;
    prefix_bytes = o.prefix_bytes;
    tail_bytes = o.tail_bytes;
    tail_offsets = o.tail_offsets;
    ready_event = o.ready_event;
    pinned_tail = o.pinned_tail;
    pinned_tail_bytes = o.pinned_tail_bytes;
    o.device = -1;
    o.upto = 0;
    o.ready_event = nullptr;
    o.pinned_tail = nullptr;
    o.pinned_tail_bytes = 0;
    return *this;
}

void DraftKvAsyncCapture::release() noexcept {
    if (ready_event != nullptr) {
        auto sync_and_destroy = [&]() {
            if (pinned_tail != nullptr) {
                (void) cudaEventSynchronize(static_cast<cudaEvent_t>(ready_event));
                (void) cudaGetLastError();
            }
            (void) cudaEventDestroy(static_cast<cudaEvent_t>(ready_event));
            (void) cudaGetLastError();
        };
        if (device >= 0) {
            ScopedCudaDevice on(device, false);
            sync_and_destroy();
        } else {
            sync_and_destroy();
        }
        ready_event = nullptr;
    }
    if (pinned_tail != nullptr) {
        if (device >= 0) {
            ScopedCudaDevice on(device, false);
            (void) cudaFreeHost(pinned_tail);
            (void) cudaGetLastError();
        } else {
            (void) cudaFreeHost(pinned_tail);
            (void) cudaGetLastError();
        }
        pinned_tail = nullptr;
        pinned_tail_bytes = 0;
    }
    device = -1;
    upto = 0;
}

bool conversation_draft_kv_capture_begin(const QsaState& st, const ModelGeometry& g, int64_t upto,
                                         int device, void* compute_stream, DraftKvAsyncCapture& out,
                                         bool& fallback_to_sync, std::string& error) {
    out.release();
    fallback_to_sync = false;
    if (st.shared_kv || st.kv_mode != 0 || st.host.present()) {
        fallback_to_sync = true;
        return false;
    }
    Layout l{};
    if (!layout(st, g, upto, false, l, error)) return false;
    if (!valid(st, l, upto, error)) return false;

    const auto src = pools(st);
    const std::array<size_t, 4> sizes = {l.data, l.value_data, l.scales, l.value_scales};
    for (size_t i = 0; i < 4; ++i) {
        if (sizes[i] > 0 && src[i] == nullptr) {
            error = "conversation snapshot: missing draft KV buffer";
            return false;
        }
    }

    int target_dev = device;
    if (target_dev < 0) {
        if (cudaGetDevice(&target_dev) != cudaSuccess) {
            (void) cudaGetLastError();
            fallback_to_sync = true;
            return false;
        }
    }
    ScopedCudaDevice on(target_dev, false);

    const int64_t whole_cells = (upto / l.page_size) * l.page_size;
    size_t tail_total = 0;
    std::array<size_t, 4> pref{};
    std::array<size_t, 4> tail{};
    std::array<size_t, 4> toff{};
    for (size_t i = 0; i < 4; ++i) {
        pref[i] = l.cells > 0 ? (sizes[i] / (size_t) l.cells) * (size_t) whole_cells : 0;
        tail[i] = sizes[i] - pref[i];
        toff[i] = tail_total;
        tail_total += tail[i];
    }

    out.device = target_dev;
    out.upto = upto;
    out.format = l.format;
    out.cells = l.cells;
    out.heads = g.n_head_kv;
    out.head_dim = g.head_dim;
    out.page_size = l.page_size;
    out.idx_dim = g.idx_key_dim;
    for (size_t i = 0; i < 4; ++i) out.src_ptrs[i] = src[i];
    out.total_bytes = sizes;
    out.prefix_bytes = pref;
    out.tail_bytes = tail;
    out.tail_offsets = toff;

    cudaStream_t cs = static_cast<cudaStream_t>(compute_stream);
    bool any_d2h_launched = false;
    auto abort_capture = [&]() {
        if (any_d2h_launched) {
            (void) cudaStreamSynchronize(cs);
            (void) cudaGetLastError();
        }
        out.release();
    };
    if (tail_total > 0) {
        if (cudaHostAlloc(reinterpret_cast<void**>(&out.pinned_tail), tail_total, cudaHostAllocPortable) != cudaSuccess) {
            (void) cudaGetLastError();
            out.release();
            fallback_to_sync = true;
            return false;
        }
        out.pinned_tail_bytes = tail_total;
        for (size_t i = 0; i < 4; ++i) {
            if (tail[i] == 0) continue;
            const cudaError_t ce = cudaMemcpyAsync(
                out.pinned_tail + toff[i], static_cast<const uint8_t*>(src[i]) + pref[i],
                tail[i], cudaMemcpyDeviceToHost, cs);
            if (ce != cudaSuccess) {
                error = std::string("conversation snapshot draft tail D2H: ") + cudaGetErrorString(ce);
                abort_capture();
                return false;
            }
            any_d2h_launched = true;
        }
    }

    cudaEvent_t ev = nullptr;
    cudaError_t ce = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
    if (ce != cudaSuccess) {
        error = std::string("conversation snapshot draft event create: ") + cudaGetErrorString(ce);
        abort_capture();
        return false;
    }
    ce = cudaEventRecord(ev, cs);
    if (ce != cudaSuccess) {
        (void) cudaEventDestroy(ev);
        (void) cudaGetLastError();
        error = std::string("conversation snapshot draft event record: ") + cudaGetErrorString(ce);
        abort_capture();
        return false;
    }
    out.ready_event = static_cast<void*>(ev);
    return true;
}

bool conversation_draft_kv_capture_finish(ConversationKv& image, DraftKvAsyncCapture& cap,
                                          std::string& error) {
    if (cap.device < 0) {
        error = "conversation snapshot: uninitialized DraftKvAsyncCapture";
        return false;
    }
    ScopedCudaDevice on(cap.device, false);
    image.format = cap.format;
    image.cells = cap.cells;
    image.heads = cap.heads;
    image.head_dim = cap.head_dim;
    image.page_size = cap.page_size;
    image.pooled_rows = 0;
    image.idx_dim = cap.idx_dim;
    image.dev_tag = 0;
    image.pooled.resize_for_overwrite(0);

    const std::array<ConversationBuffer*, 4> dst = {&image.k, &image.v, &image.k_scale, &image.v_scale};
    SharedKvPinnedD2hBatch d2h_batch(cap.device, /*force_double_buf=*/true);
    if (!d2h_batch.wait_event(cap.ready_event, error)) return false;

    for (size_t i = 0; i < 4; ++i) {
        dst[i]->resize_for_overwrite(cap.total_bytes[i]);
        if (cap.prefix_bytes[i] == 0) continue;
        const auto* base = static_cast<const uint8_t*>(cap.src_ptrs[i]);
        if (!dst[i]->visit(0, cap.prefix_bytes[i], [&](uint8_t* p, size_t n, size_t at) {
                return d2h_batch.enqueue_d2h(p, base + at, n, error);
            })) {
            return false;
        }
    }
    if (!d2h_batch.finish(error)) return false;

    if (cap.pinned_tail != nullptr && cap.pinned_tail_bytes > 0) {
        if (cap.ready_event != nullptr) {
            const cudaError_t se = cudaEventSynchronize(static_cast<cudaEvent_t>(cap.ready_event));
            if (se != cudaSuccess) {
                error = std::string("conversation snapshot draft tail sync: ") + cudaGetErrorString(se);
                return false;
            }
        }
        for (size_t i = 0; i < 4; ++i) {
            if (cap.tail_bytes[i] == 0) continue;
            const uint8_t* tsrc = cap.pinned_tail + cap.tail_offsets[i];
            if (!dst[i]->visit(cap.prefix_bytes[i], cap.tail_bytes[i], [&](uint8_t* p, size_t n, size_t at) {
                    std::memcpy(p, tsrc + (at - cap.prefix_bytes[i]), n);
                    return true;
                })) {
                return false;
            }
        }
    }
    return true;
}
#endif

#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
bool conversation_stream_hydrate_v2_to_sessions(
    const std::string& path,
    const SessionFileIdentity& id,
    const std::vector<StreamHydrateStageTarget>& targets,
    std::vector<int32_t>& out_tokens,
    std::vector<ConversationImageKey>& out_images,
    bool& out_cvec,
    std::string& error,
    const SessionReadLimits& limits,
    const SessionV2ReadOptions& v2_options,
    size_t slab_bytes,
    StreamHydrateGpuStats* stats) {
    if (stats) *stats = StreamHydrateGpuStats{};
    if (targets.empty()) { error = "stream hydrate gpu: empty stage targets"; return false; }
    for (const auto& t : targets) {
        if (!t.session || !t.geom) { error = "stream hydrate gpu: null target session/geometry"; return false; }
    }

    struct StageGpuCtx {
        int dev = 0;
        cudaStream_t restore_stream = nullptr;
        cudaEvent_t slab_ev[2] = {nullptr, nullptr};
        bool slab_pending[2] = {false, false};
        bool slab_touched[2] = {false, false};
        void* dev_scratch = nullptr;
        size_t dev_scratch_bytes = 0;
        bool use_scatter = false;
        int64_t n_pages = 0;
        std::vector<SharedKvPageRun> runs;
        std::vector<std::array<size_t, 5>> main_part_bytes;
        std::array<size_t, 5> draft_part_bytes{};
        bool has_validated_draft = false;
        // Partial-page carry buffer per (layer, part) for pages straddling 64 MiB slab boundaries
        struct CarryKey {
            uint32_t layer = 0;
            uint32_t part = 0;
            bool is_draft = false;
            std::vector<uint8_t> buf;
            uint64_t page_idx = 0;
            bool active = false;
        };
        std::vector<CarryKey> carries;
        CarryKey& get_carry(uint32_t layer, uint32_t part, bool is_draft) {
            for (auto& c : carries) {
                if (c.layer == layer && c.part == part && c.is_draft == is_draft) return c;
            }
            carries.push_back(CarryKey{layer, part, is_draft, {}, 0, false});
            return carries.back();
        }
    };

    std::vector<StageGpuCtx> gctx(targets.size());
    struct CtxCleaner {
        std::vector<StageGpuCtx>& v;
        ~CtxCleaner() {
            for (auto& c : v) {
                ScopedCudaDevice on(c.dev, false);
                if (c.restore_stream) { (void) cudaStreamSynchronize(c.restore_stream); }
                if (c.dev_scratch) { (void) cudaFree(c.dev_scratch); c.dev_scratch = nullptr; }
                for (int s = 0; s < 2; ++s) {
                    if (c.slab_ev[s]) { (void) cudaEventDestroy(c.slab_ev[s]); c.slab_ev[s] = nullptr; }
                }
                if (c.restore_stream) { (void) cudaStreamDestroy(c.restore_stream); c.restore_stream = nullptr; }
            }
        }
    } cleaner{gctx};

    for (size_t s = 0; s < targets.size(); ++s) {
        gctx[s].dev = targets[s].device;
        ScopedCudaDevice on(gctx[s].dev, false);
        if (cudaStreamCreateWithFlags(&gctx[s].restore_stream, cudaStreamNonBlocking) != cudaSuccess) {
            error = "stream hydrate gpu: cudaStreamCreateWithFlags failed";
            return false;
        }
        for (int b = 0; b < 2; ++b) {
            if (cudaEventCreateWithFlags(&gctx[s].slab_ev[b], cudaEventDisableTiming) != cudaSuccess) {
                error = "stream hydrate gpu: cudaEventCreateWithFlags failed";
                return false;
            }
        }
    }

    auto ensure_dev_scratch = [&](StageGpuCtx& ctx, size_t need_bytes) -> bool {
        if (ctx.dev_scratch && ctx.dev_scratch_bytes >= need_bytes) return true;
        ScopedCudaDevice on(ctx.dev, false);
        if (ctx.dev_scratch) {
            (void) cudaStreamSynchronize(ctx.restore_stream);
            (void) cudaFree(ctx.dev_scratch);
            ctx.dev_scratch = nullptr;
            ctx.dev_scratch_bytes = 0;
        }
        size_t free_b = 0, tot_b = 0;
        (void) cudaMemGetInfo(&free_b, &tot_b);
        const size_t cap = (free_b >= (size_t(2560) << 20)) ? (size_t(64) << 20)
                         : (free_b >= (size_t(1200) << 20)) ? (size_t(16) << 20)
                                                            : (size_t(4) << 20);
        const size_t alloc_b = std::max<size_t>(4096u, std::min(need_bytes, cap));
        if (cudaMalloc(&ctx.dev_scratch, alloc_b) != cudaSuccess || !ctx.dev_scratch) {
            (void) cudaGetLastError();
            return false;
        }
        ctx.dev_scratch_bytes = alloc_b;
        return true;
    };

    uint64_t scatter_launches = 0;
    uint64_t direct_h2d_calls = 0;
    std::vector<stream_hydrate_detail::StageMetaDesc> stage_metas;
    int64_t seq_upto = 0;

    StreamDirectSlabRing ring(slab_bytes);
    stream_hydrate_detail::StreamReadCallbacks cb;

    // Synchronize ALL touched GPU restore_streams before reusing ring slab `slab_idx`.
    cb.on_before_reuse_slab = [&](int slab_idx, std::string& err) -> bool {
        for (auto& c : gctx) {
            if (c.slab_pending[slab_idx]) {
                ScopedCudaDevice on(c.dev, false);
                const cudaError_t se = cudaEventSynchronize(c.slab_ev[slab_idx]);
                c.slab_pending[slab_idx] = false;
                if (se != cudaSuccess) {
                    err = std::string("stream hydrate gpu: slab event sync failed: ") + cudaGetErrorString(se);
                    return false;
                }
            }
            c.slab_touched[slab_idx] = false;
        }
        return true;
    };

    cb.on_meta_ready = [&](const std::vector<int32_t>& top_ids,
                           const std::vector<stream_hydrate_detail::StageMetaDesc>& descs,
                           std::vector<SavedConversation>&,
                           std::string& err) -> bool {
        if (descs.size() != targets.size()) {
            err = "stream hydrate gpu: stage count mismatch between file and targets";
            return false;
        }
        stage_metas = descs;
        out_tokens = top_ids;
        out_images = descs[0].live.imgs;
        out_cvec = descs[0].cvec;
        seq_upto = static_cast<int64_t>(top_ids.size());

        for (size_t s = 0; s < targets.size(); ++s) {
            SessionState& ss = *targets[s].session;
            const ModelGeometry& g = *targets[s].geom;
            const auto& sd = descs[s];
            if (seq_upto < 0 || seq_upto > ss.max_cells) {
                err = "stream hydrate gpu: token count exceeds session max_cells";
                return false;
            }
            if (ss.qsa_alloc < 0 || (ss.qsa_alloc > 0 && !ss.qsa_states)) {
                err = "stream hydrate gpu: invalid target session QSA state";
                return false;
            }
            gctx[s].main_part_bytes.assign(static_cast<size_t>(ss.qsa_alloc), std::array<size_t, 5>{});
            gctx[s].draft_part_bytes = {};
            gctx[s].has_validated_draft = false;

            auto validate_kv_layer = [&](const stream_hydrate_detail::StageMetaDesc::KvMeta& km,
                                         const QsaState& qst, bool index,
                                         std::array<size_t, 5>& out_sizes) -> bool {
                if (is_vram_only_mtp_ring(qst) || (km.format & kFormatCompactMtpRing) != 0) {
                    err = "stream hydrate gpu: VRAM-only/compact MTP ring requires standard fallback";
                    return false;
                }
                Layout lay{};
                if (!layout(qst, g, seq_upto, index, lay, err)) return false;
                if (!valid(qst, lay, seq_upto, err)) return false;
                const bool idx_ok = index ? (km.idx_dim == g.idx_key_dim)
                                          : (km.idx_dim == 0 || km.idx_dim == g.idx_key_dim);
                if (km.format != lay.format || km.cells != lay.cells || km.heads != g.n_head_kv ||
                    km.head_dim != g.head_dim || km.page_size != lay.page_size ||
                    km.pooled_rows != lay.pooled_rows || !idx_ok) {
                    err = "stream hydrate gpu: incompatible K/V geometry or format";
                    return false;
                }
                const std::array<size_t, 5> expected = {
                    lay.data, lay.value_data, lay.scales, lay.value_scales, lay.pooled
                };
                const auto dsts = pools(qst);
                for (size_t p = 0; p < 5u; ++p) {
                    if (km.sizes[p] != expected[p]) {
                        err = "stream hydrate gpu: invalid K/V payload size";
                        return false;
                    }
                    if (expected[p] > 0) {
                        if (qst.shared_kv && qst.shared_kv->arena) {
                            const int arr_idx = (p == 4u) ? kSharedKvIdxPooledArray : static_cast<int>(p);
                            const size_t pb = qst.shared_kv->arena->array_page_bytes[arr_idx];
                            if (pb == 0 || (expected[p] % pb) != 0) {
                                err = "stream hydrate gpu: SharedKvArena page byte mismatch";
                                return false;
                            }
                        } else if (!dsts[p]) {
                            err = "stream hydrate gpu: missing target K/V state buffer";
                            return false;
                        }
                    }
                }
                out_sizes = expected;
                return true;
            };

            size_t main_layers_seen = 0;
            for (size_t idx = 0; idx < sd.kv.size(); ++idx) {
                const auto& km = sd.kv[idx];
                if (stream_hydrate_detail::is_draft_kv_meta(sd, idx)) {
                    if (targets[s].draft != nullptr) {
                        if (!validate_kv_layer(km, *targets[s].draft, /*index=*/false, gctx[s].draft_part_bytes)) {
                            return false;
                        }
                        gctx[s].has_validated_draft = true;
                    }
                    continue;
                }
                if (static_cast<int64_t>(idx) >= ss.qsa_alloc) {
                    err = "stream hydrate gpu: QSA layer count exceeds session qsa_alloc";
                    return false;
                }
                const QsaState& qst = ss.qsa_states[static_cast<size_t>(ss.qsa_ord0) + idx];
                if (!validate_kv_layer(km, qst, /*index=*/true, gctx[s].main_part_bytes[idx])) {
                    return false;
                }
                ++main_layers_seen;
            }
            if (main_layers_seen != static_cast<size_t>(ss.qsa_alloc)) {
                err = "stream hydrate gpu: QSA layer count mismatch between file and session";
                return false;
            }
        }

        for (size_t s = 0; s < targets.size(); ++s) {
            SessionState& ss = *targets[s].session;
            if (ss.qsa_alloc > 0) {
                const QsaState& q0 = ss.qsa_states[static_cast<size_t>(ss.qsa_ord0)];
                if (q0.shared_kv) {
                    ScopedCudaDevice on(gctx[s].dev, false);
                    shared_kv_release_from(*q0.shared_kv, 0, static_cast<void*>(gctx[s].restore_stream));
                    if (seq_upto > 0 &&
                        !shared_kv_prepare_write(*q0.shared_kv, 0, seq_upto,
                                                 static_cast<void*>(gctx[s].restore_stream), err)) {
                        return false;
                    }
                    const int64_t ps = strata::kernels::qsa_real_shapes().page_size;
                    gctx[s].n_pages = seq_upto > 0 ? (seq_upto + ps - 1) / ps : 0;
                    if (gctx[s].n_pages > 0 && q0.shared_kv->host_page_table != nullptr) {
                        if (!shared_kv_coalesce_runs(q0.shared_kv->host_page_table, gctx[s].n_pages,
                                                     gctx[s].runs, err)) {
                            return false;
                        }
                        if (gctx[s].runs.size() > 64) {
                            SharedKvBulkScatterEngine::CuFunction fn = nullptr;
                            SharedKvBulkScatterEngine::CuLaunchKernelFn lfn = nullptr;
                            if (SharedKvBulkScatterEngine::ensure_kernel(gctx[s].dev, fn, lfn)) {
                                gctx[s].use_scatter = true;
                            }
                        }
                    }
                }
            }
        }
        return true;
    };

    cb.on_stage_state_ready = [&](size_t s, SavedConversation& stg, std::string& err) -> bool {
        if (!spill_v2_detail::decompress_conv_gdn_inplace(stg, err)) return false;
        ScopedCudaDevice on(gctx[s].dev, false);
        if (!conversation_checkpoint_restore(stg.live, *targets[s].session, *targets[s].geom, err)) {
            return false;
        }
        return true;
    };

    auto upload_shared_pages = [&](StageGpuCtx& ctx, int slab_idx, const QsaState& qst, int arr_idx,
                                   uint64_t page_start, uint64_t n_pages, const uint8_t* src_ptr,
                                   std::string& err) -> bool {
        if (n_pages == 0) return true;
        const SharedKvBinding& b = *qst.shared_kv;
        const size_t pb = b.arena->array_page_bytes[arr_idx];
        uint8_t* dst_base = static_cast<uint8_t*>(b.arena->layer_array_ptr(qst.shared_kv_layer_idx, arr_idx));
        if (pb == 0 || !dst_base) return true;
        const int64_t max_arr_pages = (arr_idx == kSharedKvIdxPooledArray) ? ctx.n_pages : ctx.n_pages;
        if (static_cast<int64_t>(page_start) >= max_arr_pages) return true;
        const uint64_t clamped_pages = std::min<uint64_t>(n_pages, static_cast<uint64_t>(max_arr_pages) - page_start);
        if (clamped_pages == 0) return true;

        ScopedCudaDevice on(ctx.dev, false);
        // Count runs overlapping [page_start, page_start + clamped_pages)
        if (ctx.use_scatter && b.dev_page_table != nullptr && clamped_pages > 1) {
            const size_t total_b = static_cast<size_t>(clamped_pages) * pb;
            if (ensure_dev_scratch(ctx, total_b)) {
                if (ctx.dev_scratch_bytes < pb) {
                    err = "stream hydrate gpu: device scratch smaller than K/V page size";
                    return false;
                }
                const size_t max_pages = ctx.dev_scratch_bytes / pb;
                uint64_t done = 0;
                while (done < clamped_pages) {
                    const uint64_t batch_p = std::min<uint64_t>(max_pages, clamped_pages - done);
                    const size_t batch_b = static_cast<size_t>(batch_p) * pb;
                    const cudaError_t ce = cudaMemcpyAsync(ctx.dev_scratch, src_ptr + done * pb, batch_b,
                                                           cudaMemcpyHostToDevice, ctx.restore_stream);
                    if (ce != cudaSuccess) {
                        err = std::string("stream hydrate gpu: bulk H2D failed: ") + cudaGetErrorString(ce);
                        return false;
                    }
                    ++direct_h2d_calls;
                    if (!SharedKvBulkScatterEngine::launch_scatter(
                            ctx.dev, ctx.dev_scratch, dst_base, b.dev_page_table,
                            static_cast<int64_t>(page_start + done),
                            static_cast<uint32_t>(batch_p), static_cast<uint32_t>(pb),
                            ctx.restore_stream, err)) {
                        return false;
                    }
                    ++scatter_launches;
                    done += batch_p;
                }
                ctx.slab_touched[slab_idx] = true;
                return true;
            }
        }
        // Coalesced direct H2D runs (<= 64 runs or single straddling page)
        uint64_t p = 0;
        while (p < clamped_pages) {
            const int32_t phys0 = b.host_page_table[page_start + p];
            if (phys0 < 0) { ++p; continue; }
            uint64_t run = 1;
            while (p + run < clamped_pages && b.host_page_table[page_start + p + run] == phys0 + static_cast<int32_t>(run)) {
                ++run;
            }
            const cudaError_t ce = cudaMemcpyAsync(
                dst_base + static_cast<size_t>(phys0) * pb,
                src_ptr + p * pb,
                static_cast<size_t>(run) * pb,
                cudaMemcpyHostToDevice, ctx.restore_stream);
            if (ce != cudaSuccess) {
                err = std::string("stream hydrate gpu: coalesced H2D failed: ") + cudaGetErrorString(ce);
                return false;
            }
            ++direct_h2d_calls;
            p += run;
        }
        ctx.slab_touched[slab_idx] = true;
        return true;
    };

    cb.on_kv_slice = [&](int slab_idx, uint32_t s, uint32_t l, uint32_t part, bool is_draft,
                         uint64_t logical_off, const uint8_t* slab_ptr, size_t len, std::string& err) -> bool {
        if (len == 0) return true;
        SessionState& ss = *targets[s].session;
        const QsaState* qst = nullptr;
        if (is_draft) {
            qst = targets[s].draft;
            if (!qst) return true; // optional draft layer skipped if target has no draft
        } else {
            if (static_cast<int64_t>(l) >= ss.qsa_alloc) {
                err = "stream hydrate gpu: QSA layer index out of range";
                return false;
            }
            qst = &ss.qsa_states[static_cast<size_t>(ss.qsa_ord0) + l];
        }

        if (qst->shared_kv && qst->shared_kv->arena) {
            const int arr_idx = (part == 4u) ? kSharedKvIdxPooledArray : static_cast<int>(part);
            const size_t pb = qst->shared_kv->arena->array_page_bytes[arr_idx];
            if (pb == 0) return true;

            auto& carry = gctx[s].get_carry(l, part, is_draft);
            const uint8_t* cur_ptr = slab_ptr;
            uint64_t cur_off = logical_off;
            size_t rem = len;

            // Complete any partial page carried over from the previous slab edge
            if (carry.active) {
                if (cur_off != carry.page_idx * static_cast<uint64_t>(pb) + carry.buf.size()) {
                    err = "stream hydrate gpu: non-contiguous partial-page carry offset";
                    return false;
                }
                const size_t need = pb - carry.buf.size();
                const size_t take = std::min(rem, need);
                carry.buf.insert(carry.buf.end(), cur_ptr, cur_ptr + take);
                cur_ptr += take;
                cur_off += take;
                rem -= take;
                if (carry.buf.size() == pb) {
                    if (!upload_shared_pages(gctx[s], slab_idx, *qst, arr_idx, carry.page_idx, 1,
                                             carry.buf.data(), err)) {
                        return false;
                    }
                    // carry.buf lives on host vector; sync stream before reusing carry.buf next slab
                    ScopedCudaDevice on(gctx[s].dev, false);
                    const cudaError_t sy = cudaStreamSynchronize(gctx[s].restore_stream);
                    if (sy != cudaSuccess) {
                        err = std::string("stream hydrate gpu: carry page sync failed: ") + cudaGetErrorString(sy);
                        return false;
                    }
                    carry.buf.clear();
                    carry.active = false;
                }
            }
            // If cur_off is mid-page (unaligned section start), buffer into carry
            const size_t mis = static_cast<size_t>(cur_off % pb);
            if (rem > 0 && mis != 0) {
                const size_t take = std::min(rem, pb - mis);
                carry.page_idx = cur_off / pb;
                carry.buf.assign(mis, 0);
                carry.buf.insert(carry.buf.end(), cur_ptr, cur_ptr + take);
                carry.active = true;
                cur_ptr += take;
                cur_off += take;
                rem -= take;
                if (carry.buf.size() == pb) {
                    if (!upload_shared_pages(gctx[s], slab_idx, *qst, arr_idx, carry.page_idx, 1,
                                             carry.buf.data(), err)) {
                        return false;
                    }
                    ScopedCudaDevice on(gctx[s].dev, false);
                    (void) cudaStreamSynchronize(gctx[s].restore_stream);
                    carry.buf.clear();
                    carry.active = false;
                }
            }
            // Bulk upload all complete pages directly from the cudaHostRegisterPortable ring slab!
            const uint64_t full_pages = rem / pb;
            if (full_pages > 0) {
                if (!upload_shared_pages(gctx[s], slab_idx, *qst, arr_idx, cur_off / pb, full_pages,
                                         cur_ptr, err)) {
                    return false;
                }
                const size_t consumed = static_cast<size_t>(full_pages * pb);
                cur_ptr += consumed;
                cur_off += consumed;
                rem -= consumed;
            }
            // Stash trailing partial page (< pb) for next slab
            if (rem > 0) {
                carry.page_idx = cur_off / pb;
                carry.buf.assign(cur_ptr, cur_ptr + rem);
                carry.active = true;
            }
            return true;
        }

        // Non-SharedKvArena layer (contiguous VRAM or host-mapped MTP draft)
        if (is_vram_only_mtp_ring(*qst)) {
            err = "stream hydrate gpu: VRAM-only MTP ring cannot stream linearly";
            return false;
        }
        if (part >= 5u) {
            err = "stream hydrate gpu: invalid K/V part index";
            return false;
        }
        const size_t dst_bytes = is_draft
            ? (gctx[s].has_validated_draft ? gctx[s].draft_part_bytes[part] : size_t(0))
            : (l < gctx[s].main_part_bytes.size() ? gctx[s].main_part_bytes[l][part] : size_t(0));
        if (logical_off > dst_bytes || len > dst_bytes - static_cast<size_t>(logical_off)) {
            err = "stream hydrate gpu: K/V slice write out of bounds";
            return false;
        }
        const auto dsts = pools(*qst);
        if (part >= dsts.size() || !dsts[part]) {
            err = "stream hydrate gpu: missing target K/V buffer";
            return false;
        }
        const bool dst_is_host = (qst->kv_mode != 0 && qst->host.present() && part < 4u);
        if (dst_is_host) {
            if (uint8_t* const host_dst = resolve_host_cpu_ptr(
                    *qst, part, dsts[part], static_cast<size_t>(logical_off), len)) {
                if (len > 0) std::memcpy(host_dst, slab_ptr, len);
                return true;
            }
        }
        ScopedCudaDevice on(gctx[s].dev, false);
        const cudaError_t ce = cudaMemcpyAsync(static_cast<uint8_t*>(dsts[part]) + logical_off,
                                               slab_ptr, len,
                                               dst_is_host ? cudaMemcpyDefault : cudaMemcpyHostToDevice,
                                               gctx[s].restore_stream);
        if (ce != cudaSuccess) {
            err = std::string("stream hydrate gpu: contiguous H2D failed: ") + cudaGetErrorString(ce);
            return false;
        }
        ++direct_h2d_calls;
        gctx[s].slab_touched[slab_idx] = true;
        return true;
    };

    cb.on_slab_dispatched = [&](int slab_idx, std::string& err) -> bool {
        for (auto& c : gctx) {
            if (c.slab_touched[slab_idx]) {
                ScopedCudaDevice on(c.dev, false);
                const cudaError_t re = cudaEventRecord(c.slab_ev[slab_idx], c.restore_stream);
                if (re != cudaSuccess) {
                    err = std::string("stream hydrate gpu: cudaEventRecord failed: ") + cudaGetErrorString(re);
                    return false;
                }
                c.slab_pending[slab_idx] = true;
                c.slab_touched[slab_idx] = false;
            }
        }
        return true;
    };

    cb.on_finish = [&](std::string& err) -> bool {
        for (size_t s = 0; s < gctx.size(); ++s) {
            for (const auto& carry : gctx[s].carries) {
                if (carry.active) {
                    err = "stream hydrate gpu: trailing partial-page bytes left in carry buffer";
                    return false;
                }
            }
            ScopedCudaDevice on(gctx[s].dev, false);
            SessionState& ss = *targets[s].session;
            const ModelGeometry& g = *targets[s].geom;
            if (seq_upto > 0 && ss.qsa_alloc > 0) {
                const size_t logical_row = static_cast<size_t>(seq_upto) / strata::kernels::qsa_real_shapes().idx_block;
                for (int64_t j = 0; j < ss.qsa_alloc; ++j) {
                    const QsaState& q = ss.qsa_states[static_cast<size_t>(ss.qsa_ord0 + j)];
                    if (q.idx_pooled == nullptr || q.idx_dead == nullptr) continue;
                    const int32_t skv_phys = q.shared_kv
                        ? shared_kv_exclusive_phys_page(*q.shared_kv, static_cast<int64_t>(logical_row))
                        : 0;
                    if (q.shared_kv && skv_phys < 0) continue;
                    const size_t row = q.shared_kv ? static_cast<size_t>(skv_phys) : logical_row;
                    if (row >= static_cast<size_t>(q.idx_pooled_rows)) continue;
                    if (q.idx_pooled_fp8) {
                        uint8_t* dst8 = reinterpret_cast<uint8_t*>(q.idx_pooled) + row * static_cast<size_t>(g.idx_key_dim);
                        strata::kernels::copy_f32_to_f8(q.idx_dead, dst8, g.idx_key_dim, gctx[s].restore_stream);
                    } else if (q.idx_pooled_fp16) {
                        uint16_t* dst16 = reinterpret_cast<uint16_t*>(q.idx_pooled) + row * static_cast<size_t>(g.idx_key_dim);
                        strata::kernels::copy_f32_to_f16(q.idx_dead, dst16, g.idx_key_dim, gctx[s].restore_stream);
                    } else {
                        const cudaError_t ce = cudaMemcpyAsync(
                            q.idx_pooled + row * static_cast<size_t>(g.idx_key_dim), q.idx_dead,
                            static_cast<size_t>(g.idx_key_dim) * sizeof(float),
                            cudaMemcpyDeviceToDevice, gctx[s].restore_stream);
                        if (ce != cudaSuccess) {
                            err = std::string("stream hydrate gpu: idx_dead stamp failed: ") + cudaGetErrorString(ce);
                            return false;
                        }
                    }
                }
            }
            const cudaError_t sy = cudaStreamSynchronize(gctx[s].restore_stream);
            if (sy != cudaSuccess) {
                err = std::string("stream hydrate gpu: final sync failed: ") + cudaGetErrorString(sy);
                return false;
            }
            for (int64_t j = 0; j < ss.qsa_alloc; ++j) {
                const QsaState& q = ss.qsa_states[static_cast<size_t>(ss.qsa_ord0 + j)];
                if (!q.shared_kv && !refresh_residency(q, *targets[s].geom, seq_upto, err)) return false;
            }
            if (targets[s].draft && !targets[s].draft->shared_kv) {
                if (!refresh_residency(*targets[s].draft, *targets[s].geom, seq_upto, err)) return false;
            }
        }
        return true;
    };

    stream_hydrate_detail::StreamReadSummary sum;
    if (!stream_hydrate_detail::stream_read_v2_staged(path, id, ring, limits, v2_options, cb, sum, error)) {
        return false;
    }
    if (stats) {
        stats->bytes_read = sum.bytes_read;
        stats->slabs_streamed = sum.slabs_streamed;
        stats->scatter_launches = scatter_launches;
        stats->direct_h2d_calls = direct_h2d_calls;
        stats->peak_ring_bytes = sum.peak_ring_bytes;
        stats->used_direct_io = sum.used_direct_io;
        stats->ring_cuda_pinned = sum.ring_cuda_pinned;
    }
    return true;
}
#endif

} // namespace strata::core
