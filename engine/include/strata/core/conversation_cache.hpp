// CPU-only ownership and matching policy for --serve's parked conversations.
// Token equality, image identity, and steering mode are all required for reuse.
#pragma once

#include "strata/core/conversation_buffer.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#ifdef STRATA_Q4_OPT
#include <cmath>
#endif
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#ifdef STRATA_Q4_OPT
#include <mutex>
#endif
#include <mutex>
#include <string>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>
#include <vector>

#include <cstdio>
#include <cstdlib>

#if defined(__GLIBC__)
#include <dlfcn.h>
#include <malloc.h>
#endif

namespace strata::core {

/// #5697: hands the memory this process freed back to the system where the C library keeps it in its heap (glibc:
/// malloc_trim, every arena; freed pages inside the heap are released, not only its top).  MemAvailable, which the
/// RAM gates read, counts only what was handed back.  False where there is no such call (Windows, macOS, musl: their
/// allocators return large blocks on free).  Costs a walk over the heap's free chunks: call it when RAM is short.
inline bool release_free_heap() {
#if defined(__GLIBC__)
    static const bool jemalloc_purge = [] {
        const char* v = std::getenv("STRATA_CONV_JEMALLOC_PURGE");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    if (jemalloc_purge) {
        using mallctl_fn = int (*)(const char*, void*, std::size_t*, void*, std::size_t);
        static const mallctl_fn fn = reinterpret_cast<mallctl_fn>(::dlsym(RTLD_DEFAULT, "mallctl"));
        if (fn != nullptr) {
            unsigned narenas = 0;
            std::size_t sz = sizeof(narenas);
            if (fn("arenas.narenas", &narenas, &sz, nullptr, 0) == 0 && narenas > 0) {
                char cmd[64];
                std::snprintf(cmd, sizeof(cmd), "arena.%u.purge", narenas);
                if (fn(cmd, nullptr, nullptr, nullptr, 0) == 0) return true;
            }
            if (fn("arena.4096.purge", nullptr, nullptr, nullptr, 0) == 0) return true;
        }
    }
    ::malloc_trim(0);
    return true;
#else
    return false;
#endif
}

struct ConversationImageKey {
    int64_t start = 0;
    uint64_t hash = 0;
    bool operator==(const ConversationImageKey&) const = default;
};

#ifdef STRATA_Q4_OPT
/// Immutable checkpoint payload shared across main_ss, batch slots, BYIELD, gave_back,
/// and ConversationCache under STRATA_ZERO_COPY_CKPT=1. Copying a ConversationCheckpoint handle
/// bumps an atomic refcount (~10 ns) instead of memcpy'ing 62.8 MiB GDN host buffers.
struct ConvCheckpointPayload {
    std::vector<int32_t> ids;
    std::shared_ptr<const std::vector<int32_t>> shared_ids;
    std::vector<ConversationImageKey> imgs;
    std::vector<uint8_t> gdn, ple, tails, dead, block_pos;
    mutable std::vector<uint16_t> dead_fp16;
    uint64_t dev_tag = 0;
    uint64_t gdn_mutation_gen = 0;
    bool gdn_quantized_clean = false;
    std::vector<std::shared_ptr<const ConvCheckpointPayload>> stage_parts;

    const std::vector<int32_t>& ids_ref() const noexcept {
        return shared_ids ? *shared_ids : ids;
    }

    size_t bytes(bool count_shared_ids = true) const noexcept {
        size_t n = ids.capacity() * sizeof(int32_t) +
                   imgs.capacity() * sizeof(ConversationImageKey) +
                   gdn.capacity() + ple.capacity() + tails.capacity() + dead.capacity() + block_pos.capacity() +
                   dead_fp16.capacity() * sizeof(uint16_t) +
                   stage_parts.capacity() * sizeof(std::shared_ptr<const ConvCheckpointPayload>);
        if (count_shared_ids && shared_ids) n += shared_ids->capacity() * sizeof(int32_t);
        for (const auto& p : stage_parts) {
            if (!p) continue;
            // Stage parts share `shared_ids`; avoid counting ids N times while keeping bytes() immutable.
            n += p->ids.capacity() * sizeof(int32_t) + p->imgs.capacity() * sizeof(ConversationImageKey) +
                 p->gdn.capacity() + p->ple.capacity() + p->tails.capacity() + p->dead.capacity() +
                 p->block_pos.capacity() + p->dead_fp16.capacity() * sizeof(uint16_t);
        }
        return n;
    }
};

/// Thread-safe recycler for immutable ConvCheckpointPayload buffers.
/// Buffers are returned ONLY via std::shared_ptr's custom deleter on refcount 1 -> 0 (acq_rel),
/// holding a weak_ptr to the pool so shutdown order is 100% UAF-free and 0 munmap faults occur on reuse.
class ConvCheckpointPayloadPool : public std::enable_shared_from_this<ConvCheckpointPayloadPool> {
public:
    explicit ConvCheckpointPayloadPool(bool on = false, size_t cap = 4) : on_(on), cap_(cap) {}

    void configure(bool on, size_t cap) {
        std::lock_guard<std::mutex> lk(mu_);
        on_ = on;
        cap_ = cap;
    }
    bool on() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return on_;
    }
    size_t cap() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return cap_;
    }
    size_t held() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        return free_.size();
    }
    uint64_t recycle_count() const noexcept { return recycles_.load(std::memory_order_relaxed); }
    uint64_t reuse_hits() const noexcept { return reuse_hits_.load(std::memory_order_relaxed); }

    std::unique_ptr<ConvCheckpointPayload> acquire_mutable() {
        std::lock_guard<std::mutex> lk(mu_);
        if (on_ && !free_.empty()) {
            auto p = std::move(free_.back());
            free_.pop_back();
            reuse_hits_.fetch_add(1, std::memory_order_relaxed);
            return p;
        }
        return std::make_unique<ConvCheckpointPayload>();
    }

    std::shared_ptr<const ConvCheckpointPayload> freeze(std::unique_ptr<ConvCheckpointPayload> mut) {
        if (!mut) return nullptr;
        ConvCheckpointPayload* raw = mut.release();
        std::weak_ptr<ConvCheckpointPayloadPool> wp = weak_from_this();
        return std::shared_ptr<const ConvCheckpointPayload>(
            raw, [wp](const ConvCheckpointPayload* cp) noexcept {
                auto* p = const_cast<ConvCheckpointPayload*>(cp);
                if (auto pool = wp.lock()) {
                    pool->recycle(std::unique_ptr<ConvCheckpointPayload>(p));
                } else {
                    delete p;
                }
            });
    }

    void recycle(std::unique_ptr<ConvCheckpointPayload> p) noexcept {
        if (!p) return;
        // Release nested stage_parts BEFORE locking mu_ so their custom deleters can also call recycle() deadlock-free.
        p->stage_parts.clear();
        p->shared_ids.reset();
        p->ids.clear();
        p->imgs.clear();
        p->dead_fp16.clear();
        p->dev_tag = 0;
        p->gdn_mutation_gen = 0;
        p->gdn_quantized_clean = false;
        p->gdn.clear();
        p->ple.clear();
        p->tails.clear();
        p->dead.clear();
        p->block_pos.clear();
        if (p->gdn.capacity() == 0) return;
        std::lock_guard<std::mutex> lk(mu_);
        if (on_ && free_.size() < cap_) {
            free_.push_back(std::move(p));
            recycles_.fetch_add(1, std::memory_order_relaxed);
        }
    }

    size_t idle_bytes() const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        size_t n = 0;
        for (const auto& p : free_) if (p) n += p->bytes();
        return n;
    }

    size_t shrink(size_t want) noexcept {
        std::vector<std::unique_ptr<ConvCheckpointPayload>> drop;
        size_t given = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            while (!free_.empty() && given < want) {
                given += free_.back()->bytes();
                drop.push_back(std::move(free_.back()));
                free_.pop_back();
            }
        }
        return given;
    }

private:
    bool on_;
    size_t cap_;
    mutable std::mutex mu_;
    std::vector<std::unique_ptr<ConvCheckpointPayload>> free_;
    std::atomic<uint64_t> recycles_{0};
    std::atomic<uint64_t> reuse_hits_{0};
};
#endif

struct ConversationCheckpoint {
    std::vector<int32_t> ids;
    std::vector<ConversationImageKey> imgs;
    std::vector<uint8_t> gdn, ple, tails, dead, block_pos;
    mutable std::vector<uint16_t> dead_fp16;   // STRATA_CONV_CKPT_POOL: cached FP16 projection of `dead`
    uint64_t used = 0; // upstream root-pinned/LRU checkpoint retention
    // STRATA_CKPT_VRAM_SLOTS: the tag of the device copy of `gdn` (0: none).  Set by conversation_checkpoint_save, the
    // only writer of a checkpoint's GDN bytes besides a whole copy (which keeps them equal, so it keeps the tag).
    uint64_t dev_tag = 0;
    // A shared-prefix pin (the request key pin=N): this checkpoint is the read-only prefix many suffix queries branch
    // from, so retention never evicts it (conv_cache.hpp) and a parked conversation holding it stays parked.  A run-time
    // mark only: it is not in the session file, a request that pins the same prefix again sets it.
    bool pinned = false;
    // Phase 1A (STRATA_GDN_PARK_BF16_LZ4): track GPU compute mutation generation so unmutated cold leaves
    // are never re-quantized across repeated parks.
    uint64_t gdn_mutation_gen = 0;
    bool gdn_quantized_clean = false;
    // --prefill-pipe on a layer split: the plan a prompt segment [from, to) is read in - its chunk (0: none), the loan
    // its buffers were laid out for (which experts the prompt reads in place and which it streams: that sets bits
    // too), the pipe value it was planned with, whether it is one chunk and whether the plan changed the buffers'
    // chunks.  A periodic checkpoint taken inside such a segment keeps it, so a read that goes on from there reads the
    // rest in the same chunks with the same loan.  Run-time only, like `pinned` (a layer split saves no session files).
    struct PromptPlan {
        int64_t chunk = 0, from = -1, to = -1, lend = 0;
        double pipe = 0.0;
        bool single = false, chunked = false;
    } plan;
    // Ordinary layer-split checkpoints retain each device's running state.
    // Whole-session parking is currently single-GPU and rejects these parts.
    std::vector<ConversationCheckpoint> stage_parts;
#ifdef STRATA_Q4_OPT
    // Opt-in (STRATA_ZERO_COPY_CKPT=1): immutable shared payload handle.
    // Mutable per-slot metadata (`used`, `pinned`, `plan`, `shared_pos`, `turn_k_preserved`) stays here;
    // when `shared_payload != nullptr`, the owning vectors above remain empty so copy is an atomic refcount bump.
    std::shared_ptr<const ConvCheckpointPayload> shared_payload;
    int32_t shared_pos = 0;
    bool turn_k_preserved = false;

    bool is_shared() const noexcept { return shared_payload != nullptr; }
    int64_t token_count() const noexcept {
        return shared_payload ? static_cast<int64_t>(shared_payload->ids_ref().size())
                              : static_cast<int64_t>(ids.size());
    }
    const std::vector<int32_t>& ids_view() const noexcept {
        return shared_payload ? shared_payload->ids_ref() : ids;
    }
    const std::vector<ConversationImageKey>& imgs_view() const noexcept {
        return shared_payload ? shared_payload->imgs : imgs;
    }
    const std::vector<uint8_t>& gdn_view() const noexcept {
        return shared_payload ? shared_payload->gdn : gdn;
    }
    const std::vector<uint8_t>& ple_view() const noexcept {
        return shared_payload ? shared_payload->ple : ple;
    }
    const std::vector<uint8_t>& tails_view() const noexcept {
        return shared_payload ? shared_payload->tails : tails;
    }
    const std::vector<uint8_t>& dead_view() const noexcept {
        return shared_payload ? shared_payload->dead : dead;
    }
    const std::vector<uint8_t>& block_pos_view() const noexcept {
        return shared_payload ? shared_payload->block_pos : block_pos;
    }
    std::vector<uint16_t>& dead_fp16_mut_view() const noexcept {
        return shared_payload ? shared_payload->dead_fp16 : dead_fp16;
    }
    const std::vector<uint16_t>& dead_fp16_view() const noexcept {
        return shared_payload ? shared_payload->dead_fp16 : dead_fp16;
    }
    uint64_t dev_tag_view() const noexcept {
        return shared_payload ? shared_payload->dev_tag : dev_tag;
    }
    size_t stage_parts_count() const noexcept {
        return stage_parts.size();
    }
    ConversationCheckpoint stage_part_handle(size_t k) const {
        return stage_parts[k];
    }
#endif

    size_t bytes() const {
#ifdef STRATA_Q4_OPT
        if (shared_payload) {
            // Stage 0 owns the single shared_ids vector (count once); stage_parts alias it and must not double-count.
            const bool count_sids = !shared_payload->shared_ids || ids.empty();
            size_t n = shared_payload->bytes(count_sids) +
                       (shared_payload->shared_ids ? size_t(0) : ids.capacity() * sizeof(int32_t)) +
                       stage_parts.capacity() * sizeof(ConversationCheckpoint);
            if (!ids.empty() && shared_payload->shared_ids) {
                n += shared_payload->shared_ids->capacity() * sizeof(int32_t);
            }
            for (const auto& part : stage_parts) {
                if (part.shared_payload) {
                    const bool same_sids = shared_payload->shared_ids &&
                                           part.shared_payload->shared_ids == shared_payload->shared_ids;
                    n += part.shared_payload->bytes(!same_sids) +
                         part.ids.capacity() * sizeof(int32_t) +
                         part.stage_parts.capacity() * sizeof(ConversationCheckpoint);
                } else {
                    n += part.bytes();
                }
            }
            return n;
        }
#endif
        size_t n = ids.capacity() * sizeof(int32_t) + imgs.capacity() * sizeof(ConversationImageKey) +
               gdn.capacity() + ple.capacity() + tails.capacity() + dead.capacity() + block_pos.capacity() +
               dead_fp16.capacity() * sizeof(uint16_t) + stage_parts.capacity() * sizeof(ConversationCheckpoint);
        for (const auto& part : stage_parts) n += part.bytes();
        return n;
    }
};

#ifdef STRATA_Q4_OPT
/// Freeze a captured ConversationCheckpoint (including all stage_parts) into an immutable
/// shared_ptr<const ConvCheckpointPayload> backed by `pool` (zero memcpy; single shared_ids across stages).
inline ConversationCheckpoint freeze_shared_checkpoint(
    ConversationCheckpoint&& src,
    const std::shared_ptr<ConvCheckpointPayloadPool>& pool) {
    if (src.is_shared()) {
        for (auto& part : src.stage_parts) {
            part.used = src.used;
            part.pinned = src.pinned;
            part.turn_k_preserved = src.turn_k_preserved;
            part.plan = src.plan;
        }
        return std::move(src);
    }
    auto make_payload = [&](ConversationCheckpoint&& c,
                            const std::shared_ptr<const std::vector<int32_t>>& sids)
        -> std::shared_ptr<const ConvCheckpointPayload> {
        auto mut = pool ? pool->acquire_mutable() : std::make_unique<ConvCheckpointPayload>();
        mut->shared_ids = sids;
        mut->ids.clear();
        mut->imgs = std::move(c.imgs);
        mut->gdn = std::move(c.gdn);
        mut->ple = std::move(c.ple);
        mut->tails = std::move(c.tails);
        mut->dead = std::move(c.dead);
        mut->block_pos = std::move(c.block_pos);
        mut->dead_fp16 = std::move(c.dead_fp16);
        mut->dev_tag = c.dev_tag;
        mut->gdn_mutation_gen = c.gdn_mutation_gen;
        mut->gdn_quantized_clean = c.gdn_quantized_clean;
        mut->stage_parts.clear();
        return pool ? pool->freeze(std::move(mut))
                    : std::shared_ptr<const ConvCheckpointPayload>(std::move(mut));
    };

    auto sids = std::make_shared<std::vector<int32_t>>(src.ids);
    const int32_t pos = static_cast<int32_t>(sids->size());
    std::vector<ConversationCheckpoint> raw_parts = std::move(src.stage_parts);
    src.stage_parts.clear();

    auto root_mut = pool ? pool->acquire_mutable() : std::make_unique<ConvCheckpointPayload>();
    root_mut->shared_ids = sids;
    root_mut->ids.clear();
    root_mut->imgs = src.imgs;
    root_mut->gdn = std::move(src.gdn);
    root_mut->ple = std::move(src.ple);
    root_mut->tails = std::move(src.tails);
    root_mut->dead = std::move(src.dead);
    root_mut->block_pos = std::move(src.block_pos);
    root_mut->dead_fp16 = std::move(src.dead_fp16);
    root_mut->dev_tag = src.dev_tag;
    root_mut->gdn_mutation_gen = src.gdn_mutation_gen;
    root_mut->gdn_quantized_clean = src.gdn_quantized_clean;
    root_mut->stage_parts.clear();

    ConversationCheckpoint handle;
    handle.ids = std::move(src.ids);
    handle.imgs = std::move(src.imgs);
    handle.shared_payload = pool ? pool->freeze(std::move(root_mut))
                                 : std::shared_ptr<const ConvCheckpointPayload>(std::move(root_mut));
    handle.shared_pos = pos;
    handle.used = src.used;
    handle.pinned = src.pinned;
    handle.turn_k_preserved = src.turn_k_preserved;
    handle.plan = src.plan;
    handle.stage_parts.reserve(raw_parts.size());
    for (auto& part : raw_parts) {
        ConversationCheckpoint ph;
        ph.shared_payload = make_payload(std::move(part), sids);
        ph.shared_pos = pos;
        ph.used = src.used;
        ph.pinned = src.pinned;
        ph.turn_k_preserved = src.turn_k_preserved;
        ph.plan = src.plan;
        handle.stage_parts.push_back(std::move(ph));
    }
    return handle;
}
#endif

// Identity-layout K/V pages and completed indexer rows. For streamed layers the
// source is the authoritative host pool, NOT the replaceable VRAM slots.
struct ConversationKv {
    int format = 0;
    int64_t cells = 0, heads = 0, head_dim = 0, page_size = 0, pooled_rows = 0, idx_dim = 0;
    ConversationBuffer k, v, k_scale, v_scale, pooled;
    // STRATA_PARK_VRAM_MIB: the tag this layer's parts were recorded under in the park's VRAM slot (0: none).  Set by
    // conversation_kv_save; a restore that finds the slot copies from it instead of from the buffers above.
    uint64_t dev_tag = 0;
    // STRATA_PARK_VRAM_MIB: set while a background copy fills the buffers above from the slot; its deleter waits for
    // that copy and releases the slot.  This layer's own token (not shared): the layers outlive their image when they
    // are retained for the next park (ConversationCache::retain), and go in any order.  Last member: it goes before
    // any buffer.
    mutable std::shared_ptr<void> pending;
    size_t bytes() const {
        return k.bytes() + v.bytes() + k_scale.bytes() + v_scale.bytes() + pooled.bytes();
    }
};

struct ConversationKvReuse {
    std::vector<ConversationKv> kv;
    // Original image extent for validation, and the earliest subsequent rewrite.
    int64_t captured_tokens = 0, unchanged_tokens = 0;
    // With a layer split: the later stages' own retained K/V, one per stage, same extents (empty: none)
    std::vector<ConversationKvReuse> stages;
    // The conversation the image was captured from (the first stage's only): a park reuses it only for the prefix it
    // shares with the conversation then in the main session (a batch slot may have replaced that session's K/V since).
    std::vector<int32_t> ids;
#ifdef STRATA_WITH_LOOP
    // Loop execution mode compatibility key (0 when --loop-adapter is off; prevents cross-mode K/V reuse).
    uint64_t loop_key = 0;
#endif
    size_t bytes() const {
        size_t n = kv.capacity() * sizeof(ConversationKv) + stages.capacity() * sizeof(ConversationKvReuse) +
                   ids.capacity() * sizeof(int32_t);
        for (const auto& layer : kv) n += layer.bytes();
        for (const auto& s : stages) n += s.bytes();
        return n;
    }
};

// K21 (eviction-park crash): the new layout's kept-extent figures a retained K/V prefix is checked against.
// Filled by the caller from the layout it is about to save (conversation_kv_save) or from a fresh layout
// computation (conversation_kv_prefix_reusable); the predicate itself does no CUDA and reads no device pool.
struct ConversationKvPrefixLayout {
    std::array<size_t, 5> sizes{};   // the new layout's k, v, k_scale, v_scale, pooled bytes
    int64_t cells = 0, whole_cells = 0, page_size = 0, idx_block = 0;
    int format = 0, heads = 0, head_dim = 0, idx_dim = 0;
    bool index = false;
    bool idx_fp16 = false;   ///< pooled index rows are __half (STRATA_QSA_IDX_FP16): 2 B/elem, not 4
#ifdef STRATA_Q4_OPT
    bool idx_fp8 = false;    ///< pooled index rows are FP8 E4M3 (STRATA_QSA_IDX_FP8): 1 B/elem, not 2/4
#endif
    int64_t unchanged_tokens = 0;
};

// Whether a retained K/V image still holds the reusable prefix the new layout's kept extent would skip
// recopying.  A retained claim is trimmed by token prefix alone (limit_reuse / take_reuse_for); eviction,
// segment-pool reclaim or a re-carved state can leave a part shorter than that extent, or change the layout,
// AFTER the caller's token-count validation.  False (with `why`) means the prefix is lost: the caller degrades
// to a full cold re-park (unchanged_tokens = 0) instead of failing fatally with "missing reusable prefix".
// Only extent-INDEPENDENT geometry is compared (format / page_size / heads / head_dim / idx_dim): cells and
// pooled_rows grow with the conversation and are not a mismatch.  Pure CPU; never mutates the image.
inline bool conversation_kv_prefix_holds(const ConversationKv& image, const ConversationKvPrefixLayout& nl,
                                         std::string& why) {
    if (nl.unchanged_tokens <= 0) return true;   // a cold park keeps nothing: always reusable
    if (image.format != nl.format || image.page_size != nl.page_size || image.heads != nl.heads ||
        image.head_dim != nl.head_dim || image.idx_dim != nl.idx_dim) {
        why = "retained K/V layout/mode changed";
        return false;
    }
    const std::array<const ConversationBuffer*, 5> dst = {
        &image.k, &image.v, &image.k_scale, &image.v_scale, &image.pooled};
    for (size_t i = 0; i < dst.size(); ++i) {
        const size_t keep = i == 4
            ? (nl.index && nl.idx_block > 0
#ifdef STRATA_Q4_OPT
                   ? size_t(nl.unchanged_tokens / nl.idx_block) * size_t(nl.idx_dim) * (nl.idx_fp8 ? 1 : (nl.idx_fp16 ? 2 : 4))
#else
                   ? size_t(nl.unchanged_tokens / nl.idx_block) * size_t(nl.idx_dim) * (nl.idx_fp16 ? 2 : 4)
#endif
                   : 0)
            : (nl.cells ? (nl.sizes[i] / size_t(nl.cells)) * size_t(nl.whole_cells) : 0);
        if (keep > dst[i]->size()) {
            why = "retained K/V part " + std::to_string(i) + " shorter than the kept prefix";
            return false;
        }
    }
    return true;
}

/// Layer-split parking: each running checkpoint holds the first stage's state and, in `stage_parts`, one part per
/// later stage; a parked conversation keeps them in one image per stage.  `split` MOVES the checkpoints apart (no
/// running state is copied): the complete ones (a part for each of `stages` stages) into `stage0` and `parts[k]`,
/// every part carrying the checkpoint's ids / images / LRU stamp, the others aside; `merge` puts them back in their
/// original order.  merge(split(x)) == x.
struct ConversationCheckpointSplit {
    std::vector<ConversationCheckpoint> stage0;
    std::vector<std::vector<ConversationCheckpoint>> parts;   ///< [stage][checkpoint]
    std::vector<ConversationCheckpoint> rest;                 ///< not split (no complete set of stage parts)
    std::vector<bool> complete;                               ///< per original position: in stage0/parts or in rest
};

inline ConversationCheckpointSplit conversation_checkpoints_split(std::vector<ConversationCheckpoint>&& checks,
                                                                  size_t stages) {
    ConversationCheckpointSplit out;
    out.parts.resize(stages);
    out.complete.reserve(checks.size());
    size_t whole = 0;
    for (const auto& c : checks) {
#ifdef STRATA_Q4_OPT
        const bool complete = c.stage_parts_count() == stages;
#else
        const bool complete = c.stage_parts.size() == stages;
#endif
        out.complete.push_back(complete);
        whole += complete ? 1 : 0;
    }
    out.stage0.reserve(whole);
    out.rest.reserve(checks.size() - whole);
    for (auto& parts : out.parts) parts.reserve(whole);
    // Allocate and copy identity metadata before moving any running state.
    // If allocation fails, every input checkpoint remains usable by the caller.
    for (const auto& c : checks) {
#ifdef STRATA_Q4_OPT
        if (c.stage_parts_count() != stages) continue;
        if (c.is_shared()) {
            for (size_t k = 0; k < stages; ++k) {
                ConversationCheckpoint part = c.stage_parts[k];
                part.used = c.used;
                part.pinned = c.pinned;
                part.turn_k_preserved = c.turn_k_preserved;
                part.plan = c.plan;
                out.parts[k].push_back(std::move(part));
            }
            continue;
        }
#else
        if (c.stage_parts.size() != stages) continue;
#endif
        for (size_t k = 0; k < stages; ++k) {
            ConversationCheckpoint part;
            part.ids = c.ids; part.imgs = c.imgs; part.used = c.used; part.pinned = c.pinned;
#ifdef STRATA_Q4_OPT
            part.turn_k_preserved = c.turn_k_preserved;
            part.plan = c.plan;
#endif
            out.parts[k].push_back(std::move(part));
        }
    }
    size_t w = 0;
    for (auto& c : checks) {
#ifdef STRATA_Q4_OPT
        if (c.stage_parts_count() != stages) { out.rest.push_back(std::move(c)); continue; }
        if (c.is_shared()) {
            c.stage_parts.clear();
            out.stage0.push_back(std::move(c));
            ++w;
            continue;
        }
#else
        if (c.stage_parts.size() != stages) { out.rest.push_back(std::move(c)); continue; }
#endif
        for (size_t k = 0; k < stages; ++k) {
            auto& dst = out.parts[k][w];
            auto& src = c.stage_parts[k];
            dst.gdn = std::move(src.gdn); dst.dev_tag = src.dev_tag; dst.ple = std::move(src.ple);
            dst.tails = std::move(src.tails); dst.dead = std::move(src.dead);
            dst.block_pos = std::move(src.block_pos);
        }
        c.stage_parts.clear();
        out.stage0.push_back(std::move(c));
        ++w;
    }
    checks.clear();
    return out;
}

/// false (and `out` empty) when the parts do not line up: a stage with another number of checkpoints, or a part
/// whose ids differ from its checkpoint's.
inline bool conversation_checkpoints_merge(ConversationCheckpointSplit&& split, std::vector<ConversationCheckpoint>& out) {
    out.clear();
    for (const auto& p : split.parts)
        if (p.size() != split.stage0.size()) return false;
    size_t whole = 0, other = 0;
    for (bool c : split.complete) (c ? whole : other) += 1;
    if (!split.complete.empty() && (whole != split.stage0.size() || other != split.rest.size())) return false;
    if (split.complete.empty()) split.complete.assign(split.stage0.size(), true);   // a restored image: all whole
    for (size_t j = 0; j < split.stage0.size(); ++j)
        for (const auto& p : split.parts)
#ifdef STRATA_Q4_OPT
            if (p[j].ids_view() != split.stage0[j].ids_view()) return false;
#else
            if (p[j].ids != split.stage0[j].ids) return false;
#endif
    size_t w = 0, r = 0;
    for (bool c : split.complete) {
        if (!c) { out.push_back(std::move(split.rest[r++])); continue; }
        ConversationCheckpoint cp = std::move(split.stage0[w]);
        for (auto& p : split.parts) cp.stage_parts.push_back(std::move(p[w]));
        ++w;
        out.push_back(std::move(cp));
    }
    return true;
}

/// #2518: the checkpoints a slot carries for `live` - every one whose tokens are a strict prefix of it, in the
/// order given.  The retained checkpoints are a chain (each a prefix of the next), and a request that branches
/// inside the conversation resumes from the point it shares, which is usually NOT the longest checkpoint: the
/// deepest one diverges before it.  Keeping only the longest left the slot with nothing such a request could
/// start from.  An image prompt is not matched again by tokens alone, so it carries none.
inline std::vector<ConversationCheckpoint> conversation_checkpoints_prefixing(
        const std::vector<ConversationCheckpoint>& checks, const std::vector<int32_t>& live, bool image) {
    std::vector<ConversationCheckpoint> out;
    if (image) return out;
#ifdef STRATA_Q4_OPT
    for (const ConversationCheckpoint& c : checks) {
        const auto& cids = c.ids_view();
        if (cids.size() < live.size() && std::equal(cids.begin(), cids.end(), live.begin()))
            out.push_back(c);
    }
#else
    for (const ConversationCheckpoint& c : checks)
        if (c.ids.size() < live.size() && std::equal(c.ids.begin(), c.ids.end(), live.begin()))
            out.push_back(c);
#endif
    return out;
}

#ifdef STRATA_Q4_OPT
inline int conv_park_keep_ckpts() noexcept {
    const char* v = std::getenv("STRATA_CONV_PARK_KEEP_CKPTS");
    if (!v || v[0] == '\0') return 0;
    const int n = std::atoi(v);
    return n > 0 ? n : 0;
}

inline bool conv_ram_base_dedup_enabled() noexcept {
    const char* v = std::getenv("STRATA_CONV_RAM_BASE_DEDUP");
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

inline bool conv_admit_gdsf_enabled() noexcept {
    const char* v = std::getenv("STRATA_CONV_ADMIT_GDSF");
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

inline uint64_t nvme_flush_min_delta_tokens() noexcept {
    const char* v = std::getenv("STRATA_NVME_FLUSH_MIN_DELTA_TOKENS");
    if (!v || v[0] == '\0') return 0;
    const long long n = std::atoll(v);
    return n > 0 ? static_cast<uint64_t>(n) : 0;
}

/// Opt-in idle-dirty shadow sync (STRATA_IDLE_SHADOW_SYNC=1, default 0): writes dirty Tier-2 RAM
/// sessions once after idle threshold + min delta growth while keeping them hot in RAM.
inline bool nvme_idle_shadow_sync_enabled() noexcept {
    const char* v = std::getenv("STRATA_IDLE_SHADOW_SYNC");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

inline uint64_t nvme_shadow_idle_ms() noexcept {
    const char* v = std::getenv("STRATA_NVME_SHADOW_IDLE_SEC");
    if (!v || v[0] == '\0') return 1500ULL * 1000ULL; // 25 minutes default
    const long long s = std::atoll(v);
    return s >= 0 ? static_cast<uint64_t>(s) * 1000ULL : (1500ULL * 1000ULL);
}

inline uint64_t nvme_shadow_min_delta_tokens() noexcept {
    const char* v = std::getenv("STRATA_NVME_SHADOW_MIN_DELTA_TOKENS");
    if (!v || v[0] == '\0') return 16384ULL;
    const long long n = std::atoll(v);
    return n > 0 ? static_cast<uint64_t>(n) : 16384ULL;
}

inline int nvme_shutdown_flush_timeout_s() noexcept {
    const char* v = std::getenv("STRATA_NVME_SHUTDOWN_FLUSH_TIMEOUT_S");
    if (!v || v[0] == '\0') return 90;
    const int s = std::atoi(v);
    if (s <= 0) return 90;
    return std::min(s, 110);
}

/// Select which intermediate checkpoints to keep when parking under STRATA_CONV_PARK_KEEP_CKPTS=N.
/// N <= 0: keep all. N == 1: live only (0 unpinned checkpoints; explicit pinned checkpoints preserved).
/// N >= 2: live + root (earliest unpinned) + up to (N-2) deepest unpinned checkpoints + any pinned checkpoints.
inline std::vector<size_t> select_kept_checkpoint_indices(const std::vector<ConversationCheckpoint>& cps,
                                                          int keep_total) {
    std::vector<size_t> out;
    if (cps.empty()) return out;
    if (keep_total <= 0) {
        out.resize(cps.size());
        for (size_t i = 0; i < cps.size(); ++i) out[i] = i;
        return out;
    }
    std::vector<uint8_t> keep(cps.size(), 0);
    std::vector<size_t> unpinned;
    unpinned.reserve(cps.size());
    for (size_t i = 0; i < cps.size(); ++i) {
        if (cps[i].pinned || cps[i].turn_k_preserved) keep[i] = 1;
        else unpinned.push_back(i);
    }
    const size_t unpinned_budget = static_cast<size_t>(std::max(0, keep_total - 1));
    if (unpinned_budget > 0 && !unpinned.empty()) {
        std::sort(unpinned.begin(), unpinned.end(), [&](size_t a, size_t b) {
            if (cps[a].ids_view().size() != cps[b].ids_view().size()) return cps[a].ids_view().size() < cps[b].ids_view().size();
            return a < b;
        });
        // Always keep root (earliest/smallest unpinned checkpoint) first
        keep[unpinned.front()] = 1;
        size_t rem = unpinned_budget - 1;
        for (size_t k = unpinned.size(); k-- > 1 && rem > 0;) {
            keep[unpinned[k]] = 1;
            --rem;
        }
    }
    for (size_t i = 0; i < cps.size(); ++i) {
        if (keep[i]) out.push_back(i);
    }
    return out;
}

inline void prune_checkpoints_for_park(std::vector<ConversationCheckpoint>& cps, int keep_total) {
    if (keep_total <= 0 || cps.empty()) return;
    const auto kept = select_kept_checkpoint_indices(cps, keep_total);
    if (kept.size() == cps.size()) return;
    std::vector<ConversationCheckpoint> pruned;
    pruned.reserve(kept.size());
    for (size_t idx : kept) pruned.push_back(std::move(cps[idx]));
    cps = std::move(pruned);
}

/// Find the deepest valid checkpoint length `0 < ck_len <= req_pfx` in a slot's checkpoint list
/// with `stage_parts.size() == n_stages` and total prefill delta `(req_pfx - ck_len) + bin_len <= max_delta`.
/// Exact match `ck_len == req_pfx` is always preferred (even if `max_delta == 0` disables budget check).
inline int64_t badmit_find_slot_rewind_ckpt(const std::vector<ConversationCheckpoint>& checks,
                                            size_t n_stages, int64_t req_pfx,
                                            int64_t bin_len, int64_t max_delta) noexcept {
    if (req_pfx <= 0 || bin_len < 0) return 0;
    int64_t best = 0;
    for (const auto& c : checks) {
        if (c.stage_parts.size() != n_stages) continue;
        const int64_t cl = static_cast<int64_t>(c.ids_view().size());
        if (cl == req_pfx) return req_pfx;
        if (cl > 0 && cl < req_pfx && cl > best) {
            const int64_t rewound_delta = (req_pfx - cl) + bin_len;
            if (max_delta <= 0 || rewound_delta <= max_delta) best = cl;
        }
    }
    return best;
}
#endif

/// Checkpoint restore precondition audit & graceful MISS fallback policy.
/// Compiles identically with and without STRATA_Q4_OPT so host tests cover both builds.
struct CheckpointRestorePrecheck {
    bool ok = false;
    std::string reason;
};

inline CheckpointRestorePrecheck validate_checkpoint_restore_preconditions(
    const ConversationCheckpoint* ckpt,
    int64_t resume_tokens,
    size_t expected_stage_parts,
    bool cvec_matched,
    bool loop_matched = true,
    size_t available_checks = 0) {
    if (!cvec_matched) {
        return {false, "cvec mode mismatch invalidated checkpoints (resume=" + std::to_string(resume_tokens) + ")"};
    }
    if (!loop_matched) {
        return {false, "loop/LoRA mode mismatch invalidated checkpoints (resume=" + std::to_string(resume_tokens) + ")"};
    }
    if (ckpt == nullptr) {
        return {false, "null checkpoint for resume=" + std::to_string(resume_tokens) +
                           " (checks=" + std::to_string(available_checks) + ")"};
    }
#ifdef STRATA_Q4_OPT
    const auto& c_ids = ckpt->ids_view();
#else
    const auto& c_ids = ckpt->ids;
#endif
    if (static_cast<int64_t>(c_ids.size()) != resume_tokens) {
        return {false, "checkpoint ids length mismatch: got=" + std::to_string(c_ids.size()) +
                           " want=" + std::to_string(resume_tokens)};
    }
    if (ckpt->stage_parts.size() != expected_stage_parts) {
        return {false, "checkpoint stage_parts mismatch: got=" + std::to_string(ckpt->stage_parts.size()) +
                           " want=" + std::to_string(expected_stage_parts)};
    }
    for (size_t i = 0; i < expected_stage_parts; ++i) {
#ifdef STRATA_Q4_OPT
        const auto& p_ids = ckpt->stage_parts[i].ids_view();
#else
        const auto& p_ids = ckpt->stage_parts[i].ids;
#endif
        if (!p_ids.empty() && static_cast<int64_t>(p_ids.size()) != resume_tokens) {
            return {false, "checkpoint stage_part[" + std::to_string(i) + "] ids length mismatch: got=" +
                               std::to_string(p_ids.size()) + " want=" + std::to_string(resume_tokens)};
        }
    }
    return {true, {}};
}

/// True when a failed checkpoint restore can safely degrade to cold prefill (cache MISS)
/// rather than terminating the server process (false ONLY on sticky fatal GPU fault).
inline bool checkpoint_restore_can_fallback_to_miss(bool gpu_healthy) noexcept {
    return gpu_healthy;
}

/// Validate a checkpoint retained across BADMIT prefix reuse so empty or off-prefix checkpoints
/// can never poison a slot's checkpoint list.
template <typename TokenT>
inline bool badmit_kept_checkpoint_matches_prefix(const ConversationCheckpoint& c,
                                                  int64_t pfx_tokens,
                                                  const std::vector<TokenT>& prompt_ids) noexcept {
    if (pfx_tokens <= 0) return false;
#ifdef STRATA_Q4_OPT
    const auto& c_ids = c.ids_view();
#else
    const auto& c_ids = c.ids;
#endif
    if (c_ids.empty()) return false;
    if (static_cast<int64_t>(c_ids.size()) > pfx_tokens) return false;
    if (c_ids.size() > prompt_ids.size()) return false;
    for (size_t i = 0; i < c_ids.size(); ++i) {
        if (c_ids[i] != static_cast<int32_t>(prompt_ids[i])) return false;
    }
    return true;
}

struct SavedConversation {
    // Runtime compatibility only; NOT a model/weights identity or disk schema.
    std::array<int64_t, 18> geometry{};
    // The session's layer carve the image was captured from ([0, n_layers) on one GPU); restore requires the same.
    int64_t layer_lo = 0, layer_hi = 0;
    ConversationCheckpoint live;
    std::vector<ConversationCheckpoint> checkpoints;
    std::vector<ConversationKv> kv; // main layers followed by the draft layer
    bool cvec = true;
#ifdef STRATA_WITH_LOOP
    uint64_t loop_key = 0; // looped adapter execution mode key (0 = stock, 1 = T=1 bypass, >=2 = looped config hash)
#endif
    // with a layer split, the later stages' own images, one per stage, in stage order
    std::vector<SavedConversation> stage_images;
    // STRATA_PARK_ASYNC: set while a background copy fills this image's K/V; its deleter waits for that copy, and as
    // one of the last members it runs before any buffer is freed (whichever copy of the image goes last)
    mutable std::shared_ptr<void> pending;
    // STRATA_CKPT_ASYNC: the same for the background copy that fills `live.gdn` (the park's running state)
    mutable std::shared_ptr<void> live_pending;

    // Persistent NVMe metadata & I/O pin coordination (zero overhead when STRATA_NVME_PERSIST=0).
    struct IoGuard {
        std::mutex mu;
        std::condition_variable cv;
        std::atomic<int> io_refcount{0};
        std::atomic<bool> io_cancel{false};
        std::atomic<uint64_t> nvme_clean_seq{0};
        std::atomic<uint64_t> admission_pin_until_ms{0};
    };
    std::string nvme_key;
    std::string parent_base_key;
    bool is_immutable_base = false;
    bool from_nvme = false;
    mutable std::shared_ptr<IoGuard> io_guard;
#ifdef STRATA_Q4_OPT
    // Opt-in in-RAM shared-base deduplication (STRATA_CONV_RAM_BASE_DEDUP=1): immutable const base ref
    // sharing only completed causal QSA KV pages [0 .. base_tokens); GDN/tail states remain 100% private.
    std::shared_ptr<const SavedConversation> base_ref;
    int64_t base_tokens = 0;
    // GDSF admission/eviction & eviction-only flush tracking (STRATA_CONV_ADMIT_GDSF=1 / TbwWriteGovernor).
    mutable uint32_t gdsf_hits = 1;
    mutable uint64_t last_active_ms = 0;
    mutable uint64_t first_dirty_ms = 0;
    mutable uint64_t shadow_retry_after_ms = 0;
    mutable bool evicted_from_ram = false;
#endif

    IoGuard& ensure_io_guard() const {
        if (!io_guard) io_guard = std::make_shared<IoGuard>();
        return *io_guard;
    }
    struct IoPin {
        std::shared_ptr<IoGuard> g;
        explicit IoPin(const SavedConversation& s) : g(s.io_guard ? s.io_guard : (s.io_guard = std::make_shared<IoGuard>())) {
            g->io_refcount.fetch_add(1, std::memory_order_acq_rel);
        }
        IoPin(const IoPin&) = delete;
        IoPin& operator=(const IoPin&) = delete;
        IoPin(IoPin&& o) noexcept : g(std::move(o.g)) {}
        ~IoPin() {
            if (g) {
                std::lock_guard<std::mutex> lk(g->mu);
                if (g->io_refcount.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    g->cv.notify_all();
                }
            }
        }
    };
    void wait_io_idle(bool cancel_inflight = false) const {
        if (!io_guard) return;
        if (cancel_inflight) io_guard->io_cancel.store(true, std::memory_order_release);
        std::unique_lock<std::mutex> lk(io_guard->mu);
        io_guard->cv.wait(lk, [&] { return io_guard->io_refcount.load(std::memory_order_acquire) == 0; });
    }
    /// Join all async GPU->host DMA copies on this image and every stage_image before any CPU/NVMe read.
    void wait_all_pending() const {
        if (live_pending.use_count() != 0) live_pending.reset();
        if (pending.use_count() != 0) pending.reset();
        for (const auto& k : kv) {
            if (k.pending.use_count() != 0) k.pending.reset();
        }
        for (const auto& s : stage_images) s.wait_all_pending();
    }
#ifdef STRATA_Q4_OPT
    /// Recursively verify zero in-flight async GPU->host DMA copies on this image, all kv layers, and all stage_images.
    bool has_any_pending_dma() const noexcept {
        if (pending || live_pending) return true;
        for (const auto& k : kv) {
            if (k.pending) return true;
        }
        for (const auto& s : stage_images) {
            if (s.has_any_pending_dma()) return true;
        }
        return false;
    }
    /// Recursively verify zero in-flight NVMe/I/O pins on this image and all stage_images.
    bool has_any_active_io() const noexcept {
        if (io_guard && io_guard->io_refcount.load(std::memory_order_acquire) != 0) return true;
        for (const auto& s : stage_images) {
            if (s.has_any_active_io()) return true;
        }
        return false;
    }
#endif
    static uint64_t steady_ms_now() {
        return (uint64_t) std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    bool admission_pinned() const {
        if (!io_guard) return false;
        const uint64_t until = io_guard->admission_pin_until_ms.load(std::memory_order_acquire);
        return until != 0 && steady_ms_now() < until;
    }

    /// Holds a pinned shared prefix (see ConversationCheckpoint::pinned): the parked-conversation budget keeps it.
    bool pinned() const {
        for (const auto& c : checkpoints) if (c.pinned) return true;
        return false;
    }

    size_t bytes() const {
        size_t n = live.bytes() + checkpoints.capacity() * sizeof(ConversationCheckpoint) +
                   kv.capacity() * sizeof(ConversationKv);
        for (const auto& s : stage_images) n += s.bytes();
        for (const auto& c : checkpoints) n += c.bytes();
        for (const auto& k : kv) n += k.bytes();
        return n;
    }
};

#ifdef STRATA_Q4_OPT
/// Deduplicate a mutable child SavedConversation's completed QSA KV prefix pages against an immutable `base`
/// in RAM while keeping EVERY byte of GDN/conv4/tail/checkpoint state 100% private per child (KL = 0.0).
inline bool deduplicate_conversation_against_base(SavedConversation& child,
                                                  const std::shared_ptr<const SavedConversation>& base,
                                                  bool verify_bytes = true) {
    if (!base || child.is_immutable_base || base.get() == &child) return false;
    if (child.has_any_pending_dma() || child.has_any_active_io()) return false;
    if (base->has_any_pending_dma() || base->has_any_active_io()) return false;
    if (base->live.ids.empty() || base->live.ids.size() > child.live.ids.size()) return false;
    if (base->geometry != child.geometry || base->layer_lo != child.layer_lo ||
        base->layer_hi != child.layer_hi || base->cvec != child.cvec) return false;
#ifdef STRATA_WITH_LOOP
    if (base->loop_key != child.loop_key) return false;
#endif
    if (base->stage_images.size() != child.stage_images.size()) return false;
    const size_t btok = base->live.ids.size();
    if (!std::equal(base->live.ids.begin(), base->live.ids.end(), child.live.ids.begin())) return false;
    // Match image keys strictly below btok
    size_t bi = 0;
    for (const auto& img : child.live.imgs) {
        if (img.start >= static_cast<int64_t>(btok)) continue;
        if (bi >= base->live.imgs.size() || !(base->live.imgs[bi++] == img)) return false;
    }
    if (bi != base->live.imgs.size()) return false;

    int64_t shared_whole_toks = 0;
    bool any_deduped = false;
    const size_t n_stages = 1 + child.stage_images.size();
    for (size_t si = 0; si < n_stages; ++si) {
        SavedConversation& cs = (si == 0) ? child : child.stage_images[si - 1];
        const SavedConversation& bs = (si == 0) ? *base : base->stage_images[si - 1];
        if (cs.geometry != bs.geometry || cs.layer_lo != bs.layer_lo || cs.layer_hi != bs.layer_hi) return false;
        if (cs.kv.size() != bs.kv.size()) return false;
        for (size_t l = 0; l < cs.kv.size(); ++l) {
            ConversationKv& ck = cs.kv[l];
            const ConversationKv& bk = bs.kv[l];
            if (ck.format != bk.format || ck.heads != bk.heads || ck.head_dim != bk.head_dim ||
                ck.page_size != bk.page_size || ck.idx_dim != bk.idx_dim) continue;
            if (bk.page_size <= 0 || bk.cells <= 0 || ck.cells < bk.cells) continue;
            // Strictly share only complete pages (< btok) so partial tail page & moving spare pooled row remain private.
            const int64_t align_toks = std::max<int64_t>(bk.page_size, 4);
            const int64_t whole_toks = (static_cast<int64_t>(btok) / align_toks) * align_toks;
            if (whole_toks <= 0 || whole_toks > bk.cells || whole_toks > ck.cells) continue;

            auto try_part = [&](ConversationBuffer& dst_buf, const ConversationBuffer& src_buf, size_t pfx) {
                if (pfx == 0 || pfx > dst_buf.size() || pfx > src_buf.size()) return;
                std::shared_ptr<const ConversationBuffer> alias(base, &src_buf);
                if (dst_buf.deduplicate_prefix_with(std::move(alias), pfx, verify_bytes)) {
                    any_deduped = true;
                }
            };
            auto cell_pfx = [&](const ConversationBuffer& src_buf) -> size_t {
                if (src_buf.empty() || (src_buf.size() % static_cast<size_t>(bk.cells)) != 0) return 0;
                return static_cast<size_t>(whole_toks) * (src_buf.size() / static_cast<size_t>(bk.cells));
            };
            try_part(ck.k, bk.k, cell_pfx(bk.k));
            try_part(ck.v, bk.v, cell_pfx(bk.v));
            try_part(ck.k_scale, bk.k_scale, cell_pfx(bk.k_scale));
            try_part(ck.v_scale, bk.v_scale, cell_pfx(bk.v_scale));
            if (bk.pooled_rows > 0 && ck.pooled_rows > 0 && bk.idx_dim > 0 && !bk.pooled.empty() &&
                (bk.pooled.size() % static_cast<size_t>(bk.pooled_rows)) == 0 &&
                (ck.pooled.size() % static_cast<size_t>(ck.pooled_rows)) == 0) {
                const size_t row_bytes = bk.pooled.size() / static_cast<size_t>(bk.pooled_rows);
                const size_t ck_row_bytes = ck.pooled.size() / static_cast<size_t>(ck.pooled_rows);
                const int64_t complete_rows = std::min<int64_t>(whole_toks / align_toks,
                                                                std::max<int64_t>(0, bk.pooled_rows - 1));
                if (ck_row_bytes == row_bytes && complete_rows > 0) {
                    try_part(ck.pooled, bk.pooled, static_cast<size_t>(complete_rows) * row_bytes);
                }
            }
            if (shared_whole_toks == 0 || whole_toks < shared_whole_toks) shared_whole_toks = whole_toks;
        }
    }
    if (any_deduped) {
        child.base_ref = base;
        child.base_tokens = shared_whole_toks;
        if (child.parent_base_key.empty() && !base->nvme_key.empty()) {
            child.parent_base_key = base->nvme_key;
        }
    }
    return any_deduped;
}
#endif

/// `c` holds the state `ids` (with `images`) describes, or a continuation of it: its tokens start with `ids` and
/// its pictures below ids.size() are exactly `images`.  What an idle batch slot holds is then parked already (or
/// a longer continuation is), so the slot need not park it again before an admission overwrites it.
template<class Token>
bool conversation_covers(const ConversationCheckpoint& c, const std::vector<Token>& ids,
                         const std::vector<ConversationImageKey>& images) {
    const size_t n = ids.size();
#ifdef STRATA_Q4_OPT
    const auto& cids = c.ids_view();
    const auto& cimgs = c.imgs_view();
    if (n == 0 || cids.size() < n) return false;
    for (size_t i = 0; i < n; ++i)
        if ((int64_t) cids[i] != (int64_t) ids[i]) return false;
    size_t j = 0;
    for (const auto& image : cimgs) {
        if (image.start >= (int64_t) n) continue;
        if (j == images.size() || !(images[j++] == image)) return false;
    }
    return j == images.size();
#else
    if (n == 0 || c.ids.size() < n) return false;
    for (size_t i = 0; i < n; ++i)
        if ((int64_t) c.ids[i] != (int64_t) ids[i]) return false;
    size_t j = 0;
    for (const auto& image : c.imgs) {
        if (image.start >= (int64_t) n) continue;
        if (j == images.size() || !(images[j++] == image)) return false;
    }
    return j == images.size();
#endif
}

template<class Token>
int64_t conversation_prefix(const ConversationCheckpoint& c, const std::vector<Token>& prompt,
                            const std::vector<ConversationImageKey>& images) {
#ifdef STRATA_Q4_OPT
    const auto& cids = c.ids_view();
    const auto& cimgs = c.imgs_view();
    const size_t n = cids.size();
    // The last prompt token always starts the next verify window.
    if (n == 0 || n >= prompt.size() || !std::equal(cids.begin(), cids.end(), prompt.begin())) return 0;
    size_t j = 0;
    for (const auto& image : images) {
        if (image.start >= (int64_t) n) continue;
        if (j == cimgs.size() || !(cimgs[j++] == image)) return 0;
    }
    if (j != cimgs.size()) return 0;
    return (int64_t) n;
#else
    const size_t n = c.ids.size();
    // The last prompt token always starts the next verify window.
    if (n == 0 || n >= prompt.size() || !std::equal(c.ids.begin(), c.ids.end(), prompt.begin())) return 0;
    size_t j = 0;
    for (const auto& image : images) {
        if (image.start >= (int64_t) n) continue;
        if (j == c.imgs.size() || !(c.imgs[j++] == image)) return 0;
    }
    if (j != c.imgs.size()) return 0;
    return (int64_t) n;
#endif
}

inline constexpr int conversation_cache_swap_default_block_mib = 0;
inline bool parse_conversation_cache_swap_block_mib(std::string_view text, int& mib) {
    if (text.empty()) return false;
    for (const char c : text) if (c < '0' || c > '9') return false;
    int64_t value = 0;
    const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
    if (result.ec != std::errc{} || result.ptr != text.data() + text.size() || value < 0 || value > 256) return false;
    mib = (int) value;
    return true;
}

// The parser bounds this value; zero leaves the original switch/retain path alone.
inline constexpr size_t conversation_cache_swap_block_bytes(int mib) {
    return (size_t) mib << 20;
}

#ifdef STRATA_Q4_OPT
/// Find the deepest valid checkpoint length `0 < ck_len <= req_pfx` present across stage 0 AND all
/// `n_stages` stage_images of a parked SavedConversation whose rewound delta fits `max_delta`.
inline int64_t badmit_find_saved_rewind_ckpt(const SavedConversation& conv, size_t n_stages,
                                             int64_t req_pfx, int64_t bin_len,
                                             int64_t max_delta) noexcept {
    if (req_pfx <= 0 || bin_len < 0 || conv.stage_images.size() != n_stages) return 0;
    auto all_stages_have = [&](int64_t cl) noexcept -> bool {
        for (size_t k = 0; k < n_stages; ++k) {
            bool found = false;
            for (const auto& sc : conv.stage_images[k].checkpoints) {
                if (static_cast<int64_t>(sc.ids_view().size()) == cl) {
                    found = true;
                    break;
                }
            }
            if (!found) return false;
        }
        return true;
    };
    int64_t best = 0;
    for (const auto& c : conv.checkpoints) {
        const int64_t cl = static_cast<int64_t>(c.ids_view().size());
        if (cl == req_pfx && all_stages_have(cl)) return req_pfx;
        if (cl > 0 && cl < req_pfx && cl > best) {
            const int64_t rewound_delta = (req_pfx - cl) + bin_len;
            if ((max_delta <= 0 || rewound_delta <= max_delta) && all_stages_have(cl)) best = cl;
        }
    }
    return best;
}
#endif

class ConversationCache {
public:
    struct Match {
        size_t index = 0;
        int64_t tokens = 0;
        bool live = false;
        uint64_t serial = 0;   // the entry's identity; its index shifts when entries before it go
    };

    ConversationCache(size_t budget, size_t slots, int64_t min_tokens = 0)
        : budget_(budget), slots_(slots), min_tokens_(min_tokens) {}
    bool enabled() const { return budget_ != 0 && slots_ != 0; }
    /// `--conversation-cache-min-tokens`: whether a conversation of this length is worth one of `slots`.  Every
    /// parked conversation costs a whole slot whatever its length, so a client that interleaves short side requests
    /// with one long conversation spends the cache on the side requests and evicts the long one (oldest first) -
    /// exactly the reuse it wanted.  0 parks every conversation, whatever its size.
    bool wants(int64_t tokens) const { return min_tokens_ <= 0 || tokens >= min_tokens_; }
    size_t bytes() const { return bytes_ + reuse_.bytes(); }
    /// STRATA_PARK_SEGPOOL_MIB: the segment pool whose idle (resident, unused) bytes count against this cache's budget
    /// beside the images: make_room() gives them back BEFORE the budget could push an image out, so the pool never causes
    /// an eviction, a refused park or a failed RAM check that the cache would not have had without it.  Not owned; the
    /// pool outlives the cache.  bytes() stays the images' (what the logs and every caller have always meant).
    void set_pool(SegmentPoolBudget* pool) { pool_ = pool; }
    /// The SSD tier (P2 of the cache admission design): a conversation the budget or the RAM gate evicts is handed to `sink`
    /// instead of being destroyed (its RAM is freed when the sink returns).  Not for the copies drop_superseded() drops (the
    /// outgoing chain holds them) or for clear() (#879: after non-finite logits nothing is kept).  Empty: as before.
    void set_evict_sink(std::function<void(SavedConversation&&)> sink) { sink_ = std::move(sink); }
    void set_shared_evict_sink(std::function<void(std::shared_ptr<SavedConversation>)> sink) { shared_sink_ = std::move(sink); }
    void set_ram_cap_bytes(size_t cap_bytes) {
        if (cap_bytes > 0 && (budget_ == 0 || cap_bytes < budget_)) budget_ = cap_bytes;
    }
    /// Phase 1A (STRATA_SEGPOOL_V2=1): dynamic budget updates from SegPoolMemoryGovernor.
    void set_dynamic_budget_bytes(size_t cap_bytes) {
        if (cap_bytes > 0) budget_ = cap_bytes;
    }
    size_t budget() const { return budget_; }
    std::vector<std::string> take_evicted_keys() {
        std::vector<std::string> out;
        out.swap(evicted_keys_);
        return out;
    }
    size_t pool_idle_bytes() const { return pool_ != nullptr ? pool_->idle_bytes() : 0; }
    /// What the cache holds in RAM: its images, the retained K/V and the pool's idle bytes
    size_t resident_bytes() const { return bytes() + pool_idle_bytes(); }
    size_t size() const { return entries_.size(); }
    size_t evictions() const { return evictions_; }
    // the longest parked conversation, in tokens (--kv-grow keeps the K/V that long while it could be restored)
    int64_t longest_tokens() const {
        int64_t n = 0;
        for (const auto& ep : entries_) n = std::max<int64_t>(n, (int64_t) ep->live.ids.size());
        return n;
    }

    // Retain only the restored K/V buffers, not duplicate running checkpoints.
    // This optimization never evicts a parked conversation to make itself fit.
    // `stage_kv`: with a layer split, the later stages' restored K/V (one per stage), retained with the first's.
    // `ids`: the conversation the K/V belongs to (take_reuse_for refuses it for any other; none: never reused).
    void retain(std::vector<ConversationKv>&& kv, int64_t tokens,
#ifdef STRATA_WITH_LOOP
                std::vector<std::vector<ConversationKv>>&& stage_kv = {}, std::vector<int32_t> ids = {},
                uint64_t loop_key = 0) {
#else
                std::vector<std::vector<ConversationKv>>&& stage_kv = {}, std::vector<int32_t> ids = {}) {
#endif
        reuse_ = {};
#ifdef STRATA_WITH_LOOP
        ConversationKvReuse candidate{std::move(kv), tokens, tokens, {}, std::move(ids), loop_key};
        for (auto& k : stage_kv) candidate.stages.push_back(ConversationKvReuse{std::move(k), tokens, tokens, {}, {}, loop_key});
#else
        ConversationKvReuse candidate{std::move(kv), tokens, tokens, {}, std::move(ids)};
        for (auto& k : stage_kv) candidate.stages.push_back(ConversationKvReuse{std::move(k), tokens, tokens, {}, {}});
#endif
        if (enabled() && candidate.bytes() <= budget_ - bytes_) reuse_ = std::move(candidate);
    }
    void limit_reuse(int64_t first_dirty) {
        reuse_.unchanged_tokens = std::min(reuse_.unchanged_tokens, first_dirty);
        for (auto& s : reuse_.stages) s.unchanged_tokens = std::min(s.unchanged_tokens, first_dirty);
        if (reuse_.unchanged_tokens <= 0) reuse_ = {};
    }
    ConversationKvReuse take_reuse() { return std::exchange(reuse_, {}); }
    // The retained K/V for parking `live`: limited to the prefix `live` shares with the conversation it was captured
    // from, and nothing when they share none.  Without this a park after a batch slot gave its conversation back to the
    // main session wrote the RESTORED conversation's K/V into the new one's image (#1503, a cross-conversation leak).
    template<class Token>
#ifdef STRATA_WITH_LOOP
    ConversationKvReuse take_reuse_for(const std::vector<Token>& live, uint64_t loop_key = 0) {
#else
    ConversationKvReuse take_reuse_for(const std::vector<Token>& live) {
#endif
        ConversationKvReuse r = std::exchange(reuse_, {});
#ifdef STRATA_WITH_LOOP
        if (r.loop_key != loop_key) return {};
#endif
        const int64_t n = std::min<int64_t>((int64_t) r.ids.size(), (int64_t) live.size());
        int64_t same = 0;
        while (same < n && (int64_t) r.ids[(size_t) same] == (int64_t) live[(size_t) same]) ++same;
        r.unchanged_tokens = std::min(r.unchanged_tokens, same);
        for (auto& st : r.stages) st.unchanged_tokens = std::min(st.unchanged_tokens, same);
        if (r.unchanged_tokens <= 0) return {};
        return r;
    }
    size_t retained_bytes() const { return reuse_.bytes(); }
    int64_t retained_tokens() const { return reuse_.kv.empty() ? 0 : reuse_.unchanged_tokens; }
    // take_reuse_for can use a positive prefix exactly when the first tokens match.
    template<class Token>
#ifdef STRATA_WITH_LOOP
    bool has_reuse_for(const std::vector<Token>& live, uint64_t loop_key = 0) const {
        return retained_tokens() > 0 && reuse_.loop_key == loop_key && !reuse_.ids.empty() && !live.empty() &&
#else
    bool has_reuse_for(const std::vector<Token>& live) const {
        return retained_tokens() > 0 && !reuse_.ids.empty() && !live.empty() &&
#endif
               (int64_t) reuse_.ids.front() == (int64_t) live.front();
    }
    bool can_fit(size_t incoming, size_t held = 0) const {
        return enabled() && held <= budget_ && incoming <= budget_ - held &&
               entries_.size() < slots_ && bytes() <= budget_ - held - incoming;
    }

    template<class Token>
#ifdef STRATA_WITH_LOOP
    Match best(const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images, bool cvec,
               uint64_t loop_key = 0) const {
#else
    Match best(const std::vector<Token>& prompt, const std::vector<ConversationImageKey>& images, bool cvec) const {
#endif
        Match best;
        // Ties prefer the most recently parked branch. The caller prefers its
        // already-active state when that offers the same prefix length.
        for (size_t i = entries_.size(); i-- > 0;) {
            const auto& e = *entries_[i];
#ifdef STRATA_WITH_LOOP
            if (e.cvec != cvec || e.loop_key != loop_key) continue;
#else
            if (e.cvec != cvec) continue;
#endif
            auto consider = [&](const ConversationCheckpoint& c, bool live) {
                const int64_t n = conversation_prefix(c, prompt, images);
                if (n > best.tokens) best = {i, n, live, serials_[i]};
            };
            consider(e.live, true);
            for (const auto& c : e.checkpoints) consider(c, false);
        }
#ifdef STRATA_Q4_OPT
        if (best.tokens > 0 && best.index < entries_.size()) {
            const auto& hit_e = *entries_[best.index];
            hit_e.last_active_ms = SavedConversation::steady_ms_now();
            if (gdsf_active()) {
                const uint32_t est = cms_touch_entry(hit_e);
                if (est > hit_e.gdsf_hits) hit_e.gdsf_hits = est;
                else if (hit_e.gdsf_hits < UINT32_MAX) ++hit_e.gdsf_hits;
            }
        }
#endif
        return best;
    }

    /// A parked conversation holds this state already (its live tokens or one of its checkpoints start with `ids`,
    /// same pictures, same steering): see conversation_covers.  Read-only; no LRU effect.
    template<class Token>
#ifdef STRATA_WITH_LOOP
    bool holds(const std::vector<Token>& ids, const std::vector<ConversationImageKey>& images, bool cvec,
               uint64_t loop_key = 0) const {
#else
    bool holds(const std::vector<Token>& ids, const std::vector<ConversationImageKey>& images, bool cvec) const {
#endif
        for (const auto& ep : entries_) {
            const auto& e = *ep;
#ifdef STRATA_WITH_LOOP
            if (e.cvec != cvec || e.loop_key != loop_key) continue;
#else
            if (e.cvec != cvec) continue;
#endif
            if (conversation_covers(e.live, ids, images)) return true;
            for (const auto& c : e.checkpoints)
                if (conversation_covers(c, ids, images)) return true;
        }
        return false;
    }

    SavedConversation take(size_t index) {
        std::shared_ptr<SavedConversation> ptr = std::move(entries_.at(index));
        bytes_ -= ptr->bytes();
        erase(index);
        ptr->wait_io_idle(true);
        if (ptr.use_count() > 1) {
            // Another owner (e.g. queued NVMe write job or shared-prefix child) still holds a
            // shared_ptr to *ptr: clone instead of moving out from under concurrent readers.
            SavedConversation out = *ptr;
            out.io_guard.reset();
            for (auto& stg : out.stage_images) stg.io_guard.reset();
            return out;
        }
        SavedConversation out = std::move(*ptr);
        return out;
    }

    // A checkpoint inside a parked conversation that a NEW conversation starts with - a sibling subagent sharing the
    // system prompt and tool list, a compacted history - is borrowed: restored from the entry, which stays parked.
    // take() would move the whole conversation into the session and the new request would overwrite everything after
    // that checkpoint, so the other conversation's next turn would read its history again.  A match on the entry's
    // live state or on its deepest checkpoint is the same conversation going on (the deepest one: its client
    // re-rendered the last reply), whose tail is stale: that is still taken.  So is a match that reaches a pinned
    // shared prefix (pin=N): a borrow copies the checkpoints up to the match, and taking it instead keeps one
    // conversation holding the pin, as pin=N expects.
    bool borrows(const Match& m) const {
        if (m.tokens <= 0 || m.live || m.index >= entries_.size() || serials_[m.index] != m.serial) return false;
        size_t deepest = 0;
        for (const auto& c : entries_[m.index]->checkpoints) {
#ifdef STRATA_Q4_OPT
            const size_t clen = c.ids_view().size();
            if (c.pinned && (int64_t) clen <= m.tokens) return false;
            deepest = std::max(deepest, clen);
#else
            if (c.pinned && (int64_t) c.ids.size() <= m.tokens) return false;
            deepest = std::max(deepest, c.ids.size());
#endif
        }
        return (size_t) m.tokens < deepest;
    }
    // The entry with this identity: its index (SIZE_MAX: gone), or the entry itself (nullptr: gone; the pointer is
    // valid until the cache changes).
    size_t index_of(uint64_t serial) const {
        for (size_t i = 0; i < entries_.size(); ++i)
            if (serials_[i] == serial) return i;
        return SIZE_MAX;
    }
    const SavedConversation* entry_at(size_t index) const {
        return index < entries_.size() ? entries_[index].get() : nullptr;
    }
    uint64_t serial_at(size_t index) const {
        return index < serials_.size() ? serials_[index] : 0;
    }
    bool should_protect_from_take(const Match& m, const std::string& req_nvme_key = {}) const {
        if (m.index >= entries_.size() || serials_[m.index] != m.serial) return false;
        const SavedConversation& e = *entries_[m.index];
        if (e.is_immutable_base || e.pinned()) return true;
        if (e.admission_pinned() && (req_nvme_key.empty() || e.nvme_key != req_nvme_key)) return true;
        return false;
    }
    const SavedConversation* find(uint64_t serial) const {
        const size_t i = index_of(serial);
        return i == SIZE_MAX ? nullptr : entries_[i].get();
    }
    std::shared_ptr<SavedConversation> find_shared(uint64_t serial) const {
        const size_t i = index_of(serial);
        return i == SIZE_MAX ? nullptr : entries_[i];
    }
    size_t index_of_nvme_key(const std::string& key) const {
        if (key.empty()) return SIZE_MAX;
        for (size_t i = entries_.size(); i-- > 0;)
            if (entries_[i]->nvme_key == key) return i;
        return SIZE_MAX;
    }
    std::shared_ptr<SavedConversation> find_by_nvme_key(const std::string& key) const {
        const size_t i = index_of_nvme_key(key);
        return i == SIZE_MAX ? nullptr : entries_[i];
    }
    std::vector<std::shared_ptr<SavedConversation>> dirty_nvme_entries(size_t min_tokens = 512,
                                                                     bool ignore_shadow_gates = false) const {
        std::vector<std::shared_ptr<SavedConversation>> out;
#ifdef STRATA_Q4_OPT
        const uint64_t min_delta = ignore_shadow_gates ? 0 : nvme_flush_min_delta_tokens();
        const uint64_t now_ms = min_delta > 0 ? SavedConversation::steady_ms_now() : 0;
        constexpr uint64_t kMaxIdleDirtyAgeMs = 300000ULL;
#else
        (void) ignore_shadow_gates;
#endif
        for (const auto& ep : entries_) {
            if (!ep || ep->is_immutable_base || ep->nvme_key.empty() || ep->live.ids.size() < min_tokens) continue;
            const uint64_t clean = ep->io_guard
                ? ep->io_guard->nvme_clean_seq.load(std::memory_order_acquire) : 0;
#ifdef STRATA_Q4_OPT
            if (clean < ep->live.ids.size()) {
                if (min_delta > 0 && clean > 0) {
                    const uint64_t delta = ep->live.ids.size() - clean;
                    if (ep->first_dirty_ms == 0) ep->first_dirty_ms = now_ms;
                    if (delta < min_delta && (now_ms - ep->first_dirty_ms) < kMaxIdleDirtyAgeMs) continue;
                }
                out.push_back(ep);
            }
#else
            if (clean < ep->live.ids.size()) out.push_back(ep);
#endif
        }
        return out;
    }
#ifdef STRATA_Q4_OPT
    /// Return dirty Tier-2 RAM entries eligible for idle shadow sync (oldest-idle first),
    /// leaving entries hot in RAM after write completion.
    std::vector<std::shared_ptr<SavedConversation>> dirty_nvme_entries_for_shadow(
        size_t min_tokens = 512,
        uint64_t override_idle_ms = UINT64_MAX,
        uint64_t override_min_delta = UINT64_MAX,
        uint64_t now_ms = 0) const {
        std::vector<std::shared_ptr<SavedConversation>> out;
        if (now_ms == 0) now_ms = SavedConversation::steady_ms_now();
        const uint64_t min_idle_ms = (override_idle_ms == UINT64_MAX) ? nvme_shadow_idle_ms() : override_idle_ms;
        const uint64_t min_delta = (override_min_delta == UINT64_MAX) ? nvme_shadow_min_delta_tokens() : override_min_delta;
        for (const auto& ep : entries_) {
            if (!ep || ep->is_immutable_base || ep->nvme_key.empty()) continue;
            if (ep->has_any_pending_dma() || ep->has_any_active_io()) continue;
            const uint64_t seq = ep->live.ids.size();
            if (seq < min_tokens) continue;
            const uint64_t clean = ep->io_guard
                ? ep->io_guard->nvme_clean_seq.load(std::memory_order_acquire) : 0;
            if (seq <= clean || (seq - clean) < min_delta) continue;
            if (ep->last_active_ms == 0 || now_ms < ep->last_active_ms) continue;
            if ((now_ms - ep->last_active_ms) < min_idle_ms) continue;
            if (ep->shadow_retry_after_ms > 0 && now_ms < ep->shadow_retry_after_ms) continue;
            out.push_back(ep);
        }
        std::sort(out.begin(), out.end(), [](const auto& a, const auto& b) {
            return a->last_active_ms < b->last_active_ms;
        });
        return out;
    }
#endif
    void pin_admission(uint64_t serial, uint64_t duration_ms = 30000) {
        const size_t i = index_of(serial);
        if (i == SIZE_MAX) return;
        entries_[i]->ensure_io_guard().admission_pin_until_ms.store(
            duration_ms ? SavedConversation::steady_ms_now() + duration_ms : 0, std::memory_order_release);
    }
    void unpin_admission(const std::string& key) {
        if (key.empty()) return;
        for (auto& ep : entries_) {
            if (ep->nvme_key == key && ep->io_guard) {
                ep->io_guard->admission_pin_until_ms.store(0, std::memory_order_release);
            }
        }
    }
    // While a borrowed entry (the donor) is being restored, parking the outgoing conversation must not evict or drop
    // it: guard() it.  When the outgoing image fits only without it, make_room refuses before evicting anything and
    // guard_blocked() says so: the caller then takes the entry as before, so the conversation that was active a
    // moment ago keeps its place.
    void guard(uint64_t serial) { guarded_ = serial; guard_blocked_ = false; }
    void unguard() { guarded_ = 0; }
    bool guard_blocked() const { return guard_blocked_; }
    size_t borrowed() const { return borrowed_; }
    void count_borrow() { ++borrowed_; }

    // Reserve before allocating a snapshot. held is an incoming image removed
    // with take() but still alive during the exchange; count it against RAM too.
    bool make_room(size_t incoming, size_t held = 0) {
        if (!enabled() || held > budget_ || incoming > budget_ - held) return false;
#ifdef STRATA_Q4_OPT
        {
            size_t kept = 0, kept_bytes = 0;
            protected_floor(/*incoming_is_base=*/false, /*incoming_one_hit_giant=*/false, kept, kept_bytes);
            if (guarded_ != 0 && index_of(guarded_) != SIZE_MAX) {
                if (kept >= slots_ || kept_bytes > budget_ - held - incoming) { guard_blocked_ = true; return false; }
            }
            if (kept >= slots_ || kept_bytes > budget_ - held - incoming) return false;
        }
#else
        auto stays = [&](size_t i) {
            return entries_[i]->pinned() || entries_[i]->admission_pinned() || (guarded_ != 0 && serials_[i] == guarded_);
        };
        if (guarded_ != 0 && index_of(guarded_) != SIZE_MAX) {
            // with everything else gone, would it fit beside the entries that stay (the guarded donor and any pinned
            // shared prefix)?  If not, evict nothing
            size_t kept = 0, kept_bytes = 0;
            for (size_t i = 0; i < entries_.size(); ++i)
                if (stays(i)) { ++kept; kept_bytes += entries_[i]->bytes(); }
            if (kept >= slots_ || kept_bytes > budget_ - held - incoming) { guard_blocked_ = true; return false; }
        }
        {
            // #5697: decide before anything goes.  With every entry that may go gone, would the image fit beside the
            // ones that stay (a pinned shared prefix)?  If not, the park is refused with the cache as it was: before,
            // the loop below evicted every other conversation (and the retained K/V) and then refused anyway.
            size_t kept = 0, kept_bytes = 0;
            for (size_t i = 0; i < entries_.size(); ++i)
                if (stays(i)) { ++kept; kept_bytes += entries_[i]->bytes(); }
            if (kept >= slots_ || kept_bytes > budget_ - held - incoming) return false;
        }
#endif
        // the pool's idle bytes go first (never an image for them); the decisions below read the images only, so they are
        // the ones the cache makes with no pool
        trim_pool(held + incoming);
        if (bytes() > budget_ - held - incoming) reuse_ = {};
        while (!entries_.empty() && (entries_.size() >= slots_ || bytes_ > budget_ - held - incoming)) {
            // the oldest entry that does not hold a pinned shared prefix leaves; with only pinned ones left the new
            // image does not fit (the caller skips parking it - the pinned prefix is what the queries come back to)
            if (!drop_oldest()) return false;
        }
        trim_pool(held + incoming);   // (an evicted image that lived in the pool left its bytes idle)
        return true;
    }

    // The parked conversation that has gone unused the longest, for the callers that free RAM one entry at a time
    // and read MemAvailable after each (the physical-RAM admission gate in generate.cpp, session_save_reclaim).
    // #5697: a ConversationBuffer's segments are plain allocations of up to 16 MiB; once glibc's dynamic mmap
    // threshold has risen (the first freed segment raises it), they come from the heap, and free() hands back only
    // the heap's top - an entry below a newer one stayed resident and the gate read no change.  So the freed memory
    // is handed back here (release_free_heap).  make_room() drops entries without it: its room is for the image
    // that is allocated right after, which reuses that memory.
    // False when none can go (empty, or only entries that hold a pinned shared prefix are left).
    bool evict_oldest() {
        if (!drop_oldest()) return false;
        release_free_heap();
        return true;
    }
    /// The bytes the next evict_oldest() frees (0: nothing can go) - for the RAM gate's progress check (evict_for_ram)
    size_t oldest_evictable_bytes() const {
#ifdef STRATA_Q4_OPT
        if (gdsf_active()) {
            const size_t pick = select_victim_index(nullptr, /*incoming_is_base=*/false, /*incoming_one_hit_giant=*/false);
            return pick == SIZE_MAX ? 0 : entries_[pick]->bytes();
        }
#endif
        for (size_t i = 0; i < entries_.size(); ++i)
            if (!entries_[i]->pinned() && !entries_[i]->admission_pinned() && !(guarded_ != 0 && serials_[i] == guarded_))
                return entries_[i]->bytes();
        return 0;
    }
    /// #2253 (PR by alanthinker, from Arthur031221's #1394): what evict_oldest() could give back in all - every parked entry
    /// that may go (the same rule as oldest_evictable_bytes: no pinned shared prefix, not the guarded donor).  The RAM gate
    /// evicts nothing when even all of it would leave the park short.
    size_t evictable_bytes() const {
        size_t n = 0;
#ifdef STRATA_Q4_OPT
        if (gdsf_active()) {
            size_t kept_slots = 0, kept_bytes = 0;
            protected_floor(/*incoming_is_base=*/false, /*incoming_one_hit_giant=*/false, kept_slots, kept_bytes);
            size_t total = 0;
            for (size_t i = 0; i < entries_.size(); ++i) total += entries_[i]->bytes();
            return total > kept_bytes ? (total - kept_bytes) : 0;
        }
#endif
        for (size_t i = 0; i < entries_.size(); ++i)
            if (!entries_[i]->pinned() && !entries_[i]->admission_pinned() && !(guarded_ != 0 && serials_[i] == guarded_))
                n += entries_[i]->bytes();
        return n;
    }

    // #879: every parked conversation (pinned ones too) and the retained K/V go - after non-finite logits any of them
    // may carry the poison.  Returns how many were parked.
    size_t clear() {
        const size_t n = entries_.size();
        for (const auto& ep : entries_) {
            if (ep && !ep->nvme_key.empty()) record_evicted_key(ep->nvme_key);
        }
        entries_.clear();
        serials_.clear();
        bytes_ = 0;
        reuse_ = {};
        return n;
    }

    // The slot count, so a caller that evicts in a loop has a bound it did not invent.
    size_t slots() const { return slots_; }

    // #342: drop the parked entries an outgoing conversation (its live tokens and checkpoint chain) supersedes:
    // the same conversation a turn back, whose DEEPEST checkpoint the outgoing chain still holds, so all it adds
    // is the tail the client rewrote (the reply as it was generated, before the next request re-rendered it) and
    // checkpoints older than that one.  A subagent's successive turns parked one such copy each, and make_room's
    // oldest-first eviction then pushed the parent conversation out after `slots` turns.  An entry without
    // checkpoints, or whose deepest checkpoint the outgoing chain does not hold (another conversation that only
    // shares the system prompt's root with it), is kept.  Returns how many were dropped.
    // An entry whose LIVE tokens are a prefix of (or equal to) `ids` (same pictures, same steering, no pinned shared
    // prefix) is superseded as well: the conversation only appends, so the longer snapshot serves every resume the older
    // one could.  Without this the older snapshots of a long agent conversation (whose deepest checkpoint the new chain
    // does not hold) were evicted oldest-first and spilled to the SSD tier, one whole snapshot per turn, for nothing.
    // `dropped_tokens`, when given, receives the token count of each dropped entry.
    bool live_extended_by(const SavedConversation& e, const std::vector<int32_t>& ids,
                          const std::vector<ConversationImageKey>& images) const {
        const size_t n = e.live.ids.size();
        if (n == 0 || n > ids.size() || e.pinned() || !std::equal(e.live.ids.begin(), e.live.ids.end(), ids.begin())) return false;
        size_t within = 0;
        for (const auto& m : images) if (m.start < (int64_t) n) ++within;
        if (within != e.live.imgs.size()) return false;
        for (const auto& k : e.live.imgs) {
            bool found = false;
            for (const auto& m : images) if (m == k) { found = true; break; }
            if (!found) return false;
        }
        return true;
    }
    size_t drop_superseded(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images,
                           const std::vector<ConversationCheckpoint>& checkpoints, bool cvec,
#ifdef STRATA_WITH_LOOP
                           std::vector<size_t>* dropped_tokens = nullptr, uint64_t loop_key = 0,
                           const SavedConversation* skip = nullptr) {
#else
                           std::vector<size_t>* dropped_tokens = nullptr,
                           const SavedConversation* skip = nullptr) {
#endif
        auto held = [&](const ConversationCheckpoint& c) {
#ifdef STRATA_Q4_OPT
            if (c.ids_view() == ids && c.imgs_view() == images) return true;
            for (const auto& k : checkpoints)
                if (k.ids_view() == c.ids_view() && k.imgs_view() == c.imgs_view()) return true;
#else
            if (c.ids == ids && c.imgs == images) return true;
            for (const auto& k : checkpoints)
                if (k.ids == c.ids && k.imgs == c.imgs) return true;
#endif
            return false;
        };
        size_t dropped = 0;
        for (size_t i = 0; i < entries_.size();) {
            const auto& e = *entries_[i];
            if (&e == skip) { ++i; continue; }
#ifdef STRATA_Q4_OPT
            if (e.is_immutable_base && (gdsf_active() || ram_base_dedup_active())) { ++i; continue; }
#endif
            const ConversationCheckpoint* deepest = nullptr;
            for (const auto& c : e.checkpoints)
#ifdef STRATA_Q4_OPT
                if (!deepest || c.ids_view().size() > deepest->ids_view().size()) deepest = &c;
#else
                if (!deepest || c.ids.size() > deepest->ids.size()) deepest = &c;
#endif
#ifdef STRATA_WITH_LOOP
            if (e.cvec == cvec && e.loop_key == loop_key && !e.admission_pinned() && !(guarded_ != 0 && serials_[i] == guarded_) &&
#else
            if (e.cvec == cvec && !e.admission_pinned() && !(guarded_ != 0 && serials_[i] == guarded_) &&
#endif
#ifdef STRATA_Q4_OPT
                ((deepest && !deepest->ids_view().empty() && held(*deepest)) || live_extended_by(e, ids, images))) {
#else
                ((deepest && !deepest->ids.empty() && held(*deepest)) || live_extended_by(e, ids, images))) {
#endif
                if (dropped_tokens) dropped_tokens->push_back(e.live.ids.size());
                bytes_ -= e.bytes();
                if (!e.nvme_key.empty()) record_evicted_key(e.nvme_key);
                erase(i);
                ++dropped;
                continue;
            }
            ++i;
        }
        superseded_ += dropped;
        return dropped;
    }
    // A batch slot's chain holds one checkpoint (the one its admission copied in), while the main session's parked copy of the same
    // conversation keeps the whole chain - the root checkpoint at the end of an agent's system prompt and tools among them, the one its
    // next conversations borrow (borrows()).  Parking the slot (#2526) would drop that copy as superseded (#342: the slot's chain holds its
    // deepest checkpoint) and the root with it: every sibling then reads the shared prefix again (#4420, 0.2.6 -> 0.2.7: 323 ms -> 4130 ms
    // for a 5 K-token prefix).  True when drop_superseded(ids, images, checkpoints, cvec) would drop an entry that has a checkpoint the
    // given chain does not hold.  Nothing is changed.
    bool supersedes_richer(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images,
#ifdef STRATA_WITH_LOOP
                           const std::vector<ConversationCheckpoint>& checkpoints, bool cvec,
                           uint64_t loop_key = 0) const {
#else
                           const std::vector<ConversationCheckpoint>& checkpoints, bool cvec) const {
#endif
        auto held = [&](const ConversationCheckpoint& c) {
#ifdef STRATA_Q4_OPT
            if (c.ids_view() == ids && c.imgs_view() == images) return true;
            for (const auto& k : checkpoints)
                if (k.ids_view() == c.ids_view() && k.imgs_view() == c.imgs_view()) return true;
#else
            if (c.ids == ids && c.imgs == images) return true;
            for (const auto& k : checkpoints)
                if (k.ids == c.ids && k.imgs == c.imgs) return true;
#endif
            return false;
        };
        for (size_t i = 0; i < entries_.size(); ++i) {
            const auto& e = *entries_[i];
            const ConversationCheckpoint* deepest = nullptr;
            for (const auto& c : e.checkpoints)
#ifdef STRATA_Q4_OPT
                if (!deepest || c.ids_view().size() > deepest->ids_view().size()) deepest = &c;
#else
                if (!deepest || c.ids.size() > deepest->ids.size()) deepest = &c;
#endif
#ifdef STRATA_Q4_OPT
#ifdef STRATA_WITH_LOOP
            if (e.cvec != cvec || e.loop_key != loop_key || !deepest || deepest->ids_view().empty() || !held(*deepest) ||
#else
            if (e.cvec != cvec || !deepest || deepest->ids_view().empty() || !held(*deepest) ||
#endif
#else
#ifdef STRATA_WITH_LOOP
            if (e.cvec != cvec || e.loop_key != loop_key || !deepest || deepest->ids.empty() || !held(*deepest) ||
#else
            if (e.cvec != cvec || !deepest || deepest->ids.empty() || !held(*deepest) ||
#endif
#endif
                (guarded_ != 0 && serials_[i] == guarded_))
                continue;
            for (const auto& c : e.checkpoints)
                if (!held(c)) return true;
        }
        return false;
    }
    size_t superseded() const { return superseded_; }
    /// --conversation-cache-park-gain N: the longest parked entry this conversation's outgoing state supersedes, in
    /// tokens, 0 when it has none.  It is the entry drop_superseded() would remove, so the caller can tell whether a
    /// park now would only rewrite what a turn from now drops: the prefix such an entry holds is this conversation's
    /// prefix, and the conversation only appends, so the copy stays usable for the reuse it was made for.
    size_t parked_prefix_tokens(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images,
#ifdef STRATA_WITH_LOOP
                                const std::vector<ConversationCheckpoint>& checkpoints, bool cvec,
                                uint64_t loop_key = 0) const {
#else
                                const std::vector<ConversationCheckpoint>& checkpoints, bool cvec) const {
#endif
        size_t longest = 0;
        for (const auto& ep : entries_) {
            const auto& e = *ep;
#ifdef STRATA_WITH_LOOP
            if (e.cvec != cvec || e.loop_key != loop_key) continue;
#else
            if (e.cvec != cvec) continue;
#endif
            const ConversationCheckpoint* deepest = nullptr;
            for (const auto& c : e.checkpoints)
#ifdef STRATA_Q4_OPT
                if (!deepest || c.ids_view().size() > deepest->ids_view().size()) deepest = &c;
            bool holds = deepest && !deepest->ids_view().empty() && deepest->ids_view() == ids && deepest->imgs_view() == images;
            for (const auto& k : checkpoints)
                if (deepest && !deepest->ids_view().empty() && !holds && k.ids_view() == deepest->ids_view() && k.imgs_view() == deepest->imgs_view()) holds = true;
            if (holds) longest = std::max(longest, deepest->ids_view().size());
#else
                if (!deepest || c.ids.size() > deepest->ids.size()) deepest = &c;
            bool holds = deepest && !deepest->ids.empty() && deepest->ids == ids && deepest->imgs == images;
            for (const auto& k : checkpoints)
                if (deepest && !deepest->ids.empty() && !holds && k.ids == deepest->ids && k.imgs == deepest->imgs) holds = true;
            if (holds) longest = std::max(longest, deepest->ids.size());
#endif
            else if (live_extended_by(e, ids, images)) longest = std::max(longest, e.live.ids.size());   // (no checkpoint chain to report)
        }
        return longest;
    }
    size_t parked_covered_tokens(const std::vector<int32_t>& ids, const std::vector<ConversationImageKey>& images,
#ifdef STRATA_WITH_LOOP
                                 const std::vector<ConversationCheckpoint>& checkpoints, bool cvec,
                                 uint64_t loop_key = 0) const {
        size_t longest = parked_prefix_tokens(ids, images, checkpoints, cvec, loop_key);
#else
                                 const std::vector<ConversationCheckpoint>& checkpoints, bool cvec) const {
        size_t longest = parked_prefix_tokens(ids, images, checkpoints, cvec);
#endif
        for (const auto& ep : entries_) {
            const auto& e = *ep;
#ifdef STRATA_WITH_LOOP
            if (e.cvec != cvec || e.loop_key != loop_key || e.live.ids.empty() || e.live.ids.size() > ids.size()) continue;
#else
            if (e.cvec != cvec || e.live.ids.empty() || e.live.ids.size() > ids.size()) continue;
#endif
            if (!std::equal(e.live.ids.begin(), e.live.ids.end(), ids.begin())) continue;
            if (e.live.imgs.size() > images.size()) continue;
            if (!std::equal(e.live.imgs.begin(), e.live.imgs.end(), images.begin())) continue;
            if (e.live.imgs.size() < images.size() && images[e.live.imgs.size()].start < (int64_t) e.live.ids.size())
                continue;
            longest = std::max(longest, e.live.ids.size());
        }
        return longest;
    }

    // #9486 + #9703: Transactional put() — drop superseded entries and validate non-evictable headroom FIRST
    // (zero allocations on ordinary refusal), then complete all fallible allocations (shared_ptr + deque pushes)
    // BEFORE evicting any non-superseded victims so std::bad_alloc never desyncs entries_/serials_ or loses entries.
#ifdef STRATA_Q4_OPT
    void set_gdsf_enabled_for_test(bool on) { gdsf_override_ = on ? 1 : 0; }
    void set_ram_base_dedup_for_test(bool on) { ram_base_dedup_override_ = on ? 1 : 0; }
    void set_gdsf_giant_threshold_bytes(size_t b) { gdsf_giant_threshold_bytes_ = b; }
    void set_gdsf_base_partition_pct(size_t pct) { gdsf_base_partition_pct_ = std::min<size_t>(pct, 90); }
    void set_gdsf_probation_pct(size_t pct) { gdsf_probation_pct_ = std::min<size_t>(pct, 90); }
    uint64_t gdsf_giant_rejects() const noexcept { return gdsf_giant_rejects_; }

    bool gdsf_active() const noexcept {
        if (gdsf_override_ >= 0) return gdsf_override_ != 0;
        return conv_admit_gdsf_enabled();
    }
    bool ram_base_dedup_active() const noexcept {
        if (ram_base_dedup_override_ >= 0) return ram_base_dedup_override_ != 0;
        return conv_ram_base_dedup_enabled();
    }
    /// Route evicted SavedConversation shared_ptrs to an async drop worker so munmap()
    /// TLB shootdowns never stall the admission thread.
    void set_async_drop_sink(std::function<void(std::shared_ptr<SavedConversation>)> sink) {
        async_drop_sink_ = std::move(sink);
    }
    /// Locate the longest matching immutable base snapshot BEFORE allocating host KV buffers,
    /// enabling pre-alloc delta slicing [base_dedup_len .. n_tok).
    std::shared_ptr<const SavedConversation> find_dedup_base(
        const std::vector<int32_t>& ids,
        bool cvec,
        size_t expected_stage_images,
        const std::string& parent_base_key = {}
#ifdef STRATA_WITH_LOOP
        , uint64_t loop_key = 0
#endif
        ) const {
        if (ids.empty()) return nullptr;
        if (!parent_base_key.empty()) {
            for (size_t i = entries_.size(); i-- > 0;) {
                const auto& ep = entries_[i];
                if (!ep || !ep->is_immutable_base || ep->has_any_pending_dma() || ep->has_any_active_io()) continue;
#ifdef STRATA_WITH_LOOP
                if (ep->loop_key != loop_key) continue;
#endif
                if (ep->nvme_key == parent_base_key && ep->cvec == cvec &&
                    ep->stage_images.size() == expected_stage_images &&
                    !ep->live.ids.empty() && ep->live.ids.size() <= ids.size() &&
                    std::equal(ep->live.ids.begin(), ep->live.ids.end(), ids.begin())) {
                    return ep;
                }
            }
        }
        std::shared_ptr<const SavedConversation> best;
        size_t best_len = 0;
        for (size_t i = entries_.size(); i-- > 0;) {
            const auto& ep = entries_[i];
            if (!ep || !ep->is_immutable_base || ep->has_any_pending_dma() || ep->has_any_active_io()) continue;
#ifdef STRATA_WITH_LOOP
            if (ep->loop_key != loop_key) continue;
#endif
            const size_t btok = ep->live.ids.size();
            if (btok <= best_len || btok > ids.size()) continue;
            if (ep->cvec != cvec || ep->stage_images.size() != expected_stage_images) continue;
            if (std::equal(ep->live.ids.begin(), ep->live.ids.end(), ids.begin())) {
                best = ep;
                best_len = btok;
            }
        }
        return best;
    }
    /// Build a pre-attached ConversationKvReuse whose buffers alias [0 .. whole_toks) from `base`
    /// so conversation_kv_save allocates and D2H-copies ONLY [whole_toks .. n_tok).
    static ConversationKvReuse prepare_base_dedup_reuse(
        const std::shared_ptr<const SavedConversation>& base,
        const std::vector<int32_t>& child_ids,
        int64_t& out_whole_toks,
        int64_t idx_block = 0) {
        out_whole_toks = 0;
        ConversationKvReuse out;
        if (!base || base->live.ids.empty() || base->live.ids.size() > child_ids.size()) return out;
        if (base->has_any_pending_dma() || base->has_any_active_io()) return out;
        const size_t btok = base->live.ids.size();
        auto build_stage = [&](const SavedConversation& bs, ConversationKvReuse& dst) -> int64_t {
            dst.kv.clear();
            dst.kv.resize(bs.kv.size());
            int64_t min_whole = 0;
            for (size_t l = 0; l < bs.kv.size(); ++l) {
                const ConversationKv& bk = bs.kv[l];
                ConversationKv& ck = dst.kv[l];
                ck.format = bk.format;
                ck.cells = bk.cells;
                ck.heads = bk.heads;
                ck.head_dim = bk.head_dim;
                ck.page_size = bk.page_size;
                ck.pooled_rows = bk.pooled_rows;
                ck.idx_dim = bk.idx_dim;
                if (bk.page_size <= 0 || bk.cells <= 0) continue;
                auto gcd64 = [](int64_t a, int64_t b) noexcept -> int64_t {
                    while (b != 0) { const int64_t t = a % b; a = b; b = t; }
                    return a > 0 ? a : 1;
                };
                const int64_t align_toks = (idx_block > 0)
                    ? (bk.page_size / gcd64(bk.page_size, idx_block)) * idx_block
                    : std::max<int64_t>(bk.page_size, 4);
                const int64_t whole_toks = (static_cast<int64_t>(btok) / align_toks) * align_toks;
                if (whole_toks <= 0 || whole_toks > bk.cells) continue;
                auto attach = [&](ConversationBuffer& d, const ConversationBuffer& s, size_t pfx) {
                    if (pfx == 0 || pfx > s.size()) return;
                    std::shared_ptr<const ConversationBuffer> alias(base, &s);
                    (void) d.attach_shared_prefix(std::move(alias), pfx, pfx);
                };
                auto cell_pfx = [&](const ConversationBuffer& s) -> size_t {
                    if (s.empty() || (s.size() % static_cast<size_t>(bk.cells)) != 0) return 0;
                    return static_cast<size_t>(whole_toks) * (s.size() / static_cast<size_t>(bk.cells));
                };
                attach(ck.k, bk.k, cell_pfx(bk.k));
                attach(ck.v, bk.v, cell_pfx(bk.v));
                attach(ck.k_scale, bk.k_scale, cell_pfx(bk.k_scale));
                attach(ck.v_scale, bk.v_scale, cell_pfx(bk.v_scale));
                // Only attach pooled indexer prefix when idx_block is explicitly provided and verified against pooled_rows.
                if (idx_block > 0 && bk.pooled_rows > 0 && bk.idx_dim > 0 && !bk.pooled.empty() &&
                    (bk.pooled.size() % static_cast<size_t>(bk.pooled_rows)) == 0 &&
                    ((bk.cells + idx_block - 1) / idx_block) == bk.pooled_rows) {
                    const size_t row_bytes = bk.pooled.size() / static_cast<size_t>(bk.pooled_rows);
                    const int64_t complete_rows = std::min<int64_t>(whole_toks / idx_block, bk.pooled_rows);
                    if (complete_rows > 0) {
                        attach(ck.pooled, bk.pooled, static_cast<size_t>(complete_rows) * row_bytes);
                    }
                }
                if (min_whole == 0 || whole_toks < min_whole) min_whole = whole_toks;
            }
            dst.captured_tokens = min_whole;
            dst.unchanged_tokens = min_whole;
            return min_whole;
        };
        int64_t w0 = build_stage(*base, out);
        out.stages.resize(base->stage_images.size());
        for (size_t k = 0; k < base->stage_images.size(); ++k) {
            const int64_t wk = build_stage(base->stage_images[k], out.stages[k]);
            if (wk == 0) { out = {}; return out; }
            if (w0 == 0 || wk < w0) w0 = wk;
        }
        if (w0 <= 0) { out = {}; return out; }
        out.captured_tokens = w0;
        out.unchanged_tokens = w0;
        for (auto& st : out.stages) { st.captured_tokens = w0; st.unchanged_tokens = w0; }
        out.ids.assign(child_ids.begin(), child_ids.begin() + static_cast<size_t>(w0));
        out_whole_toks = w0;
        return out;
    }

    bool can_admit_beside_fixed(size_t n, size_t held, bool incoming_is_base = false,
                                bool incoming_one_hit_giant = false) {
        if (gdsf_active() && incoming_one_hit_giant) {
            const size_t prob_cap = (budget_ * gdsf_probation_pct_) / 100;
            const bool needs_evict = (entries_.size() >= slots_ || bytes() + held + n > budget_);
            if (needs_evict && n > prob_cap) {
                ++gdsf_giant_rejects_;
                return false;
            }
        }
        size_t kept = 0, kept_bytes = 0;
        protected_floor(incoming_is_base, incoming_one_hit_giant, kept, kept_bytes);
        if (kept >= slots_ || kept_bytes > budget_ - held - n) {
            if (guarded_ != 0 && index_of(guarded_) != SIZE_MAX) guard_blocked_ = true;
            if (gdsf_active() && incoming_one_hit_giant) ++gdsf_giant_rejects_;
            return false;
        }
        return true;
    }
    bool put(SavedConversation&& image, size_t held = 0, uint64_t* serial_out = nullptr) {
        if (ram_base_dedup_active() && !image.is_immutable_base && !image.base_ref &&
            !image.has_any_pending_dma() && !image.has_any_active_io()) {
            try_deduplicate_against_cached_bases(image);
        }
        const size_t n = image.bytes();
        if (!enabled() || held > budget_ || n > budget_ - held) return false;
        uint32_t incoming_hits = image.gdsf_hits;
        if (gdsf_active()) {
            const uint32_t est = cms_peek_entry(image) + 1u;
            incoming_hits = std::max<uint32_t>(image.gdsf_hits, est);
        }
        const bool one_hit_giant = gdsf_active() && !image.is_immutable_base &&
                                   n > gdsf_giant_threshold_bytes_ && incoming_hits < 2u;
        if (one_hit_giant && !can_admit_beside_fixed(n, held, false, true)) return false;
        if (!image.is_immutable_base) {
#ifdef STRATA_WITH_LOOP
            drop_superseded(image.live.ids, image.live.imgs, image.checkpoints, image.cvec, nullptr, image.loop_key);
#else
            drop_superseded(image.live.ids, image.live.imgs, image.checkpoints, image.cvec);
#endif
        }
        if (!can_admit_beside_fixed(n, held, image.is_immutable_base, one_hit_giant)) return false;
        image.last_active_ms = SavedConversation::steady_ms_now();
        image.evicted_from_ram = false;
        if (gdsf_active()) {
            const uint32_t recorded = cms_touch_entry(image);
            image.gdsf_hits = std::max<uint32_t>(image.gdsf_hits, recorded);
        }
        auto ptr = std::make_shared<SavedConversation>(std::move(image));
        try {
            if (!commit_shared_transactional(ptr, n, held, serial_out, /*already_dropped=*/true,
                                             ptr->is_immutable_base, one_hit_giant)) {
                image = std::move(*ptr);
                return false;
            }
            return true;
        } catch (...) {
            image = std::move(*ptr);
            throw;
        }
    }
    bool put_shared(std::shared_ptr<SavedConversation> ptr, size_t held = 0, uint64_t* serial_out = nullptr) {
        if (!ptr) return false;
        if (ram_base_dedup_active() && !ptr->is_immutable_base && !ptr->base_ref &&
            !ptr->has_any_pending_dma() && !ptr->has_any_active_io()) {
            try_deduplicate_against_cached_bases(*ptr);
        }
        const size_t n = ptr->bytes();
        if (!enabled() || held > budget_ || n > budget_ - held) return false;
        uint32_t incoming_hits = ptr->gdsf_hits;
        if (gdsf_active()) {
            const uint32_t est = cms_peek_entry(*ptr) + 1u;
            incoming_hits = std::max<uint32_t>(ptr->gdsf_hits, est);
        }
        const bool one_hit_giant = gdsf_active() && !ptr->is_immutable_base &&
                                   n > gdsf_giant_threshold_bytes_ && incoming_hits < 2u;
        if (one_hit_giant && !can_admit_beside_fixed(n, held, false, true)) return false;
        if (!ptr->is_immutable_base) {
#ifdef STRATA_WITH_LOOP
            drop_superseded(ptr->live.ids, ptr->live.imgs, ptr->checkpoints, ptr->cvec, nullptr, ptr->loop_key, ptr.get());
#else
            drop_superseded(ptr->live.ids, ptr->live.imgs, ptr->checkpoints, ptr->cvec, nullptr, ptr.get());
#endif
        }
        if (!can_admit_beside_fixed(n, held, ptr->is_immutable_base, one_hit_giant)) return false;
        ptr->last_active_ms = SavedConversation::steady_ms_now();
        ptr->evicted_from_ram = false;
        if (gdsf_active()) {
            const uint32_t recorded = cms_touch_entry(*ptr);
            ptr->gdsf_hits = std::max<uint32_t>(ptr->gdsf_hits, recorded);
        }
        const bool is_base = ptr->is_immutable_base;
        return commit_shared_transactional(std::move(ptr), n, held, serial_out, /*already_dropped=*/true,
                                           is_base, one_hit_giant);
    }
    bool commit_shared_transactional(std::shared_ptr<SavedConversation> ptr, size_t n, size_t held,
                                     uint64_t* serial_out, bool already_dropped,
                                     bool incoming_is_base = false, bool incoming_one_hit_giant = false) {
        (void) already_dropped;
        const uint64_t ser = next_serial_;
        serials_.push_back(ser);
        try {
            entries_.push_back(ptr);
        } catch (...) {
            serials_.pop_back();
            throw;
        }
        const SavedConversation* self_ptr = ptr.get();
        try {
            trim_pool(held + n);
        } catch (...) {
            entries_.pop_back();
            serials_.pop_back();
            throw;
        }
        if (bytes() > budget_ - held - n) reuse_ = {};
        while (entries_.size() > 1 && ((entries_.size() - 1) >= slots_ || bytes_ > budget_ - held - n)) {
            if (!drop_oldest_excluding(self_ptr, incoming_is_base, incoming_one_hit_giant)) {
                entries_.pop_back();
                serials_.pop_back();
                return false;
            }
        }
        ++next_serial_;
        bytes_ += n;
        if (serial_out) *serial_out = ser;
        return true;
    }
#else
    bool can_admit_beside_fixed(size_t n, size_t held) {
        auto stays = [&](size_t i) {
            return entries_[i]->pinned() || entries_[i]->admission_pinned() || (guarded_ != 0 && serials_[i] == guarded_);
        };
        size_t kept = 0, kept_bytes = 0;
        for (size_t i = 0; i < entries_.size(); ++i)
            if (stays(i)) { ++kept; kept_bytes += entries_[i]->bytes(); }
        if (kept >= slots_ || kept_bytes > budget_ - held - n) {
            if (guarded_ != 0 && index_of(guarded_) != SIZE_MAX) guard_blocked_ = true;
            return false;
        }
        return true;
    }
    bool put(SavedConversation&& image, size_t held = 0, uint64_t* serial_out = nullptr) {
        const size_t n = image.bytes();
        if (!enabled() || held > budget_ || n > budget_ - held) return false;
        if (!image.is_immutable_base) {
#ifdef STRATA_WITH_LOOP
            drop_superseded(image.live.ids, image.live.imgs, image.checkpoints, image.cvec, nullptr, image.loop_key);
#else
            drop_superseded(image.live.ids, image.live.imgs, image.checkpoints, image.cvec);
#endif
        }
        if (!can_admit_beside_fixed(n, held)) return false;
        auto ptr = std::make_shared<SavedConversation>(std::move(image));
        try {
            if (!commit_shared_transactional(ptr, n, held, serial_out, /*already_dropped=*/true)) {
                image = std::move(*ptr);
                return false;
            }
            return true;
        } catch (...) {
            image = std::move(*ptr);
            throw;
        }
    }
    bool put_shared(std::shared_ptr<SavedConversation> ptr, size_t held = 0, uint64_t* serial_out = nullptr) {
        if (!ptr) return false;
        const size_t n = ptr->bytes();
        if (!enabled() || held > budget_ || n > budget_ - held) return false;
        if (!ptr->is_immutable_base) {
#ifdef STRATA_WITH_LOOP
            drop_superseded(ptr->live.ids, ptr->live.imgs, ptr->checkpoints, ptr->cvec, nullptr, ptr->loop_key, ptr.get());
#else
            drop_superseded(ptr->live.ids, ptr->live.imgs, ptr->checkpoints, ptr->cvec, nullptr, ptr.get());
#endif
        }
        if (!can_admit_beside_fixed(n, held)) return false;
        return commit_shared_transactional(std::move(ptr), n, held, serial_out, /*already_dropped=*/true);
    }
    bool commit_shared_transactional(std::shared_ptr<SavedConversation> ptr, size_t n, size_t held,
                                     uint64_t* serial_out, bool already_dropped) {
        (void) already_dropped;
        const uint64_t ser = next_serial_;
        serials_.push_back(ser);
        try {
            entries_.push_back(ptr);
        } catch (...) {
            serials_.pop_back();
            throw;
        }
        const SavedConversation* self_ptr = ptr.get();
        try {
            trim_pool(held + n);
        } catch (...) {
            entries_.pop_back();
            serials_.pop_back();
            throw;
        }
        if (bytes() > budget_ - held - n) reuse_ = {};
        while (entries_.size() > 1 && ((entries_.size() - 1) >= slots_ || bytes_ > budget_ - held - n)) {
            if (!drop_oldest_excluding(self_ptr)) {
                entries_.pop_back();
                serials_.pop_back();
                return false;
            }
        }
        ++next_serial_;
        bytes_ += n;
        if (serial_out) *serial_out = ser;
        return true;
    }
#endif

    // Exchange publication must finish every fallible step before removing old entries.
    bool put_exchanged(SavedConversation&& image, size_t held = 0) {
        const size_t n = image.bytes();
        if (!can_fit(n, held)) return false;
        auto ptr = std::make_shared<SavedConversation>(std::move(image));
        try { serials_.push_back(next_serial_); }
        catch (...) { image = std::move(*ptr); throw; }
        try { entries_.push_back(ptr); }
        catch (...) { serials_.pop_back(); image = std::move(*ptr); throw; }
        auto saved_ckpts = std::move(ptr->checkpoints);
        ptr->checkpoints.clear();
        try { trim_pool(held + n); }
        catch (...) {
            ptr->checkpoints = std::move(saved_ckpts);
            entries_.pop_back(); serials_.pop_back();
            image = std::move(*ptr);
            throw;
        }
        ptr->checkpoints = std::move(saved_ckpts);
#ifdef STRATA_WITH_LOOP
        drop_superseded(ptr->live.ids, ptr->live.imgs, ptr->checkpoints, ptr->cvec, nullptr, ptr->loop_key, ptr.get());
#else
        drop_superseded(ptr->live.ids, ptr->live.imgs, ptr->checkpoints, ptr->cvec, nullptr, ptr.get());
#endif
        ++next_serial_;
        bytes_ += n;
        return true;
    }

private:
    // gives the pool's idle bytes back as far as images + idle + `incoming` would pass the budget (images alone never
    // need more than the loop in make_room leaves them)
    void trim_pool(size_t incoming_and_held) {
        if (pool_ == nullptr) return;
        const size_t total = bytes() + pool_->idle_bytes();
        if (incoming_and_held > budget_ || total > budget_ - incoming_and_held) pool_->shrink(total - (budget_ - std::min(budget_, incoming_and_held)));
    }
#ifdef STRATA_Q4_OPT
    static uint64_t cms_hash_entry(const SavedConversation& e) noexcept {
        uint64_t h = 14695981039346656037ULL;
        if (!e.nvme_key.empty()) {
            for (unsigned char c : e.nvme_key) { h ^= c; h *= 1099511628211ULL; }
            return h;
        }
        const size_t n = std::min<size_t>(e.live.ids.size(), 64);
        for (size_t i = 0; i < n; ++i) {
            uint32_t v = static_cast<uint32_t>(e.live.ids[i]);
            for (int b = 0; b < 4; ++b) { h ^= (v & 0xFFu); h *= 1099511628211ULL; v >>= 8; }
        }
        h ^= static_cast<uint64_t>(e.is_immutable_base ? 0x9E3779B97F4A7C15ULL : 0ULL);
        return h;
    }
    uint32_t cms_peek_entry(const SavedConversation& e) const noexcept {
        const uint64_t h = cms_hash_entry(e);
        uint32_t mn = 15u;
        for (size_t r = 0; r < 4; ++r) {
            const uint64_t mix = h ^ (0x9E3779B97F4A7C15ULL * (r + 1));
            const size_t col = static_cast<size_t>((mix ^ (mix >> 33)) & 1023ULL);
            const uint8_t byte = cms_nibbles_[r][col >> 1];
            const uint32_t val = (col & 1) ? static_cast<uint32_t>(byte >> 4) : static_cast<uint32_t>(byte & 0xFu);
            if (val < mn) mn = val;
        }
        return mn;
    }
    uint32_t cms_touch_entry(const SavedConversation& e) const noexcept {
        if (++cms_ops_ >= 4096u) {
            cms_ops_ = 0;
            for (auto& row : cms_nibbles_) {
                for (uint8_t& b : row) {
                    const uint8_t lo = static_cast<uint8_t>((b & 0x0Fu) >> 1);
                    const uint8_t hi = static_cast<uint8_t>(((b >> 4) & 0x0Fu) >> 1);
                    b = static_cast<uint8_t>((hi << 4) | lo);
                }
            }
        }
        const uint64_t h = cms_hash_entry(e);
        uint32_t mn = 15u;
        for (size_t r = 0; r < 4; ++r) {
            const uint64_t mix = h ^ (0x9E3779B97F4A7C15ULL * (r + 1));
            const size_t col = static_cast<size_t>((mix ^ (mix >> 33)) & 1023ULL);
            uint8_t& byte = cms_nibbles_[r][col >> 1];
            uint32_t val = (col & 1) ? static_cast<uint32_t>(byte >> 4) : static_cast<uint32_t>(byte & 0xFu);
            if (val < 15u) ++val;
            if (col & 1) byte = static_cast<uint8_t>((byte & 0x0Fu) | (val << 4));
            else byte = static_cast<uint8_t>((byte & 0xF0u) | (val & 0x0Fu));
            if (val < mn) mn = val;
        }
        return mn;
    }
    size_t total_immutable_base_bytes(const SavedConversation* skip = nullptr) const noexcept {
        size_t n = 0;
        for (const auto& ep : entries_) {
            if (ep && ep.get() != skip && ep->is_immutable_base) n += ep->bytes();
        }
        return n;
    }
    /// Exact protected floor matching stays_for() + select_victim_index() across all evictions:
    /// guarantees commit_shared_transactional() and make_room() never evict entries and then fail.
    void protected_floor(bool incoming_is_base, bool incoming_one_hit_giant,
                         size_t& kept_slots, size_t& kept_bytes) const noexcept {
        kept_slots = 0;
        kept_bytes = 0;
        if (!gdsf_active()) {
            for (size_t i = 0; i < entries_.size(); ++i) {
                const auto& e = *entries_[i];
                if (e.pinned() || e.admission_pinned() || (guarded_ != 0 && serials_[i] == guarded_)) {
                    ++kept_slots;
                    kept_bytes += e.bytes();
                }
            }
            return;
        }
        size_t fixed_slots = 0;
        size_t fixed_nonbase_bytes = 0;
        size_t fixed_base_bytes = 0;
        size_t unpinned_base_slots = 0;
        size_t unpinned_base_bytes = 0;
        for (size_t i = 0; i < entries_.size(); ++i) {
            const auto& e = *entries_[i];
            const size_t eb = e.bytes();
            const bool strictly_fixed =
                e.pinned() || e.admission_pinned() || (guarded_ != 0 && serials_[i] == guarded_) ||
                (incoming_one_hit_giant && (e.is_immutable_base || e.gdsf_hits >= 2u));
            if (strictly_fixed) {
                ++fixed_slots;
                if (e.is_immutable_base) fixed_base_bytes += eb;
                else fixed_nonbase_bytes += eb;
            } else if (e.is_immutable_base) {
                ++unpinned_base_slots;
                unpinned_base_bytes += eb;
            }
        }
        if (incoming_is_base || incoming_one_hit_giant) {
            kept_slots = fixed_slots;
            kept_bytes = fixed_nonbase_bytes + fixed_base_bytes;
            return;
        }
        const size_t base_cap = (budget_ * gdsf_base_partition_pct_) / 100;
        const size_t base_bytes_total = fixed_base_bytes + unpinned_base_bytes;
        const size_t protected_base_bytes = std::max(fixed_base_bytes, std::min(base_bytes_total, base_cap));
        kept_bytes = fixed_nonbase_bytes + protected_base_bytes;
        kept_slots = (base_bytes_total <= base_cap) ? (fixed_slots + unpinned_base_slots) : fixed_slots;
    }
    bool stays_for(size_t i, bool incoming_is_base, bool incoming_one_hit_giant, size_t base_bytes_total) const noexcept {
        const auto& e = *entries_[i];
        if (e.pinned() || e.admission_pinned() || (guarded_ != 0 && serials_[i] == guarded_)) return true;
        if (!gdsf_active()) return false;
        const size_t base_cap = (budget_ * gdsf_base_partition_pct_) / 100;
        if (e.is_immutable_base) {
            if (incoming_one_hit_giant) return true;
            if (!incoming_is_base && base_bytes_total <= base_cap) return true;
        }
        if (incoming_one_hit_giant && e.gdsf_hits >= 2u) return true;
        return false;
    }
    double gdsf_keep_score(size_t i, uint64_t now_ms) const noexcept {
        const auto& ep = entries_[i];
        const auto& e = *ep;
        const double fanout = e.is_immutable_base
            ? (4.0 * static_cast<double>(std::max<long>(1L, ep.use_count())))
            : 1.0;
        const double hits = static_cast<double>(std::max<uint32_t>(1u, e.gdsf_hits));
        const double toks = static_cast<double>(std::max<size_t>(1u, e.live.ids.size()));
        const double sz = static_cast<double>(std::max<size_t>(1u, e.bytes()));
        const double age_s = (now_ms > e.last_active_ms && e.last_active_ms > 0)
            ? static_cast<double>(now_ms - e.last_active_ms) / 1000.0
            : 0.0;
        const double decay = std::exp2(-age_s / 1800.0);
        return (fanout * (1.0 + std::log2(1.0 + hits)) * toks / sz) * decay;
    }
    size_t select_victim_index(const SavedConversation* skip, bool incoming_is_base,
                               bool incoming_one_hit_giant) const noexcept {
        const size_t base_bytes = total_immutable_base_bytes(skip);
        if (!gdsf_active()) {
            size_t pick = SIZE_MAX;
            for (size_t i = 0; i < entries_.size(); ++i) {
                if (entries_[i].get() == skip) continue;
                if (entries_[i]->pinned() || entries_[i]->admission_pinned() ||
                    (guarded_ != 0 && serials_[i] == guarded_)) continue;
                if (pick == SIZE_MAX) pick = i;
                if (!shared_sink_) break;
                const bool clean = entries_[i]->nvme_key.empty() ||
                    (entries_[i]->io_guard &&
                     entries_[i]->io_guard->nvme_clean_seq.load(std::memory_order_acquire) >= entries_[i]->live.ids.size());
                if (clean) { pick = i; break; }
            }
            return pick;
        }
        const uint64_t now_ms = SavedConversation::steady_ms_now();
        size_t best_clean = SIZE_MAX, best_any = SIZE_MAX;
        double best_clean_score = 0.0, best_any_score = 0.0;
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].get() == skip) continue;
            if (stays_for(i, incoming_is_base, incoming_one_hit_giant, base_bytes)) continue;
            const double sc = gdsf_keep_score(i, now_ms);
            if (best_any == SIZE_MAX || sc < best_any_score) {
                best_any = i;
                best_any_score = sc;
            }
            if (shared_sink_) {
                const bool clean = entries_[i]->nvme_key.empty() ||
                    (entries_[i]->io_guard &&
                     entries_[i]->io_guard->nvme_clean_seq.load(std::memory_order_acquire) >= entries_[i]->live.ids.size());
                if (clean && (best_clean == SIZE_MAX || sc < best_clean_score)) {
                    best_clean = i;
                    best_clean_score = sc;
                }
            }
        }
        return (shared_sink_ && best_clean != SIZE_MAX) ? best_clean : best_any;
    }
    void try_deduplicate_against_cached_bases(SavedConversation& child) const {
        if (child.is_immutable_base || child.base_ref || child.live.ids.empty()) return;
        if (child.has_any_pending_dma() || child.has_any_active_io()) return;
        std::shared_ptr<const SavedConversation> best_base;
        size_t best_len = 0;
        if (!child.parent_base_key.empty()) {
            for (size_t i = entries_.size(); i-- > 0;) {
                const auto& ep = entries_[i];
                if (ep && ep->is_immutable_base && !ep->has_any_pending_dma() && !ep->has_any_active_io() &&
                    ep->nvme_key == child.parent_base_key &&
                    ep->live.ids.size() <= child.live.ids.size()) {
                    best_base = ep;
                    best_len = ep->live.ids.size();
                    break;
                }
            }
        }
        if (!best_base) {
            for (size_t i = entries_.size(); i-- > 0;) {
                const auto& ep = entries_[i];
                if (!ep || !ep->is_immutable_base || ep->has_any_pending_dma() || ep->has_any_active_io()) continue;
                const size_t btok = ep->live.ids.size();
                if (btok <= best_len || btok > child.live.ids.size()) continue;
                if (ep->geometry != child.geometry || ep->layer_lo != child.layer_lo ||
                    ep->layer_hi != child.layer_hi || ep->cvec != child.cvec) continue;
                if (std::equal(ep->live.ids.begin(), ep->live.ids.end(), child.live.ids.begin())) {
                    best_base = ep;
                    best_len = btok;
                }
            }
        }
        if (best_base) {
            (void) deduplicate_conversation_against_base(child, best_base, /*verify_bytes=*/true);
        }
    }
    bool drop_oldest() { return drop_oldest_excluding(nullptr, false, false); }
    bool drop_oldest_excluding(const SavedConversation* skip, bool incoming_is_base = false,
                               bool incoming_one_hit_giant = false) {
        const size_t pick = select_victim_index(skip, incoming_is_base, incoming_one_hit_giant);
        if (pick == SIZE_MAX) return false;
        std::shared_ptr<SavedConversation> victim = std::move(entries_[pick]);
        bytes_ -= victim->bytes();
        if (!victim->nvme_key.empty()) record_evicted_key(victim->nvme_key);
        erase(pick);
        ++evictions_;
        victim->evicted_from_ram = true;
        if (shared_sink_) {
            shared_sink_(std::move(victim));
        } else if (sink_) {
            victim->wait_io_idle(true);
            sink_(std::move(*victim));   // (its RAM is freed when the sink is done with it)
        } else if (async_drop_sink_) {
            async_drop_sink_(std::move(victim));
        }
        return true;
    }
#else
    bool drop_oldest() { return drop_oldest_excluding(nullptr); }
    // evict_oldest() without handing the memory back (make_room's loop)
    bool drop_oldest_excluding(const SavedConversation* skip) {
        // the oldest entry that holds no pinned shared prefix and is not the guarded (borrowed) donor;
        // when Tier 3 NVMe persistence is wired (shared_sink_), prefer clean victims first (O(1) RAM drop).
        size_t pick = SIZE_MAX;
        for (size_t i = 0; i < entries_.size(); ++i) {
            if (entries_[i].get() == skip) continue;
            if (entries_[i]->pinned() || entries_[i]->admission_pinned() || (guarded_ != 0 && serials_[i] == guarded_)) continue;
            if (pick == SIZE_MAX) pick = i;
            if (!shared_sink_) break;
            const bool clean = entries_[i]->nvme_key.empty() ||
                (entries_[i]->io_guard &&
                 entries_[i]->io_guard->nvme_clean_seq.load(std::memory_order_acquire) >= entries_[i]->live.ids.size());
            if (clean) { pick = i; break; }
        }
        if (pick == SIZE_MAX) return false;
        std::shared_ptr<SavedConversation> victim = std::move(entries_[pick]);
        bytes_ -= victim->bytes();
        if (!victim->nvme_key.empty()) record_evicted_key(victim->nvme_key);
        erase(pick);
        ++evictions_;
        if (shared_sink_) {
            shared_sink_(std::move(victim));
        } else if (sink_) {
            victim->wait_io_idle(true);
            sink_(std::move(*victim));   // (its RAM is freed when the sink is done with it)
        }
        return true;
    }
#endif
    void erase(size_t index) {
        entries_.erase(entries_.begin() + (std::ptrdiff_t) index);
        serials_.erase(serials_.begin() + (std::ptrdiff_t) index);
    }
    void record_evicted_key(const std::string& key) {
        if (key.empty()) return;
        if (evicted_keys_.size() >= 4096) evicted_keys_.erase(evicted_keys_.begin());
        evicted_keys_.push_back(key);
    }
    size_t budget_ = 0, slots_ = 0, bytes_ = 0, evictions_ = 0, superseded_ = 0, borrowed_ = 0;
    int64_t min_tokens_ = 0;   // --conversation-cache-min-tokens: 0 parks every conversation, whatever its size
    std::deque<std::shared_ptr<SavedConversation>> entries_; // least recently active first
    std::deque<uint64_t> serials_;          // entries_[i]'s identity, never reused
    uint64_t next_serial_ = 1, guarded_ = 0;
    bool guard_blocked_ = false;
    ConversationKvReuse reuse_;
    SegmentPoolBudget* pool_ = nullptr;   // STRATA_PARK_SEGPOOL_MIB (not owned)
    std::function<void(SavedConversation&&)> sink_;
    std::function<void(std::shared_ptr<SavedConversation>)> shared_sink_;
    std::vector<std::string> evicted_keys_;   // P2: where an evicted conversation goes (set_evict_sink)
#ifdef STRATA_Q4_OPT
    mutable std::array<std::array<uint8_t, 512>, 4> cms_nibbles_{};
    mutable uint32_t cms_ops_ = 0;
    int gdsf_override_ = -1;
    int ram_base_dedup_override_ = -1;
    std::function<void(std::shared_ptr<SavedConversation>)> async_drop_sink_;
    size_t gdsf_giant_threshold_bytes_ = size_t(1536) << 20;  // 1.5 GiB one-hit giant filter
    size_t gdsf_base_partition_pct_ = 30;                     // 30% protected immutable base partition
    size_t gdsf_probation_pct_ = 15;                          // 15% probation cap for one-hit giants
    uint64_t gdsf_giant_rejects_ = 0;
#endif
};

} // namespace strata::core
