#include "strata/core/conversation_snapshot.hpp"
#ifdef STRATA_Q4_OPT
#include "strata/core/conversation_segment_pool.hpp"
#include "strata/core/pinned_bounce_ring.hpp"
#endif
#include "strata/core/conversation_stage_guard.hpp"
#include "strata/core/env_flag.hpp"
#ifdef STRATA_Q4_OPT
#include "strata/core/on_device.hpp"
#endif
#include "strata/kernels/native_qsa_indexer.hpp"
#ifdef STRATA_Q4_OPT
#include "strata/core/q4_opt.hpp"
#include "strata/kernels/verify_kernels.hpp"
#endif
#include <cuda_fp16.h>
#include "conversation_checked.hpp"
#include "conversation_copy.hpp"
#include "conversation_trace.hpp"
#ifdef STRATA_WITH_LOOP
#include "strata/kernels/loop_adapter.hpp"
#endif
#include <chrono>
#include <cstdio>
#include <cstdlib>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <future>
#include <limits>
#include <mutex>
#if defined(__linux__)
#include <cerrno>
#include <sys/mman.h>
#endif

namespace strata::core {
namespace {
using conversation_detail::add;
using conversation_detail::product;

std::array<int64_t, 18> geometry_key(const ModelGeometry& g) {
    return {g.n_embd, g.n_layers, g.qsa_interval, g.ssm_state_size, g.ssm_k_heads,
            g.ssm_v_heads, g.ssm_d_conv, g.ssm_conv_channels, g.ssm_value_dim,
            g.n_head, g.n_head_kv, g.head_dim, g.idx_q_heads, g.idx_key_dim,
            g.hc, g.hc_lr, g.n_expert, g.n_ff};
}

bool fail(std::string& error, const char* message) {
    error = std::string("conversation snapshot: ") + message;
    return false;
}

bool sync(std::string& error) {
    const auto status = cudaDeviceSynchronize();
    if (status == cudaSuccess) return true;
    error = std::string("conversation snapshot synchronize: ") + cudaGetErrorString(status);
    return false;
}

// Running-state copies use a private nonblocking stream. Drain the producing streams, materialize/reset on the
// current device, and complete those operations before that stream can read or overwrite the state.
bool prepare_deferred(const SessionState* from, const SessionState* to, std::string& error) {
    if ((!from || !from->gdn_defer) && (!to || !to->gdn_defer)) return true;
    if (!sync(error)) return false;
    if (from) from->flush_gdn_deferred(nullptr);
    if (to && !to->reset_gdn_deferred(nullptr)) return fail(error, "deferred GDN reset failed");
    return sync(error);
}

bool copy(void* dst, const void* src, size_t bytes, std::string& error, bool queued = false) {
    if (!bytes) return true;
    if (!dst || !src) return fail(error, "missing running-state buffer");
    const auto status = conversation_detail::copy_nonblocking(dst, src, bytes, queued);
    if (status == cudaSuccess) return true;
    error = std::string("conversation snapshot running-state copy: ") + cudaGetErrorString(status);
    return false;
}

// The session's carve (#216): `qsa_states` keeps global ordinals and holds the owned ones
// [qsa_ord0, qsa_ord0 + qsa_alloc); `gdn_state` holds `gdn_alloc` rows. A whole-model session owns every layer.
size_t owned_qsa(const SessionState& ss) { return (size_t) std::max<int64_t>(ss.qsa_alloc, 0); }
const QsaState& owned(const SessionState& ss, size_t j) { return ss.qsa_states[(size_t) ss.qsa_ord0 + j]; }

bool image_keys(const std::vector<ConversationImageKey>& images, size_t tokens) {
    int64_t previous = -1;
    for (const auto& image : images) {
        if (image.start <= previous || image.start < 0 || (uint64_t) image.start >= tokens) return false;
        previous = image.start;
    }
    return true;
}

bool checkpoint_targets(const SessionState& ss, const ModelGeometry& g, size_t tokens,
                        ConversationStateSizes& z, std::string& error) {
    if (!conversation_session_sizes(g, ss, z, error)) return false;
    if (ss.max_cells < 0 || tokens > (uint64_t) ss.max_cells || (z.gdn && !ss.gdn_state) ||
        (owned_qsa(ss) && !ss.qsa_states)) return fail(error, "invalid session running-state targets");
    for (size_t j = 0; j < owned_qsa(ss); ++j) {
        const auto& st = owned(ss, j);
        const auto block = strata::kernels::qsa_real_shapes().idx_block;
        size_t pooled_bytes = 0;
        if (!st.idx_tail || !st.idx_dead || !st.idx_block_pos || !st.idx_pooled ||
            st.max_cells < 0 || tokens > (uint64_t) st.max_cells ||
            (tokens && tokens / (uint64_t) block >= (uint64_t) std::max<int64_t>(0, st.idx_pooled_rows)) ||
            !product(pooled_bytes, {tokens / (uint64_t) block + 1, (uint64_t) g.idx_key_dim, sizeof(float)}))
            return fail(error, "invalid indexer running-state target");
    }
    return true;
}

bool view_validate(const ConversationView& view, const SessionState& ss,
                   const ModelGeometry& g, std::string& error) {
    ConversationStateSizes z;
    if (!checkpoint_targets(ss, g, view.ids.size(), z, error)) return false;
    if (view.ids.empty() || !image_keys(view.images, view.ids.size()) ||
        std::any_of(view.ids.begin(), view.ids.end(), [](int32_t id) { return id < 0; }))
        return fail(error, "invalid live token/image metadata");
    for (const auto& c : view.checkpoints) {
#ifdef STRATA_Q4_OPT
        const auto& c_ids = c.ids_view();
        const auto& c_imgs = c.imgs_view();
        if ((!c.is_shared() && !c.stage_parts.empty()) || c_ids.empty() || c_ids.size() > view.ids.size() ||
            !std::equal(c_ids.begin(), c_ids.end(), view.ids.begin()))
            return fail(error, "checkpoint is not a live token prefix");
        if (!conversation_checkpoint_validate(c, ss, g, error)) return false;
        size_t image = 0;
        for (const auto& key : view.images) {
            if ((uint64_t) key.start >= c_ids.size()) break;
            if (image >= c_imgs.size() || !(c_imgs[image++] == key))
                return fail(error, "checkpoint image identity differs");
        }
        if (image != c_imgs.size()) return fail(error, "checkpoint image prefix differs");
#else
        if (!c.stage_parts.empty() || c.ids.empty() || c.ids.size() > view.ids.size() ||
            !std::equal(c.ids.begin(), c.ids.end(), view.ids.begin()))
            return fail(error, "checkpoint is not a live token prefix");
        if (!conversation_checkpoint_validate(c, ss, g, error)) return false;
        size_t image = 0;
        for (const auto& key : view.images) {
            if ((uint64_t) key.start >= c.ids.size()) break;
            if (image >= c.imgs.size() || !(c.imgs[image++] == key))
                return fail(error, "checkpoint image identity differs");
        }
        if (image != c.imgs.size()) return fail(error, "checkpoint image prefix differs");
#endif
    }
    return true;
}

bool metadata_bytes(const ConversationCheckpoint& c, size_t& total) {
    size_t ids = 0, images = 0;
#ifdef STRATA_Q4_OPT
    if (!product(ids, {c.ids_view().size(), sizeof(int32_t)}) ||
        !product(images, {c.imgs_view().size(), sizeof(ConversationImageKey)})) return false;
    for (size_t n : {ids, images, c.gdn_view().size(), c.ple_view().size(), c.tails_view().size(),
                     c.dead_view().size(), c.block_pos_view().size()})
        if (!add(total, n)) return false;
#else
    if (!product(ids, {c.ids.size(), sizeof(int32_t)}) ||
        !product(images, {c.imgs.size(), sizeof(ConversationImageKey)})) return false;
    for (size_t n : {ids, images, c.gdn.size(), c.ple.size(), c.tails.size(), c.dead.size(), c.block_pos.size()})
        if (!add(total, n)) return false;
#endif
    return true;
}
} // namespace

bool conversation_state_sizes(const ModelGeometry& g, ConversationStateSizes& z, std::string& error) {
    z = {};
    const auto key = geometry_key(g);
    for (size_t i = 0; i < key.size(); ++i)
        if (key[i] < 0 || (i != 1 && key[i] == 0)) return fail(error, "invalid model geometry");
    size_t recurrence = 0, convolution = 0;
    if (!product(recurrence, {(uint64_t) g.ssm_state_size, (uint64_t) g.ssm_v_heads, (uint64_t) g.ssm_state_size}) ||
        !product(convolution, {(uint64_t) g.ssm_conv_channels, (uint64_t) (g.ssm_d_conv - 1)}) ||
        !add(recurrence, convolution) ||
        !product(z.gdn, {(uint64_t) g.n_gdn_layers(), recurrence, sizeof(float)}) ||
        !product(z.ple, {strata::kernels::NG_HIST, strata::kernels::NG_HC_DIM, sizeof(float)}) ||
        !product(z.tail, {(uint64_t) (strata::kernels::qsa_real_shapes().idx_block - 1),
                          (uint64_t) g.idx_key_dim, sizeof(float)}) ||
        !product(z.dead, {(uint64_t) g.idx_key_dim, sizeof(float)}))
        return fail(error, "running-state byte count overflow");
    z.block_pos = sizeof(int32_t);
    size_t total = 0;
    if (!product(total, {(uint64_t) g.n_qsa_layers(), z.tail}) ||
        !product(total, {(uint64_t) g.n_qsa_layers(), z.dead}) ||
        !product(total, {(uint64_t) g.n_qsa_layers(), z.block_pos}))
        return fail(error, "indexer byte count overflow");
    return true;
}

bool conversation_session_sizes(const ModelGeometry& g, const SessionState& ss, ConversationStateSizes& z,
                                std::string& error) {
    if (!conversation_state_sizes(g, z, error)) return false;
    const int64_t n_gdn = g.n_gdn_layers(), n_qsa = g.n_qsa_layers();
#ifdef STRATA_WITH_LOOP
    // a looped adapter's extra passes carve their own rows after the stage's base range
    const int64_t x_gdn = strata::kernels::loop_extra_gdn_slots(0, g.n_layers, g.qsa_interval);
    const int64_t x_qsa = strata::kernels::loop_extra_qsa_slots(0, g.n_layers, g.qsa_interval);
    if (ss.gdn_alloc < 0 || ss.gdn_alloc > n_gdn + x_gdn || ss.qsa_ord0 < 0 || ss.qsa_alloc < 0 ||
        ss.qsa_ord0 > n_qsa || ss.qsa_alloc > n_qsa + x_qsa - ss.qsa_ord0)
#else
    if (ss.gdn_alloc < 0 || ss.gdn_alloc > n_gdn || ss.qsa_ord0 < 0 || ss.qsa_alloc < 0 ||
        ss.qsa_ord0 > n_qsa || ss.qsa_alloc > n_qsa - ss.qsa_ord0)
#endif
        return fail(error, "invalid session layer carve");
    // z.gdn is n_gdn whole rows; the session holds gdn_alloc of them (all of them for the default full range)
    z.gdn = n_gdn > 0 ? z.gdn / (size_t) n_gdn * (size_t) ss.gdn_alloc : 0;
    return true;
}

bool conversation_checkpoint_validate(const ConversationCheckpoint& c, const SessionState& ss,
                                      const ModelGeometry& g, std::string& error) {
    ConversationStateSizes z;
#ifdef STRATA_Q4_OPT
    const auto& c_ids = c.ids_view();
    const auto& c_imgs = c.imgs_view();
    const auto& c_gdn = c.gdn_view();
    const auto& c_ple = c.ple_view();
    const auto& c_tails = c.tails_view();
    const auto& c_dead = c.dead_view();
    const auto& c_bpos = c.block_pos_view();
    if (!checkpoint_targets(ss, g, c_ids.size(), z, error)) return false;
    const size_t layers = owned_qsa(ss);
    if (c_gdn.size() != z.gdn || c_ple.size() != (ss.ple_hist ? z.ple : 0) ||
        c_tails.size() != layers * z.tail || c_dead.size() != layers * z.dead ||
        c_bpos.size() != layers * z.block_pos || !image_keys(c_imgs, c_ids.size()))
        return fail(error, "invalid checkpoint running-state payload");
#else
    if (!checkpoint_targets(ss, g, c.ids.size(), z, error)) return false;
    const size_t layers = owned_qsa(ss);
    if (c.gdn.size() != z.gdn || c.ple.size() != (ss.ple_hist ? z.ple : 0) ||
        c.tails.size() != layers * z.tail || c.dead.size() != layers * z.dead ||
        c.block_pos.size() != layers * z.block_pos || !image_keys(c.imgs, c.ids.size()))
        return fail(error, "invalid checkpoint running-state payload");
#endif
    return true;
}

#if defined(STRATA_GPU_METAL)
}  // namespace strata::core
namespace strata::metal_engine {
// the running state lives in the Metal decode window (metal/src/engine/window.cpp), not in the session's buffers
bool window_checkpoint_save(strata::core::ConversationCheckpoint& c, const strata::core::SessionState* ss, std::string& error);
bool window_checkpoint_restore(const strata::core::ConversationCheckpoint& c, const strata::core::SessionState* ss, std::string& error);
}  // namespace strata::metal_engine
namespace strata::core {
#endif

namespace {
struct CkptAsync {
    std::mutex mu;
    std::future<cudaError_t> pending;
    const void* dst = nullptr;   // the checkpoint bytes the copy in flight writes
    void* stage = nullptr;
    void* host = nullptr;   // pinned: the DMA lands here, then a plain memcpy (no driver staging beside the decode)
    cudaStream_t stream = nullptr;
    size_t cap = 0;
    int dev = -1;
};
CkptAsync& ckpt_async() { static CkptAsync a; return a; }
std::atomic<void (*)(int)> ckpt_test_hook{nullptr};   // (conversation_checkpoint_test_hook: tests only)
void ckpt_test_point(int point) {
    if (void (*h)(int) = ckpt_test_hook.load(std::memory_order_acquire)) h(point);
}
// STRATA_CKPT_VRAM_SLOTS=N (with STRATA_CKPT_ASYNC): the last N saved GDN states stay in VRAM (allocated only while
// more than 1.5 GB stays free); a restore of a checkpoint whose tag a slot holds copies device to device.
struct VramSlot { void* p = nullptr; size_t n = 0; uint64_t tag = 0, used = 0; int dev = -1; };
struct VramSlots { std::mutex mu; std::vector<VramSlot> s; uint64_t clock = 0, next_tag = 0; };
VramSlots& vram_slots() { static VramSlots v; return v; }
int vram_slots_n() {
    static const int n = [] { const char* v = std::getenv("STRATA_CKPT_VRAM_SLOTS"); return v ? std::max(0, std::min(16, std::atoi(v))) : 0; }();
    return n;
}
// a slot index for `n` bytes on `dev`: a free/new one if VRAM allows, else the least recently used (-1: none)
int vram_slot_for(size_t n, int dev, void*& out_p) {
    out_p = nullptr;
    VramSlots& v = vram_slots();
    std::lock_guard<std::mutex> lk(v.mu);
    int best = -1;
    int dev_cnt = 0;
    for (int i = 0; i < (int) v.s.size(); ++i) {
        VramSlot& x = v.s[(size_t) i];
        if (x.dev != dev) continue;
        ++dev_cnt;
        if (x.n == n && (best < 0 || x.used < v.s[(size_t) best].used)) best = i;
    }
    if (dev_cnt < vram_slots_n()) {
        size_t fr = 0, tot = 0;
        if (cudaMemGetInfo(&fr, &tot) == cudaSuccess && fr > n + ((size_t) 3 << 29)) {
            VramSlot x;
            if (cudaMalloc(&x.p, n) == cudaSuccess) {
                x.n = n; x.dev = dev; x.tag = 0; x.used = ++v.clock;
                v.s.push_back(x);
                out_p = x.p;
                return (int) v.s.size() - 1;
            }
        }
        (void) cudaGetLastError();
    }
    if (best >= 0) {
        v.s[(size_t) best].tag = 0;
        v.s[(size_t) best].used = ++v.clock;
        out_p = v.s[(size_t) best].p;
    }
    return best;
}
bool conv_ckpt_pool_on() {
#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || defined(STRATA_GPU_METAL)
    return false;
#else
    static const bool on = [] {
        const char* v = std::getenv("STRATA_CONV_CKPT_POOL");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return on;
#endif
}

void prefault_host_slab(void* p, size_t n) {
#if defined(__linux__)
    if (p == nullptr || n < (size_t(1) << 20)) return;
    static const bool conv_nohugepage = [] {
        const char* v = std::getenv("STRATA_CONV_NOHUGEPAGE");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    static const bool nvme_persist = [] {
        const char* v = std::getenv("STRATA_NVME_PERSIST");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    static const bool no_largepages = std::getenv("STRATA_NO_LARGEPAGES") != nullptr;
#ifdef STRATA_Q4_OPT
    if (segpool_v2_enabled()) {
        // Phase 1A (STRATA_SEGPOOL_V2=1): strictly MADV_NOHUGEPAGE, NO_MLOCK.
        (void) ::madvise(p, n, MADV_NOHUGEPAGE);
    } else
#endif
    if (!no_largepages) {
        if (nvme_persist && n >= (size_t(2) << 20)) {
            (void) ::madvise(p, n, MADV_HUGEPAGE);
        } else if (!conv_nohugepage) {
            (void) ::madvise(p, n, MADV_HUGEPAGE);
        }
    }
#ifndef MADV_POPULATE_WRITE
    constexpr int kPopulateWrite = 23;
#else
    constexpr int kPopulateWrite = MADV_POPULATE_WRITE;
#endif
    if (::madvise(p, n, kPopulateWrite) != 0 && errno == EINVAL) {
        uint8_t* b = static_cast<uint8_t*>(p);
        for (size_t o = 0; o < n; o += 4096) __atomic_fetch_or(b + o, uint8_t(0), __ATOMIC_RELAXED);
    }
#else
    (void) p; (void) n;
#endif
}

// Per-GPU pinned DMA staging ring (0 VRAM): 2x8 MiB for checkpoint pool, or 2x32 MiB when
// STRATA_KV_PARK_RING=1 so 4-GPU KV/checkpoint saves pipeline continuously across segments.
struct DeviceDmaRing {
    static constexpr size_t kSlots = 2;
    std::mutex mu;
    void* host[kSlots] = {};
    size_t slot_bytes = 0;
    size_t slice_bytes = 0;
    cudaStream_t stream = nullptr;
    cudaEvent_t ev[kSlots] = {};
    int dev = -1;
    bool failed = false;

    bool ensure(int d) {
        if (failed) return false;
        const size_t want_slot = conversation_detail::kv_park_ring_on() ? (size_t(32) << 20) : (size_t(8) << 20);
        const size_t want_slice = conversation_detail::kv_park_ring_on() ? (size_t(16) << 20) : (size_t(4) << 20);
        if (stream != nullptr && dev == d && slot_bytes >= want_slot) return true;
        if (stream != nullptr && dev == d && slot_bytes < want_slot) {
            (void) cudaStreamSynchronize(stream);
            for (size_t j = 0; j < kSlots; ++j) {
                if (host[j]) (void) cudaFreeHost(host[j]);
                if (ev[j]) (void) cudaEventDestroy(ev[j]);
                host[j] = nullptr; ev[j] = nullptr;
            }
            (void) cudaStreamDestroy(stream);
            stream = nullptr;
            slot_bytes = 0;
        }
        for (size_t i = 0; i < kSlots; ++i) {
            if (cudaHostAlloc(&host[i], want_slot, cudaHostAllocPortable) != cudaSuccess ||
                cudaEventCreateWithFlags(&ev[i], cudaEventDisableTiming | cudaEventBlockingSync) != cudaSuccess) {
                for (size_t j = 0; j < kSlots; ++j) {
                    if (host[j]) (void) cudaFreeHost(host[j]);
                    if (ev[j]) (void) cudaEventDestroy(ev[j]);
                    host[j] = nullptr; ev[j] = nullptr;
                }
                (void) cudaGetLastError();
                failed = true;
                return false;
            }
        }
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
            for (size_t j = 0; j < kSlots; ++j) {
                (void) cudaFreeHost(host[j]); (void) cudaEventDestroy(ev[j]);
                host[j] = nullptr; ev[j] = nullptr;
            }
            (void) cudaGetLastError();
            failed = true;
            return false;
        }
        slot_bytes = want_slot;
        slice_bytes = want_slice;
        dev = d;
        return true;
    }
};
DeviceDmaRing& device_dma_ring(int dev) {
    static std::array<DeviceDmaRing, 8> rings;
    return rings[(size_t) std::clamp(dev, 0, 7)];
}

#ifdef STRATA_Q4_OPT
bool dma_ring_d2h(int dev, int slot, uint8_t* dst_host, const void* src_dev, size_t n, std::string& error,
                  void* wait_ev = nullptr) {
#if defined(STRATA_HAS_CUDA_BOUNCE_RING)
    if (segpool_v2_enabled()) {
        if (wait_ev != nullptr) {
            const cudaError_t we = cudaEventSynchronize(static_cast<cudaEvent_t>(wait_ev));
            if (we != cudaSuccess) {
                error = std::string("conversation dma ring wait event: ") + cudaGetErrorString(we);
                return false;
            }
        }
        return global_pinned_bounce_ring().d2h_paced(dev, slot, dst_host, src_dev, n, error);
    }
#else
    (void) slot;
#endif
    conversation_detail::DmaRingBatch batch(dev, slot);
    return batch.enqueue_d2h(dst_host, src_dev, n, error, wait_ev) && batch.finish(error);
}
#else
bool dma_ring_d2h(int dev, int slot, uint8_t* dst_host, const void* src_dev, size_t n, std::string& error) {
    (void) slot;
    conversation_detail::DmaRingBatch batch(dev, slot);
    return batch.enqueue_d2h(dst_host, src_dev, n, error) && batch.finish(error);
}
#endif

bool dma_ring_h2d(int dev, int slot, void* dst_dev, const uint8_t* src_host, size_t n, std::string& error) {
#if defined(STRATA_Q4_OPT) && defined(STRATA_HAS_CUDA_BOUNCE_RING)
    if (segpool_v2_enabled()) {
        return global_pinned_bounce_ring().h2d_paced(dev, slot, dst_dev, src_host, n, error);
    }
#else
    (void) slot;
#endif
    DeviceDmaRing& r = device_dma_ring(dev);
    std::lock_guard<std::mutex> lk(r.mu);
    if (!r.ensure(dev)) return false;
    uint8_t* dst = static_cast<uint8_t*>(dst_dev);
    size_t queued = 0;
    for (size_t o = 0; o < n; o += r.slice_bytes, ++queued) {
        const size_t s = queued & 1;
        if (queued >= DeviceDmaRing::kSlots) {
            const cudaError_t ew = cudaEventSynchronize(r.ev[s]);
            if (ew != cudaSuccess) { error = cudaGetErrorString(ew); return false; }
            core::progress_beat();
        }
        const size_t k = std::min(r.slice_bytes, n - o);
        std::memcpy(r.host[s], src_host + o, k);
        if (cudaMemcpyAsync(dst + o, r.host[s], k, cudaMemcpyHostToDevice, r.stream) != cudaSuccess ||
            cudaEventRecord(r.ev[s], r.stream) != cudaSuccess) {
            error = cudaGetErrorString(cudaGetLastError());
            return false;
        }
    }
    const cudaError_t es = cudaStreamSynchronize(r.stream);
    if (es != cudaSuccess) { error = cudaGetErrorString(es); return false; }
    return true;
}

bool ckpt_async_on() {
#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || defined(STRATA_GPU_METAL)
    return false;
#else
    static const bool on = [] { const char* v = std::getenv("STRATA_CKPT_ASYNC"); return v != nullptr && v[0] == '1'; }();
    return on;
#endif
}
// STRATA_CKPT_GATHER=1 (CUDA, opt-in): the small running-state vectors (ple, then each layer's indexer tail, dead row
// and block position: 1 + 3 x layers pieces) are gathered device to device into one buffer, allocated once, and
// fetched with ONE copy into a pinned buffer, then copied into the vectors.  A small D2H copy issued while the
// checkpoint DMA (STRATA_CKPT_ASYNC) is in flight waits behind the 4 MiB piece on the copy engine: one such wait
// instead of 37.  The same bytes in the same places.  One set of buffers: the mutex serializes the saves a layer
// split runs on one thread per stage (STRATA_CKPT_THREADS), which otherwise gather through the same buffer.
struct CkptGather { std::mutex mu; void* stage = nullptr; void* host = nullptr; size_t cap = 0; int dev = -1; };
CkptGather& ckpt_gather(int dev) {
    static std::array<CkptGather, 8> a;
    return a[(size_t) std::clamp(dev, 0, 7)];
}
bool ckpt_gather_on() {
#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || defined(STRATA_GPU_METAL)
    return false;
#else
    static const bool on = [] { const char* v = std::getenv("STRATA_CKPT_GATHER"); return v != nullptr && v[0] == '1'; }();
    return on;
#endif
}
// 1: the vectors are filled; 0: no buffers (the caller copies them one by one); -1: a copy failed (`error` set)
int ckpt_gather_small(ConversationCheckpoint& c, const SessionState& ss, const ConversationStateSizes& z,
                      size_t layers, std::string& error) {
    const size_t ple = c.ple.size(), tails = c.tails.size(), dead = c.dead.size(), block_pos = c.block_pos.size();
    const size_t total = ple + tails + dead + block_pos;
    if (total == 0) return 1;
    int dev = 0;
    (void) cudaGetDevice(&dev);
    CkptGather& a = ckpt_gather(dev);
    std::lock_guard<std::mutex> lk(a.mu);
    if (a.stage != nullptr && (a.cap < total || a.dev != dev)) {
        const int cur = dev;
#ifdef STRATA_Q4_OPT
        (void) tls_cuda_set_device_force(a.dev); (void) cudaFree(a.stage); (void) cudaFreeHost(a.host); (void) tls_cuda_set_device_force(cur);
#else
        (void) cudaSetDevice(a.dev); (void) cudaFree(a.stage); (void) cudaFreeHost(a.host); (void) cudaSetDevice(cur);
#endif
        a.stage = a.host = nullptr; a.cap = 0;
    }
    if (a.stage == nullptr) {
        if (cudaMalloc(&a.stage, total) == cudaSuccess && cudaMallocHost(&a.host, total) == cudaSuccess) { a.cap = total; a.dev = dev; }
        else { if (a.stage) (void) cudaFree(a.stage); if (a.host) (void) cudaFreeHost(a.host); a.stage = a.host = nullptr; }
        (void) cudaGetLastError();
        if (a.stage == nullptr) return 0;
    }
    // the pieces in the vectors' order, queued on the private stream (in order), then the one copy to the host
    uint8_t* s = (uint8_t*) a.stage;
    if (!copy(s, ss.ple_hist, ple, error, true)) return -1;
    for (size_t j = 0; j < layers; ++j) {
        const auto& st = owned(ss, j);
        if (!copy(s + ple + j * z.tail, st.idx_tail, z.tail, error, true) ||
            !copy(s + ple + tails + j * z.dead, st.idx_dead, z.dead, error, true) ||
            !copy(s + ple + tails + dead + j * z.block_pos, st.idx_block_pos, z.block_pos, error, true)) return -1;
    }
    if (!copy(a.host, a.stage, total, error)) return -1;
    const uint8_t* h = (const uint8_t*) a.host;
    if (ple) std::memcpy(c.ple.data(), h, ple);
    if (tails) std::memcpy(c.tails.data(), h + ple, tails);
    if (dead) std::memcpy(c.dead.data(), h + ple + tails, dead);
    if (block_pos) std::memcpy(c.block_pos.data(), h + ple + tails + dead, block_pos);
    return 1;
}
// the copy in flight (all of them: only == nullptr; else only the one writing `only`) has landed; the caller holds a.mu
void join_locked(CkptAsync& a, const void* only) {
    if (a.pending.valid() && (only == nullptr || only == a.dst)) {
        const cudaError_t e = a.pending.get();
        if (e != cudaSuccess) std::fprintf(stderr, "strata: STRATA_CKPT_ASYNC: a checkpoint copy failed (%s)\n", cudaGetErrorString(e));
    }
}
}  // namespace

void conversation_checkpoint_test_hook(void (*hook)(int point)) { ckpt_test_hook.store(hook, std::memory_order_release); }

void conversation_checkpoint_join(const void* only) {
    CkptAsync& a = ckpt_async();
    std::lock_guard<std::mutex> lk(a.mu);
    join_locked(a, only);
}

namespace {
// conversation_checkpoint_save; `staged` (STRATA_CKPT_ASYNC): the GDN bytes land in `c.gdn` on the background thread
// after this returns (conversation_checkpoint_join waits for them)
#ifdef STRATA_Q4_OPT
uint16_t host_f32_to_bf16_rn(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    bits += 0x7FFFu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>(bits >> 16);
}

float host_bf16_to_f32(uint16_t b) {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

bool gdn_bf16_save_to_dev_f32(void* dst_f32, const SessionState& ss, const ModelGeometry& g, std::string& error) {
    cudaStream_t pst = nullptr;
    if (conversation_detail::private_stream(pst) != cudaSuccess) return fail(error, "private stream failed");
    const int64_t ssm_elems = (int64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
    const int64_t layer_stride = ssm_elems + (int64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    strata::kernels::gdn_state_bf16_to_f32_copy(
        ss.gdn_state, ss.gdn_bf16_parity, (float*) dst_f32, ss.gdn_alloc, ssm_elems, layer_stride, pst);
    if (cudaStreamSynchronize(pst) != cudaSuccess) return fail(error, "bf16->f32 checkpoint sync failed");
    return true;
}

bool gdn_bf16_restore_from_dev_f32(const void* src_f32, SessionState& ss, const ModelGeometry& g, std::string& error) {
    cudaStream_t pst = nullptr;
    if (conversation_detail::private_stream(pst) != cudaSuccess) return fail(error, "private stream failed");
    const int64_t ssm_elems = (int64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
    const int64_t layer_stride = ssm_elems + (int64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    strata::kernels::gdn_state_f32_to_bf16_copy(
        (const float*) src_f32, ss.gdn_state, ss.gdn_bf16_parity, ss.gdn_alloc, ssm_elems, layer_stride, pst);
    if (cudaStreamSynchronize(pst) != cudaSuccess) return fail(error, "f32->bf16 checkpoint sync failed");
    return true;
}

bool gdn_bf16_expand_host_inplace(std::vector<uint8_t>& buf, const SessionState& ss, const ModelGeometry& g, std::string& error) {
    if (ss.gdn_alloc <= 0 || ss.gdn_bf16_parity == nullptr) return true;
    std::vector<int32_t> h_par((size_t) ss.gdn_alloc, 0);
    if (!copy(h_par.data(), ss.gdn_bf16_parity, h_par.size() * sizeof(int32_t), error)) return false;
    const size_t ssm_elems = (size_t) g.ssm_state_size * (size_t) g.ssm_v_heads * (size_t) g.ssm_state_size;
    const size_t layer_stride = ssm_elems + (size_t) g.ssm_conv_channels * (size_t) (g.ssm_d_conv - 1);
    std::vector<uint16_t> tmp(ssm_elems);
    float* base = reinterpret_cast<float*>(buf.data());
    for (int64_t j = 0; j < ss.gdn_alloc; ++j) {
        float* row = base + (size_t) j * layer_stride;
        const int par = h_par[(size_t) j] & 1;
        const uint16_t* src_half = reinterpret_cast<const uint16_t*>(row) + (size_t) par * ssm_elems;
        std::memcpy(tmp.data(), src_half, ssm_elems * sizeof(uint16_t));
        for (size_t i = 0; i < ssm_elems; ++i) row[i] = host_bf16_to_f32(tmp[i]);
    }
    return true;
}

void gdn_bf16_pack_host_copy(const std::vector<uint8_t>& src_f32, std::vector<uint8_t>& dst_bf16,
                             int64_t n_layers, const ModelGeometry& g) {
    dst_bf16 = src_f32;
    const size_t ssm_elems = (size_t) g.ssm_state_size * (size_t) g.ssm_v_heads * (size_t) g.ssm_state_size;
    const size_t layer_stride = ssm_elems + (size_t) g.ssm_conv_channels * (size_t) (g.ssm_d_conv - 1);
    const float* sbase = reinterpret_cast<const float*>(src_f32.data());
    float* dbase = reinterpret_cast<float*>(dst_bf16.data());
    for (int64_t j = 0; j < n_layers; ++j) {
        const float* srow = sbase + (size_t) j * layer_stride;
        uint16_t* drow = reinterpret_cast<uint16_t*>(dbase + (size_t) j * layer_stride);
        for (size_t i = 0; i < ssm_elems; ++i) drow[i] = host_f32_to_bf16_rn(srow[i]);
        std::memset(drow + ssm_elems, 0, ssm_elems * sizeof(uint16_t));
    }
}

bool gdn_t2_active(const SessionState& ss) {
    return ss.gdn_alloc > 0 && ss.gdn_bf16_parity == nullptr &&
           ss.gdn_t2_parity != nullptr && ss.gdn_state_alt != nullptr;
}

bool gdn_t2_save_to_dev(void* dst_f32, const SessionState& ss, const ModelGeometry& g, std::string& error) {
    if (dst_f32 == nullptr) return fail(error, "gdn t2 null destination");
    cudaStream_t pst = nullptr;
    if (conversation_detail::private_stream(pst) != cudaSuccess) return fail(error, "private stream failed");
    const int64_t ssm_elems = (int64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
    const int64_t layer_stride = ssm_elems + (int64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
    strata::kernels::gdn_state_t2_active_copy(
        ss.gdn_state, ss.gdn_state_alt, ss.gdn_t2_parity, (float*) dst_f32, ss.gdn_alloc, ssm_elems,
        layer_stride, pst);
    if (cudaStreamSynchronize(pst) != cudaSuccess) return fail(error, "gdn t2 active save sync failed");
    return true;
}

bool gdn_t2_zero_parity(SessionState& ss, std::string& error) {
    ss.gdn_host_cur_buf = 0;
    if (ss.gdn_t2_parity == nullptr || ss.gdn_alloc <= 0) return true;
    cudaStream_t pst = nullptr;
    if (conversation_detail::private_stream(pst) != cudaSuccess) return fail(error, "private stream failed");
    if (cudaMemsetAsync(ss.gdn_t2_parity, 0, (size_t) ss.gdn_alloc * sizeof(int32_t), pst) != cudaSuccess ||
        cudaStreamSynchronize(pst) != cudaSuccess)
        return fail(error, "gdn t2 parity zero failed");
    return true;
}

bool gdn_t2_save_to_host(std::vector<uint8_t>& dst_host, const SessionState& ss, const ModelGeometry& g,
                         std::string& error) {
    if (dst_host.empty()) return true;
    void* tmp_dev = nullptr;
    if (cudaMalloc(&tmp_dev, dst_host.size()) != cudaSuccess || tmp_dev == nullptr) return fail(error, "gdn t2 temp alloc failed");
    const bool ok = gdn_t2_save_to_dev(tmp_dev, ss, g, error) &&
                    copy(dst_host.data(), tmp_dev, dst_host.size(), error);
    (void) cudaFree(tmp_dev);
    return ok;
}
#endif

#ifdef STRATA_Q4_OPT
bool checkpoint_save(ConversationCheckpoint& c, const SessionState& ss, const ModelGeometry& g, std::string& error,
                     bool& staged, void* wait_ev = nullptr) {
#else
bool checkpoint_save(ConversationCheckpoint& c, const SessionState& ss, const ModelGeometry& g, std::string& error,
                     bool& staged) {
#endif
    staged = false;
    const auto j0 = std::chrono::steady_clock::now();
    {
        CkptAsync& a = ckpt_async();
        std::lock_guard<std::mutex> lk(a.mu);
        join_locked(a, nullptr);
    }
    if (std::getenv("STRATA_PARK_TRACE")) std::fprintf(stderr, "strata parktrace: save join %.2f ms\n",
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - j0).count());
#if defined(STRATA_GPU_METAL)
    (void) g;
    return strata::metal_engine::window_checkpoint_save(c, &ss, error);
#endif
    ConversationStateSizes z;
    if (!checkpoint_targets(ss, g, c.ids.size(), z, error)) return false;
    if (!prepare_deferred(&ss, nullptr, error)) return false;
    const size_t layers = owned_qsa(ss);
    static const bool atr = std::getenv("STRATA_PARK_TRACE") != nullptr;
    const bool ready = c.gdn.size() == z.gdn;   // (a pooled checkpoint's pages are in; a fresh vector faults them all)
    const auto r0 = std::chrono::steady_clock::now();
    const long rf0 = atr ? conversation_trace::thread_minflt() : 0;
    const bool had_gdn_cap = c.gdn.capacity() >= z.gdn;
    c.gdn.resize(z.gdn); c.ple.resize(ss.ple_hist ? z.ple : 0);
    c.tails.resize(layers * z.tail); c.dead.resize(layers * z.dead); c.block_pos.resize(layers * z.block_pos);
    c.dead_fp16.clear();
    if (conv_ckpt_pool_on() && !had_gdn_cap) prefault_host_slab(c.gdn.data(), c.gdn.size());
    if (atr) std::fprintf(stderr, "strata parktrace: save vectors %s, resize %.2f ms, %ld faults, gdn %zu MB at %p (%s)\n", ready ? "ready" : "fresh",
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - r0).count(),
        conversation_trace::thread_minflt() - rf0, c.gdn.size() >> 20, (const void*) c.gdn.data(), conversation_trace::where(c.gdn.data()));
    if (ckpt_async_on() && c.gdn.size() >= ((size_t) 1 << 20)) {
        CkptAsync& a = ckpt_async();
        // #6075: one owner from here to the launch.  The staging buffer, its pinned twin, the stream and the VRAM slots
        // are one set for the process, and a layer split saves its stages' parts on several threads: a save that resized
        // or refilled the set between its join and its launch freed or overwrote what another stage's copy was about to
        // read ("invalid resource handle", then a crash).  Under the lock the copy in flight lands first, then the set
        // is resized, filled and handed to the new copy; the background copy itself takes no lock.
        std::lock_guard<std::mutex> lk(a.mu);
        join_locked(a, nullptr);
        ckpt_test_point(1);
        int dev = 0;
        (void) cudaGetDevice(&dev);
        if (a.stage != nullptr && (a.cap < c.gdn.size() || a.dev != dev)) {
            const int cur = dev;
#ifdef STRATA_Q4_OPT
            (void) tls_cuda_set_device_force(a.dev); (void) cudaFree(a.stage); (void) cudaFreeHost(a.host);
#else
            (void) cudaSetDevice(a.dev); (void) cudaFree(a.stage); (void) cudaFreeHost(a.host);
#endif
#ifdef STRATA_Q4_OPT
            (void) cudaStreamDestroy(a.stream); (void) tls_cuda_set_device_force(cur);
#else
            (void) cudaStreamDestroy(a.stream); (void) cudaSetDevice(cur);
#endif
            a.stage = a.host = nullptr; a.stream = nullptr; a.cap = 0;
        }
        if (a.stage == nullptr) {
            if (cudaMalloc(&a.stage, c.gdn.size()) == cudaSuccess && cudaMallocHost(&a.host, c.gdn.size()) == cudaSuccess &&
                cudaStreamCreateWithFlags(&a.stream, cudaStreamNonBlocking) == cudaSuccess) { a.cap = c.gdn.size(); a.dev = dev; }
            else { if (a.stage) (void) cudaFree(a.stage); if (a.host) (void) cudaFreeHost(a.host); a.stage = a.host = nullptr; }
        }
        (void) cudaGetLastError();
        const auto q0 = std::chrono::steady_clock::now();
        void* slot_p = nullptr;
        const int slot_idx = vram_slots_n() > 0 ? vram_slot_for(c.gdn.size(), dev, slot_p) : -1;
        void* dsrc = slot_idx >= 0 ? slot_p : a.stage;
        c.dev_tag = 0;
        // (a VRAM slot without the pinned buffer and stream - their allocation failed - has nowhere to copy to: plain copy)
        if (dsrc != nullptr && a.host != nullptr && a.stream != nullptr &&
#ifdef STRATA_Q4_OPT
            ((ss.gdn_bf16_parity != nullptr && ss.gdn_alloc > 0)
                 ? gdn_bf16_save_to_dev_f32(dsrc, ss, g, error)
                 : (gdn_t2_active(ss)
                        ? gdn_t2_save_to_dev(dsrc, ss, g, error)
                        : copy(dsrc, ss.gdn_state, c.gdn.size(), error)))) {   // device to device: fast
#else
            copy(dsrc, ss.gdn_state, c.gdn.size(), error)) {   // device to device: fast
#endif
            const auto q1 = std::chrono::steady_clock::now();
            if (slot_idx >= 0) {
                VramSlots& v = vram_slots();
                std::lock_guard<std::mutex> lk(v.mu);
                v.s[(size_t) slot_idx].tag = c.dev_tag = ++v.next_tag;
            }
            uint8_t* dst = c.gdn.data();
            const size_t n = c.gdn.size();
            void* host = a.host;
            const uint8_t* stage = (const uint8_t*) dsrc;
            cudaStream_t st = a.stream;
            if (atr) std::fprintf(stderr, "strata parktrace: async ckpt d2d %.2f ms\n",
                std::chrono::duration<double, std::milli>(q1 - q0).count());
            ckpt_test_point(3);
            // the DMA in 4 MiB pieces, one in flight: a D2H copy queues behind the one before it on the copy engine, and
            // the decode's own small reads would otherwise wait for the whole 100+ MB at the link's ~1.6 GB/s
            a.dst = dst;
            a.pending = std::async(std::launch::async, [dst, host, stage, n, st, dev] {
                conversation_detail::background_thread_placement();
#ifdef STRATA_Q4_OPT
                (void) tls_cuda_set_device(dev);
#else
                (void) cudaSetDevice(dev);
#endif
                ckpt_test_point(2);
                cudaEvent_t done = nullptr;
                cudaError_t e = cudaEventCreateWithFlags(&done, cudaEventDisableTiming | cudaEventBlockingSync);
                constexpr size_t PIECE = (size_t) 4 << 20;
                for (size_t o = 0; e == cudaSuccess && o < n; o += PIECE) {
                    const size_t k = std::min(PIECE, n - o);
                    e = cudaMemcpyAsync((uint8_t*) host + o, stage + o, k, cudaMemcpyDeviceToHost, st);
                    if (e == cudaSuccess) e = cudaEventRecord(done, st);
                    if (e == cudaSuccess) e = cudaEventSynchronize(done);
                    if (e == cudaSuccess) std::memcpy(dst + o, (const uint8_t*) host + o, k);
                }
                if (done) (void) cudaEventDestroy(done);
                return e;
            });
            staged = true;
        }
    }
    if (!staged) {
        int dev = 0;
        (void) cudaGetDevice(&dev);
#ifdef STRATA_Q4_OPT
        if (gdn_t2_active(ss)) {
            if (!gdn_t2_save_to_host(c.gdn, ss, g, error)) return false;
        } else {
            const bool via_ring = conv_ckpt_pool_on() && c.gdn.size() >= (size_t(1) << 20) &&
                                  dma_ring_d2h(dev, ss.bounce_slot, c.gdn.data(), ss.gdn_state, c.gdn.size(), error, wait_ev);
            if (!via_ring && !copy(c.gdn.data(), ss.gdn_state, c.gdn.size(), error)) return false;
            if (ss.gdn_bf16_parity != nullptr && ss.gdn_alloc > 0 &&
                !gdn_bf16_expand_host_inplace(c.gdn, ss, g, error)) return false;
        }
#else
        const bool via_ring = conv_ckpt_pool_on() && c.gdn.size() >= (size_t(1) << 20) &&
                              dma_ring_d2h(dev, 0, c.gdn.data(), ss.gdn_state, c.gdn.size(), error);
        if (!via_ring && !copy(c.gdn.data(), ss.gdn_state, c.gdn.size(), error)) return false;
#endif
    }
    const auto s0 = std::chrono::steady_clock::now();
    const bool ok = [&] {
        // STRATA_CKPT_GATHER=1: the small vectors through one device gather and one copy (else one copy each)
        if (ckpt_gather_on()) {
            const int r = ckpt_gather_small(c, ss, z, layers, error);
            if (r != 0) return r > 0;
        }
        if (!copy(c.ple.data(), ss.ple_hist, c.ple.size(), error)) return false;
        for (size_t j = 0; j < layers; ++j) {
            const auto& st = owned(ss, j);
            if (!copy(c.tails.data() + j * z.tail, st.idx_tail, z.tail, error) ||
                !copy(c.dead.data() + j * z.dead, st.idx_dead, z.dead, error) ||
                !copy(c.block_pos.data() + j * z.block_pos, st.idx_block_pos, z.block_pos, error)) return false;
        }
        return true;
    }();
    if (atr) std::fprintf(stderr, "strata parktrace: save small copies %.2f ms\n",
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s0).count());
    return ok;
}
}  // namespace

bool conversation_checkpoint_save(ConversationCheckpoint& c, const SessionState& ss,
                                  const ModelGeometry& g, std::string& error) {
    bool staged = false;
    return checkpoint_save(c, ss, g, error, staged);
}

#ifdef STRATA_Q4_OPT
bool conversation_checkpoint_save_after_stream(ConversationCheckpoint& c, const SessionState& ss,
                                               const ModelGeometry& g, void* compute_stream,
                                               void* done_event, std::string& error) {
#if defined(STRATA_GPU_METAL)
    (void) compute_stream; (void) done_event;
    return conversation_checkpoint_save(c, ss, g, error);
#else
    cudaStream_t pst = nullptr;
    cudaEvent_t ev = nullptr;
    struct EvGuard {
        cudaEvent_t& e;
        ~EvGuard() { if (e != nullptr) { (void) cudaEventDestroy(e); e = nullptr; } }
    } ev_guard{ev};
    if (compute_stream != nullptr) {
        if (conversation_detail::private_stream(pst) != cudaSuccess || pst == nullptr) {
            error = "conversation_checkpoint_save_after_stream: private stream failed";
            return false;
        }
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
            error = "conversation_checkpoint_save_after_stream: event create failed";
            return false;
        }
        const cudaError_t re = cudaEventRecord(ev, static_cast<cudaStream_t>(compute_stream));
        const cudaError_t we = (re == cudaSuccess) ? cudaStreamWaitEvent(pst, ev, 0) : re;
        if (we != cudaSuccess) {
            error = std::string("conversation_checkpoint_save_after_stream: stream wait failed: ") + cudaGetErrorString(we);
            return false;
        }
    }
    bool staged = false;
    const bool ok = checkpoint_save(c, ss, g, error, staged, static_cast<void*>(ev));
    if (ok && done_event != nullptr) {
        if (pst == nullptr) (void) conversation_detail::private_stream(pst);
        if (pst != nullptr) (void) cudaEventRecord(static_cast<cudaEvent_t>(done_event), pst);
    }
    return ok;
#endif
}
#endif

void conversation_checkpoint_prefault(ConversationCheckpoint& c) {
    if (!conv_ckpt_pool_on()) return;
    prefault_host_slab(c.gdn.data(), c.gdn.size());
    for (ConversationCheckpoint& part : c.stage_parts) {
        prefault_host_slab(part.gdn.data(), part.gdn.size());
    }
}

bool conversation_checkpoint_restore(const ConversationCheckpoint& c, SessionState& ss,
                                     const ModelGeometry& g, std::string& error,
                                     bool caller_synced) {
#if defined(STRATA_GPU_METAL)
    conversation_checkpoint_join(c.gdn.data());
    (void) g;
    if (!strata::metal_engine::window_checkpoint_restore(c, &ss, error)) return false;
    ss.ple_prev[0] = c.ids.size() >= 2 ? c.ids[c.ids.size() - 2] : -1;
    ss.ple_prev[1] = c.ids.size() >= 1 ? c.ids[c.ids.size() - 1] : -1;
    return true;
#endif
    if (!conversation_checkpoint_validate(c, ss, g, error)) return false;
    ConversationStateSizes z;
    if (!conversation_session_sizes(g, ss, z, error)) return false;
    const bool pool_opt = conv_ckpt_pool_on();
    if (!(pool_opt && caller_synced) && !sync(error)) return false;
    if (!prepare_deferred(nullptr, &ss, error)) return false;
#ifdef STRATA_Q4_OPT
    const auto& c_ids = c.ids_view();
    const auto& c_gdn = c.gdn_view();
    const auto& c_ple = c.ple_view();
    const auto& c_tails = c.tails_view();
    const auto& c_dead = c.dead_view();
    const auto& c_bpos = c.block_pos_view();
    auto& c_dead_fp16 = c.dead_fp16_mut_view();
    const uint64_t c_dev_tag = c.dev_tag_view();
    const bool c_shared = c.is_shared();
    bool from_slot = false;
    if (c_dev_tag != 0) {
        CkptAsync& a = ckpt_async();
        std::lock_guard<std::mutex> lk(a.mu);
        int dev = 0;
        (void) cudaGetDevice(&dev);
        for (VramSlot& x : vram_slots().s)
            if (x.tag == c_dev_tag && x.dev == dev && x.n == c_gdn.size()) {
                x.used = ++vram_slots().clock;
                if (ss.gdn_bf16_parity != nullptr && ss.gdn_alloc > 0) {
                    if (!gdn_bf16_restore_from_dev_f32(x.p, ss, g, error)) return false;
                } else {
                    if (!copy(ss.gdn_state, x.p, c_gdn.size(), error)) return false;
                    if (!gdn_t2_zero_parity(ss, error)) return false;
                }
                from_slot = true;
                break;
            }
    }
    if (!from_slot) {
        conversation_checkpoint_join(c_gdn.data());
        int dev = 0;
        (void) cudaGetDevice(&dev);
        if (ss.gdn_bf16_parity != nullptr && ss.gdn_alloc > 0) {
            std::vector<uint8_t> packed;
            gdn_bf16_pack_host_copy(c_gdn, packed, ss.gdn_alloc, g);
            const bool via_ring = pool_opt && packed.size() >= (size_t(1) << 20) &&
                                  dma_ring_h2d(dev, ss.bounce_slot, ss.gdn_state, packed.data(), packed.size(), error);
            if (!via_ring && !copy(ss.gdn_state, packed.data(), packed.size(), error)) return false;
            cudaStream_t pst = nullptr;
            if (conversation_detail::private_stream(pst) != cudaSuccess) return fail(error, "private stream failed");
            if (cudaMemsetAsync(ss.gdn_bf16_parity, 0, (size_t) ss.gdn_alloc * sizeof(int32_t), pst) != cudaSuccess ||
                cudaStreamSynchronize(pst) != cudaSuccess)
                return fail(error, "bf16 parity zero failed");
        } else {
            const bool via_ring = pool_opt && c_gdn.size() >= (size_t(1) << 20) &&
                                  dma_ring_h2d(dev, ss.bounce_slot, ss.gdn_state, c_gdn.data(), c_gdn.size(), error);
            if (!via_ring && !copy(ss.gdn_state, c_gdn.data(), c_gdn.size(), error)) return false;
            if (!gdn_t2_zero_parity(ss, error)) return false;
        }
    }
    if (!copy(ss.ple_hist, c_ple.data(), c_ple.size(), error, pool_opt)) return false;
    const size_t n_qsa = owned_qsa(ss);
    // Keep immutable shared_payload thread-safe: never mutate shared_payload->dead_fp16 lazily across threads.
    if (!c_shared && pool_opt && !c_ids.empty() && n_qsa > 0 && owned(ss, 0).idx_pooled_fp16 &&
        c_dead_fp16.size() != n_qsa * (size_t) g.idx_key_dim) {
        c_dead_fp16.resize(n_qsa * (size_t) g.idx_key_dim);
        for (size_t j = 0; j < n_qsa; ++j) {
            const float* src_f = reinterpret_cast<const float*>(c_dead.data() + j * z.dead);
            uint16_t* dst_u = c_dead_fp16.data() + j * (size_t) g.idx_key_dim;
            for (int64_t k = 0; k < g.idx_key_dim; ++k) {
                const __half h = __float2half(src_f[k]);
                std::memcpy(&dst_u[k], &h, sizeof(uint16_t));
            }
        }
    }
    for (size_t j = 0; j < n_qsa; ++j) {
        const auto& st = owned(ss, j);
        if (!copy(st.idx_tail, c_tails.data() + j * z.tail, z.tail, error, pool_opt) ||
            !copy(st.idx_dead, c_dead.data() + j * z.dead, z.dead, error, pool_opt) ||
            !copy(st.idx_block_pos, c_bpos.data() + j * z.block_pos, z.block_pos, error, pool_opt)) return false;
        if (!c_ids.empty()) {
            const size_t logical_row = c_ids.size() / strata::kernels::qsa_real_shapes().idx_block;
            const int32_t skv_phys = st.shared_kv
                ? shared_kv_exclusive_phys_page(*st.shared_kv, (int64_t) logical_row)
                : 0;
            if (!st.shared_kv || skv_phys >= 0) {
            const size_t row = st.shared_kv ? (size_t) skv_phys : logical_row;
            if (st.idx_pooled_fp8) {
                uint8_t* dst8 = reinterpret_cast<uint8_t*>(st.idx_pooled) + row * (size_t) g.idx_key_dim;
                cudaStream_t pst = nullptr;
                if (conversation_detail::private_stream(pst) != cudaSuccess) return fail(error, "private stream failed");
                strata::kernels::copy_f32_to_f8(st.idx_dead, dst8, g.idx_key_dim, pst);
                if (!pool_opt && cudaStreamSynchronize(pst) != cudaSuccess) return fail(error, "idx_fp8 dead copy sync failed");
            } else if (st.idx_pooled_fp16) {
                uint16_t* dst16 = reinterpret_cast<uint16_t*>(st.idx_pooled) + row * (size_t) g.idx_key_dim;
                if (pool_opt && c_dead_fp16.size() == n_qsa * (size_t) g.idx_key_dim) {
                    if (!copy(dst16, c_dead_fp16.data() + j * (size_t) g.idx_key_dim,
                              (size_t) g.idx_key_dim * sizeof(uint16_t), error, true)) return false;
                } else {
                    const float* src_f = reinterpret_cast<const float*>(c_dead.data() + j * z.dead);
                    std::vector<__half> h16((size_t) g.idx_key_dim);
                    for (int64_t k = 0; k < g.idx_key_dim; ++k) h16[(size_t) k] = __float2half(src_f[k]);
                    if (!copy(dst16, h16.data(), (size_t) g.idx_key_dim * sizeof(__half), error)) return false;
                }
            } else {
                if (!copy(st.idx_pooled + row * g.idx_key_dim, c_dead.data() + j * z.dead, z.dead, error, pool_opt)) return false;
            }
            }
        }
        if (qwen4_frontier_zero_enabled() && st.kv_mode == 0) {
            cudaStream_t pst = nullptr;
            if (pool_opt && conversation_detail::private_stream(pst) != cudaSuccess)
                return fail(error, "private stream failed");
            qsa_state_zero_frontier(st, g, (int64_t) c_ids.size(), pool_opt ? (void*) pst : nullptr,
                                    /*preserve_idx_tail=*/true, /*force_guard=*/true);
        }
    }
    const size_t tokens = c_ids.size();
    ss.ple_prev[0] = tokens >= 2 ? c_ids[tokens - 2] : -1;
    ss.ple_prev[1] = tokens >= 1 ? c_ids[tokens - 1] : -1;
#else
    bool from_slot = false;
    if (c.dev_tag != 0) {
        // STRATA_CKPT_VRAM_SLOTS (#6075): looked up and read under the lock a save holds while it takes or refills a slot
        CkptAsync& a = ckpt_async();
        std::lock_guard<std::mutex> lk(a.mu);
        int dev = 0;
        (void) cudaGetDevice(&dev);
        for (VramSlot& x : vram_slots().s)
            if (x.tag == c.dev_tag && x.dev == dev && x.n == c.gdn.size()) {
                x.used = ++vram_slots().clock;
                if (!copy(ss.gdn_state, x.p, c.gdn.size(), error)) return false;
                from_slot = true;
                break;
            }
    }
    if (!from_slot) {
        conversation_checkpoint_join(c.gdn.data());
        int dev = 0;
        (void) cudaGetDevice(&dev);
        const bool via_ring = pool_opt && c.gdn.size() >= (size_t(1) << 20) &&
                              dma_ring_h2d(dev, 0, ss.gdn_state, c.gdn.data(), c.gdn.size(), error);
        if (!via_ring && !copy(ss.gdn_state, c.gdn.data(), c.gdn.size(), error)) return false;
    }
    if (!copy(ss.ple_hist, c.ple.data(), c.ple.size(), error, pool_opt)) return false;
    const size_t n_qsa = owned_qsa(ss);
    if (pool_opt && !c.ids.empty() && n_qsa > 0 && owned(ss, 0).idx_pooled_fp16 &&
        c.dead_fp16.size() != n_qsa * (size_t) g.idx_key_dim) {
        c.dead_fp16.resize(n_qsa * (size_t) g.idx_key_dim);
        for (size_t j = 0; j < n_qsa; ++j) {
            const float* src_f = reinterpret_cast<const float*>(c.dead.data() + j * z.dead);
            uint16_t* dst_u = c.dead_fp16.data() + j * (size_t) g.idx_key_dim;
            for (int64_t k = 0; k < g.idx_key_dim; ++k) {
                const __half h = __float2half(src_f[k]);
                std::memcpy(&dst_u[k], &h, sizeof(uint16_t));
            }
        }
    }
    for (size_t j = 0; j < n_qsa; ++j) {
        const auto& st = owned(ss, j);
        if (!copy(st.idx_tail, c.tails.data() + j * z.tail, z.tail, error, pool_opt) ||
            !copy(st.idx_dead, c.dead.data() + j * z.dead, z.dead, error, pool_opt) ||
            !copy(st.idx_block_pos, c.block_pos.data() + j * z.block_pos, z.block_pos, error, pool_opt)) return false;
        if (!c.ids.empty()) {
            const size_t row = c.ids.size() / strata::kernels::qsa_real_shapes().idx_block;
            if (st.idx_pooled_fp16) {
                uint16_t* dst16 = reinterpret_cast<uint16_t*>(st.idx_pooled) + row * (size_t) g.idx_key_dim;
                if (pool_opt && c.dead_fp16.size() == n_qsa * (size_t) g.idx_key_dim) {
                    if (!copy(dst16, c.dead_fp16.data() + j * (size_t) g.idx_key_dim,
                              (size_t) g.idx_key_dim * sizeof(uint16_t), error, true)) return false;
                } else {
                    const float* src_f = reinterpret_cast<const float*>(c.dead.data() + j * z.dead);
                    std::vector<__half> h16((size_t) g.idx_key_dim);
                    for (int64_t k = 0; k < g.idx_key_dim; ++k) h16[(size_t) k] = __float2half(src_f[k]);
                    if (!copy(dst16, h16.data(), (size_t) g.idx_key_dim * sizeof(__half), error)) return false;
                }
            } else {
                if (!copy(st.idx_pooled + row * g.idx_key_dim, c.dead.data() + j * z.dead, z.dead, error, pool_opt)) return false;
            }
        }
    }
    const size_t tokens = c.ids.size();
    ss.ple_prev[0] = tokens >= 2 ? c.ids[tokens - 2] : -1;
    ss.ple_prev[1] = tokens >= 1 ? c.ids[tokens - 1] : -1;
#endif
    return pool_opt ? conversation_sync_copy_stream(error) : sync(error);
}

bool conversation_sync_copy_stream(std::string& error) {
    const cudaError_t e = conversation_detail::sync_private_stream();
    if (e != cudaSuccess) { error = std::string("conversation copy sync: ") + cudaGetErrorString(e); return false; }
    return true;
}

#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
bool conversation_record_copy_event(void* ev, std::string& error) {
    if (ev == nullptr) { error = "conversation copy event: null event"; return false; }
    const cudaError_t e = conversation_detail::record_private_stream_event(reinterpret_cast<cudaEvent_t>(ev));
    if (e != cudaSuccess) { error = std::string("conversation copy event: ") + cudaGetErrorString(e); return false; }
    return true;
}
bool conversation_wait_copy_event(void* ev, std::string& error) {
    if (ev == nullptr) { error = "conversation copy wait event: null event"; return false; }
    const cudaError_t e = conversation_detail::wait_private_stream_event(reinterpret_cast<cudaEvent_t>(ev));
    if (e != cudaSuccess) { error = std::string("conversation copy wait event: ") + cudaGetErrorString(e); return false; }
    return true;
}

#endif
bool conversation_checkpoint_copy(const SessionState& from, SessionState& to, const std::vector<int32_t>& ids,
                                  const ModelGeometry& g, std::string& error, bool queued) {
    // conversation_checkpoint_save(from) + conversation_checkpoint_restore(to) without the host image, for two
    // sessions carved alike on the same device (a stage's own session and its batch slots): the same bytes into
    // the same places, through copy() like the restore (the private non-blocking stream, complete on return unless
    // `queued`: then the caller synchronizes the device).
    ConversationStateSizes zf, zt;
    if (!checkpoint_targets(from, g, ids.size(), zf, error) || !checkpoint_targets(to, g, ids.size(), zt, error))
        return false;
    if (zf.gdn != zt.gdn || zf.tail != zt.tail || zf.dead != zt.dead || zf.block_pos != zt.block_pos ||
        owned_qsa(from) != owned_qsa(to) || (from.ple_hist != nullptr) != (to.ple_hist != nullptr))
        return fail(error, "direct copy between differently carved sessions");
    if (!prepare_deferred(&from, &to, error)) return false;
    auto acopy = [&](void* dst, const void* src, size_t bytes) { return copy(dst, src, bytes, error, queued); };
#ifdef STRATA_Q4_OPT
    const bool from_t2 = gdn_t2_active(from);
    const bool to_t2 = gdn_t2_active(to);
    const bool from_pp = from_t2 && from.gdn_conv_alt != nullptr;
    const bool to_pp = to_t2 && to.gdn_conv_alt != nullptr;
    if (from_t2 && !to_t2) {
        if (!gdn_t2_save_to_dev(to.gdn_state, from, g, error)) return false;
        to.gdn_host_cur_buf = 0;
    } else if (from_t2 && to_t2 && from_pp != to_pp) {
        // Asymmetric ping-pong <-> t2_skip clone: canonicalize active (S + conv4) into primary and zero parity.
        if (!gdn_t2_save_to_dev(to.gdn_state, from, g, error)) return false;
        if (!gdn_t2_zero_parity(to, error)) return false;
    } else {
        if (!acopy(to.gdn_state, from.gdn_state, zf.gdn)) return false;
        if (from_t2 && to_t2) {
            const size_t alt_bytes = (size_t) from.gdn_alloc * (size_t) g.ssm_state_size *
                                     (size_t) g.ssm_v_heads * (size_t) g.ssm_state_size * sizeof(float);
            if (!acopy(to.gdn_state_alt, from.gdn_state_alt, alt_bytes) ||
                !acopy(to.gdn_t2_parity, from.gdn_t2_parity, (size_t) from.gdn_alloc * sizeof(int32_t)))
                return false;
            if (from_pp && to_pp) {
                const size_t conv_alt_bytes = (size_t) from.gdn_alloc * (size_t) g.ssm_conv_channels *
                                              (size_t) (g.ssm_d_conv - 1) * sizeof(float);
                if (!acopy(to.gdn_conv_alt, from.gdn_conv_alt, conv_alt_bytes)) return false;
            }
            to.gdn_host_cur_buf = from.gdn_host_cur_buf;
        } else if (to_t2) {
            if (!gdn_t2_zero_parity(to, error)) return false;
        }
    }
    if (!acopy(to.ple_hist, from.ple_hist, from.ple_hist ? zf.ple : 0)) return false;
    if (from.gdn_bf16_parity != nullptr && to.gdn_bf16_parity != nullptr && from.gdn_alloc > 0) {
        if (!acopy(to.gdn_bf16_parity, from.gdn_bf16_parity, (size_t) from.gdn_alloc * sizeof(int32_t)))
            return false;
    }
#else
    if (!acopy(to.gdn_state, from.gdn_state, zf.gdn) ||
        !acopy(to.ple_hist, from.ple_hist, from.ple_hist ? zf.ple : 0)) return false;
#endif
    for (size_t j = 0; j < owned_qsa(from); ++j) {
        const auto& a = owned(from, j);
        const auto& b = owned(to, j);
        if (!acopy(b.idx_tail, a.idx_tail, zf.tail) || !acopy(b.idx_dead, a.idx_dead, zf.dead) ||
            !acopy(b.idx_block_pos, a.idx_block_pos, zf.block_pos)) return false;
        if (!ids.empty()) {   // restore writes the saved `dead` row into the pooled row the next token fills
#ifdef STRATA_Q4_OPT
            const size_t logical_row = ids.size() / strata::kernels::qsa_real_shapes().idx_block;
            const int32_t skv_phys = b.shared_kv
                ? shared_kv_exclusive_phys_page(*b.shared_kv, (int64_t) logical_row)
                : 0;
            if (!b.shared_kv || skv_phys >= 0) {
            const size_t row = b.shared_kv ? (size_t) skv_phys : logical_row;
#else
            const size_t row = ids.size() / strata::kernels::qsa_real_shapes().idx_block;
#endif
#ifdef STRATA_Q4_OPT
            if (b.idx_pooled_fp8) {
                uint8_t* dst8 = reinterpret_cast<uint8_t*>(b.idx_pooled) + row * (size_t) g.idx_key_dim;
                cudaStream_t pst = nullptr;
                if (conversation_detail::private_stream(pst) != cudaSuccess) return fail(error, "private stream failed");
                strata::kernels::copy_f32_to_f8(a.idx_dead, dst8, g.idx_key_dim, pst);
                if (!queued && !sync(error)) return false;
            } else
#endif
            if (b.idx_pooled_fp16) {
                uint16_t* dst16 = reinterpret_cast<uint16_t*>(b.idx_pooled) + row * (size_t) g.idx_key_dim;
                cudaStream_t pst = nullptr;
                if (conversation_detail::private_stream(pst) != cudaSuccess) return fail(error, "private stream failed");
                strata::kernels::copy_f32_to_f16(a.idx_dead, dst16, g.idx_key_dim, pst);
                if (!queued && !sync(error)) return false;
            } else {
                if (!acopy(b.idx_pooled + row * g.idx_key_dim, a.idx_dead, zf.dead)) return false;
            }
#ifdef STRATA_Q4_OPT
            }
#endif
        }
#ifdef STRATA_Q4_OPT
        if (qwen4_frontier_zero_enabled() && b.kv_mode == 0) {
            cudaStream_t pst = nullptr;
            if (conversation_detail::private_stream(pst) != cudaSuccess)
                return fail(error, "private stream failed");
            qsa_state_zero_frontier(b, g, (int64_t) ids.size(), (void*) pst,
                                    /*preserve_idx_tail=*/true, /*force_guard=*/true);
        }
#endif
    }
    const size_t tokens = ids.size();
    to.ple_prev[0] = tokens >= 2 ? ids[tokens - 2] : -1;
    to.ple_prev[1] = tokens >= 1 ? ids[tokens - 1] : -1;
    return true;
}

bool conversation_snapshot_bytes(const ConversationView& view, const SessionState& ss,
                                 const ModelGeometry& g, const QsaState* draft, size_t& bytes, std::string& error) {
    bytes = 0;
    if (!view_validate(view, ss, g, error)) return false;
    ConversationStateSizes z;
    if (!conversation_session_sizes(g, ss, z, error)) return false;
    size_t ids = 0, images = 0, checkpoints = 0, layers = 0, tails = 0, dead = 0, positions = 0;
    const auto qsa = (uint64_t) owned_qsa(ss);
#ifdef STRATA_Q4_OPT
    const int keep_ckpts = conv_park_keep_ckpts();
    const auto kept_idx = keep_ckpts > 0 ? select_kept_checkpoint_indices(view.checkpoints, keep_ckpts)
                                         : std::vector<size_t>{};
    const size_t n_kept_ckpts = keep_ckpts > 0 ? kept_idx.size() : view.checkpoints.size();
    if (!product(ids, {view.ids.size(), sizeof(int32_t)}) ||
        !product(images, {view.images.size(), sizeof(ConversationImageKey)}) ||
        !product(checkpoints, {n_kept_ckpts, sizeof(ConversationCheckpoint)}) ||
        !product(layers, {qsa + (draft ? 1 : 0), sizeof(ConversationKv)}) ||
        !product(tails, {qsa, z.tail}) || !product(dead, {qsa, z.dead}) ||
        !product(positions, {qsa, z.block_pos})) return fail(error, "snapshot metadata byte count overflow");
    for (size_t n : {ids, images, checkpoints, layers, tails, dead, positions, z.gdn, ss.ple_hist ? z.ple : 0})
        if (!add(bytes, n)) return fail(error, "snapshot byte count overflow");
    if (keep_ckpts > 0) {
        for (size_t idx : kept_idx)
            if (!metadata_bytes(view.checkpoints[idx], bytes)) return fail(error, "checkpoint byte count overflow");
    } else {
        for (const auto& c : view.checkpoints)
            if (!metadata_bytes(c, bytes)) return fail(error, "checkpoint byte count overflow");
    }
#else
    if (!product(ids, {view.ids.size(), sizeof(int32_t)}) ||
        !product(images, {view.images.size(), sizeof(ConversationImageKey)}) ||
        !product(checkpoints, {view.checkpoints.size(), sizeof(ConversationCheckpoint)}) ||
        !product(layers, {qsa + (draft ? 1 : 0), sizeof(ConversationKv)}) ||
        !product(tails, {qsa, z.tail}) || !product(dead, {qsa, z.dead}) ||
        !product(positions, {qsa, z.block_pos})) return fail(error, "snapshot metadata byte count overflow");
    for (size_t n : {ids, images, checkpoints, layers, tails, dead, positions, z.gdn, ss.ple_hist ? z.ple : 0})
        if (!add(bytes, n)) return fail(error, "snapshot byte count overflow");
    for (const auto& c : view.checkpoints)
        if (!metadata_bytes(c, bytes)) return fail(error, "checkpoint byte count overflow");
#endif
    const int64_t upto = (int64_t) view.ids.size(); // view_validate bounds this by signed max_cells
    for (uint64_t i = 0; i < qsa + (draft ? 1 : 0); ++i) {
        const auto& st = i == qsa ? *draft : owned(ss, (size_t) i);
        const size_t n = conversation_kv_bytes(st, g, upto, i != qsa);
        if (!n || !add(bytes, n)) {
            // #4384: say which part and why - the estimate itself only goes to zero; the capture's check has the reason
            std::string why;
            size_t unused = 0;
            if (!n) (void) conversation_kv_capture_bytes(ConversationKv{}, st, g, upto, i != qsa, unused, why);
            const std::string what = std::string("invalid or overflowing K/V byte estimate (") +
                                     (i == qsa ? std::string("the draft part") : "layer " + std::to_string(i)) +
                                     (why.empty() ? std::string() : ": " + why) + ")";
            return fail(error, what.c_str());
        }
    }
    return true;
}

bool conversation_snapshot_capture_bytes(const ConversationKvReuse& reuse, const ConversationView& view,
                                         const SessionState& ss, const ModelGeometry& g,
                                         const QsaState* draft, size_t& bytes, std::string& error) {
    if (!conversation_snapshot_bytes(view, ss, g, draft, bytes, error)) return false;
    if (reuse.kv.empty()) return true;
    const size_t layers = owned_qsa(ss) + (draft ? 1 : 0);
    if (reuse.kv.size() != layers || reuse.unchanged_tokens < 0 ||
        reuse.unchanged_tokens > reuse.captured_tokens || reuse.unchanged_tokens > int64_t(view.ids.size()))
        return fail(error, "invalid retained K/V prefix");
    for (size_t i = 0; i < layers; ++i) {
        const bool index = i < owned_qsa(ss);
        const auto& st = index ? owned(ss, i) : *draft;
        if (!conversation_kv_validate(reuse.kv[i], st, g, reuse.captured_tokens, index, error)) return false;
        const size_t fresh = conversation_kv_bytes(st, g, int64_t(view.ids.size()), index);
        size_t retained = 0;
        if (!conversation_kv_capture_bytes(reuse.kv[i], st, g, int64_t(view.ids.size()), index, retained, error)) return false;
        bytes -= fresh;
        if (!add(bytes, retained)) return fail(error, "retained K/V allocation overflow");
    }
    size_t directory = 0;
    if (!product(directory, {reuse.kv.capacity() - layers, sizeof(ConversationKv)}) || !add(bytes, directory))
        return fail(error, "retained K/V directory overflow");
    return true;
}

// (conversation_snapshot.cpp) STRATA_PARK_TRACE: conversation_kv_save's time since the park's begin, by part (ms)
void conversation_kv_save_trace(double& attrs_ms, double& resize_ms, double& copy_ms);
long conversation_kv_save_trace_faults();   // (E1) minor faults of the K/V buffer resizes of this park's saves

bool conversation_snapshot_save(SavedConversation& image, const ConversationView& view,
                                const SessionState& ss, const ModelGeometry& g,
                                const QsaState* draft, std::string& error,
                                ConversationKvReuse reuse, size_t* reused_bytes,
                                std::vector<ConversationCheckpoint>* storage,
                                std::vector<ConversationCheckpoint>* moved) {
    static const bool ptr = std::getenv("STRATA_PARK_TRACE") != nullptr;
    auto now = [] { return std::chrono::steady_clock::now(); };
    auto ms = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count(); };
    const auto pj = now();
    conversation_checkpoint_join(nullptr);   // the last turn checkpoint's DMA (STRATA_CKPT_ASYNC)
    {
        int cur_dev = 0;
        if (cudaGetDevice(&cur_dev) != cudaSuccess) { (void) cudaGetLastError(); cur_dev = 0; }
        conversation_park_join_device(cur_dev);   // this device's previous park K/V DMA
    }
    const auto p0 = now();
    size_t estimate = 0;
    if (!conversation_snapshot_capture_bytes(reuse, view, ss, g, draft, estimate, error) || !sync(error)) return false;
    // Build into a new object so a failure cannot publish a partial snapshot.
    SavedConversation captured;
    captured.geometry = geometry_key(g);
    captured.layer_lo = ss.layer_lo; captured.layer_hi = ss.layer_hi;
    if (storage != nullptr && !storage->empty()) {   // the running state into a dropped checkpoint's vectors
        captured.live = std::move(storage->back());
        storage->pop_back();
        captured.live.stage_parts.clear();
    }
    captured.live.ids = view.ids; captured.live.imgs = view.images;
    const auto p1 = now();
    const long cf0 = ptr ? conversation_trace::thread_minflt() : 0;
#ifdef STRATA_Q4_OPT
    captured.cvec = view.cvec;
#ifdef STRATA_WITH_LOOP
    captured.loop_key = view.loop_key;
#endif
    const int keep_ckpts = conv_park_keep_ckpts();
    if (keep_ckpts > 0) {
        const auto kept_idx = select_kept_checkpoint_indices(view.checkpoints, keep_ckpts);
        captured.checkpoints.reserve(kept_idx.size());
        for (size_t idx : kept_idx) {
            const auto& c = view.checkpoints[idx];
            if (c.is_shared()) {
                captured.checkpoints.push_back(c);
                continue;
            }
            conversation_checkpoint_join(c.gdn.data());
            if (storage != nullptr && !storage->empty()) {
                captured.checkpoints.push_back(std::move(storage->back()));
                storage->pop_back();
                conversation_detail::copy_checkpoint_into(captured.checkpoints.back(), c);
            } else {
                captured.checkpoints.push_back(conversation_detail::copy_checkpoint_beating(c));
            }
        }
    } else {
        bool any_shared = false;
        for (const auto& c : view.checkpoints) if (c.is_shared()) { any_shared = true; break; }
        if (any_shared) {
            captured.checkpoints.reserve(view.checkpoints.size());
            for (const auto& c : view.checkpoints) {
                if (c.is_shared()) {
                    captured.checkpoints.push_back(c);
                } else if (storage != nullptr && !storage->empty()) {
                    conversation_checkpoint_join(c.gdn.data());
                    captured.checkpoints.push_back(std::move(storage->back()));
                    storage->pop_back();
                    conversation_detail::copy_checkpoint_into(captured.checkpoints.back(), c);
                } else {
                    conversation_checkpoint_join(c.gdn.data());
                    captured.checkpoints.push_back(conversation_detail::copy_checkpoint_beating(c));
                }
            }
        } else {
            captured.checkpoints = conversation_detail::copy_checkpoints_beating(view.checkpoints, storage);
        }
    }
    const long ck_faults = ptr ? conversation_trace::thread_minflt() - cf0 : 0;
    if (ptr)
        for (const auto& c : captured.checkpoints)
            std::fprintf(stderr, "strata parktrace: ckpt copy gdn %zu MB at %p (%s)\n", c.gdn_view().size() >> 20,
                         (const void*) c.gdn_view().data(), conversation_trace::where(c.gdn_view().data()));
    if (moved != nullptr) {
        for (auto& c : *moved) {
            if (!c.is_shared()) conversation_checkpoint_join(c.gdn.data());
            captured.checkpoints.push_back(std::move(c));
        }
        if (keep_ckpts > 0) {
            prune_checkpoints_for_park(captured.checkpoints, keep_ckpts);
            std::stable_sort(captured.checkpoints.begin(), captured.checkpoints.end(),
                             [](const ConversationCheckpoint& a, const ConversationCheckpoint& b) {
                                 return a.ids_view().size() < b.ids_view().size();
                             });
        }
    }
#else
#ifdef STRATA_WITH_LOOP
    captured.cvec = view.cvec; captured.loop_key = view.loop_key;
    captured.checkpoints = conversation_detail::copy_checkpoints_beating(view.checkpoints, storage);
#else
    captured.cvec = view.cvec; captured.checkpoints = conversation_detail::copy_checkpoints_beating(view.checkpoints, storage);
#endif
    const long ck_faults = ptr ? conversation_trace::thread_minflt() - cf0 : 0;
    if (ptr)   // (E1: where each copied checkpoint's running state went: faults of the whole copy, address, heap or mapping)
        for (const auto& c : captured.checkpoints)
            std::fprintf(stderr, "strata parktrace: ckpt copy gdn %zu MB at %p (%s)\n", c.gdn.size() >> 20,
                         (const void*) c.gdn.data(), conversation_trace::where(c.gdn.data()));
    if (moved != nullptr)
        for (auto& c : *moved) {
            conversation_checkpoint_join(c.gdn.data());
            captured.checkpoints.push_back(std::move(c));
        }
#endif
    const auto p2 = now();
    int64_t unchanged = reuse.kv.empty() ? 0 : reuse.unchanged_tokens;
    captured.kv = std::move(reuse.kv);
    const size_t layers = owned_qsa(ss);
    captured.kv.resize(layers + (draft ? 1 : 0));
    // STRATA_PARK_VRAM_MIB: the retained layers' tokens go now (joined above, so no wait): held past the launch below,
    // their replacement would join the copy just launched
    for (auto& k : captured.kv) k.pending.reset();
    // K21 lifecycle invalidation: a retained claim is trimmed by token prefix alone (limit_reuse / take_reuse_for);
    // eviction / segment-pool reclaim between the caller's token-count validation and this save can leave a layer's
    // buffers shorter than the kept extent, or change its layout.  Verify EVERY retained layer (and the draft) here,
    // before any incremental copy, and degrade the WHOLE park to a cold re-park (unchanged = 0) on any loss, with one
    // concise line.  A stale/evicted/shrunk prefix thus never masquerades as valid storage in conversation_kv_save.
    if (unchanged > 0) {
        const int64_t upto_chk = (int64_t) view.ids.size();
        for (size_t j = 0; j < layers; ++j) {
            std::string why;
            if (!conversation_kv_prefix_reusable(captured.kv[j], owned(ss, j), g, upto_chk, true, unchanged, why)) {
                unchanged = 0;
                std::fprintf(stderr, "strata park: retained K/V prefix lost at layer %zu (%s); cold re-park\n",
                             j, why.c_str());
                break;
            }
        }
        if (draft && unchanged > 0) {
            std::string why;
            if (!conversation_kv_prefix_reusable(captured.kv.back(), *draft, g, upto_chk, false,
                                                 std::max<int64_t>(0, unchanged - 1), why)) {
                unchanged = 0;
                std::fprintf(stderr, "strata park: retained draft K/V prefix lost (%s); cold re-park\n", why.c_str());
            }
        }
    }
    bool live_staged = false;
    const bool live_saved = checkpoint_save(captured.live, ss, g, error, live_staged);
    // STRATA_CKPT_ASYNC: the running state lands in live.gdn after the save returns; the image waits for that copy
    // before the vector is freed (an eviction within the copy's ~70 ms), as `pending` does for the K/V.  The join is
    // selective: a no-op once the copy has landed or another checkpoint's is in flight.
    if (live_staged)
        captured.live_pending = std::shared_ptr<void>(new char, [dst = (const void*) captured.live.gdn.data()](void* p) {
            conversation_checkpoint_join(dst);
            delete (char*) p;
        });
    if (!live_saved) return false;
    const auto p3 = now();
    const int64_t upto = (int64_t) view.ids.size();
    // STRATA_PARK_ASYNC / STRATA_PARK_VRAM_MIB: size the VRAM stage by device-resident bytes only.
    // Under streamed KV (kv_mode != 0), parts 0..3 live in st.host.* and are never staged in VRAM;
    // only part 4 (idx_pooled, or 0 for the draft layer) is device-resident, avoiding ~9x VRAM over-reservation.
    size_t kv_need = 0;
    auto stage_bytes = [&](const QsaState& q, bool idx) -> size_t {
        if (q.kv_mode == 0) return conversation_kv_bytes(q, g, upto, idx);
        std::array<uint64_t, 5> parts{};
        std::string ignore;
        if (conversation_kv_part_sizes(q, g, upto, idx, parts, ignore)) return (size_t) parts[4];
        return conversation_kv_bytes(q, g, upto, idx);
    };
    for (size_t j = 0; j < layers; ++j) kv_need += stage_bytes(owned(ss, j), true);
    if (draft) kv_need += stage_bytes(*draft, false);
    const bool staged = conversation_park_async_begin(kv_need);
    const auto p4 = now();
    struct Abandon { bool on; ~Abandon() { if (on) conversation_park_async_abandon(); } } abandon{staged};
    double kv_max = 0, kv_sum = 0;   // (STRATA_PARK_TRACE: the per-layer save time)
    const long kf0 = ptr ? conversation_trace::thread_minflt() : 0;
    for (size_t j = 0; j < layers; ++j) {
        const auto k0 = now();
        if (!conversation_kv_save(captured.kv[j], owned(ss, j), g, upto, true, error,
                                  unchanged, reused_bytes, session_bounce_slot(ss))) return false;
        const double kt = ms(k0, now());
        kv_sum += kt; kv_max = std::max(kv_max, kt);
    }
    const long kv_faults_total = ptr ? conversation_trace::thread_minflt() - kf0 : 0;
    if (ptr) {
        size_t kvb = 0;
        for (const auto& k : captured.kv) kvb += k.bytes();
        double attrs_ms = 0, resize_ms = 0, copy_ms = 0;
        conversation_kv_save_trace(attrs_ms, resize_ms, copy_ms);   // (the main layers' saves above)
        std::fprintf(stderr, "strata parktrace: joins %.1f ms, sync %.1f ms, %zu checkpoints copied %.1f ms, live state %.1f ms, "
                             "begin %.1f ms, K/V %zu MB %.1f ms (layer max %.2f, sum %.2f; attrs %.2f, resize %.2f, copy %.2f)\n",
                     ms(pj, p0), ms(p0, p1), captured.checkpoints.size(), ms(p1, p2), ms(p2, p3), ms(p3, p4), kvb >> 20,
                     ms(p4, now()), kv_max, kv_sum, attrs_ms, resize_ms, copy_ms);
        static const bool thp_said = [] {
            std::fprintf(stderr, "strata parktrace: THP enabled %s; defrag %s; page size %ld; sbrk end %p\n",
                         conversation_trace::sys_line("/sys/kernel/mm/transparent_hugepage/enabled").c_str(),
                         conversation_trace::sys_line("/sys/kernel/mm/transparent_hugepage/defrag").c_str(),
                         conversation_trace::page_size(), conversation_trace::brk_end());
            return true;
        }();
        (void) thp_said;
        // E1: page faults per phase (a 4 KiB first touch = 1, a 2 MiB huge page = 1).  (Not AnonHugePages: reading /proc/self/smaps_rollup
        // walks the 47 GB expert mapping and costs ~0.5 s a read, which the first E1 job (e1, 11-11) put inside the park's own times.)
        std::fprintf(stderr, "strata parktrace: faults: checkpoint copies %ld, K/V resize %ld (copy phase included in the layer loop: %ld)\n",
                     ck_faults, conversation_kv_save_trace_faults(), kv_faults_total);
        if (!captured.kv.empty()) {
            const auto& k0 = captured.kv.front();
            std::fprintf(stderr, "strata parktrace: K/V layer 0 buffers (bytes): k %zu v %zu k_scale %zu v_scale %zu pooled %zu; %zu layers; "
                                 "segment %zu MiB\n", k0.k.size(), k0.v.size(), k0.k_scale.size(), k0.v_scale.size(), k0.pooled.size(),
                         captured.kv.size(), ConversationBuffer::segment_bytes >> 20);
        }
    }
    // The draft's final cell may not have been computed when the output cap was
    // reached. Refresh that page even when the main prefix continued unchanged.
    if (draft && !conversation_kv_save(captured.kv.back(), *draft, g, upto, false, error,
                                       std::max<int64_t>(0, unchanged - 1), reused_bytes, session_bounce_slot(ss))) return false;
    abandon.on = false;
    if (staged && !conversation_park_async_launch(error)) return false;
    if (staged) {
        // STRATA_PARK_VRAM_MIB: the image's slot goes with the image, after the copy that reads it; each K/V layer
        // carries a token of its own too (the layers outlive the image when they are retained for the next park, and
        // the copy fills their buffers).  Without a slot: the image's join as before, no layer tokens.
        const uint64_t slot = conversation_park_slot_tag();
        int staged_dev = 0;
        if (cudaGetDevice(&staged_dev) != cudaSuccess) { (void) cudaGetLastError(); staged_dev = 0; }
        auto token = [slot, staged_dev] {
            return std::shared_ptr<void>(new char, [slot, staged_dev](void* p) {
                conversation_park_join_device(staged_dev);
                conversation_park_slot_release(slot);
                delete (char*) p;
            });
        };
        captured.pending = token();
        if (slot != 0)
            for (auto& k : captured.kv) k.pending = token();
    }
    image = std::move(captured);
    return true;
}

bool conversation_snapshot_sources(SavedConversation& meta, std::vector<SessionKvSource>& sources,
                                   const ConversationView& view, const SessionState& ss, const ModelGeometry& g,
                                   const QsaState* draft, std::string& error) {
    if (!view_validate(view, ss, g, error) || !sync(error)) return false;
    SavedConversation captured;
    captured.geometry = geometry_key(g);
    captured.layer_lo = ss.layer_lo; captured.layer_hi = ss.layer_hi;
    captured.live.ids = view.ids; captured.live.imgs = view.images;
#ifdef STRATA_Q4_OPT
    captured.cvec = view.cvec;
#ifdef STRATA_WITH_LOOP
    captured.loop_key = view.loop_key;
#endif
    const int keep_ckpts = conv_park_keep_ckpts();
    if (keep_ckpts > 0) {
        const auto kept_idx = select_kept_checkpoint_indices(view.checkpoints, keep_ckpts);
        captured.checkpoints.reserve(kept_idx.size());
        for (size_t idx : kept_idx) {
            const auto& c = view.checkpoints[idx];
            conversation_checkpoint_join(c.gdn.data());
            captured.checkpoints.push_back(conversation_detail::copy_checkpoint_beating(c));
        }
    } else {
        captured.checkpoints = conversation_detail::copy_checkpoints_beating(view.checkpoints);
    }
#else
#ifdef STRATA_WITH_LOOP
    captured.cvec = view.cvec; captured.loop_key = view.loop_key;
    captured.checkpoints = conversation_detail::copy_checkpoints_beating(view.checkpoints);
#else
    captured.cvec = view.cvec; captured.checkpoints = conversation_detail::copy_checkpoints_beating(view.checkpoints);
#endif
#endif
    if (!conversation_checkpoint_save(captured.live, ss, g, error)) return false;
    // STRATA_CKPT_ASYNC: the caller writes `meta` to the session file at once, so the running state's copy lands first
    conversation_checkpoint_join(captured.live.gdn.data());
    const int64_t upto = (int64_t) view.ids.size();
    const size_t layers = owned_qsa(ss);
    std::vector<SessionKvSource> out(layers + (draft ? 1 : 0));
    for (size_t j = 0; j < layers; ++j)
        if (!conversation_kv_source(out[j], owned(ss, j), g, upto, true, error)) return false;
    if (draft && !conversation_kv_source(out.back(), *draft, g, upto, false, error)) return false;
    meta = std::move(captured);
    sources = std::move(out);
    return true;
}

bool conversation_session_read_limits(SessionReadLimits& limits, const SessionState& ss, const ModelGeometry& g,
                                      const QsaState* draft, uint64_t max_tokens, uint64_t max_checkpoints,
                                      std::string& error) {
    ConversationStateSizes z;
    if (!conversation_session_sizes(g, ss, z, error)) return false;
    if (ss.max_cells < 0) return fail(error, "invalid session cells");
    const uint64_t tokens = std::min<uint64_t>(max_tokens, (uint64_t) ss.max_cells);
    const size_t layers = owned_qsa(ss);
    if ((owned_qsa(ss) && !ss.qsa_states)) return fail(error, "invalid session running-state targets");
    size_t tails = 0, dead = 0, block_pos = 0;
    if (!product(tails, {layers, z.tail}) || !product(dead, {layers, z.dead}) ||
        !product(block_pos, {layers, z.block_pos})) return fail(error, "indexer byte count overflow");
    SessionReadLimits l = limits;   // keeps the caller's admit / progress / max_file_bytes
    l.max_tokens = tokens;
    l.max_checkpoints = max_checkpoints;
    l.max_kv_layers = layers + (draft ? 1 : 0);
    l.geometry = geometry_key(g);
    l.layer_range = std::make_pair(ss.layer_lo, ss.layer_hi);
    l.max_state_bytes = {z.gdn, ss.ple_hist ? z.ple : 0, tails, dead, block_pos};
    l.max_kv_bytes.assign(l.max_kv_layers, {});
    for (size_t j = 0; j < layers; ++j) {
        const auto& st = owned(ss, j);
        const int64_t upto = (int64_t) std::min<uint64_t>(tokens, (uint64_t) std::max<int64_t>(st.max_cells, 0));
        if (!conversation_kv_part_sizes(st, g, upto, true, l.max_kv_bytes[j], error)) return false;
    }
    if (draft) {
        const int64_t dupto = (int64_t) std::min<uint64_t>(tokens, (uint64_t) std::max<int64_t>(draft->max_cells, 0));
        if (!conversation_kv_part_sizes(*draft, g, dupto, false, l.max_kv_bytes.back(), error)) return false;
    }
    limits = std::move(l);
    return true;
}

bool conversation_snapshot_validate(const SavedConversation& image, const SessionState& ss,
                                    const ModelGeometry& g, const QsaState* draft, std::string& error) {
    if (!image.live.stage_parts.empty())
        return fail(error, "a running checkpoint's stage parts belong in the stage images, not in live.stage_parts");
    if (image.geometry != geometry_key(g)) return fail(error, "incompatible runtime geometry");
    // an image holds exactly one carve's running state and K/V: same layer range or nothing
    if (image.layer_lo != ss.layer_lo || image.layer_hi != ss.layer_hi)
        return fail(error, "snapshot from another session layer range");
#ifdef STRATA_WITH_LOOP
    const ConversationView view{image.live.ids, image.live.imgs, image.checkpoints, image.cvec, image.loop_key};
#else
    const ConversationView view{image.live.ids, image.live.imgs, image.checkpoints, image.cvec};
#endif
    if (!view_validate(view, ss, g, error) || !conversation_checkpoint_validate(image.live, ss, g, error)) return false;
    const size_t layers = owned_qsa(ss);
    if (image.kv.size() != layers + (draft ? 1 : 0)) return fail(error, "invalid K/V layer count");
    const int64_t upto = (int64_t) image.live.ids.size();
    for (size_t j = 0; j < layers; ++j)
        if (!conversation_kv_validate(image.kv[j], owned(ss, j), g, upto, true, error)) return false;
    return !draft || conversation_kv_validate(image.kv.back(), *draft, g, upto, false, error);
}

bool conversation_copy_stream_ready(int device) { return conversation_detail::copy_stream_ready(device); }
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
void conversation_prewarm_copy_handles(int device, int count) {
    conversation_detail::prewarm_copy_handles(device, count);
}
#endif

bool conversation_snapshot_swap_prepare(ConversationSwapPlan& plan, SavedConversation& incoming,
                                        const ConversationView& active, const SessionState& ss,
                                        const ModelGeometry& g, const QsaState* draft, size_t block_bytes,
                                        std::string& error) {
    error.clear();
    plan = {};
    // The background park join reports a failed copy only in the log.  Do not
    // destructively exchange an image that could have been filled that way.
    if (!block_bytes || incoming.pending || incoming.live_pending || !incoming.stage_images.empty() ||
        strata::core::env_flag_is_1(std::getenv("STRATA_PARK_ASYNC")) ||
        strata::core::env_flag_is_1(std::getenv("STRATA_CKPT_ASYNC")) ||
        std::getenv("STRATA_SNAPSHOT_VERIFY") || std::getenv("STRATA_SNAPSHOT_FULL_CAPTURE") ||
        std::getenv("STRATA_CKPT_REREAD") || incoming.live.dev_tag) return false;
    for (const auto& c : incoming.checkpoints) if (c.dev_tag) return false;
    for (const auto& c : active.checkpoints) if (c.dev_tag) return false;
    size_t image_bytes = 0;
    if (!conversation_snapshot_validate(incoming, ss, g, draft, error) ||
        !conversation_snapshot_bytes(active, ss, g, draft, image_bytes, error) ||
        !conversation_kv_swap_prepare(plan, incoming, ss, g, draft, (int64_t) active.ids.size(), error)) return false;

    size_t shared = 0, directory = 0;
    if (!product(shared, {incoming.kv.capacity(), sizeof(ConversationKv)}) ||
        !product(directory, {incoming.kv.capacity() - incoming.kv.size(), sizeof(ConversationKv)}) ||
        !add(image_bytes, directory)) return fail(error, "swap directory byte count overflow");
    for (size_t j = 0; j < plan.layers.size(); ++j) {
        auto& layer = plan.layers[j];
        const size_t fresh = conversation_kv_bytes(*layer.state, g, (int64_t) active.ids.size(), j < owned_qsa(ss));
        if (!fresh || fresh > image_bytes) return fail(error, "invalid swap K/V estimate");
        image_bytes -= fresh;
        const std::array<ConversationBuffer*, 4> buffers = {
            &layer.image->k, &layer.image->v, &layer.image->k_scale, &layer.image->v_scale};
        for (size_t i = 0; i < buffers.size(); ++i) {
            const size_t peak = buffers[i]->allocation_peak(std::max(layer.active_bytes[i], layer.incoming_bytes[i]));
            if (peak == SIZE_MAX || !add(image_bytes, peak) || !add(shared, buffers[i]->bytes()))
                return fail(error, "swap K/V byte count overflow");
        }
        const size_t pooled = layer.pooled.allocation_peak(layer.active_bytes[4]);
        if (pooled == SIZE_MAX || !add(image_bytes, pooled)) return fail(error, "swap index byte count overflow");
    }
    const size_t incoming_bytes = incoming.bytes();
    if (shared > incoming_bytes || shared > image_bytes) return fail(error, "invalid shared swap capacity");
    plan.image_bytes = image_bytes;
    plan.held_bytes = incoming_bytes - shared; // B's state and device-index image, not its shared K/V
    plan.additional_bytes = image_bytes - shared;
    size_t plan_bytes = 0;
    if (!product(plan_bytes, {plan.layers.capacity(), sizeof(ConversationKvSwapLayer)}) ||
        !add(plan.additional_bytes, plan_bytes) || !add(plan.additional_bytes, block_bytes))
        return fail(error, "swap working byte count overflow");
    return true;
}

ConversationSwap conversation_snapshot_swap(ConversationSwapPlan& plan, SavedConversation& incoming,
                                            SavedConversation& outgoing, const ConversationView& active,
                                            SessionState& ss, const ModelGeometry& g, size_t block_bytes,
                                            const std::function<bool(size_t, size_t)>& ready, std::string& error) {
    bool written = false;
    try {
        conversation_checkpoint_join(nullptr);
        conversation_park_join();
        if (!sync(error)) return ConversationSwap::transfer_failed;
        SavedConversation captured;
        captured.geometry = geometry_key(g);
        captured.layer_lo = ss.layer_lo; captured.layer_hi = ss.layer_hi;
        captured.cvec = active.cvec;
#ifdef STRATA_WITH_LOOP
        captured.loop_key = active.loop_key;
#endif
        captured.live.ids = conversation_detail::copy_beating(active.ids);
        captured.live.imgs = conversation_detail::copy_beating(active.images);
#ifdef STRATA_Q4_OPT
        {
            const int keep_ckpts = conv_park_keep_ckpts();
            if (keep_ckpts > 0) {
                const auto kept_idx = select_kept_checkpoint_indices(active.checkpoints, keep_ckpts);
                captured.checkpoints.reserve(kept_idx.size());
                for (size_t idx : kept_idx) {
                    const auto& c = active.checkpoints[idx];
                    conversation_checkpoint_join(c.gdn.data());
                    captured.checkpoints.push_back(conversation_detail::copy_checkpoint_beating(c));
                }
            } else {
                captured.checkpoints = conversation_detail::copy_checkpoints_beating(active.checkpoints);
            }
        }
#else
        captured.checkpoints = conversation_detail::copy_checkpoints_beating(active.checkpoints);
#endif
        bool staged = false;
        if (!checkpoint_save(captured.live, ss, g, error, staged) || staged) {
            if (staged) conversation_checkpoint_join(captured.live.gdn.data());
            return ConversationSwap::transfer_failed;
        }
        std::unique_ptr<uint8_t[]> scratch(new uint8_t[block_bytes]);
        bool transfer_failed = false;
        if (!conversation_kv_swap_reserve(plan, scratch.get(), block_bytes, transfer_failed, error)) {
            conversation_kv_swap_rollback(plan);
            return transfer_failed ? ConversationSwap::transfer_failed : ConversationSwap::unavailable;
        }
        size_t shared = 0, actual = captured.bytes();
        if (!product(shared, {incoming.kv.capacity(), sizeof(ConversationKv)})) {
            conversation_kv_swap_rollback(plan);
            return ConversationSwap::unavailable;
        }
        for (const auto& layer : plan.layers) {
            for (const ConversationBuffer* b : {&layer.image->k, &layer.image->v,
                                                 &layer.image->k_scale, &layer.image->v_scale})
                if (!add(shared, b->bytes())) {
                    conversation_kv_swap_rollback(plan);
                    return ConversationSwap::unavailable;
                }
            if (!add(actual, layer.pooled.bytes())) {
                conversation_kv_swap_rollback(plan);
                return ConversationSwap::unavailable;
            }
        }
        // Captured state and the used pooled indices have already been copied;
        // reserve counted scratch, growth and unused pooled capacity separately.
        const size_t held = incoming.bytes();
        if (shared > held || !add(actual, shared) || !ready || !ready(actual, held - shared)) {
            conversation_kv_swap_rollback(plan);
            return ConversationSwap::unavailable;
        }
        if (!sync(error)) {
            conversation_kv_swap_rollback(plan);
            return ConversationSwap::transfer_failed;
        }
        if (!conversation_kv_swap_exchange(plan, g, (int64_t) incoming.live.ids.size(),
                                           scratch.get(), block_bytes, written, error)) {
            if (!written) conversation_kv_swap_rollback(plan);
            return written ? ConversationSwap::transfer_failed : ConversationSwap::unavailable;
        }
        if (!conversation_checkpoint_restore(incoming.live, ss, g, error)) return ConversationSwap::transfer_failed;
        conversation_kv_swap_publish(plan, incoming, captured, g);
        outgoing = std::move(captured);
        return ConversationSwap::swapped;
    } catch (const std::bad_alloc&) {
        if (!written) conversation_kv_swap_rollback(plan);
        return written ? ConversationSwap::transfer_failed : ConversationSwap::unavailable;
    }
}

ConversationRestore conversation_snapshot_restore(const SavedConversation& image, SessionState& ss,
                                                   const ModelGeometry& g, const QsaState* draft, std::string& error) {
    conversation_checkpoint_join(image.live.gdn.data());
    for (const auto& c : image.checkpoints) conversation_checkpoint_join(c.gdn.data());
    conversation_park_join_for(image);   // (STRATA_PARK_VRAM_MIB: no wait when the K/V comes from its slot)
    if (!conversation_snapshot_validate(image, ss, g, draft, error)) return ConversationRestore::invalid;
    if (!sync(error)) return ConversationRestore::transfer_failed;
    const int64_t upto = (int64_t) image.live.ids.size();
    for (size_t j = 0; j < owned_qsa(ss); ++j)
        if (!conversation_kv_restore(image.kv[j], owned(ss, j), g, upto, true, error))
            return ConversationRestore::transfer_failed;
    if ((draft && !conversation_kv_restore(image.kv.back(), *draft, g, upto, false, error)) ||
        !conversation_checkpoint_restore(image.live, ss, g, error)) return ConversationRestore::transfer_failed;
    return ConversationRestore::restored;
}

bool conversation_snapshot_sources(SavedConversation& meta, std::vector<SessionKvSource>& sources,
                                   const ConversationView& view, const SessionState& ss, const ModelGeometry& g,
                                   const QsaState& draft, std::string& error) {
    return conversation_snapshot_sources(meta, sources, view, ss, g, &draft, error);
}
bool conversation_session_read_limits(SessionReadLimits& limits, const SessionState& ss, const ModelGeometry& g,
                                      const QsaState& draft, uint64_t max_tokens, uint64_t max_checkpoints,
                                      std::string& error) {
    return conversation_session_read_limits(limits, ss, g, &draft, max_tokens, max_checkpoints, error);
}

// the draft layer's K/V included (the stage that owns the draft head, or no layer split)
bool conversation_snapshot_bytes(const ConversationView& view, const SessionState& ss, const ModelGeometry& g,
                                 const QsaState& draft, size_t& bytes, std::string& error) {
    return conversation_snapshot_bytes(view, ss, g, &draft, bytes, error);
}
bool conversation_snapshot_capture_bytes(const ConversationKvReuse& reuse, const ConversationView& view,
                                         const SessionState& ss, const ModelGeometry& g, const QsaState& draft,
                                         size_t& bytes, std::string& error) {
    return conversation_snapshot_capture_bytes(reuse, view, ss, g, &draft, bytes, error);
}
bool conversation_snapshot_save(SavedConversation& image, const ConversationView& view, const SessionState& ss,
                                const ModelGeometry& g, const QsaState& draft, std::string& error,
                                ConversationKvReuse reuse, size_t* reused_bytes) {
    return conversation_snapshot_save(image, view, ss, g, &draft, error, std::move(reuse), reused_bytes);
}
bool conversation_snapshot_validate(const SavedConversation& image, const SessionState& ss, const ModelGeometry& g,
                                    const QsaState& draft, std::string& error) {
    // the whole-session form: a layer split's image (stage images) is restored stage by stage, never through here
    if (!conversation_stage_split_allowed(image, true, error)) return false;
    return conversation_snapshot_validate(image, ss, g, &draft, error);
}
ConversationRestore conversation_snapshot_restore(const SavedConversation& image, SessionState& ss,
                                                   const ModelGeometry& g, const QsaState& draft, std::string& error) {
    conversation_checkpoint_join(image.live.gdn.data());
    for (const auto& c : image.checkpoints) conversation_checkpoint_join(c.gdn.data());
    conversation_park_join_for(image);   // (STRATA_PARK_VRAM_MIB: no wait when the K/V comes from its slot)
    return conversation_snapshot_restore(image, ss, g, &draft, error);
}
ConversationRestore conversation_snapshot_restore_prefix(const SavedConversation& image, int64_t upto,
                                                          SessionState& ss, const ModelGeometry& g,
                                                          const QsaState& draft, std::string& error) {
    conversation_checkpoint_join(image.live.gdn.data());
    for (const auto& c : image.checkpoints) conversation_checkpoint_join(c.gdn.data());
    conversation_park_join_for(image);   // (STRATA_PARK_VRAM_MIB: no wait when the K/V comes from its slot)
    // the whole-session form: a layer split's image (stage images) is restored stage by stage, never through here
    if (!conversation_stage_split_allowed(image, true, error)) return ConversationRestore::invalid;
    return conversation_snapshot_restore_prefix(image, upto, ss, g, &draft, error);
}
ConversationRestore conversation_snapshot_restore_prefix(const SavedConversation& image, int64_t upto,
                                                          SessionState& ss, const ModelGeometry& g,
                                                          const QsaState* draft, std::string& error) {
    conversation_checkpoint_join(image.live.gdn.data());
    for (const auto& c : image.checkpoints) conversation_checkpoint_join(c.gdn.data());
    conversation_park_join_for(image);   // (STRATA_PARK_VRAM_MIB: no wait when the K/V comes from its slot)
    if (!conversation_stage_split_allowed(image, false, error) ||
        !conversation_snapshot_validate(image, ss, g, draft, error)) return ConversationRestore::invalid;
    const int64_t captured = (int64_t) image.live.ids.size();
    if (upto < 1 || upto > captured) {
        fail(error, "the borrowed prefix is not inside the parked conversation");
        return ConversationRestore::invalid;
    }
    if (!sync(error)) return ConversationRestore::transfer_failed;
    for (size_t j = 0; j < owned_qsa(ss); ++j)
        if (!conversation_kv_restore_prefix(image.kv[j], owned(ss, j), g, captured, upto, true, error))
            return ConversationRestore::transfer_failed;
    if (draft && !conversation_kv_restore_prefix(image.kv.back(), *draft, g, captured, upto, false, error))
        return ConversationRestore::transfer_failed;
    return ConversationRestore::restored;
}

namespace conversation_detail {

bool kv_park_ring_on() {
#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || defined(STRATA_GPU_METAL)
    return false;
#else
    static const bool on = [] {
        const char* v = std::getenv("STRATA_KV_PARK_RING");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return on;
#endif
}

DmaRingBatch::DmaRingBatch(int dev, int bounce_slot) noexcept : dev_(dev), bounce_slot_(bounce_slot) {}

DmaRingBatch::~DmaRingBatch() {
    if (!locked_) return;
    DeviceDmaRing* r = static_cast<DeviceDmaRing*>(ring_);
    if (dirty_ && r != nullptr && r->stream != nullptr) {
        (void) cudaStreamSynchronize(r->stream);
    }
    if (r != nullptr) r->mu.unlock();
    locked_ = false;
}

bool DmaRingBatch::ensure_locked() {
    if (locked_) return true;
    if (fallback_) return false;
    DeviceDmaRing& r = device_dma_ring(dev_);
    r.mu.lock();
    if (!r.ensure(dev_)) {
        r.mu.unlock();
        fallback_ = true;
        return false;
    }
    ring_ = &r;
    locked_ = true;
    return true;
}

bool DmaRingBatch::flush_active_slot(std::string& error) {
    DeviceDmaRing* r = static_cast<DeviceDmaRing*>(ring_);
    if (items_[slot_].empty()) return true;
    if (cudaEventRecord(r->ev[slot_], r->stream) != cudaSuccess) {
        error = std::string("conversation dma ring record: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    dirty_ = true;
    const int next = slot_ ^ 1;
    slot_ = next;
    if (!items_[next].empty()) {
        const cudaError_t ew = cudaEventSynchronize(r->ev[next]);
        if (ew != cudaSuccess) {
            error = std::string("conversation dma ring sync: ") + cudaGetErrorString(ew);
            return false;
        }
        const uint8_t* src_base = static_cast<const uint8_t*>(r->host[next]);
        for (const Item& it : items_[next]) {
            std::memcpy(it.dst, src_base + it.slot_off, it.len);
        }
        items_[next].clear();
        fill_[next] = 0;
        core::progress_beat();
    }
    return true;
}

#ifdef STRATA_Q4_OPT
bool DmaRingBatch::enqueue_d2h(uint8_t* dst_host, const void* src_dev, size_t n, std::string& error,
                               void* wait_ev) {
#else
bool DmaRingBatch::enqueue_d2h(uint8_t* dst_host, const void* src_dev, size_t n, std::string& error) {
#endif
    if (n == 0) return true;
#if defined(STRATA_Q4_OPT) && defined(STRATA_HAS_CUDA_BOUNCE_RING)
    if (segpool_v2_enabled()) {
        if (wait_ev != nullptr) {
            const cudaError_t we = cudaEventSynchronize(static_cast<cudaEvent_t>(wait_ev));
            if (we != cudaSuccess) {
                error = std::string("conversation dma ring wait event: ") + cudaGetErrorString(we);
                return false;
            }
        }
        return global_pinned_bounce_ring().d2h_paced(dev_, bounce_slot_, dst_host, src_dev, n, error);
    }
#endif
    if (!ensure_locked()) return false;
    DeviceDmaRing* r = static_cast<DeviceDmaRing*>(ring_);
#ifdef STRATA_Q4_OPT
    if (wait_ev != nullptr) {
        const cudaError_t we = cudaStreamWaitEvent(r->stream, static_cast<cudaEvent_t>(wait_ev), 0);
        if (we != cudaSuccess) {
            error = std::string("conversation dma ring wait event: ") + cudaGetErrorString(we);
            return false;
        }
    }
#endif
    const uint8_t* src = static_cast<const uint8_t*>(src_dev);
    size_t off = 0;
    while (off < n) {
        if (fill_[slot_] >= r->slot_bytes && !flush_active_slot(error)) return false;
        const size_t chunk = std::min(n - off, r->slot_bytes - fill_[slot_]);
        uint8_t* dst_slot = static_cast<uint8_t*>(r->host[slot_]) + fill_[slot_];
        if (cudaMemcpyAsync(dst_slot, src + off, chunk, cudaMemcpyDeviceToHost, r->stream) != cudaSuccess) {
            error = std::string("conversation dma ring D2H: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        items_[slot_].push_back({dst_host + off, fill_[slot_], chunk});
        fill_[slot_] += chunk;
        off += chunk;
        dirty_ = true;
    }
    return true;
}

bool DmaRingBatch::finish(std::string& error) {
    if (!locked_) return true;
    DeviceDmaRing* r = static_cast<DeviceDmaRing*>(ring_);
    if (!items_[slot_].empty()) {
        if (cudaEventRecord(r->ev[slot_], r->stream) != cudaSuccess) {
            error = std::string("conversation dma ring tail record: ") + cudaGetErrorString(cudaGetLastError());
            return false;
        }
        slot_ ^= 1;
    }
    for (int k : {slot_, slot_ ^ 1}) {
        if (items_[k].empty()) continue;
        const cudaError_t ew = cudaEventSynchronize(r->ev[k]);
        if (ew != cudaSuccess) {
            error = std::string("conversation dma ring tail sync: ") + cudaGetErrorString(ew);
            return false;
        }
        const uint8_t* src_base = static_cast<const uint8_t*>(r->host[k]);
        for (const Item& it : items_[k]) {
            std::memcpy(it.dst, src_base + it.slot_off, it.len);
        }
        items_[k].clear();
        fill_[k] = 0;
        core::progress_beat();
    }
    dirty_ = false;
    r->mu.unlock();
    locked_ = false;
    return true;
}

}  // namespace conversation_detail

#ifdef STRATA_Q4_OPT
bool prealloc_device_dma_ring(int dev) {
    const OnDevice on(dev);
    DeviceDmaRing& r = device_dma_ring(dev);
    std::lock_guard<std::mutex> lk(r.mu);
    return r.ensure(dev);
}
#endif
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
struct AsyncStageCheckpointCapturer::Impl {
    static constexpr size_t kAlign = 256;
    static constexpr size_t kSliceBytes = (size_t) 4 << 20;      // 4 MiB D2H slices (respects X570 Gen4 x4 uplink)
    static constexpr size_t kMinFreeVramBytes = (size_t) 32 << 20;

    std::mutex mu;
    int dev = -1;
    void* d_shadow = nullptr;
    void* h_pinned = nullptr;
    size_t cap_bytes = 0;
    size_t min_free_vram_bytes = kMinFreeVramBytes;
    cudaStream_t copy_stream = nullptr;
    cudaEvent_t ev_snap_ready = nullptr;
    cudaEvent_t ev_d2h_done = nullptr;
    bool in_flight = false;
    std::shared_ptr<AsyncStageCheckpointPart> pending_part;

    static size_t align_up(size_t n) {
        return (n + (kAlign - 1)) & ~(kAlign - 1);
    }

    void free_resources_locked() {
        if (dev < 0) return;
        const OnDevice on_dev(dev);
        if (in_flight && ev_d2h_done != nullptr) {
            (void) cudaEventSynchronize(ev_d2h_done);
        }
        in_flight = false;
        pending_part.reset();
        if (ev_snap_ready != nullptr) { (void) cudaEventDestroy(ev_snap_ready); ev_snap_ready = nullptr; }
        if (ev_d2h_done != nullptr) { (void) cudaEventDestroy(ev_d2h_done); ev_d2h_done = nullptr; }
        if (copy_stream != nullptr) { (void) cudaStreamDestroy(copy_stream); copy_stream = nullptr; }
        if (d_shadow != nullptr) { (void) cudaFree(d_shadow); d_shadow = nullptr; }
        if (h_pinned != nullptr) { (void) cudaFreeHost(h_pinned); h_pinned = nullptr; }
        cap_bytes = 0;
        dev = -1;
        (void) cudaGetLastError();
    }

    bool flush_pending_locked(std::string& error) {
        if (!in_flight && !pending_part) return true;
        const OnDevice on_dev(dev);
        cudaError_t ce = cudaSuccess;
        if (in_flight && ev_d2h_done != nullptr) {
            ce = cudaEventSynchronize(ev_d2h_done);
        }
        in_flight = false;
        std::shared_ptr<AsyncStageCheckpointPart> p = std::move(pending_part);
        if (!p) {
            if (ce != cudaSuccess) {
                error = std::string("async stage checkpoint sync: ") + cudaGetErrorString(ce);
                return false;
            }
            return true;
        }
        if (ce != cudaSuccess) {
            p->materialized = true;
            p->ok = false;
            error = std::string("async stage checkpoint D2H sync: ") + cudaGetErrorString(ce);
            return false;
        }
        try {
            ConversationCheckpoint& c = p->ckpt;
            const uint8_t* const hbase = static_cast<const uint8_t*>(h_pinned);
            c.gdn.resize(p->gdn_bytes);
            if (p->gdn_bytes > 0) std::memcpy(c.gdn.data(), hbase, p->gdn_bytes);
            c.ple.resize(p->ple_bytes);
            c.tails.resize(p->tail_bytes);
            c.dead.resize(p->dead_bytes);
            c.block_pos.resize(p->block_pos_bytes);
            c.dead_fp16.clear();
            c.dev_tag = 0;
            size_t off = p->small_offset;
            if (p->ple_bytes > 0) { std::memcpy(c.ple.data(), hbase + off, p->ple_bytes); off += p->ple_bytes; }
            if (p->tail_bytes > 0) { std::memcpy(c.tails.data(), hbase + off, p->tail_bytes); off += p->tail_bytes; }
            if (p->dead_bytes > 0) { std::memcpy(c.dead.data(), hbase + off, p->dead_bytes); off += p->dead_bytes; }
            if (p->block_pos_bytes > 0) { std::memcpy(c.block_pos.data(), hbase + off, p->block_pos_bytes); }
            p->materialized = true;
            p->ok = true;
            return true;
        } catch (const std::bad_alloc&) {
            p->materialized = true;
            p->ok = false;
            error = "async stage checkpoint host allocation failed";
            return false;
        }
    }

    bool ensure_resources_locked(int target_dev, size_t need_bytes, bool& fallback_to_sync, std::string& error) {
        fallback_to_sync = false;
        if (need_bytes == 0) return true;
        if (dev >= 0 && (dev != target_dev || cap_bytes < need_bytes)) {
            free_resources_locked();
        }
        if (dev == target_dev && d_shadow != nullptr && h_pinned != nullptr &&
            copy_stream != nullptr && ev_snap_ready != nullptr && ev_d2h_done != nullptr &&
            cap_bytes >= need_bytes) {
            return true;
        }
        const OnDevice on_dev(target_dev);
        size_t free_b = 0, total_b = 0;
        const size_t min_free = std::max(kMinFreeVramBytes, min_free_vram_bytes);
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess ||
            free_b < need_bytes || free_b - need_bytes < min_free) {
            (void) cudaGetLastError();
            fallback_to_sync = true;
            error = "async stage checkpoint: insufficient free VRAM for shadow buffer";
            return false;
        }
        void* d_buf = nullptr;
        void* h_buf = nullptr;
        cudaStream_t st = nullptr;
        cudaEvent_t e_snap = nullptr;
        cudaEvent_t e_done = nullptr;
        int prio_lo = 0, prio_hi = 0;
        (void) cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi);
        bool ok = cudaMalloc(&d_buf, need_bytes) == cudaSuccess &&
                  cudaHostAlloc(&h_buf, need_bytes, cudaHostAllocPortable) == cudaSuccess &&
                  (cudaStreamCreateWithPriority(&st, cudaStreamNonBlocking, prio_lo) == cudaSuccess ||
                   cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess) &&
                  cudaEventCreateWithFlags(&e_snap, cudaEventDisableTiming) == cudaSuccess &&
                  cudaEventCreateWithFlags(&e_done, cudaEventDisableTiming | cudaEventBlockingSync) == cudaSuccess;
        if (!ok) {
            (void) cudaGetLastError();
            if (e_done != nullptr) (void) cudaEventDestroy(e_done);
            if (e_snap != nullptr) (void) cudaEventDestroy(e_snap);
            if (st != nullptr) (void) cudaStreamDestroy(st);
            if (h_buf != nullptr) (void) cudaFreeHost(h_buf);
            if (d_buf != nullptr) (void) cudaFree(d_buf);
            (void) cudaGetLastError();
            fallback_to_sync = true;
            error = "async stage checkpoint: staging allocation failed";
            return false;
        }
        dev = target_dev;
        d_shadow = d_buf;
        h_pinned = h_buf;
        cap_bytes = need_bytes;
        copy_stream = st;
        ev_snap_ready = e_snap;
        ev_d2h_done = e_done;
        return true;
    }
};

AsyncStageCheckpointCapturer::AsyncStageCheckpointCapturer() : impl_(std::make_unique<Impl>()) {}
AsyncStageCheckpointCapturer::~AsyncStageCheckpointCapturer() { release(); }

bool AsyncStageCheckpointCapturer::capture_async(int device, void* compute_stream, const SessionState& ss,
                                                 const ModelGeometry& g, const std::vector<int32_t>& ids,
                                                 std::shared_ptr<AsyncStageCheckpointPart>& out_part,
                                                 bool& fallback_to_sync, std::string& error) {
    fallback_to_sync = false;
    out_part.reset();
    if (ss.gdn_defer) {
        fallback_to_sync = true;
        return false;
    }
    ConversationStateSizes z;
    if (!checkpoint_targets(ss, g, ids.size(), z, error)) return false;

    int target_dev = device;
    if (target_dev < 0) {
        if (cudaGetDevice(&target_dev) != cudaSuccess) {
            error = "async stage checkpoint: cudaGetDevice failed";
            return false;
        }
    }

    const size_t layers = owned_qsa(ss);
    const size_t gdn_bytes = z.gdn;
    const size_t ple_bytes = ss.ple_hist ? z.ple : 0;
    const size_t tail_bytes = layers * z.tail;
    const size_t dead_bytes = layers * z.dead;
    const size_t block_pos_bytes = layers * z.block_pos;
    const size_t small_offset = Impl::align_up(gdn_bytes);
    const size_t small_total = ple_bytes + tail_bytes + dead_bytes + block_pos_bytes;
    const size_t need_bytes = small_offset + Impl::align_up(small_total);

    std::lock_guard<std::mutex> lk(impl_->mu);
    // Finish any prior unmaterialized capture on this stage before reusing d_shadow / h_pinned.
    if (!impl_->flush_pending_locked(error)) return false;

    auto part = std::make_shared<AsyncStageCheckpointPart>();
    part->ckpt.ids = ids;
    part->gdn_bytes = gdn_bytes;
    part->ple_bytes = ple_bytes;
    part->tail_bytes = tail_bytes;
    part->dead_bytes = dead_bytes;
    part->block_pos_bytes = block_pos_bytes;
    part->small_offset = small_offset;

    if (need_bytes == 0) {
        part->materialized = true;
        part->ok = true;
        out_part = std::move(part);
        return true;
    }

    if (!impl_->ensure_resources_locked(target_dev, need_bytes, fallback_to_sync, error)) {
        return false;
    }

    const OnDevice on_dev(target_dev);
    cudaStream_t const cs = static_cast<cudaStream_t>(compute_stream);
    uint8_t* const d_base = static_cast<uint8_t*>(impl_->d_shadow);
    uint8_t* const h_base = static_cast<uint8_t*>(impl_->h_pinned);

    // 1. Non-blocking D2D snapshot on compute stream (captures exact state at `done` before next chunk).
    if (gdn_bytes > 0) {
        if (ss.gdn_bf16_parity != nullptr && ss.gdn_alloc > 0) {
            const int64_t ssm_elems = (int64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
            const int64_t layer_stride = ssm_elems + (int64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
            strata::kernels::gdn_state_bf16_to_f32_copy(
                ss.gdn_state, ss.gdn_bf16_parity, reinterpret_cast<float*>(d_base), ss.gdn_alloc,
                ssm_elems, layer_stride, cs);
            const cudaError_t ke = cudaGetLastError();
            if (ke != cudaSuccess) {
                error = std::string("async stage checkpoint bf16->f32 D2D: ") + cudaGetErrorString(ke);
                return false;
            }
        } else if (gdn_t2_active(ss)) {
            const int64_t ssm_elems = (int64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
            const int64_t layer_stride = ssm_elems + (int64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
            strata::kernels::gdn_state_t2_active_copy(
                ss.gdn_state, ss.gdn_state_alt, ss.gdn_t2_parity, reinterpret_cast<float*>(d_base),
                ss.gdn_alloc, ssm_elems, layer_stride, cs);
            const cudaError_t ke = cudaGetLastError();
            if (ke != cudaSuccess) {
                error = std::string("async stage checkpoint t2 D2D: ") + cudaGetErrorString(ke);
                return false;
            }
        } else {
            const cudaError_t ce = cudaMemcpyAsync(d_base, ss.gdn_state, gdn_bytes, cudaMemcpyDeviceToDevice, cs);
            if (ce != cudaSuccess) {
                error = std::string("async stage checkpoint gdn D2D: ") + cudaGetErrorString(ce);
                return false;
            }
        }
    }

    size_t off = small_offset;
    if (ple_bytes > 0) {
        const cudaError_t ce = cudaMemcpyAsync(d_base + off, ss.ple_hist, ple_bytes, cudaMemcpyDeviceToDevice, cs);
        if (ce != cudaSuccess) {
            error = std::string("async stage checkpoint ple D2D: ") + cudaGetErrorString(ce);
            return false;
        }
        off += ple_bytes;
    }
    for (size_t j = 0; j < layers; ++j) {
        const auto& st = owned(ss, j);
        if (z.tail > 0) {
            const cudaError_t ce = cudaMemcpyAsync(d_base + off, st.idx_tail, z.tail, cudaMemcpyDeviceToDevice, cs);
            if (ce != cudaSuccess) {
                error = std::string("async stage checkpoint idx_tail D2D: ") + cudaGetErrorString(ce);
                return false;
            }
            off += z.tail;
        }
    }
    for (size_t j = 0; j < layers; ++j) {
        const auto& st = owned(ss, j);
        if (z.dead > 0) {
            const cudaError_t ce = cudaMemcpyAsync(d_base + off, st.idx_dead, z.dead, cudaMemcpyDeviceToDevice, cs);
            if (ce != cudaSuccess) {
                error = std::string("async stage checkpoint idx_dead D2D: ") + cudaGetErrorString(ce);
                return false;
            }
            off += z.dead;
        }
    }
    for (size_t j = 0; j < layers; ++j) {
        const auto& st = owned(ss, j);
        if (z.block_pos > 0) {
            const cudaError_t ce = cudaMemcpyAsync(d_base + off, st.idx_block_pos, z.block_pos, cudaMemcpyDeviceToDevice, cs);
            if (ce != cudaSuccess) {
                error = std::string("async stage checkpoint idx_block_pos D2D: ") + cudaGetErrorString(ce);
                return false;
            }
            off += z.block_pos;
        }
    }

    // 2. Record snapshot-ready event on compute stream and chain low-priority copy stream (zero host sync).
    cudaError_t ce = cudaEventRecord(impl_->ev_snap_ready, cs);
    if (ce == cudaSuccess) ce = cudaStreamWaitEvent(impl_->copy_stream, impl_->ev_snap_ready, 0);

    // 3. Stream GDN D2H in <= 4 MiB slices so PP4 handoff DMAs on shared X570 Gen4 x4 are never starved.
    for (size_t o = 0; ce == cudaSuccess && o < gdn_bytes; o += Impl::kSliceBytes) {
        const size_t k = std::min(Impl::kSliceBytes, gdn_bytes - o);
        ce = cudaMemcpyAsync(h_base + o, d_base + o, k, cudaMemcpyDeviceToHost, impl_->copy_stream);
    }
    if (ce == cudaSuccess && small_total > 0) {
        ce = cudaMemcpyAsync(h_base + small_offset, d_base + small_offset, small_total,
                             cudaMemcpyDeviceToHost, impl_->copy_stream);
    }
    if (ce == cudaSuccess) ce = cudaEventRecord(impl_->ev_d2h_done, impl_->copy_stream);
    if (ce != cudaSuccess) {
        (void) cudaStreamSynchronize(impl_->copy_stream);
        (void) cudaGetLastError();
        error = std::string("async stage checkpoint D2H enqueue: ") + cudaGetErrorString(ce);
        return false;
    }

    impl_->in_flight = true;
    impl_->pending_part = part;
    out_part = std::move(part);
    return true;
}

bool AsyncStageCheckpointCapturer::wait_snapshot_ready(std::string& error) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (!impl_->in_flight || impl_->dev < 0 || impl_->ev_snap_ready == nullptr) return true;
    const OnDevice on_dev(impl_->dev);
    const cudaError_t ce = cudaEventSynchronize(impl_->ev_snap_ready);
    if (ce != cudaSuccess) {
        error = std::string("async stage checkpoint snapshot wait: ") + cudaGetErrorString(ce);
        return false;
    }
    return true;
}

bool AsyncStageCheckpointCapturer::materialize(const std::shared_ptr<AsyncStageCheckpointPart>& part,
                                               std::string& error) {
    if (!part) return false;
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (part->materialized) {
        if (!part->ok && error.empty()) error = "async stage checkpoint failed earlier";
        return part->ok;
    }
    if (impl_->pending_part == part) {
        return impl_->flush_pending_locked(error);
    }
    error = "async stage checkpoint part was discarded before materialize";
    return false;
}

void AsyncStageCheckpointCapturer::drain_and_discard() {
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (impl_->dev >= 0 && impl_->in_flight && impl_->ev_d2h_done != nullptr) {
        const OnDevice on_dev(impl_->dev);
        (void) cudaEventSynchronize(impl_->ev_d2h_done);
        (void) cudaGetLastError();
    }
    impl_->in_flight = false;
    impl_->pending_part.reset();
}

void AsyncStageCheckpointCapturer::discard_if_pending(const std::shared_ptr<AsyncStageCheckpointPart>& part) {
    if (!part) return;
    std::lock_guard<std::mutex> lk(impl_->mu);
    if (impl_->pending_part != part) return;
    if (impl_->dev >= 0 && impl_->in_flight && impl_->ev_d2h_done != nullptr) {
        const OnDevice on_dev(impl_->dev);
        (void) cudaEventSynchronize(impl_->ev_d2h_done);
        (void) cudaGetLastError();
    }
    impl_->in_flight = false;
    impl_->pending_part.reset();
    part->materialized = true;
    part->ok = false;
}

void AsyncStageCheckpointCapturer::set_min_free_vram_bytes(size_t bytes) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->min_free_vram_bytes = std::max(Impl::kMinFreeVramBytes, bytes);
}

bool AsyncStageCheckpointCapturer::has_pending() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->in_flight || impl_->pending_part != nullptr;
}

bool AsyncStageCheckpointCapturer::is_allocated() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->d_shadow != nullptr || impl_->h_pinned != nullptr;
}

size_t AsyncStageCheckpointCapturer::allocated_bytes() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->cap_bytes;
}

void AsyncStageCheckpointCapturer::release() {
    if (!impl_) return;
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->free_resources_locked();
}
#endif

} // namespace strata::core
