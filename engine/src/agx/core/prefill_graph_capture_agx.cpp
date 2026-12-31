// src/agx/core/prefill_graph_capture_agx.cpp - Opt-in Fixed Micro-Chunk Prefill CUDA Graph Cache.
//
// Implements:
//   - Canonical key normalization & fail-closed eligibility gate.
//   - Real CUDA runtime GraphBackendOps with ScopedCaptureRelaxed & Anti-Xid synced destruction.
//   - LRU fixed-shape graph cache (`PrefillGraphCache`) with warmup-first capture, LoRA epoch
//     invalidation, sticky capture-error circuit breaker, and deferred Anti-Xid teardown queue.
//   - Per-stage owner (`PrefillGraphStageState`) bridged from PrefillExt.

#include "strata/agx/prefill_graph_capture.hpp"

#include "strata/agx/cuda_capture_guard.hpp"
#include "strata/agx/env_prefill.hpp"
#include "strata/core/on_device.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::agx {
namespace {

bool env_flag_nonempty(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
}

/// Process-lifetime check for diagnostic / sync-debugging env vars that insert host syncs or
/// D2H copies inside `Prefill::run_impl` or `moe_fused_iq.cu`. Any active debug flag forces
/// fail-closed eager execution.
bool pf_graph_debug_env_active() noexcept {
    static const bool active = []() noexcept {
        return env_flag_nonempty("STRATA_DBG_NAN") ||
               env_flag_nonempty("STRATA_DBG_FEAT") ||
               env_flag_nonempty("STRATA_DBG_ROUTE_OVERRIDE") ||
               env_flag_nonempty("STRATA_HC_UPMIX_CHECK") ||
               env_flag_nonempty("STRATA_CVEC_FUSE_CHECK") ||
               env_flag_nonempty("STRATA_QSA_DUMP") ||
               env_flag_nonempty("STRATA_SEL_OVERLAP") ||
               env_flag_nonempty("STRATA_IDX_FP16_CHECK") ||
               env_flag_nonempty("STRATA_PF_SYNC_DEBUG") ||
               env_flag_nonempty("STRATA_SELECT_TWO_PASS_CHECK") ||
               env_flag_nonempty("STRATA_DEQUANT_SIDE");
    }();
    return active;
}

// ---- Default CUDA Runtime Backend Ops ----

bool cuda_is_stream_capturing_op(void* /*ctx*/, void* stream) noexcept {
    if (stream == nullptr) return false;
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    const cudaError_t e = cudaStreamIsCapturing(static_cast<cudaStream_t>(stream), &st);
    if (e != cudaSuccess) {
        (void) cudaGetLastError();
        return true;  // fail closed on query error so capture/destroy guards never fire unsafely
    }
    return st != cudaStreamCaptureStatusNone;
}

bool cuda_begin_capture_op(void* /*ctx*/, int device, void* stream, std::string& err) noexcept {
    if (stream == nullptr) {
        err = "prefill_graph: null CUDA stream";
        return false;
    }
    const strata::core::OnDevice on(device);
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (cuda_is_stream_capturing_op(nullptr, stream)) {
        err = "prefill_graph: stream is already capturing";
        return false;
    }
    (void) cudaGetLastError();
    const cudaError_t e = cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal);
    if (e != cudaSuccess) {
        err = std::string("prefill_graph: cudaStreamBeginCapture failed: ") + cudaGetErrorString(e);
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

void cuda_abort_capture_op(void* /*ctx*/, int device, void* stream) noexcept {
    if (stream == nullptr) return;
    int probe_dev = -1;
    const cudaError_t probe = cudaGetDevice(&probe_dev);
    if (probe == cudaErrorCudartUnloading || probe == cudaErrorInitializationError) return;
    const strata::core::OnDevice on(device);
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cs, &st) == cudaSuccess && st != cudaStreamCaptureStatusNone) {
        cudaGraph_t junk = nullptr;
        (void) cudaStreamEndCapture(cs, &junk);
        if (junk != nullptr) (void) cudaGraphDestroy(junk);
    }
    (void) cudaGetLastError();
}

bool cuda_end_and_instantiate_op(
    void* /*ctx*/,
    int device,
    void* stream,
    void** out_exec,
    size_t* out_nodes,
    std::string& err) noexcept {
    if (out_exec != nullptr) *out_exec = nullptr;
    if (out_nodes != nullptr) *out_nodes = 0;
    if (stream == nullptr || out_exec == nullptr) {
        err = "prefill_graph: invalid end_and_instantiate args";
        return false;
    }
    const strata::core::OnDevice on(device);
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);

    // Clear/inspect any async kernel error accumulated inside capture before ending capture.
    const cudaError_t body_err = cudaGetLastError();
    cudaGraph_t graph = nullptr;
    const cudaError_t end_err = cudaStreamEndCapture(cs, &graph);
    if (body_err != cudaSuccess) {
        if (graph != nullptr) (void) cudaGraphDestroy(graph);
        err = std::string("prefill_graph: capture body error: ") + cudaGetErrorString(body_err);
        (void) cudaGetLastError();
        return false;
    }
    if (end_err != cudaSuccess || graph == nullptr) {
        if (graph != nullptr) (void) cudaGraphDestroy(graph);
        err = std::string("prefill_graph: cudaStreamEndCapture failed: ") + cudaGetErrorString(end_err);
        (void) cudaGetLastError();
        return false;
    }

    size_t nodes = 0;
    const cudaError_t n_err = cudaGraphGetNodes(graph, nullptr, &nodes);
    if (n_err != cudaSuccess || nodes == 0) {
        (void) cudaGraphDestroy(graph);
        err = (n_err != cudaSuccess)
                  ? (std::string("prefill_graph: cudaGraphGetNodes failed: ") + cudaGetErrorString(n_err))
                  : "prefill_graph: captured graph has 0 nodes";
        (void) cudaGetLastError();
        return false;
    }

    cudaGraphExec_t exec = nullptr;
    const cudaError_t inst_err = cudaGraphInstantiate(&exec, graph, 0);
    (void) cudaGraphDestroy(graph);
    if (inst_err != cudaSuccess || exec == nullptr) {
        err = std::string("prefill_graph: cudaGraphInstantiate failed: ") + cudaGetErrorString(inst_err);
        (void) cudaGetLastError();
        return false;
    }

    // Pre-upload executable onto the device stream (non-fatal if driver defers upload to launch).
    if (cudaGraphUpload(exec, cs) != cudaSuccess) {
        (void) cudaGetLastError();
    }

    *out_exec = static_cast<void*>(exec);
    if (out_nodes != nullptr) *out_nodes = nodes;
    return true;
}

bool cuda_launch_exec_op(void* /*ctx*/, int device, void* exec, void* stream, std::string& err) noexcept {
    if (exec == nullptr || stream == nullptr) {
        err = "prefill_graph: null exec or stream on launch";
        return false;
    }
    const strata::core::OnDevice on(device);
    const cudaError_t e = cudaGraphLaunch(static_cast<cudaGraphExec_t>(exec), static_cast<cudaStream_t>(stream));
    if (e != cudaSuccess) {
        err = std::string("prefill_graph: cudaGraphLaunch failed: ") + cudaGetErrorString(e);
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

void cuda_sync_and_destroy_exec_op(void* /*ctx*/, int device, void* stream, void* exec) noexcept {
    if (exec == nullptr) return;
    int probe_dev = -1;
    const cudaError_t probe = cudaGetDevice(&probe_dev);
    if (probe == cudaErrorCudartUnloading || probe == cudaErrorInitializationError) return;
    const strata::core::OnDevice on(device);
    // Anti-Xid invariant: NEVER call cudaGraphExecDestroy while stream capture is active or
    // while prior launches referencing `exec` may still be executing on GPU.
    if (stream != nullptr) {
        const cudaStream_t cs = static_cast<cudaStream_t>(stream);
        if (cuda_is_stream_capturing_op(nullptr, stream)) {
            return;
        }
        (void) cudaStreamSynchronize(cs);
    } else {
        (void) cudaDeviceSynchronize();
    }
    (void) cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(exec));
    (void) cudaGetLastError();
}

bool cuda_query_vram_usage_op(
    void* /*ctx*/,
    int device,
    size_t* graph_used_bytes,
    size_t* free_vram_bytes) noexcept {
    if (graph_used_bytes == nullptr || free_vram_bytes == nullptr) return false;
    *graph_used_bytes = 0;
    *free_vram_bytes = 0;
    const strata::core::OnDevice on(device);
    size_t used = 0;
    const cudaError_t ge = cudaDeviceGetGraphMemAttribute(device, cudaGraphMemAttrUsedMemCurrent, &used);
    size_t free_b = 0, total_b = 0;
    const cudaError_t me = cudaMemGetInfo(&free_b, &total_b);
    if (ge != cudaSuccess || me != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    *graph_used_bytes = used;
    *free_vram_bytes = free_b;
    return true;
}

void cuda_trim_graph_mem_op(void* /*ctx*/, int device) noexcept {
    const strata::core::OnDevice on(device);
    (void) cudaDeviceGraphMemTrim(device);
    (void) cudaGetLastError();
}

}  // namespace

// =================================================================================================
// Canonicalization, Fingerprinting, and Eligibility Gate
// =================================================================================================

bool canonicalize_prefill_graph_key(
    const PrefillGraphKey& raw,
    bool lora_loaded,
    PrefillGraphKey& out) noexcept {
    if (raw.stage_id < 0) return false;
    if (!is_prefill_graph_eligible_t(raw.chunk_T)) return false;
    if (raw.kv_mode < 0 || raw.kv_mode > 2) return false;

    out.stage_id    = raw.stage_id;
    out.chunk_T     = raw.chunk_T;
    out.kv_mode     = raw.kv_mode;
    out.lora_epoch  = lora_loaded ? raw.lora_epoch : 0ull;
    out.has_handoff = raw.has_handoff ? true : false;
    out.segment_id  = raw.segment_id;
    out.arena_fp    = raw.arena_fp;
    return true;
}

uint64_t prefill_graph_compute_arena_fp(
    const void* r_ptr,
    const void* gdn_state_ptr,
    const void* kv_block_table_ptr,
    const void* desc_ptr) noexcept {
    uint64_t h = 14695981039346656037ull;
    auto fold = [&](const void* p) noexcept {
        uint64_t v = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p));
        for (int i = 0; i < 8; ++i) {
            h ^= (v & 0xFFu);
            h *= 1099511628211ull;
            v >>= 8u;
        }
    };
    fold(r_ptr);
    fold(gdn_state_ptr);
    fold(kv_block_table_ptr);
    fold(desc_ptr);
    return h;
}

const char* prefill_graph_eligibility_name(PrefillGraphEligibility status) noexcept {
    switch (status) {
        case PrefillGraphEligibility::kEligible:               return "eligible";
        case PrefillGraphEligibility::kDisabled:               return "disabled";
        case PrefillGraphEligibility::kInvalidStage:           return "invalid_stage";
        case PrefillGraphEligibility::kUnsupportedShape:       return "unsupported_shape";
        case PrefillGraphEligibility::kUnsupportedKvMode:      return "unsupported_kv_mode";
        case PrefillGraphEligibility::kActiveLoraSwap:         return "active_lora_swap";
        case PrefillGraphEligibility::kLoraRuntimeDelta:       return "lora_runtime_delta";
        case PrefillGraphEligibility::kDynamicMoeRoute:        return "dynamic_moe_route";
        case PrefillGraphEligibility::kQsaPositionBaked:       return "qsa_position_baked";
        case PrefillGraphEligibility::kPleHostSync:            return "ple_host_sync";
        case PrefillGraphEligibility::kUnsupportedFeature:     return "unsupported_feature";
        case PrefillGraphEligibility::kCaptureErrorFallback:   return "capture_error_fallback";
        case PrefillGraphEligibility::kStreamAlreadyCapturing: return "stream_already_capturing";
        case PrefillGraphEligibility::kVramBudgetExceeded:     return "vram_budget_exceeded";
    }
    return "unknown";
}

PrefillGraphEligibility check_prefill_graph_eligibility(
    const PrefillGraphEligibilityInput& in) noexcept {
    if (!in.enabled) return PrefillGraphEligibility::kDisabled;
    if (in.stage_id < 0) return PrefillGraphEligibility::kInvalidStage;
    if (!is_prefill_graph_eligible_t(in.chunk_T)) return PrefillGraphEligibility::kUnsupportedShape;
    if (in.kv_mode < 0 || in.kv_mode > 2) return PrefillGraphEligibility::kUnsupportedKvMode;
    if (in.lora_swap_active) return PrefillGraphEligibility::kActiveLoraSwap;
    if (in.lora_needs_runtime_delta) return PrefillGraphEligibility::kLoraRuntimeDelta;
    if (in.has_ple_block) return PrefillGraphEligibility::kPleHostSync;
    if (in.has_qsa_pos_baked_ops) return PrefillGraphEligibility::kQsaPositionBaked;
    if (in.has_dynamic_moe) return PrefillGraphEligibility::kDynamicMoeRoute;
    if (in.has_unsupported_feature) return PrefillGraphEligibility::kUnsupportedFeature;
    if (in.stream_capturing) return PrefillGraphEligibility::kStreamAlreadyCapturing;
    if (in.capture_blacklisted) return PrefillGraphEligibility::kCaptureErrorFallback;
    return PrefillGraphEligibility::kEligible;
}

PrefillGraphBackendOps cuda_prefill_graph_backend_ops() noexcept {
    PrefillGraphBackendOps ops{};
    ops.ctx                   = nullptr;
    ops.is_stream_capturing   = &cuda_is_stream_capturing_op;
    ops.begin_capture         = &cuda_begin_capture_op;
    ops.end_and_instantiate   = &cuda_end_and_instantiate_op;
    ops.abort_capture         = &cuda_abort_capture_op;
    ops.launch_exec           = &cuda_launch_exec_op;
    ops.sync_and_destroy_exec = &cuda_sync_and_destroy_exec_op;
    ops.query_vram_usage      = &cuda_query_vram_usage_op;
    ops.trim_graph_mem        = &cuda_trim_graph_mem_op;
    return ops;
}

// =================================================================================================
// PrefillGraphCache Implementation
// =================================================================================================

PrefillGraphCache::PrefillGraphCache(
    int device,
    PrefillGraphCacheConfig cfg,
    PrefillGraphBackendOps backend) noexcept
    : device_(device), cfg_(cfg), backend_(backend) {
    if (cfg_.max_entries == 0) cfg_.max_entries = 1;
}

PrefillGraphCache::~PrefillGraphCache() {
    (void) invalidate_all(nullptr);
}

bool PrefillGraphCache::contains(const PrefillGraphKey& key) const noexcept {
    return index_.find(key) != index_.end();
}

std::vector<PrefillGraphKey> PrefillGraphCache::lru_keys_snapshot() const {
    std::vector<PrefillGraphKey> out;
    out.reserve(lru_.size());
    for (const auto& e : lru_) out.push_back(e.key);
    return out;
}

void PrefillGraphCache::destroy_exec_anti_xid(void* exec, void* stream) noexcept {
    if (exec == nullptr) return;
    if (backend_.is_stream_capturing != nullptr && stream != nullptr &&
        backend_.is_stream_capturing(backend_.ctx, stream)) {
        // Anti-Xid rule: never call cudaGraphExecDestroy during active capture; defer until safe.
        deferred_destroy_.push_back(exec);
        ++stats_.deferred_destroys;
        return;
    }
    if (backend_.sync_and_destroy_exec != nullptr) {
        backend_.sync_and_destroy_exec(backend_.ctx, device_, stream, exec);
    }
}

size_t PrefillGraphCache::drain_deferred_destroys(void* stream) noexcept {
    if (deferred_destroy_.empty()) return 0;
    if (backend_.is_stream_capturing != nullptr && stream != nullptr &&
        backend_.is_stream_capturing(backend_.ctx, stream)) {
        return 0;
    }
    const size_t n = deferred_destroy_.size();
    for (void* exec : deferred_destroy_) {
        if (exec != nullptr && backend_.sync_and_destroy_exec != nullptr) {
            backend_.sync_and_destroy_exec(backend_.ctx, device_, stream, exec);
        }
    }
    deferred_destroy_.clear();
    return n;
}

void PrefillGraphCache::evict_lru_one(void* stream) noexcept {
    if (lru_.empty()) return;
    Entry victim = lru_.back();
    index_.erase(victim.key);
    warmup_counts_.erase(victim.key);
    lru_.pop_back();
    ++stats_.evictions;
    if (cfg_.trace) {
        std::fprintf(stderr,
                     "strata-agx prefill-graph: LRU evict stage=%d T=%d kv=%d lora_ep=%llu seg=0x%x\n",
                     victim.key.stage_id, victim.key.chunk_T, victim.key.kv_mode,
                     static_cast<unsigned long long>(victim.key.lora_epoch), victim.key.segment_id);
    }
    destroy_exec_anti_xid(victim.exec, stream);
    maybe_trim_graph_mem(stream);
}

void PrefillGraphCache::maybe_trim_graph_mem(void* stream) noexcept {
    if (backend_.trim_graph_mem == nullptr) return;
    if (backend_.is_stream_capturing != nullptr && stream != nullptr &&
        backend_.is_stream_capturing(backend_.ctx, stream)) {
        return;
    }
    backend_.trim_graph_mem(backend_.ctx, device_);
    ++stats_.pool_trims;
}

bool PrefillGraphCache::ensure_vram_budget_for_capture(void* stream) noexcept {
    if (backend_.query_vram_usage == nullptr) return true;
    size_t graph_used = 0, free_vram = 0;
    if (!backend_.query_vram_usage(backend_.ctx, device_, &graph_used, &free_vram)) {
        return true;
    }
    if (graph_used > stats_.peak_graph_pool_bytes) {
        stats_.peak_graph_pool_bytes = graph_used;
    }
    const bool over_pool = (cfg_.max_graph_pool_bytes > 0) && (graph_used >= cfg_.max_graph_pool_bytes);
    const bool under_free = (cfg_.min_free_vram_bytes > 0) && (free_vram < cfg_.min_free_vram_bytes);
    if (!over_pool && !under_free) return true;

    // Evict LRU entries (outside capture) and trim CUDA graph mempool until within budget.
    while (!lru_.empty()) {
        evict_lru_one(stream);
        if (!backend_.query_vram_usage(backend_.ctx, device_, &graph_used, &free_vram)) break;
        const bool still_over = (cfg_.max_graph_pool_bytes > 0) && (graph_used >= cfg_.max_graph_pool_bytes);
        const bool still_low  = (cfg_.min_free_vram_bytes > 0) && (free_vram < cfg_.min_free_vram_bytes);
        if (!still_over && !still_low) return true;
    }
    ++stats_.vram_budget_skips;
    if (cfg_.trace) {
        std::fprintf(stderr,
                     "strata-agx prefill-graph: VRAM guard fail-closed eager "
                     "(graph_used=%.1f MiB / cap=%.1f MiB, free=%.1f MiB / floor=%.1f MiB)\n",
                     static_cast<double>(graph_used) / (1024.0 * 1024.0),
                     static_cast<double>(cfg_.max_graph_pool_bytes) / (1024.0 * 1024.0),
                     static_cast<double>(free_vram) / (1024.0 * 1024.0),
                     static_cast<double>(cfg_.min_free_vram_bytes) / (1024.0 * 1024.0));
    }
    return false;
}

size_t PrefillGraphCache::invalidate_if_epoch_changed(uint64_t current_lora_epoch, void* stream) noexcept {
    if (!has_active_lora_epoch_) {
        active_lora_epoch_ = current_lora_epoch;
        has_active_lora_epoch_ = true;
        return 0;
    }
    if (current_lora_epoch == active_lora_epoch_) return 0;

    const uint64_t old_ep = active_lora_epoch_;
    active_lora_epoch_ = current_lora_epoch;

    size_t purged = 0;
    for (auto it = lru_.begin(); it != lru_.end(); ) {
        if (it->key.lora_epoch != current_lora_epoch) {
            void* exec = it->exec;
            index_.erase(it->key);
            warmup_counts_.erase(it->key);
            blacklist_.erase(it->key);
            it = lru_.erase(it);
            destroy_exec_anti_xid(exec, stream);
            ++purged;
        } else {
            ++it;
        }
    }
    // Also prune stale-epoch warmup/blacklist entries that had not yet materialized into lru_.
    for (auto it = warmup_counts_.begin(); it != warmup_counts_.end(); ) {
        if (it->first.lora_epoch != current_lora_epoch) it = warmup_counts_.erase(it);
        else ++it;
    }
    for (auto it = blacklist_.begin(); it != blacklist_.end(); ) {
        if (it->lora_epoch != current_lora_epoch) it = blacklist_.erase(it);
        else ++it;
    }
    stats_.epoch_invalidations += purged;
    if (cfg_.trace && purged > 0) {
        std::fprintf(stderr,
                     "strata-agx prefill-graph: LoRA epoch %llu -> %llu invalidated %zu graphs\n",
                     static_cast<unsigned long long>(old_ep),
                     static_cast<unsigned long long>(current_lora_epoch), purged);
    }
    return purged;
}

size_t PrefillGraphCache::invalidate_all(void* stream) noexcept {
    const size_t purged = lru_.size();
    for (auto& e : lru_) {
        destroy_exec_anti_xid(e.exec, stream);
    }
    lru_.clear();
    index_.clear();
    warmup_counts_.clear();
    blacklist_.clear();
    max_seen_chunk_t_ = 0;
    (void) drain_deferred_destroys(stream);
    if (purged > 0) maybe_trim_graph_mem(stream);
    return purged;
}

size_t PrefillGraphCache::invalidate_session_dependent(void* stream) noexcept {
    size_t purged = 0;
    for (auto it = lru_.begin(); it != lru_.end(); ) {
        if (is_prefill_segment_session_dependent(it->key.segment_id)) {
            void* exec = it->exec;
            index_.erase(it->key);
            warmup_counts_.erase(it->key);
            blacklist_.erase(it->key);
            it = lru_.erase(it);
            destroy_exec_anti_xid(exec, stream);
            ++purged;
        } else {
            ++it;
        }
    }
    for (auto it = warmup_counts_.begin(); it != warmup_counts_.end(); ) {
        if (is_prefill_segment_session_dependent(it->first.segment_id)) it = warmup_counts_.erase(it);
        else ++it;
    }
    for (auto it = blacklist_.begin(); it != blacklist_.end(); ) {
        if (is_prefill_segment_session_dependent(it->segment_id)) it = blacklist_.erase(it);
        else ++it;
    }
    stats_.session_invalidations += purged;
    if (purged > 0) maybe_trim_graph_mem(stream);
    return purged;
}

size_t PrefillGraphCache::invalidate_smaller_chunks(int32_t new_chunk_T, void* stream) noexcept {
    if (new_chunk_T <= max_seen_chunk_t_) return 0;
    max_seen_chunk_t_ = new_chunk_T;
    size_t purged = 0;
    for (auto it = lru_.begin(); it != lru_.end(); ) {
        if (it->key.chunk_T < new_chunk_T) {
            void* exec = it->exec;
            index_.erase(it->key);
            warmup_counts_.erase(it->key);
            blacklist_.erase(it->key);
            it = lru_.erase(it);
            destroy_exec_anti_xid(exec, stream);
            ++purged;
        } else {
            ++it;
        }
    }
    for (auto it = warmup_counts_.begin(); it != warmup_counts_.end(); ) {
        if (it->first.chunk_T < new_chunk_T) it = warmup_counts_.erase(it);
        else ++it;
    }
    for (auto it = blacklist_.begin(); it != blacklist_.end(); ) {
        if (it->chunk_T < new_chunk_T) it = blacklist_.erase(it);
        else ++it;
    }
    stats_.growth_invalidations += purged;
    if (purged > 0) maybe_trim_graph_mem(stream);
    return purged;
}

bool PrefillGraphCache::execute_or_capture(
    const PrefillGraphKey& raw_key,
    bool lora_loaded,
    const PrefillGraphEligibilityInput& elig_in,
    void* stream,
    const std::function<bool()>& body,
    uint32_t& segment_flags,
    bool& was_replayed,
    std::string& err) noexcept {
    was_replayed = false;

    // Fast path when disabled (default=0): zero bookkeeping, zero side effects.
    if (!elig_in.enabled) {
        return body();
    }

    (void) drain_deferred_destroys(stream);

    // Canonicalize first so LoRA epoch invalidation observes the normalized epoch.
    PrefillGraphKey key{};
    const bool key_valid = canonicalize_prefill_graph_key(raw_key, lora_loaded, key);
    if (key_valid) {
        (void) invalidate_if_epoch_changed(key.lora_epoch, stream);
        // Anti-UAF guard: if a larger canonical chunk_T enters (e.g. 512 -> 1024 -> 2048),
        // invalidate smaller-T cached graphs before grow-on-demand scratch reallocations can
        // orphan pointers baked into earlier execs.
        if (key.chunk_T > max_seen_chunk_t_) {
            (void) invalidate_smaller_chunks(key.chunk_T, stream);
        }
    }

    PrefillGraphEligibilityInput eff_in = elig_in;
    if (backend_.is_stream_capturing != nullptr && stream != nullptr &&
        backend_.is_stream_capturing(backend_.ctx, stream)) {
        eff_in.stream_capturing = true;
    }
    if (key_valid && blacklist_.find(key) != blacklist_.end()) {
        eff_in.capture_blacklisted = true;
    }

    const PrefillGraphEligibility elig = check_prefill_graph_eligibility(eff_in);
    if (elig != PrefillGraphEligibility::kEligible || !key_valid) {
        ++stats_.eager_fallbacks;
        return body();
    }

    // 1. Cache Hit -> promote to MRU, restore captured flags, and replay via cudaGraphLaunch.
    if (auto it = index_.find(key); it != index_.end()) {
        lru_.splice(lru_.begin(), lru_, it->second);
        const Entry& hit = lru_.front();
        ++stats_.hits;
        segment_flags = hit.captured_flags;
        was_replayed = true;
        if (backend_.launch_exec == nullptr) {
            err = "prefill_graph: missing launch_exec backend";
            return false;
        }
        return backend_.launch_exec(backend_.ctx, device_, hit.exec, stream, err);
    }

    // 2. Cache Miss -> warmup-first eager pass before attempting graph capture.
    ++stats_.misses;
    uint32_t& warm = warmup_counts_[key];
    if (warm < cfg_.warmup_hits_before_capture) {
        ++warm;
        ++stats_.warmups;
        return body();
    }

    // 3. Attempt CUDA Graph Capture + Instantiate + Replay (with fail-closed eager fallback).
    if (backend_.begin_capture == nullptr || backend_.end_and_instantiate == nullptr ||
        backend_.launch_exec == nullptr) {
        blacklist_.insert(key);
        ++stats_.capture_failures;
        ++stats_.eager_fallbacks;
        return body();
    }

    // Hard VRAM ceiling & free-VRAM safety floor guard strictly before capture.
    if (!ensure_vram_budget_for_capture(stream)) {
        ++stats_.eager_fallbacks;
        return body();
    }

    std::string cap_err;
    if (!backend_.begin_capture(backend_.ctx, device_, stream, cap_err)) {
        blacklist_.insert(key);
        ++stats_.capture_failures;
        ++stats_.eager_fallbacks;
        if (cfg_.trace) {
            std::fprintf(stderr, "strata-agx prefill-graph: begin_capture fallback (%s)\n", cap_err.c_str());
        }
        return body();
    }

    bool body_ok = false;
    {
        // Guard metadata queries (cudaFuncSetAttribute/cudaDeviceCanAccessPeer) inside ThreadLocal capture.
        const ScopedCaptureRelaxed relax_guard;
        body_ok = body();
    }
    if (!body_ok) {
        if (backend_.abort_capture != nullptr) {
            backend_.abort_capture(backend_.ctx, device_, stream);
        }
        // Body returned a real engine error (not a capture-API failure); propagate `err` untouched.
        return false;
    }

    void* exec = nullptr;
    size_t node_count = 0;
    if (!backend_.end_and_instantiate(backend_.ctx, device_, stream, &exec, &node_count, cap_err) ||
        exec == nullptr || node_count == 0) {
        if (exec != nullptr) {
            destroy_exec_anti_xid(exec, stream);
        }
        blacklist_.insert(key);
        ++stats_.capture_failures;
        ++stats_.eager_fallbacks;
        if (cfg_.trace) {
            std::fprintf(stderr,
                         "strata-agx prefill-graph: capture failed for stage=%d T=%d seg=0x%x (%s) -> eager fallback\n",
                         key.stage_id, key.chunk_T, key.segment_id, cap_err.c_str());
        }
        // During CUDA stream capture, kernels were only recorded (not executed on GPU), so
        // executing `body()` eagerly now runs the segment exactly once cleanly.
        return body();
    }

    // Evict LRU tail strictly outside capture (capture already ended above).
    while (lru_.size() >= cfg_.max_entries) {
        evict_lru_one(stream);
    }

    Entry entry{};
    entry.key            = key;
    entry.exec           = exec;
    entry.node_count     = node_count;
    entry.captured_flags = segment_flags;
    lru_.push_front(entry);
    index_[key] = lru_.begin();
    ++stats_.captures;

    if (cfg_.trace) {
        std::fprintf(stderr,
                     "strata-agx prefill-graph: captured stage=%d T=%d kv=%d lora_ep=%llu handoff=%d seg=0x%x nodes=%zu (cache %zu/%zu)\n",
                     key.stage_id, key.chunk_T, key.kv_mode,
                     static_cast<unsigned long long>(key.lora_epoch),
                     key.has_handoff ? 1 : 0, key.segment_id, node_count, lru_.size(), cfg_.max_entries);
    }

    // Launch the freshly instantiated graph so the captured work executes on `stream`.
    if (backend_.query_vram_usage != nullptr) {
        size_t post_used = 0, post_free = 0;
        if (backend_.query_vram_usage(backend_.ctx, device_, &post_used, &post_free) &&
            post_used > stats_.peak_graph_pool_bytes) {
            stats_.peak_graph_pool_bytes = post_used;
        }
    }
    return backend_.launch_exec(backend_.ctx, device_, exec, stream, err);
}

// =================================================================================================
// 40-Layer Qwen4 Segment Plan & Launch-Reduction Calculator
// =================================================================================================

PrefillSegmentPlanSummary prefill_graph_plan_40l_segments(
    int64_t chunk_T,
    bool all_moe_resident) noexcept {
    PrefillSegmentPlanSummary s{};
    // Qwen4-35B-A3B (q4_lite): 40 layers = 30 GDN + 10 QSA, 40 MoE halves, 1 PLE block (layer 1).
    constexpr int32_t kGdnLayers = 30;
    constexpr int32_t kQsaLayers = 10;
    constexpr int32_t kMoeLayers = 40;
    // Representative steady-state kernel launches per sub-block:
    //   GDN block (qkv, z, a, b, gates/conv/rec, ssm_out) ~ 12 launches
    //   QSA fixed projs (k, v, q, idx_k, idx_q)           ~  7 launches
    //   QSA p0-baked core (rope, kv, idx, sel, attn, o)   ~ 15 launches
    //   MoE shared expert (sg, sgate, sup, swiglu, sdown) ~  8 launches
    //   MoE routed (fused GPU-grouped vs dynamic host)    ~ 10 launches
    //   HC-read + router + HC-write across 80 halves      ~ 480 launches (6/half)
    //   PLE block at layer 1                              ~ 10 launches
    s.baseline_launches_est =
        kGdnLayers * 12 + kQsaLayers * (7 + 15) + kMoeLayers * (8 + 10) + 480 + 10;  // 1790 launches

    s.chunk_eligible = is_prefill_graph_eligible_t(chunk_T);
    s.eager_ple_segs = 1;
    s.eager_qsa_core_segs = kQsaLayers;

    if (!s.chunk_eligible) {
        s.eager_dynamic_moe_segs = kMoeLayers;
        s.graphed_launches_est = s.baseline_launches_est;
        return s;
    }

    s.captured_gdn_segs      = kGdnLayers;
    s.captured_qsa_proj_segs = kQsaLayers;
    s.captured_moe_sh_segs   = kMoeLayers;

    const bool resident_fused_eligible = all_moe_resident && (chunk_T >= 1024);
    if (resident_fused_eligible) {
        s.captured_moe_fused_segs = kMoeLayers;
        s.eager_dynamic_moe_segs  = 0;
    } else {
        s.captured_moe_fused_segs = 0;
        s.eager_dynamic_moe_segs  = kMoeLayers;
    }

    const int32_t captured_replaced =
        s.captured_gdn_segs * (12 - 1) +
        s.captured_qsa_proj_segs * (7 - 1) +
        s.captured_moe_sh_segs * (8 - 1) +
        s.captured_moe_fused_segs * (10 - 1);
    // +1 launch for <5 us PrefillChunkDesc device update kernel at chunk entry.
    s.graphed_launches_est = s.baseline_launches_est - captured_replaced + 1;
    return s;
}

// =================================================================================================
// Per-Stage Runtime State Owner (Attached to PrefillExt)
// =================================================================================================

struct PrefillGraphStageState {
    int device = 0;
    PrefillGraphCache cache;
    PrefillChunkDesc* d_desc = nullptr;
    uint64_t desc_seq = 0;
    bool chunk_active = false;
    bool lora_loaded = false;
    PrefillGraphKey key_base{};
    uint64_t arena_fp_session = 0;
    uint64_t arena_fp_shared = 0;
    PrefillGraphEligibilityInput elig_base{};
    bool logged_once = false;

    explicit PrefillGraphStageState(int dev) noexcept
        : device(dev),
          cache(dev, make_cfg(), cuda_prefill_graph_backend_ops()) {}

    ~PrefillGraphStageState() {
        (void) cache.invalidate_all(nullptr);
        cuda::prefill_graph_desc_free_agx(device, d_desc);
    }

    static PrefillGraphCacheConfig make_cfg() noexcept {
        PrefillGraphCacheConfig cfg{};
        const auto& pe = prefill_env();
        cfg.max_entries = static_cast<size_t>(std::clamp<int64_t>(pe.pf_cuda_graph_cap, 1, 256));
        cfg.max_graph_pool_bytes = static_cast<size_t>(std::clamp<int64_t>(pe.pf_cuda_graph_max_mib, 4, 256)) << 20;
        cfg.min_free_vram_bytes = static_cast<size_t>(std::clamp<int64_t>(pe.pf_cuda_graph_min_free_mib, 600, 4096)) << 20;
        cfg.warmup_hits_before_capture = 1;
        cfg.trace = pe.pf_cuda_graph >= 2;
        return cfg;
    }
};

PrefillGraphStageState* prefill_graph_stage_create_agx(int device) noexcept {
    return new (std::nothrow) PrefillGraphStageState(device);
}

void prefill_graph_stage_destroy_agx(PrefillGraphStageState*& state) noexcept {
    delete state;
    state = nullptr;
}

void prefill_graph_stage_begin_chunk_agx(
    PrefillGraphStageState* state,
    int32_t stage_id,
    int64_t chunk_T,
    int64_t pos0,
    const void* r_ptr,
    const void* gdn_state_ptr,
    const void* kv_block_table_ptr,
    int32_t kv_mode,
    bool has_handoff,
    bool lora_loaded,
    uint64_t lora_epoch,
    bool lora_needs_runtime_delta,
    bool lora_swap_active,
    int32_t qsa_idx_block,
    int32_t qsa_idx_top_k,
    bool chunk_features_ok,
    void* stream) noexcept {
    if (state == nullptr) return;
    state->chunk_active = false;

    const int64_t pf_gr_flag = prefill_env().pf_cuda_graph;
    if (pf_gr_flag <= 0) return;

    // Drain any deferred Anti-Xid destroys and purge stale LoRA epochs strictly outside capture.
    (void) state->cache.drain_deferred_destroys(stream);
    const uint64_t eff_lora_epoch = lora_loaded ? lora_epoch : 0ull;
    (void) state->cache.invalidate_if_epoch_changed(eff_lora_epoch, stream);

    const bool debug_blocked = pf_graph_debug_env_active();
    PrefillGraphEligibilityInput elig{};
    elig.enabled                  = true;
    elig.stage_id                 = stage_id;
    elig.chunk_T                  = chunk_T;
    elig.kv_mode                  = kv_mode;
    elig.lora_swap_active         = lora_swap_active;
    elig.lora_needs_runtime_delta = lora_needs_runtime_delta;
    elig.has_unsupported_feature  = (!chunk_features_ok || debug_blocked || r_ptr == nullptr || stream == nullptr);

    if (check_prefill_graph_eligibility(elig) != PrefillGraphEligibility::kEligible) {
        return;
    }

    // Lazily allocate 64-byte device-resident chunk descriptor on first eligible chunk.
    if (state->d_desc == nullptr) {
        if (!cuda::prefill_graph_desc_alloc_agx(state->device, &state->d_desc, stream)) {
            return;
        }
    }

    PrefillChunkDesc desc{};
    desc.pos0               = pos0;
    desc.seq_len            = static_cast<int32_t>(chunk_T);
    desc.stage_id           = stage_id;
    desc.kv_block_table_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(kv_block_table_ptr));
    desc.gdn_state_ptr      = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(gdn_state_ptr));
    desc.lora_scale_epoch   = eff_lora_epoch;
    desc.desc_seq           = ++state->desc_seq;
    desc.kv_mode            = static_cast<uint16_t>(kv_mode);
    desc.has_handoff        = has_handoff ? 1u : 0u;
    desc.qsa_idx_block      = (qsa_idx_block > 0) ? qsa_idx_block : 4;
    desc.qsa_idx_top_k      = (qsa_idx_top_k > 0) ? qsa_idx_top_k : 2048;
    desc.flags              = (gdn_state_ptr != nullptr ? kPrefillDescFlagHasGdn : 0) |
                              (kv_block_table_ptr != nullptr ? kPrefillDescFlagHasQsa : 0) |
                              (has_handoff ? kPrefillDescFlagHasHandoff : 0);

    if (!cuda::prefill_graph_desc_update_agx(state->d_desc, desc, stream)) {
        return;
    }
    state->cache.record_desc_update();

    state->lora_loaded          = lora_loaded;
    state->key_base.stage_id    = stage_id;
    state->key_base.chunk_T     = static_cast<int32_t>(chunk_T);
    state->key_base.kv_mode     = kv_mode;
    state->key_base.lora_epoch  = eff_lora_epoch;
    state->key_base.has_handoff = has_handoff;
    state->key_base.segment_id  = 0u;
    state->arena_fp_session     = prefill_graph_compute_arena_fp(r_ptr, gdn_state_ptr, kv_block_table_ptr, state->d_desc);
    state->arena_fp_shared      = prefill_graph_compute_arena_fp(r_ptr, nullptr, nullptr, state->d_desc);
    state->key_base.arena_fp    = state->arena_fp_session;
    state->elig_base            = elig;
    state->chunk_active         = true;

    if (!state->logged_once) {
        state->logged_once = true;
        std::fprintf(stderr,
                     "strata-agx prefill: CUDA-Graph micro-chunk capture active (STRATA_PF_CUDA_GRAPH=%lld, "
                     "stage=%d, T=%lld, kv_mode=%d, handoff=%d, lru_cap=%zu, max_mib=%zu, min_free_mib=%zu)\n",
                     static_cast<long long>(pf_gr_flag), stage_id, static_cast<long long>(chunk_T),
                     kv_mode, has_handoff ? 1 : 0, state->cache.config().max_entries,
                     state->cache.config().max_graph_pool_bytes >> 20,
                     state->cache.config().min_free_vram_bytes >> 20);
    }
}

bool prefill_graph_stage_chunk_active_agx(const PrefillGraphStageState* state) noexcept {
    return state != nullptr && state->chunk_active;
}

bool prefill_graph_stage_exec_segment_agx(
    PrefillGraphStageState* state,
    uint32_t segment_id,
    bool segment_eligible,
    bool is_dynamic_moe,
    void* stream,
    const std::function<bool()>& body,
    uint32_t& segment_flags,
    bool& was_replayed,
    std::string& err) noexcept {
    was_replayed = false;
    if (state == nullptr || !state->chunk_active) {
        return body();
    }
    PrefillGraphKey key = state->key_base;
    key.segment_id = segment_id;
    key.arena_fp = is_prefill_segment_session_dependent(segment_id)
                       ? state->arena_fp_session
                       : state->arena_fp_shared;

    PrefillGraphEligibilityInput elig = state->elig_base;
    if (is_dynamic_moe) {
        elig.has_dynamic_moe = true;
    } else if (!segment_eligible) {
        elig.has_unsupported_feature = true;
    }

    return state->cache.execute_or_capture(
        key, state->lora_loaded, elig, stream, body, segment_flags, was_replayed, err);
}

void prefill_graph_stage_invalidate_agx(PrefillGraphStageState* state, void* stream) noexcept {
    if (state == nullptr) return;
    state->chunk_active = false;
    (void) state->cache.invalidate_all(stream);
}

void prefill_graph_stage_invalidate_session_agx(PrefillGraphStageState* state, void* stream) noexcept {
    if (state == nullptr) return;
    state->chunk_active = false;
    (void) state->cache.invalidate_session_dependent(stream);
}

bool prefill_graph_is_stream_capturing_agx(void* stream) noexcept {
    return cuda_is_stream_capturing_op(nullptr, stream);
}

}  // namespace strata::agx
