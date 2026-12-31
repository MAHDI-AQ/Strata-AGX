// src/agx/core/conv_cache_agx.cpp - Subsystem-4 3-tier persistence sidecar
// (NVMe Delta V2, non-stalling TbwWriteGovernor, read-only MerklePrefixRing,
//  bounded SharedKvTier0Index, AsyncParkWorker, SessionLeaseRegistry).

#include "strata/agx/async_park_worker.hpp"
#include "strata/agx/core_hooks.hpp"
#include "strata/agx/merkle_cursor.hpp"
#include "strata/agx/nvme_delta_v2.hpp"
#include "strata/agx/session_lease.hpp"
#include "strata/agx/sparse_gdn_anchors.hpp"
#include "strata/agx/tbw_governor.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace strata::agx {

namespace {

size_t env_tier0_max_bytes() noexcept {
    if (const char* v = std::getenv("STRATA_SHARED_KV_TIER0_MAX_MIB"); v && *v) {
        const long long mib = std::atoll(v);
        if (mib > 0) return static_cast<size_t>(mib) << 20;
    }
    return size_t(256) << 20;  // 256 MiB default Tier-0 byte cap
}

uint64_t env_write_queue_max_bytes() noexcept {
    if (const char* v = std::getenv("STRATA_NVME_WRITE_QUEUE_MIB"); v && *v) {
        const long long mib = std::atoll(v);
        if (mib > 0) return static_cast<uint64_t>(mib) << 20;
    }
    return 2ULL << 30;  // 2 GiB hard write_queue_ cap
}

uint64_t env_host_ram_floor_bytes() noexcept {
    if (const char* v = std::getenv("STRATA_NVME_HOST_RAM_FLOOR_MIB"); v && *v) {
        const long long mib = std::atoll(v);
        if (mib > 0) return static_cast<uint64_t>(mib) << 20;
    }
    return 0ULL;
}

bool tbw_governor_enabled() noexcept {
    if (env().nvme_persist) return true;
    auto is_enabled_env = [](const char* name) noexcept {
        const char* v = std::getenv(name);
        return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
    };
    return is_enabled_env("STRATA_NVME_TBW_PROFILE") ||
           is_enabled_env("STRATA_NVME_TBW_SOFT_GB") ||
           is_enabled_env("STRATA_TBW_SOFT_GB_DAY") ||
           is_enabled_env("STRATA_NVME_TBW_HARD_GB") ||
           is_enabled_env("STRATA_NVME_DAILY_BUDGET_GIB");
}

std::string sanitize_ipc_token(std::string s) {
    for (char& c : s) {
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == ',') c = '_';
    }
    return s;
}

}  // namespace

struct ConvCacheExt {
    uint64_t tbw_denied = 0;
    uint64_t delta_v2_commits = 0;
};

template <>
void ExtDeleter<ConvCacheExt>::operator()(ConvCacheExt* p) const noexcept {
    delete p;
}

bool conv_nvme_persist_enabled_agx() noexcept {
    return env().nvme_persist;
}

bool conv_nvme_delta_v2_enabled_agx() noexcept {
    return env().nvme_persist && (env().nvme_delta_v2 || env().nvme_delta_v3);
}

strata::core::MerklePrefixRing& conv_merkle_ring_agx() {
    static strata::core::MerklePrefixRing ring(64, 2048);
    return ring;
}

strata::core::SharedKvTier0Index& conv_tier0_index_agx() {
    static strata::core::SharedKvTier0Index idx(env_tier0_max_bytes());
    return idx;
}

strata::core::AsyncParkWorker& conv_park_worker_agx() {
    static strata::core::AsyncParkWorker worker;
    static const bool inited = [&]() {
        worker.set_write_queue_budget(env_write_queue_max_bytes(), env_host_ram_floor_bytes());
        return true;
    }();
    (void) inited;
    return worker;
}

SessionLeaseRegistry& conv_session_leases_agx() {
    static SessionLeaseRegistry reg;
    return reg;
}

bool conv_sparse_gdn_anchors_enabled_agx() noexcept {
    if (env().gdn_cow_fork) return false;  // Hard guard: gdn_cow_fork is permanently banned with sparse anchors.
    return sparse_gdn_anchors_enabled_env();
}

SparseGdnAnchorTable& conv_sparse_gdn_anchors_agx() {
    static SparseGdnAnchorTable table(SparseGdnAnchorConfig::from_env());
    static const bool inited = [&]() {
        // Default OFF so 4K-tok anchors do not saturate the 256 B /health Bloom digest (255/256 nz).
        const char* be = std::getenv("STRATA_GDN_ANCHOR_BLOOM_EXPORT");
        if (be && *be && !(be[0] == '0' && be[1] == '\0')) {
            table.set_bloom_hooks(
                [](const std::string& key) { conv_tier0_index_agx().register_cache_key(key); },
                [](const std::string& key) { (void) conv_tier0_index_agx().evict_cache_key(key, true); });
        }
        return true;
    }();
    (void) inited;
    return table;
}

size_t conv_sparse_gdn_anchors_enforce_floor_agx() noexcept {
    if (!conv_sparse_gdn_anchors_enabled_agx()) return 0u;
    return conv_sparse_gdn_anchors_agx().enforce_host_ram_floor(/*force_probe=*/false);
}

size_t conv_bgend_merkle_lookup_lcp_agx(const int32_t* req_ids, size_t req_n) noexcept {
    if (!env().merkle_cursor && !conv_nvme_persist_enabled_agx()) return 0;
    // Strictly READ-ONLY lookup() — never call observe() on BGEND resume.
    const auto res = conv_merkle_ring_agx().lookup(req_ids, req_n);
    return res.hit ? res.match.lcp_tokens : 0;
}

size_t conv_floor_evict_agx(size_t target_free_bytes) noexcept {
    if (target_free_bytes == 0) return 0;
    size_t freed = conv_tier0_index_agx().evict_for_floor(target_free_bytes);
    if (freed < target_free_bytes && conv_sparse_gdn_anchors_enabled_agx()) {
        freed += conv_sparse_gdn_anchors_agx().evict_bytes(target_free_bytes - freed, /*ram_floor_reason=*/true);
    }
    return freed;
}

bool conv_delta_v2_precheck_tbw_agx(bool is_base, uint64_t tokens, uint16_t hits,
                                    uint64_t est_bytes, uint64_t& backoff_ms_out,
                                    const char** reason_out,
                                    bool* reserved_as_hard_base_out) noexcept {
    if (reserved_as_hard_base_out) *reserved_as_hard_base_out = false;
    if (!tbw_governor_enabled()) {
        backoff_ms_out = 0;
        if (reason_out) *reason_out = "disabled";
        return true;
    }
    const auto d = global_tbw_governor().pre_check_and_reserve(is_base, tokens, hits, est_bytes);
    backoff_ms_out = d.backoff_ms;
    if (reason_out) *reason_out = d.reason;
    if (reserved_as_hard_base_out) *reserved_as_hard_base_out = d.reserved_as_hard_base;
    if (!d.allowed && d.ram_only_fallback) {
        std::fprintf(stderr,
                     "strata-agx delta_v2 tbw pre-check RAM-only fallback (%s, rolling_24h=%.2f GB, no stall)\n",
                     d.reason,
                     static_cast<double>(global_tbw_governor().rolling_24h_bytes()) / 1e9);
    }
    return d.allowed;
}

void conv_delta_v2_commit_tbw_agx(uint64_t reserved_est, uint64_t actual_written, bool is_base,
                                  bool reserved_as_hard_base) noexcept {
    if (!tbw_governor_enabled()) return;
    global_tbw_governor().commit_reservation(reserved_est, actual_written, is_base, 0, reserved_as_hard_base);
}

void conv_delta_v2_release_tbw_agx(uint64_t reserved_est, bool reserved_as_hard_base) noexcept {
    if (!tbw_governor_enabled()) return;
    global_tbw_governor().release_reservation(reserved_est, reserved_as_hard_base);
}

bool conv_nvme_save_session_agx(const std::string& base_prefix,
                                const std::string& session_id,
                                const std::string& session_key_hex,
                                const uint8_t session_key_bytes[32],
                                uint64_t commit_seq,
                                uint64_t model_fp,
                                uint64_t config_fp,
                                const int32_t* tokens,
                                size_t n_tokens,
                                const uint8_t* gdn_bytes,
                                size_t gdn_len,
                                const uint8_t* idx_tail,
                                size_t idx_len,
                                const uint8_t* qsa_tail,
                                size_t qsa_len,
                                const std::vector<const uint8_t*>& delta_qsa_chunks,
                                uint64_t already_committed_chunks,
                                uint64_t qsa_chunk_bytes,
                                const std::string& shard_lock_path,
                                std::string& err,
                                bool is_spec_base,
                                bool durable) {
    if (!conv_nvme_delta_v2_enabled_agx()) {
        err = "nvme_delta_v2_disabled";
        return false;
    }
    const uint64_t est_bytes =
        uint64_t(gdn_len) + uint64_t(idx_len) + uint64_t(qsa_len) +
        uint64_t(n_tokens * sizeof(int32_t)) +
        uint64_t(delta_qsa_chunks.size()) * qsa_chunk_bytes +
        uint64_t(strata::core::kDeltaV2SlotHeaderBytes);
    uint64_t backoff_ms = 0;
    const char* why = nullptr;
    bool reserved_as_hard_base = false;
    if (!conv_delta_v2_precheck_tbw_agx(is_spec_base, static_cast<uint64_t>(n_tokens), 1,
                                        est_bytes, backoff_ms, &why, &reserved_as_hard_base)) {
        (void) backoff_ms;
        // Non-stalling RAM-only fallback when TBW budget is exhausted (zero stalls).
        err = why ? why : "tbw_hard_cap";
        return false;
    }

    strata::core::DeltaV2CommitRequest req{};
    req.base_path_prefix = base_prefix;
    req.shard_lock_path = shard_lock_path;
    req.commit_seq = commit_seq;
    req.t_leaf = static_cast<uint64_t>(n_tokens);
    req.already_committed_chunks = already_committed_chunks;
    req.qsa_chunk_bytes = qsa_chunk_bytes;
    req.slot_bytes = strata::core::nvme_delta_slot_bytes_default();
    req.model_fp = model_fp;
    req.config_fp = config_fp;
    if (session_key_bytes) std::memcpy(req.session_key.data(), session_key_bytes, 32);
    req.use_v3 = env().nvme_delta_v3;
    req.delta_qsa_chunks = delta_qsa_chunks.empty() ? nullptr : &delta_qsa_chunks;
    req.gdn_payload = gdn_bytes;
    req.gdn_payload_bytes = gdn_len;
    req.idx_tail = idx_tail;
    req.idx_tail_bytes = idx_len;
    req.qsa_tail = qsa_tail;
    req.qsa_tail_bytes = qsa_len;
    req.token_ids = tokens;
    req.token_count = n_tokens;
    req.durable = durable;

    const auto res = strata::core::nvme_delta_v2_commit(req);
    if (!res.ok) {
        conv_delta_v2_release_tbw_agx(est_bytes, reserved_as_hard_base);
        err = res.error;
        return false;
    }
    const uint64_t actual = res.bytes_written_qsa + res.bytes_written_gdn;
    conv_delta_v2_commit_tbw_agx(est_bytes, actual, is_spec_base, reserved_as_hard_base);
    if (model_fp != 0 || config_fp != 0) {
        conv_tier0_index_agx().set_compat_key(strata::core::delta_v2_detail::compat_key_hex16(model_fp, config_fp));
    }
    if (!session_id.empty()) {
        const uint64_t now_s = TbwWriteGovernor::steady_seconds_now();
        conv_session_leases_agx().demote_to_nvme(session_id, static_cast<uint64_t>(n_tokens), now_s);
        if (!session_key_hex.empty()) {
            (void) conv_tier0_index_agx().insert(session_key_hex, static_cast<size_t>(actual), false);
        }
    }
    if (tokens && n_tokens > 0 && !is_spec_base) {
        // Observe strictly at COMPLETED commit boundary (never from BGEND resume).
        conv_merkle_ring_agx().observe(tokens, n_tokens, commit_seq);
    }
    return true;
}

bool conv_nvme_restore_session_agx(const std::string& base_prefix,
                                   uint64_t expected_model_fp,
                                   uint64_t expected_config_fp,
                                   const uint8_t* expected_session_key_bytes,
                                   uint64_t slot_bytes_hint,
                                   const std::string& shard_lock_path,
                                   strata::core::DeltaV2RestoreResult& out,
                                   std::string& err) {
    if (!conv_nvme_delta_v2_enabled_agx()) {
        err = "nvme_delta_v2_disabled";
        return false;
    }
    std::array<uint8_t, 32> key_arr{};
    const std::array<uint8_t, 32>* key_ptr = nullptr;
    if (expected_session_key_bytes) {
        std::memcpy(key_arr.data(), expected_session_key_bytes, 32);
        key_ptr = &key_arr;
    }
    out = strata::core::nvme_delta_v2_restore(base_prefix, expected_model_fp, expected_config_fp,
                                              key_ptr, slot_bytes_hint, nullptr, shard_lock_path);
    if (!out.ok) {
        err = out.error;
        return false;
    }
    if (expected_model_fp != 0 || expected_config_fp != 0) {
        conv_tier0_index_agx().set_compat_key(
            strata::core::delta_v2_detail::compat_key_hex16(expected_model_fp, expected_config_fp));
    }
    return true;
}

size_t conv_nvme_flush_all_agx() noexcept {
    // Strictly called on NVME_FLUSH_ALL IPC, quiescent idle, or graceful shutdown (never on active BDONE).
    // Flushes only the background NVMe write_queue_ so completed ready_parks_ awaiting commit are never discarded.
    return conv_park_worker_agx().flush_nvme_writes();
}

std::string conv_nvme_cache_status_agx() {
    auto& gov = global_tbw_governor();
    auto& w = conv_park_worker_agx();
    auto& idx = conv_tier0_index_agx();
    std::string ckey = idx.compat_key();
    if (ckey.empty()) {
        if (const char* env_ck = std::getenv("STRATA_CACHE_COMPAT_KEY"); env_ck && *env_ck) {
            ckey = sanitize_ipc_token(env_ck);
        } else {
            ckey = "none";
        }
    } else {
        ckey = sanitize_ipc_token(ckey);
    }
    const auto evicted_list = idx.take_recent_evicted_keys();
    std::string evicted_str;
    if (evicted_list.empty()) {
        evicted_str = "none";
    } else {
        for (size_t i = 0; i < evicted_list.size(); ++i) {
            if (i > 0) evicted_str.push_back(',');
            evicted_str += sanitize_ipc_token(evicted_list[i]);
        }
    }
    char buf[384];
    std::snprintf(buf, sizeof(buf),
                  "persist=%d delta_v2=%d rolling_24h_bytes=%llu tbw_denied=%llu "
                  "queue_bytes=%llu queue_dropped=%llu spec_base_dropped=%llu "
                  "tier0_bytes=%zu tier0_evicted=%llu leases=%zu merkle_obs=%llu merkle_lkp=%llu",
                  conv_nvme_persist_enabled_agx() ? 1 : 0,
                  conv_nvme_delta_v2_enabled_agx() ? 1 : 0,
                  static_cast<unsigned long long>(gov.rolling_24h_bytes()),
                  static_cast<unsigned long long>(gov.denied_count()),
                  static_cast<unsigned long long>(w.queued_write_bytes()),
                  static_cast<unsigned long long>(w.queue_dropped_count()),
                  static_cast<unsigned long long>(w.spec_base_dropped_count()),
                  idx.used_bytes(),
                  static_cast<unsigned long long>(idx.evicted_count()),
                  conv_session_leases_agx().size(),
                  static_cast<unsigned long long>(conv_merkle_ring_agx().observe_count()),
                  static_cast<unsigned long long>(conv_merkle_ring_agx().lookup_count()));
    const std::string bloom_hex = idx.bloom256_hex();
    const uint64_t cache_epoch = idx.epoch();
    const SparseGdnAnchorStats ast = conv_sparse_gdn_anchors_agx().stats();
    char abuf[256];
    std::snprintf(abuf, sizeof(abuf),
                  " gdn_anchors=%zu gdn_anchor_bytes=%zu gdn_anchor_hits=%llu "
                  "gdn_anchor_restore_hits=%llu gdn_anchor_captures=%llu "
                  "gdn_anchor_packed_captures=%llu gdn_anchor_evictions=%llu",
                  ast.entries,
                  ast.used_bytes,
                  static_cast<unsigned long long>(ast.hits),
                  static_cast<unsigned long long>(ast.restore_hits),
                  static_cast<unsigned long long>(ast.staged_commits),
                  static_cast<unsigned long long>(ast.packed_seg_captures),
                  static_cast<unsigned long long>(ast.evictions_lru + ast.evictions_ram_floor));
    std::string out(buf);
    out += abuf;
    out += " compat_key=";
    out += ckey;
    out += " evicted_keys=";
    out += evicted_str;
    out += " cache_digest=";
    out += bloom_hex;
    out += " cache_epoch=";
    out += std::to_string(cache_epoch);
    return out;
}

}  // namespace strata::agx
