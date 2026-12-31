#pragma once
// include/strata/agx/badmit_driver.hpp - Binary IPC (`GENB`/`BGENB`/`BGEND`/`BGBD`) framing,
// CRC32 prefix validation, and multi-stage `BADMIT` cohort admission driver.
//
// Synchronized with `terminal/serve/agx/badmit.py` and `terminal/serve/agx/ipc_zerocopy.py`:
//   - Uniform `bin=<n>\n<n * int32 LE>` framing on `GENB`, `BGENB`, `BGEND`, `BGBD`
//   - IEEE 802.3 CRC32 prefix verification matching Python `zlib.crc32`
//   - `BADMIT <K> <s0> ...` + `K` atomic `BGBD` tickets -> coalesced multi-stage `Prefill::run_multi`
//   - Always emits `DONE ...` + `BADM <slot> 1` on success, or `ERR BGEND_MISMATCH <slot>` /
//     `ERR BADMIT_SLOT <slot> <why>` + `BADM <slot> 0` on per-ticket failure (never hangs caller).

#include "strata/agx/burst_edit_agx.hpp"
#include "strata/agx/contig_snapshot_clone.hpp"
#include "strata/agx/env.hpp"

#ifndef STRATA_BADMIT_CPU_STANDALONE
#include "strata/agx/badmit_piggyback_warm.hpp"
#include "strata/agx/core_hooks.hpp"
#include "strata/agx/gdn_cow_fork.hpp"
#include "strata/agx/green_ctx_pp4_agx.hpp"
#include "strata/agx/lora_runtime.hpp"
#include "strata/agx/mrope_decoupled.hpp"
#include "strata/agx/mtp_group_dist.hpp"
#include "strata/agx/piped_spec_cascade.hpp"
#include "strata/agx/prefill_conveyor_pp4_agx.hpp"
#include "strata/agx/radix_cow_kv_pool.hpp"
#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/device.hpp"
#include "strata/core/logit_bias.hpp"
#include "strata/core/mtp.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/serve_stop_bound.hpp"
#include "strata/core/session.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/prefill/prefill.hpp"

#include <atomic>
#include <type_traits>
#include <cuda_runtime.h>
#endif

#if defined(_WIN32)
#include <io.h>
#else
#include <cerrno>
#include <unistd.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace strata::agx {

// =================================================================================================
// 1. Pure Protocol, CRC32 & Framing Helpers (Tested Directly by agx_core_unit_test)
// =================================================================================================

inline bool serve_is_binary_cmd_agx(const std::string& line) noexcept {
    return line.rfind("GENB ", 0) == 0 || line.rfind("BGENB ", 0) == 0 ||
           line.rfind("BGEND ", 0) == 0 || line.rfind("BGBD ", 0) == 0 ||
           line.rfind("BGENIB ", 0) == 0 || line.rfind("BGBDI ", 0) == 0;
}

/// IEEE 802.3 CRC32 over the little-endian bytes of `ids[0..n)`, exact match to Python `zlib.crc32`.
inline uint32_t serve_crc32_prefix_agx(const int32_t* ids, size_t n) noexcept {
    if (ids == nullptr || n == 0) return 0u;
    uint32_t crc = 0xFFFFFFFFu;
    const auto* bytes = reinterpret_cast<const uint8_t*>(ids);
    const size_t n_bytes = n * sizeof(int32_t);
    for (size_t i = 0; i < n_bytes; ++i) {
        crc ^= static_cast<uint32_t>(bytes[i]);
        for (int b = 0; b < 8; ++b) {
            crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
        }
    }
    return ~crc;
}

/// Parse trailing `bin=<n>` (or legacy bare trailing `<n>`) from a binary command header.
inline bool serve_parse_bin_count_agx(const std::string& line, size_t& count_out) noexcept {
    count_out = 0;
    size_t end = line.size();
    while (end > 0 && (line[end - 1] == ' ' || line[end - 1] == '\r' || line[end - 1] == '\n')) --end;
    if (end == 0) return false;
    const size_t sp = line.rfind(' ', end - 1);
    const size_t start = (sp == std::string::npos) ? 0 : sp + 1;
    const char* p = line.c_str() + start;
    size_t len = end - start;
    if (len >= 4 && std::strncmp(p, "bin=", 4) == 0) {
        p += 4;
        len -= 4;
    }
    if (len == 0) return false;
    char* ep = nullptr;
    const unsigned long long v = std::strtoull(p, &ep, 10);
    if (ep != p + len || v > (1ull << 26)) return false;  // cap at 64M tokens (256 MiB)
    count_out = static_cast<size_t>(v);
    return true;
}

/// Read exactly `bytes` raw bytes from `buf` + file descriptor `fd` (handles partial reads & EINTR).
inline bool serve_read_exact_fd_agx(int fd, void* dst, size_t bytes, std::string& buf) {
    if (bytes == 0) return true;
    auto* out = static_cast<uint8_t*>(dst);
    size_t got = 0;
    if (!buf.empty()) {
        const size_t take = (std::min)(buf.size(), bytes);
        std::memcpy(out, buf.data(), take);
        buf.erase(0, take);
        got += take;
    }
    while (got < bytes) {
        const size_t rem = bytes - got;
#if defined(_WIN32)
        const unsigned ask = static_cast<unsigned>(std::min<size_t>(rem, 1u << 20));
        const int n = _read(fd, out + got, ask);
#else
        const size_t ask = std::min<size_t>(rem, 1u << 20);
        const ssize_t n = ::read(fd, out + got, ask);
        if (n < 0 && errno == EINTR) continue;
#endif
        if (n <= 0) return false;
        got += static_cast<size_t>(n);
    }
    return true;
}

/// Thread-safe binary payload companion queue locked by `in_mu` alongside `in_lines`.
struct StdinBinQueue {
    std::deque<std::vector<int32_t>> q;
    std::vector<int32_t> cur_bin;
    bool cur_is_bin = false;
    bool cur_is_delta = false;

    /// Called by stdin reader thread BEFORE acquiring `in_mu` whenever a line finishes.
    static bool read_if_binary(const std::string& line, int fd, std::string& buf,
                               std::vector<int32_t>& out_bin, bool& is_bin) {
        is_bin = serve_is_binary_cmd_agx(line);
        out_bin.clear();
        if (!is_bin) return true;
        size_t n_tok = 0;
        if (!serve_parse_bin_count_agx(line, n_tok)) return false;
        out_bin.resize(n_tok);
        if (n_tok > 0 && !serve_read_exact_fd_agx(fd, out_bin.data(), n_tok * sizeof(int32_t), buf)) {
            out_bin.clear();
            return false;
        }
        return true;
    }

    /// Called under `in_mu` right after pushing `line` into `in_lines`.
    void push_locked(bool is_bin, std::vector<int32_t>&& bin) {
        if (is_bin) q.push_back(std::move(bin));
    }

    /// Called under `in_mu` right after popping `line` from `in_lines`.
    void pop_for_line_locked(const std::string& line) {
        cur_is_bin = serve_is_binary_cmd_agx(line);
        cur_is_delta = (line.rfind("BGEND ", 0) == 0);
        cur_bin.clear();
        if (cur_is_bin && !q.empty()) {
            cur_bin = std::move(q.front());
            q.pop_front();
        }
    }
};

struct BadmitHeader {
    int k = 0;
    std::vector<int> slots;
};

inline bool serve_parse_badmit_header_agx(const std::string& line, int max_k, int n_slots,
                                          BadmitHeader& out, const char** err_why = nullptr) {
    out = {};
    if (line.rfind("BADMIT ", 0) != 0) {
        if (err_why) *err_why = "not BADMIT";
        return false;
    }
    const char* p = line.c_str() + 7;
    char* ep = nullptr;
    const long cnt = std::strtol(p, &ep, 10);
    if (ep == p || cnt < 1 || cnt > static_cast<long>((std::max)(1, max_k))) {
        if (err_why) *err_why = "bad cohort size";
        return false;
    }
    out.k = static_cast<int>(cnt);
    out.slots.resize(static_cast<size_t>(cnt), -1);
    for (int i = 0; i < out.k; ++i) {
        while (*ep == ' ') ++ep;
        char* se = nullptr;
        const long b = std::strtol(ep, &se, 10);
        if (se == ep || b < 0 || b >= static_cast<long>(n_slots)) {
            if (err_why) *err_why = "a slot is missing or out of range";
            return false;
        }
        ep = se;
        for (int j = 0; j < i; ++j) {
            if (out.slots[static_cast<size_t>(j)] == static_cast<int>(b)) {
                if (err_why) *err_why = "duplicate slot";
                return false;
            }
        }
        out.slots[static_cast<size_t>(i)] = static_cast<int>(b);
    }
    return true;
}

struct BgbdParsed {
    int slot = -1;
    int64_t max_new = 0;
    int64_t pfx = 0;
    uint32_t pfx_hash = 0;
    bool has_hash = false;
    bool ckpt = true;
    int64_t pen_from = -1;
    int64_t hold_n = -1;
    int64_t hold_id = -1;
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 20;
    float min_p = 0.0f;
    unsigned long long seed = 0;
    int penalty_last_n = 0;
    float penalty_repeat = 1.0f;
    float penalty_freq = 0.0f;
    float penalty_present = 0.0f;
    bool has_bias = false;
    std::string bias_text;
    bool has_lora_scale = false;
    float lora_scale = 1.0f;
    bool is_vision = false;
    std::string emb_uri;
    std::vector<uint64_t> img_keys;
    std::vector<int32_t> pred_ids;
    std::vector<int32_t> tool_ids;
};

inline bool serve_parse_bgbd_line_agx(const std::string& line, BgbdParsed& out) {
    out = {};
    size_t cmd_off = 0;
    if (line.rfind("BGBD ", 0) == 0) {
        cmd_off = 5;
        out.is_vision = false;
    } else if (line.rfind("BGBDI ", 0) == 0) {
        cmd_off = 6;
        out.is_vision = true;
    } else {
        return false;
    }
    const char* p = line.c_str() + cmd_off;
    char* e1 = nullptr;
    const long b = std::strtol(p, &e1, 10);
    if (e1 == p || b < 0) return false;
    char* e2 = nullptr;
    const long long mn = std::strtoll(e1, &e2, 10);
    if (e2 == e1 || mn < 1) return false;
    out.slot = static_cast<int>(b);
    out.max_new = static_cast<int64_t>(mn);

    const char* q = e2;
    for (;;) {
        while (*q == ' ') ++q;
        const char* start = q;
        while (*q != '\0' && *q != ' ') ++q;
        if (q == start) break;
        const std::string tok(start, static_cast<size_t>(q - start));
        const size_t eq = tok.find('=');
        if (eq == std::string::npos) continue;
        const std::string key = tok.substr(0, eq);
        const std::string val = tok.substr(eq + 1);
        const float fv = std::strtof(val.c_str(), nullptr);
        if (key == "pfx") out.pfx = std::max<int64_t>(0, std::atoll(val.c_str()));
        else if (key == "pfx_hash") {
            char* he = nullptr;
            const unsigned long long h = std::strtoull(val.c_str(), &he, 16);
            if (he != val.c_str()) { out.pfx_hash = static_cast<uint32_t>(h); out.has_hash = true; }
        }
        else if (key == "ckpt") out.ckpt = (std::atoi(val.c_str()) != 0);
        else if (key == "temperature") out.temperature = fv;
        else if (key == "top_p") out.top_p = fv;
        else if (key == "top_k") out.top_k = std::atoi(val.c_str());
        else if (key == "min_p") out.min_p = fv;
        else if (key == "seed") out.seed = std::strtoull(val.c_str(), nullptr, 10);
        else if (key == "penalty_last_n") out.penalty_last_n = std::atoi(val.c_str());
        else if (key == "penalty_repeat") out.penalty_repeat = fv;
        else if (key == "penalty_freq") out.penalty_freq = fv;
        else if (key == "penalty_present") out.penalty_present = fv;
        else if (key == "pen_from") out.pen_from = std::atoll(val.c_str());
        else if (key == "logit_bias") { out.bias_text = val; out.has_bias = true; }
        else if (key == "hold") {
            char* he = nullptr;
            const long long hn = std::strtoll(val.c_str(), &he, 10);
            if (he != nullptr && *he == ':' && hn > 0) {
                char* ie = nullptr;
                const long long hid = std::strtoll(he + 1, &ie, 10);
                if (ie != he + 1 && *ie == '\0' && hid >= 0) {
                    out.hold_n = hn;
                    out.hold_id = hid;
                }
            }
        }
        else if (key == "lora_scale") {
            char* le = nullptr;
            const float lv = std::strtof(val.c_str(), &le);
            if (le != val.c_str()) { out.has_lora_scale = true; out.lora_scale = lv; }
        }
        else if (key == "emb") {
            out.emb_uri = val;
        }
        else if (key == "img_keys") {
            const char* kp = val.c_str();
            while (*kp != '\0') {
                char* ke = nullptr;
                const unsigned long long kv = std::strtoull(kp, &ke, 16);
                if (ke == kp) break;
                out.img_keys.push_back(static_cast<uint64_t>(kv));
                kp = (*ke == ',') ? (ke + 1) : ke;
            }
        }
        else if (key == "pred_ids") {
            if (env().burst_edit) (void) parse_burst_edit_pred_ids_agx(val, out.pred_ids);
        }
        else if (key == "tool_ids") {
            if (tool_shadow_enabled_agx()) (void) parse_tool_shadow_ids_agx(val, out.tool_ids);
        }
    }
    if (out.is_vision && out.emb_uri.empty()) return false;
    return true;
}

/// Parse `pfx=<L>` and `pfx_hash=<8hex>` from a `BGEND` command tail.
inline void serve_extract_bgend_pfx_agx(const char* tail, int64_t& pfx_out, uint32_t& hash_out,
                                        bool& has_hash_out) noexcept {
    pfx_out = 0;
    hash_out = 0;
    has_hash_out = false;
    if (tail == nullptr) return;
    const char* q = tail;
    for (;;) {
        while (*q == ' ') ++q;
        const char* start = q;
        while (*q != '\0' && *q != ' ') ++q;
        if (q == start) break;
        const size_t len = static_cast<size_t>(q - start);
        if (len > 4 && std::strncmp(start, "pfx=", 4) == 0) {
            pfx_out = std::max<int64_t>(0, std::strtoll(start + 4, nullptr, 10));
        } else if (len > 9 && std::strncmp(start, "pfx_hash=", 9) == 0) {
            char* he = nullptr;
            const unsigned long long h = std::strtoull(start + 9, &he, 16);
            if (he != start + 9) { hash_out = static_cast<uint32_t>(h); has_hash_out = true; }
        }
    }
}

/// Resolve `GENB` / `BGENB` / `BGEND` binary token IDs directly into `ids` (avoiding ASCII parsing).
/// Returns:
///   1 = binary request resolved (`ids` populated)
///   0 = not a binary request (caller runs normal `parse_i64_list`)
///  -1 = BGEND prefix/CRC mismatch (already printed `ERR BGEND_MISMATCH\n`, caller `continue`s)
template <typename BSlotVecT>
inline int serve_resolve_binary_ids_agx(const StdinBinQueue& bins, const std::string& line,
                                        int admit_slot, const BSlotVecT& bs, size_t n_stages_extra,
                                        std::vector<int64_t>& ids_out) {
    if (!bins.cur_is_bin) return 0;
    ids_out.clear();
    if (bins.cur_is_delta && admit_slot >= 0 && static_cast<size_t>(admit_slot) < bs.size()) {
        int64_t pfx = 0;
        uint32_t hash = 0;
        bool has_hash = false;
        serve_extract_bgend_pfx_agx(line.c_str(), pfx, hash, has_hash);
        const auto& sl = bs[static_cast<size_t>(admit_slot)];
        const std::vector<int32_t>* base_ids = nullptr;
        if (pfx == 0) {
            // Cold delta: payload is the entire prompt.
        } else if (sl.cached && !sl.img && !sl.partial && !sl.tainted) {
            if (static_cast<int64_t>(sl.ids.size()) == pfx &&
                (!has_hash || serve_crc32_prefix_agx(sl.ids.data(), static_cast<size_t>(pfx)) == hash)) {
                base_ids = &sl.ids;
            } else {
                for (const auto& ck : sl.checks) {
                    if (static_cast<int64_t>(ck.ids.size()) == pfx &&
                        ck.stage_parts.size() == n_stages_extra &&
                        (!has_hash || serve_crc32_prefix_agx(ck.ids.data(), static_cast<size_t>(pfx)) == hash)) {
                        base_ids = &ck.ids;
                        break;
                    }
                }
            }
            if (base_ids == nullptr) {
                std::printf("ERR BGEND_MISMATCH\n");
                std::fflush(stdout);
                return -1;
            }
        } else {
            std::printf("ERR BGEND_MISMATCH\n");
            std::fflush(stdout);
            return -1;
        }
        ids_out.reserve((base_ids ? base_ids->size() : 0) + bins.cur_bin.size());
        if (base_ids != nullptr) {
            for (int32_t t : *base_ids) ids_out.push_back(static_cast<int64_t>(t));
        }
        for (int32_t t : bins.cur_bin) ids_out.push_back(static_cast<int64_t>(t));
        return 1;
    }
    ids_out.reserve(bins.cur_bin.size());
    for (int32_t t : bins.cur_bin) ids_out.push_back(static_cast<int64_t>(t));
    return 1;
}

/// Handle `BGENB ` / `BGEND ` / `BGENIB ` prefix alongside `BGEN ` / `BGENI ` at the command dispatch point.
inline bool serve_is_bgen_cmd_agx(const std::string& line, size_t& prefix_len_out, bool& is_img_out) noexcept {
    if (line.rfind("BGEN ", 0) == 0)  { prefix_len_out = 5; is_img_out = false; return true; }
    if (line.rfind("BGENI ", 0) == 0) { prefix_len_out = 6; is_img_out = true;  return true; }
    if (line.rfind("BGENB ", 0) == 0) { prefix_len_out = 6; is_img_out = false; return true; }
    if (line.rfind("BGEND ", 0) == 0) { prefix_len_out = 6; is_img_out = false; return true; }
    if (env().bgeni_binary_ipc && line.rfind("BGENIB ", 0) == 0) {
        prefix_len_out = 7;
        is_img_out = true;
        return true;
    }
    return false;
}

inline constexpr int64_t kBadmitSubcohortDefaultMinToks = 8192;

inline int64_t badmit_subcohort_min_toks_agx() noexcept {
    const char* v = std::getenv("STRATA_BADMIT_SUBCOHORT_MIN_TOKS");
    if (v == nullptr || v[0] == '\0') return kBadmitSubcohortDefaultMinToks;
    const long long n = std::atoll(v);
    return (n > 0) ? static_cast<int64_t>(n) : int64_t{0};
}

inline bool badmit_mixed_swarm_cap_agx() noexcept {
    static const bool cached = []() noexcept {
        const char* v = std::getenv("STRATA_BADMIT_MIXED_SWARM_CAP");
        return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
    }();
    return cached;
}

inline int64_t badmit_subcohort_max_toks_agx() noexcept {
    const char* v = std::getenv("STRATA_BADMIT_SUBCOHORT_MAX_TOKS");
    if (v != nullptr && v[0] != '\0') {
        const long long n = std::atoll(v);
        return (n > 0) ? static_cast<int64_t>(n) : int64_t{0};
    }
    return badmit_mixed_swarm_cap_agx() ? int64_t{16384} : int64_t{0};
}

/// Pure host-testable gate for inter-leader `pump_interleave_fn()` inside Phase-B hierarchical
/// clustered snapshot multicast. Fires ONLY when `mixed_swarm_cap_on` is enabled, decoders are
/// active, and BOTH `!conc_green_active` (never races/deadlocks the concurrent green decode thread)
/// AND `!any_shared_kv_flag` (never evicts pending shared-KV tickets), strictly AFTER `prev_omc0`
/// restore, `drain_conveyor_agx()`, `refill_fn()`, and all stage + MTP stream synchronizations.
inline bool badmit_should_interleave_leader_pump_agx(
    bool mixed_swarm_cap_on, bool conc_green_active, bool any_shared_kv_flag,
    bool has_active_decoders = true) noexcept {
    return mixed_swarm_cap_on && !conc_green_active && !any_shared_kv_flag && has_active_decoders;
}

/// Pure host-testable gate for Phase-1 swarm leader prefill Sarathi routing (`DRR/Sarathi routing`).
/// Armed strictly AFTER `park_slot` and `checkpoint_restore` (hard safety invariant) so
/// yields happen ONLY on whole chunk boundaries after `drain_pipeline` completes.
inline bool badmit_leader_should_use_sarathi_conveyor_agx(
    bool conc_green_active, int64_t sarathi_q_raw, bool has_active_decoders,
    int64_t pfx_seg_n) noexcept {
    return !conc_green_active && sarathi_q_raw > 0 && has_active_decoders &&
           pfx_seg_n > sarathi_q_raw;
}

/// Partition `n_segs` admission segments into streaming sub-cohorts (`[start, end)` ranges).
/// Fails closed to a single pass `[0, n_segs)` when `stream_on` is false, `any_shared_kv` is true
/// (preventing `evict_idle_shared_kv` during inter-subcohort `pump()` from evicting pending subsequent
/// sub-cohort shared-KV pages), or `total_pf_toks` is provided (`>= 0`) and `<= min_pf_toks` (avoids
/// splitting small multi-slot cohorts such as 24x58).
/// When `seg_toks != nullptr` and `max_wave_toks > 0` (`STRATA_BADMIT_SUBCOHORT_MAX_TOKS`), packs
/// token-budgeted waves (`<= max_wave_toks` and `<= subcohort_size` segments, always >= 1 segment/wave).
inline std::vector<std::pair<size_t, size_t>> badmit_plan_subcohort_waves_agx(
    size_t n_segs, bool stream_on, int subcohort_size, bool any_shared_kv = false,
    int64_t total_pf_toks = -1, int64_t min_pf_toks = kBadmitSubcohortDefaultMinToks,
    const std::vector<int64_t>* seg_toks = nullptr, int64_t max_wave_toks = 0) {
    std::vector<std::pair<size_t, size_t>> ranges;
    if (n_segs == 0u) return ranges;
    const size_t step = (subcohort_size > 0) ? static_cast<size_t>(subcohort_size) : n_segs;
    const bool below_tok_gate = (total_pf_toks >= 0 && min_pf_toks > 0 && total_pf_toks <= min_pf_toks);
    const bool use_tok_budget =
        (seg_toks != nullptr && seg_toks->size() == n_segs && max_wave_toks > 0);
    if (!stream_on || any_shared_kv || below_tok_gate || (!use_tok_budget && n_segs <= step)) {
        ranges.emplace_back(0u, n_segs);
        return ranges;
    }
    if (use_tok_budget) {
        size_t lo = 0u;
        while (lo < n_segs) {
            size_t hi = lo;
            int64_t wave_toks = 0;
            while (hi < n_segs && (hi - lo) < step) {
                const int64_t st = std::max<int64_t>(0, (*seg_toks)[hi]);
                if (hi > lo && wave_toks + st > max_wave_toks) break;
                wave_toks += st;
                ++hi;
            }
            if (hi == lo) hi = lo + 1u;
            ranges.emplace_back(lo, hi);
            lo = hi;
        }
        return ranges;
    }
    for (size_t lo = 0u; lo < n_segs; lo += step) {
        ranges.emplace_back(lo, (std::min)(n_segs, lo + step));
    }
    return ranges;
}

/// Per-chunk MTP prefill policy for `BADMIT` (`on_multi_chunk`), enforcing 3D M-RoPE safety on
/// vision-packed cohorts (`STRATA_BADMIT_VISION_PACK=1`):
///   - Pure text cohorts may overlap async MTP on `last_dev` OR on direct BAR1-P2P peer pools
///     (`peer_p2p_async_ok == true`) when `want_async_base` is enabled.
///   - Vision cohorts MUST run synchronously with explicit per-segment 3D M-RoPE (`d_mrope_pf`)
///     rebound on `sm->stream()`, and MUST fail closed (`allow_mtp_prefill = false` -> cell_floor)
///     when `sm_device != last_dev` so `blk.40` never runs 1D scalar RoPE or races `d_mrope_pf`.
struct BadmitMtpChunkPlan {
    bool allow_mtp_prefill = false;
    bool force_sync = false;
    bool bind_3d_mrope = false;
};

inline BadmitMtpChunkPlan badmit_plan_mtp_chunk_agx(bool vision_cohort,
                                                    int sm_device,
                                                    int last_dev,
                                                    bool want_async_base,
                                                    bool peer_p2p_async_ok = false) noexcept {
    BadmitMtpChunkPlan p{};
    if (!vision_cohort) {
        p.allow_mtp_prefill = true;
        const bool can_async = want_async_base && ((sm_device == last_dev) || peer_p2p_async_ok);
        p.force_sync = !can_async;
        p.bind_3d_mrope = false;
        return p;
    }
    if (sm_device != last_dev) {
        p.allow_mtp_prefill = false;
        p.force_sync = true;
        p.bind_3d_mrope = false;
        return p;
    }
    p.allow_mtp_prefill = true;
    p.force_sync = true;
    p.bind_3d_mrope = true;
    return p;
}

// =================================================================================================
// 2. Multi-Stage BADMIT Cohort Admission Driver (Called via 1-line hook in generate.cpp)
// =================================================================================================

inline int badmit_effective_max_inline_agx(int batch_admit_max) noexcept {
    int base = (std::max)(1, batch_admit_max);
    const char* pc = std::getenv("STRATA_PF_PACKED_CONVEYOR");
    const char* mg = std::getenv("STRATA_PP_MICRO_GREEN");
    const bool wide_pack = (pc != nullptr && pc[0] != '\0' && pc[0] != '0') ||
                           (mg != nullptr && mg[0] != '\0' && !(mg[0] == '0' && mg[1] == '\0'));
    if (env().contig_snapshot_clone || wide_pack) {
        base = (std::max)(base, kContigMaxFanout);
    }
    if (!env().badmit_conc_prefill) return base;
    if (env().contig_snapshot_clone || wide_pack) return base;
    const int cap = env().badmit_cold_cap;
    return (cap > 0) ? (std::min)(base, cap) : base;
}

/// Returns true ONLY when a BGBD ticket requests a non-default LoRA scale override while a LoRA is loaded
/// (e.g. vision bypass `lora_scale=0.0` vs active default `0.5`). Default-scale text turns admit in BADMIT.
inline bool serve_badmit_needs_serial_lora_agx(bool has_lora_scale, float req_scale,
                                               bool lora_loaded, float default_scale) noexcept {
    if (!has_lora_scale || !lora_loaded) return false;
    return !std::isfinite(req_scale) || std::fabs(req_scale - default_scale) > 1e-4f;
}

// =================================================================================================
// 1b. Concurrent Green-Context Zero-Drain BADMIT Policy & Cross-GC Fence Guards (conc-green-ctx)
// =================================================================================================

/// Opt-in gate (`STRATA_BADMIT_CONC_GREEN=1` or `STRATA_PP_MICRO_GREEN=1`, default 0, zero `env.hpp` edit):
/// Routes multi-agent `BADMIT` (`sp.run_multi`) onto `green_pool_agx.prefill_cs(s)` with
/// explicit non-blocking CUDA event fences while active slots keep decoding via `pump(true)`.
inline bool badmit_conc_green_env_agx() noexcept {
    const char* v = std::getenv("STRATA_BADMIT_CONC_GREEN");
    if (v != nullptr && v[0] != '\0') return std::atoi(v) != 0;
    const char* mg = std::getenv("STRATA_PP_MICRO_GREEN");
    return mg != nullptr && mg[0] != '\0' && !(mg[0] == '0' && mg[1] == '\0');
}

/// Opt-in Primary-Context Prioritized Concurrent BADMIT (`STRATA_BADMIT_CONC_PRIO=1`, default 0,
/// zero `env.hpp` edit, zero static Green-Context SM carving, +0 B VRAM, 0-ULP).
inline bool badmit_conc_prio_env_agx() noexcept {
    const char* v = std::getenv("STRATA_BADMIT_CONC_PRIO");
    return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
}

/// Opt-in multi-turn warm-prefix + async checkpoint restore unlock under concurrent BADMIT
/// (`STRATA_BADMIT_CONC_ALLOW_WARM_CKPT=1`, default 0, zero `env.hpp` edit).
inline bool badmit_conc_allow_warm_ckpt_env_agx() noexcept {
    const char* v = std::getenv("STRATA_BADMIT_CONC_ALLOW_WARM_CKPT");
    return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
}

/// Optional dynamic prefill slice cap while concurrent decode is live (`STRATA_CONC_PRIO_SLICE=1024|2048`,
/// default 0 = disabled; keeps solo prefill at full T when `g_share_blocked == false`).
inline int64_t badmit_conc_prio_slice_env_agx() noexcept {
    const char* v = std::getenv("STRATA_CONC_PRIO_SLICE");
    if (v == nullptr || v[0] == '\0') return 0;
    const int64_t parsed = std::atoll(v);
    return (parsed > 0) ? parsed : 0;
}

/// Pure CPU-testable effective slice cap resolver for concurrent prefill under `g_share_blocked`.
inline int64_t badmit_conc_resolve_slice_cap_agx(
    int64_t base_cap,
    bool share_blocked,
    bool pp_micro_green_on,
    int64_t pp_micro_green_slice,
    int64_t prio_slice) noexcept {
    if (base_cap <= 0 || !share_blocked) return base_cap;
    int64_t eff = base_cap;
    if (pp_micro_green_on && pp_micro_green_slice > 0) {
        eff = (std::min)(eff, pp_micro_green_slice);
    }
    if (prio_slice > 0) {
        eff = (std::min)(eff, prio_slice);
    }
    return (std::max)(int64_t{1}, eff);
}

/// Guard against banned `STRATA_LORA_D2D_SLABS=1` (must remain 0 under conc-green-ctx).
inline bool badmit_lora_d2d_slabs_env_agx() noexcept {
    const char* v = std::getenv("STRATA_LORA_D2D_SLABS");
    return v != nullptr && std::atoi(v) != 0;
}

enum class BadmitGreenFenceStatus : int {
    kOk = 0,
    kInvalidArgs = 1,
    kSameStreamAlias = 2,
    kCaptureActive = 3,
    kCudaError = 4,
};

/// Pure CPU-testable `#385732` cross-Green-Context fence validator (disjoint streams, zero capture).
inline BadmitGreenFenceStatus badmit_green_fence_streams_check_agx(
    const void* src_stream,
    const void* dst_stream,
    bool src_capturing,
    bool dst_capturing) noexcept {
    if (src_stream == nullptr || dst_stream == nullptr) return BadmitGreenFenceStatus::kInvalidArgs;
    if (src_stream == dst_stream) return BadmitGreenFenceStatus::kSameStreamAlias;
    if (src_capturing || dst_capturing) return BadmitGreenFenceStatus::kCaptureActive;
    return BadmitGreenFenceStatus::kOk;
}

struct BadmitConcGreenGateInput {
    bool env_enabled = false;
    bool batch_admit_enabled = false;
    bool piped = false;
    int  n_pipe = 0;
    bool green_pool_active = false;
    bool primary_prio = false;
    bool green_streams_distinct = false;
    bool piped_concurrent_ok = false;
    bool no_borrow = true;
    bool all_resident = true;
    bool conveyor_pp4_ok = true;
    bool shared_kv_pool_on = false;
    bool lora_d2d_slabs_on = false;
    bool pf_cuda_graph_on = false;
    bool gdn_cow_fork_on = false;
    bool slot_elastic_on = false;
    bool slot_read_ahead_on = false;
    bool pipeline_busy_blocker = false;
    bool any_stream_capturing = false;
    bool header_valid = false;
    int  cohort_k = 0;
    bool all_slots_disjoint = false;
};

struct BadmitConcGreenDecision {
    bool allow_concurrent = false;
    const char* reason = "disabled";
};

/// Pure CPU-testable pre-`pipe_drain()` bypass gate for concurrent zero-drain BADMIT
/// (`STRATA_BADMIT_CONC_GREEN=1`, `STRATA_PP_MICRO_GREEN=1`, or primary-context `STRATA_BADMIT_CONC_PRIO=1`).
/// Fails closed cleanly to `pipe_drain()` on any missing prerequisite or `#385732` capture conflict.
inline BadmitConcGreenDecision evaluate_badmit_conc_green_gate_agx(
    const BadmitConcGreenGateInput& in) noexcept {
    BadmitConcGreenDecision d{};
    if (!in.env_enabled)            { d.reason = "disabled"; return d; }
    if (!in.batch_admit_enabled)    { d.reason = "batch_admit_off"; return d; }
    if (!in.piped || in.n_pipe < 2) { d.reason = "not_piped_multistage"; return d; }
    if (!in.green_pool_active && !in.primary_prio) { d.reason = "green_ctx_inactive"; return d; }
    if (!in.green_streams_distinct) { d.reason = "green_streams_not_distinct"; return d; }
    if (!in.piped_concurrent_ok)    { d.reason = "piped_concurrent_off"; return d; }
    if (!in.no_borrow)              { d.reason = "prefill_borrow_active"; return d; }
    if (!in.all_resident)           { d.reason = "experts_not_all_resident"; return d; }
    if (in.primary_prio && !in.conveyor_pp4_ok) { d.reason = "conveyor_pp4_off"; return d; }
    if (in.shared_kv_pool_on)       { d.reason = "shared_kv_pool_on"; return d; }
    if (in.lora_d2d_slabs_on)       { d.reason = "lora_d2d_slabs_banned"; return d; }
    if (in.pf_cuda_graph_on)        { d.reason = "pf_cuda_graph_on"; return d; }
    if (in.gdn_cow_fork_on)         { d.reason = "gdn_cow_fork_on"; return d; }
    if (in.slot_elastic_on)         { d.reason = "slot_elastic_vmm_on"; return d; }
    if (in.slot_read_ahead_on)      { d.reason = "slot_read_ahead_banned"; return d; }
    if (in.pipeline_busy_blocker)   { d.reason = "pipeline_busy_blocker"; return d; }
    if (in.any_stream_capturing)    { d.reason = "cross_gc_graph_capture_active"; return d; }
    if (!in.header_valid || in.cohort_k < 1) { d.reason = "invalid_header"; return d; }
    if (!in.all_slots_disjoint)     { d.reason = "slot_not_disjoint"; return d; }
    d.allow_concurrent = true;
    d.reason = "ok";
    return d;
}

struct BadmitConcGreenCohortInput {
    bool vision_cohort = false;
    bool any_from_ckpt = false;
    bool any_warm_pfx = false;
    bool allow_warm_pfx = false;
    bool allow_async_ckpt = false;
    bool any_needs_park = false;
    bool park_nonblocking_ok = false;
    bool any_has_bias = false;
    bool any_mtp_busy = false;
    int  n_valid_tickets = 0;
};

/// Pure CPU-testable cohort-level eligibility gate evaluated after parsing all `BGBD` tickets.
/// Under `STRATA_PP_MICRO_GREEN=1` (`allow_warm_pfx=true`, `allow_async_ckpt=true`), warm `pfx > 0`
/// and private-slot `from_ckpt` cohorts are unblocked via non-blocking `warm_piggyback_restore_ckpt_async_agx`
/// (zero `cudaDeviceSynchronize()`, strictly outside CUDA Graph capture). Vision, blocking park-sync,
/// logit-bias, or busy-MTP cohorts still fail closed cleanly back to `pipe_drain()`.
inline BadmitConcGreenDecision evaluate_badmit_conc_green_cohort_agx(
    const BadmitConcGreenCohortInput& in) noexcept {
    BadmitConcGreenDecision d{};
    if (in.n_valid_tickets <= 0) { d.reason = "no_valid_tickets"; return d; }
    if (in.vision_cohort)        { d.reason = "vision_cohort"; return d; }
    if (in.any_from_ckpt && !in.allow_async_ckpt) { d.reason = "checkpoint_restore"; return d; }
    if (in.any_warm_pfx && !in.allow_warm_pfx)    { d.reason = "warm_prefix"; return d; }
    if (in.any_needs_park && !in.park_nonblocking_ok) { d.reason = "park_slot_sync"; return d; }
    if (in.any_has_bias)         { d.reason = "logit_bias_sync"; return d; }
    if (in.any_mtp_busy)         { d.reason = "mtp_wide_busy"; return d; }
    d.allow_concurrent = true;
    d.reason = "ok";
    return d;
}

/// Pure CPU-testable per-stage concurrent stream descriptor unifying Green-Context
/// (`green_pf_streams`) and Primary-Context Prioritized (`primary_pf_streams`) modes.
/// Guarantees `post_fence_green_to_decode` and all `pf_s_k` sites NEVER skip fencing
/// when `green_pool == nullptr` in Primary-Context mode.
struct BadmitConcStreamsAgx {
    bool primary_prio = false;
    std::vector<void*> green_pf_streams;
    std::vector<void*> primary_pf_streams;

    bool has_green_streams(size_t n_stages = 0u) const noexcept {
        const size_t n = (n_stages > 0u) ? n_stages : green_pf_streams.size();
        if (n < 2u || n > 8u || green_pf_streams.size() != n) return false;
        for (size_t k = 0; k < n; ++k) {
            if (green_pf_streams[k] == nullptr) return false;
        }
        return true;
    }

    bool has_primary_streams(size_t n_stages = 0u) const noexcept {
        if (!primary_prio) return false;
        const size_t n = (n_stages > 0u) ? n_stages : primary_pf_streams.size();
        if (n < 2u || n > 8u || primary_pf_streams.size() != n) return false;
        for (size_t k = 0; k < n; ++k) {
            if (primary_pf_streams[k] == nullptr) return false;
        }
        return true;
    }

    bool has_conc_streams(size_t n_stages = 0u) const noexcept {
        return has_green_streams(n_stages) || has_primary_streams(n_stages);
    }

    void* stage_prefill_stream(size_t k, bool green_bound) const noexcept {
        if (green_bound && k < green_pf_streams.size() && green_pf_streams[k] != nullptr) {
            return green_pf_streams[k];
        }
        if (k < primary_pf_streams.size() && primary_pf_streams[k] != nullptr) {
            return primary_pf_streams[k];
        }
        return nullptr;
    }
};

/// Execute per-stage pre-fence (`dec_s_k -> pf_s_k`) or post-fence (`pf_s_k -> dec_s_k`) across all
/// `[0..n_stages)` stages using `streams.stage_prefill_stream(k, green_bound)`.
/// Fails closed if `!streams.has_conc_streams(n_stages)` or any stage stream aliases/is null.
template <typename DevFn, typename DecStreamFn, typename FenceFn>
inline bool badmit_conc_fence_all_stages_agx(
    const BadmitConcStreamsAgx& streams,
    size_t n_stages,
    bool green_bound,
    bool post_fence,
    DevFn&& dev_fn,
    DecStreamFn&& dec_stream_fn,
    FenceFn&& fence_fn) noexcept {
    if (!streams.has_conc_streams(n_stages)) return false;
    for (size_t k = 0; k < n_stages; ++k) {
        void* pf_s_k = streams.stage_prefill_stream(k, green_bound);
        void* dec_s_k = dec_stream_fn(k);
        if (pf_s_k == nullptr || dec_s_k == nullptr || pf_s_k == dec_s_k) return false;
        const int dev_k = dev_fn(k);
        const int slot_idx = (post_fence ? 8 : 0) + static_cast<int>(k);
        void* src_s = post_fence ? pf_s_k : dec_s_k;
        void* dst_s = post_fence ? dec_s_k : pf_s_k;
        if (!fence_fn(slot_idx, dev_k, src_s, dst_s, pf_s_k)) return false;
    }
    return true;
}

/// Settle each valid target slot's own MTP draft (`poll_draft_fn(b)`) STRICTLY BEFORE inspecting
/// `has_wide_job_fn(b)` so already-finished idle target drafts never trigger false `mtp_wide_busy`
/// fail-closed drains.
template <typename SlotAtFn, typename PollDraftFn, typename HasWideJobFn>
inline BadmitConcGreenDecision badmit_conc_settle_and_eval_cohort_agx(
    size_t n_tickets,
    bool pmtp,
    bool check_wide_mtp,
    BadmitConcGreenCohortInput& cin,
    SlotAtFn&& slot_at_fn,
    PollDraftFn&& poll_draft_fn,
    HasWideJobFn&& has_wide_job_fn,
    bool& draft_settle_err_out) noexcept {
    draft_settle_err_out = false;
    if (pmtp) {
        for (size_t i = 0; i < n_tickets; ++i) {
            const int b = slot_at_fn(i);
            if (b < 0) continue;
            if (!poll_draft_fn(b)) {
                draft_settle_err_out = true;
                return BadmitConcGreenDecision{false, "draft_settle_failed"};
            }
        }
    }
    if (check_wide_mtp) {
        for (size_t i = 0; i < n_tickets; ++i) {
            const int b = slot_at_fn(i);
            if (b < 0) continue;
            if (has_wide_job_fn(b)) {
                cin.any_mtp_busy = true;
            }
        }
    }
    return evaluate_badmit_conc_green_cohort_agx(cin);
}

/// Pure eligibility gate for `run_sc_prefill` under `conc_green_active`:
/// MUST route through chunk-major PP2/PP4 conveyor directly and NEVER fall through to
/// `sp.run_multi()->lm_run()` (which calls `cudaMalloc` and deadlocks against live CUDA-Graph decode).
inline bool badmit_conc_sc_conveyor_eligible_agx(
    bool has_multi_stages,
    bool conveyor_pp4_enabled,
    bool vision_cohort,
    bool pre_cow_ok,
    size_t n_segs,
    bool all_segs_valid) noexcept {
    return has_multi_stages && conveyor_pp4_enabled && !vision_cohort && pre_cow_ok &&
           n_segs >= 1u && all_segs_valid;
}

/// Pure CPU-testable gate mirroring `warm_piggyback_restore_ckpt_async_agx` eligibility,
/// including `park_per_device_ring` (`ckpt.dev_tag != 0 && !park_per_device_ring`) and
/// `gdn_l2_compressed` fail-closed protection.
inline bool badmit_conc_warm_ckpt_async_allowed_agx(
    bool badmit_piggyback_warm,
    bool pp_micro_green,
    bool allow_warm_ckpt_env,
    const void* vk_stream,
    uint64_t ckpt_dev_tag,
    bool park_per_device_ring,
    bool has_gdn_defer,
    bool gdn_cow_fork,
    bool replay_ssm_or_state16_no_deltalog,
    bool gdn_l2_compressed = false) noexcept {
    if ((!badmit_piggyback_warm && !pp_micro_green && !allow_warm_ckpt_env) || vk_stream == nullptr) {
        return false;
    }
    if ((ckpt_dev_tag != 0u && !park_per_device_ring) || has_gdn_defer || gdn_cow_fork ||
        replay_ssm_or_state16_no_deltalog || gdn_l2_compressed) {
        return false;
    }
    return true;
}

/// Validates that async warm checkpoint `shared_kv_truncate` NEVER receives a null stream (`dec_s_k`).
inline bool badmit_conc_shared_kv_truncate_stream_ok_agx(
    bool any_shared_kv_flag,
    bool slot_has_shared_kv,
    const void* dec_s_k) noexcept {
    if (!any_shared_kv_flag || !slot_has_shared_kv) return true;
    return dec_s_k != nullptr;
}

// =================================================================================================
// 1c. Vision Cohort Concurrency Gates: Between-Segment Sarathi + Image-Keyed ContigSnapshotClone
// =================================================================================================

inline constexpr size_t kBadmitConveyorMaxStages = 8u;

/// Opt-in between-segment Vision Sarathi conveyor yield (`STRATA_BADMIT_VISION_SARATHI_YIELD=1`,
/// default=0, zero `env.hpp` edit, +0 B VRAM, 0-ULP).
inline bool badmit_vision_sarathi_yield_env_agx() noexcept {
    const char* v = std::getenv("STRATA_BADMIT_VISION_SARATHI_YIELD");
    return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
}

/// Opt-in image-keyed BADMIT ContigSnapshotClone for vision cohorts
/// (`STRATA_BADMIT_VISION_SNAPSHOT_CLONE=1`, default=0, zero `env.hpp` edit, +0 B VRAM, 0-ULP).
/// Requires BOTH `STRATA_CONTIG_SNAPSHOT_CLONE=1` AND `STRATA_CONTIG_SNAPSHOT_IMAGE_KEYS=1`.
inline bool badmit_vision_snapshot_clone_env_agx() noexcept {
    const char* v = std::getenv("STRATA_BADMIT_VISION_SNAPSHOT_CLONE");
    return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
}

/// Fail-closed gate for image-keyed BADMIT vision snapshot cloning:
/// NEVER allows vision snapshot cloning unless ALL THREE flags are explicitly enabled.
inline constexpr bool badmit_vision_snapshot_clone_eligible_agx(
    bool contig_snapshot_clone,
    bool contig_snapshot_image_keys,
    bool vision_snapshot_clone_env) noexcept {
    return contig_snapshot_clone && contig_snapshot_image_keys && vision_snapshot_clone_env;
}

/// Fail-closed MTP snapshot gate: disables `contig_snapshot_mtp` on ALL vision cohorts until
/// MTP snapshot keys carry `image_key_hash` (prevents cross-image draft KV foreign leaks).
inline constexpr bool badmit_vision_snapshot_mtp_allowed_agx(
    bool vision_cohort,
    bool contig_snapshot_mtp) noexcept {
    return !vision_cohort && contig_snapshot_mtp;
}

/// Packed-conveyor eligibility flag for `prefill_run_conveyor_pp4_agx`:
/// ALWAYS `false` on vision cohorts so vision segments route strictly through the chunk-major
/// between-segment conveyor (`!has_vision_seg` mid-segment split guard preserved).
inline constexpr bool badmit_vision_conveyor_check_packed_agx(
    bool vision_cohort,
    size_t n_segs) noexcept {
    return !vision_cohort && n_segs >= 2u;
}

/// Explicit `prefill_conveyor_pp4_eligible_agx` safety gate for vision cohorts before
/// `badmit_driver.hpp` directly invokes `prefill_run_conveyor_pp4_agx` (between-segment Sarathi
/// yield and declined multi-prompt read fallback). Fails closed on ANY violated precondition.
template <typename SegT>
inline bool badmit_vision_sarathi_conveyor_eligible_agx(
    bool vision_sarathi_yield_env,
    bool has_next_stage,
    bool has_hand_in,
    bool has_taps,
    bool has_stage0_embd_rows,
    bool badmit_vision_pack,
    bool mrope_decoupled_prefill,
    bool mrope_force_global,
    int  pf_cuda_graph,
    const std::vector<SegT>& segs,
    size_t max_stages = kBadmitConveyorMaxStages) noexcept {
    if (!vision_sarathi_yield_env) return false;
    if (!has_next_stage || has_hand_in || has_taps || has_stage0_embd_rows) return false;
    if (segs.size() < 2u) return false;
    if (!badmit_vision_pack || !mrope_decoupled_prefill || mrope_force_global || pf_cuda_graph > 0) {
        return false;
    }
    for (const auto& sg : segs) {
        if (sg.tokens == nullptr || sg.n <= 0) return false;
        if (sg.stage_ss.size() > max_stages) return false;
        if constexpr (requires { sg.embd_rows; sg.mrope_table; sg.mrope_cells; sg.pos0; }) {
            if (sg.embd_rows == nullptr || sg.mrope_table == nullptr ||
                sg.pos0 < 0 || sg.mrope_cells < sg.pos0 + sg.n) {
                return false;
            }
        } else {
            return false;
        }
    }
    return true;
}

#ifndef STRATA_BADMIT_CPU_STANDALONE

inline uint64_t badmit_fnv1a_agx(const void* data, size_t n, uint64_t h = 14695981039346656037ULL) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

inline bool badmit_load_vision_embeddings_agx(
    VisionShmRequestLease& lease,
    const std::string& emb_uri,
    int64_t n_embd,
    const std::vector<int64_t>& ids,
    int64_t image_pad_id,
    int64_t cells,
    const std::vector<uint64_t>& img_keys,
    std::vector<float>& img_rows,
    std::vector<int32_t>& mrope_host,
    std::vector<const float*>& row_ptr,
    std::vector<strata::core::ConversationImageKey>& req_imgs,
    std::string& ve) noexcept {
    const int64_t n = static_cast<int64_t>(ids.size());
    if (n < 2 || n > cells || n_embd < 1) {
        ve = "vision prompt exceeds position table";
        return false;
    }
    try {
    row_ptr.assign(static_cast<size_t>(n), nullptr);
    mrope_host.assign(static_cast<size_t>(cells) * 3u, 0);
    req_imgs.clear();
    img_rows.clear();
    ve.clear();
    if (serve_try_load_vision_shm_agx(lease, emb_uri, n_embd, ids, image_pad_id, cells,
                                      img_keys, mrope_host, row_ptr, req_imgs, ve)) {
        return ve.empty();
    }
    if (!ve.empty()) return false;

    struct ImgRec { int64_t n, nx, ny; size_t off; };
    std::vector<ImgRec> imgs;
    std::unique_ptr<std::FILE, decltype(&std::fclose)> f(std::fopen(emb_uri.c_str(), "rb"), &std::fclose);
    if (!f) {
        ve = "cannot open " + emb_uri;
        return false;
    }
    int64_t total_img_rows = 0;
    while (ve.empty()) {
        int32_t hdr[5]{};
        const size_t got = std::fread(hdr, sizeof(int32_t), 5, f.get());
        if (got == 0) break;
        if (got != 5 || hdr[0] != 0x31455653 || hdr[1] < 1 || hdr[2] < 1 || hdr[3] < 1 ||
            hdr[4] < 1 || hdr[1] > cells || total_img_rows > cells - hdr[1] ||
            static_cast<int64_t>(hdr[2]) * hdr[3] != hdr[1] || hdr[4] != static_cast<int32_t>(n_embd)) {
            ve = "bad vision embeddings record";
            break;
        }
        const size_t off = img_rows.size();
        const uint64_t h1 = static_cast<uint64_t>(hdr[1]);
        const uint64_t h4 = static_cast<uint64_t>(hdr[4]);
        if (h1 > (static_cast<uint64_t>(SIZE_MAX) / sizeof(float)) / h4) {
            ve = "vision embeddings record size overflow";
            break;
        }
        const size_t cnt = static_cast<size_t>(h1 * h4);
        if (cnt > SIZE_MAX - off) {
            ve = "vision embeddings buffer size overflow";
            break;
        }
        img_rows.resize(off + cnt);
        if (std::fread(img_rows.data() + off, sizeof(float), cnt, f.get()) != cnt) {
            ve = "short vision embeddings file";
            break;
        }
        total_img_rows += hdr[1];
        imgs.push_back({hdr[1], hdr[2], hdr[3], off});
    }
    f.reset();
    if (!ve.empty()) return false;

    auto put = [&](int64_t c, int64_t t, int64_t h, int64_t w) {
        mrope_host[static_cast<size_t>(c) * 3u]      = static_cast<int32_t>(t);
        mrope_host[static_cast<size_t>(c) * 3u + 1u] = static_cast<int32_t>(h);
        mrope_host[static_cast<size_t>(c) * 3u + 2u] = static_cast<int32_t>(w);
    };
    int64_t p = 0, i = 0;
    size_t k = 0;
    while (ve.empty() && i < n) {
        if (ids[static_cast<size_t>(i)] != image_pad_id) { put(i, p, p, p); ++p; ++i; continue; }
        if (k >= imgs.size()) { ve = "prompt has more images than embeddings"; break; }
        const ImgRec& im = imgs[k++];
        const int64_t grid[3] = {im.n, im.nx, im.ny};
        uint64_t h = badmit_fnv1a_agx(grid, sizeof grid);
        if (img_keys.size() == imgs.size()) {
            h = badmit_fnv1a_agx(&img_keys[k - 1], sizeof(uint64_t), h);
        } else {
            h = badmit_fnv1a_agx(img_rows.data() + im.off,
                                 static_cast<size_t>(im.n) * static_cast<size_t>(n_embd) * sizeof(float), h);
        }
        req_imgs.push_back({i, h});
        for (int64_t j = 0; j < im.n && ve.empty(); ++j) {
            if (i + j >= n || ids[static_cast<size_t>(i + j)] != image_pad_id) {
                ve = "image row count mismatches image_pad tokens";
            }
        }
        for (int64_t j = 0; j < im.n && ve.empty(); ++j) {
            const int64_t y = j / im.nx, x = j % im.nx;
            put(i + j, p, p + y, p + x);
            row_ptr[static_cast<size_t>(i + j)] = img_rows.data() + im.off + static_cast<size_t>(j) * static_cast<size_t>(n_embd);
        }
        i += im.n;
        p += (std::max)(im.nx, im.ny);
    }
    if (ve.empty() && k != imgs.size()) ve = "embeddings file has more images than prompt";
    if (ve.empty() && n > 0 && ids[static_cast<size_t>(n - 1)] == image_pad_id) ve = "prompt cannot end in image";
    for (int64_t c = n; ve.empty() && c < cells; ++c) put(c, p + (c - n), p + (c - n), p + (c - n));
    return ve.empty();
    } catch (...) {
        ve = "out of memory loading vision embeddings";
        return false;
    }
}

struct BadmitNoopInterleave {
    void operator()() const noexcept {}
};

/// Runtime context for concurrent zero-drain BADMIT (`STRATA_BADMIT_CONC_GREEN=1`,
/// `STRATA_PP_MICRO_GREEN=1`, or primary-context `STRATA_BADMIT_CONC_PRIO=1`).
struct BadmitConcGreenCtx {
    bool bypass_active = false;
    bool pp_micro_green = false;
    bool primary_prio = false;
    const GreenPartitionPoolAgx* green_pool = nullptr;
    void* main_cs = nullptr;
    BadmitConcStreamsAgx streams{};
    bool* pump_fatal_out = nullptr;
    std::function<bool()> decode_active_fn;
    std::function<bool()> fallback_drain_fn;
    std::function<bool(int)> slot_needs_park_fn;
    std::function<void(int)> conc_green_park_fn;
    std::function<bool(int)> slot_poll_draft_fn;
    std::function<bool(const std::function<bool(std::string&)>&, std::string&, bool&)> run_concurrent_fn;

    bool has_green_streams(size_t n_stages = 0u) const noexcept {
        if (green_pool != nullptr && green_pool->active()) {
            const size_t n = (n_stages > 0u) ? n_stages : green_pool->size();
            return n >= 2u && n <= 8u && green_pool->size() == n;
        }
        return streams.has_green_streams(n_stages);
    }

    bool has_conc_streams(size_t n_stages = 0u) const noexcept {
        return has_green_streams(n_stages) || streams.has_primary_streams(n_stages);
    }

    void* stage_prefill_stream(size_t k, bool green_bound) const noexcept {
        if (green_bound && green_pool != nullptr && green_pool->active() && k < green_pool->size()) {
            return green_pool->prefill_cs(k);
        }
        if (void* s = streams.stage_prefill_stream(k, green_bound); s != nullptr) {
            return s;
        }
        return (k == 0u) ? main_cs : nullptr;
    }
};

/// Pre-`pipe_drain()` bypass gate for concurrent zero-drain BADMIT (`generate.cpp` main loop).
/// Supports BOTH Green-Context mode (`STRATA_BADMIT_CONC_GREEN=1` / `STRATA_PP_MICRO_GREEN=1`)
/// AND Primary-Context Prioritized mode (`STRATA_BADMIT_CONC_PRIO=1`, zero static SM carving).
/// Enforces disjoint `pf_s != dec_s`, zero active CUDA Graph capture (`#385732`), `no_borrow`,
/// `all_resident` across `[0..n_pipe-1]`, `!any_shared_kv`, `!pf_cuda_graph`, `conveyor_pp4_ok`,
/// and slot disjointness from all active/in-flight decode groups.
template <typename BSlotVec, typename PGroupVec, typename StageDevFn, typename StageDecStreamFn,
          typename StagePfStreamFn>
inline bool serve_try_bypass_pipe_drain_badmit_green_agx(
    const std::string& line,
    bool piped,
    int n_pipe,
    const GreenPartitionPoolAgx& green_pool,
    bool piped_concurrent_ok,
    bool any_shared_kv,
    bool slot_kv_elastic,
    bool slot_gdn_elastic,
    bool pipe_skv_drain,
    bool pipe_skv_uploads,
    bool in_prompt_read,
    bool prefill_head_alias,
    bool nan_flush,
    bool adapt_busy,
    const BSlotVec& bs,
    const PGroupVec& pg,
    StageDevFn&& stage_dev_fn,
    StageDecStreamFn&& stage_dec_stream_fn,
    StagePfStreamFn&& stage_pf_stream_fn,
    bool slot_read_ahead_on = false,
    bool no_borrow = true,
    bool all_resident = true,
    bool conveyor_pp4_ok = true) noexcept {
    const bool want_green = badmit_conc_green_env_agx();
    const bool want_prio = badmit_conc_prio_env_agx();
    if (!want_green && !want_prio) return false;
    if (line.rfind("BADMIT ", 0) != 0) return false;
    if (!piped || n_pipe < 2 || n_pipe > 8) return false;

    const int n_slots = static_cast<int>(bs.size());
    const int eff_max_k = badmit_effective_max_inline_agx(env().batch_admit_max);
    BadmitHeader hdr{};
    const bool hdr_ok = serve_parse_badmit_header_agx(line, eff_max_k, n_slots, hdr);

    bool all_disjoint = hdr_ok && hdr.k >= 1;
    if (all_disjoint) {
        for (int b : hdr.slots) {
            const auto& sl = bs[static_cast<size_t>(b)];
            if (sl.active || sl.partial || sl.shared_kv_release_pending) {
                all_disjoint = false;
                break;
            }
            for (const auto& G : pg) {
                if (!G.inflight) continue;
                for (int t = 0; t < G.S; ++t) {
                    if (G.rows[t] == b) {
                        all_disjoint = false;
                        break;
                    }
                }
                if (!all_disjoint) break;
            }
            if (!all_disjoint) break;
        }
    }

    const bool pool_ok = green_pool.active() && green_pool.size() == static_cast<size_t>(n_pipe);
    const bool use_primary_prio = !pool_ok && want_prio;
    bool streams_distinct = (pool_ok || use_primary_prio);
    int cap_devs[16] = {};
    void* cap_streams[16] = {};
    int n_cap = 0;
    if (streams_distinct) {
        for (int k = 0; k < n_pipe; ++k) {
            void* pf_s = pool_ok ? green_pool.prefill_cs(static_cast<size_t>(k))
                                 : stage_pf_stream_fn(k);
            void* dec_s = stage_dec_stream_fn(k);
            if (pf_s == nullptr || dec_s == nullptr || pf_s == dec_s) {
                streams_distinct = false;
                break;
            }
            const int dev_k = stage_dev_fn(k);
            cap_devs[n_cap] = dev_k;
            cap_streams[n_cap] = pf_s;
            ++n_cap;
            cap_devs[n_cap] = dev_k;
            cap_streams[n_cap] = dec_s;
            ++n_cap;
        }
    }
    const bool any_capturing =
        streams_distinct ? green_any_stream_capturing_agx(cap_devs, cap_streams, n_cap) : false;

    BadmitConcGreenGateInput in{};
    in.env_enabled            = true;
    in.batch_admit_enabled    = env().batch_admit;
    in.piped                  = piped;
    in.n_pipe                 = n_pipe;
    in.green_pool_active      = pool_ok;
    in.primary_prio           = use_primary_prio;
    in.green_streams_distinct = streams_distinct;
    in.piped_concurrent_ok    = piped_concurrent_ok;
    in.no_borrow              = no_borrow;
    in.all_resident           = all_resident;
    in.conveyor_pp4_ok        = conveyor_pp4_ok;
    in.shared_kv_pool_on      = any_shared_kv;
    in.lora_d2d_slabs_on      = badmit_lora_d2d_slabs_env_agx();
    in.pf_cuda_graph_on       = (prefill_env().pf_cuda_graph > 0);
    in.gdn_cow_fork_on        = env().gdn_cow_fork;
    in.slot_elastic_on        = (slot_kv_elastic || slot_gdn_elastic);
    in.slot_read_ahead_on     = slot_read_ahead_on;
    in.pipeline_busy_blocker  = (pipe_skv_drain || pipe_skv_uploads || in_prompt_read ||
                                 prefill_head_alias || nan_flush || adapt_busy);
    in.any_stream_capturing   = any_capturing;
    in.header_valid           = hdr_ok;
    in.cohort_k               = hdr.k;
    in.all_slots_disjoint     = all_disjoint;
    const auto dec = evaluate_badmit_conc_green_gate_agx(in);
    if (!dec.allow_concurrent) {
        static std::atomic<int> s_gate_miss_logs{0};
        if (s_gate_miss_logs.fetch_add(1, std::memory_order_relaxed) < 16) {
            std::fprintf(stderr, "strata-agx badmit conc gate_miss: reason=%s prio=%d piped=%d n_pipe=%d pool=%d(%zu) distinct=%d conc_ok=%d noborr=%d all_res=%d conv=%d skv=%d lora=%d pf_g=%d gdn_cow=%d elastic=%d busy=%d(skvd=%d,skvu=%d,inpr=%d,ha=%d,nf=%d,ab=%d) cap=%d hdr=%d k=%d disj=%d\n",
                         dec.reason, (int) use_primary_prio, (int) piped, n_pipe, (int) pool_ok, green_pool.size(),
                         (int) streams_distinct, (int) piped_concurrent_ok, (int) no_borrow, (int) all_resident,
                         (int) conveyor_pp4_ok, (int) any_shared_kv,
                         (int) in.lora_d2d_slabs_on, (int) in.pf_cuda_graph_on, (int) in.gdn_cow_fork_on,
                         (int) in.slot_elastic_on, (int) in.pipeline_busy_blocker,
                         (int) pipe_skv_drain, (int) pipe_skv_uploads, (int) in_prompt_read,
                         (int) prefill_head_alias, (int) nan_flush, (int) adapt_busy,
                         (int) any_capturing, (int) hdr_ok, hdr.k, (int) all_disjoint);
        }
    }
    return dec.allow_concurrent;
}

template <typename BSlotVecT, typename BSlotSsT, typename StagesVecT, typename SlotMtpVecT,
          typename SfxVecT, typename VerifierT, typename PrefillT, typename LendFn, typename RefillFn,
          typename ParkSlotFn, typename EnsureGdnFn, typename EnsureKvFn, typename CkptRestoreFn,
          typename EvictSkvFn, typename SettleFn, typename PumpInterleaveFn = BadmitNoopInterleave>
inline bool serve_handle_badmit_cohort_agx(
    const std::string& line, std::mutex& in_mu, std::condition_variable& in_cv,
    std::deque<std::string>& in_lines, bool& in_eof, StdinBinQueue& bins,
    BSlotVecT& bs, BSlotSsT& bslot_ss, StagesVecT& stages,
    VerifierT& ver, PrefillT& sp, PrefillT& last_pf,
    SlotMtpVecT& slot_mtp, GroupMtpStageState& grp_mtp, SfxVecT& slot_sfx,
    const strata::core::ModelGeometry& g, const strata::core::ModelGeometry& draft_geometry,
    int64_t n_vocab, int64_t max_context, bool batch_mtp, bool batch_df2, bool pmtp, bool plk,
    bool cvec_cached, uint64_t& slot_cache_clock, uint64_t& next_batch_gen,
    LendFn&& lend_fn, RefillFn&& refill_fn, ParkSlotFn&& park_slot_fn,
    EnsureGdnFn&& ensure_slot_gdn_fn, EnsureKvFn&& ensure_slot_kv_fn,
    CkptRestoreFn&& checkpoint_restore_fn, EvictSkvFn&& evict_skv_fn, SettleFn&& pmtp_settle_fn,
    PumpInterleaveFn&& pump_interleave_fn = BadmitNoopInterleave{},
    bool vision_enabled = false, int64_t image_pad_id = 248056, bool any_shared_kv_flag = false,
    BadmitConcGreenCtx* conc_green_ctx = nullptr) {
    if (line.rfind("BADMIT ", 0) != 0) return false;
    using Clock = std::chrono::steady_clock;
    const auto ba_t0 = Clock::now();

    auto badmit_err = [](const char* why) {
        std::printf("ERR BADMIT %s\n", why);
        std::fflush(stdout);
    };
    auto parse_badmit_k_hint = [](const std::string& hdr_line) -> size_t {
        const char* p = hdr_line.c_str() + 7;  // after "BADMIT "
        while (*p == ' ' || *p == '\t') ++p;
        if (*p < '0' || *p > '9') return 0;
        char* ep = nullptr;
        const unsigned long long k = std::strtoull(p, &ep, 10);
        if (ep == p || k == 0 || k > 128) return 0;
        return static_cast<size_t>(k);
    };
    auto drain_queued_bgbd = [&](size_t max_n,
                                 std::vector<std::string>* out_lines = nullptr,
                                 std::vector<std::vector<int32_t>>* out_bins = nullptr) -> size_t {
        if (max_n == 0) return 0;
        std::unique_lock<std::mutex> lk(in_mu);
        auto have_bgbd = [&]() -> size_t {
            size_t cnt = 0;
            for (const std::string& l : in_lines) {
                if ((l.rfind("BGBD ", 0) != 0 && l.rfind("BGBDI ", 0) != 0) || cnt == max_n) break;
                ++cnt;
            }
            return cnt;
        };
        in_cv.wait(lk, [&] {
            const size_t h = have_bgbd();
            if (h == max_n || in_eof) return true;
            if (in_lines.size() > h) return true;
            return false;
        });
        const size_t take = have_bgbd();
        for (size_t i = 0; i < take; ++i) {
            std::string bl = std::move(in_lines.front());
            in_lines.pop_front();
            std::vector<int32_t> bb;
            if (!bins.q.empty()) {
                bb = std::move(bins.q.front());
                bins.q.pop_front();
            }
            if (out_lines) (*out_lines)[i] = std::move(bl);
            if (out_bins) (*out_bins)[i] = std::move(bb);
        }
        return take;
    };
    if (!env().batch_admit) {
        (void) drain_queued_bgbd(parse_badmit_k_hint(line));
        badmit_err("disabled (set STRATA_BATCH_ADMIT=1)");
        return true;
    }
    const int eff_max_k = badmit_effective_max_inline_agx(env().batch_admit_max);
    BadmitHeader hdr;
    const char* why = nullptr;
    if (!serve_parse_badmit_header_agx(line, eff_max_k, static_cast<int>(bs.size()), hdr, &why)) {
        (void) drain_queued_bgbd(parse_badmit_k_hint(line));
        badmit_err(why ? why : "bad header");
        return true;
    }
    const size_t bn = static_cast<size_t>(hdr.k);
    for (int b : hdr.slots) {
        if (bs[static_cast<size_t>(b)].active) {
            (void) drain_queued_bgbd(bn);
            badmit_err("a slot is busy");
            return true;
        }
    }

    // Atomically collect all K `BGBD` lines + binary payloads under `in_mu`.
    std::vector<std::string> blines(bn);
    std::vector<std::vector<int32_t>> bbins(bn);
    if (drain_queued_bgbd(bn, &blines, &bbins) < bn) {
        badmit_err("missing BGBD lines");
        return true;
    }

    // Parse & validate each ticket independently so a single bad/mismatched slot never stalls its peers.
    struct Ticket {
        int b = -1;
        BgbdParsed p{};
        bool ok = false;
        bool mismatch = false;
        std::string fail_reason;
        strata::kernels::SamplerParams sp{};
        std::vector<float> bias;
        std::vector<int64_t> all;
        size_t delta = 0;
        using CkptT = typename decltype(bs[0].checks)::value_type;
        const CkptT* from_ckpt = nullptr;
        int64_t orig_pfx = 0;
        bool mtp_prefilled = false;
        bool mtp_prefill_failed = false;
        bool contig_cloned = false;
        bool mtp_contig_cloned = false;
        bool mtp_async_used = false;
        bool emitted = false;
        VisionShmRequestLease vis_lease;
        std::vector<float> vis_img_rows;
        std::vector<int32_t> vis_mrope_host;
        std::vector<const float*> vis_row_ptr;
        std::vector<strata::core::ConversationImageKey> vis_req_imgs;
        std::vector<ContigImageSpan> vis_spans;
        bool vis_spans_ok = false;
        bool vis_delta_clean = false;
        int32_t vis_mrope_delta = 0;
        int32_t vis_bcell = -1;
        int32_t vis_bt = 0;
        int32_t vis_bh = 0;
        int32_t vis_bw = 0;
    };
    std::vector<Ticket> tk(bn);
    size_t n_vision_tickets = 0;
    for (size_t i = 0; i < bn; ++i) {
        Ticket& t = tk[i];
        t.b = hdr.slots[i];
        if (!serve_parse_bgbd_line_agx(blines[i], t.p) || t.p.slot != t.b) {
            t.fail_reason = "bad BGBD line";
            continue;
        }
        if (t.p.is_vision) ++n_vision_tickets;
        if (serve_badmit_needs_serial_lora_agx(t.p.has_lora_scale, t.p.lora_scale,
                                               LoraRuntime::instance().loaded(),
                                               LoraRuntime::instance().default_scale())) {
            // Non-default lora_scale override (e.g. vision 0.0) falls back to serial BGENB where ScopedLoraScaleGuard isolates it.
            t.fail_reason = "lora_scale_serial";
            continue;
        }
        const auto& sl = bs[static_cast<size_t>(t.b)];
        if (t.p.pfx == 0) {
            t.all.reserve(bbins[i].size());
            for (int32_t tok : bbins[i]) t.all.push_back(static_cast<int64_t>(tok));
            t.delta = bbins[i].size();
        } else if (t.p.is_vision) {
            t.fail_reason = "vision_pack_requires_cold_pfx0";
            continue;
        } else {
            if (!sl.cached || sl.img || sl.partial || sl.tainted) {
                t.mismatch = true;
                continue;
            }
            const std::vector<int32_t>* base_ids = nullptr;
            if (static_cast<int64_t>(sl.ids.size()) == t.p.pfx &&
                (!t.p.has_hash || serve_crc32_prefix_agx(sl.ids.data(), static_cast<size_t>(t.p.pfx)) == t.p.pfx_hash)) {
                base_ids = &sl.ids;
                t.from_ckpt = nullptr;
            } else {
                for (const auto& ck : sl.checks) {
                    if (static_cast<int64_t>(ck.ids.size()) == t.p.pfx &&
                        ck.stage_parts.size() == stages.size() &&
                        (!t.p.has_hash || serve_crc32_prefix_agx(ck.ids.data(), static_cast<size_t>(t.p.pfx)) == t.p.pfx_hash)) {
                        base_ids = &ck.ids;
                        t.from_ckpt = &ck;
                        break;
                    }
                }
            }
            if (base_ids == nullptr) {
                t.mismatch = true;
                continue;
            }
            t.all.reserve(base_ids->size() + bbins[i].size());
            for (int32_t tok : *base_ids) t.all.push_back(static_cast<int64_t>(tok));
            for (int32_t tok : bbins[i]) t.all.push_back(static_cast<int64_t>(tok));
            t.delta = bbins[i].size();
        }
        if (t.all.size() < 2) { t.fail_reason = "empty prompt"; continue; }
        if (static_cast<int64_t>(t.all.size()) + 2 > max_context) { t.fail_reason = "exceeds context"; continue; }
        if (t.p.has_bias) {
            std::string berr;
            if (!strata::core::parse_logit_bias(t.p.bias_text, static_cast<int>(n_vocab), t.bias, berr)) {
                t.fail_reason = berr;
                continue;
            }
        }
        t.sp.greedy = t.p.temperature <= 0.0f;
        t.sp.temperature = t.p.temperature;
        t.sp.top_p = t.p.top_p;
        t.sp.top_k = t.p.top_k;
        t.sp.seed = t.p.seed ? t.p.seed
                             : static_cast<unsigned long long>(Clock::now().time_since_epoch().count());
        t.sp.min_p = std::clamp(t.p.min_p, 0.0f, 1.0f);
        t.sp.penalty_last_n = (std::max)(t.p.penalty_last_n, 0);
        t.sp.penalty_repeat = t.p.penalty_repeat;
        t.sp.penalty_freq = t.p.penalty_freq;
        t.sp.penalty_present = t.p.penalty_present;
        t.sp.counter = 0;
        t.orig_pfx = t.p.pfx;
        t.ok = true;
    }

    // Dedicated vision-only cohort guard (`STRATA_BADMIT_VISION_PACK=1`):
    // Never mix text + vision in the same BADMIT; require decoupled M-RoPE + valid embeddings & 3D table.
    const bool vision_cohort = (n_vision_tickets > 0u);
    if (vision_cohort) {
        const bool cohort_allowed =
            env().badmit_vision_pack && vision_enabled && env().mrope_decoupled_prefill &&
            !mrope_decoupled_force_global_agx() && !any_shared_kv_flag &&
            (n_vision_tickets == bn) &&
            (static_cast<int>(bn) <= env().badmit_vision_pack_max);
        if (!cohort_allowed) {
            for (size_t i = 0; i < bn; ++i) {
                tk[i].ok = false;
                tk[i].fail_reason = "vision_pack_declined";
            }
        } else {
            for (size_t i = 0; i < bn; ++i) {
                Ticket& t = tk[i];
                if (!t.ok) continue;
                std::string ve;
                const int64_t n_i = static_cast<int64_t>(t.all.size());
                if (!badmit_load_vision_embeddings_agx(
                        t.vis_lease, t.p.emb_uri, g.n_embd, t.all, image_pad_id, max_context,
                        t.p.img_keys, t.vis_img_rows, t.vis_mrope_host, t.vis_row_ptr, t.vis_req_imgs, ve)) {
                    t.ok = false;
                    t.fail_reason = ve.empty() ? "vision_pack_load_failed" : ve;
                    continue;
                }
                if (mrope_decoupled_compute_delta_agx(t.all, image_pad_id, t.vis_mrope_host,
                                                      n_i, g.idx_block, t.vis_mrope_delta)) {
                    t.vis_delta_clean = true;
                } else {
                    t.vis_delta_clean = false;
                    const int64_t blk = (std::max)(int64_t{1}, g.idx_block);
                    const int64_t bcell = ((n_i - 1) / blk) * blk;
                    const int64_t cells = static_cast<int64_t>(t.vis_mrope_host.size() / 3u);
                    if (!mrope_decoupled_compute_post_prompt_delta_agx(t.vis_mrope_host, n_i, t.vis_mrope_delta) ||
                        bcell < 0 || bcell >= cells) {
                        t.ok = false;
                        t.fail_reason = "vision_pack_mrope_declined";
                        continue;
                    }
                    const size_t boff = static_cast<size_t>(bcell) * 3u;
                    t.vis_bcell = static_cast<int32_t>(bcell);
                    t.vis_bt = t.vis_mrope_host[boff];
                    t.vis_bh = t.vis_mrope_host[boff + 1u];
                    t.vis_bw = t.vis_mrope_host[boff + 2u];
                }
            }
        }
    }

    // Concurrent zero-drain BADMIT (`STRATA_BADMIT_CONC_GREEN=1` / `STRATA_PP_MICRO_GREEN=1` /
    // Primary-Context `STRATA_BADMIT_CONC_PRIO=1`):
    // Settle this cohort's own idle target slots' MTP drafts BEFORE checking `slot_has_wide_job`,
    // validate parsed cohort tickets, and establish explicit non-blocking pre-prefill CUDA event
    // fences (`decode_stream[k] -> pf_s_k`, strictly outside CUDA Graph capture per #385732).
    // Any disqualifier fails closed cleanly back to `pipe_drain()`.
    bool conc_green_active =
        (conc_green_ctx != nullptr && conc_green_ctx->bypass_active &&
         conc_green_ctx->has_conc_streams(bslot_ss.size()) &&
         bslot_ss.size() >= 2u && bslot_ss.size() <= 8u &&
         static_cast<bool>(conc_green_ctx->run_concurrent_fn));
    bool conc_green_skip_settle_empty = false;
    auto fail_closed_to_drain = [&]() -> bool {
        conc_green_active = false;
        if (conc_green_ctx != nullptr && conc_green_ctx->bypass_active) {
            conc_green_ctx->bypass_active = false;
            if (conc_green_ctx->fallback_drain_fn && !conc_green_ctx->fallback_drain_fn()) {
                if (conc_green_ctx->pump_fatal_out != nullptr) *conc_green_ctx->pump_fatal_out = true;
                return false;
            }
        }
        return true;
    };
    if (conc_green_active) {
        BadmitConcGreenCohortInput cin{};
        const bool allow_warm_ckpt =
            conc_green_ctx->pp_micro_green || badmit_conc_allow_warm_ckpt_env_agx();
        cin.vision_cohort = vision_cohort;
        cin.allow_warm_pfx = allow_warm_ckpt;
        cin.allow_async_ckpt = allow_warm_ckpt && !any_shared_kv_flag && !env().gdn_cow_fork;
        cin.park_nonblocking_ok = static_cast<bool>(conc_green_ctx->conc_green_park_fn);
        for (size_t i = 0; i < bn; ++i) {
            const Ticket& t = tk[i];
            if (!t.ok) continue;
            ++cin.n_valid_tickets;
            if (t.from_ckpt != nullptr) cin.any_from_ckpt = true;
            if (t.p.pfx > 0) cin.any_warm_pfx = true;
            if (!t.bias.empty() || !bs[static_cast<size_t>(t.b)].pad_bias_free) cin.any_has_bias = true;
            if ((t.p.pfx == 0 || t.from_ckpt != nullptr) &&
                bs[static_cast<size_t>(t.b)].cached && conc_green_ctx->slot_needs_park_fn &&
                conc_green_ctx->slot_needs_park_fn(t.b)) {
                cin.any_needs_park = true;
            }
        }
        bool draft_settle_err = false;
        const auto cdec = badmit_conc_settle_and_eval_cohort_agx(
            bn,
            pmtp && static_cast<bool>(conc_green_ctx->slot_poll_draft_fn),
            batch_mtp && !batch_df2,
            cin,
            [&](size_t i) -> int { return tk[i].ok ? tk[i].b : -1; },
            [&](int b) -> bool { return conc_green_ctx->slot_poll_draft_fn(b); },
            [&](int b) -> bool { return grp_mtp.slot_has_wide_job(b); },
            draft_settle_err);
        if (draft_settle_err) {
            badmit_err("draft settlement failed");
            return true;
        }
        if (!cdec.allow_concurrent) {
            static std::atomic<int> s_cohort_miss_logs{0};
            if (s_cohort_miss_logs.fetch_add(1, std::memory_order_relaxed) < 16) {
                std::fprintf(stderr, "strata-agx badmit conc cohort_miss: reason=%s prio=%d n_valid=%d vis=%d ckpt=%d warm=%d park=%d park_nb=%d bias=%d mtp_busy=%d\n",
                             cdec.reason, (int) conc_green_ctx->primary_prio, cin.n_valid_tickets,
                             (int) cin.vision_cohort, (int) cin.any_from_ckpt,
                             (int) cin.any_warm_pfx, (int) cin.any_needs_park, (int) cin.park_nonblocking_ok,
                             (int) cin.any_has_bias, (int) cin.any_mtp_busy);
            }
            if (cin.n_valid_tickets == 0) {
                conc_green_active = false;
                conc_green_skip_settle_empty = true;
            } else if (!fail_closed_to_drain()) {
                return true;
            }
        }
    }
    if (conc_green_active) {
        // Pre-prefill explicit CUDA event fence: order any deferred decode commits on
        // `decode_stream[k]` strictly before `pf_s_k` touches target slots.
        const bool pre_green_bound =
            conc_green_ctx->has_green_streams(bslot_ss.size()) &&
            green_idle_aware_bind_prefill_agx(
                conc_green_ctx->pp_micro_green, true,
                (!conc_green_ctx->decode_active_fn) || conc_green_ctx->decode_active_fn(), false);
        const bool pre_fence_ok = badmit_conc_fence_all_stages_agx(
            conc_green_ctx->streams, bslot_ss.size(), pre_green_bound, /*post_fence=*/false,
            [&](size_t k) -> int { return (k == 0) ? strata::core::primary_device() : stages[k - 1]->dev; },
            [&](size_t k) -> void* { return (k == 0) ? ver.stream() : stages[k - 1]->ver.stream(); },
            [&](int slot_idx, int dev_k, void* src_s, void* dst_s, void*) -> bool {
                return green_fence_streams_outside_capture_agx(slot_idx, dev_k, src_s, dst_s) ==
                       GreenCrossCtxFenceStatus::kOk;
            });
        if (!pre_fence_ok && !fail_closed_to_drain()) {
            return true;
        }
    }

    if (!conc_green_active && !conc_green_skip_settle_empty && pmtp && !pmtp_settle_fn()) {
        badmit_err("draft settlement failed");
        return true;
    }

    // Always clear any stale `sp.embd_rows` left over from a prior solo vision
    // request so `prefill.cpp:11081` never declines pure-text BADMIT cohorts (`0/7` -> serial BGEN).
    sp.embd_rows = nullptr;
    struct ClearEmbdRowsGuard {
        PrefillT& p;
        ~ClearEmbdRowsGuard() { p.embd_rows = nullptr; }
    } clear_embd_guard{sp};

    // Prepare sessions, checkpoints, SAM histories, and multi-stage Prefill::Seg list.
    std::vector<strata::prefill::Prefill::Seg> segs;
    std::vector<size_t> seg_owner;
    segs.reserve(bn);
    seg_owner.reserve(bn);
    int64_t total_pf_toks = 0;
    std::string err;

    // Pass 1: Park overwritten slots and ensure GDN/KV allocations for all valid tickets first so
    // Track N (ContigSnapshotClone) and Delta #1 (Async per-stage session_zero) can batch across slots.
    // Ring-streaming: Interleave one decode round between back-to-back multi-slot parks (`!conc_green_active`
    // and `parked_slots > 0`) when `park_per_device_ring` is on so active decode streams never stall
    // behind a burst of sequential L2 parks.
    size_t parked_slots = 0u;
    for (size_t i = 0; i < bn; ++i) {
        Ticket& t = tk[i];
        if (!t.ok) continue;
        const int b = t.b;
        const int64_t n_i = static_cast<int64_t>(t.all.size());
        if ((t.p.pfx == 0 || t.from_ckpt != nullptr) && bs[static_cast<size_t>(b)].cached) {
            if (!conc_green_active && parked_slots > 0u && env().park_per_device_ring) {
                if constexpr (std::is_same_v<decltype(pump_interleave_fn()), bool>) {
                    if (!pump_interleave_fn()) return true;
                } else {
                    pump_interleave_fn();
                }
            }
            if (conc_green_active) {
                if (conc_green_ctx->conc_green_park_fn) {
                    conc_green_ctx->conc_green_park_fn(b);
                }
            } else {
                park_slot_fn(b);
            }
            ++parked_slots;
        }
        if (!ensure_slot_gdn_fn(b, err) || !ensure_slot_kv_fn(b, n_i + 64, err)) {
            t.ok = false;
            t.fail_reason = err.empty() ? "slot alloc failed" : err;
            err.clear();
            continue;
        }
        if (!conc_green_active && n_i > t.p.pfx) evict_skv_fn(b, n_i - t.p.pfx);
    }

    // RAII per-stage Prefill Green Context compute stream binder for `conc_green_active` (conc-green-ctx / packed-conveyor).
    // Idle-aware under `STRATA_PP_MICRO_GREEN=1`: binds `green_pool->prefill_cs(k)` ONLY when
    // `batch_on() || pipe_inflight()` (0 active decode slots -> stays on full 128/82-SM primary stream).
    struct ScopedBadmitGreenStreams {
        std::vector<PrefillT*> pf_stages;
        std::vector<int> devs;
        std::vector<void*> saved_cs;
        bool bound = false;

        ScopedBadmitGreenStreams(bool active, PrefillT& s0, StagesVecT& sts,
                                 const BadmitConcGreenCtx* ctx) {
            if (!active || ctx == nullptr || !ctx->has_green_streams(1u + sts.size()) ||
                ctx->green_pool == nullptr) {
                return;
            }
            const bool decode_now = (!ctx->decode_active_fn) || ctx->decode_active_fn();
            if (!green_idle_aware_bind_prefill_agx(ctx->pp_micro_green, true, decode_now, false)) return;
            const size_t n_st = 1u + sts.size();
            pf_stages.reserve(n_st);
            devs.reserve(n_st);
            saved_cs.reserve(n_st);
            pf_stages.push_back(&s0);
            devs.push_back(strata::core::primary_device());
            saved_cs.push_back(ctx->main_cs);
            for (size_t i = 0; i < sts.size(); ++i) {
                pf_stages.push_back(&sts[i]->sp);
                devs.push_back(sts[i]->dev);
                saved_cs.push_back(static_cast<void*>(sts[i]->stream));
            }
            for (size_t k = 0; k < n_st; ++k) {
                const strata::core::OnDevice on_k(devs[k]);
                pf_stages[k]->set_compute_stream(ctx->green_pool->prefill_cs(k),
                                                 ctx->green_pool->prefill_side(k));
            }
            bound = true;
        }

        void restore() noexcept {
            if (!bound) return;
            for (size_t k = 0; k < pf_stages.size(); ++k) {
                const strata::core::OnDevice on_k(devs[k]);
                pf_stages[k]->set_compute_stream(saved_cs[k], nullptr);
            }
            bound = false;
        }

        ~ScopedBadmitGreenStreams() noexcept { restore(); }
        ScopedBadmitGreenStreams(const ScopedBadmitGreenStreams&) = delete;
        ScopedBadmitGreenStreams& operator=(const ScopedBadmitGreenStreams&) = delete;
    } green_streams_guard{conc_green_active, sp, stages, conc_green_ctx};

    auto stage_dec_stream = [&](size_t k) -> void* {
        return (k == 0) ? ver.stream() : stages[k - 1]->ver.stream();
    };

    auto stage_work_stream = [&](size_t k) -> void* {
        if (conc_green_active && conc_green_ctx != nullptr &&
            conc_green_ctx->has_conc_streams(bslot_ss.size())) {
            if (void* s = conc_green_ctx->stage_prefill_stream(k, green_streams_guard.bound); s != nullptr) {
                return s;
            }
            return (k == 0) ? conc_green_ctx->main_cs : static_cast<void*>(stages[k - 1]->stream);
        }
        return stage_dec_stream(k);
    };

    // Async private-slot checkpoint restore under `conc_green_active`:
    // zero `cudaDeviceSynchronize()`, strictly forbids CUDA Graph capture on `stage_dec_stream(k)` and
    // `stage_work_stream(k)`, passes non-null `dec_s_k` to `shared_kv_truncate` if shared KV is present,
    // and fences `dec_s_k -> work_s_k` via explicit non-blocking CUDA event.
    // Returns: 1 = restored async, 0 = ineligible / capture active (caller fails closed), -1 = hard error.
    auto try_async_restore_ckpt_all_stages = [&](const auto& ck_root, int slot_b, std::string& aerr) -> int {
        int cap_devs[16] = {};
        void* cap_streams[16] = {};
        int n_cap = 0;
        for (size_t k = 0; k < bslot_ss.size() && n_cap + 2 <= 16; ++k) {
            const int dev_k = (k == 0) ? strata::core::primary_device() : stages[k - 1]->dev;
            cap_devs[n_cap] = dev_k;
            cap_streams[n_cap] = stage_dec_stream(k);
            ++n_cap;
            cap_devs[n_cap] = dev_k;
            cap_streams[n_cap] = stage_work_stream(k);
            ++n_cap;
        }
        if (green_any_stream_capturing_agx(cap_devs, cap_streams, n_cap)) return 0;

        for (size_t k = 0; k < bslot_ss.size(); ++k) {
            const int dev_k = (k == 0) ? strata::core::primary_device() : stages[k - 1]->dev;
            const strata::core::OnDevice on_k(dev_k);
            void* dec_s_k = stage_dec_stream(k);
            void* work_s_k = stage_work_stream(k);
            const auto& ck_part = (k == 0) ? ck_root : ck_root.stage_parts[k - 1];
            auto& dst_ss = *bslot_ss[k][static_cast<size_t>(slot_b)];
            const int rc = warm_piggyback_restore_ckpt_async_agx(ck_part, dst_ss, g, dec_s_k, aerr);
            if (rc <= 0) return rc;
            if (any_shared_kv_flag && dst_ss.shared_kv) {
                if (!badmit_conc_shared_kv_truncate_stream_ok_agx(any_shared_kv_flag, true, dec_s_k)) {
                    return 0;
                }
                strata::core::shared_kv_truncate(dst_ss, static_cast<int64_t>(ck_root.ids.size()), dec_s_k);
            }
            if (dec_s_k != work_s_k) {
                if (green_fence_streams_outside_capture_agx(static_cast<int>(k), dev_k, dec_s_k, work_s_k) !=
                    GreenCrossCtxFenceStatus::kOk) {
                    return 0;
                }
            }
        }
        return 1;
    };

    auto has_active_decoders = [&]() -> bool {
        for (const auto& s : bs) {
            if (s.active) return true;
        }
        return false;
    };
    const int64_t sarathi_q_raw = sarathi_pf_quantum_raw_agx(static_cast<int>(bslot_ss.size()));
    // Helper to construct a Sarathi yield context for whole-chunk prefill yields.
    // HARD SAFETY INVARIANT: `ScopedSarathiYieldHookAgx` MUST ONLY be armed around whole-chunk
    // prefill runs (`run_leader_pf` / `run_sc_prefill`), NEVER during `park_slot` or mid-`checkpoint_restore`!
    auto make_sarathi_yield_ctx = [&](bool drain_async_mtp) -> SarathiYieldContextAgx {
        SarathiYieldContextAgx ctx{};
        ctx.quantum_tokens = sarathi_q_raw;
        ctx.has_active_decoders = has_active_decoders;
        ctx.yield_round_fn = [&, drain_async_mtp](std::string& yerr) -> bool {
            if (drain_async_mtp && batch_mtp && !batch_df2) {
                grp_mtp.badmit_async_drain_all();
            }
            if constexpr (std::is_same_v<decltype(pump_interleave_fn()), bool>) {
                if (!pump_interleave_fn()) {
                    yerr = "badmit: sarathi decode round failed";
                    return false;
                }
            } else {
                pump_interleave_fn();
            }
            return true;
        };
        return ctx;
    };

    // Post-prefill explicit CUDA event fence (`work_s_k -> decode_stream[k]`): guarantees
    // 0.0-ULP KL==0.0 memory visibility of newly prefilled KV/GDN/PLE state before decode consumes
    // admitted slots, with zero cross-GC CUDA Graph edges (falls back to stream sync on error).
    // Guarded on `has_conc_streams()` (NEVER `green_pool == nullptr`!) so Primary-Context mode
    // unconditionally fences `pf_cs_k -> dec_s_k`.
    auto post_fence_green_to_decode = [&]() noexcept {
        if (!conc_green_active || conc_green_ctx == nullptr || !conc_green_ctx->has_conc_streams()) return;
        (void) badmit_conc_fence_all_stages_agx(
            conc_green_ctx->streams, bslot_ss.size(), green_streams_guard.bound, /*post_fence=*/true,
            [&](size_t k) -> int { return (k == 0) ? strata::core::primary_device() : stages[k - 1]->dev; },
            [&](size_t k) -> void* { return stage_dec_stream(k); },
            [&](int slot_idx, int dev_k, void* src_s, void* dst_s, void* pf_s_k) -> bool {
                if (green_fence_streams_outside_capture_agx(slot_idx, dev_k, src_s, dst_s) !=
                    GreenCrossCtxFenceStatus::kOk) {
                    const strata::core::OnDevice on_k(dev_k);
                    (void) cudaStreamSynchronize(static_cast<cudaStream_t>(pf_s_k));
                    (void) cudaGetLastError();
                }
                return true;
            });
    };
    bool green_pump_fatal = false;

    // Suppress main-session periodic checkpoint callbacks (`on_stage_chunk` / `on_stage_ckpt_due`)
    // across all stages during BADMIT cohort prefill so chunk-major PP4/PP2 leader & conveyor runs
    // never touch main-session `cur`/`active_ss` state.
    struct SuppressStageCkptGuard {
        std::vector<PrefillT*> pf_stages;
        std::vector<decltype(sp.on_stage_chunk)> saved_chunk;
#ifdef STRATA_AGX_EXT
        std::vector<decltype(sp.on_stage_ckpt_due)> saved_due;
#endif
        SuppressStageCkptGuard(PrefillT& s0, StagesVecT& sts) {
            pf_stages.reserve(1u + sts.size());
            saved_chunk.reserve(1u + sts.size());
#ifdef STRATA_AGX_EXT
            saved_due.reserve(1u + sts.size());
#endif
            auto add = [&](PrefillT& p) {
                pf_stages.push_back(&p);
                saved_chunk.push_back(std::move(p.on_stage_chunk));
                p.on_stage_chunk = nullptr;
#ifdef STRATA_AGX_EXT
                saved_due.push_back(std::move(p.on_stage_ckpt_due));
                p.on_stage_ckpt_due = nullptr;
#endif
            };
            add(s0);
            for (auto& st : sts) add(st->sp);
        }
        ~SuppressStageCkptGuard() {
            for (size_t i = 0; i < pf_stages.size(); ++i) {
                pf_stages[i]->on_stage_chunk = std::move(saved_chunk[i]);
#ifdef STRATA_AGX_EXT
                pf_stages[i]->on_stage_ckpt_due = std::move(saved_due[i]);
#endif
            }
        }
        SuppressStageCkptGuard(const SuppressStageCkptGuard&) = delete;
        SuppressStageCkptGuard& operator=(const SuppressStageCkptGuard&) = delete;
    } suppress_stage_ckpt_guard{sp, stages};

    // Hierarchical Natural-Boundary Prefix-Tree + Clustered Snapshot Multicast + Multi-GPU BAR1-P2P MTP Clone
    // (`STRATA_CONTIG_SNAPSHOT_CLONE=1`, default=0, 0.0% decode overhead):
    //   1. Unblock BOTH cold (`p.pfx == 0`) AND checkpointed/live (`from_ckpt != nullptr` or `p.pfx > 0`) tickets.
    //   2. Phase A: Probe Natural-Boundary Host Prefix Trie — overrides `from_ckpt != nullptr` whenever
    //      `m.prefix_len >= t.p.pfx` (eliminating `N x 104ms` host-RAM copies) and live slots whenever `m.prefix_len > t.p.pfx`.
    //   3. Phase B: Cluster by `(base_pfx, shared_L)` up to depth 4 — ONLY 1 leader restores `from_ckpt` (once)
    //      + prefills `base_pfx -> shared_L` via chunk-major PP4/PP2 `run_nodrain_agx` (zero super-chunk OOM),
    //      captures all-stage VRAM snapshot + MTP `[0..shared_L - 1)`, and GPU-VRAM multicasts `shared_L` to all
    //      followers (clearing `from_ckpt = nullptr`, skipping BOTH follower checkpoint copies and redundant prefix reads).
    int n_contig_clones = 0;
    const bool vision_contig_clone_on =
        vision_cohort && badmit_vision_snapshot_clone_eligible_agx(
            env().contig_snapshot_clone,
            env().contig_snapshot_image_keys,
            badmit_vision_snapshot_clone_env_agx());
    if (vision_contig_clone_on) {
        for (size_t i = 0; i < bn; ++i) {
            Ticket& t = tk[i];
            if (!t.ok || !t.vis_delta_clean || t.vis_req_imgs.empty()) continue;
            std::vector<int64_t> starts(t.vis_req_imgs.size());
            std::vector<uint64_t> hashes(t.vis_req_imgs.size());
            for (size_t j = 0; j < t.vis_req_imgs.size(); ++j) {
                starts[j] = t.vis_req_imgs[j].start;
                hashes[j] = t.vis_req_imgs[j].hash;
            }
            t.vis_spans_ok = contig_build_image_spans_agx(
                t.all.data(), static_cast<int64_t>(t.all.size()), image_pad_id,
                starts.data(), hashes.data(), t.vis_req_imgs.size(),
                t.vis_mrope_host.empty() ? nullptr : t.vis_mrope_host.data(),
                static_cast<int64_t>(t.vis_mrope_host.size() / 3u),
                /*encoder_rev=*/1u, t.vis_spans) && !t.vis_spans.empty();
        }
    }
    if (env().contig_snapshot_clone && (!vision_cohort || vision_contig_clone_on)) {
        const int64_t idx_blk = std::max<int64_t>(1, strata::kernels::qsa_real_shapes().idx_block);
        const int64_t min_pfx = static_cast<int64_t>(env().contig_snapshot_min_prefix);
        const uint64_t lora_ep = LoraRuntime::instance().kv_cache_key_mix();
        const int last_dev_pfx = stages.empty() ? strata::core::primary_device() : stages.back()->dev;
        auto& pfx_trie = contig_prefix_trie_agx();
        (void) pfx_trie.invalidate_except_lora_epoch(lora_ep);

        std::vector<size_t> cand_idx;
        cand_idx.reserve(bn);
        for (size_t i = 0; i < bn; ++i) {
            if (tk[i].ok && static_cast<int64_t>(tk[i].all.size()) > min_pfx + 1 &&
                (!vision_cohort || (tk[i].vis_spans_ok && tk[i].vis_delta_clean))) {
                cand_idx.push_back(i);
            }
        }

        // Atomic all-stage probe helper (zero partial-stage writes on any miss).
        auto all_stages_have_snapshot = [&](const int64_t* ids_ptr, int64_t cand_L, int sample_b,
                                            uint64_t image_key_hash) -> bool {
            if (vision_cohort && image_key_hash == 0) return false;
            std::string serr;
            for (size_t k = 0; k < bslot_ss.size(); ++k) {
                const int dev_k = (k == 0) ? strata::core::primary_device() : stages[k - 1]->dev;
                const auto* ss0 = bslot_ss[k][static_cast<size_t>(sample_b)].get();
                ContigSessionLayoutInfo info{};
                if (ss0 == nullptr || !contig_extract_session_regions_agx(*ss0, g, cand_L, info, serr)) {
                    serr.clear();
                    return false;
                }
                ContigSnapshotKey key{};
                contig_prefix_hash128_i64(ids_ptr, cand_L, key.prefix_hash_lo, key.prefix_hash_hi);
                key.prefix_len = cand_L;
                key.lora_epoch = lora_ep;
                key.image_key_hash = image_key_hash;
                key.kv_format  = info.kv_format;
                key.kv_rot     = info.kv_rot;
                key.zs_mode    = info.zs_mode;
                key.kv_mode    = info.kv_mode;
                key.stage_idx  = static_cast<uint32_t>(k);
                key.device     = dev_k;
                auto& pool = contig_snapshot_stage_pool_agx(static_cast<int>(k), dev_k);
                auto* probe = pool.acquire(key);
                if (probe == nullptr) return false;
                pool.release_sync(probe, /*discard_on_fail=*/false);
            }
            return true;
        };

        // Multi-device BAR1-P2P MTP restore helper (`[0..cand_L - 1)` strictly; disabled on vision cohorts).
        auto restore_mtp_group = [&](const std::vector<size_t>& members, int64_t cand_L) {
            if (!badmit_vision_snapshot_mtp_allowed_agx(vision_cohort, env().contig_snapshot_mtp) ||
                !batch_mtp || batch_df2 || members.empty() || cand_L < 2) return;
            const int64_t* ids_ptr = tk[members[0]].all.data();
            // Partition members by their owning `slot_mtp` CUDA device (respects 1/2/3/4-pool & EXCLUDE_DEVS).
            std::vector<int> mtp_devs;
            std::vector<std::vector<size_t>> dev_members;
            for (size_t idx : members) {
                const int b_i = tk[idx].b;
                if (static_cast<size_t>(b_i) >= slot_mtp.size() || !slot_mtp[static_cast<size_t>(b_i)]) continue;
                const int d = slot_mtp[static_cast<size_t>(b_i)]->device();
                size_t slot_pos = mtp_devs.size();
                for (size_t j = 0; j < mtp_devs.size(); ++j) {
                    if (mtp_devs[j] == d) { slot_pos = j; break; }
                }
                if (slot_pos == mtp_devs.size()) {
                    mtp_devs.push_back(d);
                    dev_members.emplace_back();
                }
                dev_members[slot_pos].push_back(idx);
            }
            // Build candidate source devices for peer-pool fallback (`last_dev_pfx` first, then other MTP devs).
            std::vector<int> src_candidates;
            src_candidates.push_back(last_dev_pfx);
            for (int d : mtp_devs) {
                if (std::find(src_candidates.begin(), src_candidates.end(), d) == src_candidates.end()) {
                    src_candidates.push_back(d);
                }
            }
            for (size_t di = 0; di < mtp_devs.size(); ++di) {
                const int mdev = mtp_devs[di];
                const auto& dm = dev_members[di];
                bool dev_idle = true;
                std::vector<strata::core::QsaState*> dsts_m;
                dsts_m.reserve(dm.size());
                auto* m0 = slot_mtp[static_cast<size_t>(tk[dm[0]].b)].get();
                {
                    const strata::core::OnDevice on_m(mdev);
                    for (size_t idx : dm) {
                        std::string me_idle;
                        auto* sm = slot_mtp[static_cast<size_t>(tk[idx].b)].get();
                        if (!sm->idle(me_idle)) { dev_idle = false; break; }
                        dsts_m.push_back(&sm->kv_state_rw());
                    }
                }
                if (!dev_idle || dsts_m.empty()) continue;

                bool dev_ok = true;
                std::string merr;
                // Chunk by kContigMaxFanout in case > 24 slots share one device.
                for (size_t off = 0; off < dsts_m.size() && dev_ok; off += static_cast<size_t>(kContigMaxFanout)) {
                    const int chunk_n = static_cast<int>(std::min<size_t>(
                        static_cast<size_t>(kContigMaxFanout), dsts_m.size() - off));
                    bool chunk_ok = contig_snapshot_try_restore_multicast_mtp_agx(
                        mdev, ids_ptr, cand_L, lora_ep, dsts_m.data() + off, chunk_n,
                        draft_geometry, m0->stream(), merr);
                    if (!chunk_ok) {
                        merr.clear();
                        for (int sdev : src_candidates) {
                            if (sdev == mdev) continue;
                            if (contig_snapshot_try_restore_mtp_from_peer_pool_agx(
                                    sdev, mdev, ids_ptr, cand_L, lora_ep, dsts_m.data() + off, chunk_n,
                                    draft_geometry, m0->stream(), merr)) {
                                chunk_ok = true;
                                break;
                            }
                            merr.clear();
                        }
                    }
                    if (!chunk_ok) dev_ok = false;
                }
                if (dev_ok) {
                    const strata::core::OnDevice on_m(mdev);
                    if (cudaStreamSynchronize(m0->stream()) == cudaSuccess) {
                        for (size_t idx : dm) tk[idx].mtp_contig_cloned = true;
                    }
                }
            }
        };

        // Multicast-restore trunk across ALL stages for a group of tickets sharing `(cand_L, image_key_hash)`.
        auto restore_trunk_and_mtp_group = [&](const std::vector<size_t>& members, int64_t cand_L,
                                               uint64_t image_key_hash) -> bool {
            if (members.empty() || green_pump_fatal) return false;
            if (vision_cohort && image_key_hash == 0) return false;
            const int64_t* ids_ptr = tk[members[0]].all.data();
            if (!all_stages_have_snapshot(ids_ptr, cand_L, tk[members[0]].b, image_key_hash)) return false;

            int32_t restored_mrope_delta = 0;
            auto run_restore_gpu = [&](std::string&) -> bool {
                bool all_stages_ok = true;
                std::string serr;
                for (size_t k = 0; k < bslot_ss.size() && all_stages_ok; ++k) {
                    const int dev_k = (k == 0) ? strata::core::primary_device() : stages[k - 1]->dev;
                    void* st_stream = stage_work_stream(k);
                    for (size_t off = 0; off < members.size() && all_stages_ok; off += static_cast<size_t>(kContigMaxFanout)) {
                        const int chunk_n = static_cast<int>(std::min<size_t>(
                            static_cast<size_t>(kContigMaxFanout), members.size() - off));
                        std::vector<strata::core::SessionState*> dsts_k(static_cast<size_t>(chunk_n));
                        for (int ci = 0; ci < chunk_n; ++ci) {
                            dsts_k[static_cast<size_t>(ci)] =
                                bslot_ss[k][static_cast<size_t>(tk[members[off + static_cast<size_t>(ci)]].b)].get();
                        }
                        if (!contig_snapshot_try_restore_multicast_agx(
                                static_cast<int>(k), dev_k, ids_ptr, cand_L, lora_ep,
                                dsts_k.data(), chunk_n, g, st_stream, serr, image_key_hash,
                                (k == 0 && off == 0 && vision_cohort) ? &restored_mrope_delta : nullptr)) {
                            for (size_t prev_k = 0; prev_k <= k; ++prev_k) {
                                const strata::core::OnDevice on_p(prev_k == 0 ? strata::core::primary_device() : stages[prev_k - 1]->dev);
                                void* ps = stage_work_stream(prev_k);
                                (void) cudaStreamSynchronize(static_cast<cudaStream_t>(ps));
                            }
                            all_stages_ok = false;
                            serr.clear();
                        }
                    }
                }
                if (!all_stages_ok) return false;
                bool sync_ok = true;
                for (size_t k = 0; k < bslot_ss.size(); ++k) {
                    const strata::core::OnDevice on_k(k == 0 ? strata::core::primary_device() : stages[k - 1]->dev);
                    void* st_stream = stage_work_stream(k);
                    if (cudaStreamSynchronize(static_cast<cudaStream_t>(st_stream)) != cudaSuccess) sync_ok = false;
                }
                return sync_ok;
            };
            bool restore_ok = false;
            if (conc_green_active) {
                std::string r_err;
                bool p_ok = true;
                restore_ok = conc_green_ctx->run_concurrent_fn(run_restore_gpu, r_err, p_ok);
                if (!p_ok) {
                    green_pump_fatal = true;
                    if (conc_green_ctx->pump_fatal_out != nullptr) *conc_green_ctx->pump_fatal_out = true;
                    return false;
                }
            } else {
                std::string r_err;
                restore_ok = run_restore_gpu(r_err);
            }
            if (!restore_ok) return false;
            if (!conc_green_active && !vision_cohort) restore_mtp_group(members, cand_L);
            for (size_t idx : members) {
                tk[idx].from_ckpt = nullptr;
                tk[idx].p.pfx = cand_L;
                tk[idx].contig_cloned = true;
                if (vision_cohort && cand_L == static_cast<int64_t>(tk[idx].all.size()) - 1) {
                    tk[idx].vis_mrope_delta = restored_mrope_delta;
                }
            }
            n_contig_clones += static_cast<int>(members.size());
            return true;
        };

        auto run_trie_probe_pass = [&](const std::vector<size_t>& pool_idx) -> bool {
            struct TrieGroupKey {
                int64_t  plen     = 0;
                uint64_t h_lo     = 0;
                uint64_t h_hi     = 0;
                uint64_t img_hash = 0;
                bool operator==(const TrieGroupKey& o) const noexcept {
                    return plen == o.plen && h_lo == o.h_lo && h_hi == o.h_hi && img_hash == o.img_hash;
                }
            };
            std::vector<TrieGroupKey> hit_keys;
            std::vector<std::vector<size_t>> hit_groups;
            auto record_hit = [&](size_t idx, const TrieGroupKey& gk) {
                size_t gpos = hit_keys.size();
                for (size_t j = 0; j < hit_keys.size(); ++j) {
                    if (hit_keys[j] == gk) { gpos = j; break; }
                }
                if (gpos == hit_keys.size()) {
                    hit_keys.push_back(gk);
                    hit_groups.emplace_back();
                }
                hit_groups[gpos].push_back(idx);
            };

            for (size_t idx : pool_idx) {
                Ticket& t = tk[idx];
                const int64_t max_pfx = static_cast<int64_t>(t.all.size()) - 1;
                if (!vision_cohort) {
                    auto matches = pfx_trie.find_matches_descending_i64(t.all.data(), max_pfx, lora_ep, /*image_key_hash=*/0);
                    for (const auto& m : matches) {
                        if (m.prefix_len < min_pfx) break;
                        // For `from_ckpt != nullptr`: `m.prefix_len >= t.p.pfx` avoids a 104ms host-RAM
                        // `conv_cache` checkpoint restore (and strictly longer skips redundant prefix prefill).
                        // For live VRAM (`from_ckpt == nullptr`): require strictly longer `m.prefix_len > t.p.pfx`.
                        const bool trie_improves = (t.from_ckpt != nullptr)
                            ? (m.prefix_len >= t.p.pfx)
                            : (m.prefix_len > t.p.pfx);
                        if (!trie_improves) break;
                        if (!all_stages_have_snapshot(t.all.data(), m.prefix_len, t.b, /*image_key_hash=*/0)) {
                            // Evicted from VRAM pool since registration: prune stale trie node and try shorter ancestor.
                            (void) pfx_trie.erase_by_hash(m.prefix_len, m.prefix_hash_lo, m.prefix_hash_hi, lora_ep, 0);
                            continue;
                        }
                        record_hit(idx, TrieGroupKey{m.prefix_len, m.prefix_hash_lo, m.prefix_hash_hi, 0});
                        break;
                    }
                } else {
                    if (!t.vis_spans_ok || !t.vis_delta_clean) continue;
                    bool matched = false;
                    for (size_t span_cnt = t.vis_spans.size(); span_cnt >= 1u && !matched; --span_cnt) {
                        const auto& last_sp = t.vis_spans[span_cnt - 1u];
                        const int64_t span_end = last_sp.start + last_sp.count;
                        const int64_t upper_L = (span_cnt == t.vis_spans.size())
                            ? max_pfx
                            : (std::min)(max_pfx, t.vis_spans[span_cnt].start);
                        if (upper_L < min_pfx || upper_L < span_end) continue;
                        uint64_t cand_img_hash = 0;
                        if (!contig_compute_image_prefix_key_agx(t.vis_spans, upper_L, cand_img_hash) ||
                            cand_img_hash == 0) {
                            continue;
                        }
                        auto matches = pfx_trie.find_matches_descending_i64(t.all.data(), upper_L, lora_ep, cand_img_hash);
                        for (const auto& m : matches) {
                            if (m.prefix_len < min_pfx) break;
                            const bool trie_improves = (t.from_ckpt != nullptr)
                                ? (m.prefix_len >= t.p.pfx)
                                : (m.prefix_len > t.p.pfx);
                            if (!trie_improves) break;
                            uint64_t exact_img_hash = 0;
                            if (!contig_compute_image_prefix_key_agx(t.vis_spans, m.prefix_len, exact_img_hash) ||
                                exact_img_hash == 0 || exact_img_hash != cand_img_hash) {
                                continue;
                            }
                            if (!all_stages_have_snapshot(t.all.data(), m.prefix_len, t.b, exact_img_hash)) {
                                (void) pfx_trie.erase_by_hash(m.prefix_len, m.prefix_hash_lo, m.prefix_hash_hi,
                                                              lora_ep, exact_img_hash);
                                continue;
                            }
                            record_hit(idx, TrieGroupKey{m.prefix_len, m.prefix_hash_lo, m.prefix_hash_hi, exact_img_hash});
                            matched = true;
                            break;
                        }
                    }
                    // Direct exact-length pool probe fallback for repeated screenshots even if trie evicted metadata.
                    if (!matched && max_pfx >= min_pfx && max_pfx > t.p.pfx) {
                        uint64_t full_img_hash = 0;
                        if (contig_compute_image_prefix_key_agx(t.vis_spans, max_pfx, full_img_hash) &&
                            full_img_hash != 0 &&
                            all_stages_have_snapshot(t.all.data(), max_pfx, t.b, full_img_hash)) {
                            uint64_t h_lo = 0, h_hi = 0;
                            contig_prefix_hash128_i64(t.all.data(), max_pfx, h_lo, h_hi);
                            record_hit(idx, TrieGroupKey{max_pfx, h_lo, h_hi, full_img_hash});
                        }
                    }
                }
            }
            bool any_hit = false;
            for (size_t gi = 0; gi < hit_groups.size(); ++gi) {
                if (restore_trunk_and_mtp_group(hit_groups[gi], hit_keys[gi].plen, hit_keys[gi].img_hash)) {
                    any_hit = true;
                }
            }
            return any_hit;
        };

        if (!cand_idx.empty()) {
            // Phase A: Probe Natural-Boundary Host Prefix Trie for ALL eligible tickets (cold AND from_ckpt).
            // Group tickets matching the exact same cached `(prefix_len, hash128)` so they multicast-restore
            // in ONE kernel launch per stage instead of N individual copies.
            (void) run_trie_probe_pass(cand_idx);

            // Phase B: Multi-Level Hierarchical Clustered Snapshot Multicast (up to 4 levels deep).
            // Handles BOTH cold (`base_pfx = 0`) AND checkpointed (`from_ckpt != nullptr`, e.g. `24,576 -> 27,008`)
            // cohorts: ONLY 1 leader restores `from_ckpt` + prefills `base_pfx -> shared_L`, captures the
            // all-stage VRAM snapshot + MTP `[0..shared_L - 1)`, and GPU-VRAM multicasts to all followers.
            constexpr int kMaxTreeDepth = 4;
            bool phase_b_inserted = false;
            for (int depth = 0; depth < kMaxTreeDepth && cand_idx.size() >= 2; ++depth) {
                std::vector<const int64_t*> seqs(cand_idx.size());
                std::vector<int64_t> lens(cand_idx.size());
                std::vector<int64_t> base_pfxs(cand_idx.size());
                for (size_t ci = 0; ci < cand_idx.size(); ++ci) {
                    const Ticket& t = tk[cand_idx[ci]];
                    seqs[ci] = t.all.data();
                    lens[ci] = static_cast<int64_t>(t.all.size());
                    base_pfxs[ci] = t.p.pfx;
                }
                std::vector<ContigVisionPrefixCluster> clusters;
                if (!vision_cohort) {
                    auto text_clusters = contig_cluster_prefixes_agx(
                        seqs.data(), lens.data(), base_pfxs.data(),
                        static_cast<int>(cand_idx.size()), idx_blk, min_pfx);
                    clusters.reserve(text_clusters.size());
                    for (auto& tc : text_clusters) {
                        ContigVisionPrefixCluster vc{};
                        vc.member_indices = std::move(tc.member_indices);
                        vc.base_pfx = tc.base_pfx;
                        vc.shared_len = tc.shared_len;
                        vc.image_key_hash = 0;
                        clusters.push_back(std::move(vc));
                    }
                } else {
                    std::vector<const std::vector<ContigImageSpan>*> span_ptrs(cand_idx.size(), nullptr);
                    std::vector<uint8_t> delta_clean_flags(cand_idx.size(), 0);
                    for (size_t ci = 0; ci < cand_idx.size(); ++ci) {
                        const Ticket& t = tk[cand_idx[ci]];
                        if (t.vis_spans_ok && t.vis_delta_clean) {
                            span_ptrs[ci] = &t.vis_spans;
                            delta_clean_flags[ci] = 1u;
                        }
                    }
                    clusters = contig_cluster_vision_prefixes_agx(
                        seqs.data(), lens.data(), base_pfxs.data(),
                        span_ptrs.data(), delta_clean_flags.data(),
                        static_cast<int>(cand_idx.size()), idx_blk, min_pfx);
                }
                if (clusters.empty()) break;

                bool any_progress = false;
                for (auto& cl : clusters) {
                    const int64_t shared_L = cl.shared_len;
                    const int64_t base_pfx = cl.base_pfx;
                    const uint64_t shared_img_hash = cl.image_key_hash;
                    if (vision_cohort && shared_img_hash == 0) continue;
                    std::vector<size_t> members;
                    members.reserve(cl.member_indices.size());
                    for (int mi : cl.member_indices) members.push_back(cand_idx[static_cast<size_t>(mi)]);

                    // Fast path: check if `shared_L` is ALREADY cached in the snapshot pool across all stages.
                    if (restore_trunk_and_mtp_group(members, shared_L, shared_img_hash)) {
                        pfx_trie.insert_i64(tk[members[0]].all.data(), shared_L, lora_ep, shared_img_hash);
                        any_progress = true;
                        phase_b_inserted = true;
                        continue;
                    }

                    // Pick cluster leader: prefer a member whose VRAM is already live (`from_ckpt == nullptr`)
                    // when `base_pfx > 0`, and among preferred candidates pick a slot whose `slot_mtp` resides
                    // on `last_dev_pfx` for zero-copy MTP residual prefill.
                    bool any_live_at_base = false;
                    if (base_pfx > 0) {
                        for (size_t idx : members) {
                            if (tk[idx].from_ckpt == nullptr) { any_live_at_base = true; break; }
                        }
                    }
                    std::vector<int> member_mtp_devs(members.size(), -1);
                    for (size_t mi = 0; mi < members.size(); ++mi) {
                        if (any_live_at_base && tk[members[mi]].from_ckpt != nullptr) {
                            member_mtp_devs[mi] = -2;  // deprioritize checkpointed slots when a live leader exists
                            continue;
                        }
                        if (batch_mtp && !batch_df2) {
                            const int bm = tk[members[mi]].b;
                            if (static_cast<size_t>(bm) < slot_mtp.size() && slot_mtp[static_cast<size_t>(bm)]) {
                                member_mtp_devs[mi] = slot_mtp[static_cast<size_t>(bm)]->device();
                            }
                        }
                    }
                    int leader_off = contig_pick_cluster_leader_index_agx(
                        member_mtp_devs.data(), static_cast<int>(member_mtp_devs.size()), last_dev_pfx);
                    if (any_live_at_base && tk[members[static_cast<size_t>(leader_off)]].from_ckpt != nullptr) {
                        for (size_t mi = 0; mi < members.size(); ++mi) {
                            if (tk[members[mi]].from_ckpt == nullptr) {
                                leader_off = static_cast<int>(mi);
                                break;
                            }
                        }
                    }
                    if (leader_off > 0 && static_cast<size_t>(leader_off) < members.size()) {
                        std::swap(members[0], members[static_cast<size_t>(leader_off)]);
                    }

                    Ticket& leader = tk[members[0]];
                    const int b0 = leader.b;

                    // Verify flat contiguous private-slot eligibility BEFORE touching leader VRAM.
                    bool flat_ok = true;
                    for (size_t k = 0; k < bslot_ss.size(); ++k) {
                        const auto* ss0 = bslot_ss[k][static_cast<size_t>(b0)].get();
                        if (ss0 == nullptr || ss0->shared_kv != nullptr || ss0->gdn_defer != nullptr) {
                            flat_ok = false;
                            break;
                        }
                    }
                    if (!flat_ok) continue;

                    int32_t cap_mrope_delta = 0;
                    if (vision_cohort) {
                        if (prefill_env().pf_cuda_graph > 0 || sp.embd_rows != nullptr ||
                            leader.vis_row_ptr.empty() || leader.vis_mrope_host.empty() ||
                            !mrope_decoupled_compute_delta_agx(leader.all, image_pad_id, leader.vis_mrope_host,
                                                               shared_L, idx_blk, cap_mrope_delta)) {
                            continue;
                        }
                    }

                    std::string pe_pfx;
                    if (!lend_fn(shared_L - base_pfx, pe_pfx)) continue;

                    bool prep_ok = true;
                    if (base_pfx == 0) {
                        for (size_t k = 0; k < bslot_ss.size() && prep_ok; ++k) {
                            const strata::core::OnDevice on_k(k == 0 ? strata::core::primary_device() : stages[k - 1]->dev);
                            void* st_stream = stage_work_stream(k);
                            strata::core::session_zero(*bslot_ss[k][static_cast<size_t>(b0)], g, nullptr, st_stream);
                            if (!conc_green_active &&
                                cudaStreamSynchronize(static_cast<cudaStream_t>(st_stream)) != cudaSuccess) {
                                prep_ok = false;
                            }
                        }
                    } else if (leader.from_ckpt != nullptr) {
                        // ONLY the 1 leader restores `from_ckpt` (once) before prefilling `base_pfx -> shared_L`;
                        // all followers receive `[0..shared_L)` directly via GPU-VRAM multicast.
                        if (conc_green_active) {
                            std::string aerr;
                            const int arc = try_async_restore_ckpt_all_stages(*leader.from_ckpt, b0, aerr);
                            prep_ok = (arc == 1);
                        } else {
                            for (size_t k = 0; k < bslot_ss.size() && prep_ok; ++k) {
                                const strata::core::OnDevice on_k(k == 0 ? strata::core::primary_device() : stages[k - 1]->dev);
                                const auto& ck_part = (k == 0) ? *leader.from_ckpt : leader.from_ckpt->stage_parts[k - 1];
                                if (cudaDeviceSynchronize() != cudaSuccess ||
                                    !checkpoint_restore_fn(ck_part, *bslot_ss[k][static_cast<size_t>(b0)])) {
                                    prep_ok = false;
                                    break;
                                }
                            }
                        }
                        if (prep_ok) {
                            if (batch_mtp && !batch_df2 && static_cast<size_t>(b0) < slot_mtp.size() &&
                                slot_mtp[static_cast<size_t>(b0)]) {
                                auto* m0 = slot_mtp[static_cast<size_t>(b0)].get();
                                const strata::core::OnDevice on_m(m0->device());
                                std::string me_idle;
                                if (m0->idle(me_idle)) m0->kv_restore(base_pfx);
                            }
                            leader.from_ckpt = nullptr;
                        }
                    }
                    if (!prep_ok) {
                        std::string rf_fail;
                        (void) refill_fn(rf_fail);
                        continue;
                    }

                    std::vector<strata::prefill::Prefill::Seg> pfx_seg(1);
                    pfx_seg[0].tokens = leader.all.data() + base_pfx;
                    pfx_seg[0].n = shared_L - base_pfx;
                    pfx_seg[0].pos0 = base_pfx;
                    pfx_seg[0].stage_ss.resize(bslot_ss.size());
                    for (size_t k = 0; k < bslot_ss.size(); ++k) {
                        pfx_seg[0].stage_ss[k] = bslot_ss[k][static_cast<size_t>(b0)].get();
                    }
                    if (vision_cohort) {
                        pfx_seg[0].embd_rows = leader.vis_row_ptr.data();
                        pfx_seg[0].mrope_table = leader.vis_mrope_host.data();
                        pfx_seg[0].mrope_cells = (std::min)(
                            static_cast<int64_t>(leader.vis_mrope_host.size() / 3u),
                            static_cast<int64_t>(leader.all.size()) + 1);
                    }

                    auto prev_oc0 = std::move(last_pf.on_chunk);
                    auto prev_omc0 = std::move(last_pf.on_multi_chunk);
                    last_pf.on_chunk = nullptr;
                    last_pf.on_multi_chunk = nullptr;

                    bool leader_mtp_base_valid = (base_pfx == 0 || leader.mtp_contig_cloned);
                    if (!leader_mtp_base_valid && base_pfx > 0 &&
                        static_cast<size_t>(b0) < slot_mtp.size() && slot_mtp[static_cast<size_t>(b0)]) {
                        auto* m0 = slot_mtp[static_cast<size_t>(b0)].get();
                        leader_mtp_base_valid = (!m0->cell_floor_enabled() || m0->cell_floor() == 0);
                    }
                    const bool want_mtp_cap =
                        !conc_green_active &&
                        badmit_vision_snapshot_mtp_allowed_agx(vision_cohort, env().contig_snapshot_mtp) &&
                        batch_mtp && !batch_df2 && shared_L >= 2 &&
                        static_cast<size_t>(b0) < slot_mtp.size() && slot_mtp[static_cast<size_t>(b0)] &&
                        leader_mtp_base_valid;
                    bool mtp_pfx_ok = false;
                    int leader_mtp_dev = -1;
                    if (want_mtp_cap) {
                        auto* m0 = slot_mtp[static_cast<size_t>(b0)].get();
                        leader_mtp_dev = m0->device();
                        const strata::core::OnDevice on_m(leader_mtp_dev);
                        std::string me_idle;
                        if (m0->idle(me_idle)) {
                            bool m0_ready = true;
                            if (base_pfx == 0) {
                                strata::core::qsa_state_zero(m0->kv_state_rw(), draft_geometry, m0->stream());
                                if (cudaStreamSynchronize(m0->stream()) != cudaSuccess) m0_ready = false;
                            }
                            if (m0_ready) {
                                mtp_pfx_ok = true;
                                const int64_t mtp_limit = contig_mtp_prefix_cells_agx(shared_L);  // strictly [0..shared_L - 1)
                                last_pf.on_multi_chunk = [&, m0, mtp_limit](size_t, const float* R_rows, int64_t T_s,
                                                             int64_t p0_s, std::string& me) -> bool {
                                    if (!mtp_pfx_ok || T_s <= 0 || p0_s < 0 || p0_s >= mtp_limit) return true;
                                    const int64_t T_mtp = std::min<int64_t>(T_s, mtp_limit - p0_s);
                                    if (T_mtp <= 0 || static_cast<size_t>(p0_s + T_mtp) >= leader.all.size()) return true;
                                    static thread_local std::vector<int32_t> nxt_pfx;
                                    nxt_pfx.resize(static_cast<size_t>(T_mtp));
                                    for (int64_t j = 0; j < T_mtp; ++j) {
                                        nxt_pfx[static_cast<size_t>(j)] =
                                            static_cast<int32_t>(leader.all[static_cast<size_t>(p0_s + j + 1)]);
                                    }
                                    const float* R_use = (leader_mtp_dev == last_dev_pfx)
                                        ? R_rows
                                        : grp_mtp.stage_rows_for_device(leader_mtp_dev, last_dev_pfx, R_rows,
                                                                        static_cast<int>(T_mtp), me);
                                    if (R_use == nullptr ||
                                        !m0->prefill(R_use, nxt_pfx.data(), T_mtp, p0_s, me, /*sync=*/true)) {
                                        mtp_pfx_ok = false;
                                        me.clear();
                                    }
                                    return true;
                                };
                            }
                        }
                    }

                    // Run single-segment leader prefill `[base_pfx .. shared_L)`.
                    // `DRR/Sarathi routing` + hard safety invariant: `park_slot` and `checkpoint_restore`
                    // are already complete here; arm `ScopedSarathiYieldHookAgx` strictly around
                    // Phase-1 leader prefill and route long `pfx_seg` (`n > sarathi_q_raw`) through
                    // `prefill_run_conveyor_pp4_agx` so 30K-65K swarm leaders yield strictly on whole
                    // chunk boundaries after `drain_pipeline` instead of blocking active decoders.
                    const bool leader_dec_active = has_active_decoders();
                    const bool leader_sarathi_armed =
                        (!conc_green_active && !vision_cohort && sarathi_q_raw > 0 && leader_dec_active);
                    const bool leader_use_conveyor =
                        !vision_cohort && badmit_leader_should_use_sarathi_conveyor_agx(
                            conc_green_active, sarathi_q_raw, leader_dec_active, pfx_seg[0].n);
                    SarathiYieldContextAgx leader_sarathi_ctx{};
                    if (leader_sarathi_armed) {
                        leader_sarathi_ctx = make_sarathi_yield_ctx(/*drain_async_mtp=*/false);
                    }
                    auto run_leader_pf = [&](std::string& lerr) -> bool {
                        ScopedSarathiYieldHookAgx leader_sarathi_guard(
                            leader_sarathi_armed ? &leader_sarathi_ctx : nullptr);
                        if (leader_use_conveyor) {
                            return prefill_run_conveyor_pp4_agx(
                                sp, static_cast<int>(bslot_ss.size()), pfx_seg, lerr, /*check_packed=*/false);
                        }
                        bool ok_l = false;
                        if (vision_cohort) {
                            const float* const* const saved_embd = sp.embd_rows;
                            struct LeaderEmbdRestore {
                                std::remove_reference_t<decltype(sp)>* p;
                                const float* const* prev;
                                ~LeaderEmbdRestore() noexcept { p->embd_rows = prev; }
                            } embd_guard{&sp, saved_embd};
                            sp.embd_rows = pfx_seg[0].embd_rows;
                            ok_l = sp.run_nodrain_agx(pfx_seg[0].tokens, pfx_seg[0].n, pfx_seg[0].pos0,
                                                      lerr, &pfx_seg[0].stage_ss, /*seg_idx=*/0,
                                                      pfx_seg[0].mrope_table, pfx_seg[0].mrope_cells);
                        } else {
                            ok_l = sp.run_nodrain_agx(pfx_seg[0].tokens, pfx_seg[0].n, pfx_seg[0].pos0,
                                                      lerr, &pfx_seg[0].stage_ss, /*seg_idx=*/0);
                        }
                        std::string dr_err;
                        if (!sp.drain_conveyor_agx(dr_err, /*commit_shadow=*/ok_l) && ok_l) {
                            ok_l = false;
                            lerr = dr_err;
                        }
                        return ok_l;
                    };
                    bool pfx_ok = false;
                    if (conc_green_active) {
                        bool p_ok = true;
                        pfx_ok = conc_green_ctx->run_concurrent_fn(run_leader_pf, pe_pfx, p_ok);
                        if (!p_ok) {
                            green_pump_fatal = true;
                            if (conc_green_ctx->pump_fatal_out != nullptr) *conc_green_ctx->pump_fatal_out = true;
                        }
                    } else {
                        pfx_ok = run_leader_pf(pe_pfx);
                    }
                    last_pf.on_chunk = std::move(prev_oc0);
                    last_pf.on_multi_chunk = std::move(prev_omc0);
                    if (green_pump_fatal) return true;
                    std::string rf_pfx;
                    const bool rf_ok = refill_fn(rf_pfx);
                    if (!pfx_ok || !rf_ok) {
                        if (!pfx_ok && base_pfx > 0) {
                            leader.ok = false;
                            leader.fail_reason = pe_pfx.empty() ? "contig_leader_prefill_failed" : pe_pfx;
                        }
                        continue;
                    }

                    // Capture immutable trunk snapshot & 1-to-(K-1) multicast clone (chunked <= kContigMaxFanout - 1).
                    constexpr size_t kMaxPeersPerWave = static_cast<size_t>(kContigMaxFanout - 1);
                    auto run_mcast_gpu = [&](std::string&) -> bool {
                        bool ok_m = true;
                        std::string serr;
                        const size_t n_peers_total = members.size() - 1u;
                        for (size_t k = 0; k < bslot_ss.size() && ok_m; ++k) {
                            const int dev_k = (k == 0) ? strata::core::primary_device() : stages[k - 1]->dev;
                            void* st_stream = stage_work_stream(k);
                            for (size_t po = 0; po < n_peers_total && ok_m; po += kMaxPeersPerWave) {
                                const size_t cnt = std::min<size_t>(kMaxPeersPerWave, n_peers_total - po);
                                std::vector<strata::core::SessionState*> peers_k;
                                peers_k.reserve(cnt);
                                for (size_t j = 0; j < cnt; ++j) {
                                    peers_k.push_back(bslot_ss[k][static_cast<size_t>(tk[members[1u + po + j]].b)].get());
                                }
                                if (!contig_snapshot_capture_and_multicast_agx(
                                        static_cast<int>(k), dev_k, leader.all.data(), shared_L, lora_ep,
                                        *bslot_ss[k][static_cast<size_t>(b0)], peers_k.data(), static_cast<int>(cnt),
                                        g, st_stream, serr, shared_img_hash, cap_mrope_delta)) {
                                    ok_m = false;
                                    serr.clear();
                                }
                            }
                        }
                        for (size_t k = 0; k < bslot_ss.size() && ok_m; ++k) {
                            const strata::core::OnDevice on_k(k == 0 ? strata::core::primary_device() : stages[k - 1]->dev);
                            void* st_stream = stage_work_stream(k);
                            if (cudaStreamSynchronize(static_cast<cudaStream_t>(st_stream)) != cudaSuccess) ok_m = false;
                        }
                        return ok_m;
                    };
                    bool mcast_ok = false;
                    if (conc_green_active) {
                        std::string m_err;
                        bool p_ok = true;
                        mcast_ok = conc_green_ctx->run_concurrent_fn(run_mcast_gpu, m_err, p_ok);
                        if (!p_ok) {
                            green_pump_fatal = true;
                            if (conc_green_ctx->pump_fatal_out != nullptr) *conc_green_ctx->pump_fatal_out = true;
                            return true;
                        }
                    } else {
                        std::string m_err;
                        mcast_ok = run_mcast_gpu(m_err);
                    }
                    if (!mcast_ok) {
                        // Leader already prefilled cleanly to `shared_L`: advance leader's cursor so it never
                        // re-reads `[base_pfx .. shared_L)` while followers fall back cleanly to normal admission.
                        leader.from_ckpt = nullptr;
                        leader.p.pfx = shared_L;
                        leader.contig_cloned = true;
                        if (mtp_pfx_ok) leader.mtp_contig_cloned = true;
                        continue;
                    }

                    // Register natural boundary `shared_L` in host Prefix Trie.
                    pfx_trie.insert_i64(leader.all.data(), shared_L, lora_ep, shared_img_hash);

                    // Multi-GPU BAR1-P2P MTP capture + 1x cudaMemcpyPeerAsync per remote GPU + local multicast.
                    if (mtp_pfx_ok) {
                        auto* m0 = slot_mtp[static_cast<size_t>(b0)].get();
                        bool leader_idle = false;
                        {
                            const strata::core::OnDevice on_m(leader_mtp_dev);
                            std::string me_idle;
                            leader_idle = m0->idle(me_idle) && (cudaStreamSynchronize(m0->stream()) == cudaSuccess);
                        }
                        if (leader_idle) {
                            leader.mtp_contig_cloned = true;
                            // Group peers by owning MTP device (0..N-1).
                            std::vector<size_t> same_dev_idx;
                            std::vector<int> remote_devs;
                            std::vector<std::vector<size_t>> remote_idx;
                            for (size_t mi = 1u; mi < members.size(); ++mi) {
                                const size_t idx = members[mi];
                                const int bm = tk[idx].b;
                                if (static_cast<size_t>(bm) >= slot_mtp.size() || !slot_mtp[static_cast<size_t>(bm)]) continue;
                                const int pdev = slot_mtp[static_cast<size_t>(bm)]->device();
                                if (pdev == leader_mtp_dev) {
                                    same_dev_idx.push_back(idx);
                                } else {
                                    size_t rpos = remote_devs.size();
                                    for (size_t j = 0; j < remote_devs.size(); ++j) {
                                        if (remote_devs[j] == pdev) { rpos = j; break; }
                                    }
                                    if (rpos == remote_devs.size()) {
                                        remote_devs.push_back(pdev);
                                        remote_idx.emplace_back();
                                    }
                                    remote_idx[rpos].push_back(idx);
                                }
                            }
                            // 1. Local capture + multicast on `leader_mtp_dev`.
                            {
                                const strata::core::OnDevice on_m(leader_mtp_dev);
                                bool local_peers_ok = true;
                                std::vector<strata::core::QsaState*> local_peers;
                                local_peers.reserve(same_dev_idx.size());
                                for (size_t idx : same_dev_idx) {
                                    std::string me_idle;
                                    auto* mp = slot_mtp[static_cast<size_t>(tk[idx].b)].get();
                                    if (!mp->idle(me_idle)) { local_peers_ok = false; break; }
                                    local_peers.push_back(&mp->kv_state_rw());
                                }
                                if (local_peers_ok) {
                                    std::string merr;
                                    bool cap_ok = true;
                                    if (local_peers.empty()) {
                                        cap_ok = contig_snapshot_capture_and_multicast_mtp_agx(
                                            leader_mtp_dev, leader.all.data(), shared_L, lora_ep,
                                            m0->kv_state_rw(), nullptr, 0, draft_geometry, m0->stream(), merr);
                                    } else {
                                        for (size_t po = 0; po < local_peers.size() && cap_ok; po += kMaxPeersPerWave) {
                                            const int cnt = static_cast<int>(std::min<size_t>(kMaxPeersPerWave, local_peers.size() - po));
                                            cap_ok = contig_snapshot_capture_and_multicast_mtp_agx(
                                                leader_mtp_dev, leader.all.data(), shared_L, lora_ep,
                                                m0->kv_state_rw(), local_peers.data() + po, cnt,
                                                draft_geometry, m0->stream(), merr);
                                        }
                                    }
                                    if (cap_ok && cudaStreamSynchronize(m0->stream()) == cudaSuccess) {
                                        for (size_t idx : same_dev_idx) tk[idx].mtp_contig_cloned = true;
                                    }
                                }
                            }
                            // 2. Remote MTP GPUs: 1x `cudaMemcpyPeerAsync` per GPU + local pool capture + local multicast.
                            for (size_t ri = 0; ri < remote_devs.size(); ++ri) {
                                const int rdev = remote_devs[ri];
                                const auto& rm = remote_idx[ri];
                                if (rm.empty()) continue;
                                const strata::core::OnDevice on_r(rdev);
                                auto* mr0 = slot_mtp[static_cast<size_t>(tk[rm[0]].b)].get();
                                bool r_idle = true;
                                std::vector<strata::core::QsaState*> r_rest;
                                r_rest.reserve(rm.size() > 1 ? rm.size() - 1 : 0);
                                for (size_t j = 0; j < rm.size(); ++j) {
                                    std::string me_idle;
                                    auto* mp = slot_mtp[static_cast<size_t>(tk[rm[j]].b)].get();
                                    if (!mp->idle(me_idle)) { r_idle = false; break; }
                                    if (j > 0) r_rest.push_back(&mp->kv_state_rw());
                                }
                                if (!r_idle) continue;
                                std::string merr;
                                const int first_n = static_cast<int>(std::min<size_t>(kMaxPeersPerWave, r_rest.size()));
                                bool r_ok = contig_snapshot_p2p_copy_mtp_to_peer_agx(
                                    leader_mtp_dev, m0->kv_state_rw(), rdev, mr0->kv_state_rw(),
                                    first_n > 0 ? r_rest.data() : nullptr, first_n,
                                    leader.all.data(), shared_L, lora_ep, draft_geometry, mr0->stream(), merr);
                                for (size_t po = static_cast<size_t>(first_n); po < r_rest.size() && r_ok; po += kMaxPeersPerWave) {
                                    const int cnt = static_cast<int>(std::min<size_t>(kMaxPeersPerWave, r_rest.size() - po));
                                    r_ok = contig_snapshot_capture_and_multicast_mtp_agx(
                                        rdev, leader.all.data(), shared_L, lora_ep,
                                        mr0->kv_state_rw(), r_rest.data() + po, cnt,
                                        draft_geometry, mr0->stream(), merr);
                                }
                                if (r_ok && cudaStreamSynchronize(mr0->stream()) == cudaSuccess) {
                                    for (size_t idx : rm) tk[idx].mtp_contig_cloned = true;
                                }
                            }
                        }
                    }

                    for (size_t idx : members) {
                        tk[idx].from_ckpt = nullptr;
                        tk[idx].p.pfx = shared_L;
                        tk[idx].contig_cloned = true;
                    }
                    n_contig_clones += static_cast<int>(members.size() - 1u);
                    any_progress = true;
                    phase_b_inserted = true;
                    // Strictly after `prev_oc0`/`prev_omc0` restore, `drain_conveyor_agx()`, `refill_fn()`,
                    // and stage + MTP stream synchronizations: interleave one decode round between leaders.
                    if (!conc_green_active && !any_shared_kv_flag &&
                        badmit_should_interleave_leader_pump_agx(
                            badmit_mixed_swarm_cap_agx(), conc_green_active, any_shared_kv_flag,
                            has_active_decoders())) {
                        if constexpr (std::is_same_v<decltype(pump_interleave_fn()), bool>) {
                            if (!pump_interleave_fn()) return true;
                        } else {
                            pump_interleave_fn();
                        }
                    }
                }
                if (!any_progress) break;
            }
            // Catch up any solo/stray tickets (e.g. 1 cold ticket alongside 22 `from_ckpt` followers)
            // that now match a newly-inserted natural boundary in `pfx_trie`!
            if (phase_b_inserted && !green_pump_fatal) {
                (void) run_trie_probe_pass(cand_idx);
            }
            if (green_pump_fatal) return true;
        }
    }

    // Out-of-the-Box Delta #1 (`STRATA_BADMIT_ASYNC_PREP=1`, default=0) & conc-green-ctx (`conc_green_active`):
    // Batch all cold slot `session_zero` calls asynchronously per stage. Under `conc_green_active`,
    // launch directly on `green_pool->prefill_cs(k)` with ZERO `cudaDeviceSynchronize()` and ZERO
    // `ver.stream()` contention (CUDA stream order guarantees zero completes strictly before `run_multi`).
    if (conc_green_active || env().badmit_async_prep) {
        std::vector<size_t> to_zero;
        for (size_t i = 0; i < bn; ++i) {
            if (tk[i].ok && tk[i].p.pfx == 0 && !tk[i].contig_cloned) to_zero.push_back(i);
        }
        if (!to_zero.empty()) {
            bool stage_zero_ok = true;
            for (size_t k = 0; k < bslot_ss.size(); ++k) {
                const strata::core::OnDevice on_k(k == 0 ? strata::core::primary_device() : stages[k - 1]->dev);
                void* st_stream = stage_work_stream(k);
                for (size_t idx : to_zero) {
                    strata::core::session_zero(*bslot_ss[k][static_cast<size_t>(tk[idx].b)], g, nullptr, st_stream);
                }
                if (!conc_green_active &&
                    cudaStreamSynchronize(static_cast<cudaStream_t>(st_stream)) != cudaSuccess) {
                    stage_zero_ok = false;
                    break;
                }
            }
            if (!stage_zero_ok) {
                for (size_t idx : to_zero) {
                    tk[idx].ok = false;
                    tk[idx].fail_reason = "async session_zero sync failed";
                }
            }
        }
    }

    for (size_t i = 0; i < bn; ++i) {
        Ticket& t = tk[i];
        if (!t.ok) continue;
        const int b = t.b;
        const int64_t n_i = static_cast<int64_t>(t.all.size());
        if (t.p.pfx == 0 && !t.contig_cloned && !conc_green_active && !env().badmit_async_prep) {
            for (size_t k = 0; k < bslot_ss.size(); ++k) {
                const strata::core::OnDevice on_k(k == 0 ? strata::core::primary_device() : stages[k - 1]->dev);
                strata::core::session_zero(*bslot_ss[k][static_cast<size_t>(b)], g, nullptr, nullptr);
                if (cudaDeviceSynchronize() != cudaSuccess) {
                    t.ok = false;
                    t.fail_reason = "session_zero sync failed";
                    break;
                }
            }
        } else if (t.from_ckpt != nullptr) {
            bool restored_async = false;
            if (conc_green_active) {
                std::string aerr;
                const int arc = try_async_restore_ckpt_all_stages(*t.from_ckpt, b, aerr);
                if (arc == 1) {
                    restored_async = true;
                } else if (arc < 0) {
                    t.ok = false;
                    t.fail_reason = aerr.empty() ? "async checkpoint restore failed" : aerr;
                } else {
                    // Ineligible or active CUDA Graph capture: fail closed cleanly to drain before sync restore.
                    green_streams_guard.restore();
                    if (!fail_closed_to_drain()) return true;
                }
            }
            if (t.ok && !restored_async) {
                for (size_t k = 0; k < bslot_ss.size(); ++k) {
                    const strata::core::OnDevice on_k(k == 0 ? strata::core::primary_device() : stages[k - 1]->dev);
                    const auto& ck_part = (k == 0) ? *t.from_ckpt : t.from_ckpt->stage_parts[k - 1];
                    if (cudaDeviceSynchronize() != cudaSuccess ||
                        !checkpoint_restore_fn(ck_part, *bslot_ss[k][static_cast<size_t>(b)])) {
                        t.ok = false;
                        t.fail_reason = "checkpoint restore failed";
                        break;
                    }
                    if (bslot_ss[k][static_cast<size_t>(b)]->shared_kv) {
                        strata::core::shared_kv_truncate(*bslot_ss[k][static_cast<size_t>(b)], t.p.pfx, nullptr);
                        if (kv_radix_cow_enabled_agx() &&
                            bslot_ss[k][static_cast<size_t>(b)]->shared_kv->active_pages == 0 &&
                            t.p.pfx > 0) {
                            RadixCowMatchResult mr{};
                            std::string aerr;
                            (void) shared_kv_radix_attach_prefix_agx(
                                *bslot_ss[k][static_cast<size_t>(b)]->shared_kv,
                                t.from_ckpt->ids.data(), t.p.pfx,
                                LoraRuntime::instance().kv_cache_key_mix(),
                                nullptr, mr, aerr, /*max_align_tokens=*/t.p.pfx);
                        }
                    }
                }
            }
        }
        if (!t.ok) continue;

        if (batch_mtp && !batch_df2 && static_cast<size_t>(b) < slot_mtp.size() && slot_mtp[static_cast<size_t>(b)]) {
            auto* sm = slot_mtp[static_cast<size_t>(b)].get();
            const strata::core::OnDevice on_mtp(sm->device());
            if (!sm->idle(err)) {
                t.ok = false;
                t.fail_reason = err;
                err.clear();
                continue;
            }
            if (t.from_ckpt != nullptr) sm->kv_restore(t.p.pfx);
            else if (t.mtp_contig_cloned) {
                if (sm->cell_floor_enabled()) sm->set_cell_floor(0);
            } else if (t.contig_cloned) {
                if (sm->cell_floor_enabled()) sm->set_cell_floor(t.p.pfx);
                else {
                    strata::core::qsa_state_zero(sm->kv_state_rw(), draft_geometry, sm->stream());
                    (void) cudaStreamSynchronize(sm->stream());
                }
            }
            sm->set_prompt_len(n_i);
            sm->set_draft_sampling(t.sp);
        }
        bs[static_cast<size_t>(b)].pad_ready = false;
        ver.set_slot_sampling(b, t.sp);
        if (!ver.set_slot_logit_bias(b, t.bias, err)) {
            t.ok = false;
            t.fail_reason = err;
            err.clear();
            continue;
        }
        if (grp_mtp.gpu_sam_active()) {
            (void) grp_mtp.gpu_sam_reset_slot(b);
            (void) grp_mtp.gpu_sam_ingest_prompt_i64(b, t.all.data(), t.all.size());
        }
        if ((plk || (env().piped_suffix && pmtp) || tool_shadow_enabled_agx()) &&
            static_cast<size_t>(b) < slot_sfx.size()) {
            auto& sx = slot_sfx[static_cast<size_t>(b)];
            if (env().burst_edit && !t.p.pred_ids.empty()) {
                (void) seed_suffix_drafter_burst_edit_agx(sx, t.all, t.p.pred_ids);
            } else {
                const auto& h = sx.history();
                const auto act = strata::program::piped_spec::plan_badmit_sam_reuse(
                    false, false, h.data(), h.size(), t.all.data(), t.all.size(),
                    static_cast<size_t>(t.p.pfx), 0ull, 0ull,
                    [](uint64_t acc, int32_t v) noexcept { return (acc ^ static_cast<uint64_t>(v)) * 1099511628211ull; });
                if (act == strata::program::piped_spec::BadmitSamReuseAction::kReusePrefix) {
                    for (size_t j = h.size(); j < t.all.size(); ++j) sx.append(static_cast<int32_t>(t.all[j]));
                } else {
                    sx.reset();
                    for (int64_t tok : t.all) sx.append(static_cast<int32_t>(tok));
                }
                sx.set_prompt_len(t.all.size());
            }
            // Security invariant: store per-request tool_ids strictly per-slot in slot_sfx[b]
            // (NEVER ingest into shared gpu_sam_trie so cross-tenant isolation stays airtight).
            if (tool_shadow_enabled_agx() && !t.p.tool_ids.empty()) {
                sx.set_tool_schema_tokens(t.p.tool_ids.data(), t.p.tool_ids.size());
            }
        }
        const int64_t n_read = n_i - 1 - t.p.pfx;
        if (n_read > 0) {
            strata::prefill::Prefill::Seg sg;
            sg.tokens = t.all.data() + t.p.pfx;
            sg.n = n_read;
            sg.pos0 = t.p.pfx;
            sg.stage_ss.resize(bslot_ss.size());
            for (size_t k = 0; k < bslot_ss.size(); ++k) {
                sg.stage_ss[k] = bslot_ss[k][static_cast<size_t>(b)].get();
            }
            if (vision_cohort) {
                sg.embd_rows = t.vis_row_ptr.data();
                sg.mrope_table = t.vis_mrope_host.data();
                sg.mrope_cells = (std::min)(static_cast<int64_t>(t.vis_mrope_host.size() / 3u), n_i + 1);
            }
            seg_owner.push_back(i);
            segs.push_back(std::move(sg));
            total_pf_toks += n_read;
        }
    }

    int n_admitted = 0;
    auto finalize_ticket = [&](size_t i, double elapsed_ms) {
        Ticket& t = tk[i];
        if (t.emitted) return;
        t.emitted = true;
        if (t.mismatch) {
            std::printf("ERR BGEND_MISMATCH %d\n", t.b);
            std::printf("BADM %d 0\n", t.b);
            return;
        }
        if (!t.ok) {
            std::printf("ERR BADMIT_SLOT %d %s\n", t.b,
                        t.fail_reason.empty() ? "failed" : t.fail_reason.c_str());
            std::printf("BADM %d 0\n", t.b);
            return;
        }
        const int b = t.b;
        const int64_t n_i = static_cast<int64_t>(t.all.size());
        if (batch_mtp && !batch_df2 && !t.mtp_prefilled && (n_i - 1 > t.p.pfx) &&
            static_cast<size_t>(b) < slot_mtp.size() && slot_mtp[static_cast<size_t>(b)]) {
            auto* sm = slot_mtp[static_cast<size_t>(b)].get();
            const strata::core::OnDevice on_mtp(sm->device());
            if (sm->cell_floor_enabled()) {
                sm->set_cell_floor(n_i - 1);
            } else if (t.p.pfx == 0) {
                strata::core::qsa_state_zero(sm->kv_state_rw(), draft_geometry, sm->stream());
                (void) cudaStreamSynchronize(sm->stream());
            }
        }
        const auto now_t = Clock::now();
        auto& sl = bs[static_cast<size_t>(b)];
        // Preserve slot checkpoints ONLY up to `orig_pfx` (the pre-clone prefix already held on slot `b`)
        // so cold slots overwritten by cold-slot-reuse (`orig_pfx == 0`, `p.pfx > 0`) NEVER inherit stale checkpoints
        // from a prior session (`PARK=1` cross-session isolation)
        auto saved_checks = (t.orig_pfx > 0) ? std::move(sl.checks) : decltype(sl.checks){};
        sl = typename BSlotVecT::value_type{};
        sl.active = true;
        sl.img = t.p.is_vision;
        if (t.p.is_vision) {
            if (env().mrope_decoupled_prefill) {
                serve_mrope_decoupled_bind_slot_agx(bslot_ss, stages, b, t.vis_mrope_delta,
                                                    strata::core::primary_device(),
                                                    /*from_vision=*/false, /*force_register=*/true);
                if (t.vis_bcell >= 0) {
                    mrope_decoupled_set_slot_boundary_agx(b, t.vis_bcell, t.vis_bt, t.vis_bh, t.vis_bw);
                }
            }
        } else if (env().mrope_decoupled_prefill) {
            mrope_decoupled_set_slot_delta_agx(b, 0);
        }
        sl.pad_bias_free = t.bias.empty();
        sl.cached_tick = ++slot_cache_clock;
        sl.req_gen = next_batch_gen++;
        sl.prompt_len = t.all.size();
        sl.x = static_cast<int32_t>(t.all.back());
        sl.p = n_i - 1;
        sl.produced = 0;
        sl.max_new = t.p.max_new;
        sl.t0 = now_t;
        sl.t_round = now_t;
        sl.ids.reserve(t.all.size() - 1);
        for (size_t j = 0; j + 1 < t.all.size(); ++j) sl.ids.push_back(static_cast<int32_t>(t.all[j]));
        if (kv_radix_cow_enabled_agx() && !sl.ids.empty() && !t.p.is_vision) {
            const uint64_t lora_ep = LoraRuntime::instance().kv_cache_key_mix();
            for (size_t k = 0; k < bslot_ss.size(); ++k) {
                auto* ss_k = bslot_ss[k][static_cast<size_t>(b)].get();
                if (ss_k == nullptr || !ss_k->shared_kv) continue;
                const strata::core::OnDevice on_k(k == 0 ? strata::core::primary_device() : stages[k - 1]->dev);
                void* st_stream = (k == 0) ? ver.stream() : stages[k - 1]->ver.stream();
                RadixCowCommitResult cm_out{};
                std::string cm_err;
                (void) shared_kv_radix_commit_prefix_agx(*ss_k->shared_kv, sl.ids.data(),
                                                         static_cast<int64_t>(sl.ids.size()),
                                                         lora_ep, st_stream, cm_out, cm_err);
            }
        }
        sl.reply0 = (t.p.pen_from >= 0) ? t.p.pen_from : (n_i - 1);
        sl.pen_n = (t.p.penalty_repeat != 1.0f || t.p.penalty_freq != 0.0f || t.p.penalty_present != 0.0f)
                       ? t.p.penalty_last_n : 0;
        sl.cvec = cvec_cached;
        sl.draft_ready = false;
        sl.n_drafts = 0;
        if (t.p.hold_n > 0 && t.p.hold_id >= 0) {
            sl.hold = strata::core::slot_hold_from(t.p.hold_n, t.p.hold_id, true);
        }
        if (t.orig_pfx > 0) {
            for (auto& ck : saved_checks) {
                if (static_cast<int64_t>(ck.ids.size()) <= t.orig_pfx) sl.checks.push_back(std::move(ck));
            }
        }
        const auto& pc_tel = packed_conveyor_telemetry_agx();
        const unsigned long long pc_att = pc_tel.attempts.load(std::memory_order_relaxed);
        const unsigned long long pc_sy = pc_tel.sarathi_yields.load(std::memory_order_relaxed);
        if (pc_att > 0ULL || pc_sy > 0ULL) {
            std::printf("DONE 0 %lld %.1f 0.0 length 0 0 %lld 0 0 0 0 0.0 %zu 0 chunk=%lld experts_streamed=0 "
                        "packed_conv_hits=%llu packed_conv_attempts=%llu packed_conv_dm16=%llu "
                        "packed_conv_alias=%llu packed_conv_taps=%llu packed_conv_other=%llu sarathi_yields=%llu\n",
                        static_cast<long long>(n_i), elapsed_ms / static_cast<double>(bn),
                        static_cast<long long>(t.p.pfx), t.delta, static_cast<long long>(sp.chunk()),
                        static_cast<unsigned long long>(pc_tel.hits.load(std::memory_order_relaxed)),
                        pc_att,
                        static_cast<unsigned long long>(pc_tel.decline_dm16.load(std::memory_order_relaxed)),
                        static_cast<unsigned long long>(pc_tel.decline_alias.load(std::memory_order_relaxed)),
                        static_cast<unsigned long long>(pc_tel.decline_taps.load(std::memory_order_relaxed)),
                        static_cast<unsigned long long>(pc_tel.decline_other.load(std::memory_order_relaxed)),
                        pc_sy);
        } else {
            std::printf("DONE 0 %lld %.1f 0.0 length 0 0 %lld 0 0 0 0 0.0 %zu 0 chunk=%lld experts_streamed=0\n",
                        static_cast<long long>(n_i), elapsed_ms / static_cast<double>(bn),
                        static_cast<long long>(t.p.pfx), t.delta, static_cast<long long>(sp.chunk()));
        }
        std::printf("BADM %d 1\n", b);
        ++n_admitted;
    };

    // Run coalesced multi-stage layer-major prefill (optionally partitioned into streaming sub-cohorts
    // with decode pump interleaving between sub-cohorts when `STRATA_BADMIT_SUBCOHORT_STREAM=1` AND
    // `total_pf_toks > STRATA_BADMIT_SUBCOHORT_MIN_TOKS` [default 8192] so short `24x58` cohorts stay atomic).
    const int last_dev = stages.empty() ? strata::core::primary_device() : stages.back()->dev;
    std::vector<int64_t> seg_toks_plan;
    seg_toks_plan.reserve(segs.size());
    for (const auto& sg : segs) seg_toks_plan.push_back(sg.n);
    const int64_t sc_max_toks = badmit_subcohort_max_toks_agx();
    const bool sc_stream_on =
        (env().badmit_subcohort_stream ||
         (badmit_mixed_swarm_cap_agx() && sc_max_toks > 0 && has_active_decoders())) &&
        !vision_cohort;
    const auto subcohorts = badmit_plan_subcohort_waves_agx(
        segs.size(), sc_stream_on,
        env().badmit_subcohort_size, any_shared_kv_flag,
        total_pf_toks, badmit_subcohort_min_toks_agx(),
        &seg_toks_plan, sc_max_toks);
    const bool streaming_subcohorts = (subcohorts.size() > 1u);

    // Persistent non-static multi-pool async MTP staging ring owned by `grp_mtp` (`serve()` lifetime,
    // ZERO per-BADMIT cudaMalloc/cudaFree churn, ZERO static destructor, 3-pool BAR1-P2P fences):
    //   - `STRATA_BADMIT_MTP_RING_ASYNC=1`: 2-slot event-fenced ring (`copy_done[2]` / `mtp_done[2]`)
    //     across all same-device + direct BAR1-P2P pools.
    //   - `STRATA_BADMIT_ASYNC_PREP=1`: 1-slot legacy staging bounce.
    const bool use_mtp_ring = env().badmit_mtp_ring_async && !conc_green_active;
    const bool use_mtp_async = (use_mtp_ring || env().badmit_async_prep) && !conc_green_active;
    const int mtp_ring_slots = use_mtp_ring ? 2 : 1;
    bool did_post_fence = false;

    for (size_t sc_idx = 0; sc_idx < subcohorts.size(); ++sc_idx) {
        const size_t sc_lo = subcohorts[sc_idx].first;
        const size_t sc_hi = subcohorts[sc_idx].second;
        std::vector<strata::prefill::Prefill::Seg> sc_segs;
        std::vector<size_t> sc_owner;
        sc_segs.reserve(sc_hi - sc_lo);
        sc_owner.reserve(sc_hi - sc_lo);
        int64_t sc_toks = 0;
        for (size_t s = sc_lo; s < sc_hi; ++s) {
            sc_segs.push_back(segs[s]);
            sc_owner.push_back(seg_owner[s]);
            sc_toks += segs[s].n;
        }

        std::string pe;
        bool lent_ok = lend_fn(sc_toks, pe);
        bool pf_ok = false;
        if (lent_ok) {
            // Suppress solo `on_chunk` and install multi-segment `on_multi_chunk` on the LAST stage's Prefill.
            auto prev_oc = std::move(last_pf.on_chunk);
            auto prev_omc = std::move(last_pf.on_multi_chunk);
            last_pf.on_chunk = nullptr;
            struct RestoreCallbacks {
                PrefillT& p;
                decltype(prev_oc) oc;
                decltype(prev_omc) omc;
                ~RestoreCallbacks() {
                    p.on_chunk = std::move(oc);
                    p.on_multi_chunk = std::move(omc);
                }
            } restore_cb{last_pf, std::move(prev_oc), std::move(prev_omc)};

            if (batch_mtp && !batch_df2 && !conc_green_active) {
                const int64_t hcn_floats = g.hc * g.n_embd;
                last_pf.on_multi_chunk = [&, hcn_floats](size_t seg_idx, const float* R_rows, int64_t T_s,
                                             int64_t p0_s, std::string& me) -> bool {
                    if (seg_idx >= sc_owner.size() || T_s <= 0) return true;
                    Ticket& u = tk[sc_owner[seg_idx]];
                    if (!u.ok || static_cast<size_t>(u.b) >= slot_mtp.size() || !slot_mtp[static_cast<size_t>(u.b)]) return true;
                    if (p0_s < 0 || static_cast<size_t>(p0_s + T_s) >= u.all.size()) return true;
                    static thread_local std::vector<int32_t> nxt;
                    nxt.resize(static_cast<size_t>(T_s));
                    for (int64_t j = 0; j < T_s; ++j) nxt[static_cast<size_t>(j)] = static_cast<int32_t>(u.all[static_cast<size_t>(p0_s + j + 1)]);
                    auto* sm = slot_mtp[static_cast<size_t>(u.b)].get();
                    const bool peer_p2p_ok = use_mtp_ring && grp_mtp.badmit_async_pool_ready(sm->device(), last_dev);
                    const BadmitMtpChunkPlan mtp_plan =
                        badmit_plan_mtp_chunk_agx(vision_cohort, sm->device(), last_dev, use_mtp_async, peer_p2p_ok);
                    if (!mtp_plan.allow_mtp_prefill) {
                        u.mtp_prefill_failed = true;
                        u.mtp_prefilled = false;
                        return true;
                    }
                    const bool want_async = !mtp_plan.force_sync;
                    const float* R_dev = nullptr;
                    bool use_async_call = false;
                    int ring_pool = -1;
                    int ring_slot = 0;
                    if (want_async) {
                        const size_t r_bytes = static_cast<size_t>(T_s) * static_cast<size_t>(hcn_floats) * sizeof(float);
                        R_dev = grp_mtp.badmit_async_stage_rows(sm->device(), last_dev, R_rows, r_bytes,
                                                                sm->stream(), ring_pool, ring_slot, mtp_ring_slots);
                        use_async_call = (R_dev != nullptr && ring_pool >= 0);
                    }
                    if (R_dev == nullptr) {
                        R_dev = grp_mtp.stage_rows_for_device(sm->device(), last_dev, R_rows,
                                                              static_cast<int>(T_s), me);
                    }
                    bool prefill_ok = false;
                    if (R_dev != nullptr) {
                        if (mtp_plan.bind_3d_mrope) {
                            const strata::core::OnDevice on_mtp_vis(sm->device());
                            const int64_t vis_cells = (std::min)(
                                static_cast<int64_t>(u.vis_mrope_host.size() / 3u),
                                static_cast<int64_t>(u.all.size()) + 1);
                            std::string mrope_err;
                            ScopedLmSegMropeAgx vis_mtp_mrope(
                                u.vis_mrope_host.data(), vis_cells, sm->stream(), mrope_err, sm->device());
                            if (vis_mtp_mrope.ok()) {
                                prefill_ok = sm->prefill(R_dev, nxt.data(), T_s, p0_s, me, /*sync=*/true);
                            } else {
                                me = mrope_err;
                            }
                        } else {
                            prefill_ok = sm->prefill(R_dev, nxt.data(), T_s, p0_s, me, /*sync=*/!use_async_call);
                        }
                    }
                    if (!prefill_ok) {
                        std::fprintf(stderr, "strata-agx badmit: slot %d MTP prefill failed (%s)\n",
                                     u.b, me.c_str());
                        u.mtp_prefill_failed = true;
                        u.mtp_prefilled = false;
                        me.clear();
                        return true;
                    }
                    if (use_async_call) {
                        grp_mtp.badmit_async_mark_launched(ring_pool, ring_slot, sm->stream());
                        u.mtp_async_used = true;
                    }
                    if (!u.mtp_prefill_failed) u.mtp_prefilled = true;
                    return true;
                };
            }
            bool pre_cow_ok = true;
            if (!conc_green_active && (env().gdn_cow_fork || kv_radix_cow_enabled_agx())) {
                for (size_t k = 0; k < bslot_ss.size() && pre_cow_ok; ++k) {
                    const strata::core::OnDevice on_k(k == 0 ? strata::core::primary_device() : stages[k - 1]->dev);
                    void* st_stream = (k == 0) ? ver.stream() : stages[k - 1]->ver.stream();
                    for (const auto& sg : sc_segs) {
                        if (k >= sg.stage_ss.size() || sg.stage_ss[k] == nullptr) continue;
                        if (env().gdn_cow_fork && sg.stage_ss[k]->gdn_state != nullptr &&
                            !session_gdn_cow_ensure_all_writable_agx(sg.stage_ss[k]->gdn_state, st_stream)) {
                            pe = "gdn_cow_fork: pre-run_multi ensure_all_writable failed";
                            pre_cow_ok = false;
                            break;
                        }
                        if (kv_radix_cow_enabled_agx() && sg.stage_ss[k]->shared_kv && sg.n > 0 &&
                            !strata::core::shared_kv_prepare_write(*sg.stage_ss[k], sg.pos0, sg.n, st_stream, pe)) {
                            pre_cow_ok = false;
                            break;
                        }
                    }
                    if (pre_cow_ok && cudaStreamSynchronize(static_cast<cudaStream_t>(st_stream)) != cudaSuccess) {
                        pe = "badmit: pre-run_multi CoW materialize sync failed";
                        pre_cow_ok = false;
                    }
                }
            }
            if (conc_green_active) {
                bool all_segs_valid = !sc_segs.empty();
                for (const auto& sg : sc_segs) {
                    if (sg.tokens == nullptr || sg.n <= 0 ||
                        sg.stage_ss.size() > static_cast<size_t>(kConveyorMaxStages)) {
                        all_segs_valid = false;
                        break;
                    }
                }
                if (!badmit_conc_sc_conveyor_eligible_agx(
                        !stages.empty(), prefill_conveyor_pp4_enabled_agx(),
                        vision_cohort, pre_cow_ok, sc_segs.size(), all_segs_valid)) {
                    post_fence_green_to_decode();
                    did_post_fence = true;
                    green_streams_guard.restore();
                    if (!fail_closed_to_drain()) return true;
                }
            }
            const bool sarathi_armed = (!conc_green_active && sarathi_q_raw > 0 && has_active_decoders());
            SarathiYieldContextAgx sarathi_ctx{};
            if (sarathi_armed) {
                sarathi_ctx = make_sarathi_yield_ctx(/*drain_async_mtp=*/use_mtp_async);
            }
            ScopedSarathiYieldHookAgx sarathi_guard(sarathi_armed ? &sarathi_ctx : nullptr);

            auto run_sc_prefill = [&](std::string& run_err) -> bool {
                if (!pre_cow_ok) return false;
                if (conc_green_active) {
                    // Concurrent zero-drain BADMIT (Green Context or Primary-Context Prioritized):
                    // invoke chunk-major PP2/PP4 conveyor directly (trying packed_conveyor when >= 2 segs)
                    // and NEVER fall through to `sp.run_multi()->lm_run()` (`cudaMalloc` deadlock).
                    if (stages.empty() || !prefill_conveyor_pp4_enabled_agx() || vision_cohort || sc_segs.empty()) {
                        run_err = "badmit_conc: conveyor ineligible (refusing lm_run cudaMalloc)";
                        return false;
                    }
                    return prefill_run_conveyor_pp4_agx(
                        sp, static_cast<int>(bslot_ss.size()), sc_segs, run_err,
                        /*check_packed=*/sc_segs.size() >= 2u);
                }
                const bool vision_sarathi_conveyor_ok =
                    vision_cohort &&
                    badmit_vision_sarathi_conveyor_eligible_agx(
                        badmit_vision_sarathi_yield_env_agx(),
                        /*has_next_stage=*/!stages.empty(),
                        /*has_hand_in=*/false,
                        /*has_taps=*/batch_df2,
                        /*has_stage0_embd_rows=*/sp.embd_rows != nullptr,
                        env().badmit_vision_pack,
                        env().mrope_decoupled_prefill,
                        mrope_decoupled_force_global_agx(),
                        prefill_env().pf_cuda_graph,
                        sc_segs,
                        static_cast<size_t>(kConveyorMaxStages));
                const bool check_packed_sc = badmit_vision_conveyor_check_packed_agx(vision_cohort, sc_segs.size());
                if (sarathi_armed && !stages.empty() &&
                    ((!vision_cohort && sc_segs.size() >= 1u) || vision_sarathi_conveyor_ok) &&
                    sc_toks > sarathi_q_raw) {
                    // Large BADMIT cohort (text >= 1 seg, or opt-in vision >= 2 segs passing all
                    // explicit `prefill_conveyor_pp4_eligible_agx` guards) while decoders are live:
                    // route through PP2/PP4 conveyor (`check_packed=false` on vision cohorts) so
                    // whole-chunk / between-segment Sarathi quantum yields run (`0-ULP`).
                    return prefill_run_conveyor_pp4_agx(sp, static_cast<int>(bslot_ss.size()), sc_segs, run_err,
                                                        /*check_packed=*/check_packed_sc);
                }
                bool ok_r = sp.run_multi(sc_segs, run_err);
                if (!ok_r && (!vision_cohort || vision_sarathi_conveyor_ok) &&
                    run_err.rfind("prefill: multi-prompt read declined", 0) == 0) {
                    run_err.clear();
                    if (!stages.empty()) {
                        // Multi-stage PP2/PP4 chunk-major conveyor fallback when layer-major super-chunk
                        // prefill declines (e.g., tight VRAM margin or `STRATA_PF_CONVEYOR_PP4=0`): prevents
                        // cascading BADMIT -> serial BGEN fallback.
                        ok_r = prefill_run_conveyor_pp4_agx(sp, static_cast<int>(bslot_ss.size()), sc_segs, run_err,
                                                            /*check_packed=*/check_packed_sc);
                    } else if (!vision_cohort && sp.suffix_batch_can_run(sc_segs)) {
                        ok_r = sp.run_suffix_batch(sc_segs, run_err);
                    } else if (!vision_cohort) {
                        ok_r = true;
                        for (size_t si = 0; si < sc_segs.size() && ok_r; ++si) {
                            const int b = tk[sc_owner[si]].b;
                            ok_r = sp.run_into_slot(*bslot_ss[0][static_cast<size_t>(b)],
                                                    sc_segs[si].tokens, sc_segs[si].n, sc_segs[si].pos0, run_err);
                        }
                    }
                }
                return ok_r;
            };
            if (conc_green_active) {
                bool p_ok = true;
                pf_ok = conc_green_ctx->run_concurrent_fn(run_sc_prefill, pe, p_ok);
                if (!p_ok) {
                    green_pump_fatal = true;
                    if (conc_green_ctx->pump_fatal_out != nullptr) *conc_green_ctx->pump_fatal_out = true;
                    return true;
                }
                post_fence_green_to_decode();
                did_post_fence = true;
            } else {
                pf_ok = run_sc_prefill(pe);
            }
            // Settle all event-fenced async MTP catchup streams across ALL pools ONCE after prefill completes.
            if (use_mtp_async && batch_mtp && !batch_df2) {
                grp_mtp.badmit_async_drain_all();
                for (size_t idx : sc_owner) {
                    Ticket& u = tk[idx];
                    if (u.mtp_async_used && static_cast<size_t>(u.b) < slot_mtp.size() && slot_mtp[static_cast<size_t>(u.b)]) {
                        auto* sm = slot_mtp[static_cast<size_t>(u.b)].get();
                        const strata::core::OnDevice on_m(sm->device());
                        std::string se;
                        if (!sm->idle(se)) {
                            u.mtp_prefill_failed = true;
                            u.mtp_prefilled = false;
                        }
                    }
                }
            }
            std::string rf_err;
            if (!refill_fn(rf_err) && pf_ok) {
                pf_ok = false;
                pe = rf_err;
            }
        }
        if (!pf_ok) {
            for (size_t idx : sc_owner) {
                tk[idx].ok = false;
                tk[idx].fail_reason = pe.empty() ? "run_multi_declined" : pe;
            }
        }
        if (streaming_subcohorts) {
            const double sc_ms = std::chrono::duration<double, std::milli>(Clock::now() - ba_t0).count();
            for (size_t idx : sc_owner) finalize_ticket(idx, sc_ms);
            std::fflush(stdout);
            if (!conc_green_active && sc_idx + 1u < subcohorts.size()) {
                if constexpr (std::is_same_v<decltype(pump_interleave_fn()), bool>) {
                    if (!pump_interleave_fn()) return true;
                } else {
                    pump_interleave_fn();
                }
            }
        }
    }

    if (conc_green_active && !did_post_fence) {
        post_fence_green_to_decode();
    }
    green_streams_guard.restore();

    // Phase C: Capture natural prompt-end boundary (`n_i - 1`) for up to 2 unclustered
    // solo cold tickets (`!t.contig_cloned`) so staggered follow-up/branching agents hit via Prefix Trie.
    if (env().contig_snapshot_clone && (!vision_cohort || vision_contig_clone_on) && !conc_green_active) {
        const int64_t min_pfx = static_cast<int64_t>(env().contig_snapshot_min_prefix);
        const uint64_t lora_ep = LoraRuntime::instance().kv_cache_key_mix();
        int captured_solo = 0;
        for (size_t i = 0; i < bn && captured_solo < 2; ++i) {
            Ticket& t = tk[i];
            if (!t.ok || t.contig_cloned) continue;
            const int64_t prompt_end = static_cast<int64_t>(t.all.size()) - 1;
            if (prompt_end < min_pfx || (t.orig_pfx > 0 && prompt_end - t.orig_pfx < min_pfx)) continue;
            uint64_t cap_img_hash = 0;
            int32_t cap_mrope_delta = 0;
            if (vision_cohort) {
                if (!t.vis_spans_ok || !t.vis_delta_clean) continue;
                if (!contig_compute_image_prefix_key_agx(t.vis_spans, prompt_end, cap_img_hash) ||
                    cap_img_hash == 0) {
                    continue;
                }
                cap_mrope_delta = t.vis_mrope_delta;
            }
            bool cap_ok = true;
            std::string serr;
            for (size_t k = 0; k < bslot_ss.size() && cap_ok; ++k) {
                const int dev_k = (k == 0) ? strata::core::primary_device() : stages[k - 1]->dev;
                void* st_stream = (k == 0) ? ver.stream() : stages[k - 1]->ver.stream();
                if (!contig_snapshot_capture_and_multicast_agx(
                        static_cast<int>(k), dev_k, t.all.data(), prompt_end, lora_ep,
                        *bslot_ss[k][static_cast<size_t>(t.b)], nullptr, 0, g, st_stream, serr,
                        cap_img_hash, cap_mrope_delta) ||
                    !contig_snapshot_sync_stream_agx(dev_k, st_stream)) {
                    cap_ok = false;
                    serr.clear();
                }
            }
            if (cap_ok) {
                contig_prefix_trie_agx().insert_i64(t.all.data(), prompt_end, lora_ep, cap_img_hash);
                if (badmit_vision_snapshot_mtp_allowed_agx(vision_cohort, env().contig_snapshot_mtp) &&
                    batch_mtp && !batch_df2 && t.mtp_prefilled &&
                    prompt_end >= 2 && static_cast<size_t>(t.b) < slot_mtp.size() && slot_mtp[static_cast<size_t>(t.b)]) {
                    auto* sm = slot_mtp[static_cast<size_t>(t.b)].get();
                    const strata::core::OnDevice on_m(sm->device());
                    std::string me;
                    if (sm->idle(me)) {
                        if (contig_snapshot_capture_and_multicast_mtp_agx(
                                sm->device(), t.all.data(), prompt_end, lora_ep,
                                sm->kv_state_rw(), nullptr, 0, draft_geometry, sm->stream(), me)) {
                            (void) cudaStreamSynchronize(sm->stream());
                        }
                    }
                }
                ++captured_solo;
            }
        }
    }

    const double ba_ms = std::chrono::duration<double, std::milli>(Clock::now() - ba_t0).count();
    for (size_t i = 0; i < bn; ++i) {
        finalize_ticket(i, ba_ms);
    }
    std::fflush(stdout);
    const auto& pc_tel_sum = packed_conveyor_telemetry_agx();
    const unsigned long long pc_att_sum = pc_tel_sum.attempts.load(std::memory_order_relaxed);
    const unsigned long long pc_hit_sum = pc_tel_sum.hits.load(std::memory_order_relaxed);
    const unsigned long long pc_sy_sum = pc_tel_sum.sarathi_yields.load(std::memory_order_relaxed);
    const char* conc_tag = conc_green_active
        ? ((conc_green_ctx != nullptr && conc_green_ctx->primary_prio) ? ", conc_prio=1" : ", conc_green=1")
        : "";
    if (pc_att_sum > 0ULL || pc_sy_sum > 0ULL) {
        std::fprintf(stderr,
                     "strata-agx badmit: admitted %d/%zu slots (%lld prefill tokens, clones=%d%s, "
                     "packed_conv=%llu/%llu, sarathi_yields=%llu) in %.1f ms\n",
                     n_admitted, bn, static_cast<long long>(total_pf_toks), n_contig_clones,
                     conc_tag, pc_hit_sum, pc_att_sum, pc_sy_sum, ba_ms);
    } else {
        std::fprintf(stderr,
                     "strata-agx badmit: admitted %d/%zu slots (%lld prefill tokens, clones=%d%s) in %.1f ms\n",
                     n_admitted, bn, static_cast<long long>(total_pf_toks), n_contig_clones,
                     conc_tag, ba_ms);
    }
    return true;
}

#endif  // !STRATA_BADMIT_CPU_STANDALONE

}  // namespace strata::agx
