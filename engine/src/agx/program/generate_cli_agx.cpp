// src/agx/program/generate_cli_agx.cpp - Strata-AGX Lane C startup/CLI/Binary Delta IPC sidecar.
//
// Implements:
//   - Typed AgxGenOpts backing all 15 AGX CLI flags (zero dead setenv() shims)
//   - A-05: STRATA_THP_DISABLE (prctl PR_SET_THP_DISABLE) & STRATA_DROP_GGUF_PAGECACHE (posix_fadvise)
//   - A-08: Binary Delta IPC (BGENB/GENB/BGEND/BGBD, CRC32 prefix check, base token cache, zero-hang ERR)
//   - A-09: BADMIT cohort header dispatch & clean fallback
//   - A-14a: STRATA_HOST_CCD0_AFFINITY host thread pinning
//   - A-18: NVME_CACHE_STATUS / NVME_FLUSH_ALL / NVME_HYDRATE_START / NVME_CLONE_BASE / NVME_HYDRATE_POLL
//   - B-17: partial_p2p & prewarm_vram_guard startup/post-load wiring
#include "strata/agx/dispatch_conv_mtp.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <unordered_map>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/prctl.h>
#include <unistd.h>
#elif defined(_WIN32)
#include <io.h>
#endif

namespace strata::agx::lane_c {

namespace {

AgxGenOpts g_opts{};
AgxReqMeta g_cur_req_meta{};

// Per-slot and per-base_key prompt token caches enabling real BGEND / BGBD delta reconstruction.
std::mutex g_delta_mu;
std::unordered_map<int, std::vector<int32_t>> g_slot_bases;
std::unordered_map<std::string, std::vector<int32_t>> g_named_bases;

// Zero-CSV handoff side-table: reader thread moves decoded int32_t token vectors here and appends
// only a tiny `@<id>` handle to the IPC line; main loop pops the vector in O(1) without snprintf/from_chars.
std::mutex g_bin_payload_mu;
uint64_t g_next_bin_id = 1;
std::deque<uint64_t> g_bin_payload_order;
std::unordered_map<uint64_t, std::vector<int32_t>> g_bin_payloads;
constexpr size_t kMaxPendingBinPayloads = 4096;

// When BADMIT fails because batch_admit is disabled, drain the matching N BGBD frames silently
// so the stdin stream never desynchronizes.
std::atomic<int> g_skip_orphan_bgbd{0};

void promote_env_kv(const char* key, const char* val, bool overwrite = false) {
#if defined(_WIN32)
    if (!overwrite) {
        const char* cur = std::getenv(key);
        if (cur != nullptr && cur[0] != '\0') return;
    }
    _putenv_s(key, val);
#else
    ::setenv(key, val, overwrite ? 1 : 0);
#endif
}

bool env_truthy(const char* key) noexcept {
    const char* v = std::getenv(key);
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

bool read_exact_fd(int fd, std::string& buf, size_t& scanned, uint8_t* dst, size_t need) {
    size_t got = 0;
    if (!buf.empty()) {
        const size_t take = std::min(need, buf.size());
        std::memcpy(dst, buf.data(), take);
        buf.erase(0, take);
        scanned = 0;
        got = take;
    }
    while (got < need) {
#if defined(_WIN32)
        const int n = ::_read(fd, dst + got, static_cast<unsigned>(need - got));
        if (n <= 0) return false;
#else
        const ssize_t n = ::read(fd, dst + got, need - got);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
#endif
        got += static_cast<size_t>(n);
    }
    return true;
}

std::string extract_kv(const std::string& line, const char* key) {
    const std::string needle = std::string(" ") + key + "=";
    const size_t pos = line.find(needle);
    if (pos == std::string::npos) return {};
    const size_t vs = pos + needle.size();
    const size_t ve = line.find(' ', vs);
    return line.substr(vs, ve == std::string::npos ? std::string::npos : ve - vs);
}

bool parse_u64_hex(const std::string& s, uint64_t& out) noexcept {
    if (s.empty()) return false;
    char* endp = nullptr;
    const unsigned long long v = std::strtoull(s.c_str(), &endp, 16);
    if (endp == s.c_str() || *endp != '\0') return false;
    out = static_cast<uint64_t>(v);
    return true;
}

int parse_slot_after_verb(const std::string& line, size_t verb_len) noexcept {
    if (line.size() <= verb_len) return -1;
    char* endp = nullptr;
    const long s = std::strtol(line.c_str() + verb_len, &endp, 10);
    if (endp == line.c_str() + verb_len) return -1;
    return static_cast<int>(s);
}

void store_base_tokens_locked(int slot, const std::string& base_save_key, int64_t base_save_len,
                              const std::vector<int32_t>& ids) {
    g_slot_bases[slot] = ids;
    if (!base_save_key.empty() && !ids.empty()) {
        const size_t keep = (base_save_len > 0 && static_cast<size_t>(base_save_len) <= ids.size())
                                ? static_cast<size_t>(base_save_len)
                                : ids.size();
        g_named_bases[base_save_key].assign(ids.begin(), ids.begin() + static_cast<std::ptrdiff_t>(keep));
    }
}

bool lookup_base_tokens_locked(int slot, const std::string& base_key, std::vector<int32_t>& out) {
    if (!base_key.empty()) {
        auto it = g_named_bases.find(base_key);
        if (it != g_named_bases.end()) {
            out = it->second;
            return true;
        }
    }
    auto it = g_slot_bases.find(slot);
    if (it != g_slot_bases.end()) {
        out = it->second;
        return true;
    }
    return false;
}

void append_bin_handle(std::string& line, std::vector<int32_t>&& ids) {
    if (ids.empty()) return;
    uint64_t handle = 0;
    {
        std::lock_guard<std::mutex> lk(g_bin_payload_mu);
        handle = g_next_bin_id++;
        if (g_next_bin_id == 0) g_next_bin_id = 1;
        while (g_bin_payloads.size() >= kMaxPendingBinPayloads && !g_bin_payload_order.empty()) {
            g_bin_payloads.erase(g_bin_payload_order.front());
            g_bin_payload_order.pop_front();
        }
        if (g_bin_payload_order.size() > 2 * g_bin_payloads.size() + 64) {
            while (!g_bin_payload_order.empty() && g_bin_payloads.find(g_bin_payload_order.front()) == g_bin_payloads.end()) {
                g_bin_payload_order.pop_front();
            }
        }
        g_bin_payload_order.push_back(handle);
        g_bin_payloads.emplace(handle, std::move(ids));
    }
    line.push_back(' ');
    line.push_back('@');
    char num[32];
    const int len = std::snprintf(num, sizeof(num), "%llu", static_cast<unsigned long long>(handle));
    if (len > 0) line.append(num, static_cast<size_t>(len));
}

void emit_reply(const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    std::vprintf(fmt, ap);
    va_end(ap);
    std::fflush(stdout);
}

}  // namespace

const AgxGenOpts& agx_gen_opts() noexcept { return g_opts; }
AgxGenOpts& agx_gen_opts_mut() noexcept { return g_opts; }

void generate_reset_req_meta() noexcept { g_cur_req_meta = AgxReqMeta{}; }
AgxReqMeta& generate_cur_req_meta_mut() noexcept { return g_cur_req_meta; }
const AgxReqMeta& generate_cur_req_meta() noexcept { return g_cur_req_meta; }

bool generate_parse_agx_req_kv(const std::string& key, const std::string& val, AgxReqMeta& out) noexcept {
    if (key == "nvme_key") { out.nvme_key = val; return true; }
    if (key == "allow_nvme") { out.allow_nvme = std::atoi(val.c_str()) != 0 ? 1 : 0; return true; }
    if (key == "base_key") { out.base_key = val; return true; }
    if (key == "base_save_key") { out.base_save_key = val; return true; }
    if (key == "base_save_len") { out.base_save_len = std::max<int64_t>(0, std::atoll(val.c_str())); return true; }
    if (key == "tail_anchor") { out.tail_anchor = std::atoll(val.c_str()); return true; }
    if (key == "pfx") { out.pfx = std::max<int64_t>(0, std::atoll(val.c_str())); return true; }
    if (key == "pfx_hash") {
        uint64_t h = 0;
        if (parse_u64_hex(val, h)) {
            out.pfx_hash = h;
            out.has_pfx_hash = true;
        }
        return true;
    }
    return false;
}

void generate_note_prompt_tokens_for_delta(int slot, const std::vector<int32_t>& ids, const AgxReqMeta& meta) {
    if (ids.empty()) return;
    std::lock_guard<std::mutex> lk(g_delta_mu);
    store_base_tokens_locked(slot, meta.base_save_key, meta.base_save_len, ids);
}

void generate_note_prompt_tokens_for_delta(int slot, const int32_t* ids, size_t n_ids, const AgxReqMeta& meta) {
    if (ids == nullptr || n_ids == 0) return;
    std::vector<int32_t> copy(ids, ids + n_ids);
    std::lock_guard<std::mutex> lk(g_delta_mu);
    store_base_tokens_locked(slot, meta.base_save_key, meta.base_save_len, copy);
}

bool generate_parse_agx_flag(const std::string& arg, int argc, char** argv, int& i, int& rc_out) {
    rc_out = 0;
    if (arg == "--resident-experts-only") {
        g_opts.resident_experts_only = true;
        return true;
    }
    if (arg == "--prefill-slim-workspace") {
        g_opts.prefill_slim_workspace = true;
        std::fprintf(stderr, "strata-agx: --prefill-slim-workspace recorded (active where prefill backend supports slim workspace)\n");
        return true;
    }
    if (arg == "--skip-redundant-park") {
        g_opts.skip_redundant_park = true;
        return true;
    }
    if (arg == "--share-batch-rope") {
        g_opts.share_batch_rope = true;
        return true;
    }
    if (arg == "--no-solo-buffers") {
        g_opts.no_solo_buffers = true;
        return true;
    }
    if (arg == "--batch-mtp-mode") {
        if (i + 1 >= argc) {
            std::fprintf(stderr, "strata generate: --batch-mtp-mode needs a value ('distributed' or 'shared')\n");
            rc_out = 2;
            return true;
        }
        const std::string mode = argv[++i];
        if (mode != "distributed" && mode != "shared") {
            std::fprintf(stderr, "strata generate: --batch-mtp-mode must be 'distributed' or 'shared'\n");
            rc_out = 2;
            return true;
        }
        g_opts.batch_mtp_mode = mode;
        return true;
    }
    if (arg == "--parallel-stage-checkpoints") {
        g_opts.parallel_stage_checkpoints = true;
        // STRATA_CKPT_THREADS is actively read by generate.cpp:19275/19300.
        promote_env_kv("STRATA_CKPT_THREADS", "1", false);
        return true;
    }
    if (arg == "--concurrent-prefill") {
        g_opts.concurrent_prefill = true;
        // STRATA_PIPED_CONCURRENT is actively read by generate.cpp:9672/25188+.
        promote_env_kv("STRATA_PIPED_CONCURRENT", "1", false);
        return true;
    }
    if (arg == "--group-spread-mtp") {
        g_opts.group_spread_mtp = true;
        // Actively read by env_conv_mtp.hpp & generate_piped_mtp_wide_enabled().
        promote_env_kv("STRATA_GROUP_DISTRIBUTED_MTP", "1", false);
        promote_env_kv("STRATA_PIPED_MTP_WIDE", "1", false);
        return true;
    }
    if (arg == "--distributed-mtp") {
        g_opts.distributed_mtp = true;
        promote_env_kv("STRATA_GROUP_DISTRIBUTED_MTP", "1", false);
        promote_env_kv("STRATA_PIPED_MTP_WIDE", "1", false);
        return true;
    }
    if (arg == "--handoff-fp8") {
        g_opts.handoff_fp8 = true;
        std::fprintf(stderr, "strata-agx: --handoff-fp8 accepted as no-op (v0.2.37 layer-split handoff uses native format)\n");
        return true;
    }
    if (arg == "--lm-head-fp8") {
        g_opts.lm_head_fp8 = true;
        std::fprintf(stderr, "strata-agx: --lm-head-fp8 accepted as no-op (v0.2.37 lm-head uses native format)\n");
        return true;
    }
    if (arg == "--zero-dram-sampler") {
        g_opts.zero_dram_sampler = true;
        // Actively read by env_decode.hpp (STRATA_SPLIT_HEAD_ZERO_DRAM) / native_head.cpp.
        promote_env_kv("STRATA_SPLIT_HEAD_ZERO_DRAM", "1", false);
        return true;
    }
    if (arg == "--park-keep-checkpoints") {
        if (i + 1 >= argc) {
            std::fprintf(stderr, "strata generate: --park-keep-checkpoints needs a non-negative integer\n");
            rc_out = 2;
            return true;
        }
        char* endp = nullptr;
        const long v = std::strtol(argv[++i], &endp, 10);
        if (endp == argv[i] || *endp != '\0' || v < 0) {
            std::fprintf(stderr, "strata generate: --park-keep-checkpoints must be a non-negative integer\n");
            rc_out = 2;
            return true;
        }
        g_opts.park_keep_checkpoints = static_cast<int>(v);
        return true;
    }
    if (arg == "--lora") {
        if (i + 1 >= argc || argv[i + 1][0] == '\0') {
            std::fprintf(stderr, "strata generate: --lora needs FILE[:SCALE]\n");
            rc_out = 2;
            return true;
        }
        g_opts.lora_spec = argv[++i];
        return true;
    }
    return false;
}

bool generate_piped_mtp_wide_enabled() noexcept {
    if (g_opts.group_spread_mtp || g_opts.distributed_mtp) return true;
    return env_truthy("STRATA_PIPED_MTP_WIDE") ||
           env_truthy("STRATA_GROUP_DISTRIBUTED_MTP") ||
           env_truthy("STRATA_GROUP_SPREAD_MTP") ||
           env_truthy("STRATA_DISTRIBUTED_MTP");
}

bool generate_batch_mtp_distributed_requested(bool base_dist_mtp) noexcept {
    bool dist = base_dist_mtp || g_opts.distributed_mtp || env_truthy("STRATA_DISTRIBUTED_MTP");
    std::string mode = g_opts.batch_mtp_mode;
    if (mode.empty()) {
        if (const char* mv = std::getenv("STRATA_BATCH_MTP_MODE")) mode = mv;
    }
    if (mode == "distributed") dist = true;
    else if (mode == "shared") dist = false;
    return dist;
}

void generate_startup_init(int /*argc*/, char** /*argv*/) {
    const auto& f = flags();

#if defined(__linux__) && defined(PR_SET_THP_DISABLE)
    if (f.thp_disable) {
        if (::prctl(PR_SET_THP_DISABLE, 1, 0, 0, 0) == 0) {
            std::fprintf(stderr, "strata-agx: STRATA_THP_DISABLE=1 disabled transparent huge pages for process\n");
        } else {
            std::fprintf(stderr, "strata-agx: STRATA_THP_DISABLE=1 prctl(PR_SET_THP_DISABLE) failed (errno=%d)\n", errno);
        }
    }
#endif

    if (f.host_ccd0_affinity) {
        if (session_apply_host_ccd0_affinity()) {
            std::fprintf(stderr, "strata-agx: STRATA_HOST_CCD0_AFFINITY=1 pinned host thread to CCD0\n");
        }
    }

    if (f.partial_p2p) {
        std::fprintf(stderr, "strata-agx: STRATA_PARTIAL_P2P=1 enabled partial P2P matrix probe\n");
    }
    if (f.prewarm_vram_guard) {
        std::fprintf(stderr, "strata-agx: STRATA_PREWARM_VRAM_GUARD=1 enabled boot prewarm VRAM accounting\n");
    }
}

void generate_post_load_init(const std::vector<int>& active_devices, const std::vector<int>& gguf_fds) {
    const auto& f = flags();
#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
    if (f.drop_gguf_pagecache && !gguf_fds.empty()) {
        size_t evicted = 0;
        for (int fd : gguf_fds) {
            if (fd < 0) continue;
            if (::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED) == 0) ++evicted;
        }
        std::fprintf(stderr, "strata-agx: STRATA_DROP_GGUF_PAGECACHE=1 evicted %zu non-PLE GGUF fd(s)\n", evicted);
    }
#else
    (void) gguf_fds;
#endif
    if (f.group_distributed_mtp || f.merkle_cursor || f.conv_base_dedup || f.batch_admit || f.nvme_persist) {
        std::fprintf(stderr,
                     "strata-agx: post-load ready (devs=%zu, dist_mtp=%d, merkle=%d, base_dedup=%d, badmit=%d, nvme=%d, "
                     "hrrn=%d, interleave=%d, piped_grace_fix=%d, q4_shared=%d, chunk256=%d, chain_wide=%d, quad_fast=%d)\n",
                     active_devices.size(),
                     f.group_distributed_mtp ? 1 : 0,
                     f.merkle_cursor ? 1 : 0,
                     f.conv_base_dedup ? 1 : 0,
                     f.batch_admit ? 1 : 0,
                     f.nvme_persist ? 1 : 0,
                     f.sched_hrrn ? 1 : 0,
                     f.interleave_aged ? 1 : 0,
                     f.piped_grace_fix ? 1 : 0,
                     mtp_q4_shared_enabled() ? 1 : 0,
                     mtp_attn_chunk256_enabled() ? 1 : 0,
                     mtp_chain_wide_enabled() ? 1 : 0,
                     mtp_quad_fast_enabled() ? 1 : 0);
    }
}

void generate_shutdown_cleanup() noexcept {
    session_restore_host_ccd0_affinity();
}

bool generate_is_binary_ipc_line(const std::string& line) noexcept {
    if (line.rfind("BGENB ", 0) == 0 || line.rfind("GENB ", 0) == 0 ||
        line.rfind("BGEND ", 0) == 0 || line.rfind("BGBD ", 0) == 0) {
        return true;
    }
    if (flags().binary_ipc &&
        (line.rfind("BGENI ", 0) == 0 || line.rfind("GENI ", 0) == 0) &&
        line.find(" bin=") != std::string::npos) {
        return true;
    }
    return false;
}

bool generate_rewrite_binary_ipc_line(std::string& line, std::string& buf, size_t& scanned, int fd) {
    if (!generate_is_binary_ipc_line(line)) return false;

    const bool is_bgenb = line.rfind("BGENB ", 0) == 0;
    const bool is_genb = line.rfind("GENB ", 0) == 0;
    const bool is_bgend = line.rfind("BGEND ", 0) == 0;
    const bool is_bgbd = line.rfind("BGBD ", 0) == 0;
    const int slot = (is_bgenb || is_bgend || is_bgbd) ? parse_slot_after_verb(line, 6) : -1;

    const size_t bpos = line.find(" bin=");
    if (bpos == std::string::npos) {
        if (is_bgend) {
            emit_reply("ERR BGEND_MISMATCH missing_bin_count\n");
            line.clear();
            return true;
        }
        if (is_bgbd) {
            emit_reply("ERR BADMIT_SLOT %d missing_bin_count\nBADM %d 0\n", slot, slot);
            line.clear();
            return true;
        }
        return false;
    }

    char* endp = nullptr;
    const long long n_tok = std::strtoll(line.c_str() + bpos + 5, &endp, 10);
    if (n_tok < 0 || n_tok > 16777216LL || endp == line.c_str() + bpos + 5) {
        std::fprintf(stderr, "strata-agx: binary ipc: invalid bin= count in '%s'\n", line.c_str());
        if (is_bgend) emit_reply("ERR BGEND_MISMATCH bad_bin_count\n");
        else if (is_bgbd) emit_reply("ERR BADMIT_SLOT %d bad_bin_count\nBADM %d 0\n", slot, slot);
        else emit_reply("ERR BGENB bad_bin_count\n");
        line.clear();
        return true;
    }

    const size_t need_bytes = static_cast<size_t>(n_tok) * sizeof(int32_t);
    std::vector<int32_t> ids(static_cast<size_t>(n_tok));
    if (need_bytes > 0 && !read_exact_fd(fd, buf, scanned, reinterpret_cast<uint8_t*>(ids.data()), need_bytes)) {
        std::fprintf(stderr, "strata-agx: binary ipc: truncated payload (expected %zu bytes)\n", need_bytes);
        if (is_bgend) emit_reply("ERR BGEND_MISMATCH truncated_payload\n");
        else if (is_bgbd) emit_reply("ERR BADMIT_SLOT %d truncated_payload\nBADM %d 0\n", slot, slot);
        else emit_reply("ERR BGENB truncated_payload\n");
        line.clear();
        return true;
    }

    // If a preceding BADMIT was rejected, silently swallow its trailing BGBD frames.
    if (is_bgbd) {
        int cur = g_skip_orphan_bgbd.load(std::memory_order_acquire);
        while (cur > 0) {
            if (g_skip_orphan_bgbd.compare_exchange_weak(cur, cur - 1, std::memory_order_acq_rel)) {
                line.clear();
                return true;
            }
        }
    }

    const std::string base_key = extract_kv(line, "base_key");
    const std::string base_save_key = extract_kv(line, "base_save_key");
    const std::string base_save_len_s = extract_kv(line, "base_save_len");
    const int64_t base_save_len = base_save_len_s.empty() ? 0 : std::max<int64_t>(0, std::atoll(base_save_len_s.c_str()));

    // Strip " bin=<N>" from the header line.
    const size_t bend = static_cast<size_t>(endp - line.c_str());
    line.erase(bpos, bend - bpos);

    if (is_bgenb) {
        line.replace(0, 6, "BGEN ");
        {
            std::lock_guard<std::mutex> lk(g_delta_mu);
            store_base_tokens_locked(slot, base_save_key, base_save_len, ids);
        }
        append_bin_handle(line, std::move(ids));
        return true;
    }
    if (is_genb) {
        line.replace(0, 5, "GEN ");
        {
            std::lock_guard<std::mutex> lk(g_delta_mu);
            store_base_tokens_locked(-1, base_save_key, base_save_len, ids);
        }
        append_bin_handle(line, std::move(ids));
        return true;
    }
    if (is_bgend || is_bgbd) {
        const std::string pfx_s = extract_kv(line, "pfx");
        const std::string pfx_hash_s = extract_kv(line, "pfx_hash");
        const size_t pfx_len = pfx_s.empty() ? 0u : static_cast<size_t>(std::max<long long>(0, std::atoll(pfx_s.c_str())));
        uint64_t pfx_hash = 0;
        const bool has_hash = parse_u64_hex(pfx_hash_s, pfx_hash);

        std::vector<int32_t> full_ids;
        if (pfx_len == 0) {
            full_ids = std::move(ids);
        } else {
            std::vector<int32_t> base_ids;
            bool found = false;
            {
                std::lock_guard<std::mutex> lk(g_delta_mu);
                found = lookup_base_tokens_locked(slot, base_key, base_ids);
            }
            if (!found) {
                if (is_bgend) emit_reply("ERR BGEND_MISMATCH base_miss\n");
                else emit_reply("ERR BADMIT_SLOT %d base_miss\nBADM %d 0\n", slot, slot);
                line.clear();
                return true;
            }
            std::string derr;
            const uint32_t expected_crc = has_hash ? static_cast<uint32_t>(pfx_hash & 0xFFFFFFFFULL) : 0u;
            if (!generate_decode_binary_delta_tokens(base_ids.data(), base_ids.size(), pfx_len,
                                                     expected_crc, ids.data(), ids.size(), full_ids, derr)) {
                std::fprintf(stderr, "strata-agx: binary ipc delta rejected (slot=%d): %s\n", slot, derr.c_str());
                if (is_bgend) emit_reply("ERR BGEND_MISMATCH %s\n", derr.c_str());
                else emit_reply("ERR BADMIT_SLOT %d %s\nBADM %d 0\n", slot, derr.c_str(), slot);
                line.clear();
                return true;
            }
        }
        {
            std::lock_guard<std::mutex> lk(g_delta_mu);
            store_base_tokens_locked(slot, base_save_key, base_save_len, full_ids);
        }
        line.replace(0, is_bgend ? 6 : 5, "BGEN ");
        append_bin_handle(line, std::move(full_ids));
        return true;
    }

    // BGENI / GENI with bin=<N>: keep verb, cache delta base, attach zero-CSV handle.
    {
        const int img_slot = (line.rfind("BGENI ", 0) == 0) ? parse_slot_after_verb(line, 6) : -1;
        std::lock_guard<std::mutex> lk(g_delta_mu);
        store_base_tokens_locked(img_slot, base_save_key, base_save_len, ids);
    }
    append_bin_handle(line, std::move(ids));
    return true;
}

int generate_take_binary_ipc_tokens(const char* s, std::vector<int64_t>& out, std::string& err) {
    if (s == nullptr) return 0;
    const char* p = s;
    while (*p == ' ' || *p == '\t') ++p;
    if (*p != '@') return 0;
    ++p;
    const char* num_start = p;
    while (*p >= '0' && *p <= '9') ++p;
    if (p == num_start) {
        err = "invalid binary token handle";
        return -1;
    }
    uint64_t handle = 0;
    const auto parsed = std::from_chars(num_start, p, handle);
    if (parsed.ec != std::errc{} || parsed.ptr != p || handle == 0) {
        err = "invalid binary token handle";
        return -1;
    }
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
    if (*p != '\0') {
        err = "unexpected trailing data after binary token handle";
        return -1;
    }
    std::vector<int32_t> raw;
    {
        std::lock_guard<std::mutex> lk(g_bin_payload_mu);
        auto it = g_bin_payloads.find(handle);
        if (it == g_bin_payloads.end()) {
            err = "missing binary token payload";
            return -1;
        }
        raw = std::move(it->second);
        g_bin_payloads.erase(it);
        if (g_bin_payloads.empty()) g_bin_payload_order.clear();
    }
    if (raw.empty()) {
        err = "token list was empty";
        out.clear();
        return -1;
    }
    out.resize(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) {
        if (raw[i] < 0) {
            err = "invalid token id: expected an integer in [0, 2147483647]";
            out.clear();
            return -1;
        }
        out[i] = static_cast<int64_t>(raw[i]);
    }
    return 1;
}

std::string generate_put_binary_ipc_tokens(const std::vector<int64_t>& ids) {
    std::vector<int32_t> raw;
    raw.reserve(ids.size());
    for (int64_t v : ids) raw.push_back(static_cast<int32_t>(v));
    uint64_t id = 0;
    {
        std::lock_guard<std::mutex> lk(g_bin_payload_mu);
        id = g_next_bin_id++;
        if (id == 0) id = g_next_bin_id++;
        g_bin_payloads.emplace(id, std::move(raw));
        g_bin_payload_order.push_back(id);
        while (g_bin_payload_order.size() > kMaxPendingBinPayloads) {
            g_bin_payloads.erase(g_bin_payload_order.front());
            g_bin_payload_order.pop_front();
        }
    }
    return "@" + std::to_string(id);
}

void generate_skip_orphan_bgbd(int count) noexcept {
    if (count > 0) g_skip_orphan_bgbd.fetch_add(count, std::memory_order_acq_rel);
}

bool generate_parse_badmit_header(const std::string& line,
                                  int max_batch_slots,
                                  std::vector<int>& slots_out,
                                  int& raw_cnt_out,
                                  std::string& err_out) {
    slots_out.clear();
    raw_cnt_out = 0;
    err_out.clear();
    if (line.rfind("BADMIT ", 0) != 0) {
        err_out = "not_badmit";
        return false;
    }
    const char* p = line.c_str() + 7;
    char* endp = nullptr;
    const long cnt = std::strtol(p, &endp, 10);
    if (endp == p || cnt < 1 || cnt > 1024) {
        err_out = "bad_cohort_size";
        return false;
    }
    raw_cnt_out = static_cast<int>(cnt);
    if (!flags().batch_admit) {
        err_out = "disabled (set STRATA_BATCH_ADMIT=1)";
        return false;
    }
    BadmitCohortBudget budget{};
    budget.max_slots = (max_batch_slots > 0) ? max_batch_slots : 8;
    if (!generate_badmit_admit_check(static_cast<int>(cnt), 0, 0, budget, err_out)) {
        return false;
    }
    slots_out.reserve(static_cast<size_t>(cnt));
    for (long i = 0; i < cnt; ++i) {
        while (*endp == ' ' || *endp == '\t') ++endp;
        char* se = nullptr;
        const long s = std::strtol(endp, &se, 10);
        if (se == endp || s < 0 || s >= budget.max_slots) {
            slots_out.clear();
            err_out = "a slot is missing or out of range";
            return false;
        }
        for (int prev : slots_out) {
            if (prev == static_cast<int>(s)) {
                slots_out.clear();
                err_out = "duplicate slot";
                return false;
            }
        }
        slots_out.push_back(static_cast<int>(s));
        endp = se;
    }
    return true;
}

bool generate_parse_badmit_ticket_line(const std::string& line,
                                       int expected_slot,
                                       BadmitTicketMeta& out,
                                       std::string& err_out) {
    out = BadmitTicketMeta{};
    err_out.clear();
    if (line.rfind("BGEN ", 0) != 0) {
        out.batch_eligible = false;
        err_out = "expected BGEN ticket";
        return false;
    }
    const char* p = line.c_str() + 5;
    char* e1 = nullptr;
    const long slot = std::strtol(p, &e1, 10);
    char* e2 = nullptr;
    const long long mn = std::strtoll(e1, &e2, 10);
    if (e1 == p || e2 == e1 || mn < 1 || static_cast<int>(slot) != expected_slot) {
        out.batch_eligible = false;
        err_out = "slot or max_new mismatch";
        return false;
    }
    out.slot = static_cast<int>(slot);
    out.max_new = static_cast<int64_t>(mn);
    const char* cur = e2;
    for (;;) {
        while (*cur == ' ' || *cur == '\t') ++cur;
        if (*cur == '\0') break;
        if (*cur == '@') {
            const char* hs = cur;
            while (*cur != '\0' && *cur != ' ' && *cur != '\t') ++cur;
            out.handle.assign(hs, static_cast<size_t>(cur - hs));
            while (*cur == ' ' || *cur == '\t') ++cur;
            if (*cur != '\0') out.batch_eligible = false;
            break;
        }
        const char* ts = cur;
        while (*cur != '\0' && *cur != ' ' && *cur != '\t') ++cur;
        const std::string tok(ts, static_cast<size_t>(cur - ts));
        const size_t eq = tok.find('=');
        if (eq == std::string::npos) {
            out.batch_eligible = false;
            break;
        }
        const std::string key = tok.substr(0, eq);
        const std::string val = tok.substr(eq + 1);
        const float fv = std::strtof(val.c_str(), nullptr);
        if (key == "temperature") out.temperature = fv;
        else if (key == "top_p") out.top_p = fv;
        else if (key == "top_k") out.top_k = std::atoi(val.c_str());
        else if (key == "min_p") out.min_p = fv;
        else if (key == "seed") out.seed = std::strtoull(val.c_str(), nullptr, 10);
        else if (key == "penalty_last_n") out.penalty_last_n = std::atoi(val.c_str());
        else if (key == "penalty_repeat") out.penalty_repeat = fv;
        else if (key == "penalty_freq") out.penalty_freq = fv;
        else if (key == "penalty_present") out.penalty_present = fv;
        else if (key == "ckpt") out.ckpt = (std::atoi(val.c_str()) != 0);
        else if (key == "cvec") {
            out.cvec = (std::atoi(val.c_str()) != 0);
            if (!out.cvec) out.batch_eligible = false;
        } else if (key == "pfx") {
            out.pfx = std::max<int64_t>(0, std::atoll(val.c_str()));
        } else if (key == "mask") {
            if (std::atoi(val.c_str()) != 0) out.batch_eligible = false;
        } else if (key == "pfx_hash" || key == "allow_nvme" || key == "base_key" ||
                   key == "base_save_key" || key == "base_save_len" || key == "nvme_key" ||
                   key == "nvme_rev" || key == "turn_k" || key == "tail_anchor" ||
                   key == "slot_read" || key == "aux_cpus") {
            // Safe metadata ignored on cold/exact-prefix batched run_multi path.
        } else {
            // Unsupported per-request option (logit_bias, allowed, hold, logprobs, draft, img_keys, loop_*, etc.).
            out.batch_eligible = false;
        }
    }
    if (out.handle.empty()) out.batch_eligible = false;
    return true;
}

bool generate_handle_nvme_ipc_line(const std::string& line,
                                   size_t ram_slots,
                                   size_t ram_bytes,
                                   size_t ram_cap,
                                   size_t evictions,
                                   const char* evicted_keys,
                                   int max_batch_slots) {
    if (line == "NVME_CACHE_STATUS") {
        emit_reply(
            "NVME_CACHE_STATUS ram_slots=%zu ram_bytes=%zu ram_cap=%zu evictions=%zu evicted_keys=%s "
            "nvme_spills=0 nvme_idle_flushes=0 nvme_shutdown_flushes=0 nvme_hydrates=0 nvme_skips=0 "
            "compat_key=none tbw_used_bytes=0 tbw_budget_bytes=0 tbw_paused=0\n",
            ram_slots, ram_bytes, ram_cap, evictions,
            (evicted_keys != nullptr && evicted_keys[0] != '\0') ? evicted_keys : "none");
        return true;
    }
    if (line == "NVME_FLUSH_ALL") {
        emit_reply("NVME_FLUSH_ALL OK queued=0 flushed=0\n");
        return true;
    }
    if (line.rfind("NVME_HYDRATE_START ", 0) == 0 || line.rfind("NVME_CLONE_BASE ", 0) == 0) {
        // Exact 977aa8f6c:29429 / nvme_tier.py:408 contract when NVMe persist is inactive.
        emit_reply("MISS\n");
        return true;
    }
    if (line.rfind("NVME_HYDRATE_POLL ", 0) == 0) {
        // Exact 977aa8f6c:29427 / nvme_tier.py:198 contract when NVMe persist is inactive.
        emit_reply("FAILED nvme_persist_disabled\n");
        return true;
    }
    if (line.rfind("BADMIT ", 0) == 0) {
        const char* p = line.c_str() + 7;
        char* endp = nullptr;
        const long cnt = std::strtol(p, &endp, 10);
        if (endp == p || cnt < 1) {
            emit_reply("ERR BADMIT bad_cohort_size\n");
            return true;
        }
        std::string reason;
        BadmitCohortBudget budget{};
        budget.max_slots = (max_batch_slots > 0) ? max_batch_slots : 8;
        if (!flags().batch_admit) {
            g_skip_orphan_bgbd.fetch_add(static_cast<int>(cnt), std::memory_order_acq_rel);
            emit_reply("ERR BADMIT disabled (set STRATA_BATCH_ADMIT=1)\n");
            return true;
        }
        if (!generate_badmit_admit_check(static_cast<int>(cnt), 0, 0, budget, reason)) {
            g_skip_orphan_bgbd.fetch_add(static_cast<int>(cnt), std::memory_order_acq_rel);
            emit_reply("ERR BADMIT %s\n", reason.c_str());
            return true;
        }
        // Accepted: trailing BGBD frames are rewritten to BGEN by generate_rewrite_binary_ipc_line()
        // and each emits its own BADM <slot> 1 (or ERR BADMIT_SLOT + BADM <slot> 0).
        return true;
    }
    return false;
}

uint32_t generate_ipc_crc32_prefix(const int32_t* ids, size_t n) noexcept {
    static const std::array<uint32_t, 256> tab = [] {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            t[i] = c;
        }
        return t;
    }();
    uint32_t h = 0xFFFFFFFFu;
    if (ids == nullptr) return 0u;
    for (size_t i = 0; i < n; ++i) {
        const uint32_t uv = static_cast<uint32_t>(ids[i]);
        h = tab[(h ^ (uv & 0xFFu)) & 0xFFu] ^ (h >> 8);
        h = tab[(h ^ ((uv >> 8) & 0xFFu)) & 0xFFu] ^ (h >> 8);
        h = tab[(h ^ ((uv >> 16) & 0xFFu)) & 0xFFu] ^ (h >> 8);
        h = tab[(h ^ ((uv >> 24) & 0xFFu)) & 0xFFu] ^ (h >> 8);
    }
    return h ^ 0xFFFFFFFFu;
}

bool generate_decode_binary_delta_tokens(const int32_t* base_ids,
                                         size_t base_len,
                                         size_t prefix_len,
                                         uint32_t expected_prefix_crc32,
                                         const int32_t* delta_ids,
                                         size_t delta_len,
                                         std::vector<int32_t>& out_ids,
                                         std::string& err) {
    if (prefix_len > base_len || (prefix_len > 0 && base_ids == nullptr)) {
        err = "binary_ipc_delta_prefix_len_exceeds_base";
        return false;
    }
    if (delta_len > 0 && delta_ids == nullptr) {
        err = "binary_ipc_delta_null_payload";
        return false;
    }
    if (prefix_len > 0 && expected_prefix_crc32 != 0u) {
        const uint32_t actual = generate_ipc_crc32_prefix(base_ids, prefix_len);
        if (actual != expected_prefix_crc32) {
            err = "binary_ipc_delta_crc32_mismatch";
            return false;
        }
    }
    out_ids.clear();
    out_ids.reserve(prefix_len + delta_len);
    if (prefix_len > 0) out_ids.insert(out_ids.end(), base_ids, base_ids + prefix_len);
    if (delta_len > 0) out_ids.insert(out_ids.end(), delta_ids, delta_ids + delta_len);
    return true;
}

}  // namespace strata::agx::lane_c
