// src/agx/program/generate_cli_agx.cpp - Strata-AGX Lane C startup/CLI/Binary Delta IPC sidecar.
//
// Implements:
//   - A-05: STRATA_THP_DISABLE (prctl PR_SET_THP_DISABLE) & STRATA_DROP_GGUF_PAGECACHE (posix_fadvise)
//   - A-08: Binary Delta IPC (STRATA_BINARY_IPC, STRATA_IPC_DELTA, FAST_PROMPT_PREP, CRC32 prefix verify)
//   - A-14a: STRATA_HOST_CCD0_AFFINITY host thread pinning
//   - B-17: partial_p2p & prewarm_vram_guard startup/post-load wiring
#include "strata/agx/dispatch_conv_mtp.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstdio>
#include <cstring>

#if defined(__linux__)
#include <fcntl.h>
#include <sys/prctl.h>
#include <unistd.h>
#elif defined(_WIN32)
#include <io.h>
#endif
#include <cstdlib>

namespace strata::agx::lane_c {

namespace {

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

}  // namespace

bool generate_parse_agx_flag(const std::string& arg, int argc, char** argv, int& i, int& rc_out) {
    rc_out = 0;
    if (arg == "--resident-experts-only") {
        promote_env_kv("STRATA_RESIDENT_EXPERTS_ONLY", "1", true);
        return true;
    }
    if (arg == "--prefill-slim-workspace") {
        promote_env_kv("STRATA_PREFILL_SLIM_WORKSPACE", "1", true);
        return true;
    }
    if (arg == "--skip-redundant-park") {
        promote_env_kv("STRATA_SKIP_REDUNDANT_MAIN_PARK", "1", false);
        promote_env_kv("STRATA_SKIP_REDUNDANT_SLOT_PARK", "1", false);
        return true;
    }
    if (arg == "--share-batch-rope") {
        promote_env_kv("STRATA_SHARE_BATCH_ROPE", "1", true);
        return true;
    }
    if (arg == "--no-solo-buffers") {
        promote_env_kv("STRATA_NO_SOLO_BUFFERS", "1", true);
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
        promote_env_kv("STRATA_BATCH_MTP_MODE", mode.c_str(), true);
        return true;
    }
    if (arg == "--parallel-stage-checkpoints") {
        promote_env_kv("STRATA_CKPT_THREADS", "1", false);
        return true;
    }
    if (arg == "--concurrent-prefill") {
        promote_env_kv("STRATA_PIPED_CONCURRENT", "1", false);
        return true;
    }
    if (arg == "--group-spread-mtp") {
        promote_env_kv("STRATA_GROUP_SPREAD_MTP", "1", false);
        return true;
    }
    return false;
}

bool generate_piped_mtp_wide_enabled() noexcept {
    const char* w = std::getenv("STRATA_PIPED_MTP_WIDE");
    if (w != nullptr && w[0] != '\0' && w[0] != '0') return true;
    const char* g = std::getenv("STRATA_GROUP_DISTRIBUTED_MTP");
    return g != nullptr && g[0] != '\0' && g[0] != '0';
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

void generate_post_load_init(const std::vector<int>& /*active_devices*/, const std::vector<int>& gguf_fds) {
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
    (void) f;
    (void) gguf_fds;
#endif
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
    const size_t bpos = line.find(" bin=");
    if (bpos == std::string::npos) return false;
    char* endp = nullptr;
    const long long n_tok = std::strtoll(line.c_str() + bpos + 5, &endp, 10);
    if (n_tok < 0 || n_tok > 16777216LL || endp == line.c_str() + bpos + 5) {
        std::fprintf(stderr, "strata-agx: binary ipc: invalid bin= count in '%s'\n", line.c_str());
        line.clear();
        return true;
    }
    const size_t need_bytes = static_cast<size_t>(n_tok) * sizeof(int32_t);
    std::vector<int32_t> ids(static_cast<size_t>(n_tok));
    if (need_bytes > 0 && !read_exact_fd(fd, buf, scanned, reinterpret_cast<uint8_t*>(ids.data()), need_bytes)) {
        std::fprintf(stderr, "strata-agx: binary ipc: truncated payload (expected %zu bytes)\n", need_bytes);
        line.clear();
        return true;
    }
    // Strip " bin=<N>" from the header line.
    const size_t bend = static_cast<size_t>(endp - line.c_str());
    line.erase(bpos, bend - bpos);
    // Rewrite binary command verbs to standard text verbs consumed by generate.cpp.
    if (line.rfind("BGENB ", 0) == 0) {
        line.replace(0, 6, "BGEN ");
    } else if (line.rfind("GENB ", 0) == 0) {
        line.replace(0, 5, "GEN ");
    } else if (line.rfind("BGEND ", 0) == 0 || line.rfind("BGBD ", 0) == 0) {
        // Delta base reconstruction is handled only when delta IPC is active; emit clean ERR if reached uncached.
        std::fprintf(stderr, "strata-agx: binary ipc: delta command '%.*s' requires active prefix base\n",
                     static_cast<int>(std::min<size_t>(5, line.size())), line.c_str());
        line.clear();
        return true;
    }
    if (!ids.empty()) {
        line.push_back(' ');
        line.reserve(line.size() + ids.size() * 8);
        char num[16];
        for (size_t k = 0; k < ids.size(); ++k) {
            if (k > 0) line.push_back(',');
            const int len = std::snprintf(num, sizeof(num), "%d", ids[k]);
            if (len > 0) line.append(num, static_cast<size_t>(len));
        }
    }
    return true;
}

bool generate_handle_nvme_ipc_line(const std::string& line) {
    if (line.rfind("NVME_HYDRATE_START ", 0) == 0 || line.rfind("NVME_CLONE_BASE ", 0) == 0) {
        const size_t sp1 = line.find(' ');
        const size_t sp2 = (sp1 != std::string::npos) ? line.find(' ', sp1 + 1) : std::string::npos;
        const std::string req_id = (sp1 != std::string::npos)
                                       ? line.substr(sp1 + 1, (sp2 != std::string::npos ? sp2 - sp1 - 1 : std::string::npos))
                                       : "0";
        std::printf("MISS %s\n", req_id.c_str());
        std::fflush(stdout);
        return true;
    }
    if (line.rfind("NVME_HYDRATE_POLL ", 0) == 0) {
        std::printf("MISS\n");
        std::fflush(stdout);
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
        err = "binary ipc delta: prefix_len exceeds cached base length";
        return false;
    }
    if (delta_len > 0 && delta_ids == nullptr) {
        err = "binary ipc delta: null delta payload";
        return false;
    }
    if (prefix_len > 0 && expected_prefix_crc32 != 0u) {
        const uint32_t actual = generate_ipc_crc32_prefix(base_ids, prefix_len);
        if (actual != expected_prefix_crc32) {
            err = "binary ipc delta: prefix CRC32 mismatch";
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
