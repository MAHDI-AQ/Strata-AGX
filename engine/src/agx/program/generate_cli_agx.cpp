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
#endif

namespace strata::agx::lane_c {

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
