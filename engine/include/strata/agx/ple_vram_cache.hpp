#pragma once
// include/strata/agx/ple_vram_cache.hpp - Distributed Per-GPU BF16 PLE Hot VRAM + Host-UVA Cache.
//
// Distributed multi-GPU PleVramCache so each GPU stage owns a
// balanced local 1.0-1.5 GiB BF16 PLE hot shard (never pinning 4 GiB onto CUDA0 alone),
// strictly respecting upstream `ple_raw_dev` VRAM accounting and PartialP2pMatrix
// peer-access safety.
//
// Bijection proof:
//   With `S` shards (`row_id -> (shard = row_id % S, local_row = row_id / S)`), each shard
//   stores `local_n_rows = ceil(n_rows / S)` in a 4-way set-associative table of `N_sets = 2^k`.
//   Bijection holds iff `((local_n_rows - 1) >> k) < 0xFF` (0xFF strictly reserved as empty tag).
//   For q4_lite (`PLE_HEAD_DIM=128`, `rb_dev=256 B`, `n_rows=160,003,584`):
//     - 1 GPU @ 1024 MiB (`k=20`): (160M - 1) >> 20 = 152 < 255 -> exact bijection.
//     - 2 GPUs @ 1024-1536 MiB/GPU (`2.0-3.0 GiB` total, `k=20` each): (80M - 1) >> 20 = 76 < 255.
//     - 4 GPUs @ 1024-1536 MiB/GPU (`4.0-6.0 GiB` total, `k=20` each): (40M - 1) >> 20 = 38 < 255.

#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/env_prefill.hpp"
#include "strata/agx/ple_sharded_compressed.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <thread>
#include <vector>
#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace strata::kernels {
class PleTable;
}  // namespace strata::kernels

namespace strata::agx {

inline constexpr uint8_t  kPleVramEmptyTag    = 0xFFu;
inline constexpr uint32_t kPleVramEmptyTag4   = 0xFFFFFFFFu;
inline constexpr uint32_t kPleVramWays        = 4u;
inline constexpr uint32_t kPleVramMissRingCap = 65536u;
inline constexpr uint32_t kPleVramMissEmpty   = 0xFFFFFFFFu;
inline constexpr uint32_t kPleVramPromoteMax  = 1024u;
inline constexpr uint32_t kPleVramBuckets     = cuda::kPleVramBuckets;  // 64 capacity-proportional routing buckets
inline constexpr uint32_t kPleVramBloomBits   = 1u << 25;  // 4 MiB TinyLFU/Bloom scan filter
inline constexpr uint64_t kPleVramMinReserveMib = 350ull;  // Hard >=350 MiB free-VRAM safety floor

enum class PleVramFormat : uint8_t {
    BF16 = 0,
    Q8_0 = 1,
};

inline constexpr uint32_t ple_vram_row_stride_host(PleVramFormat fmt, uint32_t head_dim) noexcept {
    if (fmt == PleVramFormat::BF16) return head_dim * 2u;
    return (head_dim / 32u) * 34u;
}

inline constexpr uint32_t ple_vram_row_stride_dev(PleVramFormat fmt, uint32_t head_dim) noexcept {
    const uint32_t raw = ple_vram_row_stride_host(fmt, head_dim);
    return (fmt == PleVramFormat::BF16) ? raw : ((raw + 15u) & ~15u);
}

inline constexpr bool ple_vram_bijective_ok(uint64_t local_n_rows, uint32_t log2_sets) noexcept {
    if (local_n_rows == 0 || log2_sets == 0 || log2_sets >= 31u) return false;
    return ((local_n_rows - 1ull) >> log2_sets) < static_cast<uint64_t>(kPleVramEmptyTag);
}

inline constexpr bool ple_vram_bijective_n_sets_ok(uint64_t local_n_rows, uint32_t n_sets) noexcept {
    if (local_n_rows == 0ull || n_sets == 0u) return false;
    return ((local_n_rows - 1ull) / static_cast<uint64_t>(n_sets)) < static_cast<uint64_t>(kPleVramEmptyTag);
}

/// Select maximum 4-way set count `n_sets` (power-of-two OR arbitrary non-power-of-two via PleFastDiv32)
/// fitting strictly inside `budget_bytes` (including BOTH 4*rb_dev pool + 4B tag4 per set) while
/// preserving exact 8-bit quotient-tag bijection `((local_n_rows - 1) / n_sets) < 255`.
/// Snaps down to exact power-of-two when within <= 2% of budget so hot lookups use 1-cycle bitmask.
inline uint32_t ple_vram_select_n_sets(uint64_t budget_bytes, PleVramFormat fmt, uint32_t head_dim,
                                       uint64_t local_n_rows) noexcept {
    if (budget_bytes == 0ull || local_n_rows == 0ull || head_dim == 0u) return 0u;
    const uint64_t rb_dev = static_cast<uint64_t>(ple_vram_row_stride_dev(fmt, head_dim));
    const uint64_t bytes_per_set = static_cast<uint64_t>(kPleVramWays) * rb_dev + sizeof(uint32_t);
    uint64_t n_sets = budget_bytes / bytes_per_set;
    if (n_sets > (1ull << 29)) n_sets = (1ull << 29);
    if (n_sets == 0ull) return 0u;
    if (n_sets > 1ull && (n_sets & (n_sets - 1ull)) != 0ull) {
        uint64_t p2 = 1ull;
        while ((p2 << 1) <= n_sets) p2 <<= 1;
        // Snap to exact power-of-two when overhead is <= 2% and bijection holds.
        if ((n_sets - p2) * 50ull <= n_sets &&
            ple_vram_bijective_n_sets_ok(local_n_rows, static_cast<uint32_t>(p2))) {
            n_sets = p2;
        }
    }
    const uint32_t ns32 = static_cast<uint32_t>(n_sets);
    return ple_vram_bijective_n_sets_ok(local_n_rows, ns32) ? ns32 : 0u;
}

/// Per-GPU entry parsed from `STRATA_PLE_VRAM_PER_GPU_MIB_LIST`:
///   - `<N>` (e.g. `3584`): explicit MiB cap (`0` = skip this logical GPU)
///   - `auto` / `auto:<reserve_mib>` (e.g. `auto:1350`, `auto:1800`): dynamically use all free VRAM
///     above `max(reserve_mib, kPleVramMinReserveMib) + ple_raw_dev` on that GPU.
struct PleVramGpuBudgetSpec {
    uint64_t cap_mib = 0;
    uint64_t reserve_mib = 0;
    bool     is_auto = false;
    bool active() const noexcept { return is_auto || cap_mib > 0ull; }
};

/// Parse comma-separated per-GPU budget specs (`"3072,1536,1028,3072"`, `"2560,0,1028,2580"`,
/// `"auto:1350,auto:1800,auto:1350,auto:1350"`, or mixed numeric + `auto:<reserve>`).
/// Preserves explicit `0` entries cleanly to skip that logical GPU.
inline bool ple_vram_parse_per_gpu_budget_specs(const std::string& list,
                                                std::vector<PleVramGpuBudgetSpec>& out) {
    out.clear();
    if (list.empty()) return false;
    auto is_auto_kw = [](const char* s) noexcept -> bool {
        auto lo = [](char c) noexcept -> char {
            return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
        };
        return lo(s[0]) == 'a' && lo(s[1]) == 'u' && lo(s[2]) == 't' && lo(s[3]) == 'o' &&
               (s[4] == '\0' || s[4] == ':' || s[4] == ',' || s[4] == ' ' || s[4] == '\t');
    };
    bool any_active = false;
    const char* p = list.c_str();
    while (*p != '\0') {
        while (*p == ' ' || *p == '\t') ++p;
        if (*p == '\0') break;
        PleVramGpuBudgetSpec spec{};
        if (is_auto_kw(p)) {
            spec.is_auto = true;
            p += 4;
            if (*p == ':') {
                ++p;
                char* end = nullptr;
                const long long rv = std::strtoll(p, &end, 10);
                if (end != p && rv > 0) {
                    spec.reserve_mib = static_cast<uint64_t>(rv);
                }
                if (end != p) p = end;
            }
            any_active = true;
            while (*p != '\0' && *p != ',') ++p;
        } else {
            char* end = nullptr;
            const long long v = std::strtoll(p, &end, 10);
            if (end == p) {
                while (*p != '\0' && *p != ',') ++p;
            } else {
                spec.cap_mib = (v > 0) ? static_cast<uint64_t>(v) : 0ull;
                if (spec.cap_mib > 0ull) any_active = true;
                p = end;
            }
        }
        out.push_back(spec);
        while (*p == ' ' || *p == '\t') ++p;
        if (*p == ',') ++p;
    }
    return any_active;
}

/// Backward-compatible numeric parser overload (explicit MiB caps; `auto:<reserve>` yields cap=0 in
/// uint64_t vector — use `ple_vram_parse_per_gpu_budget_specs` or the spec overload for `auto`).
inline bool ple_vram_parse_per_gpu_mib_list(const std::string& list, std::vector<uint64_t>& out) {
    std::vector<PleVramGpuBudgetSpec> specs;
    const bool any = ple_vram_parse_per_gpu_budget_specs(list, specs);
    out.clear();
    out.reserve(specs.size());
    bool any_num = false;
    for (const auto& s : specs) {
        out.push_back(s.is_auto ? 0ull : s.cap_mib);
        if (!s.is_auto && s.cap_mib > 0ull) any_num = true;
    }
    return any && any_num;
}

inline bool ple_vram_parse_per_gpu_mib_list(const std::string& list,
                                            std::vector<PleVramGpuBudgetSpec>& out) {
    return ple_vram_parse_per_gpu_budget_specs(list, out);
}

/// 64-bucket capacity-proportional weighted shard routing plan (`S` shards, `sum(shard_weight) == 64`).
/// Exact bijection `global_row = (group << 6) | bucket <-> (shard, local_row = group * shard_weight[s] + rank)`:
///   - Monotonic `bucket_rank` per shard guarantees any prefix `[0, P)` maps bijectively onto the exact
///     contiguous interval `[0, local_prefix[s])` with zero gaps (preserving `bigram_end` & tight 8-bit tags).
///   - Smooth Weighted Round-Robin interleaves buckets evenly across shards (reduces to `r % S` when equal).
struct PleVramWeightedPlan {
    uint32_t n_shards = 0;
    uint8_t  shard_weight[cuda::kPleVramMaxShards] = {};
    uint8_t  bucket_shard[kPleVramBuckets] = {};
    uint8_t  bucket_rank[kPleVramBuckets] = {};
    uint64_t local_n_rows[cuda::kPleVramMaxShards] = {};
    uint64_t local_bigram_end[cuda::kPleVramMaxShards] = {};
};

inline bool ple_vram_build_weighted_plan(const std::vector<uint64_t>& avail_bytes,
                                         uint64_t n_rows, uint64_t bigram_end,
                                         PleVramWeightedPlan& out) noexcept {
    out = {};
    const size_t S = avail_bytes.size();
    if (S == 0 || S > cuda::kPleVramMaxShards || n_rows == 0ull) return false;
    double total = 0.0;
    for (size_t s = 0; s < S; ++s) {
        if (avail_bytes[s] == 0ull) return false;
        total += static_cast<double>(avail_bytes[s]);
    }
    if (total <= 0.0) return false;

    out.n_shards = static_cast<uint32_t>(S);
    double ideal[cuda::kPleVramMaxShards] = {};
    uint32_t w[cuda::kPleVramMaxShards] = {};
    uint32_t w_sum = 0u;
    for (size_t s = 0; s < S; ++s) {
        ideal[s] = static_cast<double>(kPleVramBuckets) * static_cast<double>(avail_bytes[s]) / total;
        const uint32_t fl = static_cast<uint32_t>(ideal[s]);
        w[s] = (fl >= 1u) ? fl : 1u;
        w_sum += w[s];
    }
    while (w_sum < kPleVramBuckets) {
        size_t best = 0;
        double best_rem = -1e9;
        for (size_t s = 0; s < S; ++s) {
            const double rem = ideal[s] - static_cast<double>(w[s]);
            if (rem > best_rem ||
                (rem == best_rem && avail_bytes[s] > avail_bytes[best])) {
                best_rem = rem;
                best = s;
            }
        }
        ++w[best];
        ++w_sum;
    }
    while (w_sum > kPleVramBuckets) {
        size_t best = S;
        double best_excess = -1e9;
        for (size_t s = 0; s < S; ++s) {
            if (w[s] <= 1u) continue;
            const double excess = static_cast<double>(w[s]) - ideal[s];
            if (best == S || excess > best_excess ||
                (excess == best_excess && avail_bytes[s] < avail_bytes[best])) {
                best_excess = excess;
                best = s;
            }
        }
        if (best == S) return false;
        --w[best];
        --w_sum;
    }
    for (size_t s = 0; s < S; ++s) out.shard_weight[s] = static_cast<uint8_t>(w[s]);

    // Smooth Weighted Round-Robin (exact w[s] buckets per shard, smoothly interleaved).
    int acc[cuda::kPleVramMaxShards] = {};
    uint8_t rem_w[cuda::kPleVramMaxShards] = {};
    uint8_t next_rank[cuda::kPleVramMaxShards] = {};
    for (size_t s = 0; s < S; ++s) rem_w[s] = out.shard_weight[s];
    for (uint32_t b = 0; b < kPleVramBuckets; ++b) {
        size_t best = S;
        int best_acc = (std::numeric_limits<int>::min)();
        for (size_t s = 0; s < S; ++s) {
            acc[s] += static_cast<int>(out.shard_weight[s]);
            if (rem_w[s] > 0u && (best == S || acc[s] > best_acc)) {
                best_acc = acc[s];
                best = s;
            }
        }
        if (best == S) return false;
        acc[best] -= static_cast<int>(kPleVramBuckets);
        --rem_w[best];
        out.bucket_shard[b] = static_cast<uint8_t>(best);
        out.bucket_rank[b] = next_rank[best]++;
    }

    auto count_prefix = [&](uint64_t prefix_rows, size_t s) noexcept -> uint64_t {
        const uint64_t q = prefix_rows >> 6;
        const uint32_t r = static_cast<uint32_t>(prefix_rows & 63ull);
        uint64_t extra = 0ull;
        for (uint32_t b = 0; b < r; ++b) {
            if (out.bucket_shard[b] == static_cast<uint8_t>(s)) ++extra;
        }
        return q * static_cast<uint64_t>(out.shard_weight[s]) + extra;
    };
    const uint64_t clamped_bg = (bigram_end < n_rows) ? bigram_end : n_rows;
    for (size_t s = 0; s < S; ++s) {
        out.local_n_rows[s] = count_prefix(n_rows, s);
        out.local_bigram_end[s] = count_prefix(clamped_bg, s);
    }
    return true;
}

inline void ple_vram_route_weighted(const PleVramWeightedPlan& plan, uint32_t global_row,
                                    uint32_t& shard_out, uint32_t& local_row_out) noexcept {
    if (plan.n_shards <= 1u) {
        shard_out = 0u;
        local_row_out = global_row;
        return;
    }
    const uint32_t bucket = global_row & 63u;
    const uint32_t group  = global_row >> 6;
    const uint32_t sh     = static_cast<uint32_t>(plan.bucket_shard[bucket]);
    const uint32_t rank   = static_cast<uint32_t>(plan.bucket_rank[bucket]);
    shard_out = sh;
    local_row_out = group * static_cast<uint32_t>(plan.shard_weight[sh]) + rank;
}

inline uint32_t ple_vram_unroute_weighted(const PleVramWeightedPlan& plan,
                                          uint32_t shard, uint32_t local_row) noexcept {
    if (plan.n_shards <= 1u || shard >= plan.n_shards) return local_row;
    const uint32_t w = static_cast<uint32_t>(plan.shard_weight[shard]);
    if (w == 0u) return local_row;
    const uint32_t group = local_row / w;
    const uint32_t rank  = local_row % w;
    for (uint32_t b = 0; b < kPleVramBuckets; ++b) {
        if (plan.bucket_shard[b] == static_cast<uint8_t>(shard) &&
            plan.bucket_rank[b] == static_cast<uint8_t>(rank)) {
            return (group << 6) | b;
        }
    }
    return local_row;
}

/// Resolve free-VRAM safety floor in bytes (`>= 350 MiB` hard floor for boot init).
inline uint64_t ple_vram_resolve_reserve_bytes(uint64_t env_reserve_mib) noexcept {
    const uint64_t mib = (env_reserve_mib >= kPleVramMinReserveMib) ? env_reserve_mib : kPleVramMinReserveMib;
    return mib << 20;
}

/// Live `std::getenv` probe so early `env()` singleton freeze can NEVER hide `STRATA_PLE_VRAM_*`
/// (including `auto:<reserve>` lists) when `PleTable::open()` runs before or after env mutation.
inline bool ple_vram_requested_live() noexcept {
    auto env_pos_u64 = [](const char* name) noexcept -> bool {
        const char* v = std::getenv(name);
        return v != nullptr && v[0] != '\0' && std::atoll(v) > 0;
    };
    if (env_pos_u64("STRATA_PLE_VRAM_CACHE_MIB") || env_pos_u64("STRATA_PLE_VRAM_PER_GPU_MIB")) {
        return true;
    }
    if (const char* pgl = std::getenv("STRATA_PLE_VRAM_PER_GPU_MIB_LIST"); pgl != nullptr && pgl[0] != '\0') {
        std::vector<PleVramGpuBudgetSpec> specs;
        if (ple_vram_parse_per_gpu_budget_specs(pgl, specs)) return true;
    }
    if (!env().ple_vram_per_gpu_mib_list.empty()) {
        std::vector<PleVramGpuBudgetSpec> specs;
        if (ple_vram_parse_per_gpu_budget_specs(env().ple_vram_per_gpu_mib_list, specs)) return true;
    }
    if (detail::parse_ple_vram_compact_env() != PleCompactMode::Off) {
        return true;
    }
    return ple_vram_requested() || ple_vram_compact_enabled();
}

inline bool ple_hugepage_ram_live() noexcept {
    const char* v = std::getenv("STRATA_PLE_HUGEPAGE_RAM");
    if (v != nullptr && v[0] != '\0') {
        if (v[0] == '0' && v[1] == '\0') return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        return std::strcmp(v, "true") == 0 || std::strcmp(v, "TRUE") == 0 || std::strcmp(v, "on") == 0;
    }
    return env().ple_hugepage_ram;
}

inline uint32_t ple_vram_select_log2_sets(uint64_t budget_mib, PleVramFormat fmt, uint32_t head_dim,
                                          uint64_t local_n_rows) noexcept {
    if (budget_mib == 0 || local_n_rows == 0 || head_dim == 0) return 0u;
    const uint64_t budget_bytes = budget_mib * (1024ull * 1024ull);
    const uint64_t rb_dev = static_cast<uint64_t>(ple_vram_row_stride_dev(fmt, head_dim));
    uint32_t best = 0u;
    for (uint32_t k = 1u; k <= 26u; ++k) {
        const uint64_t slots = static_cast<uint64_t>(kPleVramWays) << k;
        if (slots > budget_bytes / rb_dev) break;
        if (slots * rb_dev > budget_bytes) break;
        if (ple_vram_bijective_ok(local_n_rows, k)) best = k;
    }
    return best;
}

inline constexpr uint32_t ple_vram_set(uint32_t local_row, uint32_t set_mask) noexcept {
    return local_row & set_mask;
}

inline constexpr uint8_t ple_vram_tag(uint32_t local_row, uint32_t log2_sets) noexcept {
    return static_cast<uint8_t>((local_row >> log2_sets) & 0xFFu);
}

inline int ple_vram_find_way(uint32_t tag4, uint8_t tag) noexcept {
    const uint32_t x = tag4 ^ (static_cast<uint32_t>(tag) * 0x01010101u);
    const uint32_t nz = ((x & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | x;
    const uint32_t eq = ~nz & 0x80808080u;
    if (eq == 0u) return -1;
    if (eq & 0x00000080u) return 0;
    if (eq & 0x00008000u) return 1;
    if (eq & 0x00800000u) return 2;
    return 3;
}

inline constexpr uint32_t ple_vram_set_way_tag(uint32_t tag4, uint32_t way, uint8_t tag) noexcept {
    const uint32_t shift = (way & 3u) << 3;
    return (tag4 & ~(0xFFu << shift)) | (static_cast<uint32_t>(tag) << shift);
}

/// Resolve per-GPU BF16 PLE VRAM budget (MiB) across `n_gpus`, clamping distributed multi-GPU
/// allocations cleanly to `[1024, 1536] MiB` per GPU unless explicitly overridden.
inline uint64_t ple_vram_resolve_per_gpu_mib(uint64_t total_cache_mib, uint64_t explicit_per_gpu_mib,
                                             int n_gpus, bool distributed) noexcept {
    if (explicit_per_gpu_mib > 0) return explicit_per_gpu_mib;
    if (total_cache_mib == 0) return 0;
    if (!distributed || n_gpus <= 1) return total_cache_mib;
    const uint64_t even_split = (total_cache_mib + static_cast<uint64_t>(n_gpus) - 1ull) / static_cast<uint64_t>(n_gpus);
    // Keep per-GPU allocation balanced inside the target 1.0-1.5 GiB window when total_cache_mib is 4096..6144 MiB.
    return std::clamp<uint64_t>(even_split, 1024ull, 1536ull);
}

/// Account for upstream `ple_raw_dev` VRAM reservation (11-21 MiB at 4096-8192 chunks)
/// plus safety margin when verifying free VRAM headroom on any stage GPU.
inline uint64_t ple_raw_dev_reserve_bytes(int64_t prefill_chunk, uint32_t ple_n_heads, uint32_t row_bytes) noexcept {
    const int64_t T = prefill_chunk > 0 ? prefill_chunk : 4096;
    return static_cast<uint64_t>(T) * static_cast<uint64_t>(ple_n_heads) * static_cast<uint64_t>(row_bytes);
}

struct PleVramPromoteItem {
    uint32_t global_row_id = 0;
    uint32_t local_row_id = 0;
    uint32_t shard = 0;
    uint32_t set = 0;
    uint8_t  way = 0;
    uint32_t new_tag4 = kPleVramEmptyTag4;
};

/// Pure C++20 host directory for one shard (host-testable without a GPU).
/// Supports BOTH power-of-two `n_sets` (fast bitmask/shift) AND arbitrary non-power-of-two
/// `n_sets` via exact Granlund-Montgomery `PleFastDiv32` with 8-bit quotient-tag bijection.
class PleVramShardDir {
public:
    bool init_sets(uint32_t n_sets, uint64_t local_n_rows, uint64_t local_bigram_end,
                   uint32_t bloom_bits = kPleVramBloomBits) {
        if (!ple_vram_bijective_n_sets_ok(local_n_rows, n_sets)) return false;
        n_sets_ = n_sets;
        is_pow2_ = (n_sets > 0u) && ((n_sets & (n_sets - 1u)) == 0u);
        log2_sets_ = 0u;
        if (is_pow2_) {
            for (uint32_t v = n_sets; v > 1u; v >>= 1u) ++log2_sets_;
            set_mask_ = n_sets - 1u;
        } else {
            set_mask_ = 0u;
        }
        sets_div_ = ple_make_fast_div32(n_sets);
        local_n_rows_ = local_n_rows;
        local_bigram_end_ = local_bigram_end;
        bloom_mask_ = (bloom_bits >= 64u) ? (bloom_bits - 1u) : 63u;
        tag4_.assign(n_sets_, kPleVramEmptyTag4);
        clock_bits_.assign(n_sets_, 0u);
        hand_.assign(n_sets_, 0u);
        bloom_.assign((static_cast<size_t>(bloom_mask_) + 64u) >> 6, 0ull);
        bloom_inserts_ = 0;
        resident_count_ = 0;
        promotions_ = 0;
        evictions_ = 0;
        return true;
    }

    bool init(uint32_t log2_sets, uint64_t local_n_rows, uint64_t local_bigram_end,
              uint32_t bloom_bits = kPleVramBloomBits) {
        if (log2_sets == 0u || log2_sets >= 31u) return false;
        return init_sets(1u << log2_sets, local_n_rows, local_bigram_end, bloom_bits);
    }

    bool ready() const noexcept { return n_sets_ > 0 && !tag4_.empty(); }
    bool is_pow2() const noexcept { return is_pow2_; }
    uint32_t log2_sets() const noexcept { return log2_sets_; }
    uint32_t n_sets() const noexcept { return n_sets_; }
    uint32_t set_mask() const noexcept { return set_mask_; }
    const PleFastDiv32& sets_div() const noexcept { return sets_div_; }
    uint64_t resident_count() const noexcept { return resident_count_; }
    uint64_t promotions() const noexcept { return promotions_; }
    uint64_t evictions() const noexcept { return evictions_; }

    void set_and_tag(uint32_t local_row, uint32_t& set_out, uint8_t& tag_out) const noexcept {
        if (is_pow2_) {
            set_out = ple_vram_set(local_row, set_mask_);
            tag_out = ple_vram_tag(local_row, log2_sets_);
        } else {
            uint32_t q = 0u, r = 0u;
            ple_fast_divmod32(local_row, sets_div_, q, r);
            set_out = r;
            tag_out = static_cast<uint8_t>(q & 0xFFu);
        }
    }

    int lookup_way(uint32_t local_row) const noexcept {
        if (!ready() || static_cast<uint64_t>(local_row) >= local_n_rows_) return -1;
        uint32_t s = 0u;
        uint8_t t = 0u;
        set_and_tag(local_row, s, t);
        return ple_vram_find_way(tag4_[s], t);
    }

    bool consider_miss(uint32_t global_row, uint32_t local_row, uint32_t shard,
                       PleVramPromoteItem& out, bool force_admit = false) noexcept {
        if (!ready() || static_cast<uint64_t>(local_row) >= local_n_rows_) return false;
        uint32_t s = 0u;
        uint8_t t = 0u;
        set_and_tag(local_row, s, t);
        const uint32_t cur_t4 = tag4_[s];
        const int hit_way = ple_vram_find_way(cur_t4, t);
        if (hit_way >= 0) {
            const uint8_t c = get_clock(s, static_cast<uint32_t>(hit_way));
            if (c < 3u) set_clock(s, static_cast<uint32_t>(hit_way), static_cast<uint8_t>(c + 1u));
            return false;
        }
        const bool is_hot_bigram = static_cast<uint64_t>(local_row) < local_bigram_end_;
        if (!force_admit && !is_hot_bigram && !bloom_test_and_set(local_row)) {
            return false;
        }
        const uint8_t init_clk = is_hot_bigram ? 2u : 1u;
        uint32_t victim_way = 0;
        const int empty_way = ple_vram_find_way(cur_t4, kPleVramEmptyTag);
        if (empty_way >= 0) {
            victim_way = static_cast<uint32_t>(empty_way);
            ++resident_count_;
        } else {
            uint32_t h = hand_[s] & 3u;
            for (int iter = 0; iter < 16; ++iter) {
                const uint8_t c = get_clock(s, h);
                if (c == 0u) {
                    victim_way = h;
                    hand_[s] = static_cast<uint8_t>((h + 1u) & 3u);
                    break;
                }
                set_clock(s, h, static_cast<uint8_t>(c - 1u));
                h = (h + 1u) & 3u;
            }
            ++evictions_;
        }
        const uint32_t next_t4 = ple_vram_set_way_tag(cur_t4, victim_way, t);
        tag4_[s] = next_t4;
        set_clock(s, victim_way, init_clk);
        ++promotions_;
        out.global_row_id = global_row;
        out.local_row_id = local_row;
        out.shard = shard;
        out.set = s;
        out.way = static_cast<uint8_t>(victim_way);
        out.new_tag4 = next_t4;
        return true;
    }

private:
    uint8_t get_clock(uint32_t set, uint32_t way) const noexcept {
        return static_cast<uint8_t>((clock_bits_[set] >> ((way & 3u) << 1)) & 3u);
    }
    void set_clock(uint32_t set, uint32_t way, uint8_t val) noexcept {
        const uint32_t shift = (way & 3u) << 1;
        clock_bits_[set] = static_cast<uint8_t>((clock_bits_[set] & ~(3u << shift)) | ((val & 3u) << shift));
    }
    bool bloom_test_and_set(uint32_t row_id) noexcept {
        if (bloom_inserts_ >= (static_cast<uint64_t>(bloom_mask_) + 1ull) / 2ull) {
            std::fill(bloom_.begin(), bloom_.end(), 0ull);
            bloom_inserts_ = 0;
        }
        uint64_t h1 = static_cast<uint64_t>(row_id) * 0x9E3779B97F4A7C15ull;
        h1 ^= h1 >> 30;
        h1 *= 0xBF58476D1CE4E5B9ull;
        h1 ^= h1 >> 27;
        uint64_t h2 = (h1 ^ 0x94D049BB133111EBull) * 0x2545F4914F6CDD1Dull;
        h2 ^= h2 >> 31;
        const uint32_t b1 = static_cast<uint32_t>(h1) & bloom_mask_;
        const uint32_t b2 = static_cast<uint32_t>(h2) & bloom_mask_;
        const uint64_t m1 = 1ull << (b1 & 63u);
        const uint64_t m2 = 1ull << (b2 & 63u);
        const bool hit = ((bloom_[b1 >> 6] & m1) != 0ull) && ((bloom_[b2 >> 6] & m2) != 0ull);
        if (!hit) {
            bloom_[b1 >> 6] |= m1;
            bloom_[b2 >> 6] |= m2;
            ++bloom_inserts_;
        }
        return hit;
    }

    uint32_t log2_sets_ = 0;
    uint32_t n_sets_ = 0;
    uint32_t set_mask_ = 0;
    bool     is_pow2_ = true;
    PleFastDiv32 sets_div_{};
    uint64_t local_n_rows_ = 0;
    uint64_t local_bigram_end_ = 0;
    uint32_t bloom_mask_ = 0;
    uint64_t bloom_inserts_ = 0;
    uint64_t resident_count_ = 0;
    uint64_t promotions_ = 0;
    uint64_t evictions_ = 0;
    std::vector<uint32_t> tag4_;
    std::vector<uint8_t> clock_bits_;
    std::vector<uint8_t> hand_;
    std::vector<uint64_t> bloom_;
};

/// Distributed Per-GPU BF16 PLE Hot VRAM + Host-UVA Cache controller.
/// Allocates `1.0-1.5 GiB` per stage GPU (never dumping 4 GiB onto CUDA0 alone), probes peer
/// reachability via `PartialP2pMatrix`, accounts for `ple_raw_dev` VRAM headroom, runs async
/// off-hot-path promotions, and enforces strict Anti-Xid teardown.
class DistributedPleVramCache {
public:
    DistributedPleVramCache();
    ~DistributedPleVramCache();
    DistributedPleVramCache(const DistributedPleVramCache&) = delete;
    DistributedPleVramCache& operator=(const DistributedPleVramCache&) = delete;

    struct InitOptions {
        std::vector<int> stage_devices;     // All stage GPUs, e.g. {0,1,2,3} or {0,1}
        int primary_ple_device = 0;         // Stage device running layer 1 PLE (typically stage_devices[0])
        uint64_t per_gpu_budget_mib = 1280; // Uniform fallback MiB per GPU (used when per_gpu_budgets_* are empty)
        std::vector<uint64_t> per_gpu_budgets_mib; // Optional asymmetric MiB per logical stage GPU (0=explicit skip)
        std::vector<PleVramGpuBudgetSpec> per_gpu_budget_specs; // Optional numeric or `auto:<reserve>` per logical GPU
        uint64_t ple_raw_dev_bytes = 0;     // Upstream ple_raw_dev reservation per stage
        uint64_t min_free_headroom_bytes = kPleVramMinReserveMib << 20;  // >=350 MiB free-VRAM safety floor
        uint32_t head_dim = 128;            // PLE_HEAD_DIM (128 for q4_lite)
        uint64_t bigram_end = 0;            // Unigram+bigram hot prefix row count
        const uint8_t* host_raw_table = nullptr;
        uint64_t n_rows = 0;
        PleVramFormat fmt = PleVramFormat::BF16;
    };

    bool init(const InitOptions& opts, std::string& err);
    void shutdown();

    bool active() const noexcept;
    bool has_pre_install_event() const noexcept;
    const cuda::PleVramDevDesc& dev_desc() const noexcept;
    int shard_count() const noexcept;
    uint64_t total_vram_bytes() const noexcept;
    uint64_t per_gpu_vram_bytes(int device) const noexcept;

    /// Stream-ordered inter-batch install of promoted rows on the owning GPU(s); capture-safe no-op
    /// when `stream` is actively capturing.
    void maybe_install_promoted(void* primary_stream) noexcept;

    /// Seed initial hot rows (e.g. top unigram/bigram rows) synchronously at boot.
    size_t prewarm_rows(const uint32_t* row_ids, size_t n_rows, void* stream);

    /// Number of non-blocking `cudaEventQuery` deferrals (0 ns stall when prior DMA still in flight).
    uint64_t deferred_install_count() const noexcept;

    /// Total rows installed into VRAM shards.
    uint64_t promoted_count() const noexcept;

    std::string telemetry_summary() const;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

/// Active process-global DistributedPleVramCache instance (defined in native_head_ple_agx.cpp;
/// nullptr when PLE VRAM caching is inactive).
DistributedPleVramCache* active_ple_vram_cache_ptr() noexcept;

// =================================================================================================
// Linux 2 MiB-aligned RW Anonymous THP Loader & UVA Writable Preparation
// =================================================================================================

inline uint64_t ple_align_up_u64(uint64_t v, uint64_t align) noexcept {
    if (align == 0) return v;
    if (v > (std::numeric_limits<uint64_t>::max)() - (align - 1)) return 0;
    return (v + (align - 1)) & ~(align - 1);
}

struct PleAnonHugeMapping {
    void* base = nullptr;
    size_t map_len = 0;
    bool is_hugetlb = false;
    const char* tier = "none";
};

#if !defined(_WIN32)

inline bool ple_pread_full(int fd, uint8_t* dst, size_t len, uint64_t file_off) noexcept {
    size_t done = 0;
    while (done < len) {
        const ssize_t r = ::pread(fd, dst + done, len - done, static_cast<off_t>(file_off + static_cast<uint64_t>(done)));
        if (r < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (r == 0) return false;
        done += static_cast<size_t>(r);
    }
    return true;
}

/// Check `/proc/self/maps` to determine whether the VMA containing `addr` is an anonymous private
/// mapping (safe to `mprotect(PROT_READ | PROT_WRITE)` without COW-faulting a file mapping).
inline bool ple_vma_is_anon_private(uintptr_t addr) noexcept {
    std::ifstream f("/proc/self/maps");
    if (!f) return false;
    std::string line;
    while (std::getline(f, line)) {
        unsigned long long lo = 0, hi = 0;
        char perms[8] = {};
        int consumed = 0;
        if (std::sscanf(line.c_str(), "%llx-%llx %7s %*s %*s %*s%n", &lo, &hi, perms, &consumed) < 3) continue;
        if (addr >= static_cast<uintptr_t>(lo) && addr < static_cast<uintptr_t>(hi)) {
            // Anonymous mapping has no path column (only trailing whitespace) and private flag 'p'.
            if (perms[3] != 'p') return false;
            const char* rest = line.c_str() + consumed;
            while (*rest == ' ' || *rest == '\t') ++rest;
            return *rest == '\0' || std::strncmp(rest, "[anon", 5) == 0;
        }
    }
    return false;
}

/// Ensure a page-aligned anonymous RAM mapping has `PROT_READ | PROT_WRITE` before
/// `cudaHostRegister(Portable | Mapped)` (Linux `pin_user_pages(FOLL_WRITE)` returns `EINVAL`
/// on `PROT_READ` VMAs when `cudaDevAttrHostRegisterReadOnlySupported == 0`).
inline bool ple_prepare_uva_writable_range(uintptr_t reg_start, size_t reg_bytes) noexcept {
    if (reg_start == 0 || reg_bytes == 0) return false;
    const uintptr_t aligned_start = reg_start & ~static_cast<uintptr_t>(4095u);
    const size_t aligned_len = static_cast<size_t>(((reg_start + reg_bytes + 4095u) & ~static_cast<uintptr_t>(4095u)) - aligned_start);
    return ::mprotect(reinterpret_cast<void*>(aligned_start), aligned_len, PROT_READ | PROT_WRITE) == 0;
}

inline bool ple_try_alloc_hugepage_anon(uint64_t need, PleAnonHugeMapping& out, bool allow_hugetlb = true) noexcept {
    out = PleAnonHugeMapping{};
    if (need == 0) return false;
    constexpr uint64_t k2MiB = uint64_t(2) << 20;
    constexpr uint64_t k1GiB = uint64_t(1) << 30;

#if defined(__linux__) && defined(MAP_HUGETLB)
    // Skip explicit hugetlbfs when Stage-0 UVA cudaHostRegister is requested: Linux nvidia.ko
    // rejects VM_HUGETLB with EINVAL. 2 MiB-aligned anonymous THP works cleanly with UVA.
    if (allow_hugetlb && need >= (uint64_t(512) << 20)) {
        const uint64_t len1g = ple_align_up_u64(need, k1GiB);
        if (len1g != 0 && len1g <= static_cast<uint64_t>((std::numeric_limits<size_t>::max)())) {
#ifdef MAP_HUGE_1GB
            void* p = ::mmap(nullptr, static_cast<size_t>(len1g), PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | MAP_HUGE_1GB, -1, 0);
            if (p != MAP_FAILED) {
                out.base = p;
                out.map_len = static_cast<size_t>(len1g);
                out.is_hugetlb = true;
                out.tier = "1 GiB hugetlb";
                return true;
            }
#endif
        }
    }
    if (allow_hugetlb && need >= k2MiB) {
        const uint64_t len2m = ple_align_up_u64(need, k2MiB);
        if (len2m != 0 && len2m <= static_cast<uint64_t>((std::numeric_limits<size_t>::max)())) {
#ifdef MAP_HUGE_2MB
            void* p = ::mmap(nullptr, static_cast<size_t>(len2m), PROT_READ | PROT_WRITE,
                             MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB | MAP_HUGE_2MB, -1, 0);
            if (p != MAP_FAILED) {
                out.base = p;
                out.map_len = static_cast<size_t>(len2m);
                out.is_hugetlb = true;
                out.tier = "2 MiB hugetlb";
                return true;
            }
#endif
        }
    }
#endif

    // Rung 2: 2 MiB-aligned anonymous RAM + madvise(MADV_HUGEPAGE) BEFORE touching any byte.
    // Guarantees subpage == 0 and PROT_READ | PROT_WRITE for cudaHostRegister(Portable | Mapped).
    const uint64_t len2m = ple_align_up_u64(need, k2MiB);
    if (len2m != 0 && len2m <= static_cast<uint64_t>((std::numeric_limits<size_t>::max)()) - k2MiB) {
        const size_t map_len = static_cast<size_t>(len2m);
        const size_t reserve_len = map_len + static_cast<size_t>(k2MiB);
        void* raw = ::mmap(nullptr, reserve_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (raw != MAP_FAILED) {
            const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(raw);
            const uintptr_t aligned = (raw_addr + static_cast<uintptr_t>(k2MiB - 1)) & ~static_cast<uintptr_t>(k2MiB - 1);
            const size_t lead = static_cast<size_t>(aligned - raw_addr);
            const size_t tail = reserve_len - lead - map_len;
            if (lead > 0) (void) ::munmap(raw, lead);
            if (tail > 0) (void) ::munmap(reinterpret_cast<void*>(aligned + map_len), tail);
#ifdef MADV_HUGEPAGE
            (void) ::madvise(reinterpret_cast<void*>(aligned), map_len, MADV_HUGEPAGE);
#endif
            out.base = reinterpret_cast<void*>(aligned);
            out.map_len = map_len;
            out.is_hugetlb = false;
            out.tier = "2 MiB THP";
            return true;
        }
    }

    // Fallback: 4 KiB page-aligned anonymous mapping.
    const uint64_t len4k = ple_align_up_u64(need, 4096ull);
    if (len4k == 0 || len4k > static_cast<uint64_t>((std::numeric_limits<size_t>::max)())) return false;
    void* p = ::mmap(nullptr, static_cast<size_t>(len4k), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return false;
#ifdef MADV_HUGEPAGE
    (void) ::madvise(p, static_cast<size_t>(len4k), MADV_HUGEPAGE);
#endif
    out.base = p;
    out.map_len = static_cast<size_t>(len4k);
    out.is_hugetlb = false;
    out.tier = "4 KiB anon";
    return true;
}

inline bool ple_try_load_uva_anon_thp(const std::string& gguf_path, uint64_t table_offset, uint64_t need,
                                      bool uva_needed, PleAnonHugeMapping& out) {
    if (!ple_try_alloc_hugepage_anon(need, out, !uva_needed)) return false;
    const int fd = ::open(gguf_path.c_str(), O_RDONLY);
    if (fd < 0) {
        (void) ::munmap(out.base, out.map_len);
        out = PleAnonHugeMapping{};
        return false;
    }
#ifdef POSIX_FADV_SEQUENTIAL
    (void) ::posix_fadvise(fd, static_cast<off_t>(table_offset), static_cast<off_t>(need), POSIX_FADV_SEQUENTIAL);
#endif

    // 64 MiB (32 x 2 MiB) chunk boundaries keep threads on disjoint 2 MiB PMDs with zero fault lock contention.
    constexpr uint64_t kChunk = uint64_t(64) << 20;
    const uint64_t n_chunks = (need + kChunk - 1) / kChunk;
    const unsigned max_thr = std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
    const unsigned n_thr = static_cast<unsigned>(std::min<uint64_t>(max_thr, n_chunks));
    std::atomic<uint64_t> next_chunk{0};
    std::atomic<bool> ok{true};

    auto reader_worker = [&] {
        for (;;) {
            if (!ok.load(std::memory_order_relaxed)) return;
            const uint64_t c = next_chunk.fetch_add(1, std::memory_order_relaxed);
            if (c >= n_chunks) return;
            const uint64_t off = c * kChunk;
            const size_t chunk_len = static_cast<size_t>(std::min<uint64_t>(kChunk, need - off));
            if (!ple_pread_full(fd, static_cast<uint8_t*>(out.base) + off, chunk_len, table_offset + off)) {
                ok.store(false, std::memory_order_relaxed);
                return;
            }
#ifdef POSIX_FADV_DONTNEED
            (void) ::posix_fadvise(fd, static_cast<off_t>(table_offset + off), static_cast<off_t>(chunk_len), POSIX_FADV_DONTNEED);
#endif
        }
    };

    if (n_thr > 1u) {
        std::vector<std::thread> pool;
        pool.reserve(n_thr - 1u);
        for (unsigned t = 1u; t < n_thr; ++t) pool.emplace_back(reader_worker);
        reader_worker();
        for (auto& t : pool) t.join();
    } else {
        reader_worker();
    }
    ::close(fd);

    if (!ok.load(std::memory_order_acquire)) {
        (void) ::munmap(out.base, out.map_len);
        out = PleAnonHugeMapping{};
        return false;
    }
    if (!uva_needed) {
        (void) ::mprotect(out.base, out.map_len, PROT_READ);
    }
    std::fprintf(stderr, "strata-agx ple_ram: loaded %.2f GiB via %s (uva_rw=%d, subpage=%zu)\n",
                 static_cast<double>(need) / static_cast<double>(uint64_t(1) << 30),
                 out.tier, uva_needed ? 1 : 0,
                 static_cast<size_t>(reinterpret_cast<uintptr_t>(out.base) & 4095u));
    return true;
}

/// Hook for `--ple-io anon`: 2 MiB-aligned RW anonymous THP backing with 0 subpage offset + 8-thread pread.
inline bool ple_try_open_anon_agx(const std::string& gguf_path, uint64_t offset, uint64_t need,
                                  uint8_t*& out_anon, size_t& out_map_len) {
    const bool want_thp = ple_hugepage_ram_live() || ple_vram_requested_live();
    if (!want_thp) return false;
    PleAnonHugeMapping hm;
    if (!ple_try_load_uva_anon_thp(gguf_path, offset, need, /*uva_needed=*/true, hm)) return false;
    out_anon = static_cast<uint8_t*>(hm.base);
    out_map_len = hm.map_len;
    return true;
}

/// Hook for `--ple-io ram` (`PleIo::Mmap && io.lock`): upgrades read-only file-backed mmap
/// (`r--p`, `subpage=192`) to 2 MiB-aligned RW anonymous THP (`rw-p`, `subpage=0`) whenever
/// DistributedPleVramCache or STRATA_PLE_HUGEPAGE_RAM is enabled so cudaHostRegister succeeds.
inline bool ple_try_upgrade_ram_to_anon_agx(const std::string& gguf_path, uint64_t offset, uint64_t need,
                                            uint8_t*& out_anon, size_t& out_map_len) {
    const bool uva_needed = ple_vram_requested_live();
    if (!uva_needed && !ple_hugepage_ram_live()) return false;
    PleAnonHugeMapping hm;
    if (!ple_try_load_uva_anon_thp(gguf_path, offset, need, uva_needed, hm)) return false;
    out_anon = static_cast<uint8_t*>(hm.base);
    out_map_len = hm.map_len;
    return true;
}

/// Hook for `--ple-io mmap` (`PleIo::Mmap && !io.lock`): upgrades read-only file-backed mmap
/// (`r--p`, `subpage=192`) to 2 MiB-aligned RW anonymous THP (`rw-p`, `subpage=0`) ONLY when
/// STRATA_PLE_VRAM_* is requested (default unset = upstream-identical file mmap).
inline bool ple_try_upgrade_mmap_to_anon_agx(const std::string& gguf_path, uint64_t offset, uint64_t need,
                                             uint8_t*& out_anon, size_t& out_map_len) {
    if (!ple_vram_requested_live()) return false;
    PleAnonHugeMapping hm;
    if (!ple_try_load_uva_anon_thp(gguf_path, offset, need, /*uva_needed=*/true, hm)) return false;
    out_anon = static_cast<uint8_t*>(hm.base);
    out_map_len = hm.map_len;
    return true;
}

/// Restore `PleTable::prepare_uva_writable` backing implementation: ensures page-aligned
/// anonymous RAM mapping has `PROT_READ | PROT_WRITE` so `cudaHostRegister(Portable | Mapped)`
/// succeeds with 0 EINVAL on Linux `pin_user_pages(FOLL_WRITE)`.
inline bool ple_prepare_table_uva_writable_agx(const uint8_t* data, uint8_t* anon,
                                               uint64_t table_bytes, std::string& err) {
    if (data == nullptr || table_bytes == 0ull) {
        err = "ple_table: cannot prepare UVA writable on closed or empty table";
        return false;
    }
    const uintptr_t addr = reinterpret_cast<uintptr_t>(data);
    if (anon == nullptr && !ple_vma_is_anon_private(addr)) {
        err = "ple_table: table is file-backed mmap (not anonymous private RAM); open with --ple-io anon/ram or STRATA_PLE_VRAM_*";
        return false;
    }
    if (!ple_prepare_uva_writable_range(addr, static_cast<size_t>(table_bytes))) {
        err = "ple_table: mprotect(PROT_READ|PROT_WRITE) failed (" + std::string(std::strerror(errno)) + ")";
        return false;
    }
    return true;
}

#else

inline bool ple_vma_is_anon_private(uintptr_t) noexcept { return false; }
inline bool ple_prepare_uva_writable_range(uintptr_t, size_t) noexcept { return true; }
inline bool ple_try_alloc_hugepage_anon(uint64_t, PleAnonHugeMapping& out, bool = true) noexcept {
    out = PleAnonHugeMapping{};
    return false;
}
inline bool ple_prepare_table_uva_writable_agx(const uint8_t* data, uint8_t*, uint64_t table_bytes, std::string& err) {
    if (data == nullptr || table_bytes == 0ull) {
        err = "ple_table: cannot prepare UVA writable on closed or empty table";
        return false;
    }
    return true;
}

#endif  // !defined(_WIN32)

}  // namespace strata::agx
