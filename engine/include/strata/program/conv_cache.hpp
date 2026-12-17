// include/strata/program/conv_cache.hpp - the conversation cache's retention policy: which checkpoint
// leaves when the cache is over its slot budget.
//
// The cache holds conversation checkpoints: snapshots of the running state (the GDN recurrence, the PLE
// history, the QSA indexer tails - `ConvCheckpoint` in generate.cpp) that a request resumes its prompt
// from instead of reading those tokens again.  The request path keeps only the checkpoints whose tokens
// are a prefix of the current prompt - any other checkpoint's positional cells have been overwritten,
// because the KV cache is one arena that holds one branch of history at a time - so at any moment the
// retained checkpoints are a CHAIN: sorted by length, each a prefix of the next.  That is a radix cache's
// tree collapsed onto the one branch of history the session can hold.
//
// The chain's root is therefore the deepest point every request so far has shared - in practice the end
// of the system prompt, which every new chat of the same client mounts through - and it is exactly the
// node a radix cache keeps alive while its leaves rotate.  First-in-first-out kept it only by accident of
// being first: after `prompt_cache` newer checkpoints it was gone, and the next chat read the whole
// prefix again at prefill speed.  So:
//
//   * the root is PINNED: dropping it frees one slot's ~118 MB and costs every future conversation that
//     shares the prefix a full re-read of it (a 30K system prompt is ~30 s at ~1,000 tok/s);
//   * every other slot rotates by least recent use.  A checkpoint's stamp advances when it is created,
//     when a new checkpoint lands on its length, and when a request mounts through it.
//
// With a budget below two slots there is no room to keep root and leaf apart, so the pin switches off and
// the oldest checkpoint leaves - the previous behaviour, one slot = the newest point only.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace strata::program::conv_cache {

/// The index in `stamps` of the chain item to drop once the chain holds more than `cap` items.  `stamps`
/// are the items' last-use stamps; the caller owns the chain and erases the returned index.  Pure and
/// deterministic so conv_cache_test.cpp can walk the scenarios by hand.
inline size_t eviction_victim(const uint64_t* stamps, size_t n, int64_t cap) {
    if (cap < 2 || n < 2) return 0;   // no room for root and leaf: the pin is off, the oldest leaves
    size_t v = 1;                     // the root (0) is pinned; least recent use among the rest
    for (size_t i = 2; i < n; ++i)
        if (stamps[i] < stamps[v]) v = i;
    return v;
}

/// --prompt-cache-tail: the extra checkpoint near the prompt's end (`tail[i]`) is the first to go - it serves
/// only a branch of the last request - unless it is the newest item (the one just saved: `n > 1` and the newest
/// stamp).  With no such item this is the plain policy.  Never the root.
inline size_t eviction_victim(const uint64_t* stamps, size_t n, int64_t cap, const bool* tail) {
    if (tail != nullptr && n >= 2 && cap >= 2) {
        size_t newest = 0;
        for (size_t i = 1; i < n; ++i)
            if (stamps[i] > stamps[newest]) newest = i;
        for (size_t i = 1; i < n; ++i)
            if (tail[i] && i != newest) return i;
    }
    return eviction_victim(stamps, n, cap);
}

/// The pin=N shared prefixes (`pinned[i]`): they are never the victim, whatever their stamp - the queries that branch
/// from one keep coming back to it, and a least-recently-used rule would drop it while they still do.  The root and
/// the tail rule are as above.  When every other item is pinned too, the policy falls back to the oldest pinned one:
/// the cache still keeps to its `cap` (the caller limits how many pins it takes, so this is a backstop).
inline size_t eviction_victim(const uint64_t* stamps, size_t n, int64_t cap, const bool* tail, const bool* pinned) {
    if (pinned == nullptr) return eviction_victim(stamps, n, cap, tail);
    if (cap < 2 || n < 2) return 0;
    size_t newest = 0;
    for (size_t i = 1; i < n; ++i)
        if (stamps[i] > stamps[newest]) newest = i;
    if (tail != nullptr)
        for (size_t i = 1; i < n; ++i)
            if (tail[i] && !pinned[i] && i != newest) return i;
    size_t v = n;                    // the least recently used among the unpinned non-root items
    for (size_t i = 1; i < n; ++i)
        if (!pinned[i] && (v == n || stamps[i] < stamps[v])) v = i;
    if (v != n) return v;
    v = 1;                           // all pinned: the oldest of them (never the root, index 0)
    for (size_t i = 2; i < n; ++i)
        if (stamps[i] < stamps[v]) v = i;
    return v;
}

/// #2409: what a conversation restore can allocate on a card. It writes into session buffers that already exist; the one
/// thing it may create is the calling thread's private copy stream for that card (conversation_copy.hpp), which it takes
/// from the pool of finished threads when there is one, and the first launch of the two small residency kernels loads
/// their code. A stream and an event cost well under 2 MiB where it was measured (conversation_copy_streams_test prints
/// it); 64 MiB covers both many times over and is far below the reserves (--vram-reserve-mib 700), so the check can only
/// fire on a card that is really full.
constexpr uint64_t kRestoreFirstUseMib = 64;

/// Whether a parked snapshot can be restored without a first-use allocation failing: every card for which the restore
/// would have to create its copy stream (`stream_ready[i]` false) must have `need_bytes` free. A card that already has a
/// stream needs nothing, so it never refuses - unlike a floor on `--vram-reserve-mib`, which a loaded card is always under
/// (#2409's review). A missing sample (`free_bytes` null) does not refuse.
inline bool restore_fits(const uint64_t* free_bytes, const uint8_t* stream_ready, size_t n, uint64_t need_bytes) {
    if (free_bytes == nullptr || stream_ready == nullptr || need_bytes == 0) return true;
    for (size_t i = 0; i < n; ++i)
        if (!stream_ready[i] && free_bytes[i] < need_bytes) return false;
    return true;
}

/// --conversation-cache-rewind-keep N: this request resumes the conversation at `resume` tokens and the session
/// still holds `live_n` - at most N of them past that point.  Those are the client's private suffix (the answer it
/// did not send back, because it strips reasoning), and parking the whole K/V to keep them puts a 6-8 GB copy on the
/// follow-up's critical path (measured 4.7-5.0 s at 460K).  The shared prefix must be exactly `resume` tokens and
/// the bulk of the live conversation, so a switch that only shares a system prompt parks as before.  Pure, so
/// conv_cache_test.cpp walks the cases; a park only reads, so skipping it cannot change a token.
inline bool rewind_keep(const int32_t* live, int64_t live_n, const int64_t* prompt, int64_t resume,
                        int64_t max_suffix) {
    if (max_suffix <= 0 || resume <= 0 || live == nullptr || prompt == nullptr) return false;
    if (live_n <= resume || live_n - resume > max_suffix) return false;
    if (resume * 2 < live_n) return false;   // the shared prefix must be the bulk of the conversation
    for (int64_t i = 0; i < resume; ++i)
        if (live[i] != (int32_t) prompt[i]) return false;
    return true;
}

/// --prompt-cache-spread: the item whose removal leaves the smallest gap for its distance from the newest, so the kept
/// points thin out geometrically towards the root and an edit d tokens before the end reads about d again.  `lens`:
/// the chain's token counts.  Never the root, the newest or a pinned item; the tail rule first, as above.
inline size_t spread_victim(const int64_t* lens, const uint64_t* stamps, size_t n, int64_t cap, const bool* tail,
                            const bool* pinned) {
    if (n >= 3 && cap >= 2) {
        auto candidate = [&](size_t i) { return !(pinned && pinned[i]); };
        if (tail != nullptr)
            for (size_t i = 1; i + 1 < n; ++i)
                if (tail[i] && candidate(i)) return i;
        size_t v = n;
        double best = 0;
        for (size_t i = 1; i + 1 < n; ++i) {
            if (!candidate(i)) continue;
            const double gap = double(lens[i + 1] - lens[i - 1]) / double(lens[n - 1] - lens[i - 1]);
            if (v == n || gap < best) { v = i; best = gap; }
        }
        if (v != n) return v;
    }
    return eviction_victim(stamps, n, cap, tail, pinned);
}


// ============================================================================
// Caching Phase 1B (opt-in behind STRATA_MERKLE_CACHE=1):
//   - Header-only FIPS 180-4 SHA-256 + 2,048-chunk Merkle chain H_0..H_k
//     over int32_t little-endian rendered token IDs
//   - Single 1.5 MiB (65,536 x 24 B) flat open-addressed ring table with
//     integer right-shift decay score (replaces TinyLFU + Bloom + Ghost Ring)
//   - Mid-flight follower atomic capture bit (InflightMerkleCapture)
//   - #9729 Qwen4 12-tok preamble + <2K 4-tok-aligned semantic root finder
//   - #9255 MTP over-commit stop-bound helper (common >= fed guarantee)
// ============================================================================

inline constexpr int64_t kMerkleChunkTokens = 2048;

inline std::array<uint8_t, 32> sha256_bytes(const void* data, size_t len) {
    static constexpr uint32_t kK[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
    };
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    auto rotr = [](uint32_t x, uint32_t n) -> uint32_t { return (x >> n) | (x << (32u - n)); };
    auto compress = [&](const uint8_t blk[64]) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(blk[4 * i]) << 24) | (uint32_t(blk[4 * i + 1]) << 16) |
                   (uint32_t(blk[4 * i + 2]) << 8) | uint32_t(blk[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ ((~e) & g);
            const uint32_t t1 = hh + S1 + ch + kK[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    };
    const uint8_t* p = static_cast<const uint8_t*>(data);
    size_t off = 0;
    while (off + 64 <= len) {
        compress(p + off);
        off += 64;
    }
    uint8_t tail[128]{};
    const size_t rem = len - off;
    if (rem > 0) std::memcpy(tail, p + off, rem);
    tail[rem] = 0x80u;
    const size_t total_blocks = (rem + 9 <= 64) ? 1 : 2;
    const uint64_t bits = uint64_t(len) * 8ull;
    const size_t len_off = total_blocks * 64 - 8;
    for (int i = 0; i < 8; ++i) tail[len_off + i] = uint8_t((bits >> (56 - 8 * i)) & 0xFFu);
    compress(tail);
    if (total_blocks == 2) compress(tail + 64);
    std::array<uint8_t, 32> out{};
    for (int i = 0; i < 8; ++i) {
        out[4 * i] = uint8_t((h[i] >> 24) & 0xFFu);
        out[4 * i + 1] = uint8_t((h[i] >> 16) & 0xFFu);
        out[4 * i + 2] = uint8_t((h[i] >> 8) & 0xFFu);
        out[4 * i + 3] = uint8_t(h[i] & 0xFFu);
    }
    return out;
}

inline std::string sha256_hex(const std::array<uint8_t, 32>& d) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string s(64, '0');
    for (size_t i = 0; i < 32; ++i) {
        s[2 * i] = kHex[d[i] >> 4];
        s[2 * i + 1] = kHex[d[i] & 0x0Fu];
    }
    return s;
}

/// Domain-separated Merkle root seed:
/// H_0 = SHA256(model_sha256 || "kv_q4_0" || "qsa_idx_fp16" || "layer_split_abi_v1")
inline std::array<uint8_t, 32> merkle_h0(
    std::string_view model_sha256,
    std::string_view kv_tag = "kv_q4_0",
    std::string_view idx_tag = "qsa_idx_fp16",
    std::string_view abi_tag = "layer_split_abi_v1") {
    std::string buf;
    buf.reserve(model_sha256.size() + kv_tag.size() + idx_tag.size() + abi_tag.size());
    buf.append(model_sha256);
    buf.append(kv_tag);
    buf.append(idx_tag);
    buf.append(abi_tag);
    return sha256_bytes(buf.data(), buf.size());
}

/// H_k = SHA256(H_{k-1} || int32_le(tok[0..n_tokens-1]))
inline std::array<uint8_t, 32> merkle_next(
    const std::array<uint8_t, 32>& prev,
    const int32_t* chunk_tokens,
    size_t n_tokens = static_cast<size_t>(kMerkleChunkTokens)) {
    std::vector<uint8_t> buf(32 + n_tokens * 4);
    std::memcpy(buf.data(), prev.data(), 32);
    for (size_t i = 0; i < n_tokens; ++i) {
        const uint32_t u = static_cast<uint32_t>(chunk_tokens[i]);
        buf[32 + 4 * i + 0] = static_cast<uint8_t>(u & 0xFFu);
        buf[32 + 4 * i + 1] = static_cast<uint8_t>((u >> 8) & 0xFFu);
        buf[32 + 4 * i + 2] = static_cast<uint8_t>((u >> 16) & 0xFFu);
        buf[32 + 4 * i + 3] = static_cast<uint8_t>((u >> 24) & 0xFFu);
    }
    return sha256_bytes(buf.data(), buf.size());
}

/// Compute [H_1 .. H_K] for K = floor(n_tokens / chunk_tokens) over rendered int32_t token IDs.
inline std::vector<std::array<uint8_t, 32>> merkle_ladder(
    const std::array<uint8_t, 32>& h0,
    const int32_t* tokens,
    size_t n_tokens,
    int64_t chunk_tokens = kMerkleChunkTokens) {
    std::vector<std::array<uint8_t, 32>> out;
    if (tokens == nullptr || chunk_tokens <= 0 || n_tokens < static_cast<size_t>(chunk_tokens)) return out;
    const size_t cs = static_cast<size_t>(chunk_tokens);
    const size_t k_max = n_tokens / cs;
    out.reserve(k_max);
    std::array<uint8_t, 32> cur = h0;
    for (size_t k = 0; k < k_max; ++k) {
        cur = merkle_next(cur, tokens + k * cs, cs);
        out.push_back(cur);
    }
    return out;
}

inline uint64_t merkle_key64(const std::array<uint8_t, 32>& h) {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= (uint64_t(h[(size_t) i]) << (8 * i));
    return v == 0 ? 1ull : v;
}

inline constexpr uint8_t kMerkleFlagCapturedRam = 1u << 0;
inline constexpr uint8_t kMerkleFlagCapturedNvme = 1u << 1;
inline constexpr uint8_t kMerkleFlagIsBase = 1u << 2;
inline constexpr uint8_t kMerkleFlagSemanticRoot = 1u << 3;

/// Fixed 24-byte slot in the 1.5 MiB (65,536 x 24 B) flat open-addressed Merkle ring table.
struct alignas(8) MerkleRingEntry {
    uint64_t key64 = 0;       // 0 = empty slot
    uint32_t chunk_len = 0;   // prefix length in tokens (2048*k or <2K 4-tok semantic root)
    uint32_t last_tick = 0;   // epoch tick when last observed/touched
    uint16_t score = 0;       // integer decay score (halved every kDecayTicks)
    uint16_t hits = 0;        // saturating observation count (>=2 triggers 2nd-hit capture)
    uint8_t flags = 0;        // kMerkleFlag*
    uint8_t pad[3] = {0, 0, 0};
};
static_assert(sizeof(MerkleRingEntry) == 24, "MerkleRingEntry must be exactly 24 bytes");

/// Single 1.5 MiB (65,536 x 24 B) flat open-addressed ring table + integer decay score.
/// Replaces TinyLFU (CMS + Bloom) + Ghost Ring + exp() GDSF per Phase 1B hostile audit.
class MerkleRingTable {
public:
    static constexpr size_t kSlots = 65536;
    static constexpr size_t kMask = kSlots - 1;
    static constexpr size_t kTableBytes = kSlots * sizeof(MerkleRingEntry);
    static constexpr size_t kMaxProbe = 8;
    static constexpr uint32_t kDecayTicks = 64;
    static_assert(kTableBytes == 1572864, "MerkleRingTable must be exactly 1.5 MiB");

    MerkleRingTable() : entries_(kSlots) {}

    static uint16_t decayed_score(uint16_t score, uint32_t last_tick, uint32_t now_tick) {
        if (now_tick <= last_tick) return score;
        const uint32_t shift = (now_tick - last_tick) / kDecayTicks;
        if (shift >= 16u) return 0;
        return static_cast<uint16_t>(score >> shift);
    }

    /// Observe key64 at now_tick. Returns the updated saturating hit count (>=2 => 2nd-hit capture).
    uint16_t observe(uint64_t key64, uint32_t chunk_len, uint32_t now_tick, uint8_t extra_flags = 0) {
        if (key64 == 0) key64 = 1;
        std::lock_guard<std::mutex> lk(mu_);
        const size_t base = static_cast<size_t>(mix64(key64)) & kMask;
        size_t empty_idx = kSlots;
        size_t victim_idx = base;
        uint32_t victim_score = 0xFFFFFFFFu;
        for (size_t p = 0; p < kMaxProbe; ++p) {
            const size_t idx = (base + p) & kMask;
            MerkleRingEntry& e = entries_[idx];
            if (e.key64 == key64) {
                const uint16_t dec = decayed_score(e.score, e.last_tick, now_tick);
                const uint32_t next_s = uint32_t(dec) + 16u;
                e.score = static_cast<uint16_t>(next_s > 65535u ? 65535u : next_s);
                if (e.hits < 65535u) ++e.hits;
                e.last_tick = now_tick;
                if (chunk_len > 0) e.chunk_len = chunk_len;
                e.flags |= extra_flags;
                return e.hits;
            }
            if (e.key64 == 0 && empty_idx == kSlots) {
                empty_idx = idx;
                continue;
            }
            if (e.key64 != 0) {
                const uint32_t ds = decayed_score(e.score, e.last_tick, now_tick);
                if (ds < victim_score) {
                    victim_score = ds;
                    victim_idx = idx;
                }
            }
        }
        const size_t dst = (empty_idx != kSlots) ? empty_idx : victim_idx;
        MerkleRingEntry& e = entries_[dst];
        e.key64 = key64;
        e.chunk_len = chunk_len;
        e.last_tick = now_tick;
        e.score = 16;
        e.hits = 1;
        e.flags = extra_flags;
        return 1;
    }

    bool lookup(uint64_t key64, uint32_t now_tick, MerkleRingEntry* out = nullptr) const {
        if (key64 == 0) key64 = 1;
        std::lock_guard<std::mutex> lk(mu_);
        const size_t base = static_cast<size_t>(mix64(key64)) & kMask;
        for (size_t p = 0; p < kMaxProbe; ++p) {
            const MerkleRingEntry& e = entries_[(base + p) & kMask];
            if (e.key64 == key64) {
                if (out != nullptr) {
                    *out = e;
                    out->score = decayed_score(e.score, e.last_tick, now_tick);
                }
                return true;
            }
        }
        return false;
    }

    bool mark_captured(uint64_t key64, uint8_t flag) {
        if (key64 == 0) key64 = 1;
        std::lock_guard<std::mutex> lk(mu_);
        const size_t base = static_cast<size_t>(mix64(key64)) & kMask;
        for (size_t p = 0; p < kMaxProbe; ++p) {
            MerkleRingEntry& e = entries_[(base + p) & kMask];
            if (e.key64 == key64) {
                e.flags |= flag;
                return true;
            }
        }
        return false;
    }

    void reset() {
        std::lock_guard<std::mutex> lk(mu_);
        std::fill(entries_.begin(), entries_.end(), MerkleRingEntry{});
    }

    static constexpr size_t size_bytes() { return kTableBytes; }

private:
    static uint64_t mix64(uint64_t z) {
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        return z ^ (z >> 31);
    }

    mutable std::mutex mu_;
    std::vector<MerkleRingEntry> entries_;
};

/// Mid-flight follower atomic capture latch attached to an active Prefill::lm_run leader.
/// Followers arriving mid-prefill flip `capture_requested` for any upcoming 2K boundary k* > current_chunk.
struct InflightMerkleCapture {
    std::atomic<bool> capture_requested{false};
    std::atomic<int64_t> target_boundary{0};
    std::atomic<int64_t> current_chunk{0};

    bool request_capture(int64_t boundary_tok) {
        const int64_t cur = current_chunk.load(std::memory_order_acquire);
        if (boundary_tok <= cur) return false;
        int64_t prev = target_boundary.load(std::memory_order_relaxed);
        while ((prev == 0 || boundary_tok < prev) &&
               !target_boundary.compare_exchange_weak(prev, boundary_tok, std::memory_order_acq_rel)) {}
        capture_requested.store(true, std::memory_order_release);
        return true;
    }

    void advance_chunk(int64_t done_tok) {
        current_chunk.store(done_tok, std::memory_order_release);
    }

    bool consume_if_due(int64_t done_tok) {
        if (!capture_requested.load(std::memory_order_acquire)) return false;
        const int64_t tgt = target_boundary.load(std::memory_order_acquire);
        if (tgt > 0 && done_tok < tgt) return false;
        capture_requested.store(false, std::memory_order_release);
        target_boundary.store(0, std::memory_order_release);
        return true;
    }
};

struct MerkleHashEqual {
    bool operator()(const std::array<uint8_t, 32>& a, const std::array<uint8_t, 32>& b) const noexcept {
        return a == b;
    }
};

struct MerkleHashHasher {
    size_t operator()(const std::array<uint8_t, 32>& a) const noexcept {
        return static_cast<size_t>(merkle_key64(a));
    }
};

class InflightBaseRegistry {
public:
    void register_leader(const std::array<uint8_t, 32>& h_k, std::shared_ptr<InflightMerkleCapture> cap) {
        std::lock_guard<std::mutex> lk(mu_);
        active_[h_k] = std::move(cap);
    }

    void unregister_leader(const std::array<uint8_t, 32>& h_k, const InflightMerkleCapture* cap) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = active_.find(h_k);
        if (it != active_.end() && it->second.get() == cap) active_.erase(it);
    }

    bool signal_follower(const std::array<uint8_t, 32>& h_k, int64_t boundary_tok) {
        std::shared_ptr<InflightMerkleCapture> cap;
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = active_.find(h_k);
            if (it == active_.end()) return false;
            cap = it->second;
        }
        return cap && cap->request_capture(boundary_tok);
    }

private:
    std::mutex mu_;
    std::unordered_map<std::array<uint8_t, 32>, std::shared_ptr<InflightMerkleCapture>, MerkleHashHasher, MerkleHashEqual> active_;
};

#ifdef STRATA_Q4_OPT
inline constexpr int64_t kMerkleMinNvmeBaseTokens = 4096;
inline constexpr size_t kMerkleMaxBaseWritesPerReq = 2;
inline constexpr uint64_t kMerkleMaxBaseBytesPerReq = uint64_t(2048) << 20;
inline constexpr int64_t kMerkleMinGeometricStride = 32768;
inline constexpr int64_t kMerkleTier0ColdStride = 16384;
inline constexpr int64_t kMerkleTier0ColdMaxTokens = 131072;

/// Read-only lookup on BGEND resumes (is_bdelta=true) so BYIELD cycles never self-inflate hit counts;
/// mutating observe() on fresh dispatches (is_bdelta=false).
inline uint16_t merkle_observe_or_lookup(
    MerkleRingTable& ring,
    uint64_t key64,
    uint32_t chunk_len,
    uint32_t now_tick,
    bool is_bdelta,
    uint8_t extra_flags = kMerkleFlagIsBase) {
    if (is_bdelta) {
        MerkleRingEntry cur{};
        return ring.lookup(key64, now_tick, &cur) ? cur.hits : 0;
    }
    return ring.observe(key64, chunk_len, now_tick, extra_flags);
}

/// Deepest 2K boundary strictly below `prompt_tokens` with observed hits >= 2 (0 if none).
inline int64_t find_deepest_merkle_hit2_boundary(
    int64_t prompt_tokens,
    const std::vector<uint16_t>& hits) noexcept {
    for (size_t k = hits.size(); k >= 1; --k) {
        const int64_t mdone = static_cast<int64_t>(k) * kMerkleChunkTokens;
        if (mdone >= prompt_tokens) continue;
        if (hits[k - 1] >= 2) return mdone;
    }
    return 0;
}

/// Plan O(1) speculative NVMe Merkle base capture boundaries for one request:
/// selects ONLY the deepest uncaptured reuse boundary (hits >= 2, >= 4096 tok, est_bytes <= max_total_bytes)
/// plus at most one geometric mid-anchor (stride >= max(32768, deep/2)) when both fit within max_total_bytes.
/// Strictly bounded to <= max_writes (default 2) and <= max_total_bytes (default 2 GiB).
template <class EstBytesFn>
inline std::vector<int64_t> plan_merkle_nvme_capture_targets(
    int64_t prompt_tokens,
    int64_t resume_tokens,
    const std::vector<uint16_t>& hits,
    const std::vector<uint8_t>& already_captured,
    EstBytesFn est_bytes_fn,
    uint64_t max_total_bytes = kMerkleMaxBaseBytesPerReq,
    size_t max_writes = kMerkleMaxBaseWritesPerReq) {
    std::vector<int64_t> targets;
    if (max_writes == 0 || max_total_bytes == 0 || hits.empty()) return targets;

    size_t deep_idx = hits.size();
    int64_t deep_mdone = 0;
    uint64_t deep_bytes = 0;
    for (size_t k = hits.size(); k >= 1; --k) {
        const size_t idx = k - 1;
        const int64_t mdone = static_cast<int64_t>(k) * kMerkleChunkTokens;
        if (mdone >= prompt_tokens || mdone <= resume_tokens || mdone < kMerkleMinNvmeBaseTokens) continue;
        if (hits[idx] < 2) continue;
        if (idx < already_captured.size() && already_captured[idx] != 0) continue;
        const uint64_t eb = static_cast<uint64_t>(est_bytes_fn(mdone));
        if (eb == 0 || eb > max_total_bytes) continue;
        deep_idx = idx;
        deep_mdone = mdone;
        deep_bytes = eb;
        break;
    }
    if (deep_idx == hits.size()) return targets;

    if (max_writes >= 2 && deep_mdone >= 2 * kMerkleMinGeometricStride) {
        const int64_t req_stride = std::max<int64_t>(kMerkleMinGeometricStride, deep_mdone / 2);
        const int64_t max_mid_mdone = deep_mdone - req_stride;
        for (size_t k = deep_idx; k >= 1; --k) {
            const size_t idx = k - 1;
            const int64_t mdone = static_cast<int64_t>(k) * kMerkleChunkTokens;
            if (mdone > max_mid_mdone) continue;
            if (mdone <= resume_tokens || mdone < kMerkleMinNvmeBaseTokens) break;
            if (hits[idx] < 2) continue;
            if (idx < already_captured.size() && already_captured[idx] != 0) continue;
            const uint64_t eb = static_cast<uint64_t>(est_bytes_fn(mdone));
            if (eb > 0 && eb <= max_total_bytes - deep_bytes) {
                targets.push_back(mdone);
                break;
            }
        }
    }
    targets.push_back(deep_mdone);
    return targets;
}

/// Per-request runtime cap for speculative Merkle NVMe base writes (<= 2 writes, <= 2 GiB, geometric stride).
struct MerkleReqBaseBudget {
    size_t max_writes = kMerkleMaxBaseWritesPerReq;
    uint64_t max_total_bytes = kMerkleMaxBaseBytesPerReq;
    size_t writes_done = 0;
    uint64_t bytes_done = 0;
    int64_t last_captured_mdone = 0;

    bool allow(int64_t mdone, uint64_t est_bytes, bool is_planned_target, bool follower_due) const noexcept {
        if (!is_planned_target && !follower_due) return false;
        if (mdone < kMerkleMinNvmeBaseTokens) return false;
        if (writes_done >= max_writes) return false;
        if (est_bytes == 0 || est_bytes > max_total_bytes || bytes_done > max_total_bytes - est_bytes) return false;
        if (last_captured_mdone > 0) {
            const int64_t stride = std::max<int64_t>(kMerkleMinGeometricStride, mdone / 2);
            if (mdone < last_captured_mdone || (mdone - last_captured_mdone) < stride) return false;
        }
        return true;
    }

    void record(int64_t mdone, uint64_t est_bytes) noexcept {
        ++writes_done;
        bytes_done += est_bytes;
        last_captured_mdone = mdone;
    }
};

/// Tier-0 in-RAM anchor capture gate: avoids per-2K sync/D2H storms on cold long prompts while
/// preserving reuse boundaries (e.g. BaseClone 4096) and coarse cold anchors <= 128K.
inline bool should_capture_merkle_tier0(
    int64_t mdone,
    uint16_t hits,
    int64_t deepest_hit2_mdone,
    bool follower_due) noexcept {
    if (mdone < kMerkleChunkTokens || (mdone % kMerkleChunkTokens) != 0) return false;
    if (follower_due) return true;
    if (hits >= 2 && (mdone == deepest_hit2_mdone || (mdone % kMerkleTier0ColdStride) == 0)) return true;
    if ((mdone % kMerkleTier0ColdStride) == 0 && mdone <= kMerkleTier0ColdMaxTokens) return true;
    return false;
}
#endif

/// #9729 Qwen4 12-tok preamble fix + <2K-capable 4-tok-aligned semantic root finder.
/// Qwen4 prepends a short `<|im_start|>system\nReasoning effort is set to <word>.<|im_end|>` (~12 tokens);
/// the legacy loop broke on that first `turn_token` and left `root_at = -1` for every Qwen4 prompt.
/// When `allow_sub2k_semantic` is true (STRATA_MERKLE_CACHE=1), also recognizes semantic roots in
/// [semantic_min, prompt_cache_root) (end of <tools> or end of system), aligned down to 4 tokens.
inline int64_t find_prompt_cache_root(
    const int64_t* ids,
    int64_t last_turn,
    int64_t turn_token,
    int64_t prompt_cache_root,
    bool allow_sub2k_semantic = false,
    int64_t preamble_skip = 64,
    int64_t semantic_min = 256,
    int64_t tools_end_pos = -1) {
    if (ids == nullptr || last_turn <= 1 || turn_token < 0) return -1;
    if (allow_sub2k_semantic && tools_end_pos >= semantic_min && tools_end_pos < last_turn) {
        const int64_t aligned = tools_end_pos & ~3LL;
        if (aligned >= 4) return aligned;
    }
    const int64_t min_accept = allow_sub2k_semantic
        ? std::max<int64_t>(4, std::min<int64_t>(semantic_min, prompt_cache_root > 0 ? prompt_cache_root : semantic_min))
        : std::max<int64_t>(1, prompt_cache_root);
    for (int64_t i = 1; i < last_turn; ++i) {
        if (ids[(size_t) i] != turn_token) continue;
        // Skip Qwen4's ~12-token reasoning-effort preamble turn boundary instead of breaking out early.
        if (i < preamble_skip) continue;
        if (i >= prompt_cache_root && prompt_cache_root > 0) return i;
        if (allow_sub2k_semantic && i >= min_accept) {
            const int64_t aligned = i & ~3LL;
            if (aligned >= 4) return aligned;
        }
        // Only break once we pass the first real (non-preamble) system turn boundary.
        break;
    }
    return -1;
}

/// #9255 MTP window over-commit guard: never commit accepted rows past `remaining` tokens or past
/// the first EOS token in `produced[0..keep-1]`, preserving `common >= fed` on the next turn.
template <class Token, class IsEos>
inline int mtp_bounded_keep(int keep, int64_t remaining, const Token* produced, IsEos is_eos) {
    if (keep <= 0 || remaining <= 0 || produced == nullptr) return 0;
    const int cap = static_cast<int>(std::min<int64_t>(keep, remaining));
    for (int i = 0; i < cap; ++i) {
        if (is_eos(produced[i])) return i + 1;
    }
    return cap;
}

enum class MtpGreedyStepKind : int {
    PlainOne = 0,   // 1-token eng_.forward(&win[0], 1, 1, ...) (never calls forward_spec(N < 2))
    GraphSpec = 1,  // eng_.spec_launch(win, N) (N >= 2 && use_graph && window_ok(N))
    EagerSpec = 2,  // eng_.forward_spec(win, N) (N >= 2 && !use_graph && eager_spec_ok(N))
};

struct MtpGreedyWindowPlan {
    int n = 1;
    MtpGreedyStepKind kind = MtpGreedyStepKind::PlainOne;
};

/// #9255 Greedy MTP stop-bound window planner: truncates `N` before any EOS draft in `win[1..N-1]`
/// and within `remaining = limit - made`, then shrinks to a supported speculative window width
/// (`window_ok` when `use_graph`, `eager_spec_ok` otherwise) or falls back cleanly to a 1-token
/// plain step (`PlainOne`, never `forward_spec(N < 2)`).
template <class Token, class IsEos, class WinCapOk>
inline MtpGreedyWindowPlan mtp_plan_greedy_window(
    int N, int64_t remaining, const Token* win, bool use_graph, IsEos is_eos, WinCapOk win_cap_ok) {
    MtpGreedyWindowPlan plan;
    if (N <= 1 || remaining <= 1 || win == nullptr) {
        plan.n = 1;
        plan.kind = MtpGreedyStepKind::PlainOne;
        return plan;
    }
    int cap_n = std::min<int>(N, static_cast<int>(std::min<int64_t>(N, remaining)));
    for (int j = 0; j < cap_n - 1; ++j) {
        if (is_eos(win[1 + j])) {
            cap_n = j + 1;
            break;
        }
    }
    while (cap_n >= 2 && !win_cap_ok(cap_n)) {
        --cap_n;
    }
    if (cap_n < 2) {
        plan.n = 1;
        plan.kind = MtpGreedyStepKind::PlainOne;
        return plan;
    }
    plan.n = cap_n;
    plan.kind = use_graph ? MtpGreedyStepKind::GraphSpec : MtpGreedyStepKind::EagerSpec;
    return plan;
}

}  // namespace strata::program::conv_cache
