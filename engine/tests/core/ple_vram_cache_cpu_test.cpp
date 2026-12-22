// tests/core/ple_vram_cache_cpu_test.cpp - Host C++20 unit tests for:
//   1. Bijective 4-way quotient-tag O(1) Hot VRAM PLE Cache math, sizing, SWAR lookup,
//      2-bit CLOCK + bigram protection + trigram Bloom filter admission, distinct-set batch
//      packing, and simulated 0-ULP bitwise parity (BF16 & Q8_0) vs host table.
//   2. Per-pair safe PartialP2pMatrix (e.g. CPU-root GPU2<->1<->3 enabled while chipset GPU0
//      cleanly falls back to host bounce without disabling peer-capable pairs).
//   3. default=0 opt-in invariance.
//
// Runs strictly on CPU (no GPU required).
#ifndef STRATA_Q4_OPT
#define STRATA_Q4_OPT 1
#endif

#include "strata/core/partial_p2p.hpp"
#include "strata/agx/env_decode.hpp"
#include "strata/kernels/ple.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <vector>

namespace {

int g_checks = 0;
int g_fails = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

using namespace strata::kernels;

float ref_fp16_to_fp32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

void ref_bf16_row(const uint8_t* src, float* dst) {
    for (int i = 0; i < PLE_HEAD_DIM; ++i) {
        const uint32_t bits = (static_cast<uint32_t>(src[2 * i]) | (static_cast<uint32_t>(src[2 * i + 1]) << 8)) << 16;
        std::memcpy(&dst[i], &bits, 4);
    }
}

void ref_q8_0_row(const uint8_t* src, float* dst) {
    for (int b = 0; b < PLE_HEAD_DIM / 32; ++b) {
        const uint8_t* blk = src + static_cast<size_t>(b) * 34u;
        const uint16_t d_bits = static_cast<uint16_t>(blk[0] | (static_cast<uint16_t>(blk[1]) << 8));
        const float d = ref_fp16_to_fp32(d_bits);
        for (int j = 0; j < 32; ++j) {
            dst[b * 32 + j] = static_cast<float>(static_cast<int8_t>(blk[2 + j])) * d;
        }
    }
}

void test_sizing_and_bijection() {
    constexpr uint64_t kQwen4Rows = 160003584ull;
    // Note: this CPU test compiles with default geometry (flash_next PLE_HEAD_DIM=160) OR q4_lite (128).
    // Verify exact byte-budget math for the compiled geometry!
    const uint32_t rb_bf16 = ple_vram_row_stride_dev(PleVramFormat::BF16);
    const uint32_t rb_q8 = ple_vram_row_stride_dev(PleVramFormat::Q8_0);
    check((rb_bf16 & 15u) == 0u, "BF16 rb_dev is 16-byte aligned");
    check((rb_q8 & 15u) == 0u, "Q8_0 rb_dev is 16-byte aligned");
    check(rb_q8 >= static_cast<uint32_t>(PLE_ROW_BYTES_Q8_0), "Q8_0 rb_dev covers packed host stride");

    // Exact MiB budget for 2^22 sets (16.78M rows) in compiled geometry:
    const uint64_t mib_22_bf16 = ((4ull << 22) * rb_bf16) / (1024ull * 1024ull);
    const uint64_t mib_21_bf16 = ((4ull << 21) * rb_bf16) / (1024ull * 1024ull);
    const uint64_t mib_23_bf16 = ((4ull << 23) * rb_bf16) / (1024ull * 1024ull);
    check(ple_vram_select_log2_sets(mib_21_bf16, PleVramFormat::BF16, kQwen4Rows) == 21u, "exact 2^21 BF16 budget");
    check(ple_vram_select_log2_sets(mib_22_bf16, PleVramFormat::BF16, kQwen4Rows) == 22u, "exact 2^22 BF16 budget");
    check(ple_vram_select_log2_sets(mib_23_bf16, PleVramFormat::BF16, kQwen4Rows) == 23u, "exact 2^23 BF16 budget");

    // Budget too small for bijection (2^19 -> 160M >> 19 = 305 >= 255 -> MUST refuse!)
    const uint64_t mib_19_bf16 = ((4ull << 19) * rb_bf16) / (1024ull * 1024ull);
    check(!ple_vram_bijective_ok(kQwen4Rows, 19u), "2^19 sets is NOT bijective for 160M rows");
    check(ple_vram_select_log2_sets(mib_19_bf16, PleVramFormat::BF16, kQwen4Rows) == 0u,
          "sub-bijective budget refuses cleanly");
    check(ple_vram_select_log2_sets(0, PleVramFormat::BF16, kQwen4Rows) == 0u, "budget=0 disables cache");

    // Verify exact bijection reconstruction for 2^22 sets across boundary & random rows.
    constexpr uint32_t kLog2 = 22u;
    constexpr uint32_t kMask = (1u << kLog2) - 1u;
    const uint32_t edge_rows[] = {0u, 1u, kMask, kMask + 1u, 80000000u, static_cast<uint32_t>(kQwen4Rows - 1ull)};
    for (uint32_t r : edge_rows) {
        const uint32_t s = ple_vram_set(r, kMask);
        const uint8_t t = ple_vram_tag(r, kLog2);
        check(t != kPleVramEmptyTag, "bijective tag never equals empty sentinel 0xFF");
        check(ple_vram_reconstruct_row(s, t, kLog2) == r, "bijective (set, tag) reconstructs exact row_id");
    }
    std::mt19937 rng(42u);
    bool rand_ok = true;
    for (int i = 0; i < 50000; ++i) {
        const uint32_t r = static_cast<uint32_t>(rng() % kQwen4Rows);
        const uint32_t s = ple_vram_set(r, kMask);
        const uint8_t t = ple_vram_tag(r, kLog2);
        if (t == kPleVramEmptyTag || ple_vram_reconstruct_row(s, t, kLog2) != r) {
            rand_ok = false;
            break;
        }
    }
    check(rand_ok, "50K random rows satisfy exact bijection and never alias 0xFF");
}

void test_swar_find_way() {
    // Include classic Mycroft borrow-trap cases like bytes [0x00, 0x01, 0x7F, 0x80].
    const uint8_t sample_tags[] = {0x00u, 0x01u, 0x02u, 0x7Eu, 0x7Fu, 0x80u, 0x81u, 0xFEu, 0xFFu};
    bool all_ok = true;
    for (uint8_t b0 : sample_tags) {
        for (uint8_t b1 : sample_tags) {
            for (uint8_t b2 : sample_tags) {
                for (uint8_t b3 : sample_tags) {
                    const uint32_t t4 = static_cast<uint32_t>(b0) |
                                        (static_cast<uint32_t>(b1) << 8) |
                                        (static_cast<uint32_t>(b2) << 16) |
                                        (static_cast<uint32_t>(b3) << 24);
                    for (uint8_t q : sample_tags) {
                        int want = -1;
                        if (b0 == q) want = 0;
                        else if (b1 == q) want = 1;
                        else if (b2 == q) want = 2;
                        else if (b3 == q) want = 3;
                        const int got = ple_vram_find_way(t4, q);
                        if (got != want) {
                            all_ok = false;
                            break;
                        }
                    }
                    if (!all_ok) break;
                }
                if (!all_ok) break;
            }
            if (!all_ok) break;
        }
        if (!all_ok) break;
    }
    check(all_ok, "borrow-free SWAR ple_vram_find_way matches brute-force across all edge tag4 combinations");
}

void test_clock_bigram_protection_and_batch_dedup() {
    constexpr uint64_t kNRows = 16384;
    constexpr uint32_t kLog2 = 6u;       // 64 sets, 4 ways -> 256 slots; tags 0..255? wait: 16384 >> 6 = 256!
    // Use 16320 rows so max tag = (16319 >> 6) = 254 < 0xFF (strictly bijective!).
    constexpr uint64_t kBijectiveRows = 16320;
    constexpr uint64_t kBigramEnd = 8192;

    PleVramCacheDir dir;
    check(!dir.init(kLog2, kNRows, kBigramEnd, 1u << 14), "rejects non-bijective max tag == 255");
    check(dir.init(kLog2, kBijectiveRows, kBigramEnd, 1u << 14), "accepts max tag == 254");

    // Fill all 4 ways of set 11 with 4 colliding bigrams (clock = 3 each).
    const uint32_t s = 11u;
    const uint32_t bigrams[4] = {
        (0u << kLog2) | s,
        (1u << kLog2) | s,
        (2u << kLog2) | s,
        (3u << kLog2) | s,
    };
    for (int w = 0; w < 4; ++w) {
        PleVramPromoteItem it{};
        check(dir.consider_miss(bigrams[w], it), "admit bigram into empty way");
        check(it.set == s && it.way == static_cast<uint8_t>(w), "bigram fills way 0..3 sequentially");
    }
    check(dir.resident_count() == 4u && dir.evictions() == 0u, "4 resident bigrams, 0 evictions");

    // Stream 60 unique one-hit cold trigrams colliding on set 11 -> Bloom filter rejects all of them!
    uint64_t rejected = 0;
    for (uint32_t t = 130u; t < 190u; ++t) {
        const uint32_t tri = (t << kLog2) | s;
        PleVramPromoteItem it{};
        if (!dir.consider_miss(tri, it)) ++rejected;
    }
    check(rejected >= 55u, "1-hit cold trigrams blocked by Bloom admission filter");
    int surviving_bigrams = 0;
    for (uint32_t b : bigrams) {
        if (dir.lookup(b) >= 0) ++surviving_bigrams;
    }
    check(surviving_bigrams == 4, "all 4 hot bigrams survive cold trigram scan");

    // Re-hit one trigram (2nd sighting) -> passes Bloom filter, decrements clocks, evicts cleanly.
    const uint32_t hot_tri = (135u << kLog2) | s;
    PleVramPromoteItem it{};
    check(dir.consider_miss(hot_tri, it), "2nd sighting of hot trigram passes Bloom and admits");
    check(dir.lookup(hot_tri) >= 0, "promoted hot trigram is now resident");
    check(dir.evictions() >= 1u, "eviction counter incremented");

    // Verify distinct-set invariant in pack_promote_batch when multiple candidates collide on the same set!
    std::vector<uint32_t> colliding_batch;
    for (uint32_t tag = 10u; tag < 20u; ++tag) {
        colliding_batch.push_back((tag << kLog2) | 5u);  // 10 rows all on set 5
        colliding_batch.push_back((tag << kLog2) | 6u);  // 10 rows all on set 6
    }
    std::vector<PleVramPromoteItem> packed;
    dir.pack_promote_batch(colliding_batch.data(), colliding_batch.size(), packed, kPleVramPromoteMax, true);
    check(packed.size() == 2u, "pack_promote_batch emits at most 1 promotion per distinct set");
    std::set<uint32_t> seen_sets;
    for (const auto& p : packed) {
        check(seen_sets.insert(p.set).second, "every item in promote batch has a unique set");
        check(dir.tag4_data()[p.set] == p.new_tag4, "host dir tag4 matches staged new_tag4");
    }
}

void test_simulated_hybrid_0ulp_parity(PleVramFormat fmt, const char* label) {
    constexpr uint64_t kNRows = 4096;
    constexpr uint32_t kLog2 = 6u;
    constexpr uint32_t kNSets = 1u << kLog2;
    const uint32_t rb_host = ple_vram_row_stride_host(fmt);
    const uint32_t rb_dev = ple_vram_row_stride_dev(fmt);

    std::mt19937 rng(fmt == PleVramFormat::BF16 ? 777u : 888u);
    std::vector<uint8_t> host_table(static_cast<size_t>(kNRows) * rb_host);
    for (auto& b : host_table) b = static_cast<uint8_t>(rng() & 0xFFu);
    if (fmt == PleVramFormat::Q8_0) {
        for (uint64_t r = 0; r < kNRows; ++r) {
            for (int b = 0; b < PLE_HEAD_DIM / 32; ++b) {
                uint16_t hbits = static_cast<uint16_t>((rng() & 0x3BFFu) | 0x0400u);
                std::memcpy(host_table.data() + static_cast<size_t>(r) * rb_host + static_cast<size_t>(b) * 34u, &hbits, 2);
            }
        }
    }

    std::vector<uint32_t> sim_tag4(kNSets, kPleVramEmptyTag4);
    std::vector<uint8_t> sim_vram(static_cast<size_t>(kPleVramWays) * kNSets * rb_dev, 0xCCu);
    PleVramCacheDir dir;
    check(dir.init(kLog2, kNRows, kNRows / 2, 1u << 12), "sim dir init");

    auto sim_install = [&](const std::vector<PleVramPromoteItem>& items) {
        for (const auto& it : items) {
            const size_t slot = (static_cast<size_t>(it.set) << 2) | static_cast<size_t>(it.way);
            uint8_t* dst = sim_vram.data() + slot * rb_dev;
            std::memcpy(dst, host_table.data() + static_cast<size_t>(it.row_id) * rb_host, rb_host);
            if (rb_dev > rb_host) std::memset(dst + rb_host, 0, rb_dev - rb_host);
            sim_tag4[it.set] = it.new_tag4;
        }
    };

    uint64_t hits = 0, misses = 0, oobs = 0;
    bool exact = true;
    std::vector<float> got(PLE_HEAD_DIM), want(PLE_HEAD_DIM);
    std::vector<uint32_t> miss_buf;
    std::vector<PleVramPromoteItem> items;

    for (int step = 0; step < 32; ++step) {
        miss_buf.clear();
        for (int q = 0; q < 128; ++q) {
            // Mix hot working set (0..383), cold misses, and OOB sentinel rows.
            uint32_t r = (q == 127) ? static_cast<uint32_t>(kNRows + step)
                                    : ((q < 96) ? static_cast<uint32_t>(rng() % 384u)
                                                : static_cast<uint32_t>(rng() % kNRows));
            // Reference host decode
            if (static_cast<uint64_t>(r) >= kNRows) {
                std::memset(want.data(), 0, want.size() * sizeof(float));
                ++oobs;
            } else if (fmt == PleVramFormat::BF16) {
                ref_bf16_row(host_table.data() + static_cast<size_t>(r) * rb_host, want.data());
            } else {
                ref_q8_0_row(host_table.data() + static_cast<size_t>(r) * rb_host, want.data());
            }

            // Hybrid VRAM-hit / UVA-miss path
            if (static_cast<uint64_t>(r) >= kNRows) {
                std::memset(got.data(), 0, got.size() * sizeof(float));
            } else {
                const uint32_t set = ple_vram_set(r, kNSets - 1u);
                const uint8_t tag = ple_vram_tag(r, kLog2);
                const int way = ple_vram_find_way(sim_tag4[set], tag);
                const uint8_t* src = nullptr;
                if (way >= 0) {
                    const size_t slot = (static_cast<size_t>(set) << 2) | static_cast<size_t>(way);
                    src = sim_vram.data() + slot * rb_dev;
                    ++hits;
                } else {
                    src = host_table.data() + static_cast<size_t>(r) * rb_host;
                    miss_buf.push_back(r);
                    ++misses;
                }
                if (fmt == PleVramFormat::BF16) ref_bf16_row(src, got.data());
                else ref_q8_0_row(src, got.data());
            }
            if (std::memcmp(got.data(), want.data(), want.size() * sizeof(float)) != 0) {
                exact = false;
                break;
            }
        }
        if (!exact) break;
        dir.pack_promote_batch(miss_buf.data(), miss_buf.size(), items, kPleVramPromoteMax, false);
        sim_install(items);
    }
    check(exact, label);
    check(hits > 0 && misses > 0 && oobs == 32u, "hybrid simulation exercised hits, misses, and OOB rows");
}

void test_partial_p2p_matrix() {
    // Simulate R1 (CUDA_VISIBLE_DEVICES=2,1,3,0):
    //   logical 0 (GPU2), logical 1 (GPU1), logical 2 (GPU3) are CPU-root peer-capable;
    //   logical 3 (GPU0) sits behind X570 chipset (can_peer == false).
    strata::core::PartialP2pMatrix m;
    int probe_calls = 0;
    int enable_calls = 0;
    auto can_peer = [&](int a, int b) -> bool {
        ++probe_calls;
        return a != 3 && b != 3;
    };
    auto enable_peer = [&](int a, int b) -> bool {
        ++enable_calls;
        return a != 3 && b != 3;
    };

    bool newly = false;
    check(m.ensure_pair(0, 1, can_peer, enable_peer, &newly), "hop 0<->1 (CPU root) enables direct P2P");
    check(newly, "hop 0<->1 newly probed on first call");
    check(m.ensure_pair(1, 2, can_peer, enable_peer, &newly), "hop 1<->2 (CPU root) enables direct P2P");
    check(newly, "hop 1<->2 newly probed on first call");
    check(!m.ensure_pair(2, 3, can_peer, enable_peer, &newly), "hop 2<->3 (X570 chipset) cleanly falls back to host");
    check(newly, "hop 2<->3 newly probed on first call");

    // Non-peer hop MUST NOT disturb peer-capable hops, and cached lookups perform 0 extra probes!
    const int probes_after = probe_calls;
    const int enables_after = enable_calls;
    check(m.ensure_pair(0, 1, can_peer, enable_peer, &newly) && !newly, "hop 0<->1 remains cached enabled");
    check(m.ensure_pair(1, 2, can_peer, enable_peer, &newly) && !newly, "hop 1<->2 remains cached enabled");
    check(!m.ensure_pair(2, 3, can_peer, enable_peer, &newly) && !newly, "hop 2<->3 remains cached host-fallback");
    check(probe_calls == probes_after && enable_calls == enables_after, "cached pairs issue 0 redundant CUDA probes");
    check(m.enabled_pair_count() == 2, "exactly 2 CPU-root pairs enabled out of 3 hops");
    check(!m.ensure_pair(1, 1, can_peer, enable_peer), "self-pair rejected");
    check(!m.ensure_pair(-1, 0, can_peer, enable_peer), "negative device rejected");
}

void test_default_off_invariance() {
    if (std::getenv("STRATA_PLE_VRAM_CACHE_MIB") == nullptr) {
        check(strata::core::ple_vram_cache_mib() == 0ull, "STRATA_PLE_VRAM_CACHE_MIB defaults to 0");
    }
    if (std::getenv("STRATA_PARTIAL_P2P") == nullptr) {
        check(!strata::core::partial_p2p_enabled(), "STRATA_PARTIAL_P2P defaults to false");
    }
    if (std::getenv("STRATA_QWEN4_HANDOFF_Q8_P2P") == nullptr && std::getenv("STRATA_PARTIAL_P2P") == nullptr) {
        check(!strata::core::qwen4_handoff_q8_p2p_enabled(), "STRATA_QWEN4_HANDOFF_Q8_P2P defaults to false");
    }
    if (std::getenv("STRATA_PIPED_MTP_WIDE") == nullptr) {
        check(!strata::core::piped_mtp_wide_enabled(), "STRATA_PIPED_MTP_WIDE defaults to false");
    }
}

}  // namespace

int main() {
    test_sizing_and_bijection();
    test_swar_find_way();
    test_clock_bigram_protection_and_batch_dedup();
    test_simulated_hybrid_0ulp_parity(PleVramFormat::BF16, "BF16 simulated hybrid VRAM+UVA 0-ULP parity");
    test_simulated_hybrid_0ulp_parity(PleVramFormat::Q8_0, "Q8_0 simulated hybrid VRAM+UVA 0-ULP parity");
    test_partial_p2p_matrix();
    test_default_off_invariance();
    std::printf("ple_vram_cache_cpu_test: %d checks, %d failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
}
