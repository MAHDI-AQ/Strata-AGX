// src/agx/tests/agx_split_head_planar_unit_test.cpp - Offline CPU Unit Test Suite for:
//   - In-Place 16-Row Block-Planar Q6_K (hi4/lo2) Geometry, Pack/Unpack Round-Trip & Outward Enclosure
//   - Multi-Row Batch Grammar Mask Resolution (`Bm64BatchSlotMaskView`) & FlashSampling Eligibility
//   - Opt-In Default-Off Environment Flags & ABI Alignment Invariants
//
// Runs strictly offline on CPU (zero GPU required).

#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/env.hpp"
#include "strata/agx/split_head_bm64_mask.hpp"
#include "strata/agx/split_head_planar_q6k.hpp"
#include "strata/agx/split_head_tp_agx.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));                 \
            ++g_failures;                                                                          \
            return false;                                                                          \
        }                                                                                          \
    } while (0)

void set_env_var(const char* name, const char* val) {
#if defined(_WIN32)
    if (val == nullptr) _putenv_s(name, "");
    else                _putenv_s(name, val);
#else
    if (val == nullptr) unsetenv(name);
    else                setenv(name, val, 1);
#endif
}

uint16_t host_f32_to_f16_rn(float f) noexcept {
    uint32_t bits = 0u;
    std::memcpy(&bits, &f, 4);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t exp  = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x7FFFFFu;
    if (exp == 0xFFu) {
        if (mant == 0u) return static_cast<uint16_t>(sign | 0x7C00u);
        return static_cast<uint16_t>(sign | 0x7E00u | (mant >> 13));
    }
    const int32_t hexp = static_cast<int32_t>(exp) - 127 + 15;
    if (hexp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (hexp <= 0) {
        if (hexp < -10) return static_cast<uint16_t>(sign);
        const uint32_t m = mant | 0x800000u;
        const uint32_t sh = static_cast<uint32_t>(14 - hexp);
        uint32_t h = m >> sh;
        const uint32_t rem = m & ((1u << sh) - 1u);
        const uint32_t half = 1u << (sh - 1u);
        if (rem > half || (rem == half && (h & 1u))) ++h;
        return static_cast<uint16_t>(sign | h);
    }
    uint32_t h = (static_cast<uint32_t>(hexp) << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return static_cast<uint16_t>(sign | h);
}

bool test_1_env_defaults_and_parsing() {
    set_env_var("STRATA_SPLIT_HEAD_PLANAR_Q6K", nullptr);
    set_env_var("STRATA_SPLIT_HEAD_TP2_WC_BRIDGE", nullptr);
    set_env_var("STRATA_SPLIT_HEAD_TP4_SYNC_MODE", nullptr);
    set_env_var("STRATA_SPLIT_HEAD_FLASH_SPEC_VERIFY", nullptr);
    strata::agx::reset_env_for_tests();

    CHECK(!strata::agx::env().split_head_planar_q6k, "STRATA_SPLIT_HEAD_PLANAR_Q6K must default OFF");
    CHECK(!strata::agx::env().split_head_tp2_wc_bridge, "STRATA_SPLIT_HEAD_TP2_WC_BRIDGE must default OFF");
    CHECK(strata::agx::env().split_head_tp4_sync_mode.empty(), "STRATA_SPLIT_HEAD_TP4_SYNC_MODE must default empty (events)");
    CHECK(!strata::agx::env().split_head_flash_spec_verify, "STRATA_SPLIT_HEAD_FLASH_SPEC_VERIFY must default OFF");

    set_env_var("STRATA_SPLIT_HEAD_PLANAR_Q6K", "1");
    set_env_var("STRATA_SPLIT_HEAD_TP2_WC_BRIDGE", "1");
    set_env_var("STRATA_SPLIT_HEAD_FLASH_SPEC_VERIFY", "1");
    set_env_var("STRATA_SPLIT_HEAD_TP4_SYNC_MODE", "sem");
    strata::agx::reset_env_for_tests();
    CHECK(strata::agx::env().split_head_planar_q6k, "planar_q6k=1 must enable");
    CHECK(strata::agx::env().split_head_tp2_wc_bridge, "tp2_wc_bridge=1 must enable");
    CHECK(strata::agx::env().split_head_flash_spec_verify, "flash_spec_verify=1 must enable");
    CHECK(strata::agx::env().split_head_tp4_sync_mode == "sem", "tp4_sync_mode=sem must propagate");

    set_env_var("STRATA_SPLIT_HEAD_TP4_SYNC_MODE", "ll");
    strata::agx::reset_env_for_tests();
    CHECK(strata::agx::env().split_head_tp4_sync_mode == "ll", "tp4_sync_mode=ll must propagate");

    set_env_var("STRATA_SPLIT_HEAD_TP4_SYNC_MODE", "events");
    strata::agx::reset_env_for_tests();
    CHECK(strata::agx::env().split_head_tp4_sync_mode == "events", "tp4_sync_mode=events must propagate");

    set_env_var("STRATA_SPLIT_HEAD_PLANAR_Q6K", nullptr);
    set_env_var("STRATA_SPLIT_HEAD_TP2_WC_BRIDGE", nullptr);
    set_env_var("STRATA_SPLIT_HEAD_TP4_SYNC_MODE", nullptr);
    set_env_var("STRATA_SPLIT_HEAD_FLASH_SPEC_VERIFY", nullptr);
    strata::agx::reset_env_for_tests();
    return true;
}

bool test_2_planar_q6k_geometry_and_abi() {
    using namespace strata::agx;
    CHECK(kPlanarQ6kTileRows == 16, "tile rows must be 16");
    CHECK(planar_q6k_tile16_bytes(2048) == 26880u, "N=2048 16-row tile bytes must be 26880");
    CHECK(planar_q6k_row_bytes(2048) == 1680u, "N=2048 row bytes must be 1680");
    CHECK(planar_q6k_tile_hi4_off(8) == 0u, "tile_hi4_off must be 0");
    CHECK(planar_q6k_tile_sc_off(8) == 16384u, "tile_sc_off must be 16384");
    CHECK(planar_q6k_tile_d_off(8) == 18432u, "tile_d_off must be 18432");
    CHECK(planar_q6k_tile_lo2_off(8) == 18688u, "tile_lo2_off must be 18688");
    CHECK(planar_q6k_tail_hi4_off(8) == 0u, "tail_hi4_off must be 0");
    CHECK(planar_q6k_tail_sc_off(8) == 1024u, "tail_sc_off must be 1024");
    CHECK(planar_q6k_tail_d_off(8) == 1152u, "tail_d_off must be 1152");
    CHECK(planar_q6k_tail_lo2_off(8) == 1168u, "tail_lo2_off must be 1168");
    CHECK(sizeof(cuda::SplitHeadWcDirFlag) == 64 && alignof(cuda::SplitHeadWcDirFlag) == 64,
          "SplitHeadWcDirFlag must be 64B cacheline-aligned");
    CHECK(sizeof(cuda::TpHeadFlashPacket16B) == 16 && alignof(cuda::TpHeadFlashPacket16B) == 16,
          "TpHeadFlashPacket16B must be 16B-aligned");

    CHECK(planar_q6k_geometry_supported(14, 2048, 248320), "Q6_K K=2048 must be supported");
    CHECK(!planar_q6k_geometry_supported(13, 2048, 248320), "Q5_K must be declined");
    CHECK(!planar_q6k_geometry_supported(14, 4096, 248320), "K > 2048 must fail closed");
    CHECK(!planar_q6k_geometry_supported(14, 2048, 0), "rows == 0 must fail closed");

    const int odd_rows[] = {1, 7, 15, 16, 17, 31, 32, 64, 1000, 124157, 124160, 248320};
    for (int r : odd_rows) {
        const int n_tiles = r / kPlanarQ6kTileRows;
        const int n_tail  = r % kPlanarQ6kTileRows;
        const size_t total = static_cast<size_t>(n_tiles) * planar_q6k_tile16_bytes(2048) +
                             static_cast<size_t>(n_tail) * planar_q6k_row_bytes(2048);
        CHECK(total == static_cast<size_t>(r) * 1680u, "in-place total bytes must equal AoS bytes");
    }
    return true;
}

bool test_3_planar_q6k_pack_unpack_roundtrip() {
    using namespace strata::agx;
    std::mt19937 rng(0x5EED1234u);
    std::uniform_int_distribution<uint32_t> u8(0u, 255u);

    const int row_cases[] = {1, 7, 15, 16, 17, 31, 33, 64, 97};
    const int k_cases[]   = {256, 512, 2048};

    for (int n_in : k_cases) {
        const int nsb = n_in / 256;
        const size_t row_b = static_cast<size_t>(nsb) * 210u;
        for (int rows : row_cases) {
            std::vector<uint8_t> aos(static_cast<size_t>(rows) * row_b);
            for (size_t i = 0; i < aos.size(); ++i) {
                aos[i] = static_cast<uint8_t>(u8(rng));
            }
            for (int r = 0; r < rows; ++r) {
                for (int sb = 0; sb < nsb; ++sb) {
                    uint8_t* blk = aos.data() + static_cast<size_t>(r) * row_b + static_cast<size_t>(sb) * 210u;
                    const uint16_t d = host_f32_to_f16_rn((r & 1) ? -0.0125f : 0.0075f);
                    std::memcpy(blk + 208, &d, 2);
                    if (r == 0 && sb == 0) {
                        blk[192] = static_cast<uint8_t>(static_cast<int8_t>(-128));
                        blk[193] = static_cast<uint8_t>(static_cast<int8_t>(127));
                        blk[194] = 0u;
                    }
                }
            }
            std::vector<uint8_t> buf = aos;
            const bool has_nf = planar_q6k_repack_inplace_cpu(buf.data(), n_in, rows);
            CHECK(!has_nf, "finite weights must report has_nonfinite_w == false");

            std::vector<uint8_t> restored(aos.size(), 0x5Au);
            for (int r = 0; r < rows; ++r) {
                planar_q6k_unpack_row_cpu(buf.data(), n_in, rows, r,
                                          restored.data() + static_cast<size_t>(r) * row_b);
            }
            CHECK(std::memcmp(aos.data(), restored.data(), aos.size()) == 0,
                  "pack -> unpack round-trip must be memcmp == 0 bit-identical");

            // Inject NaN and -Inf FP16 scales and verify bit-exact preservation + has_nonfinite_w == true.
            const uint16_t kNaN  = 0x7E01u;
            const uint16_t kNInf = 0xFC00u;
            std::memcpy(aos.data() + 208, &kNaN, 2);
            std::memcpy(aos.data() + static_cast<size_t>(rows - 1) * row_b + 208, &kNInf, 2);
            buf = aos;
            const bool has_nf2 = planar_q6k_repack_inplace_cpu(buf.data(), n_in, rows);
            CHECK(has_nf2, "NaN/Inf d_sb must return has_nonfinite_w == true");
            for (int r = 0; r < rows; ++r) {
                planar_q6k_unpack_row_cpu(buf.data(), n_in, rows, r,
                                          restored.data() + static_cast<size_t>(r) * row_b);
            }
            CHECK(std::memcmp(aos.data(), restored.data(), aos.size()) == 0,
                  "NaN/Inf d_sb bits must round-trip memcmp == 0");
        }
    }
    return true;
}

bool test_4_outward_enclosure_soundness() {
    using namespace strata::agx;
    std::mt19937 rng(0xC0FFEE99u);
    std::uniform_int_distribution<uint32_t> u8(0u, 255u);
    std::uniform_real_distribution<float> fdist(-1.5f, 1.5f);
    std::uniform_real_distribution<float> ddist(-0.02f, 0.02f);

    constexpr int kNIn = 2048;
    constexpr int kNsb = kNIn / 256;
    constexpr int kRows = 67;  // Includes full 16-row tiles + 3 odd tail rows!
    constexpr size_t kRowBytes = static_cast<size_t>(kNsb) * 210u;

    std::vector<uint8_t> weights(static_cast<size_t>(kRows) * kRowBytes);
    for (int r = 0; r < kRows; ++r) {
        for (int sb = 0; sb < kNsb; ++sb) {
            uint8_t* blk = weights.data() + static_cast<size_t>(r) * kRowBytes + static_cast<size_t>(sb) * 210u;
            for (int i = 0; i < 208; ++i) blk[i] = static_cast<uint8_t>(u8(rng));
            float dv = ddist(rng);
            if (r == 0) dv = 0.015f;
            if (r == 1) dv = -0.015f;
            const uint16_t dh = host_f32_to_f16_rn(dv);
            std::memcpy(blk + 208, &dh, 2);
            if (r == 2) {
                for (int sc = 0; sc < 16; ++sc) blk[192 + sc] = static_cast<uint8_t>(static_cast<int8_t>(-128));
            } else if (r == 3) {
                std::memset(blk, 0xFF, 192);
            } else if (r == 4) {
                std::memset(blk, 0x00, 192);
            }
        }
    }
    CHECK(!planar_q6k_repack_inplace_cpu(weights.data(), kNIn, kRows), "finite test weights must have no NaN/Inf");

    const int n_q8_blks = kNIn / 32;
    std::vector<int8_t> xq_i8(kNIn);
    std::vector<float> dx_blk(n_q8_blks);

    for (int trial = 0; trial < 8; ++trial) {
        for (int b = 0; b < n_q8_blks; ++b) {
            float dx = (trial == 7) ? 0.0f : (0.01f + 0.05f * std::abs(fdist(rng)));
            if (trial == 6) dx = -dx;
            const uint16_t dh = host_f32_to_f16_rn(dx);
            dx_blk[static_cast<size_t>(b)] = planar_q6k_fp16_to_f32(dh);
            for (int j = 0; j < 32; ++j) {
                int q = 0;
                if (trial == 5)      q = ((j & 1) ? 127 : -128);  // Adversarial int8_t(-128) in xq_i8!
                else if (trial != 7) q = std::max(-127, std::min(127, static_cast<int>(std::lrintf(fdist(rng) * 80.0f))));
                xq_i8[static_cast<size_t>(b * 32 + j)] = static_cast<int8_t>(q);
            }
        }

        for (int r = 0; r < kRows; ++r) {
            const auto bnd = planar_q6k_eval_row_ref_cpu(weights.data(), kNIn, kRows, r, xq_i8.data(), dx_blk.data());
            CHECK(!bnd.nonfinite, "finite inputs must yield nonfinite == false");
            CHECK(bnd.lo <= bnd.y_exact, "soundness violated: lo > y_exact");
            CHECK(bnd.y_exact <= bnd.hi, "soundness violated: y_exact > hi");
            if (trial == 7) {
                CHECK(bnd.y_exact == 0.0f && bnd.lo <= 0.0f && bnd.hi >= 0.0f,
                      "all-zero xq must enclose 0.0f");
            }
        }

        if (trial == 0) {
            dx_blk[0] = std::numeric_limits<float>::quiet_NaN();
            const auto bnd = planar_q6k_eval_row_ref_cpu(weights.data(), kNIn, kRows, 0, xq_i8.data(), dx_blk.data());
            CHECK(bnd.nonfinite, "NaN dx scale must set nonfinite == true");
        }
    }
    return true;
}

bool test_5_flash_sampling_trap1_and_batch_mask_views() {
    using namespace strata::agx;
    using strata::kernels::SamplerParams;

    // Trap #1: Non-finite temperatures MUST fail closed in split_head_flash_sampling_eligible!
    {
        SamplerParams sp{};
        sp.greedy = false;
        sp.top_k = 0;
        sp.top_p = 1.0f;
        sp.min_p = 0.0f;
        sp.gumbel = false;

        sp.temperature = std::numeric_limits<float>::infinity();
        CHECK(!split_head_flash_sampling_eligible(sp, true), "+Inf temperature must fail closed");
        sp.temperature = -std::numeric_limits<float>::infinity();
        CHECK(!split_head_flash_sampling_eligible(sp, true), "-Inf temperature must fail closed");
        sp.temperature = std::numeric_limits<float>::quiet_NaN();
        CHECK(!split_head_flash_sampling_eligible(sp, true), "NaN temperature must fail closed");

        sp.temperature = 0.8f;
        CHECK(split_head_flash_sampling_eligible(sp, true), "pure temperature must be eligible when flash enabled");
        CHECK(!split_head_flash_sampling_eligible(sp, false), "stochastic temp must decline when flash disabled");

        sp.top_p = 0.9f;
        CHECK(!split_head_flash_sampling_eligible(sp, true), "top_p < 1 must fail closed");
        sp.top_p = 1.0f;
        sp.min_p = 0.05f;
        CHECK(!split_head_flash_sampling_eligible(sp, true), "min_p > 0 must fail closed");
        sp.min_p = 0.0f;
        sp.top_k = 40;
        CHECK(!split_head_flash_sampling_eligible(sp, true), "top_k > 1 must fail closed");
        sp.top_k = 0;
        sp.gumbel = true;
        CHECK(!split_head_flash_sampling_eligible(sp, true), "gumbel=true must fail closed");
        sp.gumbel = false;
        const float dummy_bias = 1.5f;
        sp.logit_bias = &dummy_bias;
        CHECK(!split_head_flash_sampling_eligible(sp, true), "non-null logit_bias must fail closed");
        sp.logit_bias = nullptr;

        sp.greedy = true;
        sp.temperature = 0.0f;
        CHECK(split_head_flash_sampling_eligible(sp, false), "greedy must be eligible even when flash disabled");
        sp.greedy = false;
        sp.top_k = 1;
        sp.temperature = 0.8f;
        CHECK(split_head_flash_sampling_eligible(sp, false), "top_k==1 greedy must be eligible");
    }

    // Trap #3: Multi-row batch slot grammar mask resolution (`Bm64BatchSlotMaskView`).
    {
        uint32_t m0[4] = {1, 2, 3, 4};
        uint32_t m1[4] = {5, 6, 7, 8};
        uint32_t m_multi[12] = {10, 11, 12, 13, 20, 21, 22, 23, 30, 31, 32, 33};
        const uint32_t* legacy[3] = {m0, nullptr, m1};
        const uint32_t* out_ptrs[8] = {};
        bool any_mask = false;
        int64_t max_words = 0;

        // 1. Distinct single-row slots with legacy slot_tmasks -> PASS
        const int rows_single[3] = {0, 1, 2};
        CHECK(resolve_bm64_batch_row_masks(rows_single, 3, 3, legacy, 4, nullptr, out_ptrs, any_mask, max_words),
              "distinct legacy rows must succeed");
        CHECK(any_mask && max_words == 4 && out_ptrs[0] == m0 && out_ptrs[1] == nullptr && out_ptrs[2] == m1,
              "legacy row pointers mismatch");

        // 2. Multi-row same slot with legacy slot_tmasks[0] != nullptr and NO views -> FAIL CLOSED!
        const int rows_dup[3] = {0, 1, 0};
        CHECK(!resolve_bm64_batch_row_masks(rows_dup, 3, 3, legacy, 4, nullptr, out_ptrs, any_mask, max_words),
              "multi-row slot without Bm64BatchSlotMaskView must fail closed");

        // 3. Multi-row same slot where slot has NO mask (slot 1 == nullptr) -> PASS (unconstrained)
        const int rows_dup_unmasked[3] = {1, 2, 1};
        CHECK(resolve_bm64_batch_row_masks(rows_dup_unmasked, 3, 3, legacy, 4, nullptr, out_ptrs, any_mask, max_words),
              "multi-row unconstrained slot must succeed");
        CHECK(any_mask && max_words == 4 && out_ptrs[0] == nullptr && out_ptrs[1] == m1 && out_ptrs[2] == nullptr,
              "mixed unconstrained multi-row pointers mismatch");

        // 4. Multi-row same slot WITH Bm64BatchSlotMaskView -> exact per-occurrence pointers!
        Bm64BatchSlotMaskView views[3]{};
        views[0] = Bm64BatchSlotMaskView{m_multi, 3, 4, 4};   // 3 rows for slot 0
        views[1] = Bm64BatchSlotMaskView{nullptr, 0, 0, 0};   // unconstrained (<think>)
        views[2] = Bm64BatchSlotMaskView{m1, 1, 4, 4};        // 1 row for slot 2
        const int rows_interleaved[6] = {0, 1, 0, 2, 1, 0};
        CHECK(resolve_bm64_batch_row_masks(rows_interleaved, 6, 3, nullptr, 0, views, out_ptrs, any_mask, max_words),
              "interleaved multi-row Bm64BatchSlotMaskView must succeed");
        CHECK(any_mask && max_words == 4, "any_mask / max_words mismatch");
        CHECK(out_ptrs[0] == m_multi + 0, "slot 0 occ 0 pointer mismatch");
        CHECK(out_ptrs[1] == nullptr,     "slot 1 occ 0 must be null");
        CHECK(out_ptrs[2] == m_multi + 4, "slot 0 occ 1 pointer mismatch");
        CHECK(out_ptrs[3] == m1,          "slot 2 occ 0 pointer mismatch");
        CHECK(out_ptrs[4] == nullptr,     "slot 1 occ 1 must be null");
        CHECK(out_ptrs[5] == m_multi + 8, "slot 0 occ 2 pointer mismatch");

        // 5. Overflow: 4th occurrence for slot 0 when num_rows == 3 -> FAIL CLOSED!
        const int rows_overflow[4] = {0, 0, 0, 0};
        CHECK(!resolve_bm64_batch_row_masks(rows_overflow, 4, 3, nullptr, 0, views, out_ptrs, any_mask, max_words),
              "occ >= num_rows must fail closed");
    }
    return true;
}

}  // namespace

int main() {
    bool ok = true;
    ok = test_1_env_defaults_and_parsing() && ok;
    ok = test_2_planar_q6k_geometry_and_abi() && ok;
    ok = test_3_planar_q6k_pack_unpack_roundtrip() && ok;
    ok = test_4_outward_enclosure_soundness() && ok;
    ok = test_5_flash_sampling_trap1_and_batch_mask_views() && ok;
    if (ok && g_failures == 0) {
        std::printf("agx_split_head_planar_unit_test: ALL 5 SUITES PASSED\n");
        return 0;
    }
    std::fprintf(stderr, "agx_split_head_planar_unit_test: FAILED (%d failures)\n", g_failures);
    return 1;
}
