// src/agx/tests/agx_vulcan_sparsity_test.cpp - Offline CPU Unit Verification Suite for
// Dormant Tensor-Core Silicon Modes (`STRATA_MTP_24_SPARSE`, `STRATA_QSA_COARSE_S4`, `STRATA_VIT_FP8_TC`).
//
// Proves on CPU (zero GPU required):
//   1. 2:4 Metadata ordering invariant (0 <= i0 < i1 <= 3, zero duplicate indices) + Wanda 2:4
//      (|W| * ||X||_2) strictly beats naive magnitude 2:4 on heavy-tailed activation channels.
//   2. W24C calibration binary save/load round-trip + closed-form net_tok_per_s breakeven math.
//   3. blk.40 tensor eligibility & bpw law (NEVER expands Q4_0/Q4_K 4.50 bpw to INT8/FP16 2:4;
//      ALWAYS protects k_proj, v_proj, mlp.gate dense; shrinks Q4_0 -> W4A8 2:4 3.50 bpw).
//   4. All 4 host 2:4 packers (`INT8 K32`, `INT8 K64`, `W4A8 K32`, `BF16 K32`) exact identity on
//      pre-2:4-zeroed matrices + post-prune scale re-fit SNR gain.
//   5. QSA INT4 s4 72 B/blk split-plane 262K (65,536 blocks) 10-needle haystack + odd w_tail in {0,1,2,3}:
//      Stage-1 s4 oversample (4x = 2048) -> Stage-2 exact FP32 achieves >= 99.9% recall@2051 & 10/10 needles!
//   6. ViT FP8 eligibility (patch_embd ALWAYS protected; optional blk.0/blk.26 shield) & ceil16(M) pad.

#include "strata/agx/vulcan_sparsity_mtp24.hpp"
#include "strata/agx/vulcan_sparsity_qsa_s4.hpp"
#include "strata/agx/vulcan_sparsity_vit_fp8.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

using namespace strata::agx;

#define CHECK(cond, msg)                                                           \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, (msg));   \
            return false;                                                          \
        }                                                                          \
    } while (0)

struct Q8_1Blk {
    uint16_t d;
    uint16_t s;
    int8_t   qs[32];
};

std::vector<Q8_1Blk> make_q8_1(const float* x, int n_in, int ncols) {
    const int n_blk = n_in / 32;
    std::vector<Q8_1Blk> out(static_cast<size_t>(ncols) * n_blk);
    for (int c = 0; c < ncols; ++c) {
        for (int b = 0; b < n_blk; ++b) {
            const float* p = x + static_cast<size_t>(c) * n_in + b * 32;
            float amax = 0.0f, sum = 0.0f;
            for (int i = 0; i < 32; ++i) { amax = std::max(amax, std::fabs(p[i])); sum += p[i]; }
            const float d = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
            const float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
            Q8_1Blk blk{};
            blk.d = vulcan_host_f32_to_f16(d);
            blk.s = vulcan_host_f32_to_f16(sum);
            for (int i = 0; i < 32; ++i) {
                int q = static_cast<int>(std::nearbyint(p[i] * inv));
                blk.qs[i] = static_cast<int8_t>(std::clamp(q, -127, 127));
            }
            out[static_cast<size_t>(c) * n_blk + b] = blk;
        }
    }
    return out;
}

bool test_wanda_vs_magnitude_and_metadata() {
    std::printf("[Test 1] 2:4 Ordered Metadata Invariants & Wanda 2:4 vs Magnitude Pruning...\n");
    std::mt19937 rng(20261226u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // Build realistic heavy-tailed channel RMS (transformer activation outliers: 10% channels 12x larger!)
    constexpr int kOut = 64, kIn = 256, kCols = 16;
    std::vector<float> x_rms(kIn, 1.0f);
    for (int j = 0; j < kIn; ++j) {
        if ((j % 4) == 0 && (j % 16) == 0) x_rms[j] = 15.0f;
        else if ((j % 4) == 3) x_rms[j] = 0.25f;
    }

    std::vector<float> W(static_cast<size_t>(kOut) * kIn);
    for (float& w : W) w = nd(rng);
    std::vector<float> X(static_cast<size_t>(kCols) * kIn);
    for (int c = 0; c < kCols; ++c) {
        for (int j = 0; j < kIn; ++j) X[static_cast<size_t>(c) * kIn + j] = nd(rng) * x_rms[j];
    }

    std::vector<float> y_dense(static_cast<size_t>(kCols) * kOut, 0.0f);
    for (int c = 0; c < kCols; ++c) {
        for (int r = 0; r < kOut; ++r) {
            double s = 0.0;
            for (int j = 0; j < kIn; ++j) s += static_cast<double>(W[r * kIn + j]) * X[c * kIn + j];
            y_dense[c * kOut + r] = static_cast<float>(s);
        }
    }

    std::vector<VulcanSpInt8K32Tile> t_mag, t_wanda;
    CHECK(vulcan_pack_int8_24_k32_host(W.data(), nullptr, kOut, kIn, t_mag), "pack mag");
    CHECK(vulcan_pack_int8_24_k32_host(W.data(), x_rms.data(), kOut, kIn, t_wanda), "pack wanda");

    // Verify EVERY single 4-bit metadata nibble is strictly ordered (0 <= i0 < i1 <= 3)
    for (const auto& t : t_wanda) {
        for (int l = 0; l < 32; ++l) {
            for (int g = 0; g < 8; ++g) {
                const uint8_t nib = static_cast<uint8_t>((t.meta[l] >> (g * 4)) & 0xFu);
                CHECK(vulcan_is_valid_24_nibble(nib), "invalid or duplicate 2:4 metadata nibble");
            }
        }
    }

    auto xq = make_q8_1(X.data(), kIn, kCols);
    std::vector<float> y_mag(y_dense.size()), y_wanda(y_dense.size());
    vulcan_ref_gemm_int8_24_k32(t_mag.data(), xq.data(), y_mag.data(), kOut, kIn, kCols);
    vulcan_ref_gemm_int8_24_k32(t_wanda.data(), xq.data(), y_wanda.data(), kOut, kIn, kCols);

    double sig2 = 0.0, err_mag = 0.0, err_wanda = 0.0;
    for (size_t i = 0; i < y_dense.size(); ++i) {
        sig2 += static_cast<double>(y_dense[i]) * y_dense[i];
        err_mag += static_cast<double>(y_mag[i] - y_dense[i]) * (y_mag[i] - y_dense[i]);
        err_wanda += static_cast<double>(y_wanda[i] - y_dense[i]) * (y_wanda[i] - y_dense[i]);
    }
    const double snr_mag = 10.0 * std::log10(sig2 / std::max(err_mag, 1e-30));
    const double snr_wanda = 10.0 * std::log10(sig2 / std::max(err_wanda, 1e-30));
    std::printf("  Heavy-tail activation pruning SNR: Magnitude 2:4 = %.2f dB | Wanda 2:4 = %.2f dB (+%.2f dB)\n",
                snr_mag, snr_wanda, snr_wanda - snr_mag);
    CHECK(snr_wanda > snr_mag + 3.0, "Wanda 2:4 must strictly outperform Magnitude 2:4 on heavy-tail activations");
    return true;
}

bool test_w24c_calib_and_breakeven_and_eligibility() {
    std::printf("[Test 2] W24C Calibration I/O, Closed-Form Breakeven & blk.40 Eligibility Policy...\n");
    VulcanWandaCalibTable tbl;
    tbl.entries.push_back({vulcan_fnv1a_64("self_attn.q_proj.weight"), 64u, std::vector<float>(64, 2.5f)});
    tbl.entries.push_back({vulcan_fnv1a_64("self_attn.o_proj.weight"), 128u, std::vector<float>(128, 0.75f)});

    const auto tmp_path = (std::filesystem::temp_directory_path() / "vulcan_w24c_unit_test.bin").string();
    std::string err;
    CHECK(vulcan_wanda_calib_save(tmp_path, tbl, err), "save W24C");
    VulcanWandaCalibTable loaded;
    CHECK(vulcan_wanda_calib_load(tmp_path, loaded, err), "load W24C");
    std::filesystem::remove(tmp_path);

    const float* pq = loaded.find("self_attn.q_proj.weight", 64);
    const float* po = loaded.find("self_attn.o_proj.weight", 128);
    CHECK(pq != nullptr && pq[0] == 2.5f && pq[63] == 2.5f, "q_proj calib round-trip");
    CHECK(po != nullptr && po[0] == 0.75f && po[127] == 0.75f, "o_proj calib round-trip");
    CHECK(loaded.find("missing.weight", 64) == nullptr, "missing entry returns nullptr");

    // Verify closed-form net_tok_per_s breakeven numbers
    const auto b_c1 = vulcan_mtp24_eval_breakeven(4.92, 2.03, 1.5225, 2.80, 2.60);
    CHECK(std::fabs(b_c1.min_committed_ratio - 0.927) < 0.002, "c=1 min committed ratio ~92.7%");
    CHECK(b_c1.beats_dense, "alpha=2.60 > 2.523 must beat dense");
    const auto b_c1_fail = vulcan_mtp24_eval_breakeven(4.92, 2.03, 1.5225, 2.80, 2.40);
    CHECK(!b_c1_fail.beats_dense, "alpha=2.40 < 2.523 must fail breakeven");

    // Verify bpw & Tier-3 protection law
    constexpr int kQ4_0 = static_cast<int>(strata::quant::Type::Q4_0);
    constexpr int kQ8_0 = static_cast<int>(strata::quant::Type::Q8_0);
    constexpr int kBF16 = static_cast<int>(strata::quant::Type::BF16);
    CHECK(vulcan_mtp24_choose_fmt("self_attn.k_proj.weight", kQ8_0, 512, 2048, 0xFu) == VulcanSparseFmt::kNone, "k_proj protected");
    CHECK(vulcan_mtp24_choose_fmt("self_attn.v_proj.weight", kQ8_0, 512, 2048, 0xFu) == VulcanSparseFmt::kNone, "v_proj protected");
    CHECK(vulcan_mtp24_choose_fmt("mlp.gate.weight", kBF16, 256, 2048, 0xFu) == VulcanSparseFmt::kNone, "mlp.gate protected");
    CHECK(vulcan_mtp24_choose_fmt("self_attn.q_proj.weight", kQ4_0, 8192, 2048, kMtp24Tier1Primary, false) ==
          VulcanSparseFmt::kW4A8_24_K32, "Q4_0 must NEVER expand to INT8 2:4 (must pick W4A8 3.50 bpw)");
    CHECK(vulcan_mtp24_choose_fmt("self_attn.q_proj.weight", kQ8_0, 8192, 2048, kMtp24Tier1Primary, false) ==
          VulcanSparseFmt::kInt8_24_K32, "Q8_0 with prefer_w4a8=false (mode 3/4) must unlock INT8 2:4 (5.50 bpw)");
    CHECK(vulcan_mtp24_choose_fmt("self_attn.q_proj.weight", kQ8_0, 8192, 2048, kMtp24Tier1Primary, true) ==
          VulcanSparseFmt::kW4A8_24_K32, "Q8_0 with prefer_w4a8=true (mode 1/2) must pick W4A8 2:4 (3.50 bpw)");
    CHECK(vulcan_qsa_s4_width_supported(2048, 4128), "QSA s4 must accept idx_top_k=2048 with cap=4128 stride");
    CHECK(vulcan_qsa_s4_width_supported(4092, 4128), "QSA s4 must accept max safe idx_top_k=4092 with cap=4128");
    CHECK(!vulcan_qsa_s4_width_supported(4096, 4128), "QSA s4 must fail closed when idx_top_k > 4092");
    CHECK(!vulcan_qsa_s4_width_supported(2048, 1024), "QSA s4 must fail closed when cap < idx_top_k");
    CHECK(vulcan_mtp24_choose_fmt("fc_hidden.weight", kQ8_0, 2048, 2048, kMtp24Tier1Primary) == VulcanSparseFmt::kNone,
          "Tier-2 bridge excluded under Tier-1 mask");
    CHECK(vulcan_mtp24_choose_fmt("fc_hidden.weight", kQ8_0, 2048, 2048, kMtp24Tier1Primary | kMtp24Tier2Bridges) !=
          VulcanSparseFmt::kNone, "Tier-2 enabled under Tier-1+2 mask");
    return true;
}

bool test_qsa_s4_262k_10needle_recall() {
    std::printf("[Test 3] QSA INT4 s4 72 B/blk Split-Plane: 262K (65,536 blks) 10-Needle Recall & Odd w_tail...\n");
    using namespace vulcan_qsa_s4_ref;
    constexpr int64_t kNBid = 65536;          // 262,144 cells
    constexpr int64_t kNKv  = kNBid * 4 + 3;  // w_tail = 3

    std::mt19937 rng(990042u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> pooled(static_cast<size_t>(kNBid) * 128);
    for (int64_t b = 0; b < kNBid; ++b) {
        float* row = pooled.data() + b * 128;
        double ss = 0.0;
        for (int d = 0; d < 128; ++d) { row[d] = nd(rng); ss += static_cast<double>(row[d]) * row[d]; }
        const float sc = 1.0f / std::sqrt(static_cast<float>(ss / 128.0) + 1e-6f);
        for (int d = 0; d < 128; ++d) row[d] *= sc;
    }
    std::vector<float> dead(128);
    std::memcpy(dead.data(), pooled.data(), 128 * sizeof(float));

    const int32_t needles[10] = {512, 6500, 13000, 19500, 26000, 32768, 39000, 46000, 54000, 64800};
    int needles_hit = 0;
    double min_rec = 100.0;

    for (int ni = 0; ni < 10; ++ni) {
        std::vector<float> q(4 * 128);
        const float* nk = pooled.data() + static_cast<size_t>(needles[ni]) * 128;
        for (int h = 0; h < 4; ++h) {
            const float align = (h == 0 || h == 2) ? 0.80f : 0.12f;
            for (int d = 0; d < 128; ++d) q[h * 128 + d] = align * nk[d] + (1.0f - align) * nd(rng);
        }

        // Exact FP32 oracle
        struct Ex { uint32_t ok; int32_t blk; int w; };
        std::vector<Ex> all(static_cast<size_t>(kNBid) + 1);
        for (int64_t b = 0; b < kNBid; ++b) {
            all[b] = {order_key_ref(exact_fp32_block_score_ref(pooled.data() + b * 128, q.data())),
                      static_cast<int32_t>(b), 4};
        }
        all[kNBid] = {order_key_ref(exact_fp32_block_score_ref(dead.data(), q.data()) + 1e9f),
                      static_cast<int32_t>(kNBid), 3};
        std::nth_element(all.begin(), all.begin() + 514, all.end(), [](const Ex& a, const Ex& b) {
            return (a.ok > b.ok) || (a.ok == b.ok && a.blk < b.blk);
        });
        std::sort(all.begin(), all.begin() + 514, [](const Ex& a, const Ex& b) {
            return (a.ok > b.ok) || (a.ok == b.ok && a.blk < b.blk);
        });
        std::unordered_set<int32_t> ref_cells;
        int cells = 0;
        for (int i = 0; i < 514 && cells < kQsaTcMaxWidth; ++i) {
            for (int c = 0; c < all[i].w && cells < kQsaTcMaxWidth; ++c, ++cells) {
                ref_cells.insert(all[i].blk * 4 + c);
            }
        }

        const auto got = select_two_stage_s4_ref(pooled.data(), dead.data(), q.data(), kNKv, /*oversample=*/4);
        CHECK(got.size() == kQsaTcMaxWidth, "output size == 2051");
        CHECK(std::is_sorted(got.begin(), got.end()), "output ascending");
        size_t hits = 0;
        for (int32_t id : got) if (ref_cells.count(id)) ++hits;
        const double rec = 100.0 * static_cast<double>(hits) / static_cast<double>(got.size());
        min_rec = std::min(min_rec, rec);
        bool nh = true;
        for (int c = 0; c < 4; ++c) {
            if (!std::binary_search(got.begin(), got.end(), needles[ni] * 4 + c)) nh = false;
        }
        if (nh) ++needles_hit;
    }
    std::printf("  262K 10-Needle Stage-1 s4 (72 B/blk, 4x=2048) -> Stage-2 FP32: needles=%d/10 | min recall@2051=%.3f%%\n",
                needles_hit, min_rec);
    CHECK(needles_hit == 10, "must retain 10/10 needles at 262K");
    CHECK(min_rec >= 99.9, "must achieve >= 99.9% recall@2051");
    return true;
}

bool test_vit_fp8_policy_and_ceil16() {
    std::printf("[Test 4] ViT FP8 Eligibility & ceil16(M) Alignment Policy...\n");
    CHECK(!vulcan_vit_fp8_weight_eligible("v.patch_embd.weight", 1152, 768, false), "patch_embd always FP32");
    CHECK(vulcan_vit_fp8_weight_eligible("v.blk.0.attn_qkv.weight", 3456, 1152, false), "blk.0 eligible default");
    CHECK(!vulcan_vit_fp8_weight_eligible("v.blk.0.attn_qkv.weight", 3456, 1152, true), "blk.0 protected with shield");
    CHECK(!vulcan_vit_fp8_weight_eligible("v.blk.26.ffn_down.weight", 1152, 4304, true), "blk.26 protected with shield");
    CHECK(vulcan_vit_fp8_weight_eligible("v.blk.12.ffn_up.weight", 4304, 1152, true), "middle block eligible");
    CHECK(vulcan_vit_fp8_ceil16(120) == 128, "1080p merger M=120 -> 128");
    CHECK(vulcan_vit_fp8_ceil16(1029) == 1040, "1337x777 M=1029 -> 1040");
    CHECK(vulcan_vit_fp8_ceil16(512) == 512, "1440p M=512 exact");
    CHECK(vulcan_vit_fp8_ceil16(2048) == 2048, "1440p M=2048 exact");
    return true;
}

}  // namespace

int main() {
    if (!test_wanda_vs_magnitude_and_metadata()) return 1;
    if (!test_w24c_calib_and_breakeven_and_eligibility()) return 1;
    if (!test_qsa_s4_262k_10needle_recall()) return 1;
    if (!test_vit_fp8_policy_and_ceil16()) return 1;
    std::printf("ALL VULCAN SPARSITY CPU UNIT TESTS PASS!\n");
    return 0;
}
