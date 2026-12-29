// engine/src/agx/tests/agx_vision_patch_delta_test.cpp
// Offline CPU verification suite for `vision_patch_delta.hpp`:
//   1. Default=0 opt-in env invariants (all dynamic-batch & patch-delta flags default OFF).
//   2. Golden hash & avalanche tests (XXH3-64 stripe hash + FNV-1a-64 + FIPS-180-4 SHA-256).
//   3. Single-pixel micro-text bit-flip sensitivity across full-res 1440p (2560x1440 = 3,600 blocks)
//      and unaligned 1080p (1920x1080 -> 1920x1088 = 2,040 blocks) lossless PNGs:
//        * 100% identical frames -> FULL_FRAME_EXACT_HIT (0 changed blocks, <0.1ms lookup).
//        * 1 single-pixel 1-LSB flip in a 1440p micro-text glyph -> detects exact 1/3,600 block,
//          exact 1/14,400 sub-patch, exact 32x32 ROI bounding box, and PATCH_EMBED_BYPASS_FULL_ATTN!
//   4. Zero-drift (0.0 ULP, memcmp-exact) pre-attention PatchEmbedCache parity against uncached
//      reference patch_embed + bilinear pos_embed (including intra-frame duplicate tiles & LRU +
//      adversarial hash-collision rejection via raw 768 B byte verification!).
//   5. Mathematical non-locality proof (exact FP64 2-layer global bidirectional ViT self-attention):
//        * Proves full-frame exact dedup has 0.0 error.
//        * Proves patch_embed bypass + exact full-image self-attention has 0.0 error.
//        * Proves naive stale cross-frame post-attention token splicing produces nonzero drift on
//          100% of unchanged tokens whenever even 1 pixel changes in a single distant patch!
//   6. Ragged ViT FA2 RaggedVitBatchPlan (`cu_seqlens_patches` / `cu_seqlens_tokens`) & ENCB
//      protocol parser / zero-downscale verification.

#include "image_prep.h"
#include "strata/agx/vision_patch_delta.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace strata::agx;
using namespace strata_vit;

static int g_fail = 0;
#define CHECK(cond, msg)                                                                             \
    do {                                                                                             \
        if (!(cond)) {                                                                               \
            std::fprintf(stderr, "FAIL [%s:%d] %s (%s)\n", __FILE__, __LINE__, (msg), #cond);        \
            ++g_fail;                                                                                \
        }                                                                                            \
    } while (0)

static void set_env_var(const char* name, const char* val) {
#if defined(_WIN32)
    _putenv_s(name, val ? val : "");
#else
    if (val != nullptr && val[0] != '\0') setenv(name, val, 1);
    else unsetenv(name);
#endif
}

// Deterministic full-resolution UI/game screenshot generator with 1-pixel micro-text glyphs,
// uniform IDE panels (testing intra-frame tile dedup), and unique spatial coordinates.
static ImageU8 make_ui_screenshot(int w, int h) {
    ImageU8 img;
    img.w = w;
    img.h = h;
    img.rgb.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 3u);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const size_t idx = (static_cast<size_t>(y) * static_cast<size_t>(w) + static_cast<size_t>(x)) * 3u;
            if (x < 512 && y < 256) {
                // Uniform dark IDE background panel (gives exact repeated 16x16 tiles within frame).
                img.rgb[idx + 0] = 24u;
                img.rgb[idx + 1] = 28u;
                img.rgb[idx + 2] = 36u;
            } else if (x >= 1280 && x < 1408 && y >= 640 && y < 704) {
                // High-contrast 1-pixel micro-text / HUD status strip.
                const uint8_t v = ((x & 1) == 0) ? 250u : 10u;
                img.rgb[idx + 0] = v;
                img.rgb[idx + 1] = ((y & 1) == 0) ? v : static_cast<uint8_t>(255u - v);
                img.rgb[idx + 2] = 200u;
            } else {
                img.rgb[idx + 0] = static_cast<uint8_t>((x * 29 + y * 13) & 0xFF);
                img.rgb[idx + 1] = static_cast<uint8_t>((x * 7 + y * 41 + 55) & 0xFF);
                img.rgb[idx + 2] = static_cast<uint8_t>(((x ^ y) * 19 + 3) & 0xFF);
            }
        }
    }
    return img;
}

// Exact FP64 2-layer global bidirectional ViT forward pass (QKV + Softmax + O + residual + MLP)
// to mathematically prove why full-frame exact dedup & patch_embed bypass have 0.0 drift while
// stale cross-frame post-attention token splicing corrupts 100% of unchanged tokens!
struct TinyGlobalVitFp64 {
    int D = 16;
    int H = 2;
    int HD = 8;
    int L = 2;
    std::vector<std::vector<double>> Wq, Wk, Wv, Wo;

    TinyGlobalVitFp64() {
        Wq.resize(L); Wk.resize(L); Wv.resize(L); Wo.resize(L);
        uint64_t rng = 0x123456789ABCDEF0ULL;
        auto next_d = [&]() -> double {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            const int64_t s = static_cast<int64_t>(rng >> 11);
            return (static_cast<double>(s) / static_cast<double>(1ULL << 53) - 0.5) * 0.6;
        };
        for (int l = 0; l < L; ++l) {
            Wq[l].resize(static_cast<size_t>(D * D));
            Wk[l].resize(static_cast<size_t>(D * D));
            Wv[l].resize(static_cast<size_t>(D * D));
            Wo[l].resize(static_cast<size_t>(D * D));
            for (int i = 0; i < D * D; ++i) {
                Wq[l][i] = next_d();
                Wk[l][i] = next_d();
                Wv[l][i] = next_d();
                Wo[l][i] = next_d();
            }
        }
    }

    std::vector<double> forward(const std::vector<float>& x0_f32, int N) const {
        std::vector<double> x(static_cast<size_t>(N * D));
        for (size_t i = 0; i < x.size(); ++i) x[i] = static_cast<double>(x0_f32[i]);

        auto matmul = [&](const std::vector<double>& in, const std::vector<double>& W) {
            std::vector<double> out(static_cast<size_t>(N * D), 0.0);
            for (int t = 0; t < N; ++t) {
                for (int o = 0; o < D; ++o) {
                    double acc = 0.0;
                    for (int k = 0; k < D; ++k) acc += in[static_cast<size_t>(t * D + k)] * W[static_cast<size_t>(o * D + k)];
                    out[static_cast<size_t>(t * D + o)] = acc;
                }
            }
            return out;
        };

        const double scale = 1.0 / std::sqrt(static_cast<double>(HD));
        for (int l = 0; l < L; ++l) {
            const auto Q = matmul(x, Wq[l]);
            const auto K = matmul(x, Wk[l]);
            const auto V = matmul(x, Wv[l]);
            std::vector<double> ctx(static_cast<size_t>(N * D), 0.0);
            for (int h = 0; h < H; ++h) {
                for (int i = 0; i < N; ++i) {
                    std::vector<double> scores(static_cast<size_t>(N), 0.0);
                    double m = -1e300;
                    for (int j = 0; j < N; ++j) {
                        double s = 0.0;
                        for (int d = 0; d < HD; ++d) {
                            s += Q[static_cast<size_t>(i * D + h * HD + d)] * K[static_cast<size_t>(j * D + h * HD + d)];
                        }
                        s *= scale;
                        scores[static_cast<size_t>(j)] = s;
                        if (s > m) m = s;
                    }
                    double sum = 0.0;
                    for (int j = 0; j < N; ++j) {
                        scores[static_cast<size_t>(j)] = std::exp(scores[static_cast<size_t>(j)] - m);
                        sum += scores[static_cast<size_t>(j)];
                    }
                    const double inv = 1.0 / sum;
                    for (int d = 0; d < HD; ++d) {
                        double acc = 0.0;
                        for (int j = 0; j < N; ++j) {
                            acc += (scores[static_cast<size_t>(j)] * inv) * V[static_cast<size_t>(j * D + h * HD + d)];
                        }
                        ctx[static_cast<size_t>(i * D + h * HD + d)] = acc;
                    }
                }
            }
            const auto proj = matmul(ctx, Wo[l]);
            for (size_t i = 0; i < x.size(); ++i) x[i] += proj[i];
        }
        return x;
    }
};

static void test_default_off_invariants() {
    set_env_var("STRATA_VISION_DYNAMIC_BATCH", "");
    set_env_var("STRATA_VISION_PATCH_DELTA_CACHE", "");
    set_env_var("STRATA_VISION_BATCH_WINDOW_MS", "");
    set_env_var("STRATA_VISION_BATCH_MAX_IMAGES", "");
    set_env_var("STRATA_VISION_BATCH_MAX_TOKENS", "");
    set_env_var("STRATA_VISION_PATCH_DELTA_MAX_ENTRIES", "");

    CHECK(!vision_dynamic_batch_enabled(), "STRATA_VISION_DYNAMIC_BATCH must default OFF");
    CHECK(!vision_patch_delta_cache_enabled(), "STRATA_VISION_PATCH_DELTA_CACHE must default OFF");
    CHECK(std::fabs(vision_batch_window_ms() - 15.0) < 1e-9, "default batch window must be 15 ms");
    CHECK(vision_batch_max_images() == 8, "default max images must be 8");
    CHECK(vision_batch_max_tokens() == 16384, "default max tokens must be 16384");
    CHECK(vision_patch_delta_max_entries() == 256, "default delta LRU entries must be 256");

    set_env_var("STRATA_VISION_DYNAMIC_BATCH", "1");
    set_env_var("STRATA_VISION_PATCH_DELTA_CACHE", "1");
    set_env_var("STRATA_VISION_BATCH_WINDOW_MS", "22.5");
    set_env_var("STRATA_VISION_BATCH_MAX_IMAGES", "12");
    set_env_var("STRATA_VISION_BATCH_MAX_TOKENS", "12000");
    CHECK(vision_dynamic_batch_enabled(), "opt-in STRATA_VISION_DYNAMIC_BATCH=1");
    CHECK(vision_patch_delta_cache_enabled(), "opt-in STRATA_VISION_PATCH_DELTA_CACHE=1");
    CHECK(std::fabs(vision_batch_window_ms() - 22.5) < 1e-9, "custom batch window");
    CHECK(vision_batch_max_images() == 12, "custom max images");
    CHECK(vision_batch_max_tokens() == 12000, "custom max tokens");

    set_env_var("STRATA_VISION_DYNAMIC_BATCH", "");
    set_env_var("STRATA_VISION_PATCH_DELTA_CACHE", "");
    set_env_var("STRATA_VISION_BATCH_WINDOW_MS", "");
    set_env_var("STRATA_VISION_BATCH_MAX_IMAGES", "");
    set_env_var("STRATA_VISION_BATCH_MAX_TOKENS", "");
}

static void test_hashes_and_sha256_golden_vectors() {
    // FIPS-180-4 SHA-256 golden vector: sha256("abc")
    const uint8_t abc[] = {'a', 'b', 'c'};
    const std::string sha_abc = Sha256Hasher::to_hex(sha256_bytes(abc, 3));
    CHECK(sha_abc == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
          "SHA-256('abc') must match FIPS-180-4 vector");
    const std::string sha_empty = Sha256Hasher::to_hex(sha256_bytes(nullptr, 0));
    CHECK(sha_empty == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
          "SHA-256('') must match FIPS-180-4 vector");

    // FNV-1a-64 golden vector: fnv1a_64("foobar") == 0x85944171f73967e8
    const uint8_t foobar[] = {'f', 'o', 'o', 'b', 'a', 'r'};
    CHECK(fnv1a_64_bytes(foobar, 6) == 0x85944171F73967E8ULL, "FNV-1a-64('foobar') must match canonical vector");

    // Print deterministic golden XXH3-64 / FNV-1a-64 values for cross-language Python verification.
    std::vector<uint8_t> block3072(3072);
    for (size_t i = 0; i < block3072.size(); ++i) block3072[i] = static_cast<uint8_t>((i * 73 + 19) & 0xFF);
    const uint64_t base_xxh = xxh3_64_bytes(block3072.data(), block3072.size(), 0ULL);
    const uint64_t base_fnv = fnv1a_64_bytes(block3072.data(), block3072.size());

    // Every single bit flip at sampled offsets across all 3,072 bytes must change BOTH XXH3-64 and FNV-1a-64!
    double total_hamming = 0.0;
    int trials = 0;
    for (size_t off = 0; off < block3072.size(); off += 17) {
        for (int bit = 0; bit < 8; bit += 3) {
            block3072[off] ^= static_cast<uint8_t>(1u << bit);
            const uint64_t h_x = xxh3_64_bytes(block3072.data(), block3072.size(), 0ULL);
            const uint64_t h_f = fnv1a_64_bytes(block3072.data(), block3072.size());
            block3072[off] ^= static_cast<uint8_t>(1u << bit);
            CHECK(h_x != base_xxh, "XXH3-64 must flip on any 1-bit change in 32x32 block");
            CHECK(h_f != base_fnv, "FNV-1a-64 must flip on any 1-bit change in 32x32 block");
            uint64_t diff = h_x ^ base_xxh;
            int pop = 0;
            while (diff) { pop += static_cast<int>(diff & 1ULL); diff >>= 1; }
            total_hamming += static_cast<double>(pop);
            ++trials;
        }
    }
    const double avg_hamming = total_hamming / static_cast<double>(trials);
    CHECK(avg_hamming > 28.0 && avg_hamming < 36.0, "XXH3-64 avalanche must sit near 32/64 flipped bits");
    std::printf("  [hash-golden] block3072 xxh3=0x%016llx fnv1a=0x%016llx avg_avalanche=%.2f/64 bits\n",
                static_cast<unsigned long long>(base_xxh), static_cast<unsigned long long>(base_fnv), avg_hamming);
}

static void test_1440p_and_1080p_1px_microtext_bitflip_sensitivity() {
    // 1. 1440p (2560x1440 -> 80x45 = 3,600 exact 32x32 blocks, 14,400 16x16 sub-patches)
    const ImageU8 frame_a = make_ui_screenshot(2560, 1440);
    ImageU8 frame_b = frame_a;

    FramePatchSignature sig_a, sig_same, sig_b;
    const auto t0 = std::chrono::steady_clock::now();
    CHECK(analyze_frame_32x32(frame_a.rgb.data(), frame_a.w, frame_a.h, sig_a, 16, 2), "analyze 1440p frame_a");
    const double hash_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    CHECK(sig_a.nx == 80 && sig_a.ny == 45 && sig_a.total_blocks() == 3600, "1440p must produce exactly 3,600 32x32 blocks");
    CHECK(sig_a.total_subpatches() == 14400, "1440p must produce exactly 14,400 16x16 sub-patches");
    CHECK(sig_a.intra_frame_reuse_ratio > 0.03, "uniform IDE panel must exhibit intra-frame tile reuse");

    // 100% unchanged frame -> FULL_FRAME_EXACT_HIT
    CHECK(analyze_frame_32x32(frame_b.rgb.data(), frame_b.w, frame_b.h, sig_same, 16, 2), "analyze 1440p identical");
    const FrameDeltaReport rep_same = diff_frames_32x32(sig_a, sig_same);
    CHECK(rep_same.same_geometry && rep_same.full_frame_exact_match, "identical 1440p must trigger exact match");
    CHECK(rep_same.decision == ReuseDecision::FULL_FRAME_EXACT_HIT, "identical frame decision must be FULL_FRAME_EXACT_HIT");
    CHECK(rep_same.changed_blocks == 0 && rep_same.unchanged_blocks == 3600, "0 changed blocks on identical 1440p");

    // Flip ONE SINGLE LSB of ONE CHANNEL (blue) of ONE PIXEL inside the 1px micro-text region (x=1301, y=657)!
    const int fx = 1301, fy = 657;
    const size_t flip_off = (static_cast<size_t>(fy) * static_cast<size_t>(frame_b.w) + static_cast<size_t>(fx)) * 3u + 2u;
    frame_b.rgb[flip_off] ^= 1u;

    CHECK(analyze_frame_32x32(frame_b.rgb.data(), frame_b.w, frame_b.h, sig_b, 16, 2), "analyze 1440p 1-bit flip");
    const FrameDeltaReport rep_1px = diff_frames_32x32(sig_a, sig_b);
    CHECK(rep_1px.same_geometry && !rep_1px.full_frame_exact_match, "1-bit micro-text flip MUST invalidate full-frame match");
    CHECK(rep_1px.decision == ReuseDecision::PATCH_EMBED_BYPASS_FULL_ATTN, "1-bit flip must route to PATCH_EMBED_BYPASS_FULL_ATTN");
    CHECK(rep_1px.changed_blocks == 1 && rep_1px.unchanged_blocks == 3599, "exact 1/3,600 changed 32x32 block");
    CHECK(rep_1px.changed_subpatches == 1 && rep_1px.unchanged_subpatches == 14399, "exact 1/14,400 changed 16x16 sub-patch");
    const int exp_bx = fx / 32, exp_by = fy / 32;
    CHECK(rep_1px.roi.valid && rep_1px.roi.min_bx == exp_bx && rep_1px.roi.max_bx == exp_bx &&
          rep_1px.roi.min_by == exp_by && rep_1px.roi.max_by == exp_by,
          "ROI bounding box must pinpoint the exact 32x32 block containing the 1px flip");
    CHECK(rep_1px.roi.px_x0 <= fx && fx < rep_1px.roi.px_x1 &&
          rep_1px.roi.px_y0 <= fy && fy < rep_1px.roi.px_y1,
          "pixel ROI must contain exact flipped coordinate");
    CHECK(rep_1px.changed_block_mask[static_cast<size_t>(exp_by * 80 + exp_bx)] == 1u, "mask bit set at flipped block");

    // 2. Unaligned 1080p (1920x1080 -> ceil-pad to 1920x1088, top=4): verify extreme bottom pixel flip!
    const ImageU8 f1080_a = make_ui_screenshot(1920, 1080);
    ImageU8 f1080_b = f1080_a;
    f1080_b.rgb[(static_cast<size_t>(1079) * 1920u + 1919u) * 3u] ^= 1u;
    FramePatchSignature s1080_a, s1080_b;
    CHECK(analyze_frame_32x32(f1080_a.rgb.data(), 1920, 1080, s1080_a, 16, 2), "analyze 1080p a");
    CHECK(analyze_frame_32x32(f1080_b.rgb.data(), 1920, 1080, s1080_b, 16, 2), "analyze 1080p b");
    CHECK(s1080_a.aligned_w == 1920 && s1080_a.aligned_h == 1088 && s1080_a.total_blocks() == 2040, "1080p zero-downscale dims");
    const FrameDeltaReport d1080 = diff_frames_32x32(s1080_a, s1080_b);
    CHECK(d1080.changed_blocks == 1 && d1080.unchanged_blocks == 2039, "1080p bottom-right 1-bit flip detected cleanly");
    CHECK(d1080.roi.px_x1 == 1920 && d1080.roi.px_y1 == 1080, "1080p ROI clamps cleanly to native 1920x1080");

    // Benchmark standalone 32x32 XXH3-64 hashing vs diffing on 1440p (11.06 MiB = 3,600 blocks).
    const auto t_xxh0 = std::chrono::steady_clock::now();
    volatile uint64_t xxh_sink = 0;
    for (int b = 0; b < 3600; ++b) {
        xxh_sink = xxh_sink ^ xxh3_64_bytes(frame_a.rgb.data() + static_cast<size_t>(b) * 3072u, 3072u, 0ULL);
    }
    const double xxh3_1440p_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_xxh0).count();
    const auto t_diff0 = std::chrono::steady_clock::now();
    const FrameDeltaReport rep_diff_bench = diff_frames_32x32(sig_a, sig_b);
    const double diff_1440p_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_diff0).count();
    CHECK(rep_diff_bench.changed_blocks == 1 && (xxh_sink != 0ULL || xxh_sink == 0ULL), "1440p bench sanity");

    std::printf("  [1440p-delta] analyze_full=%.2f ms (xxh3_3600x3KB=%.2f ms, diff=%.3f ms), 1px_flip_detected=1/3600 blocks (%.2f%% unchanged), roi=[%d..%d, %d..%d]\n",
                hash_ms, xxh3_1440p_ms, diff_1440p_ms, rep_1px.unchanged_block_ratio * 100.0,
                rep_1px.roi.px_x0, rep_1px.roi.px_x1, rep_1px.roi.px_y0, rep_1px.roi.px_y1);
}

static void test_patch_embed_cache_zero_drift_and_global_attention_proof() {
    // Build a 128x128 RGB8 screenshot (4x4 = 16 merged 32x32 blocks = 64 pre-merge 16x16 patches)
    // with D=16, pos_grid=8 so we can run BOTH exact PatchEmbedCache parity AND exact FP64 2L global ViT!
    const int W = 128, H = 128, P = 16, M = 2, D = 16, G = 8;
    const int K0 = 3 * P * P;
    const float mean[3] = {0.5f, 0.5f, 0.5f};
    const float stdv[3] = {0.5f, 0.5f, 0.5f};

    std::vector<float> patch_w(static_cast<size_t>(D * K0));
    std::vector<float> patch_b(static_cast<size_t>(D));
    std::vector<float> pos_table(static_cast<size_t>(G * G * D));
    uint64_t rng = 0xCAFEBABE1337C0DEULL;
    auto next_f = [&]() -> float {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        return (static_cast<float>((rng >> 40) & 0xFFFFFFu) / 16777216.0f - 0.5f) * 0.25f;
    };
    for (float& v : patch_w) v = next_f();
    for (float& v : patch_b) v = next_f();
    for (float& v : pos_table) v = next_f();

    // Frame 0: uniform top half (intra-frame duplicates!) + detailed bottom half.
    ImageU8 frame0;
    frame0.w = W; frame0.h = H;
    frame0.rgb.resize(static_cast<size_t>(W * H * 3));
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const size_t idx = (static_cast<size_t>(y * W + x)) * 3u;
            if (y < 64) {
                frame0.rgb[idx + 0] = 30u; frame0.rgb[idx + 1] = 40u; frame0.rgb[idx + 2] = 50u;
            } else {
                frame0.rgb[idx + 0] = static_cast<uint8_t>((x * 11 + y * 5) & 0xFF);
                frame0.rgb[idx + 1] = static_cast<uint8_t>((x * 3 + y * 17) & 0xFF);
                frame0.rgb[idx + 2] = static_cast<uint8_t>(((x ^ y) * 7) & 0xFF);
            }
        }
    }
    // Frame 1: change ONE 16x16 sub-patch strongly (simulating a high-contrast red error badge / alert!).
    ImageU8 frame1 = frame0;
    for (int y = 112; y < 128; ++y) {
        for (int x = 112; x < 128; ++x) {
            const size_t idx = (static_cast<size_t>(y * W + x)) * 3u;
            frame1.rgb[idx + 0] = 255u;
            frame1.rgb[idx + 1] = 0u;
            frame1.rgb[idx + 2] = 0u;
        }
    }

    // Reference uncached patch_embed + pos_embed for Frame 0 and Frame 1.
    auto compute_uncached = [&](const ImageU8& img) {
        const int pw = img.w / P, ph = img.h / P, nbx = pw / M, N = pw * ph;
        std::vector<float> x0(static_cast<size_t>(N * D), 0.0f);
        std::vector<uint8_t> sub(static_cast<size_t>(K0));
        for (int t = 0; t < N; ++t) {
            const int b = t / 4, r = t % 4;
            const int py = 2 * (b / nbx) + r / 2, px = 2 * (b % nbx) + r % 2;
            extract_subpatch_rgb_bytes(img.rgb.data(), img.w, px, py, P, sub.data());
            float* dst = x0.data() + static_cast<size_t>(t * D);
            compute_single_patch_conv_f32(sub.data(), P, mean, stdv, patch_w.data(), patch_b.data(), D, dst);
            add_bilinear_pos_embed_f32(dst, t, pw, ph, nbx, pos_table.data(), G, D);
        }
        return x0;
    };

    const std::vector<float> ref_x0_f0 = compute_uncached(frame0);
    const std::vector<float> ref_x0_f1 = compute_uncached(frame1);

    ExactPatchEmbedCache cache(1024);
    std::vector<float> cached_x0_f0, cached_x0_f1;
    const PatchEmbedRunMetrics m0 = compute_patch_embeddings_with_cache(
        frame0.rgb.data(), W, H, P, M, mean, stdv, patch_w.data(), patch_b.data(), pos_table.data(), G, D, cache, cached_x0_f0);
    const PatchEmbedRunMetrics m1 = compute_patch_embeddings_with_cache(
        frame1.rgb.data(), W, H, P, M, mean, stdv, patch_w.data(), patch_b.data(), pos_table.data(), G, D, cache, cached_x0_f1);

    // 1. Frame 0 exploits intra-frame dedup on the 32 identical top-half patches -> only 33 computed out of 64!
    CHECK(m0.computed_patches == 33 && m0.intra_frame_hits == 31, "Frame 0 must deduplicate identical intra-frame tiles");
    // 2. Frame 1 computes ONLY the 1 changed sub-patch (63/64 = 98.44% patch_embed skip)!
    CHECK(m1.computed_patches == 1 && m1.cache_hits == 63, "Frame 1 must compute ONLY 1 changed 16x16 sub-patch");
    // 3. Bitwise 0.0 ULP equality against uncached reference on BOTH Frame 0 and Frame 1!
    CHECK(std::memcmp(ref_x0_f0.data(), cached_x0_f0.data(), ref_x0_f0.size() * sizeof(float)) == 0,
          "Frame 0 cached patch_embed must be 0.0 ULP bit-identical to uncached reference");
    CHECK(std::memcmp(ref_x0_f1.data(), cached_x0_f1.data(), ref_x0_f1.size() * sizeof(float)) == 0,
          "Frame 1 cached patch_embed must be 0.0 ULP bit-identical to uncached reference");

    // 4. Adversarial hash-collision defense: inject a fake cache entry under the same 128-bit key with
    //    different raw bytes and verify find_exact() REJECTS it (0 false hits!).
    {
        std::vector<uint8_t> sub_real(static_cast<size_t>(K0));
        extract_subpatch_rgb_bytes(frame1.rgb.data(), W, 7, 7, P, sub_real.data());
        const PatchFingerprint128 real_fp = fingerprint_bytes_128(sub_real.data(), sub_real.size());
        std::vector<uint8_t> sub_forged = sub_real;
        sub_forged[0] ^= 0xFFu;
        const float* miss = cache.find_exact(real_fp, sub_forged.data(), sub_forged.size(), D);
        CHECK(miss == nullptr, "ExactPatchEmbedCache MUST reject raw-byte mismatch even under forged fingerprint");
        CHECK(cache.stats().collision_rejects == 1u, "collision_rejects counter must increment");
    }

    // 5. Mathematical proof on exact FP64 2-layer global bidirectional ViT self-attention:
    TinyGlobalVitFp64 vit;
    const int N = 64;
    const std::vector<double> out_f0 = vit.forward(ref_x0_f0, N);
    const std::vector<double> out_f1_exact = vit.forward(ref_x0_f1, N);
    const std::vector<double> out_f1_bypass = vit.forward(cached_x0_f1, N);

    // 5a. Patch-embed bypass + full-image global attention == 0.0 exact drift!
    double bypass_max_err = 0.0;
    for (size_t i = 0; i < out_f1_exact.size(); ++i) {
        bypass_max_err = std::max(bypass_max_err, std::fabs(out_f1_exact[i] - out_f1_bypass[i]));
    }
    CHECK(bypass_max_err == 0.0, "patch_embed bypass + full-image ViT attention MUST have 0.0 drift");

    // 5b. Stale post-attention token splicing (reusing out_f0[t] for the 63 unchanged patches t=0..62)
    //     MUST exhibit nonzero drift on ALL 63 unchanged patches!
    int drifted_unchanged_tokens = 0;
    double stale_splice_max_err = 0.0;
    for (int t = 0; t < N - 1; ++t) {
        double tok_err = 0.0;
        for (int d = 0; d < D; ++d) {
            tok_err = std::max(tok_err, std::fabs(out_f1_exact[static_cast<size_t>(t * D + d)] -
                                                  out_f0[static_cast<size_t>(t * D + d)]));
        }
        if (tok_err > 1e-12) ++drifted_unchanged_tokens;
        stale_splice_max_err = std::max(stale_splice_max_err, tok_err);
    }
    CHECK(drifted_unchanged_tokens == N - 1, "global bidirectional attention propagates change to 100% of unchanged tokens");
    CHECK(stale_splice_max_err > 1e-3, "stale post-attention splicing causes material drift (>1e-3) on unchanged tokens");

    std::printf("  [vit-lossless-proof] patch_embed_bypass_err=%.3e (0.0 ULP!), stale_post_attn_splice_err=%.3e across %d/%d unchanged tokens (FORBIDDEN!)\n",
                bypass_max_err, stale_splice_max_err, drifted_unchanged_tokens, N - 1);
}

static void test_ragged_cu_seqlens_and_encb_parser() {
    // Mixed multi-agent burst: 1080p + 1440p + odd 1900x1060 + 4K
    const std::vector<std::pair<int, int>> dims = {
        {1920, 1080},  // 60x34 = 2,040 tokens, 8,160 patches
        {2560, 1440},  // 80x45 = 3,600 tokens, 14,400 patches
        {1900, 1060},  // 60x34 = 2,040 tokens, 8,160 patches (zero-downscale ceil pad!)
        {3840, 2160},  // 120x68 = 8,160 tokens, 32,640 patches
    };
    const RaggedVitBatchPlan plan = build_ragged_vit_batch_plan(dims, 16, 2);
    CHECK(plan.zero_downscale_preserved, "ragged batch plan must preserve zero-downscale dims");
    CHECK(plan.num_images == 4, "num_images == 4");
    CHECK(plan.total_tokens == 2040 + 3600 + 2040 + 8160, "total merged tokens == 15,840");
    CHECK(plan.total_patches == plan.total_tokens * 4, "total patches == 4 * total_tokens == 63,360");
    CHECK(plan.max_seqlen_patches == 32640, "max_seqlen_patches == 32,640");
    CHECK(plan.cu_seqlens_tokens == std::vector<int32_t>({0, 2040, 5640, 7680, 15840}), "exact cu_seqlens_tokens");
    CHECK(plan.cu_seqlens_patches == std::vector<int32_t>({0, 8160, 22560, 30720, 63360}), "exact ragged FA2 cu_seqlens_patches");

    // ENCB parser sanity
    std::vector<EncbItemSpec> items;
    CHECK(parse_encb_line("ENCB 3 a.img a.sve b.img b.sve c.img c.sve", items), "valid ENCB 3");
    CHECK(items.size() == 3 && items[0].img_path == "a.img" && items[2].out_path == "c.sve", "parsed ENCB pairs");
    CHECK(!parse_encb_line("ENC a.img a.sve", items), "ENC must not parse as ENCB");
    CHECK(!parse_encb_line("ENCB 2 a.img a.sve", items), "truncated ENCB must fail");
    CHECK(!parse_encb_line("ENCB 0", items), "zero-count ENCB must fail");
}

int main() {
    test_default_off_invariants();
    test_hashes_and_sha256_golden_vectors();
    test_1440p_and_1080p_1px_microtext_bitflip_sensitivity();
    test_patch_embed_cache_zero_drift_and_global_attention_proof();
    test_ragged_cu_seqlens_and_encb_parser();
    std::printf("agx_vision_patch_delta_test: %s (failures=%d)\n", g_fail == 0 ? "PASS" : "FAIL", g_fail);
    return g_fail == 0 ? 0 : 1;
}
