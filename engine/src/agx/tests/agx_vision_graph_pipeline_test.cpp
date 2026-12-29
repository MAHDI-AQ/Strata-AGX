// engine/src/agx/tests/agx_vision_graph_pipeline_test.cpp
// Pure CPU unit tests for Fixed-Resolution ViT CUDA Graph LRU cache, ULDC RoPE frequency LUT,
// double-buffer pipeline slot planner, and zero-copy SHM / CUDA-IPC-only flag contracts.
// Zero GPU required (`CUDA_VISIBLE_DEVICES=""`).

#include "strata/agx/env.hpp"
#include "strata/agx/vision_graph_pipeline.hpp"
#include "strata/agx/vision_shm_ipc.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {

using namespace strata::agx;

int g_fail = 0;

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL [%s:%d] %s (%s)\n", __FILE__, __LINE__, (msg), #cond);      \
            ++g_fail;                                                                              \
        }                                                                                          \
    } while (0)

void set_env_str(const char* key, const char* val) {
#if defined(_WIN32)
    _putenv_s(key, val ? val : "");
#else
    if (val == nullptr || val[0] == '\0') unsetenv(key);
    else setenv(key, val, 1);
#endif
}

void test_env_defaults_strictly_off() {
    set_env_str("STRATA_VIT_CUDA_GRAPH", "");
    set_env_str("STRATA_VISION_ZERO_COPY_OUT", "");
    set_env_str("STRATA_VISION_PIPELINE_DEPTH", "");
    set_env_str("STRATA_VISION_LOW_PRIO_STREAM", "");
    reset_env_for_tests();

    CHECK(!env().vit_cuda_graph, "env().vit_cuda_graph defaults OFF");
    CHECK(!env().vision_zero_copy_out, "env().vision_zero_copy_out defaults OFF");
    CHECK(env().vision_pipeline_depth == 1, "env().vision_pipeline_depth defaults 1");
    CHECK(!vision_vit_cuda_graph_enabled(), "standalone helper vit_cuda_graph defaults OFF");
    CHECK(!vision_zero_copy_out_flag_enabled(), "standalone helper zero_copy_out defaults OFF");
    CHECK(!vision_low_prio_stream_enabled(), "standalone helper low_prio_stream defaults OFF");
    CHECK(vision_pipeline_depth() == 1, "standalone helper pipeline_depth defaults 1");
    CHECK(!vision_graph_pipeline_should_run(false), "pipeline inactive when all flags OFF");

    set_env_str("STRATA_VIT_CUDA_GRAPH", "1");
    set_env_str("STRATA_VISION_ZERO_COPY_OUT", "1");
    set_env_str("STRATA_VISION_PIPELINE_DEPTH", "2");
    set_env_str("STRATA_VISION_LOW_PRIO_STREAM", "1");
    reset_env_for_tests();

    CHECK(env().vit_cuda_graph, "STRATA_VIT_CUDA_GRAPH=1 parses true");
    CHECK(env().vision_zero_copy_out, "STRATA_VISION_ZERO_COPY_OUT=1 parses true");
    CHECK(env().vision_pipeline_depth == 2, "STRATA_VISION_PIPELINE_DEPTH=2 parses 2");
    CHECK(vision_vit_cuda_graph_enabled(), "standalone helper vit_cuda_graph=1");
    CHECK(vision_zero_copy_out_flag_enabled(), "standalone helper zero_copy_out=1");
    CHECK(vision_low_prio_stream_enabled(), "standalone helper low_prio_stream=1");
    CHECK(vision_pipeline_depth() == 2, "standalone helper pipeline_depth=2");

    // Clamping bounds (0 -> 1, 9 -> 2).
    set_env_str("STRATA_VISION_PIPELINE_DEPTH", "9");
    CHECK(vision_pipeline_depth() == 2, "pipeline_depth clamps high to 2");
    set_env_str("STRATA_VISION_PIPELINE_DEPTH", "0");
    CHECK(vision_pipeline_depth() == 1, "pipeline_depth clamps low to 1");

    set_env_str("STRATA_VIT_CUDA_GRAPH", "");
    set_env_str("STRATA_VISION_ZERO_COPY_OUT", "");
    set_env_str("STRATA_VISION_PIPELINE_DEPTH", "");
    set_env_str("STRATA_VISION_LOW_PRIO_STREAM", "");
    reset_env_for_tests();
}

void test_rope_freq_uldc_lut_exactness() {
    constexpr float kTheta = 10000.0f;
    constexpr int kHeadDim = 72;  // Qwen4 / Qwen3.8 ViT head_dim=72 -> quarter=18
    const float theta_scale = std::pow(kTheta, -2.0f / static_cast<float>(kHeadDim / 2));

    float lut[kVisionGraphMaxQuarterDim]{};
    int quarter = 0;
    CHECK(vision_build_rope_freq_table(theta_scale, kHeadDim, lut, quarter), "head_dim=72 LUT builds");
    CHECK(quarter == 18, "head_dim=72 produces quarter=18");

    double max_err = 0.0;
    for (int j = 0; j < kHeadDim / 2; ++j) {
        const float ref = std::pow(theta_scale, static_cast<float>(j % quarter));
        const float got = lut[j % quarter];
        max_err = std::max(max_err, std::fabs(static_cast<double>(got) - static_cast<double>(ref)));
    }
    CHECK(max_err == 0.0, "host-precomputed ULDC RoPE freq LUT bit-exact against powf");
    for (int k = quarter; k < kVisionGraphMaxQuarterDim; ++k) {
        CHECK(lut[k] == 0.0f, "unused LUT tail zeroed");
    }

    // Invalid head_dim (> 96 or non-multiple of 4) rejected cleanly.
    CHECK(!vision_build_rope_freq_table(theta_scale, 100, lut, quarter), "head_dim=100 rejected");
    CHECK(!vision_build_rope_freq_table(theta_scale, 70, lut, quarter), "non-mult-4 rejected");
}

void test_lru4_graph_lifecycle_and_eviction() {
    VisionGraphLruTracker<4> lru;
    auto make_key = [](int pw, int ph, int fp8, uintptr_t ctx_ptr) {
        VisionGraphKey k{};
        k.pw = pw;
        k.ph = ph;
        k.n_patches = pw * ph;
        k.k_rows = 2048;
        k.fp8_mode = fp8;
        k.fa2_active = 1;
        k.d_patch_in = ctx_ptr;
        k.d_x = 0x1000u;
        k.d_out = 0x2000u;
        return k;
    };

    const auto k1440 = make_key(160, 90, 0, 0xA000u);
    VisionGraphSlotAction act = VisionGraphSlotAction::kFallbackDirect;
    bool evicted = false;

    // 1st sighting: warmup direct (avoids lazy BLAS allocs inside capture).
    const int s0 = lru.lookup_or_allocate(k1440, true, act, evicted);
    CHECK(s0 == 0 && act == VisionGraphSlotAction::kWarmupDirect && !evicted, "1st sighting warms");
    lru.mark_warmed(s0);

    // 2nd sighting: capture and run.
    const int s1 = lru.lookup_or_allocate(k1440, true, act, evicted);
    CHECK(s1 == 0 && act == VisionGraphSlotAction::kCaptureAndRun && !evicted, "2nd sighting captures");
    lru.mark_captured(s1);

    // 3rd sighting: replay cached!
    const int s2 = lru.lookup_or_allocate(k1440, true, act, evicted);
    CHECK(s2 == 0 && act == VisionGraphSlotAction::kReplayCached && !evicted && lru.hits == 1u,
          "3rd sighting replays cached graph");

    // Pointer reallocation (new d_patch_in) MUST miss so stale device pointers never replay!
    const auto k1440_realloc = make_key(160, 90, 0, 0xB000u);
    const int sr = lru.lookup_or_allocate(k1440_realloc, true, act, evicted);
    CHECK(sr == 1 && act == VisionGraphSlotAction::kWarmupDirect && !evicted, "pointer change misses safely");
    lru.mark_warmed(sr);

    // Distinct protect_ends / FP8-FA2 / INT8-TC / direct_out16 / patch_in_f16 MUST produce distinct keys.
    auto k1440_pe2 = k1440;
    k1440_pe2.protect_ends = 2;
    CHECK(!(k1440_pe2 == k1440), "protect_ends is part of VisionGraphKey equality");
    auto k1440_fp8fa = k1440; k1440_fp8fa.fp8_fa2_active = 1;
    CHECK(!(k1440_fp8fa == k1440), "fp8_fa2_active is part of VisionGraphKey equality");
    auto k1440_i8 = k1440; k1440_i8.int8_tc_active = 1;
    CHECK(!(k1440_i8 == k1440), "int8_tc_active is part of VisionGraphKey equality");
    auto k1440_o16 = k1440; k1440_o16.direct_out16 = 1;
    CHECK(!(k1440_o16 == k1440), "direct_out16 is part of VisionGraphKey equality");
    auto k1440_pf16 = k1440; k1440_pf16.patch_in_f16 = 1;
    CHECK(!(k1440_pf16 == k1440), "patch_in_f16 is part of VisionGraphKey equality");

    // Full work-buffer signature MUST detect any reallocated buffer pointer or size change.
    VisionGraphWorkBufSig sig_a{};
    sig_a.cap_patches = 16384;
    sig_a.sp_elems    = 8u << 20;
    sig_a.d_x         = 0x1000u;
    sig_a.d_ctx       = 0x2000u;
    sig_a.d_y         = 0x3000u;
    sig_a.d_out       = 0x2000u;
    sig_a.d_a         = 0x4000u;
    sig_a.d_f16       = 0x5000u;
    sig_a.d_q16       = 0x6000u;
    sig_a.d_k16       = 0x7000u;
    sig_a.d_v16       = 0x8000u;
    sig_a.d_S         = 0x9000u;
    auto sig_b = sig_a;
    CHECK(sig_a == sig_b, "identical work-buffer signatures match");
    sig_b.d_q16 = 0x6100u;
    CHECK(sig_a != sig_b, "changed d_q16 triggers full graph-cache invalidation");
    sig_b = sig_a;
    sig_b.cap_patches = 32768;
    CHECK(sig_a != sig_b, "changed cap_patches triggers full graph-cache invalidation");

    // Fill slots 2 and 3, touch slot 0 (1440p) so slot 1 becomes LRU victim, then insert 5th key -> evicts slot 1!
    const auto k1080 = make_key(120, 68, 0, 0xA000u);
    const auto k720  = make_key(80, 46, 0, 0xA000u);
    const auto k_odd = make_key(84, 50, 0, 0xA000u);
    (void) lru.lookup_or_allocate(k1080, true, act, evicted);
    (void) lru.lookup_or_allocate(k720, true, act, evicted);
    (void) lru.lookup_or_allocate(k1440, true, act, evicted);  // refresh slot 0!
    const int sv = lru.lookup_or_allocate(k_odd, true, act, evicted);
    CHECK(sv == 1 && evicted && lru.evictions == 1u, "5th distinct key evicts LRU slot 1");

    // Failed capture marks key non-capturable without retrying infinitely.
    lru.mark_capture_failed(sv);
    const int sf = lru.lookup_or_allocate(k_odd, true, act, evicted);
    CHECK(sf == sv && act == VisionGraphSlotAction::kFallbackDirect, "failed capture stays direct");
}

void test_double_buffer_slot_planner() {
    for (uint64_t f = 0; f < 6; ++f) {
        const auto p1 = vision_pipeline_select_slot(1, f);
        CHECK(p1.depth == 1 && p1.slot_idx == 0 && !p1.use_alt_ctx, "depth=1 always uses primary d_ctx");
        const auto p2 = vision_pipeline_select_slot(2, f);
        CHECK(p2.depth == 2 && p2.slot_idx == static_cast<int>(f & 1ull) && p2.use_alt_ctx == ((f & 1ull) == 1ull),
              "depth=2 alternates primary/alt d_ctx slots");
    }
}

void test_zero_copy_shm_skip_gate() {
    set_env_str("STRATA_VISION_ZERO_COPY_OUT", "");
    set_env_str("STRATA_VISION_SHM_IPC", "");
    CHECK(!vision_shm_can_skip_host_d2h("shm://sv_1_2:0:1", ""), "zero-copy skip OFF by default");

    set_env_str("STRATA_VISION_ZERO_COPY_OUT", "1");
    CHECK(!vision_shm_can_skip_host_d2h("/tmp/out.sve", ""), "regular file path never skips host D2H");
    // Fail-closed: if STRATA_VISION_SHM_IPC is unset and default_out_shm is empty, vision_shm_try_write_out
    // declines and falls back to fopen -> must NOT skip host D2H!
    CHECK(!vision_shm_can_skip_host_d2h("shm://sv_1_2:0:1", ""),
          "fails closed when STRATA_VISION_SHM_IPC=0 and default_out_shm empty");

    set_env_str("STRATA_VISION_SHM_IPC", "1");
#if STRATA_VISION_SHM_HAS_CUDA
    CHECK(vision_shm_can_skip_host_d2h("shm://sv_1_2:0:1", ""), "CUDA build enables zero-copy skip for shm://");
    set_env_str("STRATA_VISION_SHM_IPC", "");
    CHECK(vision_shm_can_skip_host_d2h("/tmp/out.sve", "shm://sv_1_2:0:1"),
          "CUDA build enables zero-copy skip via default_out_shm");
#else
    CHECK(!vision_shm_can_skip_host_d2h("shm://sv_1_2:0:1", ""), "CPU-only build never skips host D2H");
    set_env_str("STRATA_VISION_SHM_IPC", "");
    CHECK(!vision_shm_can_skip_host_d2h("/tmp/out.sve", "shm://sv_1_2:0:1"),
          "CPU-only build never skips host D2H via default_out_shm");
#endif
    set_env_str("STRATA_VISION_ZERO_COPY_OUT", "");
    set_env_str("STRATA_VISION_SHM_IPC", "");

    // Verify graph pipeline fails closed for legacy FP8 modes 1/2 (even with skip_host_d2h=true)
    // while enabling K_GRP=128 mode 3 inside the CUDA graph + zero-copy path.
    set_env_str("STRATA_VIT_CUDA_GRAPH", "1");
    set_env_str("STRATA_VISION_ZERO_COPY_OUT", "1");
    set_env_str("STRATA_VISION_SHM_IPC", "1");
    set_env_str("STRATA_VIT_FP8_TC", "1");
    CHECK(!vision_graph_pipeline_should_run(false) && !vision_graph_pipeline_should_run(true),
          "legacy FP8 mode 1 stays on direct path");
    CHECK(!vision_shm_can_skip_host_d2h("shm://sv_1_2:0:1", ""),
          "zero-copy skip fails closed on legacy FP8 mode 1");
    set_env_str("STRATA_VIT_FP8_TC", "2");
    CHECK(!vision_graph_pipeline_should_run(false) && !vision_graph_pipeline_should_run(true),
          "legacy FP8 mode 2 stays on direct path");
    CHECK(!vision_shm_can_skip_host_d2h("shm://sv_1_2:0:1", ""),
          "zero-copy skip fails closed on legacy FP8 mode 2");
    set_env_str("STRATA_VIT_FP8_TC", "3");
    CHECK(vision_graph_pipeline_should_run(false) && vision_graph_pipeline_should_run(true),
          "FP8 K_GRP=128 mode 3 runs inside CUDA graph");
    set_env_str("STRATA_VIT_FP8_TC", "");
    set_env_str("STRATA_VIT_CUDA_GRAPH", "");
    set_env_str("STRATA_VISION_ZERO_COPY_OUT", "");
    set_env_str("STRATA_VISION_SHM_IPC", "");
}

}  // namespace

int main() {
    test_env_defaults_strictly_off();
    test_rope_freq_uldc_lut_exactness();
    test_lru4_graph_lifecycle_and_eviction();
    test_double_buffer_slot_planner();
    test_zero_copy_shm_skip_gate();

    if (g_fail != 0) {
        std::fprintf(stderr, "agx_vision_graph_pipeline_test: %d FAILED\n", g_fail);
        return 1;
    }
    std::printf("agx_vision_graph_pipeline_test: ALL PASS\n");
    return 0;
}
