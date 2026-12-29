// engine/src/agx/tests/agx_vulcan_vision_tex_dma_cpu_test.cpp
// Pure C++17 host unit tests for TEX/nvJPEG vision prep & DMA Copy Engine routing:
//   1. `STRATA_VISION_TEX_HW` (default=0, modes 0/1/2, aliases) & `STRATA_VULCAN_DMA_CE` env parsing.
//   2. `VulcanTexPatchPlan` geometry, zero-downscale border offsets, strict `cudaFilterModePoint`
//      enforcement on 1:1 & zero-downscale (`2560x1440`, `1920x1080`, odd `1337x777`, `3840x2160`).
//   3. JPEG/PNG magic detection, baseline SOF0 vs progressive SOF2 scanner, subsampling gate.
//   4. `VulcanDmaCeRouter` crossover routing matrix (`< 32 KiB` hard SM floor, `>= 64 KiB` CE,
//      pageable -> pinned bounce, capturing bypass, non-contiguous SM keep, `AsyncEngineCount` 0/1/2).

#include "strata/agx/env.hpp"
#include "strata/agx/vulcan_vision_tex_dma_ce.hpp"
#include "strata/agx/vulcan_vision_tex_dma_prep.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_fail = 0;
#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL [%s:%d] %s (%s)\n", __FILE__, __LINE__, (msg), #cond);      \
            ++g_fail;                                                                              \
        }                                                                                          \
    } while (0)

void set_env_var(const char* name, const char* val) {
#if defined(_WIN32)
    _putenv_s(name, val ? val : "");
#else
    if (val != nullptr && val[0] != '\0') setenv(name, val, 1);
    else unsetenv(name);
#endif
}

void test_env_defaults_and_parsing() {
    set_env_var("STRATA_VISION_TEX_HW", nullptr);
    set_env_var("STRATA_VULCAN_DMA_CE", nullptr);
    set_env_var("STRATA_VULCAN_DMA_CE_MIN_KIB", nullptr);
    strata::agx::reset_env_for_tests();

    CHECK(strata::agx::vulcan_vision_tex_hw_mode() == 0, "TEX_HW default must be 0");
    CHECK(!strata::agx::vulcan_vision_tex_hw_enabled(), "TEX_HW must be disabled by default");
    CHECK(!strata::agx::env().vulcan_vision_tex_hw, "env().vulcan_vision_tex_hw default must be false");
    CHECK(!strata::agx::env().vulcan_dma_ce, "env().vulcan_dma_ce default must be false");
    CHECK(strata::agx::env().vulcan_dma_ce_min_kib == 64, "env().vulcan_dma_ce_min_kib default must be 64");

    set_env_var("STRATA_VISION_TEX_HW", "1");
    set_env_var("STRATA_VULCAN_DMA_CE", "1");
    set_env_var("STRATA_VULCAN_DMA_CE_MIN_KIB", "128");
    strata::agx::reset_env_for_tests();

    CHECK(strata::agx::vulcan_vision_tex_hw_mode() == 1, "TEX_HW=1 mode");
    CHECK(strata::agx::vulcan_vision_tex_hw_enabled(), "TEX_HW=1 enabled");
    CHECK(strata::agx::env().vulcan_vision_tex_hw, "env().vulcan_vision_tex_hw=true");
    CHECK(strata::agx::env().vulcan_dma_ce, "env().vulcan_dma_ce=true");
    CHECK(strata::agx::env().vulcan_dma_ce_min_kib == 128, "env().vulcan_dma_ce_min_kib=128");

    set_env_var("STRATA_VISION_TEX_HW", "2");
    CHECK(strata::agx::vulcan_vision_tex_hw_mode() == 2, "TEX_HW=2 linear mode");
    set_env_var("STRATA_VISION_TEX_HW", "linear");
    CHECK(strata::agx::vulcan_vision_tex_hw_mode() == 2, "TEX_HW=linear mode");
    set_env_var("STRATA_VISION_TEX_HW", "off");
    CHECK(strata::agx::vulcan_vision_tex_hw_mode() == 0, "TEX_HW=off mode");

    // Cleanup env
    set_env_var("STRATA_VISION_TEX_HW", nullptr);
    set_env_var("STRATA_VULCAN_DMA_CE", nullptr);
    set_env_var("STRATA_VULCAN_DMA_CE_MIN_KIB", nullptr);
    strata::agx::reset_env_for_tests();
}

void test_tex_patch_plans_and_zero_downscale_invariants() {
    using namespace strata::agx;
    const float mean[3] = {0.5f, 0.5f, 0.5f};
    const float stdv[3] = {0.5f, 0.5f, 0.5f};

    // 1. Exact 1440p (2560x1440): 32-aligned, 0 padding, strictly point mode even if linear requested!
    const auto p1440 = vulcan_tex_compute_plan(
        2560, 1440, 2560, 1440, 16, 2, mean, stdv, VulcanTexOutDtype::kFp32,
        /*zero_downscale=*/true, /*request_linear=*/true);
    CHECK(p1440.valid, "1440p plan valid");
    CHECK(!p1440.use_linear_filter, "1440p zero_downscale MUST force cudaFilterModePoint");
    CHECK(p1440.left == 0 && p1440.top == 0, "1440p zero border");
    CHECK(p1440.pw == 160 && p1440.ph == 90 && p1440.nbx == 80, "1440p grid geometry");
    CHECK(p1440.n_patches == 14400, "1440p has 14,400 patches (3,600 merged tokens)");
    CHECK(vulcan_tex_out_total_bytes(p1440) == 14400ull * 768ull * 4ull, "1440p FP32 bytes");

    // 2. 1080p (1920x1080 -> ceil32 1920x1088): centered top pad = 4px, strictly point mode!
    const auto p1080 = vulcan_tex_compute_plan(
        1920, 1080, 1920, 1088, 16, 2, mean, stdv, VulcanTexOutDtype::kBf16,
        /*zero_downscale=*/true, /*request_linear=*/true);
    CHECK(p1080.valid, "1080p plan valid");
    CHECK(!p1080.use_linear_filter, "1080p zero_downscale MUST force cudaFilterModePoint");
    CHECK(p1080.left == 0 && p1080.top == 4, "1080p exact top=4 pad matching vision_zero_downscale");
    CHECK(p1080.n_patches == 8160, "1080p has 8,160 patches (2,040 merged tokens)");
    CHECK(vulcan_tex_out_total_bytes(p1080) == 8160ull * 768ull * 2ull, "1080p BF16 bytes");

    // 3. Odd 1337x777 -> ceil32 1344x800: left=(1344-1337)/2=3, top=(800-777)/2=11, point mode!
    const auto podd = vulcan_tex_compute_plan(
        1337, 777, 1344, 800, 16, 2, mean, stdv, VulcanTexOutDtype::kFp16,
        /*zero_downscale=*/true, /*request_linear=*/false);
    CHECK(podd.valid, "odd 1337x777 plan valid");
    CHECK(!podd.use_linear_filter, "odd 1337x777 strictly point mode");
    CHECK(podd.left == 3 && podd.top == 11, "odd 1337x777 exact pad offsets (3, 11)");
    CHECK(podd.pw == 84 && podd.ph == 50 && podd.n_patches == 4200, "odd 1337x777 patch grid");

    // 4. Reject downscale when zero_downscale=true!
    const auto pbad_ds = vulcan_tex_compute_plan(
        2560, 1440, 1280, 736, 16, 2, mean, stdv, VulcanTexOutDtype::kFp32,
        /*zero_downscale=*/true, /*request_linear=*/false);
    CHECK(!pbad_ds.valid, "zero_downscale MUST reject target < source");

    // 5. Explicit linear mode ONLY when zero_downscale=false AND dimensions differ.
    const auto plin = vulcan_tex_compute_plan(
        2560, 1440, 1280, 736, 16, 2, mean, stdv, VulcanTexOutDtype::kFp32,
        /*zero_downscale=*/false, /*request_linear=*/true);
    CHECK(plin.valid && plin.use_linear_filter, "explicit linear resize allowed when zero_downscale=false");
    CHECK(plin.resized_w == 1280 && plin.resized_h == 720 && plin.left == 0 && plin.top == 8,
          "aspect-preserving ceil resize box matches resize_pad_ceil");
}

void test_jpeg_and_png_scanners() {
    using namespace strata::agx;
    const uint8_t png_hdr[8] = {0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A};
    CHECK(vulcan_tex_is_png_magic(png_hdr, sizeof(png_hdr)), "PNG magic");
    CHECK(!vulcan_tex_is_jpeg_magic(png_hdr, sizeof(png_hdr)), "PNG is not JPEG");

    // Minimal synthetic baseline SOF0 header: SOI + SOF0(len=17, prec=8, h=16, w=16, ncomp=3) + SOS
    const uint8_t baseline_sof0[] = {
        0xFF, 0xD8,
        0xFF, 0xC0, 0x00, 0x11, 0x08, 0x00, 0x10, 0x00, 0x10, 0x03,
        0x01, 0x11, 0x00, 0x02, 0x11, 0x00, 0x03, 0x11, 0x00,
        0xFF, 0xDA, 0x00, 0x02, 0xFF, 0xD9
    };
    CHECK(vulcan_tex_is_jpeg_magic(baseline_sof0, sizeof(baseline_sof0)), "JPEG magic");
    CHECK(vulcan_tex_jpeg_is_baseline_sof(baseline_sof0, sizeof(baseline_sof0)), "SOF0 baseline accepted");

    // Progressive SOF2 header MUST be rejected (fail closed to stb_image).
    uint8_t progressive_sof2[sizeof(baseline_sof0)];
    std::memcpy(progressive_sof2, baseline_sof0, sizeof(baseline_sof0));
    progressive_sof2[3] = 0xC2;  // SOF2 progressive
    CHECK(!vulcan_tex_jpeg_is_baseline_sof(progressive_sof2, sizeof(progressive_sof2)),
          "SOF2 progressive MUST be rejected to stb_image");

    // CMYK 4-component SOF0 MUST be rejected.
    uint8_t cmyk_sof0[sizeof(baseline_sof0)];
    std::memcpy(cmyk_sof0, baseline_sof0, sizeof(baseline_sof0));
    cmyk_sof0[11] = 0x04;
    CHECK(!vulcan_tex_jpeg_is_baseline_sof(cmyk_sof0, sizeof(cmyk_sof0)),
          "4-component CMYK JPEG MUST be rejected");

    // Subsampling gate: 444/422/420/440/GRAY ok; 411(4)/410(5)/410V(7)/UNKNOWN(-1) rejected.
    CHECK(vulcan_tex_jpeg_subsampling_eligible(3, 0), "444 ok");
    CHECK(vulcan_tex_jpeg_subsampling_eligible(3, 1), "422 ok");
    CHECK(vulcan_tex_jpeg_subsampling_eligible(3, 2), "420 ok");
    CHECK(vulcan_tex_jpeg_subsampling_eligible(3, 3), "440 ok");
    CHECK(vulcan_tex_jpeg_subsampling_eligible(1, 6), "GRAY ok");
    CHECK(!vulcan_tex_jpeg_subsampling_eligible(3, 4), "411 rejected");
    CHECK(!vulcan_tex_jpeg_subsampling_eligible(3, 5), "410 rejected");
    CHECK(!vulcan_tex_jpeg_subsampling_eligible(3, 7), "410V rejected");
    CHECK(!vulcan_tex_jpeg_subsampling_eligible(3, -1), "UNKNOWN rejected");
    CHECK(!vulcan_tex_jpeg_subsampling_eligible(4, 0), "4 comp rejected");
}

void test_dma_ce_routing_matrix() {
    using namespace strata::agx;

    // 1. Hard 32 KiB floor enforced even if user sets min_ce_bytes=16 KiB.
    CHECK(vulcan_dma_ce_clamp_min_bytes(16u * 1024u) == 32u * 1024u, "hard 32 KiB floor");
    CHECK(vulcan_dma_ce_clamp_min_bytes(64u * 1024u) == 64u * 1024u, "64 KiB preserved");
    CHECK(vulcan_dma_ce_clamp_min_bytes(8192u * 1024u) == 4096u * 1024u, "4 MiB max clamp");

    // 2. Disabled by default -> SM fallback.
    VulcanDmaRouteRequest r{};
    r.kind = VulcanDmaTransferKind::kD2D;
    r.bytes = 1024u * 1024u;
    r.contiguous = true;
    r.is_capturing = false;
    r.host_mem = VulcanHostMemClass::kDeviceOrPeer;
    r.async_engine_count = 2;
    r.min_ce_bytes = 64u * 1024u;
    r.enabled = false;
    CHECK(!vulcan_dma_ce_decide(r).use_ce, "disabled must not use CE");

    // 3. Enabled + < 64 KiB (and < 32 KiB) -> stays SM push; default same-dev D2D stays SM to protect
    //    concurrent compute unless caller explicitly opts in with allow_same_dev_d2d=true on >= 2 CEs.
    r.enabled = true;
    r.bytes = 16u * 1024u;
    CHECK(!vulcan_dma_ce_decide(r).use_ce, "16 KiB MUST stay SM");
    r.bytes = 32u * 1024u;
    CHECK(!vulcan_dma_ce_decide(r).use_ce, "32 KiB < 64 KiB crossover stays SM");
    r.bytes = 64u * 1024u;
    CHECK(!vulcan_dma_ce_decide(r).use_ce, "default same-dev D2D stays SM to avoid driver D2D compute stall");
    r.allow_same_dev_d2d = true;
    auto d64 = vulcan_dma_ce_decide(r);
    CHECK(d64.use_ce && d64.use_dedicated_direction_stream && !d64.use_pinned_bounce,
          "explicit allow_same_dev_d2d 64 KiB on 2-CE GPU uses dedicated CE stream");

    // 4. Single async engine (e.g. WSL2) -> keeps same-device D2D on SM even if opted in,
    //    while routing PCIe H2D/D2H onto the shared non-blocking CE stream.
    r.async_engine_count = 1;
    auto dwsl_d2d = vulcan_dma_ce_decide(r);
    CHECK(!dwsl_d2d.use_ce, "async_engine_count==1 MUST keep same-device D2D on SM");
    r.kind = VulcanDmaTransferKind::kH2D;
    r.host_mem = VulcanHostMemClass::kPinnedHost;
    auto dwsl_h2d = vulcan_dma_ce_decide(r);
    CHECK(dwsl_h2d.use_ce && !dwsl_h2d.use_dedicated_direction_stream,
          "async_engine_count==1 routes PCIe H2D onto shared CE stream");
    r.kind = VulcanDmaTransferKind::kD2D;
    r.host_mem = VulcanHostMemClass::kDeviceOrPeer;
    r.allow_same_dev_d2d = true;

    // 5. Capturing or non-contiguous -> MUST fail closed to SM / caller.
    r.async_engine_count = 2;
    r.is_capturing = true;
    CHECK(!vulcan_dma_ce_decide(r).use_ce, "graph capture MUST bypass CE");
    r.is_capturing = false;
    r.contiguous = false;
    CHECK(!vulcan_dma_ce_decide(r).use_ce, "scattered/indirect copy MUST keep SM");
    r.contiguous = true;

    // 6. H2D/D2H pinned vs pageable (NEVER raw cudaMemcpyAsync on pageable!).
    r.kind = VulcanDmaTransferKind::kH2D;
    r.bytes = 4u * 1024u * 1024u;
    r.host_mem = VulcanHostMemClass::kPinnedHost;
    auto dpin = vulcan_dma_ce_decide(r);
    CHECK(dpin.use_ce && !dpin.use_pinned_bounce, "pinned H2D uses direct CE DMA");

    r.host_mem = VulcanHostMemClass::kPageableHost;
    auto dpag = vulcan_dma_ce_decide(r);
    CHECK(dpag.use_ce && dpag.use_pinned_bounce, "pageable H2D MUST route via pinned bounce");

    r.kind = VulcanDmaTransferKind::kD2H;
    r.host_mem = VulcanHostMemClass::kPageableHost;
    auto dd2h = vulcan_dma_ce_decide(r);
    CHECK(dd2h.use_ce && dd2h.use_pinned_bounce, "pageable D2H MUST route via pinned bounce");

    // 7. P2P >= 64 KiB routes directly to CE P2P stream.
    r.kind = VulcanDmaTransferKind::kP2P;
    r.host_mem = VulcanHostMemClass::kDeviceOrPeer;
    auto dp2p = vulcan_dma_ce_decide(r);
    CHECK(dp2p.use_ce && !dp2p.use_pinned_bounce && dp2p.use_dedicated_direction_stream,
          "bulk P2P uses dedicated CE P2P stream");
}

}  // namespace

int main() {
    test_env_defaults_and_parsing();
    test_tex_patch_plans_and_zero_downscale_invariants();
    test_jpeg_and_png_scanners();
    test_dma_ce_routing_matrix();

    if (g_fail != 0) {
        std::fprintf(stderr, "agx_vulcan_vision_tex_dma_cpu_test: %d FAILED\n", g_fail);
        return 1;
    }
    std::printf("agx_vulcan_vision_tex_dma_cpu_test: ALL PASS\n");
    return 0;
}
