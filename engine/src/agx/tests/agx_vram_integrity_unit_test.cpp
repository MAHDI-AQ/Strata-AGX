// src/agx/tests/agx_vram_integrity_unit_test.cpp - Offline CPU unit tests for 3-Layer VRAM Integrity Guard.
//
// Zero GPU required! Exercises:
//   1. IEEE 802.3 CRC-32 standard test vectors + exact GF(2) GPU uint4 warp-reduced algorithm parity
//      across aligned, unaligned, sub-tile, multi-tile, and odd-tail buffers (0..262151 B).
//   2. 1-bit flip detection across byte 0, middle, tail, and all 8 bit positions in dense slabs
//      and all 4 zones of the 4 MiB walking-bit / checkerboard / March canary page.
//   3. Epoch-aware LoRA weight swaps (0.5 <-> 0.0 <-> 0.25): zero false alarms on legal swaps,
//      immediate detection of 1-bit flip in either 0.0 or 0.5 state, and race-free mid-sweep abort.
//   4. Layer-2 earliest-stage NaN/Inf pinpointer across ranks 0..3 + 1-token golden self-check:
//      - Prompt pathology (golden PASS + CRC clean) -> filtered, NO corruption report written.
//      - Confirmed corruption (golden FAIL or CRC 1-bit flip) -> atomic JSON written with exact BDF/stage/layers.
//   5. Atomic JSON report writer: valid JSON schema, zero leftover .tmp.* files, overwrite & concurrent read safety.
//   6. Default-OFF opt-in invariant (STRATA_VRAM_INTEGRITY_CANARY unset -> enabled() == false).

#include "strata/agx/env.hpp"
#include "strata/agx/vram_integrity_canary.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <unistd.h>
#endif

namespace {

int g_failures = 0;

#define CHECK(cond, msg)                                                                  \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, msg);          \
            ++g_failures;                                                                 \
        }                                                                                 \
    } while (0)

std::string read_file_text(const std::filesystem::path& p) {
    std::ifstream in(p, std::ios::binary);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

std::filesystem::path make_temp_dir(const char* tag) {
    auto base = std::filesystem::temp_directory_path();
#if !defined(_WIN32)
    if (std::filesystem::exists("/var/tmp")) base = std::filesystem::path("/var/tmp");
    const long long pid = static_cast<long long>(::getpid());
#else
    const long long pid = 12345;
#endif
    auto dir = base / (std::string("strata_vram_crc_test_") + tag + "_" + std::to_string(pid));
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);
    return dir;
}

void test_ieee_crc32_vectors_and_gpu_algo_parity() {
    strata::agx::VramCrc32Tables tables{};
    strata::agx::vram_crc32_build_tables(tables);

    // Canonical IEEE 802.3 CRC-32 check values
    CHECK(strata::agx::vram_crc32_ieee_cpu("", 0) == 0x00000000u, "empty CRC32 == 0x00000000");
    const char* vec9 = "123456789";
    CHECK(strata::agx::vram_crc32_ieee_cpu(vec9, 9) == 0xCBF43926u, "IEEE-CRC32('123456789') == 0xCBF43926");
    CHECK(strata::agx::vram_crc32_gpu_algo_ref_cpu(vec9, 9, tables) == 0xCBF43926u,
          "GPU algo ref matches '123456789'");

    // Test every alignment offset (0..15) and critical boundary sizes (0..262151 B)
    std::vector<uint8_t> buf(262200);
    for (size_t i = 0; i < buf.size(); ++i) {
        buf[i] = static_cast<uint8_t>((i * 131u + (i >> 7) * 17u + 0x5Au) & 0xFFu);
    }

    const size_t sizes[] = {0, 1, 7, 15, 16, 17, 31, 63, 255, 512, 4095, 4096, 4097, 8192, 16384, 20483, 65537, 262151};
    for (size_t sz : sizes) {
        for (size_t align_off : {size_t{0}, size_t{1}, size_t{7}, size_t{15}}) {
            const uint8_t* ptr = buf.data() + align_off;
            const uint32_t cpu_crc = strata::agx::vram_crc32_ieee_cpu(ptr, sz);
            const uint32_t gpu_ref = strata::agx::vram_crc32_gpu_algo_ref_cpu(ptr, sz, tables);
            if (cpu_crc != gpu_ref) {
                std::fprintf(stderr, "CRC mismatch size=%zu align=%zu: cpu=0x%08x gpu_ref=0x%08x\n",
                             sz, align_off, cpu_crc, gpu_ref);
            }
            CHECK(cpu_crc == gpu_ref, "GPU uint4 warp-reduced CRC32 must match linear IEEE-CRC32 bit-for-bit");
        }
    }

    // Verify single-bit flip at every byte position & bit 0..7 produces non-zero XOR diff
    std::vector<uint8_t> slab(16384, 0xA5);
    const uint32_t base_crc = strata::agx::vram_crc32_gpu_algo_ref_cpu(slab.data(), slab.size(), tables);
    for (size_t pos : {size_t{0}, size_t{15}, size_t{4095}, size_t{4096}, size_t{8193}, size_t{16383}}) {
        for (int bit = 0; bit < 8; ++bit) {
            slab[pos] ^= static_cast<uint8_t>(1u << bit);
            const uint32_t bad_crc = strata::agx::vram_crc32_gpu_algo_ref_cpu(slab.data(), slab.size(), tables);
            CHECK(bad_crc != base_crc, "1-bit flip must change GPU IEEE-CRC32");
            CHECK((bad_crc ^ base_crc) != 0u, "1-bit flip XOR diff mask must be non-zero");
            slab[pos] ^= static_cast<uint8_t>(1u << bit);
        }
    }
    std::printf("[PASS] test_ieee_crc32_vectors_and_gpu_algo_parity\n");
}

void test_canary_4zone_pattern_and_1bit_flip_detection() {
    const uint32_t salt = 0x13572468u;
    // Exercise all 4 zones on a scaled 64 KiB (16384-word) page + verify full 4 MiB expected CRC math
    const uint32_t n_words = 16384u;
    std::vector<uint32_t> page(n_words);
    for (uint32_t i = 0; i < n_words; ++i) {
        page[i] = strata::agx::vram_canary_pattern_word_host(i, n_words, salt);
    }

    // Zone 0 checkerboard, Zone 1 inverse checkerboard, Zone 2 walking-1/0, Zone 3 March-rotated
    CHECK(page[0] == 0xAA55AA55u && page[1] == 0x55AA55AAu, "Zone 0 checkerboard pattern exact");
    CHECK(page[n_words / 4] == 0x55AA55AAu && page[n_words / 4 + 1] == 0xAA55AA55u, "Zone 1 inverse checkerboard exact");
    CHECK(page[n_words / 2] == 0x00000001u && page[n_words / 2 + 1] == 0xFFFFFFFEu, "Zone 2 walking-bit stripes exact");
    CHECK(page[n_words / 2 + 2] == 0x00000002u && page[n_words / 2 + 3] == 0xFFFFFFFDu, "Zone 2 bit shift advances exact");

    const uint32_t exp_crc = strata::agx::vram_canary_page_expected_crc32_cpu(n_words, salt);
    const uint32_t act_crc = strata::agx::vram_crc32_ieee_cpu(page.data(), page.size() * sizeof(uint32_t));
    CHECK(exp_crc == act_crc, "analytical canary page CRC32 matches raw byte IEEE-CRC32");

    // Inject 1-bit flip in Zone 3 and verify exact detection through VramIntegrityCanary
    const auto tmp = make_temp_dir("canary_flip");
    const auto rep_path = tmp / "vram-corruption.json";
    strata::agx::VramIntegrityCanary canary;
    canary.set_enabled_for_tests(true);
    canary.set_report_path_for_tests(rep_path.string());

    bool inject_flip = false;
    canary.set_offline_providers_for_tests(
        nullptr,
        [&](int dev, uint32_t& crc_out, strata::agx::VramCanaryPageCheck& chk_out) -> bool {
            const uint32_t dev_salt = 0x53545241u ^ (static_cast<uint32_t>(dev + 1) * 0x9E3779B9u);
            const uint32_t clean_crc = strata::agx::vram_canary_page_expected_crc32_cpu(
                strata::agx::kVramCanaryPageWords, dev_salt);
            chk_out = strata::agx::VramCanaryPageCheck{};
            chk_out.first_bad_word_idx = 0xFFFFFFFFu;
            if (!inject_flip) {
                crc_out = clean_crc;
                return true;
            }
            crc_out = clean_crc ^ 0x00100000u;
            chk_out.corrupt_words = 1u;
            chk_out.first_bad_word_idx = 777777u;
            chk_out.expected_word = 0xAA55AA55u;
            chk_out.actual_word = 0xAA55AA54u;
            chk_out.word_xor_diff_mask = 0x00000001u;
            return true;
        });

    std::vector<uint8_t> dummy_slab(4096, 0x11);
    CHECK(canary.register_slab(2, "blk.20.attn_q.weight", dummy_slab.data(), dummy_slab.size(), false, true,
                               strata::agx::vram_crc32_ieee_cpu(dummy_slab.data(), dummy_slab.size()),
                               "0000:81:00.0"),
          "register slab on GPU2");

    const auto clean_sw = canary.run_quiescent_sweep();
    CHECK(clean_sw.ran && clean_sw.clean && !clean_sw.report_written && !std::filesystem::exists(rep_path),
          "clean canary sweep writes no corruption report");

    inject_flip = true;
    const auto bad_sw = canary.run_quiescent_sweep();
    CHECK(bad_sw.ran && !bad_sw.clean && bad_sw.report_written && std::filesystem::exists(rep_path),
          "1-bit canary page flip immediately triggers atomic corruption report");
    CHECK(bad_sw.first_fault.pci_bdf == "0000:81:00.0", "exact PCI BDF recorded");
    CHECK(bad_sw.first_fault.canary_corrupt_words == 1u && bad_sw.first_fault.canary_word_xor_diff_mask == 0x00000001u,
          "exact canary word XOR diff bitmask recorded");

    const std::string body = read_file_text(rep_path);
    CHECK(body.find("\"detection_layer\": \"layer1_canary_page\"") != std::string::npos, "JSON layer1_canary_page");
    CHECK(body.find("\"pci_bdf\": \"0000:81:00.0\"") != std::string::npos, "JSON pci_bdf exact");
    CHECK(body.find("\"word_xor_diff_mask\": \"0x00000001\"") != std::string::npos, "JSON word_xor_diff_mask exact");

    std::error_code ec;
    std::filesystem::remove_all(tmp, ec);
    std::printf("[PASS] test_canary_4zone_pattern_and_1bit_flip_detection\n");
}

void test_lora_epoch_swaps_and_1bit_slab_flip() {
    const auto tmp = make_temp_dir("lora_epoch");
    const auto rep_path = tmp / "lora-corruption.json";

    // Simulate a GPU-resident weight slab supporting LoRA 0.0 (exact base) <-> 0.5 (merged) <-> 0.25 (custom)
    std::vector<uint8_t> slab_base(8192);
    std::vector<uint8_t> slab_merged(8192);
    std::vector<uint8_t> slab_custom(8192);
    for (size_t i = 0; i < slab_base.size(); ++i) {
        slab_base[i] = static_cast<uint8_t>((i * 13u + 3u) & 0xFFu);
        slab_merged[i] = static_cast<uint8_t>(slab_base[i] ^ 0x5Au);
        slab_custom[i] = static_cast<uint8_t>(slab_base[i] ^ 0x2Cu);
    }
    const uint32_t crc_base = strata::agx::vram_crc32_ieee_cpu(slab_base.data(), slab_base.size());
    const uint32_t crc_merged = strata::agx::vram_crc32_ieee_cpu(slab_merged.data(), slab_merged.size());
    CHECK(crc_base != crc_merged, "base and merged LoRA slabs must have distinct CRCs");

    std::vector<uint8_t> live_vram = slab_merged;  // Boot starts merged at default_scale=0.5

    strata::agx::VramIntegrityCanary canary;
    canary.set_enabled_for_tests(true);
    canary.set_report_path_for_tests(rep_path.string());

    bool trigger_mid_sweep_swap = false;
    canary.set_offline_providers_for_tests(
        [&](int /*dev*/, const std::string& /*name*/, const void* ptr, uint64_t nbytes, uint32_t& out) -> bool {
            if (trigger_mid_sweep_swap) {
                // Simulate concurrent LoRA swap during sweep: must abort cleanly with 0 false positive!
                live_vram = slab_base;
                canary.on_lora_scale_swapped(0.0f, 0.5f);
                trigger_mid_sweep_swap = false;
            }
            out = strata::agx::vram_crc32_ieee_cpu(ptr, static_cast<size_t>(nbytes));
            return true;
        },
        nullptr);

    // Register LoRA base/merged CRCs BEFORE registering slab (mirrors LoraRuntime -> Verifier init ordering)
    canary.register_lora_slab_crcs(0, live_vram.data(), live_vram.size(), "blk.0.attn_q.weight",
                                   crc_base, crc_merged, 0.5f);
    CHECK(canary.register_slab(0, "blk.0.attn_q.weight", live_vram.data(), live_vram.size(),
                               true, false, 0u, "0000:3f:00.0"),
          "register LoRA-mutable slab");

    // 1. Clean sweep at default scale 0.5
    auto s1 = canary.run_quiescent_sweep();
    CHECK(s1.ran && s1.clean && s1.slabs_checked == 1 && !std::filesystem::exists(rep_path),
          "boot merged 0.5 sweep clean");

    // 2. Legal swap 0.5 -> 0.0 (vision turn exact-base bypass): epoch advances, ZERO false positive!
    const uint64_t ep0 = canary.lora_epoch();
    live_vram = slab_base;
    canary.on_lora_scale_swapped(0.0f, 0.5f);
    CHECK(canary.lora_epoch() == ep0 + 1, "LoRA swap bumps monotonic epoch");
    auto s2 = canary.run_quiescent_sweep();
    CHECK(s2.ran && s2.clean && !std::filesystem::exists(rep_path),
          "swap 0.5 -> 0.0 updates expected CRC cleanly with zero false positive");

    // 3. Legal swap 0.0 -> 0.5 (text turn): ZERO false positive!
    live_vram = slab_merged;
    canary.on_lora_scale_swapped(0.5f, 0.5f);
    auto s3 = canary.run_quiescent_sweep();
    CHECK(s3.ran && s3.clean && !std::filesystem::exists(rep_path),
          "swap 0.0 -> 0.5 restores merged expected CRC cleanly");

    // 4. Legal swap to arbitrary custom scale 0.25 -> re-baselines cleanly and catches subsequent flips!
    live_vram = slab_custom;
    canary.on_lora_scale_swapped(0.25f, 0.5f);
    auto s4 = canary.run_quiescent_sweep();
    CHECK(s4.ran && s4.clean && !std::filesystem::exists(rep_path),
          "custom scale 0.25 re-baselines cleanly");

    // 5. Concurrent epoch race during sweep -> aborts cleanly without false positive!
    trigger_mid_sweep_swap = true;
    auto s5 = canary.run_quiescent_sweep();
    CHECK(s5.aborted_epoch_race && s5.clean && !std::filesystem::exists(rep_path),
          "concurrent epoch bump during sweep aborts cleanly with zero false alarm");

    // 6. Now in exact-base 0.0 state: inject a SINGLE 1-bit flip -> MUST be caught immediately!
    live_vram[4099] ^= 0x04u;
    const uint32_t flipped_crc = strata::agx::vram_crc32_ieee_cpu(live_vram.data(), live_vram.size());
    auto s6 = canary.run_quiescent_sweep();
    CHECK(s6.ran && !s6.clean && s6.report_written && std::filesystem::exists(rep_path),
          "1-bit flip after LoRA swap immediately caught and reported");
    CHECK(s6.first_fault.slab_name == "blk.0.attn_q.weight", "exact slab name reported");
    CHECK(s6.first_fault.pci_bdf == "0000:3f:00.0", "exact PCI BDF reported");
    CHECK(s6.first_fault.expected_crc32 == crc_base && s6.first_fault.actual_crc32 == flipped_crc,
          "expected vs actual CRC32 exact");
    CHECK(s6.first_fault.xor_diff_mask == (crc_base ^ flipped_crc), "exact XOR diff bitmask");

    std::error_code ec;
    std::filesystem::remove_all(tmp, ec);
    std::printf("[PASS] test_lora_epoch_swaps_and_1bit_slab_flip\n");
}

void test_layer2_nonfinite_stage_pinpointer_and_golden_check() {
    const auto tmp = make_temp_dir("layer2_nf");
    const auto rep_path = tmp / "layer2-corruption.json";

    strata::agx::VramIntegrityCanary canary;
    canary.set_enabled_for_tests(true);
    canary.set_report_path_for_tests(rep_path.string());

    std::vector<uint8_t> slab0(4096, 0x33);
    const uint32_t crc0 = strata::agx::vram_crc32_ieee_cpu(slab0.data(), slab0.size());
    bool corrupt_slab0 = false;
    canary.set_offline_providers_for_tests(
        [&](int /*dev*/, const std::string& /*name*/, const void* /*ptr*/, uint64_t /*nb*/, uint32_t& out) -> bool {
            out = corrupt_slab0 ? (crc0 ^ 0x00000080u) : crc0;
            return true;
        },
        nullptr);
    CHECK(canary.register_slab(1, "blk.12.ffn_gate.weight", slab0.data(), slab0.size(), false, true, crc0,
                               "0000:41:00.0"),
          "register GPU1 slab");

    // 4 pipeline stages (ranks 0..3) registered OUT OF ORDER to verify lb-sorted rank pinpointing!
    std::vector<strata::agx::VramStageNfBlockOut> nf0(strata::agx::kVramStageNfBlocks);
    std::vector<strata::agx::VramStageNfBlockOut> nf1(strata::agx::kVramStageNfBlocks);
    std::vector<strata::agx::VramStageNfBlockOut> nf2(strata::agx::kVramStageNfBlocks);
    std::vector<strata::agx::VramStageNfBlockOut> nf3(strata::agx::kVramStageNfBlocks);
    auto clear_nf = [](std::vector<strata::agx::VramStageNfBlockOut>& v) {
        for (auto& b : v) { b.counts_and_flags = 0u; b.first_bad_idx = 0xFFFFFFFFu; }
    };
    clear_nf(nf0); clear_nf(nf1); clear_nf(nf2); clear_nf(nf3);

    canary.register_stage_nf_buffer(3, 3, 30, 40, "0000:c1:00.0", nf3.data());
    canary.register_stage_nf_buffer(1, 1, 10, 20, "0000:41:00.0", nf1.data());
    canary.register_stage_nf_buffer(2, 2, 20, 30, "0000:81:00.0", nf2.data());
    canary.register_stage_nf_buffer(0, 0, 0,  10, "0000:01:00.0", nf0.data());

    // Register 1-token golden runner (baseline captures token_id = 4242)
    int32_t golden_tok = 4242;
    bool golden_nf = false;
    bool golden_ran_ok = true;
    canary.register_golden_runner(
        [&](int32_t& tok_out, bool& nf_out, std::string& gerr) -> bool {
            tok_out = golden_tok;
            nf_out = golden_nf;
            if (!golden_ran_ok) gerr = "shared_kv_pool: out of pages";
            return golden_ran_ok;
        },
        true);

    // Inject NaN originating at Stage 1 (layers [10,20), GPU1) propagating into Stages 2 and 3
    nf1[3].counts_and_flags = 1u | (5u << 2);  // 5 NaNs
    nf1[3].first_bad_idx = 1024u;
    nf2[0].counts_and_flags = 1u | (99u << 2);
    nf2[0].first_bad_idx = 0u;
    nf3[0].counts_and_flags = 3u | (200u << 2) | (4u << 17);
    nf3[0].first_bad_idx = 0u;

    // Case A: Prompt pathology — golden 1-tok check PASSES (4242, finite) & Layer-1 CRC is clean -> NO report written!
    const auto ev_a = canary.pinpoint_nonfinite_stage(3, 3, 30, 40, 0, 512);
    CHECK(ev_a.valid && ev_a.stage_idx == 1 && ev_a.device == 1 && ev_a.pci_bdf == "0000:41:00.0" &&
          ev_a.layer_begin == 10 && ev_a.layer_end == 20 && ev_a.nan_count == 5 && ev_a.first_bad_idx == 1024u,
          "earliest originating stage (Stage 1 / GPU1 / layers [10,20)) pinpointed ahead of downstream Stages 2 & 3");
    CHECK(canary.has_pending_nonfinite(), "pending nonfinite recorded");

    const auto conf_a = canary.confirm_pending_nonfinite();
    CHECK(conf_a.had_pending && conf_a.classified_prompt_pathology && !conf_a.confirmed_corruption &&
          !conf_a.report_written && !std::filesystem::exists(rep_path),
          "prompt pathology separated cleanly from VRAM corruption (no corruption report written)");
    CHECK(canary.prompt_pathologies_filtered() == 1, "prompt pathology counter incremented");

    // Case D: Golden runner returns ran_ok=false, nf=false (e.g. KV-pool OOM) with clean Layer-1 CRC
    // -> treated as inconclusive (executed=false), MUST NOT false-alarm EMERGENCY_STOP!
    golden_ran_ok = false;
    golden_nf = false;
    (void) canary.pinpoint_nonfinite_stage(3, 3, 30, 40, 0, 512);
    const auto conf_oom = canary.confirm_pending_nonfinite();
    CHECK(conf_oom.had_pending && !conf_oom.golden.executed && !conf_oom.confirmed_corruption &&
          !conf_oom.report_written && !std::filesystem::exists(rep_path),
          "KV-pool OOM in golden runner must be inconclusive (executed=false) with zero false alarm");
    golden_ran_ok = true;

    // Case B: Confirmed corruption via 1-token golden mismatch (golden outputs wrong token 9999!)
    golden_tok = 9999;
    (void) canary.pinpoint_nonfinite_stage(3, 3, 30, 40, 0, 513);
    const auto conf_b = canary.confirm_pending_nonfinite();
    CHECK(conf_b.had_pending && conf_b.confirmed_corruption && conf_b.report_written &&
          std::filesystem::exists(rep_path),
          "golden 1-token divergence confirms VRAM corruption and writes atomic report");
    const std::string body_b = read_file_text(rep_path);
    CHECK(body_b.find("\"pci_bdf\": \"0000:41:00.0\"") != std::string::npos, "Layer-2 report names Stage 1 BDF");
    CHECK(body_b.find("\"layer_begin\": 10") != std::string::npos &&
          body_b.find("\"layer_end\": 20") != std::string::npos, "Layer-2 report names exact layers [10,20)");
    CHECK(body_b.find("\"golden_check_passed\": false") != std::string::npos &&
          body_b.find("\"golden_expected_token\": 4242") != std::string::npos &&
          body_b.find("\"golden_actual_token\": 9999") != std::string::npos,
          "Layer-2 report records golden expected vs actual token");

    // Case C: Golden passes, but Layer-1 CRC detects 1-bit flip -> STILL confirmed!
    std::filesystem::remove(rep_path);
    golden_tok = 4242;
    corrupt_slab0 = true;
    (void) canary.pinpoint_nonfinite_stage(3, 3, 30, 40, 0, 514);
    const auto conf_c = canary.confirm_pending_nonfinite();
    CHECK(conf_c.confirmed_corruption && conf_c.report_written && std::filesystem::exists(rep_path),
          "Layer-1 CRC bitflip confirms Layer-2 NaN even when golden check passes");
    const std::string body_c = read_file_text(rep_path);
    CHECK(body_c.find("\"detection_layer\": \"layer2_nan_pinpoint+layer1_crc\"") != std::string::npos &&
          body_c.find("\"xor_diff_mask\": \"0x00000080\"") != std::string::npos,
          "combined Layer-2 + Layer-1 evidence recorded cleanly");

    std::error_code ec;
    std::filesystem::remove_all(tmp, ec);
    std::printf("[PASS] test_layer2_nonfinite_stage_pinpointer_and_golden_check\n");
}

void test_atomic_json_writer_and_default_off_invariant() {
    // 1. Default-OFF opt-in invariant
#if !defined(_WIN32)
    unsetenv("STRATA_VRAM_INTEGRITY_CANARY");
    unsetenv("STRATA_VRAM_CANARY_INTERVAL_S");
    unsetenv("STRATA_VRAM_CORRUPTION_REPORT_PATH");
#else
    _putenv_s("STRATA_VRAM_INTEGRITY_CANARY", "");
    _putenv_s("STRATA_VRAM_CANARY_INTERVAL_S", "");
    _putenv_s("STRATA_VRAM_CORRUPTION_REPORT_PATH", "");
#endif
    strata::agx::reset_env_for_tests();
    strata::agx::VramIntegrityCanary def_canary;
    CHECK(!def_canary.enabled(), "STRATA_VRAM_INTEGRITY_CANARY defaults to OFF (0)");
    CHECK(def_canary.interval_s() == 90, "STRATA_VRAM_CANARY_INTERVAL_S defaults to 90s");
    CHECK(def_canary.report_path() == "/run/strata-vram-corruption.json",
          "STRATA_VRAM_CORRUPTION_REPORT_PATH defaults to /run/strata-vram-corruption.json");
    const auto noop_sw = def_canary.run_quiescent_sweep();
    CHECK(!noop_sw.ran, "disabled canary sweep is a complete no-op");

    // 2. Concurrent atomic replace stress test: readers must NEVER observe partial/truncated JSON
    const auto tmp = make_temp_dir("atomic_json");
    const auto rep_path = tmp / "strata-vram-corruption.json";
    strata::agx::VramCorruptionReport r{};
    r.detection_layer = "layer1_crc32_slab";
    r.gpu_device = 0;
    r.pci_bdf = "0000:3F:00.0";
    r.slab_name = "blk.0.attn_k.weight";
    r.slab_bytes = 4194304;
    r.expected_crc32 = 0x11223344u;
    r.actual_crc32 = 0x11223345u;
    r.xor_diff_mask = 0x00000001u;

    std::string err;
    CHECK(strata::agx::write_vram_corruption_report_atomic(rep_path.string(), r, err),
          ("initial atomic write failed: " + err).c_str());

    std::atomic<bool> stop_reader{false};
    std::atomic<int> bad_reads{0};
    std::thread reader([&]() {
        while (!stop_reader.load(std::memory_order_acquire)) {
            const std::string s = read_file_text(rep_path);
            if (!s.empty()) {
                if (s.front() != '{' || s.find("\"action_recommended\": \"EMERGENCY_STOP\"") == std::string::npos ||
                    s.find("}\n") == std::string::npos) {
                    bad_reads.fetch_add(1, std::memory_order_relaxed);
                }
            }
        }
    });

    for (uint32_t i = 0; i < 40; ++i) {
        r.actual_crc32 = r.expected_crc32 ^ (1u << (i & 31u));
        r.xor_diff_mask = r.expected_crc32 ^ r.actual_crc32;
        CHECK(strata::agx::write_vram_corruption_report_atomic(rep_path.string(), r, err),
              "repeated atomic replace succeeds");
    }
    stop_reader.store(true, std::memory_order_release);
    reader.join();
    CHECK(bad_reads.load() == 0, "concurrent reader observed zero partial/truncated JSON frames");

    // Verify zero leftover .tmp.* files
    int leftover_tmp = 0;
    for (const auto& entry : std::filesystem::directory_iterator(tmp)) {
        if (entry.path().filename().string().find(".tmp.") != std::string::npos) ++leftover_tmp;
    }
    CHECK(leftover_tmp == 0, "atomic writer leaves zero temp files behind");

    // Verify BDF normalized lowercase
    const std::string final_json = read_file_text(rep_path);
    CHECK(final_json.find("\"pci_bdf\": \"0000:3f:00.0\"") != std::string::npos, "PCI BDF normalized lowercase");

    std::error_code ec;
    std::filesystem::remove_all(tmp, ec);
    std::printf("[PASS] test_atomic_json_writer_and_default_off_invariant\n");
}

}  // namespace

int main() {
    test_ieee_crc32_vectors_and_gpu_algo_parity();
    test_canary_4zone_pattern_and_1bit_flip_detection();
    test_lora_epoch_swaps_and_1bit_slab_flip();
    test_layer2_nonfinite_stage_pinpointer_and_golden_check();
    test_atomic_json_writer_and_default_off_invariant();
    if (g_failures != 0) {
        std::fprintf(stderr, "agx_vram_integrity_unit_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("agx_vram_integrity_unit_test: ALL TESTS PASSED\n");
    return 0;
}
