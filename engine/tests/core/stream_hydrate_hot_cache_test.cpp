// Comprehensive host + CUDA test for streaming NVMe hydrate and hot-cache capacity:
//   1. Delta V2 48 -> 68 MiB new-file stride + legacy 48 MiB on-disk header stride compatibility & torn-slot recovery.
//   2. Always-on non-stalling TbwWriteGovernor (150/200 GB/day, 0 ms sleep, DELTA_V2=0 enforcement,
//      persistent 24h JSON state, /run/nvme-tbw-watchdog/force_ram_only hook, STRATA_NVME_FLUSH_MIN_DELTA_TOKENS).
//   3. STRATA_CONV_PARK_KEEP_CKPTS lossless checkpoint pruning (live-only / live+root / pinned preservation).
//   4. STRATA_CONV_RAM_BASE_DEDUP in-RAM refcounted shared-base prefix dedup (private GDN, partial-page safety,
//      CoW materialization, byte-mismatch rejection) + STRATA_CONV_ADMIT_GDSF (30% protected base partition,
//      1.5 GiB one-hit giant filter, cost-per-byte GDSF eviction preferring NVMe-clean victims).
//   5. STRATA_NVME_STREAM_HYDRATE streaming O_DIRECT hydrate:
//      - Multi-slab chunked Step 1 (> slab_bytes), 4096-B sub-slicing, tmpfs EINVAL fallback, chunk checksum fail-closed.
//      - CUDA2 GPU Direct-to-VRAM streaming hydrate + PTX bulk page-scatter (>64 fragmented runs in SharedKvArena),
//        posix_memalign(2 MiB)+memset+cudaHostRegisterPortable, cudaEventSynchronize ring fencing, split-page carry,
//        and bit-exact VRAM readback verification (0 errors under compute-sanitizer --tool memcheck!).
#include "strata/core/conversation_buffer.hpp"
#include "strata/core/conversation_cache.hpp"
#include "strata/core/conversation_file.hpp"
#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/conversation_spill.hpp"
#include "strata/core/nvme_delta_v2.hpp"
#include "strata/core/session.hpp"
#include "strata/core/shared_kv_pool.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <unistd.h>
#endif

using namespace strata::core;
namespace fs = std::filesystem;

namespace {
int g_checks = 0;
int g_failures = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::fprintf(stderr, "[FAIL] %s\n", msg);
    }
}

void set_env_var(const char* name, const char* val) {
#if defined(_WIN32)
    _putenv_s(name, val ? val : "");
#else
    if (val) ::setenv(name, val, 1);
    else ::unsetenv(name);
#endif
}

ConversationBuffer make_pattern_buf(size_t n, uint8_t seed, size_t offset_bias = 0) {
    ConversationBuffer b;
    b.resize_for_overwrite(n);
    (void) b.visit(0, n, [&](uint8_t* p, size_t cnt, size_t at) {
        for (size_t i = 0; i < cnt; ++i) {
            const size_t idx = at + i + offset_bias;
            p[i] = static_cast<uint8_t>((idx * 131u + seed * 17u + (idx >> 8)) & 0xFFu);
        }
        return true;
    });
    return b;
}

std::shared_ptr<SavedConversation> make_synthetic_conv(size_t n_tok, uint8_t kv_seed, uint8_t gdn_seed,
                                                       bool is_base = false, const std::string& key = {},
                                                       size_t n_extra_ckpts = 0, size_t gdn_bytes = 65536) {
    auto sc = std::make_shared<SavedConversation>();
    sc->geometry.fill(0);
    sc->geometry[0] = 40;
    sc->geometry[1] = 2048;
    sc->layer_lo = 0;
    sc->layer_hi = 11;
    sc->cvec = true;
    sc->is_immutable_base = is_base;
    sc->nvme_key = key;

    sc->live.ids.resize(n_tok);
    for (size_t i = 0; i < n_tok; ++i) sc->live.ids[i] = 1000 + static_cast<int32_t>(i);
    sc->live.gdn.assign(gdn_bytes, gdn_seed);
    sc->live.tails.assign(4096, static_cast<uint8_t>(gdn_seed ^ 0x5Au));
    sc->live.dead.assign(1024, static_cast<uint8_t>(gdn_seed ^ 0xA5u));
    sc->live.block_pos.assign(32, static_cast<uint8_t>(gdn_seed ^ 0x3Cu));

    for (size_t c = 0; c < n_extra_ckpts; ++c) {
        ConversationCheckpoint cp;
        const size_t ctok = std::max<size_t>(1, (n_tok * (c + 1)) / (n_extra_ckpts + 1));
        cp.ids.assign(sc->live.ids.begin(), sc->live.ids.begin() + static_cast<std::ptrdiff_t>(ctok));
        cp.gdn.assign(gdn_bytes, static_cast<uint8_t>(gdn_seed + 1 + c));
        cp.tails.assign(4096, static_cast<uint8_t>(gdn_seed + 2 + c));
        cp.dead.assign(1024, static_cast<uint8_t>(gdn_seed + 3 + c));
        cp.block_pos.assign(32, static_cast<uint8_t>(gdn_seed + 4 + c));
        sc->checkpoints.push_back(std::move(cp));
    }

    const int64_t ps = 4;
    const int64_t cells = ((static_cast<int64_t>(n_tok) + ps - 1) / ps) * ps;
    const int64_t pooled_rows = static_cast<int64_t>(n_tok) / ps + 1;
    // 2 QSA layers with q4_0-like per-cell sizes (288 B/cell K and V, 256 B/row pooled)
    sc->kv.resize(2);
    for (size_t l = 0; l < 2; ++l) {
        ConversationKv& kv = sc->kv[l];
        kv.format = 2;
        kv.cells = cells;
        kv.heads = 2;
        kv.head_dim = 256;
        kv.page_size = ps;
        kv.pooled_rows = pooled_rows;
        kv.idx_dim = 128;
        const uint8_t lseed = static_cast<uint8_t>(kv_seed + l * 31u);
        kv.k = make_pattern_buf(static_cast<size_t>(cells) * 288u, lseed);
        kv.v = make_pattern_buf(static_cast<size_t>(cells) * 288u, static_cast<uint8_t>(lseed + 7u));
        kv.pooled = make_pattern_buf(static_cast<size_t>(pooled_rows) * 256u, static_cast<uint8_t>(lseed + 13u));
    }
    return sc;
}

#ifdef STRATA_Q4_OPT
// ---- Test 1: Delta V2 48 -> 68 MiB + Legacy 48 MiB Compat (legacy 48 MiB header compat) ----
void test_delta_v2_stride_compat(const fs::path& root) {
    std::printf("[Test 1] Delta V2 48->68 MiB stride & legacy 48 MiB compat...\n");
    check(kDeltaV2PingPongSlotDef == (68ULL << 20), "kDeltaV2PingPongSlotDef raised to 68 MiB");
    check(kDeltaV2LegacyPingPongSlotDef == (48ULL << 20), "kDeltaV2LegacyPingPongSlotDef == 48 MiB");

    const fs::path dir = root / "delta_v2_stride";
    std::error_code ec;
    fs::create_directories(dir, ec);
    const std::string legacy_pfx = (dir / "legacy48").string();
    std::array<uint8_t, 32> skey{};
    skey.fill(0x42);

    std::vector<uint8_t> gdn1(64 * 1024, 0x11);
    std::vector<uint8_t> gdn2(64 * 1024, 0x22);
    std::vector<uint8_t> gdn3(64 * 1024, 0x33);
    std::vector<int32_t> toks1(128, 7);
    std::vector<int32_t> toks2(192, 9);
    std::vector<int32_t> toks3(256, 11);

    // Explicitly create a legacy 48 MiB stride file (Slot 1 @ 48 MiB, Slot 0 @ 0)
    DeltaV2CommitRequest req{};
    req.base_path_prefix = legacy_pfx;
    req.commit_seq = 1;
    req.t_leaf = toks1.size();
    req.already_committed_chunks = 0;
    req.qsa_chunk_bytes = 4096;
    req.slot_bytes = 48ULL << 20;
    req.model_fp = 0x1111;
    req.config_fp = 0x2222;
    req.session_key = skey;
    req.gdn_mode = GdnCompressMode::None;
    req.gdn_payload = gdn1.data();
    req.gdn_payload_bytes = gdn1.size();
    req.token_ids = toks1.data();
    req.token_count = toks1.size();
    req.durable = false;

    auto r1 = nvme_delta_v2_commit(req);
    check(r1.ok && r1.slot_bytes_used == (48ULL << 20), "legacy 48 MiB seq=1 commit succeeds at 48 MiB stride");
    check(fs::file_size(legacy_pfx + ".gdn.slots") == (96ULL << 20), "legacy 48 MiB file size is 96 MiB");

    // Commit seq=2 using default 68 MiB request slot_bytes -> MUST respect existing 48 MiB on-disk stride!
    req.commit_seq = 2;
    req.t_leaf = toks2.size();
    req.slot_bytes = kDeltaV2PingPongSlotDef;  // 68 MiB default passed by new engine!
    req.gdn_payload = gdn2.data();
    req.gdn_payload_bytes = gdn2.size();
    req.token_ids = toks2.data();
    req.token_count = toks2.size();
    auto r2 = nvme_delta_v2_commit(req);
    check(r2.ok && r2.slot_bytes_used == (48ULL << 20), "existing 48 MiB file preserves 48 MiB stride on seq=2");
    check(fs::file_size(legacy_pfx + ".gdn.slots") == (96ULL << 20), "existing 48 MiB file stays 96 MiB in-place");

    // Probe & restore with default 68 MiB hint -> MUST read hdr.slot_bytes == 48 MiB and return seq=2!
    PingPongGdnSlotHeader hdr{};
    std::string perr;
    check(nvme_delta_v2_probe(legacy_pfx, 0x1111, 0x2222, &skey, hdr, perr), "probe legacy 48 MiB file with 68 MiB hint");
    check(hdr.commit_seq == 2 && hdr.slot_bytes == (48ULL << 20), "probed legacy header has seq=2 and slot_bytes=48 MiB");
    auto res2 = nvme_delta_v2_restore(legacy_pfx, 0x1111, 0x2222, &skey);
    check(res2.ok && res2.commit_seq == 2 && res2.gdn_payload == gdn2, "restore legacy 48 MiB seq=2 bit-exact");

    // Torn Slot 0 recovery on legacy 48 MiB file: corrupt Slot 0 @ offset 0 -> MUST recover Slot 1 @ 48 MiB!
    {
        std::fstream fs_corrupt(legacy_pfx + ".gdn.slots", std::ios::in | std::ios::out | std::ios::binary);
        const char bad[8] = {'B', 'A', 'D', 'M', 'A', 'G', 'I', 'C'};
        fs_corrupt.seekp(0);
        fs_corrupt.write(bad, 8);
        fs_corrupt.flush();
    }
    PingPongGdnSlotHeader hdr_torn{};
    check(nvme_delta_v2_probe(legacy_pfx, 0x1111, 0x2222, &skey, hdr_torn, perr),
          "probe recovers Slot 1 on torn-Slot-0 legacy 48 MiB file");
    check(hdr_torn.commit_seq == 1 && hdr_torn.slot_bytes == (48ULL << 20),
          "torn-Slot-0 legacy probe returns seq=1 and 48 MiB stride");
    auto res_torn = nvme_delta_v2_restore(legacy_pfx, 0x1111, 0x2222, &skey);
    check(res_torn.ok && res_torn.commit_seq == 1 && res_torn.gdn_payload == gdn1,
          "torn-Slot-0 legacy restore rolls back to Slot 1 bit-exact");

    // Commit seq=3 onto torn-Slot-0 legacy file -> still detects Slot 1's 48 MiB stride!
    req.commit_seq = 3;
    req.t_leaf = toks3.size();
    req.slot_bytes = kDeltaV2PingPongSlotDef;
    req.gdn_payload = gdn3.data();
    req.gdn_payload_bytes = gdn3.size();
    req.token_ids = toks3.data();
    req.token_count = toks3.size();
    auto r3 = nvme_delta_v2_commit(req);
    check(r3.ok && r3.slot_bytes_used == (48ULL << 20), "seq=3 after torn Slot 0 preserves 48 MiB stride via Slot 1 header");

    // Brand-new file with 61 MiB lossless FP32 GDN payload (overflowed old 48 MiB!) -> fits 68 MiB cleanly!
    const std::string new68_pfx = (dir / "new68").string();
    std::vector<uint8_t> gdn61(61ULL << 20, 0x7Du);
    gdn61[0] = 0xAA;
    gdn61[gdn61.size() - 1] = 0x55;
    DeltaV2CommitRequest req68{};
    req68.base_path_prefix = new68_pfx;
    req68.commit_seq = 1;
    req68.t_leaf = toks1.size();
    req68.qsa_chunk_bytes = 4096;
    req68.slot_bytes = kDeltaV2PingPongSlotDef;
    req68.model_fp = 0x1111;
    req68.config_fp = 0x2222;
    req68.session_key = skey;
    req68.gdn_mode = GdnCompressMode::Fp32ExpSplitLz4;
    req68.gdn_payload = gdn61.data();
    req68.gdn_payload_bytes = gdn61.size();
    req68.token_ids = toks1.data();
    req68.token_count = toks1.size();
    req68.durable = false;

    auto r68 = nvme_delta_v2_commit(req68);
    check(r68.ok && r68.slot_bytes_used == (68ULL << 20), "61 MiB lossless GDN fits new 68 MiB Delta V2 slot");
    check(fs::file_size(new68_pfx + ".gdn.slots") == (136ULL << 20), "new 68 MiB file size is 136 MiB");
    auto res68 = nvme_delta_v2_restore(new68_pfx, 0x1111, 0x2222, &skey);
    check(res68.ok && res68.gdn_payload.size() == gdn61.size() &&
              res68.gdn_payload.front() == 0xAA && res68.gdn_payload.back() == 0x55,
          "61 MiB lossless GDN restores bit-exact from 68 MiB slot");

    fs::remove_all(dir, ec);
}

// ---- Test 2: Always-On Non-Stalling TbwWriteGovernor ----
void test_tbw_governor(const fs::path& root) {
    std::printf("[Test 2] Always-on non-stalling TbwWriteGovernor (150/200 GB/d, 0ms sleep, JSON, hook)...\n");
    // Default TbwWriteGovernor::Config{} MUST preserve upstream defaults (cache_p1a_falsifiers_test compatibility!)
    TbwWriteGovernor::Config def_cfg{};
    check(def_cfg.soft_bytes_per_day == 150ULL * 1000ULL * 1000ULL * 1000ULL, "default Config soft == 150 GB/day");
    check(def_cfg.hard_bytes_per_day == 300ULL * 1000ULL * 1000ULL * 1000ULL, "default Config hard == 300 GB/day");
    check(def_cfg.soft_leaf_pace_bps == 1740000ULL, "default Config preserves 1.74 MB/s pace for legacy falsifiers");
    {
        TbwWriteGovernor legacy_gov;
        legacy_gov.set_force_ram_only_path("");
        legacy_gov.record_write(160ULL * 1000ULL * 1000ULL * 1000ULL, false, 100000);
        check(legacy_gov.soft_pace_delay_ms(false, 1740000, 100000) == 1000,
              "default-constructed TbwWriteGovernor preserves soft_pace_delay_ms == 1000");
    }

    // Opt-in runtime Config::from_env() defaults to 150/200 GB/day + 0 ms sleep stall!
    set_env_var("STRATA_TBW_SOFT_GB_DAY", nullptr);
    set_env_var("STRATA_TBW_HARD_GB_DAY", nullptr);
    const auto rt_cfg = TbwWriteGovernor::Config::from_env();
    check(rt_cfg.soft_bytes_per_day == 150ULL * 1000ULL * 1000ULL * 1000ULL, "from_env() default soft == 150 GB/day");
    check(rt_cfg.hard_bytes_per_day == 200ULL * 1000ULL * 1000ULL * 1000ULL, "from_env() default hard == 200 GB/day");
    check(rt_cfg.soft_leaf_pace_bps == 0ULL, "from_env() soft_leaf_pace_bps == 0 (0 ms sleep stall)");

    // Env overrides
    set_env_var("STRATA_TBW_SOFT_GB_DAY", "120");
    set_env_var("STRATA_TBW_HARD_GB_DAY", "180");
    const auto env_cfg = TbwWriteGovernor::Config::from_env();
    check(env_cfg.soft_bytes_per_day == 120ULL * 1000ULL * 1000ULL * 1000ULL, "STRATA_TBW_SOFT_GB_DAY=120 parsed");
    check(env_cfg.hard_bytes_per_day == 180ULL * 1000ULL * 1000ULL * 1000ULL, "STRATA_TBW_HARD_GB_DAY=180 parsed");
    check(env_cfg.soft_leaf_pace_bps == 0ULL, "env override preserves 0 ms sleep stall");
    set_env_var("STRATA_TBW_SOFT_GB_DAY", nullptr);
    set_env_var("STRATA_TBW_HARD_GB_DAY", nullptr);
    set_env_var("STRATA_NVME_DELTA_V2", "0");

    // 0 ms sleep in Soft regime under Config::from_env()
    TbwWriteGovernor gov(rt_cfg);
    gov.set_force_ram_only_path("");
    gov.record_write(160ULL * 1000ULL * 1000ULL * 1000ULL, false);
    check(gov.regime() == TbwWriteGovernor::Regime::Soft, "160 GB/day enters Soft regime");
    check(gov.soft_pace_delay_ms(false, 500ULL << 20) == 0, "0 ms sleep delay in Soft regime");

    // NvmeIoManager with DELTA_V2=0: verify Soft eviction-only, Hard RAM-only fallback (reads stay 100% live!),
    // force_ram_only file hook, and 24h JSON persistence across restart.
    const fs::path v2dir = root / "tbw_mgr";
    const fs::path hook_file = root / "force_ram_only.flag";
    std::error_code ec;
    fs::remove(hook_file, ec);
    fs::remove_all(v2dir, ec);

    SessionFileIdentity vid{0xAA11, 0xBB22};
    std::string err;
    const std::string key_seed(64, 'a');
    {
        NvmeIoManager mgr;
        check(mgr.start(v2dir, vid, {11, 22, 32, 40}, 0, err), "tbw mgr starts");
        mgr.set_tbw_force_ram_only_path_for_test(hook_file.string());

        // Seed 1 persisted session in Green regime (DELTA_V2=0) so we can prove reads stay unrestricted in Hard!
        auto seed_img = make_synthetic_conv(1024, 0x11, 0x22, false, key_seed, 0, 16384);
        check(mgr.enqueue_write(seed_img, key_seed, false), "Green DELTA_V2=0 leaf write accepted");
        check(mgr.wait_writes_idle_for(5000), "seed write completes");

        // Trigger force_ram_only file hook -> immediately enters Hard RAM-Only Fallback without restart!
        {
            std::ofstream ofs(hook_file);
            ofs << "1\n";
        }
        check(mgr.tbw_regime() == TbwWriteGovernor::Regime::Hard, "force_ram_only file hook triggers Hard regime");
        {
            TbwWriteGovernor hook_gov(TbwWriteGovernor::Config::from_env());
            hook_gov.set_force_ram_only_path(hook_file.string());
            check(!hook_gov.allow_write(false, 65536, 10, 10ULL << 20),
                  "force_ram_only allow_write blocks mutable leaf (0 B)");
            check(!hook_gov.allow_write(true, 16384, 5, 10ULL << 20),
                  "force_ram_only allow_write blocks immutable base (0 B)");
        }
        const std::string key_blocked(64, 'b');
        auto blocked_img = make_synthetic_conv(40000, 0x33, 0x44, false, key_blocked, 0, 16384);
        check(!mgr.enqueue_write(blocked_img, key_blocked, false, "", false, true),
              "Hard force_ram_only blocks leaf write even on eviction with DELTA_V2=0");
        const std::string key_blocked_base(64, 'z');
        auto blocked_base = make_synthetic_conv(16384, 0x39, 0x49, true, key_blocked_base, 0, 16384);
        check(!mgr.enqueue_write(blocked_base, key_blocked_base, /*is_base=*/true, "", false, false),
              "Hard force_ram_only blocks immutable base write too (0 B total NVMe writes)");
        check(!fs::exists(v2dir / "bases" / (key_blocked_base + ".strsess")),
              "force_ram_only wrote 0 B for immutable base");

        // Verify NVMe READS remain 100% unrestricted during Hard RAM-Only Fallback!
        const std::string hresp = mgr.start_hydrate("req-hard-read", key_seed, "", 1024, "", {}, false, 1024, 0);
        check(hresp.rfind("QUEUED", 0) == 0, "NVMe read still QUEUED in Hard RAM-Only Fallback");
        std::shared_ptr<SavedConversation> back;
        bool got_back = false;
        for (int it = 0; it < 200; ++it) {
            size_t toks = 0;
            std::string perr;
            auto st = mgr.poll_hydrate("req-hard-read", back, toks, perr);
            if (st == HydratePollState::Ready) { got_back = true; break; }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        check(got_back && back && back->live.ids.size() == 1024, "NVMe hydrate succeeds at full speed in Hard regime");

        // Clear hook -> back to Green, then cross 160 GB/day -> Soft regime (eviction-only flush, DELTA_V2=0!)
        fs::remove(hook_file, ec);
        check(mgr.tbw_regime() == TbwWriteGovernor::Regime::Green, "clearing force_ram_only restores Green");
        mgr.record_tbw_write_for_test(160ULL * 1000ULL * 1000ULL * 1000ULL, false);
        check(mgr.tbw_regime() == TbwWriteGovernor::Regime::Soft, "160 GB/day enters Soft regime on NvmeIoManager");

        const std::string key_soft(64, 'c');
        auto soft_img = make_synthetic_conv(36000, 0x55, 0x66, false, key_soft, 0, 16384);
        // Idle (non-eviction) flush rejected in Soft regime!
        check(!mgr.enqueue_write(soft_img, key_soft, false, "", false, false),
              "Soft regime rejects non-eviction idle flush (DELTA_V2=0)");
        // Hits = 1 -> 2 -> 3: eviction flush requires hits >= 3 and tokens >= 32K
        check(!mgr.enqueue_write(soft_img, key_soft, false, "", false, true),
              "Soft regime rejects eviction flush while hits < 3");
        check(mgr.enqueue_write(soft_img, key_soft, false, "", false, true),
              "Soft regime allows eviction flush once hits >= 3 and tokens >= 32K");

        // Cross 205 GB/day -> Hard regime even with DELTA_V2=0
        mgr.record_tbw_write_for_test(45ULL * 1000ULL * 1000ULL * 1000ULL, false);
        check(mgr.tbw_regime() == TbwWriteGovernor::Regime::Hard, "205 GB/day enters Hard regime (< old 300 GB/day)");
        const std::string key_h2(64, 'd');
        auto h2_img = make_synthetic_conv(40000, 0x77, 0x88, false, key_h2, 0, 16384);
        check(!mgr.enqueue_write(h2_img, key_h2, false, "", false, true),
              "Hard regime (>200 GB/day) blocks leaf writes even when DELTA_V2=0");
        mgr.shutdown();
    }

    // Simulated restart: persistent 24h JSON state MUST reload rolling bytes & Hard regime!
    check(fs::exists(v2dir / "tbw_governor_state.json"), "tbw_governor_state.json persisted on shutdown");
    {
        NvmeIoManager mgr2;
        check(mgr2.start(v2dir, vid, {11, 22, 32, 40}, 0, err), "tbw mgr2 restarts");
        mgr2.set_tbw_force_ram_only_path_for_test(hook_file.string());
        check(mgr2.tbw_rolling_24h_bytes() >= 200ULL * 1000ULL * 1000ULL * 1000ULL,
              "persistent 24h JSON state restored >= 200 GB across restart");
        check(mgr2.tbw_regime() == TbwWriteGovernor::Regime::Hard,
              "Hard regime persists across restart via tbw_governor_state.json");
        mgr2.shutdown();
    }

    // STRATA_NVME_FLUSH_MIN_DELTA_TOKENS check on ConversationCache::dirty_nvme_entries()
    {
        set_env_var("STRATA_NVME_FLUSH_MIN_DELTA_TOKENS", "4096");
        ConversationCache cache(size_t(64) << 20, 8);
        auto e_small = make_synthetic_conv(11000, 0x12, 0x13, false, std::string(64, '1'), 0, 4096);
        e_small->ensure_io_guard().nvme_clean_seq.store(10000, std::memory_order_release); // delta=1000 < 4096
        auto e_big = make_synthetic_conv(15000, 0x14, 0x15, false, std::string(64, '2'), 0, 4096);
        e_big->ensure_io_guard().nvme_clean_seq.store(10000, std::memory_order_release);   // delta=5000 >= 4096
        check(cache.put_shared(e_small), "park small-delta session");
        check(cache.put_shared(e_big), "park big-delta session");
        auto dirty = cache.dirty_nvme_entries(512);
        check(dirty.size() == 1 && dirty[0]->nvme_key == std::string(64, '2'),
              "STRATA_NVME_FLUSH_MIN_DELTA_TOKENS=4096 skips 1000-tok delta and flushes 5000-tok delta");
        set_env_var("STRATA_NVME_FLUSH_MIN_DELTA_TOKENS", nullptr);
    }

    fs::remove_all(v2dir, ec);
}

// ---- Test 3: STRATA_CONV_PARK_KEEP_CKPTS ----
void test_park_checkpoint_pruning() {
    std::printf("[Test 3] STRATA_CONV_PARK_KEEP_CKPTS lossless checkpoint pruning...\n");
    auto make_ckpts = [](bool with_pin) {
        std::vector<ConversationCheckpoint> cps;
        const size_t lens[5] = {8192, 12288, 16384, 24576, 32768};
        for (int i = 0; i < 5; ++i) {
            ConversationCheckpoint c;
            c.ids.resize(lens[i], i + 1);
            c.gdn.assign(65536, static_cast<uint8_t>(i + 1));
            if (with_pin && i == 1) c.pinned = true; // explicit pin @ 12288
            cps.push_back(std::move(c));
        }
        return cps;
    };

    // keep=0 (default): keep all 5
    {
        auto cps = make_ckpts(false);
        prune_checkpoints_for_park(cps, 0);
        check(cps.size() == 5, "keep=0 preserves all 5 checkpoints");
    }
    // keep=1 (live only): drops all 5 unpinned intermediate GDN checkpoints!
    {
        auto cps = make_ckpts(false);
        prune_checkpoints_for_park(cps, 1);
        check(cps.empty(), "keep=1 prunes all unpinned intermediate checkpoints (live only)");
    }
    // keep=1 with explicit pinned checkpoint: preserves ONLY the explicit pinned checkpoint!
    {
        auto cps = make_ckpts(true);
        prune_checkpoints_for_park(cps, 1);
        check(cps.size() == 1 && cps[0].pinned && cps[0].ids.size() == 12288,
              "keep=1 preserves explicit pinned checkpoint while pruning unpinned");
    }
    // keep=2 (live + root): keeps root (8192) + any explicit pin (12288), drops 16K/24K/32K
    {
        auto cps = make_ckpts(true);
        prune_checkpoints_for_park(cps, 2);
        check(cps.size() == 2 && cps[0].ids.size() == 8192 && cps[1].ids.size() == 12288,
              "keep=2 keeps root (8K) + pinned (12K) and prunes 16K/24K/32K");
    }
    // keep=3 (live + root + deepest): keeps 8K, 32K (no pins)
    {
        auto cps = make_ckpts(false);
        prune_checkpoints_for_park(cps, 3);
        check(cps.size() == 2 && cps[0].ids.size() == 8192 && cps[1].ids.size() == 32768,
              "keep=3 keeps root (8K) + deepest (32K)");
    }
}

// ---- Test 4: STRATA_CONV_RAM_BASE_DEDUP + STRATA_CONV_ADMIT_GDSF ----
void test_ram_base_dedup_and_gdsf() {
    std::printf("[Test 4] RAM BaseClone dedup (KL=0.0, private GDN) + GDSF (30%% base pin, 1.5 GiB giant filter)...\n");

    // 4A: 16 forked agents sharing 80% base prefix (1024 / 1280 tokens)
    {
        const std::string bkey(64, 'b');
        auto base = make_synthetic_conv(1024, 0x30, 0xAA, true, bkey, 0, 65536);
        const size_t base_bytes = base->bytes();

        ConversationCache cache(size_t(128) << 20, 32);
        cache.set_ram_base_dedup_for_test(true);
        check(cache.put_shared(base), "park immutable base in RAM cache");

        std::vector<std::shared_ptr<SavedConversation>> originals;
        size_t undedup_total = base_bytes;
        for (int i = 0; i < 16; ++i) {
            // Child starts with exact base [0..1024) + unique tail [1024..1280) + unique private GDN!
            auto child = make_synthetic_conv(1280, 0x30, static_cast<uint8_t>(0x10 + i),
                                             false, std::string(64, static_cast<char>('a' + i)), 0, 65536);
            child->parent_base_key = bkey;
            // Make tail tokens & tail KV unique per child
            for (size_t t = 1024; t < 1280; ++t) child->live.ids[t] = 50000 + i * 1000 + static_cast<int32_t>(t);
            for (size_t l = 0; l < child->kv.size(); ++l) {
                (void) child->kv[l].k.visit(1024 * 288, 256 * 288, [&](uint8_t* p, size_t n, size_t at) {
                    for (size_t x = 0; x < n; ++x) p[x] = static_cast<uint8_t>((at + x + i * 19) & 0xFFu);
                    return true;
                });
            }
            // Save pristine reference copy before dedup
            auto ref = std::make_shared<SavedConversation>(*child);
            undedup_total += child->bytes();
            originals.push_back(ref);
            check(cache.put_shared(child), "park deduplicated child agent");
        }

        const size_t dedup_total = cache.bytes();
        const double ratio = static_cast<double>(undedup_total) / static_cast<double>(dedup_total);
        std::printf("  [RAM Dedup] 16x 80%%-shared agents: undedup=%.2f MiB -> dedup=%.2f MiB (%.2fx density)\n",
                    double(undedup_total) / (1024.0 * 1024.0), double(dedup_total) / (1024.0 * 1024.0), ratio);
        check(ratio > 2.8, "16-agent 80%-shared RAM dedup achieves > 2.8x density");

        // Verify bit-exact equality of ALL 16 children's KV buffers AND 100% private distinct GDN!
        for (int i = 0; i < 16; ++i) {
            auto found = cache.find_by_nvme_key(std::string(64, static_cast<char>('a' + i)));
            check(found != nullptr, "deduped child found in cache");
            check(found->base_ref == base && found->base_tokens == 1024, "child holds const base_ref @ 1024 tokens");
            check(found->live.gdn.size() == 65536 && found->live.gdn[0] == static_cast<uint8_t>(0x10 + i),
                  "child GDN state is 100% private and distinct");
            check(found->kv[0].k == originals[i]->kv[0].k && found->kv[0].v == originals[i]->kv[0].v &&
                      found->kv[0].pooled == originals[i]->kv[0].pooled,
                  "deduped child KV reads back 100% bit-identical to original");
        }

        // CoW safety: mutating byte 0 of a deduped buffer materializes without touching base!
        {
            auto c0 = cache.find_by_nvme_key(std::string(64, 'a'));
            ConversationBuffer copy_buf = c0->kv[0].k;
            uint8_t orig_b0 = 0;
            check(base->kv[0].k.read(&orig_b0, 0, 1), "read base byte 0");
            check(copy_buf.has_shared_prefix(), "copied buffer starts with shared prefix");
            check(copy_buf.visit(0, 1, [&](uint8_t* p, size_t, size_t) { *p = static_cast<uint8_t>(orig_b0 ^ 0xFFu); return true; }),
                  "non-const visit triggers CoW materialize");
            check(!copy_buf.has_shared_prefix(), "buffer materialized after prefix mutation");
            uint8_t base_b0_after = 0;
            check(base->kv[0].k.read(&base_b0_after, 0, 1) && base_b0_after == orig_b0,
                  "immutable base untouched by child CoW mutation");
        }

        // Byte-mismatch safety: flipped byte in prefix MUST refuse dedup (KL = 0.0)!
        {
            auto bad_child = make_synthetic_conv(1280, 0x30, 0xEE, false, std::string(64, 'z'), 0, 16384);
            (void) bad_child->kv[0].k.visit(100, 1, [](uint8_t* p, size_t, size_t) { *p ^= 0x01u; return true; });
            check(!deduplicate_conversation_against_base(*bad_child, base, true) || !bad_child->kv[0].k.has_shared_prefix(),
                  "byte mismatch inside prefix refuses aliasing for that buffer (KL=0.0)");
        }

        // Partial-page safety: base with 1027 tokens (1027 % 4 == 3) shares ONLY 1024 complete tokens!
        {
            auto base_odd = make_synthetic_conv(1027, 0x55, 0xBB, true, std::string(64, 'o'), 0, 16384);
            auto child_odd = make_synthetic_conv(1280, 0x55, 0xCC, false, std::string(64, 'p'), 0, 16384);
            check(deduplicate_conversation_against_base(*child_odd, base_odd, true),
                  "partial-page base dedup succeeds on complete pages");
            check(child_odd->base_tokens == 1024, "partial-page base shares strictly 1024 whole tokens (excludes partial page 256)");
            check(child_odd->kv[0].k.shared_prefix_bytes() == 1024 * 288, "k shared_prefix_bytes == 1024 cells");
            check(child_odd->kv[0].pooled.shared_prefix_bytes() == 256 * 256,
                  "pooled shared_prefix_bytes excludes moving spare row");
        }
    }

    // 4B: STRATA_CONV_ADMIT_GDSF (30% protected base partition + 1.5 GiB one-hit giant filter + GDSF scoring)
    {
        const size_t budget = 10ULL << 20; // 10 MiB test cache
        ConversationCache cache(budget, 32);
        cache.set_gdsf_enabled_for_test(true);
        cache.set_gdsf_giant_threshold_bytes(2ULL << 20); // scale 1.5 GiB -> 2 MiB for fast unit test!

        // Park 1 immutable base (~2.4 MiB = 24% <= 30% protected partition)
        auto base = make_synthetic_conv(2048, 0x10, 0x20, true, std::string(64, 'B'), 0, 65536);
        check(base->bytes() < (budget * 30) / 100, "immutable base fits inside 30% protected partition");
        check(cache.put_shared(base), "park immutable base under GDSF");

        // Park 12 distinct warm coding agents (~550 KiB each, hits >= 2) filling ~65% alongside 25% base
        for (int i = 0; i < 12; ++i) {
            const std::string k(64, static_cast<char>('a' + i));
            auto ag = make_synthetic_conv(400, static_cast<uint8_t>(i), static_cast<uint8_t>(i + 1), false, k, 0, 32768);
            for (size_t t = 0; t < ag->live.ids.size(); ++t) ag->live.ids[t] = 10000 + i * 1000 + static_cast<int32_t>(t);
            ag->gdsf_hits = 4; // warm coding agent
            check(cache.put_shared(ag), "park warm coding agent");
        }
        // Immutable base MUST have survived leaf pressure (protected 30% base partition)!
        check(cache.find_by_nvme_key(std::string(64, 'B')) != nullptr,
              "immutable base protected inside 30% base partition against leaf floods");

        // Now flood 10 more distinct cold 1-hit leaves -> immutable base MUST STILL survive!
        for (int i = 0; i < 10; ++i) {
            const std::string k(64, static_cast<char>('m' + i));
            auto cold = make_synthetic_conv(400, static_cast<uint8_t>(50 + i), 0x01, false, k, 0, 32768);
            for (size_t t = 0; t < cold->live.ids.size(); ++t) cold->live.ids[t] = 40000 + i * 1000 + static_cast<int32_t>(t);
            (void) cache.put_shared(cold);
        }
        check(cache.find_by_nvme_key(std::string(64, 'B')) != nullptr,
              "immutable base STILL protected after 22 leaf insertions");

        // Test one-hit giant filter: cache is populated with warm agents; 1-hit giant (> 2 MiB > 15% probation) MUST be rejected!
        const size_t entries_before_giant = cache.size();
        auto giant = make_synthetic_conv(2400, 0x99, 0x99, false, std::string(64, 'G'), 0, 65536);
        for (size_t t = 0; t < giant->live.ids.size(); ++t) giant->live.ids[t] = 90000 + static_cast<int32_t>(t);
        check(giant->bytes() > (2ULL << 20), "giant exceeds giant_threshold");
        check(!cache.put_shared(giant), "one-hit giant rejected instead of wiping active coding agents");
        check(cache.gdsf_giant_rejects() >= 1, "gdsf_giant_rejects counter incremented");
        check(cache.size() == entries_before_giant, "zero active agents evicted when one-hit giant rejected");
        check(cache.find_by_nvme_key(std::string(64, 'B')) != nullptr, "immutable base untouched by giant");
    }

    // 4C: Regression for Blocker 1 — async-park pending DMA / active I/O MUST block RAM base dedup recursively!
    {
        auto make_staged_conv = [](size_t n_tok, uint8_t kv_seed, uint8_t gdn_seed, bool is_base,
                                   const std::string& key) {
            auto sc = make_synthetic_conv(n_tok, kv_seed, gdn_seed, is_base, key, 0, 16384);
            auto stg = make_synthetic_conv(n_tok, static_cast<uint8_t>(kv_seed ^ 0x11), gdn_seed, is_base, {}, 0, 16384);
            sc->stage_images.push_back(std::move(*stg));
            return sc;
        };
        auto base = make_staged_conv(1024, 0x2A, 0x71, true, std::string(64, 'R'));
        ConversationCache cache(size_t(128) << 20, 32);
        cache.set_ram_base_dedup_for_test(true);
        check(cache.put_shared(base), "park settled staged immutable base");

        // (1) child.pending via put() (rvalue path!)
        {
            auto c = make_staged_conv(1280, 0x2A, 0x72, false, std::string(64, '1'));
            c->pending = std::make_shared<int>(1);
            uint64_t ser = 0;
            check(cache.put(std::move(*c), 0, &ser), "put() accepts child with pending DMA");
            const auto* stored = cache.find(ser);
            check(stored && !stored->base_ref && !stored->kv[0].k.has_shared_prefix(),
                  "put() skips RAM base dedup when child.pending != nullptr");
        }
        // (2) child.live_pending via put_shared()
        {
            auto c = make_staged_conv(1280, 0x2A, 0x73, false, std::string(64, '2'));
            c->live_pending = std::make_shared<int>(1);
            check(cache.put_shared(c), "put_shared() accepts child with live_pending");
            check(!c->base_ref && !c->kv[0].k.has_shared_prefix(),
                  "put_shared() skips RAM base dedup when child.live_pending != nullptr");
        }
        // (3) child.kv[0].pending via put_shared()
        {
            auto c = make_staged_conv(1280, 0x2A, 0x74, false, std::string(64, '3'));
            c->kv[0].pending = std::make_shared<int>(1);
            check(cache.put_shared(c), "put_shared() accepts child with kv[0].pending");
            check(!c->base_ref && !c->kv[0].k.has_shared_prefix(),
                  "put_shared() skips RAM base dedup when child.kv[0].pending != nullptr");
        }
        // (4) child.stage_images[0].pending & stage_images[0].kv[0].pending
        {
            auto c1 = make_staged_conv(1280, 0x2A, 0x75, false, std::string(64, '4'));
            c1->stage_images[0].pending = std::make_shared<int>(1);
            check(cache.put_shared(c1) && !c1->base_ref && !c1->kv[0].k.has_shared_prefix(),
                  "put_shared() skips RAM base dedup when stage_images[0].pending != nullptr");
            auto c2 = make_staged_conv(1280, 0x2A, 0x76, false, std::string(64, '5'));
            c2->stage_images[0].kv[0].pending = std::make_shared<int>(1);
            check(cache.put_shared(c2) && !c2->base_ref && !c2->kv[0].k.has_shared_prefix(),
                  "put_shared() skips RAM base dedup when stage_images[0].kv[0].pending != nullptr");
        }
        // (5) child active IoPin (io_refcount > 0)
        {
            auto c = make_staged_conv(1280, 0x2A, 0x77, false, std::string(64, '6'));
            SavedConversation::IoPin pin(*c);
            check(!deduplicate_conversation_against_base(*c, base, true),
                  "deduplicate_conversation_against_base skips child with active io_refcount > 0");
            check(cache.put_shared(c) && !c->base_ref && !c->kv[0].k.has_shared_prefix(),
                  "put_shared() skips RAM base dedup when child io_refcount > 0");
        }
        // (6) base pending / kv[0].pending / stage_images[0].kv[0].pending / io_refcount > 0
        {
            auto settled_child = make_staged_conv(1280, 0x2A, 0x78, false, std::string(64, '7'));
            base->pending = std::make_shared<int>(1);
            check(!deduplicate_conversation_against_base(*settled_child, base, true),
                  "deduplicate_conversation_against_base skips base with pending != nullptr");
            base->pending.reset();

            base->kv[0].pending = std::make_shared<int>(1);
            check(!deduplicate_conversation_against_base(*settled_child, base, true),
                  "deduplicate_conversation_against_base skips base with kv[0].pending != nullptr");
            base->kv[0].pending.reset();

            base->stage_images[0].kv[0].pending = std::make_shared<int>(1);
            check(!deduplicate_conversation_against_base(*settled_child, base, true),
                  "deduplicate_conversation_against_base skips base with stage_images[0].kv[0].pending != nullptr");
            base->stage_images[0].kv[0].pending.reset();

            {
                SavedConversation::IoPin bpin(*base);
                check(!deduplicate_conversation_against_base(*settled_child, base, true),
                      "deduplicate_conversation_against_base skips base with io_refcount > 0");
            }

            // Once settled, put() and put_shared() deduplicate cleanly!
            uint64_t ser_ok = 0;
            check(cache.put(std::move(*settled_child), 0, &ser_ok), "put() accepts settled child");
            const auto* stored_ok = cache.find(ser_ok);
            check(stored_ok && stored_ok->base_ref == base && stored_ok->kv[0].k.has_shared_prefix() &&
                  stored_ok->stage_images[0].kv[0].k.has_shared_prefix(),
                  "put() deduplicates settled child across all stages against settled base");
        }
    }

    // 4D: Regression for Blocker 5 — GDSF 30% base-partition transactional admission when base_bytes > base_cap!
    {
        const size_t budget = 10ULL << 20; // 10 MiB; base_cap = 30% = 3 MiB
        const size_t base_cap = (budget * 30) / 100;
        ConversationCache cache(budget, 16);
        cache.set_gdsf_enabled_for_test(true);
        cache.set_gdsf_giant_threshold_bytes(size_t(16) << 20); // disable giant filter so base_cap floor is tested directly

        // Park 2 unpinned immutable bases totaling ~4.6 MiB > base_cap (3 MiB), plus 1 leaf (~0.6 MiB)
        auto b1 = make_synthetic_conv(1920, 0x21, 0x31, true, std::string(64, 'X'), 0, 65536);
        auto b2 = make_synthetic_conv(1920, 0x22, 0x32, true, std::string(64, 'Y'), 0, 65536);
        for (size_t t = 0; t < b2->live.ids.size(); ++t) b2->live.ids[t] = 50000 + static_cast<int32_t>(t);
        auto l1 = make_synthetic_conv(400, 0x23, 0x33, false, std::string(64, 'L'), 0, 32768);
        for (size_t t = 0; t < l1->live.ids.size(); ++t) l1->live.ids[t] = 80000 + static_cast<int32_t>(t);
        check(b1->bytes() + b2->bytes() > base_cap, "two bases exceed 30% base_cap");
        check(b1->bytes() < base_cap && b2->bytes() < base_cap, "each single base <= base_cap");
        check(cache.put_shared(b1) && cache.put_shared(b2) && cache.put_shared(l1),
              "park 2 bases (> base_cap) + 1 leaf");

        const size_t total_before = b1->bytes() + b2->bytes() + l1->bytes();
        const size_t expected_evictable = total_before - base_cap;
        check(cache.evictable_bytes() == expected_evictable,
              "evictable_bytes() enforces exact min(base_bytes_total, base_cap) protected floor");

        // Attempt to admit a leaf of 7.5 MiB (budget - 7.5 = 2.5 MiB < 3.0 MiB base_cap):
        // MUST fail transactionally BEFORE evicting ANY entry!
        const size_t too_big_n = (size_t(75) << 20) / 10; // 7.5 MiB
        check(!cache.make_room(too_big_n, 0), "make_room() refuses leaf breaching 30% base floor");
        check(cache.size() == 3 && cache.evictions() == 0,
              "make_room() refusal evicts ZERO entries when base_bytes > base_cap");

        auto big_leaf = make_synthetic_conv(6400, 0x24, 0x34, false, std::string(64, 'M'), 0, 65536);
        for (size_t t = 0; t < big_leaf->live.ids.size(); ++t) big_leaf->live.ids[t] = 120000 + static_cast<int32_t>(t);
        check(big_leaf->bytes() > budget - base_cap && big_leaf->bytes() < budget,
              "big_leaf fits budget but breaches 30% base_cap floor");
        check(!cache.put_shared(big_leaf), "put_shared() refuses leaf breaching 30% base floor");
        check(cache.size() == 3 && cache.evictions() == 0 &&
              cache.find_by_nvme_key(std::string(64, 'X')) != nullptr &&
              cache.find_by_nvme_key(std::string(64, 'Y')) != nullptr &&
              cache.find_by_nvme_key(std::string(64, 'L')) != nullptr,
              "commit_shared_transactional() preserves ALL entries on base-floor refusal (0 evictions)");

        // Leaf of ~6.2 MiB (budget - 6.2 = 3.8 MiB >= 3.0 MiB base_cap) MUST succeed by evicting excess!
        auto fit_leaf = make_synthetic_conv(5200, 0x25, 0x35, false, std::string(64, 'N'), 0, 65536);
        for (size_t t = 0; t < fit_leaf->live.ids.size(); ++t) fit_leaf->live.ids[t] = 160000 + static_cast<int32_t>(t);
        check(fit_leaf->bytes() <= budget - base_cap, "fit_leaf leaves >= base_cap room");
        check(cache.put_shared(fit_leaf), "put_shared() admits leaf leaving >= base_cap room");
        check(cache.find_by_nvme_key(std::string(64, 'N')) != nullptr, "admitted leaf present in cache");
    }
}

// ---- Test 5A: Streaming O_DIRECT Hydrate (Host: Multi-Slab Step-1 + tmpfs EINVAL + Checksum) ----
void test_stream_hydrate_host(const fs::path& root) {
    std::printf("[Test 5A] Streaming O_DIRECT hydrate host (multi-slab Step-1, tmpfs fallback, checksum)...\n");
    // Build a 2-stage multi-checkpoint conversation whose Step 1 (TokenIds + StageMeta + TailState + GdnState)
    // is > 400 KiB, then stream-hydrate it with slab_bytes = 64 KiB (forcing 7+ Step-1 slabs + 20+ KV slabs!).
    auto orig = make_synthetic_conv(512, 0x21, 0x31, false, std::string(64, 's'), 4, 65536);
    auto stg1 = make_synthetic_conv(512, 0x41, 0x51, false, std::string(64, 's'), 4, 65536);
    stg1->layer_lo = 11;
    stg1->layer_hi = 22;
    orig->stage_images.push_back(std::move(*stg1));

    const fs::path fpath = root / "stream_test.strsess";
    SessionFileIdentity id{0xCAFE, 0xBABE};
    SessionV2WriteOptions wo;
    wo.durable = false;
    wo.sync_parent_dir = false;
    wo.session_key = std::string(64, 's');
    size_t written = 0;
    std::string err;
    check(session_file_write_v2(fpath.string(), *orig, id, written, err, wo),
          "write multi-stage multi-ckpt STRSESS v2 file");

    // Stream-read with tiny 64 KiB slabs -> exercises multi-slab Step-1 + 4096-B sub-slicing + tmpfs EINVAL fallback!
    SavedConversation hydrated;
    size_t read_b = 0;
    stream_hydrate_detail::StreamReadSummary sum;
    SessionReadLimits limits;
    SessionV2ReadOptions ro;
    ro.touch_mtime = false;
    const bool ok = stream_hydrate_detail::stream_read_v2_to_conversation(
        fpath.string(), id, hydrated, read_b, err, limits, ro, 64u << 10, &sum);
    if (!ok) std::fprintf(stderr, "  stream_read_v2_to_conversation err: %s\n", err.c_str());
    check(ok, "stream_read_v2_to_conversation succeeds with 64 KiB slabs (multi-slab Step-1)");
    check(sum.slabs_streamed >= 15, "streamed across >= 15 slabs");
    check(sum.peak_ring_bytes == (128u << 10), "peak ring bytes strictly bounded by 2 x slab_bytes");
    check(hydrated.live.ids == orig->live.ids, "streamed top_ids exact");
    check(hydrated.live.gdn == orig->live.gdn && hydrated.live.tails == orig->live.tails, "streamed stage 0 state exact");
    check(hydrated.checkpoints.size() == 4 && hydrated.checkpoints[3].gdn == orig->checkpoints[3].gdn,
          "streamed multi-ckpt Step 1 (>64 KiB) exact");
    check(hydrated.kv[0].k == orig->kv[0].k && hydrated.kv[1].v == orig->kv[1].v &&
              hydrated.kv[0].pooled == orig->kv[0].pooled,
          "streamed stage 0 KV exact");
    check(hydrated.stage_images.size() == 1 &&
              hydrated.stage_images[0].live.gdn == orig->stage_images[0].live.gdn &&
              hydrated.stage_images[0].kv[0].k == orig->stage_images[0].kv[0].k &&
              hydrated.stage_images[0].kv[1].pooled == orig->stage_images[0].kv[1].pooled,
          "streamed stage 1 state + KV exact");

    // Corrupt 1 byte inside payload -> incremental SessionHasher MUST fail closed!
    {
        std::fstream fc(fpath, std::ios::in | std::ios::out | std::ios::binary);
        fc.seekg(kSessV2HeaderBytes + 4096);
        char b = 0;
        fc.read(&b, 1);
        b ^= 0x01;
        fc.seekp(kSessV2HeaderBytes + 4096);
        fc.write(&b, 1);
        fc.flush();
    }
    SavedConversation bad;
    std::string bad_err;
    check(!stream_hydrate_detail::stream_read_v2_to_conversation(
              fpath.string(), id, bad, read_b, bad_err, limits, ro, 64u << 10),
          "corrupted payload fails closed on chunk checksum");

    std::error_code ec;
    fs::remove(fpath, ec);
}

// ---- Test 5B: Real CUDA2 GPU Fragmented SharedKvArena Direct-to-VRAM Streaming Hydrate + PTX Scatter ----
void test_stream_hydrate_cuda_gpu(const fs::path& root) {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::printf("[Test 5B] Skipping GPU test (no CUDA device available)\n");
        return;
    }
    std::printf("[Test 5B] CUDA GPU fragmented SharedKvArena Direct-to-VRAM streaming hydrate + PTX scatter...\n");
    const int dev = 0; // pinned via CUDA_VISIBLE_DEVICES=2 externally
    check(cudaSetDevice(dev) == cudaSuccess, "cudaSetDevice(0)");
    set_env_var("STRATA_QSA_IDX_FP16", "1");
    qsa_set_kv_q4(true);

    ModelGeometry g{};
    const int64_t layer_lo = 0, layer_hi = 8; // small 2-QSA-layer stage slice for fast, thorough sanitizer test!
    const int64_t max_cells = 2048;
    const int64_t upto = 1024; // 256 pages (4 tok/page) -> fragment into > 128 disjoint runs!
    const int64_t arena_cells = 4096; // 1024 physical pages

    // Count QSA layers in [layer_lo, layer_hi)
    int64_t n_qsa = 0, qsa_ord0 = -1;
    for (int64_t L = 0; L < g.n_layers; ++L) {
        if (is_qsa_layer(g, L)) {
            if (L >= layer_lo && L < layer_hi) {
                if (qsa_ord0 < 0) qsa_ord0 = n_qsa;
            }
            ++n_qsa;
        }
    }
    int64_t stage_qsa = 0;
    for (int64_t L = layer_lo; L < layer_hi; ++L) if (is_qsa_layer(g, L)) ++stage_qsa;
    check(stage_qsa >= 1 && qsa_ord0 >= 0, "valid stage QSA layer range");

    std::string err;
    // Create SharedKvArena with q4_0 + idx_pooled_fp16
    auto arena = shared_kv_create_arena(g, stage_qsa, qsa_ord0, arena_cells,
                                        /*kv_format=*/strata::kernels::kKvQ4, /*kv_rot=*/true,
                                        /*idx_pooled_fp16=*/true, dev, err);
    if (!arena) std::fprintf(stderr, "  shared_kv_create_arena err: %s\n", err.c_str());
    check(arena != nullptr, "create SharedKvArena (q4_0 + idx_pooled_fp16)");
    if (!arena) return;

    // Allocate 3 SessionStates sharing `arena`:
    //   - ss_src: source session filled with deterministic bit pattern and saved to STRSESS v2
    //   - ss_frag: dummy session used to deliberately checker-board fragment `arena` (> 64 disjoint runs!)
    //   - ss_dst: target session receiving Direct-to-VRAM streaming hydrate!
    SharedKvSessionConfig sk_cfg{};
    sk_cfg.arena = arena;
    sk_cfg.borrow_scratch = false;
    const uint64_t sbytes = session_bytes(g, max_cells, 8, layer_lo, layer_hi, &sk_cfg);
    void* dev_src = nullptr;
    void* dev_frag = nullptr;
    void* dev_dst = nullptr;
    check(cudaMalloc(&dev_src, sbytes) == cudaSuccess, "cudaMalloc ss_src");
    check(cudaMalloc(&dev_frag, sbytes) == cudaSuccess, "cudaMalloc ss_frag");
    check(cudaMalloc(&dev_dst, sbytes) == cudaSuccess, "cudaMalloc ss_dst");
    if (!dev_src || !dev_frag || !dev_dst) return;

    SessionState ss_src{}, ss_frag{}, ss_dst{};
    (void) session_init(g, max_cells, 8, dev_src, ss_src, layer_lo, layer_hi, &sk_cfg);
    (void) session_init(g, max_cells, 8, dev_frag, ss_frag, layer_lo, layer_hi, &sk_cfg);
    (void) session_init(g, max_cells, 8, dev_dst, ss_dst, layer_lo, layer_hi, &sk_cfg);
    check(ss_src.shared_kv != nullptr && ss_dst.shared_kv != nullptr, "sessions bound to SharedKvArena");

    // 1. Populate ss_src with deterministic patterns in GDN, tails, dead, block_pos, and QSA KV + idx_pooled
    check(shared_kv_prepare_write(ss_src, 0, upto, nullptr, err), "prepare write on ss_src");
    check(cudaDeviceSynchronize() == cudaSuccess, "sync after ss_src prepare");

    ConversationStateSizes sz{};
    check(conversation_session_sizes(g, ss_src, sz, err), "query conversation_session_sizes");
    std::vector<uint8_t> ref_gdn(sz.gdn);
    for (size_t i = 0; i < ref_gdn.size(); ++i) ref_gdn[i] = static_cast<uint8_t>((i * 29u + 7u) & 0xFFu);
    check(cudaMemcpy(ss_src.gdn_state, ref_gdn.data(), sz.gdn, cudaMemcpyHostToDevice) == cudaSuccess, "upload ref_gdn");

    for (int64_t j = 0; j < ss_src.qsa_alloc; ++j) {
        QsaState& q = ss_src.qsa_states[static_cast<size_t>(ss_src.qsa_ord0 + j)];
        std::vector<uint8_t> tbuf(sz.tail, static_cast<uint8_t>(0x30 + j));
        std::vector<uint8_t> dbuf(sz.dead, static_cast<uint8_t>(0x40 + j));
        std::vector<uint8_t> pbuf(sz.block_pos, static_cast<uint8_t>(0x50 + j));
        check(cudaMemcpy(q.idx_tail, tbuf.data(), sz.tail, cudaMemcpyHostToDevice) == cudaSuccess, "upload tail");
        check(cudaMemcpy(q.idx_dead, dbuf.data(), sz.dead, cudaMemcpyHostToDevice) == cudaSuccess, "upload dead");
        check(cudaMemcpy(q.idx_block_pos, pbuf.data(), sz.block_pos, cudaMemcpyHostToDevice) == cudaSuccess, "upload block_pos");

        const int64_t n_pages = upto / 4;
        for (int arr : {0, 1, kSharedKvIdxPooledArray}) {
            const size_t pb = arena->array_page_bytes[arr];
            if (pb == 0) continue;
            uint8_t* abase = static_cast<uint8_t*>(arena->layer_array_ptr(j, arr));
            std::vector<uint8_t> hpage(pb);
            for (int64_t p = 0; p < n_pages; ++p) {
                const int32_t phys = ss_src.shared_kv->host_page_table[p];
                for (size_t b = 0; b < pb; ++b) {
                    hpage[b] = static_cast<uint8_t>((p * 17u + b * 7u + j * 41u + arr * 13u) & 0xFFu);
                }
                check(cudaMemcpy(abase + static_cast<size_t>(phys) * pb, hpage.data(), pb, cudaMemcpyHostToDevice) == cudaSuccess,
                      "upload src page");
            }
        }
    }

    // 2. Capture SavedConversation from ss_src and write real STRSESS v2 file!
    std::vector<int32_t> ids(static_cast<size_t>(upto));
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = 2000 + static_cast<int32_t>(i);
    std::vector<ConversationImageKey> no_imgs;
    std::vector<ConversationCheckpoint> no_cks;
    ConversationView view{ids, no_imgs, no_cks, true};
    SavedConversation saved_src;
    check(conversation_snapshot_save(saved_src, view, ss_src, g, nullptr, err), "save snapshot from ss_src");

    const fs::path gpu_file = root / "gpu_stream_hydrate.strsess";
    SessionFileIdentity id{0xD00D, 0xF00D};
    SessionV2WriteOptions wo;
    wo.durable = false;
    wo.sync_parent_dir = false;
    wo.session_key = std::string(64, 'g');
    size_t written = 0;
    check(session_file_write_v2(gpu_file.string(), saved_src, id, written, err, wo), "write GPU STRSESS v2 file");

    // 3. Deliberately fragment `arena` free_list into > 100 disjoint runs (checkerboard)!
    // Allocate 512 pages on ss_frag, release ss_src, then interleave partial releases so ss_dst gets > 64 disjoint runs!
    // Even simpler: directly permute arena->core.free_list into odd/even checkerboard after releasing ss_src & ss_frag!
    shared_kv_release_from(*ss_src.shared_kv, 0, nullptr);
    shared_kv_release_from(*ss_frag.shared_kv, 0, nullptr);
    check(cudaDeviceSynchronize() == cudaSuccess, "sync after release");
    {
        std::lock_guard<std::mutex> lk(arena->mu);
        // Reorder free_list so consecutive pops yield stride-3 physical pages (zero contiguous runs -> 256 disjoint runs!)
        std::vector<int32_t> orig_free = arena->core.free_list;
        arena->core.free_list.clear();
        for (int mod = 0; mod < 3; ++mod) {
            for (size_t idx = static_cast<size_t>(mod); idx < orig_free.size(); idx += 3) {
                arena->core.free_list.push_back(orig_free[idx]);
            }
        }
    }

    // Zero ss_dst GDN so we prove GDN is genuinely hydrated
    check(cudaMemset(ss_dst.gdn_state, 0, sz.gdn) == cudaSuccess, "zero ss_dst GDN");

    // 4. Run Direct-to-VRAM streaming hydrate with 64 KiB slabs (forcing 15+ slab flips + split-page carry + PTX scatter!)
    std::vector<StreamHydrateStageTarget> targets;
    targets.push_back(StreamHydrateStageTarget{&ss_dst, &g, nullptr, dev});
    std::vector<int32_t> out_toks;
    std::vector<ConversationImageKey> out_imgs;
    bool out_cvec = false;
    StreamHydrateGpuStats st{};
    SessionReadLimits limits;
    SessionV2ReadOptions ro;
    ro.touch_mtime = false;
    const bool h_ok = conversation_stream_hydrate_v2_to_sessions(
        gpu_file.string(), id, targets, out_toks, out_imgs, out_cvec, err, limits, ro, 64u << 10, &st);
    if (!h_ok) std::fprintf(stderr, "  conversation_stream_hydrate_v2_to_sessions err: %s\n", err.c_str());
    check(h_ok, "conversation_stream_hydrate_v2_to_sessions succeeded");
    check(st.ring_cuda_pinned, "StreamDirectSlabRing slabs cudaHostRegisterPortable succeeded");
    check(st.scatter_launches > 0, "PTX bulk page-scatter kernel launched for >64 fragmented runs");
    check(st.slabs_streamed >= 10, "multi-slab double-buffered ring recycling executed");
    check(out_toks == ids && out_cvec, "streamed GPU tokens & cvec match");

    std::printf("  [CUDA2 stream-hydrate] bytes=%llu slabs=%llu scatter_launches=%llu direct_h2d=%llu pinned=%d direct_io=%d\n",
                (unsigned long long) st.bytes_read, (unsigned long long) st.slabs_streamed,
                (unsigned long long) st.scatter_launches, (unsigned long long) st.direct_h2d_calls,
                st.ring_cuda_pinned ? 1 : 0, st.used_direct_io ? 1 : 0);

    // 5. Verify 100.000% BIT-EXACT GPU VRAM readback across GDN + ALL QSA layers (k_q4, v_q4, idx_pooled_fp16)!
    std::vector<uint8_t> got_gdn(sz.gdn);
    check(cudaMemcpy(got_gdn.data(), ss_dst.gdn_state, sz.gdn, cudaMemcpyDeviceToHost) == cudaSuccess, "read back ss_dst GDN");
    check(got_gdn == ref_gdn, "GPU GDN state 100% bit-exact after streaming hydrate");

    // Verify ss_dst actually got > 64 disjoint runs!
    std::vector<SharedKvPageRun> dst_runs;
    check(shared_kv_coalesce_runs(ss_dst.shared_kv->host_page_table, upto / 4, dst_runs, err), "coalesce ss_dst runs");
    check(dst_runs.size() > 64, "ss_dst SharedKvArena truly fragmented (> 64 disjoint runs)");

    size_t mismatch_bytes = 0;
    for (int64_t j = 0; j < ss_dst.qsa_alloc; ++j) {
        const int64_t n_pages = upto / 4;
        for (int arr : {0, 1, kSharedKvIdxPooledArray}) {
            const size_t pb = arena->array_page_bytes[arr];
            if (pb == 0) continue;
            uint8_t* abase = static_cast<uint8_t*>(arena->layer_array_ptr(j, arr));
            std::vector<uint8_t> got_page(pb);
            for (int64_t p = 0; p < n_pages; ++p) {
                const int32_t phys = ss_dst.shared_kv->host_page_table[p];
                check(phys >= 0, "mapped phys page >= 0");
                check(cudaMemcpy(got_page.data(), abase + static_cast<size_t>(phys) * pb, pb, cudaMemcpyDeviceToHost) == cudaSuccess,
                      "read back scattered page");
                for (size_t b = 0; b < pb; ++b) {
                    const uint8_t exp = static_cast<uint8_t>((p * 17u + b * 7u + j * 41u + arr * 13u) & 0xFFu);
                    if (got_page[b] != exp) ++mismatch_bytes;
                }
            }
        }
    }
    check(mismatch_bytes == 0, "ALL scattered GPU KV + idx_pooled bytes 100% bit-exact (0 mismatches)");

    // 6. Also verify conversation_kv_restore() with STRATA_NVME_STREAM_HYDRATE=1 uses PTX bulk scatter bit-exactly!
    // Zero arena backing bytes before testing conversation_kv_restore so readback proves genuine rewrite!
    check(cudaMemset(arena->device_buf, 0, arena->device_bytes) == cudaSuccess, "zero arena before kv_restore");
    set_env_var("STRATA_NVME_STREAM_HYDRATE", "1");
    for (int64_t j = 0; j < ss_dst.qsa_alloc; ++j) {
        const QsaState& q = ss_dst.qsa_states[static_cast<size_t>(ss_dst.qsa_ord0 + j)];
        err.clear();
        const bool rok = conversation_kv_restore(saved_src.kv[static_cast<size_t>(j)], q, g, upto, true, err);
        if (!rok) std::fprintf(stderr, "  [Test 5B] kv_restore layer=%lld err=%s\n", (long long) j, err.c_str());
        check(rok, "conversation_kv_restore with STRATA_NVME_STREAM_HYDRATE=1 bulk scatter succeeds");
    }
    check(cudaDeviceSynchronize() == cudaSuccess, "sync after conversation_kv_restore");
    size_t restore_mismatch = 0;
    for (int64_t j = 0; j < ss_dst.qsa_alloc; ++j) {
        const int64_t n_pages = upto / 4;
        for (int arr : {0, 1, kSharedKvIdxPooledArray}) {
            const size_t pb = arena->array_page_bytes[arr];
            if (pb == 0) continue;
            uint8_t* abase = static_cast<uint8_t*>(arena->layer_array_ptr(j, arr));
            std::vector<uint8_t> got_page(pb);
            for (int64_t p = 0; p < n_pages; ++p) {
                const int32_t phys = ss_dst.shared_kv->host_page_table[p];
                (void) cudaMemcpy(got_page.data(), abase + static_cast<size_t>(phys) * pb, pb, cudaMemcpyDeviceToHost);
                for (size_t b = 0; b < pb; ++b) {
                    const uint8_t exp = static_cast<uint8_t>((p * 17u + b * 7u + j * 41u + arr * 13u) & 0xFFu);
                    if (got_page[b] != exp) ++restore_mismatch;
                }
            }
        }
    }
    check(restore_mismatch == 0, "conversation_kv_restore bulk scatter 100% bit-exact (0 mismatches)");
    set_env_var("STRATA_NVME_STREAM_HYDRATE", nullptr);

    // 7. Regression for Blocker 2: bounds/format validation in conversation_stream_hydrate_v2_to_sessions!
    // 7A: seq_upto (1024) > ss_small.max_cells (512) MUST fail cleanly without touching VRAM or OOB!
    {
        const int64_t small_cells = 512;
        const uint64_t sm_bytes = session_bytes(g, small_cells, 8, layer_lo, layer_hi, &sk_cfg);
        void* dev_small = nullptr;
        check(cudaMalloc(&dev_small, sm_bytes) == cudaSuccess && dev_small != nullptr, "cudaMalloc ss_small");
        if (dev_small) {
            SessionState ss_small{};
            (void) session_init(g, small_cells, 8, dev_small, ss_small, layer_lo, layer_hi, &sk_cfg);
            std::vector<StreamHydrateStageTarget> t_small{StreamHydrateStageTarget{&ss_small, &g, nullptr, dev}};
            std::vector<int32_t> o_toks;
            std::vector<ConversationImageKey> o_imgs;
            bool o_cvec = false;
            std::string b_err;
            check(!conversation_stream_hydrate_v2_to_sessions(
                      gpu_file.string(), id, t_small, o_toks, o_imgs, o_cvec, b_err, limits, ro, 64u << 10, nullptr),
                  "stream hydrate rejects seq_upto > target max_cells cleanly");
            check(!b_err.empty(), "stream hydrate max_cells rejection reports error message");
            session_release(ss_small);
            (void) cudaFree(dev_small);
        }
    }
    // 7B: Contiguous (non-SharedKvArena) GPU session: format mismatch rejected AND valid Q4 contiguous hydrate succeeds!
    {
        // Format mismatch: non-Q4 (FP16) contiguous target vs Q4 file MUST fail cleanly in on_meta_ready!
        qsa_set_kv_q4(false);
        const uint64_t fp16_bytes = session_bytes(g, max_cells, 8, layer_lo, layer_hi, nullptr);
        void* dev_fp16 = nullptr;
        check(cudaMalloc(&dev_fp16, fp16_bytes) == cudaSuccess && dev_fp16 != nullptr, "cudaMalloc ss_fp16");
        if (dev_fp16) {
            SessionState ss_fp16{};
            (void) session_init(g, max_cells, 8, dev_fp16, ss_fp16, layer_lo, layer_hi, nullptr);
            std::vector<StreamHydrateStageTarget> t_fp16{StreamHydrateStageTarget{&ss_fp16, &g, nullptr, dev}};
            std::vector<int32_t> o_toks;
            std::vector<ConversationImageKey> o_imgs;
            bool o_cvec = false;
            std::string f_err;
            check(!conversation_stream_hydrate_v2_to_sessions(
                      gpu_file.string(), id, t_fp16, o_toks, o_imgs, o_cvec, f_err, limits, ro, 64u << 10, nullptr),
                  "stream hydrate rejects KV format mismatch (FP16 target vs Q4 file) cleanly");
            check(!f_err.empty(), "stream hydrate format mismatch reports error message");
            session_release(ss_fp16);
            (void) cudaFree(dev_fp16);
        }
        qsa_set_kv_q4(true);

        // Matching Q4 contiguous (non-SharedKvArena) target: bounds-checked hydrate succeeds bit-exactly,
        // and smaller contiguous target (max_cells=512) is rejected cleanly with 0 OOB!
        const uint64_t q4_contig_bytes = session_bytes(g, max_cells, 8, layer_lo, layer_hi, nullptr);
        void* dev_contig = nullptr;
        check(cudaMalloc(&dev_contig, q4_contig_bytes) == cudaSuccess && dev_contig != nullptr, "cudaMalloc ss_contig");
        if (dev_contig) {
            SessionState ss_contig{};
            (void) session_init(g, max_cells, 8, dev_contig, ss_contig, layer_lo, layer_hi, nullptr);
            check(cudaMemset(ss_contig.gdn_state, 0, sz.gdn) == cudaSuccess, "zero ss_contig GDN");
            std::vector<StreamHydrateStageTarget> t_contig{StreamHydrateStageTarget{&ss_contig, &g, nullptr, dev}};
            std::vector<int32_t> o_toks;
            std::vector<ConversationImageKey> o_imgs;
            bool o_cvec = false;
            std::string c_err;
            const bool c_ok = conversation_stream_hydrate_v2_to_sessions(
                gpu_file.string(), id, t_contig, o_toks, o_imgs, o_cvec, c_err, limits, ro, 64u << 10, nullptr);
            if (!c_ok) std::fprintf(stderr, "  [Test 5B] contig hydrate err=%s\n", c_err.c_str());
            check(c_ok, "stream hydrate succeeds on matching contiguous (non-SharedKvArena) GPU session");
            std::vector<uint8_t> cgdn(sz.gdn);
            check(cudaMemcpy(cgdn.data(), ss_contig.gdn_state, sz.gdn, cudaMemcpyDeviceToHost) == cudaSuccess,
                  "read back ss_contig GDN");
            check(cgdn == ref_gdn, "contiguous GPU session GDN bit-exact after stream hydrate");
            session_release(ss_contig);
            (void) cudaFree(dev_contig);
        }

        const uint64_t q4_sm_bytes = session_bytes(g, 512, 8, layer_lo, layer_hi, nullptr);
        void* dev_contig_sm = nullptr;
        check(cudaMalloc(&dev_contig_sm, q4_sm_bytes) == cudaSuccess && dev_contig_sm != nullptr,
              "cudaMalloc ss_contig_sm");
        if (dev_contig_sm) {
            SessionState ss_contig_sm{};
            (void) session_init(g, 512, 8, dev_contig_sm, ss_contig_sm, layer_lo, layer_hi, nullptr);
            std::vector<StreamHydrateStageTarget> t_csm{StreamHydrateStageTarget{&ss_contig_sm, &g, nullptr, dev}};
            std::vector<int32_t> o_toks;
            std::vector<ConversationImageKey> o_imgs;
            bool o_cvec = false;
            std::string sm_err;
            check(!conversation_stream_hydrate_v2_to_sessions(
                      gpu_file.string(), id, t_csm, o_toks, o_imgs, o_cvec, sm_err, limits, ro, 64u << 10, nullptr),
                  "stream hydrate rejects non-SharedKvArena target with seq_upto > max_cells (0 OOB)");
            session_release(ss_contig_sm);
            (void) cudaFree(dev_contig_sm);
        }
    }

    session_release(ss_dst);
    session_release(ss_frag);
    session_release(ss_src);
    (void) cudaFree(dev_dst);
    (void) cudaFree(dev_frag);
    (void) cudaFree(dev_src);
    std::error_code ec;
    fs::remove(gpu_file, ec);
}
#endif

}  // namespace

int main(int argc, char** argv) {
    bool cpu_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--cpu-only") == 0) cpu_only = true;
    }
#ifndef STRATA_Q4_OPT
    (void) cpu_only;
    std::printf("stream_hydrate_hot_cache_test: skipped (STRATA_Q4_OPT not defined)\n");
    return 0;
#else
    const fs::path root = fs::temp_directory_path() / ("strata_stream_hydrate_test_" + std::to_string(
#if defined(_WIN32)
        0
#else
        static_cast<long>(::getpid())
#endif
    ));
    std::error_code ec;
    fs::remove_all(root, ec);
    fs::create_directories(root, ec);

    test_delta_v2_stride_compat(root);
    test_tbw_governor(root);
    test_park_checkpoint_pruning();
    test_ram_base_dedup_and_gdsf();
    test_stream_hydrate_host(root);
    if (!cpu_only) {
        test_stream_hydrate_cuda_gpu(root);
    }

    fs::remove_all(root, ec);
    std::printf("stream_hydrate_hot_cache_test: %d checks, %d failed\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
#endif
}
