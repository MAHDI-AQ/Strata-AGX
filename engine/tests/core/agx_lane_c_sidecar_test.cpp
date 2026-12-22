// tests/core/agx_lane_c_sidecar_test.cpp - CPU-only verification of all Strata-AGX Lane C sidecars.
//
// Exercises:
//   1. env_conv_mtp.hpp: default-off invariants
//   2. conversation_spill_nvme.hpp: STRSESS\x02 encode/parse + CRC tamper, COMPAT01 key,
//      TbwWriteGovernor green/soft/hard + daily budget, FlatCacheRingTable, NvmeReaper
//   3. conv_cache_agx.cpp: WSL2 resolve_host_cpu_ptr() alias translation & OOB rejection,
//      Merkle lookup, BaseClone singleflight multi-threaded coalescing
//   4. generate_cli_agx.cpp: Binary Delta IPC framing, CRC32 prefix verify + mismatch reject
//   5. generate_badmit_agx.cpp: single-GPU draft_ready guard (c33e838f0), piped_grace_stall_threshold_ms,
//      HRRN/Group-Spread/Aged slot picker, BADMIT budget, LazySam528kEpochTable O(1) clear + propose
//   6. generate_mtp_dist_agx.cpp: group-coherent 2-pool MTP placement + <1200 MiB fallback
//   7. shared_kv_agx.cpp: kv_host_fast_init_allowed & Tier-0 stats
#include "strata/agx/core/conversation_spill_nvme.hpp"
#include "strata/agx/dispatch_conv_mtp.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/shared_kv_pool.hpp"

#ifdef STRATA_AGX_CPU_ONLY
namespace strata::core {
bool shared_kv_prepare_write(SharedKvBinding&, int64_t, int64_t, void*, std::string&) { return true; }
}  // namespace strata::core
#endif

#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace {

void set_env_var(const char* name, const char* val) {
#if defined(_WIN32)
    _putenv_s(name, val ? val : "");
#else
    if (val) setenv(name, val, 1);
    else unsetenv(name);
#endif
}

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

void test_default_flags_off() {
    const auto& f = strata::agx::lane_c::flags();
    check(!f.shared_kv_batch_prep, "shared_kv_batch_prep default off");
    check(!f.shared_kv_prefix_epoch, "shared_kv_prefix_epoch default off");
    check(!f.nvme_delta_v2, "nvme_delta_v2 default off");
    check(!f.group_distributed_mtp, "group_distributed_mtp default off");
    check(!f.batch_admit, "batch_admit default off");
    check(!f.binary_ipc, "binary_ipc default off");
    check(!f.host_ccd0_affinity, "host_ccd0_affinity default off");
    check(!f.merkle_cursor, "merkle_cursor default off");
    check(!f.base_clone_singleflight, "base_clone_singleflight default off");
    check(!f.kv_host_fast_init, "kv_host_fast_init default off");
}

void test_nvme_v2_and_tbw() {
    using namespace strata::agx::nvme;

    // STRSESS\x02 header round-trip & tamper detection.
    uint8_t hdr[kStrSessV2HeaderBytes];
    encode_strsess_v2_header(hdr, 0x1122334455667788ULL, 0xAABBCCDDEEFF0011ULL, 1024 * 1024, 4);
    StrSessV2Header parsed{};
    std::string err;
    check(parse_strsess_v2_header(hdr, sizeof(hdr), parsed, err), "valid v2 header parses");
    check(parsed.model_fp == 0x1122334455667788ULL, "model_fp round-trip");
    check(parsed.config_fp == 0xAABBCCDDEEFF0011ULL, "config_fp round-trip");
    check(parsed.payload_bytes == 1024 * 1024, "payload_bytes round-trip");
    check(parsed.n_stages == 4, "n_stages round-trip");
    check(strata::agx::lane_c::conv_file_is_v2_magic(hdr), "conv_file_is_v2_magic detects v2");

    hdr[20] ^= 0x01u;
    check(!parse_strsess_v2_header(hdr, sizeof(hdr), parsed, err), "tampered v2 header rejected by CRC");

    // COMPAT01 key determinism & sensitivity.
    const std::string k1 = compat01_key_hex16(12345, 67890);
    const std::string k2 = compat01_key_hex16(12345, 67890);
    const std::string k3 = compat01_key_hex16(12345, 67891);
    check(k1.size() == 16 && k1 == k2 && k1 != k3, "COMPAT01 key deterministic & config-sensitive");

    // TbwWriteGovernor transitions (Green -> Soft -> Hard) + non-stalling admission.
    TbwWriteGovernor::Config cfg{};
    cfg.soft_bytes_per_day = 1000;
    cfg.hard_bytes_per_day = 2000;
    cfg.hard_base_trickle_per_day = 500;
    TbwWriteGovernor gov(cfg);
    const uint64_t t0 = 100000;
    check(gov.regime(t0) == TbwWriteGovernor::Regime::Green, "initial regime green");
    check(gov.try_reserve(NvmeWriteReason::Base, 400, 8192, 1, true, true, t0), "green base reserve");
    gov.commit_bytes(400, 1200, true, t0);
    check(gov.regime(t0) == TbwWriteGovernor::Regime::Soft, "regime transitions to soft");
    check(!gov.try_reserve(NvmeWriteReason::IdleShadow, 100, 16384, 3, true, false, t0), "soft blocks IdleShadow");
    check(gov.try_reserve(NvmeWriteReason::Base, 400, 8192, 1, true, true, t0), "soft allows Base");
    gov.commit_bytes(400, 900, true, t0);
    check(gov.regime(t0) == TbwWriteGovernor::Regime::Hard, "regime transitions to hard");
    check(!gov.try_reserve(NvmeWriteReason::Eviction, 100, 16384, 3, true, false, t0), "hard blocks Eviction");
    check(gov.try_reserve(NvmeWriteReason::Base, 300, 16384, 1, true, true, t0), "hard allows trickle Base");

    // FlatCacheRingTable & NvmeReaper.
    FlatCacheRingTable ring(4);
    ring.touch_or_insert(1, 100, 10, true, 1);
    ring.touch_or_insert(2, 200, 20, false, 2);
    check(ring.find(1) != nullptr && ring.find(2)->bytes == 200, "ring lookup");
    check(ring.erase(2) && ring.find(2) == nullptr, "ring erase");

    const fs::path tmp_dir = fs::temp_directory_path() / "strata_agx_lane_c_reap_test";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    fs::create_directories(tmp_dir, ec);
    {
        std::ofstream(tmp_dir / "orphan.tmp") << std::string(100, 'x');
        std::ofstream(tmp_dir / "a.bin") << std::string(200, 'a');
        std::ofstream(tmp_dir / "b.bin") << std::string(200, 'b');
    }
    const ReapResult rr = reap_nvme_namespace(tmp_dir, 250);
    check(rr.orphans_removed == 1, "reaper removes .tmp orphan");
    check(rr.lru_removed >= 1, "reaper enforces quota");
    fs::remove_all(tmp_dir, ec);

    // STRSESS\x02 streaming payload round-trip.
    const fs::path sess_path = fs::temp_directory_path() / "strata_agx_lane_c_v2_stream.bin";
    {
        std::vector<uint8_t> payload(8192);
        for (size_t i = 0; i < payload.size(); ++i) payload[i] = static_cast<uint8_t>(i & 0xFFu);
        uint8_t h2[kStrSessV2HeaderBytes];
        encode_strsess_v2_header(h2, 42, 99, payload.size(), 2);
        std::ofstream out(sess_path, std::ios::binary);
        out.write(reinterpret_cast<const char*>(h2), sizeof(h2));
        out.write(reinterpret_cast<const char*>(payload.data()), static_cast<std::streamsize>(payload.size()));
    }
    StreamDirectSlabRing sring;
    check(sring.init(4096, 2), "slab ring init");
    StrSessV2Header shdr{};
    size_t got_total = 0;
    const bool s_ok = stream_read_v2_payload(sess_path, sring, shdr,
        [&](uint64_t off, const uint8_t* data, size_t n) {
            for (size_t i = 0; i < n; ++i) {
                if (data[i] != static_cast<uint8_t>((off + i) & 0xFFu)) return false;
            }
            got_total += n;
            return true;
        }, err);
    check(s_ok && got_total == 8192, "STRSESS v2 streaming read exact");
    fs::remove(sess_path, ec);
}

void test_wsl2_host_alias_resolver() {
    uint8_t cpu_buf[256] = {};
    uint8_t fake_dev_alias[256] = {};
    strata::core::QsaState st{};
    st.kv_mode = 1;
    st.host.k_pool = reinterpret_cast<uint16_t*>(fake_dev_alias);
    st.host_cpu_base = cpu_buf;
    st.host_device_base = fake_dev_alias;
    st.host_allocation_bytes = sizeof(cpu_buf);

    uint8_t* p0 = strata::agx::lane_c::resolve_host_cpu_ptr(st, 0, fake_dev_alias + 32, 16, 64);
    check(p0 == cpu_buf + 48, "WSL2 device alias translates to host_cpu_base + offset");

    uint8_t* poob = strata::agx::lane_c::resolve_host_cpu_ptr(st, 0, fake_dev_alias + 200, 32, 64);
    check(poob == nullptr, "WSL2 alias OOB returns nullptr");

    uint8_t* pbad_part = strata::agx::lane_c::resolve_host_cpu_ptr(st, 4, fake_dev_alias, 0, 16);
    check(pbad_part == nullptr, "WSL2 alias part >= 4 returns nullptr");

    // Memory safety hook must never crash or wipe live heap.
    strata::agx::lane_c::conv_buffer_on_alloc(cpu_buf, sizeof(cpu_buf));
    strata::agx::lane_c::conv_buffer_on_dealloc(cpu_buf, sizeof(cpu_buf));
}

void test_binary_ipc_and_badmit_and_sam() {
    // Binary delta IPC.
    const std::vector<int32_t> base = {10, 20, 30, 40, 50};
    const std::vector<int32_t> delta = {60, 70};
    const uint32_t crc = strata::agx::lane_c::generate_ipc_crc32_prefix(base.data(), 4);
    std::vector<int32_t> out;
    std::string err;
    check(strata::agx::lane_c::generate_decode_binary_delta_tokens(
              base.data(), base.size(), 4, crc, delta.data(), delta.size(), out, err),
          "binary delta IPC decode succeeds");
    check(out.size() == 6 && out[0] == 10 && out[3] == 40 && out[4] == 60 && out[5] == 70,
          "binary delta IPC output exact");
    check(!strata::agx::lane_c::generate_decode_binary_delta_tokens(
              base.data(), base.size(), 4, crc ^ 1u, delta.data(), delta.size(), out, err),
          "binary delta IPC rejects CRC mismatch");
    check(strata::agx::lane_c::generate_is_binary_ipc_line("BGENB 0 128"), "BGENB framing");

    // Zero-CSV 131K BGENB -> @<id> -> take round-trip (proves exact tokens & zero CSV expansion).
    {
        constexpr size_t kN = 131072;
        std::vector<int32_t> src(kN);
        for (size_t i = 0; i < kN; ++i) src[i] = static_cast<int32_t>((i * 2654435761u) & 0x3FFFFu);
        std::string buf(reinterpret_cast<const char*>(src.data()), src.size() * sizeof(int32_t));
        size_t scanned = 0;
        std::string line = "BGENB 3 16 bin=131072";
        check(strata::agx::lane_c::generate_rewrite_binary_ipc_line(line, buf, scanned, -1),
              "131K BGENB rewrite handled");
        check(line.rfind("BGEN 3 16 @", 0) == 0 && line.size() < 64,
              "131K BGENB emits compact @<id> handle (zero CSV expansion)");
        const size_t at = line.find('@');
        check(at != std::string::npos, "131K BGENB handle marker present");
        std::vector<int64_t> popped;
        std::string perr;
        check(strata::agx::lane_c::generate_take_binary_ipc_tokens(line.c_str() + at, popped, perr) == 1,
              "131K BGENB handle pops cleanly");
        check(popped.size() == kN, "131K BGENB popped count exact");
        bool exact = true;
        for (size_t i = 0; i < kN; ++i) {
            if (popped[i] != static_cast<int64_t>(src[i])) { exact = false; break; }
        }
        check(exact, "131K BGENB popped token IDs bit-exact");
        check(strata::agx::lane_c::generate_take_binary_ipc_tokens(line.c_str() + at, popped, perr) == -1,
              "131K BGENB double-pop rejected");
        check(strata::agx::lane_c::generate_take_binary_ipc_tokens("10,20,30", popped, perr) == 0,
              "ASCII token list falls back to parse_i64_list");

        // BGEND delta reconstruction also uses zero-CSV @<id> handle.
        const size_t pfx_len = 131000;
        const uint32_t pfx_crc = strata::agx::lane_c::generate_ipc_crc32_prefix(src.data(), pfx_len);
        const std::vector<int32_t> tail = {42, 43, 44, 45};
        std::string dbuf(reinterpret_cast<const char*>(tail.data()), tail.size() * sizeof(int32_t));
        size_t dscan = 0;
        char dhdr[128];
        std::snprintf(dhdr, sizeof(dhdr), "BGEND 3 8 pfx=%zu pfx_hash=%08x bin=4", pfx_len, pfx_crc);
        std::string dline = dhdr;
        check(strata::agx::lane_c::generate_rewrite_binary_ipc_line(dline, dbuf, dscan, -1),
              "131K BGEND rewrite handled");
        check(dline.rfind("BGEN 3 8 ", 0) == 0 && dline.size() < 96,
              "131K BGEND emits compact @<id> handle (zero CSV expansion)");
        const size_t dat = dline.find('@');
        check(dat != std::string::npos, "131K BGEND handle marker present");
        std::vector<int64_t> dpop;
        check(strata::agx::lane_c::generate_take_binary_ipc_tokens(dline.c_str() + dat, dpop, perr) == 1,
              "131K BGEND handle pops cleanly");
        check(dpop.size() == pfx_len + tail.size(), "131K BGEND reconstructed length exact");
        bool dexact = true;
        for (size_t i = 0; i < pfx_len; ++i) {
            if (dpop[i] != static_cast<int64_t>(src[i])) { dexact = false; break; }
        }
        for (size_t i = 0; i < tail.size(); ++i) {
            if (dpop[pfx_len + i] != static_cast<int64_t>(tail[i])) { dexact = false; break; }
        }
        check(dexact, "131K BGEND reconstructed token IDs bit-exact");
    }

    // Critical single-GPU BADMIT draft_ready guard (c33e838f0).
    check(strata::agx::lane_c::generate_batch_mtp_extra_rows(false, false) == 0, "mtp off -> 0");
    check(strata::agx::lane_c::generate_batch_mtp_extra_rows(false, true) == 0, "mtp off ready -> 0");
    check(strata::agx::lane_c::generate_batch_mtp_extra_rows(true, false) == 0, "BADMIT unready -> 0");
    check(strata::agx::lane_c::generate_batch_mtp_extra_rows(true, true) == 1, "mtp ready -> 1");

    // A-13a piped grace threshold.
    check(strata::agx::lane_c::generate_piped_grace_stall_threshold_ms(1, 3, true) == 0.0, "solo slot never cancelled");
    check(strata::agx::lane_c::generate_piped_grace_stall_threshold_ms(2, 3, true) == 1.5, "multi-slot adaptive grace scaled");
    check(strata::agx::lane_c::generate_piped_grace_stall_threshold_ms(2, 1, false) == 0.5, "multi-slot default grace 0.5ms");

    // A-09 interactive scheduler & BADMIT budget.
    set_env_var("STRATA_SCHED_HRRN", "1");
    set_env_var("STRATA_PICK_SLOT_GROUP_SPREAD", "1");
    set_env_var("STRATA_INTERLEAVE_AGED", "1");
    set_env_var("STRATA_GROUP_DISTRIBUTED_MTP", "1");
    set_env_var("STRATA_KV_HOST_FAST_INIT", "1");
    set_env_var("STRATA_BASE_CLONE_SINGLEFLIGHT", "1");
    strata::agx::lane_c::reload_flags_for_test();

    const std::vector<strata::agx::lane_c::InteractiveSlotCandidate> cands = {
        {0, 0, true, true, 10.0, 10.0, 1},
        {1, 0, true, false, 5.0, 10.0, 0},
        {2, 1, true, true, 50.0, 10.0, 3},
    };
    check(strata::agx::lane_c::generate_pick_slot_interactive(cands, 2, 0, 1) == 2,
          "interactive scheduler prefers least-loaded higher-HRRN group");

    strata::agx::lane_c::BadmitCohortBudget bgt{};
    check(strata::agx::lane_c::generate_badmit_admit_check(4, 4096, 131072, bgt, err), "valid BADMIT cohort");
    check(!strata::agx::lane_c::generate_badmit_admit_check(4, 9000, 131072, bgt, err), "BADMIT rejects >8704 delta");

    // BADMIT cohort cap matches engine --batch (e.g. 12) and drains orphan BGBD frames cleanly.
    {
        strata::agx::lane_c::BadmitCohortBudget b12{};
        b12.max_slots = 12;
        check(strata::agx::lane_c::generate_badmit_admit_check(12, 4096, 131072, b12, err), "BADMIT cohort == max_slots (12) passes");
        check(!strata::agx::lane_c::generate_badmit_admit_check(13, 4096, 131072, b12, err), "BADMIT cohort > max_slots (13) rejected");

        set_env_var("STRATA_BATCH_ADMIT", "1");
        strata::agx::lane_c::reload_flags_for_test();
        check(strata::agx::lane_c::generate_handle_nvme_ipc_line("BADMIT 12 0 1 2 3 4 5 6 7 8 9 10 11", 0, 0, 0, 0, "none", 12),
              "BADMIT 12 accepted with max_batch_slots=12");

        // Reject two back-to-back cohorts (2 + 13 = 15) and verify all 15 trailing BGBD frames drain cleanly.
        check(strata::agx::lane_c::generate_handle_nvme_ipc_line("BADMIT 13 0 1 2 3 4 5 6 7 8 9 10 11 12", 0, 0, 0, 0, "none", 12),
              "BADMIT 13 rejected cleanly with max_batch_slots=12");
        check(strata::agx::lane_c::generate_handle_nvme_ipc_line("BADMIT 2 0 1", 0, 0, 0, 0, "none", 1),
              "second rejected BADMIT accumulates orphan drain count");
        const std::vector<int32_t> orphan_ids = {10, 20, 30, 40};
        for (int k = 0; k < 15; ++k) {
            std::string obuf(reinterpret_cast<const char*>(orphan_ids.data()), orphan_ids.size() * sizeof(int32_t));
            size_t oscan = 0;
            std::string oline = "BGBD " + std::to_string(k % 12) + " 16 pfx=0 pfx_hash=00000000 bin=4";
            check(strata::agx::lane_c::generate_rewrite_binary_ipc_line(oline, obuf, oscan, -1),
                  "orphan BGBD frame handled");
            check(oline.empty(), "orphan BGBD frame drained silently without leaking into BGEN");
            check(obuf.empty() && oscan == 0, "orphan BGBD binary payload bytes fully consumed");
        }
        // 16th BGBD must NOT be swallowed.
        std::string nbuf(reinterpret_cast<const char*>(orphan_ids.data()), orphan_ids.size() * sizeof(int32_t));
        size_t nscan = 0;
        std::string nline = "BGBD 0 16 pfx=0 pfx_hash=00000000 bin=4";
        check(strata::agx::lane_c::generate_rewrite_binary_ipc_line(nline, nbuf, nscan, -1), "next valid BGBD handled");
        check(nline.rfind("BGEN 0 16 ", 0) == 0, "next valid BGBD rewritten to BGEN after exact orphan drain");
        const size_t nat = nline.find('@');
        check(nat != std::string::npos, "valid BGBD handle present");
        std::vector<int64_t> npop;
        std::string nperr;
        check(strata::agx::lane_c::generate_take_binary_ipc_tokens(nline.c_str() + nat, npop, nperr) == 1 && npop.size() == 4,
              "valid BGBD payload intact after orphan drain");

        // Concurrency-adaptive piped MTP draft scaling.
        check(strata::agx::lane_c::generate_piped_mtp_adaptive_drafts(1, 1, 1, 3, 16) == 3, "c=1 -> 3 drafts");
        check(strata::agx::lane_c::generate_piped_mtp_adaptive_drafts(4, 2, 1, 3, 16) == 3, "c=4 -> 3 drafts");
        check(strata::agx::lane_c::generate_piped_mtp_adaptive_drafts(6, 3, 1, 3, 16) == 2, "c=6 -> 2 drafts");
        check(strata::agx::lane_c::generate_piped_mtp_adaptive_drafts(12, 6, 1, 3, 16) == 1, "c=12 -> 1 draft (cap 16)");
        check(strata::agx::lane_c::generate_piped_mtp_adaptive_drafts(1, 1, 1, 3, 12) == 3, "c=1 cap 12 -> 3 drafts");
    }

    // Group-distributed 2-pool MTP placement.
    strata::agx::lane_c::MtpDistGroupConfig mcfg{};
    mcfg.num_stages = 4;
    mcfg.batch_size = 16;
    mcfg.batch_groups = 4;
    mcfg.home_dev = 3;
    mcfg.peer_dev = 0;
    mcfg.draft_vocab_ok = true;
    mcfg.peer_has_qsa = true;
    mcfg.peer_free_est_bytes = 2048ULL << 20;
    const auto plan = strata::agx::lane_c::generate_plan_group_distributed_mtp(mcfg);
    check(plan.active, "group-dist MTP active with 2 GiB headroom");
    check(plan.device_for_group(0) == 3 && plan.device_for_group(1) == 0 &&
          plan.device_for_group(2) == 3 && plan.device_for_group(3) == 0,
          "even groups -> home_dev, odd groups -> peer_dev");

    mcfg.peer_free_est_bytes = 512ULL << 20;
    const auto fb = strata::agx::lane_c::generate_plan_group_distributed_mtp(mcfg);
    check(!fb.active && fb.fallback_reason != nullptr, "group-dist MTP falls back below 1200 MiB");

    // kv_host_fast_init predicate.
    check(strata::agx::lane_c::kv_host_fast_init_allowed(0, false, false), "fast init allowed w/o reserves");
    check(!strata::agx::lane_c::kv_host_fast_init_allowed(1024, false, false), "fast init blocked w/ sim_budget");

    // A-13b 528K Lazy SAM O(1)-clear epoch table.
    strata::agx::lane_c::LazySam528kEpochTable sam;
    const std::vector<int32_t> seq = {1, 2, 3, 4, 5, 6, 77, 88, 99, 1, 2, 3, 4, 5, 6};
    sam.append(seq.data(), seq.size());
    int32_t draft[4] = {};
    int mlen = 0;
    const int k = sam.propose(3, draft, &mlen);
    check(k == 3 && mlen == 6 && draft[0] == 77 && draft[1] == 88 && draft[2] == 99,
          "LazySam528kEpochTable proposes exact continuation");
    const uint32_t ep0 = sam.epoch();
    sam.clear_o1();
    check(sam.epoch() == ep0 + 1 && sam.size() == 0 && sam.propose(3, draft, &mlen) == 0,
          "LazySam528kEpochTable O(1) clear bumps epoch");

    // BaseClone singleflight multi-threaded coalescing.
    const auto* fake_cache = reinterpret_cast<const strata::core::ConversationCache*>(0x1000);
    std::shared_ptr<strata::agx::lane_c::BaseCloneFlight> leader_flight;
    uint64_t rser = 0;
    check(strata::agx::lane_c::base_clone_singleflight_acquire(*fake_cache, 0xCAFEULL, leader_flight, rser, err),
          "first caller becomes singleflight leader");
    std::atomic<bool> follower_done{false};
    uint64_t follower_ser = 0;
    std::thread follower([&] {
        std::shared_ptr<strata::agx::lane_c::BaseCloneFlight> ff;
        std::string ferr;
        const bool is_leader = strata::agx::lane_c::base_clone_singleflight_acquire(
            *fake_cache, 0xCAFEULL, ff, follower_ser, ferr);
        check(!is_leader, "second caller coalesced as follower");
        follower_done.store(true);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    check(!follower_done.load(), "follower blocks until leader completes");
    strata::agx::lane_c::base_clone_singleflight_complete(*fake_cache, 0xCAFEULL, leader_flight, true, 777, "");
    follower.join();
    check(follower_done.load() && follower_ser == 777, "follower receives leader result_serial");
    strata::agx::lane_c::conv_cache_on_destroy(*fake_cache);

    // Restore default env.
    set_env_var("STRATA_SCHED_HRRN", nullptr);
    set_env_var("STRATA_PICK_SLOT_GROUP_SPREAD", nullptr);
    set_env_var("STRATA_INTERLEAVE_AGED", nullptr);
    set_env_var("STRATA_GROUP_DISTRIBUTED_MTP", nullptr);
    set_env_var("STRATA_KV_HOST_FAST_INIT", nullptr);
    set_env_var("STRATA_BASE_CLONE_SINGLEFLIGHT", nullptr);
    strata::agx::lane_c::reload_flags_for_test();
}

void test_piped_spec_schedule_and_sam_gate() {
    using strata::agx::lane_c::generate_compute_piped_spec_schedule;
    using strata::agx::lane_c::generate_is_confident_piped_sam_hit;

    const auto s_lo = generate_compute_piped_spec_schedule(2, 2, 1, 3, 5, 16, true, true);
    check(s_lo.pm_drafts == 3 && s_lo.sam_k_suf == 5 && s_lo.max_slot_rows == 6,
          "c<=4 adaptive+ragged -> pm=3, sam=5, max_slot_rows=6");
    const auto s_mid = generate_compute_piped_spec_schedule(6, 3, 1, 3, 5, 16, true, true);
    check(s_mid.pm_drafts == 2 && s_mid.sam_k_suf == 4 && s_mid.max_slot_rows == 5,
          "c=5..8 adaptive+ragged -> pm=2, sam=4, max_slot_rows=5");
    const auto s_hi = generate_compute_piped_spec_schedule(12, 6, 1, 3, 5, 16, true, true);
    check(s_hi.pm_drafts == 1 && s_hi.sam_k_suf == 3 && s_hi.max_slot_rows == 4,
          "c>=9 adaptive+ragged -> pm=1, sam=3, max_slot_rows=4 (not capped at 1)");
    const auto s_nosuf = generate_compute_piped_spec_schedule(12, 6, 1, 3, 5, 16, true, false);
    check(s_nosuf.sam_k_suf == 0 && s_nosuf.max_slot_rows == 2,
          "ragged_suffix=false keeps sam_k_suf=0");

    check(!generate_is_confident_piped_sam_hit(3, 5, 3, 3, 6), "LCS=5 rejected (< 6)");
    check(!generate_is_confident_piped_sam_hit(2, 8, 3, 3, 6), "k=2 rejected (< min(3, room=3))");
    check(generate_is_confident_piped_sam_hit(3, 6, 3, 3, 6), "LCS=6 k=3 accepted");
}

}  // namespace

int main() {
    test_default_flags_off();
    test_nvme_v2_and_tbw();
    test_wsl2_host_alias_resolver();
    test_binary_ipc_and_badmit_and_sam();
    test_piped_spec_schedule_and_sam_gate();
    std::printf("PASS: agx_lane_c_sidecar_test (all Lane C checks passed)\n");
    return 0;
}
