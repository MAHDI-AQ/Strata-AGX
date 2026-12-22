// Host C++20 unit tests for tiered conversation cache core:
//   1. Checkpoint restore precondition audit, BADMIT kept-checkpoint prefix verification,
//      and graceful MISS fallback policy (compiles with and without STRATA_Q4_OPT).
//   2. .strsess V2 header provenance offsets (model_fp @ 24, config_fp @ 32, seq_len @ 40),
//      Class A vs Class B compat_key invariance, non-destructive namespace switching,
//      and compat-mismatch (leave untouched -> MISS) vs genuine corruption (quarantine -> MISS).
//   3. Synchronous shutdown flush (NVME_FLUSH_ALL): bypasses queue cap & TBW pause,
//      debits actual bytes written, handles deadline expiry, and is idempotent on repeat calls.
//   4. Idle shadow sync gating + atomic daily TBW budget token bucket & cancel refund.
//   5. Delta V3 append-only QSA + chunked pooled indexer + compact GDN tail:
//      bit-exact round-trip, post-restart zero-rewrite append continuation, deepest-ckpt pruning,
//      torn-slot atomic rollback, truncation/corruption -> clean MISS, and V2 backward compat.

#include "strata/core/conversation_buffer.hpp"
#include "strata/core/conversation_cache.hpp"
#include "strata/core/conversation_file.hpp"
#include "strata/core/conversation_spill.hpp"
#include "strata/core/nvme_delta_v2.hpp"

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

struct TempDir {
    fs::path path;
    explicit TempDir(const char* tag) {
        const auto ns = static_cast<unsigned long long>(
            std::chrono::steady_clock::now().time_since_epoch().count());
        long pid = 0;
#if !defined(_WIN32)
        pid = static_cast<long>(::getpid());
#endif
        path = fs::temp_directory_path() / ("strata_tiered_cache_" + std::string(tag) + "_" +
                                            std::to_string(pid) + "_" + std::to_string(ns));
        std::error_code ec;
        fs::create_directories(path, ec);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

std::string make_hex_key(uint8_t byte_val) {
    static const char* kHex = "0123456789abcdef";
    std::string out(64, '0');
    for (size_t i = 0; i < 32; ++i) {
        const uint8_t v = static_cast<uint8_t>(byte_val + i);
        out[2 * i] = kHex[v >> 4];
        out[2 * i + 1] = kHex[v & 0xF];
    }
    return out;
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

#if defined(STRATA_Q4_OPT) && !defined(_WIN32)
bool buf_equal(const ConversationBuffer& a, const ConversationBuffer& b) {
    if (a.size() != b.size()) return false;
    if (a.empty()) return true;
    std::vector<uint8_t> va(a.size()), vb(b.size());
    (void) a.visit(0, a.size(), [&](const uint8_t* p, size_t n, size_t at) {
        std::memcpy(va.data() + at, p, n);
        return true;
    });
    (void) b.visit(0, b.size(), [&](const uint8_t* p, size_t n, size_t at) {
        std::memcpy(vb.data() + at, p, n);
        return true;
    });
    return va == vb;
}
#endif

std::shared_ptr<SavedConversation> make_synthetic_session(
    size_t n_tok, uint8_t kv_seed, uint8_t gdn_seed,
    const std::string& key, size_t n_stages = 2,
    uint32_t idx_block = 4, bool add_rich_ckpts = false) {
    auto make_stage = [&](size_t si) {
        SavedConversation sc;
        sc.geometry.fill(0);
        sc.geometry[0] = 40;
        sc.geometry[1] = 2048;
        sc.layer_lo = static_cast<int64_t>(si * 12);
        sc.layer_hi = static_cast<int64_t>((si + 1) * 12);
        sc.cvec = true;
        sc.nvme_key = key;
        sc.live.ids.resize(n_tok);
        for (size_t i = 0; i < n_tok; ++i) {
            sc.live.ids[i] = static_cast<int32_t>(1000 + (i * 7 + kv_seed) % 30000);
        }
        sc.live.gdn.resize(16384);
        for (size_t i = 0; i < sc.live.gdn.size(); ++i) {
            sc.live.gdn[i] = static_cast<uint8_t>((i * 29u + gdn_seed + si * 13u) & 0xFFu);
        }
        sc.live.ple = {1, 2, 3, 4};
        sc.live.tails = {5, 6, 7, 8};
        sc.live.dead = {9, 10};
        sc.live.block_pos = {11, 12};

        if (add_rich_ckpts && n_tok >= 256) {
            const std::array<size_t, 5> lens = {64, 96, 128, 192, 224};
            for (size_t ci = 0; ci < lens.size(); ++ci) {
                ConversationCheckpoint cp;
                cp.ids.assign(sc.live.ids.begin(), sc.live.ids.begin() + static_cast<std::ptrdiff_t>(lens[ci]));
                cp.gdn.resize(4096, static_cast<uint8_t>(gdn_seed + ci + si * 7));
                cp.ple = {static_cast<uint8_t>(ci + 1)};
                cp.tails = {static_cast<uint8_t>(ci + 2)};
                cp.dead = {static_cast<uint8_t>(ci + 3)};
                cp.block_pos = {static_cast<uint8_t>(ci + 4)};
                cp.used = ci + 1;
                if (ci == 0) cp.pinned = true;           // pinned system-prompt root
#ifdef STRATA_Q4_OPT
                if (ci == 3) cp.turn_k_preserved = true; // preserved turn_k checkpoint
#endif
                sc.checkpoints.push_back(std::move(cp));
            }
        }

        const int64_t page_size = 64;
        const int64_t cells = static_cast<int64_t>(((n_tok + page_size - 1) / page_size) * page_size);
        const int64_t heads = 4;
        const int64_t head_dim = 64;
        const int64_t idx_dim = 64;
        const int64_t pooled_rows = (n_tok > 0 && idx_block > 0)
            ? static_cast<int64_t>(n_tok / idx_block + 1) : 0;

        ConversationKv kv;
        kv.format = 1;
        kv.cells = cells;
        kv.heads = heads;
        kv.head_dim = head_dim;
        kv.page_size = page_size;
        kv.pooled_rows = pooled_rows;
        kv.idx_dim = idx_dim;
        const size_t k_bytes = static_cast<size_t>(cells) * static_cast<size_t>(heads) * static_cast<size_t>(head_dim);
        const size_t s_bytes = static_cast<size_t>(cells) * static_cast<size_t>(heads) * 2u;
        const size_t p_bytes = static_cast<size_t>(pooled_rows) * static_cast<size_t>(idx_dim) * 2u;
        kv.k = make_pattern_buf(k_bytes, static_cast<uint8_t>(kv_seed + si * 3u));
        kv.v = make_pattern_buf(k_bytes, static_cast<uint8_t>(kv_seed + si * 3u + 1u));
        kv.k_scale = make_pattern_buf(s_bytes, static_cast<uint8_t>(kv_seed + si * 3u + 2u));
        kv.v_scale = make_pattern_buf(s_bytes, static_cast<uint8_t>(kv_seed + si * 3u + 3u));
        kv.pooled = make_pattern_buf(p_bytes, static_cast<uint8_t>(kv_seed + si * 3u + 4u));
        sc.kv.push_back(std::move(kv));
        return sc;
    };

    auto root = std::make_shared<SavedConversation>(make_stage(0));
    for (size_t si = 1; si < n_stages; ++si) {
        root->stage_images.push_back(make_stage(si));
    }
    return root;
}

#if defined(STRATA_Q4_OPT) && !defined(_WIN32)
bool conv_kv_equal(const SavedConversation& a, const SavedConversation& b) {
    if (a.live.ids != b.live.ids) return false;
    if (a.live.gdn != b.live.gdn) return false;
    if (a.stage_images.size() != b.stage_images.size()) return false;
    auto stage_eq = [](const SavedConversation& x, const SavedConversation& y) -> bool {
        if (x.live.gdn != y.live.gdn) return false;
        if (x.kv.size() != y.kv.size()) return false;
        for (size_t i = 0; i < x.kv.size(); ++i) {
            if (x.kv[i].cells != y.kv[i].cells ||
                x.kv[i].pooled_rows != y.kv[i].pooled_rows ||
                !buf_equal(x.kv[i].k, y.kv[i].k) ||
                !buf_equal(x.kv[i].v, y.kv[i].v) ||
                !buf_equal(x.kv[i].k_scale, y.kv[i].k_scale) ||
                !buf_equal(x.kv[i].v_scale, y.kv[i].v_scale) ||
                !buf_equal(x.kv[i].pooled, y.kv[i].pooled)) {
                return false;
            }
        }
        return true;
    };
    if (!stage_eq(a, b)) return false;
    for (size_t i = 0; i < a.stage_images.size(); ++i) {
        if (!stage_eq(a.stage_images[i], b.stage_images[i])) return false;
    }
    return true;
}
#endif

void test_checkpoint_restore_preconditions_and_miss_fallback() {
    std::printf("[Test 1] Checkpoint restore preconditions, BADMIT prefix check, and MISS fallback...\n");

    const auto r_null = validate_checkpoint_restore_preconditions(nullptr, 44854, 3, true, true);
    check(!r_null.ok && r_null.reason.find("null") != std::string::npos,
          "null checkpoint rejected with explicit reason");

    ConversationCheckpoint ck;
    ck.ids = {10, 20, 30, 40};
    ck.stage_parts.resize(3);

    const auto r_cvec = validate_checkpoint_restore_preconditions(&ck, 4, 3, false, true);
    check(!r_cvec.ok && r_cvec.reason.find("cvec") != std::string::npos,
          "cvec mode mismatch rejected before restore");

    const auto r_loop = validate_checkpoint_restore_preconditions(&ck, 4, 3, true, false);
    check(!r_loop.ok && r_loop.reason.find("loop") != std::string::npos,
          "loop/LoRA mode mismatch rejected before restore");

    const auto r_stages = validate_checkpoint_restore_preconditions(&ck, 4, 2, true, true);
    check(!r_stages.ok && r_stages.reason.find("stage_parts") != std::string::npos,
          "stage_parts count mismatch rejected before restore");

    const auto r_len = validate_checkpoint_restore_preconditions(&ck, 8, 3, true, true);
    check(!r_len.ok && r_len.reason.find("ids length") != std::string::npos,
          "resume token length mismatch rejected before restore");

    const auto r_ok = validate_checkpoint_restore_preconditions(&ck, 4, 3, true, true);
    check(r_ok.ok && r_ok.reason.empty(), "valid checkpoint passes preconditions");

#ifdef STRATA_Q4_OPT
    // Verify frozen zero-copy checkpoint (where direct ck.ids is empty and tokens live in ck.shared->ids)
    ConversationCheckpoint frozen;
    auto payload = std::make_shared<ConvCheckpointPayload>();
    payload->ids = {10, 20, 30, 40};
    frozen.shared_payload = payload;
    frozen.stage_parts.resize(3);
    check(frozen.ids.empty() && frozen.ids_view().size() == 4, "frozen checkpoint stores tokens in shared payload");
    const auto r_frozen_ok = validate_checkpoint_restore_preconditions(&frozen, 4, 3, true, true);
    check(r_frozen_ok.ok, "frozen shared checkpoint passes preconditions");

    // BADMIT kept-checkpoint prefix check MUST reject frozen checkpoint when t.pfx == 0!
    const std::vector<int64_t> prompt_match = {10, 20, 30, 40, 50, 60};
    const std::vector<int64_t> prompt_diff  = {10, 20, 99, 40, 50, 60};
    check(!badmit_kept_checkpoint_matches_prefix(frozen, 0, prompt_match),
          "BADMIT drops frozen checkpoint when pfx == 0 (never keeps stale length-0 wrapper)");
    check(badmit_kept_checkpoint_matches_prefix(frozen, 4, prompt_match),
          "BADMIT retains frozen checkpoint when exact prefix matches");
    check(!badmit_kept_checkpoint_matches_prefix(frozen, 4, prompt_diff),
          "BADMIT drops frozen checkpoint when prefix tokens diverge");
#endif

    const std::vector<int64_t> prompt_base = {10, 20, 30, 40, 50};
    const std::vector<int64_t> prompt_bad  = {10, 20, 31, 40, 50};
    check(!badmit_kept_checkpoint_matches_prefix(ck, 0, prompt_base), "BADMIT rejects non-empty ckpt at pfx == 0");
    check(!badmit_kept_checkpoint_matches_prefix(ck, 3, prompt_base), "BADMIT rejects ckpt longer than pfx");
    check(badmit_kept_checkpoint_matches_prefix(ck, 4, prompt_base), "BADMIT keeps matching prefix ckpt");
    check(!badmit_kept_checkpoint_matches_prefix(ck, 4, prompt_bad), "BADMIT rejects divergent prefix ckpt");

    check(checkpoint_restore_can_fallback_to_miss(true),
          "healthy GPU allows graceful MISS fallback instead of process exit(1)");
    check(!checkpoint_restore_can_fallback_to_miss(false),
          "unhealthy GPU with sticky CUDA fault still aborts fail-closed");
}

void test_strsess_v2_header_and_compat_key() {
    std::printf("[Test 2] .strsess V2 header offsets, compat_key parity, and non-destructive namespaces...\n");

    // Known vector checked cross-language against terminal/serve/nvme_reaper.py:compute_cache_compat_key_hex16
    const std::string kv_vec = session_cache_compat_key_hex16(0x0123456789abcdefULL, 0xfedcba9876543210ULL);
    check(kv_vec == "22015b79779e0e40",
          "compat_key matches nvme_reaper.py:compute_cache_compat_key_hex16 byte-for-byte");

    SessionConfig base_cfg;
    base_cfg.engine_version = "0.9.0";
    base_cfg.backend = "cuda";
    base_cfg.kv = "fp8";
    base_cfg.max_context = 524288;
    base_cfg.kv_resident = 0;
    base_cfg.mtp_window = 3;
    base_cfg.kv_rot = false;
    base_cfg.rope = {1, 1000000.0, 1.0, 1.0, 0, 0.0, 1.0, 32.0, 1.0};
    base_cfg.switches = {{"native_qsa", 1}, {"native_gdn", 1}};
    base_cfg.layer_split = {12, 24, 36};
    base_cfg.snapshot_format_version = 2;
    base_cfg.gdn_state_dtype = 0;
    base_cfg.head_dim = 128;
    base_cfg.n_layers = 48;
    base_cfg.qsa_idx_fp16 = false;
    base_cfg.lora_stack = {{"lora_hash_a", 0x3f800000u}};

    const uint64_t fp_a = session_compat_config_fingerprint(base_cfg);
    const std::string key_a = session_cache_compat_key_hex16(0xAAAA111122223333ULL, fp_a);
    check(fp_a == 0x7fdbbc65efbdffdaULL && key_a == "fbfe92c0b16be02b",
          "COMPAT01 config_fp and compat_key match exact canonical golden test vector");

    // Class B change: engine_version bump + reordered switches MUST preserve compat_key!
    SessionConfig class_b = base_cfg;
    class_b.engine_version = "0.9.9-hotfix";
    std::reverse(class_b.switches.begin(), class_b.switches.end());
    const uint64_t fp_b = session_compat_config_fingerprint(class_b);
    check(fp_b == fp_a, "Class B engine_version bump and switch ordering preserve compat config_fp");
    check(session_cache_compat_key_hex16(0xAAAA111122223333ULL, fp_b) == key_a,
          "Class B changes preserve exact 16-hex compat_key");

    // Class A changes MUST change compat_key!
    SessionConfig diff_kv = base_cfg; diff_kv.kv = "int8";
    check(session_compat_config_fingerprint(diff_kv) != fp_a, "Class A kv format change rotates config_fp");

    SessionConfig diff_split = base_cfg; diff_split.layer_split = {16, 32};
    check(session_compat_config_fingerprint(diff_split) != fp_a, "Class A layer_split change rotates config_fp");

    SessionConfig diff_lora = base_cfg; diff_lora.lora_stack = {{"lora_hash_b", 0x3f800000u}};
    check(session_compat_config_fingerprint(diff_lora) != fp_a, "Class A LoRA change rotates config_fp");

    SessionConfig diff_idx = base_cfg; diff_idx.qsa_idx_fp16 = true;
    check(session_compat_config_fingerprint(diff_idx) != fp_a, "Class A qsa_idx_fp16 change rotates config_fp");

    check(session_cache_compat_key_hex16(0xBBBB111122223333ULL, fp_a) != key_a,
          "model_fp change rotates 16-hex compat_key");

    // Verify default-0 gating on STRATA_CACHE_COMPAT_NS
    set_env_var("STRATA_CACHE_COMPAT_NS", nullptr);
    check(!session_cache_compat_ns_enabled(), "STRATA_CACHE_COMPAT_NS defaults to OFF (0)");
#ifdef STRATA_Q4_OPT
    set_env_var("STRATA_CACHE_COMPAT_NS", "1");
    check(session_cache_compat_ns_enabled(), "STRATA_CACHE_COMPAT_NS=1 enables namespacing under STRATA_Q4_OPT");
    set_env_var("STRATA_CACHE_COMPAT_NS", nullptr);
#endif

#if !defined(_WIN32)
    TempDir tmp("hdr_ns");
    const std::string skey = make_hex_key(0x21);
    const std::string key_b = session_cache_compat_key_hex16(0xAAAA111122223333ULL, session_compat_config_fingerprint(diff_lora));
    const SessionFileIdentity id_a{0xAAAA111122223333ULL, fp_a};
    const SessionFileIdentity id_b{0xAAAA111122223333ULL, session_compat_config_fingerprint(diff_lora)};
    const std::array<int64_t, 4> ls{12, 24, 36, 0};

    // 1. Open under namespace A, write a session, verify raw .strsess byte offsets!
    {
        NvmeIoManager mgr_a;
        std::string err;
        check(mgr_a.start(tmp.path, id_a, ls, 0, err, nullptr, key_a), "NvmeIoManager opens namespace A");
        check(mgr_a.store().compat_key() == key_a, "store().compat_key() matches key_a");
        check(mgr_a.store().root() == tmp.path / key_a, "store().root() is <base>/<compat_key_a>");
        check(mgr_a.store().base_root() == tmp.path, "store().base_root() stays <base>");
        check(fs::is_regular_file(tmp.path / key_a / "compat_meta.json"), "compat_meta.json written in namespace A");

        auto conv = make_synthetic_session(600, 7, 11, skey, 1);
        SessionV2WriteOptions wo;
        wo.session_key = skey;
        wo.tmp_dir = mgr_a.store().tmp_dir().string();
        wo.shard_lock_path = mgr_a.store().session_shard_lock(skey).string();
        check(mgr_a.store().ensure_session_shard(skey, err), "ensure_session_shard A");
        const fs::path spath = mgr_a.store().session_path(skey);
        size_t written = 0;
        check(session_file_write_v2(spath.string(), *conv, id_a, written, err, wo), "write .strsess V2 in namespace A");

        // Inspect exact raw header byte offsets matching terminal/serve/nvme_reaper.py:probe_strsess_v2_header
        std::ifstream ifs(spath, std::ios::binary);
        std::array<uint8_t, 256> hdr{};
        ifs.read(reinterpret_cast<char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
        check(static_cast<size_t>(ifs.gcount()) == 256, "read 256-byte raw .strsess header");
        check(std::memcmp(hdr.data(), "STRSESS\x02", 8) == 0, "magic at offset 0 is STRSESS\\x02");
        uint64_t disk_model = 0, disk_cfg = 0, disk_seq = 0, disk_total = 0, disk_hh = 0;
        std::memcpy(&disk_model, hdr.data() + 24, 8);
        std::memcpy(&disk_cfg, hdr.data() + 32, 8);
        std::memcpy(&disk_seq, hdr.data() + 40, 8);
        std::memcpy(&disk_total, hdr.data() + 64, 8);
        std::memcpy(&disk_hh, hdr.data() + 248, 8);
        check(disk_model == id_a.model, ".strsess model_fp at exact byte offset 24");
        check(disk_cfg == id_a.config, ".strsess config_fp at exact byte offset 32");
        check(disk_seq == 600ULL, ".strsess seq_len at exact byte offset 40");
        check(disk_total == fs::file_size(spath), ".strsess total_file_bytes at exact byte offset 64");
        check(disk_hh != 0ULL, ".strsess hdr_hash populated at exact byte offset 248");

        SessionV2HeaderInfo hinfo{};
        check(session_file_probe_v2(spath.string(), hinfo, err), "session_file_probe_v2 succeeds");
        check(hinfo.model_fp == id_a.model && hinfo.config_fp == id_a.config && hinfo.seq_len == 600ULL,
              "session_file_probe_v2 parses exact model_fp/config_fp/seq_len");
        mgr_a.shutdown();
    }

    // 2. Switch to namespace B: namespace A files MUST remain untouched!
    {
        NvmeIoManager mgr_b;
        std::string err;
        check(mgr_b.start(tmp.path, id_b, ls, 0, err, nullptr, key_b), "NvmeIoManager opens namespace B");
        const fs::path path_in_a = tmp.path / key_a / "sessions" / skey.substr(0, 2) / (skey + ".strsess");
        check(fs::is_regular_file(path_in_a), "switching to namespace B NEVER deletes namespace A files");
        SessionReadLimits lim;
        const std::string res_b = mgr_b.start_hydrate("req_b", skey, "", -1, "", lim, false, 600);
        check(res_b == "MISS", "session A returns MISS under namespace B");
        mgr_b.shutdown();
    }

    // 3. Switch back to namespace A: session A hydrates cleanly!
    {
        NvmeIoManager mgr_a2;
        std::string err;
        check(mgr_a2.start(tmp.path, id_a, ls, 0, err, nullptr, key_a), "NvmeIoManager re-opens namespace A");
        SessionReadLimits lim;
        const std::string res_a = mgr_a2.start_hydrate("req_a", skey, "", -1, "", lim, false, 600);
        check(res_a == "QUEUED req_a", "session A hydrates cleanly after switching back to namespace A");
        std::shared_ptr<SavedConversation> out_c;
        size_t out_toks = 0;
        std::string out_err;
        HydratePollState st = HydratePollState::Pending;
        for (int i = 0; i < 200 && st == HydratePollState::Pending; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            st = mgr_a2.poll_hydrate("req_a", out_c, out_toks, out_err);
        }
        check(st == HydratePollState::Ready && out_toks == 600, "hydrated session A has 600 tokens");

#ifdef STRATA_Q4_OPT
        // 4. Provenance mismatch inside same namespace -> clean MISS, file LEFT UNTOUCHED (not quarantined)!
        const std::string skey_wrong = make_hex_key(0x42);
        auto conv_w = make_synthetic_session(600, 9, 13, skey_wrong, 1);
        check(mgr_a2.store().ensure_session_shard(skey_wrong, err), "ensure shard for mismatch file");
        const fs::path spath_w = mgr_a2.store().session_path(skey_wrong);
        SessionV2WriteOptions wo_w;
        wo_w.session_key = skey_wrong;
        wo_w.tmp_dir = mgr_a2.store().tmp_dir().string();
        wo_w.shard_lock_path = mgr_a2.store().session_shard_lock(skey_wrong).string();
        size_t ww = 0;
        check(session_file_write_v2(spath_w.string(), *conv_w, id_b, ww, err, wo_w), "write mismatched-fp .strsess");
        const std::string res_mm = mgr_a2.start_hydrate("req_mm", skey_wrong, "", -1, "", lim, false, 600);
        check(res_mm == "MISS", "mismatched model_fp/config_fp returns clean MISS");
        check(fs::is_regular_file(spath_w), "mismatched .strsess file is left UNTOUCHED (not quarantined)");

        // 5. Genuine header corruption -> clean MISS + quarantined into <ns>/tmp/corrupt_*!
        const std::string skey_bad = make_hex_key(0x63);
        check(mgr_a2.store().ensure_session_shard(skey_bad, err), "ensure shard for corrupt file");
        const fs::path spath_bad = mgr_a2.store().session_path(skey_bad);
        {
            std::ofstream ofs(spath_bad, std::ios::binary);
            std::vector<uint8_t> junk(16384, 0xA5);
            ofs.write(reinterpret_cast<const char*>(junk.data()), static_cast<std::streamsize>(junk.size()));
        }
        const std::string res_corrupt = mgr_a2.start_hydrate("req_bad", skey_bad, "", -1, "", lim, false, 600);
        check(res_corrupt == "MISS", "corrupt .strsess header returns clean MISS");
        check(!fs::exists(spath_bad), "corrupt .strsess file is quarantined out of sessions/");
#endif
        mgr_a2.shutdown();
    }
#endif
}

#if defined(STRATA_Q4_OPT) && !defined(_WIN32)
void test_nvme_flush_all_idempotency_and_bypass() {
    std::printf("[Test 3] NVME_FLUSH_ALL sequential bypass, TBW debit, deadline, and idempotency...\n");
    set_env_var("STRATA_NVME_DELTA_V2", "0");
    set_env_var("STRATA_NVME_DELTA_V3", "0");

    TempDir tmp("flush_all");
    const SessionFileIdentity id{0x1234567890ABCDEFULL, 0x0FEDCBA987654321ULL};
    const std::string ckey = session_cache_compat_key_hex16(id.model, id.config);
    const std::array<int64_t, 4> ls{0, 0, 0, 0};

    NvmeIoManager mgr;
    std::string err;
    check(mgr.start(tmp.path, id, ls, 0, err, nullptr, ckey), "start NvmeIoManager for flush test");

    // Set an impossibly tiny queue cap (1 KiB) AND an exhausted daily TBW budget (1 KiB).
    mgr.set_write_queue_max_bytes(1024);
    TbwWriteGovernor::Config tight_cfg{};
    tight_cfg.daily_budget_bytes = 1024;
    tight_cfg.soft_bytes_per_day = 512;
    tight_cfg.hard_bytes_per_day = 1024;
    mgr.set_tbw_config_for_test(tight_cfg);
    mgr.record_tbw_write_for_test(4096, false);
    check(mgr.tbw_regime() == TbwWriteGovernor::Regime::Hard, "governor is in Hard regime before shutdown flush");

    const std::string k1 = make_hex_key(0x71);
    const std::string k2 = make_hex_key(0x72);
    auto s1 = make_synthetic_session(600, 1, 2, k1, 1);
    auto s2 = make_synthetic_session(640, 3, 4, k2, 1);

    // Ordinary idle write MUST be rejected under tight queue + Hard TBW!
    check(!mgr.enqueue_write(s1, k1, false, "", false, false, NvmeWriteReason::IdleShadow),
          "idle shadow write rejected under tight queue + Hard TBW");

    // Synchronous shutdown flush MUST bypass BOTH queue cap and TBW pause, writing both entries and debiting TBW!
    const uint64_t tbw_before = mgr.tbw_rolling_24h_bytes();
    const auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    size_t w1 = 0, w2 = 0;
    bool sk1 = false, sk2 = false;
    std::string ferr;
    check(mgr.flush_entry_blocking_shutdown(s1, k1, "", dl, &w1, &sk1, &ferr) && !sk1 && w1 > 0,
          "flush_entry_blocking_shutdown writes s1 bypassing queue cap & TBW pause");
    check(mgr.flush_entry_blocking_shutdown(s2, k2, "", dl, &w2, &sk2, &ferr) && !sk2 && w2 > 0,
          "flush_entry_blocking_shutdown writes s2 bypassing queue cap & TBW pause");
    check(mgr.tbw_rolling_24h_bytes() >= tbw_before + w1 + w2,
          "shutdown flush still debits actual written bytes to TbwWriteGovernor");

    // Idempotency: second call on the exact same clean entries MUST skip cleanly with 0 bytes written!
    size_t w1_again = 999, w2_again = 999;
    bool sk1_again = false, sk2_again = false;
    check(mgr.flush_entry_blocking_shutdown(s1, k1, "", dl, &w1_again, &sk1_again, &ferr) && sk1_again && w1_again == 0,
          "NVME_FLUSH_ALL repeat call on s1 is idempotent (skipped_clean=true, bytes=0)");
    check(mgr.flush_entry_blocking_shutdown(s2, k2, "", dl, &w2_again, &sk2_again, &ferr) && sk2_again && w2_again == 0,
          "NVME_FLUSH_ALL repeat call on s2 is idempotent (skipped_clean=true, bytes=0)");

    // Expired deadline returns false cleanly without crashing!
    const std::string k3 = make_hex_key(0x73);
    auto s3 = make_synthetic_session(600, 5, 6, k3, 1);
    const auto expired = std::chrono::steady_clock::now() - std::chrono::milliseconds(10);
    size_t w3 = 0;
    bool sk3 = false;
    check(!mgr.flush_entry_blocking_shutdown(s3, k3, "", expired, &w3, &sk3, &ferr) &&
          ferr.find("deadline") != std::string::npos,
          "expired shutdown flush deadline returns false cleanly");

    mgr.persist_tbw_state();
    check(fs::is_regular_file(tmp.path / "tbw_governor_state.json"),
          "tbw_governor_state.json persists at shared base_root() across compat namespaces");
    mgr.shutdown();
}

void test_idle_shadow_sync_and_daily_tbw_budget() {
    std::printf("[Test 4] Idle shadow sync gating and atomic daily TBW budget token bucket...\n");
    set_env_var("STRATA_NVME_DELTA_V2", "0");
    set_env_var("STRATA_NVME_DELTA_V3", "0");

    // 1. ConversationCache idle shadow sync selection (even when GDSF is OFF!)
    ConversationCache cache(size_t(512) << 20, 16, 0);
    cache.set_gdsf_enabled_for_test(false);

    const std::string ka = make_hex_key(0x81);
    const std::string kb = make_hex_key(0x82);
    auto ca = make_synthetic_session(20000, 1, 2, ka, 1);
    auto cb = make_synthetic_session(20000, 3, 4, kb, 1);
    check(cache.put_shared(ca, 0), "put ca into cache");
    check(cache.put_shared(cb, 0), "put cb into cache");
    check(ca->last_active_ms > 0 && cb->last_active_ms > 0,
          "last_active_ms stamped unconditionally even when GDSF is OFF");

    // Simulate ca idle for 60s, cb active just now, and ca already committed 10000 tokens (delta 10000 < 16384)
    const uint64_t now_ms = SavedConversation::steady_ms_now();
    ca->last_active_ms = now_ms - 60000ULL;
    cb->last_active_ms = now_ms - 1000ULL;
    ca->ensure_io_guard().nvme_clean_seq.store(10000ULL, std::memory_order_release);

    auto elig1 = cache.dirty_nvme_entries_for_shadow(512, 30000ULL, 16384ULL, now_ms);
    check(elig1.empty(), "shadow sync skips ca (delta < 16384) and cb (not idle 30s)");

    // Lower delta threshold to 8192 -> ca becomes eligible, cb still too fresh!
    auto elig2 = cache.dirty_nvme_entries_for_shadow(512, 30000ULL, 8192ULL, now_ms);
    check(elig2.size() == 1 && elig2[0]->nvme_key == ka,
          "shadow sync selects idle ca once delta >= min_delta while skipping active cb");

    // 2. Atomic TbwWriteGovernor daily budget token bucket + eviction bypass + cancel refund
    TempDir tbw_tmp("tbw_budget");
    TbwWriteGovernor::Config cfg{};
    cfg.daily_budget_bytes = 100000ULL;
    cfg.hard_bytes_per_day = 100000ULL;
    cfg.soft_bytes_per_day = 85000ULL;
    TbwWriteGovernor gov(cfg);
    gov.set_force_ram_only_path((tbw_tmp.path / "no_force_ram_only").string());
    const uint64_t t0 = 72000ULL;

    check(gov.try_reserve(NvmeWriteReason::IdleShadow, 60000ULL, 20000, 2, false, false, t0),
          "IdleShadow 60KB admitted within 100KB daily budget");
    check(gov.reserved_bytes() == 60000ULL, "reserved_bytes tracks in-flight reservation");
    check(!gov.try_reserve(NvmeWriteReason::IdleShadow, 50000ULL, 20000, 2, false, false, t0),
          "concurrent IdleShadow 50KB paused when 60KB+50KB > 100KB daily budget");
    check(gov.paused_count() == 1, "paused_count incremented on budget pause");

    // Cancel refunds reservation cleanly
    gov.release_reservation(60000ULL);
    check(gov.reserved_bytes() == 0ULL, "cancel refunds reserved_bytes to 0");

    // Fill rolling usage to 90KB (> soft 85KB, < budget 100KB)
    gov.record_write(90000ULL, false, t0);
    check(!gov.try_reserve(NvmeWriteReason::IdleShadow, 5000ULL, 20000, 2, false, false, t0),
          "IdleShadow paused in Soft band (>=85% daily budget)");
    check(gov.try_reserve(NvmeWriteReason::Eviction, 30000ULL, 20000, 2, false, false, t0),
          "Eviction bypasses daily_budget_bytes pause so RAM pressure never drops sessions");
    gov.commit_reservation(30000ULL, 25000ULL, false, t0);
    check(gov.reserved_bytes() == 0ULL && gov.rolling_24h_bytes(t0) == 115000ULL,
          "Eviction debits actual written bytes cleanly");
    check(!gov.try_reserve(NvmeWriteReason::Base, 5000ULL, 20000, 2, false, false, t0),
          "Base paused once rolling exceeds daily_budget_bytes");
    check(gov.try_reserve(NvmeWriteReason::Shutdown, 20000ULL, 20000, 2, false, false, t0),
          "Shutdown always bypasses daily_budget_bytes pause");
    gov.commit_reservation(20000ULL, 18000ULL, false, t0);
    check(gov.rolling_24h_bytes(t0) == 133000ULL, "Shutdown debits actual written bytes");

    // 3. Cross-language tbw_governor_state.json schema parity (C++ engine_buckets + Python dict buckets)
    const fs::path py_state = tbw_tmp.path / "py_tbw_state.json";
    const uint64_t cur_unix_hr = static_cast<uint64_t>(std::max<std::time_t>(0, std::time(nullptr))) / 3600ULL;
    {
        std::ofstream ofs(py_state);
        ofs << "{\"version\":1,\"buckets\":{\"" << cur_unix_hr << "\":54321},\"daily_budget_bytes\":100000}\n";
    }
    TbwWriteGovernor gov_from_py(cfg);
    gov_from_py.set_force_ram_only_path((tbw_tmp.path / "no_force_ram_only").string());
    check(gov_from_py.load_state_file(py_state.string(), t0) && gov_from_py.rolling_24h_bytes(t0) == 54321ULL,
          "C++ TbwWriteGovernor loads Python DailyTbwBudget dict-schema tbw_governor_state.json");
    const fs::path cpp_state = tbw_tmp.path / "cpp_tbw_state.json";
    check(gov_from_py.save_state_file(cpp_state.string(), t0), "C++ save_state_file writes canonical C++ list schema");
    {
        std::ifstream ifs(cpp_state);
        std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        check(txt.find("\"buckets\":[") != std::string::npos && txt.find("\"unix_hour\":") != std::string::npos,
              "C++ tbw_governor_state.json keeps canonical list buckets schema for read-only Python summation");
    }
}

void test_delta_v3_append_only_pooled_recovery_and_corruption() {
    std::printf("[Test 5] Delta V3 append-only QSA+pooled, post-restart recovery, pruning, rollback & corruption...\n");
    set_env_var("STRATA_NVME_DELTA_V3", "1");
    set_env_var("STRATA_NVME_DELTA_KEEP_CKPTS", "1");
    set_env_var("STRATA_NVME_DELTA_SLOT_MIB", "1");

    TempDir tmp("delta_v3");
    const std::string skey = make_hex_key(0x91);
    const SessionFileIdentity id{0x5555666677778888ULL, 0x1111222233334444ULL};
    const std::string prefix = (tmp.path / (skey + ".strsess")).string();
    const std::string lock_p = (tmp.path / ".shard.lock").string();

    // Turn 1: 269 tokens (4 full 64-tok chunks + 13 tail tokens) with 2 stages, pooled idx_block=4, and 5 checkpoints!
    auto turn1 = make_synthetic_session(269, 5, 19, skey, 2, 4, /*add_rich_ckpts=*/true);
    spill_v2_detail::DeltaSessionState st1{};
    size_t bw1 = 0;
    std::string err;
    check(spill_v2_detail::write_conversation_delta_v2(
              prefix, lock_p, *turn1, id, skey, "", st1, nullptr, nullptr, bw1, err),
          "Delta V3 Turn 1 write succeeds");
    check(st1.commit_seq == 1 && st1.committed_chunks == 4 && st1.is_v3 &&
          (st1.v3_flags & kQsaDeltaFlagIncludesPooled) != 0,
          "Delta V3 Turn 1 commits 4 QSA+pooled chunks with STRQSA03/STRGDN03 flags");

    // Read Turn 1 via streaming callback & verify bit-exact KV + pooled + checkpoint pruning
    SavedConversation rd1;
    size_t br1 = 0;
    spill_v2_detail::DeltaSessionState rd_st1{};
    SessionV2ReadOptions ro{};
    check(spill_v2_detail::read_conversation_delta_v2(
              prefix, lock_p, id, skey, ro, rd1, br1, err, &rd_st1),
          "Delta V3 Turn 1 streaming restore succeeds");
    check(conv_kv_equal(*turn1, rd1), "Delta V3 Turn 1 restore is 100% bit-exact (including chunked pooled + spare row)");
    // 5 checkpoints: [64(pinned), 96, 128, 192(turn_k_preserved), 224(deepest unpinned)] -> kept = {64, 192, 224} = 3!
    check(rd1.checkpoints.size() == 3, "Delta V3 checkpoint pruning retains pinned + turn_k + 1 deepest unpinned (3/5)");
    check(rd1.checkpoints[0].ids.size() == 64 && rd1.checkpoints[1].ids.size() == 192 && rd1.checkpoints[2].ids.size() == 224,
          "Delta V3 checkpoint pruning preserves exact pinned(64), turn_k(192), and deepest(224) checkpoints");

    // Turn 2: extend exact Turn 1 prefix to 405 tokens (6 full chunks = +2 new chunks)
    // Simulate a process restart with a FRESH zeroed DeltaSessionState!
    auto turn2 = make_synthetic_session(405, 5, 19, skey, 2, 4, /*add_rich_ckpts=*/false);
    // Copy exact Turn 1 prefix bytes into Turn 2 so chunks [0..3] match on-disk immutable QSA+pooled!
    for (size_t si = 0; si < 2; ++si) {
        const SavedConversation& src = (si == 0) ? *turn1 : turn1->stage_images[0];
        SavedConversation& dst = (si == 0) ? *turn2 : turn2->stage_images[0];
        std::copy(src.live.ids.begin(), src.live.ids.end(), dst.live.ids.begin());
        const size_t cov_k = 4 * 64 * 4 * 64;
        const size_t cov_s = 4 * 64 * 4 * 2;
        const size_t cov_p = 4 * 16 * 64 * 2;
        auto copy_prefix = [](const ConversationBuffer& a, ConversationBuffer& b, size_t n) {
            std::vector<uint8_t> tmpb(n);
            spill_v2_detail::copy_buf_slice(a, 0, n, tmpb.data());
            spill_v2_detail::write_buf_slice(b, 0, n, tmpb.data());
        };
        copy_prefix(src.kv[0].k, dst.kv[0].k, cov_k);
        copy_prefix(src.kv[0].v, dst.kv[0].v, cov_k);
        copy_prefix(src.kv[0].k_scale, dst.kv[0].k_scale, cov_s);
        copy_prefix(src.kv[0].v_scale, dst.kv[0].v_scale, cov_s);
        copy_prefix(src.kv[0].pooled, dst.kv[0].pooled, cov_p);
    }

    const uint64_t qsa_size_before = fs::file_size(prefix + ".qsa.delta");
    spill_v2_detail::DeltaSessionState st_restarted{}; // fresh empty state after restart!
    size_t bw2 = 0;
    check(spill_v2_detail::write_conversation_delta_v2(
              prefix, lock_p, *turn2, id, skey, "", st_restarted, nullptr, nullptr, bw2, err),
          "Delta V3 Turn 2 post-restart append succeeds");
    check(st_restarted.commit_seq == 2 && st_restarted.committed_chunks == 6,
          "Delta V3 Turn 2 recovers commit_seq=2 and appends chunks 4..5 (committed_chunks=6)");
    const uint64_t qsa_size_after = fs::file_size(prefix + ".qsa.delta");
    check(qsa_size_after == qsa_size_before + 2ULL * st_restarted.qsa_chunk_bytes,
          ".qsa.delta grew by EXACTLY 2 delta chunks after restart (0 full rewrite)");

    SavedConversation rd2;
    size_t br2 = 0;
    check(spill_v2_detail::read_conversation_delta_v2(
              prefix, lock_p, id, skey, ro, rd2, br2, err),
          "Delta V3 Turn 2 streaming restore succeeds");
    check(conv_kv_equal(*turn2, rd2), "Delta V3 Turn 2 post-restart append restore is 100% bit-exact");

    // Provenance mismatch returns compat_mismatch=true cleanly!
    SavedConversation rd_mm;
    size_t br_mm = 0;
    bool mm_flag = false;
    const SessionFileIdentity wrong_id{id.model, id.config ^ 1ULL};
    check(!spill_v2_detail::read_conversation_delta_v2(
              prefix, lock_p, wrong_id, skey, ro, rd_mm, br_mm, err, nullptr, &mm_flag) && mm_flag,
          "Delta V3 config_fp mismatch fails cleanly with compat_mismatch=true");

    // Torn-write rollback: corrupt Slot (2 & 1) = Slot 0 payload -> atomically rolls back to Slot 1 (Turn 1 = 269 tok)!
    {
        std::fstream fs_gdn(prefix + ".gdn.slots", std::ios::binary | std::ios::in | std::ios::out);
        fs_gdn.seekp(static_cast<std::streamoff>(kDeltaV2SlotHeaderBytes + 32));
        const uint8_t flip = 0xFF;
        fs_gdn.write(reinterpret_cast<const char*>(&flip), 1);
    }
    SavedConversation rd_rb;
    size_t br_rb = 0;
    check(spill_v2_detail::read_conversation_delta_v2(
              prefix, lock_p, id, skey, ro, rd_rb, br_rb, err),
          "Delta V3 rolls back atomically to previous valid Ping-Pong slot on torn write");
    check(rd_rb.live.ids.size() == 269 && conv_kv_equal(*turn1, rd_rb),
          "Delta V3 rollback restores exact Turn 1 state (269 tokens)");

    // Truncated .qsa.delta -> clean failure (MISS), zero crash, output cleared!
    {
        fs::resize_file(prefix + ".qsa.delta", kDeltaV2SlotHeaderBytes + st_restarted.qsa_chunk_bytes);
    }
    SavedConversation rd_trunc;
    size_t br_trunc = 0;
    check(!spill_v2_detail::read_conversation_delta_v2(
              prefix, lock_p, id, skey, ro, rd_trunc, br_trunc, err) && rd_trunc.live.ids.empty(),
          "truncated .qsa.delta fails cleanly with empty output (MISS, no crash)");

    set_env_var("STRATA_NVME_DELTA_V3", nullptr);
    set_env_var("STRATA_NVME_DELTA_KEEP_CKPTS", nullptr);
    set_env_var("STRATA_NVME_DELTA_SLOT_MIB", nullptr);
}

void test_delta_v3_post_token64_edit_corruption_guards_and_shutdown_cancel() {
    std::printf("[Test 6] Post-token-64 edit full-prefix guard, corrupt header/bounds guards, deadline cancel, quarantine sweep, and reboot-safe TBW...\n");
    TempDir td("hardening");
    set_env_var("STRATA_NVME_DELTA_V3", "1");
    set_env_var("STRATA_NVME_DELTA_KEEP_CKPTS", "1");
    set_env_var("STRATA_NVME_DELTA_SLOT_MIB", "4");

    const std::string skey = make_hex_key(0x73);
    const std::string prefix = (td.path / "session_think_strip").string();
    const std::string lock_p = (td.path / "shard.lock").string();
    const SessionFileIdentity id{0x1122334455667788ULL, 0x8877665544332211ULL};

    // 1. Multi-turn post-token-64 edit (e.g. stripping reasoning block after system prompt [0..63])
    //    must invalidate committed_prefix_hash64 and rewrite ALL QSA+pooled chunks (in-process AND post-restart)!
    auto turn1 = make_synthetic_session(600, 11, 21, skey, 2, 4, false);
#ifdef STRATA_WITH_LOOP
    turn1->loop_key = 0xfeedfacecafebeefULL;
    for (auto& stg : turn1->stage_images) stg.loop_key = 0xfeedfacecafebeefULL;
#endif
    spill_v2_detail::DeltaSessionState st{};
    size_t bw1 = 0;
    std::string err;
    check(spill_v2_detail::write_conversation_delta_v2(
              prefix, lock_p, *turn1, id, skey, "", st, nullptr, nullptr, bw1, err),
          "Delta V3 Turn 1 (600 tok = 9 chunks) commits cleanly");
    check(st.committed_chunks == 9 && st.committed_prefix_hash64 != 0,
          "Delta V3 Turn 1 stamps committed_prefix_hash64 over all 576 committed chunk tokens");

    // Verify loop_key round-trips through Delta V3 idx_tail
    SessionV2ReadOptions ro;
    SavedConversation rd1;
    size_t br1 = 0;
    check(spill_v2_detail::read_conversation_delta_v2(
              prefix, lock_p, id, skey, ro, rd1, br1, err),
          "Delta V3 Turn 1 restores cleanly");
#ifdef STRATA_WITH_LOOP
    check(rd1.loop_key == 0xfeedfacecafebeefULL &&
          rd1.stage_images[0].loop_key == 0xfeedfacecafebeefULL,
          "Delta V3 preserves per-stage loop_key across NVMe round-trip");
#endif

    // Turn 2: keep tokens [0..63] IDENTICAL (same prefix64_hash64!), mutate tokens [260..500]
    //         and grow to 700 tokens (10 chunks >= 9) with distinct KV + pooled values!
    auto turn2 = make_synthetic_session(700, 77, 88, skey, 2, 4, false);
    for (size_t i = 0; i < 64; ++i) {
        turn2->live.ids[i] = turn1->live.ids[i];
        turn2->stage_images[0].live.ids[i] = turn1->stage_images[0].live.ids[i];
    }
    check(spill_v2_detail::tokens_prefix64_hash(turn1->live.ids) ==
          spill_v2_detail::tokens_prefix64_hash(turn2->live.ids),
          "Turn 2 shares identical first-64-token prefix64_hash64 with Turn 1");
    check(spill_v2_detail::tokens_prefix_n_hash(turn1->live.ids, 576) !=
          spill_v2_detail::tokens_prefix_n_hash(turn2->live.ids, 576),
          "Turn 2 diverges from Turn 1 after token 64 (simulated stripped reasoning block)");

    size_t bw2 = 0;
    check(spill_v2_detail::write_conversation_delta_v2(
              prefix, lock_p, *turn2, id, skey, "", st, nullptr, nullptr, bw2, err),
          "Delta V3 Turn 2 (in-process) detects post-token-64 edit and rewrites cleanly");
    check(st.committed_chunks == 10, "Delta V3 Turn 2 commits all 10 chunks");

    SavedConversation rd2;
    size_t br2 = 0;
    check(spill_v2_detail::read_conversation_delta_v2(
              prefix, lock_p, id, skey, ro, rd2, br2, err),
          "Delta V3 Turn 2 restores cleanly");
    check(conv_kv_equal(*turn2, rd2),
          "Delta V3 Turn 2 KV + pooled match Turn 2 bit-exact (zero stale chunks from Turn 1!)");

    // Turn 3 (post-restart cold state): same [0..63], mutated token 300, 768 tokens (12 chunks)
    auto turn3 = make_synthetic_session(768, 99, 105, skey, 2, 4, false);
    for (size_t i = 0; i < 64; ++i) {
        turn3->live.ids[i] = turn2->live.ids[i];
        turn3->stage_images[0].live.ids[i] = turn2->stage_images[0].live.ids[i];
    }
    spill_v2_detail::DeltaSessionState st_cold{};
    size_t bw3 = 0;
    check(spill_v2_detail::write_conversation_delta_v2(
              prefix, lock_p, *turn3, id, skey, "", st_cold, nullptr, nullptr, bw3, err),
          "Delta V3 Turn 3 (post-restart) detects post-token-64 divergence and forces full rewrite");
    SavedConversation rd3;
    size_t br3 = 0;
    check(spill_v2_detail::read_conversation_delta_v2(
              prefix, lock_p, id, skey, ro, rd3, br3, err) && conv_kv_equal(*turn3, rd3),
          "Delta V3 Turn 3 post-restart restore is 100% bit-exact");

    // Truncated .qsa.delta on append: auto-heals via full rewrite fallback!
    fs::resize_file(prefix + ".qsa.delta", kDeltaV2SlotHeaderBytes + st_cold.qsa_chunk_bytes);
    auto turn4 = make_synthetic_session(832, 99, 111, skey, 2, 4, false);
    for (size_t i = 0; i < 768; ++i) {
        turn4->live.ids[i] = turn3->live.ids[i];
        turn4->stage_images[0].live.ids[i] = turn3->stage_images[0].live.ids[i];
    }
    size_t bw4 = 0;
    check(spill_v2_detail::write_conversation_delta_v2(
              prefix, lock_p, *turn4, id, skey, "", st_cold, nullptr, nullptr, bw4, err),
          "Delta V3 Turn 4 heals truncated .qsa.delta via automatic full-rewrite fallback");
    SavedConversation rd4;
    size_t br4 = 0;
    check(spill_v2_detail::read_conversation_delta_v2(
              prefix, lock_p, id, skey, ro, rd4, br4, err) && conv_kv_equal(*turn4, rd4),
          "Delta V3 Turn 4 after truncation recovery restores bit-exact");

    // 2. Corrupt slot headers (qsa_chunk_bytes == 0 -> no SIGFPE; mul overflow -> rejected; write_buf_slice OOB -> false)
    {
        const std::string bad_prefix = (td.path / "corrupt_zero_chunk").string();
        const std::string bad_gdn = bad_prefix + ".gdn.slots";
        PingPongGdnSlotHeader bh{};
        std::memcpy(bh.magic, "STRGDN03", 8);
        bh.version = 3u;
        bh.commit_seq = 1;
        bh.t_leaf = 256;
        bh.committed_qsa_chunks = 4;
        bh.qsa_chunk_bytes = 0;  // previously caused divide-by-zero SIGFPE
        bh.model_fp = id.model;
        bh.config_fp = id.config;
        bh.slot_bytes = kDeltaV2SlotHeaderBytes * 2;
        bh.session_key = spill_v2_detail::key_to_bytes32(skey);
        bh.payload_crc32c = delta_v2_detail::crc32c(nullptr, 0);
        bh.header_crc32c = 0;
        bh.header_crc32c = delta_v2_detail::crc32c(&bh, delta_v2_detail::gdn_header_crc_size(bh));
        std::vector<uint8_t> raw(static_cast<size_t>(bh.slot_bytes * 2), 0);
        std::memcpy(raw.data(), &bh, sizeof(bh));
        std::ofstream ofs(bad_gdn, std::ios::binary | std::ios::trunc);
        ofs.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
        ofs.close();

        PingPongGdnSlotHeader probed{};
        std::string perr;
        check(!nvme_delta_v2_probe(bad_prefix, id.model, id.config, &bh.session_key, probed, perr),
              "nvme_delta_v2_probe rejects qsa_chunk_bytes==0 cleanly (no SIGFPE)");
        const DeltaV2RestoreResult rr = nvme_delta_v2_restore(bad_prefix, id.model, id.config, &bh.session_key);
        check(!rr.ok, "nvme_delta_v2_restore rejects qsa_chunk_bytes==0 cleanly (no SIGFPE)");

        // Overflowing committed_qsa_chunks * qsa_chunk_bytes
        bh.qsa_chunk_bytes = 4096;
        bh.committed_qsa_chunks = (UINT64_MAX / 4096ULL) + 1ULL;
        bh.header_crc32c = 0;
        bh.header_crc32c = delta_v2_detail::crc32c(&bh, delta_v2_detail::gdn_header_crc_size(bh));
        std::memcpy(raw.data(), &bh, sizeof(bh));
        std::ofstream ofs2(bad_gdn, std::ios::binary | std::ios::trunc);
        ofs2.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
        ofs2.close();
        check(!nvme_delta_v2_probe(bad_prefix, id.model, id.config, &bh.session_key, probed, perr),
              "nvme_delta_v2_probe rejects overflowing committed_qsa_chunks * qsa_chunk_bytes");

        // write_buf_slice rejects out-of-bounds cleanly
        ConversationBuffer small_buf;
        small_buf.resize_for_overwrite(16);
        const std::array<uint8_t, 8> src8{};
        check(!spill_v2_detail::write_buf_slice(small_buf, 12, 8, src8.data()),
              "write_buf_slice returns false on out-of-bounds slice");
        check(spill_v2_detail::write_buf_slice(small_buf, 8, 8, src8.data()),
              "write_buf_slice returns true on in-bounds slice");
    }

    // 3. In-loop deadline cancellation + cancel_writes_ aborts flush_entry_blocking_shutdown immediately
    {
        const std::string dl_prefix = (td.path / "deadline_cancel").string();
        spill_v2_detail::DeltaSessionState st_dl{};
        size_t bw_dl = 0;
        const int64_t past_ns = (std::chrono::steady_clock::now() - std::chrono::seconds(5))
                                    .time_since_epoch().count();
        check(!spill_v2_detail::write_conversation_delta_v2(
                  dl_prefix, lock_p, *turn1, id, skey, "", st_dl, nullptr, nullptr, bw_dl, err, past_ns),
              "write_conversation_delta_v2 aborts cleanly when deadline_steady_ns already elapsed");

        NvmeIoManager mgr;
        std::string serr;
        check(mgr.start(td.path / "mgr_cancel", id, {16, 32, 48, 64}, 0, serr, nullptr, "beef0123456789ab"),
              "NvmeIoManager starts for shutdown cancel & quarantine test");
        mgr.set_tbw_force_ram_only_path_for_test((td.path / "no_force_ram").string());

        // Drain/quiesce releases reservations and succeeds immediately when idle
        check(mgr.drain_and_quiesce_writes_until(std::chrono::steady_clock::now() + std::chrono::seconds(2)),
              "drain_and_quiesce_writes_until succeeds cleanly when queue is idle");
        check(mgr.tbw_reserved_bytes() == 0, "TBW reserved_bytes is 0 after drain_and_quiesce");

        // cancel_and_drain_writes aborts flush_entry_blocking_shutdown cleanly
        mgr.cancel_and_drain_writes();
        auto fresh_sess = make_synthetic_session(600, 33, 44, make_hex_key(0x91), 1, 4, false);
        size_t fwb = 0;
        bool fskip = false;
        std::string ferr;
        check(!mgr.flush_entry_blocking_shutdown(
                  fresh_sess, fresh_sess->nvme_key, "",
                  std::chrono::steady_clock::now() + std::chrono::seconds(10), &fwb, &fskip, &ferr) &&
                  ferr.find("cancel") != std::string::npos,
              "flush_entry_blocking_shutdown honors cancel_writes_ immediately");
        mgr.shutdown();
    }

    // 4. Atomic corrupt file quarantine uses .tmp suffix and is swept cleanly on store reopen
    {
        NvmeIoManager mgr;
        std::string serr;
        const fs::path qroot = td.path / "quarantine_ns";
        check(mgr.start(qroot, id, {16, 32, 48, 64}, 0, serr, nullptr, "c0ffee1234567890"),
              "NvmeIoManager starts for corrupt quarantine sweep test");
        const std::string ckey = make_hex_key(0xa5);
        check(mgr.store().ensure_session_shard(ckey, serr), "ensure_session_shard succeeds");
        const fs::path cpath = mgr.store().session_path(ckey);
        {
            std::ofstream ofs(cpath, std::ios::binary | std::ios::trunc);
            const std::vector<uint8_t> junk(8192, 0xCC);
            ofs.write(reinterpret_cast<const char*>(junk.data()), static_cast<std::streamsize>(junk.size()));
        }
        const std::string hr = mgr.start_hydrate("req-corrupt", ckey, "", -1, "", {}, false, 600, 0, 0);
        check(hr == "MISS", "corrupt .strsess triggers MISS and atomic quarantine");
        check(!fs::exists(cpath), "corrupt .strsess removed from sessions/");
        size_t tmp_corrupt_cnt = 0;
        for (const auto& de : fs::directory_iterator(mgr.store().tmp_dir())) {
            if (de.path().extension() == ".tmp" && de.path().filename().string().rfind("corrupt_", 0) == 0) {
                ++tmp_corrupt_cnt;
            }
        }
        check(tmp_corrupt_cnt == 1, "quarantined corrupt file placed in tmp/ with .tmp suffix for startup sweep");
        mgr.shutdown();

        NvmePersistStore reopen_store;
        size_t swept = 0;
        check(reopen_store.open(qroot, serr, &swept, "c0ffee1234567890") && swept >= 1,
              "NvmePersistStore::open sweeps quarantined corrupt_*.tmp files automatically");
        reopen_store.close();
    }

    // 5. Frozen zero-copy checkpoint (ids_view) + idle shadow backoff + reboot-safe TBW load
    {
        auto zpayload = std::make_shared<ConvCheckpointPayload>();
        zpayload->ids = {10, 20, 30, 40};
        ConversationCheckpoint zc;
        zc.shared_payload = std::move(zpayload);
        zc.stage_parts.resize(2);
        check(zc.ids.empty() && zc.ids_view().size() == 4,
              "frozen zero-copy checkpoint keeps empty local ids and valid ids_view()");
        const auto pre = validate_checkpoint_restore_preconditions(&zc, 4, 2, true, true, 1);
        check(pre.ok, "validate_checkpoint_restore_preconditions passes on frozen zero-copy checkpoint");
        const std::vector<int64_t> prompt64 = {10, 20, 30, 40, 50};
        check(badmit_kept_checkpoint_matches_prefix(zc, 4, prompt64),
              "badmit_kept_checkpoint_matches_prefix matches frozen zero-copy checkpoint via ids_view()");

        // Idle shadow backoff via shadow_retry_after_ms
        ConversationCache cc(256ULL << 20, 8, 0);
        auto ep = make_synthetic_session(600, 5, 6, make_hex_key(0xb2), 1, 4, false);
        check(cc.put_shared(ep, 0), "put_shared ep into cache for backoff test");
        ep->last_active_ms = 1000;
        ep->shadow_retry_after_ms = 50000;
        check(cc.dirty_nvme_entries_for_shadow(512, 1000, 100, 20000).empty(),
              "dirty_nvme_entries_for_shadow suppresses candidate during shadow_retry_after_ms backoff");
        check(cc.dirty_nvme_entries_for_shadow(512, 1000, 100, 60000).size() == 1,
              "dirty_nvme_entries_for_shadow re-enables candidate once shadow_retry_after_ms expires");

        // Reboot-safe TBW load (now_s=10s after boot still loads a bucket from 5 hours earlier!)
        TbwWriteGovernor::Config cfg{};
        cfg.daily_budget_bytes = uint64_t(10) << 30;
        cfg.hard_bytes_per_day = cfg.daily_budget_bytes;
        cfg.soft_bytes_per_day = (cfg.daily_budget_bytes * 85ULL) / 100ULL;
        const std::string tbw_path = (td.path / "reboot_tbw.json").string();
        const uint64_t cur_unix_hr =
            static_cast<uint64_t>(std::max<std::time_t>(0, std::time(nullptr))) / 3600ULL;
        const uint64_t old_uh = cur_unix_hr >= 5 ? (cur_unix_hr - 5) : 0;
        {
            std::ofstream ofs(tbw_path, std::ios::trunc);
            ofs << "{\"version\":1,\"buckets\":[{\"unix_hour\":" << old_uh
                << ",\"bytes\":123456789,\"hard_base_bytes\":0}]}\n";
        }
        TbwWriteGovernor gov(cfg);
        gov.set_force_ram_only_path((td.path / "no_force_ram").string());
        check(gov.load_state_file(tbw_path, /*now_s=*/10ULL) && gov.rolling_24h_bytes(10ULL) == 123456789ULL,
              "TbwWriteGovernor::load_state_file retains 5h-old bucket right after host reboot (now_s=10s)");
        check(gov.allows_idle_shadow(10ULL), "allows_idle_shadow true below soft threshold");
        gov.record_write(uint64_t(9) << 30, false, 10ULL);
        check(!gov.allows_idle_shadow(10ULL), "allows_idle_shadow false once >= 85% soft budget");

        // Empty list "buckets":[] followed by unrelated dict must NOT be parsed as buckets
        const std::string empty_list_path = (td.path / "empty_list_tbw.json").string();
        {
            std::ofstream ofs(empty_list_path, std::ios::trunc);
            ofs << "{\"version\":1,\"buckets\":[],\"meta\":{\"" << cur_unix_hr << "\":999999}}\n";
        }
        TbwWriteGovernor gov_empty(cfg);
        check(!gov_empty.load_state_file(empty_list_path, 10ULL) && gov_empty.rolling_24h_bytes(10ULL) == 0,
              "TbwWriteGovernor dict fallback ignores non-bucket objects after empty buckets list");
    }

    set_env_var("STRATA_NVME_DELTA_V3", nullptr);
    set_env_var("STRATA_NVME_DELTA_KEEP_CKPTS", nullptr);
    set_env_var("STRATA_NVME_DELTA_SLOT_MIB", nullptr);
}
#endif

}  // namespace

int main() {
    test_checkpoint_restore_preconditions_and_miss_fallback();
    test_strsess_v2_header_and_compat_key();
#if defined(STRATA_Q4_OPT) && !defined(_WIN32)
    test_nvme_flush_all_idempotency_and_bypass();
    test_idle_shadow_sync_and_daily_tbw_budget();
    test_delta_v3_append_only_pooled_recovery_and_corruption();
    test_delta_v3_post_token64_edit_corruption_guards_and_shutdown_cancel();
#endif
    std::printf("tiered_cache_core_test: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
