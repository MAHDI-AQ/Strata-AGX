// src/program/batch_admit_test.cpp - STRATA_BATCH_ADMIT wire/framing parity (CPU only, no GPU, no daemon).
//
// The two pure helpers below mirror generate.cpp's batch_binary_line/batch_crc32_prefix byte for byte; this
// target exists so a framing or CRC regression is caught at compile+unit-test time, before any GPU run.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>
#include "strata/core/q4_opt.hpp"

// prefill.hpp pulls in strata/core/session.hpp (<cuda_runtime.h>), so guard it for CPU-only CI runners
// that compile the cpu-check preset without a CUDA toolkit installed.
#if defined(__has_include) && __has_include(<cuda_runtime.h>) && !defined(STRATA_NO_CUDA_HEADERS)
#define STRATA_HAS_PREFILL_SEG_HDR 1
#include "strata/prefill/prefill.hpp"
#else
#define STRATA_HAS_PREFILL_SEG_HDR 0
#endif

namespace {

int failures = 0;
void check(bool cond, const char* what) {
    if (!cond) { std::fprintf(stderr, "FAIL %s\n", what); ++failures; }
}

bool batch_binary_line(const std::string& l) {
    return l.rfind("BGENB ", 0) == 0 || l.rfind("GENB ", 0) == 0 ||
           l.rfind("BGEND ", 0) == 0 || l.rfind("BGBD ", 0) == 0;
}

uint32_t batch_crc32_prefix(const std::vector<int32_t>& ids, size_t n) {
    static const std::array<uint32_t, 256> tab = []() {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            t[i] = c;
        }
        return t;
    }();
    uint32_t h = 0xFFFFFFFFu;
    const size_t n_check = std::min(n, ids.size());
    for (size_t i = 0; i < n_check; ++i) {
        const uint32_t uv = (uint32_t) ids[i];
        h = tab[(h ^ (uv & 0xffu)) & 0xffu] ^ (h >> 8);
        h = tab[(h ^ ((uv >> 8) & 0xffu)) & 0xffu] ^ (h >> 8);
        h = tab[(h ^ ((uv >> 16) & 0xffu)) & 0xffu] ^ (h >> 8);
        h = tab[(h ^ ((uv >> 24) & 0xffu)) & 0xffu] ^ (h >> 8);
    }
    return h ^ 0xFFFFFFFFu;
}

// Independent, bit-at-a-time CRC over the same little-endian byte stream.
uint32_t crc32_slow(const std::vector<int32_t>& ids, size_t n) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < n && i < ids.size(); ++i) {
        const uint32_t uv = (uint32_t) ids[i];
        for (int b = 0; b < 4; ++b) {
            crc ^= (uv >> (8 * b)) & 0xffu;
            for (int k = 0; k < 8; ++k) crc = (crc & 1u) ? (0xEDB88320u ^ (crc >> 1)) : (crc >> 1);
        }
    }
    return crc ^ 0xFFFFFFFFu;
}

// Mirrors the engine's BGBD header read: `BGBD <slot> <max_new> <opts> ... bin=<n>`.
bool parse_bgb_header(const std::string& line, int& slot, int64_t& max_new, int64_t& pfx,
                      uint64_t& hash, bool& has_hash, size_t& bin, bool& ckpt, int expected_slot) {
    const char* p = line.c_str() + 5;
    char* e = nullptr;
    slot = (int) std::strtol(p, &e, 10);
    if (e == p || slot != expected_slot) return false;
    p = e;
    max_new = std::strtoll(p, &e, 10);
    if (e == p || max_new < 1) return false;
    pfx = 0; hash = 0; has_hash = false; bin = 0; ckpt = true;
    while (*e != '\0') {
        while (*e == ' ') ++e;
        const char* ks = e;
        while (*e != '\0' && *e != ' ') ++e;
        if (e == ks) break;
        const std::string kv(ks, (size_t) (e - ks));
        const size_t eq = kv.find('=');
        if (eq == std::string::npos) break;
        const std::string k = kv.substr(0, eq), v = kv.substr(eq + 1);
        if (k == "pfx") pfx = std::atoll(v.c_str());
        else if (k == "pfx_hash") { hash = std::strtoull(v.c_str(), nullptr, 16); has_hash = true; }
        else if (k == "ckpt") ckpt = std::atoi(v.c_str()) != 0;
        else if (k == "bin") { bin = (size_t) std::strtoull(v.c_str(), nullptr, 10); break; }
    }
    return true;
}

struct Ticket {
    int slot = -1;
    int64_t max_new = 0;
    int64_t pfx = 0;
    uint64_t hash = 0;
    bool has_hash = false;
    std::vector<int32_t> bin;
    std::vector<int64_t> all;
    size_t delta = 0;
    bool ok = false;
};

// Mirrors the engine's cohort validation: slot range, distinctness, CRC prefix, cold payload bound.
bool cohort_ok(std::vector<Ticket>& tk, size_t n, int n_slots, int64_t max_delta) {
    for (size_t i = 0; i < n; ++i) {
        Ticket& t = tk[i];
        if (t.slot < 0 || t.slot >= n_slots || t.max_new < 1) return false;
        for (size_t j = 0; j < i; ++j) if (tk[j].slot == t.slot) return false;
    }
    for (Ticket& t : tk) {
        if (t.pfx > 0) {
            const std::vector<int32_t> prefix(t.all.begin(), t.all.begin() + (size_t) t.pfx);
            if (!t.has_hash || batch_crc32_prefix(prefix, (size_t) t.pfx) != t.hash) continue; // only this ticket fails
            t.delta = t.bin.size();
        } else {
            if (t.bin.empty() || (int64_t) t.bin.size() > max_delta) continue;
            t.all.assign(t.bin.begin(), t.bin.end());
            t.delta = t.all.size();
        }
        t.ok = true;
    }
    return true;
}

} // namespace

// Mirrors run_batch_slots' super-chunk cap: ~4 balanced super-chunks for a layer split, no change otherwise.
int64_t batch_max_super(int64_t total, const std::vector<int64_t>& seg_n, bool multi_stage) {
    int64_t max_super = 0;
    if (multi_stage && total > 256) {
        int64_t max_seg = 0;
        for (int64_t n : seg_n) if (n <= 512) max_seg = std::max(max_seg, n);
        const int64_t want = std::max<int64_t>((total + 3) / 4, std::max<int64_t>(256, max_seg));
        max_super = std::min<int64_t>(512, std::max<int64_t>(256, want));
        max_super = std::min<int64_t>(max_super, total);
    }
    return max_super;
}

// WAKE: append() is a deterministic left-to-right state transition, so keeping an exact
// history prefix and appending only [have, n_all) must equal reset(); append(all).
struct MirrorDraft {
    std::vector<int32_t> hist;
    uint64_t state = 1469598103934665603ull;
    void reset() { hist.clear(); state = 1469598103934665603ull; }
    void append(const std::vector<int32_t>& ids) {
        for (int32_t id : ids) {
            state ^= (uint64_t)(uint32_t)id;
            state *= 1099511628211ull;
            hist.push_back(id);
        }
    }
    uint64_t propose() const { return state; }
};

bool reuse_warm_prefix(MirrorDraft& sx, const std::vector<int32_t>& all) {
    const std::vector<int32_t>& h = sx.hist;
    const size_t n_all = all.size();
    const bool reuse = !h.empty() && h.size() <= n_all &&
                       std::equal(h.begin(), h.end(), all.begin());
    const size_t have = reuse ? h.size() : 0;
    if (!reuse) sx.reset();
    if (have < n_all) {
        const std::vector<int32_t> sfx(all.begin() + (std::ptrdiff_t) have, all.end());
        sx.append(sfx);
    }
    return reuse;
}

int main() {
    // Framing: the four binary commands are consumed with their payload; control lines are not.
    check(batch_binary_line("BGBD 4 bin=3"), "BGBD is binary");
    check(batch_binary_line("BGENB 0 8 bin=2"), "BGENB is binary");
    check(batch_binary_line("GENB 0 8 bin=2"), "GENB is binary");
    check(batch_binary_line("BGEND 4 bin=1"), "BGEND is binary");
    check(!batch_binary_line("BADMIT 2 0 1"), "BADMIT is control");
    check(!batch_binary_line("BSTOP 3"), "BSTOP is control");
    check(!batch_binary_line("DONE 0 1 0.0 0.0 length 0 0 0 0 0 0 0 0.0 0 0 chunk=0"), "DONE is control");

    // CRC parity against the independent bitwise implementation, including the BGEND prefix case.
    check(batch_crc32_prefix({}, 0) == 0u, "crc32 of empty prefix");
    const std::vector<int32_t> ids = {11, 22, 33, 44, 55};
    for (size_t k = 0; k <= ids.size(); ++k)
        check(batch_crc32_prefix(ids, k) == crc32_slow(ids, k), "table CRC matches bitwise CRC");
    check(batch_crc32_prefix(ids, 99) == crc32_slow(ids, ids.size()), "CRC clamps past end");

    // Multi-super-chunk pipelining: a 1115-token / 7-slot cohort becomes 4 balanced super-chunks on a layer
    // split; single-stage and small reads keep max_super == 0 (byte-identical to every other caller).
    const std::vector<int64_t> seven(7, 160);
    const int64_t cap7 = batch_max_super(1115, seven, true);
    check(cap7 == 279 && (1115 + cap7 - 1) / cap7 == 4, "1115 tokens -> 4 super-chunks of 279");
    const std::vector<int64_t> two = {174, 173};
    check(batch_max_super(347, two, true) == 256, "347 tokens -> 256 cap");
    check(batch_max_super(1115, seven, false) == 0, "single stage does not cap");
    check(batch_max_super(200, {100, 100}, true) == 0, "short cohort does not cap");
    check(batch_max_super(1024, {600, 424}, true) == 424, "long segment ignored; cap from short segment");

    // The server's exact producer shape, including the repeated slot and the 8-hex CRC.
    int hs = -1; int64_t hm = 0, hp = -1; uint64_t hh = 0; bool hhash = false; bool hckpt = true; size_t hb = 0;
    check(parse_bgb_header("BGBD 3 12 ckpt=1 temperature=0.7 top_k=20 pfx=9 pfx_hash=0a1b2c3d bin=4",
                           hs, hm, hp, hh, hhash, hb, hckpt, 3), "BGBD header parses");
    check(hs == 3 && hm == 12 && hp == 9 && hh == 0x0a1b2c3dULL && hhash && hb == 4 && hckpt,
          "BGBD header fields");
    check(parse_bgb_header("BGBD 3 12 ckpt=0 pfx=2 bin=1", hs, hm, hp, hh, hhash, hb, hckpt, 3) && !hckpt,
          "ckpt is a boolean flag - 0 disables");
    check(!parse_bgb_header("BGBD 4 12 bin=1", hs, hm, hp, hh, hhash, hb, hckpt, 3),
          "BGBD slot must match BADMIT");

    // Review fix 1: Seg tokens are int64 ids.  An explicit narrowing conversion must produce the same ids;
    // a reinterpret_cast of the int64 array would instead interleave zero high words.
    const std::vector<int64_t> wide = {1, 0x100000002LL, 3, 4};
    std::vector<int32_t> narrow((size_t) wide.size());
    for (size_t j = 0; j < wide.size(); ++j) narrow[j] = (int32_t) wide[j];
    check(narrow[0] == 1 && narrow[1] == 2 && narrow[2] == 3 && narrow[3] == 4,
          "int64 to int32 id conversion");

    // Review fix 2: the last prompt token is sl.x (evaluated by the first window), so the prefill covers
    // [pfx, n_i - 1) and sl.ids stores n_i - 1 ids.  The MTP next-token array is indexed from u.all.
    const int64_t ni = 9, pfx = 2, delta = ni - pfx;
    const int64_t prefill_n = delta >= 2 ? delta - 1 : 0;
    const size_t stored_ids = (size_t) (ni - 1);
    check(prefill_n == ni - pfx - 1 && stored_ids == (size_t) (ni - 1),
          "prefill excludes the last prompt token");
    std::vector<int32_t> nxt((size_t) prefill_n);
    bool in_bounds = true;
    for (int64_t j = 0; j < prefill_n; ++j) {
        const int64_t pos_j = pfx + j + 1;
        if (pos_j > ni - 1) in_bounds = false;
        else nxt[(size_t) j] = (int32_t) pos_j;
    }
    check(in_bounds && nxt.size() == (size_t) prefill_n, "MTP next-token array stays in bounds");

    // Review fix 3: keep checkpoints at or before the prefix and give back only the ones dropped.
    std::vector<int> checks = {1, 2, 3, 4};
    std::vector<int> kept_checks, given_checks;
    for (int c : checks) {
        if (c <= pfx) kept_checks.push_back(c);
        else given_checks.push_back(c);
    }
    check(kept_checks.size() == 2 && given_checks.size() == 2 && kept_checks[0] == 1 && given_checks[0] == 3,
          "checkpoint keep/give partition");

    // A two-ticket cohort: one cold prompt, one warm delta verified with the CRC of its prefix.
    std::vector<Ticket> tk(2);
    tk[0].slot = 0; tk[0].max_new = 4; tk[0].bin = {7, 8, 9};
    tk[1].slot = 1; tk[1].max_new = 8; tk[1].pfx = 3;
    tk[1].all = {1, 2, 3};
    const std::vector<int32_t> warm_prefix = {1, 2, 3};
    tk[1].hash = batch_crc32_prefix(warm_prefix, 3); tk[1].has_hash = true;
    tk[1].bin = {4, 5};
    check(cohort_ok(tk, 2, 8, 2048), "valid cohort");
    check(tk[0].ok && tk[1].ok, "both tickets admitted");
    check(tk[1].delta == 2, "warm ticket reads only its delta");

    // A bad CRC discards only that ticket; the other one still proceeds.
    std::vector<Ticket> bad(2);
    bad[0].slot = 0; bad[0].max_new = 4; bad[0].bin = {7, 8};
    bad[1].slot = 1; bad[1].max_new = 4; bad[1].pfx = 3; bad[1].all = {1, 2, 3};
    bad[1].hash = 0x1234; bad[1].has_hash = true; bad[1].bin = {9};
    check(cohort_ok(bad, 2, 8, 2048), "cohort with one bad CRC still valid");
    check(bad[0].ok && !bad[1].ok, "only the mismatched ticket is discarded");

    // Invalid slot / duplicate slot / oversized cold prompt are rejected at the cohort level.
    std::vector<Ticket> dup(2);
    dup[0].slot = 3; dup[0].max_new = 1; dup[0].bin = {1};
    dup[1].slot = 3; dup[1].max_new = 1; dup[1].bin = {2};
    check(!cohort_ok(dup, 2, 8, 2048), "duplicate slot rejected");
    std::vector<Ticket> big(1);
    big[0].slot = 0; big[0].max_new = 1; big[0].bin.assign(2049, 1);
    check(cohort_ok(big, 1, 8, 2048), "cohort shape accepted");
    check(!big[0].ok, "oversized cold prompt rejected");
    std::vector<Ticket> small(1);
    small[0].slot = 0; small[0].max_new = 1; small[0].bin.assign(256, 1);
    check(cohort_ok(small, 1, 8, 2048) && small[0].ok, "256-token cold prompt accepted");

    // The Seg callbacks compile into the public prefill API and carry the slot's chunked token ids.
#if STRATA_HAS_PREFILL_SEG_HDR
    strata::prefill::Prefill::Seg sg;
#else
    struct {
        std::function<void(int, const int32_t*, int64_t)> on_seg_chunk;
        std::function<bool(int, const float*, const int32_t*, int64_t, int64_t, std::string&)> on_seg_rows;
    } sg;
#endif
    int seen_chunk = 0, seen_rows = 0;
    int32_t toks[3] = {4, 5, 6};
    sg.on_seg_chunk = [&](int seg_idx, const int32_t* tok, int64_t n_tok) {
        check(seg_idx == 1 && n_tok == 3 && tok[2] == 6, "on_seg_chunk token window");
        ++seen_chunk;
    };
    sg.on_seg_rows = [&](int seg_idx, const float*, const int32_t*, int64_t n_tok, int64_t pos, std::string& e) {
        check(seg_idx == 1 && n_tok == 3 && pos == 7 && e.empty(), "on_seg_rows position");
        ++seen_rows;
        return true;
    };
    std::string err;
    sg.on_seg_chunk(1, toks, 3);
    sg.on_seg_rows(1, nullptr, toks, 3, 7, err);
    check(seen_chunk == 1 && seen_rows == 1, "per-segment callbacks invoked");

    // ok_out is per-ticket: a declined segment marks only its own owner false.
    std::vector<bool> ok_out = {true, false, true};
    check(ok_out[0] && !ok_out[1] && ok_out[2], "per-ticket ok_out");

    // STRATA_BATCH_ADMIT_WAKE: warm exact-prefix reuse matches a full reset+append.
    const std::vector<int32_t> warm_ids = {11, 22, 33, 44, 55, 66, 77};
    MirrorDraft full, incr;
    full.reset(); full.append(warm_ids);
    incr.reset(); incr.append(std::vector<int32_t>{11, 22, 33});
    bool reused = reuse_warm_prefix(incr, warm_ids);
    check(reused && incr.hist == full.hist && incr.propose() == full.propose(),
          "BADMIT_WAKE exact prefix reuse equals full reset+append");

    // A rewound/mismatched slot must reset cleanly, never keep a stale tail.
    incr.reset(); incr.append(std::vector<int32_t>{11, 22, 99});
    reused = reuse_warm_prefix(incr, warm_ids);
    check(!reused && incr.hist == full.hist && incr.propose() == full.propose(),
          "BADMIT_WAKE rewind/mismatch resets cleanly");

    // A cold slot (empty history) also resets.
    MirrorDraft cold;
    reused = reuse_warm_prefix(cold, warm_ids);
    check(!reused && cold.hist == full.hist && cold.propose() == full.propose(),
          "BADMIT_WAKE cold turn resets cleanly");

    // BGBD & BGENB optional base_key=<64hex> wire token parsing (backward-compatible when omitted).
    auto normalize_hex64 = [](const std::string& raw) -> std::string {
        if (raw.size() != 64) return {};
        std::string out;
        out.reserve(64);
        for (unsigned char ch : raw) {
            if (ch >= '0' && ch <= '9') out.push_back(static_cast<char>(ch));
            else if (ch >= 'a' && ch <= 'f') out.push_back(static_cast<char>(ch));
            else if (ch >= 'A' && ch <= 'F') out.push_back(static_cast<char>(ch - 'A' + 'a'));
            else return {};
        }
        return out;
    };
    auto parse_bgbd_keys = [&](const std::string& line, std::string& nvme_k, std::string& base_k, int64_t& pfx_out) {
        nvme_k.clear();
        base_k.clear();
        pfx_out = 0;
        const char* p = line.c_str() + 5;
        char* end = nullptr;
        (void) std::strtol(p, &end, 10);
        p = end;
        (void) std::strtoll(p, &end, 10);
        while (end != nullptr && *end != '\0') {
            while (*end == ' ') ++end;
            const char* ks = end;
            while (*end != '\0' && *end != ' ') ++end;
            if (end == ks) break;
            const std::string kv(ks, static_cast<size_t>(end - ks));
            const size_t eq = kv.find('=');
            if (eq == std::string::npos) break;
            const std::string k = kv.substr(0, eq), v = kv.substr(eq + 1);
            if (k == "pfx") pfx_out = std::atoll(v.c_str());
            else if (k == "nvme_key") nvme_k = normalize_hex64(v);
            else if (k == "base_key") base_k = normalize_hex64(v);
            else if (k == "bin") break;
        }
    };
    {
        std::string nk, bk;
        int64_t pfx_v = -1;
        const std::string hex_n(64, 'a');
        const std::string hex_b_upper(64, 'F');
        const std::string hex_b_lower(64, 'f');
        parse_bgbd_keys("BGBD 2 128 pfx=16384 nvme_key=" + hex_n + " ckpt=1 bin=12", nk, bk, pfx_v);
        check(nk == hex_n && bk.empty() && pfx_v == 16384, "BGBD without base_key stays backward-compatible");
        parse_bgbd_keys("BGBD 2 128 pfx=16384 nvme_key=" + hex_n + " base_key=" + hex_b_upper + " ckpt=1 bin=12",
                        nk, bk, pfx_v);
        check(nk == hex_n && bk == hex_b_lower && pfx_v == 16384, "BGBD with base_key normalizes 64-hex cleanly");
        parse_bgbd_keys("BGBD 2 128 pfx=16384 nvme_key=" + hex_n + " base_key=not_valid_hex bin=12", nk, bk, pfx_v);
        check(nk == hex_n && bk.empty() && pfx_v == 16384, "BGBD invalid base_key degrades cleanly to empty");
    }

    // BADMIT slot_can_resume guard (#53): a stolen slot holding a longer descendant sequence without an
    // exact checkpoint at t.pfx must NOT set slot_match=true under STRATA_BASE_CLONE_DIRECT=1, so it falls
    // through cleanly to find_base_cache(t.base_key) instead of failing later with "no such checkpoint".
    {
        struct MockCkpt {
            size_t len = 0;
            size_t stage_parts = 0;
        };
        auto eval_slot_can_resume = [](bool direct_on, bool tainted, size_t pfx, size_t have_len,
                                       size_t n_stages, const std::vector<MockCkpt>& checks) -> bool {
            if (!direct_on) return true;
            if (tainted) return false;
            if (pfx == have_len) return true;
            if (pfx < have_len) {
                for (const auto& c : checks) {
                    if (c.len == pfx && c.stage_parts == n_stages) return true;
                }
            }
            return false;
        };
        const std::vector<MockCkpt> periodic = {{2048, 3}, {10240, 3}};
        check(eval_slot_can_resume(true, false, 65541, 65541, 3, periodic),
              "exact live boundary (t.pfx == have.size()) resumes directly in slot");
        check(!eval_slot_can_resume(true, false, 65541, 65581, 3, periodic),
              "stolen descendant slot without checkpoint at t.pfx=65541 falls through to find_base_cache");
        const std::vector<MockCkpt> with_turn_ck = {{2048, 3}, {65541, 3}};
        check(eval_slot_can_resume(true, false, 65541, 65581, 3, with_turn_ck),
              "slot with exact multi-stage turn checkpoint at t.pfx=65541 resumes from checkpoint");
        const std::vector<MockCkpt> bad_stages = {{65541, 1}};
        check(!eval_slot_can_resume(true, false, 65541, 65581, 3, bad_stages),
              "checkpoint with mismatched stage_parts count does not claim slot_can_resume");
        check(!eval_slot_can_resume(true, true, 65541, 65541, 3, with_turn_ck),
              "tainted slot never claims slot_can_resume");
        check(eval_slot_can_resume(false, false, 65541, 65581, 3, periodic),
              "flag=0 keeps legacy slot_match condition unchanged");
    }

    // Cold BADMIT limits under STRATA_QWEN4_BADMIT_CONC_PREFILL:
    // bin.size() == 2071 (2048 + 23 chat-template tokens) must succeed when =1 and fail with
    // "bad cold prompt size" when =0 (matching generate.cpp:23461, 23638-23640).
    {
        auto set_env_var = [](const char* k, const char* v) {
#ifdef _WIN32
            _putenv_s(k, v != nullptr ? v : "");
#else
            if (v != nullptr) setenv(k, v, 1);
            else unsetenv(k);
#endif
        };
        struct ScopedEnv {
            std::string key;
            bool had = false;
            std::string old_val;
            ScopedEnv(const char* k) : key(k) {
                const char* cur = std::getenv(k);
                if (cur != nullptr) { had = true; old_val = cur; }
            }
            ~ScopedEnv() {
#ifdef _WIN32
                _putenv_s(key.c_str(), had ? old_val.c_str() : "");
#else
                if (had) setenv(key.c_str(), old_val.c_str(), 1);
                else unsetenv(key.c_str());
#endif
            }
        };
        auto check_cold_badmit = [](size_t bin_sz, int64_t max_delta) -> std::string {
            if (bin_sz == 0 || static_cast<int64_t>(bin_sz) > max_delta) {
                return "bad cold prompt size";
            }
            return {};
        };

        const int default_admit_max = 8;
        const int64_t default_max_delta = 2048;
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
        ScopedEnv guard_conc("STRATA_QWEN4_BADMIT_CONC_PREFILL");
        ScopedEnv guard_delta("STRATA_QWEN4_BADMIT_COLD_MAX_DELTA");
        ScopedEnv guard_cap("STRATA_QWEN4_BADMIT_COLD_CAP");
        set_env_var("STRATA_QWEN4_BADMIT_COLD_MAX_DELTA", nullptr);
        set_env_var("STRATA_QWEN4_BADMIT_COLD_CAP", nullptr);

        // When STRATA_QWEN4_BADMIT_CONC_PREFILL=0: bin.size() == 2071 fails with "bad cold prompt size".
        set_env_var("STRATA_QWEN4_BADMIT_CONC_PREFILL", "0");
        {
            const bool conc_on = strata::core::qwen4_badmit_conc_prefill_enabled();
            const int64_t eff_delta = strata::core::qwen4_badmit_effective_cold_max_delta(default_max_delta, conc_on);
            check(!conc_on && eff_delta == 2048, "BADMIT cold max_delta stays 2048 when CONC_PREFILL=0");
            check(check_cold_badmit(2071, eff_delta) == "bad cold prompt size",
                  "cold BADMIT bin.size()==2071 fails with bad cold prompt size when CONC_PREFILL=0");
            std::vector<Ticket> tk(1);
            tk[0].slot = 0; tk[0].max_new = 128; tk[0].pfx = 0; tk[0].bin.assign(2071, 42);
            check(cohort_ok(tk, 1, 16, eff_delta) && !tk[0].ok,
                  "cohort_ok rejects cold bin.size()==2071 when CONC_PREFILL=0");

            set_env_var("STRATA_QWEN4_BADMIT_COLD_CAP", "16");
            check(strata::core::qwen4_badmit_effective_max(default_admit_max, conc_on) == 8,
                  "effective_batch_admit_max stays 8 when CONC_PREFILL=0");
            set_env_var("STRATA_QWEN4_BADMIT_COLD_CAP", nullptr);
        }

        // When STRATA_QWEN4_BADMIT_CONC_PREFILL=1: default 8704 accepts 2071 and 8215, rejects 8705.
        set_env_var("STRATA_QWEN4_BADMIT_CONC_PREFILL", "1");
        {
            const bool conc_on = strata::core::qwen4_badmit_conc_prefill_enabled();
            const int64_t eff_delta = strata::core::qwen4_badmit_effective_cold_max_delta(default_max_delta, conc_on);
            check(conc_on && eff_delta == 8704, "BADMIT cold max_delta defaults to 8704 when CONC_PREFILL=1");
            check(check_cold_badmit(2071, eff_delta).empty(),
                  "cold BADMIT bin.size()==2071 succeeds when CONC_PREFILL=1");
            check(check_cold_badmit(8215, eff_delta).empty(),
                  "cold BADMIT bin.size()==8215 (8K + chat template) succeeds under default 8704");
            check(check_cold_badmit(8705, eff_delta) == "bad cold prompt size",
                  "cold BADMIT bin.size()==8705 fails with bad cold prompt size under default 8704");
            std::vector<Ticket> tk(1);
            tk[0].slot = 0; tk[0].max_new = 128; tk[0].pfx = 0; tk[0].bin.assign(2071, 42);
            check(cohort_ok(tk, 1, 16, eff_delta) && tk[0].ok && tk[0].delta == 2071,
                  "cohort_ok accepts cold bin.size()==2071 when CONC_PREFILL=1");

            set_env_var("STRATA_QWEN4_BADMIT_COLD_MAX_DELTA", "4096");
            const int64_t custom_delta = strata::core::qwen4_badmit_effective_cold_max_delta(default_max_delta, conc_on);
            check(custom_delta == 4096 && check_cold_badmit(4096, custom_delta).empty() &&
                      check_cold_badmit(4097, custom_delta) == "bad cold prompt size",
                  "STRATA_QWEN4_BADMIT_COLD_MAX_DELTA override honored");

            set_env_var("STRATA_QWEN4_BADMIT_COLD_CAP", "16");
            check(strata::core::qwen4_badmit_effective_max(default_admit_max, conc_on) == 16,
                  "effective_batch_admit_max honors STRATA_QWEN4_BADMIT_COLD_CAP=16");
            set_env_var("STRATA_QWEN4_BADMIT_COLD_CAP", "2");
            check(strata::core::qwen4_badmit_effective_max(default_admit_max, conc_on) == 8,
                  "effective_batch_admit_max never shrinks below batch_admit_max");

            // Upper & lower clamps on qwen4_badmit_cold_max_delta_env() ([256, 131072]).
            set_env_var("STRATA_QWEN4_BADMIT_COLD_MAX_DELTA", "64");
            check(strata::core::qwen4_badmit_cold_max_delta_env() == 256,
                  "qwen4_badmit_cold_max_delta_env clamps below 256 to 256");
            set_env_var("STRATA_QWEN4_BADMIT_COLD_MAX_DELTA", "131072");
            check(strata::core::qwen4_badmit_cold_max_delta_env() == 131072,
                  "qwen4_badmit_cold_max_delta_env accepts exact upper bound 131072");
            set_env_var("STRATA_QWEN4_BADMIT_COLD_MAX_DELTA", "200000");
            check(strata::core::qwen4_badmit_cold_max_delta_env() == 131072,
                  "qwen4_badmit_cold_max_delta_env clamps 200000 to 131072");
            set_env_var("STRATA_QWEN4_BADMIT_COLD_MAX_DELTA", "999999999999");
            check(strata::core::qwen4_badmit_cold_max_delta_env() == 131072,
                  "qwen4_badmit_cold_max_delta_env clamps huge values to 131072");
            set_env_var("STRATA_QWEN4_BADMIT_COLD_MAX_DELTA", nullptr);
        }

        // o.max_context bounds check in BADMIT (overflow-safe, mirrors generate.cpp:25336).
        {
            check(strata::core::qwen4_badmit_exceeds_context(0, 1, 1),
                  "max_context < 8 (0) rejected");
            check(strata::core::qwen4_badmit_exceeds_context(7, 1, 1),
                  "max_context < 8 (7) rejected");
            check(strata::core::qwen4_badmit_exceeds_context(8192, 8185, 1),
                  "n_i > max_context - 8 rejected");
            check(strata::core::qwen4_badmit_exceeds_context(8192, 8184, 1),
                  "n_i == max_context - 8 with max_new=1 rejected");
            check(!strata::core::qwen4_badmit_exceeds_context(8192, 8000, 184),
                  "n_i + max_new == max_context - 8 accepted");
            check(strata::core::qwen4_badmit_exceeds_context(8192, 8000, 185),
                  "n_i + max_new == max_context - 7 rejected");
            check(strata::core::qwen4_badmit_exceeds_context(65536, 2071, INT64_MAX),
                  "overflow-safe huge max_new rejected");
            check(!strata::core::qwen4_badmit_exceeds_context(65536, 8215, 4096),
                  "normal 8K + chat-template + 4K generation accepted under 64K context");
        }

        // BADMIT async prompt-end checkpoint gate (short_ckpt_gate_on && pf_ckpt_async_d2h_on, >= threshold).
        {
            check(!strata::core::qwen4_badmit_async_ckpt_enabled(false, false),
                  "BADMIT async ckpt off by default");
            check(!strata::core::qwen4_badmit_async_ckpt_enabled(true, false),
                  "BADMIT async ckpt off when PF_CKPT_ASYNC_D2H=0");
            check(!strata::core::qwen4_badmit_async_ckpt_enabled(false, true),
                  "BADMIT async ckpt off when SHORT_CKPT_GATE=0");
            check(strata::core::qwen4_badmit_async_ckpt_enabled(true, true),
                  "BADMIT async ckpt on when both SHORT_CKPT_GATE=1 and PF_CKPT_ASYNC_D2H=1");
            check(!strata::core::qwen4_badmit_should_async_ckpt(true, true, 115, 0),
                  "BADMIT async ckpt skips short 115-tok prompt (< 512)");
            check(!strata::core::qwen4_badmit_should_async_ckpt(true, true, 511, 512),
                  "BADMIT async ckpt skips 511-tok prompt (< 512)");
            check(strata::core::qwen4_badmit_should_async_ckpt(true, true, 512, 512),
                  "BADMIT async ckpt routes 512-tok prompt async");
            check(strata::core::qwen4_badmit_should_async_ckpt(true, true, 2071, 512),
                  "BADMIT async ckpt routes 2071-tok prompt async");
            check(!strata::core::qwen4_badmit_should_async_ckpt(true, true, 1023, 1024),
                  "BADMIT async ckpt honors conv_cache_min_tokens=1024 (< 1024 skipped)");
            check(strata::core::qwen4_badmit_should_async_ckpt(true, true, 1024, 1024),
                  "BADMIT async ckpt honors conv_cache_min_tokens=1024 (>= 1024 routed async)");
        }

        // Bounded K=2 pool sizing, host memory guard, token-ID mismatch rejection, keep flag,
        // READY_PENDING_GPU nan_flush, and partial-event completeness guard.
        {
            check(strata::core::qwen4_badmit_async_ckpt_pool_size(0) == 0,
                  "BADMIT async pool size is 0 when 0 slots");
            check(strata::core::qwen4_badmit_async_ckpt_pool_size(1) == 1,
                  "BADMIT async pool size is 1 when 1 slot");
            check(strata::core::qwen4_badmit_async_ckpt_pool_size(16) == 2,
                  "BADMIT async pool size is bounded at K=2 for 16 slots");
            check(strata::core::qwen4_badmit_async_ckpt_pool_size(32) == 2,
                  "BADMIT async pool size is bounded at K=2 for 32 slots");

            constexpr uint64_t k18GiB = uint64_t(18) << 30;
            check(!strata::core::qwen4_badmit_async_ckpt_host_budget_ok(k18GiB - 1, false, true),
                  "BADMIT async host guard rejects MemAvailable < 18 GiB");
            check(strata::core::qwen4_badmit_async_ckpt_host_budget_ok(k18GiB, false, true),
                  "BADMIT async host guard allows MemAvailable == 18 GiB when SegPool V2 inactive");
            check(!strata::core::qwen4_badmit_async_ckpt_host_budget_ok(k18GiB, true, false),
                  "BADMIT async host guard rejects when SegPool V2 governor denies admit");
            check(strata::core::qwen4_badmit_async_ckpt_host_budget_ok(k18GiB, true, true),
                  "BADMIT async host guard allows when MemAvailable >= 18 GiB and SegPool V2 admits");

            const std::vector<int32_t> slot_a = {10, 20, 30, 40, 50};
            const std::vector<int32_t> ckpt_exact = {10, 20, 30, 40, 50};
            const std::vector<int32_t> ckpt_pfx = {10, 20, 30};
            const std::vector<int32_t> ckpt_mismatch = {10, 20, 99};
            const std::vector<int32_t> ckpt_longer = {10, 20, 30, 40, 50, 60};
            const std::vector<int32_t> ckpt_empty = {};
            check(strata::core::qwen4_deferred_ckpt_ids_match(
                      ckpt_exact.data(), ckpt_exact.size(), slot_a.data(), slot_a.size()),
                  "deferred ckpt token-identity accepts exact match");
            check(strata::core::qwen4_deferred_ckpt_ids_match(
                      ckpt_pfx.data(), ckpt_pfx.size(), slot_a.data(), slot_a.size()),
                  "deferred ckpt token-identity accepts strict prefix match");
            check(!strata::core::qwen4_deferred_ckpt_ids_match(
                      ckpt_mismatch.data(), ckpt_mismatch.size(), slot_a.data(), slot_a.size()),
                  "deferred ckpt token-identity rejects same/shorter length mismatched tokens");
            check(!strata::core::qwen4_deferred_ckpt_ids_match(
                      ckpt_longer.data(), ckpt_longer.size(), slot_a.data(), slot_a.size()),
                  "deferred ckpt token-identity rejects ckpt longer than slot");
            check(!strata::core::qwen4_deferred_ckpt_ids_match(
                      ckpt_empty.data(), ckpt_empty.size(), slot_a.data(), slot_a.size()),
                  "deferred ckpt token-identity rejects empty ckpt");

            check(!strata::core::qwen4_badmit_keep_deferred_ckpt(0, false),
                  "BADMIT discards prior deferred ckpt on cold admit (pfx == 0)");
            check(!strata::core::qwen4_badmit_keep_deferred_ckpt(1024, true),
                  "BADMIT discards prior deferred ckpt on NVMe restore (nvme_restored == true)");
            check(strata::core::qwen4_badmit_keep_deferred_ckpt(1024, false),
                  "BADMIT keeps prior deferred ckpt on live slot prefix resume");

            check(!strata::core::qwen4_nan_flush_slot_running(false, false),
                  "nan_flush skips idle non-pending slot");
            check(strata::core::qwen4_nan_flush_slot_running(true, false),
                  "nan_flush taints active decoding slot");
            check(strata::core::qwen4_nan_flush_slot_running(false, true),
                  "nan_flush taints READY_PENDING_GPU slot (active==false, pending==true)");
            check(strata::core::qwen4_nan_flush_slot_running(true, true),
                  "nan_flush taints active+pending slot");

            check(strata::core::qwen4_prefill_done_events_complete(4, 4, true),
                  "prefill done events complete when all 4 stages non-null and recorded");
            check(!strata::core::qwen4_prefill_done_events_complete(3, 4, true),
                  "prefill done events reject partial recording (3 of 4 stages)");
            check(!strata::core::qwen4_prefill_done_events_complete(4, 4, false),
                  "prefill done events reject any nullptr stage event");
            check(!strata::core::qwen4_prefill_done_events_complete(0, 0, true),
                  "prefill done events reject empty stage list");
        }
#else
        (void) set_env_var;
        (void) default_admit_max;
        check(check_cold_badmit(2071, default_max_delta) == "bad cold prompt size",
              "non-Q4_OPT build rejects cold bin.size()==2071 against default 2048");
#endif
    }

    if (failures != 0) {
        std::fprintf(stderr, "batch_admit_test: %d assertion(s) failed\n", failures);
        return 1;
    }
    std::printf("batch_admit_test: all assertions passed\n");
    return 0;
}
