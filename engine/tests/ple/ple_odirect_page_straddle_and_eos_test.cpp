// White-box Tier 0 test for PLE O_DIRECT 4 KiB page-straddling reads, same-page coalescing
// across stack (<=64) and hash (>64) miss paths, unaligned EOF straddle, and EOS/OOB zero-fill.
// Scratch path is resolved dynamically from STRATA_TEST_SCRATCH_DIR / TMPDIR (zero host-specific paths).
#include "strata/kernels/ngram.hpp"
#include "strata/ngram/ple_reader.hpp"
#include "strata/platform/direct_file.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <unistd.h>
#endif

namespace ng = strata::ngram;
namespace k = strata::kernels;

namespace {

int g_checks = 0;
uint64_t g_branch_hits = 0;

void require(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

std::filesystem::path resolve_scratch_dir() {
    for (const char* var : {"STRATA_TEST_SCRATCH_DIR", "TMPDIR"}) {
        const char* val = std::getenv(var);
        if (val != nullptr && val[0] != '\0') return std::filesystem::path(val);
    }
    return std::filesystem::temp_directory_path();
}

void fill_expected_row(uint32_t row, uint32_t rb, uint8_t* out) {
    for (uint32_t b = 0; b < rb; ++b) {
        out[b] = (uint8_t) (((row * 2654435761u) ^ (b * 2246822519u)) >> 9);
    }
    if (rb >= 4) std::memcpy(out, &row, 4);
}

bool write_raw_table(const std::filesystem::path& path, uint64_t header_bytes, uint32_t n_rows, uint32_t rb) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    std::vector<uint8_t> hdr((size_t) header_bytes, 0x5Cu);
    f.write(reinterpret_cast<const char*>(hdr.data()), (std::streamsize) hdr.size());
    std::vector<uint8_t> row(rb);
    for (uint32_t r = 0; r < n_rows; ++r) {
        fill_expected_row(r, rb, row.data());
        f.write(reinterpret_cast<const char*>(row.data()), (std::streamsize) rb);
    }
    f.flush();
    return (bool) f;
}

std::string write_minimal_ple_gguf(const std::filesystem::path& path, const k::PleFormatInfo& fmt, uint32_t n_rows) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) return {};
    const auto le = [](uint64_t value, int bytes) {
        std::string s((size_t) bytes, '\0');
        for (int i = 0; i < bytes; ++i) s[(size_t) i] = (char) ((value >> (8 * i)) & 0xff);
        return s;
    };
    const auto gstr = [&](const char* s) { return le((uint64_t) std::strlen(s), 8) + std::string(s); };
    const uint32_t gguf_tid = (std::strcmp(fmt.name, "IQ4_NL") == 0) ? 20u : 24u;
    const uint64_t n_kv = fmt.needs_scale ? 3ull : 1ull;
    std::string head = "GGUF" + le(3u, 4) + le(1ull, 8) + le(n_kv, 8);
    head += gstr("general.architecture") + le(8u, 4) + gstr("strata-ple");
    if (fmt.needs_scale) {
        const float scale = 0.5f;
        uint32_t sb = 0;
        std::memcpy(&sb, &scale, 4);
        head += gstr("strata.ple.format") + le(8u, 4) + gstr("f8_e4m3");
        head += gstr("strata.ple.scale") + le(6u, 4) + le(sb, 4);
    }
    head += gstr("per_layer_token_embd.weight") + le(2u, 4);
    head += le((uint64_t) k::PLE_HEAD_DIM, 8) + le((uint64_t) n_rows, 8);
    head += le(gguf_tid, 4) + le(0ull, 8);
    while (head.size() % 32 != 0) head += '\0';
    out.write(head.data(), (std::streamsize) head.size());
    std::vector<uint8_t> row(fmt.row_bytes);
    for (uint32_t i = 0; i < n_rows; ++i) {
        fill_expected_row(i, fmt.row_bytes, row.data());
        out.write(reinterpret_cast<const char*>(row.data()), (std::streamsize) fmt.row_bytes);
    }
    out.flush();
    return out ? path.string() : std::string();
}

void run_straddle_and_eos_suite(const std::filesystem::path& work_dir, uint32_t rb, bool keepalive_mode) {
    // Choose header_bytes = 192 (misaligned, matching real PLE shard layout) and pick n_rows so the
    // final row (n_rows - 1) straddles a 4096 B page boundary AND ends mid-page at unaligned EOF!
    constexpr uint64_t kHeader = 192;
    uint32_t n_rows = 260;
    for (uint32_t cand = 200; cand < 600; ++cand) {
        const uint64_t last_at = kHeader + (uint64_t) (cand - 1) * rb;
        const uint64_t last_end = last_at + rb;
        if ((last_at / ng::PAGE) != ((last_end - 1) / ng::PAGE) && (last_end % ng::PAGE) != 0) {
            n_rows = cand;
            break;
        }
    }
    const uint64_t last_at = kHeader + (uint64_t) (n_rows - 1) * rb;
    require((last_at / ng::PAGE) != ((last_at + rb - 1) / ng::PAGE), "final row straddles 4 KiB page boundary");

    // Collect all page-straddling rows and same-page companion rows:
    std::vector<uint32_t> straddle_rows;
    std::vector<uint32_t> pre_straddle_rows;
    for (uint32_t r = 0; r < n_rows; ++r) {
        const uint64_t at = kHeader + (uint64_t) r * rb;
        if ((at / ng::PAGE) != ((at + rb - 1) / ng::PAGE)) {
            straddle_rows.push_back(r);
            if (r > 0 && ((kHeader + (uint64_t) (r - 1) * rb) / ng::PAGE) == (at / ng::PAGE)) {
                pre_straddle_rows.push_back(r - 1);
            }
        }
    }
    require(straddle_rows.size() >= 4, "multiple 4 KiB page-straddling rows exist");
    require(!pre_straddle_rows.empty(), "companion same-page pre-straddle rows exist");

    const std::filesystem::path raw_path = work_dir / ("ple_straddle_" + std::to_string(rb) + ".bin");
    require(write_raw_table(raw_path, kHeader, n_rows, rb), "write synthetic raw PLE table");

    for (bool threaded : {false, true}) {
        ng::PleReader rd;
        std::string err;
        require(rd.open(raw_path.string(), kHeader, n_rows, /*max_inflight=*/8, /*cache_rows=*/64,
                        err, threaded, rb),
                ("PleReader::open failed: " + err).c_str());

        if (threaded && keepalive_mode) {
            rd.set_keepalive(/*period_ms=*/5.0, /*window_s=*/1.0);
        }
        rd.set_injected_delay_us(50.0);

        // (a) Stack miss path (n <= 64): interleave pre-straddle row (4096 B) BEFORE its same-page straddle row (8192 B),
        //     the EOF-straddling final row (n_rows - 1), row 0, and EOS / OOB sentinels (n_rows, n_rows+17, UINT32_MAX).
        std::vector<uint32_t> batch_small;
        batch_small.push_back(0u);
        batch_small.push_back(n_rows);          // EOS boundary exact == n_rows -> zero-fill
        batch_small.push_back(pre_straddle_rows[0]);
        batch_small.push_back(straddle_rows[0]); // upgrades coalesced job length 4096 -> 8192!
        if (straddle_rows.size() > 1) batch_small.push_back(straddle_rows[1] + 1 < n_rows ? straddle_rows[1] + 1 : 1u);
        if (straddle_rows.size() > 1) batch_small.push_back(straddle_rows[1]);
        batch_small.push_back(n_rows - 1);      // final straddling row at unaligned EOF!
        batch_small.push_back(0x7FFFFFFFu);     // EOS / OOB sentinel -> zero-fill
        batch_small.push_back(0xFFFFFFFFu);     // UINT32_MAX sentinel -> zero-fill
        require(batch_small.size() <= 64, "stack path ticket <= 64");

        std::vector<uint8_t> out_small(batch_small.size() * rb, 0xEEu);
        const auto t1 = rd.issue(batch_small.data(), batch_small.size(), out_small.data());
        require(rd.collect(t1, err), ("stack path collect failed: " + err).c_str());

        std::vector<uint8_t> exp(rb);
        for (size_t i = 0; i < batch_small.size(); ++i) {
            if (batch_small[i] >= n_rows) {
                std::memset(exp.data(), 0, rb);
            } else {
                fill_expected_row(batch_small[i], rb, exp.data());
            }
            require(std::memcmp(out_small.data() + i * rb, exp.data(), rb) == 0,
                    "stack path straddle + EOS row bytes exact");
        }

        // Repeat same ticket to verify row-cache hits on straddled rows while OOB rows stay zero-filled:
        std::fill(out_small.begin(), out_small.end(), 0xAAu);
        const auto st_before_hit = rd.snapshot();
        const auto t_hit = rd.issue(batch_small.data(), batch_small.size(), out_small.data());
        require(rd.collect(t_hit, err), ("cached collect failed: " + err).c_str());
        const auto st_after_hit = rd.snapshot();
        require(st_after_hit.cache_hits > st_before_hit.cache_hits, "straddled rows served from row cache");
        for (size_t i = 0; i < batch_small.size(); ++i) {
            if (batch_small[i] >= n_rows) std::memset(exp.data(), 0, rb);
            else fill_expected_row(batch_small[i], rb, exp.data());
            require(std::memcmp(out_small.data() + i * rb, exp.data(), rb) == 0,
                    "cached + OOB zero-fill bytes exact");
        }

        // (b) Hash-merge miss path (n > 64) with cache disabled (cache_rows=0) so every valid row hits DirectFile:
        rd.close();
        require(rd.open(raw_path.string(), kHeader, n_rows, /*max_inflight=*/8, /*cache_rows=*/0,
                        err, threaded, rb),
                ("PleReader reopen uncached failed: " + err).c_str());

        std::vector<uint32_t> batch_large;
        batch_large.reserve(96);
        // Place pre-straddle rows first so by_page hash entries start at 4096 and upgrade to 8192 on straddle rows:
        for (uint32_t r : pre_straddle_rows) batch_large.push_back(r);
        for (uint32_t r : straddle_rows) batch_large.push_back(r);
        batch_large.push_back(n_rows - 1);
        batch_large.push_back(n_rows);
        batch_large.push_back(n_rows + 999u);
        batch_large.push_back(0xFFFFFFFFu);
        for (uint32_t r = 0; batch_large.size() < 96; ++r) {
            batch_large.push_back(r % (n_rows + 5));
        }
        require(batch_large.size() == 96, "hash path ticket > 64");

        std::vector<uint8_t> out_large(batch_large.size() * rb, 0x77u);
        const auto t2 = rd.issue(batch_large.data(), batch_large.size(), out_large.data());
        require(rd.collect(t2, err), ("hash path collect failed: " + err).c_str());
        for (size_t i = 0; i < batch_large.size(); ++i) {
            if (batch_large[i] >= n_rows) std::memset(exp.data(), 0, rb);
            else fill_expected_row(batch_large[i], rb, exp.data());
            require(std::memcmp(out_large.data() + i * rb, exp.data(), rb) == 0,
                    "hash path (>64) straddle + EOS row bytes exact");
        }
        const auto snap = rd.snapshot();
        require(snap.reads > 0 && snap.dedup_rows > 0, "DirectFile reads > 0 and page dedup_rows > 0");
        g_branch_hits += snap.reads + snap.dedup_rows;
        rd.close();
    }

    std::error_code ec;
    std::filesystem::remove(raw_path, ec);
}

void run_ple_table_direct_vs_mmap_eos_parity(const std::filesystem::path& work_dir) {
    const k::PleFormatInfo* iq4 = nullptr;
    for (int i = 0; i < k::ple_format_count(); ++i) {
        if (std::strcmp(k::ple_formats()[i].name, "IQ4_NL") == 0) {
            iq4 = &k::ple_formats()[i];
            break;
        }
    }
    require(iq4 != nullptr, "IQ4_NL format registered");

    constexpr uint32_t n_rows = 301; // prime -> unaligned EOF + multiple straddles
    const std::filesystem::path gguf_path = work_dir / "ple_direct_vs_mmap_eos.gguf";
    const std::string written = write_minimal_ple_gguf(gguf_path, *iq4, n_rows);
    require(!written.empty(), "write minimal PLE GGUF");

    k::PleTable t_direct, t_mmap;
    std::string err;
    k::PleIoOptions opt_d{}, opt_m{};
    opt_d.mode = k::PleIo::Direct; opt_d.max_inflight = 8; opt_d.cache_rows = 32;
    opt_m.mode = k::PleIo::Mmap;   opt_m.max_inflight = 8; opt_m.cache_rows = 0;

    require(t_direct.open(written, err, opt_d), ("PleTable Direct open: " + err).c_str());
    require(t_mmap.open(written, err, opt_m), ("PleTable Mmap open: " + err).c_str());

    // Query 8 tokens x 16 heads = 128 rows including straddle rows, n_rows - 1, and OOB/EOS rows in Direct AND Mmap:
    constexpr size_t kTokens = 8;
    constexpr size_t kTotal = kTokens * 16;
    std::vector<uint32_t> qrows(kTotal);
    for (size_t i = 0; i < kTotal; ++i) qrows[i] = (uint32_t) ((i * 37u) % n_rows);
    qrows[0] = 0;
    qrows[1] = n_rows - 1;
    qrows[17] = n_rows;          // exact EOS OOB
    qrows[63] = n_rows + 42u;    // past EOF
    qrows[127] = 0xFFFFFFFFu;    // UINT32_MAX sentinel

    std::vector<float> out_d(kTotal * k::PLE_HEAD_DIM, -999.0f);
    std::vector<float> out_m(kTotal * k::PLE_HEAD_DIM, 999.0f);
    require(t_direct.gather_batch(qrows.data(), kTokens, out_d.data(), err), ("Direct gather_batch: " + err).c_str());
    require(t_mmap.gather_batch(qrows.data(), kTokens, out_m.data(), err), ("Mmap gather_batch: " + err).c_str());
    for (size_t idx = 0; idx < kTotal; ++idx) {
        const float* rd_row = out_d.data() + idx * k::PLE_HEAD_DIM;
        const float* rm_row = out_m.data() + idx * k::PLE_HEAD_DIM;
        if (qrows[idx] < n_rows) {
            require(std::memcmp(rd_row, rm_row, (size_t) k::PLE_HEAD_DIM * sizeof(float)) == 0,
                    "PleTable Direct vs Mmap gather_batch bit-exact across in-bounds and straddle rows");
        } else {
            for (int d = 0; d < k::PLE_HEAD_DIM; ++d) {
                require(std::isfinite(rd_row[d]) && rd_row[d] == 0.0f &&
                        std::isfinite(rm_row[d]) && rm_row[d] == 0.0f,
                        "EOS/OOB row dequants to finite IEEE 0.0f in Direct and Mmap");
            }
        }
    }
    ++g_branch_hits;

    t_direct.close();
    t_mmap.close();
    std::error_code ec;
    std::filesystem::remove(gguf_path, ec);
}

}  // namespace

int main(int argc, char** argv) {
    bool stock_q3s = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--stock-q3s") == 0) stock_q3s = true;
    }

    const int pid =
#if defined(_WIN32)
        (int) std::chrono::steady_clock::now().time_since_epoch().count();
#else
        (int) ::getpid();
#endif
    const std::filesystem::path base_dir = resolve_scratch_dir() / ("strata_ple_tier0_" + std::to_string(pid));
    std::error_code ec;
    std::filesystem::create_directories(base_dir, ec);
    if (ec) {
        std::printf("SKIPPED: cannot create scratch dir %s (%s)\n", base_dir.string().c_str(), ec.message().c_str());
        return 77;
    }

    // Probe O_DIRECT capability on the resolved filesystem (tmpfs rejects O_DIRECT with EINVAL -> CTest skip 77).
    {
        const std::filesystem::path probe_path = base_dir / "odirect_probe.bin";
        {
            std::ofstream pf(probe_path, std::ios::binary | std::ios::trunc);
            std::vector<uint8_t> page(ng::PAGE, 0);
            pf.write(reinterpret_cast<const char*>(page.data()), (std::streamsize) page.size());
        }
        strata::platform::DirectFile df;
        std::string derr;
        const bool ok = df.open(probe_path.string(), derr);
        df.close();
        std::filesystem::remove(probe_path, ec);
        if (!ok) {
            std::filesystem::remove_all(base_dir, ec);
            std::printf("SKIPPED: O_DIRECT unsupported on scratch filesystem %s (%s)\n",
                        base_dir.string().c_str(), derr.c_str());
            return 77;
        }
    }

    const bool keepalive = stock_q3s || (std::getenv("STRATA_SSD_KEEPALIVE") != nullptr &&
                                         std::atoi(std::getenv("STRATA_SSD_KEEPALIVE")) > 0);
    run_straddle_and_eos_suite(base_dir, /*rb=*/90, keepalive);   // IQ4_NL 90 B
    run_straddle_and_eos_suite(base_dir, /*rb=*/160, keepalive);  // FP8 E4M3 160 B
    run_ple_table_direct_vs_mmap_eos_parity(base_dir);

    std::filesystem::remove_all(base_dir, ec);
    require(g_branch_hits > 0, "PLE O_DIRECT Tier 0 branch_hits > 0");
    std::printf("PASS: ple_odirect_page_straddle_and_eos_test (%d checks, branch_hits=%llu, stock_q3s=%d)\n",
                g_checks, (unsigned long long) g_branch_hits, stock_q3s ? 1 : 0);
    return 0;
}
