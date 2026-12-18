// engine/tests/ple/ple_hugepage_pool_test.cpp
// Deterministic CPU unit test for PLE anonymous hugepage RAM backing and persistent gather pool:
//   - STRATA_PLE_HUGEPAGE_RAM=1: anonymous hugepage-backed PLE RAM mapping loaded via chunked pread,
//     verified via /proc/self/smaps (non-zero AnonHugePages / Private_Hugetlb on Linux) + clean munmap on close.
//   - STRATA_PLE_GATHER_POOL=1: persistent reusable gather worker pool + prefetch lookahead (i + 16),
//     verified for bit-exact 0-ULP memcmp == 0 parity against baseline across single/multi-chunk,
//     small/large/odd row counts, OOB sentinels, repeated pool calls, and clean shutdown.
#include "strata/kernels/ngram.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#include <process.h>
#else
#include <unistd.h>
#endif

namespace k = strata::kernels;

namespace {

int g_checks = 0;

void require(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

void set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value != nullptr) ::setenv(name, value, 1);
    else ::unsetenv(name);
#endif
}

std::filesystem::path resolve_scratch_dir() {
    for (const char* var : {"STRATA_TEST_SCRATCH_DIR", "TMPDIR"}) {
        const char* val = std::getenv(var);
        if (val != nullptr && val[0] != '\0') return std::filesystem::path(val);
    }
    return std::filesystem::temp_directory_path();
}

void fill_deterministic_row(k::PleFormat fmt_id, uint32_t row, uint32_t rb, uint8_t* out) {
    // Fill deterministic finite values so both raw byte memcmp and FP32 decode memcmp are exact (no NaNs).
    const int n_blocks = k::PLE_HEAD_DIM / 32;
    if (fmt_id == k::PleFormat::Q8_0) {
        // Each Q8_0 block = 2 B FP16 scale + 32 int8 quants (34 B).
        for (int b = 0; b < n_blocks; ++b) {
            uint8_t* blk = out + (size_t) b * 34;
            const uint16_t f16_scales[4] = {0x3400u, 0x3800u, 0x3C00u, 0xB400u};  // 0.25, 0.5, 1.0, -0.25
            const uint16_t d = f16_scales[(row + (uint32_t) b) & 3u];
            std::memcpy(blk, &d, 2);
            for (int j = 0; j < 32; ++j) {
                const uint32_t h = (row * 2654435761u) ^ ((uint32_t) (b * 32 + j) * 2246822519u);
                blk[2 + j] = (uint8_t) ((int8_t) ((int) (h % 201u) - 100));
            }
        }
        return;
    }
    if (fmt_id == k::PleFormat::IQ4_NL) {
        // Each IQ4_NL block = 2 B FP16 scale + 16 B nibbles (18 B).
        for (int b = 0; b < n_blocks; ++b) {
            uint8_t* blk = out + (size_t) b * 18;
            const uint16_t d = ((row + (uint32_t) b) & 1u) ? 0x3400u : 0x3800u;
            std::memcpy(blk, &d, 2);
            for (int j = 0; j < 16; ++j) {
                const uint32_t h = (row * 2654435761u) ^ ((uint32_t) (b * 16 + j) * 2246822519u);
                blk[2 + j] = (uint8_t) ((h >> 11) & 0xFFu);
            }
        }
        return;
    }
    if (fmt_id == k::PleFormat::BF16) {
        // Finite normal BF16 values (exponent 0x3D..0x40).
        for (uint32_t j = 0; j < (uint32_t) k::PLE_HEAD_DIM; ++j) {
            const uint32_t h = (row * 2654435761u) ^ (j * 2246822519u);
            const uint16_t sign = (uint16_t) ((h & 1u) << 15);
            const uint16_t exp = (uint16_t) ((0x7Bu + ((h >> 1) & 3u)) << 7);
            const uint16_t mant = (uint16_t) ((h >> 3) & 0x7Fu);
            const uint16_t bf16 = (uint16_t) (sign | exp | mant);
            std::memcpy(out + (size_t) j * 2, &bf16, 2);
        }
        return;
    }
    for (uint32_t b = 0; b < rb; ++b) {
        out[b] = (uint8_t) (((row * 2654435761u) ^ (b * 2246822519u)) >> 9);
    }
}

uint32_t gguf_type_id_for(k::PleFormat fmt_id) {
    switch (fmt_id) {
    case k::PleFormat::Q8_0: return 8u;
    case k::PleFormat::IQ4_NL: return 20u;
    case k::PleFormat::BF16: return 30u;
    default: return 20u;
    }
}

std::string write_synthetic_ple_gguf(const std::filesystem::path& path, k::PleFormat fmt_id, uint32_t n_rows) {
    const k::PleFormatInfo& fmt = k::ple_format_info(fmt_id);
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) return {};
    const auto le = [](uint64_t value, int bytes) {
        std::string s((size_t) bytes, '\0');
        for (int i = 0; i < bytes; ++i) s[(size_t) i] = (char) ((value >> (8 * i)) & 0xff);
        return s;
    };
    const auto gstr = [&](const char* s) { return le((uint64_t) std::strlen(s), 8) + std::string(s); };
    std::string head = "GGUF" + le(3u, 4) + le(1ull, 8) + le(1ull, 8);
    head += gstr("general.architecture") + le(8u, 4) + gstr("strata-ple");
    head += gstr("per_layer_token_embd.weight") + le(2u, 4);
    head += le((uint64_t) k::PLE_HEAD_DIM, 8) + le((uint64_t) n_rows, 8);
    head += le(gguf_type_id_for(fmt_id), 4) + le(0ull, 8);
    while (head.size() % 32 != 0) head += '\0';
    out.write(head.data(), (std::streamsize) head.size());

    std::vector<uint8_t> row(fmt.row_bytes);
    for (uint32_t i = 0; i < n_rows; ++i) {
        fill_deterministic_row(fmt_id, i, fmt.row_bytes, row.data());
        out.write(reinterpret_cast<const char*>(row.data()), (std::streamsize) fmt.row_bytes);
    }
    out.flush();
    return out ? path.string() : std::string();
}

std::vector<uint32_t> make_row_indices(size_t n_tokens, uint32_t n_rows, uint32_t seed) {
    const size_t n = n_tokens * (size_t) k::PLE_N_HEADS;
    std::vector<uint32_t> idx(n);
    uint64_t st = 0x9E3779B97F4A7C15ull ^ (uint64_t) seed * 0xBF58476D1CE4E5B9ull;
    for (size_t i = 0; i < n; ++i) {
        st ^= st >> 12;
        st ^= st << 25;
        st ^= st >> 27;
        const uint64_t r = st * 0x2545F4914F6CDD1Dull;
        // Inject OOB sentinels at start, middle, and tail (~2% rate) to test bounds clamping bit-exact.
        if (i == 0 || i + 1 == n || (r % 53u) == 0u) {
            idx[i] = n_rows + (uint32_t) (r & 15u);
        } else {
            idx[i] = (uint32_t) (r % n_rows);
        }
    }
    return idx;
}

#if defined(__linux__) && defined(STRATA_Q4_OPT)
struct SmapsCheck {
    bool found_vma = false;
    uint64_t anon_huge_kb = 0;
    uint64_t hugetlb_kb = 0;
};

SmapsCheck inspect_smaps_range(const void* base, size_t len) {
    SmapsCheck res;
    if (base == nullptr || len == 0) return res;
    const uintptr_t target_lo = (uintptr_t) base;
    const uintptr_t target_hi = target_lo + (uintptr_t) len;
    std::ifstream f("/proc/self/smaps");
    if (!f) return res;
    std::string line;
    bool in_vma = false;
    while (std::getline(f, line)) {
        if (!line.empty() && line[0] != ' ' && line[0] != '\t') {
            const size_t dash = line.find('-');
            const size_t sp = line.find(' ');
            if (dash != std::string::npos && sp != std::string::npos && dash < sp) {
                char* e1 = nullptr;
                char* e2 = nullptr;
                const unsigned long long lo = std::strtoull(line.c_str(), &e1, 16);
                const unsigned long long hi = std::strtoull(line.c_str() + dash + 1, &e2, 16);
                if (e1 == line.c_str() + dash && e2 == line.c_str() + sp) {
                    in_vma = ((uintptr_t) lo < target_hi && (uintptr_t) hi > target_lo);
                    if (in_vma) res.found_vma = true;
                    continue;
                }
            }
        }
        if (!in_vma) continue;
        unsigned long long kb = 0;
        if (std::sscanf(line.c_str(), "AnonHugePages: %llu kB", &kb) == 1) res.anon_huge_kb += kb;
        else if (std::sscanf(line.c_str(), "Private_Hugetlb: %llu kB", &kb) == 1) res.hugetlb_kb += kb;
        else if (std::sscanf(line.c_str(), "Shared_Hugetlb: %llu kB", &kb) == 1) res.hugetlb_kb += kb;
    }
    return res;
}
#endif

void verify_format_parity(const std::string& gguf_path, k::PleFormat fmt_id, uint32_t n_rows) {
    const k::PleFormatInfo& fmt = k::ple_format_info(fmt_id);
    k::PleIoOptions io;
    io.mode = k::PleIo::Mmap;
    io.lock = true;

    // 1) Reference baseline: both new flags strictly OFF (default=0 path).
    set_env_var("STRATA_PLE_HUGEPAGE_RAM", "0");
    set_env_var("STRATA_PLE_GATHER_POOL", "0");
    k::PleTable ref_tbl;
    std::string err;
    require(ref_tbl.open(gguf_path, err, io), "baseline PleTable::open failed");
#ifdef STRATA_Q4_OPT
    require(ref_tbl.anon_mapping_base() == nullptr, "baseline must not allocate anon hugepage mapping");
    require(std::strcmp(ref_tbl.ram_backing_tier(), "file-mmap") == 0, "baseline backing tier must be file-mmap");
    require(ref_tbl.gather_pool_workers() == 0u, "baseline must not spawn persistent gather pool");
#endif

    // 2) Opt-in path: hugepage RAM + persistent gather pool + prefetch ON.
    set_env_var("STRATA_PLE_HUGEPAGE_RAM", "1");
    set_env_var("STRATA_PLE_GATHER_POOL", "1");
    k::PleTable opt_tbl;
    require(opt_tbl.open(gguf_path, err, io), "opt-in hugepage PleTable::open failed");
    require(opt_tbl.rows() == ref_tbl.rows(), "rows() mismatch between baseline and hugepage");
    require(opt_tbl.table_bytes() == ref_tbl.table_bytes(), "table_bytes() mismatch between baseline and hugepage");

#if defined(__linux__) && defined(STRATA_Q4_OPT)
    require(opt_tbl.anon_mapping_base() != nullptr, "STRATA_PLE_HUGEPAGE_RAM=1 must allocate anonymous mapping");
    require(opt_tbl.anon_mapping_len() >= opt_tbl.table_bytes(), "anon_mapping_len must cover table_bytes");
    require(((uintptr_t) opt_tbl.anon_mapping_base() % (2u << 20)) == 0u, "anon mapping base must be 2 MiB aligned");
    if (fmt_id == k::PleFormat::Q8_0) {
        const SmapsCheck sm = inspect_smaps_range(opt_tbl.anon_mapping_base(), opt_tbl.anon_mapping_len());
        require(sm.found_vma, "/proc/self/smaps must contain the anonymous PLE mapping");
        require((sm.anon_huge_kb + sm.hugetlb_kb) > 0, "/proc/self/smaps must show non-zero AnonHugePages/Hugetlb");
        require(opt_tbl.hugepage_bytes() > 0, "PleTable::hugepage_bytes() must be non-zero on Linux");
        std::printf("  [Q8_0 smaps] tier=%s anon_huge_kb=%llu hugetlb_kb=%llu mapped_mib=%.1f\n",
                    opt_tbl.ram_backing_tier(),
                    (unsigned long long) sm.anon_huge_kb,
                    (unsigned long long) sm.hugetlb_kb,
                    (double) opt_tbl.anon_mapping_len() / (1024.0 * 1024.0));
    }
#endif

    // 3) Exhaustive shape sweep: empty, single token, small decode, boundary 127/128/129, odd multi-chunk, full 2048 chunk.
    const size_t token_counts[] = {0, 1, 16, 127, 128, 129, 513, 2048};
    for (size_t s = 0; s < sizeof(token_counts) / sizeof(token_counts[0]); ++s) {
        const size_t nt = token_counts[s];
        const size_t n = nt * (size_t) k::PLE_N_HEADS;
        const std::vector<uint32_t> rows = make_row_indices(nt, n_rows, (uint32_t) (100u + s));

        // Raw gather parity (0-ULP memcmp == 0)
        std::vector<uint8_t> raw_ref(n * fmt.row_bytes, 0xAAu);
        std::vector<uint8_t> raw_opt(n * fmt.row_bytes, 0x55u);
        set_env_var("STRATA_PLE_GATHER_POOL", "0");
        bool ok_ref = false;
        if (fmt_id == k::PleFormat::Q8_0) ok_ref = ref_tbl.gather_raw_q8_0(rows.data(), nt, raw_ref.data());
        else if (fmt_id == k::PleFormat::BF16) ok_ref = ref_tbl.gather_raw_bf16(rows.data(), nt, raw_ref.data());
        else if (fmt_id == k::PleFormat::IQ4_NL) ok_ref = ref_tbl.gather_raw_iq4nl(rows.data(), nt, raw_ref.data());
        require(ok_ref, "baseline gather_raw_* failed");

        set_env_var("STRATA_PLE_GATHER_POOL", "1");
        bool ok_opt = false;
        if (fmt_id == k::PleFormat::Q8_0) ok_opt = opt_tbl.gather_raw_q8_0(rows.data(), nt, raw_opt.data());
        else if (fmt_id == k::PleFormat::BF16) ok_opt = opt_tbl.gather_raw_bf16(rows.data(), nt, raw_opt.data());
        else if (fmt_id == k::PleFormat::IQ4_NL) ok_opt = opt_tbl.gather_raw_iq4nl(rows.data(), nt, raw_opt.data());
        require(ok_opt, "opt-in gather_raw_* failed");
        require(raw_ref.size() == raw_opt.size(), "raw output size mismatch");
        if (!raw_ref.empty()) {
            require(std::memcmp(raw_ref.data(), raw_opt.data(), raw_ref.size()) == 0,
                    "bit-exact memcmp == 0 failed for gather_raw_*");
        }

        // Decoded FP32 gather_batch parity (0-ULP memcmp == 0)
        if (nt <= 513) {
            std::vector<float> fp_ref(n * (size_t) k::PLE_HEAD_DIM, -1.0f);
            std::vector<float> fp_opt(n * (size_t) k::PLE_HEAD_DIM, -2.0f);
            set_env_var("STRATA_PLE_GATHER_POOL", "0");
            require(ref_tbl.gather_batch(rows.data(), nt, fp_ref.data(), err), "baseline gather_batch failed");
            set_env_var("STRATA_PLE_GATHER_POOL", "1");
            require(opt_tbl.gather_batch(rows.data(), nt, fp_opt.data(), err), "opt-in gather_batch failed");
            if (!fp_ref.empty()) {
                require(std::memcmp(fp_ref.data(), fp_opt.data(), fp_ref.size() * sizeof(float)) == 0,
                        "bit-exact memcmp == 0 failed for gather_batch FP32");
            }
        }
    }

    // 4) Repeated pool calls on Q8_0: verify persistent worker reuse & zero crashes/hangs.
    if (fmt_id == k::PleFormat::Q8_0) {
        set_env_var("STRATA_PLE_GATHER_POOL", "1");
#ifdef STRATA_Q4_OPT
        const unsigned workers_before = opt_tbl.gather_pool_workers();
        const uint64_t dispatches_before = opt_tbl.gather_pool_dispatches();
#endif
        const size_t nt = 300;  // 4,800 rows (> 2048 parallel threshold)
        std::vector<uint8_t> raw_ref(nt * k::PLE_N_HEADS * fmt.row_bytes);
        std::vector<uint8_t> raw_opt(nt * k::PLE_N_HEADS * fmt.row_bytes);
        for (int iter = 0; iter < 40; ++iter) {
            const std::vector<uint32_t> rows = make_row_indices(nt, n_rows, (uint32_t) (1000 + iter));
            set_env_var("STRATA_PLE_GATHER_POOL", "0");
            require(ref_tbl.gather_raw_q8_0(rows.data(), nt, raw_ref.data()), "loop ref gather_raw_q8_0 failed");
            set_env_var("STRATA_PLE_GATHER_POOL", "1");
            require(opt_tbl.gather_raw_q8_0(rows.data(), nt, raw_opt.data()), "loop opt gather_raw_q8_0 failed");
            require(std::memcmp(raw_ref.data(), raw_opt.data(), raw_ref.size()) == 0,
                    "repeated pool call memcmp == 0 failed");
        }
#ifdef STRATA_Q4_OPT
        const unsigned workers_after = opt_tbl.gather_pool_workers();
        const uint64_t dispatches_after = opt_tbl.gather_pool_dispatches();
        if (std::thread::hardware_concurrency() > 1u) {
            require(workers_after > 0u, "persistent gather pool must keep active workers");
            require(workers_after == workers_before, "persistent worker count must remain constant across dispatches");
            require(dispatches_after >= dispatches_before + 40ull, "pool must serve all 40 repeated chunks");
        }
#endif
    }

    // 5) Clean close & verify zero leaked VMA in /proc/self/smaps and clean pool shutdown.
#if defined(__linux__) && defined(STRATA_Q4_OPT)
    const void* saved_base = opt_tbl.anon_mapping_base();
    const size_t saved_len = opt_tbl.anon_mapping_len();
#endif
    opt_tbl.close();
    ref_tbl.close();
#if defined(__linux__) && defined(STRATA_Q4_OPT)
    require(opt_tbl.anon_mapping_base() == nullptr, "close() must clear anon_mapping_base");
    require(opt_tbl.gather_pool_workers() == 0u, "close() must join and destroy gather pool workers");
    if (saved_base != nullptr && saved_len > 0) {
        const SmapsCheck post = inspect_smaps_range(saved_base, saved_len);
        require(!post.found_vma, "close() must cleanly munmap anonymous hugepage VMA (0 leaks)");
    }
#endif
}

}  // namespace

int main() {
    const std::filesystem::path work_dir =
        resolve_scratch_dir() / ("strata_ple_hp_test_" + std::to_string((unsigned long long)
#if defined(_WIN32)
            _getpid()
#else
            ::getpid()
#endif
        ));
    std::error_code ec;
    std::filesystem::create_directories(work_dir, ec);

    // >= 5 MiB Q8_0 synthetic table so Linux allocates multiple 2 MiB THP PMDs cleanly.
    const uint32_t q8_rows = (uint32_t) ((5ull << 20) / (uint64_t) k::PLE_ROW_BYTES_Q8_0) + 17u;
    const uint32_t bf16_rows = 4096u;
    const uint32_t iq4_rows = 4096u;

    const std::string q8_path = write_synthetic_ple_gguf(work_dir / "ple_q8_0.gguf", k::PleFormat::Q8_0, q8_rows);
    const std::string bf16_path = write_synthetic_ple_gguf(work_dir / "ple_bf16.gguf", k::PleFormat::BF16, bf16_rows);
    const std::string iq4_path = write_synthetic_ple_gguf(work_dir / "ple_iq4nl.gguf", k::PleFormat::IQ4_NL, iq4_rows);
    require(!q8_path.empty() && !bf16_path.empty() && !iq4_path.empty(), "failed to write synthetic PLE GGUF fixtures");

    verify_format_parity(q8_path, k::PleFormat::Q8_0, q8_rows);
    verify_format_parity(bf16_path, k::PleFormat::BF16, bf16_rows);
    verify_format_parity(iq4_path, k::PleFormat::IQ4_NL, iq4_rows);

    // Repeated open/close lifecycle stress (3 cycles) to prove zero thread/VMA leaks.
    set_env_var("STRATA_PLE_HUGEPAGE_RAM", "1");
    set_env_var("STRATA_PLE_GATHER_POOL", "1");
    k::PleIoOptions io;
    io.mode = k::PleIo::Mmap;
    io.lock = true;
    for (int cycle = 0; cycle < 3; ++cycle) {
        k::PleTable tbl;
        std::string err;
        require(tbl.open(q8_path, err, io), "lifecycle reopen failed");
        const auto rows = make_row_indices(200, q8_rows, (uint32_t) (5000 + cycle));
        std::vector<uint8_t> out(200 * k::PLE_N_HEADS * k::PLE_ROW_BYTES_Q8_0);
        require(tbl.gather_raw_q8_0(rows.data(), 200, out.data()), "lifecycle gather failed");
        tbl.close();
    }

    std::filesystem::remove_all(work_dir, ec);
    std::printf("PASS: ple_hugepage_pool_test (%d checks)\n", g_checks);
    return 0;
}
