// src/agx/core/vram_integrity_canary_agx.cpp - Layer 1 & Layer 2 Non-ECC VRAM Integrity Coordinator.
//
// Implements:
//   - Exact IEEE 802.3 CRC-32 (0xEDB88320) host engine + GF(2) matrix combine + table generator.
//   - Per-GPU 4 MiB walking-bit / checkerboard / March canary page + batched multi-slab GPU CRC32.
//   - Epoch-aware LoRA weight swap tracking (0.0 <-> 0.5 instant golden CRC switch, race-free).
//   - Layer-2 earliest-stage NaN/Inf pinpointer (ranks 0..3) + 1-token deterministic golden self-check.
//   - Crash-safe atomic JSON corruption report writer (tmp + fsync + atomic rename).

#include "strata/agx/vram_integrity_canary.hpp"

#include "strata/agx/cuda_capture_guard.hpp"
#include "strata/agx/cuda_dispatch.hpp"
#include "strata/agx/env.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/weights.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <map>
#include <set>
#include <sstream>

#if defined(_WIN32)
#include <io.h>
#include <process.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace strata::agx {
namespace {

constexpr uint32_t kIeeeCrc32Poly = 0xEDB88320u;
constexpr int      kCanaryVerifyCtas = 64;
constexpr int      kMaxBatchSlabsCtas = 512;

// =================================================================================================
// GF(2) Matrix Algebra for Exact IEEE 802.3 CRC-32 Combine (matches zlib crc32_combine bit-for-bit)
// =================================================================================================

inline uint32_t gf2_matrix_times(const uint32_t mat[32], uint32_t vec) noexcept {
    uint32_t sum = 0u;
    int i = 0;
    while (vec != 0u) {
        if ((vec & 1u) != 0u) sum ^= mat[i];
        vec >>= 1;
        ++i;
    }
    return sum;
}

inline void gf2_matrix_square(uint32_t square[32], const uint32_t mat[32]) noexcept {
    for (int n = 0; n < 32; ++n) {
        square[n] = gf2_matrix_times(mat, mat[n]);
    }
}

inline void gf2_matrix_mul(uint32_t out[32], const uint32_t a[32], const uint32_t b[32]) noexcept {
    uint32_t tmp[32];
    for (int n = 0; n < 32; ++n) {
        tmp[n] = gf2_matrix_times(a, b[n]);
    }
    std::memcpy(out, tmp, sizeof(tmp));
}

// Compute the 32x32 GF(2) matrix representing feeding `len` zero bytes into raw IEEE CRC-32.
void gf2_zero_bytes_matrix(uint64_t len, uint32_t out[32]) noexcept {
    // Identity matrix
    for (int n = 0; n < 32; ++n) out[n] = 1u << n;
    if (len == 0u) return;

    uint32_t odd[32];
    uint32_t even[32];
    odd[0] = kIeeeCrc32Poly;
    uint32_t row = 1u;
    for (int n = 1; n < 32; ++n) {
        odd[n] = row;
        row <<= 1;
    }
    gf2_matrix_square(even, odd);   // 2 bits
    gf2_matrix_square(odd, even);   // 4 bits
    // After one more square, `even` = 8 bits = 1 zero byte.
    uint32_t step[32];
    gf2_matrix_square(step, odd);   // 1 byte

    uint64_t rem = len;
    while (rem != 0u) {
        if ((rem & 1u) != 0u) {
            gf2_matrix_mul(out, step, out);
        }
        rem >>= 1;
        if (rem != 0u) {
            uint32_t next[32];
            gf2_matrix_square(next, step);
            std::memcpy(step, next, sizeof(step));
        }
    }
}

const uint32_t* ieee_crc32_byte_table() noexcept {
    static const std::array<uint32_t, 256> tab = [] {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256u; ++i) {
            uint32_t c = i;
            for (int b = 0; b < 8; ++b) {
                c = (c & 1u) ? (kIeeeCrc32Poly ^ (c >> 1)) : (c >> 1);
            }
            t[i] = c;
        }
        return t;
    }();
    return tab.data();
}

uint32_t quantize_scale_bits(float s) noexcept {
    // Canonicalize +/-0.0 and tiny fp noise to exact 1e-6 milli-units for stable scale map keys
    if (!std::isfinite(s)) return 0xFFFFFFFFu;
    if (std::fabs(s) <= 1e-6f) return 0u;
    const int64_t q = static_cast<int64_t>(std::llround(static_cast<double>(s) * 1000000.0));
    return static_cast<uint32_t>(q ^ (q >> 32));
}

int current_pid() noexcept {
#if defined(_WIN32)
    return _getpid();
#else
    return static_cast<int>(::getpid());
#endif
}

std::string utc_iso8601_now() {
    const auto now = std::chrono::system_clock::now();
    const std::time_t tt = std::chrono::system_clock::to_time_t(now);
    std::tm gmt{};
#if defined(_WIN32)
    gmtime_s(&gmt, &tt);
#else
    gmtime_r(&tt, &gmt);
#endif
    char buf[80];
    std::snprintf(buf, sizeof(buf), "%04d-%02d-%02dT%02d:%02d:%02dZ",
                  gmt.tm_year + 1900, gmt.tm_mon + 1, gmt.tm_mday,
                  gmt.tm_hour, gmt.tm_min, gmt.tm_sec);
    return std::string(buf);
}

int64_t unix_ms_now() noexcept {
    const auto now = std::chrono::system_clock::now();
    return std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count();
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

std::string hex_u32(uint32_t v) {
    char buf[16];
    std::snprintf(buf, sizeof(buf), "0x%08x", v);
    return std::string(buf);
}

std::string query_cuda_pci_bdf(int device) {
    char buf[64] = {};
    if (device >= 0 && cudaDeviceGetPCIBusId(buf, static_cast<int>(sizeof(buf)), device) == cudaSuccess) {
        return normalize_pci_bdf(std::string(buf));
    }
    (void) cudaGetLastError();
    char fb[32];
    std::snprintf(fb, sizeof(fb), "0000:%02x:00.0", (device >= 0 ? (device & 0xFF) : 0));
    return std::string(fb);
}

uint32_t canary_salt_for_device(int device) noexcept {
    return 0x53545241u ^ (static_cast<uint32_t>(device + 1) * 0x9E3779B9u);
}

struct SlabRecord {
    std::string name;
    const void* ptr = nullptr;
    uint64_t    nbytes = 0;
    bool        lora_mutable = false;
    bool        has_expected = false;
    bool        needs_epoch_rebaseline = false;
    uint32_t    expected_crc32 = 0;
    uint64_t    expected_epoch = 0;
    // Scale-keyed golden CRCs (populated from host snapshots during LoRA prepare_stage or custom scale sync)
    std::unordered_map<uint32_t, uint32_t> scale_crcs;

    // Planned CTA work slices for batched GPU sweep
    uint32_t work_slot_begin = 0;
    uint32_t work_slot_count = 0;
    uint64_t head_bytes = 0;
    uint64_t tile_count = 0;
    uint64_t tail_bytes = 0;
    std::vector<uint64_t> slot_byte_lens;
};

struct GpuCanaryContext {
    int         device = -1;
    std::string pci_bdf;
    uint32_t    canary_salt = 0;
    uint32_t    canary_expected_crc32 = 0;
    bool        gpu_resources_ready = false;

    cudaStream_t         stream = nullptr;
    VramCrc32Tables*     d_tables = nullptr;
    void*                d_canary_page = nullptr;
    size_t               canary_bytes = kVramCanaryPageBytes;

    // Mapped pinned host/device partial-CRC and canary-check buffers
    uint32_t*            h_canary_partials = nullptr;
    uint32_t*            m_canary_partials = nullptr;
    VramCanaryPageCheck* h_canary_check = nullptr;
    VramCanaryPageCheck* m_canary_check = nullptr;

    // Batched slab work plan
    bool                 plan_dirty = true;
    std::vector<SlabRecord> slabs;
    std::unordered_map<uintptr_t, size_t> ptr_to_slab;
    std::vector<VramCtaSlabWork> host_works;
    VramCtaSlabWork*     d_works = nullptr;
    size_t               d_works_cap = 0;
    uint32_t*            h_slab_partials = nullptr;
    uint32_t*            m_slab_partials = nullptr;
    size_t               slab_partials_cap = 0;

    void free_gpu() noexcept {
        if (device < 0) return;
        const bool had_any = (stream != nullptr || d_tables != nullptr || d_canary_page != nullptr ||
                              d_works != nullptr || h_canary_partials != nullptr ||
                              h_canary_check != nullptr || h_slab_partials != nullptr);
        if (!had_any) return;
        int probe_dev = -1;
        const cudaError_t probe = cudaGetDevice(&probe_dev);
        if (probe == cudaErrorCudartUnloading || probe == cudaErrorInitializationError) {
            stream = nullptr;
            d_tables = nullptr;
            d_canary_page = nullptr;
            d_works = nullptr;
            d_works_cap = 0;
            h_canary_partials = nullptr;
            m_canary_partials = nullptr;
            h_canary_check = nullptr;
            m_canary_check = nullptr;
            h_slab_partials = nullptr;
            m_slab_partials = nullptr;
            slab_partials_cap = 0;
            gpu_resources_ready = false;
            return;
        }
        const strata::core::OnDevice on(device);
        if (stream != nullptr) {
            (void) cudaStreamSynchronize(stream);
            (void) cudaStreamDestroy(stream);
            stream = nullptr;
        }
        if (d_tables != nullptr) { (void) cudaFree(d_tables); d_tables = nullptr; }
        if (d_canary_page != nullptr) { (void) cudaFree(d_canary_page); d_canary_page = nullptr; }
        if (d_works != nullptr) { (void) cudaFree(d_works); d_works = nullptr; d_works_cap = 0; }
        if (h_canary_partials != nullptr) {
            (void) cudaFreeHost(h_canary_partials);
            h_canary_partials = nullptr;
            m_canary_partials = nullptr;
        }
        if (h_canary_check != nullptr) {
            (void) cudaFreeHost(h_canary_check);
            h_canary_check = nullptr;
            m_canary_check = nullptr;
        }
        if (h_slab_partials != nullptr) {
            (void) cudaFreeHost(h_slab_partials);
            h_slab_partials = nullptr;
            m_slab_partials = nullptr;
            slab_partials_cap = 0;
        }
        gpu_resources_ready = false;
        (void) cudaGetLastError();
    }
};

struct StageNfRecord {
    int                        stage_idx = -1;
    int                        device = -1;
    int64_t                    layer_begin = 0;
    int64_t                    layer_end = 0;
    std::string                pci_bdf;
    const VramStageNfBlockOut* h_blocks = nullptr;
};

}  // namespace

// =================================================================================================
// Public Pure-C++ CRC-32 & Table Math
// =================================================================================================

void vram_crc32_build_tables(VramCrc32Tables& out) noexcept {
    const uint32_t* tab = ieee_crc32_byte_table();
    std::memcpy(out.crc_tab, tab, 256u * sizeof(uint32_t));

    // m4080[4][256]: byte-sliced lookup tables for advancing raw CRC by 4080 zero bytes (4096 - 16)
    uint32_t mat4080[32];
    gf2_zero_bytes_matrix(4080ull, mat4080);
    for (int byte_pos = 0; byte_pos < 4; ++byte_pos) {
        for (uint32_t b = 0; b < 256u; ++b) {
            out.m4080[byte_pos][b] = gf2_matrix_times(mat4080, b << (byte_pos * 8));
        }
    }

    // pow_mat[0..7]: 16, 32, 64, 128, 256, 512, 1024, 2048 bytes
    for (int k = 0; k < 8; ++k) {
        gf2_zero_bytes_matrix(16ull << k, out.pow_mat[k]);
    }
}

uint32_t vram_crc32_raw_update_cpu(uint32_t raw_crc, const void* data, size_t len) noexcept {
    if (data == nullptr || len == 0) return raw_crc;
    const uint32_t* tab = ieee_crc32_byte_table();
    const auto* p = static_cast<const uint8_t*>(data);
    uint32_t c = raw_crc;
    for (size_t i = 0; i < len; ++i) {
        c = (c >> 8) ^ tab[(c ^ static_cast<uint32_t>(p[i])) & 0xFFu];
    }
    return c;
}

uint32_t vram_crc32_ieee_cpu(const void* data, size_t len) noexcept {
    return vram_crc32_raw_update_cpu(0xFFFFFFFFu, data, len) ^ 0xFFFFFFFFu;
}

uint32_t vram_crc32_combine_raw_cpu(uint32_t raw_crc1, uint32_t raw_crc2, uint64_t len2) noexcept {
    if (len2 == 0u) return raw_crc1;
    uint32_t mat[32];
    gf2_zero_bytes_matrix(len2, mat);
    return gf2_matrix_times(mat, raw_crc1) ^ raw_crc2;
}

uint32_t vram_crc32_finalize_raw_cpu(uint32_t raw_crc, uint64_t total_len) noexcept {
    // crc_step(0xFFFFFFFF, M) = M_{len} * 0xFFFFFFFF ^ crc_step(0, M)
    // final IEEE CRC-32 = crc_step(0xFFFFFFFF, M) ^ 0xFFFFFFFF
    uint32_t mat[32];
    gf2_zero_bytes_matrix(total_len, mat);
    const uint32_t init_shifted = gf2_matrix_times(mat, 0xFFFFFFFFu);
    return (init_shifted ^ raw_crc) ^ 0xFFFFFFFFu;
}

uint32_t vram_crc32_gpu_algo_ref_cpu(const void* data, size_t len, const VramCrc32Tables& tables) noexcept {
    if (len == 0) return vram_crc32_ieee_cpu(data, 0);
    const auto* base = static_cast<const uint8_t*>(data);
    const uintptr_t addr = reinterpret_cast<uintptr_t>(base);
    const size_t head = std::min<size_t>(len, (16u - (addr & 15u)) & 15u);
    const uint8_t* aligned = base + head;
    const size_t rem = len - head;
    const size_t n_tiles = rem / kVramCrcTileBytes;
    const size_t tail = rem - n_tiles * kVramCrcTileBytes;

    uint32_t raw_total = 0u;
    if (head > 0) {
        raw_total = vram_crc32_raw_update_cpu(0u, base, head);
    }

    if (n_tiles > 0) {
        // Simulate 4 CTAs splitting the aligned tiles cleanly
        const size_t n_ctas = std::min<size_t>(4u, n_tiles);
        for (size_t c = 0; c < n_ctas; ++c) {
            const size_t t0 = (n_tiles * c) / n_ctas;
            const size_t t1 = (n_tiles * (c + 1u)) / n_ctas;
            std::array<uint32_t, 256> lane_acc{};
            lane_acc.fill(0u);
            for (size_t tile = t0; tile < t1; ++tile) {
                const uint8_t* tp = aligned + tile * kVramCrcTileBytes;
                for (int tid = 0; tid < 256; ++tid) {
                    uint32_t acc = lane_acc[static_cast<size_t>(tid)];
                    acc = tables.m4080[0][acc & 0xFFu]
                        ^ tables.m4080[1][(acc >> 8) & 0xFFu]
                        ^ tables.m4080[2][(acc >> 16) & 0xFFu]
                        ^ tables.m4080[3][acc >> 24];
                    const uint8_t* b16 = tp + static_cast<size_t>(tid) * 16u;
                    for (int k = 0; k < 16; ++k) {
                        acc = (acc >> 8) ^ tables.crc_tab[(acc ^ static_cast<uint32_t>(b16[k])) & 0xFFu];
                    }
                    lane_acc[static_cast<size_t>(tid)] = acc;
                }
            }
            // Exact warp + block tree combine matching cta_reduce_crc32_4096
            std::array<uint32_t, 8> warp_res{};
            for (int w = 0; w < 8; ++w) {
                std::array<uint32_t, 32> v{};
                for (int l = 0; l < 32; ++l) v[static_cast<size_t>(l)] = lane_acc[static_cast<size_t>(w * 32 + l)];
                for (int step = 0; step < 5; ++step) {
                    const int delta = 1 << step;
                    for (int l = 0; l + delta < 32; l += delta * 2) {
                        v[static_cast<size_t>(l)] =
                            gf2_matrix_times(tables.pow_mat[step], v[static_cast<size_t>(l)]) ^
                            v[static_cast<size_t>(l + delta)];
                    }
                }
                warp_res[static_cast<size_t>(w)] = v[0];
            }
            for (int step = 0; step < 3; ++step) {
                const int delta = 1 << step;
                for (int l = 0; l + delta < 8; l += delta * 2) {
                    warp_res[static_cast<size_t>(l)] =
                        gf2_matrix_times(tables.pow_mat[5 + step], warp_res[static_cast<size_t>(l)]) ^
                        warp_res[static_cast<size_t>(l + delta)];
                }
            }
            const uint64_t cta_bytes = static_cast<uint64_t>(t1 - t0) * kVramCrcTileBytes;
            raw_total = vram_crc32_combine_raw_cpu(raw_total, warp_res[0], cta_bytes);
        }
    }

    if (tail > 0) {
        const uint32_t raw_tail = vram_crc32_raw_update_cpu(0u, aligned + n_tiles * kVramCrcTileBytes, tail);
        raw_total = vram_crc32_combine_raw_cpu(raw_total, raw_tail, static_cast<uint64_t>(tail));
    }

    return vram_crc32_finalize_raw_cpu(raw_total, static_cast<uint64_t>(len));
}

uint32_t vram_canary_page_expected_crc32_cpu(uint32_t total_words, uint32_t seed_salt) noexcept {
    const uint32_t* tab = ieee_crc32_byte_table();
    uint32_t c = 0xFFFFFFFFu;
    for (uint32_t i = 0; i < total_words; ++i) {
        const uint32_t w = vram_canary_pattern_word_host(i, total_words, seed_salt);
        c = (c >> 8) ^ tab[(c ^ (w & 0xFFu)) & 0xFFu];
        c = (c >> 8) ^ tab[(c ^ ((w >> 8) & 0xFFu)) & 0xFFu];
        c = (c >> 8) ^ tab[(c ^ ((w >> 16) & 0xFFu)) & 0xFFu];
        c = (c >> 8) ^ tab[(c ^ (w >> 24)) & 0xFFu];
    }
    return c ^ 0xFFFFFFFFu;
}

std::string normalize_pci_bdf(const std::string& raw) {
    std::string s = raw;
    for (char& ch : s) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
    return s;
}

// =================================================================================================
// Canonical Atomic JSON Corruption Report Writer
// =================================================================================================

std::string format_vram_corruption_report_json(const VramCorruptionReport& r) {
    std::ostringstream os;
    os << "{\n"
       << "  \"schema_version\": 1,\n"
       << "  \"status\": \"CORRUPTION_DETECTED\",\n"
       << "  \"severity\": \"CRITICAL\",\n"
       << "  \"action_recommended\": \"EMERGENCY_STOP\",\n"
       << "  \"detected_at_utc\": \"" << utc_iso8601_now() << "\",\n"
       << "  \"detected_at_unix_ms\": " << unix_ms_now() << ",\n"
       << "  \"pid\": " << current_pid() << ",\n"
       << "  \"detection_layer\": \"" << json_escape(r.detection_layer) << "\",\n"
       << "  \"gpu_device\": " << r.gpu_device << ",\n"
       << "  \"pci_bdf\": \"" << json_escape(normalize_pci_bdf(r.pci_bdf)) << "\",\n"
       << "  \"slab_name\": \"" << json_escape(r.slab_name) << "\",\n"
       << "  \"slab_bytes\": " << r.slab_bytes << ",\n"
       << "  \"lora_epoch\": " << r.lora_epoch << ",\n"
       << "  \"lora_scale\": " << r.lora_scale << ",\n"
       << "  \"expected_crc32\": \"" << hex_u32(r.expected_crc32) << "\",\n"
       << "  \"actual_crc32\": \"" << hex_u32(r.actual_crc32) << "\",\n"
       << "  \"xor_diff_mask\": \"" << hex_u32(r.xor_diff_mask) << "\",\n"
       << "  \"canary_page\": {\n"
       << "    \"corrupt_words\": " << r.canary_corrupt_words << ",\n"
       << "    \"first_bad_word_index\": " << r.canary_first_bad_word_idx << ",\n"
       << "    \"expected_word\": \"" << hex_u32(r.canary_expected_word) << "\",\n"
       << "    \"actual_word\": \"" << hex_u32(r.canary_actual_word) << "\",\n"
       << "    \"word_xor_diff_mask\": \"" << hex_u32(r.canary_word_xor_diff_mask) << "\"\n"
       << "  },\n"
       << "  \"stage_nonfinite\": {\n"
       << "    \"triggered\": " << (r.stage_nf_triggered ? "true" : "false") << ",\n"
       << "    \"stage_idx\": " << r.stage_idx << ",\n"
       << "    \"layer_begin\": " << r.layer_begin << ",\n"
       << "    \"layer_end\": " << r.layer_end << ",\n"
       << "    \"nan_count\": " << r.nan_count << ",\n"
       << "    \"inf_count\": " << r.inf_count << ",\n"
       << "    \"first_bad_index\": " << r.nf_first_bad_idx << ",\n"
       << "    \"token_pos\": " << r.token_pos << ",\n"
       << "    \"golden_check_passed\": " << (r.golden_check_passed ? "true" : "false") << ",\n"
       << "    \"golden_expected_token\": " << r.golden_expected_token << ",\n"
       << "    \"golden_actual_token\": " << r.golden_actual_token << "\n"
       << "  },\n"
       << "  \"idle_golden_canary\": {\n"
       << "    \"triggered\": " << (r.idle_golden_triggered ? "true" : "false") << ",\n"
       << "    \"expected_sha256\": \"" << json_escape(r.expected_sha256) << "\",\n"
       << "    \"actual_sha256\": \"" << json_escape(r.actual_sha256) << "\",\n"
       << "    \"max_tokens\": " << r.idle_max_tokens << ",\n"
       << "    \"seed\": " << r.idle_seed << ",\n"
       << "    \"char_offset\": " << r.idle_char_offset << "\n"
       << "  }\n"
       << "}\n";
    return os.str();
}

bool write_vram_corruption_report_atomic(const std::string& path, const VramCorruptionReport& report, std::string& err) {
    if (path.empty()) {
        err = "vram_canary: empty corruption report path";
        return false;
    }
    const std::string payload = format_vram_corruption_report_json(report);
    const std::filesystem::path dst(path);
    const std::filesystem::path parent = dst.parent_path();
    if (!parent.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(parent, ec);
    }

    static std::atomic<uint64_t> s_tmp_seq{0};
    const uint64_t seq = s_tmp_seq.fetch_add(1ull, std::memory_order_relaxed) + 1ull;
    const std::string tmp_path = path + ".tmp." + std::to_string(current_pid()) + "." + std::to_string(seq);

#if defined(_WIN32)
    std::FILE* fp = std::fopen(tmp_path.c_str(), "wb");
    if (fp == nullptr) {
        err = "vram_canary: failed to open temp report file: " + tmp_path;
        return false;
    }
    const size_t wr = std::fwrite(payload.data(), 1, payload.size(), fp);
    const bool flush_ok = (wr == payload.size()) && (std::fflush(fp) == 0) && (_commit(_fileno(fp)) == 0);
    std::fclose(fp);
    if (!flush_ok) {
        std::remove(tmp_path.c_str());
        err = "vram_canary: failed writing/flushing temp report file: " + tmp_path;
        return false;
    }
    if (!MoveFileExA(tmp_path.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
        std::remove(tmp_path.c_str());
        err = "vram_canary: MoveFileExA atomic replace failed for: " + path;
        return false;
    }
    return true;
#else
    const int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        err = "vram_canary: open() failed for temp report: " + tmp_path;
        return false;
    }
    size_t off = 0;
    while (off < payload.size()) {
        const ssize_t n = ::write(fd, payload.data() + off, payload.size() - off);
        if (n <= 0) {
            ::close(fd);
            ::unlink(tmp_path.c_str());
            err = "vram_canary: write() failed for temp report: " + tmp_path;
            return false;
        }
        off += static_cast<size_t>(n);
    }
    const bool sync_ok = (::fsync(fd) == 0);
    const bool close_ok = (::close(fd) == 0);
    if (!sync_ok || !close_ok) {
        ::unlink(tmp_path.c_str());
        err = "vram_canary: fsync/close failed for temp report: " + tmp_path;
        return false;
    }
    if (::rename(tmp_path.c_str(), path.c_str()) != 0) {
        ::unlink(tmp_path.c_str());
        err = "vram_canary: atomic rename() failed for: " + path;
        return false;
    }
    if (!parent.empty()) {
        const int dfd = ::open(parent.c_str(), O_RDONLY);
        if (dfd >= 0) {
            (void) ::fsync(dfd);
            ::close(dfd);
        }
    }
    return true;
#endif
}

// =================================================================================================
// VramIntegrityCanary::Impl
// =================================================================================================

struct VramIntegrityCanary::Impl {
    mutable std::mutex mu;
    std::string report_path = kVramDefaultReportPath;
    VramCrc32Tables host_tables{};
    bool tables_ready = false;

    std::map<int, GpuCanaryContext>     gpus;
    std::map<int64_t, StageNfRecord>    stage_nf;  // keyed by layer_begin so iteration is strictly pipeline rank order 0..3

    // Pending LoRA slab CRC metadata registered before register_stage()
    struct PendingLoraCrc {
        int         device = -1;
        const void* dev_ptr = nullptr;
        uint64_t    nbytes = 0;
        std::string name;
        uint32_t    crc_base = 0;
        uint32_t    crc_merged = 0;
        float       default_scale = 0.0f;
    };
    std::unordered_map<uintptr_t, PendingLoraCrc> pending_lora_crcs;

    // Timing state for periodic quiescent sweeps
    std::chrono::steady_clock::time_point last_sweep_tp{};
    bool has_swept_once = false;

    // Layer-2 golden 1-token self-check state
    GoldenSelfCheckRunner golden_runner;
    bool                  golden_baseline_valid = false;
    int32_t               golden_expected_token = -1;
    VramStageNonFiniteEvent pending_nf_event;

    // Offline unit-test hooks
    OfflineSlabCrcProvider     offline_slab_provider;
    OfflineCanaryCheckProvider offline_canary_provider;

    void ensure_tables() noexcept {
        if (!tables_ready) {
            vram_crc32_build_tables(host_tables);
            tables_ready = true;
        }
    }

    GpuCanaryContext& get_or_create_gpu_locked(int device, const std::string& pci_bdf_override) {
        auto it = gpus.find(device);
        if (it != gpus.end()) {
            if (!pci_bdf_override.empty()) it->second.pci_bdf = normalize_pci_bdf(pci_bdf_override);
            return it->second;
        }
        GpuCanaryContext& ctx = gpus[device];
        ctx.device = device;
        ctx.pci_bdf = !pci_bdf_override.empty() ? normalize_pci_bdf(pci_bdf_override) : query_cuda_pci_bdf(device);
        ctx.canary_salt = canary_salt_for_device(device);
        ctx.canary_expected_crc32 = vram_canary_page_expected_crc32_cpu(kVramCanaryPageWords, ctx.canary_salt);
        return ctx;
    }

    bool init_gpu_resources_locked(GpuCanaryContext& ctx) noexcept {
        if (ctx.gpu_resources_ready) return true;
        if (offline_slab_provider || offline_canary_provider) return false;
        if (ctx.device < 0) return false;

        int dev_count = 0;
        if (cudaGetDeviceCount(&dev_count) != cudaSuccess || ctx.device >= dev_count) {
            (void) cudaGetLastError();
            return false;
        }

        ensure_tables();
        const strata::core::OnDevice on(ctx.device);
        ScopedCaptureRelaxed relax;

        if (cudaStreamCreateWithFlags(&ctx.stream, cudaStreamNonBlocking) != cudaSuccess) {
            ctx.free_gpu();
            return false;
        }
        if (cudaMalloc(reinterpret_cast<void**>(&ctx.d_tables), sizeof(VramCrc32Tables)) != cudaSuccess ||
            cudaMemcpy(ctx.d_tables, &host_tables, sizeof(VramCrc32Tables), cudaMemcpyHostToDevice) != cudaSuccess) {
            ctx.free_gpu();
            return false;
        }
        if (cudaMalloc(&ctx.d_canary_page, ctx.canary_bytes) != cudaSuccess) {
            ctx.free_gpu();
            return false;
        }
        if (!cuda::vram_canary_page_init_agx(ctx.d_canary_page, ctx.canary_bytes, ctx.canary_salt, ctx.stream)) {
            ctx.free_gpu();
            return false;
        }
        void* hp = nullptr;
        void* mp = nullptr;
        if (cudaHostAlloc(&hp, static_cast<size_t>(kCanaryVerifyCtas) * sizeof(uint32_t),
                          cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
            cudaHostGetDevicePointer(&mp, hp, 0) != cudaSuccess) {
            if (hp) (void) cudaFreeHost(hp);
            ctx.free_gpu();
            return false;
        }
        ctx.h_canary_partials = static_cast<uint32_t*>(hp);
        ctx.m_canary_partials = static_cast<uint32_t*>(mp);

        void* hc = nullptr;
        void* mc = nullptr;
        if (cudaHostAlloc(&hc, static_cast<size_t>(kCanaryVerifyCtas) * sizeof(VramCanaryPageCheck),
                          cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
            cudaHostGetDevicePointer(&mc, hc, 0) != cudaSuccess) {
            if (hc) (void) cudaFreeHost(hc);
            ctx.free_gpu();
            return false;
        }
        ctx.h_canary_check = static_cast<VramCanaryPageCheck*>(hc);
        ctx.m_canary_check = static_cast<VramCanaryPageCheck*>(mc);

        if (cudaStreamSynchronize(ctx.stream) != cudaSuccess) {
            ctx.free_gpu();
            return false;
        }
        ctx.gpu_resources_ready = true;
        return true;
    }

    bool rebuild_slab_plan_locked(GpuCanaryContext& ctx) noexcept {
        if (!ctx.plan_dirty) return true;
        ctx.host_works.clear();

        // Compute total aligned tiles across all slabs to allocate CTAs proportionally (cap <= kMaxBatchSlabsCtas)
        uint64_t total_tiles = 0;
        for (const auto& s : ctx.slabs) {
            if (s.ptr == nullptr || s.nbytes == 0) continue;
            const uintptr_t addr = reinterpret_cast<uintptr_t>(s.ptr);
            const uint64_t head = std::min<uint64_t>(s.nbytes, (16u - (addr & 15u)) & 15u);
            total_tiles += (s.nbytes - head) / kVramCrcTileBytes;
        }

        const uint32_t tile_cta_budget = static_cast<uint32_t>(
            std::max<int>(1, kMaxBatchSlabsCtas - static_cast<int>(ctx.slabs.size()) * 2));
        uint32_t next_slot = 0;

        for (auto& s : ctx.slabs) {
            s.work_slot_begin = next_slot;
            s.work_slot_count = 0;
            s.slot_byte_lens.clear();
            if (s.ptr == nullptr || s.nbytes == 0) continue;

            const auto* base = static_cast<const uint8_t*>(s.ptr);
            const uintptr_t addr = reinterpret_cast<uintptr_t>(base);
            const uint64_t head = std::min<uint64_t>(s.nbytes, (16u - (addr & 15u)) & 15u);
            const uint8_t* aligned = base + head;
            const uint64_t rem = s.nbytes - head;
            const uint64_t n_tiles = rem / kVramCrcTileBytes;
            const uint64_t tail = rem - n_tiles * kVramCrcTileBytes;
            s.head_bytes = head;
            s.tile_count = n_tiles;
            s.tail_bytes = tail;

            if (head > 0) {
                VramCtaSlabWork w{};
                w.ptr = base;
                w.len_or_t0 = head;
                w.tile_end = 0;
                w.slot_idx = next_slot++;
                w.mode = 1u;
                ctx.host_works.push_back(w);
                s.slot_byte_lens.push_back(head);
                ++s.work_slot_count;
            }
            if (n_tiles > 0) {
                uint64_t ctas = 1;
                if (total_tiles > 0 && tile_cta_budget > 1) {
                    ctas = std::max<uint64_t>(1, (n_tiles * tile_cta_budget) / total_tiles);
                }
                ctas = std::min<uint64_t>(ctas, std::min<uint64_t>(n_tiles, 64ull));
                for (uint64_t c = 0; c < ctas; ++c) {
                    const uint64_t t0 = (n_tiles * c) / ctas;
                    const uint64_t t1 = (n_tiles * (c + 1u)) / ctas;
                    if (t1 <= t0) continue;
                    VramCtaSlabWork w{};
                    w.ptr = aligned;
                    w.len_or_t0 = t0;
                    w.tile_end = t1;
                    w.slot_idx = next_slot++;
                    w.mode = 0u;
                    ctx.host_works.push_back(w);
                    s.slot_byte_lens.push_back((t1 - t0) * kVramCrcTileBytes);
                    ++s.work_slot_count;
                }
            }
            if (tail > 0) {
                VramCtaSlabWork w{};
                w.ptr = aligned + n_tiles * kVramCrcTileBytes;
                w.len_or_t0 = tail;
                w.tile_end = 0;
                w.slot_idx = next_slot++;
                w.mode = 1u;
                ctx.host_works.push_back(w);
                s.slot_byte_lens.push_back(tail);
                ++s.work_slot_count;
            }
        }

        if (!ctx.gpu_resources_ready || ctx.host_works.empty()) {
            ctx.plan_dirty = false;
            return true;
        }

        const strata::core::OnDevice on(ctx.device);
        ScopedCaptureRelaxed relax;
        if (ctx.d_works_cap < ctx.host_works.size()) {
            if (ctx.d_works != nullptr) (void) cudaFree(ctx.d_works);
            ctx.d_works = nullptr;
            ctx.d_works_cap = 0;
            if (cudaMalloc(reinterpret_cast<void**>(&ctx.d_works),
                           ctx.host_works.size() * sizeof(VramCtaSlabWork)) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            ctx.d_works_cap = ctx.host_works.size();
        }
        if (cudaMemcpy(ctx.d_works, ctx.host_works.data(),
                       ctx.host_works.size() * sizeof(VramCtaSlabWork), cudaMemcpyHostToDevice) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        if (ctx.slab_partials_cap < next_slot) {
            if (ctx.h_slab_partials != nullptr) {
                (void) cudaFreeHost(ctx.h_slab_partials);
                ctx.h_slab_partials = nullptr;
                ctx.m_slab_partials = nullptr;
                ctx.slab_partials_cap = 0;
            }
            void* hp = nullptr;
            void* mp = nullptr;
            if (cudaHostAlloc(&hp, static_cast<size_t>(next_slot) * sizeof(uint32_t),
                              cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess ||
                cudaHostGetDevicePointer(&mp, hp, 0) != cudaSuccess) {
                if (hp) (void) cudaFreeHost(hp);
                (void) cudaGetLastError();
                return false;
            }
            ctx.h_slab_partials = static_cast<uint32_t*>(hp);
            ctx.m_slab_partials = static_cast<uint32_t*>(mp);
            ctx.slab_partials_cap = next_slot;
        }
        ctx.plan_dirty = false;
        return true;
    }

    static uint32_t fold_slab_partials(const SlabRecord& s, const uint32_t* partials) noexcept {
        uint32_t raw = 0u;
        for (uint32_t k = 0; k < s.work_slot_count; ++k) {
            const uint32_t p = partials[s.work_slot_begin + k];
            const uint64_t nb = s.slot_byte_lens[k];
            if (k == 0u) raw = p;
            else raw = vram_crc32_combine_raw_cpu(raw, p, nb);
        }
        return vram_crc32_finalize_raw_cpu(raw, s.nbytes);
    }

    static uint32_t fold_canary_partials(const uint32_t* partials, int n_ctas, size_t page_bytes) noexcept {
        const uint32_t total_tiles = static_cast<uint32_t>(page_bytes >> 12);
        const uint32_t eff_ctas = std::min<uint32_t>(static_cast<uint32_t>(n_ctas), total_tiles);
        uint32_t raw = 0u;
        for (uint32_t b = 0; b < eff_ctas; ++b) {
            const uint32_t t0 = (total_tiles * b) / eff_ctas;
            const uint32_t t1 = (total_tiles * (b + 1u)) / eff_ctas;
            const uint64_t nb = static_cast<uint64_t>(t1 - t0) * kVramCrcTileBytes;
            if (b == 0u) raw = partials[b];
            else raw = vram_crc32_combine_raw_cpu(raw, partials[b], nb);
        }
        return vram_crc32_finalize_raw_cpu(raw, static_cast<uint64_t>(page_bytes));
    }

    void apply_pending_lora_crc_to_slab_locked(SlabRecord& s, float cur_scale, uint64_t cur_epoch) {
        const auto pit = pending_lora_crcs.find(reinterpret_cast<uintptr_t>(s.ptr));
        if (pit == pending_lora_crcs.end()) return;
        const auto& pl = pit->second;
        s.lora_mutable = true;
        s.scale_crcs[quantize_scale_bits(0.0f)] = pl.crc_base;
        s.scale_crcs[quantize_scale_bits(pl.default_scale)] = pl.crc_merged;
        if (!s.has_expected) {
            const auto sit = s.scale_crcs.find(quantize_scale_bits(cur_scale));
            if (sit != s.scale_crcs.end()) {
                s.expected_crc32 = sit->second;
                s.has_expected = true;
                s.expected_epoch = cur_epoch;
            }
        }
    }
};

// =================================================================================================
// VramIntegrityCanary Public Methods
// =================================================================================================

VramIntegrityCanary::VramIntegrityCanary() : impl_(std::make_unique<Impl>()) {
    reload_env();
}

VramIntegrityCanary::~VramIntegrityCanary() {
    shutdown();
}

VramIntegrityCanary& VramIntegrityCanary::instance() {
    static VramIntegrityCanary g;
    return g;
}

void VramIntegrityCanary::reload_env() noexcept {
    const auto& e = env();
    enabled_.store(e.vram_integrity_canary, std::memory_order_release);
    interval_s_.store(std::clamp(e.vram_canary_interval_s, 1, 86400), std::memory_order_release);
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->report_path = e.vram_corruption_report_path.empty()
                             ? std::string(kVramDefaultReportPath)
                             : e.vram_corruption_report_path;
}

std::string VramIntegrityCanary::report_path() const {
    std::lock_guard<std::mutex> lk(impl_->mu);
    return impl_->report_path;
}

void VramIntegrityCanary::set_enabled_for_tests(bool on) noexcept {
    enabled_.store(on, std::memory_order_release);
}

void VramIntegrityCanary::set_interval_s_for_tests(int sec) noexcept {
    interval_s_.store(std::clamp(sec, 1, 86400), std::memory_order_release);
}

void VramIntegrityCanary::set_report_path_for_tests(const std::string& path) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->report_path = path;
}

void VramIntegrityCanary::set_offline_providers_for_tests(OfflineSlabCrcProvider slab_fn,
                                                          OfflineCanaryCheckProvider canary_fn) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->offline_slab_provider = std::move(slab_fn);
    impl_->offline_canary_provider = std::move(canary_fn);
}

bool VramIntegrityCanary::register_stage(int stage_idx, int device, int64_t lb, int64_t le,
                                         const strata::core::WeightTable* wt,
                                         const std::string& pci_bdf_override) {
    (void) stage_idx;
    (void) lb;
    (void) le;
    if (!enabled()) return true;

    std::lock_guard<std::mutex> lk(impl_->mu);
    GpuCanaryContext& ctx = impl_->get_or_create_gpu_locked(device, pci_bdf_override);
    (void) impl_->init_gpu_resources_locked(ctx);

    if (wt != nullptr) {
        for (const auto& kv : wt->all()) {
            const std::string& name = kv.first;
            const strata::core::WeightRef& w = kv.second;
            if (w.resident && w.data != nullptr && w.bytes >= 16u) {
                const uintptr_t pkey = reinterpret_cast<uintptr_t>(w.data);
                if (ctx.ptr_to_slab.count(pkey) == 0u) {
                    SlabRecord rec{};
                    rec.name = name;
                    rec.ptr = w.data;
                    rec.nbytes = w.bytes;
                    impl_->apply_pending_lora_crc_to_slab_locked(
                        rec, active_lora_scale_.load(std::memory_order_acquire),
                        lora_epoch_.load(std::memory_order_acquire));
                    ctx.ptr_to_slab[pkey] = ctx.slabs.size();
                    ctx.slabs.push_back(std::move(rec));
                    ctx.plan_dirty = true;
                }
            }
            if (w.native_data != nullptr && w.native_bytes >= 16u) {
                const uintptr_t pkey = reinterpret_cast<uintptr_t>(w.native_data);
                if (ctx.ptr_to_slab.count(pkey) == 0u) {
                    SlabRecord rec{};
                    rec.name = name + ".native";
                    rec.ptr = w.native_data;
                    rec.nbytes = w.native_bytes;
                    impl_->apply_pending_lora_crc_to_slab_locked(
                        rec, active_lora_scale_.load(std::memory_order_acquire),
                        lora_epoch_.load(std::memory_order_acquire));
                    ctx.ptr_to_slab[pkey] = ctx.slabs.size();
                    ctx.slabs.push_back(std::move(rec));
                    ctx.plan_dirty = true;
                }
            }
        }
    }

    // Compute boot-time GPU CRC32 checksums immediately for any slabs without precomputed expected CRC.
    if (ctx.gpu_resources_ready && !ctx.slabs.empty()) {
        if (impl_->rebuild_slab_plan_locked(ctx) && !ctx.host_works.empty()) {
            const strata::core::OnDevice on(ctx.device);
            if (cuda::vram_crc32_slabs_batch_agx(ctx.d_works, static_cast<int>(ctx.host_works.size()),
                                                 ctx.d_tables, ctx.m_slab_partials, ctx.stream) &&
                cudaStreamSynchronize(ctx.stream) == cudaSuccess) {
                const uint64_t ep = lora_epoch_.load(std::memory_order_acquire);
                const uint32_t sc_key = quantize_scale_bits(active_lora_scale_.load(std::memory_order_acquire));
                for (auto& s : ctx.slabs) {
                    if (s.work_slot_count == 0u) continue;
                    const uint32_t measured = Impl::fold_slab_partials(s, ctx.h_slab_partials);
                    if (!s.has_expected) {
                        const auto sit = s.scale_crcs.find(sc_key);
                        s.expected_crc32 = (s.lora_mutable && sit != s.scale_crcs.end()) ? sit->second : measured;
                        s.has_expected = true;
                        s.expected_epoch = ep;
                    }
                }
            } else {
                (void) cudaGetLastError();
            }
        }
    }

    std::fprintf(stderr,
                 "strata-agx vram-canary: GPU%d (%s) armed: %zu weight slabs + 4 MiB canary page (expected_crc=%s, interval=%ds)\n",
                 ctx.device, ctx.pci_bdf.c_str(), ctx.slabs.size(),
                 hex_u32(ctx.canary_expected_crc32).c_str(), interval_s());
    return true;
}

bool VramIntegrityCanary::register_slab(int device, const std::string& slab_name, const void* dev_ptr,
                                        uint64_t nbytes, bool lora_mutable, bool has_expected_crc,
                                        uint32_t expected_crc32, const std::string& pci_bdf_override) {
    if (dev_ptr == nullptr || nbytes == 0u) return false;
    std::lock_guard<std::mutex> lk(impl_->mu);
    GpuCanaryContext& ctx = impl_->get_or_create_gpu_locked(device, pci_bdf_override);
    const uintptr_t pkey = reinterpret_cast<uintptr_t>(dev_ptr);
    auto it = ctx.ptr_to_slab.find(pkey);
    if (it != ctx.ptr_to_slab.end()) {
        SlabRecord& rec = ctx.slabs[it->second];
        rec.name = slab_name;
        rec.nbytes = nbytes;
        rec.lora_mutable = rec.lora_mutable || lora_mutable;
        if (has_expected_crc) {
            rec.has_expected = true;
            rec.expected_crc32 = expected_crc32;
            rec.expected_epoch = lora_epoch_.load(std::memory_order_acquire);
            rec.needs_epoch_rebaseline = false;
        }
        ctx.plan_dirty = true;
        return true;
    }
    SlabRecord rec{};
    rec.name = slab_name;
    rec.ptr = dev_ptr;
    rec.nbytes = nbytes;
    rec.lora_mutable = lora_mutable;
    rec.has_expected = has_expected_crc;
    rec.expected_crc32 = expected_crc32;
    rec.expected_epoch = lora_epoch_.load(std::memory_order_acquire);
    impl_->apply_pending_lora_crc_to_slab_locked(
        rec, active_lora_scale_.load(std::memory_order_acquire),
        lora_epoch_.load(std::memory_order_acquire));
    ctx.ptr_to_slab[pkey] = ctx.slabs.size();
    ctx.slabs.push_back(std::move(rec));
    ctx.plan_dirty = true;
    return true;
}

void VramIntegrityCanary::register_lora_slab_crcs(int device, const void* dev_ptr, uint64_t nbytes,
                                                  const std::string& slab_name, uint32_t crc_base,
                                                  uint32_t crc_merged, float default_scale) {
    if (dev_ptr == nullptr || nbytes == 0u) return;
    std::lock_guard<std::mutex> lk(impl_->mu);
    const uintptr_t pkey = reinterpret_cast<uintptr_t>(dev_ptr);
    impl_->pending_lora_crcs[pkey] = Impl::PendingLoraCrc{
        device, dev_ptr, nbytes, slab_name, crc_base, crc_merged, default_scale};

    active_lora_scale_.store(default_scale, std::memory_order_release);
    auto git = impl_->gpus.find(device);
    if (git == impl_->gpus.end()) return;
    GpuCanaryContext& ctx = git->second;
    auto sit = ctx.ptr_to_slab.find(pkey);
    if (sit != ctx.ptr_to_slab.end()) {
        SlabRecord& rec = ctx.slabs[sit->second];
        rec.lora_mutable = true;
        rec.scale_crcs[quantize_scale_bits(0.0f)] = crc_base;
        rec.scale_crcs[quantize_scale_bits(default_scale)] = crc_merged;
        rec.expected_crc32 = crc_merged;
        rec.has_expected = true;
        rec.needs_epoch_rebaseline = false;
        rec.expected_epoch = lora_epoch_.load(std::memory_order_acquire);
    }
}

void VramIntegrityCanary::on_lora_scale_swapped(float new_scale, float default_scale) noexcept {
    (void) default_scale;
    const uint64_t new_epoch = lora_epoch_.fetch_add(1ull, std::memory_order_acq_rel) + 1ull;
    active_lora_scale_.store(new_scale, std::memory_order_release);
    if (!enabled()) return;
    const uint32_t skey = quantize_scale_bits(new_scale);

    std::lock_guard<std::mutex> lk(impl_->mu);
    for (auto& gkv : impl_->gpus) {
        for (auto& s : gkv.second.slabs) {
            if (!s.lora_mutable) continue;
            const auto it = s.scale_crcs.find(skey);
            if (it != s.scale_crcs.end()) {
                // Precomputed host-verified golden CRC exists (0.0 base or default_scale merged):
                // switch expected CRC immediately without blindly trusting current VRAM contents.
                s.expected_crc32 = it->second;
                s.has_expected = true;
                s.needs_epoch_rebaseline = false;
                s.expected_epoch = new_epoch;
            } else {
                // Arbitrary custom scale (e.g. 0.25): re-baseline cleanly on next quiescent sweep and cache.
                s.needs_epoch_rebaseline = true;
                s.expected_epoch = new_epoch;
            }
        }
    }
}

void VramIntegrityCanary::register_stage_nf_buffer(int stage_idx, int device, int64_t lb, int64_t le,
                                                   const std::string& pci_bdf,
                                                   const VramStageNfBlockOut* h_blocks) {
    std::lock_guard<std::mutex> lk(impl_->mu);
    StageNfRecord rec{};
    rec.stage_idx = stage_idx;
    rec.device = device;
    rec.layer_begin = lb;
    rec.layer_end = le;
    rec.pci_bdf = pci_bdf.empty() ? query_cuda_pci_bdf(device) : normalize_pci_bdf(pci_bdf);
    rec.h_blocks = h_blocks;
    impl_->stage_nf[lb] = std::move(rec);
    int rank = 0;
    for (auto& kv : impl_->stage_nf) {
        if (kv.second.stage_idx < 0) kv.second.stage_idx = rank;
        ++rank;
    }
}

void VramIntegrityCanary::unregister_stage_device(int device) noexcept {
    std::lock_guard<std::mutex> lk(impl_->mu);
    for (auto it = impl_->stage_nf.begin(); it != impl_->stage_nf.end();) {
        if (it->second.device == device) it = impl_->stage_nf.erase(it);
        else ++it;
    }
    auto git = impl_->gpus.find(device);
    if (git != impl_->gpus.end()) {
        git->second.free_gpu();
        impl_->gpus.erase(git);
    }
}

int64_t VramIntegrityCanary::ms_until_next_sweep() const noexcept {
    if (!enabled()) return 60000;
    if (pending_nf_.load(std::memory_order_acquire)) return 0;
    std::lock_guard<std::mutex> lk(impl_->mu);
    const int64_t period_ms = static_cast<int64_t>(interval_s()) * 1000ll;
    if (!impl_->has_swept_once) return period_ms;
    const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - impl_->last_sweep_tp).count();
    return (elapsed_ms >= period_ms) ? 0 : (period_ms - elapsed_ms);
}

VramCanarySweepSummary VramIntegrityCanary::run_quiescent_sweep(bool force) {
    VramCanarySweepSummary out{};
    if (!enabled() && !force) return out;

    const auto t0 = std::chrono::steady_clock::now();
    const uint64_t epoch_before = lora_epoch_.load(std::memory_order_acquire);
    const float    scale_before = active_lora_scale_.load(std::memory_order_acquire);
    const uint32_t skey_before  = quantize_scale_bits(scale_before);
    out.epoch_checked = epoch_before;

    std::unique_lock<std::mutex> lk(impl_->mu);
    out.ran = true;

    bool fault_found = false;
    VramCorruptionReport fault{};
    fault.lora_epoch = epoch_before;
    fault.lora_scale = scale_before;

    std::vector<int> dev_ids;
    dev_ids.reserve(impl_->gpus.size());
    for (const auto& gkv : impl_->gpus) dev_ids.push_back(gkv.first);

    for (int dev_id : dev_ids) {
        auto git = impl_->gpus.find(dev_id);
        if (git == impl_->gpus.end()) continue;
        GpuCanaryContext& ctx = git->second;
        ++out.gpus_checked;

        // ---- 1. Verify 4 MiB Walking-Bit / Checkerboard / March Canary Page ----
        if (impl_->offline_canary_provider) {
            auto canary_fn = impl_->offline_canary_provider;
            const size_t cbytes = ctx.canary_bytes;
            const uint32_t cexp = ctx.canary_expected_crc32;
            const std::string cbdf = ctx.pci_bdf;
            lk.unlock();
            uint32_t act_crc = 0u;
            VramCanaryPageCheck chk{};
            chk.first_bad_word_idx = 0xFFFFFFFFu;
            const bool ran_c = canary_fn(dev_id, act_crc, chk);
            lk.lock();
            if (lora_epoch_.load(std::memory_order_acquire) != epoch_before) {
                out.aborted_epoch_race = true;
                out.clean = true;
                return out;
            }
            if (ran_c) {
                out.bytes_verified += cbytes;
                const uint32_t crc_xor = cexp ^ act_crc;
                if (chk.corrupt_words > 0u || crc_xor != 0u) {
                    if (!fault_found) {
                        fault_found = true;
                        fault.detection_layer = "layer1_canary_page";
                        fault.gpu_device = dev_id;
                        fault.pci_bdf = cbdf;
                        fault.slab_name = "vram_canary_page_4mib";
                        fault.slab_bytes = cbytes;
                        fault.expected_crc32 = cexp;
                        fault.actual_crc32 = act_crc;
                        fault.xor_diff_mask = (crc_xor != 0u) ? crc_xor : chk.word_xor_diff_mask;
                        fault.canary_corrupt_words = chk.corrupt_words;
                        fault.canary_first_bad_word_idx = chk.first_bad_word_idx;
                        fault.canary_expected_word = chk.expected_word;
                        fault.canary_actual_word = chk.actual_word;
                        fault.canary_word_xor_diff_mask = chk.word_xor_diff_mask;
                    }
                }
            }
            git = impl_->gpus.find(dev_id);
            if (git == impl_->gpus.end()) continue;
        } else if (ctx.gpu_resources_ready && ctx.d_canary_page != nullptr) {
            const strata::core::OnDevice on(ctx.device);
            const uint32_t total_tiles = static_cast<uint32_t>(ctx.canary_bytes >> 12);
            const int eff_ctas = static_cast<int>(
                (static_cast<uint32_t>(kCanaryVerifyCtas) > total_tiles) ? total_tiles
                                                                         : static_cast<uint32_t>(kCanaryVerifyCtas));
            for (int ci = 0; ci < eff_ctas; ++ci) {
                ctx.h_canary_check[ci].corrupt_words = 0u;
                ctx.h_canary_check[ci].word_xor_diff_mask = 0u;
                ctx.h_canary_check[ci].first_bad_word_idx = 0xFFFFFFFFu;
                ctx.h_canary_check[ci].expected_word = 0u;
                ctx.h_canary_check[ci].actual_word = 0u;
            }
            if (cuda::vram_canary_page_verify_agx(ctx.d_canary_page, ctx.canary_bytes, ctx.canary_salt,
                                                  ctx.d_tables, ctx.m_canary_partials, kCanaryVerifyCtas,
                                                  ctx.m_canary_check, ctx.stream) &&
                cudaStreamSynchronize(ctx.stream) == cudaSuccess) {
                out.bytes_verified += ctx.canary_bytes;
                const uint32_t act_crc = Impl::fold_canary_partials(ctx.h_canary_partials, eff_ctas, ctx.canary_bytes);
                const uint32_t crc_xor = ctx.canary_expected_crc32 ^ act_crc;
                VramCanaryPageCheck folded{};
                folded.first_bad_word_idx = 0xFFFFFFFFu;
                for (int ci = 0; ci < eff_ctas; ++ci) {
                    const VramCanaryPageCheck& c = ctx.h_canary_check[ci];
                    folded.corrupt_words += c.corrupt_words;
                    folded.word_xor_diff_mask |= c.word_xor_diff_mask;
                    if (c.corrupt_words > 0u && c.first_bad_word_idx < folded.first_bad_word_idx) {
                        folded.first_bad_word_idx = c.first_bad_word_idx;
                        folded.expected_word = c.expected_word;
                        folded.actual_word = c.actual_word;
                    }
                }
                const uint32_t bad_words = folded.corrupt_words;
                if (bad_words > 0u || crc_xor != 0u) {
                    uint32_t first_idx = folded.first_bad_word_idx;
                    uint32_t exp_w = folded.expected_word;
                    uint32_t act_w = folded.actual_word;
                    // On fault path, read the exact single 4-byte word at first_idx cleanly for 0-race accuracy.
                    if (first_idx < kVramCanaryPageWords) {
                        exp_w = vram_canary_pattern_word_host(first_idx, kVramCanaryPageWords, ctx.canary_salt);
                        uint32_t host_w = act_w;
                        if (cudaMemcpy(&host_w, static_cast<const uint32_t*>(ctx.d_canary_page) + first_idx,
                                       sizeof(uint32_t), cudaMemcpyDeviceToHost) == cudaSuccess) {
                            act_w = host_w;
                        }
                    }
                    if (!fault_found) {
                        fault_found = true;
                        fault.detection_layer = "layer1_canary_page";
                        fault.gpu_device = ctx.device;
                        fault.pci_bdf = ctx.pci_bdf;
                        fault.slab_name = "vram_canary_page_4mib";
                        fault.slab_bytes = ctx.canary_bytes;
                        fault.expected_crc32 = ctx.canary_expected_crc32;
                        fault.actual_crc32 = act_crc;
                        fault.xor_diff_mask = (crc_xor != 0u) ? crc_xor : folded.word_xor_diff_mask;
                        fault.canary_corrupt_words = bad_words;
                        fault.canary_first_bad_word_idx = first_idx;
                        fault.canary_expected_word = exp_w;
                        fault.canary_actual_word = act_w;
                        fault.canary_word_xor_diff_mask = folded.word_xor_diff_mask;
                    }
                }
            } else {
                (void) cudaGetLastError();
            }
        }

        // ---- 2. Verify Immutable Dense & Epoch-Aware LoRA Weight Slabs ----
        GpuCanaryContext& ctx2 = git->second;
        if (impl_->offline_slab_provider) {
            auto slab_fn = impl_->offline_slab_provider;
            const size_t n_slabs = ctx2.slabs.size();
            for (size_t si = 0; si < n_slabs; ++si) {
                auto git_now = impl_->gpus.find(dev_id);
                if (git_now == impl_->gpus.end() || si >= git_now->second.slabs.size()) break;
                const std::string sname = git_now->second.slabs[si].name;
                const void* sptr = git_now->second.slabs[si].ptr;
                const uint64_t snbytes = git_now->second.slabs[si].nbytes;
                lk.unlock();
                uint32_t act_crc = 0u;
                const bool ran_s = slab_fn(dev_id, sname, sptr, snbytes, act_crc);
                lk.lock();
                if (!ran_s) continue;
                ++out.slabs_checked;
                out.bytes_verified += snbytes;

                // Race guard: if a LoRA swap bumped epoch mid-sweep, abort cleanly without false positive.
                if (lora_epoch_.load(std::memory_order_acquire) != epoch_before) {
                    out.aborted_epoch_race = true;
                    out.clean = true;
                    return out;
                }

                git_now = impl_->gpus.find(dev_id);
                if (git_now == impl_->gpus.end() || si >= git_now->second.slabs.size()) break;
                SlabRecord& s = git_now->second.slabs[si];
                if (!s.has_expected || s.needs_epoch_rebaseline) {
                    s.expected_crc32 = act_crc;
                    s.has_expected = true;
                    s.needs_epoch_rebaseline = false;
                    s.expected_epoch = epoch_before;
                    if (s.lora_mutable) s.scale_crcs[skey_before] = act_crc;
                    continue;
                }
                if (act_crc != s.expected_crc32 && !fault_found) {
                    fault_found = true;
                    fault.detection_layer = "layer1_crc32_slab";
                    fault.gpu_device = dev_id;
                    fault.pci_bdf = git_now->second.pci_bdf;
                    fault.slab_name = s.name;
                    fault.slab_bytes = s.nbytes;
                    fault.expected_crc32 = s.expected_crc32;
                    fault.actual_crc32 = act_crc;
                    fault.xor_diff_mask = s.expected_crc32 ^ act_crc;
                }
            }
        } else if (ctx2.gpu_resources_ready && !ctx2.slabs.empty()) {
            GpuCanaryContext& ctx_gpu = ctx2;
            if (impl_->rebuild_slab_plan_locked(ctx_gpu) && !ctx_gpu.host_works.empty()) {
                const strata::core::OnDevice on(ctx_gpu.device);
                if (cuda::vram_crc32_slabs_batch_agx(ctx_gpu.d_works, static_cast<int>(ctx_gpu.host_works.size()),
                                                     ctx_gpu.d_tables, ctx_gpu.m_slab_partials, ctx_gpu.stream) &&
                    cudaStreamSynchronize(ctx_gpu.stream) == cudaSuccess) {
                    if (lora_epoch_.load(std::memory_order_acquire) != epoch_before) {
                        out.aborted_epoch_race = true;
                        out.clean = true;
                        return out;
                    }
                    for (auto& s : ctx_gpu.slabs) {
                        if (s.work_slot_count == 0u) continue;
                        ++out.slabs_checked;
                        out.bytes_verified += s.nbytes;
                        const uint32_t act_crc = Impl::fold_slab_partials(s, ctx_gpu.h_slab_partials);
                        if (!s.has_expected || s.needs_epoch_rebaseline) {
                            s.expected_crc32 = act_crc;
                            s.has_expected = true;
                            s.needs_epoch_rebaseline = false;
                            s.expected_epoch = epoch_before;
                            if (s.lora_mutable) s.scale_crcs[skey_before] = act_crc;
                            continue;
                        }
                        if (act_crc != s.expected_crc32 && !fault_found) {
                            fault_found = true;
                            fault.detection_layer = "layer1_crc32_slab";
                            fault.gpu_device = ctx_gpu.device;
                            fault.pci_bdf = ctx_gpu.pci_bdf;
                            fault.slab_name = s.name;
                            fault.slab_bytes = s.nbytes;
                            fault.expected_crc32 = s.expected_crc32;
                            fault.actual_crc32 = act_crc;
                            fault.xor_diff_mask = s.expected_crc32 ^ act_crc;
                        }
                    }
                } else {
                    (void) cudaGetLastError();
                }
            }
        }
    }

    // Final epoch check before declaring a fault.
    if (lora_epoch_.load(std::memory_order_acquire) != epoch_before) {
        out.aborted_epoch_race = true;
        out.clean = true;
        return out;
    }

    impl_->last_sweep_tp = std::chrono::steady_clock::now();
    impl_->has_swept_once = true;
    out.elapsed_ms = std::chrono::duration<double, std::milli>(impl_->last_sweep_tp - t0).count();
    sweeps_completed_.fetch_add(1ull, std::memory_order_relaxed);

    if (fault_found) {
        out.clean = false;
        out.first_fault = fault;
        faults_detected_.fetch_add(1ull, std::memory_order_relaxed);
        std::string werr;
        out.report_path = impl_->report_path;
        out.report_written = write_vram_corruption_report_atomic(impl_->report_path, fault, werr);
        std::fprintf(stderr,
                     "CRITICAL strata-agx vram-canary: SILENT BITFLIP DETECTED [%s] GPU%d (%s) slab=%s "
                     "expected_crc=%s actual_crc=%s xor_diff=%s report=%s (%s)\n",
                     fault.detection_layer.c_str(), fault.gpu_device, fault.pci_bdf.c_str(),
                     fault.slab_name.c_str(), hex_u32(fault.expected_crc32).c_str(),
                     hex_u32(fault.actual_crc32).c_str(), hex_u32(fault.xor_diff_mask).c_str(),
                     impl_->report_path.c_str(), out.report_written ? "written" : werr.c_str());
        std::fflush(stderr);
    }

    return out;
}

VramStageNonFiniteEvent VramIntegrityCanary::pinpoint_nonfinite_stage(int fallback_stage_idx, int fallback_device,
                                                                      int64_t fallback_lb, int64_t fallback_le,
                                                                      int nf_row, int64_t token_pos) {
    VramStageNonFiniteEvent ev{};
    if (!enabled()) return ev;

    std::lock_guard<std::mutex> lk(impl_->mu);
    // Walk pipeline stages in ascending layer_begin order (rank 0 -> 1 -> 2 -> 3) so the EARLIEST originating GPU wins.
    int rank_idx = 0;
    for (const auto& kv : impl_->stage_nf) {
        const StageNfRecord& sr = kv.second;
        const int eff_stage_idx = (sr.stage_idx >= 0) ? sr.stage_idx : rank_idx;
        ++rank_idx;
        if (sr.h_blocks == nullptr) continue;
        uint32_t total_nan = 0u;
        uint32_t total_inf = 0u;
        uint32_t min_idx = 0xFFFFFFFFu;
        for (uint32_t b = 0; b < kVramStageNfBlocks; ++b) {
            const uint32_t f = sr.h_blocks[b].counts_and_flags;
            if (f == 0u) continue;
            const uint32_t nc = (f >> 2) & 0x7FFFu;
            const uint32_t ic = (f >> 17) & 0x7FFFu;
            total_nan += (nc > 0u) ? nc : ((f & 1u) ? 1u : 0u);
            total_inf += (ic > 0u) ? ic : ((f & 2u) ? 1u : 0u);
            if (sr.h_blocks[b].first_bad_idx < min_idx) min_idx = sr.h_blocks[b].first_bad_idx;
        }
        if (total_nan > 0u || total_inf > 0u) {
            ev.valid = true;
            ev.stage_idx = eff_stage_idx;
            ev.device = sr.device;
            ev.layer_begin = sr.layer_begin;
            ev.layer_end = sr.layer_end;
            ev.pci_bdf = sr.pci_bdf;
            ev.nan_count = total_nan;
            ev.inf_count = total_inf;
            ev.first_bad_idx = min_idx;
            ev.nf_row = nf_row;
            ev.token_pos = token_pos;
            break;
        }
    }

    // If all earlier stage hidden states were finite, pinpoint the fallback/final stage (LM head).
    if (!ev.valid) {
        ev.valid = true;
        ev.stage_idx = (fallback_stage_idx >= 0) ? fallback_stage_idx : rank_idx;
        ev.device = fallback_device;
        ev.layer_begin = fallback_lb;
        ev.layer_end = fallback_le;
        auto git = impl_->gpus.find(fallback_device);
        ev.pci_bdf = (git != impl_->gpus.end()) ? git->second.pci_bdf : query_cuda_pci_bdf(fallback_device);
        ev.nan_count = 1u;
        ev.inf_count = 0u;
        ev.first_bad_idx = 0u;
        ev.nf_row = nf_row;
        ev.token_pos = token_pos;
    }

    impl_->pending_nf_event = ev;
    pending_nf_.store(true, std::memory_order_release);
    std::fprintf(stderr,
                 "strata-agx vram-canary: Layer-2 NaN/Inf pinpointed to stage=%d GPU%d (%s) layers=[%lld,%lld) "
                 "nan=%u inf=%u first_idx=%u pos=%lld — scheduling 1-token golden self-check\n",
                 ev.stage_idx, ev.device, ev.pci_bdf.c_str(),
                 static_cast<long long>(ev.layer_begin), static_cast<long long>(ev.layer_end),
                 ev.nan_count, ev.inf_count, ev.first_bad_idx, static_cast<long long>(ev.token_pos));
    std::fflush(stderr);
    return ev;
}

void VramIntegrityCanary::register_golden_runner(GoldenSelfCheckRunner runner, bool capture_baseline_now) {
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->golden_runner = std::move(runner);
        impl_->golden_baseline_valid = false;
        impl_->golden_expected_token = -1;
    }
    if (!enabled() || !capture_baseline_now) return;

    GoldenSelfCheckRunner fn;
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        fn = impl_->golden_runner;
    }
    if (!fn) return;

    int32_t tok = -1;
    bool nf = false;
    std::string gerr;
    if (fn(tok, nf, gerr) && !nf && tok >= 0) {
        std::lock_guard<std::mutex> lk(impl_->mu);
        impl_->golden_baseline_valid = true;
        impl_->golden_expected_token = tok;
        std::fprintf(stderr, "strata-agx vram-canary: Layer-2 1-token golden baseline captured (token_id=%d)\n", tok);
    } else {
        std::fprintf(stderr, "strata-agx vram-canary: Layer-2 golden baseline skipped (%s)\n",
                     gerr.empty() ? "nonfinite_or_unavailable" : gerr.c_str());
    }
}

VramNonFiniteConfirmResult VramIntegrityCanary::confirm_pending_nonfinite() {
    VramNonFiniteConfirmResult res{};
    if (!pending_nf_.exchange(false, std::memory_order_acq_rel)) {
        res.classification = "none";
        return res;
    }
    res.had_pending = true;

    GoldenSelfCheckRunner fn;
    bool has_baseline = false;
    int32_t exp_tok = -1;
    std::string rpath;
    {
        std::lock_guard<std::mutex> lk(impl_->mu);
        res.event = impl_->pending_nf_event;
        fn = impl_->golden_runner;
        has_baseline = impl_->golden_baseline_valid;
        exp_tok = impl_->golden_expected_token;
        rpath = impl_->report_path;
    }

    // Step 1: Immediate Layer-1 CRC32 + Canary-Page sweep across all GPUs.
    res.layer1_sweep = run_quiescent_sweep(true);

    // Step 2: 1-token deterministic golden self-check separating prompt pathology from real VRAM corruption.
    res.golden.expected_token = exp_tok;
    if (fn) {
        int32_t act_tok = -1;
        bool nf = false;
        std::string gerr;
        const bool ran_ok = fn(act_tok, nf, gerr);
        res.golden.nonfinite = nf;
        res.golden.actual_token = act_tok;
        res.golden.error = gerr;
        if (!ran_ok && !nf) {
            // Inconclusive / deferred (e.g. KV-pool OOM before inference ran): do not false-alarm
            // as confirmed VRAM corruption; fall back strictly to Layer-1 CRC/canary verdict.
            res.golden.executed = false;
            res.golden.passed = res.layer1_sweep.clean;
        } else {
            res.golden.executed = true;
            res.golden.passed = (ran_ok && !nf && (!has_baseline || act_tok == exp_tok));
        }
    } else {
        // Without a golden runner, fall back strictly to Layer-1 CRC verdict so we never false-alarm.
        res.golden.executed = false;
        res.golden.passed = res.layer1_sweep.clean;
    }

    const bool layer1_fault = !res.layer1_sweep.clean;
    const bool golden_fault = res.golden.executed && !res.golden.passed;

    if (!layer1_fault && !golden_fault) {
        res.classified_prompt_pathology = true;
        res.confirmed_corruption = false;
        res.classification = "prompt_pathology";
        prompt_pathologies_filtered_.fetch_add(1ull, std::memory_order_relaxed);
        std::fprintf(stderr,
                     "strata-agx vram-canary: Layer-2 NaN/Inf at stage=%d GPU%d (%s) classified as PROMPT_PATHOLOGY "
                     "(1-tok golden PASS tok=%d, Layer-1 CRC32 & canary pages intact; no corruption report written)\n",
                     res.event.stage_idx, res.event.device, res.event.pci_bdf.c_str(), res.golden.actual_token);
        std::fflush(stderr);
        return res;
    }

    // Real VRAM / silicon corruption CONFIRMED. Write atomic JSON report with combined Layer-2 + Layer-1 evidence.
    res.confirmed_corruption = true;
    res.classification = "confirmed_vram_corruption";
    VramCorruptionReport rep = layer1_fault ? res.layer1_sweep.first_fault : VramCorruptionReport{};
    rep.detection_layer = layer1_fault ? "layer2_nan_pinpoint+layer1_crc" : "layer2_nan_pinpoint";
    if (!layer1_fault) {
        rep.gpu_device = res.event.device;
        rep.pci_bdf = res.event.pci_bdf;
        rep.slab_name = "stage_" + std::to_string(res.event.stage_idx) + "_layers_" +
                        std::to_string(res.event.layer_begin) + "_" + std::to_string(res.event.layer_end);
        rep.lora_epoch = lora_epoch_.load(std::memory_order_acquire);
        rep.lora_scale = active_lora_scale_.load(std::memory_order_acquire);
    }
    rep.stage_nf_triggered = true;
    rep.stage_idx = res.event.stage_idx;
    rep.layer_begin = res.event.layer_begin;
    rep.layer_end = res.event.layer_end;
    rep.nan_count = res.event.nan_count;
    rep.inf_count = res.event.inf_count;
    rep.nf_first_bad_idx = res.event.first_bad_idx;
    rep.token_pos = res.event.token_pos;
    rep.golden_check_passed = res.golden.passed;
    rep.golden_expected_token = res.golden.expected_token;
    rep.golden_actual_token = res.golden.actual_token;

    if (!layer1_fault) {
        faults_detected_.fetch_add(1ull, std::memory_order_relaxed);
    }
    std::string werr;
    res.report_written = write_vram_corruption_report_atomic(rpath, rep, werr);
    std::fprintf(stderr,
                 "CRITICAL strata-agx vram-canary: CONFIRMED VRAM CORRUPTION [%s] stage=%d GPU%d (%s) "
                 "layers=[%lld,%lld) golden_pass=%d (exp=%d act=%d nf=%d) report=%s (%s)\n",
                 rep.detection_layer.c_str(), rep.stage_idx, rep.gpu_device, rep.pci_bdf.c_str(),
                 static_cast<long long>(rep.layer_begin), static_cast<long long>(rep.layer_end),
                 rep.golden_check_passed ? 1 : 0, rep.golden_expected_token, rep.golden_actual_token,
                 res.golden.nonfinite ? 1 : 0, rpath.c_str(), res.report_written ? "written" : werr.c_str());
    std::fflush(stderr);
    return res;
}

void VramIntegrityCanary::shutdown() noexcept {
    pending_nf_.store(false, std::memory_order_release);
    if (!impl_) return;
    std::lock_guard<std::mutex> lk(impl_->mu);
    for (auto& kv : impl_->gpus) {
        kv.second.free_gpu();
    }
    impl_->gpus.clear();
    impl_->stage_nf.clear();
    impl_->pending_lora_crcs.clear();
    impl_->golden_runner = nullptr;
    impl_->golden_baseline_valid = false;
    impl_->golden_expected_token = -1;
    impl_->has_swept_once = false;
}

// =================================================================================================
// Thin Engine Seam Functions (invoked from generate.cpp via STRATA_AGX_HOOK)
// =================================================================================================

void vram_canary_register_golden_runner_agx(GoldenSelfCheckRunner runner) {
    auto& canary = VramIntegrityCanary::instance();
    if (!canary.enabled()) return;
    canary.register_golden_runner(std::move(runner), true);
}

void vram_canary_confirm_pending_nonfinite_agx() noexcept {
    auto& canary = VramIntegrityCanary::instance();
    if (!canary.enabled() || !canary.has_pending_nonfinite()) return;
    try {
        (void) canary.confirm_pending_nonfinite();
    } catch (...) {
    }
}

void vram_canary_shutdown_agx() noexcept {
    VramIntegrityCanary::instance().shutdown();
}

}  // namespace strata::agx
