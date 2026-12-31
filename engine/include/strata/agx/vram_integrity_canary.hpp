#pragma once
// include/strata/agx/vram_integrity_canary.hpp - 3-Layer Non-ECC VRAM Integrity Guard (Layers 1 & 2).
//
// Consumer GPUs without hardware ECC can experience silent single-bit GDDR6X flips without raising
// any CUDA Xid. This opt-in sidecar (STRATA_VRAM_INTEGRITY_CANARY=1, default 0) provides:
//   Layer 1: Quiescent (< 0.4 ms) vectorized uint4 warp-reduced GPU IEEE-CRC32 verifier over
//            immutable GPU-resident dense/LoRA weight slabs (epoch-aware across LoRA 0.0 <-> 0.5
//            swaps) plus a 4 MiB walking-bit / checkerboard / March canary page per GPU.
//            Runs strictly when quiescently idle (0 active decode slots, zero CUDA Graph contention).
//   Layer 2: Fast GPU NaN/Inf reduction across pipeline stages (ranks 0..3) pinpointing exact
//            originating GPU rank, layer range [lb, le), and PCI BDF, followed by a 1-token
//            deterministic golden self-check hook separating prompt pathology from real VRAM faults.
//
// Zero <cuda_runtime.h> header dependencies so pure C++ host code and offline CPU tests compile cleanly.

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::core {
class WeightTable;
}  // namespace strata::core

namespace strata::agx {

inline constexpr size_t   kVramCanaryPageBytes     = 4ull * 1024ull * 1024ull;  // 4 MiB per GPU
inline constexpr uint32_t kVramCanaryPageWords     = static_cast<uint32_t>(kVramCanaryPageBytes / sizeof(uint32_t));
inline constexpr uint32_t kVramCrcTileBytes        = 4096u;                     // 256 threads * 16 B (uint4)
inline constexpr uint32_t kVramStageNfBlocks       = 16u;                       // 16 mapped reduction blocks/stage
inline constexpr int      kVramCanaryDefaultIntS   = 90;                        // default 90s quiescent interval
inline constexpr char     kVramDefaultReportPath[] = "/run/strata-vram-corruption.json";

// =================================================================================================
// Shared POD structures (host <-> CUDA sidecar, strictly standard-layout & trivially copyable)
// =================================================================================================

/// Precomputed IEEE 802.3 CRC-32 tables uploaded once per GPU (6 KiB total; loaded into SMEM per CTA).
struct alignas(16) VramCrc32Tables {
    uint32_t crc_tab[256];      // Reflected IEEE 0xEDB88320 byte lookup table (1 KiB)
    uint32_t m4080[4][256];     // GF(2) byte-sliced matrix for advancing raw CRC by 4080 zero bytes (4 KiB)
    uint32_t pow_mat[8][32];    // GF(2) 32x32 matrices for 16, 32, 64, 128, 256, 512, 1024, 2048 bytes (1 KiB)
};

/// One CTA work item in a single batched multi-slab CRC32 launch.
struct alignas(16) VramCtaSlabWork {
    const uint8_t* ptr;         // Base pointer (16B-aligned tile start for mode 0; raw byte start for mode 1)
    uint64_t       len_or_t0;   // Mode 0: tile_begin (in 4096B tiles); Mode 1: byte length (0..4095)
    uint64_t       tile_end;    // Mode 0: tile_end > tile_begin; Mode 1: 0
    uint32_t       slot_idx;    // Output index in partials[] array
    uint32_t       mode;        // 0 = vectorized uint4 tile range, 1 = scalar head/tail bytes
};

/// Result of a GPU 4 MiB walking-bit / checkerboard / March canary page scan (mapped pinned host memory).
struct alignas(16) VramCanaryPageCheck {
    uint32_t corrupt_words;        // Number of corrupted 32-bit words (0 = clean)
    uint32_t word_xor_diff_mask;   // Bitwise OR of (actual ^ expected) across all corrupted words
    uint32_t first_bad_word_idx;   // Lowest 32-bit word index with mismatch (0xFFFFFFFF if clean)
    uint32_t expected_word;        // Expected 32-bit word at first_bad_word_idx
    uint32_t actual_word;          // Actual 32-bit word read at first_bad_word_idx
    uint32_t _pad[3];
};

/// Per-block Layer-2 stage non-finite reduction output (16 blocks = 128 B per stage, unconditionally written).
struct alignas(8) VramStageNfBlockOut {
    uint32_t counts_and_flags;  // bit 0: has_nan, bit 1: has_inf, bits 2..16: nan_cnt (sat), bits 17..31: inf_cnt (sat)
    uint32_t first_bad_idx;     // 0xFFFFFFFFu when all elements in block slice are finite
};

// =================================================================================================
// Pure-C++ IEEE 802.3 CRC-32, GF(2) Matrix Combine & 4-Zone Canary Pattern Math
// =================================================================================================

/// Deterministic 4-zone walking-bit / checkerboard / March pattern for the 4 MiB canary page.
/// Identical math executes on host (golden CRC & offline tests) and GPU (init & verify kernels).
inline uint32_t vram_canary_pattern_word_host(uint32_t word_idx, uint32_t total_words, uint32_t seed_salt) noexcept {
    const uint32_t q = total_words >> 2;
    const uint32_t zone = (q > 0u) ? (word_idx / q) : 0u;
    if (zone == 0u) {
        return ((word_idx & 1u) == 0u) ? 0xAA55AA55u : 0x55AA55AAu;
    }
    if (zone == 1u) {
        return ((word_idx & 1u) == 0u) ? 0x55AA55AAu : 0xAA55AA55u;
    }
    if (zone == 2u) {
        const uint32_t bit = 1u << ((word_idx >> 1) & 31u);
        return ((word_idx & 1u) == 0u) ? bit : ~bit;
    }
    const uint32_t mix = (0xA5A55A5Au ^ (word_idx * 0x9E3779B9u) ^ seed_salt);
    const uint32_t rot = word_idx & 31u;
    return (rot == 0u) ? mix : ((mix << rot) | (mix >> (32u - rot)));
}

/// Build the exact IEEE 802.3 CRC-32 byte table, 4080-byte GF(2) jump table, and warp-combine matrices.
void vram_crc32_build_tables(VramCrc32Tables& out) noexcept;

/// Standard IEEE 802.3 CRC-32 (`0xEDB88320`, init `0xFFFFFFFF`, final XOR `0xFFFFFFFF`, matches zlib.crc32).
uint32_t vram_crc32_ieee_cpu(const void* data, size_t len) noexcept;

/// Raw (un-inverted, init=0) IEEE-CRC32 update over a contiguous byte slice.
uint32_t vram_crc32_raw_update_cpu(uint32_t raw_crc, const void* data, size_t len) noexcept;

/// Exact GF(2) combine of two raw (init=0) CRCs: returns raw_crc(M1 || M2) given raw_crc(M1), raw_crc(M2), len(M2).
uint32_t vram_crc32_combine_raw_cpu(uint32_t raw_crc1, uint32_t raw_crc2, uint64_t len2) noexcept;

/// Convert raw_crc(0, M) of a total length `total_len` into standard IEEE 802.3 CRC-32 (init ~0, final XOR ~0).
uint32_t vram_crc32_finalize_raw_cpu(uint32_t raw_crc, uint64_t total_len) noexcept;

/// Exact CPU simulation of the GPU uint4 tiled + warp-reduced CRC-32 algorithm (for offline bit-exact verification).
uint32_t vram_crc32_gpu_algo_ref_cpu(const void* data, size_t len, const VramCrc32Tables& tables) noexcept;

/// Analytical host computation of the expected IEEE-CRC32 for a 4-zone canary page (0 GPU readback needed).
uint32_t vram_canary_page_expected_crc32_cpu(uint32_t total_words, uint32_t seed_salt) noexcept;

// =================================================================================================
// Reports, Events & Callbacks
// =================================================================================================

struct VramStageNonFiniteEvent {
    bool     valid = false;
    int      stage_idx = -1;
    int      device = -1;
    int64_t  layer_begin = 0;
    int64_t  layer_end = 0;
    std::string pci_bdf;
    uint32_t nan_count = 0;
    uint32_t inf_count = 0;
    uint32_t first_bad_idx = 0xFFFFFFFFu;
    int      nf_row = -1;
    int64_t  token_pos = -1;
};

struct VramGoldenCheckResult {
    bool        executed = false;
    bool        passed = false;
    bool        nonfinite = false;
    int32_t     expected_token = -1;
    int32_t     actual_token = -1;
    std::string error;
};

struct VramCorruptionReport {
    std::string detection_layer;    // "layer1_crc32_slab" | "layer1_canary_page" | "layer2_nan_pinpoint" | "layer3_idle_golden_canary"
    int         gpu_device = -1;
    std::string pci_bdf;
    std::string slab_name;
    uint64_t    slab_bytes = 0;
    uint64_t    lora_epoch = 0;
    float       lora_scale = 0.0f;
    uint32_t    expected_crc32 = 0;
    uint32_t    actual_crc32 = 0;
    uint32_t    xor_diff_mask = 0;

    // Layer 1 canary page details (non-zero when canary page tripped)
    uint32_t    canary_corrupt_words = 0;
    uint32_t    canary_first_bad_word_idx = 0;
    uint32_t    canary_expected_word = 0;
    uint32_t    canary_actual_word = 0;
    uint32_t    canary_word_xor_diff_mask = 0;

    // Layer 2 non-finite stage pinpointer details
    bool        stage_nf_triggered = false;
    int         stage_idx = -1;
    int64_t     layer_begin = 0;
    int64_t     layer_end = 0;
    uint32_t    nan_count = 0;
    uint32_t    inf_count = 0;
    uint32_t    nf_first_bad_idx = 0;
    int64_t     token_pos = -1;
    bool        golden_check_passed = true;
    int32_t     golden_expected_token = -1;
    int32_t     golden_actual_token = -1;

    // Layer 3 idle golden canary details
    bool        idle_golden_triggered = false;
    std::string expected_sha256;
    std::string actual_sha256;
    int         idle_max_tokens = 16;
    int         idle_seed = 42;
    int64_t     idle_char_offset = -1;
};

struct VramCanarySweepSummary {
    bool        ran = false;
    bool        clean = true;
    bool        aborted_epoch_race = false;
    uint64_t    epoch_checked = 0;
    size_t      gpus_checked = 0;
    size_t      slabs_checked = 0;
    uint64_t    bytes_verified = 0;
    double      elapsed_ms = 0.0;
    bool        report_written = false;
    std::string report_path;
    VramCorruptionReport first_fault;
};

struct VramNonFiniteConfirmResult {
    bool        had_pending = false;
    bool        confirmed_corruption = false;
    bool        classified_prompt_pathology = false;
    bool        report_written = false;
    std::string classification;  // "none" | "prompt_pathology" | "confirmed_vram_corruption"
    VramStageNonFiniteEvent event;
    VramGoldenCheckResult   golden;
    VramCanarySweepSummary  layer1_sweep;
};

/// Serialize a corruption report to canonical JSON string (schema_version=1).
std::string format_vram_corruption_report_json(const VramCorruptionReport& r);

/// Atomically write `/run/strata-vram-corruption.json` (temp file in same dir + fsync + rename).
bool write_vram_corruption_report_atomic(const std::string& path, const VramCorruptionReport& report, std::string& err);

/// Normalize PCI BDF string to lowercase (e.g. "0000:01:00.0").
std::string normalize_pci_bdf(const std::string& raw);

// =================================================================================================
// VramIntegrityCanary Coordinator (Singleton for engine + Directly Instantiable for CPU unit tests)
// =================================================================================================

/// Callback executing a 1-token deterministic greedy check on a clean session.
/// Returns true if execution succeeded; populates `tok_out` and `nf_out` (true if logits non-finite).
using GoldenSelfCheckRunner = std::function<bool(int32_t& tok_out, bool& nf_out, std::string& err)>;

/// Optional offline sweep provider for unit tests (returns actual CRC32 for a slab / canary page).
using OfflineSlabCrcProvider = std::function<bool(int device, const std::string& slab_name, const void* ptr,
                                                  uint64_t nbytes, uint32_t& actual_crc_out)>;
using OfflineCanaryCheckProvider = std::function<bool(int device, uint32_t& actual_crc_out,
                                                      VramCanaryPageCheck& page_check_out)>;

class VramIntegrityCanary {
public:
    VramIntegrityCanary();
    ~VramIntegrityCanary();

    VramIntegrityCanary(const VramIntegrityCanary&) = delete;
    VramIntegrityCanary& operator=(const VramIntegrityCanary&) = delete;

    static VramIntegrityCanary& instance();

    // Configuration (defaults: disabled=0, interval=90s, report=/run/strata-vram-corruption.json)
    void reload_env() noexcept;
    bool enabled() const noexcept { return enabled_.load(std::memory_order_acquire); }
    int  interval_s() const noexcept { return interval_s_.load(std::memory_order_acquire); }
    std::string report_path() const;
    uint64_t lora_epoch() const noexcept { return lora_epoch_.load(std::memory_order_acquire); }
    float    active_lora_scale() const noexcept { return active_lora_scale_.load(std::memory_order_acquire); }

    // Test-only overrides (zero global state bleed)
    void set_enabled_for_tests(bool on) noexcept;
    void set_interval_s_for_tests(int sec) noexcept;
    void set_report_path_for_tests(const std::string& path);
    void set_offline_providers_for_tests(OfflineSlabCrcProvider slab_fn, OfflineCanaryCheckProvider canary_fn);

    /// Register a pipeline stage GPU, allocate its 4 MiB canary page (when CUDA active), and enroll
    /// immutable dense weight slabs from `wt`. Safe no-op when `enabled() == false`.
    bool register_stage(int stage_idx, int device, int64_t lb, int64_t le,
                        const strata::core::WeightTable* wt, const std::string& pci_bdf_override = "");

    /// Register an individual weight slab (for runtime or offline CPU unit tests).
    bool register_slab(int device, const std::string& slab_name, const void* dev_ptr, uint64_t nbytes,
                       bool lora_mutable, bool has_expected_crc, uint32_t expected_crc32,
                       const std::string& pci_bdf_override = "");

    /// Register boot-time host-verified expected CRC32s for a LoRA-swappable weight slab (base=0.0 & merged=default).
    void register_lora_slab_crcs(int device, const void* dev_ptr, uint64_t nbytes,
                                 const std::string& slab_name, uint32_t crc_base, uint32_t crc_merged,
                                 float default_scale);

    /// Epoch-aware LoRA weight swap notification (`0.0 <-> default_scale` or custom scale).
    /// Atomically updates expected CRC32 for LoRA-mutable slabs and bumps `lora_epoch` so no
    /// false positives occur across swaps while still catching bitflips during/after swaps.
    void on_lora_scale_swapped(float new_scale, float default_scale) noexcept;

    /// Register mapped Layer-2 non-finite block buffer for a pipeline stage (`rank 0..3`).
    void register_stage_nf_buffer(int stage_idx, int device, int64_t lb, int64_t le,
                                  const std::string& pci_bdf, const VramStageNfBlockOut* h_blocks);

    /// Unregister stage resources for `device` (called from Verifier destroy).
    void unregister_stage_device(int device) noexcept;

    /// Compute milliseconds remaining until next periodic quiescent sweep (0 if due now or Layer-2 pending).
    int64_t ms_until_next_sweep() const noexcept;

    /// Execute Layer-1 quiescent GPU IEEE-CRC32 weight + 4 MiB canary-page verification sweep.
    /// Must only be called when 0 active decode slots are running (zero CUDA Graph contention).
    VramCanarySweepSummary run_quiescent_sweep(bool force = false);

    /// Layer-2: inspect stage non-finite buffers in rank order (`0..3`) to pinpoint earliest originating GPU/stage.
    VramStageNonFiniteEvent pinpoint_nonfinite_stage(int fallback_stage_idx, int fallback_device,
                                                     int64_t fallback_lb, int64_t fallback_le,
                                                     int nf_row, int64_t token_pos);

    /// Register 1-token deterministic golden self-check runner and capture boot baseline.
    void register_golden_runner(GoldenSelfCheckRunner runner, bool capture_baseline_now = true);

    /// True if a Layer-2 non-finite event awaits quiescent golden confirmation.
    bool has_pending_nonfinite() const noexcept { return pending_nf_.load(std::memory_order_acquire); }

    /// Run Layer-2 confirmation (Layer-1 CRC sweep + 1-token golden check) to separate prompt pathology
    /// from confirmed VRAM corruption before writing `/run/strata-vram-corruption.json`.
    VramNonFiniteConfirmResult confirm_pending_nonfinite();

    /// Telemetry counters for diagnostics & tests.
    uint64_t sweeps_completed() const noexcept { return sweeps_completed_.load(std::memory_order_acquire); }
    uint64_t faults_detected() const noexcept { return faults_detected_.load(std::memory_order_acquire); }
    uint64_t prompt_pathologies_filtered() const noexcept {
        return prompt_pathologies_filtered_.load(std::memory_order_acquire);
    }

    /// Release all GPU allocations & reset state (called cleanly on QUIT / shutdown).
    void shutdown() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    std::atomic<bool>     enabled_{false};
    std::atomic<int>      interval_s_{kVramCanaryDefaultIntS};
    std::atomic<uint64_t> lora_epoch_{1ull};
    std::atomic<float>    active_lora_scale_{0.0f};
    std::atomic<bool>     pending_nf_{false};
    std::atomic<uint64_t> sweeps_completed_{0ull};
    std::atomic<uint64_t> faults_detected_{0ull};
    std::atomic<uint64_t> prompt_pathologies_filtered_{0ull};
};

// =================================================================================================
// Thin Idle Wait & Engine Seam Helpers (used by <= 1-5 line hooks in generate.cpp / verify.cpp)
// =================================================================================================

/// Quiescent idle wait wrapper around `in_cv.wait` in `generate.cpp::next_line`.
/// Returns false immediately when `STRATA_VRAM_INTEGRITY_CANARY=0` (upstream-identical no-op).
/// When enabled, sleeps until either a request arrives (`ready()`) or the quiescent interval fires,
/// runs the `< 0.4 ms` sweep with the mutex unlocked, and returns true to continue waiting if still idle.
template <typename Lock, typename CondVar, typename ReadyPred>
inline bool vram_canary_idle_wait_agx(Lock& lk, CondVar& cv, ReadyPred&& ready) {
    auto& canary = VramIntegrityCanary::instance();
    if (!canary.enabled()) return false;
    if (ready()) return false;
    const int64_t wait_ms = canary.ms_until_next_sweep();
    if (wait_ms > 0) {
        if (cv.wait_for(lk, std::chrono::milliseconds(wait_ms), ready)) {
            return false;
        }
    }
    if (ready()) return false;
    lk.unlock();
    if (canary.has_pending_nonfinite()) {
        (void) canary.confirm_pending_nonfinite();
    } else {
        (void) canary.run_quiescent_sweep(false);
    }
    lk.lock();
    return !ready();
}

void vram_canary_register_golden_runner_agx(GoldenSelfCheckRunner runner);
void vram_canary_confirm_pending_nonfinite_agx() noexcept;
void vram_canary_shutdown_agx() noexcept;

}  // namespace strata::agx
