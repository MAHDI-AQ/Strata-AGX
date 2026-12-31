#pragma once
// include/strata/agx/vision_shm_ipc.hpp - POSIX shared-memory ring (`shm_open`/`mmap` or Linux
// `memfd`) and optional same-GPU `cudaIpcMemHandle_t` transport for FP32 `strata-vision -> strata-host`
// embedding transfer (`STRATA_VISION_SHM_IPC=1`, `STRATA_VISION_CUDA_IPC=1`, default 0).
// Slot state transitions use lock-free atomics with CRC32/canary checks and dead-PID stale-slot GC;
// process-local IPC handle caches and lifecycle hooks are mutex-guarded.

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

#if !defined(_WIN32)
#include <cerrno>
#include <dirent.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/syscall.h>
#endif
#else
#define WIN32_LEAN_AND_MEAN
#include <intrin.h>
#endif

#if defined(STRATA_VIT_CUDA) || defined(STRATA_AGX_EXT)
#include <cuda_runtime.h>
#define STRATA_VISION_SHM_HAS_CUDA 1
#else
#define STRATA_VISION_SHM_HAS_CUDA 0
#endif

namespace strata::agx {

// =================================================================================================
// 1. Binary ABI Constants & POD Ring Layout (C++ <-> Python bit-exact contract)
// =================================================================================================

constexpr uint32_t kVisionShmRingMagic        = 0x53565231u;  // 'SVR1'
constexpr uint32_t kVisionShmSlotMagic        = 0x53565331u;  // 'SVS1'
constexpr int32_t  kVisionSve1Magic           = 0x31455653;   // 'SVE1'
constexpr uint32_t kVisionShmVersion          = 1u;
constexpr uint32_t kVisionShmRingHeaderBytes  = 4096u;
constexpr uint32_t kVisionShmSlotDescBytes    = 256u;
constexpr uint32_t kVisionShmPageBytes        = 4096u;
constexpr uint32_t kVisionShmSve1HeaderBytes  = 20u;
constexpr uint32_t kVisionShmPayloadSve1Off   = 44u;          // SVE1 header at [44..64)
constexpr uint32_t kVisionShmPayloadFloatOff  = 64u;          // 64-byte aligned float32[n][d]
constexpr uint32_t kVisionShmMaxSlots         = 128u;
constexpr uint32_t kVisionShmDefaultSlots     = 16u;
constexpr uint64_t kVisionShmDefaultSlotMiB   = 36ull;        // covers 1440p (28.125 MiB) + margin
constexpr uint64_t kVisionShmZeroDsSlotMiB    = 68ull;        // covers 4K zero-downscale (63.75 MiB)
constexpr uint64_t kVisionShmSampleStride     = (1ull << 20); // 1 MiB page-boundary canary stride
constexpr uint64_t kVisionShmSampleChunk      = 4096ull;      // 4 KiB per sampled window
constexpr uint64_t kVisionShmStaleWriteNs     = 30ull * 1000000000ull;
constexpr uint64_t kVisionShmStaleReadNs      = 60ull * 1000000000ull;

enum VisionShmRingFlags : uint32_t {
    kVisionRingFlagMemfd   = 1u << 0,
    kVisionRingFlagCudaIpc = 1u << 1,
    kVisionRingFlagFile    = 1u << 2,
};

enum VisionShmSlotState : uint32_t {
    kVisionSlotFree       = 0u,
    kVisionSlotWriting    = 1u,
    kVisionSlotReady      = 2u,
    kVisionSlotReclaiming = 3u,
};

enum VisionShmOwnerFlags : uint32_t {
    kVisionOwnerCachePinned     = 1u << 0,
    kVisionOwnerStreaming       = 1u << 1,  // Slot pre-announced in streaming streaming prefill; consumer awaits READY
    kVisionOwnerStreamAborted   = 1u << 2,  // Producer aborted streaming slot (error/cancel/mismatch); fail closed
    kVisionOwnerAmbiguousReader = 1u << 3,  // Multiple concurrent readers observed for this generation; skip PID-death reclaim
};

enum VisionShmSlotFlags : uint32_t {
    kVisionSlotFlagHasShmPayload = 1u << 0,
    kVisionSlotFlagHasCudaIpc    = 1u << 1,
    kVisionSlotFlagFullCrc32     = 1u << 2,
    kVisionSlotFlagCudaIpcOnly   = 1u << 3,
};

struct alignas(64) VisionShmRingHeader {
    uint32_t magic;                  // 0
    uint32_t version;                // 4
    uint32_t num_slots;              // 8
    uint32_t header_bytes;           // 12
    uint64_t slot_stride;            // 16
    uint64_t total_bytes;            // 24
    uint64_t data_offset;            // 32
    uint64_t ring_uuid;              // 40
    uint32_t owner_pid;              // 48
    uint32_t flags;                  // 52
    uint64_t created_ns;             // 56
    // --- Mutable / dynamic fields (excluded from immutable ring_hdr_crc32 over [0..64)) ---
    uint64_t alloc_cursor;           // 64 (atomic)
    char     consumer_pci_bus_id[16];// 72 (NUL-terminated Stage 0 GPU PCI bus ID, optional)
    uint32_t ring_hdr_crc32;         // 88 (IEEE CRC32 over bytes [0..64))
    uint32_t reserved0;              // 92
    uint8_t  pad[4000];              // 96..4095
};

struct alignas(64) VisionShmSlotDesc {
    // --- Cacheline 0 (bytes 0..63): Lock-free atomic control block ---
    uint32_t state;                  // 0  (atomic: VisionShmSlotState)
    uint32_t readers_active;         // 4  (atomic: C++ strata-host reader refcount ONLY)
    uint64_t generation;             // 8  (atomic: monotonic nonzero generation)
    uint32_t writer_pid;             // 16 (atomic)
    uint32_t owner_flags;            // 20 (owner-process bitmask: kVisionOwnerCachePinned)
    uint64_t updated_ns;             // 24 (atomic: CLOCK_MONOTONIC ns)
    uint32_t last_reader_pid;        // 32 (atomic)
    uint32_t slot_idx;               // 36
    uint32_t owner_leases;           // 40 (owner-process active request lease count)
    uint8_t  pad_cl0[20];            // 44..63

    // --- Cacheline 1 (bytes 64..127): Immutable-while-READY payload metadata & CRCs ---
    uint32_t slot_magic;             // 64 (kVisionShmSlotMagic)
    uint32_t slot_flags;             // 68 (VisionShmSlotFlags)
    int32_t  n_tokens;               // 72 (= nx * ny)
    int32_t  nx;                     // 76
    int32_t  ny;                     // 80
    int32_t  n_embd;                 // 84
    uint64_t payload_bytes;          // 88 (20 + n_tokens * n_embd * 4)
    uint32_t payload_sample_crc32;   // 96
    uint32_t header_crc32;           // 100
    uint64_t payload_offset;         // 104 (= data_offset + slot_idx * slot_stride)
    char     image_key_hex[16];      // 112 (optional 16-char hex digest prefix)

    // --- Cachelines 2-3 (bytes 128..255): Optional same-GPU CUDA IPC descriptor ---
    uint8_t  cuda_ipc_handle[64];    // 128 (raw 64-byte cudaIpcMemHandle_t)
    char     cuda_pci_bus_id[16];    // 192 (NUL-terminated producer GPU PCI bus ID)
    uint64_t cuda_byte_offset;       // 208
    uint64_t cuda_alloc_bytes;       // 216
    int32_t  cuda_device_ord;        // 224
    uint32_t cuda_ipc_pid;           // 228
    uint8_t  pad_cl3[24];            // 232..255
};

static_assert(sizeof(VisionShmRingHeader) == kVisionShmRingHeaderBytes, "VisionShmRingHeader must be 4096 bytes");
static_assert(offsetof(VisionShmRingHeader, alloc_cursor) == 64, "alloc_cursor offset mismatch");
static_assert(offsetof(VisionShmRingHeader, consumer_pci_bus_id) == 72, "consumer_pci_bus_id offset mismatch");
static_assert(offsetof(VisionShmRingHeader, ring_hdr_crc32) == 88, "ring_hdr_crc32 offset mismatch");

static_assert(sizeof(VisionShmSlotDesc) == kVisionShmSlotDescBytes, "VisionShmSlotDesc must be 256 bytes");
static_assert(offsetof(VisionShmSlotDesc, state) == 0, "state offset mismatch");
static_assert(offsetof(VisionShmSlotDesc, readers_active) == 4, "readers_active offset mismatch");
static_assert(offsetof(VisionShmSlotDesc, generation) == 8, "generation offset mismatch");
static_assert(offsetof(VisionShmSlotDesc, writer_pid) == 16, "writer_pid offset mismatch");
static_assert(offsetof(VisionShmSlotDesc, owner_flags) == 20, "owner_flags offset mismatch");
static_assert(offsetof(VisionShmSlotDesc, updated_ns) == 24, "updated_ns offset mismatch");
static_assert(offsetof(VisionShmSlotDesc, last_reader_pid) == 32, "last_reader_pid offset mismatch");
static_assert(offsetof(VisionShmSlotDesc, owner_leases) == 40, "owner_leases offset mismatch");
static_assert(offsetof(VisionShmSlotDesc, slot_magic) == 64, "slot_magic offset mismatch");
static_assert(offsetof(VisionShmSlotDesc, payload_bytes) == 88, "payload_bytes offset mismatch");
static_assert(offsetof(VisionShmSlotDesc, header_crc32) == 100, "header_crc32 offset mismatch");
static_assert(offsetof(VisionShmSlotDesc, cuda_ipc_handle) == 128, "cuda_ipc_handle offset mismatch");
static_assert(offsetof(VisionShmSlotDesc, cuda_pci_bus_id) == 192, "cuda_pci_bus_id offset mismatch");
static_assert(offsetof(VisionShmSlotDesc, cuda_ipc_pid) == 228, "cuda_ipc_pid offset mismatch");

// =================================================================================================
// 2. Environment Switches, Atomics, Monotonic Clock & Hardware Guards
// =================================================================================================

inline bool vision_shm_parse_truthy_env(const char* name) noexcept {
    const char* raw = std::getenv(name);
    if (raw == nullptr || raw[0] == '\0') return false;
    std::string s(raw);
    const size_t first = s.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return false;
    const size_t last = s.find_last_not_of(" \t\r\n");
    s = s.substr(first, last - first + 1);
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s == "1" || s == "true" || s == "on" || s == "yes";
}

inline bool vision_shm_ipc_enabled() noexcept {
    return vision_shm_parse_truthy_env("STRATA_VISION_SHM_IPC");
}

inline bool vision_cuda_ipc_enabled() noexcept {
    return vision_shm_parse_truthy_env("STRATA_VISION_CUDA_IPC");
}

inline bool vision_shm_full_crc_enabled() noexcept {
    return vision_shm_parse_truthy_env("STRATA_VISION_SHM_FULL_CRC");
}

inline bool vision_zero_copy_out_enabled() noexcept {
    return vision_shm_parse_truthy_env("STRATA_VISION_ZERO_COPY_OUT");
}

inline uint64_t vision_stream_wait_timeout_ms() noexcept {
    const char* raw = std::getenv("STRATA_VISION_STREAM_WAIT_MS");
    if (raw == nullptr || raw[0] == '\0') return 60000ull;
    const long v = std::atol(raw);
    return (v < 50) ? 50ull : ((v > 600000) ? 600000ull : static_cast<uint64_t>(v));
}

inline bool vision_cuda_ipc_wsl2_dxg_present(const char* dxg_path = "/dev/dxg") noexcept {
#if !defined(_WIN32)
    return dxg_path != nullptr && ::access(dxg_path, F_OK) == 0;
#else
    (void) dxg_path;
    return false;
#endif
}

/// Pure topology policy gate for same-GPU `cudaIpcMemHandle_t` fast path (fail-closed).
inline bool vision_cuda_ipc_same_gpu_allowed(bool cuda_ipc_opt_in,
                                             bool wsl2_dxg_present,
                                             std::string_view producer_pci_bus_id,
                                             std::string_view consumer_pci_bus_id) noexcept {
    if (!cuda_ipc_opt_in || wsl2_dxg_present) return false;
    if (producer_pci_bus_id.empty() || consumer_pci_bus_id.empty()) return false;
    if (producer_pci_bus_id.size() != consumer_pci_bus_id.size()) return false;
    for (size_t i = 0; i < producer_pci_bus_id.size(); ++i) {
        const unsigned char a = static_cast<unsigned char>(producer_pci_bus_id[i]);
        const unsigned char b = static_cast<unsigned char>(consumer_pci_bus_id[i]);
        if (std::tolower(a) != std::tolower(b)) return false;
    }
    return true;
}

inline uint64_t vision_shm_monotonic_ns() noexcept {
#if !defined(_WIN32)
    struct timespec ts {};
    if (::clock_gettime(CLOCK_MONOTONIC, &ts) == 0) {
        return static_cast<uint64_t>(ts.tv_sec) * 1000000000ull + static_cast<uint64_t>(ts.tv_nsec);
    }
#endif
    return 0ull;
}

inline uint32_t vision_shm_current_pid() noexcept {
#if !defined(_WIN32)
    return static_cast<uint32_t>(::getpid());
#else
    return 0u;
#endif
}

inline bool vision_shm_pid_alive(uint32_t pid) noexcept {
#if !defined(_WIN32)
    if (pid == 0u) return false;
    if (::kill(static_cast<pid_t>(pid), 0) == 0) return true;
    return errno == EPERM;
#else
    (void) pid;
    return false;
#endif
}

inline uint32_t vision_shm_atomic_load_u32(const uint32_t* p) noexcept {
#if defined(_MSC_VER)
    return static_cast<uint32_t>(_InterlockedOr(reinterpret_cast<volatile long*>(const_cast<uint32_t*>(p)), 0));
#else
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
#endif
}

inline void vision_shm_atomic_store_u32(uint32_t* p, uint32_t v) noexcept {
#if defined(_MSC_VER)
    _InterlockedExchange(reinterpret_cast<volatile long*>(p), static_cast<long>(v));
#else
    __atomic_store_n(p, v, __ATOMIC_RELEASE);
#endif
}

inline bool vision_shm_atomic_cas_u32(uint32_t* p, uint32_t& expected, uint32_t desired) noexcept {
#if defined(_MSC_VER)
    const uint32_t prev = static_cast<uint32_t>(
        _InterlockedCompareExchange(reinterpret_cast<volatile long*>(p), static_cast<long>(desired), static_cast<long>(expected)));
    if (prev == expected) return true;
    expected = prev;
    return false;
#else
    return __atomic_compare_exchange_n(p, &expected, desired, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
#endif
}

inline uint32_t vision_shm_atomic_fetch_add_u32(uint32_t* p, uint32_t delta) noexcept {
#if defined(_MSC_VER)
    return static_cast<uint32_t>(_InterlockedExchangeAdd(reinterpret_cast<volatile long*>(p), static_cast<long>(delta)));
#else
    return __atomic_fetch_add(p, delta, __ATOMIC_ACQ_REL);
#endif
}

inline uint32_t vision_shm_atomic_fetch_sub_u32(uint32_t* p, uint32_t delta) noexcept {
#if defined(_MSC_VER)
    return static_cast<uint32_t>(_InterlockedExchangeAdd(reinterpret_cast<volatile long*>(p), -static_cast<long>(delta)));
#else
    return __atomic_fetch_sub(p, delta, __ATOMIC_ACQ_REL);
#endif
}

inline uint32_t vision_shm_atomic_fetch_or_u32(uint32_t* p, uint32_t mask) noexcept {
#if defined(_MSC_VER)
    return static_cast<uint32_t>(_InterlockedOr(reinterpret_cast<volatile long*>(p), static_cast<long>(mask)));
#else
    return __atomic_fetch_or(p, mask, __ATOMIC_ACQ_REL);
#endif
}

inline uint32_t vision_shm_atomic_fetch_and_u32(uint32_t* p, uint32_t mask) noexcept {
#if defined(_MSC_VER)
    return static_cast<uint32_t>(_InterlockedAnd(reinterpret_cast<volatile long*>(p), static_cast<long>(mask)));
#else
    return __atomic_fetch_and(p, mask, __ATOMIC_ACQ_REL);
#endif
}

inline uint32_t vision_shm_atomic_update_bits_u32(uint32_t* p, uint32_t clear_mask, uint32_t set_mask) noexcept {
    uint32_t cur = vision_shm_atomic_load_u32(p);
    for (;;) {
        const uint32_t next = (cur & ~clear_mask) | set_mask;
        if (vision_shm_atomic_cas_u32(p, cur, next)) return cur;
    }
}

inline uint64_t vision_shm_atomic_load_u64(const uint64_t* p) noexcept {
#if defined(_MSC_VER)
    return static_cast<uint64_t>(_InterlockedOr64(reinterpret_cast<volatile long long*>(const_cast<uint64_t*>(p)), 0));
#else
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
#endif
}

inline void vision_shm_atomic_store_u64(uint64_t* p, uint64_t v) noexcept {
#if defined(_MSC_VER)
    _InterlockedExchange64(reinterpret_cast<volatile long long*>(p), static_cast<long long>(v));
#else
    __atomic_store_n(p, v, __ATOMIC_RELEASE);
#endif
}

inline uint64_t vision_shm_atomic_fetch_add_u64(uint64_t* p, uint64_t delta) noexcept {
#if defined(_MSC_VER)
    return static_cast<uint64_t>(
        _InterlockedExchangeAdd64(reinterpret_cast<volatile long long*>(p), static_cast<long long>(delta)));
#else
    return __atomic_fetch_add(p, delta, __ATOMIC_ACQ_REL);
#endif
}

// =================================================================================================
// 3. Deterministic IEEE CRC32 (Bit-Exact Parity with Python `zlib.crc32`)
// =================================================================================================

inline uint32_t vision_shm_crc32_update(uint32_t crc, const void* data, size_t len) noexcept {
    static const struct Table {
        uint32_t t[256];
        Table() noexcept {
            for (uint32_t i = 0; i < 256u; ++i) {
                uint32_t c = i;
                for (int k = 0; k < 8; ++k) {
                    c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
                }
                t[i] = c;
            }
        }
    } tbl;
    const auto* p = static_cast<const uint8_t*>(data);
    uint32_t c = ~crc;
    for (size_t i = 0; i < len; ++i) {
        c = tbl.t[(c ^ p[i]) & 0xFFu] ^ (c >> 8);
    }
    return ~c;
}

inline uint32_t vision_shm_compute_ring_header_crc32(const VisionShmRingHeader& hdr) noexcept {
    return vision_shm_crc32_update(0u, &hdr, 64u);
}

/// Fast page-boundary + head/mid/tail canary CRC32 (or full CRC32 when `full_crc` is true).
/// Identical algorithm implemented in `terminal/serve/agx/vision_shm_ipc.py`.
inline uint32_t vision_shm_compute_payload_crc32(const uint8_t* payload_sve1,
                                                 size_t payload_bytes,
                                                 bool full_crc = false) noexcept {
    if (payload_sve1 == nullptr || payload_bytes == 0u) return 0u;
    if (full_crc || payload_bytes <= 2u * kVisionShmSampleChunk) {
        return vision_shm_crc32_update(0u, payload_sve1, payload_bytes);
    }
    uint32_t crc = 0u;
    // 1. Head window (includes 20-byte SVE1 header + first 4 KiB).
    crc = vision_shm_crc32_update(crc, payload_sve1, static_cast<size_t>(kVisionShmSampleChunk));
    // 2. Strided 1 MiB page-boundary windows across the interior.
    for (size_t off = static_cast<size_t>(kVisionShmSampleStride);
         off + static_cast<size_t>(kVisionShmSampleChunk) < payload_bytes;
         off += static_cast<size_t>(kVisionShmSampleStride)) {
        crc = vision_shm_crc32_update(crc, payload_sve1 + off, static_cast<size_t>(kVisionShmSampleChunk));
    }
    // 3. Midpoint window (catches half-written payloads smaller than 2 MiB).
    const size_t mid = (payload_bytes / 2u) & ~static_cast<size_t>(3u);
    const size_t mid_len = std::min<size_t>(static_cast<size_t>(kVisionShmSampleChunk), payload_bytes - mid);
    crc = vision_shm_crc32_update(crc, payload_sve1 + mid, mid_len);
    // 4. Tail window (catches truncated writes).
    const size_t tail_off = payload_bytes - static_cast<size_t>(kVisionShmSampleChunk);
    crc = vision_shm_crc32_update(crc, payload_sve1 + tail_off, static_cast<size_t>(kVisionShmSampleChunk));
    return crc;
}

inline uint32_t vision_shm_compute_slot_header_crc32(const VisionShmSlotDesc& desc, uint64_t generation) noexcept {
    const auto* raw = reinterpret_cast<const uint8_t*>(&desc);
    uint32_t crc = 0u;
    crc = vision_shm_crc32_update(crc, raw + 64u, 36u);   // [64..100): slot_magic .. payload_sample_crc32
    crc = vision_shm_crc32_update(crc, &generation, 8u);  // binds header CRC tightly to slot generation
    crc = vision_shm_crc32_update(crc, raw + 104u, 24u);  // [104..128): payload_offset + image_key_hex
    crc = vision_shm_crc32_update(crc, raw + 128u, 104u); // [128..232): CUDA IPC metadata
    return crc;
}

// =================================================================================================
// 4. Compact `shm://` URI Parser & Formatter
// =================================================================================================

struct VisionShmSlotUri {
    std::string ring_spec;   // e.g. "sv_1a2b_deadbeef", "memfd/1234/7", or "file//tmp/ring.bin"
    uint32_t    slot_idx = 0u;
    uint64_t    generation = 0ull;
};

inline bool is_vision_shm_uri(std::string_view s) noexcept {
    return s.size() > 6u && s.substr(0, 6) == "shm://";
}

/// Returns true iff `STRATA_VISION_ZERO_COPY_OUT=1` may skip `VitGpu`'s pageable host D2H
/// (guaranteed to pair 1:1 with `vision_shm_try_write_out` taking the SHM / CUDA-IPC path,
/// and failing closed when legacy FP8 mode 1/2 stays on the direct VitGpu path).
inline bool vision_shm_can_skip_host_d2h(const std::string& out,
                                         const std::string& default_out_shm) noexcept {
#if STRATA_VISION_SHM_HAS_CUDA
    if (!vision_zero_copy_out_enabled()) return false;
    const char* fp8_raw = std::getenv("STRATA_VIT_FP8_TC");
    if (fp8_raw != nullptr && fp8_raw[0] != '\0') {
        const int fp8_m = std::atoi(fp8_raw);
        if (fp8_m == 1 || fp8_m == 2) return false;
    }
    const bool has_shm_target =
        is_vision_shm_uri(out) || (!default_out_shm.empty() && is_vision_shm_uri(default_out_shm));
    if (!has_shm_target) return false;
    return vision_shm_ipc_enabled() || !default_out_shm.empty();
#else
    (void) out;
    (void) default_out_shm;
    return false;
#endif
}

inline std::string format_vision_shm_uri(std::string_view ring_spec, uint32_t slot_idx, uint64_t generation) {
    return "shm://" + std::string(ring_spec) + ":" + std::to_string(slot_idx) + ":" + std::to_string(generation);
}

inline std::string format_vision_shm_batch_uri(const std::vector<VisionShmSlotUri>& refs) {
    if (refs.empty()) return {};
    std::string out;
    for (size_t i = 0; i < refs.size(); ++i) {
        if (i == 0u) {
            out += format_vision_shm_uri(refs[i].ring_spec, refs[i].slot_idx, refs[i].generation);
        } else if (refs[i].ring_spec == refs[i - 1u].ring_spec) {
            out += "," + std::to_string(refs[i].slot_idx) + ":" + std::to_string(refs[i].generation);
        } else {
            out += "," + format_vision_shm_uri(refs[i].ring_spec, refs[i].slot_idx, refs[i].generation);
        }
    }
    return out;
}

inline bool parse_vision_shm_uri(std::string_view uri, std::vector<VisionShmSlotUri>& out, std::string& err) {
    out.clear();
    err.clear();
    if (!is_vision_shm_uri(uri)) {
        err = "not a shm:// URI";
        return false;
    }
    auto parse_u64 = [](std::string_view sv, uint64_t& val) -> bool {
        if (sv.empty()) return false;
        uint64_t acc = 0ull;
        for (char c : sv) {
            if (c < '0' || c > '9') return false;
            const uint64_t d = static_cast<uint64_t>(c - '0');
            if (acc > (UINT64_MAX - d) / 10ull) return false;
            acc = acc * 10ull + d;
        }
        val = acc;
        return true;
    };

    std::string last_ring;
    size_t pos = 0u;
    while (pos < uri.size()) {
        size_t comma = uri.find(',', pos);
        if (comma == std::string_view::npos) comma = uri.size();
        std::string_view item = uri.substr(pos, comma - pos);
        pos = (comma < uri.size()) ? (comma + 1u) : uri.size();
        if (item.empty()) {
            err = "empty slot entry in shm:// URI";
            return false;
        }

        std::string ring_spec;
        std::string_view tail = item;
        if (is_vision_shm_uri(item)) {
            tail = item.substr(6u);
            const size_t c2 = tail.rfind(':');
            if (c2 == std::string_view::npos || c2 == 0u) {
                err = "malformed shm:// URI (missing generation)";
                return false;
            }
            const size_t c1 = tail.rfind(':', c2 - 1u);
            if (c1 == std::string_view::npos || c1 == 0u) {
                err = "malformed shm:// URI (missing slot index)";
                return false;
            }
            ring_spec = std::string(tail.substr(0u, c1));
            while (!ring_spec.empty() && ring_spec.front() == '/' &&
                   ring_spec.rfind("memfd/", 0) != 0 && ring_spec.rfind("file/", 0) != 0) {
                ring_spec.erase(ring_spec.begin());
            }
            if (ring_spec.empty()) {
                err = "empty ring name in shm:// URI";
                return false;
            }
            uint64_t sidx = 0ull, gen = 0ull;
            if (!parse_u64(tail.substr(c1 + 1u, c2 - c1 - 1u), sidx) || !parse_u64(tail.substr(c2 + 1u), gen) ||
                sidx >= kVisionShmMaxSlots || gen == 0ull) {
                err = "invalid slot or generation in shm:// URI";
                return false;
            }
            last_ring = ring_spec;
            out.push_back(VisionShmSlotUri{ring_spec, static_cast<uint32_t>(sidx), gen});
        } else {
            if (last_ring.empty()) {
                err = "shorthand slot entry without preceding ring name";
                return false;
            }
            const size_t c = tail.find(':');
            if (c == std::string_view::npos || c == 0u) {
                err = "malformed shorthand slot entry";
                return false;
            }
            uint64_t sidx = 0ull, gen = 0ull;
            if (!parse_u64(tail.substr(0u, c), sidx) || !parse_u64(tail.substr(c + 1u), gen) ||
                sidx >= kVisionShmMaxSlots || gen == 0ull) {
                err = "invalid shorthand slot or generation";
                return false;
            }
            out.push_back(VisionShmSlotUri{last_ring, static_cast<uint32_t>(sidx), gen});
        }
    }
    if (out.empty()) {
        err = "empty shm:// URI";
        return false;
    }
    return true;
}

// =================================================================================================
// 5. Lock-Free POSIX Shared-Memory Ring (Create, Attach, Allocate, Write, Read, Stale-Slot GC)
// =================================================================================================

struct VisionShmAllocResult {
    uint32_t slot_idx = 0u;
    uint64_t generation = 0ull;
    std::string uri;
    bool ok = false;
};

struct VisionShmReadView {
    uint32_t slot_idx = 0u;
    uint64_t generation = 0ull;
    int32_t  n_tokens = 0;
    int32_t  nx = 0;
    int32_t  ny = 0;
    int32_t  n_embd = 0;
    uint64_t payload_bytes = 0ull;
    uint32_t slot_flags = 0u;
    const uint8_t* sve1_bytes = nullptr;
    const float*   floats = nullptr;
    uint8_t  cuda_ipc_handle[64] {};
    char     cuda_pci_bus_id[16] {};
    uint64_t cuda_byte_offset = 0ull;
    uint64_t cuda_alloc_bytes = 0ull;
    int32_t  cuda_device_ord = -1;
    uint32_t cuda_ipc_pid = 0u;
    bool     streaming_pending = false;
};

struct VisionShmCudaExportInfo {
    bool     valid = false;
    uint8_t  handle[64] {};
    char     pci_bus_id[16] {};
    uint64_t byte_offset = 0ull;
    uint64_t alloc_bytes = 0ull;
    int32_t  device_ord = -1;
    uint32_t pid = 0u;
};

class VisionShmRing {
public:
    VisionShmRing() = default;
    ~VisionShmRing() { close(); }
    VisionShmRing(const VisionShmRing&) = delete;
    VisionShmRing& operator=(const VisionShmRing&) = delete;

    static uint64_t align_up(uint64_t v, uint64_t a) noexcept {
        return (v + a - 1ull) & ~(a - 1ull);
    }

    static bool is_safe_shm_name(std::string_view name) noexcept {
        if (name.empty() || name.size() > 28u) return false;
        for (char c : name) {
            const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                            (c >= '0' && c <= '9') || c == '_' || c == '-' || c == '.';
            if (!ok) return false;
        }
        return name.find("..") == std::string_view::npos;
    }

    static bool parse_memfd_spec(std::string_view spec, uint32_t& pid_out, int& fd_out) noexcept {
        if (spec.rfind("memfd/", 0) != 0) return false;
        const std::string_view rest = spec.substr(6u);
        const size_t sl = rest.find('/');
        if (sl == std::string_view::npos || sl == 0u || sl + 1u >= rest.size()) return false;
        uint64_t p = 0, f = 0;
        for (char c : rest.substr(0u, sl)) {
            if (c < '0' || c > '9') return false;
            const uint64_t d = static_cast<uint64_t>(c - '0');
            if (p > (static_cast<uint64_t>(UINT32_MAX) - d) / 10ull) return false;
            p = p * 10ull + d;
        }
        for (char c : rest.substr(sl + 1u)) {
            if (c < '0' || c > '9') return false;
            const uint64_t d = static_cast<uint64_t>(c - '0');
            if (f > (1048576ull - d) / 10ull) return false;
            f = f * 10ull + d;
        }
        if (p == 0ull || p > static_cast<uint64_t>(UINT32_MAX) || f > 1048576ull) return false;
        pid_out = static_cast<uint32_t>(p);
        fd_out = static_cast<int>(f);
        return true;
    }

    /// Create a brand-new POSIX `/dev/shm` ring (with automatic Linux `memfd` fallback when
    /// `prefer_memfd` is true or `/dev/shm` lacks headroom).
    static std::shared_ptr<VisionShmRing> create(uint32_t num_slots,
                                                 uint64_t slot_stride_bytes,
                                                 std::string& err,
                                                 bool prefer_memfd = false,
                                                 const std::string& explicit_name = {},
                                                 const std::string& explicit_file_path = {}) {
        err.clear();
#if defined(_WIN32)
        (void) num_slots; (void) slot_stride_bytes; (void) prefer_memfd; (void) explicit_name; (void) explicit_file_path;
        err = "POSIX shm ring is not supported on Windows";
        return nullptr;
#else
        if (num_slots < 1u || num_slots > kVisionShmMaxSlots) {
            err = "invalid vision shm num_slots";
            return nullptr;
        }
        const uint64_t stride = align_up(std::max<uint64_t>(slot_stride_bytes, 65536ull), kVisionShmPageBytes);
        const uint64_t hdr_bytes = align_up(
            static_cast<uint64_t>(kVisionShmRingHeaderBytes) + static_cast<uint64_t>(num_slots) * kVisionShmSlotDescBytes,
            kVisionShmPageBytes);
        const uint64_t total = hdr_bytes + static_cast<uint64_t>(num_slots) * stride;

        auto ring = std::make_shared<VisionShmRing>();
        int fd = -1;
        uint32_t rflags = 0u;

        if (!explicit_file_path.empty()) {
            fd = ::open(explicit_file_path.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
            if (fd < 0) {
                err = std::string("open file-backed ring failed: ") + std::strerror(errno);
                return nullptr;
            }
            ring->ring_spec_ = "file/" + explicit_file_path;
            ring->file_path_ = explicit_file_path;
            ring->is_owner_ = true;
            rflags |= kVisionRingFlagFile;
        } else {
            bool try_posix = !prefer_memfd;
            if (try_posix) {
                struct statvfs sv {};
                if (::statvfs("/dev/shm", &sv) != 0) {
                    try_posix = false;
                } else {
                    const uint64_t avail = static_cast<uint64_t>(sv.f_bavail) * static_cast<uint64_t>(sv.f_frsize);
                    if (avail < total + (32ull << 20)) try_posix = false;
                }
            }
            if (try_posix) {
                std::string name = explicit_name;
                if (name.empty()) {
                    const uint64_t salt = vision_shm_monotonic_ns() ^ (static_cast<uint64_t>(vision_shm_current_pid()) << 24);
                    char buf[32];
                    std::snprintf(buf, sizeof buf, "sv_%x_%08x",
                                  vision_shm_current_pid(),
                                  static_cast<uint32_t>((salt ^ (salt >> 32)) & 0xFFFFFFFFu));
                    name = buf;
                }
                if (!is_safe_shm_name(name)) {
                    err = "unsafe shm name";
                    return nullptr;
                }
                const std::string posix_name = "/" + name;
                fd = ::shm_open(posix_name.c_str(), O_RDWR | O_CREAT | O_EXCL, 0600);
                if (fd >= 0) {
                    (void) ::fcntl(fd, F_SETFD, FD_CLOEXEC);
                    ring->ring_spec_ = name;
                    ring->posix_shm_name_ = posix_name;
                    ring->is_owner_ = true;
                }
            }
            if (fd < 0) {
#if defined(__linux__) && defined(SYS_memfd_create)
                fd = static_cast<int>(::syscall(SYS_memfd_create, "strata_vis_ring", 1u /* MFD_CLOEXEC */));
                if (fd >= 0) {
                    ring->ring_spec_ = "memfd/" + std::to_string(vision_shm_current_pid()) + "/" + std::to_string(fd);
                    ring->keep_fd_open_ = true;
                    ring->is_owner_ = true;
                    rflags |= kVisionRingFlagMemfd;
                }
#endif
            }
            if (fd < 0) {
                err = std::string("unable to create POSIX shm or memfd ring: ") + std::strerror(errno);
                return nullptr;
            }
        }

        if (::ftruncate(fd, static_cast<off_t>(total)) != 0) {
            err = std::string("ftruncate failed: ") + std::strerror(errno);
            ::close(fd);
            ring->unlink_backing();
            return nullptr;
        }
        void* base = ::mmap(nullptr, static_cast<size_t>(total), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (base == MAP_FAILED) {
            err = std::string("mmap failed: ") + std::strerror(errno);
            ::close(fd);
            ring->unlink_backing();
            return nullptr;
        }
        if (ring->keep_fd_open_) {
            ring->fd_ = fd;
        } else {
            ::close(fd);
            ring->fd_ = -1;
        }
        ring->base_ = static_cast<uint8_t*>(base);
        ring->total_bytes_ = total;

        // Initialize immutable ring header & zeroed slot descriptors.
        std::memset(ring->base_, 0, static_cast<size_t>(hdr_bytes));
        auto* hdr = ring->header_mut();
        hdr->magic        = kVisionShmRingMagic;
        hdr->version      = kVisionShmVersion;
        hdr->num_slots    = num_slots;
        hdr->header_bytes = static_cast<uint32_t>(hdr_bytes);
        hdr->slot_stride  = stride;
        hdr->total_bytes  = total;
        hdr->data_offset  = hdr_bytes;
        const uint64_t now = vision_shm_monotonic_ns();
        hdr->ring_uuid    = now ^ (static_cast<uint64_t>(vision_shm_current_pid()) << 32) ^ 0x9E3779B97F4A7C15ull;
        if (hdr->ring_uuid == 0ull) hdr->ring_uuid = 1ull;
        hdr->owner_pid    = vision_shm_current_pid();
        hdr->flags        = rflags | (vision_cuda_ipc_enabled() ? kVisionRingFlagCudaIpc : 0u);
        hdr->created_ns   = now;
        hdr->alloc_cursor = 0ull;
        hdr->ring_hdr_crc32 = vision_shm_compute_ring_header_crc32(*hdr);

        for (uint32_t i = 0; i < num_slots; ++i) {
            auto* s = ring->slot_mut(i);
            s->slot_idx = i;
            s->payload_offset = hdr_bytes + static_cast<uint64_t>(i) * stride;
        }
        ring->ring_uuid_ = hdr->ring_uuid;
        return ring;
#endif
    }

    /// Attach to an existing POSIX `/dev/shm`, `memfd/<pid>/<fd>`, or `file/<path>` ring.
    static std::shared_ptr<VisionShmRing> attach(const std::string& ring_spec, std::string& err) {
        err.clear();
#if defined(_WIN32)
        (void) ring_spec;
        err = "POSIX shm ring is not supported on Windows";
        return nullptr;
#else
        int fd = -1;
        uint32_t memfd_pid = 0u;
        int memfd_num = -1;
        if (parse_memfd_spec(ring_spec, memfd_pid, memfd_num)) {
            const std::string ppath = "/proc/" + std::to_string(memfd_pid) + "/fd/" + std::to_string(memfd_num);
            fd = ::open(ppath.c_str(), O_RDWR | O_CLOEXEC);
        } else if (ring_spec.rfind("file/", 0) == 0) {
            const std::string fpath = ring_spec.substr(5u);
            fd = ::open(fpath.c_str(), O_RDWR | O_CLOEXEC);
        } else {
            if (!is_safe_shm_name(ring_spec)) {
                err = "invalid shm ring name: " + ring_spec;
                return nullptr;
            }
            const std::string posix_name = "/" + ring_spec;
            fd = ::shm_open(posix_name.c_str(), O_RDWR, 0600);
            if (fd >= 0) (void) ::fcntl(fd, F_SETFD, FD_CLOEXEC);
        }
        if (fd < 0) {
            err = "cannot open vision shm ring " + ring_spec + " (" + std::strerror(errno) + ")";
            return nullptr;
        }
        struct stat st {};
        if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(kVisionShmRingHeaderBytes)) {
            err = "vision shm ring too small or fstat failed";
            ::close(fd);
            return nullptr;
        }
        const uint64_t file_size = static_cast<uint64_t>(st.st_size);
        void* base = ::mmap(nullptr, static_cast<size_t>(file_size), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        ::close(fd);
        if (base == MAP_FAILED) {
            err = std::string("mmap attach failed: ") + std::strerror(errno);
            return nullptr;
        }
        auto ring = std::make_shared<VisionShmRing>();
        ring->base_ = static_cast<uint8_t*>(base);
        ring->total_bytes_ = file_size;
        ring->ring_spec_ = ring_spec;
        ring->is_owner_ = false;

        const auto* hdr = ring->header();
        bool header_bounds_ok = false;
        if (hdr->magic == kVisionShmRingMagic && hdr->version == kVisionShmVersion &&
            hdr->num_slots >= 1u && hdr->num_slots <= kVisionShmMaxSlots &&
            hdr->ring_hdr_crc32 == vision_shm_compute_ring_header_crc32(*hdr) &&
            hdr->total_bytes <= file_size && hdr->slot_stride >= kVisionShmPageBytes) {
            const uint64_t desc_end = static_cast<uint64_t>(kVisionShmRingHeaderBytes) +
                                      static_cast<uint64_t>(hdr->num_slots) * kVisionShmSlotDescBytes;
            const bool stride_mul_ok = (hdr->slot_stride <= UINT64_MAX / static_cast<uint64_t>(hdr->num_slots));
            const uint64_t slots_bytes =
                stride_mul_ok ? (static_cast<uint64_t>(hdr->num_slots) * hdr->slot_stride) : 0ull;
            header_bounds_ok = stride_mul_ok &&
                               hdr->data_offset >= desc_end &&
                               slots_bytes <= UINT64_MAX - hdr->data_offset &&
                               hdr->data_offset + slots_bytes <= hdr->total_bytes;
        }
        if (!header_bounds_ok) {
            err = "vision shm ring header magic/CRC/bounds validation failed";
            ring->close();
            return nullptr;
        }
        ring->ring_uuid_ = hdr->ring_uuid;
        return ring;
#endif
    }

    /// Reclaim slots left stuck by dead writer/reader PIDs or expired stale TTLs.
    uint32_t gc_stale_slots(uint64_t stale_write_ns = kVisionShmStaleWriteNs,
                            uint64_t stale_read_ns = kVisionShmStaleReadNs) noexcept {
        if (!valid()) return 0u;
        const uint32_t n = header()->num_slots;
        const uint64_t now = vision_shm_monotonic_ns();
        uint32_t reclaimed = 0u;
        for (uint32_t i = 0; i < n; ++i) {
            auto* s = slot_mut(i);
            const uint32_t st = vision_shm_atomic_load_u32(&s->state);
            if (st == kVisionSlotWriting) {
                const uint64_t gen0 = vision_shm_atomic_load_u64(&s->generation);
                const uint32_t wpid = vision_shm_atomic_load_u32(&s->writer_pid);
                const uint64_t upd0 = vision_shm_atomic_load_u64(&s->updated_ns);
                const bool w_expired = (now > upd0) && (now - upd0 > stale_write_ns);
                const bool dead_writer = (wpid != 0u && !vision_shm_pid_alive(wpid));
                const uint32_t ractive = vision_shm_atomic_load_u32(&s->readers_active);
                if (dead_writer || w_expired) {
                    if (vision_shm_atomic_load_u64(&s->generation) != gen0 ||
                        vision_shm_atomic_load_u64(&s->updated_ns) != upd0 ||
                        vision_shm_atomic_load_u32(&s->writer_pid) != wpid) {
                        continue;
                    }
                    if (ractive > 0u) {
                        // Streaming consumer still holds a lease: signal abort so consumer wakes and drops readers_active.
                        (void) vision_shm_atomic_fetch_or_u32(&s->owner_flags, kVisionOwnerStreamAborted);
                        continue;
                    }
                    uint32_t expected = kVisionSlotWriting;
                    if (vision_shm_atomic_cas_u32(&s->state, expected, kVisionSlotReclaiming)) {
                        if (vision_shm_atomic_load_u64(&s->generation) != gen0 ||
                            vision_shm_atomic_load_u64(&s->updated_ns) != upd0 ||
                            vision_shm_atomic_load_u32(&s->writer_pid) != wpid ||
                            vision_shm_atomic_load_u32(&s->readers_active) != 0u) {
                            vision_shm_atomic_store_u32(&s->state, kVisionSlotWriting);
                            continue;
                        }
                        vision_shm_atomic_store_u32(&s->readers_active, 0u);
                        vision_shm_atomic_store_u32(&s->owner_flags, 0u);
                        vision_shm_atomic_store_u32(&s->owner_leases, 0u);
                        vision_shm_atomic_store_u32(&s->writer_pid, 0u);
                        (void) vision_shm_atomic_fetch_add_u64(&s->generation, 1ull);
                        vision_shm_atomic_store_u64(&s->updated_ns, now);
                        vision_shm_atomic_store_u32(&s->state, kVisionSlotFree);
                        ++reclaimed;
                    }
                }
            } else if (st == kVisionSlotReady) {
                const uint64_t gen0 = vision_shm_atomic_load_u64(&s->generation);
                const uint64_t upd0 = vision_shm_atomic_load_u64(&s->updated_ns);
                const uint32_t ractive = vision_shm_atomic_load_u32(&s->readers_active);
                if (ractive > 0u) {
                    const uint32_t rpid = vision_shm_atomic_load_u32(&s->last_reader_pid);
                    const uint32_t oflags = vision_shm_atomic_load_u32(&s->owner_flags);
                    const bool sole_dead_reader =
                        (ractive == 1u &&
                         (oflags & kVisionOwnerAmbiguousReader) == 0u &&
                         rpid != 0u &&
                         !vision_shm_pid_alive(rpid));
                    if (sole_dead_reader &&
                        vision_shm_atomic_load_u64(&s->generation) == gen0 &&
                        vision_shm_atomic_load_u64(&s->updated_ns) == upd0 &&
                        vision_shm_atomic_load_u32(&s->last_reader_pid) == rpid) {
                        uint32_t exp_r = 1u;
                        if (vision_shm_atomic_cas_u32(&s->readers_active, exp_r, 0u)) {
                            vision_shm_atomic_store_u32(&s->last_reader_pid, 0u);
                        }
                    }
                    // Do NOT force-zero live readers_active solely on stale_read_ns expiry without explicit force.
                    (void) stale_read_ns;
                }
                if (vision_shm_atomic_load_u32(&s->readers_active) == 0u &&
                    (vision_shm_atomic_load_u32(&s->owner_flags) & kVisionOwnerCachePinned) == 0u &&
                    vision_shm_atomic_load_u32(&s->owner_leases) == 0u &&
                    vision_shm_atomic_load_u64(&s->generation) == gen0) {
                    uint32_t expected = kVisionSlotReady;
                    if (vision_shm_atomic_cas_u32(&s->state, expected, kVisionSlotReclaiming)) {
                        if (vision_shm_atomic_load_u64(&s->generation) == gen0 &&
                            vision_shm_atomic_load_u32(&s->readers_active) == 0u &&
                            (vision_shm_atomic_load_u32(&s->owner_flags) & kVisionOwnerCachePinned) == 0u &&
                            vision_shm_atomic_load_u32(&s->owner_leases) == 0u) {
                            vision_shm_atomic_store_u32(&s->owner_flags, 0u);
                            vision_shm_atomic_store_u32(&s->last_reader_pid, 0u);
                            (void) vision_shm_atomic_fetch_add_u64(&s->generation, 1ull);
                            vision_shm_atomic_store_u64(&s->updated_ns, now);
                            vision_shm_atomic_store_u32(&s->state, kVisionSlotFree);
                            ++reclaimed;
                        } else {
                            vision_shm_atomic_store_u32(&s->state, kVisionSlotReady);
                        }
                    }
                }
            }
        }
        return reclaimed;
    }

    /// Scan `/dev/shm/sv_*` for orphan rings whose creator PID has exited and unlink them.
    static uint32_t gc_orphan_shm_rings(const char* shm_dir = "/dev/shm") noexcept {
#if defined(_WIN32)
        (void) shm_dir;
        return 0u;
#else
        DIR* dir = ::opendir(shm_dir);
        if (dir == nullptr) return 0u;
        uint32_t removed = 0u;
        while (struct dirent* ent = ::readdir(dir)) {
            const char* name = ent->d_name;
            if (std::strncmp(name, "sv_", 3) != 0) continue;
            const char* p = name + 3;
            char* endp = nullptr;
            const unsigned long pid_ul = std::strtoul(p, &endp, 16);
            if (endp == p || *endp != '_' || pid_ul == 0ul) continue;
            if (!vision_shm_pid_alive(static_cast<uint32_t>(pid_ul))) {
                const std::string full = std::string(shm_dir) + "/" + name;
                if (::unlink(full.c_str()) == 0) ++removed;
            }
        }
        ::closedir(dir);
        return removed;
#endif
    }

    /// Lock-free slot allocation (`FREE -> WRITING`), running stale-slot GC automatically if full.
    VisionShmAllocResult allocate_slot(bool run_gc_on_full = true) noexcept {
        VisionShmAllocResult res{};
        if (!valid()) return res;
        auto* hdr = header_mut();
        const uint32_t n = hdr->num_slots;
        const uint32_t me = vision_shm_current_pid();

        auto try_claim = [&]() -> bool {
            const uint64_t start = vision_shm_atomic_fetch_add_u64(&hdr->alloc_cursor, 1ull);
            for (uint32_t step = 0; step < n; ++step) {
                const uint32_t idx = static_cast<uint32_t>((start + step) % n);
                auto* s = slot_mut(idx);
                if (vision_shm_atomic_load_u32(&s->state) != kVisionSlotFree) continue;
                if (vision_shm_atomic_load_u32(&s->readers_active) != 0u) continue;
                uint32_t expected = kVisionSlotFree;
                if (vision_shm_atomic_cas_u32(&s->state, expected, kVisionSlotReclaiming)) {
                    uint64_t gen = vision_shm_atomic_fetch_add_u64(&s->generation, 1ull) + 1ull;
                    if (gen == 0ull) gen = vision_shm_atomic_fetch_add_u64(&s->generation, 1ull) + 1ull;
                    vision_shm_atomic_store_u32(&s->writer_pid, me);
                    vision_shm_atomic_store_u64(&s->updated_ns, vision_shm_monotonic_ns());
                    vision_shm_atomic_store_u32(&s->owner_flags, 0u);
                    vision_shm_atomic_store_u32(&s->owner_leases, 0u);
                    vision_shm_atomic_store_u32(&s->state, kVisionSlotWriting);
                    res.slot_idx = idx;
                    res.generation = gen;
                    res.uri = format_vision_shm_uri(ring_spec_, idx, gen);
                    res.ok = true;
                    return true;
                }
            }
            return false;
        };

        if (try_claim()) return res;
        if (run_gc_on_full && gc_stale_slots() > 0u) {
            (void) try_claim();
        }
        return res;
    }

    /// Write exact `SVE1` header + `float32[n_tokens * n_embd]` into a claimed `WRITING` slot
    /// and publish atomically (`WRITING -> READY`) with header & payload CRCs.
    /// When `cuda_ipc_only` is true (and `cuda_info->valid` is true), writes ONLY the 20-byte
    /// `SVE1` header + CUDA IPC descriptor (0 bytes of host FP32 copied) and sets
    /// `kVisionSlotFlagCudaIpcOnly`.
    bool write_slot(uint32_t slot_idx,
                    uint64_t expected_gen,
                    const float* rows_fp32,
                    int32_t n_tokens,
                    int32_t nx,
                    int32_t ny,
                    int32_t n_embd,
                    std::string& err,
                    const VisionShmCudaExportInfo* cuda_info = nullptr,
                    const char* image_key_hex16 = nullptr,
                    bool full_crc = false,
                    bool cuda_ipc_only = false) noexcept {
        err.clear();
        if (!valid() || slot_idx >= header()->num_slots) {
            err = "vision shm slot index out of range";
            return false;
        }
        if (cuda_ipc_only && (cuda_info == nullptr || !cuda_info->valid)) {
            err = "cuda_ipc_only requested without valid CUDA IPC descriptor";
            return false;
        }
        if (n_tokens < 1 || nx < 1 || ny < 1 || static_cast<int64_t>(nx) * ny != n_tokens || n_embd < 1 ||
            (!cuda_ipc_only && rows_fp32 == nullptr)) {
            err = "invalid vision embedding dimensions";
            return false;
        }
        const uint64_t float_bytes = static_cast<uint64_t>(n_tokens) * static_cast<uint64_t>(n_embd) * sizeof(float);
        const uint64_t payload_bytes = kVisionShmSve1HeaderBytes + float_bytes;
        const uint64_t needed_in_slot = kVisionShmPayloadFloatOff + float_bytes;
        if (needed_in_slot > header()->slot_stride) {
            err = "shm_slot_too_small: need " + std::to_string(needed_in_slot) + " bytes, slot_stride=" +
                  std::to_string(header()->slot_stride);
            return false;
        }

        auto* s = slot_mut(slot_idx);
        if (vision_shm_atomic_load_u32(&s->state) != kVisionSlotWriting ||
            vision_shm_atomic_load_u64(&s->generation) != expected_gen) {
            err = "vision shm slot not in WRITING state for expected generation";
            return false;
        }
        vision_shm_atomic_store_u32(&s->writer_pid, vision_shm_current_pid());
        vision_shm_atomic_store_u64(&s->updated_ns, vision_shm_monotonic_ns());

        const uint64_t slot_off = header()->data_offset + static_cast<uint64_t>(slot_idx) * header()->slot_stride;
        uint8_t* slot_base = base_ + slot_off;
        uint8_t* sve1_ptr = slot_base + kVisionShmPayloadSve1Off;
        uint8_t* float_ptr = slot_base + kVisionShmPayloadFloatOff;

        const int32_t sve1_hdr[5] = {kVisionSve1Magic, n_tokens, nx, ny, n_embd};
        std::memcpy(sve1_ptr, sve1_hdr, sizeof sve1_hdr);

        uint32_t p_crc = 0u;
        uint32_t sflags = 0u;
        if (cuda_ipc_only) {
            p_crc = vision_shm_compute_payload_crc32(sve1_ptr, kVisionShmSve1HeaderBytes, true);
            sflags = kVisionSlotFlagCudaIpcOnly;
        } else {
            std::memcpy(float_ptr, rows_fp32, static_cast<size_t>(float_bytes));
            p_crc = vision_shm_compute_payload_crc32(sve1_ptr, static_cast<size_t>(payload_bytes), full_crc);
            sflags = kVisionSlotFlagHasShmPayload;
            if (full_crc) sflags |= kVisionSlotFlagFullCrc32;
        }

        s->slot_magic = kVisionShmSlotMagic;
        s->slot_flags = sflags;
        s->n_tokens = n_tokens;
        s->nx = nx;
        s->ny = ny;
        s->n_embd = n_embd;
        s->payload_bytes = payload_bytes;
        s->payload_sample_crc32 = p_crc;
        s->payload_offset = slot_off;
        std::memset(s->image_key_hex, 0, sizeof s->image_key_hex);
        if (image_key_hex16 != nullptr) {
            std::strncpy(s->image_key_hex, image_key_hex16, sizeof(s->image_key_hex) - 1u);
        }
        std::memset(s->cuda_ipc_handle, 0, sizeof s->cuda_ipc_handle);
        std::memset(s->cuda_pci_bus_id, 0, sizeof s->cuda_pci_bus_id);
        s->cuda_byte_offset = 0ull;
        s->cuda_alloc_bytes = 0ull;
        s->cuda_device_ord = -1;
        s->cuda_ipc_pid = 0u;
        if (cuda_info != nullptr && cuda_info->valid) {
            std::memcpy(s->cuda_ipc_handle, cuda_info->handle, sizeof s->cuda_ipc_handle);
            std::memcpy(s->cuda_pci_bus_id, cuda_info->pci_bus_id, sizeof s->cuda_pci_bus_id);
            s->cuda_pci_bus_id[sizeof(s->cuda_pci_bus_id) - 1u] = '\0';
            s->cuda_byte_offset = cuda_info->byte_offset;
            s->cuda_alloc_bytes = cuda_info->alloc_bytes;
            s->cuda_device_ord = cuda_info->device_ord;
            s->cuda_ipc_pid = cuda_info->pid;
            s->slot_flags |= kVisionSlotFlagHasCudaIpc;
        }
        s->header_crc32 = vision_shm_compute_slot_header_crc32(*s, expected_gen);
        vision_shm_atomic_store_u64(&s->updated_ns, vision_shm_monotonic_ns());
        // Release fence: generation-checked CAS WRITING -> READY so stale-GC reclaim cannot race publish.
        if (vision_shm_atomic_load_u64(&s->generation) != expected_gen) {
            err = "vision shm slot generation changed before READY publish";
            return false;
        }
        uint32_t exp_writing = kVisionSlotWriting;
        if (!vision_shm_atomic_cas_u32(&s->state, exp_writing, kVisionSlotReady)) {
            err = "vision shm slot state changed before READY publish";
            return false;
        }
        return true;
    }

#if STRATA_VISION_SHM_HAS_CUDA
    /// Direct device-to-SHM slot writer via reusable portable pinned staging buffer when
    /// `STRATA_VISION_ZERO_COPY_OUT=1` skipped host `std::vector<float>` materialization but
    /// same-GPU CUDA-IPC-only publication is unavailable (cross-GPU, WSL2, or unverified PCI).
    template <typename CopyDevToHostFn>
    bool write_slot_from_device(uint32_t slot_idx,
                                uint64_t expected_gen,
                                const float* d_rows_fp32,
                                int32_t n_tokens,
                                int32_t nx,
                                int32_t ny,
                                int32_t n_embd,
                                CopyDevToHostFn&& copy_d2h_fn,
                                std::string& err,
                                const VisionShmCudaExportInfo* cuda_info = nullptr,
                                const char* image_key_hex16 = nullptr,
                                bool full_crc = false) noexcept {
        err.clear();
        if (!valid() || slot_idx >= header()->num_slots) {
            err = "vision shm slot index out of range";
            return false;
        }
        if (n_tokens < 1 || nx < 1 || ny < 1 || static_cast<int64_t>(nx) * ny != n_tokens ||
            n_embd < 1 || d_rows_fp32 == nullptr) {
            err = "invalid vision embedding dimensions for device SHM write";
            return false;
        }
        const uint64_t float_bytes = static_cast<uint64_t>(n_tokens) * static_cast<uint64_t>(n_embd) * sizeof(float);
        const uint64_t payload_bytes = kVisionShmSve1HeaderBytes + float_bytes;
        const uint64_t needed_in_slot = kVisionShmPayloadFloatOff + float_bytes;
        if (needed_in_slot > header()->slot_stride) {
            err = "shm_slot_too_small: need " + std::to_string(needed_in_slot) + " bytes, slot_stride=" +
                  std::to_string(header()->slot_stride);
            return false;
        }

        auto* s = slot_mut(slot_idx);
        if (vision_shm_atomic_load_u32(&s->state) != kVisionSlotWriting ||
            vision_shm_atomic_load_u64(&s->generation) != expected_gen) {
            err = "vision shm slot not in WRITING state for expected generation";
            return false;
        }
        vision_shm_atomic_store_u32(&s->writer_pid, vision_shm_current_pid());
        vision_shm_atomic_store_u64(&s->updated_ns, vision_shm_monotonic_ns());

        const uint64_t slot_off = header()->data_offset + static_cast<uint64_t>(slot_idx) * header()->slot_stride;
        uint8_t* slot_base = base_ + slot_off;
        uint8_t* sve1_ptr = slot_base + kVisionShmPayloadSve1Off;
        uint8_t* float_ptr = slot_base + kVisionShmPayloadFloatOff;

        const int32_t sve1_hdr[5] = {kVisionSve1Magic, n_tokens, nx, ny, n_embd};
        std::memcpy(sve1_ptr, sve1_hdr, sizeof sve1_hdr);
        if (!copy_d2h_fn(float_ptr, d_rows_fp32, static_cast<size_t>(float_bytes), err)) {
            if (err.empty()) err = "vision shm device-to-SHM D2H copy failed";
            return false;
        }

        const uint32_t p_crc = vision_shm_compute_payload_crc32(sve1_ptr, static_cast<size_t>(payload_bytes), full_crc);
        uint32_t sflags = kVisionSlotFlagHasShmPayload;
        if (full_crc) sflags |= kVisionSlotFlagFullCrc32;

        s->slot_magic = kVisionShmSlotMagic;
        s->slot_flags = sflags;
        s->n_tokens = n_tokens;
        s->nx = nx;
        s->ny = ny;
        s->n_embd = n_embd;
        s->payload_bytes = payload_bytes;
        s->payload_sample_crc32 = p_crc;
        s->payload_offset = slot_off;
        std::memset(s->image_key_hex, 0, sizeof s->image_key_hex);
        if (image_key_hex16 != nullptr) {
            std::strncpy(s->image_key_hex, image_key_hex16, sizeof(s->image_key_hex) - 1u);
        }
        std::memset(s->cuda_ipc_handle, 0, sizeof s->cuda_ipc_handle);
        std::memset(s->cuda_pci_bus_id, 0, sizeof s->cuda_pci_bus_id);
        s->cuda_byte_offset = 0ull;
        s->cuda_alloc_bytes = 0ull;
        s->cuda_device_ord = -1;
        s->cuda_ipc_pid = 0u;
        if (cuda_info != nullptr && cuda_info->valid) {
            std::memcpy(s->cuda_ipc_handle, cuda_info->handle, sizeof s->cuda_ipc_handle);
            std::memcpy(s->cuda_pci_bus_id, cuda_info->pci_bus_id, sizeof s->cuda_pci_bus_id);
            s->cuda_pci_bus_id[sizeof(s->cuda_pci_bus_id) - 1u] = '\0';
            s->cuda_byte_offset = cuda_info->byte_offset;
            s->cuda_alloc_bytes = cuda_info->alloc_bytes;
            s->cuda_device_ord = cuda_info->device_ord;
            s->cuda_ipc_pid = cuda_info->pid;
            s->slot_flags |= kVisionSlotFlagHasCudaIpc;
        }
        s->header_crc32 = vision_shm_compute_slot_header_crc32(*s, expected_gen);
        vision_shm_atomic_store_u64(&s->updated_ns, vision_shm_monotonic_ns());
        // Release fence: generation-checked CAS WRITING -> READY so stale-GC reclaim cannot race publish.
        if (vision_shm_atomic_load_u64(&s->generation) != expected_gen) {
            err = "vision shm slot generation changed before READY publish";
            return false;
        }
        uint32_t exp_writing = kVisionSlotWriting;
        if (!vision_shm_atomic_cas_u32(&s->state, exp_writing, kVisionSlotReady)) {
            err = "vision shm slot state changed before READY publish";
            return false;
        }
        return true;
    }
#endif

    /// Pre-populate a `WRITING` slot's preview geometry and mark `kVisionOwnerStreaming` so
    /// `streaming` streaming prefill can lease it while the Vision GPU encodes asynchronously.
    bool mark_streaming_preview(uint32_t slot_idx,
                                uint64_t expected_gen,
                                int32_t n_tokens,
                                int32_t nx,
                                int32_t ny,
                                int32_t n_embd,
                                const char* image_key_hex16 = nullptr) noexcept {
        if (!valid() || slot_idx >= header()->num_slots) return false;
        if (n_tokens < 1 || nx < 1 || ny < 1 || static_cast<int64_t>(nx) * ny != n_tokens || n_embd < 1) {
            return false;
        }
        const uint64_t float_bytes = static_cast<uint64_t>(n_tokens) * static_cast<uint64_t>(n_embd) * sizeof(float);
        const uint64_t payload_bytes = kVisionShmSve1HeaderBytes + float_bytes;
        if (kVisionShmPayloadFloatOff + float_bytes > header()->slot_stride) return false;
        auto* s = slot_mut(slot_idx);
        if (vision_shm_atomic_load_u32(&s->state) != kVisionSlotWriting ||
            vision_shm_atomic_load_u64(&s->generation) != expected_gen) {
            return false;
        }
        s->slot_magic = kVisionShmSlotMagic;
        s->n_tokens = n_tokens;
        s->nx = nx;
        s->ny = ny;
        s->n_embd = n_embd;
        s->payload_bytes = payload_bytes;
        s->payload_offset = header()->data_offset + static_cast<uint64_t>(slot_idx) * header()->slot_stride;
        std::memset(s->image_key_hex, 0, sizeof s->image_key_hex);
        if (image_key_hex16 != nullptr) {
            std::strncpy(s->image_key_hex, image_key_hex16, sizeof(s->image_key_hex) - 1u);
        }
        (void) vision_shm_atomic_update_bits_u32(
            &s->owner_flags, kVisionOwnerStreamAborted, kVisionOwnerStreaming);
        return true;
    }

    /// Signal producer-side abort on a streaming slot so any waiting consumer fails closed immediately.
    void mark_streaming_aborted(uint32_t slot_idx, uint64_t expected_gen) noexcept {
        if (!valid() || slot_idx >= header()->num_slots) return;
        auto* s = slot_mut(slot_idx);
        if (vision_shm_atomic_load_u64(&s->generation) != expected_gen) return;
        (void) vision_shm_atomic_fetch_or_u32(&s->owner_flags, kVisionOwnerStreamAborted);
    }

    /// Acquire a zero-copy read lease on a `READY` slot (or an in-flight `WRITING | kVisionOwnerStreaming`
    /// slot for streaming streaming ViT-to-LLM overlap), verifying generation, magic, CRCs, and bounds.
    bool acquire_read(uint32_t slot_idx,
                      uint64_t expected_gen,
                      int32_t expected_n_embd,
                      VisionShmReadView& out,
                      std::string& err) noexcept {
        err.clear();
        out = VisionShmReadView{};
        if (!valid() || slot_idx >= header()->num_slots) {
            err = "vision shm read slot out of range";
            return false;
        }
        auto* s = slot_mut(slot_idx);

        // Retry loop closes any exact-nanosecond WRITING -> READY transition without locking.
        for (int attempt = 0; attempt < 2; ++attempt) {
            const uint32_t st = vision_shm_atomic_load_u32(&s->state);
            const uint64_t gen = vision_shm_atomic_load_u64(&s->generation);
            if (gen != expected_gen) {
                err = "vision shm slot generation mismatch";
                return false;
            }
            if (st == kVisionSlotWriting) {
                const uint32_t of = vision_shm_atomic_load_u32(&s->owner_flags);
                if ((of & kVisionOwnerStreamAborted) != 0u) {
                    err = "vision shm streaming slot aborted by producer";
                    return false;
                }
                if ((of & kVisionOwnerStreaming) == 0u) {
                    err = "vision shm slot not ready or generation mismatch";
                    return false;
                }
                const uint32_t prev_r = vision_shm_atomic_fetch_add_u32(&s->readers_active, 1u);
                if (prev_r > 0u) {
                    (void) vision_shm_atomic_fetch_or_u32(&s->owner_flags, kVisionOwnerAmbiguousReader);
                }
                vision_shm_atomic_store_u32(&s->last_reader_pid, vision_shm_current_pid());
                vision_shm_atomic_store_u64(&s->updated_ns, vision_shm_monotonic_ns());
                const uint32_t st2 = vision_shm_atomic_load_u32(&s->state);
                const uint64_t gen2 = vision_shm_atomic_load_u64(&s->generation);
                if (gen2 != expected_gen || (st2 != kVisionSlotWriting && st2 != kVisionSlotReady)) {
                    (void) vision_shm_atomic_fetch_sub_u32(&s->readers_active, 1u);
                    err = "vision shm streaming slot recycled during acquire";
                    return false;
                }
                if (st2 == kVisionSlotReady) {
                    (void) vision_shm_atomic_fetch_sub_u32(&s->readers_active, 1u);
                    continue;  // Transitioned to READY; take full verified READY path.
                }
                auto fail_stream = [&](const char* msg) -> bool {
                    (void) vision_shm_atomic_fetch_sub_u32(&s->readers_active, 1u);
                    err = msg;
                    return false;
                };
                if (s->slot_magic != kVisionShmSlotMagic) return fail_stream("vision shm streaming slot magic mismatch");
                if (s->n_tokens < 1 || s->nx < 1 || s->ny < 1 ||
                    static_cast<int64_t>(s->nx) * s->ny != s->n_tokens || s->n_embd < 1) {
                    return fail_stream("vision shm streaming slot invalid preview grid");
                }
                if (expected_n_embd > 0 && s->n_embd != expected_n_embd) {
                    return fail_stream("vision shm streaming slot embedding width mismatch");
                }
                const uint64_t expected_slot_off =
                    header()->data_offset + static_cast<uint64_t>(slot_idx) * header()->slot_stride;
                const uint64_t float_bytes =
                    static_cast<uint64_t>(s->n_tokens) * static_cast<uint64_t>(s->n_embd) * sizeof(float);
                const uint64_t expected_payload = kVisionShmSve1HeaderBytes + float_bytes;
                if (s->payload_offset != expected_slot_off || s->payload_bytes != expected_payload ||
                    kVisionShmPayloadFloatOff + float_bytes > header()->slot_stride ||
                    expected_slot_off + kVisionShmPayloadFloatOff + float_bytes > total_bytes_) {
                    return fail_stream("vision shm streaming slot payload bounds violation");
                }
                const uint8_t* slot_base = base_ + expected_slot_off;
                out.slot_idx = slot_idx;
                out.generation = expected_gen;
                out.n_tokens = s->n_tokens;
                out.nx = s->nx;
                out.ny = s->ny;
                out.n_embd = s->n_embd;
                out.payload_bytes = expected_payload;
                out.slot_flags = 0u;
                out.sve1_bytes = slot_base + kVisionShmPayloadSve1Off;
                out.floats = reinterpret_cast<const float*>(slot_base + kVisionShmPayloadFloatOff);
                out.streaming_pending = true;
                return true;
            }
            if (st != kVisionSlotReady) {
                err = "vision shm slot not ready or generation mismatch";
                return false;
            }
            const uint32_t prev_r = vision_shm_atomic_fetch_add_u32(&s->readers_active, 1u);
            if (prev_r > 0u) {
                (void) vision_shm_atomic_fetch_or_u32(&s->owner_flags, kVisionOwnerAmbiguousReader);
            }
            vision_shm_atomic_store_u32(&s->last_reader_pid, vision_shm_current_pid());
            vision_shm_atomic_store_u64(&s->updated_ns, vision_shm_monotonic_ns());

            if (vision_shm_atomic_load_u32(&s->state) != kVisionSlotReady ||
                vision_shm_atomic_load_u64(&s->generation) != expected_gen) {
                (void) vision_shm_atomic_fetch_sub_u32(&s->readers_active, 1u);
                err = "vision shm slot recycled during acquire";
                return false;
            }
            if (!verify_ready_slot_locked_(s, slot_idx, expected_gen, expected_n_embd, out, err)) {
                (void) vision_shm_atomic_fetch_sub_u32(&s->readers_active, 1u);
                return false;
            }
            return true;
        }
        err = "vision shm slot state transition retry exhausted";
        return false;
    }

    /// Block with bounded backoff until a leased streaming slot transitions `WRITING -> READY`,
    /// then verify header CRC32, payload CRC32, and exact geometry match against preview.
    bool wait_streaming_slot_ready(uint32_t slot_idx,
                                   uint64_t expected_gen,
                                   int32_t expected_n_tokens,
                                   int32_t expected_nx,
                                   int32_t expected_ny,
                                   int32_t expected_n_embd,
                                   uint64_t timeout_ms,
                                   VisionShmReadView& out,
                                   std::string& err) noexcept {
        err.clear();
        out = VisionShmReadView{};
        if (!valid() || slot_idx >= header()->num_slots) {
            err = "vision shm wait slot out of range";
            return false;
        }
        auto* s = slot_mut(slot_idx);
        const auto t_start = std::chrono::steady_clock::now();
        uint64_t spins = 0u;
        for (;;) {
            const uint32_t st = vision_shm_atomic_load_u32(&s->state);
            const uint64_t gen = vision_shm_atomic_load_u64(&s->generation);
            if (gen != expected_gen) {
                err = "vision shm streaming slot generation changed while waiting";
                return false;
            }
            const uint32_t of = vision_shm_atomic_load_u32(&s->owner_flags);
            if ((of & kVisionOwnerStreamAborted) != 0u) {
                err = "vision shm streaming slot aborted by producer";
                return false;
            }
            if (st == kVisionSlotReady) {
                if (!verify_ready_slot_locked_(s, slot_idx, expected_gen, expected_n_embd, out, err)) {
                    return false;
                }
                if (out.n_tokens != expected_n_tokens || out.nx != expected_nx || out.ny != expected_ny) {
                    err = "vision shm streaming slot actual grid mismatch vs preview";
                    return false;
                }
                out.streaming_pending = false;
                return true;
            }
            if (st != kVisionSlotWriting) {
                err = "vision shm streaming slot entered unexpected state while waiting";
                return false;
            }
            ++spins;
            if (spins <= 256u) {
                std::this_thread::yield();
            } else {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
                if ((spins & 255u) == 0u) {
                    const uint32_t wpid = vision_shm_atomic_load_u32(&s->writer_pid);
                    if (wpid != 0u && !vision_shm_pid_alive(wpid)) {
                        err = "vision shm streaming writer PID died before READY";
                        return false;
                    }
                    const auto elapsed_ms = static_cast<uint64_t>(
                        std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - t_start)
                            .count());
                    if (elapsed_ms >= timeout_ms) {
                        err = "vision shm streaming slot timed out waiting for READY";
                        return false;
                    }
                }
            }
        }
    }

    bool verify_ready_slot_locked_(const VisionShmSlotDesc* s,
                                   uint32_t slot_idx,
                                   uint64_t expected_gen,
                                   int32_t expected_n_embd,
                                   VisionShmReadView& out,
                                   std::string& err) const noexcept {
        auto fail = [&](const char* msg) -> bool {
            err = msg;
            return false;
        };

        if (s->slot_magic != kVisionShmSlotMagic) return fail("vision shm slot magic mismatch");
        if (s->header_crc32 != vision_shm_compute_slot_header_crc32(*s, expected_gen)) {
            return fail("vision shm slot header CRC32 mismatch");
        }
        if (s->n_tokens < 1 || s->nx < 1 || s->ny < 1 ||
            static_cast<int64_t>(s->nx) * s->ny != s->n_tokens || s->n_embd < 1) {
            return fail("vision shm slot invalid token grid dimensions");
        }
        if (expected_n_embd > 0 && s->n_embd != expected_n_embd) {
            return fail("vision shm slot embedding width mismatch");
        }
        const uint64_t expected_slot_off = header()->data_offset + static_cast<uint64_t>(slot_idx) * header()->slot_stride;
        const uint64_t float_bytes = static_cast<uint64_t>(s->n_tokens) * static_cast<uint64_t>(s->n_embd) * sizeof(float);
        const uint64_t expected_payload = kVisionShmSve1HeaderBytes + float_bytes;
        if (s->payload_offset != expected_slot_off || s->payload_bytes != expected_payload ||
            kVisionShmPayloadFloatOff + float_bytes > header()->slot_stride ||
            expected_slot_off + kVisionShmPayloadFloatOff + float_bytes > total_bytes_) {
            return fail("vision shm slot payload bounds violation");
        }

        const uint8_t* slot_base = base_ + expected_slot_off;
        const uint8_t* sve1_ptr = slot_base + kVisionShmPayloadSve1Off;
        const float* float_ptr = reinterpret_cast<const float*>(slot_base + kVisionShmPayloadFloatOff);

        int32_t sve1_hdr[5] {};
        std::memcpy(sve1_hdr, sve1_ptr, sizeof sve1_hdr);
        if (sve1_hdr[0] != kVisionSve1Magic || sve1_hdr[1] != s->n_tokens ||
            sve1_hdr[2] != s->nx || sve1_hdr[3] != s->ny || sve1_hdr[4] != s->n_embd) {
            return fail("vision shm SVE1 header mismatch");
        }

        const bool ipc_only = (s->slot_flags & kVisionSlotFlagCudaIpcOnly) != 0u;
        if (ipc_only) {
            if ((s->slot_flags & kVisionSlotFlagHasCudaIpc) == 0u) {
                return fail("vision shm CUDA-IPC-only slot missing IPC handle flag");
            }
            const uint32_t got_crc = vision_shm_compute_payload_crc32(sve1_ptr, kVisionShmSve1HeaderBytes, true);
            if (got_crc != s->payload_sample_crc32) {
                return fail("vision shm CUDA-IPC-only SVE1 header CRC32 mismatch");
            }
        } else {
            const bool full_crc = (s->slot_flags & kVisionSlotFlagFullCrc32) != 0u;
            const uint32_t got_crc = vision_shm_compute_payload_crc32(sve1_ptr, static_cast<size_t>(expected_payload), full_crc);
            if (got_crc != s->payload_sample_crc32) {
                return fail("vision shm payload CRC32 mismatch");
            }
        }

        out.slot_idx = slot_idx;
        out.generation = expected_gen;
        out.n_tokens = s->n_tokens;
        out.nx = s->nx;
        out.ny = s->ny;
        out.n_embd = s->n_embd;
        out.payload_bytes = expected_payload;
        out.slot_flags = s->slot_flags;
        out.sve1_bytes = sve1_ptr;
        out.floats = float_ptr;
        std::memcpy(out.cuda_ipc_handle, s->cuda_ipc_handle, sizeof out.cuda_ipc_handle);
        std::memcpy(out.cuda_pci_bus_id, s->cuda_pci_bus_id, sizeof out.cuda_pci_bus_id);
        out.cuda_pci_bus_id[sizeof(out.cuda_pci_bus_id) - 1u] = '\0';
        out.cuda_byte_offset = s->cuda_byte_offset;
        out.cuda_alloc_bytes = s->cuda_alloc_bytes;
        out.cuda_device_ord = s->cuda_device_ord;
        out.cuda_ipc_pid = s->cuda_ipc_pid;
        out.streaming_pending = false;
        return true;
    }

    void release_read(uint32_t slot_idx) noexcept {
        if (!valid() || slot_idx >= header()->num_slots) return;
        auto* s = slot_mut(slot_idx);
        // Lock-free saturating decrement: prevents transient 0 -> 0xFFFFFFFF wrap on double-release.
        uint32_t cur = vision_shm_atomic_load_u32(&s->readers_active);
        while (cur > 0u) {
            if (vision_shm_atomic_cas_u32(&s->readers_active, cur, cur - 1u)) {
                if (cur == 1u) {
                    vision_shm_atomic_store_u32(&s->last_reader_pid, 0u);
                }
                break;
            }
        }
    }

    /// Release an unpinned `READY` or aborted `WRITING` slot back to `FREE` when 0 readers remain.
    bool release_slot(uint32_t slot_idx, uint64_t expected_gen) noexcept {
        if (!valid() || slot_idx >= header()->num_slots) return false;
        auto* s = slot_mut(slot_idx);
        if (vision_shm_atomic_load_u64(&s->generation) != expected_gen) return false;
        (void) vision_shm_atomic_fetch_and_u32(&s->owner_flags, ~kVisionOwnerCachePinned);
        const uint32_t st = vision_shm_atomic_load_u32(&s->state);
        if (st != kVisionSlotReady && st != kVisionSlotWriting) return false;
        if (vision_shm_atomic_load_u32(&s->readers_active) != 0u) {
            if (st == kVisionSlotWriting) {
                (void) vision_shm_atomic_update_bits_u32(
                    &s->owner_flags, kVisionOwnerCachePinned, kVisionOwnerStreamAborted);
            }
            return false;
        }
        uint32_t expected = st;
        if (!vision_shm_atomic_cas_u32(&s->state, expected, kVisionSlotReclaiming)) return false;
        if (vision_shm_atomic_load_u32(&s->readers_active) != 0u) {
            vision_shm_atomic_store_u32(&s->state, st);
            return false;
        }
        (void) vision_shm_atomic_fetch_add_u64(&s->generation, 1ull);
        vision_shm_atomic_store_u32(&s->writer_pid, 0u);
        vision_shm_atomic_store_u32(&s->owner_flags, 0u);
        vision_shm_atomic_store_u64(&s->updated_ns, vision_shm_monotonic_ns());
        vision_shm_atomic_store_u32(&s->state, kVisionSlotFree);
        return true;
    }

    void close() noexcept {
#if !defined(_WIN32)
        if (base_ != nullptr) {
            ::munmap(base_, static_cast<size_t>(total_bytes_));
            base_ = nullptr;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        if (is_owner_) {
            unlink_backing();
        }
#endif
        total_bytes_ = 0ull;
        is_owner_ = false;
    }

    bool valid() const noexcept { return base_ != nullptr && total_bytes_ >= kVisionShmRingHeaderBytes; }
    uint8_t* raw_base() const noexcept { return base_; }
    uint64_t total_bytes() const noexcept { return total_bytes_; }
    uint64_t ring_uuid() const noexcept { return ring_uuid_; }
    const std::string& ring_spec() const noexcept { return ring_spec_; }
    const std::string& posix_shm_name() const noexcept { return posix_shm_name_; }
    const VisionShmRingHeader* header() const noexcept { return reinterpret_cast<const VisionShmRingHeader*>(base_); }
    VisionShmRingHeader* header_mut() noexcept { return reinterpret_cast<VisionShmRingHeader*>(base_); }
    const VisionShmSlotDesc* slot(uint32_t idx) const noexcept {
        return reinterpret_cast<const VisionShmSlotDesc*>(base_ + kVisionShmRingHeaderBytes + static_cast<size_t>(idx) * kVisionShmSlotDescBytes);
    }
    VisionShmSlotDesc* slot_mut(uint32_t idx) noexcept {
        return reinterpret_cast<VisionShmSlotDesc*>(base_ + kVisionShmRingHeaderBytes + static_cast<size_t>(idx) * kVisionShmSlotDescBytes);
    }

private:
    void unlink_backing() noexcept {
#if !defined(_WIN32)
        if (!posix_shm_name_.empty()) {
            ::shm_unlink(posix_shm_name_.c_str());
            posix_shm_name_.clear();
        }
        if (!file_path_.empty()) {
            ::unlink(file_path_.c_str());
            file_path_.clear();
        }
#endif
    }

    uint8_t*    base_ = nullptr;
    uint64_t    total_bytes_ = 0ull;
    uint64_t    ring_uuid_ = 0ull;
    int         fd_ = -1;
    bool        keep_fd_open_ = false;
    bool        is_owner_ = false;
    std::string ring_spec_;
    std::string posix_shm_name_;
    std::string file_path_;
};

// =================================================================================================
// 6. `strata-vision` Producer Sidecar Hook (Zero-Copy SHM + Optional Same-GPU CUDA IPC Export)
// =================================================================================================

namespace detail {

inline std::shared_ptr<VisionShmRing> producer_cached_ring(const std::string& ring_spec, std::string& err) {
    static std::mutex mu;
    static std::unordered_map<std::string, std::shared_ptr<VisionShmRing>> cache;
    std::lock_guard<std::mutex> lk(mu);
    auto it = cache.find(ring_spec);
    if (it != cache.end() && it->second && it->second->valid()) {
        return it->second;
    }
    auto ring = VisionShmRing::attach(ring_spec, err);
    if (ring) {
        if (cache.size() >= 8u) cache.clear();
        cache[ring_spec] = ring;
    }
    return ring;
}

#if STRATA_VISION_SHM_HAS_CUDA
struct ScopedCudaDevice {
    int  prev = -1;
    bool switched = false;

    explicit ScopedCudaDevice(int dev) noexcept {
        if (dev >= 0 && cudaGetDevice(&prev) == cudaSuccess && prev != dev) {
            if (cudaSetDevice(dev) == cudaSuccess) {
                switched = true;
            } else {
                (void) cudaGetLastError();
            }
        }
    }

    ~ScopedCudaDevice() noexcept {
        if (switched && prev >= 0) {
            (void) cudaSetDevice(prev);
            (void) cudaGetLastError();
        }
    }

    ScopedCudaDevice(const ScopedCudaDevice&) = delete;
    ScopedCudaDevice& operator=(const ScopedCudaDevice&) = delete;
};

struct ProducerCudaIpcPool {
    struct Slab {
        void*    d_ptr = nullptr;
        size_t   cap_bytes = 0u;
        int      dev = -1;
        uint8_t  handle[64] {};
        char     pci_bus_id[16] {};
        bool     handle_ok = false;
    };
    std::mutex mu;
    std::unordered_map<uint32_t, Slab> slabs;
    bool probed_unsupported = false;

    ~ProducerCudaIpcPool() {
        int cur_dev = -1;
        if (cudaGetDevice(&cur_dev) == cudaErrorCudartUnloading) return;
        for (auto& kv : slabs) {
            if (kv.second.d_ptr != nullptr) {
                const ScopedCudaDevice on_slab(kv.second.dev);
                (void) cudaDeviceSynchronize();
                (void) cudaFree(kv.second.d_ptr);
                (void) cudaGetLastError();
            }
        }
    }

    bool try_export(uint32_t slot_idx,
                    const float* d_src,
                    size_t n_bytes,
                    const char* consumer_pci_bus_id,
                    VisionShmCudaExportInfo& out,
                    bool* out_same_gpu_verified = nullptr) noexcept {
        out = VisionShmCudaExportInfo{};
        if (out_same_gpu_verified != nullptr) *out_same_gpu_verified = false;
        if (d_src == nullptr || n_bytes == 0u || !vision_cuda_ipc_enabled() || vision_cuda_ipc_wsl2_dxg_present()) {
            return false;
        }
        std::lock_guard<std::mutex> lk(mu);
        if (probed_unsupported) return false;
        int dev = -1;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
            (void) cudaGetLastError();
            return false;
        }
        char my_pci[16] {};
        if (cudaDeviceGetPCIBusId(my_pci, sizeof my_pci, dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        size_t consumer_pci_len = 0u;
        if (consumer_pci_bus_id != nullptr) {
            while (consumer_pci_len < 16u && consumer_pci_bus_id[consumer_pci_len] != '\0') {
                ++consumer_pci_len;
            }
        }
        const bool has_consumer_pci = (consumer_pci_len > 0u);
        const std::string_view consumer_pci_sv =
            has_consumer_pci ? std::string_view(consumer_pci_bus_id, consumer_pci_len) : std::string_view{};
        const std::string_view my_pci_sv(my_pci, ::strnlen(my_pci, sizeof my_pci));
        const bool same_gpu_verified =
            has_consumer_pci && vision_cuda_ipc_same_gpu_allowed(true, false, my_pci_sv, consumer_pci_sv);
        if (has_consumer_pci && !same_gpu_verified) {
            return false;
        }
        auto& slab = slabs[slot_idx];
        if (slab.d_ptr == nullptr || slab.cap_bytes < n_bytes || slab.dev != dev) {
            if (slab.d_ptr != nullptr) {
                {
                    const ScopedCudaDevice on_old(slab.dev);
                    (void) cudaDeviceSynchronize();
                    (void) cudaFree(slab.d_ptr);
                    (void) cudaGetLastError();
                }
                slab = Slab{};
            }
            const ScopedCudaDevice on_new(dev);
            if (cudaMalloc(&slab.d_ptr, n_bytes) != cudaSuccess) {
                (void) cudaGetLastError();
                slab.d_ptr = nullptr;
                return false;
            }
            cudaIpcMemHandle_t h {};
            const cudaError_t herr = cudaIpcGetMemHandle(&h, slab.d_ptr);
            if (herr != cudaSuccess) {
                (void) cudaFree(slab.d_ptr);
                (void) cudaGetLastError();
                slab = Slab{};
                if (herr == cudaErrorNotSupported || herr == cudaErrorNotPermitted) {
                    probed_unsupported = true;
                }
                return false;
            }
            slab.cap_bytes = n_bytes;
            slab.dev = dev;
            std::memcpy(slab.handle, &h, sizeof slab.handle);
            std::memcpy(slab.pci_bus_id, my_pci, sizeof slab.pci_bus_id);
            slab.handle_ok = true;
        }
        const ScopedCudaDevice on_dev(dev);
        if (cudaMemcpy(slab.d_ptr, d_src, n_bytes, cudaMemcpyDeviceToDevice) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        if (cudaDeviceSynchronize() != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        out.valid = true;
        std::memcpy(out.handle, slab.handle, sizeof out.handle);
        std::memcpy(out.pci_bus_id, slab.pci_bus_id, sizeof out.pci_bus_id);
        out.byte_offset = 0ull;
        out.alloc_bytes = slab.cap_bytes;
        out.device_ord = dev;
        out.pid = vision_shm_current_pid();
        if (out_same_gpu_verified != nullptr) *out_same_gpu_verified = same_gpu_verified;
        return true;
    }
};

struct ProducerPinnedD2hStaging {
    std::mutex mu;
    void* h_pinned = nullptr;
    size_t cap_bytes = 0u;

    ~ProducerPinnedD2hStaging() {
        int cur = -1;
        if (cudaGetDevice(&cur) == cudaErrorCudartUnloading) return;
        if (h_pinned != nullptr) {
            (void) cudaFreeHost(h_pinned);
            h_pinned = nullptr;
            cap_bytes = 0u;
        }
    }

    bool copy_to_shm(uint8_t* dst_shm, const float* d_src, size_t n_bytes, std::string& err) noexcept {
        if (dst_shm == nullptr || d_src == nullptr || n_bytes == 0u) return false;
        std::lock_guard<std::mutex> lk(mu);
        if (h_pinned == nullptr || cap_bytes < n_bytes) {
            if (h_pinned != nullptr) {
                (void) cudaFreeHost(h_pinned);
                h_pinned = nullptr;
                cap_bytes = 0u;
            }
            void* p = nullptr;
            if (cudaHostAlloc(&p, n_bytes, cudaHostAllocPortable) == cudaSuccess && p != nullptr) {
                h_pinned = p;
                cap_bytes = n_bytes;
            } else {
                (void) cudaGetLastError();
            }
        }
        if (h_pinned != nullptr) {
            const cudaError_t e = cudaMemcpy(h_pinned, d_src, n_bytes, cudaMemcpyDeviceToHost);
            if (e != cudaSuccess) {
                err = std::string("vision shm pinned D2H failed: ") + cudaGetErrorString(e);
                (void) cudaGetLastError();
                return false;
            }
            std::memcpy(dst_shm, h_pinned, n_bytes);
            return true;
        }
        const cudaError_t e = cudaMemcpy(dst_shm, d_src, n_bytes, cudaMemcpyDeviceToHost);
        if (e != cudaSuccess) {
            err = std::string("vision shm direct D2H failed: ") + cudaGetErrorString(e);
            (void) cudaGetLastError();
            return false;
        }
        return true;
    }
};

inline ProducerCudaIpcPool& producer_cuda_ipc_pool() {
    static ProducerCudaIpcPool pool;
    return pool;
}

inline ProducerPinnedD2hStaging& producer_pinned_d2h_staging() {
    static ProducerPinnedD2hStaging staging;
    return staging;
}
#endif

}  // namespace detail

/// Hook called from `terminal/tools/vision/own/own_reader.cpp` (<=4-line hook).
/// Returns `false` when `out` is a normal filesystem path (leaving upstream `fopen` untouched).
/// Returns `true` when `out` targets a `shm://` slot (sets `err` non-empty on write failure).
inline bool vision_shm_try_write_out(const std::string& out,
                                     const std::string& default_out_shm,
                                     const std::vector<float>& rows,
                                     int n_tokens,
                                     int nx,
                                     int ny,
                                     int out_dim,
                                     std::string& err,
                                     const float* d_rows_opt = nullptr) {
    err.clear();
    const std::string target = is_vision_shm_uri(out)
                                   ? out
                                   : (!default_out_shm.empty() && is_vision_shm_uri(default_out_shm) ? default_out_shm : std::string());
    if (target.empty()) return false;
    if (!vision_shm_ipc_enabled() && default_out_shm.empty()) return false;

    std::vector<VisionShmSlotUri> refs;
    if (!parse_vision_shm_uri(target, refs, err) || refs.size() != 1u) {
        if (err.empty()) err = "expected single shm:// slot URI for ENC output";
        return true;
    }
    auto ring = detail::producer_cached_ring(refs[0].ring_spec, err);
    if (!ring) return true;

    if (n_tokens < 1 || out_dim < 1 || nx < 1 || ny < 1 ||
        static_cast<int64_t>(nx) * static_cast<int64_t>(ny) != static_cast<int64_t>(n_tokens) ||
        static_cast<uint64_t>(n_tokens) > (static_cast<uint64_t>(SIZE_MAX) / sizeof(float)) / static_cast<uint64_t>(out_dim)) {
        err = "invalid vision shm output geometry";
        return true;
    }

    VisionShmCudaExportInfo cuda_info{};
    bool same_gpu_verified = false;
#if STRATA_VISION_SHM_HAS_CUDA
    if (d_rows_opt != nullptr && vision_cuda_ipc_enabled()) {
        const size_t n_bytes = static_cast<size_t>(n_tokens) * static_cast<size_t>(out_dim) * sizeof(float);
        (void) detail::producer_cuda_ipc_pool().try_export(
            refs[0].slot_idx, d_rows_opt, n_bytes, ring->header()->consumer_pci_bus_id,
            cuda_info, &same_gpu_verified);
    }
    const bool want_ipc_only = vision_zero_copy_out_enabled() && cuda_info.valid && same_gpu_verified;
    if (want_ipc_only) {
        static std::atomic<bool> s_logged_zc_ipc{false};
        if (!s_logged_zc_ipc.exchange(true, std::memory_order_relaxed)) {
            std::fprintf(stderr,
                         "[strata-agx] vision_zero_copy_out: CUDA-IPC-only SHM publication active (dev=%d, pci=%s)\n",
                         cuda_info.device_ord, cuda_info.pci_bus_id);
        }
        (void) ring->write_slot(
            refs[0].slot_idx, refs[0].generation, nullptr,
            static_cast<int32_t>(n_tokens), static_cast<int32_t>(nx),
            static_cast<int32_t>(ny), static_cast<int32_t>(out_dim),
            err, &cuda_info, nullptr, vision_shm_full_crc_enabled(), /*cuda_ipc_only=*/true);
        return true;
    }
    if (rows.empty() && d_rows_opt != nullptr) {
        (void) ring->write_slot_from_device(
            refs[0].slot_idx, refs[0].generation, d_rows_opt,
            static_cast<int32_t>(n_tokens), static_cast<int32_t>(nx),
            static_cast<int32_t>(ny), static_cast<int32_t>(out_dim),
            [](uint8_t* dst, const float* src, size_t nbytes, std::string& cerr) noexcept {
                return detail::producer_pinned_d2h_staging().copy_to_shm(dst, src, nbytes, cerr);
            },
            err, cuda_info.valid ? &cuda_info : nullptr, nullptr, vision_shm_full_crc_enabled());
        return true;
    }
#else
    (void) d_rows_opt;
    (void) same_gpu_verified;
#endif
    (void) ring->write_slot(
        refs[0].slot_idx, refs[0].generation, rows.data(),
        static_cast<int32_t>(n_tokens), static_cast<int32_t>(nx),
        static_cast<int32_t>(ny), static_cast<int32_t>(out_dim),
        err, cuda_info.valid ? &cuda_info : nullptr, nullptr, vision_shm_full_crc_enabled());
    return true;
}

}  // namespace strata::agx

#ifdef STRATA_VIT_CUDA
#define STRATA_AGX_VISION_SHM_GPU_PTR(gpu_ptr) ((gpu_ptr) ? (gpu_ptr)->cuda_last_output() : nullptr)
#else
#define STRATA_AGX_VISION_SHM_GPU_PTR(gpu_ptr) (nullptr)
#endif
