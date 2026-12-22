// src/agx/core/conv_cache_agx.cpp - Strata-AGX Lane C Conversation / NVMe v2 / WSL2 Safety / Merkle sidecar.
//
// Implements:
//   - A-04: WSL2/WDDM (/dev/dxg) overflow-safe, bounds-checked resolve_host_cpu_ptr()
//   - A-05: ConversationBuffer NO_MLOCK / NOHUGEPAGE (strictly ZERO destructive MADV_DONTNEED on heap slabs)
//   - A-14a: STRATA_HOST_CCD0_AFFINITY host-thread CCD0 affinity apply/restore
//   - A-18: STRSESS\x02 detection, COMPAT01 namespace hashing, and TbwWriteGovernor admission
//   - A-19: AVX2 MerkleCursor lookup index, Immutable-Base KV dedup (reconciled with CKPT_COW), BaseClone singleflight
#include "strata/agx/dispatch_conv_mtp.hpp"
#include "strata/agx/core/conversation_spill_nvme.hpp"
#include "strata/core/layer.hpp"

#include <algorithm>
#include <cstring>
#include <limits>
#include <mutex>

#if defined(__linux__)
#include <sched.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace strata::agx::lane_c {
namespace {

const uint8_t* host_pool_origin(const strata::core::QsaState& st) noexcept {
    if (st.host.k_q != nullptr) return reinterpret_cast<const uint8_t*>(st.host.k_q);
    if (st.host.k_q4 != nullptr) return reinterpret_cast<const uint8_t*>(st.host.k_q4);
    return reinterpret_cast<const uint8_t*>(st.host.k_pool);
}

struct TbwGovernorHolder {
    std::mutex mu;
    strata::agx::nvme::TbwWriteGovernor gov{[] {
        auto cfg = strata::agx::nvme::TbwWriteGovernor::Config::from_env();
        const auto& f = flags();
        if (f.tbw_soft_gb > 0) cfg.soft_bytes_per_day = static_cast<uint64_t>(f.tbw_soft_gb) * 1000ULL * 1000ULL * 1000ULL;
        if (f.tbw_hard_gb > 0) cfg.hard_bytes_per_day = static_cast<uint64_t>(f.tbw_hard_gb) * 1000ULL * 1000ULL * 1000ULL;
        return cfg;
    }()};
};

TbwGovernorHolder& global_tbw_governor() {
    static TbwGovernorHolder h;
    return h;
}

#if defined(__linux__)
struct Ccd0AffinityState {
    std::mutex mu;
    bool has_original = false;
    cpu_set_t original{};
};

Ccd0AffinityState& ccd0_state() {
    static Ccd0AffinityState s;
    return s;
}
#endif

}  // namespace

// ============================================================================
// A-04: WSL2/WDDM host_device_base -> host_cpu_base translator
// ============================================================================

uint8_t* resolve_host_cpu_ptr(const strata::core::QsaState& st,
                              size_t part,
                              const void* pool_ptr,
                              size_t at,
                              size_t n) noexcept {
    if (part >= 4u || st.kv_mode == 0 || !st.host.present() || pool_ptr == nullptr) return nullptr;
    uint8_t* const cpu_base = st.host_cpu_base;
    const uint8_t* const dev_base = (st.host_device_base != nullptr) ? st.host_device_base : host_pool_origin(st);
    const size_t alloc_bytes = st.host_allocation_bytes;
    if (cpu_base == nullptr || dev_base == nullptr || alloc_bytes == 0) return nullptr;

    const uintptr_t p_addr = reinterpret_cast<uintptr_t>(pool_ptr);
    const uintptr_t d_addr = reinterpret_cast<uintptr_t>(dev_base);
    const uintptr_t c_addr = reinterpret_cast<uintptr_t>(cpu_base);

    size_t base_off = 0;
    if (p_addr >= d_addr && (p_addr - d_addr) <= alloc_bytes) {
        base_off = static_cast<size_t>(p_addr - d_addr);
    } else if (p_addr >= c_addr && (p_addr - c_addr) <= alloc_bytes) {
        base_off = static_cast<size_t>(p_addr - c_addr);
    } else {
        return nullptr;
    }

    if (at > alloc_bytes - base_off) return nullptr;
    const size_t total_off = base_off + at;
    if (n > alloc_bytes - total_off) return nullptr;
    return cpu_base + total_off;
}

// ============================================================================
// A-05: ConversationBuffer NO_MLOCK / NOHUGEPAGE (zero MADV_DONTNEED heap-wipe)
// ============================================================================

void conv_buffer_on_alloc(void* ptr, size_t bytes) noexcept {
    if (ptr == nullptr || bytes == 0) return;
#if defined(__linux__)
    const auto& f = flags();
#if defined(MADV_NOHUGEPAGE)
    if (f.conv_nohugepage || f.segpool_v2) {
        (void) ::madvise(ptr, bytes, MADV_NOHUGEPAGE);
    }
#endif
    if (!f.conv_no_mlock && !f.segpool_v2) {
        // Default upstream path leaves mlock untouched unless explicitly configured.
        (void) ptr;
        (void) bytes;
    }
#else
    (void) ptr;
    (void) bytes;
#endif
}

void conv_buffer_on_dealloc(void* ptr, size_t bytes) noexcept {
    // CRITICAL INVARIANT (A-05):
    // NEVER call madvise(MADV_DONTNEED) on ConversationBuffer heap allocations here!
    // Allocations < SegmentPool::min_alloc share jemalloc/glibc slabs with libcuda stream
    // semaphores and malloc headers; MADV_DONTNEED rounds up to PAGE_SIZE and zero-wipes live
    // neighboring objects (causing Ada Xid 31 HUBCLIENT_FE @ 0x0 and Ampere glibc SIGABRT).
    (void) ptr;
    (void) bytes;
}

// ============================================================================
// A-19: MerkleCursor + Immutable-Base KV Dedup + BaseClone Singleflight
// ============================================================================

void conv_cache_on_destroy(const strata::core::ConversationCache& cache) noexcept {
    (void) conv_cache_ext_table().erase(&cache);
}

void conv_cache_record_merkle(const strata::core::ConversationCache& cache,
                              uint64_t merkle_hk,
                              uint64_t serial,
                              size_t prefix_tokens,
                              bool ckpt_cow_shared) {
    if (merkle_hk == 0 || serial == 0) return;
    auto ext = conv_cache_ext_table().get_or_create(&cache);
    std::lock_guard<std::mutex> lk(ext->mu);
    ext->merkle_serial_index[merkle_hk] = serial;
    auto& rec = ext->base_dedup[merkle_hk];
    rec.base_hash = merkle_hk;
    rec.serial = serial;
    rec.prefix_tokens = prefix_tokens;
    rec.ckpt_cow_shared = ckpt_cow_shared;
    ++rec.hits;
}

bool conv_cache_lookup_merkle(const strata::core::ConversationCache& cache,
                              uint64_t merkle_hk,
                              uint64_t& out_serial) {
    out_serial = 0;
    if (merkle_hk == 0) return false;
    auto ext = conv_cache_ext_table().find(&cache);
    if (!ext) return false;
    std::lock_guard<std::mutex> lk(ext->mu);
    auto it = ext->merkle_serial_index.find(merkle_hk);
    if (it == ext->merkle_serial_index.end()) {
        ++ext->merkle_misses;
        return false;
    }
    ++ext->merkle_hits;
    out_serial = it->second;
    return true;
}

bool base_clone_singleflight_acquire(const strata::core::ConversationCache& cache,
                                     uint64_t base_key,
                                     std::shared_ptr<BaseCloneFlight>& out_flight,
                                     uint64_t& out_result_serial,
                                     std::string& err) {
    out_flight.reset();
    out_result_serial = 0;
    if (!flags().base_clone_singleflight || base_key == 0) {
        return true;  // disabled: every caller proceeds independently
    }
    auto ext = conv_cache_ext_table().get_or_create(&cache);
    std::shared_ptr<BaseCloneFlight> existing;
    {
        std::lock_guard<std::mutex> lk(ext->mu);
        auto it = ext->singleflight.find(base_key);
        if (it == ext->singleflight.end()) {
            auto f = std::make_shared<BaseCloneFlight>();
            ext->singleflight[base_key] = f;
            out_flight = std::move(f);
            return true;  // leader
        }
        existing = it->second;
        ++ext->singleflight_coalesced;
    }
    std::unique_lock<std::mutex> flk(existing->mu);
    existing->cv.wait(flk, [&] { return existing->done; });
    out_result_serial = existing->result_serial;
    if (!existing->ok) err = existing->error;
    return false;  // follower coalesced onto leader
}

void base_clone_singleflight_complete(const strata::core::ConversationCache& cache,
                                      uint64_t base_key,
                                      const std::shared_ptr<BaseCloneFlight>& flight,
                                      bool ok,
                                      uint64_t result_serial,
                                      const std::string& err) {
    if (!flight) return;
    {
        std::lock_guard<std::mutex> flk(flight->mu);
        flight->done = true;
        flight->ok = ok;
        flight->result_serial = result_serial;
        flight->error = err;
    }
    flight->cv.notify_all();
    if (auto ext = conv_cache_ext_table().find(&cache)) {
        std::lock_guard<std::mutex> lk(ext->mu);
        auto it = ext->singleflight.find(base_key);
        if (it != ext->singleflight.end() && it->second == flight) {
            ext->singleflight.erase(it);
        }
    }
}

// ============================================================================
// A-18: STRSESS v2 Magic / TBW Write Governor / COMPAT01 Namespace Hash
// ============================================================================

bool conv_file_is_v2_magic(const void* header_8b) noexcept {
    return header_8b != nullptr && std::memcmp(header_8b, strata::agx::nvme::kStrSessV2Magic, 8) == 0;
}

bool conv_file_v2_write_allowed(size_t payload_bytes, std::string& reason) {
    if (!flags().nvme_persist && !flags().nvme_delta_v2) return true;
    auto& h = global_tbw_governor();
    std::lock_guard<std::mutex> lk(h.mu);
    const bool ok = h.gov.try_reserve(strata::agx::nvme::NvmeWriteReason::Eviction,
                                      static_cast<uint64_t>(payload_bytes),
                                      0, 0, flags().nvme_delta_v2, false);
    if (!ok) reason = "nvme tbw governor paused write (graceful RAM-only fallback)";
    return ok;
}

void conv_file_v2_note_write(size_t payload_bytes) {
    auto& h = global_tbw_governor();
    std::lock_guard<std::mutex> lk(h.mu);
    h.gov.commit_bytes(static_cast<uint64_t>(payload_bytes), static_cast<uint64_t>(payload_bytes), false);
}

uint64_t conv_file_compat01_namespace_hash(uint64_t model_fp, uint64_t config_fp, const char* /*compat_tag*/) noexcept {
    const std::string hex16 = strata::agx::nvme::compat01_key_hex16(model_fp, config_fp);
    uint64_t out = 0;
    for (char c : hex16) {
        out <<= 4;
        if (c >= '0' && c <= '9') out |= static_cast<uint64_t>(c - '0');
        else if (c >= 'a' && c <= 'f') out |= static_cast<uint64_t>(10 + (c - 'a'));
    }
    return out;
}

// ============================================================================
// A-14a: STRATA_HOST_CCD0_AFFINITY (Ryzen dual-CCD host thread pinning)
// ============================================================================

bool session_apply_host_ccd0_affinity() noexcept {
    if (!flags().host_ccd0_affinity) return false;
#if defined(__linux__)
    auto& st = ccd0_state();
    std::lock_guard<std::mutex> lk(st.mu);
    cpu_set_t cur{};
    CPU_ZERO(&cur);
    if (::sched_getaffinity(0, sizeof(cur), &cur) != 0) return false;
    if (!st.has_original) {
        st.original = cur;
        st.has_original = true;
    }
    const long nproc = ::sysconf(_SC_NPROCESSORS_CONF);
    const int half = (nproc >= 16) ? static_cast<int>(nproc / 4) : 0;
    if (half <= 0) return false;
    // Pin host loop onto CCD0 logical CPUs [0..half) U [nproc/2 .. nproc/2 + half) intersected with cur.
    cpu_set_t target{};
    CPU_ZERO(&target);
    int added = 0;
    for (int c = 0; c < half && c < CPU_SETSIZE; ++c) {
        if (CPU_ISSET(c, &cur)) { CPU_SET(c, &target); ++added; }
    }
    const int smt_base = static_cast<int>(nproc / 2);
    for (int c = smt_base; c < smt_base + half && c < CPU_SETSIZE; ++c) {
        if (CPU_ISSET(c, &cur)) { CPU_SET(c, &target); ++added; }
    }
    if (added == 0) return false;
    return ::sched_setaffinity(0, sizeof(target), &target) == 0;
#else
    return false;
#endif
}

void session_restore_host_ccd0_affinity() noexcept {
#if defined(__linux__)
    auto& st = ccd0_state();
    std::lock_guard<std::mutex> lk(st.mu);
    if (st.has_original) {
        (void) ::sched_setaffinity(0, sizeof(st.original), &st.original);
        st.has_original = false;
    }
#endif
}

}  // namespace strata::agx::lane_c
