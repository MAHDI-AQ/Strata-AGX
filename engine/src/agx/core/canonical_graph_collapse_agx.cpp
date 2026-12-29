// src/agx/core/canonical_graph_collapse_agx.cpp - Lock-free per-slot pad registry and telemetry
// for STRATA_GRAPH_KEY_COLLAPSE=2 (canonical uniform-width group bucketing, default=0).

#include "strata/agx/canonical_graph_collapse.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>

namespace strata::agx {
namespace {

// Single-word atomic packing layout (zero locks, zero torn reads, portable std::atomic<uint64_t>):
//   bit  0      : valid flag (1 = active)
//   bits 1..6   : real_rows   (6 bits, range 1..63)
//   bits 7..12  : padded_rows (6 bits, range 1..63)
//   bits 13..63 : anchor_pos  (51 bits, range 0 .. (2^51 - 1))
constexpr uint64_t kValidBit       = 1ull;
constexpr int      kRealShift      = 1;
constexpr int      kPadShift       = 7;
constexpr int      kPosShift       = 13;
constexpr uint64_t kRowsMask       = 63ull;
constexpr int64_t  kMaxAnchorPos   = (1LL << 50) - 1LL;

struct alignas(64) CanonicalPadSlot {
    std::atomic<uint64_t> packed{0ull};
};

std::array<CanonicalPadSlot, static_cast<size_t>(kCanonicalMaxSlots)> g_pad_slots{};

std::atomic<uint64_t> g_groups_padded{0ull};
std::atomic<uint64_t> g_pad_rows_total{0ull};
std::atomic<uint64_t> g_unique_bkeys{0ull};
std::atomic<uint64_t> g_unique_dkeys{0ull};
std::atomic<bool>     g_logged_mode2{false};

inline bool valid_slot(int slot_id) noexcept {
    return slot_id >= 0 && slot_id < kCanonicalMaxSlots;
}

inline uint64_t pack_entry(int64_t anchor_pos, int real_rows, int padded_rows) noexcept {
    if (anchor_pos < 0 || anchor_pos > kMaxAnchorPos) return 0ull;
    if (real_rows < 1 || real_rows > 63 || padded_rows < real_rows || padded_rows > 63) return 0ull;
    return kValidBit |
           ((static_cast<uint64_t>(real_rows) & kRowsMask) << kRealShift) |
           ((static_cast<uint64_t>(padded_rows) & kRowsMask) << kPadShift) |
           (static_cast<uint64_t>(anchor_pos) << kPosShift);
}

inline int64_t unpack_pos(uint64_t w) noexcept {
    return static_cast<int64_t>(w >> kPosShift);
}

inline int unpack_real_rows(uint64_t w) noexcept {
    return static_cast<int>((w >> kRealShift) & kRowsMask);
}

}  // namespace

void canonical_pad_record_slot_agx(int slot_id, int64_t anchor_pos, int real_rows, int padded_rows) noexcept {
    if (!valid_slot(slot_id)) return;
    const uint64_t w = pack_entry(anchor_pos, real_rows, padded_rows);
    g_pad_slots[static_cast<size_t>(slot_id)].packed.store(w, std::memory_order_release);
}

void canonical_pad_clear_slot_agx(int slot_id) noexcept {
    if (!valid_slot(slot_id)) return;
    g_pad_slots[static_cast<size_t>(slot_id)].packed.store(0ull, std::memory_order_release);
}

int canonical_pad_query_real_rows_agx(int slot_id, int64_t anchor_pos, int observed_n_rows) noexcept {
    if (!valid_slot(slot_id) || observed_n_rows <= 0) return observed_n_rows;
    const uint64_t w = g_pad_slots[static_cast<size_t>(slot_id)].packed.load(std::memory_order_acquire);
    if ((w & kValidBit) == 0ull) return observed_n_rows;
    if (unpack_pos(w) != anchor_pos) return observed_n_rows;
    const int real_r = unpack_real_rows(w);
    return (real_r >= 1) ? (std::min)(real_r, observed_n_rows) : observed_n_rows;
}

int canonical_pad_consume_real_rows_agx(int slot_id, int64_t anchor_pos, int observed_n_rows) noexcept {
    if (!valid_slot(slot_id) || observed_n_rows <= 0) return observed_n_rows;
    auto& slot = g_pad_slots[static_cast<size_t>(slot_id)].packed;
    uint64_t w = slot.load(std::memory_order_acquire);
    while ((w & kValidBit) != 0ull) {
        if (unpack_pos(w) != anchor_pos) {
            return observed_n_rows;
        }
        if (slot.compare_exchange_weak(w, 0ull, std::memory_order_acq_rel, std::memory_order_acquire)) {
            const int real_r = unpack_real_rows(w);
            return (real_r >= 1) ? (std::min)(real_r, observed_n_rows) : observed_n_rows;
        }
    }
    return observed_n_rows;
}

void canonical_pad_reset_all_for_tests_agx() noexcept {
    for (auto& s : g_pad_slots) {
        s.packed.store(0ull, std::memory_order_release);
    }
    g_groups_padded.store(0ull, std::memory_order_relaxed);
    g_pad_rows_total.store(0ull, std::memory_order_relaxed);
    g_unique_bkeys.store(0ull, std::memory_order_relaxed);
    g_unique_dkeys.store(0ull, std::memory_order_relaxed);
}

void canonical_telemetry_note_group_padded_agx(int pad_rows) noexcept {
    if (pad_rows <= 0) return;
    g_groups_padded.fetch_add(1ull, std::memory_order_relaxed);
    g_pad_rows_total.fetch_add(static_cast<uint64_t>(pad_rows), std::memory_order_relaxed);
}

void canonical_telemetry_note_bkey_agx(bool deferred) noexcept {
    if (deferred) {
        g_unique_dkeys.fetch_add(1ull, std::memory_order_relaxed);
    } else {
        g_unique_bkeys.fetch_add(1ull, std::memory_order_relaxed);
    }
}

CanonicalCollapseTelemetry canonical_telemetry_snapshot_agx() noexcept {
    CanonicalCollapseTelemetry t{};
    t.canonical_groups_padded  = g_groups_padded.load(std::memory_order_relaxed);
    t.canonical_pad_rows_total = g_pad_rows_total.load(std::memory_order_relaxed);
    t.canonical_unique_bkeys   = g_unique_bkeys.load(std::memory_order_relaxed);
    t.canonical_unique_dkeys   = g_unique_dkeys.load(std::memory_order_relaxed);
    return t;
}

void canonical_log_mode2_once_agx(size_t cap) noexcept {
    if (!g_logged_mode2.exchange(true, std::memory_order_relaxed)) {
        std::fprintf(stderr,
                     "[strata-agx] graph_key_collapse: active (mode=2 canonical-uniform, cap=%zu, moe-pad-mask=1)\n",
                     cap);
    }
}

}  // namespace strata::agx
