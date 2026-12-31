#pragma once
// include/strata/agx/pmtp_launch_first.hpp - Zero-alloc stack vector & 2-phase CPU bookkeeping deferral for piped MTP.
//
// Splits `pmtp_verdict()` in `generate.cpp` without MTP ordering inversion or `ar_off_` aliasing:
//   - Phase 1 (runs immediately when Stage N-1 finishes a group, STRICTLY BEFORE relaunching
//     Stages N-1..1): stack-backed `blks`/`keep` (zero per-window heap allocation), GPU-ordered
//     `copy_mtp`, all `n_pipe` `batch_commit_rows(k)`, lightweight slot state updates, and
//     `launch_mtp` (`piped_verdict_launch_mtp_agx` / `chain_launch`).
//   - Immediately relaunches Stages `N-1 .. 1` so downstream GPUs execute while CPU finishes:
//   - Phase 2 (CPU-only bookkeeping hidden 100% behind Stages `N-1 .. 1`): `bpolicy.observe`,
//     `sl.ids.push_back`, deferred `slot_sfx.observe`/`append`, `BT`/`BDONE` emit & flush, and
//     nonfinite diagnostics / `sl.rd` teardown.
//
// Dedicated minimal header included ONLY by `generate.cpp` and unit tests (zero fanout).

#include "strata/kernels/verify_kernels.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

namespace strata::agx {

/// Stack-backed small vector with automatic heap fallback for `size > InlineCap`.
/// Supports `.resize()/.size()/.empty()/.data()/.push_back()/.clear()/operator[]/begin()/end()`
/// for zero-allocation `pmtp_verdict` hot paths (`batch <= InlineCap`) and safe `batch > InlineCap`.
template <typename T, size_t InlineCap = 64>
class PmtpSmallVec {
public:
    PmtpSmallVec() = default;

    PmtpSmallVec(size_t n, const T& val) { assign(n, val); }

    size_t size() const noexcept { return n_; }
    bool empty() const noexcept { return n_ == 0; }
    bool using_heap() const noexcept { return using_heap_; }

    T* data() noexcept { return using_heap_ ? heap_.data() : stack_.data(); }
    const T* data() const noexcept { return using_heap_ ? heap_.data() : stack_.data(); }

    T* begin() noexcept { return data(); }
    T* end() noexcept { return data() + n_; }
    const T* begin() const noexcept { return data(); }
    const T* end() const noexcept { return data() + n_; }

    T& operator[](size_t i) noexcept { return data()[i]; }
    const T& operator[](size_t i) const noexcept { return data()[i]; }

    void clear() noexcept {
        n_ = 0;
        if (using_heap_) {
            heap_.clear();
            using_heap_ = false;
        }
    }

    void assign(size_t n, const T& val) {
        if (n <= InlineCap) {
            if (using_heap_) {
                heap_.clear();
                using_heap_ = false;
            }
            for (size_t i = 0; i < n; ++i) stack_[i] = val;
            n_ = n;
        } else {
            heap_.assign(n, val);
            using_heap_ = true;
            n_ = n;
        }
    }

    void resize(size_t n) { resize(n, T{}); }

    void resize(size_t n, const T& val) {
        if (!using_heap_) {
            if (n <= InlineCap) {
                for (size_t i = n_; i < n; ++i) stack_[i] = val;
                n_ = n;
            } else {
                heap_.clear();
                heap_.reserve(n);
                for (size_t i = 0; i < n_; ++i) heap_.push_back(std::move(stack_[i]));
                heap_.resize(n, val);
                using_heap_ = true;
                n_ = n;
            }
        } else {
            if (n <= InlineCap) {
                const size_t keep_n = (std::min)(n_, n);
                for (size_t i = 0; i < keep_n; ++i) stack_[i] = std::move(heap_[i]);
                for (size_t i = keep_n; i < n; ++i) stack_[i] = val;
                heap_.clear();
                using_heap_ = false;
                n_ = n;
            } else {
                heap_.resize(n, val);
                n_ = n;
            }
        }
    }

    void push_back(const T& v) {
        if (!using_heap_) {
            if (n_ < InlineCap) {
                stack_[n_++] = v;
                return;
            }
            heap_.clear();
            heap_.reserve(n_ + 1);
            for (size_t i = 0; i < n_; ++i) heap_.push_back(std::move(stack_[i]));
            heap_.push_back(v);
            using_heap_ = true;
            ++n_;
            return;
        }
        heap_.push_back(v);
        ++n_;
    }

    void push_back(T&& v) {
        if (!using_heap_) {
            if (n_ < InlineCap) {
                stack_[n_++] = std::move(v);
                return;
            }
            heap_.clear();
            heap_.reserve(n_ + 1);
            for (size_t i = 0; i < n_; ++i) heap_.push_back(std::move(stack_[i]));
            heap_.push_back(std::move(v));
            using_heap_ = true;
            ++n_;
            return;
        }
        heap_.push_back(std::move(v));
        ++n_;
    }

private:
    std::array<T, InlineCap> stack_{};
    std::vector<T> heap_{};
    size_t n_ = 0;
    bool using_heap_ = false;
};

struct PmtpDeferredBlkAgx {
    int b = 0;
    int f = 0;
    int n = 0;
    int keep = 1;
    bool rd = false;
    bool ended = false;
    int32_t nx = 0;
    bool state_active = false;
    bool rd_turn_done = false;
    bool sfx_appended = false;
    int emitted = 0;
    const char* fin = nullptr;
};

struct PmtpDeferredVerdictAgx {
    bool active = false;
    bool no_eos = false;
    int group_idx = -1;
    PmtpSmallVec<PmtpDeferredBlkAgx, 64> blks;
    std::array<int32_t, strata::kernels::kVerifyMaxT> out{};
    std::array<bool, strata::kernels::kVerifyMaxT> nonfinite{};

    void clear() noexcept {
        active = false;
        no_eos = false;
        group_idx = -1;
        blks.clear();
    }

    template <typename T, typename = void>
    struct HasDeferFields : std::false_type {};
    template <typename T>
    struct HasDeferFields<T, std::void_t<decltype(std::declval<const T&>().state_active),
                                         decltype(std::declval<const T&>().rd_turn_done),
                                         decltype(std::declval<const T&>().sfx_appended),
                                         decltype(std::declval<const T&>().emitted),
                                         decltype(std::declval<const T&>().fin)>> : std::true_type {};

    template <typename BlkVecT, typename NfFn>
    void save_phase_a(int gi, bool agx_no_eos, int S, const int32_t* outb,
                      NfFn&& nf_fn, const BlkVecT& src_blks) {
        active = true;
        no_eos = agx_no_eos;
        group_idx = gi;
        const int lim = (S > 0 && S <= strata::kernels::kVerifyMaxT) ? S : 0;
        for (int t = 0; t < lim; ++t) {
            out[static_cast<size_t>(t)] = outb[t];
            nonfinite[static_cast<size_t>(t)] = nf_fn(t);
        }
        blks.resize(src_blks.size());
        using SrcBlkT = std::decay_t<decltype(src_blks[0])>;
        for (size_t i = 0; i < src_blks.size(); ++i) {
            blks[i].b = src_blks[i].b;
            blks[i].f = src_blks[i].f;
            blks[i].n = src_blks[i].n;
            blks[i].keep = src_blks[i].keep;
            blks[i].rd = src_blks[i].rd;
            blks[i].ended = src_blks[i].ended;
            blks[i].nx = src_blks[i].nx;
            if constexpr (HasDeferFields<SrcBlkT>::value) {
                blks[i].state_active = src_blks[i].state_active;
                blks[i].rd_turn_done = src_blks[i].rd_turn_done;
                blks[i].sfx_appended = src_blks[i].sfx_appended;
                blks[i].emitted = src_blks[i].emitted;
                blks[i].fin = src_blks[i].fin;
            }
        }
    }

    template <typename BlkVecT>
    void restore_phase_b(BlkVecT& dst_blks) const {
        dst_blks.resize(blks.size());
        using DstBlkT = std::decay_t<decltype(dst_blks[0])>;
        for (size_t i = 0; i < blks.size(); ++i) {
            dst_blks[i].b = blks[i].b;
            dst_blks[i].f = blks[i].f;
            dst_blks[i].n = blks[i].n;
            dst_blks[i].keep = blks[i].keep;
            dst_blks[i].rd = blks[i].rd;
            dst_blks[i].ended = blks[i].ended;
            dst_blks[i].nx = blks[i].nx;
            if constexpr (HasDeferFields<DstBlkT>::value) {
                dst_blks[i].state_active = blks[i].state_active;
                dst_blks[i].rd_turn_done = blks[i].rd_turn_done;
                dst_blks[i].sfx_appended = blks[i].sfx_appended;
                dst_blks[i].emitted = blks[i].emitted;
                dst_blks[i].fin = blks[i].fin;
            }
        }
    }
};

}  // namespace strata::agx
