#pragma once
// include/strata/agx/pmtp_launch_first.hpp - 2-phase launch_first verdict state for piped MTP.
//
// Splits `pmtp_verdict()` in `generate.cpp` into:
//   - Phase A (~15 us, runs immediately when Stage N-1 finishes a group): snapshots `outb` +
//     `nonfinite` + deferred-EOS flag, computes `blks`/`keep`, queues async GPU-ordered
//     `copy_group_residuals` on `vk.stream()` + all `n_pipe` non-blocking `batch_commit_rows`.
//   - Immediately relaunches Stages `N-1 .. 1` so downstream GPUs run while CPU finishes:
//   - Phase B (hidden 100% behind Stages `N-1 .. 1` GPU execution): nonfinite cleanup, token
//     emission, suffix/GPU-SAM ingest & lookup, and `piped_verdict_launch_mtp_agx`.
//
// Dedicated minimal header included ONLY by `generate.cpp` and unit tests (zero fanout).

#include "strata/kernels/verify_kernels.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace strata::agx {

struct PmtpDeferredBlkAgx {
    int b = 0;
    int f = 0;
    int n = 0;
    int keep = 1;
    bool rd = false;
    bool ended = false;
    int32_t nx = 0;
};

struct PmtpDeferredVerdictAgx {
    bool active = false;
    bool no_eos = false;
    int group_idx = -1;
    std::vector<PmtpDeferredBlkAgx> blks;
    std::array<int32_t, strata::kernels::kVerifyMaxT> out{};
    std::array<bool, strata::kernels::kVerifyMaxT> nonfinite{};

    void clear() noexcept {
        active = false;
        no_eos = false;
        group_idx = -1;
        blks.clear();
    }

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
        for (size_t i = 0; i < src_blks.size(); ++i) {
            blks[i].b = src_blks[i].b;
            blks[i].f = src_blks[i].f;
            blks[i].n = src_blks[i].n;
            blks[i].keep = src_blks[i].keep;
            blks[i].rd = src_blks[i].rd;
            blks[i].ended = src_blks[i].ended;
            blks[i].nx = src_blks[i].nx;
        }
    }

    template <typename BlkVecT>
    void restore_phase_b(BlkVecT& dst_blks) const {
        dst_blks.resize(blks.size());
        for (size_t i = 0; i < blks.size(); ++i) {
            dst_blks[i].b = blks[i].b;
            dst_blks[i].f = blks[i].f;
            dst_blks[i].n = blks[i].n;
            dst_blks[i].keep = blks[i].keep;
            dst_blks[i].rd = blks[i].rd;
            dst_blks[i].ended = blks[i].ended;
            dst_blks[i].nx = blks[i].nx;
        }
    }
};

}  // namespace strata::agx
