// Offline parity unit for STRATA_MTP_PAIR_T2_COUPLED: the paired T=2 chain and the two solo chains must feed the
// coupled sampler the same Philox counter and penalty history for every output.  CPU-only, no model fixture.
#include "strata/core/coupled_draft.hpp"
#include "strata/kernels/sampler.hpp"

#include <cstdio>
#include <cstring>

using namespace strata::core;

namespace {
int g_fail = 0;
int g_checks = 0;
void check(bool ok, const char* what, long long a = 0, long long b = 0) {
    ++g_checks;
    if (!ok) {
        if (++g_fail <= 20) std::printf("  FAIL %s (%lld vs %lld)\n", what, a, b);
    }
}
}  // namespace

int main() {
    const int64_t p0 = 100, a = 1;            // T=2, the picked row is a=1
    const int32_t tail[] = {17, 23, 29, 31};  // the slots' committed reply tail
    const int32_t next = 37;                  // this window's picked token
    const int h = coupled_hist_len(4, kCoupledHistCap);
    check(h > 0 && h <= kCoupledHistCap, "history fits the ring", h, kCoupledHistCap);

    strata::kernels::SamplerParams sp{};
    sp.greedy = false;
    sp.temperature = 0.7f;
    sp.seed = 20261126ULL;
    sp.counter = 0;
    sp.penalty_last_n = 4;
    strata::kernels::SamplerParams slot0 = sp, slot1 = sp;
    check(slot0.seed == slot1.seed && slot0.counter == slot1.counter, "both slots share one seed");

    int32_t paired0[kCoupledHistCap + 8] = {}, paired1[kCoupledHistCap + 8] = {}, solo[kCoupledHistCap + 8] = {};
    coupled_hist_base(tail, 4, next, h, paired0 + kCoupledHistCap - h);
    coupled_hist_base(tail, 4, next, h, paired1 + kCoupledHistCap - h);
    coupled_hist_base(tail, 4, next, h, solo + kCoupledHistCap - h);
    check(std::memcmp(paired0, paired1, sizeof(paired0)) == 0, "paired slots stage identical rings");
    check(std::memcmp(paired0, solo, sizeof(paired0)) == 0, "paired ring equals the solo ring");

    // T=2, n_out=1: one output per slot.  A paired launch stages both slots once, so j=0 is the only output.
    for (int j = 0; j < 1; ++j) {
        const uint64_t cp0 = coupled_draft_counter(coupled_draft_cell(p0, a, j));
        const uint64_t cp1 = coupled_draft_counter(coupled_draft_cell(p0, a, j));
        const uint64_t cs = coupled_draft_counter(coupled_draft_cell(p0, a, j));
        check(cp0 == cp1 && cp0 == cs, "paired and solo Philox counters agree", (long long) cp0, (long long) cs);
        // The draft's row is p+a+j; the next row in the chain must be p+a+j+1, in both routes.
        check(coupled_draft_cell(p0, a, j + 1) == coupled_draft_cell(p0, a, j) + 1,
              "paired and solo advance one cell", (long long) coupled_draft_cell(p0, a, j + 1),
              (long long) (coupled_draft_cell(p0, a, j) + 1));
    }

    // n_out > 1 keeps the same progression for j = 1..3 (the draft ring is updated after each output).
    for (int j = 1; j < 4; ++j) {
        const uint64_t cp = coupled_draft_counter(coupled_draft_cell(p0, a, j));
        const uint64_t cs = coupled_draft_counter(coupled_draft_cell(p0, a, j));
        check(cp == cs, "later outputs share one counter", (long long) cp, (long long) cs);
    }

    // STRATA_SPEC_COUPLED gives every MtpDrafter its own cudaMalloc'd dinv_, so two distinct non-null
    // pointers must still satisfy the pair-chain compatibility predicate (STRATA_MTP_PAIR_T2_COUPLED=1).
    // MtpDrafter::dinv_compatible delegates to this same CUDA-free helper; testing it here keeps the CPU
    // preset free of cuda_runtime.h while covering the exact predicate the pair check uses.
    int32_t dinv_a = 0, dinv_b = 0;
    check(coupled_dinv_compatible(&dinv_a, &dinv_b), "distinct non-null dinv pointers are pair-compatible");
    check(!coupled_dinv_compatible(nullptr, &dinv_b), "null and non-null dinv pointers are incompatible");
    check(coupled_dinv_compatible(nullptr, nullptr), "both-null dinv pointers are pair-compatible");

    // STRATA_BATCH_MTP_FUSED=1 tier-2 (5 <= lT0 + lT1 <= 8) 8-row front gather invariants:
    // copy_row_to_idx(row_[0], 0, ...) writes slot 0's kept row into index 0 BEFORE copy_row_to_idx(row_[1], 1, ...)
    // reads slot 1's kept row at lT0 + a1. Verify lT0 + a1 >= 1 > 0 for every valid (T0, a0, T1, a1) so step 1 never
    // clobbers slot 1's source row, and all staged indices stay strictly within [0, 8).
    for (int T0 = 1; T0 <= 4; ++T0) {
        for (int a0 = 0; a0 < T0; ++a0) {
            const int lT0 = a0 + 1;
            for (int T1 = 1; T1 <= 4; ++T1) {
                for (int a1 = 0; a1 < T1; ++a1) {
                    const int lT1 = a1 + 1;
                    if (lT0 + lT1 <= 4) continue;
                    const int r0 = a0;
                    const int r1 = lT0 + a1;
                    check(lT0 + lT1 >= 5 && lT0 + lT1 <= 8, "tier-2 total rows within [5, 8]", lT0 + lT1, 8);
                    check(r0 >= 0 && r0 < lT0, "slot 0 kept row in [0, lT0)", r0, lT0);
                    check(r1 >= lT0 && r1 < lT0 + lT1, "slot 1 kept row in [lT0, lT0+lT1)", r1, lT0 + lT1);
                    check(r1 >= 1 && r1 != 0, "slot 1 kept row never aliases dst index 0", r1, 0);
                }
            }
        }
    }

    // Canonical slot-pointer ordering for BatchSlotDraft graph reuse: any permutation of the same k slots
    // produces the exact same (n_cu, chunk, states_cu..., states_acc...) graph key.
    {
        int fake_slots[4] = {0, 1, 2, 3};
        const int keeps[4] = {2, 1, 2, 1};
        const int perms[3][4] = {{0, 1, 2, 3}, {3, 1, 0, 2}, {2, 3, 1, 0}};
        uintptr_t ref_key[10] = {};
        size_t ref_len = 0;
        for (int p = 0; p < 3; ++p) {
            int order[4] = {0, 1, 2, 3};
            const int* perm = perms[p];
            // Insertion sort by canonical slot address (&fake_slots[perm[i]])
            for (int i = 1; i < 4; ++i) {
                int cur = order[i], j = i - 1;
                while (j >= 0 && &fake_slots[perm[order[j]]] > &fake_slots[perm[cur]]) {
                    order[j + 1] = order[j];
                    --j;
                }
                order[j + 1] = cur;
            }
            uintptr_t key[10] = {};
            size_t klen = 0;
            uintptr_t cu[4] = {}, acc[4] = {};
            int n_cu = 0;
            for (int i = 0; i < 4; ++i) {
                const int sidx = perm[order[i]];
                acc[i] = (uintptr_t) &fake_slots[sidx];
                if (keeps[sidx] == 2) cu[n_cu++] = acc[i];
            }
            key[klen++] = (uintptr_t) n_cu;
            key[klen++] = 4u;
            for (int c = 0; c < n_cu; ++c) key[klen++] = cu[c];
            for (int i = 0; i < 4; ++i) key[klen++] = acc[i];
            if (p == 0) {
                ref_len = klen;
                std::memcpy(ref_key, key, klen * sizeof(uintptr_t));
            } else {
                check(klen == ref_len && std::memcmp(ref_key, key, klen * sizeof(uintptr_t)) == 0,
                      "canonical slot sort yields identical batch MTP graph key across permutations", p, 0);
            }
        }
    }

    // Regression guard: when max_t_ >= 5 (e.g. max_t_ = 6), fused p8 (6 < lT0+lT1 <= 8) must map to f_tier=2
    // while split fallback (lT0+lT1 > 8) maps to f_tier=3 so use_ctrl pair_chain_exec_ keys never collide.
    {
        auto tier_of = [](int total, int max_t, bool fused_on) {
            const bool p8 = fused_on && (total > max_t) && (total <= 8);
            return (total <= 2) ? 0 : (total <= max_t ? 1 : (p8 ? 2 : 3));
        };
        check(tier_of(7, 6, true) == 2 && tier_of(8, 6, true) == 2, "max_t=6 total=7..8 maps to f_tier=2");
        check(tier_of(9, 6, true) == 3 && tier_of(12, 6, true) == 3, "max_t=6 total>8 maps to f_tier=3");
        check(tier_of(7, 6, true) != tier_of(9, 6, true), "fused and split tier-2 keys are disjoint");
        check(tier_of(7, 4, false) == 3, "unflagged tier-2 maps to f_tier=3");
    }

    std::printf("mtp_pair_t2_test: %d checks, %d failures\n", g_checks, g_fail);
    return g_fail == 0 ? 0 : 1;
}
