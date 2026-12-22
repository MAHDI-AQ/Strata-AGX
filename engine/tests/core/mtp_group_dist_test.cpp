// Unit tests for group-coherent 2-pool distributed MTP (STRATA_GROUP_DISTRIBUTED_MTP=1):
//   1. Group->device mapping (g % 2) keeping every slot in a group on the SAME GPU (0 fragmentation)
//   2. VRAM headroom fallback when peer post-load free < 1,200 MiB (plus saturating estimator)
//   3. Packed MtpWideLaunchBundle H2D metadata 0-diff vs unpacked BatchStepMeta / SlotQsaPtrs /
//      CoupledQuadDesc / MtpWideSelectCtrl, plus contiguous vs ragged wf_src_row gather indexing
//   4. X570 host-bounce residual transfer plan (zero peer-access assumption on cross-device hops)
// Host-only (no GPU required).

#include "strata/core/mtp_group_dist.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>

using namespace strata::core;
using namespace strata::kernels;

namespace {

int g_failed = 0;

#define CHECK(cond)                                                                      \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
            ++g_failed;                                                                  \
        }                                                                                \
    } while (0)

GroupDistMtpInputs make_default_4gpu_inputs() {
    GroupDistMtpInputs in{};
    in.flag_enabled = true;
    in.explicit_distributed_mode = false;
    in.num_stages = 4;
    in.batch_size = 24;
    in.batch_groups = 4;
    in.home_stage = 3;
    in.peer_stage = 0;
    in.home_dev = 3;
    in.peer_dev = 0;
    in.draft_vocab_ok = true;
    in.peer_has_qsa = true;
    in.peer_free_est_bytes = 3037ull << 20;  // ~3.04 GiB free on CUDA0 under 9,21,33
    return in;
}

void test_group_device_mapping() {
    // BG=4, c=24 (4 groups x 6 slots): even groups -> CUDA3, odd groups -> CUDA0
    {
        const GroupDistMtpPlan p = plan_group_distributed_mtp(make_default_4gpu_inputs());
        CHECK(p.active);
        CHECK(p.fallback_reason == nullptr);
        CHECK(p.n_groups == 4);
        CHECK(p.group_size == 6);
        for (int g = 0; g < 4; ++g) {
            const int expected_dev = (g % 2 == 0) ? 3 : 0;
            const int expected_st = (g % 2 == 0) ? 3 : 0;
            CHECK(p.device_for_group(g) == expected_dev);
            CHECK(p.stage_for_group(g) == expected_st);
            CHECK(p.group_uses_peer(g) == ((g % 2) == 1));
            CHECK(p.group_needs_host_bounce(g, /*last_dev=*/3) == ((g % 2) == 1));
            // CRITICAL: Every slot in group g must land on the EXACT same device (wide_chain 100% intact)
            for (int t = 0; t < 6; ++t) {
                const int b = g * 6 + t;
                CHECK(p.group_of_slot(b) == g);
                CHECK(p.device_for_slot(b) == expected_dev);
                CHECK(p.stage_for_slot(b) == expected_st);
            }
        }
    }

    // BG=4, c=16 (4 groups x 4 slots): quad_chain intact per group
    {
        auto in = make_default_4gpu_inputs();
        in.batch_size = 16;
        in.batch_groups = 4;
        const GroupDistMtpPlan p = plan_group_distributed_mtp(in);
        CHECK(p.active);
        CHECK(p.group_size == 4);
        for (int b = 0; b < 16; ++b) {
            const int g = b / 4;
            CHECK(p.device_for_slot(b) == ((g & 1) ? 0 : 3));
        }
    }

    // BG=6, c=24 (6 groups x 4 slots): groups 0,2,4 -> CUDA3; groups 1,3,5 -> CUDA0
    {
        auto in = make_default_4gpu_inputs();
        in.batch_size = 24;
        in.batch_groups = 6;
        const GroupDistMtpPlan p = plan_group_distributed_mtp(in);
        CHECK(p.active);
        CHECK(p.n_groups == 6);
        CHECK(p.group_size == 4);
        int n_dev3 = 0, n_dev0 = 0;
        for (int b = 0; b < 24; ++b) {
            if (p.device_for_slot(b) == 3) ++n_dev3;
            if (p.device_for_slot(b) == 0) ++n_dev0;
        }
        CHECK(n_dev3 == 12 && n_dev0 == 12);
    }

    // mtp_first symmetry: home=CUDA0, peer=CUDA3
    {
        auto in = make_default_4gpu_inputs();
        in.home_stage = 0;
        in.peer_stage = 3;
        in.home_dev = 0;
        in.peer_dev = 3;
        const GroupDistMtpPlan p = plan_group_distributed_mtp(in);
        CHECK(p.active);
        CHECK(p.device_for_group(0) == 0);
        CHECK(p.device_for_group(1) == 3);
        CHECK(p.device_for_group(2) == 0);
        CHECK(p.device_for_group(3) == 3);
        // last_dev is still CUDA3, so even groups on CUDA0 need host-bounce, odd groups on CUDA3 do not
        CHECK(p.group_needs_host_bounce(0, 3));
        CHECK(!p.group_needs_host_bounce(1, 3));
    }
}

void test_vram_fallback_and_guards() {
    // Exact boundary: 1,200 MiB passes; 1,200 MiB - 1 B falls back cleanly to CUDA3-only
    {
        auto in = make_default_4gpu_inputs();
        in.peer_free_est_bytes = kGroupDistMtpMinHeadroomBytes;
        const GroupDistMtpPlan p_ok = plan_group_distributed_mtp(in);
        CHECK(p_ok.active);

        in.peer_free_est_bytes = kGroupDistMtpMinHeadroomBytes - 1ull;
        const GroupDistMtpPlan p_tight = plan_group_distributed_mtp(in);
        CHECK(!p_tight.active);
        CHECK(p_tight.fallback_reason != nullptr);
        for (int g = 0; g < 4; ++g) {
            CHECK(p_tight.device_for_group(g) == 3);
            CHECK(p_tight.stage_for_group(g) == 3);
            CHECK(!p_tight.group_needs_host_bounce(g, 3));
        }
        for (int b = 0; b < 24; ++b) {
            CHECK(p_tight.device_for_slot(b) == 3);
        }
    }

    // Estimator saturates cleanly at 0 (no unsigned wraparound!)
    {
        const uint64_t est_ok = estimate_peer_post_load_free_bytes(
            13500ull << 20, 3850ull << 20, 4160ull << 20, 1000ull << 20);
        CHECK(est_ok == (4490ull << 20));
        const uint64_t est_zero = estimate_peer_post_load_free_bytes(
            4000ull << 20, 3850ull << 20, 4160ull << 20, 1000ull << 20);
        CHECK(est_zero == 0ull);
    }

    // Default=0 (flag disabled) -> fallback to home_dev only
    {
        auto in = make_default_4gpu_inputs();
        in.flag_enabled = false;
        const GroupDistMtpPlan p = plan_group_distributed_mtp(in);
        CHECK(!p.active);
        CHECK(p.device_for_slot(7) == 3);
    }

    // Explicit --batch-mtp-mode distributed -> group-dist yields to legacy distributed
    {
        auto in = make_default_4gpu_inputs();
        in.explicit_distributed_mode = true;
        CHECK(!plan_group_distributed_mtp(in).active);
    }

    // Single-GPU / <2 devices -> fallback
    {
        auto in = make_default_4gpu_inputs();
        in.num_stages = 1;
        in.home_stage = 0;
        in.peer_stage = 0;
        in.home_dev = 0;
        in.peer_dev = 0;
        CHECK(!plan_group_distributed_mtp(in).active);
    }

    // Missing draft_vocab.bin (full head) -> fallback (never read cross-GPU head_->weights())
    {
        auto in = make_default_4gpu_inputs();
        in.draft_vocab_ok = false;
        CHECK(!plan_group_distributed_mtp(in).active);
    }

    // Peer stage with 0 QSA layers -> fallback
    {
        auto in = make_default_4gpu_inputs();
        in.peer_has_qsa = false;
        CHECK(!plan_group_distributed_mtp(in).active);
    }

    // batch_groups < 2 or uneven split -> fallback
    {
        auto in = make_default_4gpu_inputs();
        in.batch_groups = 1;
        CHECK(!plan_group_distributed_mtp(in).active);
        in.batch_groups = 5;  // 24 % 5 != 0
        CHECK(!plan_group_distributed_mtp(in).active);
    }
}

void test_packed_wide_bundle_zero_diff() {
    // Compare pack_wide_launch_bundle() bit-for-bit against the legacy unpacked construction
    // across both greedy (coupled=false) and coupled (coupled=true), with ragged rejected drafts.
    constexpr int n_slots = 6;
    constexpr int T_front_cap = 12;
    const int lT[n_slots] = {2, 1, 2, 1, 2, 2};          // T_total = 10 (< 12 -> padded tail)
    const int src_row_off[n_slots] = {0, 2, 4, 6, 8, 10}; // slots 1 & 3 rejected 1 draft (non-contiguous!)
    int off[n_slots] = {};
    int cur = 0;
    for (int s = 0; s < n_slots; ++s) { off[s] = cur; cur += lT[s]; }
    const int T_total = cur;
    CHECK(T_total == 10);

    // Non-contiguous due to rejected rows in slots 1 and 3
    int base_row = -1, tot_rows = -1;
    CHECK(!wide_rows_contiguous(src_row_off, lT, n_slots, base_row, tot_rows));

    // Contiguous when all 6 slots accept all 2 rows (12/12)
    const int lT_all2[n_slots] = {2, 2, 2, 2, 2, 2};
    CHECK(wide_rows_contiguous(src_row_off, lT_all2, n_slots, base_row, tot_rows));
    CHECK(base_row == 0 && tot_rows == 12);

    // Contiguous with non-zero base offset
    const int src_shifted[n_slots] = {4, 6, 8, 10, 12, 14};
    CHECK(wide_rows_contiguous(src_shifted, lT_all2, n_slots, base_row, tot_rows));
    CHECK(base_row == 4 && tot_rows == 12);

    MtpWidePackSlotView views[n_slots]{};
    for (int s = 0; s < n_slots; ++s) {
        const uintptr_t tag = 0x100000u + (uintptr_t) s * 0x1000u;
        views[s].attn_pools.k_q4 = reinterpret_cast<uint8_t*>(tag + 0x10);
        views[s].attn_pools.v_q4 = reinterpret_cast<uint8_t*>(tag + 0x20);
        views[s].attn_pools.k_scale = reinterpret_cast<uint16_t*>(tag + 0x30);
        views[s].attn_pools.v_scale = reinterpret_cast<uint16_t*>(tag + 0x40);
        views[s].map.n_blocks = 8192 + s;
        views[s].map.n_slots = 4096 + s;
        views[s].host.k_q4 = reinterpret_cast<uint8_t*>(tag + 0x50);
        views[s].max_cells = 32768 + s * 64;
        views[s].kv_mode = 2;
        views[s].m_out = reinterpret_cast<int32_t*>(tag + 0x60);
        views[s].m_prob = reinterpret_cast<float*>(tag + 0x70);
        views[s].m_cparams = reinterpret_cast<const SamplerParams*>(tag + 0x80);
        views[s].m_chist = reinterpret_cast<const int32_t*>(tag + 0x90);
        views[s].dp = reinterpret_cast<SamplerParams*>(tag + 0xA0);
        views[s].ring = reinterpret_cast<int32_t*>(tag + 0xB0);
        views[s].scratch = reinterpret_cast<void*>(tag + 0xC0);
        views[s].out_max_prob = reinterpret_cast<float*>(tag + 0xD0);
        views[s].qrows = reinterpret_cast<int32_t*>(tag + 0xE0);
    }

    for (const bool coupled : {false, true}) {
        // Legacy unpacked reference
        BatchStepMeta ref_fm{};
        BatchStepMeta ref_sm{};
        SlotQsaPtrs ref_qsa[MtpWideLaunchBundle::kMaxSlots]{};
        CoupledQuadDesc ref_cd{};
        MtpWideSelectCtrl ref_sc{};

        ref_fm.active_S = T_total;
        ref_fm.cap_S = T_front_cap;
        for (int s = 0; s < n_slots; ++s)
            for (int t = 0; t < lT[s]; ++t) ref_fm.row_slot[off[s] + t] = s;
        for (int t = T_total; t < T_front_cap; ++t) ref_fm.row_slot[t] = 0;

        ref_sm.active_S = n_slots;
        ref_sm.cap_S = n_slots;
        for (int s = 0; s < n_slots; ++s) ref_sm.row_slot[s] = s;

        for (int s = 0; s < n_slots; ++s) {
            ref_qsa[s].attn_pools = views[s].attn_pools;
            ref_qsa[s].map = views[s].map;
            ref_qsa[s].host = views[s].host;
            ref_qsa[s].max_cells = views[s].max_cells;
            ref_qsa[s].kv_mode = views[s].kv_mode;
            ref_sc.m_out[s] = views[s].m_out;
            ref_sc.m_prob[s] = views[s].m_prob;
            if (coupled) {
                ref_cd.m_cparams[s] = views[s].m_cparams;
                ref_cd.m_chist[s] = views[s].m_chist;
                ref_cd.dp[s] = views[s].dp;
                ref_cd.ring[s] = views[s].ring;
                ref_cd.scratch[s] = views[s].scratch;
                ref_cd.out_max_prob[s] = views[s].out_max_prob;
                ref_cd.qrows[s] = views[s].qrows;
            }
        }

        // Packed single-H2D bundle
        MtpWideLaunchBundle packed{};
        std::memset(static_cast<void*>(&packed), 0xA5, sizeof(packed));  // poison to verify zero uninitialized bytes!
        pack_wide_launch_bundle(packed, n_slots, T_total, T_front_cap, off, lT, views, coupled, src_row_off);

        CHECK(std::memcmp(&packed.front_meta, &ref_fm, sizeof(BatchStepMeta)) == 0);
        CHECK(std::memcmp(&packed.step_meta, &ref_sm, sizeof(BatchStepMeta)) == 0);
        CHECK(std::memcmp(packed.qsa_table, ref_qsa, sizeof(ref_qsa)) == 0);
        CHECK(std::memcmp(&packed.coupled_desc, &ref_cd, sizeof(CoupledQuadDesc)) == 0);
        CHECK(std::memcmp(&packed.sel_ctrl, &ref_sc, sizeof(MtpWideSelectCtrl)) == 0);

        // Verify exact wf_src_row gather indices for ragged rejected drafts
        const int32_t expected_src[T_front_cap] = {0, 1, 2, 4, 5, 6, 8, 9, 10, 11, 0, 0};
        for (int t = 0; t < T_front_cap; ++t) {
            CHECK(packed.wf_src_row[t] == expected_src[t]);
        }
    }
}

void test_x570_host_bounce_transfer_plan() {
    constexpr size_t kRowBytes = 4u * 2048u * sizeof(float);  // 32 KiB / row

    // Even group on CUDA3 (same device as Stage 3): single D2D + 1 event, 0 host-bounce
    {
        const auto tp = plan_group_residual_transfer(/*last_dev=*/3, /*mtp_dev=*/3, /*n_rows=*/12, kRowBytes);
        CHECK(tp.kind == GroupResidualTransferKind::SameDeviceSingleD2D);
        CHECK(!tp.assumes_peer_access);
        CHECK(tp.copy_bytes == 12u * kRowBytes);  // 384 KiB
        CHECK(tp.s3_stream_copies == 1);
        CHECK(tp.s3_stream_events == 1);
        CHECK(tp.d2h_copies == 0);
        CHECK(tp.h2d_copies == 0);
    }

    // Odd group on CUDA0 (cross-device from Stage 3 on X570 with no peer access):
    // MUST pick AsyncPinnedHostBounce, NEVER assume peer access, still only 1 S3 local D2D + 1 event!
    {
        const auto tp = plan_group_residual_transfer(/*last_dev=*/3, /*mtp_dev=*/0, /*n_rows=*/12, kRowBytes);
        CHECK(tp.kind == GroupResidualTransferKind::AsyncPinnedHostBounce);
        CHECK(!tp.assumes_peer_access);
        CHECK(tp.src_dev == 3);
        CHECK(tp.dst_dev == 0);
        CHECK(tp.copy_bytes == 12u * kRowBytes);  // 384 KiB
        CHECK(tp.s3_stream_copies == 1);
        CHECK(tp.s3_stream_events == 1);
        CHECK(tp.d2h_copies == 1);
        CHECK(tp.h2d_copies == 1);
    }
}

}  // namespace

int main() {
    test_group_device_mapping();
    test_vram_fallback_and_guards();
    test_packed_wide_bundle_zero_diff();
    test_x570_host_bounce_transfer_plan();
    if (g_failed != 0) {
        std::fprintf(stderr, "mtp_group_dist_test: %d check(s) failed\n", g_failed);
        return 1;
    }
    std::printf("mtp_group_dist_test: ok\n");
    return 0;
}
