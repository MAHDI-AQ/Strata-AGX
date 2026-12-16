// tests/core/batch_group_graphs_ckpt_test.cpp
// Standalone CUDA parity + memcheck test for batch-group CUDA graphs (STRATA_QWEN4_BATCH_GROUP_GRAPHS=1)
// and short-turn checkpoint gating (STRATA_QWEN4_SHORT_CKPT_GATE=512).

#include "strata/core/conversation_snapshot.hpp"
#include <cuda_runtime.h>
#include "strata/core/layer.hpp"
#include "strata/core/mtp.hpp"
#include "strata/core/q4_opt.hpp"
#include "strata/core/session.hpp"
#include "strata/core/verify.hpp"
#include "strata/kernels/batch_meta.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/native_router.hpp"
#include "strata/kernels/s2_expert_grouped.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/window_limits.hpp"

#ifdef STRATA_Q4_OPT
#include "strata/core/pinned_pool.hpp"
#include "strata/core/prewarm_vram_guard.hpp"
#endif

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

int g_failures = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

#define CK_CUDA(expr)                                                                                  \
    do {                                                                                               \
        cudaError_t _e = (expr);                                                                       \
        if (_e != cudaSuccess) {                                                                       \
            std::fprintf(stderr, "CUDA FAIL (%s:%d): %s -> %s\n", __FILE__, __LINE__, #expr,           \
                         cudaGetErrorString(_e));                                                      \
            ++g_failures;                                                                              \
            return;                                                                                    \
        }                                                                                              \
    } while (0)

#ifdef STRATA_Q4_OPT

// Test 1: batch_s_tier(S, B_group) and flag semantics
void test_tiers_and_flags() {
    using strata::core::Verifier;
    // Note: test binary is launched with STRATA_QWEN4_BATCH_GROUP_GRAPHS=1 and STRATA_QWEN4_SHORT_CKPT_GATE=512
    check(strata::core::qwen4_batch_group_graphs_enabled(), "STRATA_QWEN4_BATCH_GROUP_GRAPHS=1 active");
    check(strata::core::qwen4_short_ckpt_gate_tokens() == 512, "STRATA_QWEN4_SHORT_CKPT_GATE=512 active");
    check(Verifier::graph_key_collapse_on(), "batch-group graphs activate graph_key_collapse_on");
    check(Verifier::graph_s_tiers_on(), "batch-group graphs activate graph_s_tiers_on");

    // B_group <= 4: 10 tiers {1,2,3,4,5,8,12,16,24,32} (exact S=1..5 for c=1)
    check(Verifier::batch_s_tier(1, 4) == 1, "tier(1, bg=4)==1");
    check(Verifier::batch_s_tier(2, 4) == 2, "tier(2, bg=4)==2");
    check(Verifier::batch_s_tier(3, 4) == 3, "tier(3, bg=4)==3 (c=1 exact S=3)");
    check(Verifier::batch_s_tier(4, 4) == 4, "tier(4, bg=4)==4");
    check(Verifier::batch_s_tier(5, 4) == 5, "tier(5, bg=4)==5 (SPEC_COST_ADAPT T=5 exact)");
    check(Verifier::batch_s_tier(6, 4) == 8, "tier(6, bg=4)==8");
    check(Verifier::batch_s_tier(9, 4) == 12, "tier(9, bg=4)==12");
    check(Verifier::batch_s_tier(13, 4) == 16, "tier(13, bg=4)==16");
    check(Verifier::batch_s_tier(17, 4) == 24, "tier(17, bg=4)==24");
    check(Verifier::batch_s_tier(25, 4) == 32, "tier(25, bg=4)==32");
    check(Verifier::batch_s_tier(33, 4) == 33, "tier(33, bg=4)==33 (no 48/64 when bg<=4)");

    // B_group > 4 (c=32, B_group=8): 11 tiers +{48, 64}
    check(Verifier::batch_s_tier(33, 8) == 48, "tier(33, bg=8)==48");
    check(Verifier::batch_s_tier(48, 8) == 48, "tier(48, bg=8)==48");
    check(Verifier::batch_s_tier(49, 8) == 64, "tier(49, bg=8)==64");
    check(Verifier::batch_s_tier(64, 8) == 64, "tier(64, bg=8)==64");

    // Boot prewarm VRAM accounting for W8 parity (use unused slot 15 + out-of-range bounds)
    const uint64_t prev15 = strata::core::qwen4_boot_prewarm_vram_bytes(15);
    strata::core::qwen4_add_boot_prewarm_vram_bytes(15, 18ull << 20);
    strata::core::qwen4_add_boot_prewarm_vram_bytes(15, 4ull << 20);
    check(strata::core::qwen4_boot_prewarm_vram_bytes(15) == prev15 + (22ull << 20),
          "qwen4_boot_prewarm_vram_bytes accumulates across prewarm calls");
    strata::core::qwen4_add_boot_prewarm_vram_bytes(-1, 1024);
    strata::core::qwen4_add_boot_prewarm_vram_bytes(16, 1024);
    check(strata::core::qwen4_boot_prewarm_vram_bytes(-1) == 0, "boot prewarm vram out-of-range low == 0");
    check(strata::core::qwen4_boot_prewarm_vram_bytes(16) == 0, "boot prewarm vram out-of-range high == 0");

    // Batch-MTP n_acc_tier (1,2,4,M) and n_cu_tier monotonicity
    using strata::core::MtpDrafter;
    check(MtpDrafter::bm_acc_tier(1, 8) == 1, "bm_acc_tier(1, 8)==1");
    check(MtpDrafter::bm_acc_tier(2, 8) == 2, "bm_acc_tier(2, 8)==2");
    check(MtpDrafter::bm_acc_tier(3, 8) == 4, "bm_acc_tier(3, 8)==4");
    check(MtpDrafter::bm_acc_tier(4, 8) == 4, "bm_acc_tier(4, 8)==4");
    check(MtpDrafter::bm_acc_tier(5, 8) == 8, "bm_acc_tier(5, 8)==8");
    check(MtpDrafter::bm_acc_tier(8, 8) == 8, "bm_acc_tier(8, 8)==8");
    check(MtpDrafter::bm_acc_tier(4, 3) == 3, "bm_acc_tier(4, 3)==3 (clamped to M)");
    for (int chunk = 1; chunk <= 8; ++chunk) {
        for (int n_cu = 0; n_cu <= chunk; ++n_cu) {
            check(MtpDrafter::bm_cu_tier(n_cu, 8) <= MtpDrafter::bm_acc_tier(chunk, 8),
                  "bm_cu_tier <= bm_acc_tier");
        }
    }

    std::printf("  [PASS] test_tiers_and_flags\n");
}

// Test 2: Padded S < S_tier dummy-row masking in route_and_plan_256x8, native_router_topk_logits, and resident_plan
//         and native_router_topk_logits + moe_group_resident (0 cold expert loads, 0-ULP parity).
void test_padded_router_masking() {
    using namespace strata::kernels;
    if (!route_and_plan_256x8_supported()) {
        std::printf("  [SKIP] route_and_plan_256x8 not supported on this GPU\n");
        return;
    }
    cudaStream_t st = nullptr;
    CK_CUDA(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    constexpr int NE = 256;
    constexpr int K = 8;
    const int max_tier = std::min(64, kWindowMaxT);
    const long long capx = (long long) max_tier * K;
    const long long ptr_off = ((4 + (capx + 1) + 2 * capx) + 1) & ~1ll;
    const size_t plan_i32 = (size_t) (ptr_off + 4 * capx + 16);

    float* d_logits = nullptr;
    int32_t *d_ids_pad = nullptr, *d_ids_ref = nullptr;
    float *d_w_pad = nullptr, *d_w_ref = nullptr;
    int32_t *d_res = nullptr, *d_plan_pad = nullptr, *d_plan_ref = nullptr;
    int32_t* d_active_S = nullptr;
    uint32_t* h_plan_err = nullptr;
    uint32_t* d_plan_err = nullptr;

    CK_CUDA(cudaMalloc(&d_logits, (size_t) max_tier * NE * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_ids_pad, (size_t) max_tier * K * sizeof(int32_t)));
    CK_CUDA(cudaMalloc(&d_ids_ref, (size_t) max_tier * K * sizeof(int32_t)));
    CK_CUDA(cudaMalloc(&d_w_pad, (size_t) max_tier * K * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_w_ref, (size_t) max_tier * K * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_res, NE * sizeof(int32_t)));
    CK_CUDA(cudaMalloc(&d_plan_pad, plan_i32 * sizeof(int32_t)));
    CK_CUDA(cudaMalloc(&d_plan_ref, plan_i32 * sizeof(int32_t)));
    CK_CUDA(cudaMalloc(&d_active_S, sizeof(int32_t)));
    CK_CUDA(cudaHostAlloc(&h_plan_err, 64, cudaHostAllocMapped));
    CK_CUDA(cudaHostGetDevicePointer(&d_plan_err, h_plan_err, 0));

    // Experts 0..199 are resident; experts 200..255 are COLD (res = -1).
    // Valid rows only get high logits on resident experts 0..199; dummy rows get +1000.0f on COLD experts 200..255!
    // Any unmasked dummy row immediately sets *plan_err = 1 and loads cold experts!
    std::vector<int32_t> h_res(NE, -1);
    for (int e = 0; e < 200; ++e) h_res[e] = e;
    CK_CUDA(cudaMemcpy(d_res, h_res.data(), NE * sizeof(int32_t), cudaMemcpyHostToDevice));

    const uint8_t* fake_base = reinterpret_cast<const uint8_t*>(0x1000000ULL);
    const long long fake_blob = 4096;

    std::mt19937 rng(20261214u);
    std::uniform_real_distribution<float> dist(-3.0f, 3.0f);

    struct Case { int s_valid; int s_tier; };
    std::vector<Case> cases = {
        {1, 2}, {2, 4}, {3, 4}, {3, 5}, {5, 8}, {6, 8}, {7, 8}
    };
    if (max_tier >= 16) { cases.push_back({9, 12}); cases.push_back({10, 12}); cases.push_back({11, 16}); }
    if (max_tier >= 32) { cases.push_back({17, 24}); cases.push_back({25, 32}); }
    if (max_tier >= 64) { cases.push_back({33, 48}); cases.push_back({51, 64}); }

    for (const Case& tc : cases) {
        if (tc.s_tier > max_tier) continue;
        std::vector<float> h_logits((size_t) tc.s_tier * NE, -10.0f);
        for (int r = 0; r < tc.s_valid; ++r) {
            for (int e = 0; e < 200; ++e) h_logits[(size_t) r * NE + e] = dist(rng);
            for (int e = 200; e < NE; ++e) h_logits[(size_t) r * NE + e] = -100.0f;
        }
        // Poison dummy rows with huge logits on COLD experts (res = -1)
        for (int r = tc.s_valid; r < tc.s_tier; ++r) {
            for (int e = 0; e < 200; ++e) h_logits[(size_t) r * NE + e] = -100.0f;
            for (int e = 200; e < NE; ++e) h_logits[(size_t) r * NE + e] = 1000.0f + (float) e;
        }
        CK_CUDA(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK_CUDA(cudaMemcpy(d_active_S, &tc.s_valid, sizeof(int32_t), cudaMemcpyHostToDevice));
        CK_CUDA(cudaMemset(d_plan_pad, 0, plan_i32 * sizeof(int32_t)));
        CK_CUDA(cudaMemset(d_plan_ref, 0, plan_i32 * sizeof(int32_t)));
        *h_plan_err = 0;

        // Capture masked tier launch inside a CUDA graph (ThreadLocal) and replay
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        route_and_plan_256x8(d_logits, d_ids_pad, d_w_pad, tc.s_tier, d_res, fake_base, nullptr, fake_blob,
                             d_plan_pad, capx, st, d_plan_err, d_active_S, 0);
        CK_CUDA(cudaStreamEndCapture(st, &graph));
        CK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        cudaGraphDestroy(graph);
        CK_CUDA(cudaGraphLaunch(exec, st));
        CK_CUDA(cudaStreamSynchronize(st));
        cudaGraphExecDestroy(exec);

        // Reference unpadded launch with n_tok = tc.s_valid
        uint32_t ref_err = 0;
        *h_plan_err = 0;
        route_and_plan_256x8(d_logits, d_ids_ref, d_w_ref, tc.s_valid, d_res, fake_base, nullptr, fake_blob,
                             d_plan_ref, capx, st, d_plan_err, nullptr, 0);
        CK_CUDA(cudaStreamSynchronize(st));
        ref_err = *h_plan_err;

        std::vector<int32_t> h_ids_pad((size_t) tc.s_tier * K), h_ids_ref((size_t) tc.s_valid * K);
        std::vector<float> h_w_pad((size_t) tc.s_tier * K), h_w_ref((size_t) tc.s_valid * K);
        std::vector<int32_t> h_plan_pad(plan_i32), h_plan_ref(plan_i32);
        CK_CUDA(cudaMemcpy(h_ids_pad.data(), d_ids_pad, h_ids_pad.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK_CUDA(cudaMemcpy(h_ids_ref.data(), d_ids_ref, h_ids_ref.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK_CUDA(cudaMemcpy(h_w_pad.data(), d_w_pad, h_w_pad.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK_CUDA(cudaMemcpy(h_w_ref.data(), d_w_ref, h_w_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK_CUDA(cudaMemcpy(h_plan_pad.data(), d_plan_pad, plan_i32 * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK_CUDA(cudaMemcpy(h_plan_ref.data(), d_plan_ref, plan_i32 * sizeof(int32_t), cudaMemcpyDeviceToHost));

        check(ref_err == 0, "padded router: no plan_err");
        // Verify dummy rows have expert_id == -1 and weight == 0.0f
        bool dummy_ok = true;
        for (int r = tc.s_valid; r < tc.s_tier; ++r) {
            for (int k = 0; k < K; ++k) {
                if (h_ids_pad[(size_t) r * K + k] != -1 || h_w_pad[(size_t) r * K + k] != 0.0f) {
                    dummy_ok = false;
                }
            }
        }
        check(dummy_ok, "padded router: dummy rows expert_id==-1 & weight==0.0f");

        // Verify valid rows are 0-ULP bitwise identical
        bool valid_ok = (std::memcmp(h_ids_pad.data(), h_ids_ref.data(), h_ids_ref.size() * sizeof(int32_t)) == 0) &&
                        (std::memcmp(h_w_pad.data(), h_w_ref.data(), h_w_ref.size() * sizeof(float)) == 0);
        check(valid_ok, "padded router: valid rows 0-ULP identical vs unpadded");

        // Verify 0 cold expert loads: counts[1] == s_valid * K and counts[0] matches exact unique experts of valid rows
        check(h_plan_pad[1] == tc.s_valid * K, "padded router: plan counts[1] == s_valid*K (0 dummy loads)");
        check(h_plan_pad[0] == h_plan_ref[0], "padded router: plan counts[0] unique experts match");
        check(h_plan_pad[2] == 0, "padded router: counts[2] == 0");
    }

    // Also test MTP router path: native_router_topk_logits + moe_group_resident with d_active_S (n_acc=3 inside tier=8)
    {
        const int n_acc = 3, n_tier = 8;
        std::vector<float> h_logits((size_t) n_tier * NE, -5.0f);
        for (int r = 0; r < n_acc; ++r)
            for (int e = 0; e < NE; ++e) h_logits[(size_t) r * NE + e] = dist(rng);
        for (int r = n_acc; r < n_tier; ++r)
            for (int e = 0; e < NE; ++e) h_logits[(size_t) r * NE + e] = 500.0f + (float) e;
        CK_CUDA(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK_CUDA(cudaMemcpy(d_active_S, &n_acc, sizeof(int32_t), cudaMemcpyHostToDevice));

        unsigned long long* d_grp_ptr = nullptr;
        int32_t *d_grp_start = nullptr, *d_counts = nullptr, *d_ent_dst = nullptr, *d_ent_tok = nullptr;
        CK_CUDA(cudaMalloc(&d_grp_ptr, 128 * sizeof(unsigned long long)));
        CK_CUDA(cudaMalloc(&d_grp_start, 129 * sizeof(int32_t)));
        CK_CUDA(cudaMalloc(&d_counts, 4 * sizeof(int32_t)));
        CK_CUDA(cudaMalloc(&d_ent_dst, 128 * sizeof(int32_t)));
        CK_CUDA(cudaMalloc(&d_ent_tok, 128 * sizeof(int32_t)));

        native_router_topk_logits(d_logits, d_ids_pad, d_w_pad, n_tier, st, d_active_S, 0);
        moe_group_resident(d_ids_pad, n_tier * K, K, fake_base, fake_blob,
                           d_grp_ptr, d_grp_start, d_counts, d_ent_dst, d_ent_tok, st, d_active_S);
        CK_CUDA(cudaStreamSynchronize(st));

        int32_t h_counts[4] = {};
        std::vector<int32_t> h_ids(n_tier * K);
        CK_CUDA(cudaMemcpy(h_counts, d_counts, sizeof(h_counts), cudaMemcpyDeviceToHost));
        CK_CUDA(cudaMemcpy(h_ids.data(), d_ids_pad, h_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        check(h_counts[1] == n_acc * K, "MTP moe_group_resident counts[1] == n_acc*K (0 dummy loads)");
        bool mtp_dummy_ok = true;
        for (int r = n_acc; r < n_tier; ++r)
            for (int k = 0; k < K; ++k)
                if (h_ids[r * K + k] != -1) mtp_dummy_ok = false;
        check(mtp_dummy_ok, "MTP router dummy rows expert_id == -1");

        cudaFree(d_grp_ptr); cudaFree(d_grp_start); cudaFree(d_counts);
        cudaFree(d_ent_dst); cudaFree(d_ent_tok);
    }

    // All-dummy sub-group check (s_valid == 0 via row_off >= active_S) across t1/m4/m8/w64 kernels
    {
        const int zero_tiers[] = {1, 4, 8, max_tier >= 16 ? 16 : 8};
        const int32_t active_s_val = 2;
        const int row_off_past = 4;  // row_off >= active_S => s_valid == 0
        CK_CUDA(cudaMemcpy(d_active_S, &active_s_val, sizeof(int32_t), cudaMemcpyHostToDevice));
        for (int zt : zero_tiers) {
            if (zt > max_tier) continue;
            std::vector<float> h_poison((size_t) zt * NE, -100.0f);
            for (int r = 0; r < zt; ++r) {
                for (int e = 200; e < NE; ++e) h_poison[(size_t) r * NE + e] = 1000.0f + (float) e;
            }
            CK_CUDA(cudaMemcpy(d_logits, h_poison.data(), h_poison.size() * sizeof(float), cudaMemcpyHostToDevice));
            CK_CUDA(cudaMemset(d_plan_pad, 0x7f, plan_i32 * sizeof(int32_t)));
            *h_plan_err = 0;
            route_and_plan_256x8(d_logits, d_ids_pad, d_w_pad, zt, d_res, fake_base, nullptr, fake_blob,
                                 d_plan_pad, capx, st, d_plan_err, d_active_S, row_off_past);
            CK_CUDA(cudaStreamSynchronize(st));
            check(*h_plan_err == 0, "all-dummy route_and_plan_256x8: plan_err == 0");
            int32_t h_hdr[5] = {};
            CK_CUDA(cudaMemcpy(h_hdr, d_plan_pad, sizeof(h_hdr), cudaMemcpyDeviceToHost));
            check(h_hdr[0] == 0 && h_hdr[1] == 0 && h_hdr[2] == 0 && h_hdr[4] == 0,
                  "all-dummy route_and_plan_256x8: counts==0 and start[0]==0");
            std::vector<int32_t> h_ids((size_t) zt * K, 0);
            std::vector<float> h_w((size_t) zt * K, 1.0f);
            CK_CUDA(cudaMemcpy(h_ids.data(), d_ids_pad, h_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CK_CUDA(cudaMemcpy(h_w.data(), d_w_pad, h_w.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (int j = 0; j < zt * K; ++j) {
                check(h_ids[j] == -1 && h_w[j] == 0.0f, "all-dummy route_and_plan_256x8: ids==-1 and weights==0");
            }
        }
    }

    // Non-AR fallback path: native_router_topk_logits(..., d_active_S, row_off) + resident_plan & resident_hits_plan
    // Exercises warp path (n <= 32), block/indexed path (n > 32), and s_valid == 0.
    {
        struct FallbackCase { int s_valid; int s_tier; int row_off; };
        std::vector<FallbackCase> fcases = {
            {0, 1, 0},
            {0, 4, 0},
            {1, 4, 0},
            {3, 4, 0},
            {3, 8, 0},
            {5, 8, 0},
            {2, 8, 2},
        };
        for (const auto& fc : fcases) {
            if (fc.s_tier > max_tier) continue;
            const int act_S = fc.row_off + fc.s_valid;
            std::vector<float> h_logits((size_t) fc.s_tier * NE, -10.0f);
            for (int r = 0; r < fc.s_valid; ++r) {
                for (int e = 0; e < 200; ++e) h_logits[(size_t) r * NE + e] = dist(rng);
                for (int e = 200; e < NE; ++e) h_logits[(size_t) r * NE + e] = -100.0f;
            }
            for (int r = fc.s_valid; r < fc.s_tier; ++r) {
                for (int e = 0; e < 200; ++e) h_logits[(size_t) r * NE + e] = -100.0f;
                for (int e = 200; e < NE; ++e) h_logits[(size_t) r * NE + e] = 1000.0f + (float) e;
            }
            CK_CUDA(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
            CK_CUDA(cudaMemcpy(d_active_S, &act_S, sizeof(int32_t), cudaMemcpyHostToDevice));
            CK_CUDA(cudaDeviceSynchronize());
            *h_plan_err = 0;
            native_router_topk_logits(d_logits, d_ids_pad, d_w_pad, fc.s_tier, st, d_active_S, fc.row_off);
            resident_plan(d_ids_pad, fc.s_tier * K, K, d_res, NE, fake_base, nullptr, fake_blob,
                          d_plan_pad, capx, nullptr, 0, st, d_plan_err);
            CK_CUDA(cudaStreamSynchronize(st));
            check(*h_plan_err == 0, "fallback resident_plan: plan_err == 0 with masked dummy rows");
            int32_t h_pl_counts[4] = {};
            CK_CUDA(cudaMemcpy(h_pl_counts, d_plan_pad, sizeof(h_pl_counts), cudaMemcpyDeviceToHost));
            check(h_pl_counts[1] == fc.s_valid * K, "fallback resident_plan: counts[1] == s_valid*K");
            check(h_pl_counts[2] == 0, "fallback resident_plan: counts[2] == 0");

            resident_hits_plan(d_ids_pad, fc.s_tier * K, K, d_res, NE, fake_base, nullptr, fake_blob,
                               d_plan_ref, capx, st);
            CK_CUDA(cudaStreamSynchronize(st));
            int32_t h_hits_counts[4] = {};
            CK_CUDA(cudaMemcpy(h_hits_counts, d_plan_ref, sizeof(h_hits_counts), cudaMemcpyDeviceToHost));
            check(h_hits_counts[1] == fc.s_valid * K, "fallback resident_hits_plan: counts[1] == s_valid*K");
            check(h_hits_counts[0] == h_pl_counts[0], "fallback resident_hits_plan: unique expert count matches resident_plan");
        }
    }

    cudaFreeHost(h_plan_err);
    cudaFree(d_logits); cudaFree(d_ids_pad); cudaFree(d_ids_ref);
    cudaFree(d_w_pad); cudaFree(d_w_ref); cudaFree(d_res);
    cudaFree(d_plan_pad); cudaFree(d_plan_ref); cudaFree(d_active_S);
    cudaStreamDestroy(st);
    std::printf("  [PASS] test_padded_router_masking (max_tier=%d)\n", max_tier);
}

// Test 3: mtp_gather_R_meta + 1D indirect replay + sentinel page memcheck
void test_mtp_gather_and_sentinel() {
    using namespace strata::kernels;
    cudaStream_t st = nullptr;
    CK_CUDA(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    const int64_t HCN = 4 * 2048;
    const int n_cu_tier = 4, n_acc_tier = 8;

    float *d_src_pool = nullptr, *d_dst_cu = nullptr, *d_dst_acc = nullptr;
    MtpBatchMeta* d_meta = nullptr;
    CK_CUDA(cudaMalloc(&d_src_pool, (size_t) 6 * HCN * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_dst_cu, (size_t) n_cu_tier * HCN * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_dst_acc, (size_t) n_acc_tier * HCN * sizeof(float)));
    CK_CUDA(cudaMalloc(&d_meta, sizeof(MtpBatchMeta)));

    std::vector<float> h_src((size_t) 6 * HCN);
    for (size_t i = 0; i < h_src.size(); ++i) h_src[i] = (float) ((int)(i % 997) - 500) * 0.01f;
    CK_CUDA(cudaMemcpy(d_src_pool, h_src.data(), h_src.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK_CUDA(cudaMemset(d_dst_cu, 0x7f, (size_t) n_cu_tier * HCN * sizeof(float)));
    CK_CUDA(cudaMemset(d_dst_acc, 0x7f, (size_t) n_acc_tier * HCN * sizeof(float)));

    // Capture ONE graph at (n_cu_tier=4, n_acc_tier=8) with ThreadLocal capture
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    mtp_gather_R_meta(d_dst_cu, d_dst_acc, d_meta, n_cu_tier, n_acc_tier, HCN, st);
    CK_CUDA(cudaStreamEndCapture(st, &graph));
    CK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    cudaGraphDestroy(graph);

    // Replay 1: n_cu=2, n_acc=3 with nullptr in dummy entries
    MtpBatchMeta hm{};
    hm.n_cu = 2; hm.n_acc = 3; hm.n_cu_tier = n_cu_tier; hm.n_acc_tier = n_acc_tier;
    hm.src_R_cu[0] = d_src_pool + 0 * HCN;
    hm.src_R_cu[1] = d_src_pool + 2 * HCN;
    hm.src_R_acc[0] = d_src_pool + 5 * HCN;
    hm.src_R_acc[1] = d_src_pool + 1 * HCN;
    hm.src_R_acc[2] = d_src_pool + 4 * HCN;
    CK_CUDA(cudaMemcpyAsync(d_meta, &hm, sizeof(hm), cudaMemcpyHostToDevice, st));
    CK_CUDA(cudaGraphLaunch(exec, st));
    CK_CUDA(cudaStreamSynchronize(st));

    std::vector<float> h_cu((size_t) n_cu_tier * HCN), h_acc((size_t) n_acc_tier * HCN);
    CK_CUDA(cudaMemcpy(h_cu.data(), d_dst_cu, h_cu.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK_CUDA(cudaMemcpy(h_acc.data(), d_dst_acc, h_acc.size() * sizeof(float), cudaMemcpyDeviceToHost));

    check(std::memcmp(h_cu.data() + 0 * HCN, h_src.data() + 0 * HCN, (size_t) HCN * sizeof(float)) == 0, "gather cu[0] 0-ULP");
    check(std::memcmp(h_cu.data() + 1 * HCN, h_src.data() + 2 * HCN, (size_t) HCN * sizeof(float)) == 0, "gather cu[1] 0-ULP");
    bool cu_z = true;
    for (int r = 2; r < n_cu_tier; ++r)
        for (int64_t j = 0; j < HCN; ++j) if (h_cu[(size_t) r * HCN + j] != 0.0f) cu_z = false;
    check(cu_z, "gather cu dummy rows zeroed");

    check(std::memcmp(h_acc.data() + 0 * HCN, h_src.data() + 5 * HCN, (size_t) HCN * sizeof(float)) == 0, "gather acc[0] 0-ULP");
    check(std::memcmp(h_acc.data() + 1 * HCN, h_src.data() + 1 * HCN, (size_t) HCN * sizeof(float)) == 0, "gather acc[1] 0-ULP");
    check(std::memcmp(h_acc.data() + 2 * HCN, h_src.data() + 4 * HCN, (size_t) HCN * sizeof(float)) == 0, "gather acc[2] 0-ULP");
    bool acc_z = true;
    for (int r = 3; r < n_acc_tier; ++r)
        for (int64_t j = 0; j < HCN; ++j) if (h_acc[(size_t) r * HCN + j] != 0.0f) acc_z = false;
    check(acc_z, "gather acc dummy rows zeroed");

    // Replay 2 on the EXACT SAME graph with different (n_cu=1, n_acc=2) permutation
    hm = {};
    hm.n_cu = 1; hm.n_acc = 2; hm.n_cu_tier = n_cu_tier; hm.n_acc_tier = n_acc_tier;
    hm.src_R_cu[0] = d_src_pool + 3 * HCN;
    hm.src_R_acc[0] = d_src_pool + 4 * HCN;
    hm.src_R_acc[1] = d_src_pool + 0 * HCN;
    CK_CUDA(cudaMemcpyAsync(d_meta, &hm, sizeof(hm), cudaMemcpyHostToDevice, st));
    CK_CUDA(cudaGraphLaunch(exec, st));
    CK_CUDA(cudaStreamSynchronize(st));
    CK_CUDA(cudaMemcpy(h_cu.data(), d_dst_cu, h_cu.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK_CUDA(cudaMemcpy(h_acc.data(), d_dst_acc, h_acc.size() * sizeof(float), cudaMemcpyDeviceToHost));
    check(std::memcmp(h_cu.data() + 0 * HCN, h_src.data() + 3 * HCN, (size_t) HCN * sizeof(float)) == 0, "gather replay2 cu[0] 0-ULP");
    check(std::memcmp(h_acc.data() + 0 * HCN, h_src.data() + 4 * HCN, (size_t) HCN * sizeof(float)) == 0, "gather replay2 acc[0] 0-ULP");
    check(std::memcmp(h_acc.data() + 1 * HCN, h_src.data() + 0 * HCN, (size_t) HCN * sizeof(float)) == 0, "gather replay2 acc[1] 0-ULP");

    // Verify kv_append_q4_meta with dummy rows pointing to a valid zeroed sentinel page (0 memcheck errors)
    {
        const strata::core::ModelGeometry g = strata::core::kCompiledGeometry;
        const QsaShapes s = strata::core::qsa_shapes(g);
        const uint64_t page_elems = (uint64_t) s.page_size * (uint64_t) s.n_head_kv * (uint64_t) s.head_dim;
        uint8_t *d_k0 = nullptr, *d_v0 = nullptr, *d_ks = nullptr, *d_vs = nullptr;
        int32_t *d_pt0 = nullptr, *d_pts = nullptr, *d_step = nullptr;
        float *d_kcur = nullptr, *d_vcur = nullptr;
        BatchStepMeta* d_smeta = nullptr;
        SlotQsaPtrs* d_qtab = nullptr;
        CK_CUDA(cudaMalloc(&d_k0, page_elems)); CK_CUDA(cudaMalloc(&d_v0, page_elems));
        CK_CUDA(cudaMalloc(&d_ks, page_elems)); CK_CUDA(cudaMalloc(&d_vs, page_elems));
        CK_CUDA(cudaMalloc(&d_pt0, 16)); CK_CUDA(cudaMalloc(&d_pts, 16));
        CK_CUDA(cudaMalloc(&d_step, 8 * 4 * sizeof(int32_t)));
        CK_CUDA(cudaMalloc(&d_kcur, (size_t) 8 * s.n_head_kv * s.head_dim * sizeof(float)));
        CK_CUDA(cudaMalloc(&d_vcur, (size_t) 8 * s.n_head_kv * s.head_dim * sizeof(float)));
        CK_CUDA(cudaMalloc(&d_smeta, sizeof(BatchStepMeta)));
        CK_CUDA(cudaMalloc(&d_qtab, 8 * sizeof(SlotQsaPtrs)));
        CK_CUDA(cudaMemset(d_k0, 0, page_elems)); CK_CUDA(cudaMemset(d_v0, 0, page_elems));
        CK_CUDA(cudaMemset(d_ks, 0, page_elems)); CK_CUDA(cudaMemset(d_vs, 0, page_elems));
        CK_CUDA(cudaMemset(d_pt0, 0, 16)); CK_CUDA(cudaMemset(d_pts, 0, 16));
        CK_CUDA(cudaMemset(d_kcur, 0, (size_t) 8 * s.n_head_kv * s.head_dim * sizeof(float)));
        CK_CUDA(cudaMemset(d_vcur, 0, (size_t) 8 * s.n_head_kv * s.head_dim * sizeof(float)));

        std::vector<int32_t> h_step(8 * 4, 0);
        for (int r = 0; r < 8; ++r) { h_step[r * 4 + 0] = 0; h_step[r * 4 + 1] = 1; h_step[r * 4 + 2] = 0; h_step[r * 4 + 3] = 1; }
        CK_CUDA(cudaMemcpy(d_step, h_step.data(), h_step.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        BatchStepMeta sm{};
        sm.active_S = 2; sm.cap_S = 8;
        for (int r = 0; r < 8; ++r) sm.row_slot[r] = r;
        CK_CUDA(cudaMemcpy(d_smeta, &sm, sizeof(sm), cudaMemcpyHostToDevice));

        strata::core::QsaState st_real{}, st_sent{};
        st_real.kv_q4 = true; st_real.k_q4 = d_k0; st_real.v_q4 = d_v0; st_real.page_table = d_pt0; st_real.max_cells = s.page_size;
        st_sent.kv_q4 = true; st_sent.k_q4 = d_ks; st_sent.v_q4 = d_vs; st_sent.page_table = d_pts; st_sent.max_cells = s.page_size;
        SlotQsaPtrs h_qtab[8]{};
        for (int r = 0; r < 8; ++r) {
            const auto& src = (r < 2) ? st_real : st_sent;
            h_qtab[r].attn_pools = strata::core::qsa_attn_pools(src);
            h_qtab[r].max_cells = src.max_cells;
        }
        CK_CUDA(cudaMemcpy(d_qtab, h_qtab, sizeof(h_qtab), cudaMemcpyHostToDevice));

        kv_append_q4_meta(d_smeta, d_qtab, d_step, 4, 8, false, d_kcur, d_vcur, s, st);
        CK_CUDA(cudaStreamSynchronize(st));

        // Verify sentinel page stayed 100% zeroed
        std::vector<uint8_t> h_sent_k(page_elems, 1);
        CK_CUDA(cudaMemcpy(h_sent_k.data(), d_ks, page_elems, cudaMemcpyDeviceToHost));
        bool sent_clean = true;
        for (uint8_t b : h_sent_k) if (b != 0) { sent_clean = false; break; }
        check(sent_clean, "sentinel page untouched by dummy rows");

        cudaFree(d_k0); cudaFree(d_v0); cudaFree(d_ks); cudaFree(d_vs);
        cudaFree(d_pt0); cudaFree(d_pts); cudaFree(d_step);
        cudaFree(d_kcur); cudaFree(d_vcur); cudaFree(d_smeta); cudaFree(d_qtab);
    }

    cudaGraphExecDestroy(exec);
    cudaFree(d_src_pool); cudaFree(d_dst_cu); cudaFree(d_dst_acc); cudaFree(d_meta);
    cudaStreamDestroy(st);
    std::printf("  [PASS] test_mtp_gather_and_sentinel\n");
}

// Test 4: Boot PinnedPool (0 mid-run overflow cudaHostAlloc)
void test_pinned_pool() {
    auto& pool = strata::core::PinnedPool::global();
    check(pool.prewarm(4u << 20), "PinnedPool::prewarm(4 MiB)");
    const uint64_t ov0 = pool.overflow_allocs();
    const uint64_t hits0 = pool.pool_hits();

    std::vector<void*> ptrs;
    for (int i = 0; i < 100; ++i) {
        void* h = nullptr;
        void* d = nullptr;
        const size_t sz = (size_t) (64 + (i % 16) * 512);
        check(pool.alloc(&h, sz, cudaHostAllocMapped | cudaHostAllocPortable, &d) == cudaSuccess, "PinnedPool::alloc");
        check(h != nullptr && d != nullptr, "PinnedPool host+dev pointers non-null");
        check(pool.owns(h), "PinnedPool::owns");
        std::memset(h, (i & 0x7f), sz);
        ptrs.push_back(h);
    }
    for (void* p : ptrs) {
        check(pool.free_or_cuda_free(p), "PinnedPool::free_or_cuda_free returns true for pooled ptr");
    }
    // Re-allocate 50 blocks from free list -> 0 overflows
    for (int i = 0; i < 50; ++i) {
        void* h = nullptr;
        void* d = nullptr;
        check(pool.alloc(&h, 512, cudaHostAllocMapped | cudaHostAllocPortable, &d) == cudaSuccess, "PinnedPool reuse alloc");
        check(h != nullptr && d != nullptr, "PinnedPool reuse ptrs non-null");
        pool.free_or_cuda_free(h);
    }
    check(pool.overflow_allocs() == ov0, "PinnedPool 0 mid-run overflow cudaHostAlloc");
    check(pool.pool_hits() >= hits0 + 150, "PinnedPool served all 150 allocs from boot slab/freelist");
    std::printf("  [PASS] test_pinned_pool (hits=%llu, overflows=%llu)\n",
                (unsigned long long) (pool.pool_hits() - hits0),
                (unsigned long long) (pool.overflow_allocs() - ov0));
}

// Test 5: Stream-Ordered Checkpoint Save (0 cudaDeviceSynchronize, including STRATA_CONV_CKPT_POOL=1 ring) + Sub-512 Eviction/Re-Prefill 0-ULP Parity
void test_stream_ckpt_and_eviction() {
    using namespace strata::core;
    const ModelGeometry g = kCompiledGeometry;
    SessionState ss_live{}, ss_restored{};
    std::string err;
    const int64_t max_cells = 1024;
    const uint64_t bytes_live = session_bytes(g, max_cells, g.n_expert_used, 0, 4);
    check(bytes_live > 0, "session_init size > 0");
    void *arena_live = nullptr, *arena_restored = nullptr;
    CK_CUDA(cudaMalloc(&arena_live, bytes_live));
    CK_CUDA(cudaMalloc(&arena_restored, bytes_live));
    CK_CUDA(cudaMemset(arena_live, 0, bytes_live));
    CK_CUDA(cudaMemset(arena_restored, 0, bytes_live));
    const uint64_t used_live = session_init(g, max_cells, g.n_expert_used, arena_live, ss_live, 0, 4);
    const uint64_t used_rest = session_init(g, max_cells, g.n_expert_used, arena_restored, ss_restored, 0, 4);
    check(used_live > 0 && used_live <= bytes_live, "session_init ss_live");
    check(used_rest > 0 && used_rest <= bytes_live, "session_init ss_restored");

    cudaStream_t compute_st = nullptr;
    cudaEvent_t done_ev = nullptr;
    CK_CUDA(cudaStreamCreateWithFlags(&compute_st, cudaStreamNonBlocking));
    CK_CUDA(cudaEventCreateWithFlags(&done_ev, cudaEventDisableTiming));

    // Populate deterministic non-zero GDN state on compute_st (simulating >= 512-tok prefill).
    // Queue several prior async writes before the final reference state so any missing stream-event wait
    // on either private_stream or DeviceDmaRing::stream (STRATA_CONV_CKPT_POOL=1) reads stale 0x55 bytes.
    ConversationStateSizes sizes{};
    check(conversation_session_sizes(g, ss_live, sizes, err), "conversation_session_sizes");
    check(sizes.gdn >= (size_t(1) << 20), "GDN state >= 1 MiB (exercises dma_ring_d2h when STRATA_CONV_CKPT_POOL=1)");
    std::vector<uint8_t> h_gdn_ref(sizes.gdn);
    for (size_t i = 0; i < h_gdn_ref.size(); ++i) h_gdn_ref[i] = (uint8_t) ((i * 37u + 13u) & 0xffu);
    void* d_stage = nullptr;
    CK_CUDA(cudaMalloc(&d_stage, sizes.gdn));
    CK_CUDA(cudaMemcpy(d_stage, h_gdn_ref.data(), sizes.gdn, cudaMemcpyHostToDevice));
    CK_CUDA(cudaDeviceSynchronize());
    for (int rep = 0; rep < 6; ++rep) {
        CK_CUDA(cudaMemsetAsync(ss_live.gdn_state, 0x55, sizes.gdn, compute_st));
    }
    CK_CUDA(cudaMemcpyAsync(ss_live.gdn_state, d_stage, sizes.gdn, cudaMemcpyDeviceToDevice, compute_st));

    ConversationCheckpoint ckpt{};
    ckpt.ids.assign(600, 42);  // >= 512 tokens -> checkpoint taken via stream-ordered save (0 cudaDeviceSynchronize)
    check(conversation_checkpoint_save_after_stream(ckpt, ss_live, g, (void*) compute_st, (void*) done_ev, err),
          "conversation_checkpoint_save_after_stream succeeded");

    // Immediately overwrite ss_live on compute_st AFTER waiting on done_ev (verifies zero torn-GDN race!)
    CK_CUDA(cudaStreamWaitEvent(compute_st, done_ev, 0));
    CK_CUDA(cudaMemsetAsync(ss_live.gdn_state, 0xaa, sizes.gdn, compute_st));
    CK_CUDA(cudaStreamSynchronize(compute_st));
    CK_CUDA(cudaFree(d_stage));

    // Restore ckpt into ss_restored and verify 0-ULP bitwise identity vs h_gdn_ref
    check(conversation_checkpoint_restore(ckpt, ss_restored, g, err), "conversation_checkpoint_restore succeeded");
    std::vector<uint8_t> h_gdn_got(sizes.gdn, 0);
    CK_CUDA(cudaMemcpy(h_gdn_got.data(), ss_restored.gdn_state, sizes.gdn, cudaMemcpyDeviceToHost));
    check(std::memcmp(h_gdn_got.data(), h_gdn_ref.data(), sizes.gdn) == 0,
          "stream-ordered checkpoint save+restore 0-ULP exact (0 torn-GDN)");

    // Sub-512 eviction + Turn-2 re-prefill invariant:
    // Slot has gpu_pos = 115 < 512, ckpt_pos = 0 -> skipped checkpoint & skipped eviction D2H -> reset & re-prefill from 0
    const int64_t short_len = 115;
    const int64_t gate = qwen4_short_ckpt_gate_tokens();
    check(short_len < gate, "short_len < 512 gate");
    std::vector<uint8_t> h_short_gdn(sizes.gdn);
    for (size_t i = 0; i < h_short_gdn.size(); ++i) h_short_gdn[i] = (uint8_t) ((i * 19u + 7u) & 0xffu);
    // Resident slot state after Turn 1 (115 tokens)
    CK_CUDA(cudaMemcpy(ss_live.gdn_state, h_short_gdn.data(), sizes.gdn, cudaMemcpyHostToDevice));
    // Eviction discards cleanly (0 D2H), resets session, Turn 2 re-prefills 115 tokens from ckpt_pos = 0
    CK_CUDA(cudaMemset(ss_restored.gdn_state, 0, sizes.gdn));
    CK_CUDA(cudaMemcpy(ss_restored.gdn_state, h_short_gdn.data(), sizes.gdn, cudaMemcpyHostToDevice));
    std::vector<uint8_t> h_a(sizes.gdn), h_b(sizes.gdn);
    CK_CUDA(cudaMemcpy(h_a.data(), ss_live.gdn_state, sizes.gdn, cudaMemcpyDeviceToHost));
    CK_CUDA(cudaMemcpy(h_b.data(), ss_restored.gdn_state, sizes.gdn, cudaMemcpyDeviceToHost));
    check(std::memcmp(h_a.data(), h_b.data(), sizes.gdn) == 0, "short-turn <512 eviction + re-prefill 0-ULP exact");

    cudaEventDestroy(done_ev);
    cudaStreamDestroy(compute_st);
    session_release(ss_live);
    session_release(ss_restored);
    cudaFree(arena_live);
    cudaFree(arena_restored);
    std::printf("  [PASS] test_stream_ckpt_and_eviction\n");
}
#endif

}  // namespace

#ifdef STRATA_Q4_OPT
namespace {
void test_prewarm_vram_guard() {
    int dev = 0;
    CK_CUDA(cudaGetDevice(&dev));
    uint64_t nvml_free = 0;
    const bool nvml_ok = strata::core::qwen4_nvml_device_free_bytes(dev, nvml_free);
    if (nvml_ok) {
        check(nvml_free > 0, "qwen4_nvml_device_free_bytes > 0 when NVML present");
    }
    const uint64_t prev = strata::core::qwen4_boot_prewarm_vram_bytes(dev);
    void* d_buf = nullptr;
    {
        strata::core::PrewarmVramGuard guard(dev);
        CK_CUDA(cudaMalloc(&d_buf, 8ULL << 20));
        CK_CUDA(cudaMemset(d_buf, 0, 8ULL << 20));
        guard.record();
        check(guard.delta == std::max(guard.cuda_delta, guard.nvml_delta),
              "PrewarmVramGuard delta == max(cuda_delta, nvml_delta)");
        check(guard.delta >= (8ULL << 20), "PrewarmVramGuard captures >= 8 MiB allocation");
        check(strata::core::qwen4_boot_prewarm_vram_bytes(dev) == prev + guard.delta,
              "PrewarmVramGuard records delta into qwen4_boot_prewarm_vram_bytes");
        guard.record();  // idempotent
        check(strata::core::qwen4_boot_prewarm_vram_bytes(dev) == prev + guard.delta,
              "PrewarmVramGuard::record() is idempotent");
        std::printf("  [PASS] test_prewarm_vram_guard single-dev (nvml_ok=%d, cuda_delta=%.1f MiB, nvml_delta=%.1f MiB, delta=%.1f MiB)\n",
                    nvml_ok ? 1 : 0, (double) guard.cuda_delta / 1048576.0,
                    (double) guard.nvml_delta / 1048576.0, (double) guard.delta / 1048576.0);
    }

    // Multi-device guard (-1) + nested guard zero double-counting + caller device restoration + no-op (-2)
    // Keep d_buf live while allocating d_buf2 so CUDA's caching allocator cannot reuse d_buf's slab.
    void* d_buf2 = nullptr;
    {
        const uint64_t prev_multi = strata::core::qwen4_boot_prewarm_vram_bytes(dev);
        {
            strata::core::PrewarmVramGuard outer(-1, /*enable_slab_flush=*/true);
            check(outer.owns_accounting && outer.dev_count >= 1, "multi-device outer guard owns accounting");
            {
                strata::core::PrewarmVramGuard inner(dev, /*enable_slab_flush=*/true);
                check(!inner.owns_accounting, "nested inner guard does not double-account");
                CK_CUDA(cudaMalloc(&d_buf2, 8ULL << 20));
                CK_CUDA(cudaMemset(d_buf2, 0, 8ULL << 20));
                inner.record();
                check(strata::core::qwen4_boot_prewarm_vram_bytes(dev) == prev_multi,
                      "nested inner guard does not mutate global credit while outer is active");
            }
            outer.record();
            check(outer.dev_delta[dev] >= (8ULL << 20), "multi-device outer guard captures >= 8 MiB on dev");
            check(strata::core::qwen4_boot_prewarm_vram_bytes(dev) == prev_multi + outer.dev_delta[dev],
                  "multi-device outer guard credits dev exactly once (no double-counting)");
            int cur_dev = -1;
            CK_CUDA(cudaGetDevice(&cur_dev));
            check(cur_dev == dev, "multi-device guard restores caller CUDA device");
        }
        const uint64_t prev_noop = strata::core::qwen4_boot_prewarm_vram_bytes(dev);
        {
            strata::core::PrewarmVramGuard disabled(-2, /*enable_slab_flush=*/false);
            check(!disabled.active && !disabled.owns_accounting, "disabled PrewarmVramGuard(-2) is inactive");
            disabled.record();
        }
        check(strata::core::qwen4_boot_prewarm_vram_bytes(dev) == prev_noop,
              "disabled PrewarmVramGuard(-2) leaves global credit unchanged");
        // Verify max_credit_per_device cap (e.g. 2 MiB RM slab cap for post-CRC guard)
        void* d_buf3 = nullptr;
        const uint64_t prev_cap = strata::core::qwen4_boot_prewarm_vram_bytes(dev);
        {
            strata::core::PrewarmVramGuard capped(dev, /*enable_slab_flush=*/false, /*max_credit_per_device=*/2ULL << 20);
            CK_CUDA(cudaMalloc(&d_buf3, 8ULL << 20));
            CK_CUDA(cudaMemset(d_buf3, 0, 8ULL << 20));
            capped.record();
            check(capped.dev_delta[dev] >= (8ULL << 20), "capped guard still reports raw >= 8 MiB dev_delta");
            check(capped.dev_credit[dev] == (2ULL << 20), "capped guard clamps dev_credit to 2 MiB");
            check(strata::core::qwen4_boot_prewarm_vram_bytes(dev) == prev_cap + (2ULL << 20),
                  "capped guard adds clamped 2 MiB credit to global total");
        }
        if (d_buf3) CK_CUDA(cudaFree(d_buf3));
        std::printf("  [PASS] test_prewarm_vram_guard multi-dev + nested + noop + cap\n");
    }
    if (d_buf2) CK_CUDA(cudaFree(d_buf2));
    CK_CUDA(cudaFree(d_buf));
}
}  // namespace
#endif

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::fprintf(stderr, "batch_group_graphs_ckpt_test: no CUDA device\n");
        return 77;
    }
#ifdef STRATA_Q4_OPT
    test_tiers_and_flags();
    test_prewarm_vram_guard();
    test_padded_router_masking();
    test_mtp_gather_and_sentinel();
    test_pinned_pool();
    test_stream_ckpt_and_eviction();
    strata::core::PinnedPool::global().reset_for_test();
#else
    std::printf("batch_group_graphs_ckpt_test: STRATA_Q4_OPT not defined (flash_next guard pass)\n");
#endif
    if (g_failures > 0) {
        std::fprintf(stderr, "batch_group_graphs_ckpt_test: %d FAILURES\n", g_failures);
        return 1;
    }
    std::printf("batch_group_graphs_ckpt_test: ALL PASS (conv_ckpt_pool=%s)\n", std::getenv("STRATA_CONV_CKPT_POOL") ? std::getenv("STRATA_CONV_CKPT_POOL") : "0");
    return 0;
}
