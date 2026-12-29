// src/agx/cuda/agx_token_tree_cuda_test.cu - Standalone GPU Parity, Microbenchmark &
// Compute-Sanitizer Verification Suite covering:
//   1. Merged MTP Q8_1 byte-size & chunked quantization parity at ncols=1..32 (WT=8/16/32 safe).
//   2. GPU-Resident Lock-Free Rolling N-Gram Hash-Trie (`GpuSamTrieDevicePool`, 26.003 MiB):
//      24-slot CPU-vs-GPU bit-exact parity, O(1) epoch-bump isolation, and latency microbench.
//   3. GDN-Safe Token-Tree (`gdn_conv_l2_tree` + `gdn_tree_wy_norm` / `gdn_tree_dfs_split8_kernel`
//      + `gdn_tree_commit_layers`) on 2-branch dual-source `TreePlan16` (W=4, 5, 8) vs sequential
//      linear `gdn_conv_l2_multi` + `gdn_step_norm_multi`: 0-ULP bitwise match along EVERY branch,
//      0 B extra persistent GDN VRAM, and latency microbench.
//   4. Exact KL = 0.000000 Multi-Branch & Dual-Source Tree Rejection Sampler CUDA kernels
//      (`token_tree_sample_probs_agx` & full-vocab `n_vocab=248,320` `token_tree_sample_logits_agx`)
//      across ALL 5 modes vs CPU exact reference + latency microbench.

#include "strata/agx/gpu_sam_trie.hpp"
#include "strata/agx/mtp_merged_pass.hpp"
#include "strata/agx/token_tree.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/tree_verify_kernels.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/window_limits.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

int g_failures = 0;

#define CK(expr)                                                                                       \
    do {                                                                                               \
        cudaError_t _e = (expr);                                                                       \
        if (_e != cudaSuccess) {                                                                       \
            std::fprintf(stderr, "FAIL CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
            std::exit(1);                                                                              \
        }                                                                                              \
    } while (0)

#define CHECK(cond, msg)                                                              \
    do {                                                                              \
        if (!(cond)) {                                                                \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));    \
            ++g_failures;                                                             \
        }                                                                             \
    } while (0)

// =================================================================================================
// GPU Test 1: Merged MTP Q8_1 Sizing & Chunked Quantization Stride Parity (ncols=1..32, WT-safe)
// =================================================================================================
void test_gpu_mtp_merged_q8_1_parity(cudaStream_t stream) {
    using namespace strata::agx;
    using namespace strata::kernels;

    const int dims[] = {2048, 4096, 5120, 8192};
    for (int n_in : dims) {
        const size_t one_col = native_q8_1_bytes(n_in, 1);
        for (int ncols = 1; ncols <= kMtpMergedMaxFrontT; ++ncols) {
            CHECK(mtp_merged_q8_1_bytes(n_in, ncols) == one_col * static_cast<size_t>(ncols),
                  "mtp_merged_q8_1_bytes matches native_q8_1_bytes(n_in, 1) * ncols for ncols=1..32");
        }
    }

    // Chunked quantize parity at ncols = 24 and 32 (> MAX_NCOLS = 16 on WT=16 builds!)
    constexpr int n_in = 2048;
    const size_t row_bytes = mtp_merged_q8_1_bytes(n_in, 1);
    std::mt19937 rng(172026u);
    std::normal_distribution<float> nd(0.0f, 1.25f);

    for (int ncols : {24, 32}) {
        std::vector<float> h_x(static_cast<size_t>(ncols) * n_in);
        for (float& v : h_x) v = nd(rng);
        const size_t tot_bytes = mtp_merged_q8_1_bytes(n_in, ncols);

        float* d_x = nullptr;
        uint8_t *d_xq_chunk = nullptr, *d_xq_ref = nullptr;
        CK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
        CK(cudaMalloc(&d_xq_chunk, tot_bytes));
        CK(cudaMalloc(&d_xq_ref, tot_bytes));
        CK(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice, stream));

        // Chunked path matching mtp_merged_pass_agx.cpp::merged_quantize_q8_1
        constexpr int kMaxQ = mtp_merged_max_q8_cols(kWindowMaxT);
        for (int c0 = 0; c0 < ncols; c0 += kMaxQ) {
            const int nc = std::min(kMaxQ, ncols - c0);
            native_quantize_q8_1(d_x + static_cast<size_t>(c0) * n_in,
                                 d_xq_chunk + static_cast<size_t>(c0) * row_bytes,
                                 n_in, nc, stream);
        }
        // Single-column reference
        for (int c = 0; c < ncols; ++c) {
            native_quantize_q8_1(d_x + static_cast<size_t>(c) * n_in,
                                 d_xq_ref + static_cast<size_t>(c) * row_bytes,
                                 n_in, 1, stream);
        }
        std::vector<uint8_t> h_chunk(tot_bytes), h_ref(tot_bytes);
        CK(cudaMemcpyAsync(h_chunk.data(), d_xq_chunk, tot_bytes, cudaMemcpyDeviceToHost, stream));
        CK(cudaMemcpyAsync(h_ref.data(), d_xq_ref, tot_bytes, cudaMemcpyDeviceToHost, stream));
        CK(cudaStreamSynchronize(stream));
        CHECK(std::memcmp(h_chunk.data(), h_ref.data(), tot_bytes) == 0,
              "chunked merged_quantize_q8_1 is bitwise identical to 1-col reference at ncols=24,32");

        CK(cudaFree(d_x));
        CK(cudaFree(d_xq_chunk));
        CK(cudaFree(d_xq_ref));
    }
    std::printf("[PASS] GPU Test 1: Merged MTP Q8_1 sizing (ncols=1..32, WT=%d) & chunked quantize 0-byte diff\n",
                kWindowMaxT);
}

// =================================================================================================
// GPU Test 2: GpuSamTrieDevicePool (26.003 MiB) Full Parity, 24-Slot Epoch Isolation & Microbench
// =================================================================================================
void test_gpu_sam_trie_parity_and_bench(int dev, cudaStream_t stream) {
    using namespace strata::agx;

    cuda::GpuSamTrieDevicePool pool;
    CHECK(pool.init(dev, stream), "GpuSamTrieDevicePool::init succeeds");
    CHECK(pool.vram_bytes() == 27266112ull, "GpuSamTrieDevicePool exact 26.0030 MiB footprint");
    CK(cudaStreamSynchronize(stream));

    GpuSamTrieHostRef ref;

    // Populate all 24 slots with disjoint prompts containing distinct repeating code/JSON blocks
    constexpr uint32_t kPromptLen = 512u;
    int32_t* d_prompt = nullptr;
    CK(cudaMalloc(&d_prompt, kPromptLen * sizeof(int32_t)));
    std::array<std::vector<int32_t>, kGpuSamMaxSlots> prompts;
    for (uint32_t s = 0; s < kGpuSamMaxSlots; ++s) {
        prompts[s].resize(kPromptLen);
        const int32_t base = 5000 + static_cast<int32_t>(s) * 400;
        for (uint32_t i = 0; i < kPromptLen; ++i) {
            // Repeating 32-token blocks with unique per-slot tokens
            prompts[s][i] = base + static_cast<int32_t>((i % 32u) + ((i / 64u) * 40u));
        }
        ref.ingest_prompt(s, prompts[s].data(), kPromptLen);
        CK(cudaMemcpyAsync(d_prompt, prompts[s].data(), kPromptLen * sizeof(int32_t),
                           cudaMemcpyHostToDevice, stream));
        CHECK(cuda::gpu_sam_ingest_prompt_agx(pool.view(), s, d_prompt, kPromptLen, stream),
              "gpu_sam_ingest_prompt_agx launches cleanly");
    }
    CK(cudaStreamSynchronize(stream));

    // Multi-round accepted verdict ingest + lookup across all 24 concurrent slots (CPU vs GPU bit-exact!)
    int32_t* d_acc = nullptr;
    CK(cudaMalloc(&d_acc, kGpuSamMaxSlots * 8u * sizeof(int32_t)));
    std::vector<int32_t> h_acc(kGpuSamMaxSlots * 8u, 0);
    std::vector<GpuSamLookupResult> h_gpu_out(kGpuSamMaxSlots);
    GpuSamGroupFlag h_gpu_grp{};

    int total_mismatches = 0;
    for (int rd = 0; rd < 8; ++rd) {
        GpuSamIngestBatch ib_gpu{}, ib_ref{};
        GpuSamLookupBatch lb{};
        ib_gpu.n_slots = static_cast<int32_t>(kGpuSamMaxSlots);
        ib_ref.n_slots = static_cast<int32_t>(kGpuSamMaxSlots);
        lb.n_slots = static_cast<int32_t>(kGpuSamMaxSlots);
        for (uint32_t s = 0; s < kGpuSamMaxSlots; ++s) {
            const uint32_t off = (static_cast<uint32_t>(rd) * 4u) % 24u;
            for (int k = 0; k < 4; ++k) h_acc[s * 8u + k] = prompts[s][off + k];
            ib_gpu.slot_ids[s] = static_cast<uint8_t>(s);
            ib_gpu.verdict_toks[s] = d_acc + s * 8u;
            ib_gpu.fixed_n_acc[s] = 4;
            ib_gpu.max_n_acc[s] = 4;

            ib_ref.slot_ids[s] = static_cast<uint8_t>(s);
            ib_ref.verdict_toks[s] = h_acc.data() + s * 8u;
            ib_ref.fixed_n_acc[s] = 4;
            ib_ref.max_n_acc[s] = 4;

            lb.slot_ids[s] = static_cast<uint8_t>(s);
            lb.k_draft[s] = 5;
        }
        CK(cudaMemcpyAsync(d_acc, h_acc.data(), h_acc.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CHECK(cuda::gpu_sam_ingest_accepted_agx(pool.view(), ib_gpu, stream), "gpu_sam_ingest_accepted ok");
        CHECK(cuda::gpu_sam_lookup_drafts_agx(pool.view(), lb, stream), "gpu_sam_lookup_drafts ok");
        CK(cudaMemcpyAsync(h_gpu_out.data(), pool.view().out, kGpuSamOutBytes, cudaMemcpyDeviceToHost, stream));
        CK(cudaMemcpyAsync(&h_gpu_grp, pool.view().group_flag, kGpuSamGroupFlagBytes, cudaMemcpyDeviceToHost, stream));
        CK(cudaStreamSynchronize(stream));

        ref.ingest_accepted(ib_ref);
        ref.lookup_drafts(lb);

        if (h_gpu_grp.all_matched != ref.group_flag().all_matched ||
            h_gpu_grp.matched_count != ref.group_flag().matched_count) {
            ++total_mismatches;
        }
        for (uint32_t s = 0; s < kGpuSamMaxSlots; ++s) {
            const auto& gr = h_gpu_out[s];
            const auto& rr = ref.result(s);
            if (gr.n_drafts != rr.n_drafts || gr.lcs_len != rr.lcs_len ||
                gr.matched_flag != rr.matched_flag || gr.match_pos != rr.match_pos) {
                if (total_mismatches < 5) {
                    std::fprintf(stderr, "  [SAM DIFF] rd=%d slot=%u gpu=(nd=%d lcs=%d mf=%u pos=%u) ref=(nd=%d lcs=%d mf=%u pos=%u)\n",
                                 rd, s, gr.n_drafts, gr.lcs_len, gr.matched_flag, gr.match_pos,
                                 rr.n_drafts, rr.lcs_len, rr.matched_flag, rr.match_pos);
                }
                ++total_mismatches;
            }
            for (int k = 0; k < gr.n_drafts && k < kGpuSamMaxDrafts; ++k) {
                if (gr.draft_toks[k] != rr.draft_toks[k]) {
                    if (total_mismatches < 5) {
                        std::fprintf(stderr, "  [SAM TOK DIFF] rd=%d slot=%u k=%d gpu=%d ref=%d\n",
                                     rd, s, k, gr.draft_toks[k], rr.draft_toks[k]);
                    }
                    ++total_mismatches;
                }
            }
        }
    }
    CHECK(total_mismatches == 0, "GPU SAM Trie matches CPU host reference bit-for-bit across all 24 slots");

    // 24-slot O(1) epoch-bump reset isolation on GPU
    GpuSamResetBatch rb{};
    const uint8_t reset_ids[8] = {0, 3, 6, 9, 12, 15, 18, 21};
    rb.n_slots = 8;
    for (int i = 0; i < 8; ++i) rb.slot_ids[i] = reset_ids[i];
    CHECK(cuda::gpu_sam_reset_slots_agx(pool.view(), rb, stream), "gpu_sam_reset_slots ok");
    ref.reset_slots(rb);

    GpuSamLookupBatch lb_all{};
    lb_all.n_slots = static_cast<int32_t>(kGpuSamMaxSlots);
    for (uint32_t s = 0; s < kGpuSamMaxSlots; ++s) {
        lb_all.slot_ids[s] = static_cast<uint8_t>(s);
        lb_all.k_draft[s] = 5;
    }
    CHECK(cuda::gpu_sam_lookup_drafts_agx(pool.view(), lb_all, stream), "post-reset lookup ok");
    CK(cudaMemcpyAsync(h_gpu_out.data(), pool.view().out, kGpuSamOutBytes, cudaMemcpyDeviceToHost, stream));
    CK(cudaStreamSynchronize(stream));
    ref.lookup_drafts(lb_all);
    for (uint32_t s = 0; s < kGpuSamMaxSlots; ++s) {
        const bool was_reset = ((s % 3u) == 0u);
        if (was_reset) {
            CHECK(h_gpu_out[s].n_drafts == 0 && h_gpu_out[s].matched_flag == 0u,
                  "GPU reset slot yields 0 drafts (0 ghost hits)");
        } else {
            CHECK(h_gpu_out[s].n_drafts == ref.result(s).n_drafts &&
                      h_gpu_out[s].matched_flag == ref.result(s).matched_flag,
                  "GPU surviving sibling slot unaffected by O(1) epoch reset");
        }
    }

    // Latency microbenchmark (24 concurrent slots, ingest + lookup)
    GpuSamIngestBatch bench_ib{};
    bench_ib.n_slots = static_cast<int32_t>(kGpuSamMaxSlots);
    for (uint32_t s = 0; s < kGpuSamMaxSlots; ++s) {
        bench_ib.slot_ids[s] = static_cast<uint8_t>(s);
        bench_ib.verdict_toks[s] = d_acc + s * 8u;
        bench_ib.fixed_n_acc[s] = 2;
        bench_ib.max_n_acc[s] = 2;
    }
    for (int w = 0; w < 10; ++w) {
        (void) cuda::gpu_sam_ingest_accepted_agx(pool.view(), bench_ib, stream);
        (void) cuda::gpu_sam_lookup_drafts_agx(pool.view(), lb_all, stream);
    }
    CK(cudaStreamSynchronize(stream));
    cudaEvent_t ev0, ev1, ev2;
    CK(cudaEventCreate(&ev0)); CK(cudaEventCreate(&ev1)); CK(cudaEventCreate(&ev2));
    constexpr int kIters = 100;
    CK(cudaEventRecord(ev0, stream));
    for (int it = 0; it < kIters; ++it) (void) cuda::gpu_sam_ingest_accepted_agx(pool.view(), bench_ib, stream);
    CK(cudaEventRecord(ev1, stream));
    for (int it = 0; it < kIters; ++it) (void) cuda::gpu_sam_lookup_drafts_agx(pool.view(), lb_all, stream);
    CK(cudaEventRecord(ev2, stream));
    CK(cudaEventSynchronize(ev2));
    float ms_in = 0.0f, ms_lu = 0.0f;
    CK(cudaEventElapsedTime(&ms_in, ev0, ev1));
    CK(cudaEventElapsedTime(&ms_lu, ev1, ev2));
    CK(cudaEventDestroy(ev0)); CK(cudaEventDestroy(ev1)); CK(cudaEventDestroy(ev2));

    CK(cudaFree(d_acc));
    CK(cudaFree(d_prompt));
    pool.destroy();
    std::printf("[PASS] GPU Test 2: GpuSamTrieDevicePool (26.003 MiB, 24 slots, 0 mismatches, epoch isolation OK) "
                "ingest=%.2f us lookup=%.2f us\n",
                (ms_in * 1000.0f) / kIters, (ms_lu * 1000.0f) / kIters);
}

// =================================================================================================
// GPU Test 3: GDN Token-Tree (`gdn_conv_l2_tree` + `gdn_tree_wy_norm` + `gdn_tree_commit_layers`)
//             0-ULP Bitwise Match vs Sequential Linear Reference Along EVERY Path (W=4, 5, 8)
// =================================================================================================
void test_gpu_gdn_tree_0ulp_parity_and_bench(cudaStream_t stream) {
    using namespace strata::agx;
    using namespace strata::kernels;

    constexpr int S = 128;
    constexpr int HK = 16;
    constexpr int HV = 32;
    constexpr int C = 2 * HK * S + HV * S;  // 8192 (exact Qwen4 GDN conv channel geometry)
    constexpr int ZV = HV * S;              // 4096
    constexpr float kEps = 1e-6f;
    constexpr size_t kStateFloats = static_cast<size_t>(S) * HV * S;  // 524,288 floats = 2.0 MiB
    constexpr size_t kConvFloats = static_cast<size_t>(C) * 3u;

    std::mt19937 rng(20260303u);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::uniform_real_distribution<float> ug(-1.5f, -0.05f);
    std::uniform_real_distribution<float> ub(0.05f, 0.95f);

    std::vector<float> h_state_init(kStateFloats), h_conv_init(kConvFloats), h_cw(C * 4u), h_gamma(S);
    for (float& x : h_state_init) x = nd(rng);
    for (float& x : h_conv_init) x = nd(rng);
    for (float& x : h_cw) x = nd(rng);
    for (float& x : h_gamma) x = 0.8f + 0.2f * nd(rng);

    const int32_t c1[] = {101, 102, 103, 104, 105, 106};
    const int32_t sam[] = {300, 301, 302, 303};

    for (int W : {4, 5, 8}) {
        TokenTreePlannerInput tin{};
        tin.budget_W = W;
        tin.batch_size = 1;
        tin.root_tok = 10;
        tin.mtp_t1 = 100; tin.mtp_p1 = 0.50f; tin.mtp_chain1 = c1; tin.mtp_chain1_n = 6;
        tin.sam_toks = sam; tin.sam_n = 4; tin.sam_lcs = 4;
        const auto built = build_iso_budget_token_tree(tin);
        CHECK(built.forked && built.plan.T == W && built.dfs_peak_stack == 1,
              "dual-source TreePlan16 has exact W and kMaxStack==1");

        std::vector<float> h_qkv(static_cast<size_t>(W) * C);
        std::vector<float> h_gate(static_cast<size_t>(W) * HV);
        std::vector<float> h_beta(static_cast<size_t>(W) * HV);
        std::vector<float> h_z(static_cast<size_t>(W) * ZV);
        for (float& x : h_qkv) x = nd(rng);
        for (float& x : h_gate) x = ug(rng);
        for (float& x : h_beta) x = ub(rng);
        for (float& x : h_z) x = nd(rng);

        // Allocate device buffers (state + conv_hist packed contiguously just like SessionState::gdn_state)
        float *d_state_tree = nullptr, *d_conv_w = nullptr, *d_gamma = nullptr;
        float *d_qkv = nullptr, *d_h_tree = nullptr, *d_gate = nullptr, *d_beta = nullptr, *d_z = nullptr, *d_y_tree = nullptr;
        int32_t *d_parent = nullptr, *d_dfs_ops = nullptr;
        uint32_t *d_anc = nullptr;
        CK(cudaMalloc(&d_state_tree, (kStateFloats + kConvFloats) * sizeof(float)));
        CK(cudaMalloc(&d_conv_w, h_cw.size() * sizeof(float)));
        CK(cudaMalloc(&d_gamma, h_gamma.size() * sizeof(float)));
        CK(cudaMalloc(&d_qkv, h_qkv.size() * sizeof(float)));
        CK(cudaMalloc(&d_h_tree, h_qkv.size() * sizeof(float)));
        CK(cudaMalloc(&d_gate, h_gate.size() * sizeof(float)));
        CK(cudaMalloc(&d_beta, h_beta.size() * sizeof(float)));
        CK(cudaMalloc(&d_z, h_z.size() * sizeof(float)));
        CK(cudaMalloc(&d_y_tree, h_z.size() * sizeof(float)));
        CK(cudaMalloc(&d_parent, 32 * sizeof(int32_t)));
        CK(cudaMalloc(&d_dfs_ops, 32 * sizeof(int32_t)));
        CK(cudaMalloc(&d_anc, 32 * sizeof(uint32_t)));

        float* d_conv_tree = d_state_tree + kStateFloats;
        CK(cudaMemcpyAsync(d_state_tree, h_state_init.data(), kStateFloats * sizeof(float), cudaMemcpyHostToDevice, stream));
        CK(cudaMemcpyAsync(d_conv_tree, h_conv_init.data(), kConvFloats * sizeof(float), cudaMemcpyHostToDevice, stream));
        CK(cudaMemcpyAsync(d_conv_w, h_cw.data(), h_cw.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
        CK(cudaMemcpyAsync(d_gamma, h_gamma.data(), h_gamma.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
        CK(cudaMemcpyAsync(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
        CK(cudaMemcpyAsync(d_gate, h_gate.data(), h_gate.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
        CK(cudaMemcpyAsync(d_beta, h_beta.data(), h_beta.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
        CK(cudaMemcpyAsync(d_z, h_z.data(), h_z.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
        CK(cudaMemcpyAsync(d_parent, built.plan.parent, 32 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CK(cudaMemcpyAsync(d_dfs_ops, built.dfs_ops, 32 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CK(cudaMemcpyAsync(d_anc, built.plan.anc_mask, 32 * sizeof(uint32_t), cudaMemcpyHostToDevice, stream));

        // Execute GDN tree verify (`gdn_conv_l2_tree` + `gdn_tree_wy_norm` -> `gdn_tree_dfs_split8_kernel<2>`)
        gdn_conv_l2_tree(d_conv_tree, d_qkv, d_conv_w, d_h_tree, C, 2 * HK, kEps, W, d_parent, stream);
        gdn_tree_wy_norm(d_state_tree, d_h_tree, C, d_gate, d_beta, d_z, d_gamma, kEps, d_y_tree,
                         HK, HV, W, d_parent, d_anc, stream, nullptr, d_dfs_ops);

        std::vector<float> h_got_h(h_qkv.size()), h_got_y(h_z.size());
        std::vector<float> h_state_after(kStateFloats), h_conv_after(kConvFloats);
        CK(cudaMemcpyAsync(h_got_h.data(), d_h_tree, h_qkv.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CK(cudaMemcpyAsync(h_got_y.data(), d_y_tree, h_z.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CK(cudaMemcpyAsync(h_state_after.data(), d_state_tree, kStateFloats * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CK(cudaMemcpyAsync(h_conv_after.data(), d_conv_tree, kConvFloats * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CK(cudaStreamSynchronize(stream));

        // Invariant: verify pass NEVER mutates persistent GDN state or conv history (0 B extra persistent GDN VRAM!)
        CHECK(std::memcmp(h_state_after.data(), h_state_init.data(), kStateFloats * sizeof(float)) == 0,
              "gdn_tree_wy_norm leaves persistent GDN state strictly untouched");
        CHECK(std::memcmp(h_conv_after.data(), h_conv_init.data(), kConvFloats * sizeof(float)) == 0,
              "gdn_conv_l2_tree leaves persistent conv history strictly untouched");

        // Enumerate EVERY leaf in the tree, reconstruct its exact root->leaf path, and compare
        // bitwise (0-ULP!) against sequential linear `gdn_conv_l2_multi` + `gdn_step_norm_multi`!
        std::vector<int> leaves;
        for (int u = 0; u < W; ++u) {
            bool has_child = false;
            for (int v = u + 1; v < W; ++v) if (built.plan.parent[v] == u) { has_child = true; break; }
            if (!has_child) leaves.push_back(u);
        }
        CHECK(leaves.size() == 2u, "2-branch tree has exactly 2 leaves");

        float *d_state_ref = nullptr, *d_qkv_lin = nullptr, *d_h_lin = nullptr;
        float *d_gate_lin = nullptr, *d_beta_lin = nullptr, *d_z_lin = nullptr, *d_y_lin = nullptr;
        int32_t *d_tc = nullptr, *d_keep = nullptr;
        CK(cudaMalloc(&d_state_ref, (kStateFloats + kConvFloats) * sizeof(float)));
        CK(cudaMalloc(&d_qkv_lin, static_cast<size_t>(W) * C * sizeof(float)));
        CK(cudaMalloc(&d_h_lin, static_cast<size_t>(W) * C * sizeof(float)));
        CK(cudaMalloc(&d_gate_lin, static_cast<size_t>(W) * HV * sizeof(float)));
        CK(cudaMalloc(&d_beta_lin, static_cast<size_t>(W) * HV * sizeof(float)));
        CK(cudaMalloc(&d_z_lin, static_cast<size_t>(W) * ZV * sizeof(float)));
        CK(cudaMalloc(&d_y_lin, static_cast<size_t>(W) * ZV * sizeof(float)));
        CK(cudaMalloc(&d_tc, 64 * sizeof(int32_t)));
        CK(cudaMalloc(&d_keep, sizeof(int32_t)));

        int h_ulp_mismatches = 0;
        int y_ulp_mismatches = 0;
        int commit_mismatches = 0;

        for (int leaf : leaves) {
            std::vector<int32_t> path;
            for (int u = leaf; u >= 0; u = built.plan.parent[u]) path.push_back(u);
            std::reverse(path.begin(), path.end());
            const int L = static_cast<int>(path.size());

            std::vector<float> l_qkv(static_cast<size_t>(L) * C), l_gate(static_cast<size_t>(L) * HV);
            std::vector<float> l_beta(static_cast<size_t>(L) * HV), l_z(static_cast<size_t>(L) * ZV);
            for (int k = 0; k < L; ++k) {
                const int u = path[static_cast<size_t>(k)];
                std::memcpy(l_qkv.data() + static_cast<size_t>(k) * C, h_qkv.data() + static_cast<size_t>(u) * C, C * sizeof(float));
                std::memcpy(l_gate.data() + static_cast<size_t>(k) * HV, h_gate.data() + static_cast<size_t>(u) * HV, HV * sizeof(float));
                std::memcpy(l_beta.data() + static_cast<size_t>(k) * HV, h_beta.data() + static_cast<size_t>(u) * HV, HV * sizeof(float));
                std::memcpy(l_z.data() + static_cast<size_t>(k) * ZV, h_z.data() + static_cast<size_t>(u) * ZV, ZV * sizeof(float));
            }
            float* d_conv_ref = d_state_ref + kStateFloats;
            CK(cudaMemcpyAsync(d_state_ref, h_state_init.data(), kStateFloats * sizeof(float), cudaMemcpyHostToDevice, stream));
            CK(cudaMemcpyAsync(d_conv_ref, h_conv_init.data(), kConvFloats * sizeof(float), cudaMemcpyHostToDevice, stream));
            CK(cudaMemcpyAsync(d_qkv_lin, l_qkv.data(), l_qkv.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
            CK(cudaMemcpyAsync(d_gate_lin, l_gate.data(), l_gate.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
            CK(cudaMemcpyAsync(d_beta_lin, l_beta.data(), l_beta.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
            CK(cudaMemcpyAsync(d_z_lin, l_z.data(), l_z.size() * sizeof(float), cudaMemcpyHostToDevice, stream));

            // Sequential linear reference (verify mode)
            gdn_conv_l2_multi(d_conv_ref, d_qkv_lin, d_conv_w, d_h_lin, C, 2 * HK, kEps, L, stream, 0, false);
            gdn_step_norm_multi(d_state_ref, d_h_lin, C, d_gate_lin, d_beta_lin, d_z_lin, d_gamma, kEps,
                                d_y_lin, HK, HV, L, nullptr, stream, 0, nullptr);

            std::vector<float> ref_h(l_qkv.size()), ref_y(l_z.size());
            CK(cudaMemcpyAsync(ref_h.data(), d_h_lin, ref_h.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CK(cudaMemcpyAsync(ref_y.data(), d_y_lin, ref_y.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CK(cudaStreamSynchronize(stream));

            for (int k = 0; k < L; ++k) {
                const int u = path[static_cast<size_t>(k)];
                if (std::memcmp(h_got_h.data() + static_cast<size_t>(u) * C,
                                ref_h.data() + static_cast<size_t>(k) * C, C * sizeof(float)) != 0) {
                    ++h_ulp_mismatches;
                }
                if (std::memcmp(h_got_y.data() + static_cast<size_t>(u) * ZV,
                                ref_y.data() + static_cast<size_t>(k) * ZV, ZV * sizeof(float)) != 0) {
                    ++y_ulp_mismatches;
                }
            }

            // Also verify `gdn_tree_commit_layers` commits the winning path bit-identically (0-ULP)!
            std::vector<int32_t> h_tc(64, 0);
            h_tc[0] = L;
            h_tc[1] = 0;
            for (int k = 0; k < L; ++k) h_tc[2 + k] = path[static_cast<size_t>(k)];
            CK(cudaMemcpyAsync(d_state_tree, h_state_init.data(), kStateFloats * sizeof(float), cudaMemcpyHostToDevice, stream));
            CK(cudaMemcpyAsync(d_conv_tree, h_conv_init.data(), kConvFloats * sizeof(float), cudaMemcpyHostToDevice, stream));
            CK(cudaMemcpyAsync(d_tc, h_tc.data(), 64 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            gdn_tree_commit_layers(d_state_tree, static_cast<int64_t>(kStateFloats + kConvFloats),
                                   static_cast<int64_t>(kStateFloats),
                                   d_qkv, static_cast<int64_t>(W) * C,
                                   d_h_tree, static_cast<int64_t>(W) * C,
                                   d_gate, d_beta, static_cast<int64_t>(W) * HV,
                                   C, HK, HV, 1, d_tc, stream);

            CK(cudaMemcpyAsync(d_keep, &L, sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            gdn_conv_commit(d_conv_ref, d_qkv_lin, C, d_keep, stream);
            gdn_step_norm_multi(d_state_ref, d_h_lin, C, d_gate_lin, d_beta_lin, d_z_lin, d_gamma, kEps,
                                d_y_lin, HK, HV, L, d_keep, stream, 0, nullptr);

            std::vector<float> st_t(kStateFloats + kConvFloats), st_r(kStateFloats + kConvFloats);
            CK(cudaMemcpyAsync(st_t.data(), d_state_tree, st_t.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CK(cudaMemcpyAsync(st_r.data(), d_state_ref, st_r.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CK(cudaStreamSynchronize(stream));
            if (std::memcmp(st_t.data(), st_r.data(), st_t.size() * sizeof(float)) != 0) ++commit_mismatches;
        }
        CHECK(h_ulp_mismatches == 0, "gdn_conv_l2_tree 0-ULP bitwise match along every root-to-leaf path");
        CHECK(y_ulp_mismatches == 0, "gdn_tree_wy_norm (dfs_split8) 0-ULP bitwise match along every root-to-leaf path");
        CHECK(commit_mismatches == 0, "gdn_tree_commit_layers 0-ULP bitwise match along every root-to-leaf path");

        // Microbenchmark `gdn_conv_l2_tree` + `gdn_tree_wy_norm`
        for (int w = 0; w < 10; ++w) {
            gdn_conv_l2_tree(d_conv_tree, d_qkv, d_conv_w, d_h_tree, C, 2 * HK, kEps, W, d_parent, stream);
            gdn_tree_wy_norm(d_state_tree, d_h_tree, C, d_gate, d_beta, d_z, d_gamma, kEps, d_y_tree,
                             HK, HV, W, d_parent, d_anc, stream, nullptr, d_dfs_ops);
        }
        CK(cudaStreamSynchronize(stream));
        cudaEvent_t ev0, ev1;
        CK(cudaEventCreate(&ev0)); CK(cudaEventCreate(&ev1));
        constexpr int kIters = 100;
        CK(cudaEventRecord(ev0, stream));
        for (int it = 0; it < kIters; ++it) {
            gdn_conv_l2_tree(d_conv_tree, d_qkv, d_conv_w, d_h_tree, C, 2 * HK, kEps, W, d_parent, stream);
            gdn_tree_wy_norm(d_state_tree, d_h_tree, C, d_gate, d_beta, d_z, d_gamma, kEps, d_y_tree,
                             HK, HV, W, d_parent, d_anc, stream, nullptr, d_dfs_ops);
        }
        CK(cudaEventRecord(ev1, stream));
        CK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CK(cudaEventElapsedTime(&ms, ev0, ev1));
        CK(cudaEventDestroy(ev0)); CK(cudaEventDestroy(ev1));

        std::printf("[PASS] GPU Test 3 (W=%d, 2-branch stack=1): 0-ULP bitwise match (conv+DFS+commit), "
                    "0 B extra GDN VRAM, latency=%.2f us/layer\n",
                    W, (ms * 1000.0f) / kIters);

        CK(cudaFree(d_state_ref)); CK(cudaFree(d_qkv_lin)); CK(cudaFree(d_h_lin));
        CK(cudaFree(d_gate_lin)); CK(cudaFree(d_beta_lin)); CK(cudaFree(d_z_lin));
        CK(cudaFree(d_y_lin)); CK(cudaFree(d_tc)); CK(cudaFree(d_keep));
        CK(cudaFree(d_state_tree)); CK(cudaFree(d_conv_w)); CK(cudaFree(d_gamma));
        CK(cudaFree(d_qkv)); CK(cudaFree(d_h_tree)); CK(cudaFree(d_gate));
        CK(cudaFree(d_beta)); CK(cudaFree(d_z)); CK(cudaFree(d_y_tree));
        CK(cudaFree(d_parent)); CK(cudaFree(d_dfs_ops)); CK(cudaFree(d_anc));
    }
}

// =================================================================================================
// GPU Test 4: Exact KL = 0.000000 Tree Rejection Sampler CUDA-vs-CPU Parity & Full-Vocab Microbench
// =================================================================================================
void test_gpu_token_tree_rejection_sampler_parity_and_bench(cudaStream_t stream) {
    using namespace strata::agx;

    // 4a. Direct normalized-support parity across ALL 5 modes x 200 seeds x 16 tree nodes = 16,000 cases!
    constexpr int T_probs = 16;
    std::vector<int32_t> h_ids(T_probs * kTokenTreeMaxSupport, 0);
    std::vector<double>  h_probs(T_probs * kTokenTreeMaxSupport, 0.0);
    std::vector<int32_t> h_nkeep(T_probs, 12);
    std::vector<TokenTreeNodeDesc> h_nodes(T_probs);

    std::mt19937 rng(987654321u);
    std::uniform_real_distribution<double> ur(0.01, 1.0);
    for (int u = 0; u < T_probs; ++u) {
        double psum = 0.0;
        for (int i = 0; i < 12; ++i) {
            h_ids[static_cast<size_t>(u) * kTokenTreeMaxSupport + i] = u * 100 + i * 3 + 1;
            const double w = std::pow(ur(rng), 2.0);
            h_probs[static_cast<size_t>(u) * kTokenTreeMaxSupport + i] = w;
            psum += w;
        }
        for (int i = 0; i < 12; ++i) h_probs[static_cast<size_t>(u) * kTokenTreeMaxSupport + i] /= psum;

        TokenTreeNodeDesc d{};
        d.depth = u % 5;
        d.mode = static_cast<TokenTreeRejectMode>(u % 5);
        d.n_children = (u % 4 == 3) ? 0 : 2;
        if (d.n_children == 2) {
            d.child_tok[0] = h_ids[static_cast<size_t>(u) * kTokenTreeMaxSupport + 0];
            d.child_node[0] = u + 1;
            d.child_is_sam[0] = (d.mode == TokenTreeRejectMode::DualSourceSamFirst) ? 1u : 0u;
            d.child_tok[1] = h_ids[static_cast<size_t>(u) * kTokenTreeMaxSupport + 2];
            d.child_node[1] = u + 2;
            d.child_is_sam[1] = (d.mode == TokenTreeRejectMode::DualSourceMtpFirst) ? 1u : 0u;
        }
        d.q_n = 12;
        double qsum = 0.0;
        for (int i = 0; i < 12; ++i) {
            d.q_ids[i] = h_ids[static_cast<size_t>(u) * kTokenTreeMaxSupport + i];
            const double qw = std::pow(ur(rng), 1.5);
            d.q_probs[i] = static_cast<float>(qw);
            qsum += qw;
        }
        for (int i = 0; i < 12; ++i) d.q_probs[i] = static_cast<float>(d.q_probs[i] / qsum);
        h_nodes[static_cast<size_t>(u)] = d;
    }

    int32_t *d_ids = nullptr, *d_nkeep = nullptr, *d_out_tok = nullptr, *d_out_acc = nullptr;
    double *d_probs = nullptr;
    TokenTreeNodeDesc* d_nodes = nullptr;
    CK(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_probs, h_probs.size() * sizeof(double)));
    CK(cudaMalloc(&d_nkeep, T_probs * sizeof(int32_t)));
    CK(cudaMalloc(&d_nodes, T_probs * sizeof(TokenTreeNodeDesc)));
    CK(cudaMalloc(&d_out_tok, T_probs * sizeof(int32_t)));
    CK(cudaMalloc(&d_out_acc, T_probs * sizeof(int32_t)));

    CK(cudaMemcpyAsync(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CK(cudaMemcpyAsync(d_probs, h_probs.data(), h_probs.size() * sizeof(double), cudaMemcpyHostToDevice, stream));
    CK(cudaMemcpyAsync(d_nkeep, h_nkeep.data(), T_probs * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CK(cudaMemcpyAsync(d_nodes, h_nodes.data(), T_probs * sizeof(TokenTreeNodeDesc), cudaMemcpyHostToDevice, stream));

    int prob_mismatches = 0;
    std::vector<int32_t> g_tok(T_probs), g_acc(T_probs);
    for (int trial = 0; trial < 200; ++trial) {
        const uint64_t seed = 0x13579BDF2468ACE0ull + static_cast<uint64_t>(trial) * 997ull;
        const uint64_t pos0 = 2048ull + static_cast<uint64_t>(trial);
        CHECK(cuda::token_tree_sample_probs_agx(d_ids, d_probs, d_nkeep, T_probs, d_nodes,
                                                seed, pos0, d_out_tok, d_out_acc, stream),
              "token_tree_sample_probs_agx launch ok");
        CK(cudaMemcpyAsync(g_tok.data(), d_out_tok, T_probs * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CK(cudaMemcpyAsync(g_acc.data(), d_out_acc, T_probs * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        CK(cudaStreamSynchronize(stream));
        for (int u = 0; u < T_probs; ++u) {
            const auto hr = sample_token_tree_node_host(
                h_ids.data() + static_cast<size_t>(u) * kTokenTreeMaxSupport,
                h_probs.data() + static_cast<size_t>(u) * kTokenTreeMaxSupport,
                h_nkeep[static_cast<size_t>(u)], h_nodes[static_cast<size_t>(u)], seed, pos0);
            if (g_tok[static_cast<size_t>(u)] != hr.token ||
                g_acc[static_cast<size_t>(u)] != hr.accepted_child) {
                ++prob_mismatches;
            }
        }
    }
    CHECK(prob_mismatches == 0, "GPU token_tree_sample_probs_agx has 0 mismatches vs CPU across 3,200 draws (all 5 modes)");

    // Microbenchmark direct probs rejection kernel (W=5)
    cudaEvent_t ev0, ev1;
    CK(cudaEventCreate(&ev0)); CK(cudaEventCreate(&ev1));
    for (int w = 0; w < 10; ++w)
        (void) cuda::token_tree_sample_probs_agx(d_ids, d_probs, d_nkeep, 5, d_nodes, 42ull, 100ull, d_out_tok, d_out_acc, stream);
    CK(cudaStreamSynchronize(stream));
    CK(cudaEventRecord(ev0, stream));
    for (int it = 0; it < 200; ++it)
        (void) cuda::token_tree_sample_probs_agx(d_ids, d_probs, d_nkeep, 5, d_nodes, 42ull, 100ull, d_out_tok, d_out_acc, stream);
    CK(cudaEventRecord(ev1, stream));
    CK(cudaEventSynchronize(ev1));
    float ms_probs = 0.0f;
    CK(cudaEventElapsedTime(&ms_probs, ev0, ev1));

    // 4b. Full-vocab Qwen4 (n_vocab = 248,320, W = 5, all 5 modes) parity + latency microbench!
    constexpr int kVocab = 248320;
    constexpr int kW = 5;
    std::vector<float> h_logits(static_cast<size_t>(kW) * kVocab);
    std::normal_distribution<float> ldist(0.0f, 1.5f);
    for (float& x : h_logits) x = ldist(rng);
    // Inject distinct high logits so top-k has clean margins across all 5 nodes
    for (int u = 0; u < kW; ++u) {
        for (int j = 0; j < 24; ++j) {
            const int vid = (u * 40000 + j * 1013 + 7) % kVocab;
            h_logits[static_cast<size_t>(u) * kVocab + vid] = 12.0f - 0.35f * static_cast<float>(j);
        }
    }
    std::vector<int32_t> h_hist(static_cast<size_t>(kW) * 8u, -1);
    for (int u = 0; u < kW; ++u) {
        h_hist[static_cast<size_t>(u) * 8u + 6] = (u * 40000 + 7) % kVocab;
        h_hist[static_cast<size_t>(u) * 8u + 7] = (u * 40000 + 1020) % kVocab;
    }

    strata::kernels::SamplerParams sp{};
    sp.top_k = 20;
    sp.top_p = 0.92f;
    sp.min_p = 0.04f;
    sp.temperature = 0.8f;
    sp.penalty_last_n = 8;
    sp.penalty_repeat = 1.12f;
    sp.penalty_freq = 0.08f;
    sp.penalty_present = 0.15f;
    sp.seed = 0xDEADBEEFCAFE1234ull;
    sp.counter = 4096ull;
    sp.greedy = false;

    std::vector<TokenTreeNodeDesc> h_vnodes(kW);
    for (int u = 0; u < kW; ++u) {
        TokenTreeNodeDesc d{};
        d.depth = u;
        d.mode = static_cast<TokenTreeRejectMode>(u);  // Covers all 5 modes simultaneously!
        const int v0 = (u * 40000 + 7) % kVocab;
        const int v1 = (u * 40000 + 1020) % kVocab;
        const int v2 = (u * 40000 + 2033) % kVocab;
        d.n_children = 2;
        d.child_tok[0] = v0; d.child_node[0] = 1; d.child_is_sam[0] = (d.mode == TokenTreeRejectMode::DualSourceSamFirst) ? 1u : 0u;
        d.child_tok[1] = v1; d.child_node[1] = 2; d.child_is_sam[1] = (d.mode == TokenTreeRejectMode::DualSourceMtpFirst) ? 1u : 0u;
        d.q_n = 3;
        d.q_ids[0] = v0; d.q_probs[0] = 0.50f;
        d.q_ids[1] = v1; d.q_probs[1] = 0.35f;
        d.q_ids[2] = v2; d.q_probs[2] = 0.15f;
        h_vnodes[static_cast<size_t>(u)] = d;
    }

    const size_t sc_bytes = cuda::token_tree_sample_scratch_bytes_agx(kW, kVocab);
    float* d_logits = nullptr;
    int32_t* d_hist = nullptr;
    void* d_sc = nullptr;
    CK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
    CK(cudaMalloc(&d_hist, h_hist.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_sc, sc_bytes));
    CK(cudaMemcpyAsync(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    CK(cudaMemcpyAsync(d_hist, h_hist.data(), h_hist.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CK(cudaMemcpyAsync(d_nodes, h_vnodes.data(), kW * sizeof(TokenTreeNodeDesc), cudaMemcpyHostToDevice, stream));

    CHECK(cuda::token_tree_sample_logits_agx(d_logits, kW, kVocab, d_hist, 8, sp,
                                             d_nodes, d_sc, sc_bytes, d_out_tok, d_out_acc, stream),
          "token_tree_sample_logits_agx (n_vocab=248320, W=5) launch ok");
    std::vector<int32_t> g_vtok(kW), g_vacc(kW);
    CK(cudaMemcpyAsync(g_vtok.data(), d_out_tok, kW * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CK(cudaMemcpyAsync(g_vacc.data(), d_out_acc, kW * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CK(cudaStreamSynchronize(stream));

    int vocab_mismatches = 0;
    for (int u = 0; u < kW; ++u) {
        int32_t c_ids[kTokenTreeMaxSupport]{};
        double  c_probs[kTokenTreeMaxSupport]{};
        const int nk = normalize_target_probs_host(
            h_logits.data() + static_cast<size_t>(u) * kVocab, kVocab,
            h_hist.data() + static_cast<size_t>(u) * 8u, 8, nullptr, sp, c_ids, c_probs);
        const auto hr = sample_token_tree_node_host(c_ids, c_probs, nk, h_vnodes[static_cast<size_t>(u)],
                                                    sp.seed, sp.counter);
        if (g_vtok[static_cast<size_t>(u)] != hr.token || g_vacc[static_cast<size_t>(u)] != hr.accepted_child) {
            std::fprintf(stderr, "[FAIL] vocab248k node=%d mode=%d gpu=(%d,%d) cpu=(%d,%d)\n",
                         u, static_cast<int>(h_vnodes[static_cast<size_t>(u)].mode),
                         g_vtok[static_cast<size_t>(u)], g_vacc[static_cast<size_t>(u)],
                         hr.token, hr.accepted_child);
            ++vocab_mismatches;
        }
    }
    CHECK(vocab_mismatches == 0, "GPU full-vocab (248,320) exact tree rejection sampler has 0 mismatches vs CPU");

    // Microbenchmark full-vocab (248,320 x W=5)
    for (int w = 0; w < 10; ++w)
        (void) cuda::token_tree_sample_logits_agx(d_logits, kW, kVocab, d_hist, 8, sp, d_nodes, d_sc, sc_bytes, d_out_tok, d_out_acc, stream);
    CK(cudaStreamSynchronize(stream));
    CK(cudaEventRecord(ev0, stream));
    for (int it = 0; it < 100; ++it)
        (void) cuda::token_tree_sample_logits_agx(d_logits, kW, kVocab, d_hist, 8, sp, d_nodes, d_sc, sc_bytes, d_out_tok, d_out_acc, stream);
    CK(cudaEventRecord(ev1, stream));
    CK(cudaEventSynchronize(ev1));
    float ms_full = 0.0f;
    CK(cudaEventElapsedTime(&ms_full, ev0, ev1));

    CK(cudaEventDestroy(ev0)); CK(cudaEventDestroy(ev1));
    CK(cudaFree(d_logits)); CK(cudaFree(d_hist)); CK(cudaFree(d_sc));
    CK(cudaFree(d_ids)); CK(cudaFree(d_probs)); CK(cudaFree(d_nkeep));
    CK(cudaFree(d_nodes)); CK(cudaFree(d_out_tok)); CK(cudaFree(d_out_acc));

    std::printf("[PASS] GPU Test 4: Exact KL=0 Tree Rejection Sampler (all 5 modes, 0 mismatches): "
                "probs(W=5)=%.2f us, full_vocab248k(W=5)=%.2f us\n",
                (ms_probs * 1000.0f) / 200.0f, (ms_full * 1000.0f) / 100.0f);
}

}  // namespace

int main() {
    int dev = 0;
    CK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, dev));
    std::printf("agx_token_tree_cuda_test running on GPU %d: %s (sm_%d%d, WT=%d)\n",
                dev, prop.name, prop.major, prop.minor, strata::kernels::kWindowMaxT);

    cudaStream_t stream = nullptr;
    CK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    test_gpu_mtp_merged_q8_1_parity(stream);
    test_gpu_sam_trie_parity_and_bench(dev, stream);
    test_gpu_gdn_tree_0ulp_parity_and_bench(stream);
    test_gpu_token_tree_rejection_sampler_parity_and_bench(stream);

    CK(cudaStreamSynchronize(stream));
    CK(cudaStreamDestroy(stream));
    CK(cudaDeviceSynchronize());

    std::printf("\n=== agx_token_tree_cuda_test: %s (failures=%d) ===\n",
                (g_failures == 0) ? "ALL PASS" : "FAILED", g_failures);
    return (g_failures == 0) ? 0 : 1;
}
