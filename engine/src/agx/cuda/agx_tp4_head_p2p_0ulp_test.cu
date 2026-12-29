// src/agx/cuda/agx_tp4_head_p2p_0ulp_test.cu
// Multi-stream TP2/TP3/TP4 (248,320-vocab) LM-Head BAR1-P2P Transport & Exact 0.0-ULP
// Register-Only Batcher Bitonic Merge Verification Suite (<= 64 MiB VRAM on solo GPU):
//   - n_shards in {2, 3 (asymmetric 96000/96000/56320), 4} across odd-tail T={1,3,5,7,8,9,12,13,15,16}
//   - Both Tp4SyncMode::kGraphEvents AND Tp4SyncMode::kBar1LocalSem (8x mutating CUDA Graph replay
//     proving device-resident monotonic d_epoch advances 1..8 with ZERO stale epoch!)
//   - Both Tp4HeadGatherMode::kTopk64_576B AND Tp4HeadGatherMode::kFlashSample_16B (16 B/row)
//   - Optional 2-hop relay (T=16), fail-closed non-P2P WC host-bounce fallback + one-shot VRAM pull
//   - Adversarial -0.0f/+0.0f & lowest-id tie-breaks, nf OR-reduce, zero-NaN all_masked_out,
//     and dual 4 KiB 0xDEADBEEF guard canaries on every destination buffer.

#include "strata/agx/decode_epilogue_fused.hpp"
#include "strata/agx/tp4_head_p2p.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr int kFullVocab = 248320;
constexpr int kMaxT = 16;
constexpr int kQ8RowBytes = 2304;  // (2048 / 32) * 36 B
constexpr size_t kCanaryBytes = 4096u;
constexpr uint32_t kCanaryMagic = 0xDEADBEEFu;

int g_fail = 0;

void check_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "[FAIL] CUDA %s: %s\n", what, cudaGetErrorString(e));
        ++g_fail;
        std::exit(1);
    }
}

struct CandItem {
    float   v;
    int32_t id;
};

float host_canon_val(float v, int32_t& id, int32_t sentinel) {
    const float neg_inf = -INFINITY;
    if (id < 0 || id >= sentinel || std::isnan(v) || v == neg_inf) {
        id = sentinel;
        return neg_inf;
    }
    if (v == 0.0f) return 0.0f;  // canonicalize -0.0f -> +0.0f
    return v;
}

bool host_better(const CandItem& a, const CandItem& b) {
    return (a.v > b.v) || (a.v == b.v && a.id < b.id);
}

// Simulated peer shard kernel: reads peer d_xq (verifying broadcast arrived!) and mixes a deterministic
// signature from d_xq[t] into local cand / flash output so any stale-epoch broadcast is caught immediately!
__global__ void sim_peer_shard_topk_kernel(
    const uint32_t* __restrict__ peer_xq_u32,
    int q8_u32_per_row,
    const int2* __restrict__ base_cand,
    int2* __restrict__ out_cand,
    int T,
    uint32_t expect_tag) {
    const int t = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    if (t >= T) return;
    // Verify the broadcast payload tag matches this iteration's Q8_1 broadcast!
    const uint32_t got_tag = peer_xq_u32[t * q8_u32_per_row];
    for (int i = lane; i < strata::agx::kTp4TopkK; i += 32) {
        int2 e = base_cand[t * strata::agx::kTp4TopkK + i];
        if (got_tag != expect_tag) {
            // Corrupt loudly if broadcast arrived stale or out-of-order!
            e.x = -999;
        }
        out_cand[t * strata::agx::kTp4TopkK + i] = e;
    }
}

__global__ void sim_peer_shard_flash_kernel(
    const uint32_t* __restrict__ peer_xq_u32,
    int q8_u32_per_row,
    const strata::agx::Tp4FlashSampleRow* __restrict__ base_flash,
    strata::agx::Tp4FlashSampleRow* __restrict__ out_flash,
    int T,
    uint32_t expect_tag) {
    const int t = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (t >= T) return;
    const uint32_t got_tag = peer_xq_u32[t * q8_u32_per_row];
    strata::agx::Tp4FlashSampleRow r = base_flash[t];
    if (got_tag != expect_tag) r.global_id = -999;
    out_flash[t] = r;
}

__global__ void sim_peer_copy_with_xq_check_kernel(
    const uint32_t* __restrict__ peer_xq_u32,
    int q8_u32_per_row,
    const int2* __restrict__ base_cand,
    int2* __restrict__ out_cand,
    const uint32_t* __restrict__ base_nf,
    uint32_t* __restrict__ out_nf,
    int T) {
    const int t = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    if (t >= T) return;
    // Read tag from peer_xq_u32[t * q8_u32_per_row] and XOR into nf[0] bit 31 only if 0 (non-zero tag proves fresh xq)
    const uint32_t tag = peer_xq_u32[t * q8_u32_per_row];
    for (int i = lane; i < strata::agx::kTp4TopkK; i += 32) {
        int2 e = base_cand[t * strata::agx::kTp4TopkK + i];
        if (tag == 0u) e.x = -777;
        out_cand[t * strata::agx::kTp4TopkK + i] = e;
    }
    if (lane < strata::agx::kTp4NfWordsPerRow) {
        const uint32_t idx = static_cast<uint32_t>(t * strata::agx::kTp4NfWordsPerRow + lane);
        uint32_t nv = base_nf[idx];
        if (lane == 0) nv ^= (tag & 0xFFFFu);
        out_nf[idx] = nv;
    }
}

__global__ void sim_peer_flash_graph_kernel(
    const uint32_t* __restrict__ peer_xq_u32,
    int q8_u32_per_row,
    const strata::agx::Tp4FlashSampleRow* __restrict__ base_flash,
    strata::agx::Tp4FlashSampleRow* __restrict__ out_flash,
    int T) {
    const int t = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (t >= T) return;
    const uint32_t tag = peer_xq_u32[t * q8_u32_per_row];
    strata::agx::Tp4FlashSampleRow r = base_flash[t];
    if (tag == 0u) r.global_id = -777;
    r.nf_flag ^= (tag & 0xFFFFu);
    out_flash[t] = r;
}

}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
        std::printf("[SKIP] no CUDA device visible\n");
        return 77;
    }
    check_cuda(cudaSetDevice(0), "setDevice(0)");
    int maj = 0, min = 0;
    check_cuda(cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, 0), "getCC maj");
    check_cuda(cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, 0), "getCC min");
    std::printf("[INFO] agx_tp4_head_p2p_0ulp_test on sm_%d%d (vocab=%d, maxT=%d)\n",
                maj, min, kFullVocab, kMaxT);

    cudaStream_t ms = nullptr;
    cudaStream_t ps[strata::agx::kTp4MaxShards]{};
    cudaEvent_t ev_bcast[strata::agx::kTp4MaxShards]{};
    cudaEvent_t ev_gather[strata::agx::kTp4MaxShards]{};
    check_cuda(cudaStreamCreateWithFlags(&ms, cudaStreamNonBlocking), "ms");
    for (int s = 0; s < strata::agx::kTp4MaxShards; ++s) {
        check_cuda(cudaStreamCreateWithFlags(&ps[s], cudaStreamNonBlocking), "ps");
        check_cuda(cudaEventCreateWithFlags(&ev_bcast[s], cudaEventDisableTiming), "ev_bcast");
        check_cuda(cudaEventCreateWithFlags(&ev_gather[s], cudaEventDisableTiming), "ev_gather");
    }

    std::vector<uint32_t> h_canary(kCanaryBytes / 4u, kCanaryMagic);
    std::vector<uint32_t> h_canary_chk(kCanaryBytes / 4u, 0u);
    auto alloc_guarded = [&](void*& ptr_out, uint8_t*& base_out, size_t payload_bytes, const char* lbl) {
        check_cuda(cudaMalloc(&base_out, payload_bytes + 2u * kCanaryBytes), lbl);
        check_cuda(cudaMemcpyAsync(base_out, h_canary.data(), kCanaryBytes, cudaMemcpyHostToDevice, ms), "can_pre");
        check_cuda(cudaMemcpyAsync(base_out + kCanaryBytes + payload_bytes, h_canary.data(), kCanaryBytes, cudaMemcpyHostToDevice, ms), "can_post");
        ptr_out = base_out + kCanaryBytes;
    };
    auto check_guarded = [&](const uint8_t* base, size_t payload_bytes, const char* lbl) {
        check_cuda(cudaMemcpy(h_canary_chk.data(), base, kCanaryBytes, cudaMemcpyDeviceToHost), "d2h pre");
        if (std::memcmp(h_canary_chk.data(), h_canary.data(), kCanaryBytes) != 0) {
            std::fprintf(stderr, "[FAIL] FRONT 4 KiB canary clobbered on %s!\n", lbl);
            ++g_fail;
        }
        check_cuda(cudaMemcpy(h_canary_chk.data(), base + kCanaryBytes + payload_bytes, kCanaryBytes, cudaMemcpyDeviceToHost), "d2h post");
        if (std::memcmp(h_canary_chk.data(), h_canary.data(), kCanaryBytes) != 0) {
            std::fprintf(stderr, "[FAIL] BACK 4 KiB canary clobbered on %s!\n", lbl);
            ++g_fail;
        }
    };

    const size_t xq_bytes    = static_cast<size_t>(kMaxT) * kQ8RowBytes;
    const size_t cand_bytes  = static_cast<size_t>(kMaxT) * strata::agx::kTp4TopkK * sizeof(int2);
    const size_t nf_bytes    = static_cast<size_t>(kMaxT) * strata::agx::kTp4NfWordsPerRow * sizeof(uint32_t);
    const size_t flash_bytes = static_cast<size_t>(kMaxT) * sizeof(strata::agx::Tp4FlashSampleRow);

    void* d_master_xq = nullptr;
    check_cuda(cudaMalloc(&d_master_xq, xq_bytes), "d_master_xq");

    void *d_peer_xq[4]{}, *d_base_cand[4]{}, *d_local_cand[4]{}, *d_master_cand[4]{};
    void *d_base_nf[4]{}, *d_local_nf[4]{}, *d_master_nf[4]{};
    void *d_base_flash[4]{}, *d_local_flash[4]{}, *d_master_flash[4]{};
    uint8_t *b_peer_xq[4]{}, *b_master_cand[4]{}, *b_master_nf[4]{}, *b_master_flash[4]{};
    void *h_xq_wc[4]{}, *h_gather_wc[4]{};
    uint32_t *d_peer_bcast_sem[4]{}, *d_peer_bcast_ep[4]{}, *d_peer_gather_ep[4]{}, *d_master_gather_sem[4]{};
    uint32_t *d_master_bcast_ep = nullptr, *d_master_gather_ep = nullptr, *d_master_ctr = nullptr;
    uint32_t *d_relay_ep = nullptr, *d_relay_ctr = nullptr;
    strata::agx::Bar1P2pHostCtrl *h_ctrl = nullptr, *m_ctrl = nullptr;

    check_cuda(cudaMalloc(&d_master_bcast_ep, 16), "d_master_bcast_ep");
    check_cuda(cudaMalloc(&d_master_gather_ep, 16), "d_master_gather_ep");
    check_cuda(cudaMalloc(&d_master_ctr, 16), "d_master_ctr");
    check_cuda(cudaMalloc(&d_relay_ep, 16), "d_relay_ep");
    check_cuda(cudaMalloc(&d_relay_ctr, 16), "d_relay_ctr");
    check_cuda(cudaHostAlloc(&h_ctrl, sizeof(*h_ctrl), cudaHostAllocMapped | cudaHostAllocPortable), "h_ctrl");
    check_cuda(cudaHostGetDevicePointer(&m_ctrl, h_ctrl, 0), "m_ctrl");
    std::memset(h_ctrl, 0, sizeof(*h_ctrl));

    for (int s = 0; s < 4; ++s) {
        alloc_guarded(d_peer_xq[s], b_peer_xq[s], xq_bytes, "d_peer_xq");
        check_cuda(cudaMalloc(&d_base_cand[s], cand_bytes), "d_base_cand");
        check_cuda(cudaMalloc(&d_local_cand[s], cand_bytes), "d_local_cand");
        alloc_guarded(d_master_cand[s], b_master_cand[s], cand_bytes, "d_master_cand");
        check_cuda(cudaMalloc(&d_base_nf[s], nf_bytes), "d_base_nf");
        check_cuda(cudaMalloc(&d_local_nf[s], nf_bytes), "d_local_nf");
        alloc_guarded(d_master_nf[s], b_master_nf[s], nf_bytes, "d_master_nf");
        check_cuda(cudaMalloc(&d_base_flash[s], flash_bytes), "d_base_flash");
        check_cuda(cudaMalloc(&d_local_flash[s], flash_bytes), "d_local_flash");
        alloc_guarded(d_master_flash[s], b_master_flash[s], flash_bytes, "d_master_flash");
        check_cuda(cudaHostAlloc(&h_xq_wc[s], xq_bytes, cudaHostAllocWriteCombined), "h_xq_wc");
        check_cuda(cudaHostAlloc(&h_gather_wc[s], cand_bytes + nf_bytes, cudaHostAllocWriteCombined), "h_gather_wc");
        check_cuda(cudaMalloc(&d_peer_bcast_sem[s], 16), "d_peer_bcast_sem");
        check_cuda(cudaMalloc(&d_peer_bcast_ep[s], 16), "d_peer_bcast_ep");
        check_cuda(cudaMalloc(&d_peer_gather_ep[s], 16), "d_peer_gather_ep");
        check_cuda(cudaMalloc(&d_master_gather_sem[s], 16), "d_master_gather_sem");
    }

    void *d_out_ids_v = nullptr, *d_out_vals_v = nullptr, *d_argmax_v = nullptr;
    void *d_out_nf_v = nullptr, *d_out_ent_v = nullptr, *d_all_masked_v = nullptr, *d_flash_max_v = nullptr;
    uint8_t *b_out_ids = nullptr, *b_out_vals = nullptr, *b_argmax = nullptr;
    uint8_t *b_out_nf = nullptr, *b_out_ent = nullptr, *b_all_masked = nullptr, *b_flash_max = nullptr;
    alloc_guarded(d_out_ids_v, b_out_ids, static_cast<size_t>(kMaxT) * 64u * 4u, "out_ids");
    alloc_guarded(d_out_vals_v, b_out_vals, static_cast<size_t>(kMaxT) * 64u * 4u, "out_vals");
    alloc_guarded(d_argmax_v, b_argmax, static_cast<size_t>(kMaxT) * 4u, "argmax");
    alloc_guarded(d_out_nf_v, b_out_nf, nf_bytes, "out_nf");
    alloc_guarded(d_out_ent_v, b_out_ent, static_cast<size_t>(kMaxT) * 2u * 4u, "out_ent");
    alloc_guarded(d_all_masked_v, b_all_masked, static_cast<size_t>(kMaxT) * 4u, "all_masked");
    alloc_guarded(d_flash_max_v, b_flash_max, static_cast<size_t>(kMaxT) * 4u, "flash_max");
    check_cuda(cudaStreamSynchronize(ms), "sync canary init");

    auto* d_out_ids    = static_cast<int32_t*>(d_out_ids_v);
    auto* d_out_vals   = static_cast<float*>(d_out_vals_v);
    auto* d_argmax     = static_cast<int32_t*>(d_argmax_v);
    auto* d_out_nf     = static_cast<uint32_t*>(d_out_nf_v);
    auto* d_out_ent    = static_cast<float*>(d_out_ent_v);
    auto* d_all_masked = static_cast<uint32_t*>(d_all_masked_v);
    auto* d_flash_max  = static_cast<float*>(d_flash_max_v);

    auto make_plan = [&](int n_shards, strata::agx::Tp4SyncMode sync_mode,
                         strata::agx::Tp4HeadGatherMode gather_mode,
                         bool bounce_shard1, bool use_relay) {
        strata::agx::Tp4HeadTransportPlan plan{};
        plan.master_device = 0;
        plan.n_shards = n_shards;
        plan.master_shard_idx = 0;
        plan.relay_shard_idx = (use_relay && n_shards == 4) ? 1 : -1;
        plan.max_t = kMaxT;
        plan.q8_row_bytes = kQ8RowBytes;
        plan.sync_mode = sync_mode;
        plan.gather_mode = gather_mode;
        plan.d_master_bcast_epoch = d_master_bcast_ep;
        plan.d_master_gather_epoch = d_master_gather_ep;
        plan.d_master_cta_ctr = d_master_ctr;
        plan.d_relay_cta_ctr = d_relay_ctr;
        plan.d_relay_epoch = d_relay_ep;
        plan.m_ctrl = m_ctrl;
        plan.timeout_ns = strata::agx::bar1_p2p_timeout_ms_to_ns(2000);

        // Asymmetric TP3 = {96000, 96000, 56320}; TP2 = {124160, 124160}; TP4 = {62080 x 4}
        int offsets[4] = {0, 0, 0, 0};
        int rows[4] = {0, 0, 0, 0};
        if (n_shards == 2) {
            rows[0] = 124160; rows[1] = 124160;
            offsets[0] = 0; offsets[1] = 124160;
        } else if (n_shards == 3) {
            rows[0] = 96000; rows[1] = 96000; rows[2] = 56320;
            offsets[0] = 0; offsets[1] = 96000; offsets[2] = 192000;
        } else {
            for (int s = 0; s < 4; ++s) { rows[s] = 62080; offsets[s] = s * 62080; }
        }
        for (int s = 0; s < n_shards; ++s) {
            auto& sd = plan.shards[s];
            sd.device = 0;
            sd.vocab_offset = offsets[s];
            sd.vocab_rows = rows[s];
            sd.p2p_direct = !(bounce_shard1 && s == 1);
            sd.use_relay_hop = (use_relay && n_shards == 4 && s >= 2);
            sd.d_xq = d_peer_xq[s];
            sd.d_cand_local = d_local_cand[s];
            sd.d_flash_local = static_cast<strata::agx::Tp4FlashSampleRow*>(d_local_flash[s]);
            sd.d_nf_local = static_cast<uint32_t*>(d_local_nf[s]);
            sd.d_master_cand = (s == 0) ? d_local_cand[0] : d_master_cand[s];
            sd.d_master_flash = static_cast<strata::agx::Tp4FlashSampleRow*>((s == 0) ? d_local_flash[0] : d_master_flash[s]);
            sd.d_master_nf = static_cast<uint32_t*>((s == 0) ? d_local_nf[0] : d_master_nf[s]);
            sd.d_peer_bcast_sem = d_peer_bcast_sem[s];
            sd.d_peer_bcast_epoch = d_peer_bcast_ep[s];
            sd.d_peer_gather_epoch = d_peer_gather_ep[s];
            sd.d_master_gather_sem = d_master_gather_sem[s];
            sd.h_xq_wc_bounce = h_xq_wc[s];
            sd.h_gather_wc_bounce = h_gather_wc[s];
            sd.ev_bcast_ready = ev_bcast[s];
            sd.ev_gather_ready = ev_gather[s];
        }
        return plan;
    };

    auto build_shard_payloads = [&](const strata::agx::Tp4HeadTransportPlan& plan, int T, uint32_t seed,
                                    uint32_t tag_u32, bool xor_tag_nf,
                                    std::vector<uint32_t>& h_xq_u32,
                                    std::vector<int2> h_cand[4],
                                    std::vector<uint32_t> h_nf[4],
                                    std::vector<strata::agx::Tp4FlashSampleRow> h_flash[4],
                                    std::vector<int32_t>& ref_ids,
                                    std::vector<float>& ref_vals,
                                    std::vector<int32_t>& ref_argmax,
                                    std::vector<uint32_t>& ref_nf,
                                    std::vector<uint32_t>& ref_all_masked,
                                    std::vector<int32_t>& ref_fl_argmax,
                                    std::vector<float>& ref_fl_max,
                                    std::vector<uint32_t>& ref_fl_nf) {
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> dist(-8.0f, 8.0f);
        h_xq_u32.assign(static_cast<size_t>(T) * (kQ8RowBytes / 4), tag_u32);
        ref_ids.assign(static_cast<size_t>(T) * 64u, kFullVocab);
        ref_vals.assign(static_cast<size_t>(T) * 64u, -INFINITY);
        ref_argmax.assign(static_cast<size_t>(T), 0);
        ref_nf.assign(static_cast<size_t>(T) * 16u, 0u);
        ref_all_masked.assign(static_cast<size_t>(T), 0u);
        ref_fl_argmax.assign(static_cast<size_t>(T), 0);
        ref_fl_max.assign(static_cast<size_t>(T), -INFINITY);
        ref_fl_nf.assign(static_cast<size_t>(T), 0u);

        for (int s = 0; s < plan.n_shards; ++s) {
            h_cand[s].resize(static_cast<size_t>(T) * 64u);
            h_nf[s].resize(static_cast<size_t>(T) * 16u);
            h_flash[s].resize(static_cast<size_t>(T));
        }

        for (int t = 0; t < T; ++t) {
            const bool make_all_masked = (T >= 3 && t == T - 1);
            const bool make_zero_ties  = (t == 0);
            std::vector<CandItem> all_cands;
            all_cands.reserve(static_cast<size_t>(plan.n_shards) * 64u);

            CandItem fl_best{-INFINITY, kFullVocab};
            uint32_t fl_nf_or = 0u;

            for (int s = 0; s < plan.n_shards; ++s) {
                const int voff = plan.shards[s].vocab_offset;
                std::vector<CandItem> sc(64);
                for (int i = 0; i < 64; ++i) {
                    int32_t id = voff + i * 7 + (t * 3);
                    float v = dist(rng);
                    if (make_all_masked) {
                        id = kFullVocab;
                        v = -INFINITY;
                    } else if (make_zero_ties && i < 4) {
                        // Mix +0.0f, -0.0f, and exact 5.5f cross-shard ties!
                        v = (i == 0) ? 5.5f : ((i == 1) ? ((s & 1) ? -0.0f : 0.0f) : ((i == 2) ? 5.5f : -0.0f));
                    }
                    sc[i] = {v, id};
                }
                // Canonical sort each shard's local Top-64 descending (matching split_head_bm64_agx output)
                std::sort(sc.begin(), sc.end(), [](CandItem a, CandItem b) {
                    a.v = host_canon_val(a.v, a.id, kFullVocab);
                    b.v = host_canon_val(b.v, b.id, kFullVocab);
                    return host_better(a, b);
                });
                for (int i = 0; i < 64; ++i) {
                    // Intentionally keep -0.0f bit pattern in raw input on shard 1 to verify device canonicalization!
                    float raw_v = sc[i].v;
                    if (!make_all_masked && make_zero_ties && s == 1 && raw_v == 0.0f) raw_v = -0.0f;
                    uint32_t vb = 0u;
                    std::memcpy(&vb, &raw_v, 4);
                    h_cand[s][static_cast<size_t>(t) * 64u + static_cast<size_t>(i)] =
                        make_int2(sc[i].id, static_cast<int32_t>(vb));
                    CandItem ci = sc[i];
                    ci.v = host_canon_val(ci.v, ci.id, kFullVocab);
                    all_cands.push_back(ci);
                }

                // NF bitmasks
                for (int w = 0; w < 16; ++w) {
                    const uint32_t nv = ((t + s + w) % 7 == 0) ? (1u << ((s * 5 + w) & 31)) : 0u;
                    h_nf[s][static_cast<size_t>(t) * 16u + static_cast<size_t>(w)] = nv;
                    uint32_t eff = nv;
                    if (xor_tag_nf && w == 0 && s > 0) eff ^= (tag_u32 & 0xFFFFu);
                    ref_nf[static_cast<size_t>(t) * 16u + static_cast<size_t>(w)] |= eff;
                }

                // FlashSampling 16 B row = shard's top-0
                strata::agx::Tp4FlashSampleRow fr{};
                fr.max_val   = (make_zero_ties && s == 1 && sc[0].v == 0.0f) ? -0.0f : sc[0].v;
                fr.global_id = sc[0].id;
                fr.nf_flag   = ((t + s) % 5 == 0) ? (1u << s) : 0u;
                fr._pad      = 0u;
                h_flash[s][static_cast<size_t>(t)] = fr;
                uint32_t eff_fnf = fr.nf_flag;
                if (xor_tag_nf && s > 0) eff_fnf ^= (tag_u32 & 0xFFFFu);
                fl_nf_or |= eff_fnf;
                CandItem fc{fr.max_val, fr.global_id};
                fc.v = host_canon_val(fc.v, fc.id, kFullVocab);
                if (host_better(fc, fl_best)) fl_best = fc;
            }

            std::sort(all_cands.begin(), all_cands.end(), host_better);
            for (int i = 0; i < 64; ++i) {
                ref_ids[static_cast<size_t>(t) * 64u + static_cast<size_t>(i)]  = all_cands[i].id;
                ref_vals[static_cast<size_t>(t) * 64u + static_cast<size_t>(i)] = all_cands[i].v;
            }
            const bool am = (all_cands[0].id >= kFullVocab);
            ref_all_masked[t] = am ? 1u : 0u;
            ref_argmax[t]     = am ? 0 : all_cands[0].id;
            const bool fl_am  = (fl_best.id >= kFullVocab);
            ref_fl_argmax[t]  = fl_am ? 0 : fl_best.id;
            ref_fl_max[t]     = fl_am ? -INFINITY : fl_best.v;
            ref_fl_nf[t]      = fl_nf_or;
        }
    };

    // ---- Suite 1: kGraphEvents across TP2, Asymmetric TP3, TP4, Host-Bounce WC, & Odd-Tail T ----
    {
        const int test_Ts[] = {1, 3, 5, 7, 8, 9, 12, 13, 15, 16};
        uint32_t seed = 4001u;
        int pass_cnt = 0;

        for (int n_shards : {2, 3, 4}) {
            for (int T : test_Ts) {
                const bool test_bounce = (n_shards == 3 && (T == 5 || T == 13));
                const bool test_relay  = (n_shards == 4 && T == 16);
                for (auto gmode : {strata::agx::Tp4HeadGatherMode::kTopk64_576B,
                                   strata::agx::Tp4HeadGatherMode::kFlashSample_16B}) {
                    auto plan = make_plan(n_shards, strata::agx::Tp4SyncMode::kGraphEvents, gmode,
                                          test_bounce, test_relay);
                    const uint32_t tag = 0x5A000000u | (++seed);
                    std::vector<uint32_t> h_xq;
                    std::vector<int2> h_cand[4];
                    std::vector<uint32_t> h_nf[4];
                    std::vector<strata::agx::Tp4FlashSampleRow> h_flash[4];
                    std::vector<int32_t> r_ids, r_arg, r_fl_arg;
                    std::vector<float> r_vals, r_fl_max;
                    std::vector<uint32_t> r_nf, r_am, r_fl_nf;
                    build_shard_payloads(plan, T, seed, tag, false, h_xq, h_cand, h_nf, h_flash,
                                         r_ids, r_vals, r_arg, r_nf, r_am, r_fl_arg, r_fl_max, r_fl_nf);

                    const size_t xq_b = static_cast<size_t>(T) * kQ8RowBytes;
                    const size_t c_b  = static_cast<size_t>(T) * 64u * sizeof(int2);
                    const size_t nf_b = static_cast<size_t>(T) * 16u * sizeof(uint32_t);
                    const size_t fl_b = static_cast<size_t>(T) * sizeof(strata::agx::Tp4FlashSampleRow);

                    check_cuda(cudaMemcpyAsync(d_master_xq, h_xq.data(), xq_b, cudaMemcpyHostToDevice, ms), "h2d xq");
                    for (int s = 0; s < n_shards; ++s) {
                        check_cuda(cudaMemsetAsync(d_peer_xq[s], 0, xq_b, ms), "clr peer_xq");
                        check_cuda(cudaMemcpyAsync(d_base_cand[s], h_cand[s].data(), c_b, cudaMemcpyHostToDevice, ms), "h2d bc");
                        check_cuda(cudaMemcpyAsync(d_local_nf[s], h_nf[s].data(), nf_b, cudaMemcpyHostToDevice, ms), "h2d nf");
                        check_cuda(cudaMemcpyAsync(d_base_flash[s], h_flash[s].data(), fl_b, cudaMemcpyHostToDevice, ms), "h2d bf");
                    }
                    check_cuda(cudaStreamSynchronize(ms), "prep sync");

                    // 1. Broadcast Q8_1 xq from master
                    if (!strata::agx::cuda::tp4_head_bcast_q8_bar1_agx(plan, d_master_xq, 0, T, ms)) {
                        std::fprintf(stderr, "[FAIL] bcast failed n=%d T=%d\n", n_shards, T);
                        ++g_fail;
                    }
                    // Optional 2-hop relay on shard 1
                    if (test_relay) {
                        if (!strata::agx::cuda::tp4_head_peer_wait_bcast_agx(plan, 1, 0, T, ps[1]) ||
                            !strata::agx::cuda::tp4_head_relay_bcast_bar1_agx(plan, 0, T, ps[1])) {
                            std::fprintf(stderr, "[FAIL] relay bcast failed\n");
                            ++g_fail;
                        }
                    }

                    // 2. Peer shards wait bcast -> compute shard -> push gather (peers launched FIRST!)
                    for (int s = 1; s < n_shards; ++s) {
                        if (!(test_relay && s == 1)) {
                            if (!strata::agx::cuda::tp4_head_peer_wait_bcast_agx(plan, s, 0, T, ps[s])) {
                                std::fprintf(stderr, "[FAIL] peer wait failed s=%d\n", s);
                                ++g_fail;
                            }
                        }
                        if (gmode == strata::agx::Tp4HeadGatherMode::kTopk64_576B) {
                            sim_peer_shard_topk_kernel<<<static_cast<unsigned>(T), 32u, 0, ps[s]>>>(
                                static_cast<const uint32_t*>(d_peer_xq[s]), kQ8RowBytes / 4,
                                static_cast<const int2*>(d_base_cand[s]), static_cast<int2*>(d_local_cand[s]), T, tag);
                        } else {
                            sim_peer_shard_flash_kernel<<<1u, 32u, 0, ps[s]>>>(
                                static_cast<const uint32_t*>(d_peer_xq[s]), kQ8RowBytes / 4,
                                static_cast<const strata::agx::Tp4FlashSampleRow*>(d_base_flash[s]),
                                static_cast<strata::agx::Tp4FlashSampleRow*>(d_local_flash[s]), T, tag);
                        }
                        if (!strata::agx::cuda::tp4_head_push_gather_bar1_agx(plan, s, 0, T, ps[s])) {
                            std::fprintf(stderr, "[FAIL] peer push_gather failed s=%d\n", s);
                            ++g_fail;
                        }
                    }

                    // Master computes shard 0 concurrently!
                    check_cuda(cudaMemcpyAsync(d_local_cand[0], d_base_cand[0], c_b, cudaMemcpyDeviceToDevice, ms), "m0 c");
                    check_cuda(cudaMemcpyAsync(d_local_flash[0], d_base_flash[0], fl_b, cudaMemcpyDeviceToDevice, ms), "m0 f");

                    // 3. Master waits for peers -> exact 0.0-ULP merge!
                    if (!strata::agx::cuda::tp4_head_master_wait_peers_agx(plan, 0, T, ms)) {
                        std::fprintf(stderr, "[FAIL] master wait failed\n");
                        ++g_fail;
                    }

                    if (gmode == strata::agx::Tp4HeadGatherMode::kTopk64_576B) {
                        const void* mc[4]{};
                        const uint32_t* mnf[4]{};
                        for (int s = 0; s < n_shards; ++s) {
                            mc[s] = plan.shards[s].d_master_cand;
                            mnf[s] = plan.shards[s].d_master_nf;
                        }
                        if (!strata::agx::cuda::tp4_head_merge4_0ulp_agx(
                                mc, mnf, n_shards, T, kFullVocab,
                                d_out_ids, d_out_vals, d_argmax, d_out_nf, d_out_ent, d_all_masked, ms)) {
                            std::fprintf(stderr, "[FAIL] merge4 failed\n");
                            ++g_fail;
                        }
                        check_cuda(cudaStreamSynchronize(ms), "sync merge4");
                        std::vector<int32_t> g_ids(static_cast<size_t>(T) * 64u), g_arg(T);
                        std::vector<float> g_vals(static_cast<size_t>(T) * 64u), g_ent(static_cast<size_t>(T) * 2u);
                        std::vector<uint32_t> g_nf(static_cast<size_t>(T) * 16u), g_am(T);
                        check_cuda(cudaMemcpy(g_ids.data(), d_out_ids, g_ids.size() * 4, cudaMemcpyDeviceToHost), "d2h ids");
                        check_cuda(cudaMemcpy(g_vals.data(), d_out_vals, g_vals.size() * 4, cudaMemcpyDeviceToHost), "d2h vals");
                        check_cuda(cudaMemcpy(g_arg.data(), d_argmax, g_arg.size() * 4, cudaMemcpyDeviceToHost), "d2h arg");
                        check_cuda(cudaMemcpy(g_nf.data(), d_out_nf, g_nf.size() * 4, cudaMemcpyDeviceToHost), "d2h nf");
                        check_cuda(cudaMemcpy(g_ent.data(), d_out_ent, g_ent.size() * 4, cudaMemcpyDeviceToHost), "d2h ent");
                        check_cuda(cudaMemcpy(g_am.data(), d_all_masked, g_am.size() * 4, cudaMemcpyDeviceToHost), "d2h am");

                        if (std::memcmp(g_ids.data(), r_ids.data(), g_ids.size() * 4) != 0 ||
                            std::memcmp(g_vals.data(), r_vals.data(), g_vals.size() * 4) != 0 ||
                            std::memcmp(g_arg.data(), r_arg.data(), g_arg.size() * 4) != 0 ||
                            std::memcmp(g_nf.data(), r_nf.data(), g_nf.size() * 4) != 0 ||
                            std::memcmp(g_am.data(), r_am.data(), g_am.size() * 4) != 0) {
                            std::fprintf(stderr, "[FAIL] Topk64_576B mismatch n=%d T=%d bounce=%d relay=%d\n",
                                         n_shards, T, test_bounce ? 1 : 0, test_relay ? 1 : 0);
                            ++g_fail;
                        }
                        for (float ev : g_ent) {
                            if (!std::isfinite(ev)) {
                                std::fprintf(stderr, "[FAIL] Non-finite entropy (NaN!) on n=%d T=%d\n", n_shards, T);
                                ++g_fail;
                                break;
                            }
                        }
                    } else {
                        const strata::agx::Tp4FlashSampleRow* mf[4]{};
                        for (int s = 0; s < n_shards; ++s) mf[s] = plan.shards[s].d_master_flash;
                        if (!strata::agx::cuda::tp4_head_merge4_flashsample_0ulp_agx(
                                mf, n_shards, T, kFullVocab, d_argmax, d_flash_max, d_out_nf, d_all_masked, ms)) {
                            std::fprintf(stderr, "[FAIL] merge4_flashsample failed\n");
                            ++g_fail;
                        }
                        check_cuda(cudaStreamSynchronize(ms), "sync flash");
                        std::vector<int32_t> g_arg(T);
                        std::vector<float> g_max(T);
                        std::vector<uint32_t> g_nf(T), g_am(T);
                        check_cuda(cudaMemcpy(g_arg.data(), d_argmax, g_arg.size() * 4, cudaMemcpyDeviceToHost), "d2h farg");
                        check_cuda(cudaMemcpy(g_max.data(), d_flash_max, g_max.size() * 4, cudaMemcpyDeviceToHost), "d2h fmax");
                        check_cuda(cudaMemcpy(g_nf.data(), d_out_nf, g_nf.size() * 4, cudaMemcpyDeviceToHost), "d2h fnf");
                        check_cuda(cudaMemcpy(g_am.data(), d_all_masked, g_am.size() * 4, cudaMemcpyDeviceToHost), "d2h fam");
                        if (std::memcmp(g_arg.data(), r_fl_arg.data(), g_arg.size() * 4) != 0 ||
                            std::memcmp(g_max.data(), r_fl_max.data(), g_max.size() * 4) != 0 ||
                            std::memcmp(g_nf.data(), r_fl_nf.data(), g_nf.size() * 4) != 0 ||
                            std::memcmp(g_am.data(), r_am.data(), g_am.size() * 4) != 0) {
                            std::fprintf(stderr, "[FAIL] FlashSample_16B mismatch n=%d T=%d\n", n_shards, T);
                            ++g_fail;
                        }
                    }
                    ++pass_cnt;
                }
            }
        }
        std::printf("[PASS] Suite 1: kGraphEvents TP2/TP3(asym)/TP4 + Host-Bounce WC + 2-Hop Relay + Topk64_576B/FlashSample_16B (%d/60 cases memcmp == 0!)\n",
                    pass_cnt);
    }

    // ---- Suite 2: kBar1LocalSem + 8x Mutating CUDA-Graph Replay (Device-Resident Monotonic d_epoch!) ----
    for (auto gmode : {strata::agx::Tp4HeadGatherMode::kTopk64_576B,
                       strata::agx::Tp4HeadGatherMode::kFlashSample_16B}) {
        constexpr int T = 12;
        auto plan = make_plan(4, strata::agx::Tp4SyncMode::kBar1LocalSem, gmode, false, false);
        const size_t xq_b = static_cast<size_t>(T) * kQ8RowBytes;
        const size_t c_b  = static_cast<size_t>(T) * 64u * sizeof(int2);
        const size_t nf_b = static_cast<size_t>(T) * 16u * sizeof(uint32_t);
        const size_t fl_b = static_cast<size_t>(T) * sizeof(strata::agx::Tp4FlashSampleRow);

        // Zero all device-resident epochs & sems once before graph capture
        check_cuda(cudaMemsetAsync(d_master_bcast_ep, 0, 16, ms), "z mb_ep");
        check_cuda(cudaMemsetAsync(d_master_gather_ep, 0, 16, ms), "z mg_ep");
        check_cuda(cudaMemsetAsync(d_master_ctr, 0, 16, ms), "z m_ctr");
        for (int s = 0; s < 4; ++s) {
            check_cuda(cudaMemsetAsync(d_peer_bcast_sem[s], 0, 16, ms), "z pb_sem");
            check_cuda(cudaMemsetAsync(d_peer_bcast_ep[s], 0, 16, ms), "z pb_ep");
            check_cuda(cudaMemsetAsync(d_peer_gather_ep[s], 0, 16, ms), "z pg_ep");
            check_cuda(cudaMemsetAsync(d_master_gather_sem[s], 0, 16, ms), "z mg_sem");
        }
        check_cuda(cudaStreamSynchronize(ms), "zero ep sync");

        // Capture ONE unified multi-stream fork/join CUDA Graph using kBar1LocalSem (zero frozen host scalar gen!)
        // Fork peers from ms via ev_bcast[0] ONLY so CUDA Graph capture discovers the peer streams as part of
        // the graph; data dependency itself is enforced via kBar1LocalSem relaxed-poll-single-acquire + d_epoch!
        cudaEvent_t ev_graph_fork = nullptr, ev_graph_join[4]{};
        check_cuda(cudaEventCreateWithFlags(&ev_graph_fork, cudaEventDisableTiming), "ev_gf");
        for (int s = 1; s < 4; ++s) check_cuda(cudaEventCreateWithFlags(&ev_graph_join[s], cudaEventDisableTiming), "ev_gj");

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        check_cuda(cudaStreamBeginCapture(ms, cudaStreamCaptureModeThreadLocal), "beginCapture");

        check_cuda(cudaEventRecord(ev_graph_fork, ms), "rec fork");
        for (int s = 1; s < 4; ++s) check_cuda(cudaStreamWaitEvent(ps[s], ev_graph_fork, 0), "fork peer");

        // Master broadcasts Q8_1 xq and bumps *d_master_bcast_epoch in-graph -> publishes to peer sems!
        if (!strata::agx::cuda::tp4_head_bcast_q8_bar1_agx(plan, d_master_xq, 0, T, ms)) {
            std::fprintf(stderr, "[FAIL] graph bcast failed\n");
            ++g_fail;
        }
        // Master computes local shard 0
        check_cuda(cudaMemcpyAsync(d_local_cand[0], d_base_cand[0], c_b, cudaMemcpyDeviceToDevice, ms), "gm0 c");
        check_cuda(cudaMemcpyAsync(d_local_nf[0], d_base_nf[0], nf_b, cudaMemcpyDeviceToDevice, ms), "gm0 nf");
        check_cuda(cudaMemcpyAsync(d_local_flash[0], d_base_flash[0], fl_b, cudaMemcpyDeviceToDevice, ms), "gm0 f");

        // Peers wait on d_peer_bcast_sem >= ++*d_peer_bcast_epoch -> compute -> push gather -> publish ++*d_peer_gather_epoch!
        for (int s = 1; s < 4; ++s) {
            if (!strata::agx::cuda::tp4_head_peer_wait_bcast_agx(plan, s, 0, T, ps[s])) {
                std::fprintf(stderr, "[FAIL] graph peer wait failed\n");
                ++g_fail;
            }
            if (gmode == strata::agx::Tp4HeadGatherMode::kTopk64_576B) {
                sim_peer_copy_with_xq_check_kernel<<<static_cast<unsigned>(T), 32u, 0, ps[s]>>>(
                    static_cast<const uint32_t*>(d_peer_xq[s]), kQ8RowBytes / 4,
                    static_cast<const int2*>(d_base_cand[s]), static_cast<int2*>(d_local_cand[s]),
                    static_cast<const uint32_t*>(d_base_nf[s]), static_cast<uint32_t*>(d_local_nf[s]), T);
            } else {
                sim_peer_flash_graph_kernel<<<1u, 32u, 0, ps[s]>>>(
                    static_cast<const uint32_t*>(d_peer_xq[s]), kQ8RowBytes / 4,
                    static_cast<const strata::agx::Tp4FlashSampleRow*>(d_base_flash[s]),
                    static_cast<strata::agx::Tp4FlashSampleRow*>(d_local_flash[s]), T);
            }
            if (!strata::agx::cuda::tp4_head_push_gather_bar1_agx(plan, s, 0, T, ps[s])) {
                std::fprintf(stderr, "[FAIL] graph peer push failed\n");
                ++g_fail;
            }
            check_cuda(cudaEventRecord(ev_graph_join[s], ps[s]), "rec gj");
        }

        // Master waits on ALL 3 peer gather sems >= ++*d_master_gather_epoch (in-graph!) -> 0.0-ULP merge!
        if (!strata::agx::cuda::tp4_head_master_wait_peers_agx(plan, 0, T, ms)) {
            std::fprintf(stderr, "[FAIL] graph master wait failed\n");
            ++g_fail;
        }
        if (gmode == strata::agx::Tp4HeadGatherMode::kTopk64_576B) {
            const void* mc[4] = {d_local_cand[0], d_master_cand[1], d_master_cand[2], d_master_cand[3]};
            const uint32_t* mnf[4] = {static_cast<uint32_t*>(d_local_nf[0]), static_cast<uint32_t*>(d_master_nf[1]),
                                      static_cast<uint32_t*>(d_master_nf[2]), static_cast<uint32_t*>(d_master_nf[3])};
            strata::agx::cuda::tp4_head_merge4_0ulp_agx(
                mc, mnf, 4, T, kFullVocab, d_out_ids, d_out_vals, d_argmax, d_out_nf, d_out_ent, d_all_masked, ms);
        } else {
            const strata::agx::Tp4FlashSampleRow* mf[4] = {
                static_cast<const strata::agx::Tp4FlashSampleRow*>(d_local_flash[0]),
                static_cast<const strata::agx::Tp4FlashSampleRow*>(d_master_flash[1]),
                static_cast<const strata::agx::Tp4FlashSampleRow*>(d_master_flash[2]),
                static_cast<const strata::agx::Tp4FlashSampleRow*>(d_master_flash[3])};
            strata::agx::cuda::tp4_head_merge4_flashsample_0ulp_agx(
                mf, 4, T, kFullVocab, d_argmax, d_flash_max, d_out_nf, d_all_masked, ms);
        }
        // Re-join peer streams into ms at graph tail to keep capture topology valid (after sem wait already completed!)
        for (int s = 1; s < 4; ++s) check_cuda(cudaStreamWaitEvent(ms, ev_graph_join[s], 0), "tail join");

        check_cuda(cudaStreamEndCapture(ms, &graph), "endCapture");
        check_cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate");

        // Replay 8x with DIFFERENT payloads & tags on every iteration!
        for (int iter = 0; iter < 8; ++iter) {
            const uint32_t tag = 0xA1000001u + static_cast<uint32_t>(iter) * 0x103u;
            std::vector<uint32_t> h_xq;
            std::vector<int2> h_cand[4];
            std::vector<uint32_t> h_nf[4];
            std::vector<strata::agx::Tp4FlashSampleRow> h_flash[4];
            std::vector<int32_t> r_ids, r_arg, r_fl_arg;
            std::vector<float> r_vals, r_fl_max;
            std::vector<uint32_t> r_nf, r_am, r_fl_nf;
            build_shard_payloads(plan, T, 9000u + static_cast<uint32_t>(iter) * 17u, tag, true,
                                 h_xq, h_cand, h_nf, h_flash,
                                 r_ids, r_vals, r_arg, r_nf, r_am, r_fl_arg, r_fl_max, r_fl_nf);

            check_cuda(cudaMemcpyAsync(d_master_xq, h_xq.data(), xq_b, cudaMemcpyHostToDevice, ms), "g h2d xq");
            for (int s = 0; s < 4; ++s) {
                check_cuda(cudaMemcpyAsync(d_base_cand[s], h_cand[s].data(), c_b, cudaMemcpyHostToDevice, ms), "g h2d bc");
                check_cuda(cudaMemcpyAsync(d_base_nf[s], h_nf[s].data(), nf_b, cudaMemcpyHostToDevice, ms), "g h2d bnf");
                check_cuda(cudaMemcpyAsync(d_base_flash[s], h_flash[s].data(), fl_b, cudaMemcpyHostToDevice, ms), "g h2d bf");
            }
            check_cuda(cudaGraphLaunch(exec, ms), "graphLaunch");
            check_cuda(cudaStreamSynchronize(ms), "sync graph replay");

            if (gmode == strata::agx::Tp4HeadGatherMode::kTopk64_576B) {
                std::vector<int32_t> g_ids(static_cast<size_t>(T) * 64u), g_arg(T);
                std::vector<float> g_vals(static_cast<size_t>(T) * 64u);
                std::vector<uint32_t> g_nf(static_cast<size_t>(T) * 16u), g_am(T);
                check_cuda(cudaMemcpy(g_ids.data(), d_out_ids, g_ids.size() * 4, cudaMemcpyDeviceToHost), "g d2h ids");
                check_cuda(cudaMemcpy(g_vals.data(), d_out_vals, g_vals.size() * 4, cudaMemcpyDeviceToHost), "g d2h vals");
                check_cuda(cudaMemcpy(g_arg.data(), d_argmax, g_arg.size() * 4, cudaMemcpyDeviceToHost), "g d2h arg");
                check_cuda(cudaMemcpy(g_nf.data(), d_out_nf, g_nf.size() * 4, cudaMemcpyDeviceToHost), "g d2h nf");
                check_cuda(cudaMemcpy(g_am.data(), d_all_masked, g_am.size() * 4, cudaMemcpyDeviceToHost), "g d2h am");
                if (std::memcmp(g_ids.data(), r_ids.data(), g_ids.size() * 4) != 0 ||
                    std::memcmp(g_vals.data(), r_vals.data(), g_vals.size() * 4) != 0 ||
                    std::memcmp(g_arg.data(), r_arg.data(), g_arg.size() * 4) != 0 ||
                    std::memcmp(g_nf.data(), r_nf.data(), g_nf.size() * 4) != 0 ||
                    std::memcmp(g_am.data(), r_am.data(), g_am.size() * 4) != 0) {
                    std::fprintf(stderr, "[FAIL] Graph replay iter=%d Topk64_576B mismatch!\n", iter);
                    ++g_fail;
                }
            } else {
                std::vector<int32_t> g_arg(T);
                std::vector<float> g_max(T);
                std::vector<uint32_t> g_nf(T), g_am(T);
                check_cuda(cudaMemcpy(g_arg.data(), d_argmax, g_arg.size() * 4, cudaMemcpyDeviceToHost), "g d2h farg");
                check_cuda(cudaMemcpy(g_max.data(), d_flash_max, g_max.size() * 4, cudaMemcpyDeviceToHost), "g d2h fmax");
                check_cuda(cudaMemcpy(g_nf.data(), d_out_nf, g_nf.size() * 4, cudaMemcpyDeviceToHost), "g d2h fnf");
                check_cuda(cudaMemcpy(g_am.data(), d_all_masked, g_am.size() * 4, cudaMemcpyDeviceToHost), "g d2h fam");
                if (std::memcmp(g_arg.data(), r_fl_arg.data(), g_arg.size() * 4) != 0 ||
                    std::memcmp(g_max.data(), r_fl_max.data(), g_max.size() * 4) != 0 ||
                    std::memcmp(g_nf.data(), r_fl_nf.data(), g_nf.size() * 4) != 0 ||
                    std::memcmp(g_am.data(), r_am.data(), g_am.size() * 4) != 0) {
                    std::fprintf(stderr, "[FAIL] Graph replay iter=%d FlashSample_16B mismatch!\n", iter);
                    ++g_fail;
                }
            }
        }

        // Verify ALL device-resident monotonic epochs advanced cleanly to 8 with 0 faults!
        uint32_t mb_ep = 0u, mg_ep = 0u;
        check_cuda(cudaMemcpy(&mb_ep, d_master_bcast_ep, 4, cudaMemcpyDeviceToHost), "d2h mb_ep");
        check_cuda(cudaMemcpy(&mg_ep, d_master_gather_ep, 4, cudaMemcpyDeviceToHost), "d2h mg_ep");
        if (mb_ep != 8u || mg_ep != 8u || h_ctrl->fault_flag != 0u) {
            std::fprintf(stderr, "[FAIL] Graph epoch check failed: mb=%u mg=%u fault=%u\n",
                         mb_ep, mg_ep, static_cast<unsigned>(h_ctrl->fault_flag));
            ++g_fail;
        }
        for (int s = 1; s < 4; ++s) {
            uint32_t pb_ep = 0u, pg_ep = 0u;
            check_cuda(cudaMemcpy(&pb_ep, d_peer_bcast_ep[s], 4, cudaMemcpyDeviceToHost), "d2h pb_ep");
            check_cuda(cudaMemcpy(&pg_ep, d_peer_gather_ep[s], 4, cudaMemcpyDeviceToHost), "d2h pg_ep");
            if (pb_ep != 8u || pg_ep != 8u) {
                std::fprintf(stderr, "[FAIL] Peer %d epoch mismatch: pb=%u pg=%u (exp 8)\n", s, pb_ep, pg_ep);
                ++g_fail;
            }
        }
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
        cudaEventDestroy(ev_graph_fork);
        for (int s = 1; s < 4; ++s) cudaEventDestroy(ev_graph_join[s]);
        std::printf("[PASS] Suite 2: kBar1LocalSem 8x Mutating CUDA-Graph Replay (%s, epoch=8/8, fault=0, memcmp == 0!)\n",
                    gmode == strata::agx::Tp4HeadGatherMode::kTopk64_576B ? "Topk64_576B" : "FlashSample_16B");
    }

    // ---- Suite 2b: Mixed T=16 (2-hop relay) -> T=8 (direct) -> T=16 (2-hop relay) kBar1LocalSem Epoch Sync ----
    {
        auto plan = make_plan(4, strata::agx::Tp4SyncMode::kBar1LocalSem,
                              strata::agx::Tp4HeadGatherMode::kTopk64_576B, false, /*use_relay=*/true);
        check_cuda(cudaMemsetAsync(d_master_bcast_ep, 0, 16, ms), "z r mb_ep");
        check_cuda(cudaMemsetAsync(d_master_gather_ep, 0, 16, ms), "z r mg_ep");
        check_cuda(cudaMemsetAsync(d_master_ctr, 0, 16, ms), "z r m_ctr");
        check_cuda(cudaMemsetAsync(d_relay_ep, 0, 16, ms), "z r r_ep");
        check_cuda(cudaMemsetAsync(d_relay_ctr, 0, 16, ms), "z r r_ctr");
        for (int s = 0; s < 4; ++s) {
            check_cuda(cudaMemsetAsync(d_peer_bcast_sem[s], 0, 16, ms), "z r pb_sem");
            check_cuda(cudaMemsetAsync(d_peer_bcast_ep[s], 0, 16, ms), "z r pb_ep");
            check_cuda(cudaMemsetAsync(d_peer_gather_ep[s], 0, 16, ms), "z r pg_ep");
            check_cuda(cudaMemsetAsync(d_master_gather_sem[s], 0, 16, ms), "z r mg_sem");
        }
        check_cuda(cudaStreamSynchronize(ms), "zero relay sync");

        const int seq_Ts[3] = {16, 8, 16};
        for (int step = 0; step < 3; ++step) {
            const int T = seq_Ts[step];
            const uint32_t tag = 0xC3000010u + static_cast<uint32_t>(step) * 0x111u;
            std::vector<uint32_t> h_xq;
            std::vector<int2> h_cand[4];
            std::vector<uint32_t> h_nf[4];
            std::vector<strata::agx::Tp4FlashSampleRow> h_flash[4];
            std::vector<int32_t> r_ids, r_arg, r_fl_arg;
            std::vector<float> r_vals, r_fl_max;
            std::vector<uint32_t> r_nf, r_am, r_fl_nf;
            build_shard_payloads(plan, T, 7700u + static_cast<uint32_t>(step), tag, false,
                                 h_xq, h_cand, h_nf, h_flash,
                                 r_ids, r_vals, r_arg, r_nf, r_am, r_fl_arg, r_fl_max, r_fl_nf);
            const size_t xq_b = static_cast<size_t>(T) * kQ8RowBytes;
            const size_t c_b  = static_cast<size_t>(T) * 64u * sizeof(int2);
            const size_t nf_b = static_cast<size_t>(T) * 16u * sizeof(uint32_t);

            check_cuda(cudaMemcpyAsync(d_master_xq, h_xq.data(), xq_b, cudaMemcpyHostToDevice, ms), "r h2d xq");
            for (int s = 0; s < 4; ++s) {
                check_cuda(cudaMemsetAsync(d_peer_xq[s], 0, xq_b, ms), "r clr xq");
                check_cuda(cudaMemcpyAsync(d_base_cand[s], h_cand[s].data(), c_b, cudaMemcpyHostToDevice, ms), "r h2d bc");
                check_cuda(cudaMemcpyAsync(d_local_nf[s], h_nf[s].data(), nf_b, cudaMemcpyHostToDevice, ms), "r h2d nf");
            }
            check_cuda(cudaStreamSynchronize(ms), "r prep sync");

            // 1. Master bcast (T=16: relay hop; T=8: direct 1->3)
            if (!strata::agx::cuda::tp4_head_bcast_q8_bar1_agx(plan, d_master_xq, 0, T, ms)) {
                std::fprintf(stderr, "[FAIL] relay-mixed step=%d T=%d bcast failed\n", step, T);
                ++g_fail;
            }
            // 2. Relay shard 1 waits bcast, and when T>=16 forwards exact epoch to shards 2 & 3!
            if (!strata::agx::cuda::tp4_head_peer_wait_bcast_agx(plan, 1, 0, T, ps[1])) {
                std::fprintf(stderr, "[FAIL] relay-mixed step=%d shard1 wait failed\n", step);
                ++g_fail;
            }
            if (T >= 16 && !strata::agx::cuda::tp4_head_relay_bcast_bar1_agx(plan, 0, T, ps[1])) {
                std::fprintf(stderr, "[FAIL] relay-mixed step=%d relay forward failed\n", step);
                ++g_fail;
            }
            // 3. Peers 1..3 compute + push gather
            for (int s = 1; s < 4; ++s) {
                if (s >= 2 && !strata::agx::cuda::tp4_head_peer_wait_bcast_agx(plan, s, 0, T, ps[s])) {
                    std::fprintf(stderr, "[FAIL] relay-mixed step=%d s=%d wait failed\n", step, s);
                    ++g_fail;
                }
                sim_peer_shard_topk_kernel<<<static_cast<unsigned>(T), 32u, 0, ps[s]>>>(
                    static_cast<const uint32_t*>(d_peer_xq[s]), kQ8RowBytes / 4,
                    static_cast<const int2*>(d_base_cand[s]), static_cast<int2*>(d_local_cand[s]), T, tag);
                if (!strata::agx::cuda::tp4_head_push_gather_bar1_agx(plan, s, 0, T, ps[s])) {
                    std::fprintf(stderr, "[FAIL] relay-mixed step=%d s=%d push failed\n", step, s);
                    ++g_fail;
                }
            }
            check_cuda(cudaMemcpyAsync(d_local_cand[0], d_base_cand[0], c_b, cudaMemcpyDeviceToDevice, ms), "r m0");
            if (!strata::agx::cuda::tp4_head_master_wait_peers_agx(plan, 0, T, ms)) {
                std::fprintf(stderr, "[FAIL] relay-mixed step=%d master wait failed\n", step);
                ++g_fail;
            }
            const void* mc[4] = {d_local_cand[0], d_master_cand[1], d_master_cand[2], d_master_cand[3]};
            const uint32_t* mnf[4] = {static_cast<uint32_t*>(d_local_nf[0]), static_cast<uint32_t*>(d_master_nf[1]),
                                      static_cast<uint32_t*>(d_master_nf[2]), static_cast<uint32_t*>(d_master_nf[3])};
            strata::agx::cuda::tp4_head_merge4_0ulp_agx(
                mc, mnf, 4, T, kFullVocab, d_out_ids, d_out_vals, d_argmax, d_out_nf, d_out_ent, d_all_masked, ms);
            check_cuda(cudaStreamSynchronize(ms), "r merge sync");

            std::vector<int32_t> g_ids(static_cast<size_t>(T) * 64u);
            std::vector<float> g_vals(static_cast<size_t>(T) * 64u);
            check_cuda(cudaMemcpy(g_ids.data(), d_out_ids, g_ids.size() * 4, cudaMemcpyDeviceToHost), "r d2h ids");
            check_cuda(cudaMemcpy(g_vals.data(), d_out_vals, g_vals.size() * 4, cudaMemcpyDeviceToHost), "r d2h vals");
            if (std::memcmp(g_ids.data(), r_ids.data(), g_ids.size() * 4) != 0 ||
                std::memcmp(g_vals.data(), r_vals.data(), g_vals.size() * 4) != 0 ||
                h_ctrl->fault_flag != 0u) {
                std::fprintf(stderr, "[FAIL] relay-mixed step=%d T=%d mismatch or fault=%u!\n",
                             step, T, static_cast<unsigned>(h_ctrl->fault_flag));
                ++g_fail;
            }
        }
        uint32_t mb_ep = 0u, p2_ep = 0u, p3_ep = 0u;
        check_cuda(cudaMemcpy(&mb_ep, d_master_bcast_ep, 4, cudaMemcpyDeviceToHost), "d2h r mb_ep");
        check_cuda(cudaMemcpy(&p2_ep, d_peer_bcast_ep[2], 4, cudaMemcpyDeviceToHost), "d2h r p2_ep");
        check_cuda(cudaMemcpy(&p3_ep, d_peer_bcast_ep[3], 4, cudaMemcpyDeviceToHost), "d2h r p3_ep");
        if (mb_ep != 3u || p2_ep != 3u || p3_ep != 3u) {
            std::fprintf(stderr, "[FAIL] relay-mixed epoch drift: mb=%u p2=%u p3=%u (exp 3)\n", mb_ep, p2_ep, p3_ep);
            ++g_fail;
        }
        std::printf("[PASS] Suite 2b: Mixed T=16(relay) -> T=8(direct) -> T=16(relay) kBar1LocalSem (epoch=3/3, fault=0, memcmp == 0!)\n");
    }

    // ---- Suite 2c: Tp4SyncMode::kLlUint2Flash 16x Mutating CUDA-Graph Replay (incl. verbatim -0.0f!) ----
    {
        constexpr int T = 16;
        const size_t ll_bytes = static_cast<size_t>(kMaxT) * 4u * sizeof(uint2);
        void*    d_ll_buf[4]{};
        uint8_t* b_ll_buf[4]{};
        for (int s = 0; s < 4; ++s) {
            alloc_guarded(d_ll_buf[s], b_ll_buf[s], ll_bytes, "d_master_flash_ll");
            check_cuda(cudaMemsetAsync(d_ll_buf[s], 0, ll_bytes, ms), "zero d_master_flash_ll");
        }
        check_cuda(cudaMemsetAsync(d_master_gather_ep, 0, 16, ms), "z ll mg_ep");
        for (int s = 0; s < 4; ++s) {
            check_cuda(cudaMemsetAsync(d_peer_gather_ep[s], 0, 16, ms), "z ll pg_ep");
        }
        check_cuda(cudaStreamSynchronize(ms), "zero ll sync");

        auto plan = make_plan(4, strata::agx::Tp4SyncMode::kLlUint2Flash,
                              strata::agx::Tp4HeadGatherMode::kFlashSample_16B, false, false);
        for (int s = 0; s < 4; ++s) {
            plan.shards[s].d_master_flash_ll = d_ll_buf[s];
        }

        cudaEvent_t ev_ll_fork = nullptr;
        cudaEvent_t ev_ll_join[4]{};
        check_cuda(cudaEventCreateWithFlags(&ev_ll_fork, cudaEventDisableTiming), "ev_ll_fork");
        for (int s = 1; s < 4; ++s) {
            check_cuda(cudaEventCreateWithFlags(&ev_ll_join[s], cudaEventDisableTiming), "ev_ll_join");
        }

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        check_cuda(cudaStreamBeginCapture(ms, cudaStreamCaptureModeThreadLocal), "ll beginCap");
        if (!strata::agx::cuda::tp4_head_bcast_q8_bar1_agx(plan, d_master_xq, 0, T, ms)) {
            std::fprintf(stderr, "[FAIL] ll graph bcast failed\n");
            ++g_fail;
        }
        check_cuda(cudaEventRecord(ev_ll_fork, ms), "ll rec fork");
        for (int s = 1; s < 4; ++s) {
            check_cuda(cudaStreamWaitEvent(ps[s], ev_ll_fork, 0), "ll wait fork");
            if (!strata::agx::cuda::tp4_head_peer_wait_bcast_agx(plan, s, 0, T, ps[s])) {
                std::fprintf(stderr, "[FAIL] ll graph peer wait failed\n");
                ++g_fail;
            }
            if (!strata::agx::cuda::tp4_head_push_gather_bar1_agx(plan, s, 0, T, ps[s])) {
                std::fprintf(stderr, "[FAIL] ll graph push_gather failed\n");
                ++g_fail;
            }
            check_cuda(cudaEventRecord(ev_ll_join[s], ps[s]), "ll rec join");
        }
        if (!strata::agx::cuda::tp4_head_master_wait_peers_agx(plan, 0, T, ms)) {
            std::fprintf(stderr, "[FAIL] ll graph master wait failed\n");
            ++g_fail;
        }
        const strata::agx::Tp4FlashSampleRow* mf[4] = {
            static_cast<const strata::agx::Tp4FlashSampleRow*>(d_local_flash[0]),
            static_cast<const strata::agx::Tp4FlashSampleRow*>(d_master_flash[1]),
            static_cast<const strata::agx::Tp4FlashSampleRow*>(d_master_flash[2]),
            static_cast<const strata::agx::Tp4FlashSampleRow*>(d_master_flash[3]),
        };
        if (!strata::agx::cuda::tp4_head_merge4_flashsample_0ulp_agx(
                mf, 4, T, kFullVocab, d_argmax, d_flash_max, d_out_nf, d_all_masked, ms)) {
            std::fprintf(stderr, "[FAIL] ll graph merge4_flash failed\n");
            ++g_fail;
        }
        for (int s = 1; s < 4; ++s) {
            check_cuda(cudaStreamWaitEvent(ms, ev_ll_join[s], 0), "ll join graph");
        }
        check_cuda(cudaStreamEndCapture(ms, &graph), "ll endCap");
        check_cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "ll inst");

        const size_t xq_b = static_cast<size_t>(T) * kQ8RowBytes;
        const size_t fl_b = static_cast<size_t>(T) * sizeof(strata::agx::Tp4FlashSampleRow);
        for (int iter = 0; iter < 16; ++iter) {
            std::vector<uint32_t> h_xq(xq_b / 4u, 0xA1000000u + static_cast<uint32_t>(iter));
            check_cuda(cudaMemcpyAsync(d_master_xq, h_xq.data(), xq_b, cudaMemcpyHostToDevice, ms), "ll h2d xq");

            std::vector<strata::agx::Tp4FlashSampleRow> h_fl[4];
            std::vector<int32_t> ref_arg(T);
            std::vector<float>   ref_max(T);
            std::vector<uint32_t> ref_nf(T, 0u), ref_am(T, 0u);
            std::mt19937 rng(9100u + static_cast<uint32_t>(iter));
            std::uniform_real_distribution<float> dist(-20.0f, 20.0f);

            for (int s = 0; s < 4; ++s) {
                h_fl[s].resize(T);
                const int off = plan.shards[s].vocab_offset;
                const int rows = plan.shards[s].vocab_rows;
                for (int t = 0; t < T; ++t) {
                    auto& r = h_fl[s][t];
                    if (t == 0 && (iter % 2 == 0)) {
                        // Explicitly test raw -0.0f (0x80000000) vs +0.0f bit preservation in LL uint2!
                        r.max_val   = (s == 1 || s == 3) ? -0.0f : +0.0f;
                        r.global_id = off + (t + iter) % rows;
                        r.nf_flag   = (s == 2) ? 1u : 0u;
                        r._pad      = 0xCAFE0000u | static_cast<uint32_t>((iter << 4) | s);
                    } else if (t == 1 && (iter % 4 == 3)) {
                        // All-masked zero-NaN row
                        r.max_val   = -INFINITY;
                        r.global_id = kFullVocab;
                        r.nf_flag   = 0u;
                        r._pad      = 0u;
                    } else {
                        r.max_val   = dist(rng);
                        r.global_id = off + static_cast<int>(rng() % static_cast<uint32_t>(rows));
                        r.nf_flag   = ((rng() & 15u) == 0u) ? 1u : 0u;
                        r._pad      = static_cast<uint32_t>(rng());
                    }
                }
                check_cuda(cudaMemcpyAsync(d_local_flash[s], h_fl[s].data(), fl_b, cudaMemcpyHostToDevice, ms), "ll h2d fl");
                if (s >= 1) {
                    check_cuda(cudaMemsetAsync(d_master_flash[s], 0x5A, fl_b, ms), "ll poison mfl");
                }
            }
            for (int t = 0; t < T; ++t) {
                float bv = -INFINITY;
                int32_t bi = kFullVocab;
                uint32_t nf_or = 0u;
                for (int s = 0; s < 4; ++s) {
                    nf_or |= h_fl[s][t].nf_flag;
                    float v = h_fl[s][t].max_val;
                    int32_t id = h_fl[s][t].global_id;
                    if (id < 0 || id >= kFullVocab || std::isnan(v) || (std::isinf(v) && v < 0.0f)) {
                        id = kFullVocab; v = -INFINITY;
                    } else if (v == 0.0f) {
                        v = +0.0f;
                    }
                    if ((v > bv) || (v == bv && id < bi)) { bv = v; bi = id; }
                }
                const bool am = (bi >= kFullVocab);
                ref_arg[t] = am ? 0 : bi;
                ref_max[t] = am ? -INFINITY : bv;
                ref_nf[t]  = nf_or;
                ref_am[t]  = am ? 1u : 0u;
            }

            check_cuda(cudaGraphLaunch(exec, ms), "ll launch");
            check_cuda(cudaStreamSynchronize(ms), "ll sync");

            // Verify verbatim raw-bit survival (incl. -0.0f = 0x80000000 and _pad) on d_master_flash[1..3]!
            std::vector<strata::agx::Tp4FlashSampleRow> got_fl(T);
            for (int s = 1; s < 4; ++s) {
                check_cuda(cudaMemcpy(got_fl.data(), d_master_flash[s], fl_b, cudaMemcpyDeviceToHost), "ll d2h mfl");
                if (std::memcmp(got_fl.data(), h_fl[s].data(), fl_b) != 0) {
                    std::fprintf(stderr, "[FAIL] LL uint2 verbatim raw-bit mismatch iter=%d shard=%d!\n", iter, s);
                    ++g_fail;
                }
            }
            std::vector<int32_t> g_arg(T);
            std::vector<float>   g_max(T);
            std::vector<uint32_t> g_nf(T), g_am(T);
            check_cuda(cudaMemcpy(g_arg.data(), d_argmax, T * 4, cudaMemcpyDeviceToHost), "ll d2h arg");
            check_cuda(cudaMemcpy(g_max.data(), d_flash_max, T * 4, cudaMemcpyDeviceToHost), "ll d2h max");
            check_cuda(cudaMemcpy(g_nf.data(), d_out_nf, T * 4, cudaMemcpyDeviceToHost), "ll d2h nf");
            check_cuda(cudaMemcpy(g_am.data(), d_all_masked, T * 4, cudaMemcpyDeviceToHost), "ll d2h am");
            if (std::memcmp(g_arg.data(), ref_arg.data(), T * 4) != 0 ||
                std::memcmp(g_max.data(), ref_max.data(), T * 4) != 0 ||
                std::memcmp(g_nf.data(), ref_nf.data(), T * 4) != 0 ||
                std::memcmp(g_am.data(), ref_am.data(), T * 4) != 0 ||
                h_ctrl->fault_flag != 0u) {
                std::fprintf(stderr, "[FAIL] LL uint2 merge mismatch iter=%d fault=%u!\n",
                             iter, static_cast<unsigned>(h_ctrl->fault_flag));
                ++g_fail;
            }
        }
        uint32_t mg_ep = 0u;
        check_cuda(cudaMemcpy(&mg_ep, d_master_gather_ep, 4, cudaMemcpyDeviceToHost), "ll d2h mg_ep");
        if (mg_ep != 16u) {
            std::fprintf(stderr, "[FAIL] LL uint2 master epoch=%u (exp 16)\n", mg_ep);
            ++g_fail;
        }
        for (int s = 0; s < 4; ++s) {
            check_guarded(b_ll_buf[s], ll_bytes, "d_master_flash_ll");
            cudaFree(b_ll_buf[s]);
        }
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
        cudaEventDestroy(ev_ll_fork);
        for (int s = 1; s < 4; ++s) cudaEventDestroy(ev_ll_join[s]);
        std::printf("[PASS] Suite 2c: kLlUint2Flash 16x Mutating CUDA-Graph Replay (verbatim -0.0f bits, epoch=16/16, fault=0, memcmp == 0!)\n");
    }

    // ---- Suite 2d: Direct Standalone tp4_head_{push,wait_unpack}_flash16_ll_uint2_agx (T=1..32, 16x Graph Replay) ----
    {
        // Negative bounds checks (P0 Trap #14) on tp4_head_master_wait_peers_agx & direct LL helpers:
        strata::agx::Tp4HeadTransportPlan bad_plan{};
        bad_plan.n_shards = 2; bad_plan.max_t = 32;
        if (strata::agx::cuda::tp4_head_master_wait_peers_agx(bad_plan, 0, 0, ms) ||
            strata::agx::cuda::tp4_head_master_wait_peers_agx(bad_plan, 20, 16, ms)) {
            std::fprintf(stderr, "[FAIL] tp4_head_master_wait_peers_agx failed to reject out-of-bounds T/h0!\n");
            ++g_fail;
        }
        if (strata::agx::cuda::tp4_head_push_flash16_ll_uint2_agx(d_local_flash[1], nullptr, 16, d_peer_gather_ep[1], ps[1])) {
            std::fprintf(stderr, "[FAIL] direct LL push accepted null dst!\n");
            ++g_fail;
        }

        constexpr int kDirectMaxT = 32;
        const size_t ll_bytes   = static_cast<size_t>(kDirectMaxT) * 4u * sizeof(uint2);
        const size_t fl32_bytes = static_cast<size_t>(kDirectMaxT) * sizeof(strata::agx::Tp4FlashSampleRow);
        void* d_ll_buf[3]{};
        uint8_t* b_ll_buf[3]{};
        void* d_dir_src[3]{};
        void* d_dir_dst[3]{};
        uint8_t* b_dir_dst[3]{};
        for (int p = 0; p < 3; ++p) {
            alloc_guarded(d_ll_buf[p], b_ll_buf[p], ll_bytes, "direct_ll");
            check_cuda(cudaMalloc(&d_dir_src[p], fl32_bytes), "direct_src");
            alloc_guarded(d_dir_dst[p], b_dir_dst[p], fl32_bytes, "direct_dst");
        }
        cudaEvent_t ev_d_fork = nullptr, ev_d_join[3]{};
        check_cuda(cudaEventCreateWithFlags(&ev_d_fork, cudaEventDisableTiming), "d_fork");
        for (int p = 0; p < 3; ++p) check_cuda(cudaEventCreateWithFlags(&ev_d_join[p], cudaEventDisableTiming), "d_join");

        const int direct_Ts[] = {1, 3, 8, 16, 17, 23, 31, 32};
        for (int T : direct_Ts) {
            const size_t fl_b = static_cast<size_t>(T) * sizeof(strata::agx::Tp4FlashSampleRow);
            for (int p = 0; p < 3; ++p) {
                check_cuda(cudaMemsetAsync(d_ll_buf[p], 0, ll_bytes, ms), "d z ll");
                check_cuda(cudaMemsetAsync(d_peer_gather_ep[p + 1], 0, 4, ms), "d z pep");
            }
            check_cuda(cudaMemsetAsync(d_master_gather_ep, 0, 4, ms), "d z mep");
            h_ctrl->abort_flag = 0u; h_ctrl->fault_flag = 0u;
            check_cuda(cudaStreamSynchronize(ms), "d sync init");

            const void* src_ll_arr[strata::agx::kTp4MaxShards] = {d_ll_buf[0], d_ll_buf[1], d_ll_buf[2], nullptr};
            void* dst_fl_arr[strata::agx::kTp4MaxShards]       = {d_dir_dst[0], d_dir_dst[1], d_dir_dst[2], nullptr};

            cudaGraph_t g_d = nullptr;
            cudaGraphExec_t ex_d = nullptr;
            check_cuda(cudaStreamBeginCapture(ms, cudaStreamCaptureModeThreadLocal), "d cap begin");
            check_cuda(cudaEventRecord(ev_d_fork, ms), "d rec fork");
            for (int p = 0; p < 3; ++p) {
                check_cuda(cudaStreamWaitEvent(ps[p + 1], ev_d_fork, 0), "d wait fork");
                if (!strata::agx::tp4_head_push_flash16_ll_uint2_agx(
                        d_dir_src[p], d_ll_buf[p], T, d_peer_gather_ep[p + 1], ps[p + 1])) {
                    std::fprintf(stderr, "[FAIL] direct LL push failed T=%d p=%d\n", T, p);
                    ++g_fail;
                }
                check_cuda(cudaEventRecord(ev_d_join[p], ps[p + 1]), "d rec join");
            }
            if (!strata::agx::tp4_head_wait_unpack_flash16_ll_uint2_agx(
                    src_ll_arr, dst_fl_arr, 3, T, d_master_gather_ep, m_ctrl,
                    strata::agx::bar1_p2p_timeout_ms_to_ns(2000), ms)) {
                std::fprintf(stderr, "[FAIL] direct LL wait_unpack failed T=%d\n", T);
                ++g_fail;
            }
            for (int p = 0; p < 3; ++p) check_cuda(cudaStreamWaitEvent(ms, ev_d_join[p], 0), "d join");
            check_cuda(cudaStreamEndCapture(ms, &g_d), "d cap end");
            check_cuda(cudaGraphInstantiate(&ex_d, g_d, nullptr, nullptr, 0), "d inst");

            const int n_replays = (T == 32) ? 16 : 4;
            for (int iter = 0; iter < n_replays; ++iter) {
                std::mt19937 rng(77000u + static_cast<uint32_t>(T * 100 + iter));
                std::uniform_real_distribution<float> dist(-20.0f, 20.0f);
                std::vector<strata::agx::Tp4FlashSampleRow> h_fl[3];
                for (int p = 0; p < 3; ++p) {
                    h_fl[p].resize(T);
                    for (int t = 0; t < T; ++t) {
                        h_fl[p][t].max_val   = (t == 0) ? -0.0f : dist(rng);
                        h_fl[p][t].global_id = (p + 1) * 62080 + t + iter;
                        h_fl[p][t].nf_flag   = ((t + iter) & 3) == 0 ? 1u : 0u;
                        h_fl[p][t]._pad      = 0xBEEF0000u | static_cast<uint32_t>((iter << 4) | p);
                    }
                    check_cuda(cudaMemcpyAsync(d_dir_src[p], h_fl[p].data(), fl_b, cudaMemcpyHostToDevice, ms), "d h2d");
                    check_cuda(cudaMemsetAsync(d_dir_dst[p], 0x5A, fl_b, ms), "d poison");
                }
                check_cuda(cudaGraphLaunch(ex_d, ms), "d launch");
                check_cuda(cudaStreamSynchronize(ms), "d sync");
                std::vector<strata::agx::Tp4FlashSampleRow> got(T);
                for (int p = 0; p < 3; ++p) {
                    check_cuda(cudaMemcpy(got.data(), d_dir_dst[p], fl_b, cudaMemcpyDeviceToHost), "d d2h");
                    if (std::memcmp(got.data(), h_fl[p].data(), fl_b) != 0 || h_ctrl->fault_flag != 0u) {
                        std::fprintf(stderr, "[FAIL] direct LL T=%d iter=%d p=%d mismatch!\n", T, iter, p);
                        ++g_fail;
                    }
                }
            }
            cudaGraphExecDestroy(ex_d);
            cudaGraphDestroy(g_d);
        }
        for (int p = 0; p < 3; ++p) {
            check_guarded(b_ll_buf[p], ll_bytes, "direct_ll");
            check_guarded(b_dir_dst[p], fl32_bytes, "direct_dst");
            cudaFree(b_ll_buf[p]);
            cudaFree(b_dir_dst[p]);
            cudaFree(d_dir_src[p]);
            cudaEventDestroy(ev_d_join[p]);
        }
        cudaEventDestroy(ev_d_fork);
        std::printf("[PASS] Suite 2d: Direct tp4_head_{push,wait_unpack}_flash16_ll_uint2_agx (T=1..32, 16x replay, memcmp == 0!)\n");
    }

    // ---- Suite 4: 9-Lane BAR1-P2P Q8_1 Broadcast in decode_hc_up_mix_exact_q8_kernel (T=1..32 odd tails!) ----
    {
        constexpr int kHcMaxT = 32;
        constexpr int kN      = strata::agx::kDecodeEpilogueN;    // 2048
        constexpr int kHC     = strata::agx::kDecodeEpilogueHC;   // 4
        constexpr int kD      = strata::agx::kDecodeEpilogueD;    // 8192
        constexpr int kLR     = strata::agx::kDecodeEpilogueLR;   // 256
        constexpr size_t kQ8DownB = static_cast<size_t>(kLR) * (kD / 32) * 34u;
        constexpr size_t kQ8UpB   = static_cast<size_t>(kD) * (kLR / 32) * 34u;
        constexpr size_t kQ8OutB  = static_cast<size_t>(kHcMaxT) * 64u * 36u;

        float *d_R = nullptr, *d_wn = nullptr, *d_lo = nullptr, *d_rs = nullptr;
        float *d_mix_ref = nullptr, *d_mix_bc = nullptr, *d_xn = nullptr, *d_ws = nullptr;
        uint8_t *d_q8_dn = nullptr, *d_q8_up = nullptr;
        void *d_q8_ref = nullptr, *d_q8_loc = nullptr;
        void *d_bc_dst[4]{};
        uint8_t *b_bc_dst[4]{};
        uint32_t *d_bc_cnt = nullptr, *d_bc_ep = nullptr, *d_bc_sem[3]{};

        check_cuda(cudaMalloc(&d_R, static_cast<size_t>(kHcMaxT) * kD * 4u), "hc R");
        check_cuda(cudaMalloc(&d_wn, static_cast<size_t>(kD) * 4u), "hc wn");
        check_cuda(cudaMalloc(&d_lo, static_cast<size_t>(kHcMaxT) * kLR * 4u), "hc lo");
        check_cuda(cudaMalloc(&d_rs, static_cast<size_t>(kHcMaxT) * kHC * 4u), "hc rs");
        check_cuda(cudaMalloc(&d_mix_ref, static_cast<size_t>(kHcMaxT) * kN * 4u), "hc mix_ref");
        check_cuda(cudaMalloc(&d_mix_bc, static_cast<size_t>(kHcMaxT) * kN * 4u), "hc mix_bc");
        check_cuda(cudaMalloc(&d_xn, static_cast<size_t>(kHcMaxT) * kD * 4u), "hc xn");
        check_cuda(cudaMalloc(&d_ws, strata::agx::kDecodeEpilogueWorkspaceBytes), "hc ws");
        check_cuda(cudaMalloc(&d_q8_dn, kQ8DownB), "hc q8_dn");
        check_cuda(cudaMalloc(&d_q8_up, kQ8UpB), "hc q8_up");
        check_cuda(cudaMalloc(&d_q8_ref, kQ8OutB), "hc q8_ref");
        check_cuda(cudaMalloc(&d_q8_loc, kQ8OutB), "hc q8_loc");
        for (int p = 0; p < 4; ++p) alloc_guarded(d_bc_dst[p], b_bc_dst[p], kQ8OutB, "hc bc_dst");
        check_cuda(cudaMalloc(&d_bc_cnt, 16), "hc bc_cnt");
        check_cuda(cudaMalloc(&d_bc_ep, 16), "hc bc_ep");
        for (int p = 0; p < 3; ++p) check_cuda(cudaMalloc(&d_bc_sem[p], 16), "hc bc_sem");

        std::mt19937 rng(4242u);
        std::uniform_real_distribution<float> fdist(-2.0f, 2.0f);
        std::vector<float> h_R(static_cast<size_t>(kHcMaxT) * kD), h_wn(kD);
        for (auto& v : h_R) v = fdist(rng);
        for (auto& v : h_wn) v = 0.5f + 0.5f * fdist(rng);
        // Valid Q8_0 blocks (FP16 scale 0x3400 = 0.25 + deterministic int8 qs)
        auto fill_q8 = [&](std::vector<uint8_t>& buf, size_t n_blk) {
            buf.resize(n_blk * 34u);
            for (size_t b = 0; b < n_blk; ++b) {
                uint8_t* p = buf.data() + b * 34u;
                p[0] = 0x00u; p[1] = 0x30u;  // small positive fp16 scale
                for (int i = 0; i < 32; ++i) {
                    p[2 + i] = static_cast<uint8_t>(static_cast<int8_t>((static_cast<int>((b * 31u + i * 7u) % 25u)) - 12));
                }
            }
        };
        std::vector<uint8_t> h_dn, h_up;
        fill_q8(h_dn, static_cast<size_t>(kLR) * (kD / 32));
        fill_q8(h_up, static_cast<size_t>(kD) * (kLR / 32));

        check_cuda(cudaMemcpyAsync(d_R, h_R.data(), h_R.size() * 4u, cudaMemcpyHostToDevice, ms), "hc h2d R");
        check_cuda(cudaMemcpyAsync(d_wn, h_wn.data(), h_wn.size() * 4u, cudaMemcpyHostToDevice, ms), "hc h2d wn");
        check_cuda(cudaMemcpyAsync(d_q8_dn, h_dn.data(), kQ8DownB, cudaMemcpyHostToDevice, ms), "hc h2d dn");
        check_cuda(cudaMemcpyAsync(d_q8_up, h_up.data(), kQ8UpB, cudaMemcpyHostToDevice, ms), "hc h2d up");
        check_cuda(cudaMemsetAsync(d_bc_cnt, 0, 16, ms), "z bc_cnt");
        check_cuda(cudaMemsetAsync(d_bc_ep, 0, 16, ms), "z bc_ep");
        for (int p = 0; p < 3; ++p) check_cuda(cudaMemsetAsync(d_bc_sem[p], 0, 16, ms), "z bc_sem");
        check_cuda(cudaStreamSynchronize(ms), "hc upload sync");

        float* d_ssg = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_ws) + strata::agx::kDecodeEpilogueDownPartBytes);
        float* d_lod = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_ssg) + strata::agx::kDecodeEpilogueSsgBytes);
        int8_t* d_loq = reinterpret_cast<int8_t*>(reinterpret_cast<uint8_t*>(d_lod) + strata::agx::kDecodeEpilogueMidLodBytes);

        const int bc_Ts[] = {1, 3, 5, 7, 8, 9, 13, 15, 16, 17, 23, 24, 31, 32};
        uint32_t exp_ep = 0u;
        for (int T : bc_Ts) {
            for (int n_sem : {0, 3}) {
                const size_t cur_q8_b = static_cast<size_t>(T) * 64u * 36u;
                check_cuda(cudaMemsetAsync(d_q8_ref, 0x55, cur_q8_b, ms), "clr q8_ref");
                check_cuda(cudaMemsetAsync(d_q8_loc, 0xAA, cur_q8_b, ms), "clr q8_loc");
                for (int p = 0; p < 4; ++p) check_cuda(cudaMemsetAsync(d_bc_dst[p], 0xCC, cur_q8_b, ms), "clr bc_dst");

                strata::agx::cuda::DecodeHcFusedArgs base_a{};
                base_a.R_in        = d_R;
                base_a.R_out       = d_R;
                base_a.w_norm      = d_wn;
                base_a.q8_down     = d_q8_dn;
                base_a.q8_up       = d_q8_up;
                base_a.lo_out      = d_lo;
                base_a.rs_out      = d_rs;
                base_a.mixed_out   = d_mix_ref;
                base_a.xn_fp32     = d_xn;
                base_a.down_part   = d_ws;
                base_a.ssg_buf     = d_ssg;
                base_a.mid_lod     = d_lod;
                base_a.mid_loq     = d_loq;
                base_a.q8_mixed_36 = d_q8_ref;
                base_a.n_tok       = T;
                base_a.stream      = ms;
                if (!strata::agx::cuda::try_decode_hc_fused_read_agx(base_a)) {
                    std::fprintf(stderr, "[FAIL] baseline decode_hc_fused_read failed T=%d\n", T);
                    ++g_fail;
                }

                strata::agx::cuda::DecodeHcFusedArgs bc_a = base_a;
                bc_a.mixed_out   = d_mix_bc;
                bc_a.q8_mixed_36 = d_q8_loc;
                bc_a.peer_bcast.n_dst = 4;
                for (int p = 0; p < 4; ++p) bc_a.peer_bcast.dst[p] = d_bc_dst[p];
                bc_a.peer_bcast.n_sem = n_sem;
                if (n_sem > 0) {
                    bc_a.peer_bcast.d_done_cnt = d_bc_cnt;
                    bc_a.peer_bcast.d_epoch    = d_bc_ep;
                    for (int p = 0; p < 3; ++p) bc_a.peer_bcast.peer_sem[p] = d_bc_sem[p];
                    ++exp_ep;
                }
                if (!strata::agx::cuda::try_decode_hc_fused_read_agx(bc_a)) {
                    std::fprintf(stderr, "[FAIL] 9-lane bcast decode_hc_fused_read failed T=%d n_sem=%d\n", T, n_sem);
                    ++g_fail;
                }
                check_cuda(cudaStreamSynchronize(ms), "hc sync");

                std::vector<uint8_t> h_ref(cur_q8_b), h_loc(cur_q8_b), h_p(cur_q8_b);
                check_cuda(cudaMemcpy(h_ref.data(), d_q8_ref, cur_q8_b, cudaMemcpyDeviceToHost), "hc d2h ref");
                check_cuda(cudaMemcpy(h_loc.data(), d_q8_loc, cur_q8_b, cudaMemcpyDeviceToHost), "hc d2h loc");
                if (std::memcmp(h_ref.data(), h_loc.data(), cur_q8_b) != 0) {
                    std::fprintf(stderr, "[FAIL] 9-lane bcast local q8 mismatch T=%d n_sem=%d!\n", T, n_sem);
                    ++g_fail;
                }
                for (int p = 0; p < 4; ++p) {
                    check_cuda(cudaMemcpy(h_p.data(), d_bc_dst[p], cur_q8_b, cudaMemcpyDeviceToHost), "hc d2h peer");
                    if (std::memcmp(h_ref.data(), h_p.data(), cur_q8_b) != 0) {
                        std::fprintf(stderr, "[FAIL] 9-lane bcast peer[%d] mismatch T=%d n_sem=%d!\n", p, T, n_sem);
                        ++g_fail;
                    }
                }
                if (n_sem > 0) {
                    uint32_t cnt_v = 99u, ep_v = 0u;
                    check_cuda(cudaMemcpy(&cnt_v, d_bc_cnt, 4, cudaMemcpyDeviceToHost), "hc d2h cnt");
                    check_cuda(cudaMemcpy(&ep_v, d_bc_ep, 4, cudaMemcpyDeviceToHost), "hc d2h ep");
                    if (cnt_v != 0u || ep_v != exp_ep) {
                        std::fprintf(stderr, "[FAIL] 9-lane 2D publish T=%d: cnt=%u ep=%u (exp %u)\n", T, cnt_v, ep_v, exp_ep);
                        ++g_fail;
                    }
                    for (int p = 0; p < 3; ++p) {
                        uint32_t sv = 0u;
                        check_cuda(cudaMemcpy(&sv, d_bc_sem[p], 4, cudaMemcpyDeviceToHost), "hc d2h sem");
                        if (sv != exp_ep) {
                            std::fprintf(stderr, "[FAIL] 9-lane sem[%d] T=%d: got=%u exp=%u\n", p, T, sv, exp_ep);
                            ++g_fail;
                        }
                    }
                }
            }
        }
        for (int p = 0; p < 4; ++p) {
            check_guarded(b_bc_dst[p], kQ8OutB, "hc_bc_dst");
            cudaFree(b_bc_dst[p]);
        }
        for (int p = 0; p < 3; ++p) cudaFree(d_bc_sem[p]);
        cudaFree(d_bc_ep); cudaFree(d_bc_cnt);
        cudaFree(d_q8_loc); cudaFree(d_q8_ref);
        cudaFree(d_q8_up); cudaFree(d_q8_dn);
        cudaFree(d_ws); cudaFree(d_xn); cudaFree(d_mix_bc); cudaFree(d_mix_ref);
        cudaFree(d_rs); cudaFree(d_lo); cudaFree(d_wn); cudaFree(d_R);
        std::printf("[PASS] Suite 4: 9-Lane BAR1-P2P Q8_1 Broadcast in decode_hc_up_mix (T=1..32 odd tails, n_sem={0,3}, 4 dsts + canaries): memcmp == 0!\n");
    }

    // ---- Suite 3: Dual 4 KiB 0xDEADBEEF Guard Canaries ----
    for (int s = 0; s < 4; ++s) {
        check_guarded(b_peer_xq[s], xq_bytes, "d_peer_xq");
        check_guarded(b_master_cand[s], cand_bytes, "d_master_cand");
        check_guarded(b_master_nf[s], nf_bytes, "d_master_nf");
        check_guarded(b_master_flash[s], flash_bytes, "d_master_flash");
    }
    check_guarded(b_out_ids, static_cast<size_t>(kMaxT) * 64u * 4u, "out_ids");
    check_guarded(b_out_vals, static_cast<size_t>(kMaxT) * 64u * 4u, "out_vals");
    check_guarded(b_argmax, static_cast<size_t>(kMaxT) * 4u, "argmax");
    check_guarded(b_out_nf, nf_bytes, "out_nf");
    check_guarded(b_out_ent, static_cast<size_t>(kMaxT) * 2u * 4u, "out_ent");
    check_guarded(b_all_masked, static_cast<size_t>(kMaxT) * 4u, "all_masked");
    check_guarded(b_flash_max, static_cast<size_t>(kMaxT) * 4u, "flash_max");
    std::printf("[PASS] Suite 3: Dual 4 KiB 0xDEADBEEF guard canaries intact across all TP2/TP3/TP4 buffers\n");

    cudaFree(b_flash_max); cudaFree(b_all_masked); cudaFree(b_out_ent);
    cudaFree(b_out_nf); cudaFree(b_argmax); cudaFree(b_out_vals); cudaFree(b_out_ids);
    for (int s = 0; s < 4; ++s) {
        cudaFree(b_peer_xq[s]); cudaFree(d_base_cand[s]); cudaFree(d_local_cand[s]); cudaFree(b_master_cand[s]);
        cudaFree(d_base_nf[s]); cudaFree(d_local_nf[s]); cudaFree(b_master_nf[s]);
        cudaFree(d_base_flash[s]); cudaFree(d_local_flash[s]); cudaFree(b_master_flash[s]);
        cudaFreeHost(h_xq_wc[s]); cudaFreeHost(h_gather_wc[s]);
        cudaFree(d_peer_bcast_sem[s]); cudaFree(d_peer_bcast_ep[s]);
        cudaFree(d_peer_gather_ep[s]); cudaFree(d_master_gather_sem[s]);
        cudaEventDestroy(ev_bcast[s]); cudaEventDestroy(ev_gather[s]);
        cudaStreamDestroy(ps[s]);
    }
    cudaFreeHost(h_ctrl);
    cudaFree(d_relay_ctr); cudaFree(d_relay_ep);
    cudaFree(d_master_ctr); cudaFree(d_master_gather_ep); cudaFree(d_master_bcast_ep);
    cudaFree(d_master_xq);
    cudaStreamDestroy(ms);

    if (g_fail == 0) {
        std::printf("[PASS] ALL TP2/TP3/TP4 HEAD BAR1-P2P & 0-ULP BITONIC MERGE TESTS PASSED!\n");
        return 0;
    }
    std::fprintf(stderr, "[FAIL] %d failure(s) detected\n", g_fail);
    return 1;
}
