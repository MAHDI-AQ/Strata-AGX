// Parity, graph-replay, and safety test for:
//   1. STRATA_QWEN4_GDN_PINGPONG=1: 2-buffer (S + conv4) GDN ping-pong across 20 alternating
//      n_acc==1 vs n_acc==2 steps (plus T==1 and T==3 mixed runs), 0-ULP bitwise exact vs baseline,
//      including SAVE (gdn_state_t2_active_copy) and BYIELD/prefill sync (gdn_state_t2_sync_to_primary_layers).
//   2. Inactive/paused slot preservation (slot_n_tok[slot] == 0 and gi >= n_runs).
//   3. Static CUDA Graph capture + 20-step multi-replay flipping BatchStepMeta.gdn_cur_buf
//      (both pure BatchStepMeta mode and SlotGdnPtrs.parity + simulated RESTORE mode).
//   4. STRATA_QWEN4_INGRAPH_ZERO_EPOCH=1: 1-CTA uint4 root-graph zeroing (aligned + unaligned + epoch guard).
//   5. STRATA_THREAD_LOCAL_CUDA_DEV=1 + STRATA_VERIFY_TLS_DEV=1: thread-local OnDevice cache parity.

#include "strata/core/conversation_cache.hpp"
#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/on_device.hpp"
#include "strata/agx/env_decode.hpp"
#include "strata/core/session.hpp"
#include "strata/core/shared_kv_pool.hpp"
#include "strata/agx/core/batch_meta.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_fails = 0;

void check(bool ok, const std::string& label) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", label.c_str());
    }
}

void ck_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA FAIL %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

float rand_f(std::mt19937& rng, float lo, float hi) {
    std::uniform_real_distribution<float> d(lo, hi);
    return d(rng);
}

#ifdef STRATA_Q4_OPT

// Reference GDN geometry matching Qwen4-35B-A3B head dimensions (S=128, d_conv=4).
struct GdnTestDims {
    int n_slots = 6;
    int n_layers = 3;
    int h_k = 16;
    int h_v = 32;
    int S = 128;
    int C = 8192;         // 2 * h_k * 128 + h_v * 128 = 4096 + 4096 = 8192
    int conv_w_len = 4;
    int conv_hist = 3;
    int max_t = 4;
    float eps = 1e-6f;
    size_t ssm_elems() const { return (size_t) S * (size_t) h_v * (size_t) S; }
    size_t conv_elems() const { return (size_t) C * (size_t) conv_hist; }
    size_t layer_elems() const { return ssm_elems() + conv_elems(); }
    size_t val_dim() const { return (size_t) S * (size_t) h_v; }
};

struct StepSpec {
    int n_runs = 0;
    int slot[8] = {};
    int ntok[8] = {};
    int keep[8] = {};
};

struct StepData {
    std::vector<float> qkv;   // [n_layers, R, C]
    std::vector<float> gate;  // [n_layers, R, h_v]
    std::vector<float> beta;  // [n_layers, R, h_v]
    std::vector<float> z;     // [n_layers, R, S*h_v]
};

static std::vector<StepSpec> make_20_steps_t2_and_mixed(bool t2_only) {
    std::vector<StepSpec> steps(20);
    for (int i = 0; i < 20; ++i) {
        StepSpec sp{};
        if (t2_only) {
            // 4 active slots out of 6 (slots 0,1,3,4 active; slots 2 and 5 paused/inactive!)
            sp.n_runs = 4;
            const int active_slots[4] = {0, 1, 3, 4};
            for (int r = 0; r < 4; ++r) {
                sp.slot[r] = active_slots[r];
                sp.ntok[r] = 2;
                // Deterministic alternating n_acc == 1 vs n_acc == 2 across all 20 steps
                sp.keep[r] = (((i + r) & 1) == 0) ? 1 : 2;
            }
        } else {
            // Alternating T=2 (n_acc=1 vs 2), plus periodic T=1 and T=3 mixed runs!
            sp.n_runs = 4;
            const int active_slots[4] = {0, 1, 3, 4};
            for (int r = 0; r < 4; ++r) {
                sp.slot[r] = active_slots[r];
                if (i == 5 && r == 1) {
                    sp.ntok[r] = 1;
                    sp.keep[r] = 1;
                } else if (i == 11 && r == 2) {
                    sp.ntok[r] = 3;
                    sp.keep[r] = 2;
                } else if (i == 16 && r == 0) {
                    sp.ntok[r] = 3;
                    sp.keep[r] = 1;
                } else {
                    sp.ntok[r] = 2;
                    sp.keep[r] = (((i * 3 + r) & 1) == 0) ? 1 : 2;
                }
            }
        }
        steps[(size_t) i] = sp;
    }
    return steps;
}

static void build_metas(const StepSpec& sp, const uint8_t* host_cur_buf, int n_slots, int cap_S,
                        bool pingpong_mode, strata::kernels::BatchStepMeta& sm,
                        strata::kernels::BatchCommitMeta& cm, std::vector<int32_t>& h_commitd, int CB) {
    sm = {};
    cm = {};
    sm.cap_S = cap_S;
    sm.gdn_pingpong_mode = pingpong_mode ? 1u : 0u;
    for (int s = 0; s < strata::kernels::kBatchGdnMaxSlots; ++s) {
        sm.slot_n_tok[s] = 0;
        sm.gdn_cur_buf[s] = (s < n_slots && host_cur_buf) ? (host_cur_buf[s] & 1u) : 0u;
    }
    std::fill(h_commitd.begin(), h_commitd.end(), 0);
    int cur_row = 0;
    bool all_le2 = true;
    for (int r = 0; r < sp.n_runs; ++r) {
        const int sl = sp.slot[r];
        const int nt = sp.ntok[r];
        if (nt > 2) all_le2 = false;
        sm.run_slot[r] = sl;
        sm.run_first[r] = cur_row;
        sm.run_ntok[r] = nt;
        sm.slot_n_tok[sl] = nt;
        cm.run_slot[r] = sl;
        cm.run_first[r] = cur_row;
        cm.run_ntok[r] = nt;
        for (int t = 0; t < nt; ++t) {
            sm.row_slot[cur_row + t] = sl;
            sm.row_is_run_head[cur_row + t] = (t == 0) ? 1 : 0;
        }
        h_commitd[(size_t) sl * CB + 0] = sp.keep[r];
        h_commitd[(size_t) sl * CB + 1] = sp.keep[r] - 1;
        cur_row += nt;
    }
    sm.active_S = cur_row;
    sm.n_runs = sp.n_runs;
    sm.gdn_all_pingpong = (pingpong_mode && all_le2) ? 1u : 0u;
    cm.active_S = cur_row;
    cm.n_runs = sp.n_runs;
    cm.gdn_skip_commit = (pingpong_mode && all_le2) ? 1u : 0u;
    for (int s = 0; s < n_slots && s < strata::kernels::kBatchGdnMaxSlots; ++s) {
        cm.gdn_cur_buf[s] = host_cur_buf ? (host_cur_buf[s] & 1u) : 0u;
    }
}

static bool test_pingpong_20_steps_and_external_interop(cudaStream_t stream) {
    using namespace strata::kernels;
    GdnTestDims D{};
    const int R_cap = 16;
    const int CB = 2 + D.max_t;
    std::mt19937 rng(0x57354431u);

    // Random initial states (S + conv4) for all slots & layers + conv weights & norm gamma.
    std::vector<float> h_st_init((size_t) D.n_slots * D.n_layers * D.layer_elems());
    std::vector<float> h_conv_w((size_t) D.n_layers * D.C * D.conv_w_len);
    std::vector<float> h_gamma((size_t) D.n_layers * D.S);
    for (float& x : h_st_init) x = rand_f(rng, -0.25f, 0.25f);
    for (float& x : h_conv_w) x = rand_f(rng, -0.2f, 0.2f);
    for (float& x : h_gamma) x = rand_f(rng, 0.5f, 1.5f);

    // Put distinct sentinel values in inactive slots 2 and 5.
    const auto steps = make_20_steps_t2_and_mixed(/*t2_only=*/false);
    std::vector<StepData> data(steps.size());
    for (size_t i = 0; i < steps.size(); ++i) {
        data[i].qkv.resize((size_t) D.n_layers * R_cap * D.C);
        data[i].gate.resize((size_t) D.n_layers * R_cap * D.h_v);
        data[i].beta.resize((size_t) D.n_layers * R_cap * D.h_v);
        data[i].z.resize((size_t) D.n_layers * R_cap * D.val_dim());
        for (float& x : data[i].qkv) x = rand_f(rng, -0.3f, 0.3f);
        for (float& x : data[i].gate) x = rand_f(rng, -1.8f, -0.2f);
        for (float& x : data[i].beta) x = rand_f(rng, 0.05f, 0.95f);
        for (float& x : data[i].z) x = rand_f(rng, -1.0f, 1.0f);
    }

    auto alloc_copy = [&](const std::vector<float>& v) -> float* {
        float* p = nullptr;
        ck_cuda(cudaMalloc(&p, v.size() * sizeof(float)), "alloc_copy");
        ck_cuda(cudaMemcpyAsync(p, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "cp_copy");
        return p;
    };

    float* d_conv_w = alloc_copy(h_conv_w);
    float* d_gamma = alloc_copy(h_gamma);
    float *d_qkv = nullptr, *d_h = nullptr, *d_gate = nullptr, *d_beta = nullptr, *d_z = nullptr, *d_y = nullptr;
    ck_cuda(cudaMalloc(&d_qkv, (size_t) D.n_layers * R_cap * D.C * sizeof(float)), "d_qkv");
    ck_cuda(cudaMalloc(&d_h, (size_t) D.n_layers * R_cap * D.C * sizeof(float)), "d_h");
    ck_cuda(cudaMalloc(&d_gate, (size_t) D.n_layers * R_cap * D.h_v * sizeof(float)), "d_gate");
    ck_cuda(cudaMalloc(&d_beta, (size_t) D.n_layers * R_cap * D.h_v * sizeof(float)), "d_beta");
    ck_cuda(cudaMalloc(&d_z, (size_t) D.n_layers * R_cap * D.val_dim() * sizeof(float)), "d_z");
    ck_cuda(cudaMalloc(&d_y, (size_t) D.n_layers * R_cap * D.val_dim() * sizeof(float)), "d_y");

    BatchStepMeta* d_smeta = nullptr;
    BatchCommitMeta* d_cmeta = nullptr;
    int32_t* d_commitd = nullptr;
    ck_cuda(cudaMalloc(&d_smeta, sizeof(BatchStepMeta)), "d_smeta");
    ck_cuda(cudaMalloc(&d_cmeta, sizeof(BatchCommitMeta)), "d_cmeta");
    ck_cuda(cudaMalloc(&d_commitd, (size_t) D.n_slots * CB * sizeof(int32_t)), "d_commitd");

    std::vector<std::vector<float>> ref_y(steps.size());
    std::vector<float> ref_final_state;

    // Mode 0: baseline (inline_commit = 0, pingpong_mode = 0)
    // Mode 1: pingpong with SlotGdnPtrs.parity + gdn_commit_layers_meta(inline_commit = 3)
    for (int mode = 0; mode < 2; ++mode) {
        const bool pp = (mode == 1);
        float* d_st = alloc_copy(h_st_init);
        float* d_s_alt = nullptr;
        float* d_c_alt = nullptr;
        int32_t* d_par = nullptr;
        std::vector<uint8_t> host_cur_buf((size_t) D.n_slots, 0u);
        if (pp) {
            ck_cuda(cudaMalloc(&d_s_alt, (size_t) D.n_slots * D.n_layers * D.ssm_elems() * sizeof(float)), "d_s_alt");
            ck_cuda(cudaMalloc(&d_c_alt, (size_t) D.n_slots * D.n_layers * D.conv_elems() * sizeof(float)), "d_c_alt");
            ck_cuda(cudaMalloc(&d_par, (size_t) D.n_slots * D.n_layers * sizeof(int32_t)), "d_par");
            ck_cuda(cudaMemsetAsync(d_s_alt, 0xA5, (size_t) D.n_slots * D.n_layers * D.ssm_elems() * sizeof(float), stream), "z_s_alt");
            ck_cuda(cudaMemsetAsync(d_c_alt, 0xA5, (size_t) D.n_slots * D.n_layers * D.conv_elems() * sizeof(float), stream), "z_c_alt");
            ck_cuda(cudaMemsetAsync(d_par, 0, (size_t) D.n_slots * D.n_layers * sizeof(int32_t), stream), "z_par");
            for (int sl = 0; sl < D.n_slots; ++sl) {
                gdn_pingpong_register_slot(
                    d_s_alt + (size_t) sl * D.n_layers * D.ssm_elems(),
                    d_c_alt + (size_t) sl * D.n_layers * D.conv_elems(),
                    D.n_layers, (int64_t) D.ssm_elems(), (int64_t) D.conv_elems(), &host_cur_buf[(size_t) sl]);
            }
        }

        std::vector<SlotGdnPtrs> h_sg((size_t) D.n_layers * D.n_slots);
        for (int ly = 0; ly < D.n_layers; ++ly) {
            for (int sl = 0; sl < D.n_slots; ++sl) {
                float* p_st = d_st + ((size_t) sl * D.n_layers + ly) * D.layer_elems();
                float* p_sa = pp ? (d_s_alt + ((size_t) sl * D.n_layers + ly) * D.ssm_elems()) : nullptr;
                float* p_ca = pp ? (d_c_alt + ((size_t) sl * D.n_layers + ly) * D.conv_elems()) : nullptr;
                int32_t* p_par = pp ? (d_par + (size_t) sl * D.n_layers + ly) : nullptr;
                h_sg[(size_t) ly * D.n_slots + sl] = {p_st, p_st + D.ssm_elems(), p_par, p_sa, p_ca, nullptr};
            }
        }
        SlotGdnPtrs* d_sg = nullptr;
        ck_cuda(cudaMalloc(&d_sg, h_sg.size() * sizeof(SlotGdnPtrs)), "d_sg");
        ck_cuda(cudaMemcpyAsync(d_sg, h_sg.data(), h_sg.size() * sizeof(SlotGdnPtrs), cudaMemcpyHostToDevice, stream), "cp_sg");

        std::vector<int32_t> h_commitd((size_t) D.n_slots * CB, 0);
        for (size_t si = 0; si < steps.size(); ++si) {
            const StepSpec& sp = steps[si];
            ck_cuda(cudaMemcpyAsync(d_qkv, data[si].qkv.data(), data[si].qkv.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "qkv");
            ck_cuda(cudaMemcpyAsync(d_gate, data[si].gate.data(), data[si].gate.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "gate");
            ck_cuda(cudaMemcpyAsync(d_beta, data[si].beta.data(), data[si].beta.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "beta");
            ck_cuda(cudaMemcpyAsync(d_z, data[si].z.data(), data[si].z.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "z");
            ck_cuda(cudaMemsetAsync(d_y, 0, data[si].z.size() * sizeof(float), stream), "y0");

            BatchStepMeta sm{};
            BatchCommitMeta cm{};
            build_metas(sp, host_cur_buf.data(), D.n_slots, R_cap, pp, sm, cm, h_commitd, CB);
            ck_cuda(cudaMemcpyAsync(d_smeta, &sm, sizeof(sm), cudaMemcpyHostToDevice, stream), "sm");
            ck_cuda(cudaMemcpyAsync(d_commitd, h_commitd.data(), h_commitd.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "cd");

            for (int ly = 0; ly < D.n_layers; ++ly) {
                gdn_conv_l2_meta(d_smeta, d_sg + (size_t) ly * D.n_slots,
                                 d_qkv + (size_t) ly * R_cap * D.C,
                                 d_conv_w + (size_t) ly * D.C * D.conv_w_len,
                                 d_h + (size_t) ly * R_cap * D.C,
                                 D.C, 2 * D.h_k, D.eps, false, R_cap, D.n_slots, stream, pp ? 1 : 0);
                gdn_step_norm_meta(d_smeta, d_sg + (size_t) ly * D.n_slots,
                                   d_h + (size_t) ly * R_cap * D.C, D.C,
                                   d_gate + (size_t) ly * R_cap * D.h_v,
                                   d_beta + (size_t) ly * R_cap * D.h_v,
                                   d_z + (size_t) ly * R_cap * D.val_dim(),
                                   d_gamma + (size_t) ly * D.S, D.eps,
                                   d_y + (size_t) ly * R_cap * D.val_dim(),
                                   D.h_k, D.h_v, nullptr, D.n_slots, stream, nullptr, 0, pp ? 3 : 0, false);
            }

            if (pp) {
                for (int r = 0; r < sp.n_runs; ++r) {
                    if (sp.ntok[r] == 2 && sp.keep[r] == 1) host_cur_buf[(size_t) sp.slot[r]] ^= 1u;
                    cm.gdn_cur_buf[sp.slot[r]] = host_cur_buf[(size_t) sp.slot[r]];
                }
            }
            ck_cuda(cudaMemcpyAsync(d_cmeta, &cm, sizeof(cm), cudaMemcpyHostToDevice, stream), "cm");
            const bool ok_c = gdn_commit_layers_meta(
                d_cmeta, d_sg, D.n_slots, D.n_layers, 0, R_cap, d_qkv, d_h, d_gate, d_beta,
                d_commitd, CB, D.C, D.h_k, D.h_v, D.max_t, D.n_slots, stream, pp ? 3 : 0, false);
            check(ok_c, "gdn_commit_layers_meta returned true");

            std::vector<float> cur_y(data[si].z.size());
            ck_cuda(cudaMemcpyAsync(cur_y.data(), d_y, cur_y.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "y_d2h");
            ck_cuda(cudaStreamSynchronize(stream), "sync_step");

            if (!pp) {
                ref_y[si] = std::move(cur_y);
            } else {
                const bool y_eq = (std::memcmp(ref_y[si].data(), cur_y.data(), cur_y.size() * sizeof(float)) == 0);
                check(y_eq, "Test1 step " + std::to_string(si) + " y 0-ULP bitwise exact");
            }
        }

        if (!pp) {
            ref_final_state.resize(h_st_init.size());
            ck_cuda(cudaMemcpyAsync(ref_final_state.data(), d_st, ref_final_state.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "st_ref");
            ck_cuda(cudaStreamSynchronize(stream), "sync_ref");
        } else {
            // Verify SAVE (gdn_state_t2_active_copy) produces exact (S + conv4) for every slot!
            float* d_saved = nullptr;
            ck_cuda(cudaMalloc(&d_saved, (size_t) D.n_layers * D.layer_elems() * sizeof(float)), "d_saved");
            std::vector<float> h_saved((size_t) D.n_layers * D.layer_elems());
            for (int sl = 0; sl < D.n_slots; ++sl) {
                gdn_state_t2_active_copy(
                    d_st + (size_t) sl * D.n_layers * D.layer_elems(),
                    d_s_alt + (size_t) sl * D.n_layers * D.ssm_elems(),
                    d_par + (size_t) sl * D.n_layers,
                    d_saved, D.n_layers, (int64_t) D.ssm_elems(), (int64_t) D.layer_elems(), stream);
                ck_cuda(cudaMemcpyAsync(h_saved.data(), d_saved, h_saved.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "save_d2h");
                ck_cuda(cudaStreamSynchronize(stream), "sync_save");
                const float* ref_sl = ref_final_state.data() + (size_t) sl * D.n_layers * D.layer_elems();
                const bool eq = (std::memcmp(ref_sl, h_saved.data(), h_saved.size() * sizeof(float)) == 0);
                check(eq, "Test1 SAVE gdn_state_t2_active_copy (S+conv4) slot " + std::to_string(sl) + " 0-ULP exact");
            }
            ck_cuda(cudaFree(d_saved), "free_saved");

            // Verify paused slots 2 & 5 are bitwise identical to initial sentinel state!
            std::vector<float> h_st_after(h_st_init.size());
            ck_cuda(cudaMemcpyAsync(h_st_after.data(), d_st, h_st_after.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "st_after");
            ck_cuda(cudaStreamSynchronize(stream), "sync_after");
            for (int paused : {2, 5}) {
                const size_t off = (size_t) paused * D.n_layers * D.layer_elems();
                const size_t bytes = (size_t) D.n_layers * D.layer_elems() * sizeof(float);
                check(std::memcmp(h_st_init.data() + off, h_st_after.data() + off, bytes) == 0,
                      "Test2a omitted paused slot " + std::to_string(paused) + " (S+conv4) untouched");
            }

            // Verify BYIELD / delta-prefill whole-slot sync (gdn_state_t2_sync_to_primary_layers)
            // canonicalizes BOTH S & conv4 into buf[0] and resets parity=0 AND host_cur_buf=0!
            // (Single-layer non-clearing on multi-layer slots is covered separately by Test8 c4.)
            for (int sl = 0; sl < D.n_slots; ++sl) {
                gdn_state_t2_sync_to_primary_layers(
                    d_st + (size_t) sl * D.n_layers * D.layer_elems(),
                    (int64_t) D.layer_elems(),
                    d_s_alt + (size_t) sl * D.n_layers * D.ssm_elems(),
                    (int64_t) D.ssm_elems(),
                    d_par + (size_t) sl * D.n_layers,
                    (int64_t) D.n_layers, stream);
            }
            std::vector<float> h_synced(h_st_init.size());
            std::vector<int32_t> h_par_after((size_t) D.n_slots * D.n_layers, -1);
            ck_cuda(cudaMemcpyAsync(h_synced.data(), d_st, h_synced.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "sync_d2h");
            ck_cuda(cudaMemcpyAsync(h_par_after.data(), d_par, h_par_after.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "par_d2h");
            ck_cuda(cudaStreamSynchronize(stream), "sync_fin");
            check(std::memcmp(ref_final_state.data(), h_synced.data(), ref_final_state.size() * sizeof(float)) == 0,
                  "Test1 BYIELD/prefill gdn_state_t2_sync_to_primary_layers (S+conv4) 0-ULP exact");
            bool all_par_zero = true;
            for (int32_t p : h_par_after) if (p != 0) all_par_zero = false;
            for (uint8_t b : host_cur_buf) if (b != 0u) all_par_zero = false;
            check(all_par_zero, "Test1 sync_to_primary_layers cleared device parity and host_cur_buf");

            for (int sl = 0; sl < D.n_slots; ++sl) {
                gdn_pingpong_unregister_slot(d_s_alt + (size_t) sl * D.n_layers * D.ssm_elems());
            }
            ck_cuda(cudaFree(d_s_alt), "free_sa");
            ck_cuda(cudaFree(d_c_alt), "free_ca");
            ck_cuda(cudaFree(d_par), "free_par");
        }
        ck_cuda(cudaFree(d_sg), "free_sg");
        ck_cuda(cudaFree(d_st), "free_st");
    }

    ck_cuda(cudaFree(d_conv_w), "free_cw");
    ck_cuda(cudaFree(d_gamma), "free_gm");
    ck_cuda(cudaFree(d_qkv), "free_qkv");
    ck_cuda(cudaFree(d_h), "free_h");
    ck_cuda(cudaFree(d_gate), "free_gate");
    ck_cuda(cudaFree(d_beta), "free_beta");
    ck_cuda(cudaFree(d_z), "free_z");
    ck_cuda(cudaFree(d_y), "free_y");
    ck_cuda(cudaFree(d_smeta), "free_sm");
    ck_cuda(cudaFree(d_cmeta), "free_cm");
    ck_cuda(cudaFree(d_commitd), "free_cd");
    return g_fails == 0;
}

static bool test_inactive_slot_n_tok_zero_guard(cudaStream_t stream) {
    using namespace strata::kernels;
    GdnTestDims D{};
    D.n_slots = 4;
    D.n_layers = 1;
    const int R_cap = 8;
    std::mt19937 rng(0xBADC0FFEu);

    std::vector<float> h_st((size_t) D.n_slots * D.layer_elems());
    std::vector<float> h_sa((size_t) D.n_slots * D.ssm_elems());
    std::vector<float> h_ca((size_t) D.n_slots * D.conv_elems());
    std::vector<float> h_cw((size_t) D.C * D.conv_w_len);
    std::vector<float> h_gm((size_t) D.S);
    std::vector<float> h_qkv((size_t) R_cap * D.C);
    std::vector<float> h_gate((size_t) R_cap * D.h_v);
    std::vector<float> h_beta((size_t) R_cap * D.h_v);
    std::vector<float> h_z((size_t) R_cap * D.val_dim());
    for (float& x : h_st) x = rand_f(rng, -0.5f, 0.5f);
    for (float& x : h_sa) x = rand_f(rng, -0.5f, 0.5f);
    for (float& x : h_ca) x = rand_f(rng, -0.5f, 0.5f);
    for (float& x : h_cw) x = rand_f(rng, -0.2f, 0.2f);
    for (float& x : h_gm) x = rand_f(rng, 0.5f, 1.5f);
    for (float& x : h_qkv) x = rand_f(rng, -0.4f, 0.4f);
    for (float& x : h_gate) x = rand_f(rng, -1.5f, -0.2f);
    for (float& x : h_beta) x = rand_f(rng, 0.1f, 0.9f);
    for (float& x : h_z) x = rand_f(rng, -1.0f, 1.0f);

    auto alloc_cp = [&](const std::vector<float>& v) -> float* {
        float* p = nullptr;
        ck_cuda(cudaMalloc(&p, v.size() * sizeof(float)), "t2_alloc");
        ck_cuda(cudaMemcpyAsync(p, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "t2_cp");
        return p;
    };
    float *d_st = alloc_cp(h_st), *d_sa = alloc_cp(h_sa), *d_ca = alloc_cp(h_ca);
    float *d_cw = alloc_cp(h_cw), *d_gm = alloc_cp(h_gm), *d_qkv = alloc_cp(h_qkv);
    float *d_gate = alloc_cp(h_gate), *d_beta = alloc_cp(h_beta), *d_z = alloc_cp(h_z);
    float *d_h = nullptr, *d_y = nullptr;
    ck_cuda(cudaMalloc(&d_h, (size_t) R_cap * D.C * sizeof(float)), "t2_h");
    ck_cuda(cudaMalloc(&d_y, (size_t) R_cap * D.val_dim() * sizeof(float)), "t2_y");

    std::vector<SlotGdnPtrs> h_sg((size_t) D.n_slots);
    for (int sl = 0; sl < D.n_slots; ++sl) {
        float* p0 = d_st + (size_t) sl * D.layer_elems();
        h_sg[(size_t) sl] = {p0, p0 + D.ssm_elems(), nullptr,
                             d_sa + (size_t) sl * D.ssm_elems(),
                             d_ca + (size_t) sl * D.conv_elems(), nullptr};
    }
    SlotGdnPtrs* d_sg = nullptr;
    BatchStepMeta* d_sm = nullptr;
    ck_cuda(cudaMalloc(&d_sg, h_sg.size() * sizeof(SlotGdnPtrs)), "t2_sg");
    ck_cuda(cudaMalloc(&d_sm, sizeof(BatchStepMeta)), "t2_sm");
    ck_cuda(cudaMemcpyAsync(d_sg, h_sg.data(), h_sg.size() * sizeof(SlotGdnPtrs), cudaMemcpyHostToDevice, stream), "t2_sgcp");

    // Deliberately list slot 1 in run_slot[1] with run_ntok[1] = 2 BUT slot_n_tok[1] = 0 (paused/inactive trap!).
    BatchStepMeta sm{};
    sm.active_S = 4;
    sm.cap_S = R_cap;
    sm.n_runs = 2;
    sm.run_slot[0] = 0; sm.run_first[0] = 0; sm.run_ntok[0] = 2; sm.slot_n_tok[0] = 2;
    sm.run_slot[1] = 1; sm.run_first[1] = 2; sm.run_ntok[1] = 2; sm.slot_n_tok[1] = 0;
    sm.gdn_pingpong_mode = 1;
    ck_cuda(cudaMemcpyAsync(d_sm, &sm, sizeof(sm), cudaMemcpyHostToDevice, stream), "t2_smcp");

    gdn_conv_l2_meta(d_sm, d_sg, d_qkv, d_cw, d_h, D.C, 2 * D.h_k, D.eps, false, R_cap, D.n_slots, stream, 1);
    gdn_step_norm_meta(d_sm, d_sg, d_h, D.C, d_gate, d_beta, d_z, d_gm, D.eps, d_y, D.h_k, D.h_v,
                       nullptr, D.n_slots, stream, nullptr, 0, 3, false);

    std::vector<float> out_st(h_st.size()), out_sa(h_sa.size()), out_ca(h_ca.size());
    ck_cuda(cudaMemcpyAsync(out_st.data(), d_st, out_st.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "t2_d2h1");
    ck_cuda(cudaMemcpyAsync(out_sa.data(), d_sa, out_sa.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "t2_d2h2");
    ck_cuda(cudaMemcpyAsync(out_ca.data(), d_ca, out_ca.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "t2_d2h3");
    ck_cuda(cudaStreamSynchronize(stream), "t2_sync");

    const size_t s1_off = 1u * D.layer_elems();
    const size_t s1_sa_off = 1u * D.ssm_elems();
    const size_t s1_ca_off = 1u * D.conv_elems();
    check(std::memcmp(h_st.data() + s1_off, out_st.data() + s1_off, D.layer_elems() * sizeof(float)) == 0,
          "Test2b slot_n_tok[1]==0 preserved (S_0, conv_0) bitwise");
    check(std::memcmp(h_sa.data() + s1_sa_off, out_sa.data() + s1_sa_off, D.ssm_elems() * sizeof(float)) == 0,
          "Test2b slot_n_tok[1]==0 preserved S_1 bitwise");
    check(std::memcmp(h_ca.data() + s1_ca_off, out_ca.data() + s1_ca_off, D.conv_elems() * sizeof(float)) == 0,
          "Test2b slot_n_tok[1]==0 preserved conv_1 bitwise");
    // Slot 0 MUST have updated (proving kernel actually ran!).
    check(std::memcmp(h_st.data(), out_st.data(), D.layer_elems() * sizeof(float)) != 0,
          "Test2b active slot 0 actually updated (S_0, conv_0)");

    for (float* p : {d_st, d_sa, d_ca, d_cw, d_gm, d_qkv, d_gate, d_beta, d_z, d_h, d_y}) ck_cuda(cudaFree(p), "t2_free");
    ck_cuda(cudaFree(d_sg), "t2_free_sg");
    ck_cuda(cudaFree(d_sm), "t2_free_sm");
    return g_fails == 0;
}

static bool test_cuda_graph_capture_and_20step_replay(cudaStream_t stream) {
    using namespace strata::kernels;
    GdnTestDims D{};
    D.n_slots = 6;
    D.n_layers = 2;
    const int R_cap = 12;
    const int CB = 2 + D.max_t;
    std::mt19937 rng(0xC0FFEE42u);

    std::vector<float> h_st_init((size_t) D.n_slots * D.n_layers * D.layer_elems());
    std::vector<float> h_cw((size_t) D.n_layers * D.C * D.conv_w_len);
    std::vector<float> h_gm((size_t) D.n_layers * D.S);
    for (float& x : h_st_init) x = rand_f(rng, -0.25f, 0.25f);
    for (float& x : h_cw) x = rand_f(rng, -0.2f, 0.2f);
    for (float& x : h_gm) x = rand_f(rng, 0.5f, 1.5f);

    const auto steps = make_20_steps_t2_and_mixed(/*t2_only=*/true);
    std::vector<StepData> data(steps.size());
    for (size_t i = 0; i < steps.size(); ++i) {
        data[i].qkv.resize((size_t) D.n_layers * R_cap * D.C);
        data[i].gate.resize((size_t) D.n_layers * R_cap * D.h_v);
        data[i].beta.resize((size_t) D.n_layers * R_cap * D.h_v);
        data[i].z.resize((size_t) D.n_layers * R_cap * D.val_dim());
        for (float& x : data[i].qkv) x = rand_f(rng, -0.3f, 0.3f);
        for (float& x : data[i].gate) x = rand_f(rng, -1.6f, -0.2f);
        for (float& x : data[i].beta) x = rand_f(rng, 0.05f, 0.95f);
        for (float& x : data[i].z) x = rand_f(rng, -1.0f, 1.0f);
    }

    auto alloc_cp = [&](const std::vector<float>& v) -> float* {
        float* p = nullptr;
        ck_cuda(cudaMalloc(&p, v.size() * sizeof(float)), "g_alloc");
        ck_cuda(cudaMemcpyAsync(p, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "g_cp");
        return p;
    };
    float *d_cw = alloc_cp(h_cw), *d_gm = alloc_cp(h_gm);
    float *d_qkv = nullptr, *d_h = nullptr, *d_gate = nullptr, *d_beta = nullptr, *d_z = nullptr, *d_y = nullptr;
    ck_cuda(cudaMalloc(&d_qkv, (size_t) D.n_layers * R_cap * D.C * sizeof(float)), "g_qkv");
    ck_cuda(cudaMalloc(&d_h, (size_t) D.n_layers * R_cap * D.C * sizeof(float)), "g_h");
    ck_cuda(cudaMalloc(&d_gate, (size_t) D.n_layers * R_cap * D.h_v * sizeof(float)), "g_gate");
    ck_cuda(cudaMalloc(&d_beta, (size_t) D.n_layers * R_cap * D.h_v * sizeof(float)), "g_beta");
    ck_cuda(cudaMalloc(&d_z, (size_t) D.n_layers * R_cap * D.val_dim() * sizeof(float)), "g_z");
    ck_cuda(cudaMalloc(&d_y, (size_t) D.n_layers * R_cap * D.val_dim() * sizeof(float)), "g_y");

    BatchStepMeta* d_smeta = nullptr;
    BatchCommitMeta* d_cmeta = nullptr;
    int32_t* d_commitd = nullptr;
    ck_cuda(cudaMalloc(&d_smeta, sizeof(BatchStepMeta)), "g_sm");
    ck_cuda(cudaMalloc(&d_cmeta, sizeof(BatchCommitMeta)), "g_cm");
    ck_cuda(cudaMalloc(&d_commitd, (size_t) D.n_slots * CB * sizeof(int32_t)), "g_cd");

    // 1) Baseline reference over all 20 steps
    std::vector<std::vector<float>> ref_y(steps.size());
    std::vector<float> ref_st(h_st_init.size());
    {
        float* d_st = alloc_cp(h_st_init);
        std::vector<SlotGdnPtrs> h_sg((size_t) D.n_layers * D.n_slots);
        for (int ly = 0; ly < D.n_layers; ++ly)
            for (int sl = 0; sl < D.n_slots; ++sl) {
                float* p = d_st + ((size_t) sl * D.n_layers + ly) * D.layer_elems();
                h_sg[(size_t) ly * D.n_slots + sl] = {p, p + D.ssm_elems(), nullptr, nullptr, nullptr, nullptr};
            }
        SlotGdnPtrs* d_sg = nullptr;
        ck_cuda(cudaMalloc(&d_sg, h_sg.size() * sizeof(SlotGdnPtrs)), "g_rsg");
        ck_cuda(cudaMemcpyAsync(d_sg, h_sg.data(), h_sg.size() * sizeof(SlotGdnPtrs), cudaMemcpyHostToDevice, stream), "g_rsgcp");
        std::vector<int32_t> h_cd((size_t) D.n_slots * CB, 0);
        for (size_t si = 0; si < steps.size(); ++si) {
            ck_cuda(cudaMemcpyAsync(d_qkv, data[si].qkv.data(), data[si].qkv.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "rq");
            ck_cuda(cudaMemcpyAsync(d_gate, data[si].gate.data(), data[si].gate.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "rg");
            ck_cuda(cudaMemcpyAsync(d_beta, data[si].beta.data(), data[si].beta.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "rb");
            ck_cuda(cudaMemcpyAsync(d_z, data[si].z.data(), data[si].z.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "rz");
            ck_cuda(cudaMemsetAsync(d_y, 0, data[si].z.size() * sizeof(float), stream), "ry0");
            BatchStepMeta sm{}; BatchCommitMeta cm{};
            build_metas(steps[si], nullptr, D.n_slots, R_cap, false, sm, cm, h_cd, CB);
            ck_cuda(cudaMemcpyAsync(d_smeta, &sm, sizeof(sm), cudaMemcpyHostToDevice, stream), "rsm");
            ck_cuda(cudaMemcpyAsync(d_cmeta, &cm, sizeof(cm), cudaMemcpyHostToDevice, stream), "rcm");
            ck_cuda(cudaMemcpyAsync(d_commitd, h_cd.data(), h_cd.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "rcd");
            for (int ly = 0; ly < D.n_layers; ++ly) {
                gdn_conv_l2_meta(d_smeta, d_sg + (size_t) ly * D.n_slots, d_qkv + (size_t) ly * R_cap * D.C,
                                 d_cw + (size_t) ly * D.C * D.conv_w_len, d_h + (size_t) ly * R_cap * D.C,
                                 D.C, 2 * D.h_k, D.eps, false, R_cap, D.n_slots, stream, 0);
                gdn_step_norm_meta(d_smeta, d_sg + (size_t) ly * D.n_slots, d_h + (size_t) ly * R_cap * D.C, D.C,
                                   d_gate + (size_t) ly * R_cap * D.h_v, d_beta + (size_t) ly * R_cap * D.h_v,
                                   d_z + (size_t) ly * R_cap * D.val_dim(), d_gm + (size_t) ly * D.S, D.eps,
                                   d_y + (size_t) ly * R_cap * D.val_dim(), D.h_k, D.h_v, nullptr, D.n_slots, stream,
                                   nullptr, 0, 0, false);
            }
            gdn_commit_layers_meta(d_cmeta, d_sg, D.n_slots, D.n_layers, 0, R_cap, d_qkv, d_h, d_gate, d_beta,
                                   d_commitd, CB, D.C, D.h_k, D.h_v, D.max_t, D.n_slots, stream, 0, false);
            ref_y[si].resize(data[si].z.size());
            ck_cuda(cudaMemcpyAsync(ref_y[si].data(), d_y, ref_y[si].size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "ry");
            ck_cuda(cudaStreamSynchronize(stream), "rsync");
        }
        ck_cuda(cudaMemcpyAsync(ref_st.data(), d_st, ref_st.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "rst");
        ck_cuda(cudaStreamSynchronize(stream), "rst_sync");
        ck_cuda(cudaFree(d_sg), "fr_rsg");
        ck_cuda(cudaFree(d_st), "fr_rst");
    }

    // 2) Static CUDA Graph capture + 20-step replay with pure BatchStepMeta.gdn_cur_buf (ZERO commit kernel launched!)
    {
        float* d_st = alloc_cp(h_st_init);
        float *d_sa = nullptr, *d_ca = nullptr;
        ck_cuda(cudaMalloc(&d_sa, (size_t) D.n_slots * D.n_layers * D.ssm_elems() * sizeof(float)), "g_sa");
        ck_cuda(cudaMalloc(&d_ca, (size_t) D.n_slots * D.n_layers * D.conv_elems() * sizeof(float)), "g_ca");
        std::vector<SlotGdnPtrs> h_sg((size_t) D.n_layers * D.n_slots);
        for (int ly = 0; ly < D.n_layers; ++ly)
            for (int sl = 0; sl < D.n_slots; ++sl) {
                float* p = d_st + ((size_t) sl * D.n_layers + ly) * D.layer_elems();
                h_sg[(size_t) ly * D.n_slots + sl] = {
                    p, p + D.ssm_elems(), nullptr,
                    d_sa + ((size_t) sl * D.n_layers + ly) * D.ssm_elems(),
                    d_ca + ((size_t) sl * D.n_layers + ly) * D.conv_elems(), nullptr};
            }
        SlotGdnPtrs* d_sg = nullptr;
        ck_cuda(cudaMalloc(&d_sg, h_sg.size() * sizeof(SlotGdnPtrs)), "g_psg");
        ck_cuda(cudaMemcpyAsync(d_sg, h_sg.data(), h_sg.size() * sizeof(SlotGdnPtrs), cudaMemcpyHostToDevice, stream), "g_psgcp");
        ck_cuda(cudaStreamSynchronize(stream), "g_precap_sync");

        // Capture ONE static graph (NO gdn_step_commit_layers_meta node at all!).
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        ck_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "g_beg");
        for (int ly = 0; ly < D.n_layers; ++ly) {
            gdn_conv_l2_meta(d_smeta, d_sg + (size_t) ly * D.n_slots, d_qkv + (size_t) ly * R_cap * D.C,
                             d_cw + (size_t) ly * D.C * D.conv_w_len, d_h + (size_t) ly * R_cap * D.C,
                             D.C, 2 * D.h_k, D.eps, false, R_cap, D.n_slots, stream, 1);
            gdn_step_norm_meta(d_smeta, d_sg + (size_t) ly * D.n_slots, d_h + (size_t) ly * R_cap * D.C, D.C,
                               d_gate + (size_t) ly * R_cap * D.h_v, d_beta + (size_t) ly * R_cap * D.h_v,
                               d_z + (size_t) ly * R_cap * D.val_dim(), d_gm + (size_t) ly * D.S, D.eps,
                               d_y + (size_t) ly * R_cap * D.val_dim(), D.h_k, D.h_v, nullptr, D.n_slots, stream,
                               nullptr, 0, 3, false);
        }
        ck_cuda(cudaStreamEndCapture(stream, &graph), "g_end");
        ck_cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "g_inst");
        ck_cuda(cudaGraphDestroy(graph), "g_gfree");

        std::vector<uint8_t> host_cur_buf((size_t) D.n_slots, 0u);
        std::vector<int32_t> h_cd((size_t) D.n_slots * CB, 0);
        for (size_t si = 0; si < steps.size(); ++si) {
            ck_cuda(cudaMemcpyAsync(d_qkv, data[si].qkv.data(), data[si].qkv.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "pq");
            ck_cuda(cudaMemcpyAsync(d_gate, data[si].gate.data(), data[si].gate.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "pg");
            ck_cuda(cudaMemcpyAsync(d_beta, data[si].beta.data(), data[si].beta.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "pb");
            ck_cuda(cudaMemcpyAsync(d_z, data[si].z.data(), data[si].z.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "pz");
            ck_cuda(cudaMemsetAsync(d_y, 0, data[si].z.size() * sizeof(float), stream), "py0");

            BatchStepMeta sm{}; BatchCommitMeta cm{};
            build_metas(steps[si], host_cur_buf.data(), D.n_slots, R_cap, true, sm, cm, h_cd, CB);
            ck_cuda(cudaMemcpyAsync(d_smeta, &sm, sizeof(sm), cudaMemcpyHostToDevice, stream), "psm");
            ck_cuda(cudaGraphLaunch(exec, stream), "g_launch");

            // Post-verify CPU-authoritative flip: n_acc==1 -> ^=1, n_acc==2 -> unchanged! ZERO commit kernel!
            for (int r = 0; r < steps[si].n_runs; ++r) {
                if (steps[si].ntok[r] == 2 && steps[si].keep[r] == 1) {
                    host_cur_buf[(size_t) steps[si].slot[r]] ^= 1u;
                }
            }

            std::vector<float> cur_y(data[si].z.size());
            ck_cuda(cudaMemcpyAsync(cur_y.data(), d_y, cur_y.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "py");
            ck_cuda(cudaStreamSynchronize(stream), "psync");
            check(std::memcmp(ref_y[si].data(), cur_y.data(), cur_y.size() * sizeof(float)) == 0,
                  "Test3 static CUDA graph replay step " + std::to_string(si) + " y 0-ULP exact (0 commit kernels)");
        }

        // Verify final active (S + conv4) selected by host_cur_buf matches baseline bitwise!
        std::vector<float> h_st_out(h_st_init.size());
        std::vector<float> h_sa_out((size_t) D.n_slots * D.n_layers * D.ssm_elems());
        std::vector<float> h_ca_out((size_t) D.n_slots * D.n_layers * D.conv_elems());
        ck_cuda(cudaMemcpyAsync(h_st_out.data(), d_st, h_st_out.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "st_out");
        ck_cuda(cudaMemcpyAsync(h_sa_out.data(), d_sa, h_sa_out.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "sa_out");
        ck_cuda(cudaMemcpyAsync(h_ca_out.data(), d_ca, h_ca_out.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "ca_out");
        ck_cuda(cudaStreamSynchronize(stream), "fin_sync");

        for (int sl = 0; sl < D.n_slots; ++sl) {
            const uint8_t cb = host_cur_buf[(size_t) sl] & 1u;
            for (int ly = 0; ly < D.n_layers; ++ly) {
                const float* ref_row = ref_st.data() + ((size_t) sl * D.n_layers + ly) * D.layer_elems();
                const float* act_s = cb ? (h_sa_out.data() + ((size_t) sl * D.n_layers + ly) * D.ssm_elems())
                                        : (h_st_out.data() + ((size_t) sl * D.n_layers + ly) * D.layer_elems());
                const float* act_c = cb ? (h_ca_out.data() + ((size_t) sl * D.n_layers + ly) * D.conv_elems())
                                        : (h_st_out.data() + ((size_t) sl * D.n_layers + ly) * D.layer_elems() + D.ssm_elems());
                check(std::memcmp(ref_row, act_s, D.ssm_elems() * sizeof(float)) == 0,
                      "Test3 graph replay final S slot=" + std::to_string(sl) + " L=" + std::to_string(ly) + " 0-ULP");
                check(std::memcmp(ref_row + D.ssm_elems(), act_c, D.conv_elems() * sizeof(float)) == 0,
                      "Test3 graph replay final conv4 slot=" + std::to_string(sl) + " L=" + std::to_string(ly) + " 0-ULP");
            }
        }
        ck_cuda(cudaGraphExecDestroy(exec), "g_efree");
        ck_cuda(cudaFree(d_sg), "fr_psg");
        ck_cuda(cudaFree(d_st), "fr_pst");
        ck_cuda(cudaFree(d_sa), "fr_psa");
        ck_cuda(cudaFree(d_ca), "fr_pca");
    }

    // 3) Static CUDA Graph capture + replay WITH SlotGdnPtrs.parity + gdn_commit_layers_meta(n_max=2, inline_commit=3)
    //    + mid-sequence simulated external RESTORE (uploads buf[0] and cudaMemsetAsync(parity, 0))!
    {
        float* d_st = alloc_cp(h_st_init);
        float *d_sa = nullptr, *d_ca = nullptr;
        int32_t* d_par = nullptr;
        ck_cuda(cudaMalloc(&d_sa, (size_t) D.n_slots * D.n_layers * D.ssm_elems() * sizeof(float)), "gr_sa");
        ck_cuda(cudaMalloc(&d_ca, (size_t) D.n_slots * D.n_layers * D.conv_elems() * sizeof(float)), "gr_ca");
        ck_cuda(cudaMalloc(&d_par, (size_t) D.n_slots * D.n_layers * sizeof(int32_t)), "gr_par");
        ck_cuda(cudaMemsetAsync(d_par, 0, (size_t) D.n_slots * D.n_layers * sizeof(int32_t), stream), "gr_par0");

        std::vector<SlotGdnPtrs> h_sg((size_t) D.n_layers * D.n_slots);
        for (int ly = 0; ly < D.n_layers; ++ly)
            for (int sl = 0; sl < D.n_slots; ++sl) {
                float* p0 = d_st + ((size_t) sl * D.n_layers + ly) * D.layer_elems();
                h_sg[(size_t) ly * D.n_slots + sl] = {
                    p0, p0 + D.ssm_elems(), d_par + (size_t) sl * D.n_layers + ly,
                    d_sa + ((size_t) sl * D.n_layers + ly) * D.ssm_elems(),
                    d_ca + ((size_t) sl * D.n_layers + ly) * D.conv_elems(), nullptr};
            }
        SlotGdnPtrs* d_sg = nullptr;
        ck_cuda(cudaMalloc(&d_sg, h_sg.size() * sizeof(SlotGdnPtrs)), "gr_sg");
        ck_cuda(cudaMemcpyAsync(d_sg, h_sg.data(), h_sg.size() * sizeof(SlotGdnPtrs), cudaMemcpyHostToDevice, stream), "gr_sgcp");
        ck_cuda(cudaStreamSynchronize(stream), "gr_pre");

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        ck_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "gr_beg");
        for (int ly = 0; ly < D.n_layers; ++ly) {
            gdn_conv_l2_meta(d_smeta, d_sg + (size_t) ly * D.n_slots, d_qkv + (size_t) ly * R_cap * D.C,
                             d_cw + (size_t) ly * D.C * D.conv_w_len, d_h + (size_t) ly * R_cap * D.C,
                             D.C, 2 * D.h_k, D.eps, false, R_cap, D.n_slots, stream, 1);
            gdn_step_norm_meta(d_smeta, d_sg + (size_t) ly * D.n_slots, d_h + (size_t) ly * R_cap * D.C, D.C,
                               d_gate + (size_t) ly * R_cap * D.h_v, d_beta + (size_t) ly * R_cap * D.h_v,
                               d_z + (size_t) ly * R_cap * D.val_dim(), d_gm + (size_t) ly * D.S, D.eps,
                               d_y + (size_t) ly * R_cap * D.val_dim(), D.h_k, D.h_v, nullptr, D.n_slots, stream,
                               nullptr, 0, 3, false);
        }
        // n_max == 2 -> launches ONLY the 1-CTA parity-flip kernel (0 replay/commit DRAM traffic!).
        gdn_commit_layers_meta(d_cmeta, d_sg, D.n_slots, D.n_layers, 0, R_cap, d_qkv, d_h, d_gate, d_beta,
                               d_commitd, CB, D.C, D.h_k, D.h_v, /*n_max=*/2, D.n_slots, stream, 3, false);
        ck_cuda(cudaStreamEndCapture(stream, &graph), "gr_end");
        ck_cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "gr_inst");
        ck_cuda(cudaGraphDestroy(graph), "gr_gfree");

        // Run step 0 (slot 0 gets n_acc==1 -> parity becomes 1!), then simulate external RESTORE to initial state
        // (upload h_st_init into buf[0] + cudaMemsetAsync(d_par, 0), WITHOUT resetting host_cur_buf!), then replay step 0
        // and verify output y matches ref_y[0] bitwise!
        std::vector<uint8_t> stale_host_buf((size_t) D.n_slots, 0u);
        std::vector<int32_t> h_cd((size_t) D.n_slots * CB, 0);
        for (int pass = 0; pass < 2; ++pass) {
            if (pass == 1) {
                // External RESTORE resets buf[0] and clears device parity to 0 while stale_host_buf[0] is still 1!
                ck_cuda(cudaMemcpyAsync(d_st, h_st_init.data(), h_st_init.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "gr_rest");
                ck_cuda(cudaMemsetAsync(d_par, 0, (size_t) D.n_slots * D.n_layers * sizeof(int32_t), stream), "gr_restp");
            }
            ck_cuda(cudaMemcpyAsync(d_qkv, data[0].qkv.data(), data[0].qkv.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "gr_q");
            ck_cuda(cudaMemcpyAsync(d_gate, data[0].gate.data(), data[0].gate.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "gr_g");
            ck_cuda(cudaMemcpyAsync(d_beta, data[0].beta.data(), data[0].beta.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "gr_b");
            ck_cuda(cudaMemcpyAsync(d_z, data[0].z.data(), data[0].z.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "gr_z");
            ck_cuda(cudaMemsetAsync(d_y, 0, data[0].z.size() * sizeof(float), stream), "gr_y0");
            BatchStepMeta sm{}; BatchCommitMeta cm{};
            build_metas(steps[0], stale_host_buf.data(), D.n_slots, R_cap, true, sm, cm, h_cd, CB);
            ck_cuda(cudaMemcpyAsync(d_smeta, &sm, sizeof(sm), cudaMemcpyHostToDevice, stream), "gr_sm");
            ck_cuda(cudaMemcpyAsync(d_cmeta, &cm, sizeof(cm), cudaMemcpyHostToDevice, stream), "gr_cm");
            ck_cuda(cudaMemcpyAsync(d_commitd, h_cd.data(), h_cd.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream), "gr_cd");
            ck_cuda(cudaGraphLaunch(exec, stream), "gr_l");
            if (pass == 0) stale_host_buf[0] = 1u;  // intentionally leave stale across external RESTORE
            std::vector<float> cur_y(data[0].z.size());
            ck_cuda(cudaMemcpyAsync(cur_y.data(), d_y, cur_y.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "gr_yd");
            ck_cuda(cudaStreamSynchronize(stream), "gr_sy");
            check(std::memcmp(ref_y[0].data(), cur_y.data(), cur_y.size() * sizeof(float)) == 0,
                  "Test3b parity-graph pass " + std::to_string(pass) + " (incl. post-RESTORE) 0-ULP exact");
        }
        ck_cuda(cudaGraphExecDestroy(exec), "gr_ef");
        ck_cuda(cudaFree(d_sg), "gr_fsg");
        ck_cuda(cudaFree(d_st), "gr_fst");
        ck_cuda(cudaFree(d_sa), "gr_fsa");
        ck_cuda(cudaFree(d_ca), "gr_fca");
        ck_cuda(cudaFree(d_par), "gr_fpar");
    }

    for (float* p : {d_cw, d_gm, d_qkv, d_h, d_gate, d_beta, d_z, d_y}) ck_cuda(cudaFree(p), "g_fr");
    ck_cuda(cudaFree(d_smeta), "g_fr_sm");
    ck_cuda(cudaFree(d_cmeta), "g_fr_cm");
    ck_cuda(cudaFree(d_commitd), "g_fr_cd");
    return g_fails == 0;
}

static bool test_ingraph_root_zeroing_u4(cudaStream_t stream) {
    using namespace strata::kernels;
    constexpr size_t kArenaBytes = 65536;
    uint8_t* d_arena = nullptr;
    InGraphZeroDesc* d_desc = nullptr;
    uint32_t* d_epoch = nullptr;
    ck_cuda(cudaMalloc(&d_arena, kArenaBytes), "z_arena");
    ck_cuda(cudaMalloc(&d_desc, sizeof(InGraphZeroDesc)), "z_desc");
    ck_cuda(cudaMalloc(&d_epoch, sizeof(uint32_t)), "z_ep");
    ck_cuda(cudaMemsetAsync(d_epoch, 0, sizeof(uint32_t), stream), "z_ep0");
    ck_cuda(cudaStreamSynchronize(stream), "z_pre");

    // Capture 1-CTA uint4 root-graph zeroing node
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    ck_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "z_beg");
    ingraph_zero_ranges(d_desc, d_epoch, stream);
    ck_cuda(cudaStreamEndCapture(stream, &graph), "z_end");
    ck_cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "z_inst");
    ck_cuda(cudaGraphDestroy(graph), "z_gfree");

    // Mix of real QSA reject uint4 sizes (144, 288, 432, 1152, 256, 512, 1024, 1536) + odd unaligned edge cases!
    struct Slice { size_t off; uint32_t len; };
    const Slice slices[] = {
        {256, 144}, {512, 288}, {1024, 432}, {2048, 1152},
        {4096, 256}, {5120, 512}, {6144, 1024}, {8192, 1536},
        {12001, 1}, {12035, 19}, {12103, 63}, {12288, 37}, {16384, 4096},
    };

    std::vector<uint8_t> expect(kArenaBytes, 0xA5u);
    ck_cuda(cudaMemsetAsync(d_arena, 0xA5, kArenaBytes, stream), "z_fill");

    InGraphZeroDesc hd{};
    hd.epoch = 1u;
    for (const Slice& sl : slices) {
        hd.ranges[hd.n_ranges++] = {static_cast<uint64_t>(reinterpret_cast<uintptr_t>(d_arena + sl.off)), sl.len, 0u};
        std::memset(expect.data() + sl.off, 0x00, sl.len);
    }
    ck_cuda(cudaMemcpyAsync(d_desc, &hd, sizeof(uint32_t) * 4u + hd.n_ranges * sizeof(InGraphZeroRange),
                            cudaMemcpyHostToDevice, stream), "z_hd");
    ck_cuda(cudaGraphLaunch(exec, stream), "z_l1");

    std::vector<uint8_t> got(kArenaBytes);
    ck_cuda(cudaMemcpyAsync(got.data(), d_arena, kArenaBytes, cudaMemcpyDeviceToHost, stream), "z_got1");
    ck_cuda(cudaStreamSynchronize(stream), "z_s1");
    check(std::memcmp(expect.data(), got.data(), kArenaBytes) == 0,
          "Test4 1-CTA uint4 root-graph zeroing exact (aligned + unaligned + sentinel guard bands)");

    // Replay SAME epoch=1 after refilling arena with 0x5A -> epoch guard MUST make it an idempotent no-op!
    ck_cuda(cudaMemsetAsync(d_arena, 0x5A, kArenaBytes, stream), "z_fill2");
    ck_cuda(cudaGraphLaunch(exec, stream), "z_l2");
    ck_cuda(cudaMemcpyAsync(got.data(), d_arena, kArenaBytes, cudaMemcpyDeviceToHost, stream), "z_got2");
    ck_cuda(cudaStreamSynchronize(stream), "z_s2");
    bool all_5a = true;
    for (uint8_t b : got) if (b != 0x5Au) { all_5a = false; break; }
    check(all_5a, "Test4 monotonic epoch guard prevents duplicate zeroing on same-epoch replay");

    // Bump epoch=2 -> zeroes cleanly again!
    hd.epoch = 2u;
    ck_cuda(cudaMemcpyAsync(d_desc, &hd, sizeof(uint32_t) * 4u, cudaMemcpyHostToDevice, stream), "z_hd2");
    ck_cuda(cudaGraphLaunch(exec, stream), "z_l3");
    ck_cuda(cudaMemcpyAsync(got.data(), d_arena, kArenaBytes, cudaMemcpyDeviceToHost, stream), "z_got3");
    ck_cuda(cudaStreamSynchronize(stream), "z_s3");
    std::vector<uint8_t> expect2(kArenaBytes, 0x5Au);
    for (const Slice& sl : slices) std::memset(expect2.data() + sl.off, 0x00, sl.len);
    check(std::memcmp(expect2.data(), got.data(), kArenaBytes) == 0,
          "Test4 bumped epoch=2 zeroes ranges cleanly again");

    ck_cuda(cudaGraphExecDestroy(exec), "z_efree");
    ck_cuda(cudaFree(d_arena), "z_fa");
    ck_cuda(cudaFree(d_desc), "z_fd");
    ck_cuda(cudaFree(d_epoch), "z_fe");
    return g_fails == 0;
}

static bool test_tls_on_device_cache() {
    using namespace strata::core;
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) return true;
    int cur = -1;
    ck_cuda(cudaGetDevice(&cur), "tls_get0");
    tls_cuda_dev_invalidate();
    check(thread_local_cuda_dev_enabled(), "Test5 STRATA_THREAD_LOCAL_CUDA_DEV=1 active");
    check(verify_tls_cuda_dev_enabled(), "Test5 STRATA_VERIFY_TLS_DEV=1 active");

    {
        OnDevice g0(cur);
        int cached = -1, actual = -1;
        check(tls_cuda_dev_verify_now(&cached, &actual) && cached == cur && actual == cur,
              "Test5 OnDevice same-device populates TLS cache accurately");
        {
            OnDevice g1(cur);
            check(tls_cuda_dev_verify_now(&cached, &actual) && cached == cur && actual == cur,
                  "Test5 nested OnDevice same-device hits TLS fast path with exact parity");
        }
        if (ndev >= 2) {
            const int other = (cur + 1) % ndev;
            {
                OnDevice g2(other);
                check(tls_cuda_dev_verify_now(&cached, &actual) && cached == other && actual == other,
                      "Test5 OnDevice cross-device switches & caches target device");
            }
            check(tls_cuda_dev_verify_now(&cached, &actual) && cached == cur && actual == cur,
                  "Test5 OnDevice dtor restores previous device & TLS slot");
        }
    }
    check(tls_cuda_set_device(cur) == cudaSuccess, "Test5 tls_cuda_set_device fast path");
    tls_cuda_dev_invalidate();
    check(tls_cuda_dev_slot() == -1, "Test5 tls_cuda_dev_invalidate resets slot to -1");
    {
        OnDevice g3(cur);
        int cached = -1, actual = -1;
        check(tls_cuda_dev_verify_now(&cached, &actual) && cached == cur && actual == cur,
              "Test5 OnDevice re-syncs cleanly after invalidation");
    }
    return g_fails == 0;
}

// =========================================================================
// Test 6 (P0 #1 & #3 regression): BaseClone parity=1 conv_alt + host_cur_buf
// preservation, RESTORE reset, and Shared-KV Tier-0 capture/attach parity!
// =========================================================================
static bool test_reg_baseclone_restore_and_tier0_pingpong(cudaStream_t stream) {
    using namespace strata::core;
    using namespace strata::kernels;
    const ModelGeometry g = kCompiledGeometry;
    const QsaShapes s = qsa_shapes(g);
    const int64_t n_gdn = 2;
    const int64_t n_qsa = 1;
    const int64_t max_cells = 128;
    const int64_t ssm_e = (int64_t) g.ssm_state_size * (int64_t) g.ssm_v_heads * (int64_t) g.ssm_state_size;
    const int64_t conv_e = (int64_t) g.ssm_conv_channels * (int64_t) (g.ssm_d_conv - 1);
    const int64_t layer_e = ssm_e + conv_e;

    std::string err;
    auto arena = shared_kv_create_arena(g, n_qsa, 0, max_cells * 2, kKvQ4, true, /*idx_pooled_fp16=*/false, 0, err);
    check(arena != nullptr, "Test6 shared_kv_create_arena: " + err);
    if (!arena) return false;

    struct MiniSlot {
        SessionState ss{};
        QsaState qsa{};
        int32_t* d_pt = nullptr;
        bool registered = false;

        void init(const ModelGeometry& g, const QsaShapes& s, const std::shared_ptr<SharedKvArena>& arena,
                  int64_t n_gdn, int64_t max_cells, int64_t ssm_e, int64_t conv_e, bool with_pp) {
            const int64_t layer_e = ssm_e + conv_e;
            const int64_t max_pages = max_cells / s.page_size;
            ss.max_cells = max_cells;
            ss.gdn_alloc = n_gdn;
            ss.gdn_ord0 = 0;
            ss.qsa_alloc = 1;
            ss.qsa_ord0 = 0;
            ck_cuda(cudaMalloc(&ss.gdn_state, (size_t) (n_gdn * layer_e) * sizeof(float)), "t6 gdn_state");
            ck_cuda(cudaMemset(ss.gdn_state, 0, (size_t) (n_gdn * layer_e) * sizeof(float)), "t6 z_gdn");
            if (with_pp) {
                ck_cuda(cudaMalloc(&ss.gdn_state_alt, (size_t) (n_gdn * ssm_e) * sizeof(float)), "t6 gdn_alt");
                ck_cuda(cudaMalloc(&ss.gdn_conv_alt, (size_t) (n_gdn * conv_e) * sizeof(float)), "t6 conv_alt");
                ck_cuda(cudaMalloc(&ss.gdn_t2_parity, (size_t) n_gdn * sizeof(int32_t)), "t6 parity");
                ck_cuda(cudaMemset(ss.gdn_state_alt, 0, (size_t) (n_gdn * ssm_e) * sizeof(float)), "t6 z_alt");
                ck_cuda(cudaMemset(ss.gdn_conv_alt, 0, (size_t) (n_gdn * conv_e) * sizeof(float)), "t6 z_calt");
                ck_cuda(cudaMemset(ss.gdn_t2_parity, 0, (size_t) n_gdn * sizeof(int32_t)), "t6 z_par");
                gdn_pingpong_register_slot(ss.gdn_state_alt, ss.gdn_conv_alt, n_gdn, ssm_e, conv_e,
                                           &ss.gdn_host_cur_buf);
                registered = true;
            }
            ck_cuda(cudaMalloc(&d_pt, (size_t) max_pages * sizeof(int32_t)), "t6 pt");
            std::string berr;
            ss.shared_kv = shared_kv_create_binding(arena, d_pt, max_pages, berr);
            check(ss.shared_kv != nullptr, "Test6 shared_kv_create_binding: " + berr);

            qsa.max_cells = max_cells;
            qsa.kv_mode = 0;
            qsa.shared_kv = ss.shared_kv;
            qsa.shared_kv_layer_idx = 0;
            qsa.page_table = d_pt;
            qsa.idx_pooled_fp16 = false;
            qsa.idx_pooled_rows = max_pages;
            qsa.idx_pooled = static_cast<float*>(arena->layer_array_ptr(0, kSharedKvIdxPooledArray));
            ck_cuda(cudaMalloc(&qsa.idx_tail, (size_t) (s.idx_block - 1) * (size_t) s.idx_dim * sizeof(float)), "t6 tail");
            ck_cuda(cudaMalloc(&qsa.idx_dead, (size_t) s.idx_dim * sizeof(float)), "t6 dead");
            ck_cuda(cudaMalloc(&qsa.idx_block_pos, sizeof(int32_t)), "t6 bpos");
            ck_cuda(cudaMemset(qsa.idx_tail, 0, (size_t) (s.idx_block - 1) * (size_t) s.idx_dim * sizeof(float)), "t6 ztail");
            ck_cuda(cudaMemset(qsa.idx_dead, 0, (size_t) s.idx_dim * sizeof(float)), "t6 zdead");
            ck_cuda(cudaMemset(qsa.idx_block_pos, 0, sizeof(int32_t)), "t6 zbpos");
            ss.qsa_states = &qsa;
            (void) g;
        }

        void destroy(cudaStream_t cs) {
            if (registered && ss.gdn_state_alt) gdn_pingpong_unregister_slot(ss.gdn_state_alt);
            if (ss.shared_kv) shared_kv_release_from(*ss.shared_kv, 0, cs);
            ck_cuda(cudaStreamSynchronize(cs), "t6 destroy sync");
            qsa.shared_kv.reset();
            ss.shared_kv.reset();
            if (d_pt) cudaFree(d_pt);
            if (qsa.idx_tail) cudaFree(qsa.idx_tail);
            if (qsa.idx_dead) cudaFree(qsa.idx_dead);
            if (qsa.idx_block_pos) cudaFree(qsa.idx_block_pos);
            if (ss.gdn_state) cudaFree(ss.gdn_state);
            if (ss.gdn_state_alt) cudaFree(ss.gdn_state_alt);
            if (ss.gdn_conv_alt) cudaFree(ss.gdn_conv_alt);
            if (ss.gdn_t2_parity) cudaFree(ss.gdn_t2_parity);
        }
    };

    MiniSlot from, to, to_plain;
    from.init(g, s, arena, n_gdn, max_cells, ssm_e, conv_e, /*with_pp=*/true);
    to.init(g, s, arena, n_gdn, max_cells, ssm_e, conv_e, /*with_pp=*/true);
    to_plain.init(g, s, arena, n_gdn, max_cells, ssm_e, conv_e, /*with_pp=*/false);

    // Populate `from` with stale buf-0 (S0, C0) and live buf-1 (S1, C1), parity = {1, 1}, host_cur_buf = 1!
    std::vector<float> h_s0_c0((size_t) (n_gdn * layer_e));
    std::vector<float> h_s1((size_t) (n_gdn * ssm_e));
    std::vector<float> h_c1((size_t) (n_gdn * conv_e));
    std::vector<float> h_expected_active((size_t) (n_gdn * layer_e));
    for (int64_t l = 0; l < n_gdn; ++l) {
        for (int64_t i = 0; i < ssm_e; ++i) {
            h_s0_c0[(size_t) (l * layer_e + i)] = 0.125f + (float) ((l * 13 + i) % 17);
            const float live_s = 3.5f + (float) ((l * 29 + i) % 31) * 0.25f;
            h_s1[(size_t) (l * ssm_e + i)] = live_s;
            h_expected_active[(size_t) (l * layer_e + i)] = live_s;
        }
        for (int64_t i = 0; i < conv_e; ++i) {
            h_s0_c0[(size_t) (l * layer_e + ssm_e + i)] = -0.5f - (float) ((l * 7 + i) % 11);
            const float live_c = 7.25f + (float) ((l * 19 + i) % 23) * 0.125f;
            h_c1[(size_t) (l * conv_e + i)] = live_c;
            h_expected_active[(size_t) (l * layer_e + ssm_e + i)] = live_c;
        }
    }
    const int32_t h_par1[2] = {1, 1};
    ck_cuda(cudaMemcpy(from.ss.gdn_state, h_s0_c0.data(), h_s0_c0.size() * sizeof(float), cudaMemcpyHostToDevice), "t6 s0");
    ck_cuda(cudaMemcpy(from.ss.gdn_state_alt, h_s1.data(), h_s1.size() * sizeof(float), cudaMemcpyHostToDevice), "t6 s1");
    ck_cuda(cudaMemcpy(from.ss.gdn_conv_alt, h_c1.data(), h_c1.size() * sizeof(float), cudaMemcpyHostToDevice), "t6 c1");
    ck_cuda(cudaMemcpy(from.ss.gdn_t2_parity, h_par1, sizeof(h_par1), cudaMemcpyHostToDevice), "t6 par1");
    from.ss.gdn_host_cur_buf = 1u;

    // Pre-poison `to`'s alt buffers with -999.0f so any missed copy is caught immediately!
    std::vector<float> h_poison_s((size_t) (n_gdn * ssm_e), -999.0f);
    std::vector<float> h_poison_c((size_t) (n_gdn * conv_e), -999.0f);
    ck_cuda(cudaMemcpy(to.ss.gdn_state_alt, h_poison_s.data(), h_poison_s.size() * sizeof(float), cudaMemcpyHostToDevice), "t6 ps");
    ck_cuda(cudaMemcpy(to.ss.gdn_conv_alt, h_poison_c.data(), h_poison_c.size() * sizeof(float), cudaMemcpyHostToDevice), "t6 pc");
    to.ss.gdn_host_cur_buf = 0u;

    // (a1) BaseClone: conversation_checkpoint_copy(from -> to) preserves conv_alt, state_alt, parity, AND host_cur_buf==1
    const std::vector<int32_t> empty_ids;
    check(conversation_checkpoint_copy(from.ss, to.ss, empty_ids, g, err, /*queued=*/false),
          "Test6 BaseClone conversation_checkpoint_copy(pp->pp) succeeds: " + err);
    check(to.ss.gdn_host_cur_buf == 1u, "Test6 BaseClone preserves to.gdn_host_cur_buf == 1");
    std::vector<float> got_s1(h_s1.size()), got_c1(h_c1.size());
    int32_t got_par[2] = {-1, -1};
    ck_cuda(cudaMemcpy(got_s1.data(), to.ss.gdn_state_alt, got_s1.size() * sizeof(float), cudaMemcpyDeviceToHost), "t6 gs1");
    ck_cuda(cudaMemcpy(got_c1.data(), to.ss.gdn_conv_alt, got_c1.size() * sizeof(float), cudaMemcpyDeviceToHost), "t6 gc1");
    ck_cuda(cudaMemcpy(got_par, to.ss.gdn_t2_parity, sizeof(got_par), cudaMemcpyDeviceToHost), "t6 gpar");
    check(std::memcmp(got_s1.data(), h_s1.data(), got_s1.size() * sizeof(float)) == 0,
          "Test6 BaseClone preserves gdn_state_alt 0-ULP exact");
    check(std::memcmp(got_c1.data(), h_c1.data(), got_c1.size() * sizeof(float)) == 0,
          "Test6 BaseClone preserves gdn_conv_alt 0-ULP exact (no poison/cross-slot corruption)");
    check(got_par[0] == 1 && got_par[1] == 1, "Test6 BaseClone preserves GPU gdn_t2_parity == {1, 1}");

    // (a2) Asymmetric BaseClone (pp -> non-pp): canonicalizes active (S1, C1) into to_plain.gdn_state
    check(conversation_checkpoint_copy(from.ss, to_plain.ss, empty_ids, g, err, /*queued=*/false),
          "Test6 BaseClone conversation_checkpoint_copy(pp->plain) succeeds: " + err);
    std::vector<float> got_plain(h_expected_active.size());
    ck_cuda(cudaMemcpy(got_plain.data(), to_plain.ss.gdn_state, got_plain.size() * sizeof(float), cudaMemcpyDeviceToHost), "t6 gpl");
    check(std::memcmp(got_plain.data(), h_expected_active.data(), got_plain.size() * sizeof(float)) == 0,
          "Test6 BaseClone(pp->plain) canonicalizes active (S1+C1) 0-ULP exact");
    check(to_plain.ss.gdn_host_cur_buf == 0u, "Test6 BaseClone(pp->plain) keeps host_cur_buf == 0");

    // (a3) RESTORE resets BOTH GPU gdn_t2_parity AND to.gdn_host_cur_buf == 0!
    ConversationCheckpoint ckpt;
    check(conversation_checkpoint_save(ckpt, to.ss, g, err), "Test6 checkpoint_save(parity=1): " + err);
    conversation_checkpoint_join(ckpt.gdn.data());
    check(ckpt.gdn.size() == h_expected_active.size() * sizeof(float) &&
          std::memcmp(ckpt.gdn.data(), h_expected_active.data(), ckpt.gdn.size()) == 0,
          "Test6 checkpoint_save extracts active (S1+C1) 0-ULP exact");
    // Corrupt primary before restore while leaving to.gdn_host_cur_buf == 1 and parity == {1, 1}
    ck_cuda(cudaMemset(to.ss.gdn_state, 0, h_expected_active.size() * sizeof(float)), "t6 zero primary");
    check(to.ss.gdn_host_cur_buf == 1u, "Test6 pre-RESTORE to.gdn_host_cur_buf == 1");
    check(conversation_checkpoint_restore(ckpt, to.ss, g, err, /*caller_synced=*/true),
          "Test6 checkpoint_restore succeeds: " + err);
    check(to.ss.gdn_host_cur_buf == 0u, "Test6 RESTORE resets to.gdn_host_cur_buf == 0");
    ck_cuda(cudaMemcpy(got_par, to.ss.gdn_t2_parity, sizeof(got_par), cudaMemcpyDeviceToHost), "t6 rpar");
    check(got_par[0] == 0 && got_par[1] == 0, "Test6 RESTORE zeroes GPU gdn_t2_parity == {0, 0}");
    std::vector<float> got_restored(h_expected_active.size());
    ck_cuda(cudaMemcpy(got_restored.data(), to.ss.gdn_state, got_restored.size() * sizeof(float), cudaMemcpyDeviceToHost), "t6 grst");
    check(std::memcmp(got_restored.data(), h_expected_active.data(), got_restored.size() * sizeof(float)) == 0,
          "Test6 RESTORE restores exact active (S1+C1) into primary buf[0]");

    // (a4) Shared-KV Tier-0 capture (parity=1) + attach (reused slot with residual parity=1)!
    check(shared_kv_prepare_write(from.ss, 0, s.page_size * 2, stream, err), "Test6 prepare_write from: " + err);
    ck_cuda(cudaStreamSynchronize(stream), "t6 pw sync");
    SharedKvTier0StageAnchor anchor;
    check(shared_kv_tier0_capture_stage(from.ss, g, s.page_size * 2, 0, stream, anchor, err),
          "Test6 shared_kv_tier0_capture_stage(parity=1) succeeds: " + err);
    check(anchor.gdn_state.size() == h_expected_active.size() * sizeof(float) &&
          std::memcmp(anchor.gdn_state.data(), h_expected_active.data(), anchor.gdn_state.size()) == 0,
          "Test6 Tier-0 capture extracts active (S1+C1) when parity==1 (not stale buf[0])");

    // Re-arm residual parity=1 on `to` and overwrite its primary with zeros; attach MUST zero parity + host_cur_buf!
    ck_cuda(cudaMemcpy(to.ss.gdn_t2_parity, h_par1, sizeof(h_par1), cudaMemcpyHostToDevice), "t6 res par1");
    ck_cuda(cudaMemset(to.ss.gdn_state, 0, h_expected_active.size() * sizeof(float)), "t6 z pri2");
    to.ss.gdn_host_cur_buf = 1u;
    check(shared_kv_tier0_attach_stage(anchor, to.ss, g, stream, err),
          "Test6 shared_kv_tier0_attach_stage succeeds: " + err);
    ck_cuda(cudaStreamSynchronize(stream), "t6 attach sync");
    check(to.ss.gdn_host_cur_buf == 0u, "Test6 Tier-0 attach resets dst.gdn_host_cur_buf == 0");
    ck_cuda(cudaMemcpy(got_par, to.ss.gdn_t2_parity, sizeof(got_par), cudaMemcpyDeviceToHost), "t6 apar");
    check(got_par[0] == 0 && got_par[1] == 0, "Test6 Tier-0 attach zeroes GPU dst.gdn_t2_parity == {0, 0}");
    ck_cuda(cudaMemcpy(got_restored.data(), to.ss.gdn_state, got_restored.size() * sizeof(float), cudaMemcpyDeviceToHost), "t6 gatt");
    check(std::memcmp(got_restored.data(), h_expected_active.data(), got_restored.size() * sizeof(float)) == 0,
          "Test6 Tier-0 attach uploads active (S1+C1) into primary buf[0]");

    from.destroy(stream);
    to.destroy(stream);
    to_plain.destroy(stream);
    return g_fails == 0;
}

// =========================================================================
// Test 7 (P0 #5 regression): INGRAPH_ZERO_EPOCH page-boundary reject does NOT
// unmap Step K+1's page + post-graph fallback qsa_state_cleanse_reject ordering!
// =========================================================================
static bool test_reg_ingraph_zero_page_boundary_and_postgraph_fallback(cudaStream_t stream) {
    using namespace strata::core;
    using namespace strata::kernels;
    const ModelGeometry g = kCompiledGeometry;
    const QsaShapes s = qsa_shapes(g);
    const int64_t ps = s.page_size;
    const int64_t max_pages = 8;

    std::string err;
    auto arena = shared_kv_create_arena(g, 1, 0, ps * max_pages, kKvQ4, true, /*idx_pooled_fp16=*/false, 0, err);
    check(arena != nullptr, "Test7 shared_kv_create_arena: " + err);
    if (!arena) return false;

    int32_t* d_pt = nullptr;
    ck_cuda(cudaMalloc(&d_pt, (size_t) max_pages * sizeof(int32_t)), "t7 d_pt");
    auto binding = shared_kv_create_binding(arena, d_pt, max_pages, err);
    check(binding != nullptr, "Test7 shared_kv_create_binding: " + err);

    // (b1) Step K drafts [0, ps + 1) -> maps logical pages 0 and 1.
    check(shared_kv_prepare_write(*binding, 0, ps + 1, stream, err), "Test7 Step K prepare_write(0, ps+1): " + err);
    const int32_t phys0 = binding->host_page_table[0];
    const int32_t phys1_old = binding->host_page_table[1];
    check(phys0 >= 0 && phys1_old >= 0, "Test7 Step K mapped logical pages 0 and 1");
    const size_t pb0 = arena->array_page_bytes[0];
    uint8_t* k0_base = static_cast<uint8_t*>(arena->layer_array_ptr(0, 0));
    ck_cuda(cudaMemsetAsync(k0_base + (size_t) phys0 * pb0, 0x3C, pb0, stream), "t7 fill p0");
    ck_cuda(cudaMemsetAsync(k0_base + (size_t) phys1_old * pb0, 0xAB, pb0, stream), "t7 fill p1");

    // Step K rejects at page boundary: l_acc = ps, l_draft = ps + 1 -> keep_pages = 1.
    // Fixed batch_launch_rows order: release Step K's rejected pages (>= keep_pages) BEFORE Step K+1 stage_batch!
    const int64_t l_acc = ps;
    const int64_t keep_pages = (l_acc + ps - 1) / ps;
    check(keep_pages == 1, "Test7 page-boundary keep_pages == 1");
    shared_kv_release_from(*binding, keep_pages, stream);
    // Step K+1 stage_batch maps [ps, ps + 2) -> logical page 1 MUST remain mapped with freshly zeroed bytes!
    check(shared_kv_prepare_write(*binding, ps, 2, stream, err), "Test7 Step K+1 prepare_write(ps, 2): " + err);

    int32_t h_dev_pt[2] = {-1, -1};
    ck_cuda(cudaMemcpyAsync(h_dev_pt, d_pt, sizeof(h_dev_pt), cudaMemcpyDeviceToHost, stream), "t7 rd pt");
    ck_cuda(cudaStreamSynchronize(stream), "t7 sync1");
    check(h_dev_pt[0] == phys0 && h_dev_pt[1] >= 0,
          "Test7 page-boundary reject + Step K+1 prepare_write leaves dev_page_table[1] >= 0 (never -1)");

    std::vector<uint8_t> got_p0(pb0), got_p1(pb0);
    ck_cuda(cudaMemcpy(got_p0.data(), k0_base + (size_t) h_dev_pt[0] * pb0, pb0, cudaMemcpyDeviceToHost), "t7 gp0");
    ck_cuda(cudaMemcpy(got_p1.data(), k0_base + (size_t) h_dev_pt[1] * pb0, pb0, cudaMemcpyDeviceToHost), "t7 gp1");
    bool p0_ok = true, p1_zero = true;
    for (uint8_t b : got_p0) if (b != 0x3Cu) { p0_ok = false; break; }
    for (uint8_t b : got_p1) if (b != 0x00u) { p1_zero = false; break; }
    check(p0_ok, "Test7 Step K accepted page 0 untouched");
    check(p1_zero, "Test7 Step K+1 newly prepared page 1 cleanly zeroed (no rejected 0xAB leak)");

    shared_kv_release_from(*binding, 0, stream);
    ck_cuda(cudaStreamSynchronize(stream), "t7 rel sync");
    binding.reset();
    ck_cuda(cudaFree(d_pt), "t7 free pt");

    // (b2) Post-graph fallback ordering: dense idx_block-boundary reject (l_draft/idx_block > l_acc/idx_block)
    // Commit graph writes accepted tokens into idx_tail[0..keep_slots) FIRST, THEN fallback qsa_state_cleanse_reject
    // restores moving spare row idx_pooled[l_acc/idx_block] from idx_dead and zeroes rejected suffix WITHOUT clobbering!
    QsaState st{};
    st.kv_mode = 0;
    st.max_cells = std::max<int64_t>(256, 4 * s.page_size);
    st.n_slots = st.max_cells / s.page_size;
    st.kv_elastic = -1;
    st.idx_pooled_fp16 = false;
    st.idx_pooled_rows = st.max_cells / s.idx_block + 2;
    const size_t kv_rows = (size_t) ((st.max_cells / s.page_size) * s.n_head_kv * s.page_size);
    const size_t kv_bytes = kv_rows * (size_t) s.head_dim * sizeof(uint16_t);
    const size_t tail_elems = (size_t) (s.idx_block - 1) * (size_t) s.idx_dim;
    const size_t pooled_elems = (size_t) st.idx_pooled_rows * (size_t) s.idx_dim;
    ck_cuda(cudaMalloc(&st.k_pool, kv_bytes), "t7 kp");
    ck_cuda(cudaMalloc(&st.v_pool, kv_bytes), "t7 vp");
    ck_cuda(cudaMalloc(&st.idx_tail, tail_elems * sizeof(float)), "t7 tail");
    ck_cuda(cudaMalloc(&st.idx_dead, (size_t) s.idx_dim * sizeof(float)), "t7 dead");
    ck_cuda(cudaMalloc(&st.idx_pooled, pooled_elems * sizeof(float)), "t7 pooled");
    ck_cuda(cudaMemset(st.k_pool, 0x55, kv_bytes), "t7 fill kp");
    ck_cuda(cudaMemset(st.v_pool, 0x55, kv_bytes), "t7 fill vp");

    const int64_t l_acc_b = s.idx_block + 2;          // block 1, keep_slots = 2
    const int64_t l_draft_b = 2 * s.idx_block + 1;    // crosses block 1 -> block 2 boundary!
    std::vector<float> h_dead((size_t) s.idx_dim, 7.5f);
    std::vector<float> h_pooled(pooled_elems, 88.0f);
    std::vector<float> h_commit_tail(tail_elems, 0.0f);
    for (int64_t d = 0; d < s.idx_dim; ++d) {
        h_commit_tail[(size_t) (0 * s.idx_dim + d)] = 1.25f;
        h_commit_tail[(size_t) (1 * s.idx_dim + d)] = 2.50f;
        if (s.idx_block > 3) h_commit_tail[(size_t) (2 * s.idx_dim + d)] = -4.0f;
    }
    float* d_commit_tail_src = nullptr;
    ck_cuda(cudaMalloc(&d_commit_tail_src, tail_elems * sizeof(float)), "t7 ctsrc");
    ck_cuda(cudaMemcpy(d_commit_tail_src, h_commit_tail.data(), tail_elems * sizeof(float), cudaMemcpyHostToDevice), "t7 upct");
    ck_cuda(cudaMemcpy(st.idx_dead, h_dead.data(), h_dead.size() * sizeof(float), cudaMemcpyHostToDevice), "t7 upd");
    ck_cuda(cudaMemcpy(st.idx_pooled, h_pooled.data(), h_pooled.size() * sizeof(float), cudaMemcpyHostToDevice), "t7 upp");
    ck_cuda(cudaMemset(st.idx_tail, 0, tail_elems * sizeof(float)), "t7 zt");

    // Capture a simulated commit graph that writes accepted tail rows during cudaGraphLaunch!
    cudaGraph_t cg = nullptr;
    cudaGraphExec_t cexec = nullptr;
    ck_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "t7 cap0");
    ck_cuda(cudaMemcpyAsync(st.idx_tail, d_commit_tail_src, tail_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream), "t7 capcp");
    ck_cuda(cudaStreamEndCapture(stream, &cg), "t7 cap1");
    ck_cuda(cudaGraphInstantiate(&cexec, cg, nullptr, nullptr, 0), "t7 inst");
    ck_cuda(cudaGraphDestroy(cg), "t7 gdel");

    // Launch commit graph FIRST, then run fallback qsa_state_cleanse_reject strictly AFTER cudaGraphLaunch!
    ck_cuda(cudaGraphLaunch(cexec, stream), "t7 launch");
    qsa_state_cleanse_reject(st, g, l_acc_b, l_draft_b, stream);

    std::vector<float> got_tail(tail_elems), got_pooled(pooled_elems);
    ck_cuda(cudaMemcpyAsync(got_tail.data(), st.idx_tail, tail_elems * sizeof(float), cudaMemcpyDeviceToHost, stream), "t7 gt");
    ck_cuda(cudaMemcpyAsync(got_pooled.data(), st.idx_pooled, pooled_elems * sizeof(float), cudaMemcpyDeviceToHost, stream), "t7 gp");
    ck_cuda(cudaStreamSynchronize(stream), "t7 sync2");

    bool tail_acc_ok = true, tail_rej_zero = true, spare_ok = true, rej_blk_zero = true;
    for (int64_t d = 0; d < s.idx_dim; ++d) {
        if (got_tail[(size_t) d] != 1.25f || got_tail[(size_t) (s.idx_dim + d)] != 2.50f) tail_acc_ok = false;
        if (s.idx_block > 3 && got_tail[(size_t) (2 * s.idx_dim + d)] != 0.0f) tail_rej_zero = false;
        if (got_pooled[(size_t) (1 * s.idx_dim + d)] != 7.5f) spare_ok = false;
        if (got_pooled[(size_t) (2 * s.idx_dim + d)] != 0.0f) rej_blk_zero = false;
    }
    check(tail_acc_ok, "Test7 post-graph fallback preserves graph-committed idx_tail[0..1]");
    check(tail_rej_zero, "Test7 post-graph fallback zeroes rejected idx_tail[2]");
    check(spare_ok, "Test7 post-graph fallback restores moving spare idx_pooled[1] from idx_dead");
    check(rej_blk_zero, "Test7 post-graph fallback zeroes rejected idx_pooled[2]");

    ck_cuda(cudaGraphExecDestroy(cexec), "t7 edel");
    ck_cuda(cudaFree(d_commit_tail_src), "t7 fct");
    ck_cuda(cudaFree(st.k_pool), "t7 fkp");
    ck_cuda(cudaFree(st.v_pool), "t7 fvp");
    ck_cuda(cudaFree(st.idx_tail), "t7 ft");
    ck_cuda(cudaFree(st.idx_dead), "t7 fd");
    ck_cuda(cudaFree(st.idx_pooled), "t7 fp");
    return g_fails == 0;
}

// =========================================================================
// Test 8 (P0 #6 & #4b regression): External cudaSetDevice + tls_cuda_dev_invalidate
// recovery, negative-dev error semantics, and capture-time host_cur_buf guard!
// =========================================================================
static bool test_reg_tls_external_set_device_and_capture_guard(cudaStream_t stream) {
    using namespace strata::core;
    using namespace strata::kernels;
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) return true;
    int cur = -1;
    ck_cuda(cudaGetDevice(&cur), "t8 get0");

    // Warm TLS cache via OnDevice
    tls_cuda_dev_invalidate();
    {
        OnDevice g0(cur);
        int c = -1, a = -1;
        check(tls_cuda_dev_verify_now(&c, &a) && c == cur && a == cur, "Test8 warm OnDevice caches cur");
    }

    // (c1) Simulate external raw cudaSetDevice drift -> tls_cuda_dev_verify_now catches it -> invalidate recovers!
    if (ndev >= 2) {
        const int other = (cur + 1) % ndev;
        ck_cuda(cudaSetDevice(other), "t8 raw ext set");
        int c = -1, a = -1;
        check(!tls_cuda_dev_verify_now(&c, &a) && c == cur && a == other,
              "Test8 external raw cudaSetDevice mismatch detected by tls_cuda_dev_verify_now");
        tls_cuda_dev_invalidate();
        check(tls_cuda_dev_slot() == -1 && tls_cuda_dev_verify_now(&c, &a),
              "Test8 tls_cuda_dev_invalidate clears stale TLS slot after external switch");
        {
            OnDevice g1(cur);
            check(tls_cuda_dev_verify_now(&c, &a) && c == cur && a == cur,
                  "Test8 OnDevice cleanly restores cur and re-syncs TLS after invalidation");
        }
        check(tls_cuda_set_device(cur) == cudaSuccess, "Test8 tls_cuda_set_device(cur) succeeds");
    } else {
        // Single-GPU deterministic drift simulation (e.g. CUDA_VISIBLE_DEVICES=2):
        tls_cuda_dev_slot() = cur + 1;
        int c = -1, a = -1;
        check(!tls_cuda_dev_verify_now(&c, &a) && c == cur + 1 && a == cur,
              "Test8 simulated external drift detected by tls_cuda_dev_verify_now");
        tls_cuda_dev_invalidate();
        check(tls_cuda_dev_slot() == -1 && tls_cuda_dev_verify_now(&c, &a),
              "Test8 tls_cuda_dev_invalidate clears stale TLS slot");
        {
            OnDevice g1(cur);
            check(tls_cuda_dev_verify_now(&c, &a) && c == cur && a == cur,
                  "Test8 OnDevice re-syncs cleanly after invalidation with STRATA_VERIFY_TLS_DEV=1");
        }
    }

    // (c2) tls_cuda_set_device after invalidation re-populates TLS cache and interoperates with nested OnDevice
    tls_cuda_dev_invalidate();
    check(tls_cuda_dev_slot() == -1, "Test8 invalidate before tls_cuda_set_device");
    check(tls_cuda_set_device(cur) == cudaSuccess, "Test8 tls_cuda_set_device(cur) succeeds after invalidation");
    {
        int c = -1, a = -1;
        check(tls_cuda_dev_verify_now(&c, &a) && c == cur && a == cur,
              "Test8 tls_cuda_set_device(cur) populates TLS slot cleanly");
        OnDevice g2(cur);
        check(tls_cuda_dev_verify_now(&c, &a) && c == cur && a == cur,
              "Test8 nested OnDevice(cur) stays synchronized after tls_cuda_set_device(cur)");
    }

    // (c3) Capture-time gdn_state_t2_sync_to_primary must NOT clobber host_cur_buf until actual execution!
    float *d_pri = nullptr, *d_alt = nullptr, *d_calt = nullptr;
    int32_t* d_par = nullptr;
    ck_cuda(cudaMalloc(&d_pri, 512 * sizeof(float)), "t8 pri");
    ck_cuda(cudaMalloc(&d_alt, 256 * sizeof(float)), "t8 alt");
    ck_cuda(cudaMalloc(&d_calt, 256 * sizeof(float)), "t8 calt");
    ck_cuda(cudaMalloc(&d_par, sizeof(int32_t)), "t8 par");
    ck_cuda(cudaMemset(d_pri, 0, 512 * sizeof(float)), "t8 zpri");
    ck_cuda(cudaMemset(d_alt, 0, 256 * sizeof(float)), "t8 zalt");
    ck_cuda(cudaMemset(d_calt, 0, 256 * sizeof(float)), "t8 zcalt");
    const int32_t one = 1;
    ck_cuda(cudaMemcpy(d_par, &one, sizeof(int32_t), cudaMemcpyHostToDevice), "t8 p1");
    uint8_t host_cur_buf = 1u;
    gdn_pingpong_register_slot(d_alt, d_calt, 1, 256, 256, &host_cur_buf);

    cudaGraph_t cap_g = nullptr;
    ck_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "t8 cap0");
    gdn_state_t2_sync_to_primary(d_pri, d_alt, d_par, 256, stream);
    ck_cuda(cudaStreamEndCapture(stream, &cap_g), "t8 cap1");
    check(host_cur_buf == 1u, "Test8 gdn_state_t2_sync_to_primary inside CUDA capture does NOT zero host_cur_buf");
    ck_cuda(cudaGraphDestroy(cap_g), "t8 capdel");

    // Outside capture: sync DOES zero host_cur_buf and GPU parity
    gdn_state_t2_sync_to_primary(d_pri, d_alt, d_par, 256, stream);
    ck_cuda(cudaStreamSynchronize(stream), "t8 sync");
    check(host_cur_buf == 0u, "Test8 gdn_state_t2_sync_to_primary outside capture resets host_cur_buf == 0");

    gdn_pingpong_unregister_slot(d_alt);
    ck_cuda(cudaFree(d_pri), "t8 fpri");
    ck_cuda(cudaFree(d_alt), "t8 falt");
    ck_cuda(cudaFree(d_calt), "t8 fcalt");
    ck_cuda(cudaFree(d_par), "t8 fpar");

    // (c4) Multi-layer slot: single-layer sync on layer 0 must NOT zero host_cur_buf (which would
    //      strand layers 1..N-1 in buffer 1 on a mid-stage abort); whole-stage sync DOES zero it.
    {
        constexpr int kMultiLayers = 4;
        constexpr int64_t kLayerState = 256;
        constexpr int64_t kLayerConv = 256;
        constexpr int64_t kLayerStride = kLayerState + kLayerConv;
        float *m_pri = nullptr, *m_alt = nullptr, *m_calt = nullptr;
        int32_t* m_par = nullptr;
        ck_cuda(cudaMalloc(&m_pri, (size_t) kMultiLayers * (size_t) kLayerStride * sizeof(float)), "t8m pri");
        ck_cuda(cudaMalloc(&m_alt, (size_t) kMultiLayers * (size_t) kLayerState * sizeof(float)), "t8m alt");
        ck_cuda(cudaMalloc(&m_calt, (size_t) kMultiLayers * (size_t) kLayerConv * sizeof(float)), "t8m calt");
        ck_cuda(cudaMalloc(&m_par, (size_t) kMultiLayers * sizeof(int32_t)), "t8m par");
        ck_cuda(cudaMemset(m_pri, 0, (size_t) kMultiLayers * (size_t) kLayerStride * sizeof(float)), "t8m zpri");
        ck_cuda(cudaMemset(m_alt, 0, (size_t) kMultiLayers * (size_t) kLayerState * sizeof(float)), "t8m zalt");
        ck_cuda(cudaMemset(m_calt, 0, (size_t) kMultiLayers * (size_t) kLayerConv * sizeof(float)), "t8m zcalt");
        const int32_t ones[kMultiLayers] = {1, 1, 1, 1};
        ck_cuda(cudaMemcpy(m_par, ones, sizeof(ones), cudaMemcpyHostToDevice), "t8m p1");
        uint8_t multi_cur_buf = 1u;
        gdn_pingpong_register_slot(m_alt, m_calt, kMultiLayers, kLayerState, kLayerConv, &multi_cur_buf);

        gdn_state_t2_sync_to_primary(m_pri, m_alt, m_par, kLayerState, stream);
        ck_cuda(cudaStreamSynchronize(stream), "t8m sync0");
        check(multi_cur_buf == 1u, "Test8 multi-layer single-layer sync on layer 0 preserves host_cur_buf == 1");

        gdn_state_t2_sync_to_primary_layers(m_pri, kLayerStride, m_alt, kLayerState, m_par, kMultiLayers, stream);
        ck_cuda(cudaStreamSynchronize(stream), "t8m sync_all");
        check(multi_cur_buf == 0u, "Test8 multi-layer whole-stage sync resets host_cur_buf == 0");

        gdn_pingpong_unregister_slot(m_alt);
        ck_cuda(cudaFree(m_pri), "t8m fpri");
        ck_cuda(cudaFree(m_alt), "t8m falt");
        ck_cuda(cudaFree(m_calt), "t8m fcalt");
        ck_cuda(cudaFree(m_par), "t8m fpar");
    }
    return g_fails == 0;
}

#endif  // STRATA_Q4_OPT

}  // namespace

int main() {
#ifndef STRATA_Q4_OPT
    std::printf("gdn_pingpong_parity: skipped (STRATA_Q4_OPT disabled)\n");
    return 77;
#else
    // Ensure TLS device env flags are enabled before first OnDevice call if not already set by ctest.
    auto set_env_default = [](const char* k, const char* v) {
#ifdef _WIN32
        if (!std::getenv(k)) _putenv_s(k, v);
#else
        setenv(k, v, 0);
#endif
    };
    set_env_default("STRATA_THREAD_LOCAL_CUDA_DEV", "1");
    set_env_default("STRATA_VERIFY_TLS_DEV", "1");

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev < 1) {
        std::printf("gdn_pingpong_parity: skipped (no CUDA device)\n");
        return 77;
    }
    cudaStream_t stream = nullptr;
    ck_cuda(cudaStreamCreate(&stream), "stream_create");

    test_pingpong_20_steps_and_external_interop(stream);
    test_inactive_slot_n_tok_zero_guard(stream);
    test_cuda_graph_capture_and_20step_replay(stream);
    test_ingraph_root_zeroing_u4(stream);
    test_tls_on_device_cache();
    test_reg_baseclone_restore_and_tier0_pingpong(stream);
    test_reg_ingraph_zero_page_boundary_and_postgraph_fallback(stream);
    test_reg_tls_external_set_device_and_capture_guard(stream);

    ck_cuda(cudaStreamSynchronize(stream), "final_sync");
    ck_cuda(cudaStreamDestroy(stream), "stream_destroy");

    std::printf("gdn_pingpong_parity: %d checks, %d failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
#endif
}
