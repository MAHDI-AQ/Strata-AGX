// Parity, graph-replay, and safety test for:
//   1. STRATA_QWEN4_GDN_PINGPONG=1: 2-buffer (S + conv4) GDN ping-pong across 20 alternating
//      n_acc==1 vs n_acc==2 steps (plus T==1 and T==3 mixed runs), 0-ULP bitwise exact vs baseline,
//      including SAVE (gdn_state_t2_active_copy) and BYIELD/prefill sync (gdn_state_t2_sync_to_primary).
//   2. Inactive/paused slot preservation (slot_n_tok[slot] == 0 and gi >= n_runs).
//   3. Static CUDA Graph capture + 20-step multi-replay flipping BatchStepMeta.gdn_cur_buf
//      (both pure BatchStepMeta mode and SlotGdnPtrs.parity + simulated RESTORE mode).
//   4. STRATA_QWEN4_INGRAPH_ZERO_EPOCH=1: 1-CTA uint4 root-graph zeroing (aligned + unaligned + epoch guard).
//   5. STRATA_THREAD_LOCAL_CUDA_DEV=1 + STRATA_VERIFY_TLS_DEV=1: thread-local OnDevice cache parity.

#include "strata/core/on_device.hpp"
#include "strata/core/q4_opt.hpp"
#include "strata/kernels/batch_meta.hpp"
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

            // Verify BYIELD / delta-prefill sync (gdn_state_t2_sync_to_primary) canonicalizes BOTH S & conv4 into buf[0]
            // and resets parity=0 AND host_cur_buf=0!
            for (int sl = 0; sl < D.n_slots; ++sl) {
                for (int ly = 0; ly < D.n_layers; ++ly) {
                    gdn_state_t2_sync_to_primary(
                        d_st + ((size_t) sl * D.n_layers + ly) * D.layer_elems(),
                        d_s_alt + ((size_t) sl * D.n_layers + ly) * D.ssm_elems(),
                        d_par + (size_t) sl * D.n_layers + ly,
                        (int64_t) D.ssm_elems(), stream);
                }
            }
            std::vector<float> h_synced(h_st_init.size());
            std::vector<int32_t> h_par_after((size_t) D.n_slots * D.n_layers, -1);
            ck_cuda(cudaMemcpyAsync(h_synced.data(), d_st, h_synced.size() * sizeof(float), cudaMemcpyDeviceToHost, stream), "sync_d2h");
            ck_cuda(cudaMemcpyAsync(h_par_after.data(), d_par, h_par_after.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "par_d2h");
            ck_cuda(cudaStreamSynchronize(stream), "sync_fin");
            check(std::memcmp(ref_final_state.data(), h_synced.data(), ref_final_state.size() * sizeof(float)) == 0,
                  "Test1 BYIELD/prefill gdn_state_t2_sync_to_primary (S+conv4) 0-ULP exact");
            bool all_par_zero = true;
            for (int32_t p : h_par_after) if (p != 0) all_par_zero = false;
            for (uint8_t b : host_cur_buf) if (b != 0u) all_par_zero = false;
            check(all_par_zero, "Test1 sync_to_primary cleared device parity and host_cur_buf");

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

#endif  // STRATA_Q4_OPT

}  // namespace

int main() {
#ifndef STRATA_Q4_OPT
    std::printf("gdn_pingpong_parity: skipped (STRATA_Q4_OPT disabled)\n");
    return 77;
#else
    // Ensure TLS device env flags are enabled before first OnDevice call if not already set by ctest.
    setenv("STRATA_THREAD_LOCAL_CUDA_DEV", "1", 0);
    setenv("STRATA_VERIFY_TLS_DEV", "1", 0);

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

    ck_cuda(cudaStreamSynchronize(stream), "final_sync");
    ck_cuda(cudaStreamDestroy(stream), "stream_destroy");

    std::printf("gdn_pingpong_parity: %d checks, %d failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
#endif
}
