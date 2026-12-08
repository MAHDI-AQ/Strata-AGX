// Offline parity & unit test for BatchStepMeta / BatchCommitMeta / PairChainCtrl / s_tier & kernel bit-identity.
#include "strata/core/geometry.hpp"
#include "strata/core/verify.hpp"
#include "strata/kernels/batch_meta.hpp"
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"
#include "strata/kernels/ple.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/sampler.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

int check_cond(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        return 1;
    }
    return 0;
}

#define CHECK_CUDA(expr)                                                                                  \
    do {                                                                                                  \
        cudaError_t err__ = (expr);                                                                       \
        if (err__ != cudaSuccess) {                                                                       \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err__)); \
            return 1;                                                                                     \
        }                                                                                                 \
    } while (0)

}  // namespace

namespace strata::core {
struct VerifierCollapseTestPeer {
    static int run_cpu_checks() {
        const char* prev = std::getenv("STRATA_GRAPH_KEY_COLLAPSE");
        std::string prev_val = prev ? prev : "";
#ifdef _WIN32
        _putenv_s("STRATA_GRAPH_KEY_COLLAPSE", "1");
#else
        setenv("STRATA_GRAPH_KEY_COLLAPSE", "1", 1);
#endif
        Verifier v;
        SessionState ss{};
        SessionState s0{}, s1{};
        v.ss_ = &ss;
        v.slots_ = {&s0, &s1};
        v.d_batch_step_meta_ = reinterpret_cast<strata::kernels::BatchStepMeta*>(0x1000);

        const int rows[2] = {0, 1};
        const int S = 2, base = 0;
        const auto ckey = v.bkey(rows, S, base);
        const auto lkey = v.legacy_bkey(rows, S, base);
        bool ok = !(ckey == lkey);

        auto* fake_exec = reinterpret_cast<cudaGraphExec_t>(0x2000);
        auto* fake_commit = reinterpret_cast<cudaGraphExec_t>(0x3000);
        v.exec_bm_[ckey] = fake_exec;

        // Missing legacy_bkey in commit_bm_ (even if collapsed key is present) must fail pre-launch.
        v.commit_bm_[ckey] = fake_commit;
        cudaGraphExec_t out_exec = nullptr, out_commit = nullptr;
        std::string err;
        ok = ok && !v.resolve_batch_launch_graphs(rows, S, base, false, out_exec, out_commit, err);
        ok = ok && (err == "verify: batch_launch without captured commit graph");
        ok = ok && (out_exec == nullptr && out_commit == nullptr);

        // Populating commit_bm_ with legacy_bkey resolves both exec and commit graphs cleanly.
        v.commit_bm_.clear();
        v.commit_bm_[lkey] = fake_commit;
        err.clear();
        ok = ok && v.resolve_batch_launch_graphs(rows, S, base, false, out_exec, out_commit, err);
        ok = ok && (out_exec == fake_exec && out_commit == fake_commit);

        v.exec_bm_.clear();
        v.commit_bm_.clear();
        v.d_batch_step_meta_ = nullptr;
        v.slots_.clear();
        v.ss_ = nullptr;

#ifdef _WIN32
        _putenv_s("STRATA_GRAPH_KEY_COLLAPSE", prev ? prev_val.c_str() : "");
#else
        if (prev) setenv("STRATA_GRAPH_KEY_COLLAPSE", prev_val.c_str(), 1);
        else unsetenv("STRATA_GRAPH_KEY_COLLAPSE");
#endif
        return ok ? 0 : 1;
    }

    static int run_cuda_evict_check(cudaStream_t st) {
        const char* prev = std::getenv("STRATA_GRAPH_KEY_COLLAPSE");
        std::string prev_val = prev ? prev : "";
#ifdef _WIN32
        _putenv_s("STRATA_GRAPH_KEY_COLLAPSE", "1");
#else
        setenv("STRATA_GRAPH_KEY_COLLAPSE", "1", 1);
#endif
        auto make_empty_exec = []() -> cudaGraphExec_t {
            cudaGraph_t g = nullptr;
            cudaGraphExec_t e = nullptr;
            if (cudaGraphCreate(&g, 0) != cudaSuccess) return nullptr;
            if (cudaGraphInstantiate(&e, g, nullptr, nullptr, 0) != cudaSuccess) e = nullptr;
            cudaGraphDestroy(g);
            return e;
        };

        Verifier v;
        SessionState ss{};
        SessionState s0{}, s1{};
        v.ss_ = &ss;
        v.slots_ = {&s0, &s1};
        v.cs_ = st;
        v.batch_graph_limit_ = 2;
        v.d_batch_step_meta_ = reinterpret_cast<strata::kernels::BatchStepMeta*>(0x1000);

        const int rows0[1] = {0}, rows1[1] = {1}, rows2[2] = {0, 1};
        const auto ckey = v.bkey(rows0, 1, 0);
        const auto lkey0 = v.legacy_bkey(rows0, 1, 0);
        const auto lkey1 = v.legacy_bkey(rows1, 1, 1);
        const auto lkey2 = v.legacy_bkey(rows2, 2, 0);

        v.exec_bm_[ckey] = make_empty_exec();
        v.bm_used_[ckey] = 1;
        v.commit_bm_[lkey0] = make_empty_exec();
        v.commit_bm_used_[lkey0] = 2;
        v.commit_bm_[lkey1] = make_empty_exec();
        v.commit_bm_used_[lkey1] = 3;

        bool evicted = false;
        std::string err;
        bool ok = v.evict_commit_graph(lkey2, evicted, err);
        ok = ok && evicted && v.commit_bm_.size() == 1 && v.commit_bm_.find(lkey0) == v.commit_bm_.end() &&
             v.exec_bm_.size() == 1 && v.exec_bm_.find(ckey) != v.exec_bm_.end();

        // Pinning exec_bm_[ckey] protects it during evict_batch_graph(lkey2) OOM eviction as well.
        v.commit_bm_[lkey0] = make_empty_exec();
        v.commit_bm_used_[lkey0] = 4;
        v.pin_batch_key(ckey);
        evicted = false;
        ok = ok && v.evict_batch_graph(lkey2, evicted, err) && evicted &&
             v.commit_bm_.size() == 1 && v.commit_bm_.find(lkey1) == v.commit_bm_.end() &&
             v.exec_bm_.size() == 1 && v.exec_bm_.find(ckey) != v.exec_bm_.end();
        v.unpin_batch_key(ckey);

        std::string drain_err;
        (void) v.drain_retired_graphs(true, drain_err);
        for (auto& kv : v.exec_bm_) if (kv.second) cudaGraphExecDestroy(kv.second);
        for (auto& kv : v.commit_bm_) if (kv.second) cudaGraphExecDestroy(kv.second);
        for (auto* ev : v.retire_event_pool_) if (ev) cudaEventDestroy(ev);
        v.exec_bm_.clear();
        v.commit_bm_.clear();
        v.commit_bm_used_.clear();
        v.bm_used_.clear();
        v.retire_event_pool_.clear();
        v.d_batch_step_meta_ = nullptr;
        v.slots_.clear();
        v.ss_ = nullptr;
        v.cs_ = nullptr;

#ifdef _WIN32
        _putenv_s("STRATA_GRAPH_KEY_COLLAPSE", prev ? prev_val.c_str() : "");
#else
        if (prev) setenv("STRATA_GRAPH_KEY_COLLAPSE", prev_val.c_str(), 1);
        else unsetenv("STRATA_GRAPH_KEY_COLLAPSE");
#endif
        return ok ? 0 : 1;
    }
};
}  // namespace strata::core

int main() {
    using namespace strata::kernels;

    // 1. Verify opt-in defaults and s_tier bucketing & struct alignments.
    if (check_cond(!strata::core::Verifier::graph_key_collapse_on(), "default graph_key_collapse_on must be false")) return 1;
    if (check_cond(!strata::core::Verifier::graph_s_tiers_on(), "default graph_s_tiers_on must be false")) return 1;
    if (check_cond(strata::core::Verifier::batch_s_tier(1) == 1, "tier(1) == 1")) return 1;
    if (check_cond(strata::core::Verifier::batch_s_tier(2) == 4, "tier(2) == 4")) return 1;
    if (check_cond(strata::core::Verifier::batch_s_tier(4) == 4, "tier(4) == 4")) return 1;
    if (check_cond(strata::core::Verifier::batch_s_tier(5) == 8, "tier(5) == 8")) return 1;
    if (check_cond(strata::core::Verifier::batch_s_tier(8) == 8, "tier(8) == 8")) return 1;
    if (check_cond(strata::core::Verifier::batch_s_tier(9) == 16, "tier(9) == 16")) return 1;
    if (check_cond(strata::core::Verifier::batch_s_tier(16) == 16, "tier(16) == 16")) return 1;
    if (check_cond(alignof(BatchStepMeta) == 16 && alignof(BatchCommitMeta) == 16 &&
                       alignof(PairChainCtrl) == 16, "meta alignment"))
        return 1;
    if (check_cond(strata::core::VerifierCollapseTestPeer::run_cpu_checks() == 0,
                   "batch_launch + STRATA_GRAPH_KEY_COLLAPSE=1 must resolve commit_bm_ via legacy_bkey"))
        return 1;

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::printf("SKIPPED: no CUDA device available\n");
        return 77;
    }
    CHECK_CUDA(cudaSetDevice(0));

    cudaStream_t st = nullptr;
    CHECK_CUDA(cudaStreamCreate(&st));

    // 2. Meta struct parity + GDN conv/step meta bit-exactness vs GdnGroups/multi with s_tier padding (active_S=5, cap_S=8).
    constexpr int S_GDN = 128;
    constexpr int HK = 4, HV = 8, C = 2 * HK * S_GDN + HV * S_GDN;  // 2048
    constexpr int ZV = HV * S_GDN;
    constexpr int cap_S = 8, active_S = 5, n_slots = 4;
    const int rows[active_S] = {2, 2, 0, 3, 3};  // 3 runs: slot 2 (2 tok), slot 0 (1 tok), slot 3 (2 tok)
    const size_t state_floats = (size_t) S_GDN * HV * S_GDN;
    const size_t conv_floats = (size_t) C * 3;

    std::vector<float> h_state_ref(n_slots * state_floats), h_conv_ref(n_slots * conv_floats);
    std::vector<float> h_qkv(cap_S * C), h_wc(C * 4), h_gate(cap_S * HV), h_beta(cap_S * HV), h_z(cap_S * ZV), h_wnm(S_GDN, 1.0f);
    for (size_t i = 0; i < h_state_ref.size(); ++i) h_state_ref[i] = 0.01f * std::sin((float) (i % 97));
    for (size_t i = 0; i < h_conv_ref.size(); ++i) h_conv_ref[i] = 0.02f * std::cos((float) (i % 53));
    for (size_t i = 0; i < h_qkv.size(); ++i) h_qkv[i] = 0.03f * std::sin((float) (i % 71));
    for (size_t i = 0; i < h_wc.size(); ++i) h_wc[i] = 0.25f * std::cos((float) (i % 29));
    for (size_t i = 0; i < h_gate.size(); ++i) h_gate[i] = -0.1f * (float) (i % 5 + 1);
    for (size_t i = 0; i < h_beta.size(); ++i) h_beta[i] = 0.4f;
    for (size_t i = 0; i < h_z.size(); ++i) h_z[i] = 0.1f * std::sin((float) (i % 41));

    float *d_state_ref = nullptr, *d_conv_ref = nullptr, *d_state_meta = nullptr, *d_conv_meta = nullptr;
    float *d_qkv = nullptr, *d_wc = nullptr, *d_h_ref = nullptr, *d_h_meta = nullptr;
    float *d_gate = nullptr, *d_beta = nullptr, *d_z = nullptr, *d_wnm = nullptr;
    float *d_y_ref = nullptr, *d_y_meta = nullptr;
    BatchStepMeta* d_meta = nullptr;
    SlotGdnPtrs* d_slot_gdn = nullptr;

    CHECK_CUDA(cudaMalloc(&d_state_ref, n_slots * state_floats * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_conv_ref, n_slots * conv_floats * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_state_meta, n_slots * state_floats * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_conv_meta, n_slots * conv_floats * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_qkv, cap_S * C * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_wc, C * 4 * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_h_ref, cap_S * C * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_h_meta, cap_S * C * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_gate, cap_S * HV * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_beta, cap_S * HV * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_z, cap_S * ZV * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_wnm, S_GDN * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_y_ref, cap_S * ZV * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_y_meta, cap_S * ZV * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_meta, sizeof(BatchStepMeta)));
    CHECK_CUDA(cudaMalloc(&d_slot_gdn, n_slots * sizeof(SlotGdnPtrs)));

    CHECK_CUDA(cudaMemcpy(d_state_ref, h_state_ref.data(), n_slots * state_floats * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_state_meta, h_state_ref.data(), n_slots * state_floats * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_conv_ref, h_conv_ref.data(), n_slots * conv_floats * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_conv_meta, h_conv_ref.data(), n_slots * conv_floats * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_qkv, h_qkv.data(), cap_S * C * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_wc, h_wc.data(), C * 4 * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_gate, h_gate.data(), cap_S * HV * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_beta, h_beta.data(), cap_S * HV * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_z, h_z.data(), cap_S * ZV * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_wnm, h_wnm.data(), S_GDN * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(d_y_ref, 0, cap_S * ZV * sizeof(float)));
    CHECK_CUDA(cudaMemset(d_y_meta, 0, cap_S * ZV * sizeof(float)));
    CHECK_CUDA(cudaMemset(d_h_ref, 0, cap_S * C * sizeof(float)));
    CHECK_CUDA(cudaMemset(d_h_meta, 0, cap_S * C * sizeof(float)));

    BatchStepMeta meta{};
    meta.hbase = 3;
    meta.active_S = active_S;
    meta.cap_S = cap_S;
    meta.n_runs = 3;
    for (int t = 0; t < cap_S; ++t) {
        meta.row_slot[t] = t < active_S ? rows[t] : 1;  // slot 1 must remain UNTOUCHED despite padding!
        meta.row_is_run_head[t] = (t == 0 || t == 2 || t == 3) ? 1 : 0;
    }
    meta.run_slot[0] = 2; meta.run_first[0] = 0; meta.run_ntok[0] = 2;
    meta.run_slot[1] = 0; meta.run_first[1] = 2; meta.run_ntok[1] = 1;
    meta.run_slot[2] = 3; meta.run_first[2] = 3; meta.run_ntok[2] = 2;
    CHECK_CUDA(cudaMemcpy(d_meta, &meta, sizeof(meta), cudaMemcpyHostToDevice));

    std::vector<SlotGdnPtrs> h_sg(n_slots);
    for (int s = 0; s < n_slots; ++s) {
        h_sg[s] = {d_state_meta + s * state_floats, d_conv_meta + s * conv_floats};
    }
    CHECK_CUDA(cudaMemcpy(d_slot_gdn, h_sg.data(), n_slots * sizeof(SlotGdnPtrs), cudaMemcpyHostToDevice));

    // Reference: GdnConvGroups + GdnGroups on active_S=5
    GdnConvGroups cg{};
    cg.n = 3;
    cg.conv[0] = d_conv_ref + 2 * conv_floats; cg.first[0] = 0; cg.ntok[0] = 2;
    cg.conv[1] = d_conv_ref + 0 * conv_floats; cg.first[1] = 2; cg.ntok[1] = 1;
    cg.conv[2] = d_conv_ref + 3 * conv_floats; cg.first[2] = 3; cg.ntok[2] = 2;
    gdn_conv_l2_groups(cg, d_qkv, d_wc, d_h_ref, C, 2 * HK, 1e-6f, false, st);

    GdnGroups gg{};
    gg.n = 3;
    gg.state[0] = d_state_ref + 2 * state_floats; gg.first[0] = 0; gg.ntok[0] = 2;
    gg.state[1] = d_state_ref + 0 * state_floats; gg.first[1] = 2; gg.ntok[1] = 1;
    gg.state[2] = d_state_ref + 3 * state_floats; gg.first[2] = 3; gg.ntok[2] = 2;
    gdn_step_norm_groups(gg, d_h_ref, C, d_gate, d_beta, d_z, d_wnm, 1e-6f, d_y_ref, HK, HV, false, st);

    // Candidate: meta paths captured inside CUDA graph with cap_S=8!
    cudaGraph_t g_test = nullptr;
    cudaGraphExec_t gx_test = nullptr;
    CHECK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    gdn_conv_l2_meta(d_meta, d_slot_gdn, d_qkv, d_wc, d_h_meta, C, 2 * HK, 1e-6f, false, cap_S, cap_S, st);
    gdn_step_norm_meta(d_meta, d_slot_gdn, d_h_meta, C, d_gate, d_beta, d_z, d_wnm, 1e-6f, d_y_meta, HK, HV,
                       nullptr, cap_S, st);
    CHECK_CUDA(cudaStreamEndCapture(st, &g_test));
    CHECK_CUDA(cudaGraphInstantiate(&gx_test, g_test, 0));
    cudaGraphDestroy(g_test);
    CHECK_CUDA(cudaGraphUpload(gx_test, st));
    CHECK_CUDA(cudaGraphLaunch(gx_test, st));
    CHECK_CUDA(cudaStreamSynchronize(st));

    std::vector<float> out_y_ref(active_S * ZV), out_y_meta(active_S * ZV);
    std::vector<float> out_state_untouched(state_floats);
    CHECK_CUDA(cudaMemcpy(out_y_ref.data(), d_y_ref, active_S * ZV * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(out_y_meta.data(), d_y_meta, active_S * ZV * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(out_state_untouched.data(), d_state_meta + 1 * state_floats, state_floats * sizeof(float), cudaMemcpyDeviceToHost));

    int diff_bytes = std::memcmp(out_y_ref.data(), out_y_meta.data(), active_S * ZV * sizeof(float));
    if (check_cond(diff_bytes == 0, "gdn_step_norm_meta output must be bit-identical to GdnGroups")) return 1;
    int slot1_dirty = std::memcmp(out_state_untouched.data(), h_state_ref.data() + state_floats, state_floats * sizeof(float));
    if (check_cond(slot1_dirty == 0, "s_tier padded rows must not mutate unused slot 1 state")) return 1;

    // 3. Test async retire pattern via cudaEventRecord + cudaEventQuery across multiple graph launches.
    cudaEvent_t ev = nullptr;
    CHECK_CUDA(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
    CHECK_CUDA(cudaGraphLaunch(gx_test, st));
    CHECK_CUDA(cudaEventRecord(ev, st));
    cudaError_t q = cudaEventQuery(ev);
    if (q == cudaErrorNotReady) {
        CHECK_CUDA(cudaEventSynchronize(ev));
    } else if (q != cudaSuccess) {
        std::fprintf(stderr, "FAIL: event query error: %s\n", cudaGetErrorString(q));
        return 1;
    }
    CHECK_CUDA(cudaGraphExecDestroy(gx_test));
    CHECK_CUDA(cudaEventDestroy(ev));

    // 4. Test dc_save_rows_meta + handoff copy_mapped_handoff_meta parity at hbase = 3, active_S = 5.
    float *d_dc_idx = nullptr, *d_idx_L = nullptr, *d_handoff_src = nullptr, *d_handoff_dst = nullptr;
    constexpr int ID = 128, R_rows = 16, MT = 16;
    CHECK_CUDA(cudaMalloc(&d_dc_idx, (size_t) R_rows * ID * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_idx_L, (size_t) MT * ID * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_handoff_src, (size_t) active_S * ID * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_handoff_dst, (size_t) R_rows * ID * sizeof(float)));
    std::vector<float> h_idx(MT * ID, 0.0f), h_out_dc(R_rows * ID, 0.0f), h_out_ho(R_rows * ID, 0.0f);
    for (int i = 0; i < active_S * ID; ++i) h_idx[i] = (float) (i + 1) * 0.25f;
    CHECK_CUDA(cudaMemcpy(d_idx_L, h_idx.data(), MT * ID * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_handoff_src, h_idx.data(), active_S * ID * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(d_dc_idx, 0, R_rows * ID * sizeof(float)));
    CHECK_CUDA(cudaMemset(d_handoff_dst, 0, R_rows * ID * sizeof(float)));

    dc_save_rows_meta(d_meta, nullptr, nullptr, nullptr, nullptr, d_dc_idx, nullptr,
                      nullptr, nullptr, nullptr, nullptr, d_idx_L, nullptr,
                      R_rows, 0, 0, 0, 1, 0, 0, ID, 0, MT, false, st);
    copy_mapped_handoff_meta(d_handoff_dst, d_handoff_src, ID, 0, ID, d_meta, true, st);
    CHECK_CUDA(cudaStreamSynchronize(st));
    CHECK_CUDA(cudaMemcpy(h_out_dc.data(), d_dc_idx, R_rows * ID * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_out_ho.data(), d_handoff_dst, R_rows * ID * sizeof(float), cudaMemcpyDeviceToHost));

    for (int r = 0; r < active_S; ++r) {
        if (check_cond(std::memcmp(&h_out_dc[(meta.hbase + r) * ID], &h_idx[r * ID], ID * sizeof(float)) == 0,
                       "dc_save_rows_meta bit-identical at hbase"))
            return 1;
        if (check_cond(std::memcmp(&h_out_ho[(meta.hbase + r) * ID], &h_idx[r * ID], ID * sizeof(float)) == 0,
                       "copy_mapped_handoff_meta bit-identical at hbase"))
            return 1;
    }

    cudaFree(d_dc_idx); cudaFree(d_idx_L); cudaFree(d_handoff_src); cudaFree(d_handoff_dst);
    cudaFree(d_state_ref); cudaFree(d_conv_ref); cudaFree(d_state_meta); cudaFree(d_conv_meta);
    cudaFree(d_qkv); cudaFree(d_wc); cudaFree(d_h_ref); cudaFree(d_h_meta);
    cudaFree(d_gate); cudaFree(d_beta); cudaFree(d_z); cudaFree(d_wnm);
    cudaFree(d_y_ref); cudaFree(d_y_meta); cudaFree(d_meta); cudaFree(d_slot_gdn);
    // 5. Streamed QSA (kv_mode == 1) Q4_0 parity: kv_append_q4_meta -> kv_stream_resolve_meta -> qsa_decode_attn_batch_meta.
    {
        QsaShapes qs{};
        qs.n_head = strata::core::kCompiledGeometry.n_head;
        qs.n_head_kv = strata::core::kCompiledGeometry.n_head_kv;
        qs.head_dim = strata::core::kCompiledGeometry.head_dim;
        qs.page_size = 4;
        qs.idx_block = 4;
        qs.idx_n_head = 4;
        qs.idx_dim = 128;

        const int64_t n_slots_kv = 1024;
        const int64_t n_blocks = 1200;
        const int64_t cap_ids = 16;
        const int64_t q4_row_bytes = (int64_t) qs.n_head_kv * qs.page_size * (qs.head_dim / QK4_0) * (int64_t) sizeof(block_q4_0);
        const uint64_t vram_bytes = (uint64_t) n_slots_kv * (uint64_t) q4_row_bytes;
        const uint64_t host_bytes = (uint64_t) n_blocks * (uint64_t) q4_row_bytes;

        uint8_t *d_kq_meta = nullptr, *d_vq_meta = nullptr, *d_kq_ref = nullptr, *d_vq_ref = nullptr;
        uint8_t *h_uva_meta = nullptr, *d_uva_meta = nullptr, *h_uva_ref = nullptr, *d_uva_ref = nullptr;
        int32_t *d_pt_meta = nullptr, *d_sb_meta = nullptr, *d_ss_meta = nullptr, *d_sr_meta = nullptr;
        int32_t *d_ctl_meta = nullptr, *d_mb_meta = nullptr, *d_ms_meta = nullptr;
        int32_t *d_pt_ref = nullptr, *d_sb_ref = nullptr, *d_ss_ref = nullptr, *d_sr_ref = nullptr;
        int32_t *d_ctl_ref = nullptr, *d_mb_ref = nullptr, *d_ms_ref = nullptr;

        CHECK_CUDA(cudaMalloc(&d_kq_meta, vram_bytes));
        CHECK_CUDA(cudaMalloc(&d_vq_meta, vram_bytes));
        CHECK_CUDA(cudaMalloc(&d_kq_ref, vram_bytes));
        CHECK_CUDA(cudaMalloc(&d_vq_ref, vram_bytes));
        CHECK_CUDA(cudaHostAlloc(&h_uva_meta, 2 * host_bytes, cudaHostAllocMapped));
        CHECK_CUDA(cudaHostGetDevicePointer(&d_uva_meta, h_uva_meta, 0));
        CHECK_CUDA(cudaHostAlloc(&h_uva_ref, 2 * host_bytes, cudaHostAllocMapped));
        CHECK_CUDA(cudaHostGetDevicePointer(&d_uva_ref, h_uva_ref, 0));
        std::memset(h_uva_meta, 0, 2 * host_bytes);
        std::memset(h_uva_ref, 0, 2 * host_bytes);

        auto alloc_map = [&](KvStreamMap& mp, int32_t*& pt, int32_t*& sb, int32_t*& ss, int32_t*& sr,
                             int32_t*& ctl, int32_t*& mb, int32_t*& ms) {
            CHECK_CUDA(cudaMalloc(&pt, n_blocks * sizeof(int32_t)));
            CHECK_CUDA(cudaMalloc(&sb, n_slots_kv * sizeof(int32_t)));
            CHECK_CUDA(cudaMalloc(&ss, n_slots_kv * sizeof(int32_t)));
            CHECK_CUDA(cudaMalloc(&sr, n_slots_kv * sizeof(int32_t)));
            CHECK_CUDA(cudaMalloc(&ctl, kKvCtlInts * sizeof(int32_t)));
            CHECK_CUDA(cudaMalloc(&mb, n_slots_kv * sizeof(int32_t)));
            CHECK_CUDA(cudaMalloc(&ms, n_slots_kv * sizeof(int32_t)));
            mp = {pt, sb, ss, sr, ctl, mb, ms, n_blocks, n_slots_kv};
            kv_stream_reset(mp, st);
            return 0;
        };
        KvStreamMap map_meta{}, map_ref{};
        if (alloc_map(map_meta, d_pt_meta, d_sb_meta, d_ss_meta, d_sr_meta, d_ctl_meta, d_mb_meta, d_ms_meta) != 0) return 1;
        if (alloc_map(map_ref, d_pt_ref, d_sb_ref, d_ss_ref, d_sr_ref, d_ctl_ref, d_mb_ref, d_ms_ref) != 0) return 1;

        KvHostPools hp_meta{}, hp_ref{};
        hp_meta.k_q4 = d_uva_meta;
        hp_meta.v_q4 = d_uva_meta + host_bytes;
        hp_ref.k_q4 = d_uva_ref;
        hp_ref.v_q4 = d_uva_ref + host_bytes;

        QsaAttnPools ap_meta{}, ap_ref{};
        ap_meta.page_table = d_pt_meta; ap_meta.k_q4 = d_kq_meta; ap_meta.v_q4 = d_vq_meta;
        ap_ref.page_table = d_pt_ref;   ap_ref.k_q4 = d_kq_ref;   ap_ref.v_q4 = d_vq_ref;

        constexpr int kQsaS = 1;
        BatchStepMeta qmeta{};
        qmeta.active_S = 1; qmeta.cap_S = 1; qmeta.n_runs = 1;
        qmeta.row_slot[0] = 2; qmeta.run_slot[0] = 2; qmeta.run_first[0] = 0; qmeta.run_ntok[0] = 1;
        qmeta.row_is_run_head[0] = 1;
        BatchStepMeta* d_qmeta = nullptr;
        SlotQsaPtrs* d_slot_qsa = nullptr;
        CHECK_CUDA(cudaMalloc(&d_qmeta, sizeof(BatchStepMeta)));
        CHECK_CUDA(cudaMemcpy(d_qmeta, &qmeta, sizeof(BatchStepMeta), cudaMemcpyHostToDevice));
        std::vector<SlotQsaPtrs> h_sq(4);
        h_sq[2].attn_pools = ap_meta;
        h_sq[2].map = map_meta;
        h_sq[2].host = hp_meta;
        h_sq[2].kv_mode = 1;
        CHECK_CUDA(cudaMalloc(&d_slot_qsa, 4 * sizeof(SlotQsaPtrs)));
        CHECK_CUDA(cudaMemcpy(d_slot_qsa, h_sq.data(), 4 * sizeof(SlotQsaPtrs), cudaMemcpyHostToDevice));

        const int kv_floats = (int) (qs.n_head_kv * qs.head_dim);
        const int q_floats = (int) (qs.n_head * qs.head_dim);
        float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_scr = nullptr, *d_out_meta = nullptr, *d_out_ref = nullptr;
        int32_t *d_step = nullptr, *d_ids = nullptr;
        CHECK_CUDA(cudaMalloc(&d_q, q_floats * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_k, kv_floats * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_v, kv_floats * sizeof(float)));
        const int64_t scr_f = qsa_decode_attn_scratch_floats(cap_ids, qs);
        CHECK_CUDA(cudaMalloc(&d_scr, scr_f * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_out_meta, q_floats * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_out_ref, q_floats * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_step, kStepCount * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_ids, cap_ids * sizeof(int32_t)));

        std::vector<float> h_q(q_floats), h_k(kv_floats), h_v(kv_floats);
        for (int i = 0; i < q_floats; ++i) h_q[i] = 0.05f * ((i % 13) - 6);
        for (int i = 0; i < kv_floats; ++i) { h_k[i] = 0.1f * ((i % 7) - 3); h_v[i] = 0.1f * ((i % 11) - 5); }
        const int64_t test_pos = 4401;   // block 1100 >= n_slots_kv (must go via UVA host resolve)
        int32_t h_step[kStepCount] = {};
        h_step[kStepPos] = (int32_t) test_pos;
        h_step[kStepWidth] = 1;
        h_step[kStepNKv] = (int32_t) (test_pos + 1);
        std::vector<int32_t> h_ids(cap_ids, -1);
        h_ids[0] = (int32_t) test_pos;
        CHECK_CUDA(cudaMemcpy(d_q, h_q.data(), q_floats * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_k, h_k.data(), kv_floats * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_v, h_v.data(), kv_floats * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_step, h_step, kStepCount * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_ids, h_ids.data(), cap_ids * sizeof(int32_t), cudaMemcpyHostToDevice));

        kv_append_q4_steps(d_kq_ref, d_vq_ref, d_pt_ref, d_step, kStepCount, kQsaS, d_k, d_v, qs, st, &hp_ref);
        kv_stream_resolve(map_ref, ap_ref, hp_ref, kKvQ4, d_ids, d_step, 1, cap_ids, qs, st);
        qsa_decode_attn_batch(d_q, ap_ref, d_ids, d_step, cap_ids, qs, d_scr, d_out_ref, 1, st);

        kv_append_q4_meta(d_qmeta, d_slot_qsa, d_step, kStepCount, kQsaS, false, d_k, d_v, qs, st);
        kv_stream_resolve_meta(d_qmeta, d_slot_qsa, d_ids, d_step, 1, kKvQ4, cap_ids, qs, st);
        qsa_decode_attn_batch_meta(d_q, d_qmeta, d_slot_qsa, d_ids, d_step, cap_ids, kKvQ4, qs, d_scr, d_out_meta, 1, st);
        CHECK_CUDA(cudaStreamSynchronize(st));

        std::vector<float> out_m(q_floats), out_r(q_floats);
        CHECK_CUDA(cudaMemcpy(out_m.data(), d_out_meta, q_floats * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(out_r.data(), d_out_ref, q_floats * sizeof(float), cudaMemcpyDeviceToHost));
        if (check_cond(std::memcmp(out_m.data(), out_r.data(), q_floats * sizeof(float)) == 0,
                       "streamed kv_mode==1 meta path must be bit-identical to reference"))
            return 1;

        cudaFree(d_kq_meta); cudaFree(d_vq_meta); cudaFree(d_kq_ref); cudaFree(d_vq_ref);
        cudaFreeHost(h_uva_meta); cudaFreeHost(h_uva_ref);
        cudaFree(d_pt_meta); cudaFree(d_sb_meta); cudaFree(d_ss_meta); cudaFree(d_sr_meta);
        cudaFree(d_ctl_meta); cudaFree(d_mb_meta); cudaFree(d_ms_meta);
        cudaFree(d_pt_ref); cudaFree(d_sb_ref); cudaFree(d_ss_ref); cudaFree(d_sr_ref);
        cudaFree(d_ctl_ref); cudaFree(d_mb_ref); cudaFree(d_ms_ref);
        cudaFree(d_qmeta); cudaFree(d_slot_qsa);
        cudaFree(d_q); cudaFree(d_k); cudaFree(d_v); cudaFree(d_scr); cudaFree(d_out_meta); cudaFree(d_out_ref);
        cudaFree(d_step); cudaFree(d_ids);
    }

    // 6. Collapsed graph capture (slot 0) + replay (slot 1): kv_append_q4_meta must write slot 1 without touching slot 0.
    {
        QsaShapes qs{};
        qs.n_head = 8; qs.n_head_kv = 2; qs.head_dim = 256;
        qs.page_size = 4; qs.idx_block = 4; qs.idx_n_head = 4; qs.idx_dim = 128;
        const int n_blocks = 8;
        const size_t q4_row_bytes = (size_t) qs.n_head_kv * (size_t) qs.page_size * ((size_t) qs.head_dim / QK4_0) * sizeof(block_q4_0);
        const size_t pool_bytes = (size_t) n_blocks * q4_row_bytes;

        uint8_t *d_k0 = nullptr, *d_v0 = nullptr, *d_k1 = nullptr, *d_v1 = nullptr;
        int32_t *d_pt0 = nullptr, *d_pt1 = nullptr, *d_step = nullptr;
        float *d_k = nullptr, *d_v = nullptr;
        BatchStepMeta* d_qmeta = nullptr;
        SlotQsaPtrs* d_slot_qsa = nullptr;

        CHECK_CUDA(cudaMalloc(&d_k0, pool_bytes));
        CHECK_CUDA(cudaMalloc(&d_v0, pool_bytes));
        CHECK_CUDA(cudaMalloc(&d_k1, pool_bytes));
        CHECK_CUDA(cudaMalloc(&d_v1, pool_bytes));
        CHECK_CUDA(cudaMemset(d_k0, 0, pool_bytes));
        CHECK_CUDA(cudaMemset(d_v0, 0, pool_bytes));
        CHECK_CUDA(cudaMemset(d_k1, 0, pool_bytes));
        CHECK_CUDA(cudaMemset(d_v1, 0, pool_bytes));

        CHECK_CUDA(cudaMalloc(&d_pt0, n_blocks * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_pt1, n_blocks * sizeof(int32_t)));
        std::vector<int32_t> h_pt(n_blocks);
        for (int i = 0; i < n_blocks; ++i) h_pt[i] = i;
        CHECK_CUDA(cudaMemcpy(d_pt0, h_pt.data(), n_blocks * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_pt1, h_pt.data(), n_blocks * sizeof(int32_t), cudaMemcpyHostToDevice));

        const int kv_floats = (int) (qs.n_head_kv * qs.head_dim);
        std::vector<float> h_k(kv_floats, 1.25f), h_v(kv_floats, -0.75f);
        CHECK_CUDA(cudaMalloc(&d_k, kv_floats * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_v, kv_floats * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_k, h_k.data(), kv_floats * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_v, h_v.data(), kv_floats * sizeof(float), cudaMemcpyHostToDevice));

        int32_t h_step[kStepCount] = {};
        h_step[kStepPos] = 1;
        h_step[kStepWidth] = 1;
        h_step[kStepNKv] = 2;
        CHECK_CUDA(cudaMalloc(&d_step, kStepCount * sizeof(int32_t)));
        CHECK_CUDA(cudaMemcpy(d_step, h_step, kStepCount * sizeof(int32_t), cudaMemcpyHostToDevice));

        std::vector<SlotQsaPtrs> h_sq(2);
        h_sq[0].attn_pools.page_table = d_pt0; h_sq[0].attn_pools.k_q4 = d_k0; h_sq[0].attn_pools.v_q4 = d_v0; h_sq[0].kv_mode = 1;
        h_sq[1].attn_pools.page_table = d_pt1; h_sq[1].attn_pools.k_q4 = d_k1; h_sq[1].attn_pools.v_q4 = d_v1; h_sq[1].kv_mode = 1;
        CHECK_CUDA(cudaMalloc(&d_slot_qsa, 2 * sizeof(SlotQsaPtrs)));
        CHECK_CUDA(cudaMemcpy(d_slot_qsa, h_sq.data(), 2 * sizeof(SlotQsaPtrs), cudaMemcpyHostToDevice));

        BatchStepMeta qmeta{};
        qmeta.active_S = 1; qmeta.cap_S = 1; qmeta.n_runs = 1;
        qmeta.row_slot[0] = 0; qmeta.run_slot[0] = 0; qmeta.run_first[0] = 0; qmeta.run_ntok[0] = 1;
        qmeta.row_is_run_head[0] = 1;
        CHECK_CUDA(cudaMalloc(&d_qmeta, sizeof(BatchStepMeta)));
        CHECK_CUDA(cudaMemcpy(d_qmeta, &qmeta, sizeof(BatchStepMeta), cudaMemcpyHostToDevice));

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CHECK_CUDA(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
        kv_append_q4_meta(d_qmeta, d_slot_qsa, d_step, kStepCount, 1, false, d_k, d_v, qs, st);
        CHECK_CUDA(cudaStreamEndCapture(st, &graph));
        CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        // Replay with meta pointing to slot 1 (slot 0 must stay untouched).
        qmeta.row_slot[0] = 1; qmeta.run_slot[0] = 1;
        CHECK_CUDA(cudaMemcpy(d_qmeta, &qmeta, sizeof(BatchStepMeta), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaGraphLaunch(exec, st));
        CHECK_CUDA(cudaStreamSynchronize(st));

        std::vector<uint8_t> h_k0(pool_bytes), h_v0(pool_bytes), h_k1(pool_bytes), h_v1(pool_bytes);
        CHECK_CUDA(cudaMemcpy(h_k0.data(), d_k0, pool_bytes, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_v0.data(), d_v0, pool_bytes, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_k1.data(), d_k1, pool_bytes, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_v1.data(), d_v1, pool_bytes, cudaMemcpyDeviceToHost));

        auto any_nonzero = [](const std::vector<uint8_t>& buf) {
            for (uint8_t b : buf) if (b != 0) return true;
            return false;
        };
        if (check_cond(!any_nonzero(h_k0) && !any_nonzero(h_v0), "collapsed replay on slot 1 must not clobber slot 0 k_q4/v_q4"))
            return 1;
        if (check_cond(any_nonzero(h_k1) && any_nonzero(h_v1), "collapsed replay on slot 1 must write slot 1 k_q4/v_q4"))
            return 1;

        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
        cudaFree(d_k0); cudaFree(d_v0); cudaFree(d_k1); cudaFree(d_v1);
        cudaFree(d_pt0); cudaFree(d_pt1); cudaFree(d_step);
        cudaFree(d_k); cudaFree(d_v); cudaFree(d_qmeta); cudaFree(d_slot_qsa);
    }

    if (check_cond(strata::core::VerifierCollapseTestPeer::run_cuda_evict_check(st) == 0,
                   "evict_batch_graph must evict legacy_bkey commit_bm_ under STRATA_GRAPH_KEY_COLLAPSE=1"))
        return 1;

    cudaStreamDestroy(st);
    std::printf("PASS: graph_key_collapse_test\n");
    return 0;
}
