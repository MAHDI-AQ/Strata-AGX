#pragma once
// include/strata/agx/gdn_replay_ssm.hpp - CUDA-Graph-Capturable ReplaySSM Ring Buffer (L=16) for Gated DeltaNet.
//
// Based on "ReplaySSM: Cache SSM Inputs, Not State" (arXiv:2610.13778) adapted for Gated DeltaNet
// speculative decoding and multi-slot batched verification in Strata-AGX (opt-in STRATA_GDN_REPLAY_SSM=1, default=0).
//
// Core invariants:
//   1. Caches post-correction rank-1 update vectors u_j = beta_j * (v_j - g_j * S_{j-1}^T k_j)
//      (NEVER raw v_j), along with normalized k_j and log-decay gamma_j = gate_j <= 0.
//   2. True committed state at all times outside a running kernel:
//        S_committed = exp(Gamma_{h-1}) * S_0 + sum_{j=0}^{h-1} exp(Gamma_{h-1} - Gamma_j) * k_j u_j^T
//      where h = ring.head_len in [0, L).
//   3. Early flush one window ahead: inside Verify, when (h > 0 && h + 2 * T > L), the kernel folds
//      ONLY already-committed entries [0..h-1] into S_0 while S_0 is already in registers (zero extra
//      S_0 DRAM read!), writes S_0' = S_h, and sets head_len = pending_base = 0 before staging the
//      tentative speculative drafts at [pending_base, pending_base + T).
//   4. Speculative T-row verification solves the exact T x T unit lower-triangular system
//        (I + A) U = R,  W = (I + A)^{-1},  A[t,i] = beta_t * exp(Gamma_t - Gamma_i) * (k_t . k_i) (i < t)
//      strictly on-chip in SMEM/registers, writing tentative (k, u, gamma) into [pending_base, pending_base + T).
//   5. Speculative commit / rollback is a ZERO-COPY 4-byte GPU ring-pointer update:
//        ring.head_len = ring.pending_base + clamp(*n_keep_dev, 0, ring.pending_T)
//      requiring 0 bytes of [H, 128, 128] state read/write and 0 state copies on draft rejection.

#include "strata/kernels/verify_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::core {
struct SessionState;
}  // namespace strata::core

namespace strata::agx {

inline constexpr int kGdnReplayRingL = 16;
inline constexpr int kGdnReplayRingL8 = 8;
inline constexpr int kGdnReplayHeadDim = 128;
inline constexpr int kGdnReplayMaxT = 16;

// DeltaLog Split-4 (opt-in STRATA_GDN_DELTALOG_SPLIT4=1, default 0, STRICT FP32 GDN state):
//   - Shared-key HK<=16 layout (GQA 2:1 for HK=16, HV=32 -> 197,648 B / slot / GDN layer:
//     +31.7 MiB on 7-layer PP4 / 14-layer PP2 stage, +40.7 MiB max on 9-layer stage — all <= 42 MiB/GPU).
//   - Race-free 2-pass Split-4 verify:
//       Pass 1: dim3(h_v, 4, G), block dim3(32, 4) = 128T -> 128 CTAs at C1 (100% sm_89 SM fill),
//               strictly READ-ONLY on ring metadata/k/gamma, writes disjoint ring->u & unnormalized oc->y.
//       Pass 2: dim3(h_v, G), block 128T -> exact RMSNorm(128)*gamma*sigmoid(z) + optional Q8_1,
//               head==0 writes shared k[0..h_k-1], gamma[0..h_v-1], synchronized -80.0f flush_flag & metadata.
//   - Exact tightened early-flush predicate: (h > 0 && ((h + T > M) || (flush_flag != 0))).
inline constexpr int kGdnDeltaLogM = 8;
inline constexpr int kGdnDeltaLogMaxHK = 16;
inline constexpr int kGdnDeltaLogMaxHV = 32;
inline constexpr float kGdnDeltaLogUnderflowThresh = -80.0f;

#ifdef STRATA_WITH_LOOP
#define STRATA_AGX_LOOP_ACTIVE(flag) (flag)
#else
#define STRATA_AGX_LOOP_ACTIVE(flag) false
#endif

/// Returns configured ReplaySSM ring depth (0=off, 8=compact, 16=v1, 32=v2 when STRATA_GDN_REPLAY_SSM_L=32).
int gdn_replay_ssm_effective_l_agx() noexcept;

/// True when opt-in STRATA_GDN_DELTALOG_SPLIT4=1 (strictly FP32 Split-4 shared-key DeltaLog M=8, default 0).
bool gdn_deltalog_split4_enabled_agx() noexcept;

/// Refreshes cached STRATA_GDN_DELTALOG_SPLIT4 env flag (for unit tests toggling env vars).
void gdn_deltalog_split4_refresh_for_tests_agx() noexcept;

/// Per-(slot, GDN layer) shared-key DeltaLog ring buffer (M=8, HK<=16, HV<=32, strict IEEE FP32).
/// Size: 16 + 1,024 + 65,536 + 131,072 = 197,648 B (~193.0 KiB / slot / GDN layer).
struct alignas(16) GdnDeltaLogLayerL8 {
    int32_t head_len;     ///< Layer-wide committed entries in [0, M].
    int32_t pending_base; ///< Layer-wide staging base written by Pass 2 (0 if flushed, else old head_len).
    int32_t pending_T;    ///< Layer-wide tentative speculative window width in [1, M].
    int32_t flush_flag;   ///< Layer-wide synchronized -80.0f underflow early-flush flag (0 or 1).
    float gamma[kGdnDeltaLogMaxHV][kGdnDeltaLogM];
    float k[kGdnDeltaLogMaxHK][kGdnDeltaLogM][kGdnReplayHeadDim];
    float u[kGdnDeltaLogMaxHV][kGdnDeltaLogM][kGdnReplayHeadDim];
};

static_assert(sizeof(GdnDeltaLogLayerL8) % 16 == 0, "GdnDeltaLogLayerL8 must stay 16-byte aligned");
static_assert(sizeof(GdnDeltaLogLayerL8) == 197648u, "GdnDeltaLogLayerL8 exact VRAM footprint contract");

struct GdnDeltaLogGroupsL8 {
    float* state[strata::kernels::kGdnGroupsMax] = {};
    GdnDeltaLogLayerL8* ring[strata::kernels::kGdnGroupsMax] = {};
    const int32_t* keep[strata::kernels::kGdnGroupsMax] = {};
    int first[strata::kernels::kGdnGroupsMax] = {};
    int ntok[strata::kernels::kGdnGroupsMax] = {};
    int n = 0;
};
static_assert(sizeof(GdnDeltaLogGroupsL8) <= 3072, "GdnDeltaLogGroupsL8 must fit comfortably inside sm_86 4KB kernel arg limit");

/// Per-(layer, value_head) GPU-resident ring buffer for ReplaySSM.
/// All metadata lives in GPU memory so verify, early-flush, and zero-copy commit capture cleanly into CUDA Graphs.
struct alignas(16) GdnReplayRingHead {
    int32_t head_len;     ///< Number of committed entries in [0, L).
    int32_t pending_base; ///< Slot base written by the most recent verify pass (0 if flushed, else old head_len).
    int32_t pending_T;    ///< Number of tentative speculative rows staged at [pending_base, pending_base + pending_T).
    int32_t pad0;
    float gamma[kGdnReplayRingL];                         ///< Per-entry log-decay gate_j <= 0.
    float k[kGdnReplayRingL][kGdnReplayHeadDim];          ///< L2-normalized key vector k_j.
    float u[kGdnReplayRingL][kGdnReplayHeadDim];          ///< Post-correction update vector u_j = beta_j*(v_j - g_j*S_{j-1}^T k_j).
};

static_assert(sizeof(GdnReplayRingHead) % 16 == 0, "GdnReplayRingHead must stay 16-byte aligned");

/// Compact L=8 per-(layer, value_head) GPU-resident ring buffer (half VRAM of L=16: 8,240 B/head = +44 MiB on 7-layer PP4 stage).
struct alignas(16) GdnReplayRingHeadL8 {
    int32_t head_len;
    int32_t pending_base;
    int32_t pending_T;
    int32_t pad0;
    float gamma[kGdnReplayRingL8];
    float k[kGdnReplayRingL8][kGdnReplayHeadDim];
    float u[kGdnReplayRingL8][kGdnReplayHeadDim];
};

static_assert(sizeof(GdnReplayRingHeadL8) % 16 == 0, "GdnReplayRingHeadL8 must stay 16-byte aligned");

struct GdnReplayGroupsL8 {
    float* state[strata::kernels::kGdnGroupsMax] = {};
    GdnReplayRingHeadL8* ring[strata::kernels::kGdnGroupsMax] = {};
    const int32_t* keep[strata::kernels::kGdnGroupsMax] = {};
    int first[strata::kernels::kGdnGroupsMax] = {};
    int ntok[strata::kernels::kGdnGroupsMax] = {};
    int n = 0;
};
static_assert(sizeof(GdnReplayGroupsL8) <= 3072, "GdnReplayGroupsL8 must fit comfortably inside sm_86 4KB kernel arg limit");

/// Batched multi-slot descriptor for CUDA-Graph-capturable ReplaySSM verify & zero-copy commit.
struct GdnReplayGroups {
    float* state[strata::kernels::kGdnGroupsMax] = {};
    GdnReplayRingHead* ring[strata::kernels::kGdnGroupsMax] = {};
    const int32_t* keep[strata::kernels::kGdnGroupsMax] = {};
    int first[strata::kernels::kGdnGroupsMax] = {};
    int ntok[strata::kernels::kGdnGroupsMax] = {};
    int n = 0;
};
static_assert(sizeof(GdnReplayGroups) <= 3072, "GdnReplayGroups must fit comfortably inside sm_86 4KB kernel arg limit");

namespace cuda {

/// Single-slot ReplaySSM verify (and optional self_commit when T==1 or keep_all).
/// Reads S_0 once; flushes committed [0..h-1] one window early when (h > 0 && h + 2*T > L);
/// solves T x T triangular system W = (I + A)^{-1} on-chip; stages tentative [base, base+T);
/// computes fused RMSNorm + sigmoid(z) output `y` (and optional Q8_1 `xq_out`).
bool gdn_replay_ssm_verify_single(float* state, GdnReplayRingHead* ring,
                                  const float* hbuf, int C,
                                  const float* gate, const float* beta,
                                  const float* z, const float* gamma, float eps,
                                  float* y, int h_k, int h_v, int T,
                                  bool self_commit, void* xq_out, void* stream) noexcept;

/// Multi-slot batched ReplaySSM verify (supports mixed ntok in [1, 16] per slot in one launch).
bool gdn_replay_ssm_verify_groups(const GdnReplayGroups& grp,
                                  const float* hbuf, int C,
                                  const float* gate, const float* beta,
                                  const float* z, const float* gamma, float eps,
                                  float* y, int h_k, int h_v,
                                  bool self_commit, void* xq_out, void* stream) noexcept;

/// Zero-copy GPU ring-pointer commit across `n_layers` consecutive GDN layers in ONE launch.
/// Reads `*n_keep_dev` on GPU and sets `ring->head_len = ring->pending_base + clamp(*n_keep_dev, 0, ring->pending_T)`.
/// ZERO reads/writes of [H, 128, 128] state; ZERO copy/restore on rejected speculative drafts.
bool gdn_replay_ssm_commit_layers(GdnReplayRingHead* ring_base, int h_v, int n_layers,
                                  const int32_t* n_keep_dev, void* stream) noexcept;

/// Zero-copy GPU ring-pointer commit for a multi-slot batch across `n_layers` GDN layers in ONE launch.
bool gdn_replay_ssm_commit_groups(const GdnReplayGroups& grp, int h_v, int n_layers,
                                  void* stream) noexcept;

/// Exact FP32 materialization of any committed [0..head_len-1] ring entries into S_0, resetting head_len = 0.
bool gdn_replay_ssm_flush_layer(float* state, GdnReplayRingHead* ring, int h_v, void* stream) noexcept;

bool gdn_replay_ssm_verify_single_l8(float* state, GdnReplayRingHeadL8* ring,
                                     const float* hbuf, int C,
                                     const float* gate, const float* beta,
                                     const float* z, const float* gamma, float eps,
                                     float* y, int h_k, int h_v, int T,
                                     bool self_commit, void* xq_out, void* stream) noexcept;

bool gdn_replay_ssm_verify_groups_l8(const GdnReplayGroupsL8& grp,
                                     const float* hbuf, int C,
                                     const float* gate, const float* beta,
                                     const float* z, const float* gamma, float eps,
                                     float* y, int h_k, int h_v,
                                     bool self_commit, void* xq_out, void* stream) noexcept;

bool gdn_replay_ssm_commit_layers_l8(GdnReplayRingHeadL8* ring_base, int h_v, int n_layers,
                                     const int32_t* n_keep_dev, void* stream) noexcept;

bool gdn_replay_ssm_commit_groups_l8(const GdnReplayGroupsL8& grp, int h_v, int n_layers,
                                     void* stream) noexcept;

bool gdn_replay_ssm_flush_layer_l8(float* state, GdnReplayRingHeadL8* ring, int h_v, void* stream) noexcept;

bool gdn_replay_ssm_flush_layers_l8(float* state_base, int64_t state_stride,
                                    GdnReplayRingHeadL8* ring_base, int h_v, int n_layers,
                                    void* stream) noexcept;

/// Exact FP32 materialization across `n_layers` consecutive GDN layers in ONE launch.
bool gdn_replay_ssm_flush_layers(float* state_base, int64_t state_stride,
                                 GdnReplayRingHead* ring_base, int h_v, int n_layers,
                                 void* stream) noexcept;

/// DeltaLog Split-4 (M=8, HK<=16, HV<=32, strict FP32) race-free 2-pass verify, 4-byte commit & streaming flush.
bool gdn_deltalog_split4_verify_single(float* state, GdnDeltaLogLayerL8* ring,
                                       const float* hbuf, int C,
                                       const float* gate, const float* beta,
                                       const float* z, const float* gamma, float eps,
                                       float* y, int h_k, int h_v, int T,
                                       bool self_commit, void* xq_out, void* stream) noexcept;

bool gdn_deltalog_split4_verify_groups(const GdnDeltaLogGroupsL8& grp,
                                       const float* hbuf, int C,
                                       const float* gate, const float* beta,
                                       const float* z, const float* gamma, float eps,
                                       float* y, int h_k, int h_v,
                                       bool self_commit, void* xq_out, void* stream) noexcept;

bool gdn_deltalog_split4_commit_layers(GdnDeltaLogLayerL8* ring_base, int n_layers,
                                       const int32_t* n_keep_dev, void* stream) noexcept;

bool gdn_deltalog_split4_commit_groups(const GdnDeltaLogGroupsL8& grp, int n_layers,
                                       void* stream) noexcept;

bool gdn_deltalog_split4_flush_layer(float* state, GdnDeltaLogLayerL8* ring,
                                     int h_k, int h_v, void* stream) noexcept;

bool gdn_deltalog_split4_flush_layers(float* state_base, int64_t state_stride,
                                      GdnDeltaLogLayerL8* ring_base, int h_k, int h_v, int n_layers,
                                      void* stream) noexcept;

}  // namespace cuda

// =================================================================================================
// Sidecar Pool & Thin Upstream Hooks (verify.cpp / session.cpp)
// =================================================================================================

/// Single-slot verify/commit agreement guard: requires !always_publish, single-group solo window
/// (`!split_ && G == 1 && tb == 0 && !tree_rec_`), and `max_t <= effective_ring_l` (`<= 8` for DeltaLog).
bool gdn_solo_sidecar_allowed_agx(bool always_publish, int max_t, bool single_group_ok) noexcept;

/// Batched verify/commit agreement guard matching verify.cpp `g_batch_gdn_groups` & `nv8211_batch_wide()`.
bool gdn_batch_gdn_groups_allowed_agx(int S, int n_runs) noexcept;

/// Single-slot verify hook in verify.cpp (opt-in STRATA_GDN_REPLAY_SSM=1, default 0).
/// Returns true if ReplaySSM handled the call, false to fall back cleanly to upstream.
bool verifier_try_gdn_replay_ssm_verify_single_agx(
    const strata::core::SessionState& ss, int64_t gdn_ordinal, uint64_t gdn_floats,
    const float* hbuf, int C, const float* gate, const float* beta,
    const float* z, const float* gamma, float eps, float* y,
    int h_k, int h_v, int te, bool self_commit, int tb, void* xq_out,
    int device, void* stream, bool commit_batch_eff = true, int max_t = 0) noexcept;

/// Batched multi-slot verify hook in verify.cpp (opt-in STRATA_GDN_REPLAY_SSM=1, default 0).
bool verifier_try_gdn_replay_ssm_verify_groups_agx(
    const strata::kernels::GdnGroups& gg, int64_t gdn_ordinal, uint64_t gdn_floats,
    const float* hbuf, int C, const float* gate, const float* beta,
    const float* z, const float* gamma, float eps, float* y,
    int h_k, int h_v, bool keep_rows, int tb, void* xq_out,
    int device, void* stream, bool any_gdn_defer = false) noexcept;

/// Single-slot commit hook in verify.cpp: commits conv_hist via gdn_conv_commit_layers +
/// zero-copy GPU ring-pointer update across all `n_gdn` layers in ONE launch.
bool verifier_try_gdn_replay_ssm_commit_layers_agx(
    const strata::core::SessionState& ss, int64_t gdn_ord_start, uint64_t gdn_floats,
    uint64_t conv_off, const float* qkv_base, int64_t qkv_stride, int C,
    int h_v, int n_gdn, const int32_t* n_keep_dev, void* stream,
    int max_t = 0, int h_k = 0) noexcept;

/// Batched multi-slot commit hook in verify.cpp (works on any stage [lb, le) regardless of STRATA_AD102_GDN_COMMIT).
bool verifier_try_gdn_replay_ssm_commit_batch_agx(
    const std::vector<strata::core::SessionState*>& slots, const int* rows, int S_rows,
    const int32_t* commitb, int64_t CB, int64_t gdn_ord_start, int n_gdn,
    uint64_t gdn_floats, uint64_t conv_off, const float* qkv_base, int64_t qkv_layer_stride,
    int C, int h_v, void* stream) noexcept;

/// Resolve per-stage DeltaLog Split-4 ring base pointer for `commit_mega_agx.cu` Range C 4-byte commit.
/// Returns nullptr (fail closed) unless DeltaLog Split-4 is active and every layer [gdn_ord_start, +n_gdn) is bound.
void* verifier_resolve_gdn_deltalog_ring_base_agx(
    const strata::core::SessionState& ss, int64_t gdn_ord_start, int n_gdn,
    int h_k, int h_v, void* stream = nullptr) noexcept;

/// Ensure DeltaLog Split-4 ring is allocated (strictly outside CUDA graph capture) and return stage ring base.
void* verifier_ensure_gdn_deltalog_ring_base_agx(
    const strata::core::SessionState& ss, int64_t gdn_ord_start, int n_gdn,
    uint64_t gdn_floats, int h_k, int h_v, int device, void* stream) noexcept;

/// Session lifecycle hooks (called from session.cpp flush/reset/release; no-op when inactive).
void session_flush_gdn_replay_ssm_layer_agx(float* gdn_state_base, int64_t local_layer, void* stream) noexcept;
void session_flush_gdn_replay_ssm_all_agx(float* gdn_state_base, void* stream) noexcept;
void session_flush_gdn_replay_ssm_all_force_agx(float* gdn_state_base, void* stream) noexcept;
void session_reset_gdn_replay_ssm_agx(float* gdn_state_base, void* stream, int64_t gdn_alloc = 0) noexcept;
void session_reset_gdn_deltalog_noalloc_agx(float* gdn_state_base, void* stream) noexcept;
int session_prepare_deltalog_for_snapshot_agx(const strata::core::SessionState* from,
                                              const strata::core::SessionState* to,
                                              void* nonblocking_stream) noexcept;
void session_release_gdn_replay_ssm_agx(float* gdn_state_base) noexcept;

// =================================================================================================
// Header-Only CPU Reference Models (Exact FP64 Oracle & Exact FP32 ReplaySSM Algorithm)
// Used by offline CPU parity tests to prove machine-precision equivalence without GPU hardware.
// =================================================================================================

namespace gdn_replay_ref {

struct CpuRingHead {
    int32_t head_len = 0;
    int32_t pending_base = 0;
    int32_t pending_T = 0;
    float gamma[kGdnReplayRingL] = {};
    float k[kGdnReplayRingL][kGdnReplayHeadDim] = {};
    float u[kGdnReplayRingL][kGdnReplayHeadDim] = {};
};

/// Exact FP64 step-by-step Gated DeltaNet oracle (1 value head, S=128).
/// State layout: S_mat[row * S + col] (row-major [S, S] per head).
inline void gdn_step_fp64_oracle(
    double* S_mat,
    const double* q, const double* k, const double* v,
    double gate_log, double beta_val,
    const double* z, const double* norm_gamma, double eps,
    double* y_out, int S = kGdnReplayHeadDim) noexcept {
    const double g = std::exp(gate_log);
    const double inv_sqrt_s = 1.0 / std::sqrt(static_cast<double>(S));
    std::vector<double> oc(static_cast<size_t>(S), 0.0);
    double ss = 0.0;
    for (int col = 0; col < S; ++col) {
        double kv = 0.0;
        for (int r = 0; r < S; ++r) kv += S_mat[r * S + col] * k[r];
        const double u = (v[col] - g * kv) * beta_val;
        double o = 0.0;
        for (int r = 0; r < S; ++r) {
            const double sn = g * S_mat[r * S + col] + k[r] * u;
            S_mat[r * S + col] = sn;
            o += sn * q[r];
        }
        oc[static_cast<size_t>(col)] = o * inv_sqrt_s;
        ss += oc[static_cast<size_t>(col)] * oc[static_cast<size_t>(col)];
    }
    const double scale = 1.0 / std::sqrt(ss / static_cast<double>(S) + eps);
    for (int col = 0; col < S; ++col) {
        const double sig_z = 1.0 / (1.0 + std::exp(-z[col]));
        y_out[col] = oc[static_cast<size_t>(col)] * scale * norm_gamma[col] * sig_z;
    }
}

/// Exact CPU mirror of our GPU ReplaySSM Verify kernel (1 value head, FP32, L=16, T <= 16).
/// Returns true if an early ring flush (h > 0 && h + 2*T > L) occurred during this verify call.
inline bool replay_ssm_verify_fp32_cpu(
    float* S_mat, CpuRingHead& ring,
    const float* q_win, const float* k_win, const float* v_win,
    const float* gate_win, const float* beta_win,
    const float* z_win, const float* norm_gamma, float eps,
    float* y_win, int T, bool self_commit, int S = kGdnReplayHeadDim) noexcept {
    int h = ring.head_len;
    bool flushed = false;

    // 1. Early flush one window ahead: h > 0 && h + 2*T > L -> fold committed [0..h-1] into S_0.
    if (h > 0 && h + 2 * T > kGdnReplayRingL) {
        float cum_h[kGdnReplayRingL];
        float acc = 0.0f;
        for (int j = 0; j < h; ++j) {
            acc += ring.gamma[j];
            cum_h[j] = acc;
        }
        const float g_end = cum_h[h - 1];
        const float exp_end = std::exp(g_end);
        float suf[kGdnReplayRingL];
        for (int j = 0; j < h; ++j) suf[j] = std::exp(g_end - cum_h[j]);
        for (int r = 0; r < S; ++r) {
            for (int col = 0; col < S; ++col) {
                float s = exp_end * S_mat[r * S + col];
                for (int j = 0; j < h; ++j) {
                    s = std::fma(suf[j] * ring.k[j][r], ring.u[j][col], s);
                }
                S_mat[r * S + col] = s;
            }
        }
        ring.head_len = 0;
        h = 0;
        flushed = true;
    }
    ring.pending_base = h;
    ring.pending_T = T;

    // 2. Ring history cumulative decays (for remaining committed entries 0..h-1).
    float exp_h_end = 1.0f;
    float suf_h[kGdnReplayRingL] = {};
    if (h > 0) {
        float cum_h[kGdnReplayRingL];
        float acc = 0.0f;
        for (int j = 0; j < h; ++j) {
            acc += ring.gamma[j];
            cum_h[j] = acc;
        }
        const float g_end = cum_h[h - 1];
        exp_h_end = std::exp(g_end);
        for (int j = 0; j < h; ++j) suf_h[j] = std::exp(g_end - cum_h[j]);
    }

    // 3. Window cumulative log-decay, Gram matrices, strictly-lower A, triangular inverse W = (I+A)^{-1}, and P.
    float cum_w[kGdnReplayMaxT] = {};
    {
        float acc = 0.0f;
        for (int t = 0; t < T; ++t) {
            acc += gate_win[t];
            cum_w[t] = acc;
        }
    }
    float A[kGdnReplayMaxT][kGdnReplayMaxT] = {};
    float W[kGdnReplayMaxT][kGdnReplayMaxT] = {};
    float P[kGdnReplayMaxT][kGdnReplayMaxT] = {};
    float Khk[kGdnReplayMaxT][kGdnReplayRingL] = {};
    float Qhk[kGdnReplayMaxT][kGdnReplayRingL] = {};

    for (int t = 0; t < T; ++t) {
        const float* kt = k_win + t * S;
        const float* qt = q_win + t * S;
        for (int j = 0; j < h; ++j) {
            float dk = 0.0f, dq = 0.0f;
            for (int r = 0; r < S; ++r) {
                dk = std::fma(kt[r], ring.k[j][r], dk);
                dq = std::fma(qt[r], ring.k[j][r], dq);
            }
            Khk[t][j] = suf_h[j] * dk;
            Qhk[t][j] = suf_h[j] * dq;
        }
        for (int i = 0; i <= t; ++i) {
            const float* ki = k_win + i * S;
            float dq = 0.0f;
            for (int r = 0; r < S; ++r) dq = std::fma(qt[r], ki[r], dq);
            const float dec = std::exp(cum_w[t] - cum_w[i]);
            P[t][i] = dec * dq;
            if (i < t) {
                float dk = 0.0f;
                for (int r = 0; r < S; ++r) dk = std::fma(kt[r], ki[r], dk);
                A[t][i] = beta_win[t] * dec * dk;
            }
        }
    }
    // Forward substitution: column i of W = (I + A)^{-1}
    for (int i = 0; i < T; ++i) {
        W[i][i] = 1.0f;
        for (int t = i + 1; t < T; ++t) {
            float acc = 0.0f;
            for (int m = i; m < t; ++m) acc = std::fma(-A[t][m], W[m][i], acc);
            W[t][i] = acc;
        }
    }

    // 4. Single-pass state projections S_0^T k_t and S_0^T q_t + ring history -> RHS r_t and inter-output oq_t.
    std::vector<float> r_mat(static_cast<size_t>(T * S), 0.0f);
    std::vector<float> oq_mat(static_cast<size_t>(T * S), 0.0f);
    for (int t = 0; t < T; ++t) {
        const float* kt = k_win + t * S;
        const float* qt = q_win + t * S;
        const float* vt = v_win + t * S;
        const float ew = std::exp(cum_w[t]);
        const float bt = beta_win[t];
        for (int col = 0; col < S; ++col) {
            float sk0 = 0.0f, sq0 = 0.0f;
            for (int r = 0; r < S; ++r) {
                const float sr = S_mat[r * S + col];
                sk0 = std::fma(sr, kt[r], sk0);
                sq0 = std::fma(sr, qt[r], sq0);
            }
            float sk = exp_h_end * sk0;
            float sq = exp_h_end * sq0;
            for (int j = 0; j < h; ++j) {
                sk = std::fma(Khk[t][j], ring.u[j][col], sk);
                sq = std::fma(Qhk[t][j], ring.u[j][col], sq);
            }
            r_mat[t * S + col] = bt * std::fma(-ew, sk, vt[col]);
            oq_mat[t * S + col] = ew * sq;
        }
    }

    // 5. Solve U = W * R in-place (t = T-1 down to 0), stage tentative ring entries [h, h+T), compute output + norm.
    for (int t = T - 1; t >= 0; --t) {
        const int dst = h + t;
        ring.gamma[dst] = gate_win[t];
        for (int col = 0; col < S; ++col) {
            float ut = r_mat[t * S + col];
            for (int i = 0; i < t; ++i) ut = std::fma(W[t][i], r_mat[i * S + col], ut);
            r_mat[t * S + col] = ut;
            ring.u[dst][col] = ut;
            ring.k[dst][col] = k_win[t * S + col];
        }
    }

    const float inv_sqrt_s = 1.0f / std::sqrt(static_cast<float>(S));
    for (int t = 0; t < T; ++t) {
        std::vector<float> oc(static_cast<size_t>(S), 0.0f);
        float ss = 0.0f;
        for (int col = 0; col < S; ++col) {
            float o = oq_mat[t * S + col];
            for (int i = 0; i <= t; ++i) o = std::fma(P[t][i], r_mat[i * S + col], o);
            oc[static_cast<size_t>(col)] = o * inv_sqrt_s;
            ss += oc[static_cast<size_t>(col)] * oc[static_cast<size_t>(col)];
        }
        const float scale = 1.0f / std::sqrt(ss / static_cast<float>(S) + eps);
        const float* zt = z_win + t * S;
        float* yt = y_win + t * S;
        for (int col = 0; col < S; ++col) {
            const float sig_z = 1.0f / (1.0f + std::exp(-zt[col]));
            yt[col] = oc[static_cast<size_t>(col)] * scale * norm_gamma[col] * sig_z;
        }
    }

    if (self_commit) ring.head_len = h + T;
    return flushed;
}

/// Zero-copy commit / speculative rollback (4-byte pointer update only).
inline void replay_ssm_commit_cpu(CpuRingHead& ring, int n_keep) noexcept {
    const int k = std::max(0, std::min(n_keep, ring.pending_T));
    ring.head_len = ring.pending_base + k;
}

/// Exact flush of committed [0..head_len-1] into S_mat.
inline void replay_ssm_flush_cpu(float* S_mat, CpuRingHead& ring, int S = kGdnReplayHeadDim) noexcept {
    const int h = ring.head_len;
    if (h <= 0) return;
    float cum_h[kGdnReplayRingL];
    float acc = 0.0f;
    for (int j = 0; j < h; ++j) {
        acc += ring.gamma[j];
        cum_h[j] = acc;
    }
    const float g_end = cum_h[h - 1];
    const float exp_end = std::exp(g_end);
    float suf[kGdnReplayRingL];
    for (int j = 0; j < h; ++j) suf[j] = std::exp(g_end - cum_h[j]);
    for (int r = 0; r < S; ++r) {
        for (int col = 0; col < S; ++col) {
            float s = exp_end * S_mat[r * S + col];
            for (int j = 0; j < h; ++j) {
                s = std::fma(suf[j] * ring.k[j][r], ring.u[j][col], s);
            }
            S_mat[r * S + col] = s;
        }
    }
    ring.head_len = 0;
    ring.pending_base = 0;
    ring.pending_T = 0;
}

}  // namespace gdn_replay_ref

// =================================================================================================
// Header-Only CPU Reference Model for K-S47 DeltaLog Split-4 (2-Pass, Shared HK<=16, M=8, FP32)
// Mirrors gdn_deltalog_split4_verify_p1/p2_kernel, 4-byte commit, and streaming flush exactly.
// =================================================================================================

namespace gdn_deltalog_ref {

struct CpuDeltaLogLayer {
    int32_t head_len = 0;
    int32_t pending_base = 0;
    int32_t pending_T = 0;
    int32_t flush_flag = 0;
    float gamma[kGdnDeltaLogMaxHV][kGdnDeltaLogM] = {};
    float k[kGdnDeltaLogMaxHK][kGdnDeltaLogM][kGdnReplayHeadDim] = {};
    float u[kGdnDeltaLogMaxHV][kGdnDeltaLogM][kGdnReplayHeadDim] = {};
};

inline int gqa_qh(int head, int h_k, int h_v) noexcept {
    // Matches STRATA_GDN_QH default (cyclic head % h_k unless grouped).
#if defined(STRATA_GDN_PAIR_GROUPED)
    return (h_v > 0 && h_k > 0) ? (head / (h_v / h_k)) : 0;
#else
    (void) h_v;
    return (h_k > 0) ? (head % h_k) : 0;
#endif
}

/// Exact 2-pass Split-4 CPU mirror over all `h_v` value heads and `h_k` shared key heads.
/// State layout: S_layer[(r * h_v + head) * S + col] (matches GPU SessionState::gdn_state layout!).
/// Input layouts:
///   hbuf[t * C + qh*S + r] = q, hbuf[t * C + qk + qh*S + r] = k, hbuf[t * C + 2*qk + head*S + col] = v
///   gate[t * h_v + head], beta[t * h_v + head], z[t * h_v * S + head * S + col], y[t * h_v * S + head * S + col].
/// Returns true if an early flush (h > 0 && (h + T > M || flush_flag != 0)) occurred during Pass 1.
inline bool deltalog_split4_verify_fp32_cpu(
    float* S_layer, CpuDeltaLogLayer& ring,
    const float* hbuf, int C,
    const float* gate, const float* beta,
    const float* z, const float* norm_gamma, float eps,
    float* y, int h_k, int h_v, int T, bool self_commit,
    int S = kGdnReplayHeadDim) noexcept {
    const int qk = S * h_k;
    const int value_dim = S * h_v;
    int raw_h = ring.head_len;
    if (raw_h < 0) raw_h = 0;
    if (raw_h > kGdnDeltaLogM) raw_h = kGdnDeltaLogM;
    const bool do_flush = (raw_h > 0) && ((raw_h + T > kGdnDeltaLogM) || (ring.flush_flag != 0));
    const int eff_h = do_flush ? 0 : raw_h;
    const float inv_sqrt_s = 1.0f / std::sqrt(static_cast<float>(S));

    // ---- PASS 1: 4 column slices per head, strictly READ-ONLY on ring metadata/k/gamma ----
    for (int head = 0; head < h_v; ++head) {
        const int qh = gqa_qh(head, h_k, h_v);
        float hist_suf[kGdnDeltaLogM] = {};
        float exp_h_end = 1.0f;
        if (raw_h > 0) {
            float cum = 0.0f;
            for (int j = 0; j < raw_h; ++j) {
                cum += ring.gamma[head][j];
                hist_suf[j] = cum;
            }
            const float g_end = hist_suf[raw_h - 1];
            exp_h_end = std::exp(g_end);
            for (int j = 0; j < raw_h; ++j) hist_suf[j] = std::exp(g_end - hist_suf[j]);
        }
        float win_g[kGdnDeltaLogM] = {};
        float win_b[kGdnDeltaLogM] = {};
        float win_cum[kGdnDeltaLogM] = {};
        {
            float wcum = 0.0f;
            for (int t = 0; t < T; ++t) {
                win_g[t] = gate[t * h_v + head];
                win_b[t] = beta[t * h_v + head];
                wcum += win_g[t];
                win_cum[t] = wcum;
            }
        }
        if (do_flush) {
            for (int cs = 0; cs < 4; ++cs) {
                for (int lcol = 0; lcol < 32; ++lcol) {
                    const int col = cs * 32 + lcol;
                    for (int r = 0; r < S; ++r) {
                        const size_t idx = (static_cast<size_t>(r) * h_v + head) * S + col;
                        float sv = S_layer[idx] * exp_h_end;
                        for (int j = 0; j < raw_h; ++j) {
                            sv = std::fma(ring.k[qh][j][r], hist_suf[j] * ring.u[head][j][col], sv);
                        }
                        S_layer[idx] = sv;
                    }
                }
            }
        }

        float A[kGdnDeltaLogM][kGdnDeltaLogM] = {};
        float W[kGdnDeltaLogM][kGdnDeltaLogM] = {};
        float P[kGdnDeltaLogM][kGdnDeltaLogM] = {};
        float Khk[kGdnDeltaLogM][kGdnDeltaLogM] = {};
        float Qhk[kGdnDeltaLogM][kGdnDeltaLogM] = {};
        for (int t = 0; t < T; ++t) {
            const float* qt = hbuf + static_cast<size_t>(t) * C + qh * S;
            const float* kt = hbuf + static_cast<size_t>(t) * C + qk + qh * S;
            for (int j = 0; j < eff_h; ++j) {
                float dk = 0.0f, dq = 0.0f;
                for (int r = 0; r < S; ++r) {
                    dk = std::fma(kt[r], ring.k[qh][j][r], dk);
                    dq = std::fma(qt[r], ring.k[qh][j][r], dq);
                }
                Khk[t][j] = hist_suf[j] * dk;
                Qhk[t][j] = hist_suf[j] * dq;
            }
            for (int i = 0; i <= t; ++i) {
                const float* ki = hbuf + static_cast<size_t>(i) * C + qk + qh * S;
                float dq = 0.0f, dk = 0.0f;
                for (int r = 0; r < S; ++r) {
                    dq = std::fma(qt[r], ki[r], dq);
                    if (i < t) dk = std::fma(kt[r], ki[r], dk);
                }
                const float dec = std::exp(win_cum[t] - win_cum[i]);
                P[t][i] = dec * dq;
                if (i < t) A[t][i] = win_b[t] * dec * dk;
            }
        }
        for (int i = 0; i < T; ++i) {
            W[i][i] = 1.0f;
            for (int t = i + 1; t < T; ++t) {
                float acc = 0.0f;
                for (int m = i; m < t; ++m) acc = std::fma(-A[t][m], W[m][i], acc);
                W[t][i] = acc;
            }
        }

        const float eff_exp_h = do_flush ? 1.0f : exp_h_end;
        for (int cs = 0; cs < 4; ++cs) {
            for (int lcol = 0; lcol < 32; ++lcol) {
                const int col = cs * 32 + lcol;
                float r_col[kGdnDeltaLogM] = {};
                float oq_col[kGdnDeltaLogM] = {};
                for (int t = 0; t < T; ++t) {
                    const float* qt = hbuf + static_cast<size_t>(t) * C + qh * S;
                    const float* kt = hbuf + static_cast<size_t>(t) * C + qk + qh * S;
                    float sk0 = 0.0f, sq0 = 0.0f;
                    for (int r = 0; r < S; ++r) {
                        const float sr = S_layer[(static_cast<size_t>(r) * h_v + head) * S + col];
                        sk0 = std::fma(sr, kt[r], sk0);
                        sq0 = std::fma(sr, qt[r], sq0);
                    }
                    float sk = eff_exp_h * sk0;
                    float sq = eff_exp_h * sq0;
                    for (int j = 0; j < eff_h; ++j) {
                        const float uj = ring.u[head][j][col];
                        sk = std::fma(Khk[t][j], uj, sk);
                        sq = std::fma(Qhk[t][j], uj, sq);
                    }
                    const float ew = std::exp(win_cum[t]);
                    const float vt = hbuf[static_cast<size_t>(t) * C + 2 * qk + head * S + col];
                    r_col[t] = win_b[t] * std::fma(-ew, sk, vt);
                    oq_col[t] = ew * sq;
                }
                for (int t = T - 1; t >= 0; --t) {
                    float ut = r_col[t];
                    for (int i = 0; i < t; ++i) ut = std::fma(W[t][i], r_col[i], ut);
                    r_col[t] = ut;
                    ring.u[head][eff_h + t][col] = ut;
                }
                for (int t = 0; t < T; ++t) {
                    float o = oq_col[t];
                    for (int i = 0; i <= t; ++i) o = std::fma(P[t][i], r_col[i], o);
                    y[static_cast<size_t>(t) * value_dim + head * S + col] = o * inv_sqrt_s;
                }
            }
        }
    }

    // ---- PASS 2: Exact RMSNorm(128) + shared k[0..h_k-1] + gamma + synchronized -80.0f flush_flag ----
    for (int head = 0; head < h_v; ++head) {
        for (int t = 0; t < T; ++t) {
            float ss = 0.0f;
            const size_t base_idx = static_cast<size_t>(t) * value_dim + head * S;
            for (int col = 0; col < S; ++col) {
                const float oc = y[base_idx + col];
                ss += oc * oc;
            }
            const float scale = 1.0f / std::sqrt(ss / static_cast<float>(S) + eps);
            for (int col = 0; col < S; ++col) {
                const float oc = y[base_idx + col];
                const float zz = z[base_idx + col];
                y[base_idx + col] = oc * scale * norm_gamma[col] * (1.0f / (1.0f + std::exp(-zz)));
            }
        }
    }
    for (int t = 0; t < T; ++t) {
        const float* ht = hbuf + static_cast<size_t>(t) * C + qk;
        for (int qh = 0; qh < h_k; ++qh) {
            for (int r = 0; r < S; ++r) ring.k[qh][eff_h + t][r] = ht[qh * S + r];
        }
    }
    bool any_underflow = false;
    for (int head = 0; head < h_v; ++head) {
        float g_sum = 0.0f;
        for (int j = 0; j < eff_h; ++j) g_sum += ring.gamma[head][j];
        for (int t = 0; t < T; ++t) {
            const float gt = gate[t * h_v + head];
            ring.gamma[head][eff_h + t] = gt;
            g_sum += gt;
        }
        if (g_sum <= kGdnDeltaLogUnderflowThresh) any_underflow = true;
    }
    ring.pending_base = eff_h;
    ring.pending_T = T;
    ring.flush_flag = any_underflow ? 1 : 0;
    if (self_commit) {
        ring.head_len = eff_h + T;
    } else if (do_flush) {
        ring.head_len = 0;
    }
    return do_flush;
}

inline void deltalog_split4_commit_cpu(CpuDeltaLogLayer& ring, int n_keep) noexcept {
    const int k = std::max(0, std::min(n_keep, ring.pending_T));
    ring.head_len = std::min(ring.pending_base + k, kGdnDeltaLogM);
}

inline void deltalog_split4_flush_cpu(float* S_layer, CpuDeltaLogLayer& ring,
                                      int h_k, int h_v, int S = kGdnReplayHeadDim) noexcept {
    const int h = std::max(0, std::min(ring.head_len, kGdnDeltaLogM));
    if (h > 0) {
        for (int head = 0; head < h_v; ++head) {
            const int qh = gqa_qh(head, h_k, h_v);
            float suf[kGdnDeltaLogM] = {};
            float cum = 0.0f;
            for (int j = 0; j < h; ++j) {
                cum += ring.gamma[head][j];
                suf[j] = cum;
            }
            const float g_end = suf[h - 1];
            const float exp_end = std::exp(g_end);
            for (int j = 0; j < h; ++j) suf[j] = std::exp(g_end - suf[j]);
            for (int r = 0; r < S; ++r) {
                for (int col = 0; col < S; ++col) {
                    const size_t idx = (static_cast<size_t>(r) * h_v + head) * S + col;
                    float sv = S_layer[idx] * exp_end;
                    for (int j = 0; j < h; ++j) {
                        sv = std::fma(ring.k[qh][j][r], suf[j] * ring.u[head][j][col], sv);
                    }
                    S_layer[idx] = sv;
                }
            }
        }
    }
    ring.head_len = 0;
    ring.pending_base = 0;
    ring.pending_T = 0;
    ring.flush_flag = 0;
}

inline void deltalog_split4_reset_cpu(CpuDeltaLogLayer& ring) noexcept {
    ring.head_len = 0;
    ring.pending_base = 0;
    ring.pending_T = 0;
    ring.flush_flag = 0;
}

}  // namespace gdn_deltalog_ref

}  // namespace strata::agx
