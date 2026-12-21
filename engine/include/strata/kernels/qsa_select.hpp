// include/strata/kernels/qsa_select.hpp - plan v0.3 P5/P7: the QSA indexer's block scores and top-k selection,
// for many queries at once and at long context.
//
// The per-token path scores every pooled block with one FP64 block per row (qsa_index_kernel) and selects with a
// single-block kernel that makes 32 bit-serial passes over every CELL (topk_kernel): ~0.1-0.2 ms per query at 32K,
// once per QSA layer and token - 1-2 ms of a decode token and most of a 32K prompt's time.  Here:
//
//   qsa_block_scores : one warp per (query, block), FP32; relu per indexer head, summed; block n_bid (the
//                      incomplete tail) scores the `dead` key and gets +1e9 when it has cells - which is exactly
//                      what the per-token path reads there, because pooled[n_bid] holds `dead` at that time (in
//                      a chunk it may already hold a block completed later, so it is not read).
//   qsa_block_topk   : one block per query; a 4-pass radix select over the query's n_bid + 1 blocks, each
//                      weighted by its cell count, then the cells emitted in ascending order with ties to the
//                      lowest index - the same selection as topk_kernel, over a quarter of the elements.  On sm_90+
//                      a call of up to 16 queries runs it on a cluster of 8 CTAs per query: the same ids.
//
// Queries carry their own step record (pos, n_kv, n_bid, width) as everywhere else in QSA.
#pragma once

#include "strata/kernels/qsa.hpp"
#include "strata/kernels/window_limits.hpp"

#include <cstdint>

namespace strata::kernels {
struct BatchStepMeta;
struct SlotQsaPtrs;

/// scores [nq, max_blocks]; q_idx [nq, idx_n_head, idx_dim] (normed and rotated); steps [nq, kStepCount].
/// Batch windows: query q's own indexer keys - pooled[q], dead[q] (q < n <= 8).
struct QsaScoreRows {
    const float* pooled[8] = {};
    const float* dead[8] = {};
    int n = 0;
    bool pooled_fp16 = false;
#ifdef STRATA_Q4_OPT
    bool pooled_fp8 = false;
    bool defer_uncomm = false;
#endif
};
#ifdef STRATA_Q4_OPT
inline constexpr int kScoreRowsPagedMax = 8;
struct QsaScoreRowsPaged {
    const float* pooled[kScoreRowsPagedMax] = {};
    const float* dead[kScoreRowsPagedMax] = {};
    const int32_t* page_table[kScoreRowsPagedMax] = {};
    int n = 0;
    bool pooled_fp16 = false;
    bool pooled_fp8 = false;
    bool defer_uncomm = false;
    uint8_t run_head[kScoreRowsPagedMax] = {};
};
void qsa_block_scores_rows_paged(const QsaScoreRowsPaged& rows, const float* q_idx, const int32_t* steps, int64_t nq,
                                 int64_t max_blocks, const QsaShapes& s, float* scores, void* stream);
#endif
/// qsa_block_scores for up to 8 queries of DIFFERENT sequences in one launch (the multi kernel, per query its own
/// keys; the same arithmetic in the same order: bit-identical scores).
void qsa_block_scores_rows(const QsaScoreRows& rows, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, const QsaShapes& s, float* scores, void* stream);
struct QsaScoreKeys {
    const float* pooled;
    const float* dead;
};

/// A wide attention window can exceed the score kernel's fixed argument capacity.
/// Keep the row indices absolute for split windows and run top-k once after all chunks.
template <class Keys>
inline void qsa_block_scores_window(int begin, int end, Keys keys, const float* q_idx, const int32_t* steps,
                                    int64_t max_blocks, const QsaShapes& s, float* scores, void* stream) {
    for (int first = begin; first < end; ) {
        QsaScoreRows rows;
        constexpr int capacity = sizeof(rows.pooled) / sizeof(rows.pooled[0]);
        rows.n = end - first < capacity ? end - first : capacity;
        for (int i = 0; i < rows.n; ++i) {
            const auto key = keys(first + i);
            rows.pooled[i] = key.pooled;
            rows.dead[i] = key.dead;
        }
        qsa_block_scores_rows(rows, q_idx + first * s.idx_n_head * s.idx_dim, steps + first * kStepCount,
                              rows.n, max_blocks, s, scores + first * max_blocks, stream);
        first += rows.n;
    }
}

#ifdef STRATA_Q4_OPT
void qsa_block_scores(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                      int64_t max_blocks, const QsaShapes& s, float* scores, void* stream,
                      int64_t active_blocks = -1, bool pooled_fp16 = false, const int32_t* page_table = nullptr,
                      bool pooled_fp8 = false, bool defer_uncomm = false);
#else
void qsa_block_scores(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                      int64_t max_blocks, const QsaShapes& s, float* scores, void* stream,
                      int64_t active_blocks = -1, bool pooled_fp16 = false);
#endif   ///< perf-review C-1: > 0 launches only this many blocks (the
                                                     ///< batch's largest n_bid + 1; not for a captured graph)

/// qsa_block_scores for `nq` queries of different slots, query i scoring its own slot's keys (pooled[i], dead[i]; host
/// arrays of device pointers): one launch whose blocks each compute exactly what the single-query call computes.
/// False (nothing launched) where that call would run another kernel (nq > 8, STRATA_SCORES_MULTI=0): loop instead.
#ifdef STRATA_Q4_OPT
bool qsa_block_scores_slots(const float* const* pooled, const float* const* dead, const float* q_idx,
                            const int32_t* steps, int64_t nq, int64_t max_blocks, const QsaShapes& s, float* scores,
                            void* stream, bool pooled_fp16 = false, bool pooled_fp8 = false);
#else
bool qsa_block_scores_slots(const float* const* pooled, const float* const* dead, const float* q_idx,
                            const int32_t* steps, int64_t nq, int64_t max_blocks, const QsaShapes& s, float* scores,
                            void* stream, bool pooled_fp16 = false);
#endif

/// Slot-grouped block scores: contiguous queries of the same slot share one read of that slot's
/// `pooled`/`dead` keys across all `ntok[g]` rows in a single launch (`grid = (256, ng)`), bitwise identical to
/// per-query `qsa_block_scores`. Sized well under Ampere sm_86's 4 KB pass-by-value kernel parameter limit.
inline constexpr int kScoreMaxGroups = kWindowMaxT;
struct QsaScoreGroups {
    const float* pooled[kScoreMaxGroups] = {};
    const float* dead[kScoreMaxGroups] = {};
    int first[kScoreMaxGroups] = {};
    int ntok[kScoreMaxGroups] = {};
    int ng = 0;
};
static_assert(sizeof(QsaScoreGroups) <= 2048, "sm_86 4KB kernel param limit");

bool qsa_block_scores_slot_groups(const QsaScoreGroups& groups, const float* q_idx, const int32_t* steps,
                                  int64_t max_blocks, const QsaShapes& s, float* scores, void* stream);
/// QSAROWS (docs/QSAROWS.md): block_scores_multi_kernel's scores for a call of up to 4 queries, bit for bit, with the
/// queries in registers and the four heads reduce-scattered (six shuffles instead of twenty a block and query).
/// qsa_block_scores takes it with STRATA_QSA_ROWS=1; false (nothing launched) above 4 queries or on another geometry.
/// For qsa_rows_bench's parity and timing it is callable on its own.
#ifdef STRATA_Q4_OPT
bool qsa_block_scores_rows(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, const QsaShapes& s, float* scores, void* stream,
                           bool pooled_fp16 = false, bool pooled_fp8 = false);
#else
bool qsa_block_scores_rows(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, const QsaShapes& s, float* scores, void* stream,
                           bool pooled_fp16 = false);
#endif

/// The same scores on tensor cores (3xTF32, FP32-level accuracy but another summation order: not bitwise; the tail
/// block n_bid is the warp kernel's arithmetic). For the prompt path; false (nothing launched) on another geometry.
/// On AMD it is the gfx12 (RDNA4) WMMA kernel (a three-way bf16 split, six products); false on any other AMD target.
/// On CUDA below sm_80 (no TF32 tensor cores) it is an FP32 tiled kernel, also not bitwise, and only with STRATA_SELECT_SIMT=1 (otherwise false).
#ifdef STRATA_Q4_OPT
bool qsa_block_scores_tc(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                         int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks,
                         bool pooled_fp16 = false, bool pooled_fp8 = false);
#else
bool qsa_block_scores_tc(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                         int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks,
                         bool pooled_fp16 = false);
#endif

/// ids [nq, cap] (cells, ascending); `cap` >= the largest selection width.
void qsa_block_topk(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                    const QsaShapes& s, int32_t* ids, void* stream,
                    int64_t active_blocks = -1);   ///< > 0: no query of the call has more than this many blocks (n_bid + 1;
                                                   ///< the same contract as qsa_block_scores's). The register kernel is
                                                   ///< chosen by this, not by the capacity max_blocks (a long
                                                   ///< --max-context otherwise sends every short prompt to the slow one).
                                                   ///< CUDA uses the bound only on sm_75; HIP keeps its existing policy.
                                                   ///< Omit it for captured graphs whose context can grow after capture.
/// The same ids on a thread-block cluster of 8 CTAs per query (sm_90+, CUDA; S19). qsa_block_topk takes it for calls
/// of up to 16 queries unless STRATA_QSA_CLUSTER=0. False (nothing launched) where it cannot run: HIP, a card or a
/// build below sm_90, or a capacity whose keys do not fit one cluster's shared memory. Capturable.
bool qsa_block_topk_cluster(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                            const QsaShapes& s, int32_t* ids, void* stream);
/// The original kernel (256 threads, one shared histogram, keys read from memory on every radix pass), for tests and
/// STRATA_TOPK_OLD=1: the same ids.
void qsa_block_topk_ref(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                        const QsaShapes& s, int32_t* ids, void* stream);

/// The long-context decode select (the verifier's STRATA_SELECT_LONG=1 windows; CUDA builds with
/// STRATA_EXPERIMENTAL_SM60, elsewhere the plain calls).  qsa_block_topk_long: qsa_block_topk's ids; a call with
/// `multi_scratch` (qsa_topk_multi_scratch_ints(nq) device ints, one call at a time per scratch, no initial value), no
/// active count and <= 16 queries runs several CTAs per query (block_topk_multi_*: STRATA_TOPK_MULTI=0 off, =1 on any
/// card, default compute capability 6.x past the register kernel's reach); otherwise it is qsa_block_topk.
/// qsa_block_scores_long: qsa_block_scores's bits; a call of <= 8 queries with no active count runs
/// block_scores_dx_kernel (STRATA_SCORES_DX=0 off, =1 on any card, default compute capability 6.x); otherwise it is
/// qsa_block_scores.
void qsa_block_topk_long(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                         const QsaShapes& s, int32_t* ids, void* stream, int64_t active_blocks, int32_t* multi_scratch);
#ifdef STRATA_Q4_OPT
void qsa_block_scores_long(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks,
                           bool pooled_fp16 = false, const int32_t* page_table = nullptr, bool pooled_fp8 = false,
                           bool defer_uncomm = false);
#else
void qsa_block_scores_long(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks,
                           bool pooled_fp16 = false);
#endif
/// Device ints a qsa_block_topk_long call of `nq` queries may use as multi_scratch (0 on a build without the multi-CTA
/// path: pass null).
int64_t qsa_topk_multi_scratch_ints(int64_t nq);

/// STRATA_SELECT_TWO_PASS=1 (the prompt path, CUDA sm_80+; the bound and the rule: qsa_two_pass.hpp).  A scores row
/// that qsa_block_topk turns into exactly the ids of qsa_block_scores_tc's row: every block is scored once in
/// single-pass TF32, the blocks whose error bound reaches the query's top-k cut-off are scored again with
/// qsa_block_scores_tc's own 3xTF32 arithmetic (bit for bit), and a query whose bound cannot be settled has its
/// 16-query tile scored again in full.  The kept blocks hold their single-pass score, so the row is NOT
/// qsa_block_scores_tc's: it is for qsa_block_topk only.  `scratch` (qsa_two_pass_scratch_bytes(nq_cap, max_blocks),
/// 16-byte aligned) holds the key norms qsa_two_pass_keys wrote for this layer and chunk.  False (nothing launched):
/// the switch is off, HIP, a card or STRATA_QSA_WARP where qsa_block_scores_tc would not run its tensor-core kernel,
/// another geometry, nq > nq_cap, too little scratch.
bool qsa_two_pass_on();             ///< STRATA_SELECT_TWO_PASS=1, read once (HIP: false; prints once where unused)
bool qsa_two_pass_check_on();       ///< STRATA_SELECT_TWO_PASS_CHECK=1, read once (a diagnostic, see qsa_two_pass_check)
int64_t qsa_two_pass_min_blocks();  ///< STRATA_SELECT_TWO_PASS_MIN (blocks), read once; default two_pass::kMinBlocksDefault
uint64_t qsa_two_pass_scratch_bytes(int64_t nq_cap, int64_t max_blocks);
/// Once per layer and chunk, after the indexer appends and before the calls: the norms of the pooled keys [0, n_blocks).
#ifdef STRATA_Q4_OPT
bool qsa_two_pass_keys(const float* pooled, int64_t n_blocks, int64_t nq_cap, int64_t max_blocks, void* scratch,
                       uint64_t scratch_bytes, void* stream, bool pooled_fp16 = false, bool pooled_fp8 = false);
bool qsa_block_scores_two_pass(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps,
                               int64_t nq, int64_t nq_cap, int64_t max_blocks, const QsaShapes& s, float* scores,
                               void* scratch, uint64_t scratch_bytes, void* stream, int64_t active_blocks,
                               bool pooled_fp16 = false, bool pooled_fp8 = false);
#else
bool qsa_two_pass_keys(const float* pooled, int64_t n_blocks, int64_t nq_cap, int64_t max_blocks, void* scratch,
                       uint64_t scratch_bytes, void* stream, bool pooled_fp16 = false);
bool qsa_block_scores_two_pass(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps,
                               int64_t nq, int64_t nq_cap, int64_t max_blocks, const QsaShapes& s, float* scores,
                               void* scratch, uint64_t scratch_bytes, void* stream, int64_t active_blocks,
                               bool pooled_fp16 = false);
#endif
/// STRATA_SELECT_TWO_PASS_CHECK: right after a two-pass call and its qsa_block_topk, against today's row and ids for
/// the same queries (ref_scores from qsa_block_scores_tc, ref_ids from qsa_block_topk on them): counts the queries
/// whose ids differ, the scored-again blocks whose score is not today's bit for bit, and the kept blocks whose
/// single-pass score lies outside the bound (two_pass::Stat).
void qsa_two_pass_check(const float* scores, const int32_t* ids, const float* ref_scores, const int32_t* ref_ids,
                        const int32_t* steps, int64_t nq, int64_t nq_cap, int64_t max_blocks, int64_t cap,
                        void* scratch, void* stream);
/// The counters (two_pass::kStatCount of them, this device), read on `stream` (synchronized); reset: zeroed after.
bool qsa_two_pass_stats(unsigned long long* out, bool reset, void* stream);
#ifdef STRATA_Q4_OPT
/// Paged SharedKvPool tensor-core / two-pass scorer control (active when STRATA_SHARED_KV_POOL=1;
/// STRATA_QWEN4_QSA_PAGED_TC=0 or STRATA_Q4_OPT=0 reverts to the scalar paged kernel).
bool qsa_paged_tc_on();
/// Bytes needed (256-byte aligned) to materialize `n_blocks` paged pooled indexer keys plus one zero-padded
/// tail row (`n_blocks + 1` rows) in existing contiguous prefill scratch (0 B persistent VRAM).
uint64_t qsa_gather_paged_pooled_bytes(int64_t n_blocks, bool pooled_fp16, bool pooled_fp8 = false);
/// Gathers logical blocks `[0, n_blocks)` via `page_table` into contiguous `dst` (writing 0 where
/// `page_table[b] < 0` and zero-filling row `n_blocks` so kernels loading `b < reach` never read OOB).
/// False (nothing launched) on unsupported geometry, insufficient `dst_bytes`, or invalid alignment.
bool qsa_gather_paged_pooled(const float* pooled, const int32_t* page_table, int64_t n_blocks,
                             const QsaShapes& s, void* dst, uint64_t dst_bytes, void* stream,
                             bool pooled_fp16 = false, bool pooled_fp8 = false);
#endif

#ifdef STRATA_Q4_OPT
void qsa_block_scores_meta(const BatchStepMeta* meta, const SlotQsaPtrs* slot_qsa, const float* q_idx,
                           const int32_t* steps, int64_t cap_S, int cap_runs, int64_t max_blocks, const QsaShapes& s,
                           float* scores, void* stream, bool pooled_fp16, bool pooled_paged = false,
                           bool pooled_fp8 = false, bool defer_uncomm = false, bool shared_prefix_dedup = false);

/// STRATA_QSA_TOPK_GVR=1: Temporal Exact Top-K ("Guess-Verify-Refine") with 64-bit deterministic
/// composite keys `(order_key(score) << 32) | ~block_idx`, bit-identical `__fmaf_rn` contraction across
/// guess/scan/fallback passes, automatic zero-sync exact fallback, and native composability with
/// STRATA_QSA_IDX_FP8=1 (including defer_uncomm verify causality) and STRATA_QSA_SHARED_PREFIX_DEDUP=1.
inline constexpr int kGvrGuessK = 520;
inline constexpr int kGvrCandCap = 4096;
inline constexpr int kGvrMaxQ = 64;

struct alignas(16) GvrHeader {
    uint64_t t_guess[kGvrMaxQ];
    int32_t  cand_count[kGvrMaxQ];
    int32_t  fallback[kGvrMaxQ + 1];
};

/// Standalone exact GVR selection for `nq <= kGvrMaxQ` queries of one sequence (linear or paged).
/// `cand_k64` must hold `nq * kGvrCandCap` uint64_t entries (may alias `scores_fallback` when
/// `max_blocks * sizeof(float) >= kGvrCandCap * sizeof(uint64_t)` since phases are stream-disjoint).
/// `prev_blocks` holds `kGvrGuessK` int32_t block IDs per slot (stride `prev_stride`: 0 = shared across run,
/// written by qi == 0; or `kGvrGuessK` = per-query).
void qsa_gvr_select(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                    int64_t max_blocks, int64_t cap, const QsaShapes& s, int32_t* ids, GvrHeader* hdr,
                    uint64_t* cand_k64, float* scores_fallback, int32_t* prev_blocks, int prev_stride,
                    void* stream, bool pooled_fp16 = false, const int32_t* page_table = nullptr,
                    bool pooled_fp8 = false, bool defer_uncomm = false);

/// CUDA-graph-capturable BatchStepMeta exact GVR selection (composes with shared-prefix dedup when
/// `shared_prefix_dedup == true` and `meta->n_prefix_groups > 0`, and uncommitted-block causality when `defer_uncomm == true`).
void qsa_gvr_select_meta(const BatchStepMeta* meta, const SlotQsaPtrs* slot_qsa, const float* q_idx,
                         const int32_t* steps, int64_t cap_S, int cap_runs, int64_t max_blocks, int64_t cap,
                         const QsaShapes& s, int32_t* ids, GvrHeader* hdr, uint64_t* cand_k64,
                         float* scores_fallback, int32_t* prev_blocks_table, void* stream,
                         bool pooled_fp16 = false, bool pooled_paged = false, bool pooled_fp8 = false,
                         bool defer_uncomm = false, bool shared_prefix_dedup = false);
#else
void qsa_block_scores_meta(const BatchStepMeta* meta, const SlotQsaPtrs* slot_qsa, const float* q_idx,
                           const int32_t* steps, int64_t cap_S, int cap_runs, int64_t max_blocks, const QsaShapes& s,
                           float* scores, void* stream, bool pooled_fp16);
#endif
bool qsa_select_long_meta_on();     ///< STRATA_SELECT_LONG_META=1 (CUDA opt-in; HIP: false)
void qsa_block_topk_meta(const BatchStepMeta* meta, const float* scores, const int32_t* steps, int64_t cap_S,
                         int64_t max_blocks, int64_t cap, const QsaShapes& s, int32_t* ids, void* stream);
void qsa_block_topk_long_meta(const BatchStepMeta* meta, const float* scores, const int32_t* steps, int64_t cap_S,
                              int64_t max_blocks, int64_t cap, const QsaShapes& s, int32_t* ids, void* stream,
                              int32_t* multi_scratch);

/// PR 3.2 (STRATA_QSA_LSA_SCAN): LSA (arXiv:2610.42147) Zero-Materialization 3-Pass QSA Indexer.
///   Pass 1 (k_qsa_sample_threshold): Floyd-Rivest stride-24 register/SMEM histogram (0 HBM score writes -> theta_i).
///   Pass 2 (k_qsa_tc_shortlist / k_qsa_fp32_shortlist): Tiled scan filtering score >= theta_i - 1e-4 in registers,
///          compacting surviving (score, block_id) pairs to global shortlist (40 GiB -> ~250 MiB HBM writes at 1M!).
///   Pass 3 (k_qsa_radix64_expand): 4-pass 8-bit radix cutoff on (ordered_fp32(score) << 32) | (~block_id) emitting
///          <= 2,051 cell indices without full sort, with automatic on-GPU fallback on shortlist overflow/underflow.
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL)
/// Eagerly cache cudaDeviceProp for `dev` outside graph capture.
void qsa_select_prewarm_device_props(int dev);
#endif

bool qsa_lsa_scan_enabled();
bool qsa_lsa_exact_mode();
int64_t qsa_lsa_min_blocks();
int64_t qsa_lsa_bucket_blocks(int64_t n_kv, int64_t max_blocks);
uint64_t qsa_lsa_scratch_bytes(int64_t nq);
bool qsa_block_select_lsa(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps,
                          int64_t nq, int64_t max_blocks, int64_t cap, const QsaShapes& s, int32_t* ids,
                          void* stream, int64_t active_blocks, void* scratch = nullptr, uint64_t scratch_bytes = 0,
                          int64_t pooled_prep_blocks = 0);

/// PR 3.3 (--qsa-lsa / STRATA_QSA_WARD_LSA): Opt-in Semantic Mutual-NN Ward Clustering.
/// Explicitly opt-in ONLY (default OFF even under STRATA_Q4_ARCH=1; disabled in EXACT mode).
/// Every completed 512-token window (128 4-token blocks) merges mutual-NN blocks via parallel Ward clustering
/// into 64 BF16 semantic centroids (max 8 blocks/centroid), keeping the first 4 sink blocks and most recent
/// 512 tokens (128 blocks) exact.
inline constexpr int kWardWinBlocks = 128;      // 512 tokens per completed window
inline constexpr int kWardCentroids = 64;       // 64 BF16 semantic centroids per window
inline constexpr int kWardMaxMembers = 8;       // max 8 blocks per centroid
inline constexpr int kWardSinkBlocks = 4;       // first 4 blocks kept exact (never merged)
inline constexpr int kWardExactTailBlocks = 128; // most recent 512 tokens kept exact

struct QsaWardState {
    uint16_t* centroids = nullptr;     // BF16 [max_wins * 64][128]
    int32_t* members = nullptr;        // [max_wins * 64][8] member block IDs (-1 unused)
    uint8_t* member_cnt = nullptr;     // [max_wins * 64] count 1..8
    int32_t* clustered_wins = nullptr; // [1] device count of clustered windows
    int max_wins = 0;
};

bool qsa_ward_lsa_enabled();
void qsa_ward_lsa_set(bool on);
uint64_t qsa_ward_state_bytes(int max_ctx);
bool qsa_ward_state_assign(int max_ctx, void* base, QsaWardState& out);
void qsa_ward_state_reset(const QsaWardState& st, void* stream);
void qsa_ward_cluster_range(const float* ix_pooled, int n_blocks_completed, const QsaWardState& st, void* stream);
void qsa_ward_cluster_dev_step(const float* ix_pooled, const int32_t* d_step, const QsaWardState& st, void* stream);
bool qsa_block_select_ward_lsa(const QsaWardState& ward, const float* ix_pooled, const float* dead,
                               const float* q_idx, const int32_t* steps, int64_t nq, int64_t max_blocks,
                               int64_t cap, const QsaShapes& s, int32_t* ids, void* stream,
                               int64_t active_blocks = -1);

}  // namespace strata::kernels
