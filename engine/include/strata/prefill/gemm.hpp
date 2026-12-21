// include/strata/prefill/gemm.hpp - plan v0.3 P5: the batched projections of prompt processing.
//
// Every projection of a chunk of T tokens is Y[T, N] = X[T, K] . W[N, K]^T with W row-major (the GGUF / pack layout)
// and FP32 outputs.  Weights are BF16 on the device - either already (the pack's BF16 tensors) or dequantized from
// their native GGUF blocks into a reusable scratch (`dequant_bf16`) right before the product - and activations are
// rounded to BF16, which is also what llama.cpp's batched CUDA path does.  Tensor-core GEMM through cuBLAS.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include <unordered_map>

namespace strata::prefill {

/// STRATA_F16_RANGE: count what the gfx103x FP16 route converts on this device - the BF16 weights to FP16 (slot 0)
/// and the FP16 GEMM outputs widened to FP32 (slot 1): the largest |value| and how many were beyond 65504 or not
/// finite.  gemm_f16_range_read returns them (and resets when asked); false where the route does not exist (CUDA).
void gemm_set_f16_range(bool on);
bool gemm_f16_range_read(float max_abs[2], unsigned long long over[2], bool reset);

struct PrefillFp8Activation {
    const uint16_t* X = nullptr;
    int64_t T = 0;
    int64_t K = 0;
    int64_t ldx = 0;
    const float* act_amax = nullptr;
    bool per_token = false;
    uint64_t x8_gen = 0;
    bool valid = false;
#ifdef STRATA_Q4_OPT
    const uint16_t* i8_X = nullptr;
    int64_t i8_T = 0;
    int64_t i8_K = 0;
    int64_t i8_ldx = 0;
    uint64_t x_i8_gen = 0;
    int i8_kgrp = 0;
    bool i8_valid = false;
#endif

#ifdef STRATA_Q4_OPT
    void invalidate() noexcept { valid = false; i8_valid = false; }
#else
    void invalidate() noexcept { valid = false; }
#endif

    bool matches(const uint16_t* x, int64_t t, int64_t k, int64_t ld,
                 const float* amax, bool pt, uint64_t gen) const noexcept {
        return valid && X == x && T == t && K == k && ldx == ld &&
               act_amax == amax && per_token == pt && x8_gen == gen;
    }
#ifdef STRATA_Q4_OPT
    bool matches_i8(const uint16_t* x, int64_t t, int64_t k, int64_t ld, uint64_t gen,
                    int kgrp = 0) const noexcept {
        return i8_valid && i8_X == x && i8_T == t && i8_K == k && i8_ldx == ld &&
               x_i8_gen == gen && i8_kgrp == kgrp;
    }
#endif
};

class Gemm {
public:
    Gemm() = default;
    ~Gemm();
    Gemm(const Gemm&) = delete;
    Gemm& operator=(const Gemm&) = delete;

    /// `scratch_elems`: BF16 elements of the dequantization scratch (the largest weight dequantized at once).
    bool init(void* stream, int64_t scratch_elems, std::string& err);
    /// The same with caller-owned device buffers (the prompt path borrowing expert-cache slots).
    bool init_external(void* stream, uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes,
                       std::string& err);

    /// Y[T, N] (fp32, row stride ldy) = X[T, K] (bf16, row-major) . W[N, K]^T (bf16, row-major).  `beta` = 1 adds.
    /// Below sm_80 (no BF16 tensor cores): Volta converts both to FP16 and runs the FP16 tensor-core GEMM (Turing with
    /// STRATA_BF16_TC=1), Pascal widens both to fp32 (cublasSgemm); see gemm.cu.
    /// `x_f16`: X holds, instead of BF16, the FP16 values the Turing tensor-core path would convert it to
    /// (prefill's xn16 with its f16img writers): that path skips the conversion; any other converts back.
    void bf16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy = 0,
              float beta = 0.0f, int64_t ldx = 0, bool x_f16 = false);
    /// true when bf16() runs its products through FP16 tensor cores here (Turing, STRATA_BF16_TC): where X may be FP16
    bool bf16_converts_x() const;

    /// S (STRATA_HCD_EXACT): the HC down projection (N 320, K 10240) by the WMMA kernel that reproduces hipBLASLt's
    /// solution 1176 / 1177 bit for bit; false (nothing launched) unless hipBLASLt would take one of those for this
    /// shape (so the caller falls back to bf16(), with the same ldx).
    bool bf16_hcd_exact(const uint16_t* X, int64_t ldx, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K);

    /// Y = X . W^T with both in FP16 (bits).
    /// Multi-stream bit-exact FP16 GEMM helper (R9700 EXACT=1 concurrent resident experts).
    static void* make_f16_handle(void* stream);
    static void destroy_f16_handle(void* h);
    static void f16_with_handle(void* h, const uint16_t* X, const uint16_t* W, float* Y,
                                int64_t T, int64_t N, int64_t K);
    void f16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy = 0,
             float beta = 0.0f);

    /// Y = X . W^T with W in FP8 E4M3 (CUDA_R_8F_E4M3), X scaled to FP8 on the fly, accumulated in FP32 (CUBLAS_COMPUTE_32F).
    /// `act_amax` (PF-1a, STRATA_PF_FP8_FUSED_AMAX=1): X's amax, already computed by the kernel that produced X (the
    /// norm/mix producers' d_amax).  With the gate on, x16_amax_kernel is skipped; null or the gate off: unchanged.
    /// True only when the cuBLASLt matmul wrote Y. False leaves Y to the caller: Gemm::native falls through to the
    /// FP16/MMQ path (a missing handle, an allocation failure, or no usable algo must not return with Y unwritten).
    /// STRATA_PF_FP8_FORCE_NO_ALGO=1 (any value other than 0) forces that false. STRATA_PF_FP8_AUTOTUNE=1 are off unless the variable is exactly "1".
    /// `reuse_x8` (STRATA_GDN_QKVZ): skip the activation quantize when the previous fp8() on this Gemm
    /// wrote x8_ for this same X, T, K, ldx and amax pointer.  Default false keeps that quantize launch.
    bool fp8(const uint16_t* X, const uint8_t* W8, const float* d_inv_scale_w, float* Y,
             int64_t T, int64_t N, int64_t K, int64_t ldy = 0, float beta = 0.0f, int64_t ldx = 0,
             const float* act_amax = nullptr, bool reuse_x8 = false,
             PrefillFp8Activation* act_ticket = nullptr, bool per_row_w = false);
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP)
    /// STRATA_QWEN4_PF_W8I8: Y = X . W^T with W in per-row symmetric INT8 (CUDA_R_8I), X quantized per-token
    /// to INT8 on the fly, accumulated in INT32 (CUBLAS_COMPUTE_32I), and scaled to FP32 in the epilogue.
    bool int8_per_row(const uint16_t* X, const int8_t* W8I, const float* d_scale_w, float* Y,
                      int64_t T, int64_t N, int64_t K, int64_t ldy = 0, float beta = 0.0f,
                      int64_t ldx = 0, PrefillFp8Activation* act_ticket = nullptr);
    /// STRATA_QWEN4_PF_GDN_BF16OUT=1: per-row INT8 TC GEMM with fused BF16 output epilogue
    /// (writes Y_bf16[T, N] directly from INT32 accumulators, halving qkv/z DRAM writes).
    bool int8_per_row_bf16_out(const uint16_t* X, const int8_t* W8I, const float* d_scale_w, uint16_t* Y_bf16,
                               int64_t T, int64_t N, int64_t K, int64_t ldy = 0, int64_t ldx = 0,
                               PrefillFp8Activation* act_ticket = nullptr);
    /// STRATA_QWEN4_PF_GDN_BF16OUT=1: populate/lookup cached per-row W8I8 dense weight and run
    /// int8_per_row_bf16_out into Y_bf16 (reuses act_ticket across attn_qkv and attn_gate).
    /// Returns true iff Y_bf16 was written; false leaves Y_bf16 untouched so caller falls back to FP32.
    bool native_i8_bf16_out(const uint16_t* X, int ggml_type, const void* W_blocks, uint16_t* Y_bf16,
                            int64_t T, int64_t N, int64_t K, int64_t ldx = 0,
                            PrefillFp8Activation* act_ticket = nullptr);
    /// STRATA_QWEN4_PF_W8I8_KGRP=1: Y = X . W^T with per-K_GRP=256 head-grouped INT8 IMMA.16832
    /// and fused FP32 rescale epilogue (W8I[N, K], d_scale_w_grp[K/256, N], X quantized per K_GRP=256).
    bool int8_kgrp256(const uint16_t* X, const int8_t* W8I, const float* d_scale_w_grp, float* Y,
                      int64_t T, int64_t N, int64_t K, int64_t ldy = 0, float beta = 0.0f,
                      int64_t ldx = 0, PrefillFp8Activation* act_ticket = nullptr);
    /// STRATA_QWEN4_PF_SHEXP_IMMA=1: fused gate+up (W1[N1, K] || W2[N2, K]) INT8 IMMA.16832 GEMM
    /// with fused y_i32_to_f32 scale epilogue, writing contiguous Y[T, N1+N2] and reusing act_ticket.
    bool native_i8_cat2(const uint16_t* X, int t1, const void* W1, int t2, const void* W2, float* Y,
                        int64_t T, int64_t N1, int64_t N2, int64_t K,
                        PrefillFp8Activation* act_ticket = nullptr);
    void set_w8i8_ignore_zone2_for_test(bool on) { w8i_ignore_zone2_ = on; }
    size_t w8i_cache_count() const { return w8i_.size(); }
    size_t wcat_i8_cache_count() const { return wcat_i8_.size(); }
    size_t w16_cache_count() const { return w16_.size(); }
    /// STRATA_QWEN4_BOOT_WARMUP: run tiny T=64/128 dummy BF16, FP16, FP8 E4M3, and INT8 cuBLAS/cuBLASLt matmuls
    /// using a temporary zeroed buffer (0 persistent VRAM delta) so lazy cuLibraryLoadData completes at boot.
    bool warmup_boot();
    /// PF-7 (STRATA_QWEN4_PF_POOL_BARRIERS=1): per-Gemm (per-device) STRATA_HC_REQ8 expansion scratch,
    /// replacing the cross-GPU process-wide static buffer and retiring old buffers on growth without cudaFree.
    uint16_t* req8_scratch_for(int64_t elements, bool no_free, std::string& err);
    size_t retired_count_for_test() const { return retired_ptrs_.size(); }
    int64_t x8_bytes_for_test() const { return x8_bytes_; }
    /// Opt-in (STRATA_QWEN4_PF_W8I8_AUTOTUNE=1): active decode count guard banning live-traffic timing sweeps.
    static void set_active_decodes(int count) noexcept;
    static int active_decodes() noexcept;
    size_t i8_tuned_plan_count_for_test() const;
    size_t i8_plan_count_for_test() const { return lt_i8_plans_.size(); }
    /// STRATA_QWEN4_PF_HC_FP8=1|2: pre-quantized INT8 hyper-connection weight view (hc_down K_GRP=64, hc_up per-row).
    struct HcI8View {
        const int8_t* w_i8 = nullptr;
        const float* scale_w = nullptr;
        bool valid() const noexcept { return w_i8 != nullptr && scale_w != nullptr; }
    };
    HcI8View hc_i8_lookup(const void* key, int64_t N, int64_t K, int k_grp) const noexcept;
    HcI8View hc_i8_cache_bf16(const void* key, const uint16_t* w_bf16, int64_t N, int64_t K, int k_grp);
    bool hc_quantize_x_bf16_kgrp64(const uint16_t* X_bf16, int64_t T, int64_t K, int64_t ldx,
                                   const int8_t*& out_x_i8, const float*& out_sx_grp);
    bool hc_i8_frozen() const noexcept { return hc_i8_frozen_; }
    size_t hc_i8_cache_count() const noexcept { return hc_i8_.size(); }
    int64_t hc_i8_cache_bytes() const noexcept { return hc_i8_used_; }
    void set_hc_i8_min_free_for_test(int64_t bytes) noexcept { hc_i8_min_free_bytes_ = bytes; }
#endif

    /// W given as native GGUF blocks of `ggml_type`, dequantized to FP16 in the scratch, X in FP16.  `ldx` (> K) is
    /// X's padded row stride, taken only by STRATA_PF_PAD's path (0 = K).
    /// On an MMQ build a beta = 0 product whose type is covered, whose K is a multiple of 256 values and whose matrix fits
    /// the card's shared memory runs through llama.cpp's int8 MMQ instead (opt-in: STRATA_DENSE_MMQ=1).
    void native(const uint16_t* X, int ggml_type, const void* W_blocks, float* Y, int64_t T, int64_t N, int64_t K,
                int64_t ldy = 0, float beta = 0.0f, int64_t ldx = 0, const float* act_amax = nullptr,
                bool reuse_x8 = false, PrefillFp8Activation* act_ticket = nullptr,
                const uint16_t* X_bf16 = nullptr);
#ifdef STRATA_Q4_OPT
    /// Log concise final per-GPU W8/W8I8/W16 cache state once unconditionally after the first prefill pass completes.
    void log_cache_summary_once();
#endif
    bool bf16_cat2(const uint16_t* X, const uint16_t* W1, const uint16_t* W2, float* Y,
                   int64_t T, int64_t N1, int64_t N2, int64_t K);
    bool native_bf16_cat2(const uint16_t* X_bf16, int t1, const void* W1, int t2, const void* W2, float* Y,
                          int64_t T, int64_t N1, int64_t N2, int64_t K);
    bool native_bf16_cat_rsh(const uint16_t* X_bf16, const uint16_t* W_route, int t_g, const void* W_gate,
                             int t_u, const void* W_up, const uint16_t* W_sg, float* Y,
                             int64_t T, int64_t N_route, int64_t N_ff, int64_t N_sg_pad, int64_t K);
    /// True when the R9700 BF16 weight cache (w16_ / wcat_) already holds `p1` (and optional `p2`, `p3`),
    /// so `Gemm::native` / `native_bf16_cat2` will not fall back to reading FP16 `m.mixed_h`.
    /// R9700 (gfx1201, STRATA_R9700_Q4=1 fast): BF16-output GEMM (FP32 accumulate -> BF16 Y) via hipBLASLt/hipBLASEx.
    /// Halves output DRAM write + consumer read bandwidth for wide projections (attn_qkv 8192, attn_gate 4096).
    bool bf16_out(const uint16_t* X, const uint16_t* W, uint16_t* Y_bf16, int64_t T, int64_t N, int64_t K);
    bool native_bf16_out(const uint16_t* X_bf16, int ggml_type, const void* W_blocks, uint16_t* Y_bf16,
                         int64_t T, int64_t N, int64_t K);
    bool w16_bf16_cached(const void* p1, const void* p2 = nullptr, const void* p3 = nullptr) const;

    /// HIP gfx103x (prompt_f16()): bf16() takes X as the FP16 image the prompt path's kernels write (set_act_f16),
    /// and bf16() / f16() / native() run the GEMM with FP16 out (rocBLAS's tuned kernels there), widened in place in
    /// Y's own rows.  Off (default): every call is what it was.  Set by Prefill::init, together with set_act_f16.
    void set_f16_io(bool on) { f16_io_ = on; }
    /// Disable MXFP8 weight-pointer caching for the next bf16() call when W points to a reused scratch buffer.
    void set_bf16_nocache(bool nocache) { mxfp8_nocache_ = nocache; }
    /// Blackwell MXFP8 BF16-weight GEMM consuming pre-quantized (X_fp8, X_sf) from a fused producer (returns false if unavailable).
    /// Contract: X_fp8 must be allocated and zero-padded to ((T + 15) & ~15) * K bytes; X_sf to ((T + 127) & ~127) * (((K/32)+3)&~3) bytes.
    bool bf16_mxfp8_prequant(const uint8_t* X_fp8, const uint8_t* X_sf, const uint16_t* W, float* Y,
                             int64_t T, int64_t N, int64_t K, int64_t ldy = 0, float beta = 0.0f);

    /// Caller-owned buffers only: the scratch and workspace moved (the prompt path laid its buffers out again).
    void rebind(uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes);

    /// STRATA_DEQUANT_SIDE=1 (gemm_dequant_side): a second dequant scratch of scratch_elems() elements, caller-owned
    /// like the first.  native() then dequantizes on a side stream into the two in turn, so a weight's dequant runs
    /// while the kernels queued ahead of its GEMM do; events order every write and read of each scratch, so the
    /// products are the serial form's, bit for bit.  nullptr: the serial form.  Called after init_external and
    /// after every rebind (the "scratch free" events are re-armed on the compute stream).  CUDA only.
    bool set_dequant_side(uint16_t* scratch2, std::string& err);

    uint16_t* scratch() const { return scratch_; }
    int64_t scratch_elems() const { return scratch_elems_; }
    void* stream() const { return stream_; }
    /// Redirect compute and optional dequant side stream when switching into a Green Context (#8962).
    void set_stream(void* stream, void* side_override = nullptr);
#ifdef STRATA_RTX30_CUDA
    /// Invalidate cached quantized activation buffer (e.g., Ampere sm_86 shared X_i8 / Q8_1 reuse).
    /// Must be called at every hyper-connection step boundary so activations are never reused across HC steps.
    void invalidate_x_cache();
#endif  // STRATA_RTX30_CUDA

    /// PF-1a parity (gemm_fp8_parity): the last fp8() call's quantized activations and their scales.
    const uint8_t* x8() const { return x8_; }
    const float* scale_x() const { return d_scale_x_; }
    const float* inv_scale_x() const { return d_inv_scale_x_; }
    const float* inv_scale_tok() const { return d_inv_scale_tok_; }
    const float* max_x() const { return d_max_x_; }
    /// Last native() took the FP8 path and left x8_ holding that call's activation.
    bool fp8_image_ready() const { return fp8_image_ready_; }

private:
    void* handle_ = nullptr;
    void* stream_ = nullptr;
    uint16_t* scratch_ = nullptr;
    int64_t scratch_elems_ = 0;
    void* workspace_ = nullptr;
    size_t ws_bytes_ = 32u << 20;
    bool external_ = false;
    int dev_ = -1;
    // STRATA_DEQUANT_SIDE (set_dequant_side): the second scratch, the side stream and, per scratch, "the dequant
    // landed" (recorded on the side stream) and "the GEMM read it" (recorded on the compute stream); side_cur_ is
    // the scratch the next native() dequantizes into (0: scratch_, 1: side_scratch_)
    uint16_t* side_scratch_ = nullptr;
    void* side_stream_ = nullptr;
    void* side_stream_override_ = nullptr;
    void* side_ready_[2] = {};
    void* side_free_[2] = {};
    int side_cur_ = 0;
    // STRATA_PF_W16_CACHE_MIB=N (CUDA, opt-in): native() keeps the FP16 dequantization of up to N MiB of weights, so a
    // repeat product skips the dequant kernel; the FP16 values and the product are the uncached form's, bit for bit.
    // A weight is keyed by its device pointer and shape (the engine's dense weights never move).
    struct W16Entry { const void* p; int type; int64_t n, k; uint16_t* d; bool is_bf16 = false; };
    std::vector<W16Entry> w16_;
    struct WCatEntry { const void *p1, *p2; int t1, t2; int64_t n1, n2, k; uint16_t* d; const void *p3 = nullptr; const void *p4 = nullptr; int64_t n3 = 0, n4 = 0; };
    std::vector<WCatEntry> wcat_;
    int64_t w16_budget_ = -1;   // bytes; -1: env not read yet, 0: off
    int64_t w16_used_ = 0;
    int64_t w16_reserve_ = 2ll << 30;   // VRAM kept free after a cached weight
    bool w16_logged_ = false;
    static constexpr int64_t kW16AutoReserve = 3ll << 30;
public:
    /// The engine's own default for the FP16 weight cache when STRATA_PF_W16_CACHE_MIB is not set: true -> sized by the card (weights are cached while
    /// kW16AutoReserve stays free).  generate.cpp sets it on Linux CUDA when the engine runs batch slots (round0212 item 7).  =0 in the environment wins.
    static void set_w16_auto_default(bool on) { w16_auto_default_().store(on); }
    static void set_w8_auto_default(bool on) { w8_auto_default_().store(on); }
private:
    static std::atomic<bool>& w16_auto_default_() { static std::atomic<bool> v{false}; return v; }
    static std::atomic<bool>& w8_auto_default_() { static std::atomic<bool> v{false}; return v; }

    // Dense FP8 Prefill Weight Cache (w8_):
    // Weights cached as CUDA_R_8F_E4M3 (N * K * 1 byte), saving 50% VRAM vs FP16 cache.
#ifdef STRATA_Q4_OPT
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    struct W8Entry { const void* p; int type; int64_t n, k; uint8_t* d; float* scale_w; bool per_row = false; int64_t total_bytes = 0; bool no_small_t = false; int64_t phys_bytes = 0; int64_t scale_alloc_bytes = 0; };
#else
    struct W8Entry { const void* p; int type; int64_t n, k; uint8_t* d; float* scale_w; bool per_row = false; int64_t total_bytes = 0; bool no_small_t = false; };
#endif
#else
    struct W8Entry { const void* p; int type; int64_t n, k; uint8_t* d; float* scale_w; bool per_row = false; int64_t total_bytes = 0; };
#endif
    // STRATA_PF_W8_MIN_WEIGHT_MIB=N (opt-in): weights under N MiB are left uncached so the byte budget goes to the
    // larger prefill GEMM layers. STRATA_PF_W8_SIZE_PRIORITY=1 (opt-in): on a free-VRAM-floor / allocation failure,
    // evict the smallest cached entry (when at most half the incoming weight) before freezing the budget.
    // Both are off by default; the hard 1,400 MiB free-VRAM floor is never lowered.
    std::vector<W8Entry> w8_;
    int64_t w8_budget_ = -1;
    int64_t w8_used_ = 0;
    int64_t w8_reserve_ = 1400ll << 20; // 1,400 MiB safety floor to prevent Xid 31 on tight stages
    bool w8_reserve_user_set_ = false;
    bool w8_logged_ = false;
#ifdef STRATA_Q4_OPT
    bool w8_safe_logged_ = false;
    bool w16_zone2_frozen_ = false;
    bool gemm_cache_logged_ = false;
    bool gemm_native_seen_ = false;
#if !defined(STRATA_USE_HIP)
    std::vector<void*> retired_ptrs_;
    uint16_t* req8_scratch_ = nullptr;
    int64_t req8_scratch_cap_ = 0;
    void retire_or_free_(void* p, bool no_free);
    void flush_retired_();
#endif
#endif
    static constexpr int64_t kW8AutoReserve = 1400ll << 20; // Hard 1,400 MiB boot-free safety floor
    static constexpr int64_t kW8MinReserve  = 1400ll << 20; // Never undercut 1,400 MiB free reserve for W8

    void* lt_handle_ = nullptr;
    void* lt_pref_ = nullptr;
    uint8_t* x8_ = nullptr;
    int64_t x8_bytes_ = 0;
    bool fp8_image_ready_ = false;
    bool x8_padded_ = false;
    bool x8_key_valid_ = false;
    const uint16_t* x8_key_x_ = nullptr;
    const float* x8_key_amax_ = nullptr;
    int64_t x8_key_t_ = 0;
    int64_t x8_key_k_ = 0;
    int64_t x8_key_ldx_ = 0;
    bool x8_key_per_token_ = false;
    uint64_t x8_gen_ = 0;
    float* d_scale_x_ = nullptr;
    float* d_inv_scale_x_ = nullptr;
    float* d_inv_scale_tok_ = nullptr;
    size_t inv_scale_tok_cap_ = 0;
    float* y_tmp_ = nullptr;
    size_t y_tmp_bytes_ = 0;
    float* d_max_x_ = nullptr;
    float* d_max_w_ = nullptr;
    // Discretized T-bucket algorithm memoization for FP8 cuBLASLt
    struct AlgoCacheKey {
        int64_t n, k, ldy, t_bucket, exact_t;
        bool per_token;
        bool per_row_w;
#ifdef STRATA_Q4_OPT
        bool fast_accum = false;
#endif
        bool operator==(const AlgoCacheKey& o) const noexcept {
#ifdef STRATA_Q4_OPT
            return n == o.n && k == o.k && ldy == o.ldy && t_bucket == o.t_bucket &&
                   exact_t == o.exact_t && per_token == o.per_token && per_row_w == o.per_row_w &&
                   fast_accum == o.fast_accum;
#else
            return n == o.n && k == o.k && ldy == o.ldy && t_bucket == o.t_bucket &&
                   exact_t == o.exact_t && per_token == o.per_token && per_row_w == o.per_row_w;
#endif
        }
    };
    struct AlgoCacheKeyHash {
        size_t operator()(const AlgoCacheKey& x) const noexcept {
#ifdef STRATA_Q4_OPT
            uint64_t h = (uint64_t) x.n ^ ((uint64_t) x.k << 16) ^ ((uint64_t) x.ldy << 32) ^
                         ((uint64_t) x.t_bucket << 48) ^ ((uint64_t) x.exact_t * 0x9ddfea08eb382d69ULL) ^
                         (x.per_token ? 0x9e3779b97f4a7c15ULL : 0ULL) ^
                         (x.per_row_w ? 0x517cc1b727220a95ULL : 0ULL) ^
                         (x.fast_accum ? 0x94d049bb133111ebULL : 0ULL);
#else
            uint64_t h = (uint64_t) x.n ^ ((uint64_t) x.k << 16) ^ ((uint64_t) x.ldy << 32) ^
                         ((uint64_t) x.t_bucket << 48) ^ ((uint64_t) x.exact_t * 0x9ddfea08eb382d69ULL) ^
                         (x.per_token ? 0x9e3779b97f4a7c15ULL : 0ULL) ^
                         (x.per_row_w ? 0x517cc1b727220a95ULL : 0ULL);
#endif
            h ^= h >> 33;
            h *= 0xff51afd7ed558ccdULL;
            h ^= h >> 33;
            return (size_t) h;
        }
    };
    struct AlgoCacheVal {
        uint64_t algo_data[8]; // sizeof(cublasLtMatmulAlgo_t) is 64 bytes
        size_t workspace_bytes;
        bool valid;
        bool tuned = false; // STRATA_PF_FP8_AUTOTUNE timed this entry; false is the single heuristic
    };
    std::unordered_map<AlgoCacheKey, AlgoCacheVal, AlgoCacheKeyHash> algo_cache_;
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP)
    // STRATA_QWEN4_PF_W8I8: Zone-2 hybrid per-row INT8 (N > K) + exact FP16 (K >= N) dense prefill cache.
    struct W8IEntry {
        const void* p;
        int type;
        int64_t n, k;
        int8_t* d;
        float* scale_w;
        int64_t total_bytes;
        int k_grp = 0;  // 0: per-row full-K scale [N]; 256: per-K_GRP=256 group scale [K/256, N]
    };
    std::vector<W8IEntry> w8i_;
    struct WCatI8Entry {
        const void* p1;
        const void* p2;
        int t1, t2;
        int64_t n1, n2, k;
        int8_t* d;
        float* scale_w;
        int64_t total_bytes;
        int k_grp;
    };
    std::vector<WCatI8Entry> wcat_i8_;
    int64_t wcat_i8_used_ = 0;
    int64_t w8i_used_ = 0;
    int w8i_mode_ = -1; // -1: unread, 0: off, 1: hybrid (N>K W8I8 + K>=N W16), 2: all W8I8
    int w8i_g3_mode_ = -1; // -1: unread, 0: off, 1: STRATA_QWEN4_PF_W8I8_G3 (GPU 3 all-W8I8 mode=2)
    int w8i_t256_mode_ = -1; // -1: unread, 0: off, 1: T>=256 all-GPU W8I8 (skip Zone-2 w16_ for shape_i8_ok), 2: keep w16_
    struct W16SkipKey {
        const void* p;
        int type;
        int64_t n, k;
    };
    std::vector<W16SkipKey> w16_skipped_;
    int64_t w16_skipped_bytes_ = 0;
    uint64_t fb_boot_eff_ = 0;
    bool fb_boot_eff_set_ = false;
    int64_t w8_phys_used_ = 0;
    int64_t w8_scale_alloc_bytes_ = 0;
    int64_t w16_phys_used_ = 0;
    bool w8i_logged_ = false;
    bool w8i_frozen_ = false;
    bool w8i_ignore_zone2_ = false;
    static constexpr int64_t kW8IReserve = 800ll << 20;
    int8_t* d_x_i8_ = nullptr;
    int64_t d_x_i8_bytes_ = 0;
    float* d_sx_i8_ = nullptr;
    size_t d_sx_i8_cap_ = 0;
    uint64_t x_i8_gen_ = 0;
    bool x_i8_padded_ = false;
    struct I8AlgoKey {
        int64_t n, k, ldy, t_pad;
        bool operator==(const I8AlgoKey& o) const noexcept {
            return n == o.n && k == o.k && ldy == o.ldy && t_pad == o.t_pad;
        }
    };
    struct I8AlgoKeyHash {
        size_t operator()(const I8AlgoKey& x) const noexcept {
            uint64_t h = (uint64_t) x.n ^ ((uint64_t) x.k << 16) ^ ((uint64_t) x.ldy << 32) ^
                         ((uint64_t) x.t_pad * 0x9ddfea08eb382d69ULL);
            h ^= h >> 33;
            h *= 0xff51afd7ed558ccdULL;
            h ^= h >> 33;
            return (size_t) h;
        }
    };
    std::unordered_map<I8AlgoKey, AlgoCacheVal, I8AlgoKeyHash> lt_i8_plans_;
    // STRATA_QWEN4_PF_HC_FP8=1|2: per-GPU pre-quantized INT8 cache for tiny hc_down/hc_up matrices.
    struct HcI8Entry {
        const void* key;
        int64_t n, k;
        int k_grp;
        int8_t* d;
        float* scale_w;
        int64_t total_bytes;
    };
    std::vector<HcI8Entry> hc_i8_;
    int64_t hc_i8_used_ = 0;
    bool hc_i8_frozen_ = false;
    int64_t hc_i8_min_free_bytes_ = 768ll << 20;
    static constexpr int64_t kHcI8MaxBudgetBytes = 96ll << 20;
#endif
    void* hipblaslt_state_ = nullptr;
    void* rocblas_state_ = nullptr;   // HIP: the rocBLAS solution table of f16_inplace (STRATA_ROCBLAS_TUNING)
    void* mxfp8_state_ = nullptr;     // CUDA 12.8+ sm_120+: cuBLASLt MXFP8 (VEC32_UE8M0) dense prefill state
#ifdef STRATA_RTX30_CUDA
    void* ampere_i8_state_ = nullptr; // CUDA 12.8+ sm_86 (STRATA_RTX30_Q4=1 fast): cuBLASLt INT8 / 16F dense prefill state
    uint64_t x_epoch_ = 1;            // Bumped at every HC step boundary, rebind, and set_stream
    // Shared packed Q8_1 activation cache for dense_i8_tc_prefill_from_q8 (reused only within same HC step)
    void* q81_buf_ = nullptr;
    size_t q81_cap_ = 0;
    const uint16_t* q81_x_ = nullptr;
    int64_t q81_T_ = 0;
    int64_t q81_K_ = 0;
    uint64_t q81_epoch_ = 0;
    void* q81_stream_ = nullptr;
#endif  // STRATA_RTX30_CUDA
    bool f16_io_ = false;
    /// cuBLAS 12 answers the default FP16 algorithm of a few (N, K) shapes with CUBLAS_STATUS_INTERNAL_ERROR once
    /// another CUDA device in the process has initialized its context (issue #1650, Turing + Pascal).  A fixed
    /// algorithm (ALGO2) survives that state, but is markedly slower for the wide shapes, so only the shapes that
    /// fail move, and they are remembered here ((K << 32) | N, up to kF16AlgoSlots).  CUDA only.
    static constexpr int kF16AlgoSlots = 32;
    int64_t f16_algo_shape_[kF16AlgoSlots] = {};
    int f16_algo_n_ = 0;
    // RDNA2 (gfx103x, HIP): the product as an SGEMM on FP32 copies (tc_w_, tc_x_); false: the native call runs (gemm.cu)
    bool rdna2_sgemm(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                     float beta, bool bf16);
    // below sm_80: FP16 (Pascal: fp32) copies of a BF16 product's weight and activation slice (Gemm::bf16);
    // RDNA2: FP32 copies of the weight and an activation slice (Gemm::rdna2_sgemm)
    uint16_t* tc_w_ = nullptr;
    int64_t tc_w_elems_ = 0;
    uint16_t* tc_x_ = nullptr;
    int64_t tc_x_elems_ = 0;
    bool native_mmq(const uint16_t* X, int ggml_type, const void* W_blocks, float* Y, int64_t T, int64_t N, int64_t K,
                    int64_t ldy);
    /// A padded X (ldx > K) that no kernel above took: its T rows copied to a contiguous FP16 buffer of stride K, grown
    /// as needed; nullptr when the allocation or the copy failed (then the caller reports it).  The padded product is
    /// the gfx11 matrix cores' (STRATA_PF_PAD), so this is the path of another card whose activations arrived padded.
    const uint16_t* unpad_x(const uint16_t* X, int64_t T, int64_t K, int64_t ldx);
    uint16_t* unpadded_x_ = nullptr;
    int64_t unpadded_x_elems_ = 0;
    void* mmq_ctx_ = nullptr;
    void* mmq_buf_ = nullptr;
    bool mmq_failed_ = false;
    /// Y = X . W^T with FP16 out, written into Y's own rows and widened there (no buffer): prompt_f16() only.
    void f16_inplace(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy);
    bool mxfp8_nocache_ = false;
};

/// Pascal, opt-in: Gemm::f16's large dense shapes as cublasSgemm on FP32 copies (gemm.cu; bitwise the FP16 call's
/// result at the sizes it takes with the cuBLAS it was measured on).  0 off, 1 on (any card), -1 the default
/// (STRATA_DENSE_F32=1 on compute capability 6.x, else off).  For gemm_f32_parity; a no-op outside the experimental
/// CUDA 12 build.
void gemm_set_dense_f32(int mode);

/// HIP on gfx103x (RDNA2), for the current device: rocBLAS's tuned GEMMs there are FP16 in -> FP16 out only (FP16 or
/// BF16 in -> FP32 out runs ~6x slower), so the prompt path's 16-bit GEMMs run in FP16 (Gemm::set_f16_io,
/// set_act_f16).  Cached per device (a layer split can mix cards).  STRATA_HIP_PROMPT_F16=0/1 overrides.
bool prompt_f16();

/// STRATA_DEQUANT_SIDE=1: the prompt path's dense-weight dequant on a side stream with a second GEMM scratch
/// (Gemm::set_dequant_side; the prompt path takes the scratch from its borrowed region when this is on).  Off by
/// default; always off on HIP (its padded / MMQ paths use the scratch on the compute stream without the events).
bool gemm_dequant_side();



}  // namespace strata::prefill
