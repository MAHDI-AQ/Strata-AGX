#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include "strata/core/native_fp8.hpp"

namespace strata::kernels {
struct BitplaneHeadHandle;
#ifdef STRATA_Q4_OPT
struct SamplerParams;
struct SamplerSlotRow;
#endif
}

namespace strata::core {

/// Opt-in native output projection. Uploads unchanged GGUF blocks once at startup and owns its
/// activation scratch. The normal canonical head remains available for numerical A/B comparisons.
/// Plan v0.3 P6: any type the native MMVQ takes (Q5_K in the Q2_0 / IQ3_XXS files, IQ4_XS in IQ2_XS).
/// `load` takes the model's shards (strata::gguf_split_paths): the architecture is checked on the first, the
/// tensor is read from the shard that holds it.
class NativeHead {
public:
    NativeHead() = default;
    ~NativeHead();
    NativeHead(const NativeHead&) = delete;
    NativeHead& operator=(const NativeHead&) = delete;

    bool load(const std::vector<std::string>& shards, int64_t n_in, int64_t n_out, std::string& err, int peer_device = -1);
    void unload();
    /// Moves the loaded weights from VRAM to mapped pinned host memory (a card too short for it: every logits row then reads them over PCIe).  False: not loaded, already
    /// on the host, or a repacked layout that stays in VRAM.
    bool to_host(std::string& err);
    bool on_host() const { return host_ != nullptr; }
    bool run(const float* mixed, float* logits, void* stream, std::string& err) const;
    bool is_fp8() const { return fp8_.enabled; }
    bool run_fp8(const float* mixed, float* logits, int32_t* out_tokens, int T, void* stream, std::string& err, float temperature = 0.0f, bool spec_gumbel = false, uint64_t seed = 0, uint64_t counter = 0, bool requires_dram_logits = false) const;
    uint64_t weight_bytes() const { return bytes_; }
    bool loaded() const { return weights_ != nullptr || fp8_.enabled; }
    /// Plan v0.3 P6: the GGUF blocks, for the verify window's multi-column head.
    const void* weights() const { return weights_; }
    const void* scratch() const { return scratch_; }   ///< the activation scratch the head's GEMV reads (captured with the weights)
    int type() const { return type_; }
    /// The device whose memory holds the weights (the one current when `load` ran; -1 before).
    int device() const { return device_; }
    /// Bytes of one vocabulary row.
    size_t row_bytes() const { return n_out_ > 0 ? (size_t) (bytes_ / (uint64_t) n_out_) : 0; }
    /// Exact 2-stage bit-plane LM head handle (Q8_0 / Q6_K on sm_80+; nullptr if unavailable or disabled).
    strata::kernels::BitplaneHeadHandle* bitplane() const { return bitplane_; }
    /// 50/50 P2P output head split across primary `device()` and `peer_device()` (STRATA_PEER_HEAD_SPLIT=1).
    bool is_split() const { return peer_weights_ != nullptr; }
#ifdef STRATA_Q4_OPT
    /// True when the split head uses non-P2P pinned-host bounce (STRATA_QWEN4_SPLIT_HEAD_HOST=1).
    bool is_host_bounce_split() const { return peer_host_bounce_; }
    /// True when this split head supports the Zero-DRAM BM=64 Top-64 epilogue (Q6_K or Q5_K, nb0+nb1 <= 64).
    bool supports_zero_dram_topk() const noexcept;
    /// Pre-allocate dist-topk candidate & penalty-table buffers and kernel scratch outside CUDA graph capture.
    bool prepare_zero_dram_topk(int max_t) const;
    /// Stage per-row compact penalty tables (penalty_last_n <= 64) into pre-allocated VRAM on device_ and
    /// peer_device_ BEFORE launching a captured Zero-DRAM split-head graph (outside capture).
    /// Pass params_host == nullptr to clear all rows (no penalties active).
    bool stage_zero_dram_penalties(const strata::kernels::SamplerParams* params_host,
                                   const int32_t* const* row_hists_host,
                                   const int* row_hist_lens,
                                   int T, void* stream0) const;
    /// Stage uniform solo penalty tables from a device-resident history buffer [T, hist_len] on device_.
    bool stage_zero_dram_penalties_from_dev_hist(const strata::kernels::SamplerParams& sp,
                                                 const int32_t* dev0_hist, int hist_len,
                                                 int T, void* stream0) const;
#endif
    int peer_device() const { return peer_device_; }
    int split_rows0() const { return split_rows0_; }
    int split_rows1() const { return split_rows1_; }
    int max_split_t() const { return max_split_t_; }
    const void* peer_weights() const { return peer_weights_; }
    bool gather_rows(const int32_t* vocab_host, int64_t n_rows, int dst_dev, uint8_t* dst, std::string& err) const;
    void run_verify_split(const void* xq, void* xil, float* head_logits_dev0, int h0, int HT, bool use_il,
                          void* arg_scratch0, int32_t* m_out_row, uint32_t* m_nf_row, void* stream0
#ifdef STRATA_Q4_OPT
                          , bool skip_argmax = false, bool zero_dram_topk = false, bool* zero_dram_used = nullptr
#endif
                          ) const;
    void materialize_logits(float* head_logits_dev0, int T, void* stream0) const;
#ifdef STRATA_Q4_OPT
    /// Distributed greedy argmax across both split-head GPUs without materializing full FP32 logits.
    void run_split_argmax(const float* head_logits_dev0, int T, void* arg_scratch0, int32_t* out_dev,
                          void* stream0) const;
    /// Distributed split-head Top-K (k <= 64) for heterogeneous slot rows (sampled and/or greedy +
    /// optional penalties). Returns false (clean fallback to materialize_logits) whenever top_k > 64,
    /// logit_bias != nullptr, nb0 + nb1 > 64, or non-split sampler paths are active.
    bool sample_split_dist_topk_slots(const float* head_logits_dev0, int T,
                                      const strata::kernels::SamplerSlotRow* rows_host, int n_rows,
                                      const int32_t* host_hist, const int32_t* dev0_hist_base, int hist_stride,
                                      int32_t* out_dev, void* stream0, void* merged_topk_out = nullptr) const;
    /// Distributed split-head Top-K for uniform-parameter solo verify windows.
    bool sample_split_dist_topk_uniform(const float* head_logits_dev0, int T,
                                        const int32_t* dev0_hist, int hist_len,
                                        const strata::kernels::SamplerParams& p, int32_t* out_dev,
                                        void* stream0, void* merged_topk_out = nullptr) const;
    /// Distributed split-head Top-K for speculative rejection / proposal verification.
    bool sample_split_dist_topk_spec(const float* head_logits_dev0, int T,
                                     const int32_t* dev0_hist, int hist_len,
                                     const strata::kernels::SamplerParams& p,
                                     const int32_t* dtok, const int32_t* qbuf, int n_q, bool augmented,
                                     int32_t* out_dev, void* stream0) const;
#endif
#ifdef STRATA_RTX30_CUDA
    /// Lazily build exact bit-plane LM head after expert residency is known (only if >= min_free_bytes VRAM free).
    bool ensure_bitplane(uint64_t min_free_bytes = 2048ull << 20) const;
#endif  // STRATA_RTX30_CUDA

private:
    void* weights_ = nullptr;
    void* host_ = nullptr;   // the pinned host buffer weights_ aliases when the head did not fit in VRAM
    void* scratch_ = nullptr;
#ifdef STRATA_RTX30_CUDA
    mutable strata::kernels::BitplaneHeadHandle* bitplane_ = nullptr;
#else  // not STRATA_RTX30_CUDA: the base text
    strata::kernels::BitplaneHeadHandle* bitplane_ = nullptr;
#endif  // STRATA_RTX30_CUDA
    uint64_t bytes_ = 0;
    int n_in_ = 0, n_out_ = 0;
    int type_ = -1;
    int device_ = -1;
    NativeHeadFp8State fp8_;
    int peer_device_ = -1;
    int split_rows0_ = 0, split_rows1_ = 0, max_split_t_ = 0;
    void* peer_weights_ = nullptr;
    void* peer_stream_ = nullptr;
    void* ev_in_ = nullptr;
    void* ev_done_ = nullptr;
    uint8_t *peer_xq_ = nullptr, *peer_xil_ = nullptr;
    float* peer_logits_ = nullptr;
    uint8_t* peer_arg_scratch_ = nullptr;
    float *max_val0_ = nullptr, *max_val1_ = nullptr, *peer_max_val_ = nullptr;
    int32_t *max_idx0_ = nullptr, *max_idx1_ = nullptr, *peer_max_idx_ = nullptr;
    uint32_t *nf1_ = nullptr, *peer_nf_ = nullptr;
#ifdef STRATA_Q4_OPT
    friend struct NativeHeadSplitTestPeer;
    bool init_host_bounce_split_from_raw(int dev0, int peer_device, const uint8_t* raw, int type, int n_in, int n_out,
                                         uint64_t bytes, bool allow_same_device = false);
    bool ensure_dist_topk_buffers(int n_rows, int nb0, int nb1, size_t hist_elems) const;
    bool run_dist_split_part_halves(const float* head_logits_dev0, int T,
                                    const strata::kernels::SamplerSlotRow* rows_host, int n_rows,
                                    const int32_t* host_hist, const int32_t* dev0_hist_base, int hist_stride,
                                    int& nb0_out, int& nb1_out, int& k_stride_out, void* stream0) const;
    bool peer_host_bounce_ = false;
    uint8_t* h_xq_ = nullptr;
    uint8_t* h_meta_buf_ = nullptr;
    uint8_t* meta_buf0_ = nullptr;
    uint8_t* peer_meta_buf_ = nullptr;
    size_t meta_buf_bytes_ = 0;
    float* h_peer_logits_ = nullptr;
    mutable void* dist_cand0_ = nullptr;
    mutable void* dist_cand1_ = nullptr;
    mutable void* dist_peer_cand_ = nullptr;
    mutable void* h_dist_peer_cand_ = nullptr;
    mutable size_t dist_cand_rows_cap_ = 0;
    mutable int dist_nb0_cap_ = 0;
    mutable int dist_nb1_cap_ = 0;
    mutable void* dist_rows0_ = nullptr;
    mutable void* dist_peer_rows_ = nullptr;
    mutable void* h_dist_rows0_ = nullptr;
    mutable void* h_dist_peer_rows_ = nullptr;
    mutable size_t dist_rows_cap_ = 0;
    mutable int32_t* dist_peer_hist_ = nullptr;
    mutable int32_t* h_dist_peer_hist_ = nullptr;
    mutable size_t dist_hist_cap_ = 0;
    mutable void* ev_dist_host_done_ = nullptr;
    mutable bool dist_host_busy_ = false;
    static constexpr int kZdPenRingSlots = 4;
    struct ZdPenRowSig {
        int penalty_last_n = 0;
        float penalty_repeat = 1.0f;
        float penalty_freq = 0.0f;
        float penalty_present = 0.0f;
    };
    mutable void* zd_pen0_ = nullptr;
    mutable void* zd_pen_peer_ = nullptr;
    mutable void* h_zd_pen_ring_ = nullptr;
    mutable void* ev_zd_pen_prev_ = nullptr;
    mutable void* ev_zd_pen_peer_ = nullptr;
    mutable void* ev_zd_pen_slot_done_[kZdPenRingSlots] = {};
    mutable bool zd_pen_slot_busy_[kZdPenRingSlots] = {};
    mutable int zd_pen_ring_idx_ = 0;
    mutable int zd_pen_staged_t_ = 0;
    mutable uint32_t zd_pen_staged_params_mask_ = 0u;
    mutable ZdPenRowSig zd_pen_staged_sig_[16] = {};
    mutable bool zd_pen_device_zeroed_ = false;
#endif
};

/// Plan v0.3 P6: `token_embd.weight` in its GGUF form (the IQ model files), in mapped pinned host memory: a row
/// is read over PCIe per token, so the table costs no VRAM.  `embed_row`, the verify window and the MTP drafter
/// use it instead of the canonical table when it is set (`set_native_embed`).  `STRATA_EMBED_VRAM=1` places the
/// same bytes in VRAM instead (slow PCIe links); the gathers read `dev_` either way.
class NativeEmbed {
public:
    NativeEmbed() = default;
    ~NativeEmbed();
    NativeEmbed(const NativeEmbed&) = delete;
    NativeEmbed& operator=(const NativeEmbed&) = delete;
    bool load(const std::vector<std::string>& shards, int64_t n_embd, int64_t n_vocab, std::string& err);
    /// Rows for device token ids.
    void gather_dev(const int32_t* tokens, int64_t n_tok, float* out, void* stream) const;
    /// One row for a host token id.
    void gather_one(int64_t token, float* out, void* stream) const;
    bool is_fp8() const { return fp8_.enabled; }
    bool run_fused_hc(const int32_t* tokens, int32_t num_tokens, void* out_main, void* out_res, void* out_hc, void* stream, std::string& err) const;
    uint64_t bytes() const { return bytes_; }
    int type() const { return type_; }
    /// The table was placed in VRAM (STRATA_EMBED_VRAM=1, or the pinned / alias fallbacks) rather than mapped.
    bool in_vram() const { return (dev_ != nullptr && host_ == nullptr) || fp8_.enabled; }
    /// Ensure a device-local replica exists on `dev` (zero-P2P host-staged copy when in_vram() and host_ == nullptr).
    bool ensure_device(int dev, std::string& err) const;
    const void* device_ptr(int dev) const;

private:
    static constexpr int kMaxDevices = 16;
    void* host_ = nullptr;
    const void* dev_ = nullptr;
    int primary_dev_ = -1;
    mutable const void* dev_weights_[kMaxDevices]{};
    uint64_t bytes_ = 0;
    size_t row_ = 0;
    int64_t n_embd_ = 0, n_vocab_ = 0;
    int type_ = -1;
    NativeEmbedFp8State fp8_;
};
void set_native_embed(const NativeEmbed* e);
const NativeEmbed* native_embed();

}  // namespace strata::core
