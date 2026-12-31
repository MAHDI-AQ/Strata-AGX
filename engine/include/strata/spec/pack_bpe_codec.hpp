// include/strata/spec/pack_bpe_codec.hpp - self-contained Qwen4/GPT-2 pack BPE codec for ShadowCodec.
//
// Loads <pack>/tokenizer/{tokenizer.json, vocab.json} eagerly (~25-35 ms once per engine process) so piece() and
// decode() are O(1)/zero-overhead, and parses merges.txt lazily inside std::call_once on the first encode() call so
// non-JSON / non-diff sessions spend 0 ms and 0 bytes on merges.
#pragma once

#include "strata/spec/suffix_drafter.hpp"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::spec {

class PackBpeCodec {
public:
    PackBpeCodec() = default;

    /// Load tokenizer.json + vocab.json from either <pack_dir> (containing tokenizer/) or <tok_dir> directly.
    bool load(const std::string& pack_or_tok_dir, std::string& err);
    /// Load vocab & merges directly from memory (for in-process GGUF/HF/Python tokenizers).
    /// merge_quads is 4 * n_merges uint32_t values: [left_id, right_id, rank, merged_id].
    bool load_from_memory(
        const char* const* tokens,
        const uint32_t* token_lens,
        size_t n_tokens,
        const uint32_t* merge_quads,
        size_t n_merges,
        bool ignore_merges,
        bool pre_qwen35);
    /// Optionally override non-ASCII (\p{L}, \p{M}, \p{N}, \s) sorted [lo, hi] range tables
    /// so C++ pre-tokenization matches the host Python `regex` Unicode database identically.
    bool set_unicode_ranges(
        const uint32_t* l_pairs, size_t n_l_pairs,
        const uint32_t* m_pairs, size_t n_m_pairs,
        const uint32_t* n_pairs, size_t n_n_pairs,
        const uint32_t* s_pairs, size_t n_s_pairs);
    /// Eagerly parse merges.txt ahead of decode so the first encode() never stalls inside a timed decode loop.
    bool preload_merges() const;

    bool ready() const { return ready_; }
    bool ignore_merges() const { return ignore_merges_; }
    size_t vocab_size() const { return id_to_bpe_.size(); }

    /// Zero-alloc O(1) GPT-2 byte-level piece lookup for token id.
    bool piece(int32_t id, const char** data, size_t* len) const;
    /// Decode token IDs -> raw UTF-8 bytes.
    bool decode(const int32_t* ids, size_t n, std::string& out) const;
    /// Encode raw UTF-8 bytes -> token IDs using Qwen4/Qwen3.5 pre-tokenizer + ignore_merges + min-heap BPE.
    bool encode(const char* data, size_t len, std::vector<int32_t>& out) const;

    /// Build a ShadowCodec callback view bound to this PackBpeCodec (must outlive any attached SuffixDrafter).
    ShadowCodec shadow_codec() const;

private:
    struct MergeEntry {
        uint64_t key = 0;         // (uint64_t(uint32_t(left_id)) << 32) | uint32_t(right_id); empty if rank == kEmpty
        uint32_t rank = kEmpty;
        int32_t merged_id = -1;
        static constexpr uint32_t kEmpty = 0xffffffffu;
    };

    void ensure_merges() const;
    const MergeEntry* find_merge(int32_t a, int32_t b) const;
    void bpe_encode_piece(const char* data, size_t len, std::vector<int32_t>& out) const;
    size_t match_pre_at_codec(const std::vector<uint32_t>& c, size_t i) const;
    bool is_L_cp(uint32_t cp) const;
    bool is_M_cp(uint32_t cp) const;
    bool is_N_cp(uint32_t cp) const;
    bool is_S_cp(uint32_t cp) const;

    bool ready_ = false;
    bool merges_loaded_ = false;
    bool ignore_merges_ = true;
    bool pre_qwen35_ = true;       // include \p{M} combining marks (qwen4 / qwen35)
    bool has_custom_uni_ = false;
    std::vector<uint32_t> uni_l_;  // flat [lo0, hi0, lo1, hi1, ...]
    std::vector<uint32_t> uni_m_;
    std::vector<uint32_t> uni_n_;
    std::vector<uint32_t> uni_s_;
    std::string merges_path_;
    std::string byte_to_bpe_[256];
    int32_t byte_to_id_[256]{};
    std::vector<std::string> id_to_bpe_;
    std::vector<std::string> id_to_utf8_;
    std::unordered_map<std::string, int32_t> bpe_to_id_;

    mutable std::once_flag merges_once_;
    mutable std::vector<MergeEntry> merges_tab_;
    mutable size_t merges_mask_ = 0;
};

}  // namespace strata::spec

#if defined(_WIN32)
#  if defined(STRATA_BPE_BUILD_SHARED)
#    define STRATA_BPE_API __declspec(dllexport)
#  else
#    define STRATA_BPE_API
#  endif
#else
#  if defined(STRATA_BPE_BUILD_SHARED)
#    define STRATA_BPE_API __attribute__((visibility("default")))
#  else
#    define STRATA_BPE_API
#  endif
#endif

extern "C" {

STRATA_BPE_API int32_t strata_bpe_abi_version(void);
STRATA_BPE_API void* strata_bpe_create_from_dir(const char* dir_path, char* err_buf, size_t err_cap);
STRATA_BPE_API void* strata_bpe_create_from_memory(
    const char* const* tokens,
    const uint32_t* token_lens,
    size_t n_tokens,
    const uint32_t* merge_quads,
    size_t n_merges,
    int ignore_merges,
    int pre_qwen35);
STRATA_BPE_API void strata_bpe_destroy(void* handle);
STRATA_BPE_API int32_t strata_bpe_set_unicode_ranges(
    void* handle,
    const uint32_t* l_pairs, size_t n_l_pairs,
    const uint32_t* m_pairs, size_t n_m_pairs,
    const uint32_t* n_pairs, size_t n_n_pairs,
    const uint32_t* s_pairs, size_t n_s_pairs);
/// Encode a single PLAIN UTF-8 chunk (caller MUST pre-split all special/added tokens first!).
/// Returns token count (>= 0) on success, or -1 on error. If return > out_cap, no out_ids overflow occurs.
STRATA_BPE_API int64_t strata_bpe_encode_plain(
    void* handle,
    const char* utf8_data,
    size_t utf8_len,
    int32_t* out_ids,
    size_t out_cap);

}  // extern "C"
