// src/spec/pack_bpe_codec.cpp - see include/strata/spec/pack_bpe_codec.hpp.
#include "strata/spec/pack_bpe_codec.hpp"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <queue>
#include <string_view>

namespace strata::spec {
namespace {

#include "pack_bpe_unicode.inc"

uint64_t mix64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    return x ^ (x >> 33);
}

template <size_t N>
bool in_ranges(const uint32_t (&r)[N][2], uint32_t cp) {
    size_t lo = 0, hi = N;
    while (lo < hi) {
        const size_t mid = (lo + hi) >> 1;
        if (cp < r[mid][0]) hi = mid;
        else if (cp > r[mid][1]) lo = mid + 1;
        else return true;
    }
    return false;
}

bool in_vec_ranges(const std::vector<uint32_t>& r, uint32_t cp) {
    size_t lo = 0, hi = r.size() >> 1;
    while (lo < hi) {
        const size_t mid = (lo + hi) >> 1;
        const uint32_t a = r[mid * 2];
        const uint32_t b = r[mid * 2 + 1];
        if (cp < a) hi = mid;
        else if (cp > b) lo = mid + 1;
        else return true;
    }
    return false;
}

inline bool is_L(uint32_t c) {
    if (c < 0x80u) return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
    return in_ranges(kBpeUniL, c);
}
inline bool is_M(uint32_t c) {
    if (c < 0x80u) return false;
    return in_ranges(kBpeUniM, c);
}
inline bool is_N(uint32_t c) {
    if (c < 0x80u) return c >= '0' && c <= '9';
    return in_ranges(kBpeUniN, c);
}
inline bool is_S(uint32_t c) {
    if (c < 0x80u) return c == ' ' || (c >= 0x09u && c <= 0x0du) || (c >= 0x1cu && c <= 0x1fu);
    return in_ranges(kBpeUniS, c);
}
inline bool is_crlf(uint32_t c) { return c == '\r' || c == '\n'; }

void append_utf8(uint32_t cp, std::string& s) {
    if (cp < 0x80u) {
        s.push_back((char) cp);
    } else if (cp < 0x800u) {
        s.push_back((char) (0xC0u | (cp >> 6)));
        s.push_back((char) (0x80u | (cp & 0x3Fu)));
    } else if (cp < 0x10000u) {
        s.push_back((char) (0xE0u | (cp >> 12)));
        s.push_back((char) (0x80u | ((cp >> 6) & 0x3Fu)));
        s.push_back((char) (0x80u | (cp & 0x3Fu)));
    } else {
        s.push_back((char) (0xF0u | (cp >> 18)));
        s.push_back((char) (0x80u | ((cp >> 12) & 0x3Fu)));
        s.push_back((char) (0x80u | ((cp >> 6) & 0x3Fu)));
        s.push_back((char) (0x80u | (cp & 0x3Fu)));
    }
}

bool read_file_all(const std::string& path, std::string& out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    const std::streamoff sz = f.tellg();
    if (sz < 0) return false;
    out.resize((size_t) sz);
    f.seekg(0, std::ios::beg);
    if (sz > 0 && !f.read(out.data(), sz)) return false;
    return true;
}

int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

bool parse_hex4(const char* p, const char* end, uint32_t& out) {
    if (end - p < 4) return false;
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
        const int h = hex_val(p[i]);
        if (h < 0) return false;
        v = (v << 4) | (uint32_t) h;
    }
    out = v;
    return true;
}

bool parse_json_string(const char*& p, const char* end, std::string& out) {
    if (p >= end || *p != '"') return false;
    ++p;
    out.clear();
    while (p < end) {
        const char c = *p++;
        if (c == '"') return true;
        if (c != '\\') {
            out.push_back(c);
            continue;
        }
        if (p >= end) return false;
        const char esc = *p++;
        switch (esc) {
        case '"': out.push_back('"'); break;
        case '\\': out.push_back('\\'); break;
        case '/': out.push_back('/'); break;
        case 'b': out.push_back('\b'); break;
        case 'f': out.push_back('\f'); break;
        case 'n': out.push_back('\n'); break;
        case 'r': out.push_back('\r'); break;
        case 't': out.push_back('\t'); break;
        case 'u': {
            uint32_t cp = 0;
            if (!parse_hex4(p, end, cp)) return false;
            p += 4;
            if (cp >= 0xD800u && cp <= 0xDBFFu && end - p >= 6 && p[0] == '\\' && p[1] == 'u') {
                uint32_t lo = 0;
                if (parse_hex4(p + 2, end, lo) && lo >= 0xDC00u && lo <= 0xDFFFu) {
                    p += 6;
                    cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                }
            }
            append_utf8(cp, out);
            break;
        }
        default:
            return false;
        }
    }
    return false;
}

void skip_ws(const char*& p, const char* end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p;
}

void decode_utf8_lossless(const char* s, size_t n, std::vector<uint32_t>& cps, std::vector<size_t>& offs) {
    cps.clear();
    offs.clear();
    cps.reserve(n);
    offs.reserve(n + 1);
    size_t i = 0;
    while (i < n) {
        offs.push_back(i);
        const uint8_t b0 = (uint8_t) s[i];
        if (b0 < 0x80u) {
            cps.push_back(b0);
            ++i;
            continue;
        }
        uint32_t cp = 0;
        size_t need = 0;
        uint32_t min_cp = 0;
        if ((b0 & 0xE0u) == 0xC0u) { cp = b0 & 0x1Fu; need = 2; min_cp = 0x80u; }
        else if ((b0 & 0xF0u) == 0xE0u) { cp = b0 & 0x0Fu; need = 3; min_cp = 0x800u; }
        else if ((b0 & 0xF8u) == 0xF0u) { cp = b0 & 0x07u; need = 4; min_cp = 0x10000u; }
        bool ok = need > 0 && i + need <= n;
        for (size_t k = 1; ok && k < need; ++k) {
            const uint8_t bk = (uint8_t) s[i + k];
            if ((bk & 0xC0u) != 0x80u) ok = false;
            cp = (cp << 6) | (bk & 0x3Fu);
        }
        if (ok && cp >= min_cp && cp <= 0x10FFFFu && !(cp >= 0xD800u && cp <= 0xDFFFu)) {
            cps.push_back(cp);
            i += need;
        } else {
            cps.push_back(0x110000u + b0);
            ++i;
        }
    }
    offs.push_back(n);
}

size_t match_pre_at(const std::vector<uint32_t>& c, size_t i, bool with_m) {
    const size_t n = c.size();
    auto is_lm = [&](uint32_t cp) { return is_L(cp) || (with_m && is_M(cp)); };
    auto is_other = [&](uint32_t cp) { return !is_S(cp) && !is_lm(cp) && !is_N(cp); };

    if (c[i] == '\'' && i + 1 < n) {
        const uint32_t a = c[i + 1];
        if (a == 's' || a == 'S' || a == 't' || a == 'T' || a == 'm' || a == 'M' || a == 'd' || a == 'D')
            return i + 2;
        if (i + 2 < n) {
            const uint32_t b = c[i + 2];
            if ((a == 'r' || a == 'R') && (b == 'e' || b == 'E')) return i + 3;
            if ((a == 'v' || a == 'V') && (b == 'e' || b == 'E')) return i + 3;
            if ((a == 'l' || a == 'L') && (b == 'l' || b == 'L')) return i + 3;
        }
    }
    {
        size_t k = i;
        if (!is_crlf(c[i]) && !is_L(c[i]) && !is_N(c[i]) && i + 1 < n && is_lm(c[i + 1])) k = i + 1;
        if (k < n && is_lm(c[k])) {
            while (k < n && is_lm(c[k])) ++k;
            return k;
        }
    }
    if (is_N(c[i])) return i + 1;
    {
        size_t k = i;
        if (c[i] == ' ' && i + 1 < n && is_other(c[i + 1])) k = i + 1;
        if (k < n && is_other(c[k])) {
            while (k < n && is_other(c[k])) ++k;
            while (k < n && is_crlf(c[k])) ++k;
            return k;
        }
    }
    size_t w = i;
    while (w < n && is_S(c[w])) ++w;
    if (w == i) return i + 1;
    for (size_t k = w; k > i; --k)
        if (is_crlf(c[k - 1])) return k;
    if (w == n) return w;
    if (w - i >= 2) return w - 1;
    return w;
}

bool decode_bpe_str_to_utf8(const std::string& bpe, const int16_t (&uni_to_byte)[512], std::string& out) {
    out.clear();
    out.reserve(bpe.size());
    size_t i = 0;
    const size_t n = bpe.size();
    while (i < n) {
        const uint8_t b0 = (uint8_t) bpe[i];
        uint32_t cp = 0;
        size_t step = 1;
        if (b0 < 0x80u) {
            cp = b0;
        } else if ((b0 & 0xE0u) == 0xC0u && i + 1 < n) {
            cp = ((uint32_t) (b0 & 0x1Fu) << 6) | ((uint8_t) bpe[i + 1] & 0x3Fu);
            step = 2;
        } else {
            return false;
        }
        if (cp >= 512u || uni_to_byte[cp] < 0) return false;
        out.push_back((char) uni_to_byte[cp]);
        i += step;
    }
    return true;
}

}  // namespace

bool PackBpeCodec::load(const std::string& pack_or_tok_dir, std::string& err) {
    namespace fs = std::filesystem;
    ready_ = false;
    fs::path dir(pack_or_tok_dir);
    if (fs::exists(dir / "tokenizer" / "vocab.json")) dir = dir / "tokenizer";
    const fs::path vocab_path = dir / "vocab.json";
    if (!fs::exists(vocab_path)) {
        err = "PackBpeCodec: vocab.json not found in " + dir.string();
        return false;
    }
    merges_path_ = (dir / "merges.txt").string();

    ignore_merges_ = true;
    pre_qwen35_ = true;
    std::string meta;
    if (read_file_all((dir / "tokenizer.json").string(), meta)) {
        if (meta.find("\"ignore_merges\": false") != std::string::npos ||
            meta.find("\"ignore_merges\":false") != std::string::npos) {
            ignore_merges_ = false;
        }
        if (meta.find("\"pre\": \"qwen2\"") != std::string::npos ||
            meta.find("\"pre\":\"qwen2\"") != std::string::npos) {
            pre_qwen35_ = false;
        }
    }

    bool kept[256]{};
    uint32_t cp_of[256]{};
    for (int b = 0x21; b <= 0x7E; ++b) { kept[b] = true; cp_of[b] = (uint32_t) b; }
    for (int b = 0xA1; b <= 0xAC; ++b) { kept[b] = true; cp_of[b] = (uint32_t) b; }
    for (int b = 0xAE; b <= 0xFF; ++b) { kept[b] = true; cp_of[b] = (uint32_t) b; }
    int extra = 0;
    for (int b = 0; b < 256; ++b) {
        if (!kept[b]) cp_of[b] = (uint32_t) (256 + extra++);
    }
    int16_t uni_to_byte[512];
    for (int i = 0; i < 512; ++i) uni_to_byte[i] = -1;
    for (int b = 0; b < 256; ++b) {
        byte_to_bpe_[b].clear();
        append_utf8(cp_of[b], byte_to_bpe_[b]);
        uni_to_byte[cp_of[b]] = (int16_t) b;
        byte_to_id_[b] = -1;
    }

    std::string buf;
    if (!read_file_all(vocab_path.string(), buf)) {
        err = "PackBpeCodec: cannot read " + vocab_path.string();
        return false;
    }
    const char* p = buf.data();
    const char* end = p + buf.size();
    skip_ws(p, end);
    if (p >= end || *p != '{') {
        err = "PackBpeCodec: vocab.json is not a JSON object";
        return false;
    }
    ++p;

    struct TokPair { std::string tok; int32_t id; };
    std::vector<TokPair> pairs;
    pairs.reserve(250000);
    int32_t max_id = -1;
    std::string key;
    while (p < end) {
        skip_ws(p, end);
        if (p < end && *p == '}') { ++p; break; }
        if (!parse_json_string(p, end, key)) {
            err = "PackBpeCodec: invalid key in vocab.json";
            return false;
        }
        skip_ws(p, end);
        if (p >= end || *p != ':') {
            err = "PackBpeCodec: missing ':' in vocab.json";
            return false;
        }
        ++p;
        skip_ws(p, end);
        bool neg = false;
        if (p < end && *p == '-') { neg = true; ++p; }
        if (p >= end || *p < '0' || *p > '9') {
            err = "PackBpeCodec: invalid id in vocab.json";
            return false;
        }
        int64_t id_val = 0;
        while (p < end && *p >= '0' && *p <= '9') {
            id_val = id_val * 10 + (*p - '0');
            ++p;
        }
        if (neg) id_val = -id_val;
        if (id_val >= 0 && id_val < (1 << 24)) {
            const int32_t id = (int32_t) id_val;
            if (id > max_id) max_id = id;
            pairs.push_back({std::move(key), id});
            key.clear();
        }
        skip_ws(p, end);
        if (p < end && *p == ',') ++p;
    }
    if (max_id < 0) {
        err = "PackBpeCodec: empty vocab.json";
        return false;
    }

    id_to_bpe_.assign((size_t) max_id + 1, std::string());
    id_to_utf8_.assign((size_t) max_id + 1, std::string());
    bpe_to_id_.clear();
    bpe_to_id_.reserve(pairs.size() * 2);

    std::string decoded;
    for (auto& kv : pairs) {
        const size_t idx = (size_t) kv.id;
        bpe_to_id_[kv.tok] = kv.id;
        if (decode_bpe_str_to_utf8(kv.tok, uni_to_byte, decoded)) {
            id_to_utf8_[idx] = decoded;
        } else {
            id_to_utf8_[idx] = kv.tok;
        }
        id_to_bpe_[idx] = std::move(kv.tok);
    }
    for (int b = 0; b < 256; ++b) {
        auto it = bpe_to_id_.find(byte_to_bpe_[b]);
        if (it != bpe_to_id_.end()) byte_to_id_[b] = it->second;
    }
    merges_loaded_ = false;
    ready_ = true;
    return true;
}

bool PackBpeCodec::load_from_memory(
    const char* const* tokens,
    const uint32_t* token_lens,
    size_t n_tokens,
    const uint32_t* merge_quads,
    size_t n_merges,
    bool ignore_merges,
    bool pre_qwen35) {
    ready_ = false;
    merges_loaded_ = false;
    merges_path_.clear();
    if (tokens == nullptr || token_lens == nullptr || n_tokens == 0 || n_tokens > (1u << 24)) {
        return false;
    }

    ignore_merges_ = ignore_merges;
    pre_qwen35_ = pre_qwen35;

    bool kept[256]{};
    uint32_t cp_of[256]{};
    for (int b = 0x21; b <= 0x7E; ++b) { kept[b] = true; cp_of[b] = (uint32_t) b; }
    for (int b = 0xA1; b <= 0xAC; ++b) { kept[b] = true; cp_of[b] = (uint32_t) b; }
    for (int b = 0xAE; b <= 0xFF; ++b) { kept[b] = true; cp_of[b] = (uint32_t) b; }
    int extra = 0;
    for (int b = 0; b < 256; ++b) {
        if (!kept[b]) cp_of[b] = (uint32_t) (256 + extra++);
    }
    int16_t uni_to_byte[512];
    for (int i = 0; i < 512; ++i) uni_to_byte[i] = -1;
    for (int b = 0; b < 256; ++b) {
        byte_to_bpe_[b].clear();
        append_utf8(cp_of[b], byte_to_bpe_[b]);
        uni_to_byte[cp_of[b]] = (int16_t) b;
        byte_to_id_[b] = -1;
    }

    id_to_bpe_.assign(n_tokens, std::string());
    id_to_utf8_.assign(n_tokens, std::string());
    bpe_to_id_.clear();
    bpe_to_id_.reserve(n_tokens * 2);

    std::string decoded;
    for (size_t i = 0; i < n_tokens; ++i) {
        if (tokens[i] == nullptr && token_lens[i] > 0) return false;
        std::string tok(tokens[i] ? tokens[i] : "", token_lens[i]);
        bpe_to_id_[tok] = (int32_t) i;
        if (decode_bpe_str_to_utf8(tok, uni_to_byte, decoded)) {
            id_to_utf8_[i] = decoded;
        } else {
            id_to_utf8_[i] = tok;
        }
        id_to_bpe_[i] = std::move(tok);
    }

    // Fail-closed: every single byte token must exist in the vocabulary for lossless byte-level BPE.
    for (int b = 0; b < 256; ++b) {
        auto it = bpe_to_id_.find(byte_to_bpe_[b]);
        if (it == bpe_to_id_.end()) return false;
        byte_to_id_[b] = it->second;
    }

    constexpr size_t kMaxMerges = (size_t(1) << 26);
    if (n_merges > kMaxMerges) return false;
    const size_t need_cap = (n_merges + 16) * 2;
    size_t cap = 16;
    while (cap < need_cap) {
        if (cap > (SIZE_MAX >> 1)) return false;
        cap <<= 1;
    }
    merges_tab_.assign(cap, MergeEntry{});
    merges_mask_ = cap - 1;
    if (n_merges > 0) {
        if (merge_quads == nullptr) return false;
        for (size_t m = 0; m < n_merges; ++m) {
            const uint32_t left_id = merge_quads[m * 4 + 0];
            const uint32_t right_id = merge_quads[m * 4 + 1];
            const uint32_t rank = merge_quads[m * 4 + 2];
            const uint32_t merged_id = merge_quads[m * 4 + 3];
            if (left_id >= n_tokens || right_id >= n_tokens || merged_id >= n_tokens || rank == MergeEntry::kEmpty) {
                return false;
            }
            const uint64_t key = ((uint64_t) left_id << 32) | right_id;
            size_t idx = (size_t) mix64(key) & merges_mask_;
            while (merges_tab_[idx].rank != MergeEntry::kEmpty && merges_tab_[idx].key != key) {
                idx = (idx + 1) & merges_mask_;
            }
            if (merges_tab_[idx].rank == MergeEntry::kEmpty || rank < merges_tab_[idx].rank) {
                merges_tab_[idx] = {key, rank, (int32_t) merged_id};
            }
        }
    }

    merges_loaded_ = true;
    ready_ = true;
    return true;
}

bool PackBpeCodec::set_unicode_ranges(
    const uint32_t* l_pairs, size_t n_l_pairs,
    const uint32_t* m_pairs, size_t n_m_pairs,
    const uint32_t* n_pairs, size_t n_n_pairs,
    const uint32_t* s_pairs, size_t n_s_pairs) {
    auto copy_pairs = [](const uint32_t* src, size_t n_pairs, std::vector<uint32_t>& dst) -> bool {
        if (n_pairs > 0 && src == nullptr) return false;
        dst.assign(src, src + n_pairs * 2);
        for (size_t i = 0; i < n_pairs; ++i) {
            if (dst[i * 2] > dst[i * 2 + 1]) return false;
            if (i > 0 && dst[(i - 1) * 2 + 1] >= dst[i * 2]) return false;
        }
        return true;
    };
    std::vector<uint32_t> l, m, n, s;
    if (!copy_pairs(l_pairs, n_l_pairs, l) ||
        !copy_pairs(m_pairs, n_m_pairs, m) ||
        !copy_pairs(n_pairs, n_n_pairs, n) ||
        !copy_pairs(s_pairs, n_s_pairs, s)) {
        return false;
    }
    uni_l_ = std::move(l);
    uni_m_ = std::move(m);
    uni_n_ = std::move(n);
    uni_s_ = std::move(s);
    has_custom_uni_ = true;
    return true;
}

bool PackBpeCodec::is_L_cp(uint32_t cp) const {
    if (cp < 0x80u) return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
    return has_custom_uni_ ? in_vec_ranges(uni_l_, cp) : in_ranges(kBpeUniL, cp);
}

bool PackBpeCodec::is_M_cp(uint32_t cp) const {
    if (cp < 0x80u) return false;
    return has_custom_uni_ ? in_vec_ranges(uni_m_, cp) : in_ranges(kBpeUniM, cp);
}

bool PackBpeCodec::is_N_cp(uint32_t cp) const {
    if (cp < 0x80u) return cp >= '0' && cp <= '9';
    return has_custom_uni_ ? in_vec_ranges(uni_n_, cp) : in_ranges(kBpeUniN, cp);
}

bool PackBpeCodec::is_S_cp(uint32_t cp) const {
    if (cp < 0x80u) return cp == ' ' || (cp >= 0x09u && cp <= 0x0du) || (cp >= 0x1cu && cp <= 0x1fu);
    return has_custom_uni_ ? in_vec_ranges(uni_s_, cp) : in_ranges(kBpeUniS, cp);
}

size_t PackBpeCodec::match_pre_at_codec(const std::vector<uint32_t>& c, size_t i) const {
    if (!has_custom_uni_) {
        return match_pre_at(c, i, pre_qwen35_);
    }
    const size_t n = c.size();
    const bool with_m = pre_qwen35_;
    auto is_lm = [&](uint32_t cp) { return is_L_cp(cp) || (with_m && is_M_cp(cp)); };
    auto is_other = [&](uint32_t cp) { return !is_S_cp(cp) && !is_lm(cp) && !is_N_cp(cp); };

    if (c[i] == '\'' && i + 1 < n) {
        const uint32_t a = c[i + 1];
        if (a == 's' || a == 'S' || a == 't' || a == 'T' || a == 'm' || a == 'M' || a == 'd' || a == 'D')
            return i + 2;
        if (i + 2 < n) {
            const uint32_t b = c[i + 2];
            if ((a == 'r' || a == 'R') && (b == 'e' || b == 'E')) return i + 3;
            if ((a == 'v' || a == 'V') && (b == 'e' || b == 'E')) return i + 3;
            if ((a == 'l' || a == 'L') && (b == 'l' || b == 'L')) return i + 3;
        }
    }
    {
        size_t k = i;
        if (!is_crlf(c[i]) && !is_L_cp(c[i]) && !is_N_cp(c[i]) && i + 1 < n && is_lm(c[i + 1])) k = i + 1;
        if (k < n && is_lm(c[k])) {
            while (k < n && is_lm(c[k])) ++k;
            return k;
        }
    }
    if (is_N_cp(c[i])) return i + 1;
    {
        size_t k = i;
        if (c[i] == ' ' && i + 1 < n && is_other(c[i + 1])) k = i + 1;
        if (k < n && is_other(c[k])) {
            while (k < n && is_other(c[k])) ++k;
            while (k < n && is_crlf(c[k])) ++k;
            return k;
        }
    }
    size_t w = i;
    while (w < n && is_S_cp(c[w])) ++w;
    if (w == i) return i + 1;
    for (size_t k = w; k > i; --k)
        if (is_crlf(c[k - 1])) return k;
    if (w == n) return w;
    if (w - i >= 2) return w - 1;
    return w;
}

bool PackBpeCodec::preload_merges() const {
    if (!ready_) return false;
    ensure_merges();
    return merges_mask_ != 0;
}

void PackBpeCodec::ensure_merges() const {
    if (merges_loaded_) return;
    std::call_once(merges_once_, [&] {
        std::string buf;
        if (merges_path_.empty() || !read_file_all(merges_path_, buf)) return;

        size_t n_lines = 0;
        for (char c : buf) if (c == '\n') ++n_lines;
        size_t cap = 16;
        while (cap < (n_lines + 16) * 2) cap <<= 1;
        merges_tab_.assign(cap, MergeEntry{});
        merges_mask_ = cap - 1;

        uint32_t rank = 0;
        std::string a, b, ab;
        const char* p = buf.data();
        const char* end = p + buf.size();
        while (p < end) {
            const char* nl = (const char*) std::memchr(p, '\n', (size_t) (end - p));
            const char* line_end = nl ? nl : end;
            const char* trim_end = line_end;
            if (trim_end > p && trim_end[-1] == '\r') --trim_end;
            if (trim_end > p && !(trim_end - p >= 8 && std::memcmp(p, "#version", 8) == 0)) {
                const char* sp = (const char*) std::memchr(p, ' ', (size_t) (trim_end - p));
                if (sp != nullptr && sp > p && sp + 1 < trim_end) {
                    a.assign(p, (size_t) (sp - p));
                    b.assign(sp + 1, (size_t) (trim_end - (sp + 1)));
                    auto ia = bpe_to_id_.find(a);
                    auto ib = bpe_to_id_.find(b);
                    if (ia != bpe_to_id_.end() && ib != bpe_to_id_.end()) {
                        ab.clear();
                        ab.reserve(a.size() + b.size());
                        ab.append(a);
                        ab.append(b);
                        auto iab = bpe_to_id_.find(ab);
                        if (iab != bpe_to_id_.end()) {
                            const uint64_t key = ((uint64_t) (uint32_t) ia->second << 32) | (uint32_t) ib->second;
                            size_t idx = (size_t) mix64(key) & merges_mask_;
                            while (merges_tab_[idx].rank != MergeEntry::kEmpty && merges_tab_[idx].key != key) {
                                idx = (idx + 1) & merges_mask_;
                            }
                            if (merges_tab_[idx].rank == MergeEntry::kEmpty) {
                                merges_tab_[idx] = {key, rank, iab->second};
                            }
                        }
                    }
                    ++rank;
                }
            }
            p = nl ? (nl + 1) : end;
        }
    });
}

const PackBpeCodec::MergeEntry* PackBpeCodec::find_merge(int32_t a, int32_t b) const {
    if (merges_tab_.empty()) return nullptr;
    const uint64_t key = ((uint64_t) (uint32_t) a << 32) | (uint32_t) b;
    size_t idx = (size_t) mix64(key) & merges_mask_;
    while (merges_tab_[idx].rank != MergeEntry::kEmpty) {
        if (merges_tab_[idx].key == key) return &merges_tab_[idx];
        idx = (idx + 1) & merges_mask_;
    }
    return nullptr;
}

void PackBpeCodec::bpe_encode_piece(const char* data, size_t len, std::vector<int32_t>& out) const {
    if (len == 0) return;
    if (ignore_merges_) {
        thread_local std::string tl_mapped;
        tl_mapped.clear();
        tl_mapped.reserve(len * 2);
        for (size_t i = 0; i < len; ++i) tl_mapped.append(byte_to_bpe_[(uint8_t) data[i]]);
        auto it = bpe_to_id_.find(tl_mapped);
        if (it != bpe_to_id_.end()) {
            out.push_back(it->second);
            return;
        }
    }
    if (len == 1) {
        const int32_t id = byte_to_id_[(uint8_t) data[0]];
        if (id >= 0) out.push_back(id);
        return;
    }

    // Stack-allocated linked-list arrays eliminate 3 heap malloc/free pairs per word for >99.9% of pieces.
    static constexpr size_t kStackCap = 64;
    int32_t sym_stack[kStackCap];
    int32_t nxt_stack[kStackCap];
    int32_t prv_stack[kStackCap];
    std::vector<int32_t> sym_vec;
    std::vector<int32_t> nxt_vec;
    std::vector<int32_t> prv_vec;
    int32_t* sym = sym_stack;
    int32_t* nxt = nxt_stack;
    int32_t* prv = prv_stack;
    if (len > kStackCap) {
        sym_vec.resize(len);
        nxt_vec.resize(len);
        prv_vec.resize(len);
        sym = sym_vec.data();
        nxt = nxt_vec.data();
        prv = prv_vec.data();
    }
    for (size_t i = 0; i < len; ++i) {
        sym[i] = byte_to_id_[(uint8_t) data[i]];
        nxt[i] = (i + 1 < len) ? (int32_t) (i + 1) : -1;
        prv[i] = (int32_t) i - 1;
    }

    if (len <= 32) {
        while (true) {
            uint32_t best_rank = MergeEntry::kEmpty;
            int32_t best_i = -1;
            int32_t best_merged = -1;
            for (int32_t i = 0; i >= 0 && nxt[(size_t) i] >= 0; i = nxt[(size_t) i]) {
                const int32_t j = nxt[(size_t) i];
                if (const MergeEntry* m = find_merge(sym[(size_t) i], sym[(size_t) j])) {
                    if (m->rank < best_rank) {
                        best_rank = m->rank;
                        best_i = i;
                        best_merged = m->merged_id;
                    }
                }
            }
            if (best_i < 0) break;
            const int32_t j = nxt[(size_t) best_i];
            const int32_t k = nxt[(size_t) j];
            sym[(size_t) best_i] = best_merged;
            sym[(size_t) j] = -1;
            nxt[(size_t) best_i] = k;
            if (k >= 0) prv[(size_t) k] = best_i;
        }
    } else {
        struct Cand {
            uint32_t rank;
            int32_t i;
            int32_t a;
            int32_t b;
            int32_t merged;
            bool operator>(const Cand& o) const {
                return rank != o.rank ? rank > o.rank : i > o.i;
            }
        };
        std::priority_queue<Cand, std::vector<Cand>, std::greater<Cand>> pq;
        for (size_t i = 0; i + 1 < len; ++i) {
            if (const MergeEntry* m = find_merge(sym[i], sym[i + 1])) {
                pq.push({m->rank, (int32_t) i, sym[i], sym[i + 1], m->merged_id});
            }
        }
        while (!pq.empty()) {
            const Cand top = pq.top();
            pq.pop();
            const int32_t i = top.i;
            const int32_t j = nxt[(size_t) i];
            if (sym[(size_t) i] != top.a || j < 0 || sym[(size_t) j] != top.b) continue;
            sym[(size_t) i] = top.merged;
            sym[(size_t) j] = -1;
            const int32_t k = nxt[(size_t) j];
            nxt[(size_t) i] = k;
            if (k >= 0) {
                prv[(size_t) k] = i;
                if (const MergeEntry* m = find_merge(sym[(size_t) i], sym[(size_t) k])) {
                    pq.push({m->rank, i, sym[(size_t) i], sym[(size_t) k], m->merged_id});
                }
            }
            const int32_t p = prv[(size_t) i];
            if (p >= 0) {
                if (const MergeEntry* m = find_merge(sym[(size_t) p], sym[(size_t) i])) {
                    pq.push({m->rank, p, sym[(size_t) p], sym[(size_t) i], m->merged_id});
                }
            }
        }
    }

    for (int32_t i = 0; i >= 0; i = nxt[(size_t) i]) {
        if (sym[(size_t) i] >= 0) out.push_back(sym[(size_t) i]);
    }
}

bool PackBpeCodec::piece(int32_t id, const char** data, size_t* len) const {
    if (!ready_ || id < 0 || (size_t) id >= id_to_bpe_.size()) return false;
    const std::string& s = id_to_bpe_[(size_t) id];
    if (s.empty()) return false;
    *data = s.data();
    *len = s.size();
    return true;
}

bool PackBpeCodec::decode(const int32_t* ids, size_t n, std::string& out) const {
    if (!ready_) return false;
    out.clear();
    out.reserve(n * 4);
    for (size_t i = 0; i < n; ++i) {
        const int32_t id = ids[i];
        if (id >= 0 && (size_t) id < id_to_utf8_.size()) out.append(id_to_utf8_[(size_t) id]);
    }
    return true;
}

bool PackBpeCodec::encode(const char* data, size_t len, std::vector<int32_t>& out) const {
    if (!ready_) return false;
    out.clear();
    if (len == 0) return true;
    ensure_merges();

    std::vector<uint32_t> cps;
    std::vector<size_t> offs;
    decode_utf8_lossless(data, len, cps, offs);
    out.reserve(len / 3 + 16);

    const size_t ncp = cps.size();
    if (ncp < 64) {
        size_t i = 0;
        while (i < ncp) {
            const size_t j = match_pre_at_codec(cps, i);
            const size_t b0 = offs[i];
            const size_t b1 = offs[j];
            bpe_encode_piece(data + b0, b1 - b0, out);
            i = j;
        }
        return true;
    }

    std::unordered_map<std::string_view, std::vector<int32_t>> local_cache;
    local_cache.reserve(std::min<size_t>(4096, ncp / 2 + 16));
    std::vector<int32_t> tmp;

    size_t i = 0;
    while (i < ncp) {
        const size_t j = match_pre_at_codec(cps, i);
        const size_t b0 = offs[i];
        const size_t b1 = offs[j];
        const size_t plen = b1 - b0;
        const std::string_view sv(data + b0, plen);
        if (plen <= 128 && local_cache.size() < 32768) {
            auto it = local_cache.find(sv);
            if (it != local_cache.end()) {
                out.insert(out.end(), it->second.begin(), it->second.end());
            } else {
                tmp.clear();
                bpe_encode_piece(data + b0, plen, tmp);
                out.insert(out.end(), tmp.begin(), tmp.end());
                local_cache.emplace(sv, tmp);
            }
        } else {
            bpe_encode_piece(data + b0, plen, out);
        }
        i = j;
    }
    return true;
}

ShadowCodec PackBpeCodec::shadow_codec() const {
    ShadowCodec c;
    c.ctx = const_cast<PackBpeCodec*>(this);
    c.piece = [](void* ctx, int32_t id, const char** data, size_t* len) -> bool {
        return static_cast<const PackBpeCodec*>(ctx)->piece(id, data, len);
    };
    c.decode = [](void* ctx, const int32_t* ids, size_t n, std::string& out) -> bool {
        return static_cast<const PackBpeCodec*>(ctx)->decode(ids, n, out);
    };
    c.encode = [](void* ctx, const char* data, size_t len, std::vector<int32_t>& out) -> bool {
        return static_cast<const PackBpeCodec*>(ctx)->encode(data, len, out);
    };
    return c;
}

}  // namespace strata::spec

extern "C" {

STRATA_BPE_API int32_t strata_bpe_abi_version(void) {
    return 1;
}

STRATA_BPE_API void* strata_bpe_create_from_dir(const char* dir_path, char* err_buf, size_t err_cap) {
    if (dir_path == nullptr || dir_path[0] == '\0') return nullptr;
    try {
        auto* codec = new strata::spec::PackBpeCodec();
        std::string err;
        if (!codec->load(dir_path, err)) {
            if (err_buf != nullptr && err_cap > 0) {
                const size_t n = std::min(err.size(), err_cap - 1);
                std::memcpy(err_buf, err.data(), n);
                err_buf[n] = '\0';
            }
            delete codec;
            return nullptr;
        }
        codec->preload_merges();
        return codec;
    } catch (...) {
        return nullptr;
    }
}

STRATA_BPE_API void* strata_bpe_create_from_memory(
    const char* const* tokens,
    const uint32_t* token_lens,
    size_t n_tokens,
    const uint32_t* merge_quads,
    size_t n_merges,
    int ignore_merges,
    int pre_qwen35) {
    try {
        auto* codec = new strata::spec::PackBpeCodec();
        if (!codec->load_from_memory(
                tokens,
                token_lens,
                n_tokens,
                merge_quads,
                n_merges,
                ignore_merges != 0,
                pre_qwen35 != 0)) {
            delete codec;
            return nullptr;
        }
        return codec;
    } catch (...) {
        return nullptr;
    }
}

STRATA_BPE_API void strata_bpe_destroy(void* handle) {
    if (handle == nullptr) return;
    try {
        delete static_cast<strata::spec::PackBpeCodec*>(handle);
    } catch (...) {
    }
}

STRATA_BPE_API int32_t strata_bpe_set_unicode_ranges(
    void* handle,
    const uint32_t* l_pairs, size_t n_l_pairs,
    const uint32_t* m_pairs, size_t n_m_pairs,
    const uint32_t* n_pairs, size_t n_n_pairs,
    const uint32_t* s_pairs, size_t n_s_pairs) {
    if (handle == nullptr) return 0;
    try {
        auto* codec = static_cast<strata::spec::PackBpeCodec*>(handle);
        return codec->set_unicode_ranges(
            l_pairs, n_l_pairs, m_pairs, n_m_pairs, n_pairs, n_n_pairs, s_pairs, n_s_pairs) ? 1 : 0;
    } catch (...) {
        return 0;
    }
}

STRATA_BPE_API int64_t strata_bpe_encode_plain(
    void* handle,
    const char* utf8_data,
    size_t utf8_len,
    int32_t* out_ids,
    size_t out_cap) {
    if (handle == nullptr) return -1;
    if (utf8_len == 0) return 0;
    if (utf8_data == nullptr) return -1;
    try {
        const auto* codec = static_cast<const strata::spec::PackBpeCodec*>(handle);
        thread_local std::vector<int32_t> tl_out;
        tl_out.clear();
        if (!codec->encode(utf8_data, utf8_len, tl_out)) return -1;
        const size_t n = tl_out.size();
        if (out_ids != nullptr && n <= out_cap && n > 0) {
            std::memcpy(out_ids, tl_out.data(), n * sizeof(int32_t));
        }
        return (int64_t) n;
    } catch (...) {
        return -1;
    }
}

}  // extern "C"
