#pragma once
// include/strata/agx/peft_lora_loader.hpp - Single-pass PEFT Safetensors LoRA host loader.
//
// Pure C++20, zero CUDA dependencies.
// Explicitly rejects non-language-model subtrees (`visual.*`, `vision_tower.*`, `vision_model.*`,
// `mm_projector.*`, `mtp.layers.*`) and applies exact GDN V-head permutation `t = (v%R)*HK + v/R`
// matching GGUF tiled value-head order so all 310/310 Qwen4 dense/shexp projections match HF.
// Strata-AGX host PEFT LoRA safetensors loader sidecar.

#include "strata/core/geometry.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/loop_adapter.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace strata::agx::peft_lora {

using strata::kernels::LoopTarget;

struct LoraGeometrySpec {
    bool validate_geometry = false;
    int64_t n_layers = 40;
    int64_t n_embd = 2048;
    int64_t hc = 4;
    int64_t qsa_interval = 4;
    int64_t ssm_k_heads = 16;
    int64_t ssm_v_heads = 32;
    int64_t ssm_state_size = 128;
    int64_t ssm_value_dim = 4096;
    std::vector<uint8_t> is_qsa;
    int64_t expected_in[(int) LoopTarget::kCount] = {};
    int64_t expected_out[(int) LoopTarget::kCount] = {};

    static LoraGeometrySpec from_model(const strata::core::ModelGeometry& g) {
        LoraGeometrySpec s{};
        s.validate_geometry = true;
        s.n_layers = g.n_layers;
        s.n_embd = g.n_embd;
        s.hc = g.hc;
        s.qsa_interval = g.qsa_interval;
        s.ssm_k_heads = g.ssm_k_heads;
        s.ssm_v_heads = g.ssm_v_heads;
        s.ssm_state_size = g.ssm_state_size;
        s.ssm_value_dim = g.ssm_value_dim;
        const int64_t N = g.n_embd;
        const int64_t C = g.ssm_conv_channels;
        const int64_t ZV = g.ssm_value_dim;
        const int64_t HV = g.ssm_v_heads;
        const int64_t Q_FULL = g.n_head * g.head_dim * 2;
        const int64_t KV_W = g.n_head_kv * g.head_dim;
        const int64_t Q_W = g.n_head * g.head_dim;
        const int64_t FF_SH = g.n_ff_shexp;
        s.expected_in[(int) LoopTarget::kGdnQkv] = N;       s.expected_out[(int) LoopTarget::kGdnQkv] = C;
        s.expected_in[(int) LoopTarget::kGdnZ]   = N;       s.expected_out[(int) LoopTarget::kGdnZ]   = ZV;
        s.expected_in[(int) LoopTarget::kGdnA]   = N;       s.expected_out[(int) LoopTarget::kGdnA]   = HV;
        s.expected_in[(int) LoopTarget::kGdnB]   = N;       s.expected_out[(int) LoopTarget::kGdnB]   = HV;
        s.expected_in[(int) LoopTarget::kGdnOut] = ZV;      s.expected_out[(int) LoopTarget::kGdnOut] = N;
        s.expected_in[(int) LoopTarget::kQsaQ]   = N;       s.expected_out[(int) LoopTarget::kQsaQ]   = Q_FULL;
        s.expected_in[(int) LoopTarget::kQsaK]   = N;       s.expected_out[(int) LoopTarget::kQsaK]   = KV_W;
        s.expected_in[(int) LoopTarget::kQsaV]   = N;       s.expected_out[(int) LoopTarget::kQsaV]   = KV_W;
        s.expected_in[(int) LoopTarget::kQsaO]   = Q_W;     s.expected_out[(int) LoopTarget::kQsaO]   = N;
        s.expected_in[(int) LoopTarget::kMoeGate] = N;      s.expected_out[(int) LoopTarget::kMoeGate] = g.n_expert;
        s.expected_in[(int) LoopTarget::kShGate] = N;       s.expected_out[(int) LoopTarget::kShGate] = FF_SH;
        s.expected_in[(int) LoopTarget::kShUp]   = N;       s.expected_out[(int) LoopTarget::kShUp]   = FF_SH;
        s.expected_in[(int) LoopTarget::kShDown] = FF_SH;   s.expected_out[(int) LoopTarget::kShDown] = N;
        return s;
    }
};

struct JsonVal {
    enum Type { kNull, kBool, kNum, kStr, kArr, kObj } type = kNull;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;
};

struct JsonParser {
    const std::string& s;
    size_t p = 0;

    void skip() {
        while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\r' || s[p] == '\n')) ++p;
    }
    bool parse_str(std::string& out) {
        if (p >= s.size() || s[p] != '"') return false;
        ++p;
        out.clear();
        while (p < s.size()) {
            char c = s[p++];
            if (c == '"') return true;
            if (c == '\\') {
                if (p >= s.size()) return false;
                char e = s[p++];
                switch (e) {
                    case '"': case '\\': case '/': out.push_back(e); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'u': {
                        if (p + 4 > s.size()) return false;
                        unsigned cp = 0;
                        for (int i = 0; i < 4; ++i) {
                            char h = s[p++];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= (unsigned) (h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= (unsigned) (h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= (unsigned) (h - 'A' + 10);
                            else return false;
                        }
                        out.push_back(cp < 0x80 ? (char) cp : '?');
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }
    bool parse_val(JsonVal& v) {
        skip();
        if (p >= s.size()) return false;
        const char c = s[p];
        if (c == '"') { v.type = JsonVal::kStr; return parse_str(v.str); }
        if (c == '{') {
            v.type = JsonVal::kObj;
            ++p; skip();
            if (p < s.size() && s[p] == '}') { ++p; return true; }
            while (p < s.size()) {
                skip();
                std::string k;
                if (!parse_str(k)) return false;
                skip();
                if (p >= s.size() || s[p] != ':') return false;
                ++p;
                JsonVal val;
                if (!parse_val(val)) return false;
                v.obj.emplace(std::move(k), std::move(val));
                skip();
                if (p >= s.size()) return false;
                if (s[p] == '}') { ++p; return true; }
                if (s[p] != ',') return false;
                ++p;
            }
            return false;
        }
        if (c == '[') {
            v.type = JsonVal::kArr;
            ++p; skip();
            if (p < s.size() && s[p] == ']') { ++p; return true; }
            while (p < s.size()) {
                JsonVal val;
                if (!parse_val(val)) return false;
                v.arr.push_back(std::move(val));
                skip();
                if (p >= s.size()) return false;
                if (s[p] == ']') { ++p; return true; }
                if (s[p] != ',') return false;
                ++p;
            }
            return false;
        }
        if (s.compare(p, 4, "true") == 0)  { v.type = JsonVal::kBool; v.b = true;  p += 4; return true; }
        if (s.compare(p, 5, "false") == 0) { v.type = JsonVal::kBool; v.b = false; p += 5; return true; }
        if (s.compare(p, 4, "null") == 0)  { v.type = JsonVal::kNull; p += 4; return true; }
        if (c == '-' || (c >= '0' && c <= '9')) {
            char* endp = nullptr;
            v.num = std::strtod(s.c_str() + p, &endp);
            if (endp == s.c_str() + p) return false;
            p = static_cast<size_t>(endp - s.c_str());
            v.type = JsonVal::kNum;
            return true;
        }
        return false;
    }
};

inline bool parse_json(const std::string& text, JsonVal& root) {
    JsonParser jp{text, 0};
    return jp.parse_val(root);
}

struct HostTensor {
    std::vector<int64_t> shape;
    std::vector<float> data;
};

struct PeftConfig {
    bool found = false;
    int r = 0;
    float lora_alpha = 0.0f;
    bool has_alpha = false;
    bool use_rslora = false;
    std::map<std::string, float> alpha_pattern;
};

struct PeftLoraMatrix {
    int64_t layer = -1;
    LoopTarget target = LoopTarget::kCount;
    int rank = 0;
    int in_dim = 0;
    int out_dim = 0;
    float base_alpha_scale = 1.0f;  ///< alpha/r (or alpha/sqrt(r)) WITHOUT user_scale
    float effective_scale = 1.0f;   ///< base_alpha_scale * user_scale
    std::vector<float> a;           ///< [rank, in_dim] FP32 row-major (GGUF V-head order)
    std::vector<float> b_unit;      ///< [out_dim, rank] FP32 row-major (scaled by base_alpha_scale only)
    std::vector<float> b_eff;       ///< [out_dim, rank] FP32 row-major (scaled by effective_scale)
};

struct PeftLoraBundle {
    std::string safetensors_path;
    std::string config_path;
    float user_scale = 1.0f;
    int config_r = 0;
    float config_alpha = 0.0f;
    bool use_rslora = false;
    int skipped_tensors = 0;
    std::string first_skipped;
    uint64_t content_hash = 0;
    std::vector<PeftLoraMatrix> matrices;
};

inline bool parse_lora_spec(const std::string& spec, std::string& path_out, float& scale_out, std::string& err) {
    path_out.clear();
    scale_out = 1.0f;
    if (spec.empty()) { err = "lora: empty --lora specification"; return false; }
    const size_t last_sep = spec.find_last_of("/\\");
    const size_t colon = spec.rfind(':');
    const bool is_win_drive_only =
        (last_sep == std::string::npos && colon == 1 && std::isalpha(static_cast<unsigned char>(spec[0])));
    const bool has_trailing_colon =
        (colon != std::string::npos) && !is_win_drive_only &&
        (last_sep == std::string::npos || colon > last_sep);
    if (has_trailing_colon) {
        std::error_code ec;
        if (!std::filesystem::exists(spec, ec)) {
            const std::string lhs = spec.substr(0, colon);
            const std::string rhs = spec.substr(colon + 1);
            if (lhs.empty()) { err = "lora: empty path before ':' in '" + spec + "'"; return false; }
            if (rhs.empty()) { err = "lora: empty scale after ':' in '" + spec + "'"; return false; }
            char* endp = nullptr;
            const float val = std::strtof(rhs.c_str(), &endp);
            if (endp == rhs.c_str() || *endp != '\0' || !std::isfinite(val)) {
                err = "lora: invalid scale '" + rhs + "' in '" + spec + "'";
                return false;
            }
            path_out = lhs;
            scale_out = val;
            return true;
        }
    }
    path_out = spec;
    scale_out = 1.0f;
    return true;
}

inline bool resolve_peft_paths(const std::string& path, std::string& safetensors_path, std::string& config_path,
                               std::string& err) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path p(path);
    if (!fs::exists(p, ec)) { err = "lora: path does not exist: " + path; return false; }
    if (fs::is_directory(p, ec)) {
        const fs::path sf = p / "adapter_model.safetensors";
        if (!fs::is_regular_file(sf, ec)) {
            err = "lora: directory '" + path + "' does not contain adapter_model.safetensors";
            return false;
        }
        safetensors_path = sf.string();
        const fs::path cfg = p / "adapter_config.json";
        config_path = fs::is_regular_file(cfg, ec) ? cfg.string() : std::string{};
        return true;
    }
    if (!fs::is_regular_file(p, ec)) { err = "lora: not a regular file or directory: " + path; return false; }
    safetensors_path = p.string();
    const fs::path cfg = p.parent_path() / "adapter_config.json";
    config_path = fs::is_regular_file(cfg, ec) ? cfg.string() : std::string{};
    return true;
}

inline bool map_module_to_target(const std::string& mod, LoopTarget& out) {
    if (mod == "linear_attn.in_proj_qkv")         { out = LoopTarget::kGdnQkv;  return true; }
    if (mod == "linear_attn.in_proj_z")           { out = LoopTarget::kGdnZ;    return true; }
    if (mod == "linear_attn.in_proj_a")           { out = LoopTarget::kGdnA;    return true; }
    if (mod == "linear_attn.in_proj_b")           { out = LoopTarget::kGdnB;    return true; }
    if (mod == "linear_attn.out_proj")            { out = LoopTarget::kGdnOut;  return true; }
    if (mod == "self_attn.q_proj")                { out = LoopTarget::kQsaQ;    return true; }
    if (mod == "self_attn.k_proj")                { out = LoopTarget::kQsaK;    return true; }
    if (mod == "self_attn.v_proj")                { out = LoopTarget::kQsaV;    return true; }
    if (mod == "self_attn.o_proj")                { out = LoopTarget::kQsaO;    return true; }
    if (mod == "mlp.gate")                        { out = LoopTarget::kMoeGate; return true; }
    if (mod == "mlp.shared_expert.gate_proj")     { out = LoopTarget::kShGate;  return true; }
    if (mod == "mlp.shared_expert.up_proj")       { out = LoopTarget::kShUp;    return true; }
    if (mod == "mlp.shared_expert.down_proj")     { out = LoopTarget::kShDown;  return true; }
    return false;
}

inline bool parse_peft_module_key(const std::string& key, int64_t& layer_out, LoopTarget& target_out, bool& is_a_out,
                                  std::string* module_out = nullptr) {
    size_t pos = 0;
    if (key.rfind("layers.", 0) == 0) {
        pos = 7;
    } else {
        const size_t found = key.find(".layers.");
        if (found == std::string::npos) return false;
        const std::string prefix = key.substr(0, found + 1);
        // Explicit vision & MTP rejection (never perturb vision encoder or MTP draft layers).
        if (prefix.find("mtp.") != std::string::npos || prefix.find("visual.") != std::string::npos ||
            prefix.find("vision_tower.") != std::string::npos || prefix.find("vision_model.") != std::string::npos ||
            prefix.find("mm_projector.") != std::string::npos) {
            return false;
        }
        pos = found + 8;
    }
    const size_t dot = key.find('.', pos);
    if (dot == std::string::npos || dot == pos) return false;
    int64_t layer = 0;
    for (size_t i = pos; i < dot; ++i) {
        const char ch = key[i];
        if (ch < '0' || ch > '9') return false;
        layer = layer * 10 + (ch - '0');
        if (layer > 100000) return false;
    }
    const std::string rest = key.substr(dot + 1);
    auto strip_lora = [&](const char* marker, bool is_a, std::string& mod) -> bool {
        const size_t mpos = rest.rfind(marker);
        if (mpos == std::string::npos) return false;
        const std::string tail = rest.substr(mpos + std::strlen(marker));
        if (!tail.empty() && tail != ".weight") {
            if (tail.size() <= 8 || tail[0] != '.' || tail.compare(tail.size() - 7, 7, ".weight") != 0) return false;
            const std::string mid = tail.substr(1, tail.size() - 8);
            if (mid.empty() || mid.find('.') != std::string::npos) return false;
        }
        mod = rest.substr(0, mpos);
        is_a_out = is_a;
        return true;
    };
    std::string mod;
    if (!strip_lora(".lora_A", true, mod) && !strip_lora(".lora_B", false, mod) &&
        !strip_lora(".lora_a", true, mod) && !strip_lora(".lora_b", false, mod)) {
        return false;
    }
    LoopTarget tgt = LoopTarget::kCount;
    if (!map_module_to_target(mod, tgt)) return false;
    layer_out = layer;
    target_out = tgt;
    if (module_out != nullptr) *module_out = mod;
    return true;
}

inline bool is_gdn_target(LoopTarget t) noexcept {
    return t == LoopTarget::kGdnQkv || t == LoopTarget::kGdnZ || t == LoopTarget::kGdnA ||
           t == LoopTarget::kGdnB || t == LoopTarget::kGdnOut;
}

/// Exact GDN value-head HF -> GGUF tiled permutation: `t = (v % R) * HK + v / R`.
inline void permute_gdn_vhead(std::vector<float>& m, int64_t rows, int64_t cols, bool by_rows,
                              int64_t row0, int64_t hk, int64_t hv, int64_t dv) {
    if (hk <= 0 || hv <= hk || (hv % hk) != 0 || dv <= 0) return;
    const int64_t R = hv / hk;
    const std::vector<float> src = m;
    for (int64_t v = 0; v < hv; ++v) {
        const int64_t t = (v % R) * hk + v / R;
        if (by_rows) {
            for (int64_t d = 0; d < dv; ++d) {
                std::copy_n(src.begin() + (row0 + v * dv + d) * cols, cols,
                            m.begin() + (row0 + t * dv + d) * cols);
            }
        } else {
            for (int64_t r = 0; r < rows; ++r) {
                std::copy_n(src.begin() + r * cols + v * dv, dv,
                            m.begin() + r * cols + t * dv);
            }
        }
    }
}

inline bool parse_adapter_config_json(const std::string& path, PeftConfig& cfg, std::string& err) {
    cfg = PeftConfig{};
    if (path.empty()) return true;
    std::ifstream f(path);
    if (!f) { err = "lora: cannot open adapter_config.json: " + path; return false; }
    const std::string txt((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    JsonVal root;
    if (!parse_json(txt, root) || root.type != JsonVal::kObj) {
        err = "lora: failed to parse adapter_config.json: " + path;
        return false;
    }
    cfg.found = true;
    if (auto it = root.obj.find("r"); it != root.obj.end() && it->second.type == JsonVal::kNum)
        cfg.r = static_cast<int>(std::llround(it->second.num));
    if (auto it = root.obj.find("lora_alpha"); it != root.obj.end() && it->second.type == JsonVal::kNum) {
        cfg.lora_alpha = static_cast<float>(it->second.num);
        cfg.has_alpha = true;
    }
    if (auto it = root.obj.find("use_rslora"); it != root.obj.end() && it->second.type == JsonVal::kBool)
        cfg.use_rslora = it->second.b;
    if (auto it = root.obj.find("alpha_pattern"); it != root.obj.end() && it->second.type == JsonVal::kObj) {
        for (const auto& [k, v] : it->second.obj) {
            if (v.type == JsonVal::kNum) cfg.alpha_pattern[k] = static_cast<float>(v.num);
        }
    }
    return true;
}

inline bool load_safetensors_f32(const std::string& path, std::map<std::string, HostTensor>& out, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "lora: cannot open " + path; return false; }
    f.seekg(0, std::ios::end);
    const std::streamoff fsz_off = f.tellg();
    if (fsz_off < 8) { err = "lora: file too small in " + path; return false; }
    const uint64_t file_size = static_cast<uint64_t>(fsz_off);
    f.seekg(0, std::ios::beg);
    uint64_t hdr_len = 0;
    f.read(reinterpret_cast<char*>(&hdr_len), 8);
    if (!f || hdr_len == 0 || hdr_len > (128ull << 20) || hdr_len > file_size - 8ull) {
        err = "lora: invalid safetensors header length in " + path;
        return false;
    }
    std::string hdr(static_cast<size_t>(hdr_len), '\0');
    f.read(hdr.data(), static_cast<std::streamsize>(hdr_len));
    if (!f) { err = "lora: truncated safetensors header in " + path; return false; }
    JsonVal root;
    if (!parse_json(hdr, root) || root.type != JsonVal::kObj) {
        err = "lora: failed to parse safetensors JSON header in " + path;
        return false;
    }
    const uint64_t data_base = 8ull + hdr_len;
    std::vector<uint8_t> raw;
    for (const auto& [name, val] : root.obj) {
        if (name == "__metadata__" || val.type != JsonVal::kObj) continue;
        auto it_dt = val.obj.find("dtype");
        auto it_sh = val.obj.find("shape");
        auto it_of = val.obj.find("data_offsets");
        if (it_dt == val.obj.end() || it_sh == val.obj.end() || it_of == val.obj.end() ||
            it_dt->second.type != JsonVal::kStr || it_sh->second.type != JsonVal::kArr ||
            it_of->second.type != JsonVal::kArr || it_of->second.arr.size() != 2) {
            err = "lora: malformed tensor entry '" + name + "'";
            return false;
        }
        const std::string& dtype = it_dt->second.str;
        const auto& j_off0 = it_of->second.arr[0];
        const auto& j_off1 = it_of->second.arr[1];
        constexpr double kMaxExactIntDouble = 9007199254740992.0;  // 2^53
        if (j_off0.type != JsonVal::kNum || j_off1.type != JsonVal::kNum ||
            !std::isfinite(j_off0.num) || !std::isfinite(j_off1.num) ||
            j_off0.num < 0.0 || j_off1.num < 0.0 ||
            j_off0.num > kMaxExactIntDouble || j_off1.num > kMaxExactIntDouble) {
            err = "lora: non-finite or out-of-range tensor offsets for " + name;
            return false;
        }
        const uint64_t off0 = static_cast<uint64_t>(j_off0.num);
        const uint64_t off1 = static_cast<uint64_t>(j_off1.num);
        if (off1 < off0 || data_base > file_size || off1 > file_size - data_base) {
            err = "lora: tensor offsets invalid for " + name;
            return false;
        }
        const uint64_t nbytes = off1 - off0;
        const uint64_t elem_bytes = (dtype == "F32") ? 4u : ((dtype == "BF16" || dtype == "F16") ? 2u : 0u);
        if (elem_bytes == 0) { err = "lora: unsupported dtype '" + dtype + "' for " + name; return false; }
        HostTensor ht;
        uint64_t nelem = 1;
        for (const auto& d : it_sh->second.arr) {
            if (d.type != JsonVal::kNum || !std::isfinite(d.num) ||
                d.num < 0.0 || d.num > kMaxExactIntDouble) {
                err = "lora: non-finite or out-of-range shape dimension for " + name;
                return false;
            }
            const int64_t dim = static_cast<int64_t>(d.num);
            if (dim < 0 || (dim > 0 && nelem > (nbytes / elem_bytes) / static_cast<uint64_t>(dim))) {
                err = "lora: invalid shape for " + name;
                return false;
            }
            ht.shape.push_back(dim);
            nelem *= static_cast<uint64_t>(dim);
        }
        if (nelem * elem_bytes != nbytes) { err = "lora: byte size mismatch for " + name; return false; }
        raw.resize(static_cast<size_t>(nbytes));
        f.seekg(static_cast<std::streamoff>(data_base + off0), std::ios::beg);
        f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(nbytes));
        if (!f) { err = "lora: truncated data for " + name; return false; }
        ht.data.resize(static_cast<size_t>(nelem));
        if (dtype == "F32") {
            std::memcpy(ht.data.data(), raw.data(), static_cast<size_t>(nbytes));
        } else if (dtype == "BF16") {
            const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
            for (uint64_t i = 0; i < nelem; ++i) ht.data[i] = strata::kernels::f32_from_bf16(src[i]);
        } else {
            const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
            for (uint64_t i = 0; i < nelem; ++i) ht.data[i] = strata::kernels::f32_from_f16(src[i]);
        }
        out.emplace(name, std::move(ht));
    }
    return true;
}

inline float resolve_module_alpha(const PeftConfig& cfg, int64_t layer, const std::string& mod_suffix, int rank) {
    if (!cfg.alpha_pattern.empty()) {
        const std::string layer_mod = "layers." + std::to_string(layer) + "." + mod_suffix;
        for (const auto& [pat, val] : cfg.alpha_pattern) {
            if (pat == layer_mod || pat == mod_suffix) return val;
        }
        const size_t last_dot = mod_suffix.rfind('.');
        const std::string leaf = (last_dot == std::string::npos) ? mod_suffix : mod_suffix.substr(last_dot + 1);
        for (const auto& [pat, val] : cfg.alpha_pattern) {
            if (pat == leaf) return val;
            if (layer_mod.size() >= pat.size() &&
                layer_mod.compare(layer_mod.size() - pat.size(), pat.size(), pat) == 0) {
                return val;
            }
        }
    }
    return cfg.has_alpha ? cfg.lora_alpha : static_cast<float>(rank);
}

inline uint64_t compute_peft_lora_content_hash(const PeftConfig& cfg, float user_scale,
                                               const std::vector<PeftLoraMatrix>& matrices) {
    uint64_t h = 14695981039346656037ull;
    auto mix = [&](const void* data, size_t n) {
        const auto* p = static_cast<const uint8_t*>(data);
        for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= 1099511628211ull; }
    };
    auto mix_u64 = [&](uint64_t v) { mix(&v, sizeof v); };
    auto mix_f32 = [&](float v) { uint32_t b = 0; if (v != 0.0f) std::memcpy(&b, &v, 4); mix(&b, 4); };
    mix_u64(cfg.found ? 1ull : 0ull);
    mix_u64(static_cast<uint64_t>(static_cast<uint32_t>(cfg.r)));
    mix_f32(cfg.lora_alpha);
    mix_f32(user_scale);
    mix_u64(static_cast<uint64_t>(matrices.size()));
    for (const auto& m : matrices) {
        mix_u64(static_cast<uint64_t>(m.layer));
        mix_u64(static_cast<uint64_t>(static_cast<int>(m.target)));
        mix_u64(static_cast<uint64_t>(m.in_dim));
        mix_u64(static_cast<uint64_t>(m.out_dim));
        mix_u64(static_cast<uint64_t>(m.rank));
        mix_f32(m.effective_scale);
        if (!m.a.empty()) mix(m.a.data(), m.a.size() * sizeof(float));
        if (!m.b_eff.empty()) mix(m.b_eff.data(), m.b_eff.size() * sizeof(float));
    }
    return h == 0 ? 1ull : h;
}

inline bool load_peft_lora_host(const std::string& path, float user_scale, int64_t n_layers, int max_rank,
                                PeftLoraBundle& out, std::string& err, const LoraGeometrySpec* geo = nullptr) {
    out = PeftLoraBundle{};
    out.user_scale = user_scale;
    if (!std::isfinite(user_scale)) { err = "lora: scale must be finite"; return false; }
    if (!resolve_peft_paths(path, out.safetensors_path, out.config_path, err)) return false;
    PeftConfig cfg;
    if (!parse_adapter_config_json(out.config_path, cfg, err)) return false;
    out.config_r = cfg.r;
    out.config_alpha = cfg.has_alpha ? cfg.lora_alpha : static_cast<float>(cfg.r);
    out.use_rslora = cfg.use_rslora;

    std::map<std::string, HostTensor> tensors;
    if (!load_safetensors_f32(out.safetensors_path, tensors, err)) return false;

    struct PendingPair { const HostTensor* a = nullptr; const HostTensor* b = nullptr; std::string mod_suffix; };
    std::map<std::pair<int64_t, int>, PendingPair> grouped;
    for (const auto& [name, ht] : tensors) {
        int64_t layer = -1;
        LoopTarget tgt = LoopTarget::kCount;
        bool is_a = false;
        std::string mod_suffix;
        if (!parse_peft_module_key(name, layer, tgt, is_a, &mod_suffix)) {
            ++out.skipped_tensors;
            if (out.first_skipped.empty()) out.first_skipped = name;
            continue;
        }
        if (layer < 0 || layer >= n_layers) {
            err = "lora: layer " + std::to_string(layer) + " out of range [0, " + std::to_string(n_layers) + ")";
            return false;
        }
        auto& slot = grouped[{layer, static_cast<int>(tgt)}];
        slot.mod_suffix = mod_suffix;
        if (is_a) {
            if (slot.a != nullptr) { err = "lora: duplicate lora_A for '" + name + "'"; return false; }
            slot.a = &ht;
        } else {
            if (slot.b != nullptr) { err = "lora: duplicate lora_B for '" + name + "'"; return false; }
            slot.b = &ht;
        }
    }
    if (grouped.empty()) {
        err = "lora: no supported dense Qwen4 LoRA tensors found in " + out.safetensors_path;
        return false;
    }

    const bool do_vhead_perm = [] {
        const char* e = std::getenv("STRATA_LOOP_VHEAD_ORDER");
        return !(e != nullptr && std::strcmp(e, "asis") == 0);
    }();

    out.matrices.reserve(grouped.size());
    for (const auto& [key, pair] : grouped) {
        const int64_t layer = key.first;
        const LoopTarget tgt = static_cast<LoopTarget>(key.second);
        if (pair.a == nullptr || pair.b == nullptr) {
            err = "lora: incomplete A/B pair at layer " + std::to_string(layer) + " (" + pair.mod_suffix + ")";
            return false;
        }
        const HostTensor& ta = *pair.a;
        const HostTensor& tb = *pair.b;
        if (ta.shape.size() != 2 || tb.shape.size() != 2 || ta.shape[0] != tb.shape[1]) {
            err = "lora: invalid shapes at layer " + std::to_string(layer) + " (" + pair.mod_suffix + ")";
            return false;
        }
        constexpr int64_t kMaxIntDim = static_cast<int64_t>(std::numeric_limits<int>::max());
        if (ta.shape[0] <= 0 || ta.shape[0] > static_cast<int64_t>(max_rank) ||
            ta.shape[1] <= 0 || ta.shape[1] > kMaxIntDim ||
            tb.shape[0] <= 0 || tb.shape[0] > kMaxIntDim) {
            err = "lora: unsupported dimensions at layer " + std::to_string(layer);
            return false;
        }
        const int rank = static_cast<int>(ta.shape[0]);
        const int in_dim = static_cast<int>(ta.shape[1]);
        const int out_dim = static_cast<int>(tb.shape[0]);
        if (geo != nullptr && geo->validate_geometry) {
            const int64_t exp_in = geo->expected_in[static_cast<int>(tgt)];
            const int64_t exp_out = geo->expected_out[static_cast<int>(tgt)];
            if (exp_in > 0 && exp_out > 0 && (in_dim != exp_in || out_dim != exp_out)) {
                err = "lora: dimension mismatch at layer " + std::to_string(layer) + " (" + pair.mod_suffix + ")";
                return false;
            }
        }
        const float alpha_eff = resolve_module_alpha(cfg, layer, pair.mod_suffix, rank);
        const float denom = cfg.use_rslora ? std::sqrt(static_cast<float>(rank)) : static_cast<float>(rank);
        const float base_scale = alpha_eff / denom;
        const float eff_scale = base_scale * user_scale;

        PeftLoraMatrix m{};
        m.layer = layer;
        m.target = tgt;
        m.rank = rank;
        m.in_dim = in_dim;
        m.out_dim = out_dim;
        m.base_alpha_scale = base_scale;
        m.effective_scale = eff_scale;
        m.a = ta.data;
        m.b_unit.resize(tb.data.size());
        m.b_eff.resize(tb.data.size());
        for (size_t i = 0; i < tb.data.size(); ++i) {
            m.b_unit[i] = tb.data[i] * base_scale;
            m.b_eff[i] = tb.data[i] * eff_scale;
        }
        if (do_vhead_perm && is_gdn_target(tgt) && geo != nullptr) {
            const int64_t HK = geo->ssm_k_heads;
            const int64_t HV = geo->ssm_v_heads;
            const int64_t DV = geo->ssm_value_dim / std::max<int64_t>(1, HV);
            const int64_t KD = HK * geo->ssm_state_size;
            switch (tgt) {
                case LoopTarget::kGdnQkv:
                    permute_gdn_vhead(m.b_unit, out_dim, rank, true, 2 * KD, HK, HV, DV);
                    permute_gdn_vhead(m.b_eff,  out_dim, rank, true, 2 * KD, HK, HV, DV);
                    break;
                case LoopTarget::kGdnZ:
                    permute_gdn_vhead(m.b_unit, out_dim, rank, true, 0, HK, HV, DV);
                    permute_gdn_vhead(m.b_eff,  out_dim, rank, true, 0, HK, HV, DV);
                    break;
                case LoopTarget::kGdnA:
                case LoopTarget::kGdnB:
                    permute_gdn_vhead(m.b_unit, out_dim, rank, true, 0, HK, HV, 1);
                    permute_gdn_vhead(m.b_eff,  out_dim, rank, true, 0, HK, HV, 1);
                    break;
                case LoopTarget::kGdnOut:
                    permute_gdn_vhead(m.a, rank, in_dim, false, 0, HK, HV, DV);
                    break;
                default: break;
            }
        }
        out.matrices.push_back(std::move(m));
    }
    out.content_hash = compute_peft_lora_content_hash(cfg, user_scale, out.matrices);
    return true;
}

}  // namespace strata::agx::peft_lora
