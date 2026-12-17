// include/strata/kernels/peft_lora_loader.hpp - Single-pass PEFT Safetensors LoRA parser & host loader.
//
// Shared by src/kernels/cuda/loop_adapter.cu (--lora FILE[:SCALE]) and host unit tests (lora_single_pass_test).
// Pure C++17, zero CUDA dependencies, zero overhead when --lora is unset.
#pragma once

#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/loop_adapter.hpp"

#include <algorithm>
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

namespace strata::kernels::peft_lora {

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
                        if (cp < 0x80) out.push_back((char) cp);
                        else out.push_back('?');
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
        if (c == '"') {
            v.type = JsonVal::kStr;
            return parse_str(v.str);
        }
        if (c == '{') {
            v.type = JsonVal::kObj;
            ++p;
            skip();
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
            ++p;
            skip();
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
        if (s.compare(p, 4, "true") == 0) { v.type = JsonVal::kBool; v.b = true; p += 4; return true; }
        if (s.compare(p, 5, "false") == 0) { v.type = JsonVal::kBool; v.b = false; p += 5; return true; }
        if (s.compare(p, 4, "null") == 0) { v.type = JsonVal::kNull; p += 4; return true; }
        if (c == '-' || (c >= '0' && c <= '9')) {
            char* endp = nullptr;
            v.num = std::strtod(s.c_str() + p, &endp);
            if (endp == s.c_str() + p) return false;
            p = (size_t) (endp - s.c_str());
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
    float effective_scale = 1.0f;
    std::vector<float> a;      ///< [rank, in_dim] FP32 row-major
    std::vector<float> b_eff;  ///< [out_dim, rank] FP32 row-major (pre-multiplied by effective_scale)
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

/// Parse `--lora FILE[:SCALE]` into `(path, scale)`.
/// Supports directory or file paths (including Windows drive prefixes like `C:\dir\lora:0.75`).
inline bool parse_lora_spec(const std::string& spec, std::string& path_out, float& scale_out, std::string& err) {
    path_out.clear();
    scale_out = 1.0f;
    if (spec.empty()) {
        err = "lora: empty --lora specification";
        return false;
    }
    const size_t last_sep = spec.find_last_of("/\\");
    const size_t colon = spec.rfind(':');
    const bool is_win_drive_only =
        (last_sep == std::string::npos && colon == 1 && std::isalpha((unsigned char) spec[0]));
    const bool has_trailing_colon =
        (colon != std::string::npos) && !is_win_drive_only &&
        (last_sep == std::string::npos || colon > last_sep);

    if (has_trailing_colon) {
        std::error_code ec;
        const bool literal_exists = std::filesystem::exists(spec, ec);
        if (!literal_exists) {
            const std::string lhs = spec.substr(0, colon);
            const std::string rhs = spec.substr(colon + 1);
            if (lhs.empty()) {
                err = "lora: empty path before ':' in '" + spec + "'";
                return false;
            }
            if (rhs.empty()) {
                err = "lora: empty scale after ':' in '" + spec + "'";
                return false;
            }
            char* endp = nullptr;
            const float val = std::strtof(rhs.c_str(), &endp);
            if (endp == rhs.c_str() || *endp != '\0' || !std::isfinite(val)) {
                err = "lora: invalid scale '" + rhs + "' in '" + spec + "' (expected finite float)";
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

/// Resolve a directory or `.safetensors` path to `(adapter_model.safetensors, adapter_config.json)`.
inline bool resolve_peft_paths(const std::string& path, std::string& safetensors_path, std::string& config_path,
                               std::string& err) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path p(path);
    if (!fs::exists(p, ec)) {
        err = "lora: path does not exist: " + path;
        return false;
    }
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
    if (!fs::is_regular_file(p, ec)) {
        err = "lora: not a regular file or directory: " + path;
        return false;
    }
    safetensors_path = p.string();
    const fs::path cfg = p.parent_path() / "adapter_config.json";
    config_path = fs::is_regular_file(cfg, ec) ? cfg.string() : std::string{};
    return true;
}

/// Map a Qwen4 / Qwen3.8 dense projection module suffix to `LoopTarget`.
inline bool map_module_to_target(const std::string& mod, LoopTarget& out) {
    if (mod == "linear_attn.in_proj_qkv") { out = LoopTarget::kGdnQkv; return true; }
    if (mod == "linear_attn.in_proj_z") { out = LoopTarget::kGdnZ; return true; }
    if (mod == "linear_attn.in_proj_a") { out = LoopTarget::kGdnA; return true; }
    if (mod == "linear_attn.in_proj_b") { out = LoopTarget::kGdnB; return true; }
    if (mod == "linear_attn.out_proj") { out = LoopTarget::kGdnOut; return true; }
    if (mod == "self_attn.q_proj") { out = LoopTarget::kQsaQ; return true; }
    if (mod == "self_attn.k_proj") { out = LoopTarget::kQsaK; return true; }
    if (mod == "self_attn.v_proj") { out = LoopTarget::kQsaV; return true; }
    if (mod == "self_attn.o_proj") { out = LoopTarget::kQsaO; return true; }
    if (mod == "mlp.gate") { out = LoopTarget::kMoeGate; return true; }
    if (mod == "mlp.shared_expert.gate_proj") { out = LoopTarget::kShGate; return true; }
    if (mod == "mlp.shared_expert.up_proj") { out = LoopTarget::kShUp; return true; }
    if (mod == "mlp.shared_expert.down_proj") { out = LoopTarget::kShDown; return true; }
    return false;
}

/// Parse a PEFT Safetensors tensor name into `(layer, target, is_lora_a, module_suffix)`.
/// Accepts standard HF PEFT naming:
///   base_model.model.model.language_model.layers.<L>.<mod>.lora_A.weight
///   base_model.model.model.layers.<L>.<mod>.lora_A.weight
///   model.language_model.layers.<L>.<mod>.lora_A.default.weight
///   model.layers.<L>.<mod>.lora_a.weight
/// Rejects MTP (`mtp.layers.*`), vision (`visual.*`, `vision_tower.*`), and routed experts.
inline bool parse_peft_module_key(const std::string& key, int64_t& layer_out, LoopTarget& target_out, bool& is_a_out,
                                  std::string* module_out = nullptr) {
    size_t pos = 0;
    if (key.rfind("layers.", 0) == 0) {
        pos = 7;
    } else {
        const size_t found = key.find(".layers.");
        if (found == std::string::npos) return false;
        const std::string prefix = key.substr(0, found + 1);
        // Reject non-language-model subtrees (MTP draft layers, vision encoder, projector).
        if (prefix.find("mtp.") != std::string::npos || prefix.find("visual.") != std::string::npos ||
            prefix.find("vision_tower.") != std::string::npos || prefix.find("vision_model.") != std::string::npos ||
            prefix.find("mm_projector.") != std::string::npos) {
            return false;
        }
        pos = found + 8;
    }

    // Parse layer integer.
    size_t dot = key.find('.', pos);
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
        // Allow "", ".weight", or ".<adapter_name>.weight" (single adapter segment without extra dots).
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

inline bool parse_adapter_config_json(const std::string& path, PeftConfig& cfg, std::string& err) {
    cfg = PeftConfig{};
    if (path.empty()) return true;
    std::ifstream f(path);
    if (!f) {
        err = "lora: cannot open adapter_config.json: " + path;
        return false;
    }
    const std::string txt((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    JsonVal root;
    if (!parse_json(txt, root) || root.type != JsonVal::kObj) {
        err = "lora: failed to parse adapter_config.json: " + path;
        return false;
    }
    cfg.found = true;
    auto it_r = root.obj.find("r");
    if (it_r != root.obj.end() && it_r->second.type == JsonVal::kNum) {
        cfg.r = (int) std::llround(it_r->second.num);
    }
    auto it_a = root.obj.find("lora_alpha");
    if (it_a != root.obj.end() && it_a->second.type == JsonVal::kNum) {
        cfg.lora_alpha = (float) it_a->second.num;
        cfg.has_alpha = true;
    }
    auto it_rs = root.obj.find("use_rslora");
    if (it_rs != root.obj.end() && it_rs->second.type == JsonVal::kBool) {
        cfg.use_rslora = it_rs->second.b;
    }
    auto it_ap = root.obj.find("alpha_pattern");
    if (it_ap != root.obj.end() && it_ap->second.type == JsonVal::kObj) {
        for (const auto& [k, v] : it_ap->second.obj) {
            if (v.type == JsonVal::kNum) cfg.alpha_pattern[k] = (float) v.num;
        }
    }
    return true;
}

inline bool load_safetensors_f32(const std::string& path, std::map<std::string, HostTensor>& out, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "lora: cannot open " + path;
        return false;
    }
    f.seekg(0, std::ios::end);
    const std::streamoff fsz_off = f.tellg();
    if (fsz_off < 8) {
        err = "lora: file too small for safetensors header in " + path;
        return false;
    }
    const uint64_t file_size = (uint64_t) fsz_off;
    f.seekg(0, std::ios::beg);
    uint64_t hdr_len = 0;
    f.read(reinterpret_cast<char*>(&hdr_len), 8);
    if (!f || hdr_len == 0 || hdr_len > (128ull << 20) || hdr_len > file_size - 8ull) {
        err = "lora: invalid safetensors header length in " + path;
        return false;
    }
    std::string hdr((size_t) hdr_len, '\0');
    f.read(hdr.data(), (std::streamsize) hdr_len);
    if (!f) {
        err = "lora: truncated safetensors header in " + path;
        return false;
    }
    JsonVal root;
    if (!parse_json(hdr, root) || root.type != JsonVal::kObj) {
        err = "lora: failed to parse safetensors JSON header in " + path;
        return false;
    }
    const uint64_t data_base = 8ull + hdr_len;
    std::vector<uint8_t> raw;
    for (const auto& [name, val] : root.obj) {
        if (name == "__metadata__") continue;
        if (val.type != JsonVal::kObj) continue;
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
        const uint64_t off0 = (uint64_t) it_of->second.arr[0].num;
        const uint64_t off1 = (uint64_t) it_of->second.arr[1].num;
        if (off1 < off0) {
            err = "lora: invalid offsets for " + name;
            return false;
        }
        if (data_base > file_size || off1 > file_size - data_base) {
            err = "lora: tensor offsets out of file bounds for " + name;
            return false;
        }
        const uint64_t nbytes = off1 - off0;
        uint64_t elem_bytes = 0;
        if (dtype == "F32") elem_bytes = 4;
        else if (dtype == "BF16" || dtype == "F16") elem_bytes = 2;
        else {
            err = "lora: unsupported dtype '" + dtype + "' for " + name;
            return false;
        }
        HostTensor ht;
        uint64_t nelem = 1;
        for (const auto& d : it_sh->second.arr) {
            const int64_t dim = (int64_t) d.num;
            if (dim < 0) {
                err = "lora: negative dimension in " + name;
                return false;
            }
            if (dim > 0 && nelem > (nbytes / elem_bytes) / (uint64_t) dim) {
                err = "lora: shape overflows tensor byte length for " + name;
                return false;
            }
            ht.shape.push_back(dim);
            nelem *= (uint64_t) dim;
        }
        if (nbytes != nelem * elem_bytes) {
            err = "lora: " + dtype + " byte size mismatch for " + name;
            return false;
        }
        raw.resize((size_t) nbytes);
        if (nbytes > 0) {
            f.seekg((std::streamoff) (data_base + off0), std::ios::beg);
            f.read(reinterpret_cast<char*>(raw.data()), (std::streamsize) nbytes);
            if (!f) {
                err = "lora: truncated tensor data for " + name;
                return false;
            }
        }

        ht.data.resize((size_t) nelem);
        if (dtype == "F32") {
            if (nbytes > 0) std::memcpy(ht.data.data(), raw.data(), (size_t) nbytes);
        } else if (dtype == "BF16") {
            const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
            for (uint64_t i = 0; i < nelem; ++i) ht.data[i] = f32_from_bf16(src[i]);
        } else {
            const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
            for (uint64_t i = 0; i < nelem; ++i) ht.data[i] = f32_from_f16(src[i]);
        }
        out.emplace(name, std::move(ht));
    }
    return true;
}

/// Resolve alpha override for a module from `adapter_config.json`'s `alpha_pattern`, if present.
inline float resolve_module_alpha(const PeftConfig& cfg, int64_t layer, const std::string& mod_suffix, int rank) {
    if (!cfg.alpha_pattern.empty()) {
        const std::string layer_mod = "layers." + std::to_string(layer) + "." + mod_suffix;
        // Exact match first, then suffix match (PEFT keys may be full module path or short module name).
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
    if (cfg.has_alpha) return cfg.lora_alpha;
    return (float) rank;
}

/// Deterministic 64-bit FNV-1a content digest over canonical loaded adapter config + matrices.
inline uint64_t compute_peft_lora_content_hash(const PeftConfig& cfg, float user_scale,
                                               const std::vector<PeftLoraMatrix>& matrices) {
    uint64_t h = 14695981039346656037ull;
    auto mix_bytes = [&](const void* data, size_t n) {
        const auto* p = static_cast<const uint8_t*>(data);
        for (size_t i = 0; i < n; ++i) {
            h ^= p[i];
            h *= 1099511628211ull;
        }
    };
    auto mix_u64 = [&](uint64_t v) {
        uint8_t buf[8];
        for (int i = 0; i < 8; ++i) buf[i] = (uint8_t) ((v >> (i * 8)) & 0xffu);
        mix_bytes(buf, 8);
    };
    auto mix_f32 = [&](float v) {
        uint32_t bits = 0;
        if (v != 0.0f) std::memcpy(&bits, &v, sizeof bits);  // canonicalize -0.0f -> +0.0f
        uint8_t buf[4];
        for (int i = 0; i < 4; ++i) buf[i] = (uint8_t) ((bits >> (i * 8)) & 0xffu);
        mix_bytes(buf, 4);
    };
    auto mix_str = [&](const std::string& s) {
        mix_u64((uint64_t) s.size());
        if (!s.empty()) mix_bytes(s.data(), s.size());
    };

    // Relevant adapter_config.json parameters + user_scale
    mix_u64(cfg.found ? 1ull : 0ull);
    mix_u64((uint64_t) (uint32_t) cfg.r);
    mix_u64(cfg.has_alpha ? 1ull : 0ull);
    mix_f32(cfg.lora_alpha);
    mix_u64(cfg.use_rslora ? 1ull : 0ull);
    mix_u64((uint64_t) cfg.alpha_pattern.size());
    for (const auto& [k, v] : cfg.alpha_pattern) {
        mix_str(k);
        mix_f32(v);
    }
    mix_f32(user_scale);

    // Canonical (layer, target)-sorted matrices + exact weights
    mix_u64((uint64_t) matrices.size());
    for (const auto& m : matrices) {
        mix_u64((uint64_t) m.layer);
        mix_u64((uint64_t) (uint32_t) (int) m.target);
        mix_u64((uint64_t) (uint32_t) m.in_dim);
        mix_u64((uint64_t) (uint32_t) m.out_dim);
        mix_u64((uint64_t) (uint32_t) m.rank);
        mix_f32(m.effective_scale);
        mix_u64((uint64_t) m.a.size());
        for (float v : m.a) mix_f32(v);
        mix_u64((uint64_t) m.b_eff.size());
        for (float v : m.b_eff) mix_f32(v);
    }
    return h == 0 ? 1ull : h;
}

/// Load a single-pass PEFT Safetensors LoRA checkpoint on the host and pre-fold `B_eff = B * (alpha/r * user_scale)`.
/// When `geo != nullptr && geo->validate_geometry`, hard-rejects any target `(in_dim, out_dim)` or QSA/GDN layer mismatch.
inline bool load_peft_lora_host(const std::string& path, float user_scale, int64_t n_layers, int max_rank,
                                PeftLoraBundle& out, std::string& err, const LoraGeometrySpec* geo = nullptr) {
    out = PeftLoraBundle{};
    out.user_scale = user_scale;
    if (!std::isfinite(user_scale)) {
        err = "lora: scale must be finite";
        return false;
    }
    if (geo != nullptr && geo->validate_geometry && !geo->is_qsa.empty() &&
        (int64_t) geo->is_qsa.size() != n_layers) {
        err = "lora: geometry is_qsa mask length (" + std::to_string(geo->is_qsa.size()) +
              ") does not match n_layers (" + std::to_string(n_layers) + ")";
        return false;
    }
    if (!resolve_peft_paths(path, out.safetensors_path, out.config_path, err)) return false;

    PeftConfig cfg;
    if (!parse_adapter_config_json(out.config_path, cfg, err)) return false;
    out.config_r = cfg.r;
    out.config_alpha = cfg.has_alpha ? cfg.lora_alpha : (float) cfg.r;
    out.use_rslora = cfg.use_rslora;

    std::map<std::string, HostTensor> tensors;
    if (!load_safetensors_f32(out.safetensors_path, tensors, err)) return false;

    struct PendingPair {
        const HostTensor* a = nullptr;
        const HostTensor* b = nullptr;
        std::string mod_suffix;
    };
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
            err = "lora: layer index " + std::to_string(layer) + " in '" + name + "' out of range [0, " +
                  std::to_string(n_layers) + ")";
            return false;
        }
        PendingPair& slot = grouped[{layer, (int) tgt}];
        slot.mod_suffix = mod_suffix;
        if (is_a) {
            if (slot.a != nullptr) { err = "lora: duplicate lora_A tensor for '" + name + "'"; return false; }
            slot.a = &ht;
        } else {
            if (slot.b != nullptr) { err = "lora: duplicate lora_B tensor for '" + name + "'"; return false; }
            slot.b = &ht;
        }
    }

    if (grouped.empty()) {
        err = "lora: no supported dense Qwen4 LoRA tensors found in " + out.safetensors_path;
        if (out.skipped_tensors > 0) {
            err += " (skipped " + std::to_string(out.skipped_tensors) + " unsupported tensors, e.g. '" +
                   out.first_skipped + "')";
        }
        return false;
    }

    out.matrices.reserve(grouped.size());
    for (const auto& [key, pair] : grouped) {
        const int64_t layer = key.first;
        const LoopTarget tgt = (LoopTarget) key.second;
        if (pair.a == nullptr || pair.b == nullptr) {
            err = "lora: incomplete A/B pair at layer " + std::to_string(layer) + " (" + pair.mod_suffix + ")";
            return false;
        }
        const HostTensor& ta = *pair.a;
        const HostTensor& tb = *pair.b;
        if (ta.shape.size() != 2 || tb.shape.size() != 2 || ta.shape[0] != tb.shape[1]) {
            err = "lora: invalid LoRA shapes at layer " + std::to_string(layer) + " (" + pair.mod_suffix + ")";
            return false;
        }
        const int rank = (int) ta.shape[0];
        const int in_dim = (int) ta.shape[1];
        const int out_dim = (int) tb.shape[0];
        if (rank <= 0 || rank > max_rank || in_dim <= 0 || out_dim <= 0) {
            err = "lora: unsupported LoRA dimensions (rank=" + std::to_string(rank) + ", in=" +
                  std::to_string(in_dim) + ", out=" + std::to_string(out_dim) + ") at layer " +
                  std::to_string(layer) + " (" + pair.mod_suffix + ")";
            return false;
        }
        if (geo != nullptr && geo->validate_geometry) {
            const bool layer_is_qsa = !geo->is_qsa.empty()
                                          ? (geo->is_qsa[(size_t) layer] != 0)
                                          : (geo->qsa_interval > 0 &&
                                             (layer % geo->qsa_interval) == (geo->qsa_interval - 1));
            const bool tgt_is_gdn =
                (tgt == LoopTarget::kGdnQkv || tgt == LoopTarget::kGdnZ || tgt == LoopTarget::kGdnA ||
                 tgt == LoopTarget::kGdnB || tgt == LoopTarget::kGdnOut);
            const bool tgt_is_qsa =
                (tgt == LoopTarget::kQsaQ || tgt == LoopTarget::kQsaK || tgt == LoopTarget::kQsaV ||
                 tgt == LoopTarget::kQsaO);
            if (tgt_is_gdn && layer_is_qsa) {
                err = "lora: GDN target '" + pair.mod_suffix + "' attached to QSA layer " +
                      std::to_string(layer);
                return false;
            }
            if (tgt_is_qsa && !layer_is_qsa) {
                err = "lora: QSA target '" + pair.mod_suffix + "' attached to GDN layer " +
                      std::to_string(layer);
                return false;
            }
            const int64_t exp_in = geo->expected_in[(int) tgt];
            const int64_t exp_out = geo->expected_out[(int) tgt];
            if (exp_in <= 0 || exp_out <= 0) {
                err = "lora: target '" + pair.mod_suffix + "' at layer " + std::to_string(layer) +
                      " has no expected geometry dimensions";
                return false;
            }
            if ((int64_t) in_dim != exp_in || (int64_t) out_dim != exp_out) {
                err = "lora: dimension mismatch at layer " + std::to_string(layer) + " (" + pair.mod_suffix +
                      "): adapter has [in=" + std::to_string(in_dim) + ", out=" + std::to_string(out_dim) +
                      "], model expects [in=" + std::to_string(exp_in) + ", out=" + std::to_string(exp_out) + "]";
                return false;
            }
        }

        const float alpha_eff = resolve_module_alpha(cfg, layer, pair.mod_suffix, rank);
        const float denom = cfg.use_rslora ? std::sqrt((float) rank) : (float) rank;
        const float eff_scale = (alpha_eff / denom) * user_scale;

        PeftLoraMatrix m;
        m.layer = layer;
        m.target = tgt;
        m.rank = rank;
        m.in_dim = in_dim;
        m.out_dim = out_dim;
        m.effective_scale = eff_scale;
        m.a = ta.data;
        m.b_eff.resize((size_t) out_dim * (size_t) rank);
        for (size_t i = 0; i < m.b_eff.size(); ++i) {
            m.b_eff[i] = tb.data[i] * eff_scale;
        }
        out.matrices.push_back(std::move(m));
    }

    out.content_hash = compute_peft_lora_content_hash(cfg, user_scale, out.matrices);
    return true;
}

/// Host reference implementation of `loop_lora_add`: `y[t, o] += sum_r (sum_k x[t, k] * A[r, k]) * B_eff[o, r]`.
inline void apply_lora_delta_host(const float* x, int x_ld, float* y, int y_ld, const PeftLoraMatrix& m, int n_tok) {
    if (n_tok <= 0 || m.rank <= 0) return;
    std::vector<float> tmp((size_t) m.rank);
    for (int t = 0; t < n_tok; ++t) {
        const float* xr = x + (size_t) t * (size_t) x_ld;
        float* yr = y + (size_t) t * (size_t) y_ld;
        for (int r = 0; r < m.rank; ++r) {
            const float* ar = m.a.data() + (size_t) r * (size_t) m.in_dim;
            float acc = 0.0f;
            for (int k = 0; k < m.in_dim; ++k) acc += xr[k] * ar[k];
            tmp[(size_t) r] = acc;
        }
        for (int o = 0; o < m.out_dim; ++o) {
            const float* br = m.b_eff.data() + (size_t) o * (size_t) m.rank;
            float acc = 0.0f;
            for (int r = 0; r < m.rank; ++r) acc += tmp[(size_t) r] * br[r];
            yr[o] += acc;
        }
    }
}

}  // namespace strata::kernels::peft_lora
