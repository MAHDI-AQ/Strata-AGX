// src/kernels/lora_single_pass_test.cpp - Host unit tests for single-pass PEFT Safetensors LoRA loading
// (--lora FILE[:SCALE]), module name mapping across all 12 Qwen4 dense targets, and exact A @ B delta parity.
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/peft_lora_loader.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace {

int g_checks = 0;
int g_failed = 0;

#define CHECK(cond)                                                                                  \
    do {                                                                                             \
        ++g_checks;                                                                                  \
        if (!(cond)) {                                                                               \
            ++g_failed;                                                                              \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                     \
        }                                                                                            \
    } while (0)

struct SynthTensor {
    std::string name;
    std::string dtype;  // "F32", "BF16", "F16"
    std::vector<int64_t> shape;
    std::vector<float> f32;
};

void write_safetensors(const std::filesystem::path& path, const std::vector<SynthTensor>& tensors) {
    std::vector<uint8_t> payload;
    std::ostringstream hdr;
    hdr << "{";
    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        const size_t off0 = payload.size();
        if (t.dtype == "F32") {
            const size_t nbytes = t.f32.size() * 4;
            payload.resize(off0 + nbytes);
            if (nbytes > 0) std::memcpy(payload.data() + off0, t.f32.data(), nbytes);
        } else if (t.dtype == "BF16") {
            const size_t nbytes = t.f32.size() * 2;
            payload.resize(off0 + nbytes);
            auto* dst = reinterpret_cast<uint16_t*>(payload.data() + off0);
            for (size_t j = 0; j < t.f32.size(); ++j) dst[j] = strata::kernels::bf16_from_f32(t.f32[j]);
        } else if (t.dtype == "F16") {
            const size_t nbytes = t.f32.size() * 2;
            payload.resize(off0 + nbytes);
            auto* dst = reinterpret_cast<uint16_t*>(payload.data() + off0);
            for (size_t j = 0; j < t.f32.size(); ++j) dst[j] = strata::kernels::f16_from_f32(t.f32[j]);
        }
        const size_t off1 = payload.size();
        if (i > 0) hdr << ",";
        hdr << "\"" << t.name << "\":{\"dtype\":\"" << t.dtype << "\",\"shape\":[";
        for (size_t d = 0; d < t.shape.size(); ++d) {
            if (d > 0) hdr << ",";
            hdr << t.shape[d];
        }
        hdr << "],\"data_offsets\":[" << off0 << "," << off1 << "]}";
    }
    hdr << "}";
    const std::string hdr_str = hdr.str();
    const uint64_t hdr_len = (uint64_t) hdr_str.size();

    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(&hdr_len), 8);
    f.write(hdr_str.data(), (std::streamsize) hdr_len);
    if (!payload.empty()) f.write(reinterpret_cast<const char*>(payload.data()), (std::streamsize) payload.size());
}

void write_text(const std::filesystem::path& path, const std::string& content) {
    std::ofstream f(path);
    f << content;
}

float det_val(int seed) {
    // Deterministic pseudo-random values in [-0.5, 0.5]
    uint32_t x = (uint32_t) seed * 2654435761u;
    x ^= x >> 16;
    x *= 2246822519u;
    x ^= x >> 13;
    return ((float) (x & 0xFFFFu) / 65535.0f) - 0.5f;
}

void test_parse_lora_spec() {
    using namespace strata::kernels::peft_lora;
    std::string p, err;
    float s = 0.0f;

    CHECK(parse_lora_spec("/models/hermes-lora", p, s, err));
    CHECK(p == "/models/hermes-lora");
    CHECK(s == 1.0f);

    CHECK(parse_lora_spec("/models/hermes-lora:0.75", p, s, err));
    CHECK(p == "/models/hermes-lora");
    CHECK(std::fabs(s - 0.75f) < 1e-6f);

    CHECK(parse_lora_spec("/models/adapter_model.safetensors:1.25", p, s, err));
    CHECK(p == "/models/adapter_model.safetensors");
    CHECK(std::fabs(s - 1.25f) < 1e-6f);

    // Windows drive letters must not be split when no scale suffix is present.
    CHECK(parse_lora_spec("C:\\models\\hermes-lora", p, s, err));
    CHECK(p == "C:\\models\\hermes-lora");
    CHECK(s == 1.0f);

    CHECK(parse_lora_spec("C:\\models\\hermes-lora:0.75", p, s, err));
    CHECK(p == "C:\\models\\hermes-lora");
    CHECK(std::fabs(s - 0.75f) < 1e-6f);

    // Invalid specs rejected cleanly.
    CHECK(!parse_lora_spec("", p, s, err));
    CHECK(!parse_lora_spec("/models/lora:", p, s, err));
    CHECK(!parse_lora_spec("/models/lora:abc", p, s, err));
    CHECK(!parse_lora_spec("/models/lora:nan", p, s, err));
    CHECK(!parse_lora_spec("/models/lora:inf", p, s, err));
    CHECK(!parse_lora_spec(":0.75", p, s, err));
}

void test_module_name_mapping_all_12_qwen4_targets() {
    using namespace strata::kernels;
    using namespace strata::kernels::peft_lora;

    struct Case {
        const char* mod;
        LoopTarget want;
    };
    const Case kTargets[] = {
        // 5 GDN projections
        {"linear_attn.in_proj_qkv", LoopTarget::kGdnQkv},
        {"linear_attn.in_proj_z", LoopTarget::kGdnZ},
        {"linear_attn.in_proj_a", LoopTarget::kGdnA},
        {"linear_attn.in_proj_b", LoopTarget::kGdnB},
        {"linear_attn.out_proj", LoopTarget::kGdnOut},
        // 4 QSA projections
        {"self_attn.q_proj", LoopTarget::kQsaQ},
        {"self_attn.k_proj", LoopTarget::kQsaK},
        {"self_attn.v_proj", LoopTarget::kQsaV},
        {"self_attn.o_proj", LoopTarget::kQsaO},
        // 3 Shared-expert projections (total: all 12 Qwen4 dense targets)
        {"mlp.shared_expert.gate_proj", LoopTarget::kShGate},
        {"mlp.shared_expert.up_proj", LoopTarget::kShUp},
        {"mlp.shared_expert.down_proj", LoopTarget::kShDown},
        // Plus MoE router gate (13th supported hook)
        {"mlp.gate", LoopTarget::kMoeGate},
    };
    const char* kPrefixes[] = {
        "base_model.model.model.language_model.layers.17.",
        "base_model.model.model.layers.17.",
        "model.language_model.layers.17.",
        "model.layers.17.",
        "layers.17.",
    };
    const char* kSuffixA[] = {".lora_A.weight", ".lora_A.default.weight", ".lora_a.weight", ".lora_A"};
    const char* kSuffixB[] = {".lora_B.weight", ".lora_B.default.weight", ".lora_b.weight", ".lora_B"};

    for (const auto& c : kTargets) {
        for (const char* pfx : kPrefixes) {
            for (size_t si = 0; si < 4; ++si) {
                int64_t layer = -1;
                LoopTarget tgt = LoopTarget::kCount;
                bool is_a = false;
                std::string mod;
                const std::string ka = std::string(pfx) + c.mod + kSuffixA[si];
                CHECK(parse_peft_module_key(ka, layer, tgt, is_a, &mod));
                CHECK(layer == 17);
                CHECK(tgt == c.want);
                CHECK(is_a == true);
                CHECK(mod == c.mod);

                const std::string kb = std::string(pfx) + c.mod + kSuffixB[si];
                CHECK(parse_peft_module_key(kb, layer, tgt, is_a, &mod));
                CHECK(layer == 17);
                CHECK(tgt == c.want);
                CHECK(is_a == false);
                CHECK(mod == c.mod);
            }
        }
    }

    // Must reject MTP layers, vision encoder layers, routed MoE experts, and lm_head.
    int64_t layer = -1;
    LoopTarget tgt = LoopTarget::kCount;
    bool is_a = false;
    CHECK(!parse_peft_module_key("base_model.model.mtp.layers.0.self_attn.q_proj.lora_A.weight", layer, tgt, is_a));
    CHECK(!parse_peft_module_key("base_model.model.visual.blocks.0.attn.qkv.lora_A.weight", layer, tgt, is_a));
    CHECK(!parse_peft_module_key("base_model.model.vision_tower.layers.2.self_attn.q_proj.lora_A.weight", layer, tgt, is_a));
    CHECK(!parse_peft_module_key("base_model.model.model.language_model.layers.3.mlp.experts.0.gate_proj.lora_A.weight", layer, tgt, is_a));
    CHECK(!parse_peft_module_key("base_model.model.lm_head.lora_A.weight", layer, tgt, is_a));
}

void test_safetensors_loading_and_delta_parity() {
    using namespace strata::kernels;
    using namespace strata::kernels::peft_lora;
    namespace fs = std::filesystem;

    const fs::path tmp_root = fs::temp_directory_path() / "strata_lora_single_pass_test";
    std::error_code ec;
    fs::remove_all(tmp_root, ec);
    fs::create_directories(tmp_root, ec);

    // Test ranks r=8, r=16, r=32 with scale=0.75 and alpha=2*r (so alpha/r * scale == 1.5),
    // exercising F32, BF16, and F16 storage dtypes and all 12 Qwen4 dense targets.
    const int ranks[3] = {8, 16, 32};
    const char* dtypes[3] = {"F32", "BF16", "F16"};
    const float user_scale = 0.75f;

    for (int ri = 0; ri < 3; ++ri) {
        const int r = ranks[ri];
        const float alpha = (float) (2 * r);
        const std::string dt = dtypes[ri];
        const fs::path dir = tmp_root / ("peft_r" + std::to_string(r));
        fs::create_directories(dir, ec);

        write_text(dir / "adapter_config.json",
                   "{\"peft_type\":\"LORA\",\"r\":" + std::to_string(r) +
                       ",\"lora_alpha\":" + std::to_string((int) alpha) + ",\"use_rslora\":false}");

        // Populate all 12 Qwen4 dense targets across a GDN layer (layer 0) and a QSA layer (layer 3).
        struct Entry {
            int layer;
            const char* mod;
            LoopTarget tgt;
            int in_dim;
            int out_dim;
        };
        const Entry entries[] = {
            {0, "linear_attn.in_proj_qkv", LoopTarget::kGdnQkv, 24, 36},
            {0, "linear_attn.in_proj_z", LoopTarget::kGdnZ, 24, 28},
            {0, "linear_attn.in_proj_a", LoopTarget::kGdnA, 24, 16},
            {0, "linear_attn.in_proj_b", LoopTarget::kGdnB, 24, 16},
            {0, "linear_attn.out_proj", LoopTarget::kGdnOut, 28, 24},
            {0, "mlp.shared_expert.gate_proj", LoopTarget::kShGate, 24, 20},
            {0, "mlp.shared_expert.up_proj", LoopTarget::kShUp, 24, 20},
            {0, "mlp.shared_expert.down_proj", LoopTarget::kShDown, 20, 24},
            {3, "self_attn.q_proj", LoopTarget::kQsaQ, 24, 40},
            {3, "self_attn.k_proj", LoopTarget::kQsaK, 24, 16},
            {3, "self_attn.v_proj", LoopTarget::kQsaV, 24, 16},
            {3, "self_attn.o_proj", LoopTarget::kQsaO, 20, 24},
        };

        std::vector<SynthTensor> st_tensors;
        std::map<std::pair<int64_t, int>, std::pair<std::vector<float>, std::vector<float>>> orig_ab;
        int seed = 1000 * (ri + 1);
        for (const auto& e : entries) {
            std::vector<float> a((size_t) r * (size_t) e.in_dim);
            std::vector<float> b((size_t) e.out_dim * (size_t) r);
            for (float& v : a) v = det_val(++seed);
            for (float& v : b) v = det_val(++seed);

            const std::string pfx =
                "base_model.model.model.language_model.layers." + std::to_string(e.layer) + "." + e.mod;
            st_tensors.push_back({pfx + ".lora_A.weight", dt, {r, e.in_dim}, a});
            st_tensors.push_back({pfx + ".lora_B.weight", dt, {e.out_dim, r}, b});

            // Quantized-roundtrip reference so F16/BF16 parity checks exact loaded weights.
            auto roundtrip = [&](const std::vector<float>& src) {
                std::vector<float> out(src.size());
                for (size_t i = 0; i < src.size(); ++i) {
                    if (dt == "BF16") out[i] = f32_from_bf16(bf16_from_f32(src[i]));
                    else if (dt == "F16") out[i] = f32_from_f16(f16_from_f32(src[i]));
                    else out[i] = src[i];
                }
                return out;
            };
            orig_ab[{e.layer, (int) e.tgt}] = {roundtrip(a), roundtrip(b)};
        }

        write_safetensors(dir / "adapter_model.safetensors", st_tensors);

        // Load via directory:scale spec.
        std::string parsed_path, err;
        float parsed_scale = 0.0f;
        CHECK(parse_lora_spec(dir.string() + ":0.75", parsed_path, parsed_scale, err));
        CHECK(std::fabs(parsed_scale - user_scale) < 1e-6f);

        PeftLoraBundle bundle;
        CHECK(load_peft_lora_host(parsed_path, parsed_scale, /*n_layers=*/40, /*max_rank=*/128, bundle, err));
        CHECK(bundle.matrices.size() == 12u);
        CHECK(bundle.skipped_tensors == 0);
        CHECK(bundle.config_r == r);
        CHECK(std::fabs(bundle.config_alpha - alpha) < 1e-6f);

        // Also test loading directly by adapter_model.safetensors file path.
        PeftLoraBundle bundle_file;
        CHECK(load_peft_lora_host((dir / "adapter_model.safetensors").string(), user_scale, 40, 128, bundle_file, err));
        CHECK(bundle_file.matrices.size() == 12u);

        // Verify effective_scale == (alpha / r) * scale == 1.5 and exact A @ B delta parity.
        const float want_scale = (alpha / (float) r) * user_scale;
        for (const auto& m : bundle.matrices) {
            CHECK(m.rank == r);
            CHECK(std::fabs(m.effective_scale - want_scale) < 1e-6f);

            const auto& [ref_a, ref_b] = orig_ab.at({m.layer, (int) m.target});
            // Compute materialized dense delta W_delta = (B @ A) * want_scale, shape [out_dim, in_dim].
            std::vector<float> w_delta((size_t) m.out_dim * (size_t) m.in_dim, 0.0f);
            for (int o = 0; o < m.out_dim; ++o) {
                for (int k = 0; k < m.in_dim; ++k) {
                    double acc = 0.0;
                    for (int rr = 0; rr < r; ++rr) {
                        acc += (double) ref_b[(size_t) o * (size_t) r + (size_t) rr] *
                               (double) ref_a[(size_t) rr * (size_t) m.in_dim + (size_t) k];
                    }
                    w_delta[(size_t) o * (size_t) m.in_dim + (size_t) k] = (float) (acc * (double) want_scale);
                }
            }

            // Verify strided multi-token application (n_tok = 4, non-trivial x_ld/y_ld).
            const int n_tok = 4;
            const int x_ld = m.in_dim + 3;
            const int y_ld = m.out_dim + 5;
            std::vector<float> x((size_t) n_tok * (size_t) x_ld, 0.0f);
            std::vector<float> y_base((size_t) n_tok * (size_t) y_ld, 0.0f);
            for (int t = 0; t < n_tok; ++t) {
                for (int k = 0; k < m.in_dim; ++k) x[(size_t) t * (size_t) x_ld + (size_t) k] = det_val(++seed);
                for (int o = 0; o < m.out_dim; ++o) y_base[(size_t) t * (size_t) y_ld + (size_t) o] = det_val(++seed);
            }
            std::vector<float> y_got = y_base;
            std::vector<float> y_ref = y_base;

            apply_lora_delta_host(x.data(), x_ld, y_got.data(), y_ld, m, n_tok);

            for (int t = 0; t < n_tok; ++t) {
                for (int o = 0; o < m.out_dim; ++o) {
                    double acc = (double) y_ref[(size_t) t * (size_t) y_ld + (size_t) o];
                    for (int k = 0; k < m.in_dim; ++k) {
                        acc += (double) x[(size_t) t * (size_t) x_ld + (size_t) k] *
                               (double) w_delta[(size_t) o * (size_t) m.in_dim + (size_t) k];
                    }
                    y_ref[(size_t) t * (size_t) y_ld + (size_t) o] = (float) acc;
                }
            }

            float max_err = 0.0f;
            for (size_t i = 0; i < y_got.size(); ++i) {
                max_err = std::max(max_err, std::fabs(y_got[i] - y_ref[i]));
            }
            CHECK(max_err < 1e-4f);
        }
    }

    // Test use_rslora=true + alpha_pattern override.
    {
        const fs::path dir = tmp_root / "peft_rslora";
        fs::create_directories(dir, ec);
        write_text(dir / "adapter_config.json",
                   "{\"r\":16,\"lora_alpha\":32,\"use_rslora\":true,"
                   "\"alpha_pattern\":{\"q_proj\":64}}");
        std::vector<SynthTensor> ts = {
            {"model.layers.3.self_attn.q_proj.lora_A.weight", "F32", {16, 8}, std::vector<float>(16 * 8, 0.25f)},
            {"model.layers.3.self_attn.q_proj.lora_B.weight", "F32", {12, 16}, std::vector<float>(12 * 16, 0.5f)},
            {"model.layers.3.self_attn.k_proj.lora_A.weight", "F32", {16, 8}, std::vector<float>(16 * 8, 0.25f)},
            {"model.layers.3.self_attn.k_proj.lora_B.weight", "F32", {12, 16}, std::vector<float>(12 * 16, 0.5f)},
        };
        write_safetensors(dir / "adapter_model.safetensors", ts);
        PeftLoraBundle b;
        std::string err;
        CHECK(load_peft_lora_host(dir.string(), 0.5f, 40, 128, b, err));
        CHECK(b.matrices.size() == 2u);
        for (const auto& m : b.matrices) {
            if (m.target == LoopTarget::kQsaQ) {
                // alpha=64, sqrt(16)=4, user_scale=0.5 -> 64/4 * 0.5 = 8.0
                CHECK(std::fabs(m.effective_scale - 8.0f) < 1e-5f);
            } else if (m.target == LoopTarget::kQsaK) {
                // alpha=32, sqrt(16)=4, user_scale=0.5 -> 32/4 * 0.5 = 4.0
                CHECK(std::fabs(m.effective_scale - 4.0f) < 1e-5f);
            }
        }
    }

    // Error cases: unsupported-only adapter, mismatched A/B shapes, out-of-range layer, unpaired A.
    {
        const fs::path dir = tmp_root / "peft_bad";
        fs::create_directories(dir, ec);
        PeftLoraBundle b;
        std::string err;

        // 1. Only lm_head (0 supported dense tensors) -> fail cleanly
        write_safetensors(dir / "only_lm_head.safetensors", {
            {"base_model.model.lm_head.lora_A.weight", "F32", {8, 16}, std::vector<float>(8 * 16, 0.0f)},
            {"base_model.model.lm_head.lora_B.weight", "F32", {32, 8}, std::vector<float>(32 * 8, 0.0f)},
        });
        CHECK(!load_peft_lora_host((dir / "only_lm_head.safetensors").string(), 1.0f, 40, 128, b, err));

        // 2. Unpaired lora_A without lora_B -> fail cleanly
        write_safetensors(dir / "unpaired.safetensors", {
            {"model.layers.0.linear_attn.in_proj_qkv.lora_A.weight", "F32", {8, 16}, std::vector<float>(8 * 16, 0.0f)},
        });
        CHECK(!load_peft_lora_host((dir / "unpaired.safetensors").string(), 1.0f, 40, 128, b, err));

        // 3. Rank mismatch between A [8, 16] and B [32, 16] -> fail cleanly
        write_safetensors(dir / "bad_shape.safetensors", {
            {"model.layers.0.linear_attn.in_proj_qkv.lora_A.weight", "F32", {8, 16}, std::vector<float>(8 * 16, 0.0f)},
            {"model.layers.0.linear_attn.in_proj_qkv.lora_B.weight", "F32", {32, 16}, std::vector<float>(32 * 16, 0.0f)},
        });
        CHECK(!load_peft_lora_host((dir / "bad_shape.safetensors").string(), 1.0f, 40, 128, b, err));

        // 4. Out-of-range layer index (layer 45 for n_layers=40) -> fail cleanly
        write_safetensors(dir / "bad_layer.safetensors", {
            {"model.layers.45.linear_attn.in_proj_qkv.lora_A.weight", "F32", {8, 16}, std::vector<float>(8 * 16, 0.0f)},
            {"model.layers.45.linear_attn.in_proj_qkv.lora_B.weight", "F32", {32, 8}, std::vector<float>(32 * 8, 0.0f)},
        });
        CHECK(!load_peft_lora_host((dir / "bad_layer.safetensors").string(), 1.0f, 40, 128, b, err));
    }

    fs::remove_all(tmp_root, ec);
}

void test_single_pass_loop_adapter_invariants() {
    using namespace strata::kernels;
    LoopAdapter la;
    CHECK(!la.loaded());
    CHECK(!la.has_single_pass_lora());
    CHECK(!la.has_any_adapter());

    // Single-pass LoRA keeps num_passes == 1 so loaded() (recurrent multi-pass) stays FALSE.
    la.is_loaded = true;
    la.single_pass_lora = true;
    la.num_passes = 1;
    la.total_lora_hooks = 12;
    la.lora_scale = 0.75f;
    la.ckpt_path = "/tmp/hermes/adapter_model.safetensors";
    CHECK(!la.loaded());
    CHECK(la.extra_passes() == 0);
    CHECK(la.has_single_pass_lora());
    CHECK(la.has_any_adapter());

    // Distinct cache keys: unloaded=0, single-pass LoRA >= 2, different scale/path/content_hash -> different key.
    const uint64_t k0 = loop_cache_key_for_single_pass(false, "", 1.0f, 0, 0);
    const uint64_t k1 = loop_cache_key_for_single_pass(true, la.ckpt_path, 0.75f, 12, 0x1111222233334444ull);
    const uint64_t k2 = loop_cache_key_for_single_pass(true, la.ckpt_path, 1.0f, 12, 0x1111222233334444ull);
    const uint64_t k3 = loop_cache_key_for_single_pass(true, "/tmp/other/adapter_model.safetensors", 0.75f, 12, 0x1111222233334444ull);
    const uint64_t k4 = loop_cache_key_for_single_pass(true, la.ckpt_path, 0.75f, 12, 0x5555666677778888ull);
    CHECK(k0 == 0);
    CHECK(k1 >= 2);
    CHECK(k2 >= 2);
    CHECK(k3 >= 2);
    CHECK(k4 >= 2);
    CHECK(k1 != k2);
    CHECK(k1 != k3);
    CHECK(k1 != k4);
}

void test_geometry_validation_content_hash_and_oob_safetensors() {
    using namespace strata::kernels;
    using namespace strata::kernels::peft_lora;
    namespace fs = std::filesystem;

    const fs::path tmp_root = fs::temp_directory_path() / "strata_lora_p0_test";
    std::error_code ec;
    fs::remove_all(tmp_root, ec);
    fs::create_directories(tmp_root, ec);

    // Build a small synthetic Qwen4-like geometry (n_layers=8, qsa_interval=4 => QSA at layers 3 and 7)
    LoraGeometrySpec geo;
    geo.n_layers = 8;
    geo.n_embd = 24;
    geo.hc = 4;
    geo.qsa_interval = 4;
    geo.validate_geometry = true;
    geo.is_qsa = {0, 0, 0, 1, 0, 0, 0, 1};
    geo.expected_in[(int) LoopTarget::kGdnQkv] = 24; geo.expected_out[(int) LoopTarget::kGdnQkv] = 48;
    geo.expected_in[(int) LoopTarget::kGdnZ]   = 24; geo.expected_out[(int) LoopTarget::kGdnZ]   = 32;
    geo.expected_in[(int) LoopTarget::kGdnA]   = 24; geo.expected_out[(int) LoopTarget::kGdnA]   = 8;
    geo.expected_in[(int) LoopTarget::kGdnB]   = 24; geo.expected_out[(int) LoopTarget::kGdnB]   = 8;
    geo.expected_in[(int) LoopTarget::kGdnOut] = 32; geo.expected_out[(int) LoopTarget::kGdnOut] = 24;
    geo.expected_in[(int) LoopTarget::kQsaQ]   = 24; geo.expected_out[(int) LoopTarget::kQsaQ]   = 64; // interleaved [Q|gate]
    geo.expected_in[(int) LoopTarget::kQsaK]   = 24; geo.expected_out[(int) LoopTarget::kQsaK]   = 16;
    geo.expected_in[(int) LoopTarget::kQsaV]   = 24; geo.expected_out[(int) LoopTarget::kQsaV]   = 16;
    geo.expected_in[(int) LoopTarget::kQsaO]   = 32; geo.expected_out[(int) LoopTarget::kQsaO]   = 24;
    geo.expected_in[(int) LoopTarget::kMoeGate] = 24; geo.expected_out[(int) LoopTarget::kMoeGate] = 16;
    geo.expected_in[(int) LoopTarget::kShGate] = 24; geo.expected_out[(int) LoopTarget::kShGate] = 20;
    geo.expected_in[(int) LoopTarget::kShUp]   = 24; geo.expected_out[(int) LoopTarget::kShUp]   = 20;
    geo.expected_in[(int) LoopTarget::kShDown] = 20; geo.expected_out[(int) LoopTarget::kShDown] = 24;

    // 1. Valid geometry adapter passes & produces non-zero deterministic content hash.
    const fs::path ok_dir = tmp_root / "ok";
    fs::create_directories(ok_dir, ec);
    {
        std::ofstream cfg(ok_dir / "adapter_config.json");
        cfg << R"({"r": 4, "lora_alpha": 8.0, "use_rslora": false})";
    }
    std::vector<float> a_q(4 * 24, 0.25f), b_q(64 * 4, 0.5f);
    std::vector<float> a_g(4 * 24, 0.125f), b_g(48 * 4, -0.25f);
    write_safetensors(ok_dir / "adapter_model.safetensors", {
        {"model.layers.0.linear_attn.in_proj_qkv.lora_A.weight", "F32", {4, 24}, a_g},
        {"model.layers.0.linear_attn.in_proj_qkv.lora_B.weight", "F32", {48, 4}, b_g},
        {"model.layers.3.self_attn.q_proj.lora_A.weight", "F32", {4, 24}, a_q},
        {"model.layers.3.self_attn.q_proj.lora_B.weight", "F32", {64, 4}, b_q},
    });
    PeftLoraBundle b1, b2, b3, b4;
    std::string err;
    CHECK(load_peft_lora_host(ok_dir.string(), 1.0f, 8, 128, b1, err, &geo));
    CHECK(load_peft_lora_host(ok_dir.string(), 1.0f, 8, 128, b2, err, &geo));
    CHECK(b1.content_hash != 0);
    CHECK(b1.content_hash == b2.content_hash);

    // Editing adapter_config.json at the SAME path must change content_hash!
    {
        std::ofstream cfg(ok_dir / "adapter_config.json");
        cfg << R"({"r": 4, "lora_alpha": 16.0, "use_rslora": false})";
    }
    CHECK(load_peft_lora_host(ok_dir.string(), 1.0f, 8, 128, b3, err, &geo));
    CHECK(b3.content_hash != b1.content_hash);

    // Overwriting a weight value at the SAME path must change content_hash!
    b_q[0] = 0.75f;
    write_safetensors(ok_dir / "adapter_model.safetensors", {
        {"model.layers.0.linear_attn.in_proj_qkv.lora_A.weight", "F32", {4, 24}, a_g},
        {"model.layers.0.linear_attn.in_proj_qkv.lora_B.weight", "F32", {48, 4}, b_g},
        {"model.layers.3.self_attn.q_proj.lora_A.weight", "F32", {4, 24}, a_q},
        {"model.layers.3.self_attn.q_proj.lora_B.weight", "F32", {64, 4}, b_q},
    });
    CHECK(load_peft_lora_host(ok_dir.string(), 1.0f, 8, 128, b4, err, &geo));
    CHECK(b4.content_hash != b3.content_hash);

    // 2. Wrong hidden size (in_dim=32 instead of 24) -> hard reject
    write_safetensors(tmp_root / "wrong_hidden.safetensors", {
        {"model.layers.0.mlp.gate.lora_A.weight", "F32", {4, 32}, std::vector<float>(4 * 32, 0.1f)},
        {"model.layers.0.mlp.gate.lora_B.weight", "F32", {16, 4}, std::vector<float>(16 * 4, 0.1f)},
    });
    CHECK(!load_peft_lora_host((tmp_root / "wrong_hidden.safetensors").string(), 1.0f, 8, 128, b1, err, &geo));
    CHECK(err.find("dimension mismatch") != std::string::npos);

    // 3. Non-gated q_proj [32, 24] instead of interleaved [Q|gate] [64, 24] -> hard reject
    write_safetensors(tmp_root / "nongated_q.safetensors", {
        {"model.layers.3.self_attn.q_proj.lora_A.weight", "F32", {4, 24}, std::vector<float>(4 * 24, 0.1f)},
        {"model.layers.3.self_attn.q_proj.lora_B.weight", "F32", {32, 4}, std::vector<float>(32 * 4, 0.1f)},
    });
    CHECK(!load_peft_lora_host((tmp_root / "nongated_q.safetensors").string(), 1.0f, 8, 128, b1, err, &geo));
    CHECK(err.find("dimension mismatch") != std::string::npos);

    // 4. GDN target on QSA layer 3 -> hard reject
    write_safetensors(tmp_root / "gdn_on_qsa.safetensors", {
        {"model.layers.3.linear_attn.in_proj_qkv.lora_A.weight", "F32", {4, 24}, std::vector<float>(4 * 24, 0.1f)},
        {"model.layers.3.linear_attn.in_proj_qkv.lora_B.weight", "F32", {48, 4}, std::vector<float>(48 * 4, 0.1f)},
    });
    CHECK(!load_peft_lora_host((tmp_root / "gdn_on_qsa.safetensors").string(), 1.0f, 8, 128, b1, err, &geo));
    CHECK(err.find("GDN target") != std::string::npos);

    // 5. QSA target on GDN layer 0 -> hard reject
    write_safetensors(tmp_root / "qsa_on_gdn.safetensors", {
        {"model.layers.0.self_attn.q_proj.lora_A.weight", "F32", {4, 24}, std::vector<float>(4 * 24, 0.1f)},
        {"model.layers.0.self_attn.q_proj.lora_B.weight", "F32", {64, 4}, std::vector<float>(64 * 4, 0.1f)},
    });
    CHECK(!load_peft_lora_host((tmp_root / "qsa_on_gdn.safetensors").string(), 1.0f, 8, 128, b1, err, &geo));
    CHECK(err.find("QSA target") != std::string::npos);

    // 6. Malicious/truncated safetensors with huge off1 beyond file_size -> rejected before raw.resize()
    {
        const fs::path bad_sf = tmp_root / "oob_offsets.safetensors";
        const std::string hdr = R"({"model.layers.0.mlp.gate.lora_A.weight":{"dtype":"F32","shape":[4,24],"data_offsets":[0,100000000000]}})";
        const uint64_t hlen = hdr.size();
        std::ofstream f(bad_sf, std::ios::binary);
        f.write(reinterpret_cast<const char*>(&hlen), 8);
        f.write(hdr.data(), (std::streamsize) hlen);
        f.close();
        CHECK(!load_peft_lora_host(bad_sf.string(), 1.0f, 8, 128, b1, err, &geo));
        CHECK(err.find("out of file bounds") != std::string::npos);
    }

    fs::remove_all(tmp_root, ec);
}

}  // namespace

int main() {
    test_parse_lora_spec();
    test_module_name_mapping_all_12_qwen4_targets();
    test_safetensors_loading_and_delta_parity();
    test_single_pass_loop_adapter_invariants();
    test_geometry_validation_content_hash_and_oob_safetensors();
    if (g_failed != 0) {
        std::fprintf(stderr, "lora_single_pass_test: %d/%d checks FAILED\n", g_failed, g_checks);
        return 1;
    }
    std::printf("lora_single_pass_test: %d/%d checks PASSED\n", g_checks, g_checks);
    return 0;
}
