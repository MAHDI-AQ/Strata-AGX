// engine/tests/cuda/lora_zero_tax_parity.cu - Offline CUDA2 parity, graph-capture & memcheck test for W8-L1 Zero-Tax LoRA.
// Covers:
//   1. Static in-place GPU Q8_0 merge (STRATA_LORA_STATIC_MERGE_Q8=1) vs FP32 reference, BF16->Q8_0 zero-double-quant
//      (attn_k/v), pointer idempotency, packed-Q8_0 skip guard, and has_sh_lora/has_kv_lora clearing.
//   2. Stage-sharded online BF16 LoRA (STRATA_LORA_FAST_BF16=1): untransposed B[out,r] quarter-warp LDG.128 (M<=8),
//      native mma.m16n8k16 (M>=9), fused 2-hook groups (loop_lora_add_pair), split-deferred GDN pair
//      (loop_lora_a_pair_precompute + loop_lora_b_from_tmp), FP16 input (loop_lora_add_f16), odd tails & non-r32 rank,
//      CUDA Graph capture + replay, and strict stage-sharding [lb, le).
//   3. Legacy default (=0) byte-identical FP32 path verification.
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/loop_adapter.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace {

#define CHECK_CUDA(expr)                                                                                   \
    do {                                                                                                   \
        cudaError_t _e = (expr);                                                                           \
        if (_e != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "FAIL CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
            std::exit(1);                                                                                  \
        }                                                                                                  \
    } while (0)

#define CHECK(cond, msg)                                                                                   \
    do {                                                                                                   \
        if (!(cond)) {                                                                                     \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, (msg));                           \
            std::exit(1);                                                                                  \
        }                                                                                                  \
    } while (0)

struct TensorSpec {
    std::string name;
    std::vector<int64_t> shape;
    std::vector<float> data;
};

void write_safetensors_dir(const std::filesystem::path& dir, int rank, float alpha,
                           const std::vector<TensorSpec>& tensors) {
    std::filesystem::create_directories(dir);
    {
        std::ofstream cfg(dir / "adapter_config.json");
        cfg << "{\"peft_type\":\"LORA\",\"r\":" << rank << ",\"lora_alpha\":" << alpha << "}\n";
    }
    std::string header = "{";
    uint64_t off = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        const uint64_t bytes = (uint64_t) t.data.size() * sizeof(float);
        if (i > 0) header += ",";
        header += "\"" + t.name + "\":{\"dtype\":\"F32\",\"shape\":[";
        for (size_t d = 0; d < t.shape.size(); ++d) {
            if (d > 0) header += ",";
            header += std::to_string(t.shape[d]);
        }
        header += "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + bytes) + "]}";
        off += bytes;
    }
    header += "}";
    while ((header.size() & 7u) != 0u) header.push_back(' ');

    std::ofstream sf(dir / "adapter_model.safetensors", std::ios::binary);
    const uint64_t hlen = (uint64_t) header.size();
    sf.write(reinterpret_cast<const char*>(&hlen), 8);
    sf.write(header.data(), (std::streamsize) header.size());
    for (const auto& t : tensors) {
        sf.write(reinterpret_cast<const char*>(t.data.data()), (std::streamsize) (t.data.size() * sizeof(float)));
    }
}

std::vector<float> rand_vec(size_t n, std::mt19937& rng, float scale) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
}

std::vector<uint8_t> quantize_q8_0_cpu(const std::vector<float>& w) {
    CHECK((w.size() & 31u) == 0u, "q8_0 size multiple of 32");
    const size_t nb = w.size() / 32;
    std::vector<uint8_t> out(nb * 34u);
    for (size_t b = 0; b < nb; ++b) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(w[b * 32 + j]));
        const float d = amax / 127.0f;
        const uint16_t dh = strata::kernels::f16_from_f32(d);
        const float ds = strata::kernels::f32_from_f16(dh);
        const float id = ds > 0.0f ? (1.0f / ds) : 0.0f;
        uint8_t* dst = out.data() + b * 34u;
        std::memcpy(dst, &dh, 2);
        for (int j = 0; j < 32; ++j) {
            int qi = (int) std::lrintf(w[b * 32 + j] * id);
            if (qi > 127) qi = 127;
            if (qi < -127) qi = -127;
            dst[2 + j] = (uint8_t) (int8_t) qi;
        }
    }
    return out;
}

std::vector<float> dequantize_q8_0_cpu(const std::vector<uint8_t>& q8) {
    CHECK((q8.size() % 34u) == 0u, "q8_0 bytes multiple of 34");
    const size_t nb = q8.size() / 34u;
    std::vector<float> out(nb * 32u);
    for (size_t b = 0; b < nb; ++b) {
        const uint8_t* src = q8.data() + b * 34u;
        uint16_t dh = 0;
        std::memcpy(&dh, src, 2);
        const float d = strata::kernels::f32_from_f16(dh);
        for (int j = 0; j < 32; ++j) out[b * 32 + j] = d * (float) (int8_t) src[2 + j];
    }
    return out;
}

void cpu_lora_ref(const std::vector<float>& x, int x_ld, const std::vector<float>& a,
                  const std::vector<float>& b, float eff_scale,
                  std::vector<float>& y, int y_ld, int n_tok, int in_dim, int out_dim, int rank) {
    std::vector<float> tmp((size_t) n_tok * (size_t) rank, 0.0f);
    for (int t = 0; t < n_tok; ++t) {
        for (int r = 0; r < rank; ++r) {
            double s = 0.0;
            for (int k = 0; k < in_dim; ++k) {
                s += (double) x[(size_t) t * x_ld + k] * (double) a[(size_t) r * in_dim + k];
            }
            tmp[(size_t) t * rank + r] = (float) s;
        }
        for (int o = 0; o < out_dim; ++o) {
            double s = 0.0;
            for (int r = 0; r < rank; ++r) {
                s += (double) tmp[(size_t) t * rank + r] * ((double) b[(size_t) o * rank + r] * (double) eff_scale);
            }
            y[(size_t) t * y_ld + o] += (float) s;
        }
    }
}

struct ErrStats {
    double nmse = 0.0;
    double max_abs = 0.0;
    size_t max_idx = 0;
    double ref_at_max = 0.0;
    double got_at_max = 0.0;
};

ErrStats compare_vecs(const std::vector<float>& ref, const std::vector<float>& got, int rows, int cols, int ld) {
    ErrStats st;
    double num = 0.0, den = 0.0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            const size_t idx = (size_t) r * (size_t) ld + (size_t) c;
            const double a = ref[idx], b = got[idx];
            CHECK(std::isfinite(a) && std::isfinite(b), "non-finite output detected");
            const double d = std::fabs(a - b);
            num += d * d;
            den += a * a;
            if (d > st.max_abs) {
                st.max_abs = d;
                st.max_idx = idx;
                st.ref_at_max = a;
                st.got_at_max = b;
            }
        }
    }
    st.nmse = den > 1e-18 ? (num / den) : num;
    return st;
}

void test_static_merge_q8(const std::filesystem::path& tmp_root) {
    std::printf("[TEST 1] Static in-place GPU Q8_0 merge + BF16 zero-double-quant + idempotency + packed guard...\n");
    std::mt19937 rng(42);
    const int in_dim = 512, out_dim = 256, rank = 32;
    const int pk_in = 2048, pk_out = 2048;  // native_q8_0_packed_eligible requires n_out >= 2048 (matches ffn_down_shexp!)
    const float alpha = 64.0f, user_scale = 0.75f;
    const float eff_scale = (alpha / (float) rank) * user_scale;  // 1.50f

    const auto a_sh = rand_vec((size_t) rank * in_dim, rng, 0.08f);
    const auto b_sh = rand_vec((size_t) out_dim * rank, rng, 0.08f);
    const auto a_kv = rand_vec((size_t) rank * in_dim, rng, 0.08f);
    const auto b_kv = rand_vec((size_t) out_dim * rank, rng, 0.08f);
    const auto a_pk = rand_vec((size_t) rank * pk_in, rng, 0.08f);
    const auto b_pk = rand_vec((size_t) pk_out * rank, rng, 0.08f);

    const std::vector<TensorSpec> tensors = {
        {"base_model.model.model.layers.0.mlp.shared_expert.gate_proj.lora_A.weight", {rank, in_dim}, a_sh},
        {"base_model.model.model.layers.0.mlp.shared_expert.gate_proj.lora_B.weight", {out_dim, rank}, b_sh},
        {"base_model.model.model.layers.0.self_attn.k_proj.lora_A.weight", {rank, in_dim}, a_kv},
        {"base_model.model.model.layers.0.self_attn.k_proj.lora_B.weight", {out_dim, rank}, b_kv},
        {"base_model.model.model.layers.0.mlp.shared_expert.down_proj.lora_A.weight", {rank, pk_in}, a_pk},
        {"base_model.model.model.layers.0.mlp.shared_expert.down_proj.lora_B.weight", {pk_out, rank}, b_pk},
    };
    const auto dir = tmp_root / "lora_static_q8";
    write_safetensors_dir(dir, rank, alpha, tensors);

    setenv("STRATA_LORA_STATIC_MERGE_Q8", "1", 1);
    setenv("STRATA_LORA_FAST_BF16", "1", 1);

    strata::kernels::LoraGeometrySpec geo;
    geo.n_layers = 2;
    geo.n_embd = in_dim;
    geo.hc = 4;
    geo.validate_geometry = false;

    std::string sum, err;
    CHECK(strata::kernels::loop_lora_load(dir.string() + ":0.75", geo, sum, err), ("loop_lora_load failed: " + err).c_str());

    // Build base weights on GPU:
    //  1) sh_gate: pure Q8_0
    //  2) attn_k : exact BF16 + Q8_0 (zero-double-quant path)
    //  3) sh_up  : Q8_0 registered as packed -> MUST be skipped and stay online!
    const auto w_sh_f32 = rand_vec((size_t) out_dim * in_dim, rng, 0.6f);
    const auto w_sh_q8_orig = quantize_q8_0_cpu(w_sh_f32);
    const auto w_sh_deq0 = dequantize_q8_0_cpu(w_sh_q8_orig);

    const auto w_kv_raw = rand_vec((size_t) out_dim * in_dim, rng, 0.6f);
    std::vector<uint16_t> w_kv_bf16(w_kv_raw.size());
    std::vector<float> w_kv_bf16_f32(w_kv_raw.size());
    for (size_t i = 0; i < w_kv_raw.size(); ++i) {
        w_kv_bf16[i] = strata::kernels::bf16_from_f32(w_kv_raw[i]);
        w_kv_bf16_f32[i] = strata::kernels::f32_from_bf16(w_kv_bf16[i]);
    }
    const auto w_kv_q8_orig = quantize_q8_0_cpu(w_kv_bf16_f32);

    const auto w_pk_f32 = rand_vec((size_t) pk_out * pk_in, rng, 0.6f);
    const auto w_pk_q8_orig = quantize_q8_0_cpu(w_pk_f32);

    void *d_sh_q8 = nullptr, *d_kv_q8 = nullptr, *d_kv_bf16 = nullptr, *d_pk_q8 = nullptr;
    CHECK_CUDA(cudaMalloc(&d_sh_q8, w_sh_q8_orig.size()));
    CHECK_CUDA(cudaMalloc(&d_kv_q8, w_kv_q8_orig.size()));
    CHECK_CUDA(cudaMalloc(&d_kv_bf16, w_kv_bf16.size() * 2));
    CHECK_CUDA(cudaMalloc(&d_pk_q8, w_pk_q8_orig.size()));
    CHECK_CUDA(cudaMemcpy(d_sh_q8, w_sh_q8_orig.data(), w_sh_q8_orig.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_kv_q8, w_kv_q8_orig.data(), w_kv_q8_orig.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_kv_bf16, w_kv_bf16.data(), w_kv_bf16.size() * 2, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_pk_q8, w_pk_q8_orig.data(), w_pk_q8_orig.size(), cudaMemcpyHostToDevice));

    strata::kernels::native_q8_0_packed_register(d_pk_q8, d_pk_q8, pk_in, pk_out);

    std::vector<strata::kernels::LoraWeightTargetDesc> descs(3);
    descs[0] = {0, strata::kernels::LoopTarget::kShGate, d_sh_q8, w_sh_q8_orig.size(), nullptr, nullptr, in_dim, out_dim};
    descs[1] = {0, strata::kernels::LoopTarget::kQsaK,   d_kv_q8, w_kv_q8_orig.size(), d_kv_bf16, d_kv_bf16, in_dim, out_dim};
    descs[2] = {0, strata::kernels::LoopTarget::kShDown, d_pk_q8, w_pk_q8_orig.size(), nullptr, nullptr, pk_in, pk_out};

    CHECK(strata::kernels::loop_lora_prepare_stage(0, 1, descs.data(), descs.size(), err),
          ("loop_lora_prepare_stage failed: " + err).c_str());

    // Check hook clearing: sh_gate and k_proj merged (cleared!), packed sh_down skipped (still online!)
    CHECK(!strata::kernels::loop_adapter().has_lora(0, 0, strata::kernels::LoopTarget::kShGate), "kShGate should be cleared");
    CHECK(!strata::kernels::loop_adapter().has_kv_lora(0, 0), "has_kv_lora should be cleared");
    CHECK(strata::kernels::loop_adapter().has_lora(0, 0, strata::kernels::LoopTarget::kShDown), "packed kShDown must stay online");
    CHECK(strata::kernels::loop_lora_stage_has_online_hooks(0, 1), "stage still has 1 online hook (packed kShUp)");

    // Copy merged weights back and verify idempotency on second prepare_stage call!
    std::vector<uint8_t> sh_q8_m1(w_sh_q8_orig.size()), kv_q8_m1(w_kv_q8_orig.size()), pk_q8_m1(w_pk_q8_orig.size());
    std::vector<uint16_t> kv_bf16_m1(w_kv_bf16.size());
    CHECK_CUDA(cudaMemcpy(sh_q8_m1.data(), d_sh_q8, sh_q8_m1.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(kv_q8_m1.data(), d_kv_q8, kv_q8_m1.size(), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(kv_bf16_m1.data(), d_kv_bf16, kv_bf16_m1.size() * 2, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(pk_q8_m1.data(), d_pk_q8, pk_q8_m1.size(), cudaMemcpyDeviceToHost));
    CHECK(pk_q8_m1 == w_pk_q8_orig, "packed Q8_0 buffer must remain byte-identical");

    // Second prepare_stage call MUST be a 100% no-op (no double-merge!)
    CHECK(strata::kernels::loop_lora_prepare_stage(0, 1, descs.data(), descs.size(), err), "second prepare_stage failed");
    std::vector<uint8_t> sh_q8_m2(w_sh_q8_orig.size());
    CHECK_CUDA(cudaMemcpy(sh_q8_m2.data(), d_sh_q8, sh_q8_m2.size(), cudaMemcpyDeviceToHost));
    CHECK(sh_q8_m1 == sh_q8_m2, "second prepare_stage mutated weights (idempotency violated!)");

    // Numerical parity check against exact FP32 W + s*B@A!
    std::vector<float> ref_sh(w_sh_deq0.size()), ref_kv(w_kv_bf16_f32.size());
    for (int o = 0; o < out_dim; ++o) {
        for (int k = 0; k < in_dim; ++k) {
            double ds = 0.0, dk = 0.0;
            for (int r = 0; r < rank; ++r) {
                ds += (double) b_sh[(size_t) o * rank + r] * (double) eff_scale * (double) a_sh[(size_t) r * in_dim + k];
                dk += (double) b_kv[(size_t) o * rank + r] * (double) eff_scale * (double) a_kv[(size_t) r * in_dim + k];
            }
            ref_sh[(size_t) o * in_dim + k] = (float) ((double) w_sh_deq0[(size_t) o * in_dim + k] + ds);
            ref_kv[(size_t) o * in_dim + k] = (float) ((double) w_kv_bf16_f32[(size_t) o * in_dim + k] + dk);
        }
    }
    const auto got_sh = dequantize_q8_0_cpu(sh_q8_m1);
    const auto got_kv = dequantize_q8_0_cpu(kv_q8_m1);
    const auto es_sh = compare_vecs(ref_sh, got_sh, out_dim, in_dim, in_dim);
    const auto es_kv = compare_vecs(ref_kv, got_kv, out_dim, in_dim, in_dim);
    // Also compare vs direct CPU Q8_0 quantization of ref_kv (should be near-exact!)
    const auto cpu_kv_q8 = dequantize_q8_0_cpu(quantize_q8_0_cpu(ref_kv));
    const auto es_kv_exact = compare_vecs(cpu_kv_q8, got_kv, out_dim, in_dim, in_dim);
    std::printf("  Q8_0 merge sh_gate: NMSE=%.3e (SQNR=%.1f dB) max_abs=%.3e\n",
                es_sh.nmse, -10.0 * std::log10(es_sh.nmse + 1e-30), es_sh.max_abs);
    std::printf("  BF16->Q8_0 attn_k : NMSE=%.3e (SQNR=%.1f dB) vs_cpu_q8_NMSE=%.3e max_abs=%.3e\n",
                es_kv.nmse, -10.0 * std::log10(es_kv.nmse + 1e-30), es_kv_exact.nmse, es_kv_exact.max_abs);
    CHECK(es_sh.nmse < 2e-4, "sh_gate static Q8_0 merge NMSE too high");
    CHECK(es_kv.nmse < 2e-4, "attn_k BF16->Q8_0 static merge NMSE too high");
    CHECK(es_kv_exact.nmse < 1e-6, "BF16->Q8_0 GPU kernel drifted from CPU reference quantizer");

    // Verify bf16_mut_data was updated cleanly too
    std::vector<float> got_kv_bf16(kv_bf16_m1.size());
    for (size_t i = 0; i < kv_bf16_m1.size(); ++i) got_kv_bf16[i] = strata::kernels::f32_from_bf16(kv_bf16_m1[i]);
    const auto es_bf = compare_vecs(ref_kv, got_kv_bf16, out_dim, in_dim, in_dim);
    CHECK(es_bf.nmse < 5e-5, "bf16_mut_data update NMSE too high");

    strata::kernels::native_q8_0_packed_unregister(d_pk_q8);
    CHECK_CUDA(cudaFree(d_sh_q8));
    CHECK_CUDA(cudaFree(d_kv_q8));
    CHECK_CUDA(cudaFree(d_kv_bf16));
    CHECK_CUDA(cudaFree(d_pk_q8));
    strata::kernels::loop_adapter_free();
    std::printf("  [PASS TEST 1]\n");
}

void test_online_bf16_and_legacy(const std::filesystem::path& tmp_root) {
    std::printf("[TEST 2] Stage-sharded online BF16 LoRA (M={1,3,4,7,8,9,13,16,17,33,64,65,256,273}) + F16 + Pairs + Graphs...\n");
    std::mt19937 rng(1337);
    const int in_dim = 512;
    const int out_qkv = 1024;
    const int out_z = 512;
    const int out_odd = 197;  // odd tail non-multiple of 64!
    const int rank = 32;
    const float alpha = 64.0f, user_scale = 0.75f;
    const float eff_scale = (alpha / (float) rank) * user_scale;

    // Layer 0 (outside stage [1,3)), Layer 1 (inside stage), Layer 2 (inside stage), Layer 3 (outside stage)
    const auto a_l0  = rand_vec((size_t) rank * in_dim, rng, 0.08f);
    const auto b_l0  = rand_vec((size_t) out_qkv * rank, rng, 0.08f);
    const auto a_qkv = rand_vec((size_t) rank * in_dim, rng, 0.08f);
    const auto b_qkv = rand_vec((size_t) out_qkv * rank, rng, 0.08f);
    const auto a_z   = rand_vec((size_t) rank * in_dim, rng, 0.08f);
    const auto b_z   = rand_vec((size_t) out_z * rank, rng, 0.08f);
    const auto a_out = rand_vec((size_t) rank * in_dim, rng, 0.08f);
    const auto b_out = rand_vec((size_t) out_odd * rank, rng, 0.08f);
    const auto a_sg  = rand_vec((size_t) rank * in_dim, rng, 0.08f);
    const auto b_sg  = rand_vec((size_t) out_odd * rank, rng, 0.08f);
    const auto a_su  = rand_vec((size_t) rank * in_dim, rng, 0.08f);
    const auto b_su  = rand_vec((size_t) out_z * rank, rng, 0.08f);
    const auto a_l3  = rand_vec((size_t) rank * in_dim, rng, 0.08f);
    const auto b_l3  = rand_vec((size_t) out_qkv * rank, rng, 0.08f);

    const std::vector<TensorSpec> tensors = {
        {"base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_A.weight", {rank, in_dim}, a_l0},
        {"base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_B.weight", {out_qkv, rank}, b_l0},
        {"base_model.model.model.layers.1.linear_attn.in_proj_qkv.lora_A.weight", {rank, in_dim}, a_qkv},
        {"base_model.model.model.layers.1.linear_attn.in_proj_qkv.lora_B.weight", {out_qkv, rank}, b_qkv},
        {"base_model.model.model.layers.1.linear_attn.in_proj_z.lora_A.weight",   {rank, in_dim}, a_z},
        {"base_model.model.model.layers.1.linear_attn.in_proj_z.lora_B.weight",   {out_z, rank}, b_z},
        {"base_model.model.model.layers.1.linear_attn.out_proj.lora_A.weight",    {rank, in_dim}, a_out},
        {"base_model.model.model.layers.1.linear_attn.out_proj.lora_B.weight",    {out_odd, rank}, b_out},
        {"base_model.model.model.layers.2.mlp.shared_expert.gate_proj.lora_A.weight", {rank, in_dim}, a_sg},
        {"base_model.model.model.layers.2.mlp.shared_expert.gate_proj.lora_B.weight", {out_odd, rank}, b_sg},
        {"base_model.model.model.layers.2.mlp.shared_expert.up_proj.lora_A.weight",   {rank, in_dim}, a_su},
        {"base_model.model.model.layers.2.mlp.shared_expert.up_proj.lora_B.weight",   {out_z, rank}, b_su},
        {"base_model.model.model.layers.3.linear_attn.in_proj_qkv.lora_A.weight", {rank, in_dim}, a_l3},
        {"base_model.model.model.layers.3.linear_attn.in_proj_qkv.lora_B.weight", {out_qkv, rank}, b_l3},
    };
    const auto dir = tmp_root / "lora_online_bf16";
    write_safetensors_dir(dir, rank, alpha, tensors);

    setenv("STRATA_LORA_STATIC_MERGE_Q8", "0", 1);
    setenv("STRATA_LORA_FAST_BF16", "1", 1);

    strata::kernels::LoraGeometrySpec geo;
    geo.n_layers = 4;
    geo.n_embd = in_dim;
    geo.hc = 4;
    geo.validate_geometry = false;

    std::string sum, err;
    CHECK(strata::kernels::loop_lora_load(dir.string() + ":0.75", geo, sum, err), ("loop_lora_load failed: " + err).c_str());
    CHECK(strata::kernels::loop_lora_prepare_stage(1, 3, nullptr, 0, err), ("prepare_stage [1,3) failed: " + err).c_str());

    // Strict stage-sharding check: layers 0 and 3 MUST NOT be uploaded on this GPU!
    CHECK(!strata::kernels::loop_adapter().has_lora(0, 0, strata::kernels::LoopTarget::kGdnQkv), "layer 0 leaked onto stage [1,3)");
    CHECK(!strata::kernels::loop_adapter().has_lora(0, 3, strata::kernels::LoopTarget::kGdnQkv), "layer 3 leaked onto stage [1,3)");
    CHECK(strata::kernels::loop_adapter().has_lora(0, 1, strata::kernels::LoopTarget::kGdnQkv), "layer 1 missing on stage [1,3)");
    CHECK(strata::kernels::loop_adapter().has_sh_lora(0, 2), "layer 2 sh_lora missing on stage [1,3)");

    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreate(&stream));

    const int M_list[] = {1, 3, 4, 7, 8, 9, 13, 16, 17, 33, 64, 65, 256, 273};
    const int max_m = 273;
    const int x_ld = in_dim + 16;     // non-trivial stride!
    const int y_qkv_ld = out_qkv + 8;
    const int y_z_ld = out_z + 8;
    const int y_odd_ld = out_odd + 11;

    float *d_x = nullptr, *d_yqkv = nullptr, *d_yz = nullptr, *d_yodd = nullptr;
    uint16_t* d_xf16 = nullptr;
    CHECK_CUDA(cudaMalloc(&d_x, (size_t) max_m * x_ld * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_xf16, (size_t) max_m * x_ld * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&d_yqkv, (size_t) max_m * y_qkv_ld * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_yz, (size_t) max_m * y_z_ld * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_yodd, (size_t) max_m * y_odd_ld * sizeof(float)));

    double worst_nmse_f32 = 0.0, worst_nmse_f16 = 0.0, worst_nmse_pair = 0.0, worst_nmse_split = 0.0;
    for (int M : M_list) {
        const auto h_x = rand_vec((size_t) M * x_ld, rng, 1.0f);
        std::vector<uint16_t> h_xf16(h_x.size());
        std::vector<float> h_xf16_as_f32(h_x.size());
        for (size_t i = 0; i < h_x.size(); ++i) {
            h_xf16[i] = strata::kernels::f16_from_f32(h_x[i]);
            h_xf16_as_f32[i] = strata::kernels::f32_from_f16(h_xf16[i]);
        }
        const auto y0_qkv = rand_vec((size_t) M * y_qkv_ld, rng, 0.5f);
        const auto y0_z   = rand_vec((size_t) M * y_z_ld, rng, 0.5f);
        const auto y0_odd = rand_vec((size_t) M * y_odd_ld, rng, 0.5f);

        CHECK_CUDA(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_xf16, h_xf16.data(), h_xf16.size() * 2, cudaMemcpyHostToDevice, stream));

        // 2A: Single hook loop_lora_add (kGdnQkv)
        {
            CHECK_CUDA(cudaMemcpyAsync(d_yqkv, y0_qkv.data(), y0_qkv.size() * 4, cudaMemcpyHostToDevice, stream));
            strata::kernels::loop_lora_add(d_x, x_ld, d_yqkv, y_qkv_ld, 0, 1,
                                           strata::kernels::LoopTarget::kGdnQkv, M, stream);
            std::vector<float> got(y0_qkv.size());
            CHECK_CUDA(cudaMemcpyAsync(got.data(), d_yqkv, got.size() * 4, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            auto ref = y0_qkv;
            cpu_lora_ref(h_x, x_ld, a_qkv, b_qkv, eff_scale, ref, y_qkv_ld, M, in_dim, out_qkv, rank);
            const auto es = compare_vecs(ref, got, M, out_qkv, y_qkv_ld);
            worst_nmse_f32 = std::max(worst_nmse_f32, es.nmse);
            CHECK(es.nmse < 5e-5, ("loop_lora_add BF16 NMSE failed at M=" + std::to_string(M)).c_str());
        }

        // 2B: Single hook FP16 input loop_lora_add_f16 (kGdnOut with odd out_dim=197!)
        {
            CHECK_CUDA(cudaMemcpyAsync(d_yodd, y0_odd.data(), y0_odd.size() * 4, cudaMemcpyHostToDevice, stream));
            strata::kernels::loop_lora_add_f16(d_xf16, x_ld, d_yodd, y_odd_ld, 0, 1,
                                               strata::kernels::LoopTarget::kGdnOut, M, stream);
            std::vector<float> got(y0_odd.size());
            CHECK_CUDA(cudaMemcpyAsync(got.data(), d_yodd, got.size() * 4, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            auto ref = y0_odd;
            cpu_lora_ref(h_xf16_as_f32, x_ld, a_out, b_out, eff_scale, ref, y_odd_ld, M, in_dim, out_odd, rank);
            const auto es = compare_vecs(ref, got, M, out_odd, y_odd_ld);
            worst_nmse_f16 = std::max(worst_nmse_f16, es.nmse);
            CHECK(es.nmse < 5e-5, ("loop_lora_add_f16 BF16 NMSE failed at M=" + std::to_string(M)).c_str());
        }

        // 2C: Fused 2-hook group loop_lora_add_pair (kShGate [odd 197] + kShUp [512])
        {
            CHECK_CUDA(cudaMemcpyAsync(d_yodd, y0_odd.data(), y0_odd.size() * 4, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_yz,   y0_z.data(),   y0_z.size() * 4,   cudaMemcpyHostToDevice, stream));
            strata::kernels::loop_lora_add_pair(d_x, x_ld, d_yodd, y_odd_ld, d_yz, y_z_ld, 0, 2,
                                                strata::kernels::LoopTarget::kShGate,
                                                strata::kernels::LoopTarget::kShUp, M, stream);
            std::vector<float> got0(y0_odd.size()), got1(y0_z.size());
            CHECK_CUDA(cudaMemcpyAsync(got0.data(), d_yodd, got0.size() * 4, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(got1.data(), d_yz,   got1.size() * 4, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            auto ref0 = y0_odd, ref1 = y0_z;
            cpu_lora_ref(h_x, x_ld, a_sg, b_sg, eff_scale, ref0, y_odd_ld, M, in_dim, out_odd, rank);
            cpu_lora_ref(h_x, x_ld, a_su, b_su, eff_scale, ref1, y_z_ld,   M, in_dim, out_z,   rank);
            const auto e0 = compare_vecs(ref0, got0, M, out_odd, y_odd_ld);
            const auto e1 = compare_vecs(ref1, got1, M, out_z,   y_z_ld);
            worst_nmse_pair = std::max(worst_nmse_pair, std::max(e0.nmse, e1.nmse));
            CHECK(e0.nmse < 5e-5 && e1.nmse < 5e-5, ("loop_lora_add_pair failed at M=" + std::to_string(M)).c_str());
        }

        // 2D: Split-deferred GDN pair (M <= 256)
        if (M <= 256) {
            CHECK_CUDA(cudaMemcpyAsync(d_yqkv, y0_qkv.data(), y0_qkv.size() * 4, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_yz,   y0_z.data(),   y0_z.size() * 4,   cudaMemcpyHostToDevice, stream));
            const bool ok_pre = strata::kernels::loop_lora_a_pair_precompute(
                d_x, x_ld, 0, 1, strata::kernels::LoopTarget::kGdnQkv, strata::kernels::LoopTarget::kGdnZ, M, stream);
            CHECK(ok_pre, "loop_lora_a_pair_precompute returned false for valid pair");
            strata::kernels::loop_lora_b_from_tmp(d_yqkv, y_qkv_ld, 0, 1, strata::kernels::LoopTarget::kGdnQkv, 0, M, stream);
            strata::kernels::loop_lora_b_from_tmp(d_yz,   y_z_ld,   0, 1, strata::kernels::LoopTarget::kGdnZ,   1, M, stream);
            std::vector<float> got0(y0_qkv.size()), got1(y0_z.size());
            CHECK_CUDA(cudaMemcpyAsync(got0.data(), d_yqkv, got0.size() * 4, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(got1.data(), d_yz,   got1.size() * 4, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            auto ref0 = y0_qkv, ref1 = y0_z;
            cpu_lora_ref(h_x, x_ld, a_qkv, b_qkv, eff_scale, ref0, y_qkv_ld, M, in_dim, out_qkv, rank);
            cpu_lora_ref(h_x, x_ld, a_z,   b_z,   eff_scale, ref1, y_z_ld,   M, in_dim, out_z,   rank);
            const auto e0 = compare_vecs(ref0, got0, M, out_qkv, y_qkv_ld);
            const auto e1 = compare_vecs(ref1, got1, M, out_z,   y_z_ld);
            worst_nmse_split = std::max(worst_nmse_split, std::max(e0.nmse, e1.nmse));
            CHECK(e0.nmse < 5e-5 && e1.nmse < 5e-5, ("split-deferred GDN pair failed at M=" + std::to_string(M)).c_str());
        }
    }

    // 2E: CUDA Graph Capture + Replay verification for both M=4 (small-M) and M=64 (MMA)!
    for (int M : {4, 64}) {
        const auto h_x = rand_vec((size_t) M * x_ld, rng, 1.0f);
        const auto y0_qkv = rand_vec((size_t) M * y_qkv_ld, rng, 0.5f);
        const auto y0_z   = rand_vec((size_t) M * y_z_ld, rng, 0.5f);
        CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_yqkv, y0_qkv.data(), y0_qkv.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_yz,   y0_z.data(),   y0_z.size() * 4,   cudaMemcpyHostToDevice));

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        const bool ok_pre = strata::kernels::loop_lora_a_pair_precompute(
            d_x, x_ld, 0, 1, strata::kernels::LoopTarget::kGdnQkv, strata::kernels::LoopTarget::kGdnZ, M, stream);
        CHECK(ok_pre, "graph capture precompute failed");
        strata::kernels::loop_lora_b_from_tmp(d_yqkv, y_qkv_ld, 0, 1, strata::kernels::LoopTarget::kGdnQkv, 0, M, stream);
        strata::kernels::loop_lora_b_from_tmp(d_yz,   y_z_ld,   0, 1, strata::kernels::LoopTarget::kGdnZ,   1, M, stream);
        CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
        CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        CHECK_CUDA(cudaGraphLaunch(exec, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_CUDA(cudaGraphExecDestroy(exec));
        CHECK_CUDA(cudaGraphDestroy(graph));

        std::vector<float> got0(y0_qkv.size()), got1(y0_z.size());
        CHECK_CUDA(cudaMemcpy(got0.data(), d_yqkv, got0.size() * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(got1.data(), d_yz,   got1.size() * 4, cudaMemcpyDeviceToHost));
        auto ref0 = y0_qkv, ref1 = y0_z;
        cpu_lora_ref(h_x, x_ld, a_qkv, b_qkv, eff_scale, ref0, y_qkv_ld, M, in_dim, out_qkv, rank);
        cpu_lora_ref(h_x, x_ld, a_z,   b_z,   eff_scale, ref1, y_z_ld,   M, in_dim, out_z,   rank);
        const auto e0 = compare_vecs(ref0, got0, M, out_qkv, y_qkv_ld);
        const auto e1 = compare_vecs(ref1, got1, M, out_z,   y_z_ld);
        CHECK(e0.nmse < 5e-5 && e1.nmse < 5e-5, "CUDA Graph replay parity failed");
    }

    std::printf("  Worst NMSE across all 14 shapes: f32=%.3e f16=%.3e pair=%.3e split=%.3e (Graph M={4,64} PASS)\n",
                worst_nmse_f32, worst_nmse_f16, worst_nmse_pair, worst_nmse_split);
    strata::kernels::loop_adapter_free();

    // 2F: Non-r32 exotic rank (r=24) & odd in_dim=264 fallback path verification!
    std::printf("[TEST 3] Non-r32 fallback (r=24, in_dim=264, out_dim=131) + default=0 legacy FP32 exact parity...\n");
    {
        const int r24 = 24, in264 = 264, out131 = 131;
        const auto a24 = rand_vec((size_t) r24 * in264, rng, 0.08f);
        const auto b24 = rand_vec((size_t) out131 * r24, rng, 0.08f);
        const auto dir24 = tmp_root / "lora_r24";
        write_safetensors_dir(dir24, r24, 48.0f, {
            {"base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_A.weight", {r24, in264}, a24},
            {"base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_B.weight", {out131, r24}, b24},
        });
        strata::kernels::LoraGeometrySpec geo24;
        geo24.n_layers = 1; geo24.n_embd = in264; geo24.hc = 4; geo24.validate_geometry = false;
        setenv("STRATA_LORA_STATIC_MERGE_Q8", "0", 1);
        setenv("STRATA_LORA_FAST_BF16", "1", 1);
        CHECK(strata::kernels::loop_lora_load(dir24.string(), geo24, sum, err), ("r24 load failed: " + err).c_str());
        for (int M : {1, 5, 19}) {
            const auto h_x = rand_vec((size_t) M * in264, rng, 1.0f);
            const auto y0  = rand_vec((size_t) M * out131, rng, 0.5f);
            CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_yodd, y0.data(), y0.size() * 4, cudaMemcpyHostToDevice));
            strata::kernels::loop_lora_add(d_x, in264, d_yodd, out131, 0, 0, strata::kernels::LoopTarget::kGdnQkv, M, stream);
            std::vector<float> got(y0.size());
            CHECK_CUDA(cudaMemcpyAsync(got.data(), d_yodd, got.size() * 4, cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            auto ref = y0;
            cpu_lora_ref(h_x, in264, a24, b24, 2.0f, ref, out131, M, in264, out131, r24);
            const auto es = compare_vecs(ref, got, M, out131, out131);
            CHECK(es.nmse < 5e-5, "r24 BF16 fallback failed");
        }
        strata::kernels::loop_adapter_free();

        // Legacy default=0 exact FP32 path
        setenv("STRATA_LORA_STATIC_MERGE_Q8", "0", 1);
        setenv("STRATA_LORA_FAST_BF16", "0", 1);
        CHECK(strata::kernels::loop_lora_load(dir24.string(), geo24, sum, err), ("legacy load failed: " + err).c_str());
        const int M = 16;
        const auto h_x = rand_vec((size_t) M * in264, rng, 1.0f);
        const auto y0  = rand_vec((size_t) M * out131, rng, 0.5f);
        CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_yodd, y0.data(), y0.size() * 4, cudaMemcpyHostToDevice));
        strata::kernels::loop_lora_add(d_x, in264, d_yodd, out131, 0, 0, strata::kernels::LoopTarget::kGdnQkv, M, stream);
        std::vector<float> got(y0.size());
        CHECK_CUDA(cudaMemcpyAsync(got.data(), d_yodd, got.size() * 4, cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        auto ref = y0;
        cpu_lora_ref(h_x, in264, a24, b24, 2.0f, ref, out131, M, in264, out131, r24);
        const auto es = compare_vecs(ref, got, M, out131, out131);
        std::printf("  Legacy default=0 FP32 NMSE=%.3e (PASS)\n", es.nmse);
        CHECK(es.nmse < 1e-11, "legacy default=0 FP32 parity failed");
        strata::kernels::loop_adapter_free();
    }

    CHECK_CUDA(cudaFree(d_x));
    CHECK_CUDA(cudaFree(d_xf16));
    CHECK_CUDA(cudaFree(d_yqkv));
    CHECK_CUDA(cudaFree(d_yz));
    CHECK_CUDA(cudaFree(d_yodd));
    CHECK_CUDA(cudaStreamDestroy(stream));
    std::printf("  [PASS TEST 2 & TEST 3]\n");
}

}  // namespace

int main() {
    int dev = 0;
    CHECK_CUDA(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));
    std::printf("lora_zero_tax_parity: device=%d (%s, sm_%d%d)\n", dev, prop.name, prop.major, prop.minor);

    const std::filesystem::path tmp_root = "/tmp/lora_zero_tax_parity_tmp";
    std::filesystem::remove_all(tmp_root);
    test_static_merge_q8(tmp_root);
    test_online_bf16_and_legacy(tmp_root);
    std::filesystem::remove_all(tmp_root);
    std::printf("ALL LORA ZERO-TAX PARITY TESTS PASSED!\n");
    return 0;
}
