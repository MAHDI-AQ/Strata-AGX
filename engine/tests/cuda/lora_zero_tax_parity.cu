// engine/tests/cuda/lora_zero_tax_parity.cu - Offline CUDA2 parity, graph-capture & memcheck test for Zero-Tax LoRA.
// Covers:
//   1. Static in-place GPU Q8_0 merge (STRATA_LORA_STATIC_MERGE_Q8=1) vs FP32 reference, BF16->Q8_0 zero-double-quant
//      (attn_k/v), pointer idempotency, packed-Q8_0 skip guard, and has_sh_lora/has_kv_lora clearing.
//   2. Stage-sharded online BF16 LoRA (STRATA_LORA_FAST_BF16=1): untransposed B[out,r] quarter-warp LDG.128 (M<=8),
//      native mma.m16n8k16 (M>=9), fused 2-hook groups (loop_lora_add_pair), split-deferred GDN pair
//      (loop_lora_a_pair_precompute + loop_lora_b_from_tmp), FP16 input (loop_lora_add_f16), odd tails & non-r32 rank,
//      CUDA Graph capture + replay, and strict stage-sharding [lb, le).
//   3. Legacy default (=0) byte-identical FP32 path verification.
#include "strata/core/boot_weight_crc.hpp"
#include "strata/core/lora_promote_q8.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/dense_i8_tc.hpp"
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

__global__ void flip_vram_bit_kernel(uint8_t* ptr, uint64_t byte_offset, uint8_t bit_mask) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        ptr[byte_offset] ^= bit_mask;
    }
}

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

    // Register all weights in BootCrcTable (including chunked BF16 + >2 MiB multi-slice unmerged sibling)
    // to verify STRATA_BOOT_WEIGHT_CRC=1 refreshes mutated Q8/BF16 entries while keeping unmerged weights protected.
    int cur_dev = 0;
    CHECK_CUDA(cudaGetDevice(&cur_dev));
    const uint64_t big_unmerged_bytes = (4ULL << 20) + 12345ULL;  // > 2 MiB (3 BootCrc slices)
    std::vector<uint8_t> h_unmerged(big_unmerged_bytes);
    for (size_t i = 0; i < h_unmerged.size(); ++i) h_unmerged[i] = static_cast<uint8_t>((i * 131u + 17u) & 0xffu);
    void* d_unmerged = nullptr;
    CHECK_CUDA(cudaMalloc(&d_unmerged, big_unmerged_bytes));
    CHECK_CUDA(cudaMemcpy(d_unmerged, h_unmerged.data(), big_unmerged_bytes, cudaMemcpyHostToDevice));

    strata::core::boot_crc_clear_all();
    strata::core::boot_crc_record(cur_dev, "dense", "blk.0.ffn_gate_shexp.weight", d_sh_q8, w_sh_q8_orig.size(), w_sh_q8_orig.data());
    strata::core::boot_crc_record(cur_dev, "dense", "blk.0.attn_k.weight", d_kv_q8, w_kv_q8_orig.size(), w_kv_q8_orig.data());
    // Split BF16 weight across two staging chunks just like weights.cpp:565
    const size_t bf16_total_bytes = w_kv_bf16.size() * 2;
    const size_t bf16_half = (bf16_total_bytes / 2) & ~7ULL;
    strata::core::boot_crc_record(cur_dev, "wt", "blk.0.attn_k.weight", d_kv_bf16, bf16_half, w_kv_bf16.data());
    strata::core::boot_crc_record(cur_dev, "wt", "blk.0.attn_k.weight",
                                  static_cast<const uint8_t*>(d_kv_bf16) + bf16_half,
                                  bf16_total_bytes - bf16_half,
                                  reinterpret_cast<const uint8_t*>(w_kv_bf16.data()) + bf16_half);
    strata::core::boot_crc_record(cur_dev, "dense", "blk.0.ffn_down_shexp.weight", d_pk_q8, w_pk_q8_orig.size(), w_pk_q8_orig.data());
    strata::core::boot_crc_record(cur_dev, "dense", "blk.0.unmerged_big.weight", d_unmerged, big_unmerged_bytes, h_unmerged.data());

    std::vector<strata::kernels::LoraWeightTargetDesc> descs(3);
    descs[0] = {0, strata::kernels::LoopTarget::kShGate, d_sh_q8, w_sh_q8_orig.size(), nullptr, nullptr, in_dim, out_dim};
    descs[1] = {0, strata::kernels::LoopTarget::kQsaK,   d_kv_q8, w_kv_q8_orig.size(), d_kv_bf16, d_kv_bf16, in_dim, out_dim};
    descs[2] = {0, strata::kernels::LoopTarget::kShDown, d_pk_q8, w_pk_q8_orig.size(), nullptr, nullptr, pk_in, pk_out};

    CHECK(strata::kernels::loop_lora_prepare_stage(0, 1, descs.data(), descs.size(), err),
          ("loop_lora_prepare_stage failed: " + err).c_str());

    // Blocker #1 proof: boot_weight_crc_verify_all() MUST PASS after in-place Q8_0 + BF16 merge!
    std::string crc_err;
    CHECK(strata::core::boot_weight_crc_verify_all(crc_err),
          ("boot_weight_crc_verify_all failed after static Q8 merge: " + crc_err).c_str());

    // Prove unmerged >2 MiB sibling STILL fails closed on 1-bit flip
    flip_vram_bit_kernel<<<1, 1>>>(static_cast<uint8_t*>(d_unmerged), big_unmerged_bytes - 1, 0x08);
    CHECK_CUDA(cudaDeviceSynchronize());
    std::string flip_err;
    CHECK(!strata::core::boot_weight_crc_verify_all(flip_err), "unmerged sibling 1-bit flip was not caught!");
    flip_vram_bit_kernel<<<1, 1>>>(static_cast<uint8_t*>(d_unmerged), big_unmerged_bytes - 1, 0x08);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK(strata::core::boot_weight_crc_verify_all(crc_err), "boot_crc should pass after restoring unmerged sibling");

    // Prove post-merge Q8_0 and chunked BF16 weights ALSO fail closed on subsequent 1-bit flips
    flip_vram_bit_kernel<<<1, 1>>>(static_cast<uint8_t*>(d_sh_q8), w_sh_q8_orig.size() - 1, 0x01);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK(!strata::core::boot_weight_crc_verify_all(flip_err), "post-merge Q8_0 1-bit flip was not caught!");
    flip_vram_bit_kernel<<<1, 1>>>(static_cast<uint8_t*>(d_sh_q8), w_sh_q8_orig.size() - 1, 0x01);
    CHECK_CUDA(cudaDeviceSynchronize());

    flip_vram_bit_kernel<<<1, 1>>>(static_cast<uint8_t*>(d_kv_bf16), bf16_total_bytes - 3, 0x02);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK(!strata::core::boot_weight_crc_verify_all(flip_err), "post-merge BF16 chunk 1-bit flip was not caught!");
    flip_vram_bit_kernel<<<1, 1>>>(static_cast<uint8_t*>(d_kv_bf16), bf16_total_bytes - 3, 0x02);
    CHECK_CUDA(cudaDeviceSynchronize());
    CHECK(strata::core::boot_weight_crc_verify_all(crc_err), "boot_crc should pass after restoring post-merge weights");
    std::printf("  STRATA_BOOT_WEIGHT_CRC=1 post-merge PASS + unmerged/Q8/BF16 1-bit flip fail-closed PASS\n");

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
    strata::core::boot_crc_clear_all();
    CHECK_CUDA(cudaFree(d_unmerged));
    CHECK_CUDA(cudaFree(d_sh_q8));
    CHECK_CUDA(cudaFree(d_kv_q8));
    CHECK_CUDA(cudaFree(d_kv_bf16));
    CHECK_CUDA(cudaFree(d_pk_q8));
    strata::kernels::loop_adapter_free();

    // Test 1B: Pre-merge VRAM corruption MUST fail closed BEFORE merge mutates/refreshes CRC!
    {
        void* d_corrupt = nullptr;
        CHECK_CUDA(cudaMalloc(&d_corrupt, w_sh_q8_orig.size()));
        CHECK_CUDA(cudaMemcpy(d_corrupt, w_sh_q8_orig.data(), w_sh_q8_orig.size(), cudaMemcpyHostToDevice));
        strata::core::boot_crc_clear_all();
        strata::core::boot_crc_record(cur_dev, "dense", "blk.0.ffn_gate_shexp.weight", d_corrupt, w_sh_q8_orig.size(), w_sh_q8_orig.data());
        flip_vram_bit_kernel<<<1, 1>>>(static_cast<uint8_t*>(d_corrupt), 17, 0x10);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK(strata::kernels::loop_lora_load(dir.string() + ":0.75", geo, sum, err), ("pre-merge reload failed: " + err).c_str());
        strata::kernels::LoraWeightTargetDesc d_bad{0, strata::kernels::LoopTarget::kShGate, d_corrupt, w_sh_q8_orig.size(), nullptr, nullptr, in_dim, out_dim};
        std::string pre_err;
        CHECK(!strata::kernels::loop_lora_prepare_stage(0, 1, &d_bad, 1, pre_err),
              "pre-merge H2D VRAM bitflip was silently masked instead of failing closed!");
        CHECK(pre_err.find("boot_weight_crc MISMATCH") != std::string::npos,
              ("unexpected pre-merge error: " + pre_err).c_str());
        strata::core::boot_crc_clear_all();
        CHECK_CUDA(cudaFree(d_corrupt));
        strata::kernels::loop_adapter_free();
        std::printf("  Pre-merge H2D bitflip fail-closed PASS (%s)\n", pre_err.c_str());
    }

    // Test 1C (Blocker #2): CLI order — lazy lora() lookup BEFORE loop_lora_prepare_stage() MUST NOT skip static Q8 merge!
    {
        void* d_cli_q8 = nullptr;
        CHECK_CUDA(cudaMalloc(&d_cli_q8, w_sh_q8_orig.size()));
        CHECK_CUDA(cudaMemcpy(d_cli_q8, w_sh_q8_orig.data(), w_sh_q8_orig.size(), cudaMemcpyHostToDevice));
        strata::core::boot_crc_clear_all();
        strata::core::boot_crc_record(cur_dev, "dense", "blk.0.ffn_gate_shexp.weight", d_cli_q8, w_sh_q8_orig.size(), w_sh_q8_orig.data());
        CHECK(strata::kernels::loop_lora_load(dir.string() + ":0.75", geo, sum, err), ("cli reload failed: " + err).c_str());

        // Simulate CLI prefill.run() calling loop_adapter().lora() before Verifier::init()!
        CHECK(strata::kernels::loop_adapter().lora(0, 0, strata::kernels::LoopTarget::kShGate) != nullptr,
              "lazy CLI prefill lookup should return valid online hook before Verifier::init()");

        strata::kernels::LoraWeightTargetDesc d_cli{0, strata::kernels::LoopTarget::kShGate, d_cli_q8, w_sh_q8_orig.size(), nullptr, nullptr, in_dim, out_dim};
        CHECK(strata::kernels::loop_lora_prepare_stage(0, 1, &d_cli, 1, err),
              ("CLI post-lazy prepare_stage failed: " + err).c_str());
        CHECK(!strata::kernels::loop_adapter().has_lora(0, 0, strata::kernels::LoopTarget::kShGate),
              "CLI post-lazy prepare_stage skipped static Q8 merge (hook still online!)");

        std::vector<uint8_t> cli_q8_after(w_sh_q8_orig.size());
        CHECK_CUDA(cudaMemcpy(cli_q8_after.data(), d_cli_q8, cli_q8_after.size(), cudaMemcpyDeviceToHost));
        const auto cli_got = dequantize_q8_0_cpu(cli_q8_after);
        const auto cli_es = compare_vecs(ref_sh, cli_got, out_dim, in_dim, in_dim);
        CHECK(cli_es.nmse < 2e-4, "CLI post-lazy merged Q8_0 weight mismatch!");
        std::string cli_crc_err;
        CHECK(strata::core::boot_weight_crc_verify_all(cli_crc_err),
              ("CLI post-lazy boot_crc failed: " + cli_crc_err).c_str());

        strata::core::boot_crc_clear_all();
        CHECK_CUDA(cudaFree(d_cli_q8));
        strata::kernels::loop_adapter_free();
        std::printf("  CLI lazy-before-prepare static Q8 merge PASS (NMSE=%.3e + boot_crc PASS)\n", cli_es.nmse);
    }

    // Test 1D: Pure BF16 static merge (ssm_alpha / ssm_beta / ffn_gate_inp, r=8 alpha=16) -> 0 online hooks, SQNR >= 55 dB!
    {
        const int bf_in = 2048, bf_out = 32, bf_r = 8;
        const int odd_in = 264, odd_out = 37;
        const float bf_alpha = 16.0f;
        const float bf_eff = bf_alpha / (float) bf_r;  // 2.0f (exact jamesarslan profile)
        // Scale A, B so ||D||/||W|| ~ 0.005 (matching measured ssm_alpha/ssm_beta delta ratio)
        const auto a_al = rand_vec((size_t) bf_r * bf_in, rng, 0.025f);
        const auto b_al = rand_vec((size_t) bf_out * bf_r, rng, 0.025f);
        const auto a_bt = rand_vec((size_t) bf_r * bf_in, rng, 0.025f);
        const auto b_bt = rand_vec((size_t) bf_out * bf_r, rng, 0.025f);
        const auto a_mg = rand_vec((size_t) bf_r * odd_in, rng, 0.025f);
        const auto b_mg = rand_vec((size_t) odd_out * bf_r, rng, 0.025f);

        const auto dir_bf = tmp_root / "lora_static_bf16";
        write_safetensors_dir(dir_bf, bf_r, bf_alpha, {
            {"base_model.model.model.layers.0.linear_attn.in_proj_a.lora_A.weight", {bf_r, bf_in}, a_al},
            {"base_model.model.model.layers.0.linear_attn.in_proj_a.lora_B.weight", {bf_out, bf_r}, b_al},
            {"base_model.model.model.layers.0.linear_attn.in_proj_b.lora_A.weight", {bf_r, bf_in}, a_bt},
            {"base_model.model.model.layers.0.linear_attn.in_proj_b.lora_B.weight", {bf_out, bf_r}, b_bt},
            {"base_model.model.model.layers.0.mlp.gate.lora_A.weight",              {bf_r, odd_in}, a_mg},
            {"base_model.model.model.layers.0.mlp.gate.lora_B.weight",              {odd_out, bf_r}, b_mg},
        });

        auto make_bf16 = [&](size_t n, std::vector<uint16_t>& h_u16, std::vector<float>& h_f32) {
            const auto raw = rand_vec(n, rng, 0.5f);
            h_u16.resize(n);
            h_f32.resize(n);
            for (size_t i = 0; i < n; ++i) {
                h_u16[i] = strata::kernels::bf16_from_f32(raw[i]);
                h_f32[i] = strata::kernels::f32_from_bf16(h_u16[i]);
            }
        };
        std::vector<uint16_t> h_al_bf16, h_bt_bf16, h_mg_bf16;
        std::vector<float> h_al_f32, h_bt_f32, h_mg_f32;
        make_bf16((size_t) bf_out * bf_in, h_al_bf16, h_al_f32);
        make_bf16((size_t) bf_out * bf_in, h_bt_bf16, h_bt_f32);
        make_bf16((size_t) odd_out * odd_in, h_mg_bf16, h_mg_f32);

        void *d_al = nullptr, *d_bt = nullptr, *d_mg = nullptr;
        CHECK_CUDA(cudaMalloc(&d_al, h_al_bf16.size() * 2));
        CHECK_CUDA(cudaMalloc(&d_bt, h_bt_bf16.size() * 2));
        CHECK_CUDA(cudaMalloc(&d_mg, h_mg_bf16.size() * 2));
        CHECK_CUDA(cudaMemcpy(d_al, h_al_bf16.data(), h_al_bf16.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_bt, h_bt_bf16.data(), h_bt_bf16.size() * 2, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_mg, h_mg_bf16.data(), h_mg_bf16.size() * 2, cudaMemcpyHostToDevice));

        strata::core::boot_crc_clear_all();
        strata::core::boot_crc_record(cur_dev, "wt", "blk.0.ssm_alpha.weight", d_al, h_al_bf16.size() * 2, h_al_bf16.data());
        strata::core::boot_crc_record(cur_dev, "wt", "blk.0.ssm_beta.weight",  d_bt, h_bt_bf16.size() * 2, h_bt_bf16.data());
        strata::core::boot_crc_record(cur_dev, "wt", "blk.0.ffn_gate_inp.weight", d_mg, h_mg_bf16.size() * 2, h_mg_bf16.data());

        setenv("STRATA_LORA_STATIC_MERGE_Q8", "1", 1);
        setenv("STRATA_LORA_FAST_BF16", "1", 1);
        CHECK(strata::kernels::loop_lora_load(dir_bf.string(), geo, sum, err), ("bf16 load failed: " + err).c_str());

        std::vector<strata::kernels::LoraWeightTargetDesc> bdescs(3);
        bdescs[0] = {0, strata::kernels::LoopTarget::kGdnA,    nullptr, h_al_bf16.size() * 2, d_al, d_al, bf_in, bf_out};
        bdescs[1] = {0, strata::kernels::LoopTarget::kGdnB,    nullptr, h_bt_bf16.size() * 2, d_bt, d_bt, bf_in, bf_out};
        bdescs[2] = {0, strata::kernels::LoopTarget::kMoeGate, nullptr, h_mg_bf16.size() * 2, d_mg, d_mg, odd_in, odd_out};
        CHECK(strata::kernels::loop_lora_prepare_stage(0, 1, bdescs.data(), bdescs.size(), err),
              ("pure-BF16 prepare_stage failed: " + err).c_str());

        // All 3/3 hooks merged -> 0 online hooks!
        CHECK(!strata::kernels::loop_adapter().has_lora(0, 0, strata::kernels::LoopTarget::kGdnA), "kGdnA should be merged");
        CHECK(!strata::kernels::loop_adapter().has_lora(0, 0, strata::kernels::LoopTarget::kGdnB), "kGdnB should be merged");
        CHECK(!strata::kernels::loop_adapter().has_lora(0, 0, strata::kernels::LoopTarget::kMoeGate), "kMoeGate should be merged");
        CHECK(!strata::kernels::loop_lora_stage_has_online_hooks(0, 1), "stage [0,1) should have 0 online hooks");
        CHECK(!strata::kernels::loop_lora_any_online_hooks(), "no online hooks should remain");

        std::string bf_crc_err;
        CHECK(strata::core::boot_weight_crc_verify_all(bf_crc_err),
              ("pure-BF16 post-merge boot_crc failed: " + bf_crc_err).c_str());
        flip_vram_bit_kernel<<<1, 1>>>(static_cast<uint8_t*>(d_al), 19, 0x04);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK(!strata::core::boot_weight_crc_verify_all(bf_crc_err), "pure-BF16 1-bit flip was not caught!");
        flip_vram_bit_kernel<<<1, 1>>>(static_cast<uint8_t*>(d_al), 19, 0x04);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK(strata::core::boot_weight_crc_verify_all(bf_crc_err), "pure-BF16 boot_crc should pass after restore");

        std::vector<uint16_t> al_m1(h_al_bf16.size()), mg_m1(h_mg_bf16.size());
        CHECK_CUDA(cudaMemcpy(al_m1.data(), d_al, al_m1.size() * 2, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(mg_m1.data(), d_mg, mg_m1.size() * 2, cudaMemcpyDeviceToHost));

        // Idempotency check
        CHECK(strata::kernels::loop_lora_prepare_stage(0, 1, bdescs.data(), bdescs.size(), err), "repeat BF16 prepare failed");
        std::vector<uint16_t> al_m2(h_al_bf16.size());
        CHECK_CUDA(cudaMemcpy(al_m2.data(), d_al, al_m2.size() * 2, cudaMemcpyDeviceToHost));
        CHECK(al_m1 == al_m2, "pure-BF16 repeat prepare mutated weights!");

        auto check_bf16_sqnr = [&](const char* label, const std::vector<float>& w0, const std::vector<float>& a,
                                   const std::vector<float>& b, const std::vector<uint16_t>& got_u16,
                                   int in_d, int out_d) {
            std::vector<float> ref((size_t) out_d * (size_t) in_d), got(got_u16.size());
            for (size_t i = 0; i < got_u16.size(); ++i) got[i] = strata::kernels::f32_from_bf16(got_u16[i]);
            for (int o = 0; o < out_d; ++o) {
                for (int k = 0; k < in_d; ++k) {
                    double d = 0.0;
                    for (int r = 0; r < bf_r; ++r) {
                        d += (double) b[(size_t) o * bf_r + r] * (double) bf_eff * (double) a[(size_t) r * in_d + k];
                    }
                    ref[(size_t) o * in_d + k] = (float) ((double) w0[(size_t) o * in_d + k] + d);
                }
            }
            const auto es = compare_vecs(ref, got, out_d, in_d, in_d);
            const double sqnr = -10.0 * std::log10(es.nmse + 1e-30);
            std::printf("  Pure-BF16 merge %-10s: NMSE=%.3e (SQNR=%.1f dB) max_abs=%.3e\n", label, es.nmse, sqnr, es.max_abs);
            CHECK(sqnr >= 55.0, "Pure-BF16 static merge SQNR < 55 dB!");
        };
        check_bf16_sqnr("ssm_alpha", h_al_f32, a_al, b_al, al_m1, bf_in, bf_out);
        check_bf16_sqnr("moe_gate",  h_mg_f32, a_mg, b_mg, mg_m1, odd_in, odd_out);

        strata::core::boot_crc_clear_all();
        CHECK_CUDA(cudaFree(d_al));
        CHECK_CUDA(cudaFree(d_bt));
        CHECK_CUDA(cudaFree(d_mg));
        strata::kernels::loop_adapter_free();
    }

    // Test 1E: Separate packed Q8_0 dual-update (STRATA_Q8_PACKED=1: d_sep_q8 != d_sep_pk) + boot_crc!
    {
        const int s_in = 2048, s_out = 2048, s_r = 8;
        const float s_alpha = 16.0f, s_eff = 2.0f;
        const auto a_s = rand_vec((size_t) s_r * s_in, rng, 0.04f);
        const auto b_s = rand_vec((size_t) s_out * s_r, rng, 0.04f);
        const auto dir_sp = tmp_root / "lora_sep_packed";
        write_safetensors_dir(dir_sp, s_r, s_alpha, {
            {"base_model.model.model.layers.0.mlp.shared_expert.down_proj.lora_A.weight", {s_r, s_in}, a_s},
            {"base_model.model.model.layers.0.mlp.shared_expert.down_proj.lora_B.weight", {s_out, s_r}, b_s},
        });
        const auto w_f32 = rand_vec((size_t) s_out * s_in, rng, 0.5f);
        const auto w_q8_orig = quantize_q8_0_cpu(w_f32);
        std::vector<uint8_t> w_pk_orig(w_q8_orig.size());
        strata::kernels::native_q8_0_pack_host(w_q8_orig.data(), w_pk_orig.data(), s_in, s_out);

        void *d_sep_q8 = nullptr, *d_sep_pk = nullptr;
        CHECK_CUDA(cudaMalloc(&d_sep_q8, w_q8_orig.size()));
        CHECK_CUDA(cudaMalloc(&d_sep_pk, w_pk_orig.size()));
        CHECK_CUDA(cudaMemcpy(d_sep_q8, w_q8_orig.data(), w_q8_orig.size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_sep_pk, w_pk_orig.data(), w_pk_orig.size(), cudaMemcpyHostToDevice));
        strata::kernels::native_q8_0_packed_register(d_sep_q8, d_sep_pk, s_in, s_out);

        strata::core::boot_crc_clear_all();
        strata::core::boot_crc_record(cur_dev, "dense", "blk.0.ffn_down_shexp.weight", d_sep_q8, w_q8_orig.size(), w_q8_orig.data());
        strata::core::boot_crc_record(cur_dev, "dense", "blk.0.ffn_down_shexp.weight#pk", d_sep_pk, w_pk_orig.size(), w_pk_orig.data());

        setenv("STRATA_LORA_STATIC_MERGE_Q8", "1", 1);
        setenv("STRATA_LORA_FAST_BF16", "1", 1);
        CHECK(strata::kernels::loop_lora_load(dir_sp.string(), geo, sum, err), ("sep-packed load failed: " + err).c_str());
        strata::kernels::LoraWeightTargetDesc d_sp{0, strata::kernels::LoopTarget::kShDown, d_sep_q8, w_q8_orig.size(), nullptr, nullptr, s_in, s_out};
        CHECK(strata::kernels::loop_lora_prepare_stage(0, 1, &d_sp, 1, err), ("sep-packed prepare failed: " + err).c_str());

        CHECK(!strata::kernels::loop_adapter().has_lora(0, 0, strata::kernels::LoopTarget::kShDown),
              "separate packed Q8_0 hook should be merged and cleared!");
        CHECK(!strata::kernels::loop_lora_stage_has_online_hooks(0, 1), "sep-packed stage should have 0 online hooks");

        std::string sp_crc_err;
        CHECK(strata::core::boot_weight_crc_verify_all(sp_crc_err),
              ("sep-packed boot_crc failed: " + sp_crc_err).c_str());
        // Verify 1-bit flip on separate packed copy fails closed!
        flip_vram_bit_kernel<<<1, 1>>>(static_cast<uint8_t*>(d_sep_pk), w_pk_orig.size() - 5, 0x20);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK(!strata::core::boot_weight_crc_verify_all(sp_crc_err), "sep-packed 1-bit flip was not caught!");
        flip_vram_bit_kernel<<<1, 1>>>(static_cast<uint8_t*>(d_sep_pk), w_pk_orig.size() - 5, 0x20);
        CHECK_CUDA(cudaDeviceSynchronize());
        CHECK(strata::core::boot_weight_crc_verify_all(sp_crc_err), "sep-packed boot_crc should pass after restore");

        // Verify GGUF buffer and packed qs/d planes are BITWISE identical!
        std::vector<uint8_t> h_q8_after(w_q8_orig.size()), h_pk_after(w_pk_orig.size()), h_repacked(w_pk_orig.size());
        CHECK_CUDA(cudaMemcpy(h_q8_after.data(), d_sep_q8, h_q8_after.size(), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_pk_after.data(), d_sep_pk, h_pk_after.size(), cudaMemcpyDeviceToHost));
        strata::kernels::native_q8_0_pack_host(h_q8_after.data(), h_repacked.data(), s_in, s_out);
        CHECK(h_pk_after == h_repacked, "separate packed Q8_0 dual-update drifted from GGUF blocks!");

        const auto w_deq0 = dequantize_q8_0_cpu(w_q8_orig);
        const auto w_got = dequantize_q8_0_cpu(h_q8_after);
        std::vector<float> ref(w_deq0.size());
        for (int o = 0; o < s_out; ++o) {
            for (int k = 0; k < s_in; ++k) {
                double d = 0.0;
                for (int r = 0; r < s_r; ++r) {
                    d += (double) b_s[(size_t) o * s_r + r] * (double) s_eff * (double) a_s[(size_t) r * s_in + k];
                }
                ref[(size_t) o * s_in + k] = (float) ((double) w_deq0[(size_t) o * s_in + k] + d);
            }
        }
        const auto es_sp = compare_vecs(ref, w_got, s_out, s_in, s_in);
        const double sqnr_sp = -10.0 * std::log10(es_sp.nmse + 1e-30);
        std::printf("  Separate packed Q8_0 dual-update PASS (bitwise GGUF==packed, SQNR=%.1f dB, boot_crc PASS)\n", sqnr_sp);
        CHECK(sqnr_sp >= 42.0, "separate packed Q8_0 merge SQNR < 42 dB!");

        strata::kernels::native_q8_0_packed_unregister(d_sep_q8);
        strata::core::boot_crc_clear_all();
        CHECK_CUDA(cudaFree(d_sep_q8));
        CHECK_CUDA(cudaFree(d_sep_pk));
        strata::kernels::loop_adapter_free();
    }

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

void test_split_same_two_stages(const std::filesystem::path& tmp_root) {
    std::printf("[TEST 4] Multi-stage-per-GPU (--split-same): [20,40) then [0,20) union + zero wipe + per-stage online check...\n");
    std::mt19937 rng(2026);
    const int n_layers = 40;
    const int in_dim = 256;
    const int out_dim = 128;
    const int rank = 32;
    const float alpha = 32.0f;

    const auto a_l0_qkv  = rand_vec((size_t) rank * in_dim, rng, 0.08f);
    const auto b_l0_qkv  = rand_vec((size_t) out_dim * rank, rng, 0.08f);
    const auto a_l19_qkv = rand_vec((size_t) rank * in_dim, rng, 0.08f);
    const auto b_l19_qkv = rand_vec((size_t) out_dim * rank, rng, 0.08f);
    const auto a_l20_qkv = rand_vec((size_t) rank * in_dim, rng, 0.08f);
    const auto b_l20_qkv = rand_vec((size_t) out_dim * rank, rng, 0.08f);
    const auto a_l39_qkv = rand_vec((size_t) rank * in_dim, rng, 0.08f);
    const auto b_l39_qkv = rand_vec((size_t) out_dim * rank, rng, 0.08f);
    const auto a_l0_sh   = rand_vec((size_t) rank * in_dim, rng, 0.06f);
    const auto b_l0_sh   = rand_vec((size_t) out_dim * rank, rng, 0.06f);
    const auto a_l20_sh  = rand_vec((size_t) rank * in_dim, rng, 0.06f);
    const auto b_l20_sh  = rand_vec((size_t) out_dim * rank, rng, 0.06f);

    // Part A: both [20,40) and [0,20) have both merged Q8 hooks and unmerged online hooks
    const auto dir_a = tmp_root / "lora_split_same_a";
    write_safetensors_dir(dir_a, rank, alpha, {
        {"base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_A.weight",  {rank, in_dim}, a_l0_qkv},
        {"base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_B.weight",  {out_dim, rank}, b_l0_qkv},
        {"base_model.model.model.layers.0.mlp.shared_expert.gate_proj.lora_A.weight", {rank, in_dim}, a_l0_sh},
        {"base_model.model.model.layers.0.mlp.shared_expert.gate_proj.lora_B.weight", {out_dim, rank}, b_l0_sh},
        {"base_model.model.model.layers.19.linear_attn.in_proj_qkv.lora_A.weight", {rank, in_dim}, a_l19_qkv},
        {"base_model.model.model.layers.19.linear_attn.in_proj_qkv.lora_B.weight", {out_dim, rank}, b_l19_qkv},
        {"base_model.model.model.layers.20.linear_attn.in_proj_qkv.lora_A.weight", {rank, in_dim}, a_l20_qkv},
        {"base_model.model.model.layers.20.linear_attn.in_proj_qkv.lora_B.weight", {out_dim, rank}, b_l20_qkv},
        {"base_model.model.model.layers.20.mlp.shared_expert.gate_proj.lora_A.weight", {rank, in_dim}, a_l20_sh},
        {"base_model.model.model.layers.20.mlp.shared_expert.gate_proj.lora_B.weight", {out_dim, rank}, b_l20_sh},
        {"base_model.model.model.layers.39.linear_attn.in_proj_qkv.lora_A.weight", {rank, in_dim}, a_l39_qkv},
        {"base_model.model.model.layers.39.linear_attn.in_proj_qkv.lora_B.weight", {out_dim, rank}, b_l39_qkv},
    });

    const auto w0_q8_orig  = quantize_q8_0_cpu(rand_vec((size_t) out_dim * in_dim, rng, 0.5f));
    const auto w20_q8_orig = quantize_q8_0_cpu(rand_vec((size_t) out_dim * in_dim, rng, 0.5f));
    void *d_w0 = nullptr, *d_w20 = nullptr;
    CHECK_CUDA(cudaMalloc(&d_w0, w0_q8_orig.size()));
    CHECK_CUDA(cudaMalloc(&d_w20, w20_q8_orig.size()));
    CHECK_CUDA(cudaMemcpy(d_w0, w0_q8_orig.data(), w0_q8_orig.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_w20, w20_q8_orig.data(), w20_q8_orig.size(), cudaMemcpyHostToDevice));

    int cur_dev = 0;
    CHECK_CUDA(cudaGetDevice(&cur_dev));
    strata::core::boot_crc_clear_all();
    strata::core::boot_crc_record(cur_dev, "dense", "blk.0.ffn_gate_shexp.weight", d_w0, w0_q8_orig.size(), w0_q8_orig.data());
    strata::core::boot_crc_record(cur_dev, "dense", "blk.20.ffn_gate_shexp.weight", d_w20, w20_q8_orig.size(), w20_q8_orig.data());

    setenv("STRATA_LORA_STATIC_MERGE_Q8", "1", 1);
    setenv("STRATA_LORA_FAST_BF16", "1", 1);
    strata::kernels::LoraGeometrySpec geo;
    geo.n_layers = n_layers; geo.n_embd = in_dim; geo.hc = 4; geo.validate_geometry = false;
    std::string sum, err;
    CHECK(strata::kernels::loop_lora_load(dir_a.string(), geo, sum, err), ("split-same load failed: " + err).c_str());

    // Step 1: Prepare upper stage [20, 40) first (exactly as generate.cpp:16887 ver_same.init() does!)
    strata::kernels::LoraWeightTargetDesc d20{20, strata::kernels::LoopTarget::kShGate, d_w20, w20_q8_orig.size(), nullptr, nullptr, in_dim, out_dim};
    CHECK(strata::kernels::loop_lora_prepare_stage(20, 40, &d20, 1, err), ("prepare [20,40) failed: " + err).c_str());
    CHECK(!strata::kernels::loop_adapter().has_lora(0, 20, strata::kernels::LoopTarget::kShGate), "l20 kShGate should be merged");
    CHECK(strata::kernels::loop_adapter().has_lora(0, 20, strata::kernels::LoopTarget::kGdnQkv), "l20 online hook missing");
    CHECK(strata::kernels::loop_adapter().has_lora(0, 39, strata::kernels::LoopTarget::kGdnQkv), "l39 online hook missing");
    CHECK(!strata::kernels::loop_adapter().has_lora(0, 0, strata::kernels::LoopTarget::kGdnQkv), "l0 should not be uploaded yet");
    CHECK(!strata::kernels::loop_adapter().has_lora(0, 19, strata::kernels::LoopTarget::kGdnQkv), "l19 should not be uploaded yet");

    std::vector<uint8_t> w20_after_s1(w20_q8_orig.size());
    CHECK_CUDA(cudaMemcpy(w20_after_s1.data(), d_w20, w20_after_s1.size(), cudaMemcpyDeviceToHost));

    // Step 2: Prepare lower stage [0, 20) second on the SAME GPU (generate.cpp:17001 ver.init()!)
    strata::kernels::LoraWeightTargetDesc d0{0, strata::kernels::LoopTarget::kShGate, d_w0, w0_q8_orig.size(), nullptr, nullptr, in_dim, out_dim};
    CHECK(strata::kernels::loop_lora_prepare_stage(0, 20, &d0, 1, err), ("prepare [0,20) failed: " + err).c_str());

    // Assert ZERO WIPE: all 4 online hooks (0, 19, 20, 39) exist simultaneously, and both Q8 hooks (0, 20) are merged!
    CHECK(!strata::kernels::loop_adapter().has_lora(0, 0, strata::kernels::LoopTarget::kShGate), "l0 kShGate should be merged");
    CHECK(!strata::kernels::loop_adapter().has_lora(0, 20, strata::kernels::LoopTarget::kShGate), "l20 kShGate must stay merged");
    CHECK(strata::kernels::loop_adapter().has_lora(0, 0, strata::kernels::LoopTarget::kGdnQkv), "l0 online hook missing");
    CHECK(strata::kernels::loop_adapter().has_lora(0, 19, strata::kernels::LoopTarget::kGdnQkv), "l19 online hook missing");
    CHECK(strata::kernels::loop_adapter().has_lora(0, 20, strata::kernels::LoopTarget::kGdnQkv), "l20 online hook WIPED by [0,20)!");
    CHECK(strata::kernels::loop_adapter().has_lora(0, 39, strata::kernels::LoopTarget::kGdnQkv), "l39 online hook WIPED by [0,20)!");

    // Idempotency check on both stages
    CHECK(strata::kernels::loop_lora_prepare_stage(20, 40, &d20, 1, err), "repeat prepare [20,40) failed");
    CHECK(strata::kernels::loop_lora_prepare_stage(0, 20, &d0, 1, err), "repeat prepare [0,20) failed");
    std::vector<uint8_t> w20_after_s2(w20_q8_orig.size());
    CHECK_CUDA(cudaMemcpy(w20_after_s2.data(), d_w20, w20_after_s2.size(), cudaMemcpyDeviceToHost));
    CHECK(w20_after_s1 == w20_after_s2, "l20 Q8 weight mutated on repeat prepare!");

    std::string crc_err;
    CHECK(strata::core::boot_weight_crc_verify_all(crc_err), ("split-same boot_crc failed: " + crc_err).c_str());

    // Execute loop_lora_add on BOTH stages (l=0, 19, 20, 39) and verify exact numerical parity!
    const int M = 12;
    const auto h_x = rand_vec((size_t) M * in_dim, rng, 1.0f);
    const auto h_y0 = rand_vec((size_t) M * out_dim, rng, 0.5f);
    float *d_x = nullptr, *d_y = nullptr;
    CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_y, h_y0.size() * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreate(&stream));

    struct StageCheck { int layer; const std::vector<float>* a; const std::vector<float>* b; };
    const StageCheck checks[4] = {
        {0, &a_l0_qkv, &b_l0_qkv},
        {19, &a_l19_qkv, &b_l19_qkv},
        {20, &a_l20_qkv, &b_l20_qkv},
        {39, &a_l39_qkv, &b_l39_qkv},
    };
    double worst_nmse = 0.0;
    for (const auto& sc : checks) {
        CHECK_CUDA(cudaMemcpyAsync(d_y, h_y0.data(), h_y0.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
        strata::kernels::loop_lora_add(d_x, in_dim, d_y, out_dim, 0, sc.layer, strata::kernels::LoopTarget::kGdnQkv, M, stream);
        std::vector<float> got(h_y0.size());
        CHECK_CUDA(cudaMemcpyAsync(got.data(), d_y, got.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CHECK_CUDA(cudaStreamSynchronize(stream));
        auto ref = h_y0;
        cpu_lora_ref(h_x, in_dim, *sc.a, *sc.b, 1.0f, ref, out_dim, M, in_dim, out_dim, rank);
        const auto es = compare_vecs(ref, got, M, out_dim, out_dim);
        worst_nmse = std::max(worst_nmse, es.nmse);
        CHECK(es.nmse < 5e-5, ("split-same parity failed at layer " + std::to_string(sc.layer)).c_str());
    }
    strata::kernels::loop_adapter_free();

    // Part B: Asymmetric online hooks ([0,20) all merged -> 0 online hooks; [20,40) has online hooks)
    const auto dir_b = tmp_root / "lora_split_same_b";
    write_safetensors_dir(dir_b, rank, alpha, {
        {"base_model.model.model.layers.0.mlp.shared_expert.gate_proj.lora_A.weight", {rank, in_dim}, a_l0_sh},
        {"base_model.model.model.layers.0.mlp.shared_expert.gate_proj.lora_B.weight", {out_dim, rank}, b_l0_sh},
        {"base_model.model.model.layers.20.linear_attn.in_proj_qkv.lora_A.weight", {rank, in_dim}, a_l20_qkv},
        {"base_model.model.model.layers.20.linear_attn.in_proj_qkv.lora_B.weight", {out_dim, rank}, b_l20_qkv},
    });
    strata::core::boot_crc_clear_all();
    CHECK_CUDA(cudaMemcpy(d_w0, w0_q8_orig.data(), w0_q8_orig.size(), cudaMemcpyHostToDevice));
    CHECK(strata::kernels::loop_lora_load(dir_b.string(), geo, sum, err), ("split-same B load failed: " + err).c_str());
    CHECK(strata::kernels::loop_lora_prepare_stage(20, 40, nullptr, 0, err), "split-same B prepare [20,40) failed");
    CHECK(strata::kernels::loop_lora_prepare_stage(0, 20, &d0, 1, err), "split-same B prepare [0,20) failed");
    CHECK(!strata::kernels::loop_lora_stage_has_online_hooks(0, 20), "[0,20) has 0 online hooks after merge");
    CHECK(strata::kernels::loop_lora_stage_has_online_hooks(20, 40), "[20,40) must still report online hooks");

    strata::kernels::loop_adapter_free();
    strata::core::boot_crc_clear_all();
    CHECK_CUDA(cudaStreamDestroy(stream));
    CHECK_CUDA(cudaFree(d_x));
    CHECK_CUDA(cudaFree(d_y));
    CHECK_CUDA(cudaFree(d_w0));
    CHECK_CUDA(cudaFree(d_w20));
    std::printf("  [20,40) then [0,20) union PASS (worst_nmse=%.3e, 0 wipes, per-stage online_hooks exact)\n", worst_nmse);
    std::printf("  [PASS TEST 4]\n");
}

void test_fast_r8_and_r16_online_bf16(const std::filesystem::path& tmp_root) {
    std::printf("[TEST 5] Fast r=8 & r=16 online BF16 (M={1,3,4,7,8,9,13,16,17,33,48,64,65,256,257,273}) + BF16 act + Pairs + Graphs...\n");
    std::mt19937 rng(9001);
    const int in_dim = 512;
    const int out_qkv = 1024;
    const int out_z = 512;
    const int out_odd = 197;
    const int x_ld = in_dim + 16;
    const int y_qkv_ld = out_qkv + 8;
    const int y_z_ld = out_z + 8;
    const int y_odd_ld = out_odd + 11;
    const int M_list[] = {1, 3, 4, 7, 8, 9, 13, 16, 17, 33, 48, 64, 65, 256, 257, 273};
    const int max_m = 273;

    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreate(&stream));

    float *d_x = nullptr, *d_yqkv = nullptr, *d_yz = nullptr, *d_yodd = nullptr;
    uint16_t *d_xf16 = nullptr, *d_xbf16 = nullptr;
    CHECK_CUDA(cudaMalloc(&d_x, (size_t) max_m * x_ld * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_xf16, (size_t) max_m * x_ld * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&d_xbf16, (size_t) max_m * x_ld * sizeof(uint16_t)));
    CHECK_CUDA(cudaMalloc(&d_yqkv, (size_t) max_m * y_qkv_ld * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_yz, (size_t) max_m * y_z_ld * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_yodd, (size_t) max_m * y_odd_ld * sizeof(float)));

    for (int rank : {8, 16}) {
        const float alpha = (float) (2 * rank);
        const float eff_scale = 2.0f;
        const auto a_qkv = rand_vec((size_t) rank * in_dim, rng, 0.08f);
        const auto b_qkv = rand_vec((size_t) out_qkv * rank, rng, 0.08f);
        const auto a_z   = rand_vec((size_t) rank * in_dim, rng, 0.08f);
        const auto b_z   = rand_vec((size_t) out_z * rank, rng, 0.08f);
        const auto a_out = rand_vec((size_t) rank * in_dim, rng, 0.08f);
        const auto b_out = rand_vec((size_t) out_odd * rank, rng, 0.08f);

        const auto dir = tmp_root / ("lora_fast_r" + std::to_string(rank));
        write_safetensors_dir(dir, rank, alpha, {
            {"base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_A.weight", {rank, in_dim}, a_qkv},
            {"base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_B.weight", {out_qkv, rank}, b_qkv},
            {"base_model.model.model.layers.0.linear_attn.in_proj_z.lora_A.weight",   {rank, in_dim}, a_z},
            {"base_model.model.model.layers.0.linear_attn.in_proj_z.lora_B.weight",   {out_z, rank}, b_z},
            {"base_model.model.model.layers.0.linear_attn.out_proj.lora_A.weight",    {rank, in_dim}, a_out},
            {"base_model.model.model.layers.0.linear_attn.out_proj.lora_B.weight",    {out_odd, rank}, b_out},
        });

        setenv("STRATA_LORA_STATIC_MERGE_Q8", "0", 1);
        setenv("STRATA_LORA_FAST_BF16", "1", 1);
        strata::kernels::LoraGeometrySpec geo;
        geo.n_layers = 2; geo.n_embd = in_dim; geo.hc = 4; geo.validate_geometry = false;
        std::string sum, err;
        CHECK(strata::kernels::loop_lora_load(dir.string(), geo, sum, err), ("r8/r16 load failed: " + err).c_str());
        CHECK(strata::kernels::loop_lora_prepare_stage(0, 1, nullptr, 0, err), ("r8/r16 prepare failed: " + err).c_str());

        double w_f32 = 0.0, w_f16 = 0.0, w_bf16 = 0.0, w_pair = 0.0, w_pair_f16 = 0.0, w_split = 0.0;
        for (int M : M_list) {
            const auto h_x = rand_vec((size_t) M * x_ld, rng, 1.0f);
            std::vector<uint16_t> h_xf16(h_x.size()), h_xbf16(h_x.size());
            std::vector<float> h_xf16_f32(h_x.size()), h_xbf16_f32(h_x.size());
            for (size_t i = 0; i < h_x.size(); ++i) {
                h_xf16[i] = strata::kernels::f16_from_f32(h_x[i]);
                h_xf16_f32[i] = strata::kernels::f32_from_f16(h_xf16[i]);
                h_xbf16[i] = strata::kernels::bf16_from_f32(h_x[i]);
                h_xbf16_f32[i] = strata::kernels::f32_from_bf16(h_xbf16[i]);
            }
            const auto y0_qkv = rand_vec((size_t) M * y_qkv_ld, rng, 0.5f);
            const auto y0_z   = rand_vec((size_t) M * y_z_ld, rng, 0.5f);
            const auto y0_odd = rand_vec((size_t) M * y_odd_ld, rng, 0.5f);

            CHECK_CUDA(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_xf16, h_xf16.data(), h_xf16.size() * 2, cudaMemcpyHostToDevice, stream));
            CHECK_CUDA(cudaMemcpyAsync(d_xbf16, h_xbf16.data(), h_xbf16.size() * 2, cudaMemcpyHostToDevice, stream));

            // 5A: F32 single hook (kGdnQkv)
            {
                CHECK_CUDA(cudaMemcpyAsync(d_yqkv, y0_qkv.data(), y0_qkv.size() * 4, cudaMemcpyHostToDevice, stream));
                strata::kernels::loop_lora_add(d_x, x_ld, d_yqkv, y_qkv_ld, 0, 0, strata::kernels::LoopTarget::kGdnQkv, M, stream);
                std::vector<float> got(y0_qkv.size());
                CHECK_CUDA(cudaMemcpyAsync(got.data(), d_yqkv, got.size() * 4, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));
                auto ref = y0_qkv;
                cpu_lora_ref(h_x, x_ld, a_qkv, b_qkv, eff_scale, ref, y_qkv_ld, M, in_dim, out_qkv, rank);
                const auto es = compare_vecs(ref, got, M, out_qkv, y_qkv_ld);
                w_f32 = std::max(w_f32, es.nmse);
                CHECK(es.nmse < 5e-5, ("r" + std::to_string(rank) + " f32 failed at M=" + std::to_string(M)).c_str());
            }
            // 5B: F16 single hook (kGdnOut odd out_dim=197)
            {
                CHECK_CUDA(cudaMemcpyAsync(d_yodd, y0_odd.data(), y0_odd.size() * 4, cudaMemcpyHostToDevice, stream));
                strata::kernels::loop_lora_add_f16(d_xf16, x_ld, d_yodd, y_odd_ld, 0, 0, strata::kernels::LoopTarget::kGdnOut, M, stream);
                std::vector<float> got(y0_odd.size());
                CHECK_CUDA(cudaMemcpyAsync(got.data(), d_yodd, got.size() * 4, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));
                auto ref = y0_odd;
                cpu_lora_ref(h_xf16_f32, x_ld, a_out, b_out, eff_scale, ref, y_odd_ld, M, in_dim, out_odd, rank);
                const auto es = compare_vecs(ref, got, M, out_odd, y_odd_ld);
                w_f16 = std::max(w_f16, es.nmse);
                CHECK(es.nmse < 5e-5, ("r" + std::to_string(rank) + " f16 failed at M=" + std::to_string(M)).c_str());
            }
            // 5C: BF16 single hook (loop_lora_add_bf16, kGdnOut odd out_dim=197)
            {
                CHECK_CUDA(cudaMemcpyAsync(d_yodd, y0_odd.data(), y0_odd.size() * 4, cudaMemcpyHostToDevice, stream));
                strata::kernels::loop_lora_add_bf16(d_xbf16, x_ld, d_yodd, y_odd_ld, 0, 0, strata::kernels::LoopTarget::kGdnOut, M, stream);
                std::vector<float> got(y0_odd.size());
                CHECK_CUDA(cudaMemcpyAsync(got.data(), d_yodd, got.size() * 4, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));
                auto ref = y0_odd;
                cpu_lora_ref(h_xbf16_f32, x_ld, a_out, b_out, eff_scale, ref, y_odd_ld, M, in_dim, out_odd, rank);
                const auto es = compare_vecs(ref, got, M, out_odd, y_odd_ld);
                w_bf16 = std::max(w_bf16, es.nmse);
                CHECK(es.nmse < 5e-5, ("r" + std::to_string(rank) + " bf16 failed at M=" + std::to_string(M)).c_str());
            }
            // 5D: Fused pair F32 (kGdnQkv + kGdnZ)
            {
                CHECK_CUDA(cudaMemcpyAsync(d_yqkv, y0_qkv.data(), y0_qkv.size() * 4, cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_yz,   y0_z.data(),   y0_z.size() * 4,   cudaMemcpyHostToDevice, stream));
                strata::kernels::loop_lora_add_pair(d_x, x_ld, d_yqkv, y_qkv_ld, d_yz, y_z_ld, 0, 0,
                                                    strata::kernels::LoopTarget::kGdnQkv,
                                                    strata::kernels::LoopTarget::kGdnZ, M, stream);
                std::vector<float> g0(y0_qkv.size()), g1(y0_z.size());
                CHECK_CUDA(cudaMemcpyAsync(g0.data(), d_yqkv, g0.size() * 4, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaMemcpyAsync(g1.data(), d_yz,   g1.size() * 4, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));
                auto r0 = y0_qkv, r1 = y0_z;
                cpu_lora_ref(h_x, x_ld, a_qkv, b_qkv, eff_scale, r0, y_qkv_ld, M, in_dim, out_qkv, rank);
                cpu_lora_ref(h_x, x_ld, a_z,   b_z,   eff_scale, r1, y_z_ld,   M, in_dim, out_z,   rank);
                const auto e0 = compare_vecs(r0, g0, M, out_qkv, y_qkv_ld);
                const auto e1 = compare_vecs(r1, g1, M, out_z,   y_z_ld);
                w_pair = std::max(w_pair, std::max(e0.nmse, e1.nmse));
                CHECK(e0.nmse < 5e-5 && e1.nmse < 5e-5, ("r" + std::to_string(rank) + " pair failed at M=" + std::to_string(M)).c_str());
            }
            // 5E: Fused pair F16 (kGdnQkv + kGdnZ)
            {
                CHECK_CUDA(cudaMemcpyAsync(d_yqkv, y0_qkv.data(), y0_qkv.size() * 4, cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_yz,   y0_z.data(),   y0_z.size() * 4,   cudaMemcpyHostToDevice, stream));
                strata::kernels::loop_lora_add_pair_f16(d_xf16, x_ld, d_yqkv, y_qkv_ld, d_yz, y_z_ld, 0, 0,
                                                        strata::kernels::LoopTarget::kGdnQkv,
                                                        strata::kernels::LoopTarget::kGdnZ, M, stream);
                std::vector<float> g0(y0_qkv.size()), g1(y0_z.size());
                CHECK_CUDA(cudaMemcpyAsync(g0.data(), d_yqkv, g0.size() * 4, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaMemcpyAsync(g1.data(), d_yz,   g1.size() * 4, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));
                auto r0 = y0_qkv, r1 = y0_z;
                cpu_lora_ref(h_xf16_f32, x_ld, a_qkv, b_qkv, eff_scale, r0, y_qkv_ld, M, in_dim, out_qkv, rank);
                cpu_lora_ref(h_xf16_f32, x_ld, a_z,   b_z,   eff_scale, r1, y_z_ld,   M, in_dim, out_z,   rank);
                const auto e0 = compare_vecs(r0, g0, M, out_qkv, y_qkv_ld);
                const auto e1 = compare_vecs(r1, g1, M, out_z,   y_z_ld);
                w_pair_f16 = std::max(w_pair_f16, std::max(e0.nmse, e1.nmse));
                CHECK(e0.nmse < 5e-5 && e1.nmse < 5e-5, ("r" + std::to_string(rank) + " pair_f16 failed at M=" + std::to_string(M)).c_str());
            }
            // 5F: Split-deferred pair (M <= 256)
            if (M <= 256) {
                CHECK_CUDA(cudaMemcpyAsync(d_yqkv, y0_qkv.data(), y0_qkv.size() * 4, cudaMemcpyHostToDevice, stream));
                CHECK_CUDA(cudaMemcpyAsync(d_yz,   y0_z.data(),   y0_z.size() * 4,   cudaMemcpyHostToDevice, stream));
                CHECK(strata::kernels::loop_lora_a_pair_precompute(
                    d_x, x_ld, 0, 0, strata::kernels::LoopTarget::kGdnQkv, strata::kernels::LoopTarget::kGdnZ, M, stream),
                    "r8/r16 precompute failed");
                strata::kernels::loop_lora_b_from_tmp(d_yqkv, y_qkv_ld, 0, 0, strata::kernels::LoopTarget::kGdnQkv, 0, M, stream);
                strata::kernels::loop_lora_b_from_tmp(d_yz,   y_z_ld,   0, 0, strata::kernels::LoopTarget::kGdnZ,   1, M, stream);
                std::vector<float> g0(y0_qkv.size()), g1(y0_z.size());
                CHECK_CUDA(cudaMemcpyAsync(g0.data(), d_yqkv, g0.size() * 4, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaMemcpyAsync(g1.data(), d_yz,   g1.size() * 4, cudaMemcpyDeviceToHost, stream));
                CHECK_CUDA(cudaStreamSynchronize(stream));
                auto r0 = y0_qkv, r1 = y0_z;
                cpu_lora_ref(h_x, x_ld, a_qkv, b_qkv, eff_scale, r0, y_qkv_ld, M, in_dim, out_qkv, rank);
                cpu_lora_ref(h_x, x_ld, a_z,   b_z,   eff_scale, r1, y_z_ld,   M, in_dim, out_z,   rank);
                const auto e0 = compare_vecs(r0, g0, M, out_qkv, y_qkv_ld);
                const auto e1 = compare_vecs(r1, g1, M, out_z,   y_z_ld);
                w_split = std::max(w_split, std::max(e0.nmse, e1.nmse));
                CHECK(e0.nmse < 5e-5 && e1.nmse < 5e-5, ("r" + std::to_string(rank) + " split failed at M=" + std::to_string(M)).c_str());
            }
        }

        // 5G: CUDA Graph capture + replay across M={1, 4, 8, 16, 65}
        for (int M : {1, 4, 8, 16, 65}) {
            const auto h_x = rand_vec((size_t) M * x_ld, rng, 1.0f);
            const auto y0_qkv = rand_vec((size_t) M * y_qkv_ld, rng, 0.5f);
            const auto y0_z   = rand_vec((size_t) M * y_z_ld, rng, 0.5f);
            CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_yqkv, y0_qkv.data(), y0_qkv.size() * 4, cudaMemcpyHostToDevice));
            CHECK_CUDA(cudaMemcpy(d_yz,   y0_z.data(),   y0_z.size() * 4,   cudaMemcpyHostToDevice));

            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            strata::kernels::loop_lora_add_pair(d_x, x_ld, d_yqkv, y_qkv_ld, d_yz, y_z_ld, 0, 0,
                                                strata::kernels::LoopTarget::kGdnQkv,
                                                strata::kernels::LoopTarget::kGdnZ, M, stream);
            CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
            CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            CHECK_CUDA(cudaGraphLaunch(exec, stream));
            CHECK_CUDA(cudaStreamSynchronize(stream));
            CHECK_CUDA(cudaGraphExecDestroy(exec));
            CHECK_CUDA(cudaGraphDestroy(graph));

            std::vector<float> g0(y0_qkv.size()), g1(y0_z.size());
            CHECK_CUDA(cudaMemcpy(g0.data(), d_yqkv, g0.size() * 4, cudaMemcpyDeviceToHost));
            CHECK_CUDA(cudaMemcpy(g1.data(), d_yz,   g1.size() * 4, cudaMemcpyDeviceToHost));
            auto r0 = y0_qkv, r1 = y0_z;
            cpu_lora_ref(h_x, x_ld, a_qkv, b_qkv, eff_scale, r0, y_qkv_ld, M, in_dim, out_qkv, rank);
            cpu_lora_ref(h_x, x_ld, a_z,   b_z,   eff_scale, r1, y_z_ld,   M, in_dim, out_z,   rank);
            const auto e0 = compare_vecs(r0, g0, M, out_qkv, y_qkv_ld);
            const auto e1 = compare_vecs(r1, g1, M, out_z,   y_z_ld);
            CHECK(e0.nmse < 5e-5 && e1.nmse < 5e-5, ("r" + std::to_string(rank) + " graph failed at M=" + std::to_string(M)).c_str());
        }

        std::printf("  r=%-2d worst NMSE (16 shapes): f32=%.3e f16=%.3e bf16=%.3e pair=%.3e pair_f16=%.3e split=%.3e (Graphs PASS)\n",
                    rank, w_f32, w_f16, w_bf16, w_pair, w_pair_f16, w_split);
        strata::kernels::loop_adapter_free();
    }

    CHECK_CUDA(cudaFree(d_x));
    CHECK_CUDA(cudaFree(d_xf16));
    CHECK_CUDA(cudaFree(d_xbf16));
    CHECK_CUDA(cudaFree(d_yqkv));
    CHECK_CUDA(cudaFree(d_yz));
    CHECK_CUDA(cudaFree(d_yodd));
    CHECK_CUDA(cudaStreamDestroy(stream));
    std::printf("  [PASS TEST 5]\n");
}

void pack_k4_scales_gpu(const uint8_t sc[8], const uint8_t m[8], uint8_t out[12]) {
    std::memset(out, 0, 12);
    for (int j = 0; j < 4; ++j) {
        out[j] = (uint8_t) ((sc[j] & 63u) | (((sc[j + 4] >> 4) & 3u) << 6));
        out[j + 4] = (uint8_t) ((m[j] & 63u) | (((m[j + 4] >> 4) & 3u) << 6));
        out[j + 8] = (uint8_t) ((sc[j + 4] & 15u) | ((m[j + 4] & 15u) << 4));
    }
}

std::vector<uint8_t> synth_quant_blocks(int ggml_type, int in_dim, int out_dim, std::mt19937& rng) {
    int be = 0, bb = 0;
    CHECK(strata::core::lora_promote_type_geometry(ggml_type, be, bb), "invalid promote type geometry");
    CHECK((in_dim % be) == 0, "in_dim multiple of block elems");
    const size_t nblk = (size_t) out_dim * (size_t) (in_dim / be);
    std::vector<uint8_t> buf(nblk * (size_t) bb, 0u);
    std::uniform_int_distribution<int> d_sc4(10, 50);
    std::uniform_int_distribution<int> d_nib(0, 15);
    std::uniform_int_distribution<int> d_bit(0, 1);
    std::uniform_int_distribution<int> d_q6(0, 63);
    std::uniform_int_distribution<int> d_sc6(8, 36);
    std::uniform_int_distribution<int> d_iqs(12, 52);

    for (size_t b = 0; b < nblk; ++b) {
        uint8_t* p = buf.data() + b * (size_t) bb;
        if (ggml_type == 12) {
            const uint16_t dh = strata::kernels::f16_from_f32(0.0045f);
            const uint16_t dmh = strata::kernels::f16_from_f32(0.0040f);
            std::memcpy(p, &dh, 2);
            std::memcpy(p + 2, &dmh, 2);
            uint8_t sc[8], m[8];
            for (int j = 0; j < 8; ++j) { sc[j] = (uint8_t) d_sc4(rng); m[j] = (uint8_t) d_sc4(rng); }
            pack_k4_scales_gpu(sc, m, p + 4);
            for (int i = 0; i < 128; ++i) p[16 + i] = (uint8_t) (d_nib(rng) | (d_nib(rng) << 4));
        } else if (ggml_type == 13) {
            const uint16_t dh = strata::kernels::f16_from_f32(0.0024f);
            const uint16_t dmh = strata::kernels::f16_from_f32(0.0040f);
            std::memcpy(p, &dh, 2);
            std::memcpy(p + 2, &dmh, 2);
            uint8_t sc[8], m[8];
            for (int j = 0; j < 8; ++j) { sc[j] = (uint8_t) d_sc4(rng); m[j] = (uint8_t) d_sc4(rng); }
            pack_k4_scales_gpu(sc, m, p + 4);
            for (int l = 0; l < 32; ++l) {
                uint8_t hb = 0;
                for (int bit = 0; bit < 8; ++bit) hb |= (uint8_t) (d_bit(rng) << bit);
                p[16 + l] = hb;
            }
            for (int i = 0; i < 128; ++i) p[48 + i] = (uint8_t) (d_nib(rng) | (d_nib(rng) << 4));
        } else if (ggml_type == 14) {
            uint8_t* ql = p;
            uint8_t* qh = p + 128;
            int8_t* sc = reinterpret_cast<int8_t*>(p + 192);
            const uint16_t dh = strata::kernels::f16_from_f32(0.00055f);
            std::memcpy(p + 208, &dh, 2);
            for (int i = 0; i < 16; ++i) {
                const int mag = d_sc6(rng);
                sc[i] = (int8_t) (d_bit(rng) ? mag : -mag);
            }
            for (int n = 0; n < 2; ++n) {
                for (int l = 0; l < 32; ++l) {
                    const int q0 = d_q6(rng), q1 = d_q6(rng), q2 = d_q6(rng), q3 = d_q6(rng);
                    ql[64 * n + l] = (uint8_t) ((q0 & 15) | ((q2 & 15) << 4));
                    ql[64 * n + 32 + l] = (uint8_t) ((q1 & 15) | ((q3 & 15) << 4));
                    qh[32 * n + l] = (uint8_t) (((q0 >> 4) & 3) | (((q1 >> 4) & 3) << 2) |
                                                (((q2 >> 4) & 3) << 4) | (((q3 >> 4) & 3) << 6));
                }
            }
        } else if (ggml_type == 23) {
            const uint16_t dh = strata::kernels::f16_from_f32(0.00025f);
            std::memcpy(p, &dh, 2);
            uint16_t sh = 0;
            uint8_t sl[4] = {0, 0, 0, 0};
            for (int ib = 0; ib < 8; ++ib) {
                int ls = d_iqs(rng);
                if (ls == 32) ls = 33;
                sl[ib >> 1] |= (uint8_t) ((ls & 15) << (4 * (ib & 1)));
                sh |= (uint16_t) (((ls >> 4) & 3) << (2 * ib));
            }
            std::memcpy(p + 2, &sh, 2);
            std::memcpy(p + 4, sl, 4);
            for (int i = 0; i < 128; ++i) p[8 + i] = (uint8_t) (d_nib(rng) | (d_nib(rng) << 4));
        }
    }
    return buf;
}

void run_native_quantize_q8_1_sliced(const float* d_x, void* d_xq, int n_in, int T, cudaStream_t stream) {
    // Slice <= 8 columns per launch so both WT8 (MAX_NCOLS=8) and WT16 builds accept T=16 (0-ULP identical).
    const size_t xq_col_bytes = strata::kernels::native_q8_1_bytes(n_in, 1);
    for (int t0 = 0; t0 < T; t0 += 8) {
        const int nc = std::min(8, T - t0);
        const float* x_off = d_x + (size_t) t0 * (size_t) n_in;
        auto* xq_off = static_cast<uint8_t*>(d_xq) + (size_t) t0 * xq_col_bytes;
        strata::kernels::native_quantize_q8_1(x_off, xq_off, n_in, nc, stream);
    }
}

void run_native_mmvq_sliced(int ggml_type, const void* d_w, const void* d_xq, float* d_y,
                            int n_in, int n_out, int T, cudaStream_t stream) {
    // Avoid native_q8_1_bytes(n_in, 0) (validate_shape requires ncols >= 1) and keep nc <= 8 for WT8/WT16 safety.
    const size_t xq_col_bytes = strata::kernels::native_q8_1_bytes(n_in, 1);
    for (int t0 = 0; t0 < T; t0 += 8) {
        const int nc = std::min(8, T - t0);
        const auto* xq_off = static_cast<const uint8_t*>(d_xq) + (size_t) t0 * xq_col_bytes;
        float* y_off = d_y + (size_t) t0 * (size_t) n_out;
        switch (ggml_type) {
        case 8:  strata::kernels::native_q8_0_mmvq(d_w, xq_off, y_off, n_in, n_out, nc, stream); break;
        case 12: strata::kernels::native_q4_k_mmvq(d_w, xq_off, y_off, n_in, n_out, nc, stream); break;
        case 13: strata::kernels::native_q5_k_mmvq(d_w, xq_off, y_off, n_in, n_out, nc, stream); break;
        case 14: strata::kernels::native_q6_k_mmvq(d_w, xq_off, y_off, n_in, n_out, nc, stream); break;
        case 23: strata::kernels::native_iq4_xs_mmvq(d_w, xq_off, y_off, n_in, n_out, nc, stream); break;
        default: CHECK(false, "unsupported mmvq type in Test 6");
        }
    }
}

void test_static_merge_promote_q8_parity(const std::filesystem::path& tmp_root) {
    std::printf("[TEST 6] Static Q8_0 Promotion + LoRA Merge (IQ4_XS/Q4_K/Q5_K/Q6_K, T=1,8,16 + 5x Graph Replay)...\n");
    std::mt19937 rng(20261221 + 6);
    int cur_dev = 0;
    CHECK_CUDA(cudaGetDevice(&cur_dev));
    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreate(&stream));

    struct CaseSpec {
        const char* label;
        int ggml_type;
        int in_dim;
        int out_dim;
        strata::kernels::LoopTarget target;
        const char* peft_prefix;
    };
    const CaseSpec cases[] = {
        {"IQ4_XS_qkv", 23, 2048, 8192, strata::kernels::LoopTarget::kGdnQkv,
         "base_model.model.model.layers.0.linear_attn.in_proj_qkv"},
        {"Q4_K_gate",  12, 2048, 4096, strata::kernels::LoopTarget::kGdnZ,
         "base_model.model.model.layers.0.linear_attn.in_proj_z"},
        {"Q5_K_out",   13, 4096, 2048, strata::kernels::LoopTarget::kGdnOut,
         "base_model.model.model.layers.0.linear_attn.out_proj"},
        {"Q6_K_qsa_o", 14, 4096, 2048, strata::kernels::LoopTarget::kQsaO,
         "base_model.model.model.layers.0.self_attn.o_proj"},
    };
    const int rank = 8;
    const float alpha = 16.0f;  // eff_scale = 2.0f
    const int T_list[] = {1, 8, 16};

    std::vector<TensorSpec> lora_tensors;
    std::vector<std::vector<uint8_t>> h_orig_list(4);
    std::vector<std::vector<float>> a_list(4), b_list(4);
    for (int ci = 0; ci < 4; ++ci) {
        const auto& cs = cases[ci];
        h_orig_list[ci] = synth_quant_blocks(cs.ggml_type, cs.in_dim, cs.out_dim, rng);
        a_list[ci] = rand_vec((size_t) rank * (size_t) cs.in_dim, rng, 0.025f);
        b_list[ci] = rand_vec((size_t) cs.out_dim * (size_t) rank, rng, 0.025f);
        lora_tensors.push_back({std::string(cs.peft_prefix) + ".lora_A.weight", {rank, cs.in_dim}, a_list[ci]});
        lora_tensors.push_back({std::string(cs.peft_prefix) + ".lora_B.weight", {cs.out_dim, rank}, b_list[ci]});
    }
    const auto dir = tmp_root / "lora_promote_q8";
    write_safetensors_dir(dir, rank, alpha, lora_tensors);

    strata::kernels::LoraGeometrySpec geo;
    geo.n_layers = 2;
    geo.n_embd = 2048;
    geo.hc = 4;
    geo.validate_geometry = false;

    // Step 1: Load with STRATA_LORA_STATIC_MERGE_PROMOTE_Q8=1 (implies static Q8 merge & deferred host bundle)
    setenv("STRATA_LORA_STATIC_MERGE_Q8", "0", 1);
    setenv("STRATA_LORA_FAST_BF16", "0", 1);
    setenv("STRATA_LORA_STATIC_MERGE_PROMOTE_Q8", "1", 1);
    CHECK(strata::kernels::loop_lora_static_merge_promote_q8_enabled(), "promote_q8 env must be enabled");
    CHECK(strata::kernels::loop_lora_static_merge_q8_enabled(), "promote_q8 must auto-imply static_merge_q8");

    std::string sum, err;
    CHECK(strata::kernels::loop_lora_load(dir.string(), geo, sum, err), ("promote_q8 load failed: " + err).c_str());

    std::vector<void*> d_orig(4, nullptr), d_q8(4, nullptr);
    std::vector<std::vector<uint8_t>> h_q8_list(4);
    std::vector<strata::kernels::LoraWeightTargetDesc> stage_descs;

    for (int ci = 0; ci < 4; ++ci) {
        const auto& cs = cases[ci];
        const float* a_view = nullptr;
        const float* b_eff_view = nullptr;
        int r_view = 0;
        CHECK(strata::kernels::loop_lora_host_matrix_view(0, cs.target, cs.in_dim, cs.out_dim,
                                                          &a_view, &b_eff_view, &r_view),
              ("host_matrix_view failed for " + std::string(cs.label)).c_str());
        CHECK(a_view != nullptr && b_eff_view != nullptr && r_view == rank, "invalid host_matrix_view outputs");

        h_q8_list[ci] = strata::core::q8_0_merge_quantized_host(
            cs.ggml_type, h_orig_list[ci].data(), cs.in_dim, cs.out_dim, a_view, b_eff_view, r_view);
        CHECK(h_q8_list[ci].size() == (size_t) cs.out_dim * (size_t) (cs.in_dim / 32) * 34u,
              "promoted Q8_0 host buffer size mismatch");

        CHECK_CUDA(cudaMalloc(&d_orig[ci], h_orig_list[ci].size()));
        CHECK_CUDA(cudaMalloc(&d_q8[ci], h_q8_list[ci].size()));
        CHECK_CUDA(cudaMemcpy(d_orig[ci], h_orig_list[ci].data(), h_orig_list[ci].size(), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_q8[ci], h_q8_list[ci].data(), h_q8_list[ci].size(), cudaMemcpyHostToDevice));

        strata::kernels::loop_lora_mark_premerged(cur_dev, 0, cs.target, d_q8[ci]);
        stage_descs.push_back({0, cs.target, d_q8[ci], h_q8_list[ci].size(), nullptr, nullptr, cs.in_dim, cs.out_dim});
    }

    // Step 2: loop_lora_prepare_stage MUST skip all 4 premerged weights (no double-merge!) and drop online_hooks to 0!
    CHECK(strata::kernels::loop_lora_prepare_stage(0, 1, stage_descs.data(), stage_descs.size(), err),
          ("promote_q8 prepare_stage failed: " + err).c_str());
    CHECK(!strata::kernels::loop_lora_stage_has_online_hooks(0, 1), "promote_q8 stage must have 0 online hooks");
    CHECK(!strata::kernels::loop_lora_any_online_hooks(), "promote_q8 must report 0 online hooks globally");
    for (int ci = 0; ci < 4; ++ci) {
        std::vector<uint8_t> after_prep(h_q8_list[ci].size());
        CHECK_CUDA(cudaMemcpy(after_prep.data(), d_q8[ci], after_prep.size(), cudaMemcpyDeviceToHost));
        CHECK(after_prep == h_q8_list[ci], "loop_lora_prepare_stage mutated a premerged Q8_0 matrix (double-merge!)");
    }

    // Verify clear_premerged_device cleans up cleanly before loading legacy online reference!
    strata::kernels::loop_lora_clear_premerged_device(cur_dev);
    strata::kernels::loop_adapter_free();

    // Step 3: Load legacy online LoRA reference (default=0) to compare GPU native_mmvq(orig)+loop_lora_add
    // against GPU native_mmvq(Q8_0) & dense_i8_tc_mmvq(Q8_0) across T={1,8,16} + 5x CUDA Graph replay!
    setenv("STRATA_LORA_STATIC_MERGE_PROMOTE_Q8", "0", 1);
    setenv("STRATA_LORA_STATIC_MERGE_Q8", "0", 1);
    setenv("STRATA_LORA_FAST_BF16", "0", 1);
    CHECK(strata::kernels::loop_lora_load(dir.string(), geo, sum, err), ("promote_q8 online ref load failed: " + err).c_str());

    const int max_in = 4096, max_out = 8192, max_T = 16;
    float *d_x = nullptr, *d_y_ref = nullptr, *d_y_mmvq = nullptr, *d_y_tc = nullptr;
    void* d_xq = nullptr;
    CHECK_CUDA(cudaMalloc(&d_x, (size_t) max_T * (size_t) max_in * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_xq, (size_t) max_T * strata::kernels::native_q8_1_bytes(max_in, 1)));
    CHECK_CUDA(cudaMalloc(&d_y_ref, (size_t) max_T * (size_t) max_out * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_y_mmvq, (size_t) max_T * (size_t) max_out * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_y_tc, (size_t) max_T * (size_t) max_out * sizeof(float)));

    const bool tc_ok = strata::kernels::dense_i8_tc_supported();
    for (int ci = 0; ci < 4; ++ci) {
        const auto& cs = cases[ci];
        double worst_mmvq_nmse = 0.0, worst_mmvq_rel = 0.0;
        double worst_tc_nmse = 0.0, worst_tc_rel = 0.0;
        for (int T : T_list) {
            const auto h_x = rand_vec((size_t) T * (size_t) cs.in_dim, rng, 1.0f);
            CHECK_CUDA(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
            run_native_quantize_q8_1_sliced(d_x, d_xq, cs.in_dim, T, stream);

            // Reference: native_mmvq(orig_type) + online loop_lora_add
            run_native_mmvq_sliced(cs.ggml_type, d_orig[ci], d_xq, d_y_ref, cs.in_dim, cs.out_dim, T, stream);
            strata::kernels::loop_lora_add(d_x, cs.in_dim, d_y_ref, cs.out_dim, 0, 0, cs.target, T, stream);

            // Promoted path A: native_q8_0_mmvq
            run_native_mmvq_sliced(8, d_q8[ci], d_xq, d_y_mmvq, cs.in_dim, cs.out_dim, T, stream);

            // Promoted path B: dense_i8_tc_mmvq(Q8_0) + 5x CUDA Graph capture/replay determinism
            bool launched_tc = false;
            if (tc_ok) {
                launched_tc = strata::kernels::dense_i8_tc_mmvq(8, d_q8[ci], d_xq, d_y_tc, cs.in_dim, cs.out_dim, T, stream);
                CHECK(launched_tc, ("dense_i8_tc_mmvq(Q8_0) failed to launch for " + std::string(cs.label)).c_str());
            }

            std::vector<float> h_ref((size_t) T * (size_t) cs.out_dim);
            std::vector<float> h_mmvq((size_t) T * (size_t) cs.out_dim);
            std::vector<float> h_tc((size_t) T * (size_t) cs.out_dim);
            CHECK_CUDA(cudaMemcpyAsync(h_ref.data(), d_y_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
            CHECK_CUDA(cudaMemcpyAsync(h_mmvq.data(), d_y_mmvq, h_mmvq.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
            if (launched_tc) {
                CHECK_CUDA(cudaMemcpyAsync(h_tc.data(), d_y_tc, h_tc.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
            }
            CHECK_CUDA(cudaStreamSynchronize(stream));

            double max_ref_abs = 0.0;
            for (float v : h_ref) max_ref_abs = std::max(max_ref_abs, (double) std::fabs(v));

            const auto es_m = compare_vecs(h_ref, h_mmvq, T, cs.out_dim, cs.out_dim);
            const double rel_m = es_m.max_abs / std::max(max_ref_abs, 1e-12);
            worst_mmvq_nmse = std::max(worst_mmvq_nmse, es_m.nmse);
            worst_mmvq_rel = std::max(worst_mmvq_rel, rel_m);
            CHECK(es_m.nmse <= 1.0e-4 && rel_m <= 1.5e-2,
                  ("promote_q8 native_mmvq parity failed for " + std::string(cs.label) + " T=" + std::to_string(T)).c_str());

            if (launched_tc) {
                const auto es_t = compare_vecs(h_ref, h_tc, T, cs.out_dim, cs.out_dim);
                const double rel_t = es_t.max_abs / std::max(max_ref_abs, 1e-12);
                worst_tc_nmse = std::max(worst_tc_nmse, es_t.nmse);
                worst_tc_rel = std::max(worst_tc_rel, rel_t);
                CHECK(es_t.nmse <= 1.0e-4 && rel_t <= 1.5e-2,
                      ("promote_q8 dense_i8_tc parity failed for " + std::string(cs.label) + " T=" + std::to_string(T)).c_str());

                // 5x CUDA Graph capture + replay determinism (0-ULP bitwise identical!)
                cudaGraph_t graph = nullptr;
                cudaGraphExec_t exec = nullptr;
                CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
                run_native_quantize_q8_1_sliced(d_x, d_xq, cs.in_dim, T, stream);
                CHECK(strata::kernels::dense_i8_tc_mmvq(8, d_q8[ci], d_xq, d_y_tc, cs.in_dim, cs.out_dim, T, stream),
                      "graph-captured dense_i8_tc_mmvq(Q8_0) failed");
                CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
                CHECK_CUDA(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
                std::vector<float> first_replay;
                for (int rep = 0; rep < 5; ++rep) {
                    CHECK_CUDA(cudaMemsetAsync(d_y_tc, 0, h_tc.size() * sizeof(float), stream));
                    CHECK_CUDA(cudaGraphLaunch(exec, stream));
                    std::vector<float> cur_replay(h_tc.size());
                    CHECK_CUDA(cudaMemcpyAsync(cur_replay.data(), d_y_tc, cur_replay.size() * sizeof(float),
                                               cudaMemcpyDeviceToHost, stream));
                    CHECK_CUDA(cudaStreamSynchronize(stream));
                    if (rep == 0) {
                        first_replay = cur_replay;
                        const auto es_g = compare_vecs(h_ref, first_replay, T, cs.out_dim, cs.out_dim);
                        const double rel_g = es_g.max_abs / std::max(max_ref_abs, 1e-12);
                        CHECK(es_g.nmse <= 1.0e-4 && rel_g <= 1.5e-2, "promote_q8 graph replay parity failed");
                    } else {
                        CHECK(cur_replay == first_replay, "promote_q8 graph replay drifted (>0-ULP nondeterminism!)");
                    }
                }
                CHECK_CUDA(cudaGraphExecDestroy(exec));
                CHECK_CUDA(cudaGraphDestroy(graph));
            }
        }
        std::printf("  %-11s (%dx%d): mmvq NMSE=%.3e rel=%.3e | dense_i8_tc NMSE=%.3e rel=%.3e (5x Graph 0-ULP PASS)\n",
                    cs.label, cs.in_dim, cs.out_dim, worst_mmvq_nmse, worst_mmvq_rel, worst_tc_nmse, worst_tc_rel);
    }

    for (int ci = 0; ci < 4; ++ci) {
        CHECK_CUDA(cudaFree(d_orig[ci]));
        CHECK_CUDA(cudaFree(d_q8[ci]));
    }
    CHECK_CUDA(cudaFree(d_x));
    CHECK_CUDA(cudaFree(d_xq));
    CHECK_CUDA(cudaFree(d_y_ref));
    CHECK_CUDA(cudaFree(d_y_mmvq));
    CHECK_CUDA(cudaFree(d_y_tc));
    CHECK_CUDA(cudaStreamDestroy(stream));
    strata::kernels::loop_adapter_free();
    std::printf("  [PASS TEST 6]\n");
}

int main() {
    // Enable STRATA_BOOT_WEIGHT_CRC before the first boot_weight_crc_enabled() static init
    setenv("STRATA_BOOT_WEIGHT_CRC", "1", 1);

    int dev = 0;
    CHECK_CUDA(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CHECK_CUDA(cudaGetDeviceProperties(&prop, dev));
    std::printf("lora_zero_tax_parity: device=%d (%s, sm_%d%d)\n", dev, prop.name, prop.major, prop.minor);

    const std::filesystem::path tmp_root = "/tmp/lora_zero_tax_parity_tmp";
    std::filesystem::remove_all(tmp_root);
    test_static_merge_q8(tmp_root);
    test_online_bf16_and_legacy(tmp_root);
    test_split_same_two_stages(tmp_root);
    test_fast_r8_and_r16_online_bf16(tmp_root);
    test_static_merge_promote_q8_parity(tmp_root);
    std::filesystem::remove_all(tmp_root);
    std::printf("ALL LORA ZERO-TAX PARITY TESTS PASSED!\n");
    return 0;
}
