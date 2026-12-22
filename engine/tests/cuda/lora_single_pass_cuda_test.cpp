// tests/cuda/lora_single_pass_cuda_test.cpp - GPU numerical parity, CUDA-Graph capture, concurrent sh_cs_ stream
// safety, geometry validation, and defensive bounds test for single-pass `--lora` (`loop_lora_load`, `loop_lora_add`,
// `loop_lora_add_f16`). Exits 77 if no CUDA device is present.
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/loop_adapter.hpp"
#include "strata/agx/core/peft_lora_loader.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace strata::kernels;
using namespace strata::kernels::peft_lora;
namespace fs = std::filesystem;

int g_checks = 0;
int g_failed = 0;

void ck_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void check(bool cond, const char* expr, int line) {
    ++g_checks;
    if (!cond) {
        ++g_failed;
        std::fprintf(stderr, "FAIL lora_single_pass_cuda_test:%d: %s\n", line, expr);
    }
}
#define CHECK(expr) check((expr), #expr, __LINE__)

struct TensorSpec {
    std::string name;
    std::string dtype;  // "F32", "BF16", "F16"
    std::vector<int64_t> shape;
    std::vector<float> values;
};

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

uint16_t f32_to_f16(float f) {
    __half h = __float2half_rn(f);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, 2);
    return bits;
}

void write_safetensors(const fs::path& path, const std::vector<TensorSpec>& tensors) {
    std::vector<uint8_t> data_blob;
    std::ostringstream hdr;
    hdr << "{";
    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto& t = tensors[i];
        const size_t off0 = data_blob.size();
        if (t.dtype == "F32") {
            const size_t nb = t.values.size() * 4;
            data_blob.resize(off0 + nb);
            if (nb > 0) std::memcpy(data_blob.data() + off0, t.values.data(), nb);
        } else if (t.dtype == "BF16") {
            const size_t nb = t.values.size() * 2;
            data_blob.resize(off0 + nb);
            auto* dst = reinterpret_cast<uint16_t*>(data_blob.data() + off0);
            for (size_t j = 0; j < t.values.size(); ++j) dst[j] = f32_to_bf16(t.values[j]);
        } else {
            const size_t nb = t.values.size() * 2;
            data_blob.resize(off0 + nb);
            auto* dst = reinterpret_cast<uint16_t*>(data_blob.data() + off0);
            for (size_t j = 0; j < t.values.size(); ++j) dst[j] = f32_to_f16(t.values[j]);
        }
        const size_t off1 = data_blob.size();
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
    const uint64_t hdr_len = hdr_str.size();
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(&hdr_len), 8);
    f.write(hdr_str.data(), (std::streamsize) hdr_len);
    if (!data_blob.empty()) {
        f.write(reinterpret_cast<const char*>(data_blob.data()), (std::streamsize) data_blob.size());
    }
    f.close();
}

const PeftLoraMatrix* find_matrix(const PeftLoraBundle& b, int64_t layer, LoopTarget tgt) {
    for (const auto& m : b.matrices) {
        if (m.layer == layer && m.target == tgt) return &m;
    }
    return nullptr;
}

float max_abs_diff_strided(const std::vector<float>& a, const std::vector<float>& b, int n_tok, int cols, int ld) {
    float md = 0.0f;
    for (int t = 0; t < n_tok; ++t) {
        for (int c = 0; c < cols; ++c) {
            const size_t idx = (size_t) t * (size_t) ld + (size_t) c;
            md = std::max(md, std::fabs(a[idx] - b[idx]));
        }
    }
    return md;
}

bool check_canary_padding(const std::vector<float>& got, int n_tok, int cols, int ld, float canary) {
    for (int t = 0; t < n_tok; ++t) {
        for (int c = cols; c < ld; ++c) {
            if (got[(size_t) t * (size_t) ld + (size_t) c] != canary) return false;
        }
    }
    return true;
}

std::vector<float> rand_vec(std::mt19937& rng, size_t n, float lo = -0.5f, float hi = 0.5f) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
}

void fill_strided_y(std::vector<float>& y, std::mt19937& rng, int n_tok, int out_dim, int y_ld, float canary) {
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    y.assign((size_t) n_tok * (size_t) y_ld, canary);
    for (int t = 0; t < n_tok; ++t) {
        for (int o = 0; o < out_dim; ++o) {
            y[(size_t) t * (size_t) y_ld + (size_t) o] = dist(rng);
        }
    }
}

void run_f32_case(const PeftLoraMatrix& m, int n_tok, int x_pad, int y_pad, bool use_graph, cudaStream_t stream,
                  std::mt19937& rng, const char* label) {
    constexpr float kCanary = 777.25f;
    const int x_ld = m.in_dim + x_pad;
    const int y_ld = m.out_dim + y_pad;
    std::vector<float> h_x = rand_vec(rng, (size_t) n_tok * (size_t) x_ld);
    std::vector<float> h_y_base;
    fill_strided_y(h_y_base, rng, n_tok, m.out_dim, y_ld, kCanary);
    std::vector<float> h_y_ref = h_y_base;
    apply_lora_delta_host(h_x.data(), x_ld, h_y_ref.data(), y_ld, m, n_tok);

    float* d_x = nullptr;
    float* d_y = nullptr;
    ck_cuda(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "cudaMalloc d_x");
    ck_cuda(cudaMalloc(&d_y, h_y_base.size() * sizeof(float)), "cudaMalloc d_y");
    ck_cuda(cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "H2D x");
    ck_cuda(cudaMemcpyAsync(d_y, h_y_base.data(), h_y_base.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "H2D y");

    if (use_graph) {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        ck_cuda(cudaStreamSynchronize(stream), "pre-capture sync");
        ck_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "begin capture f32");
        loop_lora_add(d_x, x_ld, d_y, y_ld, 0, m.layer, m.target, n_tok, stream);
        ck_cuda(cudaStreamEndCapture(stream, &graph), "end capture f32");
        ck_cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate f32");

        // Replay twice (resetting d_y before each replay) to prove graph replay stability
        for (int rep = 0; rep < 2; ++rep) {
            ck_cuda(cudaMemcpyAsync(d_y, h_y_base.data(), h_y_base.size() * sizeof(float), cudaMemcpyHostToDevice, stream),
                    "H2D y replay");
            ck_cuda(cudaGraphLaunch(exec, stream), "launch f32 graph");
            ck_cuda(cudaStreamSynchronize(stream), "sync f32 graph");
            std::vector<float> h_y_got(h_y_base.size());
            ck_cuda(cudaMemcpy(h_y_got.data(), d_y, h_y_got.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H y graph");
            const float err = max_abs_diff_strided(h_y_got, h_y_ref, n_tok, m.out_dim, y_ld);
            if (!(err < 1e-4f)) {
                std::fprintf(stderr, "FAIL [%s rep=%d] max_abs_err=%g\n", label, rep, err);
            }
            CHECK(err < 1e-4f);
            CHECK(check_canary_padding(h_y_got, n_tok, m.out_dim, y_ld, kCanary));
        }
        ck_cuda(cudaGraphExecDestroy(exec), "destroy exec f32");
        ck_cuda(cudaGraphDestroy(graph), "destroy graph f32");
    } else {
        loop_lora_add(d_x, x_ld, d_y, y_ld, 0, m.layer, m.target, n_tok, stream);
        ck_cuda(cudaStreamSynchronize(stream), "sync f32 eager");
        std::vector<float> h_y_got(h_y_base.size());
        ck_cuda(cudaMemcpy(h_y_got.data(), d_y, h_y_got.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H y eager");
        const float err = max_abs_diff_strided(h_y_got, h_y_ref, n_tok, m.out_dim, y_ld);
        if (!(err < 1e-4f)) {
            std::fprintf(stderr, "FAIL [%s] max_abs_err=%g\n", label, err);
        }
        CHECK(err < 1e-4f);
        CHECK(check_canary_padding(h_y_got, n_tok, m.out_dim, y_ld, kCanary));
    }

    ck_cuda(cudaFree(d_x), "free d_x");
    ck_cuda(cudaFree(d_y), "free d_y");
}

void run_f16_case(const PeftLoraMatrix& m, int n_tok, int x_pad, int y_pad, bool use_graph, cudaStream_t stream,
                  std::mt19937& rng, const char* label) {
    constexpr float kCanary = -333.5f;
    const int x_ld = m.in_dim + x_pad;
    const int y_ld = m.out_dim + y_pad;
    std::vector<float> h_x_f32 = rand_vec(rng, (size_t) n_tok * (size_t) x_ld);
    std::vector<uint16_t> h_x_f16(h_x_f32.size());
    std::vector<float> h_x_q(h_x_f32.size());
    for (size_t i = 0; i < h_x_f32.size(); ++i) {
        h_x_f16[i] = f32_to_f16(h_x_f32[i]);
        h_x_q[i] = f32_from_f16(h_x_f16[i]);
    }
    std::vector<float> h_y_base;
    fill_strided_y(h_y_base, rng, n_tok, m.out_dim, y_ld, kCanary);
    std::vector<float> h_y_ref_q = h_y_base;
    std::vector<float> h_y_ref_f32 = h_y_base;
    apply_lora_delta_host(h_x_q.data(), x_ld, h_y_ref_q.data(), y_ld, m, n_tok);
    apply_lora_delta_host(h_x_f32.data(), x_ld, h_y_ref_f32.data(), y_ld, m, n_tok);

    uint16_t* d_x = nullptr;
    float* d_y = nullptr;
    ck_cuda(cudaMalloc(&d_x, h_x_f16.size() * sizeof(uint16_t)), "cudaMalloc d_x_f16");
    ck_cuda(cudaMalloc(&d_y, h_y_base.size() * sizeof(float)), "cudaMalloc d_y_f16");
    ck_cuda(cudaMemcpyAsync(d_x, h_x_f16.data(), h_x_f16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, stream), "H2D x_f16");
    ck_cuda(cudaMemcpyAsync(d_y, h_y_base.data(), h_y_base.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "H2D y_f16");

    if (use_graph) {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        ck_cuda(cudaStreamSynchronize(stream), "pre-capture sync f16");
        ck_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "begin capture f16");
        loop_lora_add_f16(d_x, x_ld, d_y, y_ld, 0, m.layer, m.target, n_tok, stream);
        ck_cuda(cudaStreamEndCapture(stream, &graph), "end capture f16");
        ck_cuda(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate f16");

        for (int rep = 0; rep < 2; ++rep) {
            ck_cuda(cudaMemcpyAsync(d_y, h_y_base.data(), h_y_base.size() * sizeof(float), cudaMemcpyHostToDevice, stream),
                    "H2D y_f16 replay");
            ck_cuda(cudaGraphLaunch(exec, stream), "launch f16 graph");
            ck_cuda(cudaStreamSynchronize(stream), "sync f16 graph");
            std::vector<float> h_y_got(h_y_base.size());
            ck_cuda(cudaMemcpy(h_y_got.data(), d_y, h_y_got.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H y_f16 graph");
            const float err_q = max_abs_diff_strided(h_y_got, h_y_ref_q, n_tok, m.out_dim, y_ld);
            const float err_f32 = max_abs_diff_strided(h_y_got, h_y_ref_f32, n_tok, m.out_dim, y_ld);
            if (!(err_q < 1e-4f && err_f32 < 2e-3f)) {
                std::fprintf(stderr, "FAIL [%s rep=%d] err_q=%g err_f32=%g\n", label, rep, err_q, err_f32);
            }
            CHECK(err_q < 1e-4f);
            CHECK(err_f32 < 2e-3f);
            CHECK(check_canary_padding(h_y_got, n_tok, m.out_dim, y_ld, kCanary));
        }
        ck_cuda(cudaGraphExecDestroy(exec), "destroy exec f16");
        ck_cuda(cudaGraphDestroy(graph), "destroy graph f16");
    } else {
        loop_lora_add_f16(d_x, x_ld, d_y, y_ld, 0, m.layer, m.target, n_tok, stream);
        ck_cuda(cudaStreamSynchronize(stream), "sync f16 eager");
        std::vector<float> h_y_got(h_y_base.size());
        ck_cuda(cudaMemcpy(h_y_got.data(), d_y, h_y_got.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H y_f16 eager");
        const float err_q = max_abs_diff_strided(h_y_got, h_y_ref_q, n_tok, m.out_dim, y_ld);
        const float err_f32 = max_abs_diff_strided(h_y_got, h_y_ref_f32, n_tok, m.out_dim, y_ld);
        if (!(err_q < 1e-4f && err_f32 < 2e-3f)) {
            std::fprintf(stderr, "FAIL [%s] err_q=%g err_f32=%g\n", label, err_q, err_f32);
        }
        CHECK(err_q < 1e-4f);
        CHECK(err_f32 < 2e-3f);
        CHECK(check_canary_padding(h_y_got, n_tok, m.out_dim, y_ld, kCanary));
    }

    ck_cuda(cudaFree(d_x), "free d_x_f16");
    ck_cuda(cudaFree(d_y), "free d_y_f16");
}

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::printf("lora_single_pass_cuda_test: no CUDA device, skipping (77)\n");
        return 77;
    }
    ck_cuda(cudaSetDevice(0), "cudaSetDevice(0)");

    std::mt19937 rng(20261217u);
    const fs::path tmp_root = fs::temp_directory_path() / "strata_lora_cuda_parity_test";
    std::error_code ec;
    fs::remove_all(tmp_root, ec);
    fs::create_directories(tmp_root, ec);

    // Build synthetic PEFT LoRA adapter covering GDN, QSA, MoE router gate, and Shared Expert targets.
    {
        std::ofstream cfg(tmp_root / "adapter_config.json");
        cfg << R"({"r": 8, "lora_alpha": 16.0, "use_rslora": false})";
    }
    write_safetensors(tmp_root / "adapter_model.safetensors", {
        {"model.layers.0.linear_attn.in_proj_qkv.lora_A.weight", "F32", {8, 64}, rand_vec(rng, 8 * 64)},
        {"model.layers.0.linear_attn.in_proj_qkv.lora_B.weight", "F32", {96, 8}, rand_vec(rng, 96 * 8)},
        {"model.layers.0.linear_attn.out_proj.lora_A.weight", "F16", {12, 96}, rand_vec(rng, 12 * 96)},
        {"model.layers.0.linear_attn.out_proj.lora_B.weight", "F16", {64, 12}, rand_vec(rng, 64 * 12)},
        {"model.layers.0.mlp.gate.lora_A.weight", "BF16", {8, 64}, rand_vec(rng, 8 * 64)},
        {"model.layers.0.mlp.gate.lora_B.weight", "BF16", {32, 8}, rand_vec(rng, 32 * 8)},
        {"model.layers.0.mlp.shared_expert.gate_proj.lora_A.weight", "F32", {8, 64}, rand_vec(rng, 8 * 64)},
        {"model.layers.0.mlp.shared_expert.gate_proj.lora_B.weight", "F32", {48, 8}, rand_vec(rng, 48 * 8)},
        {"model.layers.0.mlp.shared_expert.down_proj.lora_A.weight", "F32", {8, 48}, rand_vec(rng, 8 * 48)},
        {"model.layers.0.mlp.shared_expert.down_proj.lora_B.weight", "F32", {64, 8}, rand_vec(rng, 64 * 8)},
        {"model.layers.3.self_attn.q_proj.lora_A.weight", "F32", {16, 64}, rand_vec(rng, 16 * 64)},
        {"model.layers.3.self_attn.q_proj.lora_B.weight", "F32", {128, 16}, rand_vec(rng, 128 * 16)},
    });

    LoraGeometrySpec geo;
    geo.n_layers = 4;
    geo.n_embd = 64;
    geo.hc = 4;
    geo.qsa_interval = 4;
    geo.validate_geometry = true;
    geo.is_qsa = {0, 0, 0, 1};
    geo.expected_in[(int) LoopTarget::kGdnQkv] = 64;  geo.expected_out[(int) LoopTarget::kGdnQkv] = 96;
    geo.expected_in[(int) LoopTarget::kGdnZ]   = 64;  geo.expected_out[(int) LoopTarget::kGdnZ]   = 96;
    geo.expected_in[(int) LoopTarget::kGdnA]   = 64;  geo.expected_out[(int) LoopTarget::kGdnA]   = 8;
    geo.expected_in[(int) LoopTarget::kGdnB]   = 64;  geo.expected_out[(int) LoopTarget::kGdnB]   = 8;
    geo.expected_in[(int) LoopTarget::kGdnOut] = 96;  geo.expected_out[(int) LoopTarget::kGdnOut] = 64;
    geo.expected_in[(int) LoopTarget::kQsaQ]   = 64;  geo.expected_out[(int) LoopTarget::kQsaQ]   = 128;
    geo.expected_in[(int) LoopTarget::kQsaK]   = 64;  geo.expected_out[(int) LoopTarget::kQsaK]   = 32;
    geo.expected_in[(int) LoopTarget::kQsaV]   = 64;  geo.expected_out[(int) LoopTarget::kQsaV]   = 32;
    geo.expected_in[(int) LoopTarget::kQsaO]   = 64;  geo.expected_out[(int) LoopTarget::kQsaO]   = 64;
    geo.expected_in[(int) LoopTarget::kMoeGate] = 64; geo.expected_out[(int) LoopTarget::kMoeGate] = 32;
    geo.expected_in[(int) LoopTarget::kShGate] = 64;  geo.expected_out[(int) LoopTarget::kShGate] = 48;
    geo.expected_in[(int) LoopTarget::kShUp]   = 64;  geo.expected_out[(int) LoopTarget::kShUp]   = 48;
    geo.expected_in[(int) LoopTarget::kShDown] = 48;  geo.expected_out[(int) LoopTarget::kShDown] = 64;

    const std::string spec = tmp_root.string() + ":0.75";
    std::string summary, err;

    // 1. Mismatched geometry must be rejected by loop_lora_load!
    {
        LoraGeometrySpec bad_geo = geo;
        bad_geo.expected_out[(int) LoopTarget::kQsaQ] = 64;  // wrong: adapter has 128
        CHECK(!loop_lora_load(spec, bad_geo, summary, err));
        CHECK(!loop_adapter().has_single_pass_lora());
    }

    // 2. Valid load succeeds and populates content_hash + cache key.
    CHECK(loop_lora_load(spec, geo, summary, err));
    CHECK(loop_adapter().has_single_pass_lora());
    CHECK(!loop_adapter().loaded());
    CHECK(loop_adapter().lora_content_hash != 0);
    CHECK(loop_cache_key(1, 0.0f, false) >= 2);

    PeftLoraBundle ref_bundle;
    CHECK(load_peft_lora_host(tmp_root.string(), 0.75f, geo.n_layers, 128, ref_bundle, err, &geo));
    CHECK(ref_bundle.content_hash == loop_adapter().lora_content_hash);

    cudaStream_t cs = nullptr, sh_cs = nullptr;
    ck_cuda(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking), "create cs");
    ck_cuda(cudaStreamCreateWithFlags(&sh_cs, cudaStreamNonBlocking), "create sh_cs");

    const PeftLoraMatrix* m_qkv = find_matrix(ref_bundle, 0, LoopTarget::kGdnQkv);
    const PeftLoraMatrix* m_out = find_matrix(ref_bundle, 0, LoopTarget::kGdnOut);
    const PeftLoraMatrix* m_gate = find_matrix(ref_bundle, 0, LoopTarget::kMoeGate);
    const PeftLoraMatrix* m_sh_g = find_matrix(ref_bundle, 0, LoopTarget::kShGate);
    const PeftLoraMatrix* m_sh_d = find_matrix(ref_bundle, 0, LoopTarget::kShDown);
    const PeftLoraMatrix* m_qsa_q = find_matrix(ref_bundle, 3, LoopTarget::kQsaQ);
    CHECK(m_qkv && m_out && m_gate && m_sh_g && m_sh_d && m_qsa_q);

    if (m_qkv && m_out && m_gate && m_sh_g && m_sh_d && m_qsa_q) {
        // 3. loop_lora_add: eager custom (n=3), eager cuBLAS (n=16, n=270 multi-chunk), graph-captured custom (n=16)
        run_f32_case(*m_qkv, 3, 7, 11, false, cs, rng, "f32_eager_custom_n3");
        run_f32_case(*m_qkv, 16, 5, 9, false, cs, rng, "f32_eager_cublas_n16");
        run_f32_case(*m_qsa_q, 270, 0, 4, false, cs, rng, "f32_eager_cublas_n270_multichunk");
        run_f32_case(*m_qkv, 16, 7, 11, true, cs, rng, "f32_graph_capture_n16");
        run_f32_case(*m_sh_g, 16, 3, 5, true, sh_cs, rng, "f32_sh_graph_capture_n16");

        // 4. loop_lora_add_f16: eager custom (n=3), eager cuBLAS (n=16, n=265), graph-captured custom (n=16)
        run_f16_case(*m_out, 3, 5, 7, false, cs, rng, "f16_eager_custom_n3");
        run_f16_case(*m_out, 16, 5, 7, false, cs, rng, "f16_eager_cublas_n16");
        run_f16_case(*m_sh_d, 265, 3, 5, false, sh_cs, rng, "f16_sh_eager_cublas_n265");
        run_f16_case(*m_out, 16, 5, 7, true, cs, rng, "f16_graph_capture_n16");
        run_f16_case(*m_sh_d, 16, 3, 5, true, sh_cs, rng, "f16_sh_graph_capture_n16");

        // 5. Concurrent cs (kMoeGate + kGdnOut) vs sh_cs (kShGate + kShDown) under eager cuBLAS (n=16 >= kCublasMinTok)
        {
            const int n = 16;
            const int iters = 20;
            std::vector<float> hx_gate = rand_vec(rng, (size_t) n * (size_t) m_gate->in_dim);
            std::vector<float> hx_shg = rand_vec(rng, (size_t) n * (size_t) m_sh_g->in_dim);
            std::vector<float> hy_gate_base = rand_vec(rng, (size_t) n * (size_t) m_gate->out_dim);
            std::vector<float> hy_shg_base = rand_vec(rng, (size_t) n * (size_t) m_sh_g->out_dim);
            std::vector<float> hy_gate_ref = hy_gate_base;
            std::vector<float> hy_shg_ref = hy_shg_base;
            for (int it = 0; it < iters; ++it) {
                apply_lora_delta_host(hx_gate.data(), m_gate->in_dim, hy_gate_ref.data(), m_gate->out_dim, *m_gate, n);
                apply_lora_delta_host(hx_shg.data(), m_sh_g->in_dim, hy_shg_ref.data(), m_sh_g->out_dim, *m_sh_g, n);
            }
            float *d_xg = nullptr, *d_yg = nullptr, *d_xsh = nullptr, *d_ysh = nullptr;
            ck_cuda(cudaMalloc(&d_xg, hx_gate.size() * sizeof(float)), "malloc d_xg");
            ck_cuda(cudaMalloc(&d_yg, hy_gate_base.size() * sizeof(float)), "malloc d_yg");
            ck_cuda(cudaMalloc(&d_xsh, hx_shg.size() * sizeof(float)), "malloc d_xsh");
            ck_cuda(cudaMalloc(&d_ysh, hy_shg_base.size() * sizeof(float)), "malloc d_ysh");
            ck_cuda(cudaMemcpy(d_xg, hx_gate.data(), hx_gate.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D xg");
            ck_cuda(cudaMemcpy(d_yg, hy_gate_base.data(), hy_gate_base.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D yg");
            ck_cuda(cudaMemcpy(d_xsh, hx_shg.data(), hx_shg.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D xsh");
            ck_cuda(cudaMemcpy(d_ysh, hy_shg_base.data(), hy_shg_base.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D ysh");

            for (int it = 0; it < iters; ++it) {
                loop_lora_add(d_xg, m_gate->in_dim, d_yg, m_gate->out_dim, 0, m_gate->layer, m_gate->target, n, cs);
                loop_lora_add(d_xsh, m_sh_g->in_dim, d_ysh, m_sh_g->out_dim, 0, m_sh_g->layer, m_sh_g->target, n, sh_cs);
            }
            ck_cuda(cudaStreamSynchronize(cs), "sync concurrent cs");
            ck_cuda(cudaStreamSynchronize(sh_cs), "sync concurrent sh_cs");

            std::vector<float> got_g(hy_gate_base.size()), got_sh(hy_shg_base.size());
            ck_cuda(cudaMemcpy(got_g.data(), d_yg, got_g.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H yg");
            ck_cuda(cudaMemcpy(got_sh.data(), d_ysh, got_sh.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H ysh");
            const float eg = max_abs_diff_strided(got_g, hy_gate_ref, n, m_gate->out_dim, m_gate->out_dim);
            const float esh = max_abs_diff_strided(got_sh, hy_shg_ref, n, m_sh_g->out_dim, m_sh_g->out_dim);
            CHECK(eg < 2e-4f);
            CHECK(esh < 2e-4f);
            ck_cuda(cudaFree(d_xg), "free d_xg");
            ck_cuda(cudaFree(d_yg), "free d_yg");
            ck_cuda(cudaFree(d_xsh), "free d_xsh");
            ck_cuda(cudaFree(d_ysh), "free d_ysh");
        }

        // 6. Defensive bounds guard: undersized x_ld or y_ld must be a clean no-op with zero OOB writes!
        {
            const int n = 4;
            std::vector<float> h_x((size_t) n * (size_t) m_qkv->in_dim, 1.0f);
            std::vector<uint16_t> h_xh((size_t) n * (size_t) m_out->in_dim, f32_to_f16(1.0f));
            std::vector<float> h_y((size_t) n * (size_t) m_qkv->out_dim, 42.0f);
            float *d_x = nullptr, *d_y = nullptr;
            uint16_t* d_xh = nullptr;
            ck_cuda(cudaMalloc(&d_x, h_x.size() * sizeof(float)), "malloc bounds d_x");
            ck_cuda(cudaMalloc(&d_xh, h_xh.size() * sizeof(uint16_t)), "malloc bounds d_xh");
            ck_cuda(cudaMalloc(&d_y, h_y.size() * sizeof(float)), "malloc bounds d_y");
            ck_cuda(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D bounds x");
            ck_cuda(cudaMemcpy(d_xh, h_xh.data(), h_xh.size() * sizeof(uint16_t), cudaMemcpyHostToDevice), "H2D bounds xh");
            ck_cuda(cudaMemcpy(d_y, h_y.data(), h_y.size() * sizeof(float), cudaMemcpyHostToDevice), "H2D bounds y");

            loop_lora_add(d_x, m_qkv->in_dim - 1, d_y, m_qkv->out_dim, 0, m_qkv->layer, m_qkv->target, n, cs);
            loop_lora_add(d_x, m_qkv->in_dim, d_y, m_qkv->out_dim - 1, 0, m_qkv->layer, m_qkv->target, n, cs);
            loop_lora_add_f16(d_xh, m_out->in_dim - 1, d_y, m_out->out_dim, 0, m_out->layer, m_out->target, n, cs);
            loop_lora_add_f16(d_xh, m_out->in_dim, d_y, m_out->out_dim - 1, 0, m_out->layer, m_out->target, n, cs);
            ck_cuda(cudaStreamSynchronize(cs), "sync bounds guard");

            std::vector<float> got(h_y.size());
            ck_cuda(cudaMemcpy(got.data(), d_y, got.size() * sizeof(float), cudaMemcpyDeviceToHost), "D2H bounds y");
            bool untouched = true;
            for (float v : got) {
                if (v != 42.0f) { untouched = false; break; }
            }
            CHECK(untouched);
            ck_cuda(cudaFree(d_x), "free bounds d_x");
            ck_cuda(cudaFree(d_xh), "free bounds d_xh");
            ck_cuda(cudaFree(d_y), "free bounds d_y");
        }
    }

    ck_cuda(cudaStreamDestroy(cs), "destroy cs");
    ck_cuda(cudaStreamDestroy(sh_cs), "destroy sh_cs");
    loop_adapter_free();
    CHECK(!loop_adapter().has_single_pass_lora());
    fs::remove_all(tmp_root, ec);

    if (g_failed != 0) {
        std::fprintf(stderr, "lora_single_pass_cuda_test: %d/%d checks FAILED\n", g_failed, g_checks);
        return 1;
    }
    std::printf("lora_single_pass_cuda_test: %d/%d checks PASSED\n", g_checks, g_checks);
    return 0;
}
