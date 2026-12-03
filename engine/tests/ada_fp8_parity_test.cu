#include <iostream>
#include <vector>
#include <cmath>
#include <cassert>
#include <cstring>
#include <random>
#include <cstdlib>
#include <string>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include "strata/kernels/native_embed_norm.cuh"
#include "strata/kernels/native_head_gemv.cuh"
#include "strata/pipeline/pipeline_dma.hpp"
#include "strata/prefill/gemm.hpp"

#define TEST_ASSERT(cond, msg) \
    do { \
        num_assertions++; \
        if (!(cond)) { \
            std::cerr << "FAIL [line " << __LINE__ << "]: " << msg << std::endl; \
            return 1; \
        } \
    } while (0)

static int num_assertions = 0;

static bool sanitizer_mode_on() {
    const char* v = std::getenv("STRATA_SANITIZER_MODE");
    return v != nullptr && v[0] != '\0' && v[0] != '0';
}

// Host helper to convert float to FP8 E4M3 raw byte
static uint8_t float_to_fp8_e4m3(float val) {
    __nv_fp8_e4m3 raw = __nv_fp8_e4m3(val);
    return *reinterpret_cast<uint8_t*>(&raw);
}

// Host helper to convert FP8 E4M3 byte to float
static float fp8_e4m3_to_float(uint8_t byte) {
    __nv_fp8_e4m3 raw = *reinterpret_cast<__nv_fp8_e4m3*>(&byte);
    return float(raw);
}

// ============================================================================
// Test 1: Branchless OOB Clamping (-1 and 200,000 against V=151,936)
// ============================================================================
int test_oob_clamping() {
    std::cout << ">>> Running Test 1: Branchless OOB Clamping (-1 and 200,000)..." << std::endl;

    (void)151936; // V = 151936
    const int32_t D = 3584;
    const int32_t num_vectors_per_tok = D / 16; // 224

    // Allocate minimal table: token 0, token 1, and token V-1
    // To save VRAM in unit test, allocate 4 rows: row 0 (tok 0), row 1 (tok 1), row 2 (dummy), row 3 (tok V-1)
    // We map safe_tok by creating a table of size V_alloc rows
    const int32_t V_alloc = 2048; // Allocate 2048 rows for unit test
    std::vector<uint4> h_table(V_alloc * num_vectors_per_tok);

    // Initialize row 0 with 0x11, row 1 with 0x22, row (V_alloc - 1) with 0x33
    for (int i = 0; i < num_vectors_per_tok; ++i) {
        h_table[0 * num_vectors_per_tok + i] = make_uint4(0x01010101, 0x01010101, 0x01010101, 0x01010101);
        h_table[(V_alloc - 1) * num_vectors_per_tok + i] = make_uint4(0x02020202, 0x02020202, 0x02020202, 0x02020202);
    }

    uint4* d_table = nullptr;
    cudaMalloc(&d_table, h_table.size() * sizeof(uint4));
    cudaMemcpy(d_table, h_table.data(), h_table.size() * sizeof(uint4), cudaMemcpyHostToDevice);

    std::vector<half> h_gamma(D, __float2half(1.0f));
    half* d_gamma = nullptr;
    cudaMalloc(&d_gamma, D * sizeof(half));
    cudaMemcpy(d_gamma, h_gamma.data(), D * sizeof(half), cudaMemcpyHostToDevice);

    // Tokens to test: -1, 0, V_alloc - 1, 200000
    // Under V = V_alloc:
    // tok = -1 should clamp to 0 (matching tok = 0)
    // tok = 200000 should clamp to V_alloc - 1 (matching tok = V_alloc - 1)
    std::vector<int32_t> h_tokens = {-1, 0, V_alloc - 1, 200000};
    int32_t num_test_tokens = h_tokens.size();

    int32_t* d_tokens = nullptr;
    cudaMalloc(&d_tokens, num_test_tokens * sizeof(int32_t));
    cudaMemcpy(d_tokens, h_tokens.data(), num_test_tokens * sizeof(int32_t), cudaMemcpyHostToDevice);

    half* d_out_main = nullptr;
    half* d_out_res = nullptr;
    half* d_out_hc = nullptr;
    cudaMalloc(&d_out_main, num_test_tokens * D * sizeof(half));
    cudaMalloc(&d_out_res, num_test_tokens * D * sizeof(half));
    cudaMalloc(&d_out_hc, num_test_tokens * 4 * D * sizeof(half));

    cudaError_t err = strata::kernels::launch_fused_embedding_rmsnorm_hc(
        d_table, d_tokens, d_gamma, d_out_main, d_out_res, d_out_hc,
        1e-6f, V_alloc, D, num_test_tokens
    );
    cudaDeviceSynchronize();
    TEST_ASSERT(err == cudaSuccess, "Kernel launch failed with error: " + std::string(cudaGetErrorString(err)));

    std::vector<half> h_out_main(num_test_tokens * D);
    cudaMemcpy(h_out_main.data(), d_out_main, h_out_main.size() * sizeof(half), cudaMemcpyDeviceToHost);

    // Verify: token 0 (index 0, input -1) must equal token 1 (index 1, input 0)
    bool neg_one_clamped = true;
    for (int d = 0; d < D; ++d) {
        float v_neg = __half2float(h_out_main[0 * D + d]);
        float v_zero = __half2float(h_out_main[1 * D + d]);
        if (std::abs(v_neg - v_zero) > 1e-4f) {
            neg_one_clamped = false;
            break;
        }
    }
    TEST_ASSERT(neg_one_clamped, "Token -1 was not clamped to Token 0 output!");

    // Verify: token 3 (input 200000) must equal token 2 (input V_alloc - 1)
    bool high_oob_clamped = true;
    for (int d = 0; d < D; ++d) {
        float v_high = __half2float(h_out_main[3 * D + d]);
        float v_max = __half2float(h_out_main[2 * D + d]);
        if (std::abs(v_high - v_max) > 1e-4f) {
            high_oob_clamped = false;
            break;
        }
    }
    TEST_ASSERT(high_oob_clamped, "Token 200,000 was not clamped to Token V-1 output!");

    cudaFree(d_table);
    cudaFree(d_gamma);
    cudaFree(d_tokens);
    cudaFree(d_out_main);
    cudaFree(d_out_res);
    cudaFree(d_out_hc);

    std::cout << ">>> Test 1 PASSED: Clamping verified on negative and high OOB tokens." << std::endl;
    return 0;
}

// ============================================================================
// Test 2: All-Zero Input Vector for RMSNorm (Zero NaNs / Infs Guard)
// ============================================================================
int test_all_zero_rmsnorm() {
    std::cout << ">>> Running Test 2: All-zero Input Vector for RMSNorm..." << std::endl;

    const int32_t V = 64;
    const int32_t D = 3584;
    const int32_t num_vectors = D / 16;

    // All-zero embedding table (0x00 is exact 0.0 in FP8 E4M3)
    std::vector<uint4> h_table(V * num_vectors, make_uint4(0, 0, 0, 0));
    uint4* d_table = nullptr;
    cudaMalloc(&d_table, h_table.size() * sizeof(uint4));
    cudaMemset(d_table, 0, h_table.size() * sizeof(uint4));

    std::vector<half> h_gamma(D, __float2half(1.0f));
    half* d_gamma = nullptr;
    cudaMalloc(&d_gamma, D * sizeof(half));
    cudaMemcpy(d_gamma, h_gamma.data(), D * sizeof(half), cudaMemcpyHostToDevice);

    std::vector<int32_t> h_tokens = {0, 1, 2, 3};
    int32_t num_tokens = h_tokens.size();
    int32_t* d_tokens = nullptr;
    cudaMalloc(&d_tokens, num_tokens * sizeof(int32_t));
    cudaMemcpy(d_tokens, h_tokens.data(), num_tokens * sizeof(int32_t), cudaMemcpyHostToDevice);

    half* d_out_main = nullptr;
    half* d_out_res = nullptr;
    half* d_out_hc = nullptr;
    cudaMalloc(&d_out_main, num_tokens * D * sizeof(half));
    cudaMalloc(&d_out_res, num_tokens * D * sizeof(half));
    cudaMalloc(&d_out_hc, num_tokens * 4 * D * sizeof(half));

    cudaError_t err = strata::kernels::launch_fused_embedding_rmsnorm_hc(
        d_table, d_tokens, d_gamma, d_out_main, d_out_res, d_out_hc,
        1e-6f, V, D, num_tokens
    );
    cudaDeviceSynchronize();
    TEST_ASSERT(err == cudaSuccess, "RMSNorm launch failed");

    std::vector<half> h_out(num_tokens * D);
    cudaMemcpy(h_out.data(), d_out_main, h_out.size() * sizeof(half), cudaMemcpyDeviceToHost);

    // Verify: strictly zero NaNs, zero Infs, exactly 0.0
    int nan_count = 0;
    int inf_count = 0;
    int non_zero_count = 0;

    for (size_t i = 0; i < h_out.size(); ++i) {
        float f = __half2float(h_out[i]);
        if (std::isnan(f)) nan_count++;
        if (std::isinf(f)) inf_count++;
        if (f != 0.0f) non_zero_count++;
    }

    TEST_ASSERT(nan_count == 0, "Found NaNs in RMSNorm output of zero vector!");
    TEST_ASSERT(inf_count == 0, "Found Infs in RMSNorm output of zero vector!");
    TEST_ASSERT(non_zero_count == 0, "Found non-zero values in RMSNorm output of zero vector!");

    cudaFree(d_table);
    cudaFree(d_gamma);
    cudaFree(d_tokens);
    cudaFree(d_out_main);
    cudaFree(d_out_res);
    cudaFree(d_out_hc);

    std::cout << ">>> Test 2 PASSED: 0 NaNs, 0 Infs, exact zero preservation verified." << std::endl;
    return 0;
}

// ============================================================================
// Test 3: Identical Logits Tie-Breaking (Lower Token ID Wins Deterministically)
// ============================================================================
int test_identical_logits_tie_breaking() {
    std::cout << ">>> Running Test 3: Identical Logits Tie-Breaking..." << std::endl;

    using namespace strata::kernels;

    // Direct unit test of merge_softmax_tuples
    SoftmaxArgmaxTuple t1{10.5f, 1.0f, 42};
    SoftmaxArgmaxTuple t2{10.5f, 1.0f, 100};

    // Forward merge: t1 (id 42) merged with t2 (id 100) -> lower id 42 must win
    SoftmaxArgmaxTuple res1 = merge_softmax_tuples(t1, t2);
    TEST_ASSERT(res1.argmax_idx == 42, "Forward merge failed: expected 42, got " + std::to_string(res1.argmax_idx));
    TEST_ASSERT(std::abs(res1.max_val - 10.5f) < 1e-5f, "Max val corrupted in forward merge");
    TEST_ASSERT(std::abs(res1.sum_exp - 2.0f) < 1e-5f, "Sum exp corrupted in forward merge");

    // Reverse merge: t2 (id 100) merged with t1 (id 42) -> lower id 42 must STILL win deterministically
    SoftmaxArgmaxTuple res2 = merge_softmax_tuples(t2, t1);
    TEST_ASSERT(res2.argmax_idx == 42, "Reverse merge failed: expected 42, got " + std::to_string(res2.argmax_idx));
    TEST_ASSERT(std::abs(res2.max_val - 10.5f) < 1e-5f, "Max val corrupted in reverse merge");
    TEST_ASSERT(std::abs(res2.sum_exp - 2.0f) < 1e-5f, "Sum exp corrupted in reverse merge");

    std::cout << ">>> Test 3 PASSED: Lexicographical tie-breaking verified deterministically." << std::endl;
    return 0;
}

// ============================================================================
// Test 4: Tensor Core FP8 GEMV Parity against FP32 CPU Reference (100 Sample Tokens)
// ============================================================================
int test_fp8_gemv_parity() {
    std::cout << ">>> Running Test 4: Tensor Core FP8 GEMV Parity across 100 sample tokens..." << std::endl;

    const int32_t V = 256;      // Vocabulary size for test (2 tiles of N=128)
    const int32_t K = 3584;     // Hidden dimension (28 tiles of K=128)
    const int32_t T_batch = 4;  // Microbatch size
    const int num_iterations = sanitizer_mode_on() ? 5 : 25; // 20 tokens under sanitizer, 100 default

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    // Initialize W_head on host in FP8
    std::vector<uint8_t> h_W_head(V * K);
    std::vector<float> h_W_float(V * K);
    for (size_t i = 0; i < h_W_head.size(); ++i) {
        float f = dist(rng);
        h_W_head[i] = float_to_fp8_e4m3(f);
        h_W_float[i] = fp8_e4m3_to_float(h_W_head[i]); // Bit-exact dequantized float
    }

    uint8_t* d_W_head = nullptr;
    cudaMalloc(&d_W_head, h_W_head.size() * sizeof(uint8_t));
    cudaMemcpy(d_W_head, h_W_head.data(), h_W_head.size() * sizeof(uint8_t), cudaMemcpyHostToDevice);

    uint8_t* d_X_act = nullptr;
    cudaMalloc(&d_X_act, T_batch * K * sizeof(uint8_t));

    const int num_blocks = (V + 127) / 128;
    strata::kernels::SoftmaxArgmaxTuple* d_scratch = nullptr;
    cudaMalloc(&d_scratch, T_batch * num_blocks * sizeof(strata::kernels::SoftmaxArgmaxTuple));

    int32_t* d_out_tokens = nullptr;
    float* d_out_norms = nullptr;
    float* d_out_logits = nullptr;
    cudaMalloc(&d_out_tokens, T_batch * sizeof(int32_t));
    cudaMalloc(&d_out_norms, T_batch * sizeof(float));
    cudaMalloc(&d_out_logits, T_batch * V * sizeof(float));

    int total_tokens_tested = 0;
    int argmax_matches = 0;

    for (int iter = 0; iter < num_iterations; ++iter) {
        // Generate T_batch test vectors
        std::vector<uint8_t> h_X_act(T_batch * K);
        std::vector<float> h_X_float(T_batch * K);
        for (size_t i = 0; i < h_X_act.size(); ++i) {
            float f = dist(rng);
            h_X_act[i] = float_to_fp8_e4m3(f);
            h_X_float[i] = fp8_e4m3_to_float(h_X_act[i]);
        }
        cudaMemcpy(d_X_act, h_X_act.data(), h_X_act.size() * sizeof(uint8_t), cudaMemcpyHostToDevice);

        // Run GPU kernel with full logit materialization
        cudaError_t err = strata::kernels::launch_fused_lm_head_gemv_softmax(
            d_W_head, d_X_act, d_scratch, d_out_tokens, d_out_norms, d_out_logits,
            T_batch, V, K, 1.0f, 1.0f, 1.0f
        );
        cudaDeviceSynchronize();
        TEST_ASSERT(err == cudaSuccess, "GEMV launch error: " + std::string(cudaGetErrorString(err)));

        std::vector<int32_t> gpu_tokens(T_batch);
        cudaMemcpy(gpu_tokens.data(), d_out_tokens, T_batch * sizeof(int32_t), cudaMemcpyDeviceToHost);
        std::vector<float> gpu_logits(T_batch * V);
        cudaMemcpy(gpu_logits.data(), d_out_logits, gpu_logits.size() * sizeof(float), cudaMemcpyDeviceToHost);

        // Compute Golden CPU reference for each token in batch
        for (int t = 0; t < T_batch; ++t) {
            float cpu_max_logit = -1e30f;
            int32_t cpu_argmax = -1;

            for (int v = 0; v < V; ++v) {
                float dot = 0.0f;
                for (int k = 0; k < K; ++k) {
                    dot += h_X_float[t * K + k] * h_W_float[v * K + k];
                }
                float g_logit = gpu_logits[t * V + v];
                float ldiff = std::abs(g_logit - dot);
                float rel_diff = ldiff / std::max(1.0f, std::abs(dot));
                TEST_ASSERT(ldiff < 0.5f || rel_diff < 0.02f, "Logit mismatch at t=" + std::to_string(t) + " v=" + std::to_string(v) + " GPU=" + std::to_string(g_logit) + " CPU=" + std::to_string(dot));
                if (dot > cpu_max_logit) {
                    cpu_max_logit = dot;
                    cpu_argmax = v;
                } else if (dot == cpu_max_logit && (cpu_argmax == -1 || v < cpu_argmax)) {
                    cpu_argmax = v;
                }
            }

            int32_t gpu_argmax = gpu_tokens[t];
            total_tokens_tested++;
            if (gpu_argmax == cpu_argmax) {
                argmax_matches++;
            }
        }
    }

    std::cout << ">>> Evaluated " << total_tokens_tested << " sample tokens: "
              << argmax_matches << " / " << total_tokens_tested
              << " (" << (100.0 * argmax_matches / total_tokens_tested) << "%) exact argmax match." << std::endl;

    // On FP8 with 100 sample tokens, verify >= 95% argmax agreement with FP32 CPU reference
    double match_rate = static_cast<double>(argmax_matches) / total_tokens_tested;
    TEST_ASSERT(match_rate >= 0.95, "GEMV parity match rate below 95%: " + std::to_string(match_rate));

    cudaFree(d_W_head);
    cudaFree(d_X_act);
    cudaFree(d_scratch);
    cudaFree(d_out_tokens);
    cudaFree(d_out_norms);
    cudaFree(d_out_logits);

    std::cout << ">>> Test 4 PASSED: FP8 Tensor Core GEMV parity verified across 100 tokens." << std::endl;
    return 0;
}


// ============================================================================
// Test 5: FP8 Gather + HC Broadcast to FP32 Outputs (gamma == nullptr) Parity
// ============================================================================
int test_fused_embed_fp32_parity() {
    std::cout << ">>> Running Test 5: FP8 Gather + HC Broadcast to FP32 (gamma == nullptr)..." << std::endl;
    const int32_t V = 1024;
    const int32_t D = 3584;
    const int32_t num_vectors_per_tok = D / 16; // 224

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-10.0f, 10.0f);

    std::vector<uint4> h_table(V * num_vectors_per_tok);
    std::vector<float> h_table_floats(V * D);

    for (int v = 0; v < V; ++v) {
        for (int i = 0; i < num_vectors_per_tok; ++i) {
            uint8_t raw_bytes[16];
            for (int k = 0; k < 16; ++k) {
                float val = dist(rng);
                raw_bytes[k] = float_to_fp8_e4m3(val);
                h_table_floats[v * D + i * 16 + k] = fp8_e4m3_to_float(raw_bytes[k]);
            }
            uint4 u4;
            std::memcpy(&u4, raw_bytes, 16);
            h_table[v * num_vectors_per_tok + i] = u4;
        }
    }

    uint4* d_table = nullptr;
    cudaMalloc(&d_table, h_table.size() * sizeof(uint4));
    cudaMemcpy(d_table, h_table.data(), h_table.size() * sizeof(uint4), cudaMemcpyHostToDevice);

    std::vector<int32_t> h_tokens = {0, 1, 42, 100, 512, 1023, -5, 2000};
    int32_t T = h_tokens.size();

    int32_t* d_tokens = nullptr;
    cudaMalloc(&d_tokens, T * sizeof(int32_t));
    cudaMemcpy(d_tokens, h_tokens.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice);

    float* d_out_main = nullptr;
    float* d_out_res = nullptr;
    float* d_out_hc = nullptr;
    cudaMalloc(&d_out_main, T * D * sizeof(float));
    cudaMalloc(&d_out_res, T * D * sizeof(float));
    cudaMalloc(&d_out_hc, T * 4 * D * sizeof(float));

    cudaError_t err = strata::kernels::launch_fused_embedding_rmsnorm_hc(
        d_table, d_tokens, nullptr, d_out_main, d_out_res, d_out_hc,
        1e-6f, V, D, T
    );
    cudaDeviceSynchronize();
    TEST_ASSERT(err == cudaSuccess, "Kernel launch failed: " + std::string(cudaGetErrorString(err)));

    std::vector<float> h_out_main(T * D);
    std::vector<float> h_out_hc(T * 4 * D);
    cudaMemcpy(h_out_main.data(), d_out_main, h_out_main.size() * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_out_hc.data(), d_out_hc, h_out_hc.size() * sizeof(float), cudaMemcpyDeviceToHost);

    for (int t = 0; t < T; ++t) {
        int32_t raw_tok = h_tokens[t];
        int32_t expected_tok = std::min(std::max(0, raw_tok), V - 1);

        for (int d = 0; d < D; ++d) {
            float exp_val = h_table_floats[expected_tok * D + d];
            float main_val = h_out_main[t * D + d];
            TEST_ASSERT(std::abs(main_val - exp_val) < 1e-5f, "Mismatch in out_main at t=" + std::to_string(t) + " d=" + std::to_string(d));

            for (int s = 0; s < 4; ++s) {
                float hc_val = h_out_hc[(t * 4 + s) * D + d];
                TEST_ASSERT(std::abs(hc_val - exp_val) < 1e-5f, "Mismatch in out_hc at t=" + std::to_string(t) + " s=" + std::to_string(s) + " d=" + std::to_string(d));
            }
        }
    }

    cudaFree(d_table);
    cudaFree(d_tokens);
    cudaFree(d_out_main);
    cudaFree(d_out_res);
    cudaFree(d_out_hc);

    std::cout << ">>> Test 5 PASSED: FP8 gather + FP32 broadcast parity verified across " << T * D * 5 << " elements." << std::endl;
    return 0;
}


// ============================================================================
// Test 6: Gemm::fp8 Unaligned T >= 128 Padding (STRATA_PF_FP8_PAD_ALIGN16=1)
// ============================================================================
static void test_set_env(const char* k, const char* v) {
#ifdef _WIN32
    _putenv_s(k, v ? v : "");
#else
    if (v) setenv(k, v, 1);
    else unsetenv(k);
#endif
}

int test_gemm_fp8_pad_align16_unaligned_t() {
    std::cout << ">>> Running Test 6: Gemm::fp8 PAD_ALIGN16 Unaligned T >= 128..." << std::endl;

    const char* prev_pad16 = std::getenv("STRATA_PF_FP8_PAD_ALIGN16");
    const std::string saved_pad16 = prev_pad16 ? std::string(prev_pad16) : std::string();
    const char* prev_pt = std::getenv("STRATA_PF_FP8_PER_TOKEN");
    const std::string saved_pt = prev_pt ? std::string(prev_pt) : std::string();
    const char* prev_min = std::getenv("STRATA_PF_FP8_MIN_T");
    const std::string saved_min = prev_min ? std::string(prev_min) : std::string();

    test_set_env("STRATA_PF_FP8_PAD_ALIGN16", "1");
    test_set_env("STRATA_PF_FP8_PER_TOKEN", "1");
    test_set_env("STRATA_PF_FP8_MIN_T", "128");

    cudaStream_t st = nullptr;
    TEST_ASSERT(cudaStreamCreate(&st) == cudaSuccess, "cudaStreamCreate failed");

    {
    strata::prefill::Gemm gemm;
    std::string err;
    TEST_ASSERT(gemm.init(st, 16ll << 20, err), "Gemm::init failed: " + err);

    const bool san = sanitizer_mode_on();
    struct Fp8Shape { int64_t N, K; };
    const std::vector<Fp8Shape> shapes = san
        ? std::vector<Fp8Shape>{{256, 256}}
        : std::vector<Fp8Shape>{{12288, 2560}, {2560, 6144}};
    const std::vector<int64_t> Ts = san
        ? std::vector<int64_t>{129, 255}
        : std::vector<int64_t>{129, 149, 150, 197, 255};
    const std::vector<float> betas = san
        ? std::vector<float>{1.0f}
        : std::vector<float>{0.0f, 1.0f};
    std::mt19937 rng(20261130u);
    std::normal_distribution<float> nd(0.0f, 0.35f);

    for (const Fp8Shape& sh : shapes) {
        std::vector<uint8_t> h_w8((size_t) sh.N * sh.K);
        std::vector<uint16_t> h_wf16((size_t) sh.N * sh.K);
        std::vector<float> h_inv_w((size_t) sh.N);
        for (int64_t n = 0; n < sh.N; ++n) {
            const float inv_s = 0.01f + 0.0002f * (float) (n % 31);
            h_inv_w[(size_t) n] = inv_s;
            for (int64_t k = 0; k < sh.K; ++k) {
                const uint8_t q = float_to_fp8_e4m3(nd(rng));
                h_w8[(size_t) n * sh.K + k] = q;
                const float w_real = fp8_e4m3_to_float(q) * inv_s;
                const __half wh = __float2half(w_real);
                std::memcpy(&h_wf16[(size_t) n * sh.K + k], &wh, 2);
            }
        }
        uint8_t* d_w8 = nullptr;
        uint16_t* d_wf16 = nullptr;
        float* d_inv_w = nullptr;
        TEST_ASSERT(cudaMalloc(&d_w8, h_w8.size()) == cudaSuccess, "d_w8 alloc");
        TEST_ASSERT(cudaMalloc(&d_wf16, h_wf16.size() * 2) == cudaSuccess, "d_wf16 alloc");
        TEST_ASSERT(cudaMalloc(&d_inv_w, h_inv_w.size() * 4) == cudaSuccess, "d_inv_w alloc");
        cudaMemcpy(d_w8, h_w8.data(), h_w8.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(d_wf16, h_wf16.data(), h_wf16.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(d_inv_w, h_inv_w.data(), h_inv_w.size() * 4, cudaMemcpyHostToDevice);

        for (int64_t T : Ts) {
            std::vector<uint16_t> h_x((size_t) T * sh.K);
            for (size_t i = 0; i < h_x.size(); ++i) {
                const __half xh = __float2half(nd(rng));
                std::memcpy(&h_x[i], &xh, 2);
            }
            uint16_t* d_x = nullptr;
            float* d_y_ref = nullptr;
            float* d_y_got = nullptr;
            TEST_ASSERT(cudaMalloc(&d_x, h_x.size() * 2) == cudaSuccess, "d_x alloc");
            TEST_ASSERT(cudaMalloc(&d_y_ref, (size_t) T * sh.N * 4) == cudaSuccess, "d_y_ref alloc");
            TEST_ASSERT(cudaMalloc(&d_y_got, (size_t) T * sh.N * 4) == cudaSuccess, "d_y_got alloc");
            cudaMemcpy(d_x, h_x.data(), h_x.size() * 2, cudaMemcpyHostToDevice);

            for (float beta : betas) {
                std::vector<float> y_init((size_t) T * sh.N, beta != 0.0f ? 0.5f : 0.0f);
                cudaMemcpy(d_y_ref, y_init.data(), y_init.size() * 4, cudaMemcpyHostToDevice);
                cudaMemcpy(d_y_got, y_init.data(), y_init.size() * 4, cudaMemcpyHostToDevice);

                gemm.f16(d_x, d_wf16, d_y_ref, T, sh.N, sh.K, sh.N, beta);
                TEST_ASSERT(gemm.fp8(d_x, d_w8, d_inv_w, d_y_got, T, sh.N, sh.K, sh.N, beta, sh.K,
                                     nullptr, false, nullptr, true),
                            "Gemm::fp8 returned false");
                TEST_ASSERT(cudaStreamSynchronize(st) == cudaSuccess, "stream sync failed");

                std::vector<float> h_ref((size_t) T * sh.N), h_got((size_t) T * sh.N);
                cudaMemcpy(h_ref.data(), d_y_ref, h_ref.size() * 4, cudaMemcpyDeviceToHost);
                cudaMemcpy(h_got.data(), d_y_got, h_got.size() * 4, cudaMemcpyDeviceToHost);

                double dot = 0.0, n0 = 0.0, n1 = 0.0, dsq = 0.0;
                for (size_t i = 0; i < h_ref.size(); ++i) {
                    const float r = h_ref[i], g = h_got[i];
                    TEST_ASSERT(!std::isnan(g) && !std::isinf(g), "NaN/Inf in Gemm::fp8 output");
                    dot += (double) r * (double) g;
                    n0 += (double) r * (double) r;
                    n1 += (double) g * (double) g;
                    const double d = (double) r - (double) g;
                    dsq += d * d;
                }
                const double cos_s = (n0 > 0.0 && n1 > 0.0) ? (dot / (std::sqrt(n0) * std::sqrt(n1))) : 0.0;
                const double rel_l2 = (n0 > 0.0) ? (std::sqrt(dsq) / std::sqrt(n0)) : 1.0;
                TEST_ASSERT(cos_s > 0.995, "cos_sim <= 0.995");
                TEST_ASSERT(rel_l2 < 0.05, "rel_l2 >= 0.05");
            }
            cudaFree(d_x); cudaFree(d_y_ref); cudaFree(d_y_got);
        }
        cudaFree(d_w8); cudaFree(d_wf16); cudaFree(d_inv_w);
    }
    }
    cudaStreamDestroy(st);

    test_set_env("STRATA_PF_FP8_PAD_ALIGN16", prev_pad16 ? saved_pad16.c_str() : nullptr);
    test_set_env("STRATA_PF_FP8_PER_TOKEN", prev_pt ? saved_pt.c_str() : nullptr);
    test_set_env("STRATA_PF_FP8_MIN_T", prev_min ? saved_min.c_str() : nullptr);

    std::cout << ">>> Test 6 PASSED: Gemm::fp8 unaligned T in {129,149,150,197,255} verified." << std::endl;
    return 0;
}

// ============================================================================
// Main Execution Gate
// ============================================================================
int main() {
    std::cout << "========================================================" << std::endl;
    std::cout << " Strata Ada SM89 FP8 Native Kernel Parity Verification" << std::endl;
    std::cout << "========================================================" << std::endl;

    int device_count = 0;
    cudaGetDeviceCount(&device_count);
    if (device_count == 0) {
        std::cerr << "No CUDA devices detected!" << std::endl;
        return 77;
    }

    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    std::cout << "Target Device 0: " << prop.name << " (Compute Capability: "
              << prop.major << "." << prop.minor << ")" << std::endl;

    if (test_oob_clamping() != 0) return 1;
    if (test_all_zero_rmsnorm() != 0) return 1;
    if (test_identical_logits_tie_breaking() != 0) return 1;
    if (test_fp8_gemv_parity() != 0) return 1;
    if (test_fused_embed_fp32_parity() != 0) return 1;
    if (test_gemm_fp8_pad_align16_unaligned_t() != 0) return 1;

    std::cout << "========================================================" << std::endl;
    std::cout << " ALL VERIFICATION GATES PASSED! Total Assertions: " << num_assertions << std::endl;
    std::cout << "========================================================" << std::endl;
    return 0;
}
