// Parity & CUDA-graph capture/replay test for DEC-4 (STRATA_QWEN4_SPLIT_HEAD_HOST=1).
// Verifies 0-ULP bitwise identity across T = 1, 2, 4, 8, 12, 16 for:
//   - NativeHead::run_verify_split (direct stream + CUDA Graph capture/upload/launch)
//   - NativeHead::materialize_logits (full [T x n_out] logits vs single-GPU reference)
//   - NativeHead::run (T = 1)
//   - NativeHead::gather_rows (spanning dev0 + peer halves for MtpDrafter::bind)
//   - Non-finite (NaN) flag propagation from peer half via or_u32_rows
#include "strata/core/native_head.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_mmvq_il_v2.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

#define CK(call)                                                                                                      \
    do {                                                                                                              \
        cudaError_t _e = (call);                                                                                      \
        if (_e != cudaSuccess) {                                                                                      \
            std::fprintf(stderr, "FAIL %s:%d: %s -> %s\n", __FILE__, __LINE__, #call, cudaGetErrorString(_e));        \
            return 1;                                                                                                 \
        }                                                                                                             \
    } while (0)

uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

// Construct deterministic valid Q6_K blocks (210 bytes per 256 elements):
// [128 ql][64 qh][16 scales (int8)][2 fp16 d].
void fill_valid_q6_k(std::vector<uint8_t>& buf, int n_in, int n_out, uint32_t seed) {
    const size_t n_blocks = (size_t) (n_in / 256) * (size_t) n_out;
    buf.resize(n_blocks * 210u);
    uint32_t rng = seed;
    // Safe small positive/negative fp16 scales (0x3400 = 0.25, 0x3000 = 0.125, 0xb000 = -0.125, 0x2c00 = 0.0625)
    const uint16_t d_pool[4] = {0x3400u, 0x3000u, 0xb000u, 0x2c00u};
    for (size_t b = 0; b < n_blocks; ++b) {
        uint8_t* p = buf.data() + b * 210u;
        for (int i = 0; i < 192; ++i) p[i] = (uint8_t) (xorshift32(rng) & 0xffu);
        for (int i = 0; i < 16; ++i) {
            int8_t sc = (int8_t) ((int) (xorshift32(rng) % 15u) - 7);
            p[192 + i] = (uint8_t) sc;
        }
        const uint16_t d = d_pool[xorshift32(rng) & 3u];
        p[208] = (uint8_t) (d & 0xffu);
        p[209] = (uint8_t) (d >> 8);
    }
}

}  // namespace

#ifdef STRATA_Q4_OPT
namespace strata::core {
struct NativeHeadSplitTestPeer {
    static bool init_split(NativeHead& h, int dev0, int peer_dev, const uint8_t* raw, int type, int n_in, int n_out,
                           uint64_t bytes) {
        return h.init_host_bounce_split_from_raw(dev0, peer_dev, raw, type, n_in, n_out, bytes, true);
    }
    static float* peer_logits(const NativeHead& h) { return h.peer_logits_; }
};
}  // namespace strata::core

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        std::fprintf(stderr, "SKIP split_head_host_parity_test: no CUDA device\n");
        return 77;
    }
    CK(cudaSetDevice(0));

    constexpr int kTypeQ6K = 14;
    constexpr int kNIn = 2048;
    constexpr int kNOut = 4096;
    const uint64_t w_bytes = strata::kernels::native_mmvq_weight_bytes(kTypeQ6K, kNIn, kNOut);
    std::vector<uint8_t> h_weights;
    fill_valid_q6_k(h_weights, kNIn, kNOut, 0x12345678u);
    if (h_weights.size() != w_bytes) {
        std::fprintf(stderr, "FAIL weight size mismatch: %zu vs %llu\n", h_weights.size(),
                     (unsigned long long) w_bytes);
        return 1;
    }

    // 1. Initialize host-bounce split NativeHead (same-device loopback on single-GPU CI/CUDA2)
    strata::core::NativeHead split_head;
    if (!strata::core::NativeHeadSplitTestPeer::init_split(split_head, 0, 0, h_weights.data(), kTypeQ6K, kNIn, kNOut,
                                                           w_bytes)) {
        std::fprintf(stderr, "FAIL init_host_bounce_split_from_raw\n");
        return 1;
    }
    if (!split_head.is_split() || !split_head.is_host_bounce_split() ||
        split_head.split_rows0() != kNOut / 2 || split_head.split_rows1() != kNOut - kNOut / 2) {
        std::fprintf(stderr, "FAIL unexpected split head state\n");
        return 1;
    }

    // Reference full weights on device 0
    void* d_ref_weights = nullptr;
    CK(cudaMalloc(&d_ref_weights, w_bytes));
    CK(cudaMemcpy(d_ref_weights, h_weights.data(), w_bytes, cudaMemcpyHostToDevice));

    const int max_t = std::min(16, (int) strata::kernels::kVerifyMaxT);
    const size_t q8_bytes = (size_t) strata::kernels::native_q8_1_bytes(kNIn, max_t);
    const size_t xil_bytes = (size_t) strata::kernels::native_q8_1_il_bytes(kNIn, std::max(4, max_t));
    const size_t logits_bytes = (size_t) max_t * (size_t) kNOut * sizeof(float);
    const size_t arg_bytes = (size_t) strata::kernels::argmax_rows_scratch_bytes(max_t);
    const size_t nf_words = (size_t) max_t * strata::kernels::kNonfiniteBlocks;

    float* d_mixed = nullptr;
    void *d_xq = nullptr, *d_xil = nullptr;
    float *d_ref_logits = nullptr, *d_split_logits = nullptr;
    void* d_arg_scratch = nullptr;
    int32_t *d_ref_out = nullptr, *d_split_out = nullptr;
    uint32_t *d_ref_nf = nullptr, *d_split_nf = nullptr;
    CK(cudaMalloc((void**) &d_mixed, (size_t) max_t * kNIn * sizeof(float)));
    CK(cudaMalloc(&d_xq, q8_bytes));
    CK(cudaMalloc(&d_xil, xil_bytes));
    CK(cudaMalloc((void**) &d_ref_logits, logits_bytes));
    CK(cudaMalloc((void**) &d_split_logits, logits_bytes));
    CK(cudaMalloc(&d_arg_scratch, arg_bytes));
    CK(cudaMemset(d_arg_scratch, 0, arg_bytes));
    CK(cudaDeviceSynchronize());
    CK(cudaMalloc((void**) &d_ref_out, (size_t) max_t * sizeof(int32_t)));
    CK(cudaMalloc((void**) &d_split_out, (size_t) max_t * sizeof(int32_t)));
    CK(cudaMalloc((void**) &d_ref_nf, nf_words * sizeof(uint32_t)));
    CK(cudaMalloc((void**) &d_split_nf, nf_words * sizeof(uint32_t)));

    // Deterministic mixed activations
    std::vector<float> h_mixed((size_t) max_t * kNIn);
    uint32_t rng = 0xdeadbeefu;
    for (float& v : h_mixed) v = ((float) (xorshift32(rng) % 2001u) - 1000.0f) * 0.002f;
    CK(cudaMemcpy(d_mixed, h_mixed.data(), h_mixed.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaDeviceSynchronize());

    cudaStream_t cs = nullptr;
    CK(cudaStreamCreateWithFlags(&cs, cudaStreamNonBlocking));

    // 2. Test run_verify_split + materialize_logits across T = 1, 2, 4, 8, 12, 16 (direct + CUDA Graph!)
    const int test_ts[] = {1, 2, 4, 8, 12, 16};
    for (int T : test_ts) {
        if (T > max_t) continue;
        strata::kernels::native_quantize_q8_1(d_mixed, d_xq, kNIn, T, cs);

        // Reference single-GPU path
        const bool il_ref = strata::kernels::native_mmvq_il_supported(kTypeQ6K, T, kNOut);
        if (il_ref) {
            if (T >= 2) strata::kernels::native_q8_1_interleave(d_xq, d_xil, kNIn, T, cs);
            strata::kernels::native_mmvq_il_v2_dispatch(kTypeQ6K, d_ref_weights, d_xq, d_xil, d_ref_logits, kNIn, kNOut, T, cs);
        } else {
            strata::kernels::native_mmvq(kTypeQ6K, d_ref_weights, d_xq, d_ref_logits, kNIn, kNOut, T, cs);
        }
        strata::kernels::argmax_rows(d_ref_logits, T, kNOut, d_arg_scratch, d_ref_out, cs);
        strata::kernels::logits_nonfinite_rows(d_ref_logits, T, kNOut, d_ref_nf, cs);
        CK(cudaStreamSynchronize(cs));

        std::vector<int32_t> h_ref_out(T);
        std::vector<float> h_ref_logits((size_t) T * kNOut);
        std::vector<uint32_t> h_ref_nf((size_t) T * strata::kernels::kNonfiniteBlocks);
        CK(cudaMemcpy(h_ref_out.data(), d_ref_out, (size_t) T * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_ref_logits.data(), d_ref_logits, (size_t) T * kNOut * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_ref_nf.data(), d_ref_nf, h_ref_nf.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));

        // 2a. Direct stream run_verify_split (with nf != nullptr)
        CK(cudaMemsetAsync(d_split_logits, 0, logits_bytes, cs));
        CK(cudaMemsetAsync(d_split_out, 0xff, (size_t) T * sizeof(int32_t), cs));
        CK(cudaMemsetAsync(d_split_nf, 0xff, h_ref_nf.size() * sizeof(uint32_t), cs));
        split_head.run_verify_split(d_xq, d_xil, d_split_logits, 0, T, true, d_arg_scratch, d_split_out, d_split_nf, cs);
        split_head.materialize_logits(d_split_logits, T, cs);
        CK(cudaStreamSynchronize(cs));

        std::vector<int32_t> h_sp_out(T);
        std::vector<float> h_sp_logits((size_t) T * kNOut);
        std::vector<uint32_t> h_sp_nf(h_ref_nf.size());
        CK(cudaMemcpy(h_sp_out.data(), d_split_out, (size_t) T * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_sp_logits.data(), d_split_logits, (size_t) T * kNOut * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_sp_nf.data(), d_split_nf, h_sp_nf.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));

        if (std::memcmp(h_ref_out.data(), h_sp_out.data(), (size_t) T * sizeof(int32_t)) != 0) {
            std::fprintf(stderr, "FAIL direct T=%d argmax mismatch: ref[0]=%d split[0]=%d\n", T, h_ref_out[0], h_sp_out[0]);
            return 1;
        }
        if (std::memcmp(h_ref_logits.data(), h_sp_logits.data(), (size_t) T * kNOut * sizeof(float)) != 0) {
            for (size_t i = 0; i < h_ref_logits.size(); ++i) {
                if (std::memcmp(&h_ref_logits[i], &h_sp_logits[i], sizeof(float)) != 0) {
                    std::fprintf(stderr, "FAIL direct T=%d logit[%zu] mismatch: ref=%g split=%g\n", T, i, h_ref_logits[i], h_sp_logits[i]);
                    return 1;
                }
            }
        }
        for (uint32_t v : h_sp_nf) {
            if (v != 0u) {
                std::fprintf(stderr, "FAIL direct T=%d unexpected nonfinite flag %u\n", T, v);
                return 1;
            }
        }

        // 2b. CUDA Graph capture + instantiate + upload + 3x replay (with nf != nullptr and nf == nullptr)
        for (int with_nf = 0; with_nf <= 1; ++with_nf) {
            CK(cudaMemsetAsync(d_split_logits, 0, logits_bytes, cs));
            CK(cudaMemsetAsync(d_split_out, 0xff, (size_t) T * sizeof(int32_t), cs));
            CK(cudaMemsetAsync(d_split_nf, 0xff, h_ref_nf.size() * sizeof(uint32_t), cs));
            CK(cudaStreamSynchronize(cs));

            CK(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal));
            split_head.run_verify_split(d_xq, d_xil, d_split_logits, 0, T, true, d_arg_scratch, d_split_out,
                                        with_nf ? d_split_nf : nullptr, cs);
            cudaGraph_t gr = nullptr;
            CK(cudaStreamEndCapture(cs, &gr));
            cudaGraphExec_t exec = nullptr;
            CK(cudaGraphInstantiate(&exec, gr, 0));
            CK(cudaGraphDestroy(gr));
            CK(cudaGraphUpload(exec, cs));
            for (int rep = 0; rep < 3; ++rep) {
                CK(cudaGraphLaunch(exec, cs));
            }
            split_head.materialize_logits(d_split_logits, T, cs);
            CK(cudaStreamSynchronize(cs));
            CK(cudaGraphExecDestroy(exec));

            CK(cudaMemcpy(h_sp_out.data(), d_split_out, (size_t) T * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_sp_logits.data(), d_split_logits, (size_t) T * kNOut * sizeof(float), cudaMemcpyDeviceToHost));
            if (std::memcmp(h_ref_out.data(), h_sp_out.data(), (size_t) T * sizeof(int32_t)) != 0) {
                std::fprintf(stderr, "FAIL graph T=%d with_nf=%d argmax mismatch\n", T, with_nf);
                return 1;
            }
            if (std::memcmp(h_ref_logits.data(), h_sp_logits.data(), (size_t) T * kNOut * sizeof(float)) != 0) {
                std::fprintf(stderr, "FAIL graph T=%d with_nf=%d materialized logits mismatch\n", T, with_nf);
                return 1;
            }
            if (with_nf) {
                CK(cudaMemcpy(h_sp_nf.data(), d_split_nf, h_sp_nf.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                for (uint32_t v : h_sp_nf) {
                    if (v != 0u) {
                        std::fprintf(stderr, "FAIL graph T=%d nonfinite flag %u\n", T, v);
                        return 1;
                    }
                }
            }
        }
    }

    // 2c. Test chunked multi-call run_verify_split (h0 = 0 HT = 8, then h0 = 8 HT = 4 -> T = 12) + materialize_logits inside CUDA Graph!
    if (split_head.max_split_t() >= 12 && max_t >= 8) {
        const int Ttot = 12;
        const size_t logits12_b = (size_t) Ttot * (size_t) kNOut * sizeof(float);
        float *d_mix12 = nullptr, *d_ref12 = nullptr, *d_sp12 = nullptr;
        int32_t *d_rout12 = nullptr, *d_sout12 = nullptr;
        uint32_t *d_rnf12 = nullptr, *d_snf12 = nullptr;
        void* d_arg12 = nullptr;
        CK(cudaMalloc((void**) &d_mix12, (size_t) Ttot * kNIn * sizeof(float)));
        CK(cudaMalloc((void**) &d_ref12, logits12_b));
        CK(cudaMalloc((void**) &d_sp12, logits12_b));
        CK(cudaMalloc((void**) &d_rout12, (size_t) Ttot * sizeof(int32_t)));
        CK(cudaMalloc((void**) &d_sout12, (size_t) Ttot * sizeof(int32_t)));
        CK(cudaMalloc((void**) &d_rnf12, (size_t) Ttot * strata::kernels::kNonfiniteBlocks * sizeof(uint32_t)));
        CK(cudaMalloc((void**) &d_snf12, (size_t) Ttot * strata::kernels::kNonfiniteBlocks * sizeof(uint32_t)));
        CK(cudaMalloc(&d_arg12, strata::kernels::argmax_rows_scratch_bytes(Ttot)));
        CK(cudaMemsetAsync(d_arg12, 0, strata::kernels::argmax_rows_scratch_bytes(Ttot), cs));
        std::vector<float> h_mix12((size_t) Ttot * kNIn);
        uint32_t rng12 = 0xcafebabeu;
        for (float& v : h_mix12) v = ((float) (xorshift32(rng12) % 2001u) - 1000.0f) * 0.002f;
        CK(cudaMemcpyAsync(d_mix12, h_mix12.data(), h_mix12.size() * sizeof(float), cudaMemcpyHostToDevice, cs));

        // Reference: two chunks (0..7 and 8..11), matching verify.cpp's h_step = 8 loop
        for (int h0 = 0; h0 < Ttot; h0 += 8) {
            const int HT = std::min(Ttot - h0, 8);
            strata::kernels::native_quantize_q8_1(d_mix12 + (size_t) h0 * kNIn, d_xq, kNIn, HT, cs);
            if (strata::kernels::native_mmvq_il_supported(kTypeQ6K, HT, kNOut)) {
                if (HT >= 2) strata::kernels::native_q8_1_interleave(d_xq, d_xil, kNIn, HT, cs);
                strata::kernels::native_mmvq_il_v2_dispatch(kTypeQ6K, d_ref_weights, d_xq, d_xil,
                                                            d_ref12 + (size_t) h0 * kNOut, kNIn, kNOut, HT, cs);
            } else {
                strata::kernels::native_mmvq(kTypeQ6K, d_ref_weights, d_xq, d_ref12 + (size_t) h0 * kNOut, kNIn, kNOut, HT, cs);
            }
        }
        strata::kernels::argmax_rows(d_ref12, Ttot, kNOut, d_arg12, d_rout12, cs);
        CK(cudaStreamSynchronize(cs));
        std::vector<int32_t> h_rout12(Ttot), h_sout12(Ttot);
        std::vector<float> h_ref12((size_t) Ttot * kNOut), h_sp12((size_t) Ttot * kNOut);
        CK(cudaMemcpy(h_rout12.data(), d_rout12, (size_t) Ttot * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_ref12.data(), d_ref12, logits12_b, cudaMemcpyDeviceToHost));

        // Split head inside ONE CUDA Graph capturing both h0=0 (HT=8) and h0=8 (HT=4)
        CK(cudaMemsetAsync(d_sp12, 0, logits12_b, cs));
        CK(cudaMemsetAsync(d_sout12, 0xff, (size_t) Ttot * sizeof(int32_t), cs));
        CK(cudaMemsetAsync(d_snf12, 0xff, (size_t) Ttot * strata::kernels::kNonfiniteBlocks * sizeof(uint32_t), cs));
        CK(cudaStreamSynchronize(cs));
        CK(cudaStreamBeginCapture(cs, cudaStreamCaptureModeThreadLocal));
        for (int h0 = 0; h0 < Ttot; h0 += 8) {
            const int HT = std::min(Ttot - h0, 8);
            strata::kernels::native_quantize_q8_1(d_mix12 + (size_t) h0 * kNIn, d_xq, kNIn, HT, cs);
            split_head.run_verify_split(d_xq, d_xil, d_sp12, h0, HT, true, d_arg12, d_sout12 + h0,
                                        d_snf12 + (size_t) h0 * strata::kernels::kNonfiniteBlocks, cs);
        }
        cudaGraph_t gr12 = nullptr;
        CK(cudaStreamEndCapture(cs, &gr12));
        cudaGraphExec_t ex12 = nullptr;
        CK(cudaGraphInstantiate(&ex12, gr12, 0));
        CK(cudaGraphDestroy(gr12));
        CK(cudaGraphUpload(ex12, cs));
        for (int rep = 0; rep < 2; ++rep) CK(cudaGraphLaunch(ex12, cs));
        split_head.materialize_logits(d_sp12, Ttot, cs);
        CK(cudaStreamSynchronize(cs));
        CK(cudaGraphExecDestroy(ex12));

        CK(cudaMemcpy(h_sout12.data(), d_sout12, (size_t) Ttot * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_sp12.data(), d_sp12, logits12_b, cudaMemcpyDeviceToHost));
        if (std::memcmp(h_rout12.data(), h_sout12.data(), (size_t) Ttot * sizeof(int32_t)) != 0) {
            std::fprintf(stderr, "FAIL chunked graph T=12 argmax mismatch\n");
            return 1;
        }
        if (std::memcmp(h_ref12.data(), h_sp12.data(), logits12_b) != 0) {
            std::fprintf(stderr, "FAIL chunked graph T=12 materialized logits mismatch\n");
            return 1;
        }
        CK(cudaFree(d_mix12)); CK(cudaFree(d_ref12)); CK(cudaFree(d_sp12));
        CK(cudaFree(d_rout12)); CK(cudaFree(d_sout12));
        CK(cudaFree(d_rnf12)); CK(cudaFree(d_snf12)); CK(cudaFree(d_arg12));
    }

    // 3. Test NativeHead::run (T=1) exact bitwise parity
    {
        strata::kernels::native_quantize_q8_1(d_mixed, d_xq, kNIn, 1, cs);
        strata::kernels::native_mmvq(kTypeQ6K, d_ref_weights, d_xq, d_ref_logits, kNIn, kNOut, 1, cs);
        std::string herr;
        if (!split_head.run(d_mixed, d_split_logits, cs, herr)) {
            std::fprintf(stderr, "FAIL NativeHead::run: %s\n", herr.c_str());
            return 1;
        }
        CK(cudaStreamSynchronize(cs));
        std::vector<float> r1(kNOut), s1(kNOut);
        CK(cudaMemcpy(r1.data(), d_ref_logits, (size_t) kNOut * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(s1.data(), d_split_logits, (size_t) kNOut * sizeof(float), cudaMemcpyDeviceToHost));
        if (std::memcmp(r1.data(), s1.data(), (size_t) kNOut * sizeof(float)) != 0) {
            std::fprintf(stderr, "FAIL NativeHead::run T=1 bitwise mismatch\n");
            return 1;
        }
    }

    // 4. Test NativeHead::gather_rows across both halves (for MtpDrafter::bind)
    {
        const std::vector<int32_t> vocab = {0, 17, kNOut / 2 - 1, kNOut / 2, kNOut / 2 + 42, kNOut - 1};
        const size_t rb = split_head.row_bytes();
        uint8_t* d_gathered = nullptr;
        CK(cudaMalloc((void**) &d_gathered, vocab.size() * rb));
        std::string gerr;
        if (!split_head.gather_rows(vocab.data(), (int64_t) vocab.size(), 0, d_gathered, gerr)) {
            std::fprintf(stderr, "FAIL gather_rows: %s\n", gerr.c_str());
            return 1;
        }
        std::vector<uint8_t> h_gathered(vocab.size() * rb);
        CK(cudaMemcpy(h_gathered.data(), d_gathered, h_gathered.size(), cudaMemcpyDeviceToHost));
        CK(cudaFree(d_gathered));
        for (size_t i = 0; i < vocab.size(); ++i) {
            if (std::memcmp(h_gathered.data() + i * rb, h_weights.data() + (size_t) vocab[i] * rb, rb) != 0) {
                std::fprintf(stderr, "FAIL gather_rows mismatch at idx=%zu vocab=%d\n", i, vocab[i]);
                return 1;
            }
        }
    }

    // 5. Test non-finite (NaN) flag propagation from peer half via or_u32_rows
    {
        std::vector<uint8_t> h_nan_w = h_weights;
        // Inject fp16 qNaN (0x7e00) as block scale d in the peer half's first row (row = kNOut / 2)
        const size_t peer_row0_off = (size_t) (kNOut / 2) * (size_t) (kNIn / 256) * 210u;
        h_nan_w[peer_row0_off + 208u] = 0x00u;
        h_nan_w[peer_row0_off + 209u] = 0x7eu;
        strata::core::NativeHead nan_head;
        if (!strata::core::NativeHeadSplitTestPeer::init_split(nan_head, 0, 0, h_nan_w.data(), kTypeQ6K, kNIn, kNOut,
                                                               w_bytes)) {
            std::fprintf(stderr, "FAIL init nan_head\n");
            return 1;
        }
        const int T = 4;
        strata::kernels::native_quantize_q8_1(d_mixed, d_xq, kNIn, T, cs);
        CK(cudaMemsetAsync(d_split_nf, 0, (size_t) T * strata::kernels::kNonfiniteBlocks * sizeof(uint32_t), cs));
        nan_head.run_verify_split(d_xq, d_xil, d_split_logits, 0, T, true, d_arg_scratch, d_split_out, d_split_nf, cs);
        CK(cudaStreamSynchronize(cs));
        std::vector<uint32_t> h_nf((size_t) T * strata::kernels::kNonfiniteBlocks);
        CK(cudaMemcpy(h_nf.data(), d_split_nf, h_nf.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        for (int t = 0; t < T; ++t) {
            uint32_t any = 0u;
            for (int b = 0; b < (int) strata::kernels::kNonfiniteBlocks; ++b)
                any |= h_nf[(size_t) t * strata::kernels::kNonfiniteBlocks + (size_t) b];
            if (any == 0u) {
                std::fprintf(stderr, "FAIL peer NaN not propagated to m_nf_row for row t=%d\n", t);
                return 1;
            }
        }
        nan_head.unload();
    }

    CK(cudaStreamDestroy(cs));
    CK(cudaFree(d_ref_weights));
    CK(cudaFree(d_mixed));
    CK(cudaFree(d_xq));
    CK(cudaFree(d_xil));
    CK(cudaFree(d_ref_logits));
    CK(cudaFree(d_split_logits));
    CK(cudaFree(d_arg_scratch));
    CK(cudaFree(d_ref_out));
    CK(cudaFree(d_split_out));
    CK(cudaFree(d_ref_nf));
    CK(cudaFree(d_split_nf));
    split_head.unload();
    std::printf("PASS: split_head_host_parity_test (0-ULP direct + CUDA Graph T=1,2,4,8,12,16 + run + gather_rows)\n");
    return 0;
}
#else
int main() {
    std::printf("SKIP: split_head_host_parity_test (STRATA_Q4_OPT not defined)\n");
    return 77;
}
#endif
