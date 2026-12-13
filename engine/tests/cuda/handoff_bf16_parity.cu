// tests/cuda/handoff_bf16_parity.cu - Verification test for Path C BF16 inter-stage activation handoff
#include "strata/kernels/cuda/handoff_bf16.cuh"

#include <cuda_runtime.h>
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
#include <cuda_fp16.h>
#endif
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
#include "strata/core/conversation_snapshot.hpp"
#include "strata/prefill/gemm.hpp"
#include "strata/prefill/prefill.hpp"
#include <condition_variable>
#include <cstdlib>
#include <deque>
#include <future>
#include <mutex>
#include <string>
#include <thread>
#endif

namespace {

bool ok(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::printf("FAIL: %s: %s\n", what, cudaGetErrorString(e));
        return false;
    }
    return true;
}

uint16_t host_f32_to_bf16_rn(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t bias = ((u >> 16) & 1u) + 0x7fffu;
    return static_cast<uint16_t>((u + bias) >> 16);
}

float host_bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

bool check_shape_and_offsets(
    int64_t count,
    int src_offset,
    int dst_offset,
    cudaStream_t st,
    bool test_pinned_bounce,
    const char* label
) {
    const int64_t pad = 16;
    const int64_t total_f = count + pad * 2;
    std::vector<float> h_src_full((size_t) total_f, 0.0f);
    std::mt19937 rng(20261125u + (unsigned) count + (unsigned) src_offset * 17u);
    std::normal_distribution<float> nd(0.0f, 3.5f);

    float* h_src = h_src_full.data() + src_offset;
    for (int64_t i = 0; i < count; ++i) {
        h_src[i] = nd(rng);
    }
    if (count > 0) h_src[0] = 32768.0f;
    if (count > 5) h_src[5] = -65504.0f;
    if (count > 42) h_src[42] = 120.0f;
    if (count > 7) h_src[7] = -0.0f;

    float* d_src_base = nullptr;
    float* d_dst_base = nullptr;
    uint16_t* d_bf16_base = nullptr;
    uint16_t* h_pinned = nullptr;

    if (!ok(cudaMalloc((void**) &d_src_base, (size_t) total_f * sizeof(float)), "bf16 src") ||
        !ok(cudaMalloc((void**) &d_dst_base, (size_t) total_f * sizeof(float)), "bf16 dst") ||
        !ok(cudaMalloc((void**) &d_bf16_base, (size_t) total_f * sizeof(uint16_t)), "bf16 dev")) {
        return false;
    }
    if (test_pinned_bounce &&
        !ok(cudaHostAlloc((void**) &h_pinned, (size_t) count * sizeof(uint16_t),
                          cudaHostAllocMapped | cudaHostAllocPortable), "bf16 pinned")) {
        cudaFree(d_src_base); cudaFree(d_dst_base); cudaFree(d_bf16_base);
        return false;
    }

    cudaMemsetAsync(d_dst_base, 0xA5, (size_t) total_f * sizeof(float), st);
    cudaMemsetAsync(d_bf16_base, 0x5A, (size_t) total_f * sizeof(uint16_t), st);
    cudaMemcpyAsync(d_src_base, h_src_full.data(), (size_t) total_f * sizeof(float), cudaMemcpyHostToDevice, st);

    float* d_src = d_src_base + src_offset;
    uint16_t* d_bf16 = d_bf16_base + dst_offset;
    float* d_dst = d_dst_base + src_offset;

    strata::kernels::cuda::pack_activations_bf16(d_src, d_bf16, count, st);
    if (test_pinned_bounce && count > 0) {
        cudaMemcpyAsync(h_pinned, d_bf16, (size_t) count * sizeof(uint16_t), cudaMemcpyDeviceToHost, st);
        cudaMemsetAsync(d_bf16, 0, (size_t) count * sizeof(uint16_t), st);
        cudaMemcpyAsync(d_bf16, h_pinned, (size_t) count * sizeof(uint16_t), cudaMemcpyHostToDevice, st);
    }
    strata::kernels::cuda::unpack_activations_bf16(d_bf16, d_dst, count, st);

    if (!ok(cudaStreamSynchronize(st), "bf16 sync")) return false;

    std::vector<float> h_dst_full((size_t) total_f);
    std::vector<uint16_t> h_bf16_full((size_t) total_f);
    cudaMemcpy(h_dst_full.data(), d_dst_base, (size_t) total_f * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_bf16_full.data(), d_bf16_base, (size_t) total_f * sizeof(uint16_t), cudaMemcpyDeviceToHost);

    int mismatch = 0;
    double max_rel = 0.0;
    for (int64_t i = 0; i < count; ++i) {
        const uint16_t exp_b = host_f32_to_bf16_rn(h_src[i]);
        const uint16_t got_b = h_bf16_full[(size_t) (dst_offset + i)];
        const float exp_f = host_bf16_to_f32(exp_b);
        const float got_f = h_dst_full[(size_t) (src_offset + i)];
        uint32_t exp_bits = 0, got_bits = 0;
        std::memcpy(&exp_bits, &exp_f, 4);
        std::memcpy(&got_bits, &got_f, 4);
        if (exp_b != got_b || exp_bits != got_bits) {
            if (mismatch < 5) {
                std::printf("FAIL: %s idx=%lld exp_b=0x%04x got_b=0x%04x\n",
                            label, (long long) i, exp_b, got_b);
            }
            ++mismatch;
        }
        const float ax = std::fabs(h_src[i]);
        if (ax > 1e-6f) {
            const double rel = std::fabs((double) got_f - (double) h_src[i]) / (double) ax;
            if (rel > max_rel) max_rel = rel;
        }
    }

    // Check sentinels untouched around slice
    bool sentinel_ok = true;
    for (int64_t i = count + src_offset; i < total_f; ++i) {
        uint32_t bits = 0;
        std::memcpy(&bits, &h_dst_full[(size_t) i], 4);
        if (bits != 0xA5A5A5A5u) { sentinel_ok = false; break; }
    }
    for (int64_t i = count + dst_offset; i < total_f; ++i) {
        if (h_bf16_full[(size_t) i] != 0x5A5Au) { sentinel_ok = false; break; }
    }

    if (h_pinned) cudaFreeHost(h_pinned);
    cudaFree(d_src_base);
    cudaFree(d_dst_base);
    cudaFree(d_bf16_base);

    if (mismatch == 0 && sentinel_ok && max_rel <= 0.0045) {
        std::printf("PASS: %-24s count=%-7lld max_rel=%.6f (IEEE-754 RNE bit-exact)\n",
                    label, (long long) count, max_rel);
        return true;
    }
    std::printf("FAIL: %-24s count=%-7lld mismatch=%d sentinel_ok=%d max_rel=%.6f\n",
                label, (long long) count, mismatch, sentinel_ok ? 1 : 0, max_rel);
    return false;
}

}  // namespace

#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
namespace {

bool check_q8_shape(
    int64_t rows,
    int64_t D,
    int dst_byte_offset,
    int n_pieces,
    int n_hops,
    cudaStream_t st,
    const char* label
) {
    const int64_t count = rows * D;
    const size_t q8_row_b = strata::kernels::cuda::handoff_q8_row_bytes(D);
    const size_t q8_bytes = (size_t) rows * q8_row_b;
    const size_t pad_b = 64;

    std::vector<float> h_src((size_t) count, 0.0f);
    std::mt19937 rng(20261213u + (unsigned) count + (unsigned) dst_byte_offset * 31u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // Disparate norms across 4 HC branches (0.1, 1.0, 10.0, 100.0) when D == 8192
    const float branch_scale[4] = {0.1f, 1.0f, 10.0f, 100.0f};
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < D; ++c) {
            const float sc = (D == 8192) ? branch_scale[(c / 2048) & 3] : 3.5f;
            h_src[(size_t) (r * D + c)] = nd(rng) * sc;
        }
    }
    // Edge blocks: all-zero block, tiny subnormal block, outlier block
    if (count >= 128) {
        for (int i = 0; i < 32; ++i) h_src[i] = (i == 0) ? -0.0f : 0.0f;
        for (int i = 32; i < 64; ++i) h_src[i] = 1e-9f * (float) (i - 48);
        h_src[64] = 65504.0f;
        h_src[65] = -32768.0f;
        h_src[66] = 120.0f;
    }

    float* d_src = nullptr;
    float* d_dst = nullptr;
    uint8_t* d_q8_base = nullptr;
    uint8_t* h_pinned = nullptr;
    if (!ok(cudaMalloc((void**) &d_src, (size_t) count * sizeof(float)), "q8 src") ||
        !ok(cudaMalloc((void**) &d_dst, (size_t) count * sizeof(float)), "q8 dst") ||
        !ok(cudaMalloc((void**) &d_q8_base, q8_bytes + pad_b * 2), "q8 dev") ||
        !ok(cudaHostAlloc((void**) &h_pinned, q8_bytes, cudaHostAllocMapped | cudaHostAllocPortable), "q8 pinned")) {
        return false;
    }

    cudaMemsetAsync(d_dst, 0xA5, (size_t) count * sizeof(float), st);
    cudaMemsetAsync(d_q8_base, 0x5A, q8_bytes + pad_b * 2, st);
    cudaMemcpyAsync(d_src, h_src.data(), (size_t) count * sizeof(float), cudaMemcpyHostToDevice, st);

    uint8_t* d_q8 = d_q8_base + dst_byte_offset;
    float* d_cur = d_src;
    for (int hop = 0; hop < n_hops; ++hop) {
        strata::kernels::cuda::pack_activations_q8_0(d_cur, d_q8, count, st);
        if (n_pieces > 0) {
            const int64_t per = (rows + n_pieces - 1) / n_pieces;
            for (int i = 0; i < n_pieces; ++i) {
                const int64_t r0 = std::min<int64_t>(rows, (int64_t) i * per);
                const int64_t nr = std::min<int64_t>(rows, r0 + per) - r0;
                if (nr > 0) {
                    cudaMemcpyAsync(h_pinned + (size_t) r0 * q8_row_b, d_q8 + (size_t) r0 * q8_row_b,
                                    (size_t) nr * q8_row_b, cudaMemcpyDeviceToHost, st);
                }
            }
            cudaMemsetAsync(d_q8, 0, q8_bytes, st);
            for (int i = 0; i < n_pieces; ++i) {
                const int64_t r0 = std::min<int64_t>(rows, (int64_t) i * per);
                const int64_t nr = std::min<int64_t>(rows, r0 + per) - r0;
                if (nr > 0) {
                    cudaMemcpyAsync(d_q8 + (size_t) r0 * q8_row_b, h_pinned + (size_t) r0 * q8_row_b,
                                    (size_t) nr * q8_row_b, cudaMemcpyHostToDevice, st);
                }
            }
        }
        strata::kernels::cuda::unpack_activations_q8_0(d_q8, d_dst, count, st);
        d_cur = d_dst;
    }

    if (!ok(cudaStreamSynchronize(st), "q8 sync")) return false;

    std::vector<float> h_dst((size_t) count);
    std::vector<uint8_t> h_q8_full(q8_bytes + pad_b * 2);
    cudaMemcpy(h_dst.data(), d_dst, (size_t) count * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_q8_full.data(), d_q8_base, q8_bytes + pad_b * 2, cudaMemcpyDeviceToHost);

    bool sentinel_ok = true;
    for (int i = 0; i < dst_byte_offset; ++i) {
        if (h_q8_full[(size_t) i] != 0x5Au) { sentinel_ok = false; break; }
    }
    for (size_t i = (size_t) dst_byte_offset + q8_bytes; i < h_q8_full.size(); ++i) {
        if (h_q8_full[i] != 0x5Au) { sentinel_ok = false; break; }
    }

    // Verify per-block scale parity and exact zero-block decoding on 1-hop runs
    int scale_mismatch = 0;
    int zero_mismatch = 0;
    if (n_hops == 1) {
        const int64_t n_blocks = count / 32;
        for (int64_t blk = 0; blk < n_blocks; ++blk) {
            float amax = 0.0f;
            for (int lane = 0; lane < 32; ++lane) {
                amax = std::fmax(amax, std::fabs(h_src[(size_t) (blk * 32 + lane)]));
            }
            const float d_raw = std::fmin(amax * (1.0f / 127.0f), 65504.0f);
            const uint16_t exp_d = __half_as_ushort(__float2half_rn(d_raw));
            const size_t off = (size_t) dst_byte_offset + (size_t) blk * 34u;
            const uint16_t got_d = (uint16_t) h_q8_full[off] | ((uint16_t) h_q8_full[off + 1] << 8);
            if (exp_d != got_d) ++scale_mismatch;
        }
        if (count >= 128) {
            for (int i = 0; i < 32; ++i) {
                if (h_dst[(size_t) i] != 0.0f) ++zero_mismatch;
            }
        }
    }

    // Compute per-branch (or global) relative RMS error
    double worst_branch_rms = 0.0;
    const int n_branches = (D == 8192) ? 4 : 1;
    const int64_t b_dim = D / n_branches;
    for (int br = 0; br < n_branches; ++br) {
        double err2 = 0.0, ref2 = 0.0;
        for (int64_t r = 0; r < rows; ++r) {
            for (int64_t c = br * b_dim; c < (br + 1) * b_dim; ++c) {
                const int64_t idx = r * D + c;
                if (idx < 128 && count >= 128) continue; // skip synthetic edge blocks from RMS
                const double diff = (double) h_dst[(size_t) idx] - (double) h_src[(size_t) idx];
                err2 += diff * diff;
                ref2 += (double) h_src[(size_t) idx] * (double) h_src[(size_t) idx];
            }
        }
        const double rel_rms = (ref2 > 0.0) ? std::sqrt(err2 / ref2) : 0.0;
        if (rel_rms > worst_branch_rms) worst_branch_rms = rel_rms;
    }

    cudaFreeHost(h_pinned);
    cudaFree(d_src);
    cudaFree(d_dst);
    cudaFree(d_q8_base);

    const double rms_limit = (n_hops == 1) ? 0.0055 : 0.0095;
    const bool pass = sentinel_ok && scale_mismatch == 0 && zero_mismatch == 0 && worst_branch_rms <= rms_limit;
    std::printf("%s: %-28s rows=%-4lld D=%-4lld hops=%d rel_rms=%.6f (scale_mm=%d zero_mm=%d sentinel=%d)\n",
                pass ? "PASS" : "FAIL", label, (long long) rows, (long long) D, n_hops,
                worst_branch_rms, scale_mismatch, zero_mismatch, sentinel_ok ? 1 : 0);
    return pass;
}

bool check_double_buf_2stream_protocol(cudaStream_t cs, const char* label) {
    // Exercise the exact 2-stream (cs + copy) double-buffered slice send + recv protocol for both BF16 and Q8_0
    cudaStream_t copy = nullptr;
    if (!ok(cudaStreamCreate(&copy), "db copy stream")) return false;
    cudaEvent_t ev_pack[2] = {}, ev_d2h[2] = {}, ev_h2d[2] = {}, ev_unpack[2] = {};
    for (int b = 0; b < 2; ++b) {
        if (!ok(cudaEventCreateWithFlags(&ev_pack[b], cudaEventDisableTiming), "ev_pack") ||
            !ok(cudaEventCreateWithFlags(&ev_d2h[b], cudaEventDisableTiming), "ev_d2h") ||
            !ok(cudaEventCreateWithFlags(&ev_h2d[b], cudaEventDisableTiming), "ev_h2d") ||
            !ok(cudaEventCreateWithFlags(&ev_unpack[b], cudaEventDisableTiming), "ev_unpack")) {
            return false;
        }
    }

    const int64_t rows = 256;
    const int64_t D = 8192;
    const int64_t step_cap = 32; // 8 slices exercising full double-buffer wraparound
    const int64_t count = rows * D;
    const size_t q8_row_b = strata::kernels::cuda::handoff_q8_row_bytes(D);

    std::vector<float> h_src((size_t) count);
    std::mt19937 rng(20261214u);
    std::normal_distribution<float> nd(0.0f, 2.5f);
    for (int64_t i = 0; i < count; ++i) h_src[(size_t) i] = nd(rng);

    float *d_src = nullptr, *d_dst = nullptr;
    uint16_t *d_bf16 = nullptr, *h_bf16 = nullptr;
    uint8_t *d_q8 = nullptr, *h_q8 = nullptr;
    if (!ok(cudaMalloc((void**) &d_src, (size_t) count * sizeof(float)), "db src") ||
        !ok(cudaMalloc((void**) &d_dst, (size_t) count * sizeof(float)), "db dst") ||
        !ok(cudaMalloc((void**) &d_bf16, (size_t) (2 * step_cap * D) * sizeof(uint16_t)), "db bf16") ||
        !ok(cudaHostAlloc((void**) &h_bf16, (size_t) count * sizeof(uint16_t), cudaHostAllocPortable), "db h_bf16") ||
        !ok(cudaMalloc((void**) &d_q8, (size_t) (2 * step_cap) * q8_row_b), "db q8") ||
        !ok(cudaHostAlloc((void**) &h_q8, (size_t) rows * q8_row_b, cudaHostAllocPortable), "db h_q8")) {
        return false;
    }

    cudaMemcpyAsync(d_src, h_src.data(), (size_t) count * sizeof(float), cudaMemcpyHostToDevice, cs);
    uint16_t* bf16_db[2] = {d_bf16, d_bf16 + (size_t) step_cap * D};
    uint8_t* q8_db[2] = {d_q8, d_q8 + (size_t) step_cap * q8_row_b};

    int slot = 0;
    bool d2h_pend[2] = {false, false}, unpack_pend[2] = {false, false};

    // 1. BF16 double-buffered send then recv (testing send->recv transition too)
    for (int64_t off = 0; off < rows; off += step_cap) {
        const int64_t step = std::min(step_cap, rows - off);
        const int b = slot; slot ^= 1;
        if (d2h_pend[b]) { cudaStreamWaitEvent(cs, ev_d2h[b], 0); d2h_pend[b] = false; }
        unpack_pend[b] = false;
        strata::kernels::cuda::pack_activations_bf16(d_src + off * D, bf16_db[b], step * D, cs);
        cudaEventRecord(ev_pack[b], cs);
        cudaStreamWaitEvent(copy, ev_pack[b], 0);
        cudaMemcpyAsync(h_bf16 + off * D, bf16_db[b], (size_t) step * D * sizeof(uint16_t), cudaMemcpyDeviceToHost, copy);
        cudaEventRecord(ev_d2h[b], copy);
        d2h_pend[b] = true;
    }
    for (int64_t off = 0; off < rows; off += step_cap) {
        const int64_t step = std::min(step_cap, rows - off);
        const int b = slot; slot ^= 1;
        if (unpack_pend[b]) { cudaStreamWaitEvent(copy, ev_unpack[b], 0); unpack_pend[b] = false; }
        d2h_pend[b] = false;
        cudaMemcpyAsync(bf16_db[b], h_bf16 + off * D, (size_t) step * D * sizeof(uint16_t), cudaMemcpyHostToDevice, copy);
        cudaEventRecord(ev_h2d[b], copy);
        cudaStreamWaitEvent(cs, ev_h2d[b], 0);
        strata::kernels::cuda::unpack_activations_bf16(bf16_db[b], d_dst + off * D, step * D, cs);
        cudaEventRecord(ev_unpack[b], cs);
        unpack_pend[b] = true;
    }
    cudaStreamSynchronize(cs);
    cudaStreamSynchronize(copy);

    std::vector<float> h_dst((size_t) count);
    cudaMemcpy(h_dst.data(), d_dst, (size_t) count * sizeof(float), cudaMemcpyDeviceToHost);
    int bf16_mm = 0;
    for (int64_t i = 0; i < count; ++i) {
        const float exp_f = host_bf16_to_f32(host_f32_to_bf16_rn(h_src[(size_t) i]));
        uint32_t eb = 0, gb = 0;
        std::memcpy(&eb, &exp_f, 4);
        std::memcpy(&gb, &h_dst[(size_t) i], 4);
        if (eb != gb) ++bf16_mm;
    }

    // 2. Q8_0 double-buffered send then recv
    d2h_pend[0] = d2h_pend[1] = unpack_pend[0] = unpack_pend[1] = false;
    slot = 0;
    for (int64_t off = 0; off < rows; off += step_cap) {
        const int64_t step = std::min(step_cap, rows - off);
        const int b = slot; slot ^= 1;
        if (d2h_pend[b]) { cudaStreamWaitEvent(cs, ev_d2h[b], 0); d2h_pend[b] = false; }
        unpack_pend[b] = false;
        strata::kernels::cuda::pack_activations_q8_0(d_src + off * D, q8_db[b], step * D, cs);
        cudaEventRecord(ev_pack[b], cs);
        cudaStreamWaitEvent(copy, ev_pack[b], 0);
        cudaMemcpyAsync(h_q8 + (size_t) off * q8_row_b, q8_db[b], (size_t) step * q8_row_b, cudaMemcpyDeviceToHost, copy);
        cudaEventRecord(ev_d2h[b], copy);
        d2h_pend[b] = true;
    }
    for (int64_t off = 0; off < rows; off += step_cap) {
        const int64_t step = std::min(step_cap, rows - off);
        const int b = slot; slot ^= 1;
        if (unpack_pend[b]) { cudaStreamWaitEvent(copy, ev_unpack[b], 0); unpack_pend[b] = false; }
        d2h_pend[b] = false;
        cudaMemcpyAsync(q8_db[b], h_q8 + (size_t) off * q8_row_b, (size_t) step * q8_row_b, cudaMemcpyHostToDevice, copy);
        cudaEventRecord(ev_h2d[b], copy);
        cudaStreamWaitEvent(cs, ev_h2d[b], 0);
        strata::kernels::cuda::unpack_activations_q8_0(q8_db[b], d_dst + off * D, step * D, cs);
        cudaEventRecord(ev_unpack[b], cs);
        unpack_pend[b] = true;
    }
    cudaStreamSynchronize(cs);
    cudaStreamSynchronize(copy);
    cudaMemcpy(h_dst.data(), d_dst, (size_t) count * sizeof(float), cudaMemcpyDeviceToHost);

    double err2 = 0.0, ref2 = 0.0;
    for (int64_t i = 0; i < count; ++i) {
        const double diff = (double) h_dst[(size_t) i] - (double) h_src[(size_t) i];
        err2 += diff * diff;
        ref2 += (double) h_src[(size_t) i] * (double) h_src[(size_t) i];
    }
    const double q8_rms = std::sqrt(err2 / ref2);

    for (int b = 0; b < 2; ++b) {
        cudaEventDestroy(ev_pack[b]);
        cudaEventDestroy(ev_d2h[b]);
        cudaEventDestroy(ev_h2d[b]);
        cudaEventDestroy(ev_unpack[b]);
    }
    cudaStreamDestroy(copy);
    cudaFreeHost(h_bf16);
    cudaFreeHost(h_q8);
    cudaFree(d_src);
    cudaFree(d_dst);
    cudaFree(d_bf16);
    cudaFree(d_q8);

    const bool pass = (bf16_mm == 0) && (q8_rms <= 0.0055);
    std::printf("%s: %-28s bf16_mm=%d q8_rel_rms=%.6f\n",
                pass ? "PASS" : "FAIL", label, bf16_mm, q8_rms);
    return pass;
}

bool check_async_pp4_3stream_protocol(cudaStream_t cs, const char* label) {
    // Exercise the exact STRATA_QWEN4_PF_ASYNC_PP4=1 3-stream (cs + d2h_side + h2d_side)
    // event-only multi-chunk ping-pong handoff with zero intermediate host syncs,
    // verifying 0-ULP bitwise identity against single-stream synchronous Q8_0 and BF16.
    cudaStream_t d2h_side = nullptr, h2d_side = nullptr;
    if (!ok(cudaStreamCreateWithFlags(&d2h_side, cudaStreamNonBlocking), "pp4 d2h_side") ||
        !ok(cudaStreamCreateWithFlags(&h2d_side, cudaStreamNonBlocking), "pp4 h2d_side")) return false;
    cudaEvent_t ev_pack_done = nullptr, ev_h2d_ready = nullptr, ev_unpack_done = nullptr;
    cudaEvent_t ev_ready[2] = {}, ev_consumed[2] = {};
    cudaEvent_t ev_piece[2][4] = {};
    auto mk = [](cudaEvent_t& e) { return cudaEventCreateWithFlags(&e, cudaEventDisableTiming) == cudaSuccess; };
    if (!mk(ev_pack_done) || !mk(ev_h2d_ready) || !mk(ev_unpack_done) ||
        !mk(ev_ready[0]) || !mk(ev_ready[1]) || !mk(ev_consumed[0]) || !mk(ev_consumed[1])) return false;
    for (int b = 0; b < 2; ++b)
        for (int i = 0; i < 4; ++i)
            if (!mk(ev_piece[b][i])) return false;

    const int n_chunks = 8;
    const int64_t T = 64, D = 8192, count = T * D;
    const int pieces = 4;
    const size_t q8_row_b = strata::kernels::cuda::handoff_q8_row_bytes(D);
    const size_t q8_chunk_b = (size_t) T * q8_row_b;
    const size_t bf16_chunk_b = (size_t) count * sizeof(uint16_t);

    std::vector<std::vector<float>> h_in(n_chunks, std::vector<float>((size_t) count));
    std::mt19937 rng(20261213u);
    std::normal_distribution<float> nd(0.0f, 3.0f);
    for (int k = 0; k < n_chunks; ++k)
        for (int64_t i = 0; i < count; ++i) h_in[k][(size_t) i] = nd(rng);

    float *d_in_all = nullptr, *d_out_all = nullptr, *d_ref_all = nullptr;
    uint8_t *d_q8_send = nullptr, *d_q8_recv = nullptr, *h_q8[2] = {};
    uint16_t *d_bf_send = nullptr, *d_bf_recv = nullptr, *h_bf[2] = {};
    if (!ok(cudaMalloc((void**) &d_in_all, (size_t) n_chunks * (size_t) count * 4), "pp4 d_in") ||
        !ok(cudaMalloc((void**) &d_out_all, (size_t) n_chunks * (size_t) count * 4), "pp4 d_out") ||
        !ok(cudaMalloc((void**) &d_ref_all, (size_t) n_chunks * (size_t) count * 4), "pp4 d_ref") ||
        !ok(cudaMalloc((void**) &d_q8_send, q8_chunk_b), "pp4 q8_send") ||
        !ok(cudaMalloc((void**) &d_q8_recv, q8_chunk_b), "pp4 q8_recv") ||
        !ok(cudaHostAlloc((void**) &h_q8[0], q8_chunk_b, cudaHostAllocPortable), "pp4 h_q8_0") ||
        !ok(cudaHostAlloc((void**) &h_q8[1], q8_chunk_b, cudaHostAllocPortable), "pp4 h_q8_1") ||
        !ok(cudaMalloc((void**) &d_bf_send, bf16_chunk_b), "pp4 bf_send") ||
        !ok(cudaMalloc((void**) &d_bf_recv, bf16_chunk_b), "pp4 bf_recv") ||
        !ok(cudaHostAlloc((void**) &h_bf[0], bf16_chunk_b, cudaHostAllocPortable), "pp4 h_bf_0") ||
        !ok(cudaHostAlloc((void**) &h_bf[1], bf16_chunk_b, cudaHostAllocPortable), "pp4 h_bf_1")) return false;

    for (int k = 0; k < n_chunks; ++k) {
        cudaMemcpy(d_in_all + (size_t) k * count, h_in[k].data(), (size_t) count * 4, cudaMemcpyHostToDevice);
    }

    // Q8_0: synchronous single-stream reference
    for (int k = 0; k < n_chunks; ++k) {
        strata::kernels::cuda::pack_activations_q8_0(d_in_all + (size_t) k * count, d_q8_send, count, cs);
        strata::kernels::cuda::unpack_activations_q8_0(d_q8_send, d_ref_all + (size_t) k * count, count, cs);
    }
    cudaStreamSynchronize(cs);

    // Q8_0: 3-stream async PP4 protocol (zero host syncs across all 8 chunks)
    bool side_used = false, unpack_pend = false, consumed_pend[2] = {false, false};
    int buf = 0;
    for (int k = 0; k < n_chunks; ++k) {
        if (side_used) cudaStreamWaitEvent(cs, ev_ready[buf ^ 1], 0);
        strata::kernels::cuda::pack_activations_q8_0(d_in_all + (size_t) k * count, d_q8_send, count, cs);
        cudaEventRecord(ev_pack_done, cs);
        cudaStreamWaitEvent(d2h_side, ev_pack_done, 0);
        if (consumed_pend[buf]) {
            cudaStreamWaitEvent(d2h_side, ev_consumed[buf], 0);
            consumed_pend[buf] = false;
        }
        for (int i = 0; i < pieces; ++i) {
            const int64_t r0 = (T * i) / pieces, nr = (T * (i + 1)) / pieces - r0;
            cudaMemcpyAsync(h_q8[buf] + (size_t) r0 * q8_row_b, d_q8_send + (size_t) r0 * q8_row_b,
                            (size_t) nr * q8_row_b, cudaMemcpyDeviceToHost, d2h_side);
            cudaEventRecord(ev_piece[buf][i], d2h_side);
        }
        cudaEventRecord(ev_ready[buf], d2h_side);
        side_used = true;

        // Consumer side (overlapped on h2d_side)
        if (unpack_pend) {
            cudaStreamWaitEvent(h2d_side, ev_unpack_done, 0);
            unpack_pend = false;
        }
        for (int i = 0; i < pieces; ++i) {
            const int64_t r0 = (T * i) / pieces, nr = (T * (i + 1)) / pieces - r0;
            cudaStreamWaitEvent(h2d_side, ev_piece[buf][i], 0);
            cudaMemcpyAsync(d_q8_recv + (size_t) r0 * q8_row_b, h_q8[buf] + (size_t) r0 * q8_row_b,
                            (size_t) nr * q8_row_b, cudaMemcpyHostToDevice, h2d_side);
        }
        cudaEventRecord(ev_h2d_ready, h2d_side);
        cudaEventRecord(ev_consumed[buf], h2d_side);
        consumed_pend[buf] = true;
        cudaStreamWaitEvent(cs, ev_h2d_ready, 0);
        strata::kernels::cuda::unpack_activations_q8_0(d_q8_recv, d_out_all + (size_t) k * count, count, cs);
        cudaEventRecord(ev_unpack_done, cs);
        unpack_pend = true;
        buf ^= 1;
    }
    cudaStreamSynchronize(h2d_side);
    cudaStreamSynchronize(cs);
    cudaStreamSynchronize(d2h_side);

    std::vector<uint32_t> h_got((size_t) n_chunks * count), h_ref((size_t) n_chunks * count);
    cudaMemcpy(h_got.data(), d_out_all, h_got.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_ref.data(), d_ref_all, h_ref.size() * 4, cudaMemcpyDeviceToHost);
    int q8_bit_mm = 0;
    for (size_t i = 0; i < h_got.size(); ++i) if (h_got[i] != h_ref[i]) ++q8_bit_mm;

    // BF16: synchronous single-stream reference
    for (int k = 0; k < n_chunks; ++k) {
        strata::kernels::cuda::pack_activations_bf16(d_in_all + (size_t) k * count, d_bf_send, count, cs);
        strata::kernels::cuda::unpack_activations_bf16(d_bf_send, d_ref_all + (size_t) k * count, count, cs);
    }
    cudaStreamSynchronize(cs);

    // BF16: 3-stream async PP4 protocol
    side_used = false; unpack_pend = false; consumed_pend[0] = consumed_pend[1] = false; buf = 0;
    for (int k = 0; k < n_chunks; ++k) {
        if (side_used) cudaStreamWaitEvent(cs, ev_ready[buf ^ 1], 0);
        strata::kernels::cuda::pack_activations_bf16(d_in_all + (size_t) k * count, d_bf_send, count, cs);
        cudaEventRecord(ev_pack_done, cs);
        cudaStreamWaitEvent(d2h_side, ev_pack_done, 0);
        if (consumed_pend[buf]) {
            cudaStreamWaitEvent(d2h_side, ev_consumed[buf], 0);
            consumed_pend[buf] = false;
        }
        for (int i = 0; i < pieces; ++i) {
            const int64_t r0 = (T * i) / pieces, nr = (T * (i + 1)) / pieces - r0;
            cudaMemcpyAsync(h_bf[buf] + (size_t) r0 * D, d_bf_send + (size_t) r0 * D,
                            (size_t) nr * D * sizeof(uint16_t), cudaMemcpyDeviceToHost, d2h_side);
            cudaEventRecord(ev_piece[buf][i], d2h_side);
        }
        cudaEventRecord(ev_ready[buf], d2h_side);
        side_used = true;

        if (unpack_pend) {
            cudaStreamWaitEvent(h2d_side, ev_unpack_done, 0);
            unpack_pend = false;
        }
        for (int i = 0; i < pieces; ++i) {
            const int64_t r0 = (T * i) / pieces, nr = (T * (i + 1)) / pieces - r0;
            cudaStreamWaitEvent(h2d_side, ev_piece[buf][i], 0);
            cudaMemcpyAsync(d_bf_recv + (size_t) r0 * D, h_bf[buf] + (size_t) r0 * D,
                            (size_t) nr * D * sizeof(uint16_t), cudaMemcpyHostToDevice, h2d_side);
        }
        cudaEventRecord(ev_h2d_ready, h2d_side);
        cudaEventRecord(ev_consumed[buf], h2d_side);
        consumed_pend[buf] = true;
        cudaStreamWaitEvent(cs, ev_h2d_ready, 0);
        strata::kernels::cuda::unpack_activations_bf16(d_bf_recv, d_out_all + (size_t) k * count, count, cs);
        cudaEventRecord(ev_unpack_done, cs);
        unpack_pend = true;
        buf ^= 1;
    }
    cudaStreamSynchronize(h2d_side);
    cudaStreamSynchronize(cs);
    cudaStreamSynchronize(d2h_side);

    cudaMemcpy(h_got.data(), d_out_all, h_got.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_ref.data(), d_ref_all, h_ref.size() * 4, cudaMemcpyDeviceToHost);
    int bf_bit_mm = 0;
    for (size_t i = 0; i < h_got.size(); ++i) if (h_got[i] != h_ref[i]) ++bf_bit_mm;

    for (int b = 0; b < 2; ++b) {
        for (int i = 0; i < 4; ++i) cudaEventDestroy(ev_piece[b][i]);
        cudaEventDestroy(ev_ready[b]);
        cudaEventDestroy(ev_consumed[b]);
        cudaFreeHost(h_q8[b]);
        cudaFreeHost(h_bf[b]);
    }
    cudaEventDestroy(ev_pack_done);
    cudaEventDestroy(ev_h2d_ready);
    cudaEventDestroy(ev_unpack_done);
    cudaStreamDestroy(d2h_side);
    cudaStreamDestroy(h2d_side);
    cudaFree(d_in_all);
    cudaFree(d_out_all);
    cudaFree(d_ref_all);
    cudaFree(d_q8_send);
    cudaFree(d_q8_recv);
    cudaFree(d_bf_send);
    cudaFree(d_bf_recv);

    const bool pass = (q8_bit_mm == 0) && (bf_bit_mm == 0);
    std::printf("%s: %-28s chunks=%d q8_0ulp_mm=%d bf16_0ulp_mm=%d\n",
                pass ? "PASS" : "FAIL", label, n_chunks, q8_bit_mm, bf_bit_mm);
    return pass;
}

bool check_pf6_pipeline_overlap_protocol(cudaStream_t prod_cs, const char* label) {
    // Exercise the exact STRATA_QWEN4_PF_PIPELINE_OVERLAP=1 protocol:
    // (1) 4-stream (prod_cs + prod_d2h + cons_h2d + cons_cs) producer-side piece-by-piece H2D prefetch
    //     into double-buffered device recv slots d_q8_recv[2] with per-slot ready/unpack events,
    // (2) last-stage double-buffered D2D R snapshot d_cb_R[2] + async FIFO worker thread verifying
    //     0-ULP bitwise identity across all 8 chunks with zero data races under compute-sanitizer.
    cudaStream_t prod_d2h = nullptr, cons_h2d = nullptr, cons_cs = nullptr;
    if (!ok(cudaStreamCreateWithFlags(&prod_d2h, cudaStreamNonBlocking), "pf6 prod_d2h") ||
        !ok(cudaStreamCreateWithFlags(&cons_h2d, cudaStreamNonBlocking), "pf6 cons_h2d") ||
        !ok(cudaStreamCreateWithFlags(&cons_cs, cudaStreamNonBlocking), "pf6 cons_cs")) return false;
    cudaEvent_t ev_pack_done = nullptr;
    cudaEvent_t ev_ready[2] = {}, ev_consumed[2] = {};
    cudaEvent_t ev_h2d_ready[2] = {}, ev_unpack_done[2] = {}, ev_cb_snap[2] = {};
    cudaEvent_t ev_piece[2][4] = {};
    auto mk = [](cudaEvent_t& e) { return cudaEventCreateWithFlags(&e, cudaEventDisableTiming) == cudaSuccess; };
    if (!mk(ev_pack_done)) return false;
    for (int b = 0; b < 2; ++b) {
        if (!mk(ev_ready[b]) || !mk(ev_consumed[b]) || !mk(ev_h2d_ready[b]) ||
            !mk(ev_unpack_done[b]) || !mk(ev_cb_snap[b])) return false;
        for (int i = 0; i < 4; ++i)
            if (!mk(ev_piece[b][i])) return false;
    }

    const int n_chunks = 8;
    const int64_t T = 64, D = 8192, count = T * D;
    const int pieces = 4;
    const size_t q8_row_b = strata::kernels::cuda::handoff_q8_row_bytes(D);
    const size_t q8_chunk_b = (size_t) T * q8_row_b;
    const size_t r_chunk_b = (size_t) count * sizeof(float);

    std::vector<std::vector<float>> h_in(n_chunks, std::vector<float>((size_t) count));
    std::mt19937 rng(20261214u);
    std::normal_distribution<float> nd(0.0f, 3.0f);
    for (int k = 0; k < n_chunks; ++k)
        for (int64_t i = 0; i < count; ++i) h_in[k][(size_t) i] = nd(rng);

    float *d_in_all = nullptr, *d_ref_all = nullptr, *d_R = nullptr;
    float *d_cb_R[2] = {};
    uint8_t *d_q8_send = nullptr, *d_q8_recv[2] = {}, *h_q8[2] = {};
    if (!ok(cudaMalloc((void**) &d_in_all, (size_t) n_chunks * r_chunk_b), "pf6 d_in") ||
        !ok(cudaMalloc((void**) &d_ref_all, (size_t) n_chunks * r_chunk_b), "pf6 d_ref") ||
        !ok(cudaMalloc((void**) &d_R, r_chunk_b), "pf6 d_R") ||
        !ok(cudaMalloc((void**) &d_cb_R[0], r_chunk_b), "pf6 cb_R0") ||
        !ok(cudaMalloc((void**) &d_cb_R[1], r_chunk_b), "pf6 cb_R1") ||
        !ok(cudaMalloc((void**) &d_q8_send, q8_chunk_b), "pf6 q8_send") ||
        !ok(cudaMalloc((void**) &d_q8_recv[0], q8_chunk_b), "pf6 q8_recv0") ||
        !ok(cudaMalloc((void**) &d_q8_recv[1], q8_chunk_b), "pf6 q8_recv1") ||
        !ok(cudaHostAlloc((void**) &h_q8[0], q8_chunk_b, cudaHostAllocPortable), "pf6 h_q8_0") ||
        !ok(cudaHostAlloc((void**) &h_q8[1], q8_chunk_b, cudaHostAllocPortable), "pf6 h_q8_1")) return false;

    for (int k = 0; k < n_chunks; ++k) {
        cudaMemcpy(d_in_all + (size_t) k * count, h_in[k].data(), r_chunk_b, cudaMemcpyHostToDevice);
    }

    // Synchronous single-stream reference
    for (int k = 0; k < n_chunks; ++k) {
        strata::kernels::cuda::pack_activations_q8_0(d_in_all + (size_t) k * count, d_q8_send, count, prod_cs);
        strata::kernels::cuda::unpack_activations_q8_0(d_q8_send, d_ref_all + (size_t) k * count, count, prod_cs);
    }
    cudaStreamSynchronize(prod_cs);
    std::vector<uint32_t> h_ref((size_t) n_chunks * (size_t) count);
    cudaMemcpy(h_ref.data(), d_ref_all, h_ref.size() * 4, cudaMemcpyDeviceToHost);

    // FIFO worker thread mimicking HandWorker for last-stage async on_chunk
    std::mutex cb_mu;
    std::condition_variable cb_cv;
    std::deque<std::packaged_task<bool()>> cb_jobs;
    bool cb_stop = false;
    int cur_dev = 0;
    cudaGetDevice(&cur_dev);
    std::thread cb_th([&] {
        cudaSetDevice(cur_dev);
        for (;;) {
            std::packaged_task<bool()> job;
            {
                std::unique_lock<std::mutex> lk(cb_mu);
                cb_cv.wait(lk, [&] { return cb_stop || !cb_jobs.empty(); });
                if (cb_jobs.empty()) return;
                job = std::move(cb_jobs.front());
                cb_jobs.pop_front();
            }
            job();
        }
    });
    auto submit_cb = [&](std::packaged_task<bool()> job) {
        std::future<bool> f = job.get_future();
        {
            std::lock_guard<std::mutex> lk(cb_mu);
            cb_jobs.push_back(std::move(job));
        }
        cb_cv.notify_one();
        return f;
    };

    std::vector<uint32_t> h_got((size_t) n_chunks * (size_t) count, 0u);
    std::future<bool> cb_fut[2];
    int cb_slot = 0;
    bool side_used = false, consumed_pend[2] = {false, false}, unpack_pend[2] = {false, false};
    int buf = 0;
    bool cb_all_ok = true;

    for (int k = 0; k < n_chunks; ++k) {
        // Producer stage: pack + D2H + producer-side H2D prefetch into d_q8_recv[buf]
        if (side_used) cudaStreamWaitEvent(prod_cs, ev_ready[buf ^ 1], 0);
        strata::kernels::cuda::pack_activations_q8_0(d_in_all + (size_t) k * count, d_q8_send, count, prod_cs);
        cudaEventRecord(ev_pack_done, prod_cs);
        cudaStreamWaitEvent(prod_d2h, ev_pack_done, 0);
        if (consumed_pend[buf]) {
            cudaStreamWaitEvent(prod_d2h, ev_consumed[buf], 0);
            consumed_pend[buf] = false;
        }
        for (int i = 0; i < pieces; ++i) {
            const int64_t r0 = (T * i) / pieces, nr = (T * (i + 1)) / pieces - r0;
            cudaMemcpyAsync(h_q8[buf] + (size_t) r0 * q8_row_b, d_q8_send + (size_t) r0 * q8_row_b,
                            (size_t) nr * q8_row_b, cudaMemcpyDeviceToHost, prod_d2h);
            cudaEventRecord(ev_piece[buf][i], prod_d2h);
        }
        cudaEventRecord(ev_ready[buf], prod_d2h);
        side_used = true;

        // Producer-side H2D prefetch into consumer's double-buffered d_q8_recv[buf]
        if (unpack_pend[buf]) {
            cudaStreamWaitEvent(cons_h2d, ev_unpack_done[buf], 0);
            unpack_pend[buf] = false;
        }
        for (int i = 0; i < pieces; ++i) {
            const int64_t r0 = (T * i) / pieces, nr = (T * (i + 1)) / pieces - r0;
            cudaStreamWaitEvent(cons_h2d, ev_piece[buf][i], 0);
            cudaMemcpyAsync(d_q8_recv[buf] + (size_t) r0 * q8_row_b, h_q8[buf] + (size_t) r0 * q8_row_b,
                            (size_t) nr * q8_row_b, cudaMemcpyHostToDevice, cons_h2d);
        }
        cudaEventRecord(ev_h2d_ready[buf], cons_h2d);
        cudaEventRecord(ev_consumed[buf], cons_h2d);
        consumed_pend[buf] = true;

        // Consumer stage: wait on prefetched slot, unpack into d_R, snapshot d_R -> d_cb_R[cb_slot], offload callback
        cudaStreamWaitEvent(cons_cs, ev_h2d_ready[buf], 0);
        strata::kernels::cuda::unpack_activations_q8_0(d_q8_recv[buf], d_R, count, cons_cs);
        cudaEventRecord(ev_unpack_done[buf], cons_cs);
        unpack_pend[buf] = true;

        if (cb_fut[cb_slot].valid()) cb_all_ok &= cb_fut[cb_slot].get();
        cudaMemcpyAsync(d_cb_R[cb_slot], d_R, r_chunk_b, cudaMemcpyDeviceToDevice, cons_cs);
        cudaEventRecord(ev_cb_snap[cb_slot], cons_cs);
        float* snap_ptr = d_cb_R[cb_slot];
        cudaEvent_t snap_ev = ev_cb_snap[cb_slot];
        cb_fut[cb_slot] = submit_cb(std::packaged_task<bool()>([snap_ptr, snap_ev, k, count, r_chunk_b, &h_got] {
            if (cudaEventSynchronize(snap_ev) != cudaSuccess) return false;
            return cudaMemcpy(h_got.data() + (size_t) k * count, snap_ptr, r_chunk_b, cudaMemcpyDeviceToHost) == cudaSuccess;
        }));
        cb_slot ^= 1;
        buf ^= 1;
    }

    for (int s = 0; s < 2; ++s) {
        const int ord = (cb_slot + s) & 1;
        if (cb_fut[ord].valid()) cb_all_ok &= cb_fut[ord].get();
    }
    {
        std::lock_guard<std::mutex> lk(cb_mu);
        cb_stop = true;
    }
    cb_cv.notify_one();
    cb_th.join();

    cudaStreamSynchronize(cons_h2d);
    cudaStreamSynchronize(cons_cs);
    cudaStreamSynchronize(prod_d2h);
    cudaStreamSynchronize(prod_cs);

    int bit_mm = 0;
    for (size_t i = 0; i < h_got.size(); ++i) if (h_got[i] != h_ref[i]) ++bit_mm;

    for (int b = 0; b < 2; ++b) {
        for (int i = 0; i < 4; ++i) cudaEventDestroy(ev_piece[b][i]);
        cudaEventDestroy(ev_ready[b]);
        cudaEventDestroy(ev_consumed[b]);
        cudaEventDestroy(ev_h2d_ready[b]);
        cudaEventDestroy(ev_unpack_done[b]);
        cudaEventDestroy(ev_cb_snap[b]);
        cudaFreeHost(h_q8[b]);
        cudaFree(d_q8_recv[b]);
        cudaFree(d_cb_R[b]);
    }
    cudaEventDestroy(ev_pack_done);
    cudaStreamDestroy(prod_d2h);
    cudaStreamDestroy(cons_h2d);
    cudaStreamDestroy(cons_cs);
    cudaFree(d_in_all);
    cudaFree(d_ref_all);
    cudaFree(d_R);
    cudaFree(d_q8_send);

    const bool pass = cb_all_ok && (bit_mm == 0);
    std::printf("%s: %-28s chunks=%d cb_ok=%d pf6_0ulp_mm=%d\n",
                pass ? "PASS" : "FAIL", label, n_chunks, cb_all_ok ? 1 : 0, bit_mm);
    return pass;
}

void set_pf7_env(const char* name, const char* val) {
#if defined(_WIN32)
    _putenv_s(name, val ? val : "");
#else
    if (val) setenv(name, val, 1);
    else unsetenv(name);
#endif
}

bool check_pf7_pool_barriers_0ulp(cudaStream_t st, const char* label) {
    int dev = 0;
    if (!ok(cudaGetDevice(&dev), "pf7 getDevice")) return false;

    // 1. CopyHandlePool prewarm: 0 B visible user VRAM delta + ready on a fresh worker thread
    size_t free_before = 0, total_b = 0, free_after = 0;
    (void) cudaMemGetInfo(&free_before, &total_b);
    strata::core::conversation_prewarm_copy_handles(dev, 3);
    (void) cudaMemGetInfo(&free_after, &total_b);
    bool fresh_thread_ready = false;
    std::thread probe([&] {
        (void) cudaSetDevice(dev);
        fresh_thread_ready = strata::core::conversation_copy_stream_ready(dev);
    });
    probe.join();
    if (!fresh_thread_ready) {
        std::printf("FAIL: %s: conversation_copy_stream_ready false after prewarm\n", label);
        return false;
    }

    // 2. Gemm::fp8 + int8_per_row + req8_scratch_for: 0-ULP parity and zero-cudaFree growth
    int cc_major = 0, cc_minor = 0;
    (void) cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev);
    (void) cudaDeviceGetAttribute(&cc_minor, cudaDevAttrComputeCapabilityMinor, dev);
    const bool has_fp8 = (cc_major > 8) || (cc_major == 8 && cc_minor >= 9);

    constexpr int64_t kMaxT = 1024;
    constexpr int64_t kN = 64;
    constexpr int64_t kMaxK = 8192;
    std::mt19937 rng(707);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    std::vector<uint16_t> h_x((size_t) kMaxT * kMaxK);
    for (uint16_t& h : h_x) h = __half_as_ushort(__float2half(dist(rng)));
    std::vector<uint8_t> h_w8((size_t) kN * kMaxK, 0x38u);  // FP8 E4M3 1.0f
    std::vector<int8_t> h_wi8((size_t) kN * kMaxK, (int8_t) 17);
    std::vector<float> h_sw((size_t) kN, 0.125f);

    uint16_t* d_x = nullptr;
    uint8_t* d_w8 = nullptr;
    int8_t* d_wi8 = nullptr;
    float* d_sw = nullptr;
    float* d_y0 = nullptr;
    float* d_y1 = nullptr;
    if (!ok(cudaMalloc(&d_x, h_x.size() * sizeof(uint16_t)), "pf7 d_x") ||
        !ok(cudaMalloc(&d_w8, h_w8.size()), "pf7 d_w8") ||
        !ok(cudaMalloc(&d_wi8, h_wi8.size()), "pf7 d_wi8") ||
        !ok(cudaMalloc(&d_sw, h_sw.size() * sizeof(float)), "pf7 d_sw") ||
        !ok(cudaMalloc(&d_y0, (size_t) kMaxT * kN * sizeof(float)), "pf7 d_y0") ||
        !ok(cudaMalloc(&d_y1, (size_t) kMaxT * kN * sizeof(float)), "pf7 d_y1")) {
        cudaFree(d_x); cudaFree(d_w8); cudaFree(d_wi8); cudaFree(d_sw); cudaFree(d_y0); cudaFree(d_y1);
        return false;
    }
    cudaMemcpyAsync(d_x, h_x.data(), h_x.size() * sizeof(uint16_t), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(d_w8, h_w8.data(), h_w8.size(), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(d_wi8, h_wi8.data(), h_wi8.size(), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(d_sw, h_sw.data(), h_sw.size() * sizeof(float), cudaMemcpyHostToDevice, st);
    cudaStreamSynchronize(st);

    bool all_ok = true;
    int bit_mm = 0;
    size_t retired_after_k6144 = 0, retired_after_k8192 = 0, retired_after_req8 = 0;
    int64_t x8_warm_b = 0, x8_grown_b = 0;
    {
        strata::prefill::Gemm gm0, gm1;
        std::string err;
        if (!gm0.init((void*) st, 64 * 1024, err) || !gm1.init((void*) st, 64 * 1024, err)) {
            std::printf("FAIL: %s: Gemm::init: %s\n", label, err.c_str());
            all_ok = false;
        }
        const int64_t shapes[3][2] = {{64, 256}, {1024, 6144}, {1024, 8192}};
        std::vector<uint32_t> out0((size_t) kMaxT * kN), out1((size_t) kMaxT * kN);
        set_pf7_env("STRATA_PF_FP8_PER_TOKEN", "1");

        if (all_ok && has_fp8) {
            for (int si = 0; si < 3; ++si) {
                const int64_t T = shapes[si][0], K = shapes[si][1];
                set_pf7_env("STRATA_QWEN4_PF_POOL_BARRIERS", "0");
                const bool ok0 = gm0.fp8(d_x, d_w8, d_sw, d_y0, T, kN, K, 0, 0.0f, 0, nullptr, false, nullptr, true);
                set_pf7_env("STRATA_QWEN4_PF_POOL_BARRIERS", "1");
                const bool ok1 = gm1.fp8(d_x, d_w8, d_sw, d_y1, T, kN, K, 0, 0.0f, 0, nullptr, false, nullptr, true);
                cudaStreamSynchronize(st);
                if (!ok0 || !ok1) {
                    std::printf("FAIL: %s: fp8 shape %d ok0=%d ok1=%d\n", label, si, ok0 ? 1 : 0, ok1 ? 1 : 0);
                    all_ok = false;
                    break;
                }
                const size_t n_el = (size_t) T * kN;
                cudaMemcpy(out0.data(), d_y0, n_el * sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(out1.data(), d_y1, n_el * sizeof(float), cudaMemcpyDeviceToHost);
                for (size_t i = 0; i < n_el; ++i) {
                    if (out0[i] != out1[i]) ++bit_mm;
                }
                if (si == 0) x8_warm_b = gm1.x8_bytes_for_test();
                if (si == 1) {
                    retired_after_k6144 = gm1.retired_count_for_test();
                    x8_grown_b = gm1.x8_bytes_for_test();
                }
                if (si == 2) retired_after_k8192 = gm1.retired_count_for_test();
            }
            if (x8_warm_b != (4ll << 20)) {
                std::printf("FAIL: %s: warmup x8_bytes=%lld expected 4 MiB (0 B init delta)\n", label, (long long) x8_warm_b);
                all_ok = false;
            }
            if (x8_grown_b < 1024ll * 8192ll || retired_after_k6144 != 1 || retired_after_k8192 != 1) {
                std::printf("FAIL: %s: x8_grown=%lld ret1=%zu ret2=%zu (expected >=8MiB, 1, 1)\n",
                            label, (long long) x8_grown_b, retired_after_k6144, retired_after_k8192);
                all_ok = false;
            }
        }

        if (all_ok) {
            for (int si = 0; si < 3; ++si) {
                const int64_t T = shapes[si][0], K = shapes[si][1];
                set_pf7_env("STRATA_QWEN4_PF_POOL_BARRIERS", "0");
                const bool ok0 = gm0.int8_per_row(d_x, d_wi8, d_sw, d_y0, T, kN, K);
                set_pf7_env("STRATA_QWEN4_PF_POOL_BARRIERS", "1");
                const bool ok1 = gm1.int8_per_row(d_x, d_wi8, d_sw, d_y1, T, kN, K);
                cudaStreamSynchronize(st);
                if (!ok0 || !ok1) {
                    std::printf("FAIL: %s: int8 shape %d ok0=%d ok1=%d\n", label, si, ok0 ? 1 : 0, ok1 ? 1 : 0);
                    all_ok = false;
                    break;
                }
                const size_t n_el = (size_t) T * kN;
                cudaMemcpy(out0.data(), d_y0, n_el * sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(out1.data(), d_y1, n_el * sizeof(float), cudaMemcpyDeviceToHost);
                for (size_t i = 0; i < n_el; ++i) {
                    if (out0[i] != out1[i]) ++bit_mm;
                }
            }
            const size_t ret_before_req8 = gm1.retired_count_for_test();
            uint16_t* s1 = gm1.req8_scratch_for(1024, true, err);
            uint16_t* s2 = gm1.req8_scratch_for(4096, true, err);
            uint16_t* s3 = gm1.req8_scratch_for(16384, true, err);
            retired_after_req8 = gm1.retired_count_for_test();
            if (!s1 || !s2 || !s3 || retired_after_req8 != ret_before_req8 + 2) {
                std::printf("FAIL: %s: req8_scratch_for retire delta=%zu expected 2\n",
                            label, retired_after_req8 - ret_before_req8);
                all_ok = false;
            }
        }
        set_pf7_env("STRATA_QWEN4_PF_POOL_BARRIERS", "0");
    }

    cudaFree(d_x);
    cudaFree(d_w8);
    cudaFree(d_wi8);
    cudaFree(d_sw);
    cudaFree(d_y0);
    cudaFree(d_y1);

    const bool pass = all_ok && (bit_mm == 0);
    const long long prewarm_drop_kib = free_before > free_after ? (long long) ((free_before - free_after) >> 10) : 0;
    std::printf("%s: %-28s prewarm_drop=%lldKiB x8_grown=%lldMiB ret=(%zu,%zu,%zu) pf7_0ulp_mm=%d\n",
                pass ? "PASS" : "FAIL", label, prewarm_drop_kib, (long long) (x8_grown_b >> 20),
                retired_after_k6144, retired_after_k8192, retired_after_req8, bit_mm);
    return pass;
}

bool check_pf8_micro_chunk_0ulp(cudaStream_t st, const char* label) {
    using strata::prefill::Prefill;
    bool all_ok = true;

    // 1. Env parsing checks (default=0, invalid values ignored, valid positive integer parsed)
    set_pf7_env("STRATA_QWEN4_PF_MICRO_CHUNK", nullptr);
    if (Prefill::pf_micro_chunk_env() != 0) {
        std::printf("FAIL: %s: unset env != 0\n", label);
        all_ok = false;
    }
    set_pf7_env("STRATA_QWEN4_PF_MICRO_CHUNK", "0");
    if (Prefill::pf_micro_chunk_env() != 0) {
        std::printf("FAIL: %s: env=0 != 0\n", label);
        all_ok = false;
    }
    set_pf7_env("STRATA_QWEN4_PF_MICRO_CHUNK", "-512");
    if (Prefill::pf_micro_chunk_env() != 0) {
        std::printf("FAIL: %s: env=-512 != 0\n", label);
        all_ok = false;
    }
    set_pf7_env("STRATA_QWEN4_PF_MICRO_CHUNK", "2048x");
    if (Prefill::pf_micro_chunk_env() != 0) {
        std::printf("FAIL: %s: env=2048x != 0\n", label);
        all_ok = false;
    }
    set_pf7_env("STRATA_QWEN4_PF_MICRO_CHUNK", "2048");
    const int64_t parsed_2048 = Prefill::pf_micro_chunk_env();
    set_pf7_env("STRATA_QWEN4_PF_MICRO_CHUNK", nullptr);
    if (parsed_2048 != 2048) {
        std::printf("FAIL: %s: env=2048 parsed=%lld\n", label, (long long) parsed_2048);
        all_ok = false;
    }

    // 2. Micro-chunk resolver invariants (Suite A T < 4096 untouched, PP4 T >= 4096 sliced, fused_bufs guarded)
    auto expect_c = [&](int64_t n, int64_t chunk, int64_t micro, bool is_first, bool has_next,
                        bool fused, int64_t smin, int64_t troom, int64_t want, const char* tag) {
        const int64_t got = Prefill::resolve_pf_micro_chunk(n, chunk, micro, is_first, has_next, fused, smin, troom);
        if (got != want) {
            std::printf("FAIL: %s: %s got=%lld want=%lld\n", label, tag, (long long) got, (long long) want);
            all_ok = false;
        }
    };
    expect_c(65536, 4096, 0, true, true, false, 1024, 1023, 4096, "default_off");
    expect_c(512, 4096, 2048, true, true, false, 1024, 1023, 4096, "suite_a_512");
    expect_c(2048, 4096, 2048, true, true, false, 1024, 1023, 4096, "suite_a_2048");
    expect_c(3500, 4096, 2048, true, true, false, 1024, 1023, 4096, "suite_a_3500");
    expect_c(4095, 4096, 2048, true, true, false, 1024, 1023, 4096, "suite_a_4095");
    expect_c(4096, 4096, 2048, true, true, false, 1024, 1023, 2048, "pp4_4k");
    expect_c(65536, 4096, 2048, true, true, false, 1024, 1023, 2048, "pp4_64k");
    expect_c(262144, 4096, 2048, true, true, false, 1024, 1023, 2048, "pp4_256k");
    expect_c(65536, 4096, 2048, true, false, false, 1024, 1023, 4096, "single_gpu_untouched");
    expect_c(4096, 4096, 2048, false, true, false, 1024, 1023, 4096, "downstream_stage_untouched");
    expect_c(65536, 4096, 4096, true, true, false, 1024, 1023, 4096, "micro_eq_chunk");
    expect_c(65536, 4096, 8192, true, true, false, 1024, 1023, 4096, "micro_gt_chunk");
    expect_c(65536, 4096, 1024, true, true, false, 1024, 1023, 1024, "pp4_1024");
    expect_c(65536, 4096, 2048, true, true, true, 1024, 256, 2048, "fused_safe_64k");
    expect_c(65536, 4096, 512, true, true, true, 1024, 256, 4096, "fused_guard_micro");
    expect_c(4596, 4096, 2048, true, true, true, 1024, 256, 4096, "fused_guard_rem");
    expect_c(4224, 4096, 2048, true, true, true, 1024, 256, 2048, "fused_safe_rem");

    // 3. GPU 0-ULP bitwise parity: 4096-token 3-hop Q8_0 handoff vs 2x2048 micro-chunks
    constexpr int64_t kFullT = 4096;
    constexpr int64_t kD = 256;
    constexpr int kHops = 3;
    const int64_t micro_c = Prefill::resolve_pf_micro_chunk(kFullT, 4096, 2048, true, true, false, 1024, 1023);
    if (micro_c != 2048) {
        std::printf("FAIL: %s: resolved micro_c=%lld != 2048\n", label, (long long) micro_c);
        return false;
    }

    const size_t full_elems = (size_t) kFullT * kD;
    const size_t q8_row_b = strata::kernels::cuda::handoff_q8_row_bytes(kD);
    std::mt19937 rng(808);
    std::uniform_real_distribution<float> dist(-2.5f, 2.5f);
    std::vector<float> h_in(full_elems);
    for (float& x : h_in) x = dist(rng);

    float* d_ref = nullptr;
    float* d_mic = nullptr;
    uint8_t* d_q8_full = nullptr;
    uint8_t* h_q8_full = nullptr;
    uint8_t* d_q8_slot[2] = {nullptr, nullptr};
    uint8_t* h_q8_slot[2] = {nullptr, nullptr};
    cudaStream_t s_d2h = nullptr, s_h2d = nullptr;
    cudaEvent_t ev_pack[2] = {nullptr, nullptr};
    cudaEvent_t ev_d2h[2] = {nullptr, nullptr};
    cudaEvent_t ev_h2d[2] = {nullptr, nullptr};

    auto cleanup = [&]() {
        for (int b = 0; b < 2; ++b) {
            if (ev_pack[b]) cudaEventDestroy(ev_pack[b]);
            if (ev_d2h[b]) cudaEventDestroy(ev_d2h[b]);
            if (ev_h2d[b]) cudaEventDestroy(ev_h2d[b]);
            if (d_q8_slot[b]) cudaFree(d_q8_slot[b]);
            if (h_q8_slot[b]) cudaFreeHost(h_q8_slot[b]);
        }
        if (s_d2h) cudaStreamDestroy(s_d2h);
        if (s_h2d) cudaStreamDestroy(s_h2d);
        if (h_q8_full) cudaFreeHost(h_q8_full);
        if (d_q8_full) cudaFree(d_q8_full);
        if (d_mic) cudaFree(d_mic);
        if (d_ref) cudaFree(d_ref);
    };

    if (!ok(cudaMalloc(&d_ref, full_elems * sizeof(float)), "pf8 d_ref") ||
        !ok(cudaMalloc(&d_mic, full_elems * sizeof(float)), "pf8 d_mic") ||
        !ok(cudaMalloc(&d_q8_full, (size_t) kFullT * q8_row_b), "pf8 d_q8_full") ||
        !ok(cudaHostAlloc(&h_q8_full, (size_t) kFullT * q8_row_b, cudaHostAllocDefault), "pf8 h_q8_full") ||
        !ok(cudaStreamCreateWithFlags(&s_d2h, cudaStreamNonBlocking), "pf8 s_d2h") ||
        !ok(cudaStreamCreateWithFlags(&s_h2d, cudaStreamNonBlocking), "pf8 s_h2d")) {
        cleanup();
        return false;
    }
    for (int b = 0; b < 2; ++b) {
        if (!ok(cudaMalloc(&d_q8_slot[b], (size_t) micro_c * q8_row_b), "pf8 d_q8_slot") ||
            !ok(cudaHostAlloc(&h_q8_slot[b], (size_t) micro_c * q8_row_b, cudaHostAllocDefault), "pf8 h_q8_slot") ||
            !ok(cudaEventCreateWithFlags(&ev_pack[b], cudaEventDisableTiming), "pf8 ev_pack") ||
            !ok(cudaEventCreateWithFlags(&ev_d2h[b], cudaEventDisableTiming), "pf8 ev_d2h") ||
            !ok(cudaEventCreateWithFlags(&ev_h2d[b], cudaEventDisableTiming), "pf8 ev_h2d")) {
            cleanup();
            return false;
        }
    }

    if (!ok(cudaMemcpyAsync(d_ref, h_in.data(), full_elems * sizeof(float), cudaMemcpyHostToDevice, st), "pf8 h2d ref") ||
        !ok(cudaMemcpyAsync(d_mic, h_in.data(), full_elems * sizeof(float), cudaMemcpyHostToDevice, st), "pf8 h2d mic")) {
        cleanup();
        return false;
    }

    // Reference: single 4096-token chunk across 3 hops
    for (int hop = 0; hop < kHops; ++hop) {
        strata::kernels::cuda::pack_activations_q8_0(d_ref, d_q8_full, (int64_t) full_elems, st);
        if (!ok(cudaMemcpyAsync(h_q8_full, d_q8_full, (size_t) kFullT * q8_row_b, cudaMemcpyDeviceToHost, st), "pf8 ref d2h") ||
            !ok(cudaMemcpyAsync(d_q8_full, h_q8_full, (size_t) kFullT * q8_row_b, cudaMemcpyHostToDevice, st), "pf8 ref h2d")) {
            cleanup();
            return false;
        }
        strata::kernels::cuda::unpack_activations_q8_0(d_q8_full, d_ref, (int64_t) full_elems, st);
    }

    // Micro-chunked: 2x2048 micro-chunks with double-buffered async D2H/H2D across 3 hops
    for (int hop = 0; hop < kHops; ++hop) {
        int slot = 0;
        for (int64_t c0 = 0; c0 < kFullT; c0 += micro_c) {
            const int64_t T = std::min(micro_c, kFullT - c0);
            const size_t n_el = (size_t) T * kD;
            const size_t bytes = (size_t) T * q8_row_b;
            float* row_ptr = d_mic + (size_t) c0 * kD;
            strata::kernels::cuda::pack_activations_q8_0(row_ptr, d_q8_slot[slot], (int64_t) n_el, st);
            if (!ok(cudaEventRecord(ev_pack[slot], st), "pf8 rec pack") ||
                !ok(cudaStreamWaitEvent(s_d2h, ev_pack[slot], 0), "pf8 wait pack") ||
                !ok(cudaMemcpyAsync(h_q8_slot[slot], d_q8_slot[slot], bytes, cudaMemcpyDeviceToHost, s_d2h), "pf8 mic d2h") ||
                !ok(cudaEventRecord(ev_d2h[slot], s_d2h), "pf8 rec d2h") ||
                !ok(cudaStreamWaitEvent(s_h2d, ev_d2h[slot], 0), "pf8 wait d2h") ||
                !ok(cudaMemcpyAsync(d_q8_slot[slot], h_q8_slot[slot], bytes, cudaMemcpyHostToDevice, s_h2d), "pf8 mic h2d") ||
                !ok(cudaEventRecord(ev_h2d[slot], s_h2d), "pf8 rec h2d") ||
                !ok(cudaStreamWaitEvent(st, ev_h2d[slot], 0), "pf8 wait h2d")) {
                cleanup();
                return false;
            }
            strata::kernels::cuda::unpack_activations_q8_0(d_q8_slot[slot], row_ptr, (int64_t) n_el, st);
            slot ^= 1;
        }
    }

    std::vector<uint32_t> out_ref(full_elems), out_mic(full_elems);
    if (!ok(cudaMemcpyAsync(out_ref.data(), d_ref, full_elems * sizeof(uint32_t), cudaMemcpyDeviceToHost, st), "pf8 read ref") ||
        !ok(cudaMemcpyAsync(out_mic.data(), d_mic, full_elems * sizeof(uint32_t), cudaMemcpyDeviceToHost, st), "pf8 read mic") ||
        !ok(cudaStreamSynchronize(st), "pf8 sync")) {
        cleanup();
        return false;
    }

    int bit_mm = 0;
    for (size_t i = 0; i < full_elems; ++i) {
        if (out_ref[i] != out_mic[i]) ++bit_mm;
    }
    cleanup();

    const bool pass = all_ok && (bit_mm == 0);
    std::printf("%s: %-28s micro_c=%lld hops=%d pf8_0ulp_mm=%d\n",
                pass ? "PASS" : "FAIL", label, (long long) micro_c, kHops, bit_mm);
    return pass;
}

}  // namespace
#endif

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("no CUDA device (skipped)\n");
        return 77;
    }
    cudaStream_t st = nullptr;
    if (!ok(cudaStreamCreate(&st), "stream")) return 1;

    bool all_ok = true;
    all_ok &= check_shape_and_offsets(10240, 0, 0, st, true, "T1_D10240_pinned");
    all_ok &= check_shape_and_offsets(32 * 10240, 0, 0, st, true, "T32_D10240_pinned");
    all_ok &= check_shape_and_offsets(12805, 0, 0, st, false, "tail_12805_vec_plus_1");
    all_ok &= check_shape_and_offsets(7, 0, 0, st, false, "tail_7");
    all_ok &= check_shape_and_offsets(1, 0, 0, st, false, "tail_1");
    all_ok &= check_shape_and_offsets(10243, 1, 1, st, false, "unaligned_src1_dst1");
    all_ok &= check_shape_and_offsets(10243, 0, 1, st, false, "aligned_src0_dst1");

#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    all_ok &= check_q8_shape(1, 8192, 0, 1, 1, st, "q8_T1_D8192_4hc_norms");
    all_ok &= check_q8_shape(64, 8192, 0, 4, 1, st, "q8_T64_D8192_4piece");
    all_ok &= check_q8_shape(32, 8192, 0, 4, 3, st, "q8_T32_D8192_3hop_chain");
    all_ok &= check_q8_shape(1, 32, 0, 0, 1, st, "q8_single_block_32");
    all_ok &= check_q8_shape(4, 8192, 1, 0, 1, st, "q8_unaligned_dst1");
    all_ok &= check_double_buf_2stream_protocol(st, "double_buf_2stream_bf16_q8");
    all_ok &= check_async_pp4_3stream_protocol(st, "async_pp4_3stream_0ulp");
    all_ok &= check_pf6_pipeline_overlap_protocol(st, "pf6_pipeline_overlap_0ulp");
    all_ok &= check_pf7_pool_barriers_0ulp(st, "pf7_pool_barriers_0ulp");
    all_ok &= check_pf8_micro_chunk_0ulp(st, "pf8_micro_chunk_0ulp");
#endif

    cudaStreamDestroy(st);
    std::printf("handoff_bf16_parity: %s\n", all_ok ? "OK" : "FAILED");
    return all_ok ? 0 : 1;
}
