// src/kernels/cuda/ple.cu - P2.S4: the PLE block's GPU half.
//
// See include/strata/kernels/ple.hpp for the structure and for the `normalized`-is-the-conv-input finding.
//
// The legacy arithmetic below follows the captured CPU ggml graph
// (`bench/micro/ple_in.bin` / `ple_out.bin`, produced by `ple_layer_xcheck.cpp`):
//
//   * `rms_norm` accumulates `(double)(x*x)` with the PRODUCT rounded in f32 first - that is literally what
//     `ggml_compute_forward_rms_norm_f32` does (`sum += (ggml_float)(x[i00]*x[i00])` with `ggml_float` =
//     double), and it is not the same as accumulating in f32 or as widening before the multiply.
//   * `silu` is `x / (1 + expf(-x))` in f32, which is `ggml_silu_f32`.
//   * the gate's `sqrt` and `sigmoid` are f32.
//
// The opt-in native BF16 path replaces only ple_value with the pinned CUDA single-token BF16/F32 MMVF.
// A separate opt-in native postops path follows the pinned CUDA arithmetic after both projections.
#include "strata/kernels/ple.hpp"
#include "strata/kernels/batch_meta.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/s2_gemv_q8.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/native_ple_postops.hpp"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>

#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL)
#include "strata/core/cuda_capture_guard.hpp"
#include "strata/core/on_device.hpp"
#include "strata/core/q4_opt.hpp"
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>
#endif

namespace strata::kernels {
namespace {

constexpr int THREADS = 256;
bool native_bf16 = false;
bool native_postops = false;

bool overlap(const void* a, size_t a_bytes, const void* b, size_t b_bytes) {
    if (a == nullptr || b == nullptr || a_bytes == 0 || b_bytes == 0) return false;
    const uintptr_t aa = reinterpret_cast<uintptr_t>(a), bb = reinterpret_cast<uintptr_t>(b);
    return aa < bb ? bb - aa < a_bytes : aa - bb < b_bytes;
}

__global__ void history_advance_kernel(float* __restrict__ history, const float* __restrict__ normalized) {
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= NG_HC_DIM) return;
    float* column = history + (size_t) channel * NG_HIST;
    for (int row = 0; row + 1 < NG_HIST; ++row) column[row] = column[row + 1];
    column[NG_HIST - 1] = normalized[channel];
}

__global__ void history_advance_meta_kernel(int row_t, const BatchStepMeta* __restrict__ meta,
                                            float* const* __restrict__ slot_hists,
                                            const float* __restrict__ normalized) {
    if (row_t >= meta->active_S) return;
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel >= NG_HC_DIM) return;
    float* column = slot_hists[meta->row_slot[row_t]] + (size_t) channel * NG_HIST;
    for (int row = 0; row + 1 < NG_HIST; ++row) column[row] = column[row + 1];
    column[NG_HIST - 1] = normalized[channel];
}

__global__ void hist_snap_meta_kernel(int row_t, const BatchStepMeta* __restrict__ meta,
                                      float* const* __restrict__ slot_hists, float* __restrict__ hist_snap,
                                      long long hs) {
    if (row_t >= meta->active_S) return;
    const float* src = slot_hists[meta->row_slot[row_t]];
    float* dst = hist_snap + (long long) row_t * hs;
    const long long n4 = hs / 4;
    const float4* s4 = reinterpret_cast<const float4*>(src);
    float4* d4 = reinterpret_cast<float4*>(dst);
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (long long) gridDim.x * blockDim.x)
        d4[i] = s4[i];
}

__device__ __forceinline__ uint16_t bf16_bits(float f) {
    uint32_t i;
    memcpy(&i, &f, 4);
    // a NaN stays a quiet NaN, as in bf16_bits.hpp: the rounding add would carry it into -0 or inf
    if ((i & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t) ((i >> 16) | 64u);
    i = (i + ((i >> 16) & 1u) + 0x7FFFu) & 0xFFFF0000u;
    return (uint16_t) (i >> 16);
}

__device__ __forceinline__ float bf16_float(uint16_t h) {
    const uint32_t i = (uint32_t) h << 16;
    float f;
    memcpy(&f, &i, 4);
    return f;
}

__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + expf(-x)); }

/// Block-wide sum in double, broadcast to all threads.  The leading `__syncthreads` matters: the result is
/// read out of `scratch[0]` and a later call reuses the array, so without a barrier a fast thread can
/// overwrite it before a slow one has read it - invisible in most runs and a slightly different norm when it
/// fires.
__device__ double block_sum(double v, double* scratch) {
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    if (lane == 0) scratch[warp] = v;
    __syncthreads();
    const int nw = ((int) blockDim.x + 31) >> 5;
    v = (threadIdx.x < nw) ? scratch[threadIdx.x] : 0.0;
    if (warp == 0)
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    if (threadIdx.x == 0) scratch[0] = v;
    __syncthreads();
    return scratch[0];
}

/// `grouped_norm`, ONE BLOCK PER STREAM.  The ggml form is `reshape_3d(x, n_embd, hc, T)` then
/// `rms_norm(..., eps) * w`, so ne0 = n_embd is the reduction axis and each hc stream is normalised on its
/// own.  In the flat ggml layout (ne0 fastest) stream c occupies [c*n_embd, (c+1)*n_embd).
__global__ void gnorm_kernel(const float* __restrict__ x, const float* __restrict__ w,
                             float* __restrict__ y, int n_embd, float eps) {
    __shared__ double scratch[8];
    const int c = blockIdx.x;
    const float* xc = x + (size_t) c * n_embd;
    const float* wc = w + (size_t) c * n_embd;
    float* yc = y + (size_t) c * n_embd;

    double acc = 0.0;
    for (int d = threadIdx.x; d < n_embd; d += blockDim.x) {
        // The PRODUCT is rounded in f32 before it is widened - `(ggml_float)(x[i00]*x[i00])`.
        const float sq = xc[d] * xc[d];
        acc += (double) sq;
    }
    const float mean = (float) (block_sum(acc, scratch) / (double) n_embd);
    const float scale = 1.0f / sqrtf(mean + eps);
    for (int d = threadIdx.x; d < n_embd; d += blockDim.x) yc[d] = xc[d] * scale * wc[d];
}

/// `s[c] = sum_d key[c][d]*query[c][d] / sqrt(n_embd)`, then the signed square root and the sigmoid.
///
/// `mag = sqrt(clamp(|s|, 1e-6, inf))` and `gate = sigmoid(sgn(s) * mag)`.  The clamp is a floor on |s|, so
/// it only bites near zero; the SIGN is carried separately, which is what keeps the gate symmetric about 0.5.
__global__ void gate_kernel(const float* __restrict__ key, const float* __restrict__ query,
                            float* __restrict__ gate, int n_embd, float inv_sqrt_n) {
    __shared__ double scratch[8];
    const int c = blockIdx.x;
    const float* kc = key + (size_t) c * n_embd;
    const float* qc = query + (size_t) c * n_embd;
    double acc = 0.0;
    for (int d = threadIdx.x; d < n_embd; d += blockDim.x) acc += (double) (kc[d] * qc[d]);
    const float s = (float) (block_sum(acc, scratch) / (double) 1.0) * inv_sqrt_n;
    const float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
    const float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
    if (threadIdx.x == 0) gate[c] = 1.0f / (1.0f + expf(-(sgn * mag)));
}

/// `gated[c][d] = value[d] * gate[c]` - the value broadcast across the hc streams.
__global__ void bcast_kernel(const float* __restrict__ value, const float* __restrict__ gate,
                             float* __restrict__ gated, int n_embd, int hc) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd * hc) return;
    gated[i] = value[i % n_embd] * gate[i / n_embd];
}

/// The depthwise causal dilated conv, then SiLU.  One thread per channel.
///
/// `out[c] = sum_k kW[k][c] * terms[t - (kern-1-k)*dil][c]` with `t = hist` (the first new position), so tap k
/// reads row `hist - (kern-1-k)*dil` of `[history | new]`.  For the real geometry (kern 4, dil 3, hist 9) the
/// four taps read rows 0, 3, 6 and 9 - and row 9 is the NEW row, which is the only one beyond the history.
/// That is why no `terms` buffer is built: three taps come from the caller's history and one from `norm`.
///
/// `kW` IS GGML-NATIVE: `kW[k + kern*c]`.  The manifest's shape is [4, 10240] with ne0 = 4 fast, and
/// `ref/ngram.py`'s (4, 10240) numpy `kernel[k][c]` is the TRANSPOSE of that.  The source's own view
/// (`ggml_view_2d(model.layers[il].ple_conv1d, 1, hc_dim, nb[1], k*nb[0])`) settles which one is meant.
__global__ void conv_kernel(const float* __restrict__ hist, const float* __restrict__ norm,
                            const uint16_t* __restrict__ kW, float* __restrict__ out, int hc_dim, int kern,
                            int dil, int nhist) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hc_dim) return;
    float acc = 0.0f;
    for (int k = 0; k < kern; ++k) {
        const int row = nhist - (kern - 1 - k) * dil;      // tap 0 reads the FURTHEST back
        // ROW-FASTEST: `hist[row + nhist*c]`.  The conv state is `ggml_reshape_3d(state, d_conv-1,
        // conv_channels, n_seqs)`, so ne0 = hist varies fastest and the flat index is row + hist*channel.
        // Channel-slowest (`row*hc_dim + c`) is the natural thing to write and would read a transposed state -
        // `ple_layer_xcheck.cpp` L79-83 records getting this wrong once already.
        const float v = (row == nhist) ? norm[c] : hist[(size_t) row + (size_t) nhist * c];
        acc += f32_from_f16(kW[k + kern * c]) * v;
    }
    out[c] = silu_f(acc);
}

/// `result = hidden + gated + conv`, elementwise over hc_dim.
__global__ void add3_kernel(const float* __restrict__ hidden, const float* __restrict__ gated,
                            const float* __restrict__ conv, float* __restrict__ result, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) result[i] = hidden[i] + gated[i] + conv[i];
}

/// `y[o] = sum_i bf16(x[i]) * bf16(w[o*n_in + i])`.  The weight is BF16 and so is the ACTIVATION, which is
/// the contract for a BF16 tensor (`docs/activation-contract.md`); with both sides bf16 the products are
/// exact in f32 and only the summation order differs from ggml's.
__global__ void bf16_gemv_kernel(const uint16_t* __restrict__ x, const uint16_t* __restrict__ w,
                                 float* __restrict__ y, int n_in, int n_out) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= n_out) return;
    const uint16_t* row = w + (size_t) o * n_in;
    double acc = 0.0;
    for (int i = 0; i < n_in; ++i) acc += (double) bf16_float(x[i]) * (double) bf16_float(row[i]);
    y[o] = (float) acc;
}

__global__ void to_bf16_kernel(const float* __restrict__ x, uint16_t* __restrict__ y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = bf16_bits(x[i]);
}

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "ple_block: %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace

void ple_set_native_bf16(bool enabled) { native_bf16 = enabled; }
bool ple_native_bf16_enabled() { return native_bf16; }
void ple_set_native_postops(bool enabled) { native_postops = enabled; }
bool ple_native_postops_enabled() { return native_postops; }

void ple_history_advance(float* hist, const float* normalized, void* stream) {
    if (hist == nullptr || normalized == nullptr)
        throw std::invalid_argument("ple_history_advance: null history or normalized input");
    if (overlap(hist, (size_t) NG_HIST * NG_HC_DIM * sizeof(float),
                normalized, (size_t) NG_HC_DIM * sizeof(float)))
        throw std::invalid_argument("ple_history_advance: history and normalized input overlap");
    history_advance_kernel<<<(NG_HC_DIM + THREADS - 1) / THREADS, THREADS, 0, (cudaStream_t) stream>>>(hist, normalized);
    ck(cudaGetLastError(), "history advance launch");
}

bool ple_block_available() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}

uint64_t ple_block_scratch_bytes() {
    // five hc_dim floats + n_embd + hc, then the Q8 activation image, then the BF16 embedding copy, each
    // 16-byte aligned because `d_scratch` is cast to `float*` and `d_act` to `uint8_t*` at those offsets.
    const size_t f = (size_t) (5 * NG_HC_DIM + NG_N_EMBD + NG_HC) * sizeof(float);
    const size_t q = (size_t) (NG_N_EMBD / 32) * 34;
    const size_t e = (size_t) NG_N_EMBD * sizeof(uint16_t);
    return ((f + 15) & ~(size_t) 15) + ((q + 15) & ~(size_t) 15) + e + 256;
}

void ple_block(const float* emb, const float* hidden, const float* hist_rows, const PleWeights& w,
               PleOut& out, void* scratch, void* stream) {
    const bool native_key = w.key_native_data != nullptr && w.key_bf16 == nullptr;
    if (native_key && (!emb || !hidden || !hist_rows || !out.result || !scratch || !stream ||
                       !w.key_native_q8_1 ||
                       (w.key_native_type != 42 && w.key_native_type != 18 && w.key_native_type != 23 &&
                        w.key_native_type != 8)))
        throw std::invalid_argument("ple_block: native key requires Q2_0, IQ3_XXS, IQ4_XS or Q8_0 weights, input/output, private scratch and explicit stream");
    if (emb == nullptr || hidden == nullptr || hist_rows == nullptr || out.result == nullptr) return;
    const int n_embd = NG_N_EMBD, hc = NG_HC, hc_dim = NG_HC_DIM;
    static_assert(NG_N_EMBD % 32 == 0 && NG_HC_DIM == NG_HC * NG_N_EMBD, "native PLE key geometry changed");
    const size_t float_bytes = (size_t) (5 * hc_dim + n_embd + hc) * sizeof(float);
    cudaStream_t st = (cudaStream_t) stream;

    // One allocation for every intermediate.
    //
    // THE ENGINE WILL NOT DO THIS.  P2.T10 requires zero token-path allocations, and the fix is the same one
    // `gr_read` already uses: a caller-owned workspace carved once at startup.  It is done this way here
    // because this function's job in P2.S4 is to be CORRECT and comparable against the oracle, and matching
    // `shared_expert.cu`'s existing shape keeps the diff small.  Recorded rather than hidden.
    //
    // FIVE SEPARATE hc_dim BUFFERS, deliberately.  `key` and `normalized` are both needed at the end for the
    // oracle comparison, so aliasing one onto the other - which the first version did - silently returns the
    // WRONG `key`.  Two buffers of the same size look like an obvious saving and the only thing it saves is
    // 40 KB.
    // **THE WORKSPACE IS CARVED FROM THE CALLER'S, NOT ALLOCATED.**  Three `cudaMalloc`s and a
    // `cudaStreamSynchronize` used to live here, and inside a stream capture both are errors: the engine
    // reported `ple_block: scratch: operation not permitted when stream is capturing`, and a token-path
    // allocation is a P2.T10 violation besides.  The comment this replaces already said the right shape was
    // "a caller-owned workspace carved once at startup"; this is that.
    const size_t q8_bytes = (size_t) (n_embd / 32) * 34;
    if (scratch == nullptr) {
        std::fprintf(stderr, "ple_block: scratch is null; the caller owns it (see ple_block_scratch_bytes)\n");
        std::exit(1);
    }
    const struct Export { const float* pointer; size_t count; const char* name; } exports[] = {
        {out.key, (size_t) hc_dim, "key"}, {out.value, (size_t) n_embd, "value"},
        {out.gate, (size_t) hc, "gate"}, {out.gated, (size_t) hc_dim, "gated"},
        {out.normalized, (size_t) hc_dim, "normalized"}, {out.conv, (size_t) hc_dim, "conv"},
        {out.result, (size_t) hc_dim, "result"}
    };
    for (const auto& item : exports) {
        if (overlap(item.pointer, item.count * sizeof(float), scratch, (size_t) ple_block_scratch_bytes()))
            throw std::invalid_argument(std::string("ple_block: output ") + item.name + " overlaps scratch");
    }
    if (native_key) {
        const size_t native_bytes = native_q8_1_bytes(n_embd);
        const size_t weight_bytes = native_mmvq_weight_bytes(w.key_native_type, n_embd, hc_dim);
        if ((reinterpret_cast<uintptr_t>(w.key_native_data) & 3u) ||
            (reinterpret_cast<uintptr_t>(w.key_native_q8_1) & 3u))
            throw std::invalid_argument("ple_block: native key buffers require four-byte alignment");
        const struct Region { const void* pointer; size_t bytes; } regions[] = {
            {scratch, (size_t) ple_block_scratch_bytes()}, {emb, (size_t) n_embd * 4},
            {hidden, (size_t) hc_dim * 4}, {hist_rows, (size_t) NG_HIST * hc_dim * 4},
            {w.key_native_data, weight_bytes}, {w.value_bf16, (size_t) n_embd * n_embd * 2},
            {w.norm_key, (size_t) hc_dim * 4}, {w.norm_query, (size_t) hc_dim * 4},
            {w.norm_conv, (size_t) hc_dim * 4}, {w.conv1d_f16, (size_t) PLE_CONV_KERNEL * hc_dim * 2}
        };
        for (const auto& region : regions)
            if (overlap(w.key_native_q8_1, native_bytes, region.pointer, region.bytes))
                throw std::invalid_argument("ple_block: native key scratch overlaps workspace, input or weight");
        for (const auto& item : exports)
            if (overlap(w.key_native_q8_1, native_bytes, item.pointer, item.count * sizeof(float)))
                throw std::invalid_argument(std::string("ple_block: native key scratch overlaps output ") + item.name);
    }
    uint8_t* base = (uint8_t*) scratch;
    float* d_scratch = (float*) base;
    uint8_t* d_act = base + ((float_bytes + 15) & ~(size_t) 15);
    uint16_t* d_emb16 = (uint16_t*) (d_act + ((q8_bytes + 15) & ~(size_t) 15));
    float* d_key = d_scratch;
    float* d_query = d_key + hc_dim;
    float* d_norm = d_query + hc_dim;
    float* d_gated = d_norm + hc_dim;
    float* d_conv = d_gated + hc_dim;
    float* d_value = d_conv + hc_dim;
    float* d_gate = d_value + n_embd;

    // ---- key = grouped_norm(ple_key @ emb). The optional native projection
    // follows pinned CUDA Q8_1 MMVQ; the default retains its canonical Q8_0 path.
    if (w.pre_key != nullptr) {
        cudaMemcpyAsync(d_key, w.pre_key, (size_t) hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, st);
    } else if (w.key_bf16 != nullptr) {
        bf16_gemv_fp32_mmvf(emb, w.key_bf16, d_key, n_embd, hc_dim, stream);
    } else if (native_key) {
        native_quantize_q8_1(emb, w.key_native_q8_1, n_embd, 1, stream);
        native_mmvq(w.key_native_type, w.key_native_data, w.key_native_q8_1,
                    d_key, n_embd, hc_dim, 1, stream);
    } else {
        quantize_q8_0(emb, d_act, n_embd, st);
        s2_gemv_q8(d_act, w.key_codes, w.key_scales, d_key, n_embd, hc_dim, 8, st);
    }
    if (!native_postops) {
        gnorm_kernel<<<hc, THREADS, 0, st>>>(d_key, w.norm_key, d_key, n_embd, NG_RMS_EPS);
        gnorm_kernel<<<hc, THREADS, 0, st>>>(hidden, w.norm_query, d_query, n_embd, NG_RMS_EPS);
    }

    // The value projection's independent option leaves the nonlinear PLE operations unchanged.
    if (w.pre_value != nullptr) {
        cudaMemcpyAsync(d_value, w.pre_value, (size_t) n_embd * sizeof(float), cudaMemcpyDeviceToDevice, st);
    } else if (native_bf16) {
        bf16_gemv_fp32_mmvf(emb, w.value_bf16, d_value, n_embd, n_embd, stream);
    } else {
        to_bf16_kernel<<<(n_embd + THREADS - 1) / THREADS, THREADS, 0, st>>>(emb, d_emb16, n_embd);
        bf16_gemv_kernel<<<(n_embd + THREADS - 1) / THREADS, THREADS, 0, st>>>(d_emb16, w.value_bf16, d_value,
                                                                              n_embd, n_embd);
    }

    const float* normalized_key = d_key;
    if (native_postops) {
        // The key norm has a distinct destination; temporary query storage can
        // be reused for normalized gated values after the gate consumes it.
        NativePlePostopsBuffers buffers{d_query,d_norm,d_gate,d_gated,d_norm,d_conv,out.result};
        native_ple_postops(d_key,hidden,d_value,hist_rows,w,buffers,stream);
        normalized_key = d_query;
    } else {
        gate_kernel<<<hc, THREADS, 0, st>>>(d_key, d_query, d_gate, n_embd, 1.0f / sqrtf((float) n_embd));
        bcast_kernel<<<(hc_dim + THREADS - 1) / THREADS, THREADS, 0, st>>>(d_value, d_gate, d_gated, n_embd, hc);
        gnorm_kernel<<<hc, THREADS, 0, st>>>(d_gated, w.norm_conv, d_norm, n_embd, NG_RMS_EPS);
        conv_kernel<<<(hc_dim + THREADS - 1) / THREADS, THREADS, 0, st>>>(hist_rows, d_norm, w.conv1d_f16, d_conv,
                                                                         hc_dim, PLE_CONV_KERNEL, NGRAM_SIZE,
                                                                         NG_HIST);
        add3_kernel<<<(hc_dim + THREADS - 1) / THREADS, THREADS, 0, st>>>(hidden, d_gated, d_conv, out.result,
                                                                         hc_dim);
    }

    // ---- the intermediates the oracle comparison needs.  `key` is the NORMALISED key, because the source's
    //      `cb(key, ...)` capture is after `gnorm`; `value` is the projection before the gate.  Each stage the
    //      oracle records is reproduced here so a mismatch can be attributed instead of guessed at.
    if (out.key) ck(cudaMemcpyAsync(out.key, normalized_key, hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, st), "key");
    if (out.value)
        ck(cudaMemcpyAsync(out.value, d_value, n_embd * sizeof(float), cudaMemcpyDeviceToDevice, st), "value");
    if (out.gate) ck(cudaMemcpyAsync(out.gate, d_gate, hc * sizeof(float), cudaMemcpyDeviceToDevice, st), "gate");
    if (out.gated)
        ck(cudaMemcpyAsync(out.gated, d_gated, hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, st), "gated");
    if (out.normalized)
        ck(cudaMemcpyAsync(out.normalized, d_norm, hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, st), "norm");
    if (out.conv)
        ck(cudaMemcpyAsync(out.conv, d_conv, hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, st), "conv");

    ck(cudaGetLastError(), "launch");
    // **NO `cudaStreamSynchronize` HERE.**  It was there to make the function self-contained for the parity
    // test, and inside a capture it is an error - a caller that wants the result immediately synchronises
    // itself, and the engine's caller does not want that at all.
}

void ple_block_projected(const float* projected_key, const float* projected_value, const float* hidden,
                         const float* hist_rows, const PleWeights& w, PleOut& out, void* scratch, void* stream) {
    if (!projected_key || !projected_value || !hidden || !hist_rows || !out.result || !scratch) return;
    const int n_embd = NG_N_EMBD, hc = NG_HC, hc_dim = NG_HC_DIM;
    float* d_scratch = (float*) scratch;
    float* d_key = d_scratch;
    float* d_query = d_key + hc_dim;
    float* d_norm = d_query + hc_dim;
    float* d_gated = d_norm + hc_dim;
    float* d_conv = d_gated + hc_dim;
    float* d_value = d_conv + hc_dim;
    float* d_gate = d_value + n_embd;
    float* norm_dst = out.normalized ? out.normalized : d_norm;
    NativePlePostopsBuffers buffers{d_query, norm_dst, d_gate, d_gated, norm_dst, d_conv, out.result};
    native_ple_postops(projected_key, hidden, projected_value, hist_rows, w, buffers, stream);
}

namespace {
__constant__ int8_t kPleIq4Nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
// one thread a value: row r, block b (18 bytes: fp16 d, 16 bytes of codes), element j of 32 (j < 16: low nibble of
// qs[j], else the high nibble of qs[j - 16] - the split halves of iq4nl_dequant_row)
__global__ void ple_iq4nl_dequant_kernel(const uint8_t* __restrict__ raw, int64_t n, float* __restrict__ out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t r = i / PLE_HEAD_DIM;
    const int e = (int) (i - r * PLE_HEAD_DIM), b = e >> 5, j = e & 31;
    const uint8_t* blk = raw + r * PLE_ROW_BYTES + b * 18;
    const float d = __half2float(__ushort_as_half((unsigned short) (blk[0] | (blk[1] << 8))));
    const uint8_t q = blk[2 + (j & 15)];
    out[i] = d * (float) kPleIq4Nl[j < 16 ? (q & 15) : (q >> 4)];
}

// one thread a value: row r, block b (34 bytes: fp16 d, 32 int8 codes), element j of 32 (bitwise identical to
// strata::dequantize_q8_0: (float)(int8_t)qs[j] * d).
__global__ void ple_q8_0_dequant_kernel(const uint8_t* __restrict__ raw, int64_t n, float* __restrict__ out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t r = i / PLE_HEAD_DIM;
    const int e = (int) (i - r * PLE_HEAD_DIM), b = e >> 5, j = e & 31;
    const uint8_t* blk = raw + r * PLE_ROW_BYTES_Q8_0 + b * 34;
    const float d = __half2float(__ushort_as_half((unsigned short) (blk[0] | (blk[1] << 8))));
    out[i] = (float) (int8_t) blk[2 + j] * d;
}

// one thread a value: row r (PLE_ROW_BYTES_BF16 bytes: PLE_HEAD_DIM little-endian BF16 values), element e.  BF16 is the top half of a float32,
// so the value is its 16 bits shifted up: bitwise identical to bf16_dequant_row, no rounding anywhere.
__global__ void ple_bf16_dequant_kernel(const uint8_t* __restrict__ raw, int64_t n, float* __restrict__ out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint8_t* p = raw + i * 2;   // rows are contiguous and 2 bytes a value: value i is at byte 2i
    const unsigned int bits = ((unsigned int) p[0] | ((unsigned int) p[1] << 8)) << 16;
    out[i] = __uint_as_float(bits);
}
}  // namespace

void ple_iq4nl_dequant(const uint8_t* raw, int64_t rows, float* out, void* stream) {
    const int64_t n = rows * PLE_HEAD_DIM;
    if (n <= 0) return;
    ple_iq4nl_dequant_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(raw, n, out);
}

void ple_block_projected_meta(const float* projected_key, const float* projected_value, const float* hidden,
                              int row_t, const BatchStepMeta* meta, float* const* slot_hists,
                              const PleWeights& w, PleOut& out, void* scratch, void* stream) {
    if (!projected_key || !projected_value || !hidden || !meta || !slot_hists || !out.result || !scratch) return;
    const int n_embd = NG_N_EMBD, hc_dim = NG_HC_DIM;
    float* d_scratch = (float*) scratch;
    float* d_key = d_scratch;
    float* d_query = d_key + hc_dim;
    float* d_norm = d_query + hc_dim;
    float* d_gated = d_norm + hc_dim;
    float* d_conv = d_gated + hc_dim;
    float* d_value = d_conv + hc_dim;
    float* d_gate = d_value + n_embd;
    float* norm_dst = out.normalized ? out.normalized : d_norm;
    NativePlePostopsBuffers buffers{d_query, norm_dst, d_gate, d_gated, norm_dst, d_conv, out.result};
    native_ple_postops_meta(projected_key, hidden, projected_value, row_t, meta, slot_hists, w, buffers, stream);
}

void ple_history_advance_meta(int row_t, const BatchStepMeta* meta, float* const* slot_hists,
                              const float* normalized, void* stream) {
    if (!meta || !slot_hists || !normalized)
        throw std::invalid_argument("ple_history_advance_meta: null input");
    history_advance_meta_kernel<<<(NG_HC_DIM + THREADS - 1) / THREADS, THREADS, 0, (cudaStream_t) stream>>>(
        row_t, meta, slot_hists, normalized);
    ck(cudaGetLastError(), "history advance meta launch");
}

void ple_hist_snap_meta(int row_t, const BatchStepMeta* meta, float* const* slot_hists,
                        float* hist_snap, int64_t hs, void* stream) {
    if (!meta || !slot_hists || !hist_snap || (hs & 3) != 0) return;
    const int blocks = (int) std::min<int64_t>(64, std::max<int64_t>(1, ((hs / 4) + 255) / 256));
    hist_snap_meta_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(row_t, meta, slot_hists, hist_snap, (long long) hs);
    ck(cudaGetLastError(), "hist snap meta launch");
}

void ple_q8_0_dequant(const uint8_t* raw, int64_t rows, float* out, void* stream) {
    const int64_t n = rows * PLE_HEAD_DIM;
    if (n <= 0) return;
    ple_q8_0_dequant_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(raw, n, out);
}

void ple_bf16_dequant(const uint8_t* raw, int64_t rows, float* out, void* stream) {
    const int64_t n = rows * PLE_HEAD_DIM;
    if (n <= 0) return;
    ple_bf16_dequant_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(raw, n, out);
}

#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL)
namespace {

// Template Format: 0 = BF16 (2 B/val), 1 = Q8_0 (34 B/32 vals).
// 1 warp (32 lanes) per n-gram row -> coalesced VRAM hit (1 TB/s) or direct host UVA miss (zero retry, zero graph break).
template <int FMT>
__launch_bounds__(256, 4)
__global__ void ple_gather_hybrid_vram_uva_kernel(
    const uint32_t* __restrict__ row_ids,
    int64_t n_total_rows,
    PleVramCacheDev c,
    float* __restrict__ out_fp32) {
    const int64_t warp_global = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_global >= n_total_rows) return;

    const uint32_t r = row_ids[warp_global];
    float* dst = out_fp32 + (size_t) warp_global * (size_t) PLE_HEAD_DIM;
    if ((uint64_t) r >= c.n_rows) {
        // Out-of-range row -> exact +0.0f parity with gather_batch / gather_raw_*
        #pragma unroll
        for (int i = lane; i < PLE_HEAD_DIM / 4; i += 32) {
            reinterpret_cast<float4*>(dst)[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        return;
    }

    // O(1) 4-way L2-resident quotient-tag lookup on lane 0 (~1-4 ns; borrow-free 4-byte SWAR match)
    uintptr_t src_addr = 0;
    if (lane == 0) {
        const uint32_t set = r & c.set_mask;
        const uint32_t tag = (r >> c.log2_sets) & 0xFFu;
        const uint32_t t4  = __ldg(c.tag4 + set);
        const uint32_t x   = t4 ^ (tag * 0x01010101u);
        const uint32_t nz  = ((x & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | x;
        const uint32_t eq  = ~nz & 0x80808080u;
        if (eq != 0u) {
            const uint32_t way = (uint32_t) (__ffs((int) eq) - 1) >> 3;
            const size_t slot  = ((size_t) set << 2) | (size_t) way;
            src_addr = reinterpret_cast<uintptr_t>(c.vram_pool + slot * (size_t) c.rb_dev);
        } else {
            // Zero-extra-latency miss path: direct UVA pointer into pinned host RAM table.
            src_addr = reinterpret_cast<uintptr_t>(c.host_uva_ple + (size_t) r * (size_t) c.rb_host);
            if (c.miss_head != nullptr && c.miss_ring != nullptr) {
                // Local GPU-VRAM atomicAdd (zero PCIe AtomicOps!) + plain posted ring write.
                const uint32_t pos = atomicAdd(c.miss_head, 1u) & (kPleVramMissRingCap - 1u);
                c.miss_ring[pos] = r;
            }
        }
    }
    const uint32_t lo = __shfl_sync(0xFFFFFFFFu, (uint32_t) (src_addr & 0xFFFFFFFFull), 0);
    const uint32_t hi = __shfl_sync(0xFFFFFFFFu, (uint32_t) (src_addr >> 32), 0);
    const uint8_t* src = reinterpret_cast<const uint8_t*>(((uintptr_t) hi << 32) | (uintptr_t) lo);

    if constexpr (FMT == 0) {
        // BF16: 32 lanes x 8 B (uint2) = 256 B coalesced read; bitwise identical to bf16_dequant_row.
        #pragma unroll
        for (int i = lane; i < PLE_HEAD_DIM / 4; i += 32) {
            const uint2 v = reinterpret_cast<const uint2*>(src)[i];
            const float f0 = __uint_as_float((v.x & 0xFFFFu) << 16);
            const float f1 = __uint_as_float(v.x & 0xFFFF0000u);
            const float f2 = __uint_as_float((v.y & 0xFFFFu) << 16);
            const float f3 = __uint_as_float(v.y & 0xFFFF0000u);
            reinterpret_cast<float4*>(dst)[i] = make_float4(f0, f1, f2, f3);
        }
    } else {
        // Q8_0: (PLE_HEAD_DIM/32) blocks x 34 B; bitwise identical to strata::dequantize_q8_0 / ple_q8_0_dequant.
        #pragma unroll
        for (int b = 0; b < PLE_HEAD_DIM / 32; ++b) {
            const uint8_t* blk = src + b * 34;
            unsigned int d_bits = 0u;
            if (lane == 0) {
                d_bits = (unsigned int) blk[0] | ((unsigned int) blk[1] << 8);
            }
            const unsigned int d_shfl = __shfl_sync(0xFFFFFFFFu, d_bits, 0);
            const float d = __half2float(__ushort_as_half((unsigned short) d_shfl));
            const int8_t q = (int8_t) blk[2 + lane];
            dst[b * 32 + lane] = (float) q * d;
        }
    }
}

// Stream-ordered inter-batch promotion install (runs strictly outside graph capture on the caller stream).
// Every item in [0, count) has a distinct `set`, so parallel warps never race on `d_tag4[set]`.
__launch_bounds__(256, 4)
__global__ void ple_install_promoted_kernel(
    const uint8_t* __restrict__ prom_rows,
    const uint32_t* __restrict__ prom_set,
    const uint8_t* __restrict__ prom_way,
    const uint32_t* __restrict__ prom_tag4,
    uint8_t* __restrict__ vram_pool,
    uint32_t* __restrict__ tag4,
    uint32_t rb_dev,
    uint32_t count) {
    const uint32_t idx = ((uint32_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    if (idx >= count) return;

    const uint32_t set = prom_set[idx];
    const uint32_t way = (uint32_t) prom_way[idx] & 3u;
    const size_t slot = ((size_t) set << 2) | (size_t) way;
    const uint32_t n_u4 = rb_dev >> 4;
    const uint4* s4 = reinterpret_cast<const uint4*>(prom_rows + (size_t) idx * (size_t) rb_dev);
    uint4* d4 = reinterpret_cast<uint4*>(vram_pool + slot * (size_t) rb_dev);
    for (uint32_t i = lane; i < n_u4; i += 32u) d4[i] = s4[i];
    __syncwarp();
    if (lane == 0u) tag4[set] = prom_tag4[idx];
}

}  // namespace

void ple_gather_hybrid_vram_uva(const uint32_t* row_ids, int64_t n_total_rows,
                                const PleVramCacheDev& cache, float* out_fp32, void* stream) {
    if (n_total_rows <= 0 || row_ids == nullptr || out_fp32 == nullptr ||
        cache.tag4 == nullptr || cache.vram_pool == nullptr || cache.host_uva_ple == nullptr) {
        return;
    }
    const unsigned blocks = (unsigned) ((n_total_rows + 7) / 8);
    if (cache.fmt == PleVramFormat::BF16) {
        ple_gather_hybrid_vram_uva_kernel<0><<<blocks, 256, 0, (cudaStream_t) stream>>>(
            row_ids, n_total_rows, cache, out_fp32);
    } else {
        ple_gather_hybrid_vram_uva_kernel<1><<<blocks, 256, 0, (cudaStream_t) stream>>>(
            row_ids, n_total_rows, cache, out_fp32);
    }
}

void ple_install_promoted(const uint8_t* d_prom_rows, const uint32_t* d_prom_set,
                          const uint8_t* d_prom_way, const uint32_t* d_prom_tag4,
                          uint8_t* d_vram_pool, uint32_t* d_tag4,
                          uint32_t rb_dev, uint32_t count, void* stream) {
    if (count == 0u || d_prom_rows == nullptr || d_prom_set == nullptr || d_prom_way == nullptr ||
        d_prom_tag4 == nullptr || d_vram_pool == nullptr || d_tag4 == nullptr) {
        return;
    }
    const unsigned blocks = (count + 7u) / 8u;
    ple_install_promoted_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(
        d_prom_rows, d_prom_set, d_prom_way, d_prom_tag4, d_vram_pool, d_tag4, rb_dev, count);
}

struct PleVramCache::Impl {
    PleTable* table = nullptr;
    int device = 0;
    bool active = false;
    std::vector<void*> uva_reg_ptrs;
    const uint8_t* host_raw = nullptr;
    uint64_t table_bytes = 0;
    uint64_t pool_bytes = 0;
    uint64_t tag_bytes = 0;
    PleVramCacheDev dev_desc{};
    PleVramCacheDir dir;

    // Device allocations on Stage 0
    uint32_t* d_tag4 = nullptr;
    uint8_t*  d_vram_pool = nullptr;
    uint32_t* d_miss_head = nullptr;
    uint8_t*  d_prom_rows = nullptr;
    uint32_t* d_prom_set = nullptr;
    uint8_t*  d_prom_way = nullptr;
    uint32_t* d_prom_tag4 = nullptr;

    // Mapped / pinned host allocations
    uint32_t* h_miss_ring = nullptr;
    uint32_t* m_miss_ring = nullptr;
    uint32_t* h_miss_head = nullptr;
    uint8_t*  h_prom_rows[2] = {};
    uint32_t* h_prom_set[2] = {};
    uint8_t*  h_prom_way[2] = {};
    uint32_t* h_prom_tag4[2] = {};
    uint32_t  prom_count[2] = {};
    cudaEvent_t ev_prom_done[2] = {};
    static constexpr int kBufIdle = 0;
    static constexpr int kBufReady = 1;
    static constexpr int kBufInFlight = 2;

    std::atomic<int> buf_state[2]{};   // kBufIdle -> kBufReady -> kBufInFlight -> kBufIdle
    std::atomic<int> ready_buf{-1};    // -1 or buffer index strictly in kBufReady

    // Promoter thread synchronization & telemetry
    std::mutex mu;
    std::mutex dir_mu;
    std::condition_variable cv;
    bool wake_req = false;
    std::atomic<bool> stop_promoter{false};
    std::thread promoter;
    uint32_t miss_tail = 0;
    uint32_t step_counter = 0;
    std::atomic<uint64_t> promoted_rows{0};
    std::atomic<uint64_t> misses_observed{0};
    std::mutex shutdown_mu;

    static void pre_close_trampoline(void* ctx) {
        if (ctx != nullptr) {
            static_cast<PleVramCache::Impl*>(ctx)->shutdown_internal(true);
        }
    }

    void stage_items_to_buf(int b, const std::vector<PleVramPromoteItem>& items) noexcept {
        const uint32_t rb_h = dev_desc.rb_host;
        const uint32_t rb_d = dev_desc.rb_dev;
        const uint32_t pad = rb_d - rb_h;
        for (size_t i = 0; i < items.size(); ++i) {
            const auto& it = items[i];
            uint8_t* dst = h_prom_rows[b] + i * (size_t) rb_d;
            std::memcpy(dst, host_raw + (size_t) it.row_id * (size_t) rb_h, (size_t) rb_h);
            if (pad > 0u) std::memset(dst + rb_h, 0, pad);
            h_prom_set[b][i] = it.set;
            h_prom_way[b][i] = it.way;
            h_prom_tag4[b][i] = it.new_tag4;
        }
        prom_count[b] = (uint32_t) items.size();
    }

    void promoter_loop() {
        std::vector<uint32_t> cands;
        cands.reserve(2048);
        std::vector<PleVramPromoteItem> items;
        items.reserve(kPleVramPromoteMax);
        while (!stop_promoter.load(std::memory_order_acquire)) {
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait_for(lk, std::chrono::milliseconds(2), [&] {
                    return stop_promoter.load(std::memory_order_acquire) || wake_req;
                });
                wake_req = false;
            }
            if (stop_promoter.load(std::memory_order_acquire)) break;

            // Strict 1-pending-batch FIFO invariant: never mutate host `dir` or stage a new batch
            // while an earlier batch is still waiting in `ready_buf` to be installed on GPU.
            if (ready_buf.load(std::memory_order_acquire) >= 0) continue;

            int free_b = -1;
            for (int b = 0; b < 2; ++b) {
                if (buf_state[b].load(std::memory_order_acquire) == kBufIdle) {
                    free_b = b;
                    break;
                }
            }
            if (free_b < 0) continue;

            cands.clear();
            const uint32_t head_snap = h_miss_head ? *(volatile uint32_t*) h_miss_head : miss_tail;
            // Signed delta avoids uint32_t underflow when `miss_tail` runs ahead of lagged `h_miss_head`.
            const int32_t signed_delta = static_cast<int32_t>(head_snap - miss_tail);
            if (signed_delta > static_cast<int32_t>(kPleVramMissRingCap)) {
                // Ring genuinely wrapped forward under a massive cold burst; jump to newest 2048 entries.
                miss_tail = head_snap - 2048u;
            }
            constexpr uint32_t kDrainMax = 2048u;
            volatile uint32_t* const ring = h_miss_ring;
            uint32_t scanned = 0u;
            for (; scanned < kDrainMax; ++scanned) {
                const uint32_t idx = (miss_tail + scanned) & (kPleVramMissRingCap - 1u);
                const uint32_t r = ring[idx];
                if (r == kPleVramMissEmpty) break;
                ring[idx] = kPleVramMissEmpty;
                cands.push_back(r);
            }
            miss_tail += scanned;
            if (cands.empty()) continue;
            misses_observed.fetch_add(cands.size(), std::memory_order_relaxed);
            {
                std::lock_guard<std::mutex> dlk(dir_mu);
                if (stop_promoter.load(std::memory_order_acquire)) break;
                if (ready_buf.load(std::memory_order_acquire) >= 0) continue;
                free_b = -1;
                for (int b = 0; b < 2; ++b) {
                    if (buf_state[b].load(std::memory_order_acquire) == kBufIdle) {
                        free_b = b;
                        break;
                    }
                }
                if (free_b < 0) continue;
                dir.pack_promote_batch(cands.data(), cands.size(), items, kPleVramPromoteMax, false);
                if (items.empty()) continue;
                stage_items_to_buf(free_b, items);
                buf_state[free_b].store(kBufReady, std::memory_order_release);
                ready_buf.store(free_b, std::memory_order_release);
            }
        }
    }

    // Caller MUST hold `dir_mu` and have `OnDevice(device)` active.
    // On failure, leaves `ready_buf == b` and `buf_state[b] == kBufReady` so host `dir` never desyncs from GPU.
    bool submit_buf_locked(int b, cudaStream_t cs, bool sync_stream, std::string* err) {
        const uint32_t k = prom_count[b];
        if (k == 0u) {
            ready_buf.store(-1, std::memory_order_release);
            buf_state[b].store(kBufIdle, std::memory_order_release);
            return true;
        }
        // Preserve strict cross-stream ordering if the other staging buffer is still in flight on another stream.
        const int other = 1 - b;
        if (buf_state[other].load(std::memory_order_acquire) == kBufInFlight && ev_prom_done[other] != nullptr) {
            if (sync_stream) {
                (void) cudaEventSynchronize(ev_prom_done[other]);
                int exp = kBufInFlight;
                (void) buf_state[other].compare_exchange_strong(exp, kBufIdle, std::memory_order_acq_rel);
            } else {
                const cudaError_t we = cudaStreamWaitEvent(cs, ev_prom_done[other], 0);
                if (we != cudaSuccess) {
                    (void) cudaGetLastError();
                    if (err) *err = std::string("ple_vram_cache: stream wait failed: ") + cudaGetErrorString(we);
                    return false;
                }
            }
        }
        const uint32_t rb_d = dev_desc.rb_dev;
        const bool copy_ok =
            cudaMemcpyAsync(d_prom_rows, h_prom_rows[b], (size_t) k * (size_t) rb_d,
                            cudaMemcpyHostToDevice, cs) == cudaSuccess &&
            cudaMemcpyAsync(d_prom_set, h_prom_set[b], (size_t) k * sizeof(uint32_t),
                            cudaMemcpyHostToDevice, cs) == cudaSuccess &&
            cudaMemcpyAsync(d_prom_way, h_prom_way[b], (size_t) k * sizeof(uint8_t),
                            cudaMemcpyHostToDevice, cs) == cudaSuccess &&
            cudaMemcpyAsync(d_prom_tag4, h_prom_tag4[b], (size_t) k * sizeof(uint32_t),
                            cudaMemcpyHostToDevice, cs) == cudaSuccess;
        if (!copy_ok) {
            const cudaError_t e = cudaGetLastError();
            if (err) *err = std::string("ple_vram_cache: promote H2D failed: ") + cudaGetErrorString(e);
            return false;
        }
        ple_install_promoted(d_prom_rows, d_prom_set, d_prom_way, d_prom_tag4,
                             d_vram_pool, d_tag4, rb_d, k, (void*) cs);
        const cudaError_t launch_e = cudaGetLastError();
        if (launch_e != cudaSuccess) {
            if (err) *err = std::string("ple_vram_cache: install kernel launch failed: ") + cudaGetErrorString(launch_e);
            return false;
        }
        if (sync_stream) {
            const cudaError_t se = cudaStreamSynchronize(cs);
            if (se != cudaSuccess) {
                (void) cudaGetLastError();
                if (err) *err = std::string("ple_vram_cache: sync promote stream sync failed: ") + cudaGetErrorString(se);
                return false;
            }
            ready_buf.store(-1, std::memory_order_release);
            buf_state[b].store(kBufIdle, std::memory_order_release);
        } else {
            const cudaError_t re = cudaEventRecord(ev_prom_done[b], cs);
            if (re != cudaSuccess) {
                (void) cudaGetLastError();
                (void) cudaStreamSynchronize(cs);
                ready_buf.store(-1, std::memory_order_release);
                buf_state[b].store(kBufIdle, std::memory_order_release);
                promoted_rows.fetch_add(k, std::memory_order_relaxed);
                return true;
            }
            buf_state[b].store(kBufInFlight, std::memory_order_release);
            ready_buf.store(-1, std::memory_order_release);
        }
        promoted_rows.fetch_add(k, std::memory_order_relaxed);
        return true;
    }

    void shutdown_internal(bool from_table_hook) {
        std::lock_guard<std::mutex> slk(shutdown_mu);
        stop_promoter.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mu);
            wake_req = true;
        }
        cv.notify_all();
        if (promoter.joinable()) promoter.join();

        active = false;
        const bool had_resources =
            d_tag4 || d_vram_pool || d_miss_head || d_prom_rows || d_prom_set || d_prom_way || d_prom_tag4 ||
            h_miss_ring || h_miss_head || h_prom_rows[0] || h_prom_rows[1] || ev_prom_done[0] || ev_prom_done[1] ||
            !uva_reg_ptrs.empty();
        if (had_resources) {
            const strata::core::OnDevice on_dev(device);
            // Anti-Xid teardown guard: drain ALL streams on this device (including Verifier/Prefill
            // streams on early/error exit) before freeing GPU buffers or calling cudaHostUnregister.
            (void) cudaDeviceSynchronize();
            for (int b = 0; b < 2; ++b) {
                if (ev_prom_done[b] != nullptr) {
                    (void) cudaEventDestroy(ev_prom_done[b]);
                    ev_prom_done[b] = nullptr;
                }
                buf_state[b].store(kBufIdle, std::memory_order_relaxed);
                if (h_prom_rows[b]) { (void) cudaFreeHost(h_prom_rows[b]); h_prom_rows[b] = nullptr; }
                if (h_prom_set[b])  { (void) cudaFreeHost(h_prom_set[b]);  h_prom_set[b] = nullptr; }
                if (h_prom_way[b])  { (void) cudaFreeHost(h_prom_way[b]);  h_prom_way[b] = nullptr; }
                if (h_prom_tag4[b]) { (void) cudaFreeHost(h_prom_tag4[b]); h_prom_tag4[b] = nullptr; }
                prom_count[b] = 0;
            }
            if (d_tag4)      { (void) cudaFree(d_tag4);      d_tag4 = nullptr; }
            if (d_vram_pool) { (void) cudaFree(d_vram_pool); d_vram_pool = nullptr; }
            if (d_miss_head) { (void) cudaFree(d_miss_head); d_miss_head = nullptr; }
            if (d_prom_rows) { (void) cudaFree(d_prom_rows); d_prom_rows = nullptr; }
            if (d_prom_set)  { (void) cudaFree(d_prom_set);  d_prom_set = nullptr; }
            if (d_prom_way)  { (void) cudaFree(d_prom_way);  d_prom_way = nullptr; }
            if (d_prom_tag4) { (void) cudaFree(d_prom_tag4); d_prom_tag4 = nullptr; }
            if (h_miss_ring) { (void) cudaFreeHost(h_miss_ring); h_miss_ring = nullptr; m_miss_ring = nullptr; }
            if (h_miss_head) { (void) cudaFreeHost(h_miss_head); h_miss_head = nullptr; }
            for (void* p : uva_reg_ptrs) {
                if (p != nullptr) (void) cudaHostUnregister(p);
            }
            uva_reg_ptrs.clear();
            (void) cudaGetLastError();
        }
        if (!from_table_hook && table != nullptr) {
            table->set_pre_close_hook(nullptr, nullptr);
        }
        table = nullptr;
        host_raw = nullptr;
        dev_desc = {};
        ready_buf.store(-1, std::memory_order_relaxed);
    }
    // Register a page-aligned host range for GPU UVA access (tries monolithic first, then 1 GiB
    // contiguous chunks, then cudaHostRegisterReadOnly if supported on the target GPU).
    bool try_register_uva_flags(uintptr_t reg_start, size_t reg_bytes, unsigned int flags,
                                void*& out_base_dev_ptr, cudaError_t& out_err) {
        out_base_dev_ptr = nullptr;
        out_err = cudaSuccess;
        auto cleanup_partial = [&] {
            for (void* p : uva_reg_ptrs) {
                if (p != nullptr) (void) cudaHostUnregister(p);
            }
            uva_reg_ptrs.clear();
            (void) cudaGetLastError();
        };

        // 1. Monolithic registration (fastest and identical to PinnedArena on Linux/Windows).
        cudaError_t e = cudaHostRegister(reinterpret_cast<void*>(reg_start), reg_bytes, flags);
        if (e == cudaSuccess) {
            uva_reg_ptrs.push_back(reinterpret_cast<void*>(reg_start));
            void* dp = nullptr;
            const cudaError_t dp_e = cudaHostGetDevicePointer(&dp, reinterpret_cast<void*>(reg_start), 0);
            if (dp_e == cudaSuccess && dp != nullptr) {
                out_base_dev_ptr = dp;
                return true;
            }
            out_err = (dp_e != cudaSuccess) ? dp_e : cudaErrorInvalidValue;
            cleanup_partial();
            return false;
        }
        out_err = e;
        (void) cudaGetLastError();

        // 2. Chunked 1 GiB registration for very large (20-40+ GiB) tables; requires contiguous UVA.
        constexpr size_t kChunkBytes = size_t(1) << 30;
        if (reg_bytes <= kChunkBytes) {
            return false;
        }
        void* dp0 = nullptr;
        for (size_t off = 0; off < reg_bytes; off += kChunkBytes) {
            const size_t chunk = std::min<size_t>(kChunkBytes, reg_bytes - off);
            void* cptr = reinterpret_cast<void*>(reg_start + off);
            const cudaError_t ce = cudaHostRegister(cptr, chunk, flags);
            if (ce != cudaSuccess) {
                out_err = ce;
                cleanup_partial();
                return false;
            }
            uva_reg_ptrs.push_back(cptr);
            void* dpi = nullptr;
            const cudaError_t dpe = cudaHostGetDevicePointer(&dpi, cptr, 0);
            if (dpe != cudaSuccess || dpi == nullptr) {
                out_err = (dpe != cudaSuccess) ? dpe : cudaErrorInvalidValue;
                cleanup_partial();
                return false;
            }
            if (off == 0) {
                dp0 = dpi;
            } else if (reinterpret_cast<uintptr_t>(dpi) != reinterpret_cast<uintptr_t>(dp0) + off) {
                out_err = cudaErrorInvalidValue;
                cleanup_partial();
                return false;
            }
        }
        out_base_dev_ptr = dp0;
        return dp0 != nullptr;
    }

    bool init_common(const uint8_t* raw_ptr, uint64_t n_rows, PleVramFormat fmt, int dev_idx,
                     uint32_t log2_s, uint64_t bigram_end, PleTable* table_ptr, bool register_uva,
                     std::string& err) {
        const uint32_t rb_host = ple_vram_row_stride_host(fmt);
        const uint32_t rb_dev = ple_vram_row_stride_dev(fmt);
        if (raw_ptr == nullptr || n_rows == 0 || log2_s == 0u || !ple_vram_bijective_ok(n_rows, log2_s)) {
            err = "ple_vram_cache: invalid geometry or non-bijective set count";
            return false;
        }
        if (fmt == PleVramFormat::BF16 && (reinterpret_cast<uintptr_t>(raw_ptr) & 7u) != 0u) {
            err = "ple_vram_cache: BF16 table base is not 8-byte aligned for uint2 UVA loads";
            return false;
        }
        const uint64_t tbl_bytes = n_rows * (uint64_t) rb_host;
        const uint64_t n_sets = 1ull << log2_s;
        const uint64_t p_bytes = (uint64_t) kPleVramWays * n_sets * (uint64_t) rb_dev;
        const uint64_t t_bytes = n_sets * sizeof(uint32_t);

        const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(raw_ptr);
        const uintptr_t reg_start = raw_addr & ~static_cast<uintptr_t>(4095u);
        const uintptr_t reg_end = (raw_addr + static_cast<uintptr_t>(tbl_bytes) + 4095u) & ~static_cast<uintptr_t>(4095u);
        const size_t reg_bytes = static_cast<size_t>(reg_end - reg_start);
        const size_t subpage_off = static_cast<size_t>(raw_addr - reg_start);

        const strata::core::OnDevice on_dev(dev_idx);
        void* base_dev_ptr = nullptr;
        if (register_uva) {
            if (table_ptr != nullptr) {
                (void) table_ptr->prepare_uva_writable();
            }
            cudaError_t last_e = cudaSuccess;
            bool reg_ok = try_register_uva_flags(
                reg_start, reg_bytes, cudaHostRegisterPortable | cudaHostRegisterMapped, base_dev_ptr, last_e);
            int ro_supported = 0;
#ifdef cudaHostRegisterReadOnly
            if (!reg_ok) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11010
                if (cudaDeviceGetAttribute(&ro_supported, cudaDevAttrHostRegisterReadOnlySupported, dev_idx) != cudaSuccess) {
                    (void) cudaGetLastError();
                    ro_supported = 0;
                }
#else
                ro_supported = 1;
#endif
                if (ro_supported != 0) {
                    reg_ok = try_register_uva_flags(
                        reg_start, reg_bytes,
                        cudaHostRegisterReadOnly | cudaHostRegisterPortable | cudaHostRegisterMapped,
                        base_dev_ptr, last_e);
                    if (!reg_ok) {
                        reg_ok = try_register_uva_flags(
                            reg_start, reg_bytes,
                            cudaHostRegisterReadOnly | cudaHostRegisterPortable,
                            base_dev_ptr, last_e);
                    }
                }
            }
#endif
            if (!reg_ok || base_dev_ptr == nullptr) {
                (void) cudaGetLastError();
                const char* tier = (table_ptr != nullptr) ? table_ptr->ram_backing_tier() : "raw";
                char msg[256];
                std::snprintf(msg, sizeof msg,
                              "ple_vram_cache: cudaHostRegister UVA failed (%s; tier=%s, bytes=%zu, ro_attr=%d)",
                              cudaGetErrorString(last_e), tier, reg_bytes, ro_supported);
                err = msg;
                return false;
            }
        } else {
            const cudaError_t dp_e = cudaHostGetDevicePointer(&base_dev_ptr, reinterpret_cast<void*>(reg_start), 0);
            if (dp_e != cudaSuccess || base_dev_ptr == nullptr) {
                (void) cudaGetLastError();
                err = std::string("ple_vram_cache: cudaHostGetDevicePointer failed: ") + cudaGetErrorString(dp_e);
                return false;
            }
        }

        device = dev_idx;
        table = table_ptr;
        host_raw = raw_ptr;
        table_bytes = tbl_bytes;
        pool_bytes = p_bytes;
        tag_bytes = t_bytes;

        const uint8_t* uva_dev_ptr = static_cast<const uint8_t*>(base_dev_ptr) + subpage_off;

        if (!dir.init(log2_s, n_rows, bigram_end)) {
            err = "ple_vram_cache: host directory initialization failed";
            shutdown_internal(false);
            return false;
        }

        const size_t prom_rows_bytes = (size_t) kPleVramPromoteMax * (size_t) rb_dev;
        const size_t prom_u32_bytes = (size_t) kPleVramPromoteMax * sizeof(uint32_t);
        const size_t prom_u8_bytes = (size_t) kPleVramPromoteMax * sizeof(uint8_t);
        const size_t ring_bytes = (size_t) kPleVramMissRingCap * sizeof(uint32_t);

        bool ok = cudaMalloc((void**) &d_tag4, (size_t) t_bytes) == cudaSuccess &&
                  cudaMemset(d_tag4, 0xFF, (size_t) t_bytes) == cudaSuccess &&
                  cudaMalloc((void**) &d_vram_pool, (size_t) p_bytes) == cudaSuccess &&
                  cudaMalloc((void**) &d_miss_head, sizeof(uint32_t)) == cudaSuccess &&
                  cudaMemset(d_miss_head, 0, sizeof(uint32_t)) == cudaSuccess &&
                  cudaMalloc((void**) &d_prom_rows, prom_rows_bytes) == cudaSuccess &&
                  cudaMalloc((void**) &d_prom_set, prom_u32_bytes) == cudaSuccess &&
                  cudaMalloc((void**) &d_prom_way, prom_u8_bytes) == cudaSuccess &&
                  cudaMalloc((void**) &d_prom_tag4, prom_u32_bytes) == cudaSuccess &&
                  cudaHostAlloc((void**) &h_miss_ring, ring_bytes, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
                  cudaHostGetDevicePointer((void**) &m_miss_ring, h_miss_ring, 0) == cudaSuccess &&
                  cudaHostAlloc((void**) &h_miss_head, sizeof(uint32_t), cudaHostAllocPortable) == cudaSuccess;

        for (int b = 0; ok && b < 2; ++b) {
            ok = cudaHostAlloc((void**) &h_prom_rows[b], prom_rows_bytes, cudaHostAllocPortable) == cudaSuccess &&
                 cudaHostAlloc((void**) &h_prom_set[b], prom_u32_bytes, cudaHostAllocPortable) == cudaSuccess &&
                 cudaHostAlloc((void**) &h_prom_way[b], prom_u8_bytes, cudaHostAllocPortable) == cudaSuccess &&
                 cudaHostAlloc((void**) &h_prom_tag4[b], prom_u32_bytes, cudaHostAllocPortable) == cudaSuccess &&
                 cudaEventCreateWithFlags(&ev_prom_done[b], cudaEventDisableTiming) == cudaSuccess;
            buf_state[b].store(kBufIdle, std::memory_order_relaxed);
        }

        if (!ok) {
            err = std::string("ple_vram_cache: CUDA allocation failed: ") + cudaGetErrorString(cudaGetLastError());
            shutdown_internal(false);
            return false;
        }

        std::memset(h_miss_ring, 0xFF, ring_bytes);
        *h_miss_head = 0u;
        miss_tail = 0u;
        step_counter = 0u;
        ready_buf.store(-1, std::memory_order_relaxed);
        promoted_rows.store(0, std::memory_order_relaxed);
        misses_observed.store(0, std::memory_order_relaxed);

        dev_desc.tag4 = d_tag4;
        dev_desc.vram_pool = d_vram_pool;
        dev_desc.host_uva_ple = uva_dev_ptr;
        dev_desc.miss_ring = m_miss_ring;
        dev_desc.miss_head = d_miss_head;
        dev_desc.set_mask = (uint32_t) (n_sets - 1ull);
        dev_desc.log2_sets = log2_s;
        dev_desc.n_rows = n_rows;
        dev_desc.rb_dev = rb_dev;
        dev_desc.rb_host = rb_host;
        dev_desc.fmt = fmt;

        if (table_ptr != nullptr) {
            table_ptr->set_pre_close_hook(&PleVramCache::Impl::pre_close_trampoline, this);
        }
        stop_promoter.store(false, std::memory_order_relaxed);
        active = true;
        promoter = std::thread([p = this] { p->promoter_loop(); });
        return true;
    }
};

PleVramCache::PleVramCache() : impl_(new Impl) {}
PleVramCache::~PleVramCache() { shutdown(); delete impl_; }

bool PleVramCache::init(PleTable& table, int device, uint64_t budget_mib, const PleConsts& consts,
                        std::string& err, uint64_t vram_headroom_bytes) {
    shutdown();
    if (budget_mib == 0) return false;
    if (!table.is_open() || table.mode() != PleIo::Mmap || table.raw_data_ptr() == nullptr) {
        err = "ple_vram_cache: requires an open in-memory (--ple-io ram / mmap) PLE table";
        return false;
    }
    const PleFormat fid = table.format_id();
    if (fid != PleFormat::BF16 && fid != PleFormat::Q8_0) {
        err = std::string("ple_vram_cache: format ") + table.format() + " not supported (BF16 and Q8_0 only)";
        return false;
    }
    const PleVramFormat fmt = (fid == PleFormat::BF16) ? PleVramFormat::BF16 : PleVramFormat::Q8_0;
    const uint32_t rb_host = ple_vram_row_stride_host(fmt);
    const uint32_t rb_dev = ple_vram_row_stride_dev(fmt);
    if (table.raw_row_bytes() != rb_host) {
        err = "ple_vram_cache: row byte stride mismatch";
        return false;
    }
    const uint64_t n_rows = table.rows();
    uint32_t log2_s = ple_vram_select_log2_sets(budget_mib, fmt, n_rows);
    if (log2_s == 0u) {
        err = "ple_vram_cache: budget too small for bijective 4-way quotient tagging";
        return false;
    }

    const strata::core::OnDevice on_dev(device);
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        while (log2_s > 0u) {
            const uint64_t n_sets = 1ull << log2_s;
            const uint64_t p_bytes = (uint64_t) kPleVramWays * n_sets * (uint64_t) rb_dev;
            const uint64_t t_bytes = n_sets * sizeof(uint32_t);
            if (p_bytes + t_bytes + vram_headroom_bytes <= (uint64_t) free_b) break;
            if (!ple_vram_bijective_ok(n_rows, log2_s - 1u)) {
                log2_s = 0u;
                break;
            }
            --log2_s;
        }
        if (log2_s == 0u) {
            err = "ple_vram_cache: insufficient Stage-0 free VRAM headroom";
            return false;
        }
    } else {
        (void) cudaGetLastError();
    }

    if (table.is_hugetlb_backed()) {
        std::fprintf(stderr, "strata ple_vram_cache: note: PLE table uses MAP_HUGETLB; attempting cudaHostRegister (falls back cleanly if kernel rejects hugetlb pinning)\n");
    }
    const uint64_t bigram_end = (PLE_N_HEADS > HEADS_PER_NGRAM) ? consts.offset[HEADS_PER_NGRAM] : (n_rows / 2ull);
    return impl_->init_common(table.raw_data_ptr(), n_rows, fmt, device, log2_s, bigram_end, &table, true, err);
}

bool PleVramCache::init_raw_for_test(const uint8_t* raw_ptr, uint64_t n_rows, PleVramFormat fmt, int device,
                                     uint32_t log2_sets, uint64_t bigram_end, std::string& err,
                                     bool register_uva) {
    shutdown();
    return impl_->init_common(raw_ptr, n_rows, fmt, device, log2_sets, bigram_end, nullptr, register_uva, err);
}

void PleVramCache::shutdown() {
    if (impl_ != nullptr) impl_->shutdown_internal(false);
}

bool PleVramCache::active() const noexcept {
    return impl_ != nullptr && impl_->active;
}

const PleVramCacheDev& PleVramCache::dev() const noexcept {
    return impl_->dev_desc;
}

void PleVramCache::maybe_install_promoted(void* stream) {
    if (!active() || stream == nullptr) return;
    if (strata::core::shared_kv_batch_prep_enabled()) {
        const bool has_pending =
            impl_->ready_buf.load(std::memory_order_acquire) >= 0 ||
            impl_->buf_state[0].load(std::memory_order_acquire) == Impl::kBufInFlight ||
            impl_->buf_state[1].load(std::memory_order_acquire) == Impl::kBufInFlight;
        if (!has_pending && (impl_->step_counter & 7u) != 0u) {
            ++impl_->step_counter;
            return;
        }
    }
    cudaStream_t cs = (cudaStream_t) stream;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cs, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        (void) cudaGetLastError();
        return;
    }
    const strata::core::OnDevice on_dev(impl_->device);

    // Reap ONLY buffers strictly in kBufInFlight (guaranteed to have a recorded ev_prom_done[b]).
    for (int b = 0; b < 2; ++b) {
        if (impl_->buf_state[b].load(std::memory_order_acquire) == Impl::kBufInFlight) {
            const cudaError_t q = cudaEventQuery(impl_->ev_prom_done[b]);
            if (q == cudaSuccess) {
                int exp = Impl::kBufInFlight;
                (void) impl_->buf_state[b].compare_exchange_strong(exp, Impl::kBufIdle, std::memory_order_acq_rel);
            } else if (q != cudaErrorNotReady) {
                (void) cudaGetLastError();
                int exp = Impl::kBufInFlight;
                (void) impl_->buf_state[b].compare_exchange_strong(exp, Impl::kBufIdle, std::memory_order_acq_rel);
            }
        }
    }

    bool installed = false;
    if (impl_->ready_buf.load(std::memory_order_acquire) >= 0) {
        // Non-blocking try_to_lock keeps hot decode/prefill latency at zero if promoter_loop is staging.
        std::unique_lock<std::mutex> dlk(impl_->dir_mu, std::try_to_lock);
        if (dlk.owns_lock()) {
            const int b = impl_->ready_buf.load(std::memory_order_acquire);
            if (b >= 0 && impl_->buf_state[b].load(std::memory_order_acquire) == Impl::kBufReady) {
                installed = impl_->submit_buf_locked(b, cs, false, nullptr);
            }
        }
    }

    // Periodically mirror GPU miss head (4 B async D2H) and nudge the off-hot-path promoter.
    if ((impl_->step_counter++ & 7u) == 0u || installed) {
        (void) cudaMemcpyAsync(impl_->h_miss_head, impl_->d_miss_head, sizeof(uint32_t),
                               cudaMemcpyDeviceToHost, cs);
        std::unique_lock<std::mutex> lk(impl_->mu, std::try_to_lock);
        if (lk.owns_lock()) {
            impl_->wake_req = true;
            lk.unlock();
            impl_->cv.notify_one();
        }
    }
}

bool PleVramCache::promote_rows_sync(const uint32_t* row_ids, size_t count, void* stream,
                                     std::string& err, bool force_admit) {
    if (!active()) { err = "ple_vram_cache: not active"; return false; }
    if (row_ids == nullptr || count == 0) return true;
    const strata::core::OnDevice on_dev(impl_->device);
    cudaStream_t cs = (cudaStream_t) stream;
    std::vector<PleVramPromoteItem> items;
    items.reserve(kPleVramPromoteMax);

    size_t pos = 0;
    while (pos < count) {
        const size_t chunk = std::min<size_t>(count - pos, kPleVramPromoteMax);
        std::lock_guard<std::mutex> dlk(impl_->dir_mu);

        // Strict FIFO drain: install any pending async batch FIRST before mutating `dir` again.
        const int pend = impl_->ready_buf.load(std::memory_order_acquire);
        if (pend >= 0 && !impl_->submit_buf_locked(pend, cs, true, &err)) {
            return false;
        }
        for (int b = 0; b < 2; ++b) {
            if (impl_->buf_state[b].load(std::memory_order_acquire) == Impl::kBufInFlight) {
                if (impl_->ev_prom_done[b] != nullptr) {
                    (void) cudaEventSynchronize(impl_->ev_prom_done[b]);
                }
                int exp = Impl::kBufInFlight;
                (void) impl_->buf_state[b].compare_exchange_strong(exp, Impl::kBufIdle, std::memory_order_acq_rel);
            }
        }

        impl_->dir.pack_promote_batch(row_ids + pos, chunk, items, kPleVramPromoteMax, force_admit);
        pos += chunk;
        if (items.empty()) continue;

        impl_->stage_items_to_buf(0, items);
        impl_->buf_state[0].store(Impl::kBufReady, std::memory_order_release);
        impl_->ready_buf.store(0, std::memory_order_release);
        if (!impl_->submit_buf_locked(0, cs, true, &err)) {
            return false;
        }
    }
    return true;
}

uint32_t PleVramCache::log2_sets() const noexcept { return active() ? impl_->dev_desc.log2_sets : 0u; }
uint64_t PleVramCache::cached_capacity_rows() const noexcept {
    return active() ? ((uint64_t) kPleVramWays << impl_->dev_desc.log2_sets) : 0ull;
}
uint64_t PleVramCache::pool_bytes() const noexcept { return active() ? impl_->pool_bytes : 0ull; }
uint64_t PleVramCache::tag_bytes() const noexcept { return active() ? impl_->tag_bytes : 0ull; }
PleVramFormat PleVramCache::format() const noexcept { return impl_->dev_desc.fmt; }
uint64_t PleVramCache::promoted_rows() const noexcept {
    return impl_ ? impl_->promoted_rows.load(std::memory_order_relaxed) : 0ull;
}
uint64_t PleVramCache::total_misses_observed() const noexcept {
    return impl_ ? impl_->misses_observed.load(std::memory_order_relaxed) : 0ull;
}
#endif

}  // namespace strata::kernels
