// src/kernels/cuda/elementwise.cu - P2.S5's glue kernels.  See the header for why each exists.
#include "strata/kernels/elementwise.hpp"
#include "strata/kernels/batch_meta.hpp"
#include "strata/kernels/dp4a.hpp"

#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace strata::kernels {
namespace {

constexpr int THREADS = 256;

__global__ void embedding_gather_kernel(const uint8_t* __restrict__ codes,
                                       const float* __restrict__ scales,
                                       const float* __restrict__ offsets, int64_t n,
                                       int code_bits, int code_bias, int group_elems,
                                       float* __restrict__ out) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int per_byte = 8 / code_bits;
    const unsigned mask = (1u << code_bits) - 1u;
    const int code = (codes[i / per_byte] >> ((i % per_byte) * code_bits)) & mask;
    const int64_t group = i / group_elems;
    const float product = __fmul_rn((float) (code + code_bias), scales[group]);
    out[i] = __fadd_rn(product, offsets ? offsets[group] : 0.0f);
}

/// `ggml_compute_softplus_f32`: `log1p(exp(x))`, with the large-x branch that avoids overflow.
///
/// The branch is not cosmetic. `exp(89)` overflows f32 and `exp(20)` is already 4.85e8 where `log1p` loses
/// relative precision; above 20 the function is `x` to within f32 anyway.
__device__ __forceinline__ float softplus_dev(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

__global__ void gdn_gate_kernel(const float* __restrict__ alpha, const float* __restrict__ dt,
                                const float* __restrict__ ssm_a, float* __restrict__ gate, int64_t h_v) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= h_v) return;
    const int64_t t = i / h_v;      // `n_tokens` is the leading dim; the real call has one token
    const int64_t h = i % h_v;
    gate[i] = softplus_dev(alpha[i] + dt[h]) * ssm_a[h];
    (void) t;
}

__global__ void scale_kernel(float* __restrict__ x, int64_t n, float s) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= s;
}

// `dst[i] += src[i]`.  See the header: this is what lets R4's GPU half and CPU half run at the same
// time and still add up to one `parts` buffer.
__global__ void add_kernel(float* __restrict__ dst, const float* __restrict__ src, long long n) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void to_f16_kernel(const float* __restrict__ x, uint16_t* __restrict__ y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = f16_from_f32(x[i]);
}

__global__ void to_bf16_kernel(const float* __restrict__ x, uint16_t* __restrict__ y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = bf16_from_f32(x[i]);
}

__global__ void silu_kernel(float* __restrict__ x, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    // DOUBLE then cast, matching `ref/gdn.py`'s numpy: its arrays are f32 but `np.exp` on an f32 array is
    // computed to f32 precision by a different algorithm than `expf`, and the reference is the oracle.  The
    // difference is in the last bits and this is one line.
    const double v = (double) x[i];
    x[i] = (float) (v / (1.0 + exp(-v)));
}

/// A bounded launch: a zero-length grid is illegal, and `n == 0` is a real call (an empty selection).
inline unsigned grid_for(int64_t n) { return (unsigned) ((n + THREADS - 1) / THREADS); }

/// One WARP per row, reduced through shuffles.  The rows here are short and few - (24, 256), (2, 256),
/// (4, 128) - so a block-per-row tree would spend its time in `__syncthreads` for 8 warps of 32, and the whole
/// call is 30 rows.  A warp reduction with NO shared memory and NO barrier is the shape that fits.
__global__ void rms_norm_weighted_kernel(float* __restrict__ x, const float* __restrict__ w, int64_t rows,
                                         int64_t cols, float eps) {

    const int lane = threadIdx.x & 31;
    const int64_t row = ((int64_t) blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    // **THE ROW GUARD IS NOT DECORATION, AND ITS ABSENCE WAS THE QSA BUG.**  The launcher rounds the grid up to
    // whole 4-warp blocks, so a call with `rows` = 2 - the QSA k-norm, the only non-multiple-of-4 row count in
    // the engine - runs EIGHT warps: rows 0 and 1 are the data, and rows 2 and 3 write 2*cols floats PAST the
    // end of `b.kcur`, which in the arena is exactly where `b.vcur` begins.  `b.vcur` was therefore silently
    // replaced by two rows of `rms_norm(...) * attn_k_norm`: a normalized vector with l2 ~20.6 against V's
    // ~5.7, which the attention then attended to.  `rope_neox_kernel` has had this guard all along.
    if (row >= rows) return;
    float* r = x + row * cols;
    float acc = 0.0f;
    for (int64_t c = lane; c < cols; c += 32) acc += r[c] * r[c];
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    // The MEAN, not the sum: `ref/qsa.py::rms_norm` divides by `np.mean(np.square(x))`.  Broadcasting the
    // reciprocal from lane 0 keeps all 32 lanes on the same value - computing `rsqrt` per lane would be the
    // same number but a needless 32-way divergence in the last bit.
    float inv = 0.0f;
    if (lane == 0) inv = rsqrtf(acc / (float) cols + eps);
    inv = __shfl_sync(0xFFFFFFFFu, inv, 0);
    for (int64_t c = lane; c < cols; c += 32) r[c] = (w ? r[c] * w[c] : r[c]) * inv;
}
#ifdef STRATA_Q4_OPT
// Adapted from Niko1221/Strata PR #9090 (MIT License): opt-in register-cached weight hoist above warp reduction (0-ULP exact).
__global__ void rms_norm_weighted_hoist_kernel(float* __restrict__ x, const float* __restrict__ w, int64_t rows,
                                               int64_t cols, float eps) {
    const int lane = threadIdx.x & 31;
    const int64_t row = ((int64_t) blockIdx.x * (blockDim.x >> 5)) + (threadIdx.x >> 5);
    if (row >= rows) return;
    float* r = x + row * cols;
    float xv[8];
    float wv[8];
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int64_t c = lane + (int64_t) k * 32;
        if (c < cols) {
            const float v = r[c];
            xv[k] = v;
            wv[k] = w ? w[c] : 1.0f;
            acc += v * v;
        }
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    float inv = 0.0f;
    if (lane == 0) inv = rsqrtf(acc / (float) cols + eps);
    inv = __shfl_sync(0xFFFFFFFFu, inv, 0);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int64_t c = lane + (int64_t) k * 32;
        if (c < cols) r[c] = (w ? xv[k] * wv[k] : xv[k]) * inv;
    }
}
static bool rmsnorm_hoist_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_RMSNORM_HOIST");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    return on;
}
#endif

void sync_if_needed(void* stream, const char* what) {
    if (stream != nullptr) return;
    const cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

bool check_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s launch: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

}  // namespace

void embedding_gather(const uint8_t* codes, const float* scales, const float* offsets,
                      int64_t n, int code_bits, int code_bias, int group_elems,
                      float* out, void* stream) {
    if (n <= 0) return;
    embedding_gather_kernel<<<grid_for(n), THREADS, 0, (cudaStream_t) stream>>>(
        codes, scales, offsets, n, code_bits, code_bias, group_elems, out);
    check_launch("embedding_gather");
}

void gdn_gate(const float* alpha, const float* dt, const float* ssm_a, float* gate, int64_t n_tokens,
              int64_t h_v, void* stream) {
    if (n_tokens <= 0 || h_v <= 0) return;
    const int64_t n = n_tokens * h_v;
    gdn_gate_kernel<<<grid_for(n), THREADS, 0, (cudaStream_t) stream>>>(alpha, dt, ssm_a, gate, h_v);
    check_launch("gdn_gate");
    sync_if_needed(stream, "gdn_gate");
}

void scale_inplace(float* x, int64_t n, float s, void* stream) {
    if (n <= 0) return;
    scale_kernel<<<grid_for(n), THREADS, 0, (cudaStream_t) stream>>>(x, n, s);
    check_launch("scale_inplace");
    sync_if_needed(stream, "scale_inplace");
}

void add_inplace(float* dst, const float* src, int64_t n, void* stream) {
    if (n <= 0) return;
    add_kernel<<<grid_for(n), THREADS, 0, (cudaStream_t) stream>>>(dst, src, n);
    check_launch("add_inplace");
    sync_if_needed(stream, "add_inplace");
}

void f32_to_f16_bulk(const float* x, uint16_t* y, int64_t n, void* stream) {
    if (n <= 0) return;
    to_f16_kernel<<<grid_for(n), THREADS, 0, (cudaStream_t) stream>>>(x, y, n);
    check_launch("f32_to_f16_bulk");
    sync_if_needed(stream, "f32_to_f16_bulk");
}

void f32_to_bf16_bulk(const float* x, uint16_t* y, int64_t n, void* stream) {
    if (n <= 0) return;
    to_bf16_kernel<<<grid_for(n), THREADS, 0, (cudaStream_t) stream>>>(x, y, n);
    check_launch("f32_to_bf16_bulk");
    sync_if_needed(stream, "f32_to_bf16_bulk");
}

void silu_inplace(float* x, int64_t n, void* stream) {
    if (n <= 0) return;
    silu_kernel<<<grid_for(n), THREADS, 0, (cudaStream_t) stream>>>(x, n);
    check_launch("silu_inplace");
    sync_if_needed(stream, "silu_inplace");
}

/// THE DOORBELL.  One thread, one INCREMENT - the cost is the launch, and inside a graph that is paid once.
///
/// **IT INCREMENTS THE MEMORY, AND IT DOES NOT TAKE THE VALUE AS AN ARGUMENT.**  The first version did -
/// doorbell_ring(d_seq, *(h_seq) + 1u) - and that is a CLONED LITERAL: the expression is evaluated on the HOST
/// at CAPTURE time, so the graph rings 1 on every replay and a host waiting for a change waits forever.  It
/// would have looked like a working doorbell on the first token, which is the worst way for it to be wrong.
/// **THE FENCE IS NOT DECORATION, AND ITS ABSENCE WAS COSTING ~10 ms PER TOKEN ON THE HOST SIDE.**
///
/// The ring PUBLISHES three buffers the host is about to read - `h_x_f`, `h_ids`, `h_weights` - so the increment
/// must be ordered after their writes, or the host can observe the ring and then read a payload that has not
/// landed.  `__threadfence_system()` is what orders them, and it covers the HOST as well as the device, which is
/// the whole point: the reader is the CPU.
///
/// Without it the host loop was compensating with a driver call.  `session_loop` polled with `cudaEventQuery`
/// on EVERY spin iteration, because round 195 had measured that a memory-only spin never saw the datum flip -
/// and that measurement was right about the symptom and wrong about the cause.  The cause is this missing fence:
/// the write was not ordered into host-visible memory, so no amount of reading it would show it, and the driver
/// call was flushing the whole pipeline enough to make it appear.  A 10-22 us driver call per iteration is a
/// very expensive substitute for one fence instruction.
///
/// **THE STORE IS VOLATILE**, like `doorbell_publish_kernel`'s.  On RDNA4 (gfx1201) a plain store to mapped pinned
/// memory stays in the GPU's L2 until the stream is synchronized - the host never saw the ring (tests/hip/handoff:
/// 0 of 100 rings seen without a sync; volatile, a system-scope atomic store or a fence after the store: 100 of 100).
__global__ void doorbell_ring_kernel(uint32_t* seq) {
    __threadfence_system();
    *(volatile uint32_t*) seq = *(volatile uint32_t*) seq + 1u;
#if defined(__HIPCC__)  // #697: HIP only; on RDNA4 the volatile store alone can sit in L2 until the stream syncs
    __threadfence_system();
#endif
}

__global__ void doorbell_wait_kernel(const volatile uint32_t* flag, const volatile uint32_t* seq) {
    const uint32_t want = *seq;
    while (*flag != want) strata_spin_pause();
    __threadfence_system();
}

void doorbell_wait(const uint32_t* d_flag, const uint32_t* d_seq, void* stream) {
    if (d_flag == nullptr || d_seq == nullptr) return;
    doorbell_wait_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(d_flag, d_seq);
    check_launch("doorbell_wait");
}

__global__ void copy_from_mapped_kernel(float4* __restrict__ dst, const volatile float4* src, int64_t n4) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (int64_t) gridDim.x * blockDim.x) {
        const float4 v = const_cast<const float4*>(src)[i];
        dst[i] = v;
    }
}

__global__ void copy_mapped_handoff_meta_kernel(float* dst_base, const float* src_base, long long hb_stride,
                                                long long sub_off, long long row_elems,
                                                const BatchStepMeta* __restrict__ meta, int dst_at_hbase) {
    const long long n4 = ((long long) meta->active_S * row_elems) / 4;
    const long long off = (long long) meta->hbase * hb_stride + sub_off;
    float4* dst = reinterpret_cast<float4*>(dst_at_hbase ? (dst_base + off) : dst_base);
    const float4* src = reinterpret_cast<const float4*>(dst_at_hbase ? src_base : (src_base + off));
    for (long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (long long) gridDim.x * blockDim.x) {
        dst[i] = src[i];
    }
}

#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__)
// Opt-in (STRATA_PP4_FUSED_HANDOFF=1, default 0): collapses the 3-segment PP4 decode handoff
// (R_, bo_, inj2_) into 1 kernel launch, and during CUDA Graph capture fuses the trailing egress
// doorbell_ring into the same kernel node (21 -> 6 graph nodes across 3 PP4 hops, bit-exact FP32).
__device__ uint32_t g_pp4_fused_handoff_counters[64];

struct FusedHandoff3Args {
    float* dst[3];
    const float* src[3];
    long long sub_off[3];
    long long row_elems[3];
    long long hb_stride;
    const BatchStepMeta* meta;
    int dst_at_hbase;
    uint32_t* d_seq;
    uint32_t counter_slot;
};

constexpr unsigned kFusedHandoffBlocks = 32u;

__global__ void __launch_bounds__(THREADS)
copy_mapped_handoff_meta_fused3_kernel(FusedHandoff3Args p) {
    const long long active_S = (long long) p.meta->active_S;
    const long long hbase_off = (long long) p.meta->hbase * p.hb_stride;
    const long long n4_0 = (active_S * p.row_elems[0]) >> 2;
    const long long n4_1 = (active_S * p.row_elems[1]) >> 2;
    const long long n4_2 = (active_S * p.row_elems[2]) >> 2;
    const long long n4_01 = n4_0 + n4_1;
    const long long total_n4 = n4_01 + n4_2;
    const long long stride = (long long) gridDim.x * blockDim.x;
    for (long long idx = (long long) blockIdx.x * blockDim.x + threadIdx.x; idx < total_n4; idx += stride) {
        int seg;
        long long li;
        if (idx < n4_0) {
            seg = 0;
            li = idx;
        } else if (idx < n4_01) {
            seg = 1;
            li = idx - n4_0;
        } else {
            seg = 2;
            li = idx - n4_01;
        }
        const long long off = hbase_off + p.sub_off[seg];
        float4* d = reinterpret_cast<float4*>(p.dst_at_hbase ? (p.dst[seg] + off) : p.dst[seg]);
        const float4* s = reinterpret_cast<const float4*>(p.dst_at_hbase ? p.src[seg] : (p.src[seg] + off));
        d[li] = s[li];
    }
    if (p.d_seq != nullptr) {
        __threadfence_system();
        __syncthreads();
        if (threadIdx.x == 0) {
            uint32_t* ctr = &g_pp4_fused_handoff_counters[p.counter_slot & 63u];
            const uint32_t prev = atomicAdd(ctr, 1u);
            if (prev == gridDim.x - 1u) {
                atomicExch(ctr, 0u);
                __threadfence_system();
                *(volatile uint32_t*) p.d_seq = *(volatile uint32_t*) p.d_seq + 1u;
            }
        }
    }
}

struct PendingHandoff3State {
    int count = 0;
    long long sum_row_elems = 0;
    void* stream = nullptr;
    int device = -1;
    bool has_capture_id = false;
    unsigned long long capture_id = 0;
    FusedHandoff3Args args{};
    bool has_egress_node = false;
    void* egress_stream = nullptr;
    unsigned long long egress_capture_id = 0;
    cudaGraphNode_t egress_node = nullptr;
    FusedHandoff3Args egress_args{};
};

thread_local PendingHandoff3State g_tls_handoff;

inline bool pp4_fused_handoff_enabled() {
    const char* q4 = std::getenv("STRATA_Q4_OPT");
    if (q4 != nullptr && q4[0] == '0') return false;
    const char* v = std::getenv("STRATA_PP4_FUSED_HANDOFF");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

inline void clear_pending_handoff_entries(PendingHandoff3State& st) noexcept {
    st.count = 0;
    st.sum_row_elems = 0;
    st.stream = nullptr;
    st.device = -1;
    st.has_capture_id = false;
    st.capture_id = 0;
}

inline void flush_pending_handoff_individually() {
    auto& st = g_tls_handoff;
    for (int i = 0; i < st.count; ++i) {
        copy_mapped_handoff_meta_kernel<<<64, 256, 0, (cudaStream_t) st.stream>>>(
            st.args.dst[i], st.args.src[i], st.args.hb_stride, st.args.sub_off[i], st.args.row_elems[i],
            st.args.meta, st.args.dst_at_hbase);
    }
    clear_pending_handoff_entries(st);
}
#endif

// the CPU rows of a verify window, skipping the rows the GPU plan computes itself (the
// pool writes +0.0 into those, so this writes +0.0 too): block = row, the plan's hit rows `dst[0, *count)`.
__global__ void copy_rows_from_mapped_kernel(float4* __restrict__ dst, const volatile float4* src, int64_t row4,
                                             const int32_t* __restrict__ hit_rows, const int32_t* __restrict__ count,
                                             const volatile uint32_t* wait_flag = nullptr, uint32_t wait_value = 0) {
    const int row = blockIdx.x;
    __shared__ int hit;
    if (threadIdx.x == 0) {
        if (wait_flag != nullptr) {   // 143-amdk: the wait_flag_ge launch folded in
            while (*wait_flag < wait_value) strata_spin_pause();
            __threadfence_system();
        }
        int h = 0;
        const int c = *count;
        for (int i = 0; i < c; ++i) h |= hit_rows[i] == row;
        hit = h;
    }
    __syncthreads();
    float4* d = dst + (int64_t) row * row4;
    if (hit) {
        for (int64_t i = threadIdx.x; i < row4; i += blockDim.x) d[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    } else {
        const volatile float4* sr = src + (int64_t) row * row4;
        for (int64_t i = threadIdx.x; i < row4; i += blockDim.x) d[i] = const_cast<const float4*>(sr)[i];
    }
}
namespace {
__global__ void scatter_rows_kernel(const float4* __restrict__ src, float4* dst, const int32_t* __restrict__ rows,
                                    int64_t w4) {
    const int64_t r = blockIdx.x;
    const float4* s = src + r * w4;
    float4* d = dst + (int64_t) rows[r] * w4;
    for (int64_t i = threadIdx.x; i < w4; i += blockDim.x) d[i] = s[i];
}
__global__ void scatter_rows_and_signal_kernel(const float4* __restrict__ src, float4* dst, const int32_t* __restrict__ rows,
                                               int64_t w4, uint32_t* __restrict__ done_ptr, uint32_t val,
                                               int* __restrict__ d_blocks_finished,
                                               uint32_t* __restrict__ flag_ptr, uint32_t flag_val) {
    const int64_t r = blockIdx.x;
    const float4* s = src + r * w4;
    float4* d = dst + (int64_t) rows[r] * w4;
    for (int64_t i = threadIdx.x; i < w4; i += blockDim.x) d[i] = s[i];
    if (done_ptr != nullptr || flag_ptr != nullptr) {
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence_system();
            if (atomicAdd(d_blocks_finished, 1) == (int) gridDim.x - 1) {
                *d_blocks_finished = 0;
                __threadfence_system();
                if (flag_ptr != nullptr) *flag_ptr = flag_val;
                if (done_ptr != nullptr) *done_ptr = val;
                __threadfence_system();
            }
        }
    }
}
__global__ void scatter_rows_and_signal_fixed_kernel(
    const float4* __restrict__ src, float4* dst, const int32_t* __restrict__ rows,
    const int32_t* __restrict__ d_count, int64_t w4,
    int* __restrict__ d_blocks_finished,
    uint32_t* __restrict__ flag_ptr, uint32_t flag_val) {
    const int64_t r = blockIdx.x;
    const int total_rows = d_count != nullptr ? *d_count : (int) gridDim.x;
    if (r < total_rows) {
        const float4* s = src + r * w4;
        float4* d = dst + (int64_t) rows[r] * w4;
        for (int64_t i = threadIdx.x; i < w4; i += blockDim.x) d[i] = s[i];
    }
    if (flag_ptr != nullptr) {
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence_system();
            if (atomicAdd(d_blocks_finished, 1) == (int) gridDim.x - 1) {
                *d_blocks_finished = 0;
                __threadfence_system();
                *flag_ptr = flag_val;
                __threadfence_system();
            }
        }
    }
}

template <int NT>
__global__ void __launch_bounds__(NT) peer_plan_kernel(
    const int32_t* __restrict__ ids, int n, int k,
    const int32_t* __restrict__ res, int n_expert,
    const uint8_t* cache_base, const unsigned long long* slot_off,
    long long blob,
    unsigned long long* __restrict__ grp_ptr,
    int32_t* __restrict__ grp_start,
    int32_t* __restrict__ grp_count,
    int32_t* __restrict__ grp_dst,
    int32_t* __restrict__ grp_tok,
    int32_t* __restrict__ grp_out_row) {
    constexpr int NW = NT / 32;
    __shared__ int32_t s_ids[NT];
    __shared__ int32_t s_slot[NT];
    __shared__ int32_t s_excl[NT];
    __shared__ int32_t s_wsum[NW];
    const int tid = threadIdx.x;

    int32_t eid = -1;
    int32_t slot = -1;
    if (tid < n) {
        eid = ids[tid];
        s_ids[tid] = eid;
        slot = (eid >= 0 && eid < n_expert) ? res[eid] : -1;
        s_slot[tid] = slot;
    } else {
        s_ids[tid] = -1;
        s_slot[tid] = -1;
    }
    __syncthreads();

    int first_j = tid;
    int rank_in_group = 0;
    int count_same = 0;
    if (tid < n && slot >= 0) {
        for (int j = 0; j < n; ++j) {
            if (s_slot[j] >= 0 && s_ids[j] == eid) {
                if (j < first_j) first_j = j;
                if (j < tid) ++rank_in_group;
                ++count_same;
            }
        }
    }

    const bool is_first = (tid < n && slot >= 0 && first_j == tid);
    const int my_cnt = is_first ? count_same : 0;
    const int my_pack = (my_cnt << 16) | (is_first ? 1 : 0);
    const int lane = tid & 31;
    const int warp = tid >> 5;

    int pref = my_pack;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        const int up = __shfl_up_sync(0xffffffffu, pref, d);
        if (lane >= d) pref += up;
    }
    s_excl[tid] = pref - my_pack;
    if (lane == 31) s_wsum[warp] = pref;
    __syncthreads();

    if (is_first) {
        int tot = s_excl[tid];
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            if (w < warp) tot += s_wsum[w];
        }
        const int grp_idx = tot & 0xffff;
        const int ent_start = tot >> 16;
        grp_ptr[grp_idx] = (unsigned long long) (cache_base + (slot_off ? (size_t) slot_off[slot] : (size_t) slot * (size_t) blob));
        grp_start[grp_idx] = ent_start;
    }

    if (tid < n && slot >= 0) {
        const int fj_warp = first_j >> 5;
        int fj_tot = s_excl[first_j];
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            if (w < fj_warp) fj_tot += s_wsum[w];
        }
        const int out_idx = (fj_tot >> 16) + rank_in_group;
        grp_dst[out_idx] = out_idx;
        grp_tok[out_idx] = tid / k;
        grp_out_row[out_idx] = tid;
    }

    if (tid == 0) {
        int groups = 0, entries = 0;
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            groups += (s_wsum[w] & 0xffff);
            entries += (s_wsum[w] >> 16);
        }
        grp_start[groups] = entries;
        grp_count[0] = groups;
        grp_count[1] = entries;
        grp_count[2] = 0;
        grp_count[3] = 0;
    }
}
__global__ void signal_done_kernel(uint32_t* __restrict__ ptr, uint32_t val) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        __threadfence_system();
        *ptr = val;
        __threadfence_system();
    }
}
}  // namespace
void signal_stream_done(uint32_t* d_ptr, uint32_t val, void* stream) {
    if (d_ptr != nullptr) {
        signal_done_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(d_ptr, val);
    }
}
void scatter_rows_f32(const float* src, float* dst, const int32_t* rows, int64_t n, int64_t width, void* stream) {
    if (n <= 0) return;
    if ((width & 3) != 0 || ((uintptr_t) dst & 15) != 0 || ((uintptr_t) src & 15) != 0) {
        std::fprintf(stderr, "scatter_rows_f32: width must be a multiple of 4 and both pointers 16-byte aligned\n");
        std::exit(1);
    }
    scatter_rows_kernel<<<(unsigned) n, 128, 0, (cudaStream_t) stream>>>((const float4*) src, (float4*) dst, rows, width / 4);
}
void scatter_rows_and_signal_f32(const float* src, float* dst, const int32_t* rows, int64_t n, int64_t width,
                                 uint32_t* d_done_ptr, uint32_t val, int* d_blocks_finished, void* stream,
                                 uint32_t* d_flag_ptr, uint32_t flag_val) {
    if (n <= 0) return;
    if ((width & 3) != 0 || ((uintptr_t) dst & 15) != 0 || ((uintptr_t) src & 15) != 0) {
        std::fprintf(stderr, "scatter_rows_and_signal_f32: width must be a multiple of 4 and both pointers 16-byte aligned\n");
        std::exit(1);
    }
    scatter_rows_and_signal_kernel<<<(unsigned) n, 128, 0, (cudaStream_t) stream>>>(
        (const float4*) src, (float4*) dst, rows, width / 4, d_done_ptr, val, d_blocks_finished, d_flag_ptr, flag_val);
}
void scatter_rows_and_signal_fixed_f32(const float* src, float* dst, const int32_t* rows,
                                       const int32_t* d_count, int64_t cap_entries, int64_t width,
                                       int* d_blocks_finished, void* stream,
                                       uint32_t* d_flag_ptr, uint32_t flag_val) {
    if (cap_entries <= 0) return;
    if ((width & 3) != 0 || ((uintptr_t) dst & 15) != 0 || ((uintptr_t) src & 15) != 0) {
        std::fprintf(stderr, "scatter_rows_and_signal_fixed_f32: alignment error\n");
        std::exit(1);
    }
    scatter_rows_and_signal_fixed_kernel<<<(unsigned) cap_entries, 128, 0, (cudaStream_t) stream>>>(
        (const float4*) src, (float4*) dst, rows, d_count, width / 4, d_blocks_finished, d_flag_ptr, flag_val);
}
void peer_plan(const int32_t* ids, int n, int k, const int32_t* res, int n_expert,
               const uint8_t* cache_base, const unsigned long long* slot_off, long long blob,
               unsigned long long* grp_ptr, int32_t* grp_start, int32_t* grp_count,
               int32_t* grp_dst, int32_t* grp_tok, int32_t* grp_out_row, void* stream) {
    if (n > 256) {   // the caller bounds n by a window's rows x top-10 (at most 160)
        std::fprintf(stderr, "peer_plan: %d entries, at most 256\n", n);
        std::exit(1);
    }
    if (n > 128)   // one thread per entry: a wider window (the 16-row build: 160 entries) takes the 256-thread block
        peer_plan_kernel<256><<<1, 256, 0, (cudaStream_t) stream>>>(
            ids, n, k, res, n_expert, cache_base, slot_off, blob,
            grp_ptr, grp_start, grp_count, grp_dst, grp_tok, grp_out_row);
    else
        peer_plan_kernel<128><<<1, 128, 0, (cudaStream_t) stream>>>(
            ids, n, k, res, n_expert, cache_base, slot_off, blob,
            grp_ptr, grp_start, grp_count, grp_dst, grp_tok, grp_out_row);
}
void copy_rows_from_mapped(float* dst, const float* src, int64_t rows, int64_t width, const int32_t* hit_rows,
                           const int32_t* count, void* stream) {
    if (rows <= 0) return;
    if ((width & 3) != 0 || ((uintptr_t) dst & 15) != 0 || ((uintptr_t) src & 15) != 0) {
        std::fprintf(stderr, "copy_rows_from_mapped: width must be a multiple of 4 and both pointers 16-byte aligned\n");
        std::exit(1);
    }
    copy_rows_from_mapped_kernel<<<(unsigned) rows, 128, 0, (cudaStream_t) stream>>>((float4*) dst, (const volatile float4*) src,
                                                                                  width / 4, hit_rows, count);
}
void copy_rows_from_mapped_after(const uint32_t* flag, uint32_t value, float* dst, const float* src, int64_t rows,
                                 int64_t width, const int32_t* hit_rows, const int32_t* count, void* stream) {
    if (rows <= 0) return;
    if ((width & 3) != 0 || ((uintptr_t) dst & 15) != 0 || ((uintptr_t) src & 15) != 0) {
        std::fprintf(stderr, "copy_rows_from_mapped_after: width must be a multiple of 4 and both pointers 16-byte aligned\n");
        std::exit(1);
    }
    copy_rows_from_mapped_kernel<<<(unsigned) rows, 128, 0, (cudaStream_t) stream>>>(
        (float4*) dst, (const volatile float4*) src, width / 4, hit_rows, count, (const volatile uint32_t*) flag, value);
}
void copy_from_mapped(float* dst, const float* src, int64_t n, void* stream) {
    if (n <= 0) return;
    if ((n & 3) != 0 || ((uintptr_t) dst & 15) != 0 || ((uintptr_t) src & 15) != 0) {
        std::fprintf(stderr, "copy_from_mapped: n must be a multiple of 4 and both pointers 16-byte aligned\n");
        std::exit(1);
    }
    const int64_t n4 = n / 4;
    const int blocks = (int) ((n4 + 255) / 256 < 64 ? (n4 + 255) / 256 : 64);
    copy_from_mapped_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>((float4*) dst, (const volatile float4*) src, n4);
    check_launch("copy_from_mapped");
}

// The fence after the doorbell's ring: 0.2.x HIP only (#697: on RDNA4 the volatile store alone can sit in L2 until the stream syncs).
// STRATA_PEER_AUTONOMOUS (the second card polls this word over PCIe) wants it on CUDA too; every other CUDA run keeps the kernel it had.
static int doorbell_fence_after() {
#if defined(__HIPCC__)
    return 1;
#else
    static const int v = [] { const char* e = std::getenv("STRATA_PEER_AUTONOMOUS"); return (e != nullptr && std::atoi(e) != 0) ? 1 : 0; }();
    return v;
#endif
}

__global__ void doorbell_publish_kernel(const float* __restrict__ x, const int32_t* __restrict__ ids,
                                        const float* __restrict__ w, int n, int k, float* x_out, int32_t* ids_out,
                                        float* w_out, uint32_t* seq, int fence_after) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) x_out[i] = x[i];
    if ((int) threadIdx.x < k) {
        ids_out[threadIdx.x] = ids[threadIdx.x];
        if (w_out != nullptr) w_out[threadIdx.x] = w[threadIdx.x];
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        *(volatile uint32_t*) seq = *(volatile uint32_t*) seq + 1u;
        if (fence_after) __threadfence_system();   // after the ring: HIP always (#697), CUDA only for STRATA_PEER_AUTONOMOUS
    }
}

__global__ void doorbell_publish_res_kernel(const float* __restrict__ x, const int32_t* __restrict__ ids,
                                            const int32_t* __restrict__ d_res, int n_expert, int n, int k,
                                            float* x_out, int32_t* ids_out, uint32_t* seq, int fence_after) {
    int any_miss = 0;
    if ((int) threadIdx.x < k) {
        const int32_t id = ids[threadIdx.x];
        ids_out[threadIdx.x] = id;
        if (d_res == nullptr || id < 0 || id >= n_expert || d_res[id] < 0) any_miss = 1;
    }
    if (__syncthreads_or(any_miss)) {
        for (int i = threadIdx.x; i < n; i += blockDim.x) x_out[i] = x[i];
        __threadfence_system();
    } else if ((int) threadIdx.x < k) {
        __threadfence_system();
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        *(volatile uint32_t*) seq = *(volatile uint32_t*) seq + 1u;
        if (fence_after) __threadfence_system();
    }
}

// #649 (HIP, STRATA_DOORBELL_STORE=1): the same publish, but the ring is STORED (the step's own number, known at
// capture) instead of read-modify-written over PCIe - one store, no read of host memory from the GPU.
__global__ void doorbell_publish_value_kernel(const float* __restrict__ x, const int32_t* __restrict__ ids,
                                              const float* __restrict__ w, int n, int k, float* x_out, int32_t* ids_out,
                                              float* w_out, uint32_t* seq, uint32_t value) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) x_out[i] = x[i];
    if ((int) threadIdx.x < k) { ids_out[threadIdx.x] = ids[threadIdx.x]; w_out[threadIdx.x] = w[threadIdx.x]; }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        *(volatile uint32_t*) seq = value;
        __threadfence_system();
    }
}

void doorbell_publish_value(const float* x, const int32_t* ids, const float* weights, int64_t n, int64_t k,
                            float* x_out, int32_t* ids_out, float* weights_out, uint32_t* d_seq, uint32_t value,
                            void* stream) {
    if (k > 1024) { std::fprintf(stderr, "doorbell_publish: k too large\n"); std::exit(1); }
    doorbell_publish_value_kernel<<<1, 1024, 0, (cudaStream_t) stream>>>(x, ids, weights, (int) n, (int) k, x_out,
                                                                          ids_out, weights_out, d_seq, value);
}

void doorbell_publish(const float* x, const int32_t* ids, const float* weights, int64_t n, int64_t k, float* x_out,
                      int32_t* ids_out, float* weights_out, uint32_t* d_seq, void* stream) {
    if (k > 1024) { std::fprintf(stderr, "doorbell_publish: k too large\n"); std::exit(1); }
    doorbell_publish_kernel<<<1, 1024, 0, (cudaStream_t) stream>>>(x, ids, weights, (int) n, (int) k, x_out, ids_out,
                                                                    weights_out, d_seq, doorbell_fence_after());
    check_launch("doorbell_publish");
}

void doorbell_publish_res(const float* x, const int32_t* ids, const int32_t* d_res, int n_expert, int64_t n, int64_t k,
                          float* x_out, int32_t* ids_out, uint32_t* d_seq, void* stream) {
    if (k > 1024) { std::fprintf(stderr, "doorbell_publish_res: k too large\n"); std::exit(1); }
    doorbell_publish_res_kernel<<<1, 1024, 0, (cudaStream_t) stream>>>(x, ids, d_res, n_expert, (int) n, (int) k,
                                                                        x_out, ids_out, d_seq, doorbell_fence_after());
    check_launch("doorbell_publish_res");
}

__global__ void copy_i32_from_mapped_kernel(int32_t* __restrict__ dst, const volatile int32_t* src, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (int64_t) gridDim.x * blockDim.x)
        dst[i] = src[i];
}

struct MappedCopies {
    MappedCopy c[8];
};

__global__ void copy_from_mapped_multi_kernel(MappedCopies a) {
    const MappedCopy c = a.c[blockIdx.y];
    const int64_t i0 = (int64_t) blockIdx.x * blockDim.x + threadIdx.x, st = (int64_t) gridDim.x * blockDim.x;
    if ((c.words & 3) == 0 && ((uintptr_t) c.dst & 15) == 0 && ((uintptr_t) c.src & 15) == 0) {
        const volatile float4* s = (const volatile float4*) c.src;
        for (int64_t i = i0; i < c.words / 4; i += st) ((float4*) c.dst)[i] = const_cast<const float4*>(s)[i];
    } else {
        const volatile int32_t* s = (const volatile int32_t*) c.src;
        for (int64_t i = i0; i < c.words; i += st) ((int32_t*) c.dst)[i] = s[i];
    }
}

void copy_i32_from_mapped(int32_t* dst, const int32_t* src, int64_t n, void* stream) {
    if (n <= 0) return;
    const unsigned bx = (unsigned) ((n + 127) / 128 < 64 ? (n + 127) / 128 : 64);
    copy_i32_from_mapped_kernel<<<bx < 1 ? 1 : bx, 128, 0, (cudaStream_t) stream>>>(
        dst, (const volatile int32_t*) src, n);
    check_launch("copy_i32_from_mapped");
}

#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__)
void reset_tls_handoff_state() {
    g_tls_handoff = PendingHandoff3State{};
}
#endif

void copy_mapped_handoff_meta(float* dst, const float* src, int64_t hb_stride, int64_t sub_off,
                              int64_t row_elems, const BatchStepMeta* meta, bool dst_at_hbase, void* stream) {
    if (!meta || row_elems <= 0) return;
    if ((row_elems & 3) != 0 || ((uintptr_t) dst & 15) != 0 || ((uintptr_t) src & 15) != 0 ||
        (hb_stride & 3) != 0 || (sub_off & 3) != 0) {
        std::fprintf(stderr, "copy_mapped_handoff_meta: alignment/divisibility error\n");
        std::exit(1);
    }
#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__)
    if (pp4_fused_handoff_enabled()) {
        auto& st = g_tls_handoff;
        st.has_egress_node = false;
        int cur_dev = -1;
        if (cudaGetDevice(&cur_dev) != cudaSuccess) {
            (void) cudaGetLastError();
            cur_dev = -1;
        }
        cudaStreamCaptureStatus cur_cap_st = cudaStreamCaptureStatusNone;
        unsigned long long cur_cap_id = 0;
        if (cudaStreamGetCaptureInfo_v2((cudaStream_t) stream, &cur_cap_st, &cur_cap_id, nullptr, nullptr, nullptr) !=
            cudaSuccess) {
            (void) cudaGetLastError();
            cur_cap_st = cudaStreamCaptureStatusNone;
            cur_cap_id = 0;
        }
        const bool cur_capturing =
            (cur_cap_st == cudaStreamCaptureStatusActive || cur_cap_st == cudaStreamCaptureStatusInvalidated);
        const int dir = dst_at_hbase ? 1 : 0;
        if (st.count > 0) {
            const bool stale_boundary =
                (st.stream != stream) || (st.device >= 0 && cur_dev >= 0 && st.device != cur_dev) ||
                (st.has_capture_id != cur_capturing) ||
                (st.has_capture_id && cur_capturing && st.capture_id != cur_cap_id);
            if (stale_boundary) {
                std::fprintf(stderr,
                             "strata: copy_mapped_handoff_meta discarding %d stale buffered handoff entries across "
                             "stream/capture/device boundary (prev_dev=%d cur_dev=%d prev_cap=%llu cur_cap=%llu)\n",
                             st.count, st.device, cur_dev, st.capture_id, cur_cap_id);
                clear_pending_handoff_entries(st);
            } else {
                const bool same_base = dir ? (dst == st.args.dst[0]) : (src == st.args.src[0]);
                const bool compat = (st.args.hb_stride == (long long) hb_stride) &&
                                    (st.args.meta == meta) && (st.args.dst_at_hbase == dir) && same_base &&
                                    (st.count < 3) && ((long long) sub_off > st.args.sub_off[st.count - 1]);
                if (!compat) {
                    flush_pending_handoff_individually();
                    check_launch("copy_mapped_handoff_meta");
                }
            }
        }
        if (st.count == 0 && (long long) row_elems >= (long long) hb_stride) {
            // Standalone full-stride copy: dispatch immediately without buffering.
            copy_mapped_handoff_meta_kernel<<<64, 256, 0, (cudaStream_t) stream>>>(
                dst, src, (long long) hb_stride, (long long) sub_off, (long long) row_elems, meta, dir);
            check_launch("copy_mapped_handoff_meta");
            return;
        }
        const int idx = st.count;
        if (idx == 0) {
            st.stream = stream;
            st.device = cur_dev;
            st.has_capture_id = cur_capturing;
            st.capture_id = cur_capturing ? cur_cap_id : 0;
            st.args = FusedHandoff3Args{};
            st.args.hb_stride = (long long) hb_stride;
            st.args.meta = meta;
            st.args.dst_at_hbase = dir;
            st.sum_row_elems = 0;
        }
        st.args.dst[idx] = dst;
        st.args.src[idx] = src;
        st.args.sub_off[idx] = (long long) sub_off;
        st.args.row_elems[idx] = (long long) row_elems;
        st.sum_row_elems += (long long) row_elems;
        st.count = idx + 1;
        if (st.count == 3) {
            const FusedHandoff3Args launch_args = st.args;
            clear_pending_handoff_entries(st);
            copy_mapped_handoff_meta_fused3_kernel<<<kFusedHandoffBlocks, THREADS, 0, (cudaStream_t) stream>>>(
                launch_args);
            check_launch("copy_mapped_handoff_meta_fused3");
            if (launch_args.dst_at_hbase) {
                cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
                unsigned long long cap_id = 0;
                cudaGraph_t cap_graph = nullptr;
                const cudaGraphNode_t* deps = nullptr;
                size_t num_deps = 0;
                const cudaError_t cap_err = cudaStreamGetCaptureInfo_v2(
                    (cudaStream_t) stream, &cap_st, &cap_id, &cap_graph, &deps, &num_deps);
                if (cap_err == cudaSuccess &&
                    cap_st == cudaStreamCaptureStatusActive && num_deps == 1 && deps != nullptr) {
                    st.has_egress_node = true;
                    st.egress_stream = stream;
                    st.egress_capture_id = cap_id;
                    st.egress_node = deps[0];
                    st.egress_args = launch_args;
                } else if (cap_err != cudaSuccess) {
                    (void) cudaGetLastError();
                }
            }
        }
        return;
    }
#endif
    copy_mapped_handoff_meta_kernel<<<64, 256, 0, (cudaStream_t) stream>>>(
        dst, src, (long long) hb_stride, (long long) sub_off, (long long) row_elems, meta,
        dst_at_hbase ? 1 : 0);
    check_launch("copy_mapped_handoff_meta");
}

void copy_from_mapped_multi(const MappedCopy* copies, int n, void* stream) {
    if (n <= 0) return;
    if (n > 8) { std::fprintf(stderr, "copy_from_mapped_multi: at most 8 copies\n"); std::exit(1); }
    const char* e = std::getenv("STRATA_MTP_MULTI_COPY");
    const bool multi_on = e == nullptr || e[0] != '0';
    if (!multi_on) {
        for (int i = 0; i < n; ++i) {
            const MappedCopy& c = copies[i];
            if (c.words > 1024 && (c.words & 3) == 0 && ((uintptr_t) c.dst & 15) == 0 && ((uintptr_t) c.src & 15) == 0)
                copy_from_mapped((float*) c.dst, (const float*) c.src, c.words, stream);
            else
                copy_i32_from_mapped((int32_t*) c.dst, (const int32_t*) c.src, c.words, stream);
        }
        return;
    }
    MappedCopies a{};
    int64_t most = 0;
    for (int i = 0; i < n; ++i) {
        a.c[i] = copies[i];
        most = copies[i].words > most ? copies[i].words : most;
    }
    const int64_t units = (most + 3) / 4;
    const unsigned bx = (unsigned) ((units + 255) / 256 < 32 ? (units + 255) / 256 : 32);
    copy_from_mapped_multi_kernel<<<dim3(bx < 1 ? 1 : bx, (unsigned) n), 256, 0, (cudaStream_t) stream>>>(a);
    check_launch("copy_from_mapped_multi");
}

void doorbell_ring(uint32_t* d_seq, void* stream) {
    if (d_seq == nullptr) return;
#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__)
    if (pp4_fused_handoff_enabled()) {
        auto& st = g_tls_handoff;
        if (st.count > 0) {
            int cur_dev = -1;
            if (cudaGetDevice(&cur_dev) != cudaSuccess) {
                (void) cudaGetLastError();
                cur_dev = -1;
            }
            cudaStreamCaptureStatus cur_cap_st = cudaStreamCaptureStatusNone;
            unsigned long long cur_cap_id = 0;
            if (cudaStreamGetCaptureInfo_v2((cudaStream_t) stream, &cur_cap_st, &cur_cap_id, nullptr, nullptr, nullptr) !=
                cudaSuccess) {
                (void) cudaGetLastError();
                cur_cap_st = cudaStreamCaptureStatusNone;
                cur_cap_id = 0;
            }
            const bool cur_capturing =
                (cur_cap_st == cudaStreamCaptureStatusActive || cur_cap_st == cudaStreamCaptureStatusInvalidated);
            const bool same_ctx = (st.stream == stream) &&
                                  (st.device < 0 || cur_dev < 0 || st.device == cur_dev) &&
                                  (st.has_capture_id == cur_capturing) &&
                                  (!st.has_capture_id || st.capture_id == cur_cap_id);
            if (same_ctx) {
                flush_pending_handoff_individually();
                check_launch("copy_mapped_handoff_meta");
            } else {
                clear_pending_handoff_entries(st);
            }
        }
        if (st.has_egress_node && st.egress_stream == stream) {
            const cudaGraphNode_t prev_node = st.egress_node;
            const unsigned long long prev_cap_id = st.egress_capture_id;
            FusedHandoff3Args patched = st.egress_args;
            st.has_egress_node = false;
            st.egress_node = nullptr;
            st.egress_stream = nullptr;
            cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
            unsigned long long cap_id = 0;
            cudaGraph_t cap_graph = nullptr;
            const cudaGraphNode_t* deps = nullptr;
            size_t num_deps = 0;
            const cudaError_t cap_err = cudaStreamGetCaptureInfo_v2(
                (cudaStream_t) stream, &cap_st, &cap_id, &cap_graph, &deps, &num_deps);
            if (cap_err == cudaSuccess &&
                cap_st == cudaStreamCaptureStatusActive && cap_id == prev_cap_id && num_deps == 1 &&
                deps != nullptr && deps[0] == prev_node) {
                cudaKernelNodeParams knp{};
                const cudaError_t get_err = cudaGraphKernelNodeGetParams(prev_node, &knp);
                if (get_err == cudaSuccess &&
                    knp.func == reinterpret_cast<void*>(copy_mapped_handoff_meta_fused3_kernel)) {
                    patched.d_seq = d_seq;
                    patched.counter_slot = (uint32_t) ((((uintptr_t) d_seq >> 2) ^ ((uintptr_t) d_seq >> 12)) & 63u);
                    void* kparams[1] = {&patched};
                    knp.kernelParams = kparams;
                    const cudaError_t set_err = cudaGraphKernelNodeSetParams(prev_node, &knp);
                    if (set_err == cudaSuccess) {
                        sync_if_needed(stream, "doorbell_ring");
                        return;
                    }
                    (void) cudaGetLastError();
                } else if (get_err != cudaSuccess) {
                    (void) cudaGetLastError();
                }
            } else if (cap_err != cudaSuccess) {
                (void) cudaGetLastError();
            }
        }
    }
#endif
    doorbell_ring_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(d_seq);
    check_launch("doorbell_ring");
    sync_if_needed(stream, "doorbell_ring");
}

void rms_norm_weighted(float* x, const float* w, int64_t rows, int64_t cols, float eps, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    // 4 warps per block, so a row count that is not a multiple of 4 wastes at most 3 warps rather than
    // launching a block per row for a 2-row call.
    const unsigned warps_per_block = 4;
    const unsigned grid = (unsigned) ((rows + warps_per_block - 1) / warps_per_block);
#ifdef STRATA_Q4_OPT
    if (cols <= 256 && rmsnorm_hoist_enabled()) {
        rms_norm_weighted_hoist_kernel<<<grid, warps_per_block * 32, 0, (cudaStream_t) stream>>>(x, w, rows, cols, eps);
    } else {
        rms_norm_weighted_kernel<<<grid, warps_per_block * 32, 0, (cudaStream_t) stream>>>(x, w, rows, cols, eps);
    }
#else
    rms_norm_weighted_kernel<<<grid, warps_per_block * 32, 0, (cudaStream_t) stream>>>(x, w, rows, cols, eps);
#endif
    check_launch("rms_norm_weighted");
    sync_if_needed(stream, "rms_norm_weighted");
}

}  // namespace strata::kernels
