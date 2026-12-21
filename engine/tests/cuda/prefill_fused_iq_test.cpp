// prefill_fused_iq_test - #136: the fused int8 expert kernels for the native packs (moe_fused_iq.hpp, STRATA_PF_FUSED=1)
// on random native expert blobs ([gate rows | up rows | down rows], GGUF blocks) and random routing, per format pair,
// against
//   - a double-precision reference: the weights dequantized by ggml's own to_float, times the FP32 activations
//     (gate/up, SwiGLU, down), and
//   - the MMQ path in prefill.cpp's sequence (gather_native into 16-expert groups, q8_1 of the slots' activations,
//     gate/up, SwiGLU, q8_1 of H, down).
// Both round the activations and H to int8 per 32 values, differently, so this is not a bitwise test: the fused
// path's error against the reference has to be comparable to MMQ's own (at most 1.5x its RMS and 2x its worst row).
// The pairs cover every format the kernels take: gate/up IQ2_XXS IQ2_XS IQ2_S IQ3_XXS IQ3_S IQ4_XS, down Q2_0 IQ4_NL.
// Part 1 (reference), per pair: 256 tokens over 64 experts, skewed routing - experts with 0 rows, with one, with
// several 64-row tiles - an all-zero token, per-expert blobs at unrelated (2-byte aligned) addresses, three launches of
// different expert ranges.  Part 2 (timing): one layer at the engine's chunks (2048, 3584, 8192 tokens; 512 experts,
// top 10) on both paths and on MMQ's products alone (no gathers), for the IQ2_XS, IQ3_XXS and IQ3_S packs' most
// common layers, with the grouping checked and a sample of rows against the reference.  --no-ref, --no-timing,
// --only=NAME, --edge, --chunks=A,B, --blob-shift=N, --host-blobs=N [--expect-fallback | --expect-no-fallback] (the first N experts' blobs in host memory: the weight-staging
// check fails for the launches that hold one and they take the unstaged kernel, same output bits), --unset-pf-fused (STRATA_PF_FUSED left unset instead of set to 1: the engine's default, for the
// STRATA_PF_FUSED_Q2N=1 ctest entry).  Exit 77 without a CUDA device of sm_80 or newer.
#include "strata/core/emulate.hpp"
#include "strata/prefill/moe_fused_iq.hpp"
#include "strata/prefill/mmq_ids_margin.hpp"
#include "strata/prefill/moe_mmq.hpp"

#include "ggml.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

// the trellis types' codebooks (CUDA STRATA_PF_FUSED_TQ=1 pairs): the fp16 one (the format definition, ggml-common-tq.h, host data in a C++ file)
// for the reference, and the int8 one the kernels read (tq_lut_i8.cuh, a __device__ table there: read here as host data) for the int8 model
#pragma push_macro("__device__")
#undef __device__
#define __device__
#include "../../third_party/ggml/ggml-common-tq.h"   // (a HIP build compiles this file as HIP: the empty __device__ keeps both tables host data)
#include "../../src/kernels/cuda/tq_lut_i8.cuh"
#pragma pop_macro("__device__")

namespace {
namespace mmq = strata::prefill::mmq;
namespace fused = strata::prefill::fused;

// The compiled geometry's widths (Flash-Next: 2560 x 640, 512 experts, top 10): build with -DSTRATA_GEOMETRY=<name> to test another shape.
constexpr int N = fused::kMoeEmbd, FF = fused::kMoeFF, FF2 = fused::kMoeGuRows, K = (int) strata::core::kCompiledGeometry.n_expert_used, GROUP = 16;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

struct Dev {
    void* p = nullptr;
    explicit Dev(size_t n) { ck(cudaMalloc(&p, n), "cudaMalloc"); }
    ~Dev() { (void)cudaFree(p); }
    Dev(const Dev&) = delete;
    Dev& operator=(const Dev&) = delete;
    template <typename T> T* as() const { return (T*) p; }
};

struct Pair {
    ggml_type gu, d;
    const char* name;
};
// MMQ covers this pair (the HIP build has no Q4_K / Q5_K / Q5_1 MMQ: those pairs are checked against the reference only)
// (the NVFP4 pair is judged against the reference alone: MMQ's NVFP4 products have no per-expert scales - the engine applies the blob's tail around them - and run_mmq below does not)
bool nvfp4_pair(const Pair& p) { return p.gu == GGML_TYPE_NVFP4 && p.d == GGML_TYPE_NVFP4; }
bool mmq_ok(const Pair& p) { return !nvfp4_pair(p) && mmq::supported((int) p.gu) && mmq::supported((int) p.d); }

// The trellis types (Gyro: TQ2_T 144, TQK6 145, TQK7 146; agentionai's ids) are outside the pinned ggml's type table: their sizes and their
// dequantization here, from the format definition (third_party/ggml/ggml-common-tq.h's header comment), not from the kernels' code.
bool tq_type(ggml_type t) { return (int) t >= 144 && (int) t <= 146; }
size_t type_size(ggml_type t) { return (int) t == 144 ? 34 : (int) t == 145 ? 26 : (int) t == 146 ? 30 : ggml_type_size(t); }
int64_t blck_size(ggml_type t) { return tq_type(t) ? 128 : ggml_blck_size(t); }
size_t row_size(ggml_type t, int64_t n) { return (size_t) (n / blck_size(t)) * type_size(t); }
float fp16_bits(uint16_t h) {   // IEEE half -> float
    const uint32_t s = (uint32_t) (h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
    uint32_t f;
    if (e == 0) return (h >> 15 ? -1.0f : 1.0f) * std::ldexp((float) m, -24);   // zero and subnormals
    if (e == 31) f = s | 0x7f800000u | (m << 13);
    else f = s | ((e + 112) << 23) | (m << 13);
    float v;
    std::memcpy(&v, &f, 4);
    return v;
}
// one 128-weight trellis block: step t (32 steps, 4 weights each) has a 15-bit state; TQ2_T: qs[(t + 31) % 32] << 8 | qs[t]; TQK (K = 6 / 7):
// the 16 stream bits from bit (31 - t) K of the circular stream of 32 K bits, LSB first.  x = state * 0x9e3779b1, points x >> 21 and
// (x >> 10) & 2047, two weights each.  int8cb: the int8 codebook times TQ_LUT_I8_SCALE (what the kernels and MMQ read) instead of the fp16 one.
void tq_block(int t, const uint8_t* b, float* out, bool int8cb) {
    uint16_t dh;
    std::memcpy(&dh, b, 2);
    const float d = fp16_bits(dh);
    const uint8_t* qs = b + 2;
    const int K = t == 145 ? 6 : t == 146 ? 7 : 8, nbits = 32 * K;
    auto bit = [&](int i) { i %= nbits; return (qs[i >> 3] >> (i & 7)) & 1; };
    for (int st = 0; st < 32; ++st) {
        uint32_t s = 0;
        if (t == 144) s = ((uint32_t) qs[(st + 31) % 32] << 8) | qs[st];
        else for (int k = 0; k < 16; ++k) s |= (uint32_t) bit((31 - st) * K + k) << k;
        const uint32_t x = (s & 0x7fffu) * 0x9e3779b1u;
        const uint32_t pt[2] = {x >> 21, (x >> 10) & 2047u};
        for (int h = 0; h < 2; ++h)
            for (int c = 0; c < 2; ++c)
                out[4 * st + 2 * h + c] = int8cb ? d * TQ_LUT_I8_SCALE * (float) (int8_t) (tq_lut_i8[pt[h]] >> (8 * c))
                                                 : d * fp16_bits(tq_lut_f16[2 * pt[h] + c]);
    }
}

// --folded (trellis pairs): the Gyro packs' Hadamard-folded experts (include/strata/kernels/cpu/hadamard.hpp): the weights are taken as stored
// (W' = W diag(s) H^T), so every activation entering them is rotated first, y = H_128 (s * x) / sqrt(128) per 128 values, with random signs.
// The reference rotates on the host (this function, from the definition); the fused path's H rotation is set_down_rotation, MMQ's is
// hadamard128_rows (the same device code: the reference is the independent side); the gate/up input is rotated on the host for every path.
int g_blob_shift = 0;   // --blob-shift=N (even, 0-14; the timing part): every expert blob starts N bytes past its 16-byte aligned place, as in the engine's cache slots (stage-ring and slot offsets are only 2-byte aligned); use it with S20_NOMMQ=1 (MMQ wants aligned blobs)
bool g_folded = false;
int g_host_blobs = 0;       // --host-blobs=N (the timing part): the first N experts' blobs in pinned host memory, see timing_part; use with --no-ref (the reference part is not affected)
int g_expect_fallback = 0;  // --expect-fallback (+1) / --expect-no-fallback (-1): with --host-blobs, require that some / no launch took the unstaged kernel
void rot128(float* x, int n, const float* signs) {
    for (int b = 0; b < n; b += 128) {
        double v[128];
        for (int i = 0; i < 128; ++i) v[i] = (double) x[b + i] * (signs ? signs[b + i] : 1.0f);
        for (int st = 1; st < 128; st <<= 1)
            for (int i = 0; i < 128; ++i)
                if (!(i & st)) { const double a = v[i], c = v[i + st]; v[i] = a + c; v[i + st] = a - c; }
        for (int i = 0; i < 128; ++i) x[b + i] = (float) (v[i] / std::sqrt(128.0));
    }
}
const float* g_rot_signs_dev = nullptr;   // the down input's signs on the device while a folded pair runs
bool g_rot_on = false;
struct Folded {   // a folded trellis pair's signs (host and device); inactive for every other pair
    bool on = false;
    std::vector<float> sx, sh;
    std::unique_ptr<struct Dev> dsh;
    Folded(bool tq, int64_t rows) {
        (void) rows;
        if (!g_folded || !tq) return;
        on = true;
        std::mt19937 rs(20261111);   // (its own generator: every other draw of the test is unchanged)
        sx.resize((size_t) N);
        sh.resize((size_t) FF);
        for (float& v : sx) v = (rs() & 1) ? 1.0f : -1.0f;
        for (float& v : sh) v = (rs() & 1) ? 1.0f : -1.0f;
        dsh = std::make_unique<Dev>(sh.size() * 4);
        ck(cudaMemcpy(dsh->p, sh.data(), sh.size() * 4, cudaMemcpyHostToDevice), "signs");
        g_rot_signs_dev = dsh->as<float>();
        g_rot_on = true;
    }
    ~Folded() { g_rot_signs_dev = nullptr; g_rot_on = false; }
    void rotate_x(std::vector<float>& x) const {   // the gate/up input, every token, on the host (all paths read the rotated rows)
        if (on) for (size_t t = 0; t < x.size() / N; ++t) rot128(x.data() + t * N, N, sx.data());
    }
};

struct Geo {
    size_t gu_row, d_row, up_off, down_off, bytes;
    explicit Geo(const Pair& p) {
        gu_row = row_size(p.gu, N);
        d_row = row_size(p.d, FF);
        up_off = gu_row * FF;
        down_off = 2 * up_off;
        bytes = down_off + d_row * N;
        if (nvfp4_pair(p)) bytes += 16;   // the blob's tail {s_gate, s_up, s_down, 0} (cpu::NativeFmt::tail_off = down_off + d_row n_embd)
    }
    fused::NativeGeom native(const Pair& p) const {
        fused::NativeGeom g;
        g.gu_type = (int) p.gu; g.d_type = (int) p.d; g.gu_row = gu_row; g.d_row = d_row; g.up_off = up_off;
        g.down_off = down_off;
        return g;
    }
};

// random blocks with a sane fp16 scale `d` at each block's start (every format here begins with it): scales chosen so
// STRATA_PF_F16=1: the covered formats run on F16 weights (moe_f16_kq.cu, native_f16_kernel), not the int8 kernels
bool f16_on() {
    const char* v = std::getenv("STRATA_PF_F16");
    // STRATA_PF_FUSED_F16=1 / STRATA_PF_FUSED_WS=1 (the int8 kernels' f16 mma form, #3779): F16 products too, so the same limits
    const char* f = std::getenv("STRATA_PF_FUSED_F16");
    const char* w = std::getenv("STRATA_PF_FUSED_WS");
    return (v != nullptr && v[0] == '1') || (f != nullptr && f[0] == '1') || (w != nullptr && w[0] == '1');
}

// that the weights' typical size is that of a 2-3 bit expert (a few hundredths)
void fill_matrix(uint8_t* m, ggml_type t, int64_t rows, int64_t cols, std::mt19937& rng) {
    const size_t bs = type_size(t), nb = (size_t) rows * (size_t) (cols / blck_size(t));
    std::uniform_int_distribution<int> byte(0, 255);
    const float lo = t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K ? 0.00004f : t == GGML_TYPE_Q5_1 ? 0.0006f
                   : t == GGML_TYPE_Q8_0 ? 0.0001f : t == GGML_TYPE_IQ3_S ? 0.0004f : t == GGML_TYPE_IQ4_XS ? 0.00005f
                   : t == GGML_TYPE_IQ4_NL ? 0.0002f : t == GGML_TYPE_Q2_0 ? 0.004f : t == GGML_TYPE_Q6_K ? 0.000005f
                   : tq_type(t) ? 0.003f : 0.0008f;
    std::uniform_real_distribution<float> sc(lo, 6.0f * lo);
    for (size_t i = 0; i < nb * bs; ++i) m[i] = (uint8_t) byte(rng);
    if (t == GGML_TYPE_NVFP4) {   // four UE4M3 scale bytes then 32 bytes of codes: scales 0x28..0x58 (2^-2 .. 2^4 raw, finite, bit 7 clear), the codes as drawn
        std::uniform_int_distribution<int> ub(0x28, 0x58);
        for (size_t b = 0; b < nb; ++b)
            for (int k = 0; k < 4; ++k) m[b * bs + (size_t) k] = (uint8_t) ub(rng);
        return;
    }
    for (size_t b = 0; b < nb; ++b) {
        const ggml_fp16_t h = ggml_fp32_to_fp16(sc(rng));
        std::memcpy(m + b * bs + (t == GGML_TYPE_Q6_K ? 208 : 0), &h, 2);   // (Q6_K keeps d at its end; its 16 int8 scales stay random bytes)
        if (t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K || t == GGML_TYPE_Q5_1) {   // the minimum's scale, either sign
            const ggml_fp16_t h2 = ggml_fp32_to_fp16(sc(rng) * ((rng() & 1) ? 1.0f : -1.0f) * (t == GGML_TYPE_Q5_1 ? 4.0f : 1.0f));
            std::memcpy(m + b * bs + 2, &h2, 2);
        }
    }
}
std::vector<uint8_t> make_blob(const Pair& p, const Geo& g, std::mt19937& rng) {
    std::vector<uint8_t> b(g.bytes);
    fill_matrix(b.data(), p.gu, 2 * FF, N, rng);
    fill_matrix(b.data() + g.down_off, p.d, N, FF, rng);
    if (nvfp4_pair(p)) {   // the per-expert scales, about 1e-4 (a ModelOpt weight_scale_2): three of them, then a zero word
        std::uniform_real_distribution<float> ss(2e-4f, 2e-3f);
        const float t[4] = {ss(rng), ss(rng), ss(rng), 0.0f};
        std::memcpy(b.data() + g.bytes - 16, t, 16);
    }
    return b;
}

// ggml's dequantized weights: gate [FF][N], up [FF][N], down [N][FF]
// (the trellis types: tq_block above; int8cb = the int8 codebook the kernels read, for the int8 model)
void dequant(const Pair& p, const Geo& g, const std::vector<uint8_t>& b, std::vector<float>& gu, std::vector<float>& dn, bool int8cb = false) {
    gu.resize((size_t) 2 * FF * N);
    dn.resize((size_t) N * FF);
    if (tq_type(p.gu) || tq_type(p.d)) {
        if (!tq_type(p.gu) || !tq_type(p.d)) throw std::runtime_error("a trellis pair needs both formats trellis");
        for (int r = 0; r < 2 * FF; ++r)
            for (int k = 0; k < N; k += 128) tq_block((int) p.gu, b.data() + (size_t) r * g.gu_row + (size_t) (k / 128) * type_size(p.gu), gu.data() + (size_t) r * N + k, int8cb);
        for (int r = 0; r < N; ++r)
            for (int k = 0; k < FF; k += 128) tq_block((int) p.d, b.data() + g.down_off + (size_t) r * g.d_row + (size_t) (k / 128) * type_size(p.d), dn.data() + (size_t) r * FF + k, int8cb);
        return;
    }
    const auto* tg = ggml_get_type_traits(p.gu);
    const auto* td = ggml_get_type_traits(p.d);
    for (int r = 0; r < 2 * FF; ++r) tg->to_float(b.data() + (size_t) r * g.gu_row, gu.data() + (size_t) r * N, N);
    for (int r = 0; r < N; ++r) td->to_float(b.data() + g.down_off + (size_t) r * g.d_row, dn.data() + (size_t) r * FF, FF);
    if (nvfp4_pair(p)) {   // NVFP4: each projection times its own per-expert scale (the blob's tail), as llama.cpp applies .scale
        float t[4];
        std::memcpy(t, b.data() + g.bytes - 16, 16);
        for (int r = 0; r < FF; ++r) for (int k = 0; k < N; ++k) gu[(size_t) r * N + k] *= t[0];
        for (int r = FF; r < 2 * FF; ++r) for (int k = 0; k < N; ++k) gu[(size_t) r * N + k] *= t[1];
        for (size_t i = 0; i < dn.size(); ++i) dn[i] *= t[2];
    }
}

// activations: N(0, 1) with a few large values (the hidden state has outliers); token `zero` all zero
std::vector<float> make_x(int T, std::mt19937& rng, int zero) {
    std::vector<float> x((size_t) T * N);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_int_distribution<int> pick(0, 199);
    for (float& v : x) v = nd(rng) * (pick(rng) == 0 ? 12.0f : 1.0f);
    if (zero >= 0) std::fill(x.begin() + (size_t) zero * N, x.begin() + (size_t) (zero + 1) * N, 0.0f);
    return x;
}

// K distinct experts per token; `hot` > 0 skews the first choices towards the lowest ids
std::vector<int32_t> make_ids(int T, int E, std::mt19937& rng, int hot, int unused) {
    std::vector<int32_t> ids((size_t) T * K);
    std::uniform_int_distribution<int> any(0, E - 1 - unused);
    for (int t = 0; t < T; ++t)
        for (int k = 0; k < K; ++k) {
            int e;
            bool dup;
            do {
                e = (hot > 0 && k < 3 && (int) (rng() % 4) != 0) ? (int) (rng() % (unsigned) hot) : any(rng);
                dup = false;
                for (int j = 0; j < k; ++j) dup |= ids[(size_t) t * K + j] == e;
            } while (dup);
            ids[(size_t) t * K + k] = e;
        }
    return ids;
}

struct Routing {
    std::vector<int32_t> cnt, off, src;   // per expert; sorted row -> token (rows in pair order within an expert)
    std::vector<int32_t> row_of;          // pair -> sorted row
};
Routing sort_rows(const std::vector<int32_t>& ids, int E) {
    Routing r;
    r.cnt.assign((size_t) E, 0);
    for (int32_t e : ids) ++r.cnt[(size_t) e];
    r.off.assign((size_t) E + 1, 0);
    for (int e = 0; e < E; ++e) r.off[(size_t) e + 1] = r.off[(size_t) e] + r.cnt[(size_t) e];
    std::vector<int32_t> fill(r.off.begin(), r.off.end() - 1);
    r.src.resize(ids.size());
    r.row_of.resize(ids.size());
    for (size_t i = 0; i < ids.size(); ++i) {
        const int32_t p = fill[(size_t) ids[i]]++;
        r.row_of[i] = p;
        r.src[(size_t) p] = (int32_t) (i / K);
    }
    return r;
}

// MMQ, as prefill.cpp runs a native layer: per group of 16 routed experts a gather, gate/up, SwiGLU (gate rows, then
// up rows), q8_1 of H, down.  Returns Dm [rows][N] in sorted-row order.
// llama.cpp's mul_mat_q and its stream-k fixup read the row-id table up to a J-column tile (J <= 128) past the last row, up to roundup(max_rows, J) from an
// expert's first row: the table takes mmq_ids_table_rows(rows, max_rows) entries (mmq_ids_margin.hpp), the identity written over all of them.
size_t ids_table_rows(int64_t rows) { return (size_t) mmq::mmq_ids_table_rows((uint64_t) rows, (uint64_t) (rows / K)); }
struct MmqBufs {
    Dev xq, gu, h, hq, dm, ident, bounds, grp_gu, grp_d;
    MmqBufs(const Pair& p, int64_t rows, int E)
        : xq(mmq::q8_bytes(rows, N)), gu((size_t) rows * FF2 * 4), h((size_t) rows * FF * 4),
          hq(mmq::q8_bytes(rows, FF)), dm((size_t) rows * N * 4), ident(ids_table_rows(rows) * 4),
          bounds((size_t) (2 * (E + E / GROUP + 2)) * 4), grp_gu(GROUP * mmq::matrix_bytes(p.gu, FF2, N) + 4096),
          grp_d(GROUP * mmq::matrix_bytes(p.d, N, FF) + 4096) {}
};
// `direct`: no gathers - the products read the blobs where they are (they must lie at a fixed stride, every expert
// with rows: the timing part's layout), the cost of MMQ's own kernels alone
void run_mmq(const Pair& p, const Geo& geo, mmq::Context& ctx, MmqBufs& b, const Routing& r, const float* x_dev,
             const int32_t* src_dev, const std::vector<const uint8_t*>& blob, int64_t rows, cudaStream_t s,
             bool direct = false, size_t stride = 0) {
    const size_t gub = mmq::matrix_bytes(p.gu, FF2, N), db = mmq::matrix_bytes(p.d, N, FF);
    const int E = (int) r.cnt.size();
    std::vector<int32_t> order;
    for (int e = 0; e < E; ++e) if (r.cnt[(size_t) e] > 0) order.push_back(e);
    const size_t n = order.size(), ng = (n + GROUP - 1) / GROUP;
    std::vector<int32_t> bh(n + 1 + ng * (GROUP + 1));
    for (size_t j = 0; j < n; ++j) bh[j] = r.off[(size_t) order[j]];
    bh[n] = (int32_t) rows;
    for (size_t g = 0; g < ng; ++g)
        for (size_t i = 0; i <= GROUP; ++i)
            bh[n + 1 + g * (GROUP + 1) + i] = bh[std::min(n, g * GROUP + i)] - bh[g * GROUP];
    ck(cudaMemcpyAsync(b.bounds.p, bh.data(), bh.size() * 4, cudaMemcpyHostToDevice, s), "bounds");
    mmq::iota(b.ident.as<int32_t>(), (int64_t) ids_table_rows(rows), s);
    mmq::quantize(x_dev, src_dev, b.xq.p, (int) p.gu, N, N, rows, s);
    for (size_t j = 0; j < n; ++j) {
        const size_t q = j % GROUP;
        const uint8_t* bl = blob[(size_t) order[j]];
        if (!direct)
            mmq::gather_native(bl, bl + geo.up_off, gub / 2, bl + geo.down_off, db, b.grp_gu.as<uint8_t>() + q * gub,
                               b.grp_d.as<uint8_t>() + q * db, s);
        if (q + 1 < GROUP && j + 1 < n) continue;
        const size_t j0 = j - q, g = j0 / GROUP;
        const int ngx = (int) (q + 1);
        const int64_t r0 = bh[j0], nr = bh[j + 1] - r0;
        int64_t maxr = 0;
        for (size_t i = j0; i <= j; ++i) maxr = std::max<int64_t>(maxr, r.cnt[(size_t) order[i]]);
        if (!direct) {
            ck(cudaMemsetAsync(b.grp_gu.as<uint8_t>() + (size_t) ngx * gub, 0, 4096, s), "tail");
            ck(cudaMemsetAsync(b.grp_d.as<uint8_t>() + (size_t) ngx * db, 0, 4096, s), "tail");
        }
        const uint8_t* b0 = blob[(size_t) order[j0]];
        mmq::Product gu;
        gu.w = direct ? (const void*) b0 : b.grp_gu.p; gu.type = (int) p.gu; gu.w_rows = FF2; gu.w_cols = N;
        gu.expert_bytes = direct ? stride : gub;
        gu.n = ngx; gu.xq = b.xq.p; gu.bounds = b.bounds.as<int32_t>() + j0; gu.ids = b.ident.as<int32_t>();
        gu.total_rows = rows; gu.max_rows = maxr; gu.dst = b.gu.as<float>(); gu.ld_dst = FF2;
        ctx.run(gu, s);
        mmq::swiglu(b.gu.as<float>() + r0 * FF2, b.h.as<float>() + r0 * FF, nr, FF, false, s);
        if (g_rot_on) fused::hadamard128_rows(b.h.as<float>() + r0 * FF, nr, FF, g_rot_signs_dev, s);   // (--folded: the down input rotated)
        mmq::quantize(b.h.as<float>() + r0 * FF, nullptr, b.hq.p, (int) p.d, FF, FF, nr, s);
        mmq::Product dn;
        dn.w = direct ? (const void*) (b0 + geo.down_off) : b.grp_d.p; dn.type = (int) p.d; dn.w_rows = N; dn.w_cols = FF;
        dn.expert_bytes = direct ? stride : db;
        dn.n = ngx; dn.xq = b.hq.p; dn.bounds = b.bounds.as<int32_t>() + n + 1 + g * (GROUP + 1);
        dn.ids = b.ident.as<int32_t>(); dn.total_rows = nr; dn.max_rows = maxr; dn.dst = b.dm.as<float>() + r0 * N;
        dn.ld_dst = N;
        ctx.run(dn, s);
    }
}

// the fused path: quantize, group on the device, then launches over expert ranges `cuts` (e.g. {0, 20, 64})
struct FusedBufs {
    Dev xa, ha, dm, scratch, slot, src, ids, x16;
    size_t ha_bytes = 0;
    FusedBufs(int T, int64_t rows, int E)
        : xa(fused::act_bytes(T, N)),
          ha(std::max<size_t>(fused::act_bytes(rows, FF), (size_t) rows * FF * 2)),
          dm((size_t) rows * N * 4),
          scratch(fused::group_bytes(rows, E)), slot((size_t) rows * 4), src((size_t) rows * 4),
          ids((size_t) rows * 4), x16((size_t) T * N * 2),
          ha_bytes(std::max<size_t>(fused::act_bytes(rows, FF), (size_t) rows * FF * 2)) {
        ck(cudaMemset(ha.p, 0, fused::act_bytes(rows, FF)), "zero ha");
    }
};
void run_fused(const Pair& p, const Geo& geo, FusedBufs& b, const float* x_dev, int T, int E,
               const std::vector<int>& cuts, const std::vector<const uint8_t*>& blob, cudaStream_t s) {
    const int64_t rows = (int64_t) T * K;
    const fused::NativeGeom ng = geo.native(p);
    fused::quantize_act_native(x_dev, T, N, b.xa.p, s);
    fused::group(b.ids.as<int32_t>(), rows, K, E, b.scratch.p, b.slot.as<int32_t>(), b.src.as<int32_t>(), s);
    fused::set_down_rotation(g_rot_on, g_rot_signs_dev);   // (--folded trellis pairs; off for every other pair)
    const bool use_h11p = !g_rot_on && fused::h11p_takes_pair((int) p.gu, (int) p.d);
    if (use_h11p) {
        std::vector<float> xf((size_t) T * N);
        std::vector<uint16_t> xh((size_t) T * N);
        ck(cudaMemcpyAsync(xf.data(), x_dev, xf.size() * 4, cudaMemcpyDeviceToHost, s), "x_h11p_d2h");
        ck(cudaStreamSynchronize(s), "x_h11p_sync");
        for (size_t i = 0; i < xf.size(); ++i) xh[i] = ggml_fp32_to_fp16(xf[i]);
        ck(cudaMemcpyAsync(b.x16.p, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice, s), "x_h11p_h2d");
        fused::p1a_input(b.x16.p, b.ha_bytes);
    }
    struct Off {
        bool h11p;
        ~Off() {
            if (h11p) fused::p1a_input(nullptr, 0);
            fused::set_down_rotation(false, nullptr);
        }
    } off_at_end{use_h11p};
    for (size_t c = 0; c + 1 < cuts.size(); ++c) {
        for (int e0 = cuts[c]; e0 < cuts[c + 1]; e0 += fused::kMaxBatch) {
            fused::Batch bt;
            bt.e0 = e0;
            bt.e1 = std::min(cuts[c + 1], e0 + fused::kMaxBatch);
            for (int e = bt.e0; e < bt.e1; ++e) bt.blob[e - bt.e0] = blob[(size_t) e];
            fused::experts_native(bt, ng, E, rows, b.scratch.p, b.xa.p, b.src.as<int32_t>(), b.ha.p, b.dm.as<float>(), s);
        }
    }
}

struct Err {
    double rms = 0, worst = 0;   // RMS error / RMS of the reference; the worst row's max |error| / its max |ref|
};
// y_a[row_a(i)] against y_b[row_b(i)] for every pair i (rows of N values)
template <typename RA, typename RB>
Err compare(const std::vector<float>& a, RA row_a, const std::vector<float>& b, RB row_b, size_t pairs) {
    double e2 = 0, r2 = 0;
    Err out;
    for (size_t i = 0; i < pairs; ++i) {
        const float* ya = a.data() + (size_t) row_a(i) * N;
        const float* yb = b.data() + (size_t) row_b(i) * N;
        double me = 0, mr = 0;
        for (int o = 0; o < N; ++o) {
            if (!std::isfinite(ya[o])) throw std::runtime_error("a non-finite output");
            const double d = (double) ya[o] - yb[o];
            e2 += d * d;
            r2 += (double) yb[o] * yb[o];
            me = std::max(me, std::fabs(d));
            mr = std::max(mr, (double) std::fabs(yb[o]));
        }
        if (mr > 0) out.worst = std::max(out.worst, me / mr);
        else if (me > 0) out.worst = 1e30;   // a zero row must stay exactly zero
    }
    out.rms = r2 > 0 ? std::sqrt(e2 / r2) : 0;
    return out;
}

// the kernels' int8 rounding per 32 values (quant_act_nat_kernel / the H epilogue), as floats: codes * (amax / 127)
void quant32(const float* in, float* out, int n) {
    for (int b = 0; b < n; b += 32) {
        float am = 0.0f;
        for (int j = 0; j < 32; ++j) am = std::max(am, std::fabs(in[b + j]));
        const float inv = am > 0.0f ? 127.0f / am : 0.0f, d = am / 127.0f;
        for (int j = 0; j < 32; ++j) out[b + j] = (float) std::nearbyint(in[b + j] * inv) * d;
    }
}

std::vector<float> download(const Dev& d, size_t n) {
    std::vector<float> h(n);
    ck(cudaMemcpy(h.data(), d.p, n * 4, cudaMemcpyDeviceToHost), "download");
    return h;
}
std::vector<int32_t> download_i(const Dev& d, size_t n) {
    std::vector<int32_t> h(n);
    ck(cudaMemcpy(h.data(), d.p, n * 4, cudaMemcpyDeviceToHost), "download");
    return h;
}

// K-quant gate/up pairs (Q4_K / Q5_K: a minimum per 32 values) are not judged against MMQ.  MMQ takes the minimum term from its own
// activation sums (q8_1 / DS4 per 32 values, stored as half2) and so departs from the int8 model by 3-5e-3 rel RMS behind a Q8_0 down
// (CUDA, RTX A6000 / PRO 5000 / PRO 6000: Q4_K / Q8_0 3.9-4.8e-3, Q5_K / Q8_0 2.8-3.5e-3; gfx1201 (lane OWN-4A): Q4_K / Q8_0 3.9-4.8e-3),
// while MMQ and the int8 model are the same distance from FP32 in every shape (within 1%; 1.07-1.10x at the 1-token shape's 10 rows).
// Rule: the int8 model as for every pair (rel RMS 2e-3, worst row 3e-2) AND FP32 no further than MMQ's own distance times
// kKqRms (RMS) / kKqWorst (worst row); fused against MMQ is printed as information.  The i-quant pairs keep their rule.
constexpr double kKqRms = 1.15, kKqWorst = 1.5;
bool kq_gu(const Pair& p) { return p.gu == GGML_TYPE_Q4_K || p.gu == GGML_TYPE_Q5_K; }

// A build WITHOUT MMQ (mmq::built() false) has no MMQ distance to measure against.  Its rule, for every pair:
//   (a) the fused path against the int8-rounded model: as above (2e-3 rel RMS, 3e-2 worst row; 5e-3 RMS with STRATA_PF_F16=1);
//   (b) the int8-rounded model's own distance to FP32 stays under the ceiling of the pair's class (a broken model cannot pass relative to itself);
//   (c) the fused path's distance to FP32 is at most kOwnRel (RMS) / kOwnRelWorst (worst row) times the model's, plus kOwnAbs.
// (MMQ and the model are the same distance from FP32 within 1% on every shape; the fused path equals the model to 1.001 x.)  Builds with MMQ keep
// the rules above and below, unchanged.  The inputs come from the standard library's distributions, so the numbers differ between platforms
// (libstdc++ on Linux, MSVC on Windows); the ceilings are the larger of the two plus a margin of about 1.5 to 1.75.
// The model's distance to FP32, rel RMS / worst row, the largest over the shapes of the ctest entries (11-11, P4-SPLIT; RTX PRO 5000 sm_120 and
// RTX A4000 sm_86 give the same numbers on Linux, RTX 5070 sm_120 on Windows):
//   i-quant gate/up (base, nt256, f16, q50, q8d entries), Q6_K, Q8_0 / Q8_0:  Linux 1.60e-2 / 2.97e-2, Windows 1.60e-2 / 2.96e-2   -> kCeilDense
//   Q2_0 / Q2_0, reference part: Linux 1.09e-2 / 4.69e-2, Windows 1.14e-2 / 4.50e-2                                        -> kCeilQ2
//   Q2_0 / Q2_0, the 96-pair timing sample: Linux 2.71e-2 / 1.09e-1, Windows 2.42e-2 / 2.41e-1                            -> kCeilQ2Sample
//   Q4_K / Q5_K gate/up (kq entry): Linux 1.49e-2 / 1.70e-1, Windows 3.68e-2 / 2.13e-1 (MMQ itself 3.70e-2 / 2.19e-1)    -> kCeilKq
//   trellis (tq, tqh entries): Linux 2.20e-2 / 4.02e-2, Windows 2.19e-2 / 4.61e-2                                         -> kCeilTq
// Against MMQ (kq entry, MMQ build): fused / MMQ at most 1.097 (RMS) and 1.23 (worst row) on Linux, 1.037 and 1.17 on Windows.
constexpr double kOwnRel = 1.15, kOwnRelWorst = 1.5, kOwnAbs = 1e-3;
struct Ceiling {
    double rms, worst;
};
constexpr Ceiling kCeilDense{2.5e-2, 5.0e-2}, kCeilQ2{2.0e-2, 8.0e-2}, kCeilQ2Sample{4.5e-2, 3.6e-1}, kCeilKq{6.0e-2, 3.5e-1}, kCeilTq{3.5e-2, 7.5e-2};
Ceiling model_ceiling(const Pair& p, bool sample) {
    if (tq_type(p.gu)) return kCeilTq;
    if (kq_gu(p)) return kCeilKq;
    if (p.gu == GGML_TYPE_Q2_0 && p.d == GGML_TYPE_Q2_0) return sample ? kCeilQ2Sample : kCeilQ2;
    return kCeilDense;
}
// ev: the int8-rounded model against FP32, ef: the fused path against FP32 (the same rows)
void own_only_check(const Pair& p, const Err& ev, const Err& ef, bool sample) {
    const std::string where = sample ? " (timing)" : "";
    const Ceiling c = model_ceiling(p, sample);
    if (ev.rms > c.rms || ev.worst > c.worst)
        throw std::runtime_error(std::string(p.name) + ": the int8-rounded model is further from FP32 than the ceiling of its class (no-MMQ rule)" + where);
    if (ef.rms > kOwnRel * ev.rms + kOwnAbs || ef.worst > kOwnRelWorst * ev.worst + kOwnAbs)
        throw std::runtime_error(std::string(p.name) + ": the fused path is further from FP32 than the int8-rounded model (no-MMQ rule)" + where);
}

bool signed_iq_down(ggml_type t) {
    return t == GGML_TYPE_IQ2_XXS || t == GGML_TYPE_IQ2_XS || t == GGML_TYPE_IQ2_S ||
           t == GGML_TYPE_IQ3_XXS || t == GGML_TYPE_IQ3_S;
}

// Isolate down from gate/up rounding. Read the actual signed int8 H and its
// two FP32 scales per 64 values, then multiply by ggml's dequantized rows.
void check_down(const Pair& p, const Geo& geo, const FusedBufs& fb, const std::vector<std::vector<uint8_t>>& blobs,
                const std::vector<int32_t>& ids, const std::vector<int32_t>& slot, const std::vector<float>& y) {
    const size_t stride = fused::act_bytes(1, FF);
    std::vector<uint8_t> h(slot.size() * stride);
    ck(cudaMemcpy(h.data(), fb.ha.p, h.size(), cudaMemcpyDeviceToHost), "download H");
    std::vector<float> x(FF), weight(FF);
    double err2 = 0, ref2 = 0, got2 = 0, dot = 0, max_abs = 0;
    for (size_t i = 0; i < slot.size(); i += 127) {
        const size_t row = slot[i];
        for (int k = 0; k < FF; ++k) {
            const uint8_t* block = h.data() + row * stride + (k / 64) * 80;
            float scale;
            std::memcpy(&scale, block + 64 + 4 * ((k / 32) & 1), sizeof(scale));
            x[k] = (int8_t) block[k % 64] * scale;
        }
        for (int o = 0; o < N; ++o) {
            ggml_get_type_traits(p.d)->to_float(blobs[ids[i]].data() + geo.down_off + o * geo.d_row, weight.data(), FF);
            double ref = 0;
            for (int k = 0; k < FF; ++k) ref += (double) x[k] * weight[k];
            const double got = y[row * N + o], delta = got - ref;
            err2 += delta * delta;
            ref2 += ref * ref;
            got2 += got * got;
            dot += ref * got;
            max_abs = std::max(max_abs, std::fabs(delta));
        }
    }
    const double rel = std::sqrt(err2 / ref2), cosine = dot / std::sqrt(ref2 * got2);
    std::printf("  down alone: max abs %.8g  rel L2 %.8g  cosine %.12f\n", max_abs, rel, cosine);
    if (!(rel < 1e-5 && cosine > 0.999999)) throw std::runtime_error("down differs from ggml reference");
}

// part 1: against the double-precision reference
void reference_part(const Pair& p, cudaStream_t s, int T = 256, int E = 64, int ZERO = 77) {
    const Geo geo(p);
    std::mt19937 rng(136 + (unsigned) p.gu * 7 + (unsigned) p.d);
    std::vector<std::vector<uint8_t>> host((size_t) E);
    std::vector<std::unique_ptr<Dev>> dev;
    std::vector<const uint8_t*> blob((size_t) E);
    for (int e = 0; e < E; ++e) {
        host[(size_t) e] = make_blob(p, geo, rng);
        dev.push_back(std::make_unique<Dev>(geo.bytes + 4096 * (size_t) (e % 3) + 64));   // unrelated addresses
        uint8_t* q = dev.back()->as<uint8_t>() + 256 * (size_t) (e % 3) + 2 * (size_t) (e % 2);   // 2-byte aligned
        ck(cudaMemcpy(q, host[(size_t) e].data(), geo.bytes, cudaMemcpyHostToDevice), "blob");
        blob[(size_t) e] = q;
    }
    std::vector<float> x = make_x(T, rng, ZERO);
    const std::vector<int32_t> ids = make_ids(T, E, rng, 2, E >= 64 ? 4 : 4);   // experts 0, 1 hot (several tiles), the last 4 unused
    const int64_t rows = (int64_t) T * K;
    const Routing r = sort_rows(ids, E);
    const Folded fo(tq_type(p.gu), rows);   // (--folded trellis pairs: the signs, the H scratch; x rotated for every path and the reference)
    fo.rotate_x(x);
    if (fo.on) std::printf("%s - folded: the gate/up input and H rotated per 128 values with random signs\n", p.name);
    std::printf("%s - reference part: %d tokens, %d experts, rows per expert: max %d, experts without rows %d\n", p.name,
                T, E, *std::max_element(r.cnt.begin(), r.cnt.end()), (int) std::count(r.cnt.begin(), r.cnt.end(), 0));

    Dev x_dev(x.size() * 4), src_dev((size_t) rows * 4);
    ck(cudaMemcpy(x_dev.p, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
    ck(cudaMemcpy(src_dev.p, r.src.data(), r.src.size() * 4, cudaMemcpyHostToDevice), "src");
    // (the uploads above are on the legacy stream and the work below on a non-blocking one: a cudaMemcpy from pageable
    // memory may return before its DMA lands - on Windows it can wait in the queue until the next synchronous call)
    ck(cudaDeviceSynchronize(), "uploads");
    const bool mq = mmq_ok(p);
    mmq::Context ctx;
    MmqBufs* mbp = mq ? new MmqBufs(p, rows, E) : nullptr;
    if (mq) run_mmq(p, geo, ctx, *mbp, r, x_dev.as<float>(), src_dev.as<int32_t>(), blob, rows, s);
    FusedBufs fb(T, rows, E);
    ck(cudaMemcpy(fb.ids.p, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice), "ids");
    ck(cudaMemset(fb.dm.p, 0xff, (size_t) rows * N * 4), "sentinel");   // an unwritten row is NaN
    ck(cudaDeviceSynchronize(), "uploads");
    run_fused(p, geo, fb, x_dev.as<float>(), T, E, {0, 1, std::min(20, E - 1), E}, blob, s);
    ck(cudaStreamSynchronize(s), "sync");
    const std::vector<float> y_mmq = mq ? download(mbp->dm, (size_t) rows * N) : std::vector<float>((size_t) rows * N, 0.0f),
                             y_f = download(fb.dm, (size_t) rows * N);
    delete mbp;
    const std::vector<int32_t> slot = download_i(fb.slot, (size_t) rows), fsrc = download_i(fb.src, (size_t) rows);
    for (int64_t i = 0; i < rows; ++i)
        if (fsrc[(size_t) slot[(size_t) i]] != (int32_t) (i / K)) throw std::runtime_error("group: slot/src disagree");

    if (signed_iq_down(p.d)) check_down(p, geo, fb, host, ids, slot, y_f);

    // the reference, an expert at a time on all cores
    std::vector<float> ref((size_t) rows * N), ref2((size_t) rows * N);   // ref2: the same with the kernels' int8 rounding
    std::vector<std::thread> th;
    const int nth = std::max(1, std::min(16, (int) std::thread::hardware_concurrency()));
    for (int w = 0; w < nth; ++w)
        th.emplace_back([&, w] {
            std::vector<float> gu, dn, gu8, dn8, h(FF), h2(FF), hq(FF), xq(N);
            const bool tq = tq_type(p.gu);
            for (int e = w; e < E; e += nth) {
                if (r.cnt[(size_t) e] == 0) continue;
                dequant(p, geo, host[(size_t) e], gu, dn);
                if (tq) dequant(p, geo, host[(size_t) e], gu8, dn8, true);   // (trellis: the int8 model reads the int8 codebook, as the kernels do)
                const std::vector<float>& gm = tq ? gu8 : gu;
                const std::vector<float>& dmw = tq ? dn8 : dn;
                for (int64_t i = 0; i < rows; ++i) {
                    if (ids[(size_t) i] != e) continue;
                    const float* xr = x.data() + (size_t) (i / K) * N;
                    for (int f = 0; f < FF; ++f) {
                        double gt = 0, up = 0;
                        const float *wg = gu.data() + (size_t) f * N, *wu = gu.data() + (size_t) (FF + f) * N;
                        for (int k = 0; k < N; ++k) { gt += (double) wg[k] * xr[k]; up += (double) wu[k] * xr[k]; }
                        h[(size_t) f] = (float) (gt / (1.0 + std::exp(-gt)) * up);
                    }
                    if (fo.on) rot128(h.data(), FF, fo.sh.data());   // (--folded: the down input rotated)
                    for (int o = 0; o < N; ++o) {
                        double a = 0;
                        const float* wd = dn.data() + (size_t) o * FF;
                        for (int f = 0; f < FF; ++f) a += (double) wd[f] * h[(size_t) f];
                        ref[(size_t) i * N + o] = (float) a;
                    }
                    quant32(xr, xq.data(), N);
                    for (int f = 0; f < FF; ++f) {
                        double gt = 0, up = 0;
                        const float *wg = gm.data() + (size_t) f * N, *wu = gm.data() + (size_t) (FF + f) * N;
                        for (int k = 0; k < N; ++k) { gt += (double) wg[k] * xq[(size_t) k]; up += (double) wu[k] * xq[(size_t) k]; }
                        h2[(size_t) f] = (float) (gt / (1.0 + std::exp(-gt)) * up);
                    }
                    if (fo.on) rot128(h2.data(), FF, fo.sh.data());
                    quant32(h2.data(), hq.data(), FF);
                    for (int o = 0; o < N; ++o) {
                        double a = 0;
                        const float* wd = dmw.data() + (size_t) o * FF;
                        for (int f = 0; f < FF; ++f) a += (double) wd[f] * hq[(size_t) f];
                        ref2[(size_t) i * N + o] = (float) a;
                    }
                }
            }
        });
    for (auto& t : th) t.join();

    auto pair = [](size_t i) { return (int64_t) i; };
    auto mrow = [&](size_t i) { return (int64_t) r.row_of[i]; };
    auto frow = [&](size_t i) { return (int64_t) slot[i]; };
    const Err em = mq ? compare(y_mmq, mrow, ref, pair, (size_t) rows) : Err{};
    const Err ef = compare(y_f, frow, ref, pair, (size_t) rows);
    const Err efm = mq ? compare(y_f, frow, y_mmq, mrow, (size_t) rows) : Err{};
    const Err e2 = compare(y_f, frow, ref2, pair, (size_t) rows);
    const bool h11p_pair = !g_rot_on && fused::h11p_takes_pair((int) p.gu, (int) p.d);
    if (h11p_pair) {
        std::printf("  native_h11p (FP16 WMMA) vs FP64 reference: rel RMS %.3e  worst row max rel %.3e\n", ef.rms, ef.worst);
        if (ef.rms > 5e-3 || ef.worst > 5e-2)
            throw std::runtime_error(std::string(p.name) + ": native_h11p FP16 WMMA error vs FP64 reference is too large");
    } else {
        std::printf("  fused vs the int8-rounded model (same activation / H rounding, double sums): rel RMS %.3e  worst %.3e\n",
                    e2.rms, e2.worst);
        // STRATA_PF_F16=1: H's int8 rounding meets values a few F16 ulps from the int8 model's (f16_on); the FP32 reference
        // checks below stay as they are
        if (e2.rms > (f16_on() ? 5e-3 : 2e-3) || e2.worst > 3e-2)
            throw std::runtime_error(std::string(p.name) + ": the fused path differs from its own arithmetic's model");
    }
    if (mq) std::printf("  MMQ   vs FP32 reference: rel RMS %.3e  worst row max rel %.3e\n", em.rms, em.worst);
    std::printf("  fused vs FP32 reference: rel RMS %.3e  worst row max rel %.3e\n", ef.rms, ef.worst);
    if (mq) std::printf("  fused vs MMQ           : rel RMS %.3e  worst row max rel %.3e\n", efm.rms, efm.worst);
    double zmax = 0;
    for (int k = 0; k < K && ZERO >= 0; ++k)
        for (int o = 0; o < N; ++o)
            zmax = std::max(zmax, (double) std::fabs(y_f[(size_t) slot[(size_t) (ZERO * K + k)] * N + o]));
    if (zmax != 0) throw std::runtime_error(std::string(p.name) + ": the all-zero token's outputs are not zero");
    if (!mq) {   // no MMQ here: the int8 activations' own error (the IQ pairs' fused path sits at ~1e-2 rel RMS)
        if (!mmq::built()) {   // a build without MMQ at all: the rule of kOwnRel (the int8 model's own distance, with a ceiling per class)
            const Err ev = compare(ref2, pair, ref, pair, (size_t) rows);
            std::printf("  int8-rounded model vs FP32 reference: rel RMS %.3e  worst row max rel %.3e\n", ev.rms, ev.worst);
            own_only_check(p, ev, ef, false);
            return;
        }
        if (ef.rms > 0.03 || ef.worst > 0.25)
            throw std::runtime_error(std::string(p.name) + ": the fused path's error against the reference is too large");
        return;
    }
    if (kq_gu(p)) {   // the K-quant rule (kq_gu): the int8 model above, and FP32 no further than MMQ's own distance + the margin
        if (ef.rms > kKqRms * em.rms || ef.worst > kKqWorst * em.worst)
            throw std::runtime_error(std::string(p.name) + ": the fused path is further from the reference than MMQ (K-quant rule)");
        return;
    }
    if (ef.rms > 1.5 * em.rms || ef.worst > 2.0 * em.worst)
        throw std::runtime_error(std::string(p.name) + ": the fused path's error is not comparable to MMQ's");
}

// part 2: one layer at a real chunk, timed
void timing_part(const Pair& p, int T, cudaStream_t s) {
    static const int E = [] { const char* v = std::getenv("S20_E"); return v != nullptr && std::atoi(v) > 0 ? std::atoi(v) : (int) strata::core::kCompiledGeometry.n_expert; }();   // S20_E=256: the Coder pack
    const Geo geo(p);
    std::mt19937 rng(1360);
    const int64_t rows = (int64_t) T * K;
    // 512 distinct blobs - the products read each once per tile, as the engine does
    // at a stride of whole blocks of both formats (MMQ's expert stride counts blocks), + MMQ's read past the end
    size_t unit = type_size(p.gu);
    while (unit % type_size(p.d) != 0 || unit % 16 != 0) unit += type_size(p.gu);
    const size_t stride = (geo.bytes + unit - 1) / unit * unit;
    Dev blobs((size_t) E * stride + 4096);
    ck(cudaMemset(blobs.p, 0, (size_t) E * stride + 4096), "zero");
    {
        std::vector<uint8_t> b = make_blob(p, geo, rng);
        for (int e = 0; e < E; ++e) {
            b[4 + (size_t) (e % 16)] ^= (uint8_t) e;   // not all equal (inside the first block, not its scale)
            ck(cudaMemcpy(blobs.as<uint8_t>() + (size_t) e * stride + g_blob_shift, b.data(), geo.bytes, cudaMemcpyHostToDevice),
               "blob");
        }
    }
    std::vector<const uint8_t*> blob((size_t) E);
    for (int e = 0; e < E; ++e) blob[(size_t) e] = blobs.as<uint8_t>() + (size_t) e * stride + g_blob_shift;
    // --host-blobs=N: the first N experts' blobs live in pinned, mapped HOST memory (the kernels can still read them through the host pointer), not device memory: the weight-staging
    // check of experts_native fails for the launches that hold one, which then take the unstaged kernel (no process exit); the output bits must equal the all-device run's
    struct HostBlobs {
        void* p = nullptr;
        ~HostBlobs() { if (p) (void)cudaFreeHost(p); }
    } host_blobs;
    if (g_host_blobs > 0) {
        const int nh = std::min(g_host_blobs, E);
        ck(cudaHostAlloc(&host_blobs.p, (size_t) nh * stride + 4096, cudaHostAllocMapped), "cudaHostAlloc");
        std::memset(host_blobs.p, 0, (size_t) nh * stride + 4096);
        for (int e = 0; e < nh; ++e) {
            uint8_t* dst = (uint8_t*) host_blobs.p + (size_t) e * stride + g_blob_shift;
            ck(cudaMemcpy(dst, blob[(size_t) e], geo.bytes, cudaMemcpyDeviceToHost), "blob to host");
            blob[(size_t) e] = dst;
        }
    }
    std::vector<float> x = make_x(T, rng, -1);
    const Folded fo(tq_type(p.gu), rows);   // (--folded trellis pairs: rotated input, the H rotation on both paths, inside their times)
    fo.rotate_x(x);
    const std::vector<int32_t> ids = make_ids(T, E, rng, 0, 0);
    const Routing r = sort_rows(ids, E);
    Dev x_dev(x.size() * 4), src_dev((size_t) rows * 4);
    ck(cudaMemcpy(x_dev.p, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
    ck(cudaMemcpy(src_dev.p, r.src.data(), r.src.size() * 4, cudaMemcpyHostToDevice), "src");
    const bool mq = mmq_ok(p);
    mmq::Context ctx;
    MmqBufs* mbp = mq ? new MmqBufs(p, rows, E) : nullptr;
    MmqBufs& mb = *mbp;   // (only used when mq)
    FusedBufs fb(T, rows, E);
    ck(cudaMemcpy(fb.ids.p, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice), "ids");
    ck(cudaDeviceSynchronize(), "uploads");   // (see reference_part)
    cudaEvent_t a, b;
    ck(cudaEventCreate(&a), "event");
    ck(cudaEventCreate(&b), "event");
    auto once = [&](auto&& f) {
        ck(cudaEventRecord(a, s), "record");
        f();
        ck(cudaEventRecord(b, s), "record");
        ck(cudaEventSynchronize(b), "sync");
        float t = 0;
        ck(cudaEventElapsedTime(&t, a, b), "elapsed");
        return t;
    };
    auto mmq_run = [&] { run_mmq(p, geo, ctx, mb, r, x_dev.as<float>(), src_dev.as<int32_t>(), blob, rows, s); };
    auto fused_run = [&] { run_fused(p, geo, fb, x_dev.as<float>(), T, E, {0, E}, blob, s); };
    const bool all_routed = mq && std::count(r.cnt.begin(), r.cnt.end(), 0) == 0;
    auto direct_run = [&] {
        run_mmq(p, geo, ctx, mb, r, x_dev.as<float>(), src_dev.as<int32_t>(), blob, rows, s, true, stride);
    };
    if (std::getenv("S20_IDSDIAG")) {   // which step overwrites the routing ids on the device
        auto check = [&](const char* after) {
            ck(cudaStreamSynchronize(s), "sync");
            const std::vector<int32_t> d = download_i(fb.ids, (size_t) rows);
            int64_t bad = 0;
            for (size_t i = 0; i < (size_t) rows; ++i) bad += d[i] != ids[i];
            std::printf("    ids on the device after %s: %lld of %lld differ (fb.ids %p, mb.dm %p..%p, fb.dm %p..%p)\n",
                        after, (long long) bad, (long long) rows, fb.ids.p, mb.dm.p,
                        (void*) (mb.dm.as<uint8_t>() + (size_t) rows * N * 4), fb.dm.p,
                        (void*) (fb.dm.as<uint8_t>() + (size_t) rows * N * 4));
        };
        check("the upload");
        mmq_run();
        check("an MMQ run");
        fused_run();
        check("a fused run");
        if (all_routed) {
            direct_run();
            check("an MMQ run without gathers");
        }
    }
    // ~1 s of both first (the clocks ramp up), then alternating rounds; the medians
    const bool no_mmq = !mq || std::getenv("S20_NOMMQ") != nullptr || g_host_blobs > 0;   // (debug: the fused runs alone; MMQ does not read host blobs)
    for (float spent = 0; spent < 1000.0f;) spent += (no_mmq ? 0.0f : once(mmq_run)) + once(fused_run);
    std::vector<float> tm, tf, td;
    for (int rep = 0; rep < 8; ++rep) {
        tm.push_back(no_mmq ? 1.0f : once(mmq_run));
        tf.push_back(once(fused_run));
        if (all_routed && !no_mmq) td.push_back(once(direct_run));
    }
    if (td.empty()) td.push_back(0.0f);
    std::sort(tm.begin(), tm.end());
    std::sort(tf.begin(), tf.end());
    std::sort(td.begin(), td.end());
    const float t_mmq = tm[tm.size() / 2], t_f = tf[tf.size() / 2];
    if (all_routed)
        std::printf("  (MMQ's products alone, no gathers: %.3f ms - fused %.2fx)\n", td[td.size() / 2],
                    td[td.size() / 2] / t_f);
    std::vector<float> tf2;   // back to back
    for (int rep = 0; rep < 8; ++rep) tf2.push_back(once(fused_run));
    std::sort(tf2.begin(), tf2.end());
    std::printf("  (fused back to back: median %.3f ms, min %.3f; alternating min %.3f; MMQ min %.3f)\n", tf2[4],
                tf2[0], tf[0], tm[0]);
    const std::vector<float> y_mmq = mq ? download(mb.dm, (size_t) rows * N) : std::vector<float>((size_t) rows * N, 0.0f),
                             y_f = download(fb.dm, (size_t) rows * N);
    const std::vector<int32_t> slot = download_i(fb.slot, (size_t) rows);
    {   // (Aurora S23) a hash of the fused output's bits, to compare two builds bit for bit
        uint64_t hsh = 1469598103934665603ull;
        for (size_t i = 0; i < (size_t) rows; ++i)   // in pair order: the rows of an expert are placed in any order
            for (size_t c = 0; c < (size_t) N; ++c) { uint32_t u; std::memcpy(&u, &y_f[(size_t) slot[i] * N + c], 4); hsh = (hsh ^ u) * 1099511628211ull; }
        std::printf("  fused output bits hash %016llx\n", (unsigned long long) hsh);
    }
    const Err efm = mq ? compare(y_f, [&](size_t i) { return (int64_t) slot[i]; }, y_mmq,
                                 [&](size_t i) { return (int64_t) r.row_of[i]; }, (size_t) rows) : Err{};
    std::printf("%s - timing part: %d tokens x top %d over %d experts, one layer: MMQ path %.3f ms, fused %.3f ms "
                "(%.2fx); fused vs MMQ rel RMS %.3e worst row %.3e\n",
                p.name, T, K, E, t_mmq, t_f, t_mmq / t_f, efm.rms, efm.worst);
    // fused against MMQ pair by pair (information): the share of pairs that differ by more than 1e-5 of the pair's largest MMQ value, and the largest two.  Two int8 paths that round the
    // activations differently disagree on a few pairs by up to a few 1e-3, and the largest of those over all pairs grows with their number (Q2_0 / Q2_0 on an RTX A4000, measured 11-13,
    // 3,000 sampled pairs at 8,192 / 16,384 / 20,000 tokens: 15 .. 23 pairs above 1e-5, largest 4.5e-3 .. 5.8e-3, median 2.2e-7; the same two kernels sit at the same distance from FP32 as MMQ)
    if (mq && !no_mmq) {
        std::vector<double> rel((size_t) rows);
        for (size_t i = 0; i < (size_t) rows; ++i) {
            const float* a = y_f.data() + (size_t) slot[i] * N;
            const float* m = y_mmq.data() + (size_t) r.row_of[i] * N;
            double me = 0, mr = 0;
            for (int o = 0; o < N; ++o) { me = std::max(me, (double) std::fabs(a[o] - m[o])); mr = std::max(mr, (double) std::fabs(m[o])); }
            rel[i] = mr > 0 ? me / mr : (me > 0 ? 1e30 : 0.0);
        }
        size_t above = 0;
        for (double v : rel) above += v > 1e-5;
        std::vector<double> top(rel);
        std::nth_element(top.begin(), top.begin() + (ptrdiff_t) (top.size() / 2), top.end());
        const double med = top[top.size() / 2];
        std::sort(rel.rbegin(), rel.rend());
        std::printf("%s - fused vs MMQ per pair (information): %zu of %lld pairs above 1e-5, largest %.3e, second %.3e, median %.3e\n", p.name, above, (long long) rows,
                    rel.size() > 0 ? rel[0] : 0.0, rel.size() > 1 ? rel[1] : 0.0, med);
    }
    {   // the grouping: every pair in its expert's rows (the near-identical blobs here would hide a wrong expert)
        const std::vector<int32_t> fsrc = download_i(fb.src, (size_t) rows);
        int64_t bad = 0, bad_src = 0;
        for (size_t i = 0; i < (size_t) rows; ++i) {
            const int e = ids[i];
            bad += slot[i] < r.off[(size_t) e] || slot[i] >= r.off[(size_t) e + 1];
            bad_src += fsrc[(size_t) slot[i]] != (int32_t) (i / K);
        }
        if (bad || bad_src) {
            std::vector<int32_t> tbl((size_t) 4 * E + 2);
            ck(cudaMemcpy(tbl.data(), fb.scratch.p, tbl.size() * 4, cudaMemcpyDeviceToHost), "tables");
            int64_t bad_cnt = 0, bad_off = 0, bad_ids = 0;
            const std::vector<int32_t> d_ids = download_i(fb.ids, (size_t) rows);
            for (size_t i = 0; i < (size_t) rows; ++i) bad_ids += d_ids[i] != ids[i];
            std::printf("  the routing ids on the device: %lld of %lld differ (first %d %d %d)\n", (long long) bad_ids,
                        (long long) rows, d_ids[0], d_ids[1], d_ids[2]);
            const int32_t smin = *std::min_element(slot.begin(), slot.end()), smax = *std::max_element(slot.begin(), slot.end());
            std::printf("  slots %d..%d; off[0..3] %d %d %d %d off[E] %d; fill[0..3] %d %d %d %d; ts[0..3] %d %d %d %d "
                        "ts[E] %d\n", smin, smax, tbl[E], tbl[E + 1], tbl[E + 2], tbl[E + 3], tbl[2 * E], tbl[2 * E + 1],
                        tbl[2 * E + 2], tbl[2 * E + 3], tbl[2 * E + 4], tbl[3 * E + 1], tbl[3 * E + 2], tbl[3 * E + 3],
                        tbl[3 * E + 4], tbl[4 * E + 1]);
            // the group again on these ids, synchronously
            fused::group(fb.ids.as<int32_t>(), rows, K, E, fb.scratch.p, fb.slot.as<int32_t>(), fb.src.as<int32_t>(), s);
            ck(cudaStreamSynchronize(s), "sync");
            std::vector<int32_t> t2((size_t) 4 * E + 2);
            ck(cudaMemcpy(t2.data(), fb.scratch.p, t2.size() * 4, cudaMemcpyDeviceToHost), "tables");
            std::printf("  group() again, synchronized: cnt[0..3] %d %d %d %d off[E] %d\n", t2[0], t2[1], t2[2], t2[3],
                        t2[(size_t) 2 * E]);
            for (int e = 0; e < E; ++e) {
                bad_cnt += tbl[(size_t) e] != r.cnt[(size_t) e];
                bad_off += tbl[(size_t) E + e] != r.off[(size_t) e];
            }
            std::printf("  GROUPING WRONG: %lld pairs outside their expert's rows, %lld src mismatches; tables: %lld counts "
                        "and %lld offsets differ from the host's (cnt[0..3] %d %d %d %d vs %d %d %d %d)\n",
                        (long long) bad, (long long) bad_src, (long long) bad_cnt, (long long) bad_off, tbl[0], tbl[1],
                        tbl[2], tbl[3], r.cnt[0], r.cnt[1], r.cnt[2], r.cnt[3]);
            throw std::runtime_error(std::string(p.name) + ": the grouping is wrong");
        }
    }
    if (std::getenv("S20_ROWDIAG")) {   // the pairs whose rows differ most: expert, its rows, the row's place
        const std::vector<int32_t> fsrc = download_i(fb.src, (size_t) rows);
        std::vector<std::pair<double, size_t>> worst;
        for (size_t i = 0; i < (size_t) rows; ++i) {
            const float* a = y_f.data() + (size_t) slot[i] * N;
            const float* m = y_mmq.data() + (size_t) r.row_of[i] * N;
            double me = 0, mr = 0;
            for (int o = 0; o < N; ++o) { me = std::max(me, (double) std::fabs(a[o] - m[o])); mr = std::max(mr, (double) std::fabs(m[o])); }
            worst.push_back({mr > 0 ? me / mr : me, i});
        }
        std::sort(worst.rbegin(), worst.rend());
        for (int k = 0; k < 12; ++k) {
            const size_t i = worst[(size_t) k].second;
            const int e = ids[i];
            // the expert's rows start at its first fused row: the smallest slot of its pairs
            int32_t first = INT32_MAX;
            for (size_t j = 0; j < (size_t) rows; ++j) if (ids[j] == e) first = std::min(first, slot[j]);
            std::printf("    pair %zu token %zu expert %d (%d rows) fused row %d (+%d in the expert) max rel %.3e\n", i,
                        i / K, e, r.cnt[(size_t) e], slot[i], slot[i] - first, worst[(size_t) k].first);
        }
        (void) fsrc;
    }
    // both against the double-precision reference on a sample of 96 pairs
    {
        std::vector<size_t> pick;
        for (size_t i = 0; i < 96; ++i) pick.push_back((i * 2654435761u) % (size_t) rows);
        std::vector<float> ref(pick.size() * N), ref2(pick.size() * N), ym(pick.size() * N), yf(pick.size() * N);
        std::vector<uint8_t> hb(geo.bytes);
        std::vector<float> gu, dn, h(FF), xq(N), h2(FF), hq(FF);
        const bool own_model = !mmq::built() && !tq_type(p.gu);   // (the sample's int8 model reads the plain weights: not the trellis codebook)
        for (size_t j = 0; j < pick.size(); ++j) {
            const size_t i = pick[j];
            const int e = ids[i];
            ck(cudaMemcpy(hb.data(), blob[(size_t) e], geo.bytes, cudaMemcpyDefault), "blob back");   // (default kind: a --host-blobs blob is host memory)
            dequant(p, geo, hb, gu, dn);
            const float* xr = x.data() + (i / K) * N;
            for (int f = 0; f < FF; ++f) {
                double gt = 0, up = 0;
                const float *wg = gu.data() + (size_t) f * N, *wu = gu.data() + (size_t) (FF + f) * N;
                for (int k = 0; k < N; ++k) { gt += (double) wg[k] * xr[k]; up += (double) wu[k] * xr[k]; }
                h[(size_t) f] = (float) (gt / (1.0 + std::exp(-gt)) * up);
            }
            if (fo.on) rot128(h.data(), FF, fo.sh.data());   // (--folded)
            for (int o = 0; o < N; ++o) {
                double a = 0;
                const float* wd = dn.data() + (size_t) o * FF;
                for (int f = 0; f < FF; ++f) a += (double) wd[f] * h[(size_t) f];
                ref[j * N + o] = (float) a;
            }
            if (kq_gu(p) || own_model) {   // the int8-rounded model on the sample (the K-quant rule, see kq_gu; a build without MMQ: every pair but the trellis ones)
                quant32(xr, xq.data(), N);
                for (int f = 0; f < FF; ++f) {
                    double gt = 0, up = 0;
                    const float *wg = gu.data() + (size_t) f * N, *wu = gu.data() + (size_t) (FF + f) * N;
                    for (int k = 0; k < N; ++k) { gt += (double) wg[k] * xq[(size_t) k]; up += (double) wu[k] * xq[(size_t) k]; }
                    h2[(size_t) f] = (float) (gt / (1.0 + std::exp(-gt)) * up);
                }
                quant32(h2.data(), hq.data(), FF);
                for (int o = 0; o < N; ++o) {
                    double a = 0;
                    const float* wd = dn.data() + (size_t) o * FF;
                    for (int f = 0; f < FF; ++f) a += (double) wd[f] * hq[(size_t) f];
                    ref2[j * N + o] = (float) a;
                }
            }
            if (mq) std::copy_n(y_mmq.begin() + (ptrdiff_t) ((size_t) r.row_of[i] * N), N, ym.begin() + (ptrdiff_t) (j * N));
            std::copy_n(y_f.begin() + (ptrdiff_t) ((size_t) slot[i] * N), N, yf.begin() + (ptrdiff_t) (j * N));
        }
        auto id = [](size_t j) { return (int64_t) j; };
        const Err em = mq ? compare(ym, id, ref, id, pick.size()) : Err{}, ef = compare(yf, id, ref, id, pick.size());
        std::printf("  sample of %zu pairs vs FP32 reference: MMQ rel RMS %.3e worst %.3e, fused rel RMS %.3e worst "
                    "%.3e\n", pick.size(), em.rms, em.worst, ef.rms, ef.worst);
        const bool h11p_pair = !g_rot_on && fused::h11p_takes_pair((int) p.gu, (int) p.d);
        if (h11p_pair) {
            if (ef.rms > 5e-3 || ef.worst > 5e-2)
                throw std::runtime_error(std::string(p.name) + ": native_h11p FP16 WMMA sample error vs FP64 reference is too large (timing)");
        } else if (own_model) {   // a build without MMQ: the rule of kOwnRel on the sample
            const Err e2 = compare(yf, id, ref2, id, pick.size()), ev = compare(ref2, id, ref, id, pick.size());
            std::printf("  sample of %zu pairs, fused vs the int8-rounded model: rel RMS %.3e worst %.3e; the model vs FP32: rel RMS %.3e worst %.3e\n",
                        pick.size(), e2.rms, e2.worst, ev.rms, ev.worst);
            if (e2.rms > (f16_on() ? 5e-3 : 2e-3) || e2.worst > 3e-2)
                throw std::runtime_error(std::string(p.name) + ": the fused path differs from its own arithmetic's model (timing)");
            own_only_check(p, ev, ef, true);
        } else
        if (kq_gu(p)) {
            const Err e2 = compare(yf, id, ref2, id, pick.size());
            std::printf("  sample of %zu pairs, fused vs the int8-rounded model: rel RMS %.3e worst %.3e\n", pick.size(), e2.rms, e2.worst);
            if (e2.rms > (f16_on() ? 5e-3 : 2e-3) || e2.worst > 3e-2)
                throw std::runtime_error(std::string(p.name) + ": the fused path differs from its own arithmetic's model (timing)");
            if (mq && (ef.rms > kKqRms * em.rms || ef.worst > kKqWorst * em.worst))
                throw std::runtime_error(std::string(p.name) + ": the fused path is further from the reference than MMQ (K-quant rule, timing)");
        } else
        if (!mq ? (ef.rms > 0.03 || ef.worst > 0.25) : (ef.rms > 1.5 * em.rms || ef.worst > 2.0 * em.worst))
            throw std::runtime_error(std::string(p.name) + ": the fused path's error is not comparable to MMQ's (timing)");
    }
    (void)cudaEventDestroy(a);
    (void)cudaEventDestroy(b);
    delete mbp;
    if (g_host_blobs > 0) {
        const int fbk = fused::staged_blob_fallbacks();
        std::printf("  host blobs (first %d experts): %d launches took the unstaged kernel (the staging check failed; no process exit)\n", g_host_blobs, fbk);
        if (g_expect_fallback > 0 && fbk == 0) throw std::runtime_error(std::string(p.name) + ": --expect-fallback: no launch took the unstaged kernel");
        if (g_expect_fallback < 0 && fbk != 0) throw std::runtime_error(std::string(p.name) + ": --expect-no-fallback: a launch took the unstaged kernel");
    }
    // the two int8 paths at the real shape, every tile of the layer: R9700 rel RMS 1.3-1.9e-4, worst row 2.9e-3-8.3e-3
    // (STRATA_PF_F16=1: F16 products against MMQ's int8, gfx1151 rel RMS 2.5-2.7e-3, worst row 6.4e-3-8.8e-3)
    // (K-quant gate/up pairs: fused against MMQ is information only, see kq_gu)
    // Fused against MMQ is a comparison of two noisy paths with each other, not against the truth: its worst row is the largest of many tail values and grows with the row count (Q2_0 / Q2_0,
    // RTX A4000: 1.0e-2 at 8,192 tokens, 2.6e-2 at 20,000 and 32,768 with rel RMS 2e-5, while both paths stand at the same distance from the FP32 reference).  So the worst row here is only a
    // backstop against a wrong row (a few 1e-1 and up), and the pair statistics above are information; the check that a fused path is not further from FP32 than MMQ is the sample's
    // (ef against em, 1.5x RMS and 2x worst row, or the K-quant and own-model rules), which does not grow with the row count.
    if (mq && !no_mmq && !kq_gu(p) && (efm.rms > (f16_on() ? 5e-3 : 1e-3) || efm.worst > 1e-1))
        throw std::runtime_error(std::string(p.name) + ": the paths disagree at the real shape");
}
// --bits-staged: byte identity of the weight-staging kernels against the unstaged kernel of the same formats.  The same experts, input and routing run twice per size:
// first with every blob in device memory (the staged 128-row instances where the pair has them, at blobs 2-byte aligned at eight different offsets modulo 16), then with every
// blob in pinned, mapped HOST memory, where the staging check of experts_native fails and the launch takes the unstaged 64-row instances (sticky for the process, so all the
// staged runs come first).  Every output float of every routed row must be the same bits.  Needs --only=NAME.
struct BitsRun {
    std::vector<float> y;
    std::vector<int32_t> slot;
    uint64_t hash = 0;
};
BitsRun bits_run(const Pair& p, int T, int E, bool host, cudaStream_t s) {
    const Geo geo(p);
    std::mt19937 rng(5100 + (unsigned) p.gu * 7 + (unsigned) p.d + (unsigned) T);
    const int64_t rows = (int64_t) T * K;
    const size_t stride = (geo.bytes + 64 + 15) / 16 * 16;
    constexpr int kDistinct = 8;   // eight different blobs, repeated over the experts with a byte changed in each
    std::vector<std::vector<uint8_t>> base;
    for (int i = 0; i < kDistinct; ++i) base.push_back(make_blob(p, geo, rng));
    Dev blobs((size_t) E * stride + 4096);
    ck(cudaMemset(blobs.p, 0, (size_t) E * stride + 4096), "zero");
    struct HostMem {
        void* p = nullptr;
        ~HostMem() { if (p) (void)cudaFreeHost(p); }
    } hm;
    if (host) {
        ck(cudaHostAlloc(&hm.p, (size_t) E * stride + 4096, cudaHostAllocMapped), "cudaHostAlloc");
        std::memset(hm.p, 0, (size_t) E * stride + 4096);
    }
    std::vector<const uint8_t*> blob((size_t) E);
    for (int e = 0; e < E; ++e) {
        std::vector<uint8_t> b = base[(size_t) (e % kDistinct)];
        b[4 + (size_t) (e % 16)] ^= (uint8_t) e;
        const size_t off = (size_t) e * stride + 2 * (size_t) (e % 8);   // 2-byte aligned, eight positions inside a 16-byte window
        if (host) {
            std::memcpy((uint8_t*) hm.p + off, b.data(), geo.bytes);
            blob[(size_t) e] = (const uint8_t*) hm.p + off;
        } else {
            ck(cudaMemcpy(blobs.as<uint8_t>() + off, b.data(), geo.bytes, cudaMemcpyHostToDevice), "blob");
            blob[(size_t) e] = blobs.as<uint8_t>() + off;
        }
    }
    const std::vector<float> x = make_x(T, rng, T > 3 ? 1 : -1);
    const std::vector<int32_t> ids = make_ids(T, E, rng, 2, 4);   // experts 0 and 1 hot (several tiles), the last 4 unused
    Dev x_dev(x.size() * 4);
    ck(cudaMemcpy(x_dev.p, x.data(), x.size() * 4, cudaMemcpyHostToDevice), "x");
    FusedBufs fb(T, rows, E);
    ck(cudaMemcpy(fb.ids.p, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice), "ids");
    ck(cudaMemset(fb.dm.p, 0xff, (size_t) rows * N * 4), "sentinel");   // an unwritten row is NaN
    ck(cudaDeviceSynchronize(), "uploads");
    run_fused(p, geo, fb, x_dev.as<float>(), T, E, {0, 1, std::min(20, E - 1), E}, blob, s);
    ck(cudaStreamSynchronize(s), "sync");
    BitsRun r;
    r.y = download(fb.dm, (size_t) rows * N);
    r.slot = download_i(fb.slot, (size_t) rows);
    r.hash = 1469598103934665603ull;
    for (size_t i = 0; i < (size_t) rows; ++i)
        for (size_t c = 0; c < (size_t) N; ++c) { uint32_t u; std::memcpy(&u, &r.y[(size_t) r.slot[i] * N + c], 4); r.hash = (r.hash ^ u) * 1099511628211ull; }
    return r;
}
// every pair's staged runs first (the fallback is sticky for the process), then every pair's unstaged runs
void bits_staged(const std::vector<Pair>& ps, const std::vector<int>& sizes, int E, cudaStream_t s) {
    std::vector<BitsRun> staged;
    for (const Pair& p : ps)
        for (int T : sizes) staged.push_back(bits_run(p, T, E, false, s));
    if (fused::staged_blob_fallbacks() != 0) throw std::runtime_error("--bits-staged: a device-blob launch took the unstaged kernel");
    size_t idx = 0;
    for (const Pair& p : ps)
        for (int T : sizes) {
        const BitsRun u = bits_run(p, T, E, true, s);
        if (fused::staged_blob_fallbacks() == 0) throw std::runtime_error(std::string(p.name) + ": --bits-staged: the host-blob run did not take the unstaged kernel");
        const BitsRun& a = staged[idx++];
        int64_t diff = 0, bad = 0, nz = 0;
        for (size_t q = 0; q < (size_t) T * K; ++q) {
            const float* ya = a.y.data() + (size_t) a.slot[q] * N;
            const float* yb = u.y.data() + (size_t) u.slot[q] * N;
            if (std::memcmp(ya, yb, (size_t) N * 4) != 0) ++diff;
            for (int c = 0; c < N; ++c) { bad += !std::isfinite(ya[c]); nz += ya[c] != 0.0f; }
        }
        std::printf("%s - bits-staged: %d tokens x top %d over %d experts: staged vs unstaged %lld of %d rows differ, hash %016llx / %016llx, %lld non-finite, %lld nonzero values\n",
                    p.name, T, K, E, (long long) diff, T * K, (unsigned long long) a.hash, (unsigned long long) u.hash, (long long) bad, (long long) nz);
        if (diff != 0 || a.hash != u.hash) throw std::runtime_error(std::string(p.name) + ": --bits-staged: the staged and unstaged outputs differ");
        if (bad != 0 || nz == 0) throw std::runtime_error(std::string(p.name) + ": --bits-staged: a non-finite or an all-zero output");
    }
}
}  // namespace

#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__)
void f16a_fast_part(bool do_timing, const char* only, cudaStream_t s) {
    auto set_env_s = [](const char* k, const char* v) {
#ifdef _WIN32
        _putenv_s(k, v);
#else
        setenv(k, v, 1);
#endif
    };
    set_env_s("STRATA_QWEN4_PF_MOE_GROUPED", "1");
    set_env_s("STRATA_PF_FUSED_NT", "256");
    if (!fused::native_wide()) throw std::runtime_error("--f16a-fast requires native_wide()");

    const Pair f16a_pairs[] = {
        {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ3_S, "IQ2_XXS / IQ3_S"},
        {GGML_TYPE_IQ2_XS,  GGML_TYPE_IQ3_S, "IQ2_XS / IQ3_S"},
        {GGML_TYPE_IQ2_S,   GGML_TYPE_IQ3_S, "IQ2_S / IQ3_S"},
        {GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, "IQ3_XXS / IQ3_S"},
        {GGML_TYPE_IQ3_S,   GGML_TYPE_IQ3_S, "IQ3_S / IQ3_S"},
        {GGML_TYPE_IQ3_S,   GGML_TYPE_IQ2_S, "IQ3_S / IQ2_S"},
        {GGML_TYPE_IQ3_S,   GGML_TYPE_IQ2_XS, "IQ3_S / IQ2_XS"},
        {GGML_TYPE_IQ3_S,   GGML_TYPE_IQ2_XXS, "IQ3_S / IQ2_XXS"},
        {GGML_TYPE_IQ3_S,   GGML_TYPE_IQ3_XXS, "IQ3_S / IQ3_XXS"},
    };
    const int E = (int) strata::core::kCompiledGeometry.n_expert;
    std::vector<int> Ts = {64, 257, 517, 2053}; if (const char* vt = std::getenv("STRATA_F16A_TEST_T")) Ts = {std::atoi(vt)};
    for (const Pair& pr : f16a_pairs) {
        if (only && std::string(pr.name).find(only) == std::string::npos) continue;
        const Geo geo(pr);
        std::mt19937 rng(20261213u ^ (unsigned) pr.gu ^ ((unsigned) pr.d << 8));
        size_t unit = type_size(pr.gu);
        while (unit % type_size(pr.d) != 0 || unit % 16 != 0) unit += type_size(pr.gu);
        const size_t stride = (geo.bytes + unit - 1) / unit * unit;
        Dev blobs((size_t) E * stride + 4096);
        ck(cudaMemset(blobs.p, 0, (size_t) E * stride + 4096), "zero blobs");
        {
            std::vector<uint8_t> b = make_blob(pr, geo, rng);
            for (int e = 0; e < E; ++e) {
                b[4 + (size_t) (e % 16)] ^= (uint8_t) e;
                ck(cudaMemcpy(blobs.as<uint8_t>() + (size_t) e * stride, b.data(), geo.bytes, cudaMemcpyHostToDevice), "blob");
            }
        }
        std::vector<const uint8_t*> blob_ptrs((size_t) E);
        for (int e = 0; e < E; ++e) blob_ptrs[(size_t) e] = blobs.as<uint8_t>() + (size_t) e * stride;
        const fused::NativeGeom ng = geo.native(pr);

        for (int T : Ts) {
            const int64_t rows = (int64_t) T * K;
            std::vector<float> xf = make_x(T, rng, -1);
            std::vector<uint16_t> xh(xf.size());
            for (size_t i = 0; i < xf.size(); ++i) xh[i] = ggml_fp32_to_fp16(xf[i]);
            const std::vector<int32_t> ids = make_ids(T, E, rng, 0, 0);
            FusedBufs fb(T, rows, E);
            ck(cudaMemcpy(fb.ids.p, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice), "ids");
            Dev x16_buf(xh.size() * 2u);
            ck(cudaMemcpy(x16_buf.p, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice), "x16");
            ck(cudaDeviceSynchronize(), "uploads");
            fused::group(fb.ids.as<int32_t>(), rows, K, E, fb.scratch.p, fb.slot.as<int32_t>(), fb.src.as<int32_t>(), s);
            const size_t h16_bytes = (size_t) rows * (size_t) FF * 2u;
            Dev ha16(h16_bytes);

            auto run_mode = [&](const char* opt_v, const char* fast_v, const char* async_v = "0") -> std::vector<float> {
                set_env_s("STRATA_QWEN4_PF_F16A_OPT", opt_v);
                set_env_s("STRATA_QWEN4_PF_F16A_FAST", fast_v);
                set_env_s("STRATA_QWEN4_PF_MOE_ASYNC_PIPE", async_v);
                ck(cudaMemsetAsync(fb.dm.p, 0, (size_t) rows * (size_t) N * 4, s), "zero dm");
                fused::p1a_input(x16_buf.p, h16_bytes);
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
                if (async_v[0] == '1') fused::q4_f16a_set_tokens(T);
#endif
                for (int e0 = 0; e0 < E; e0 += fused::kBatchRoom) {
                    fused::WideBatch wb;
                    wb.e0 = e0;
                    wb.e1 = std::min(E, e0 + fused::kBatchRoom);
                    for (int e = wb.e0; e < wb.e1; ++e) wb.blob[e - wb.e0] = blob_ptrs[(size_t) e];
                    fused::experts_native(wb, ng, E, rows, fb.scratch.p, fb.xa.p, fb.src.as<int32_t>(), ha16.p, fb.dm.as<float>(), s);
                }
                fused::p1a_input(nullptr, 0);
                ck(cudaStreamSynchronize(s), "sync f16a");
                std::vector<float> out((size_t) rows * (size_t) N);
                ck(cudaMemcpy(out.data(), fb.dm.p, out.size() * 4, cudaMemcpyDeviceToHost), "d2h dm");
                return out;
            };

            const std::vector<float> ref_opt = run_mode("1", "0", "0");
            const std::vector<float> got_f1  = run_mode("1", "1", "0");
            const std::vector<float> got_f2  = run_mode("1", "2", "0");
            const std::vector<float> got_f2a = run_mode("1", "2", "1");

            // FAST=1 MUST be 0-ULP bitwise identical to OPT=1 at both T=64 and T=517
            bool eq1 = (ref_opt.size() == got_f1.size());
            if (eq1) {
                for (size_t i = 0; i < ref_opt.size(); ++i) {
                    uint32_t a, b;
                    std::memcpy(&a, &ref_opt[i], 4);
                    std::memcpy(&b, &got_f1[i], 4);
                    if (a != b) { eq1 = false; break; }
                }
            }
            if (!eq1) throw std::runtime_error(std::string(pr.name) + " T=" + std::to_string(T) + ": F16A_FAST=1 is NOT 0-ULP bitwise equal to F16A_OPT=1");

            // FAST=2 at T < 256 MUST be 0-ULP bitwise identical (Suite A guarantee!)
            if (T < 256) {
                bool eq2 = true;
                for (size_t i = 0; i < ref_opt.size(); ++i) {
                    uint32_t a, b;
                    std::memcpy(&a, &ref_opt[i], 4);
                    std::memcpy(&b, &got_f2[i], 4);
                    if (a != b) { eq2 = false; break; }
                }
                if (!eq2) throw std::runtime_error(std::string(pr.name) + " T=" + std::to_string(T) + ": F16A_FAST=2 touched T<256!");
                bool eq2a = (ref_opt.size() == got_f2a.size());
                for (size_t i = 0; eq2a && i < ref_opt.size(); ++i) {
                    uint32_t a, b;
                    std::memcpy(&a, &ref_opt[i], 4);
                    std::memcpy(&b, &got_f2a[i], 4);
                    if (a != b) { eq2a = false; break; }
                }
                if (!eq2a) throw std::runtime_error(std::string(pr.name) + " T=" + std::to_string(T) + ": ASYNC_PIPE=1 touched T<256!");
            } else {
                double num = 0.0, den = 0.0;
                int nans = 0;
                for (size_t i = 0; i < ref_opt.size(); ++i) {
                    if (!std::isfinite(ref_opt[i]) || !std::isfinite(got_f2[i])) { ++nans; continue; }
                    const double d = (double) ref_opt[i] - (double) got_f2[i];
                    num += d * d;
                    den += (double) ref_opt[i] * (double) ref_opt[i];
                }
                const double rel_rms = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
                // ASYNC_PIPE=1 MUST be 0-ULP bitwise identical to FAST=2 baseline!
                bool eq_async = (got_f2.size() == got_f2a.size());
                double max_abs_a = 0.0;
                size_t diff_cnt = 0;
                if (eq_async) {
                    for (size_t i = 0; i < got_f2.size(); ++i) {
                        uint32_t a, b;
                        std::memcpy(&a, &got_f2[i], 4);
                        std::memcpy(&b, &got_f2a[i], 4);
                        if (a != b) {
                            eq_async = false;
                            ++diff_cnt;
                            const double ad = std::fabs((double) got_f2[i] - (double) got_f2a[i]);
                            if (ad > max_abs_a) max_abs_a = ad;
                        }
                    }
                }
                std::printf("  [PASS] %-16s T=%-4d FAST=1: 0-ULP BITWISE | FAST=2(FP8-TC): rel_rms=%.4e nans=%d | ASYNC_PIPE=1 vs FAST=2: %s (diffs=%zu max_abs=%.3e)\n",
                            pr.name, T, rel_rms, nans, eq_async ? "0-ULP BITWISE" : "MISMATCH", diff_cnt, max_abs_a);
                if (nans != 0 || rel_rms > 1.2e-1) {
                    throw std::runtime_error(std::string(pr.name) + ": F16A_FAST=2 accuracy/NaN fail");
                }
                if (!eq_async) {
                    throw std::runtime_error(std::string(pr.name) + ": ASYNC_PIPE=1 is NOT 0-ULP bitwise identical to FAST=2!");
                }
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
                // Verify E4M3 xa cache invalidation across layers reusing the exact same (x16_buf, fb.xa) device buffers:
                if (T == 257) {
                    for (size_t i = 0; i < xh.size(); ++i) xh[i] = ggml_fp32_to_fp16(-xf[i] * 0.75f + 0.125f);
                    ck(cudaMemcpyAsync(x16_buf.p, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice, s), "x16 mutate");
                    ck(cudaStreamSynchronize(s), "x16 mutate sync");
                    const std::vector<float> got_f2_mut  = run_mode("1", "2", "0");
                    const std::vector<float> got_f2a_mut = run_mode("1", "2", "1");
                    bool any_changed = false;
                    for (size_t i = 0; i < got_f2_mut.size(); ++i) {
                        uint32_t a, b, prev;
                        std::memcpy(&a, &got_f2_mut[i], 4);
                        std::memcpy(&b, &got_f2a_mut[i], 4);
                        std::memcpy(&prev, &got_f2a[i], 4);
                        if (a != b) {
                            throw std::runtime_error(std::string(pr.name) + ": ASYNC_PIPE=1 stale xa cache after in-place x16 update!");
                        }
                        if (b != prev) any_changed = true;
                    }
                    if (!any_changed) {
                        throw std::runtime_error(std::string(pr.name) + ": ASYNC_PIPE=1 cache-invalidation mutation had no effect!");
                    }
                    // Verify omitting q4_f16a_set_tokens (g_q4_f16a_tokens == 0) does NOT enter f16a_mode == 7 or overwrite xa:
                    {
                        const size_t xa_bytes = fused::act_bytes(T, N);
                        constexpr uint8_t kSentinel = 0x5Au;
                        ck(cudaMemsetAsync(fb.xa.p, (int) kSentinel, xa_bytes, s), "sentinel xa");
                        ck(cudaMemsetAsync(fb.dm.p, 0, (size_t) rows * (size_t) N * 4, s), "zero dm no-tok");
                        set_env_s("STRATA_QWEN4_PF_F16A_OPT", "1");
                        set_env_s("STRATA_QWEN4_PF_F16A_FAST", "2");
                        set_env_s("STRATA_QWEN4_PF_MOE_ASYNC_PIPE", "1");
                        fused::p1a_input(x16_buf.p, h16_bytes);
                        // Intentionally omit fused::q4_f16a_set_tokens(T) so g_q4_f16a_tokens stays 0.
                        for (int e0 = 0; e0 < E; e0 += fused::kBatchRoom) {
                            fused::WideBatch wb;
                            wb.e0 = e0;
                            wb.e1 = std::min(E, e0 + fused::kBatchRoom);
                            for (int e = wb.e0; e < wb.e1; ++e) wb.blob[e - wb.e0] = blob_ptrs[(size_t) e];
                            fused::experts_native(wb, ng, E, rows, fb.scratch.p, fb.xa.p, fb.src.as<int32_t>(), ha16.p, fb.dm.as<float>(), s);
                        }
                        fused::p1a_input(nullptr, 0);
                        ck(cudaStreamSynchronize(s), "sync no-tok");
                        std::vector<uint8_t> xa_after(xa_bytes);
                        ck(cudaMemcpy(xa_after.data(), fb.xa.p, xa_bytes, cudaMemcpyDeviceToHost), "d2h xa no-tok");
                        for (size_t i = 0; i < xa_bytes; ++i) {
                            if (xa_after[i] != kSentinel) {
                                throw std::runtime_error(std::string(pr.name) + ": ASYNC_PIPE=1 overwrote xa despite omitted q4_f16a_set_tokens!");
                            }
                        }
                        std::vector<float> got_no_tok((size_t) rows * (size_t) N);
                        ck(cudaMemcpy(got_no_tok.data(), fb.dm.p, got_no_tok.size() * 4, cudaMemcpyDeviceToHost), "d2h dm no-tok");
                        for (size_t i = 0; i < got_f2_mut.size(); ++i) {
                            uint32_t a, b;
                            std::memcpy(&a, &got_f2_mut[i], 4);
                            std::memcpy(&b, &got_no_tok[i], 4);
                            if (a != b) {
                                throw std::runtime_error(std::string(pr.name) + ": ASYNC_PIPE=1 fallback without q4_f16a_set_tokens mismatched FAST=2!");
                            }
                        }
                        // Control: when async pipe is eligible and q4_f16a_set_tokens(T) IS set, f16a_mode == 7 MUST write E4M3 into xa:
                        const bool async_eligible = fused::q4_f16a_will_use_async(ng.gu_type, ng.d_type, rows, h16_bytes, x16_buf.p, fb.xa.p);
                        const std::vector<float> got_with_tok = run_mode("1", "2", "1");
                        ck(cudaMemcpy(xa_after.data(), fb.xa.p, xa_bytes, cudaMemcpyDeviceToHost), "d2h xa with-tok");
                        bool xa_written = false;
                        for (size_t i = 0; i < xa_bytes; ++i) {
                            if (xa_after[i] != kSentinel) { xa_written = true; break; }
                        }
                        if (async_eligible && !xa_written) {
                            throw std::runtime_error(std::string(pr.name) + ": ASYNC_PIPE=1 control with q4_f16a_set_tokens did not write E4M3 to xa!");
                        }
                        for (size_t i = 0; i < got_f2_mut.size(); ++i) {
                            uint32_t a, b;
                            std::memcpy(&a, &got_f2_mut[i], 4);
                            std::memcpy(&b, &got_with_tok[i], 4);
                            if (a != b) {
                                throw std::runtime_error(std::string(pr.name) + ": ASYNC_PIPE=1 control with q4_f16a_set_tokens mismatched FAST=2!");
                            }
                        }
                    }
                }
#endif
            }
        }

        if (do_timing && (pr.d == GGML_TYPE_IQ3_XXS || pr.d == GGML_TYPE_IQ3_S || pr.d == GGML_TYPE_IQ2_S)) {
            int T = 2048;
            if (const char* bt = std::getenv("STRATA_F16A_BENCH_T")) {
                const int parsed = std::atoi(bt);
                if (parsed > 0) T = parsed;
            }
            const int64_t rows = (int64_t) T * K;
            std::vector<float> xf = make_x(T, rng, -1);
            std::vector<uint16_t> xh(xf.size());
            for (size_t i = 0; i < xf.size(); ++i) xh[i] = ggml_fp32_to_fp16(xf[i]);
            const std::vector<int32_t> ids = make_ids(T, E, rng, 0, 0);
            FusedBufs fb(T, rows, E);
            ck(cudaMemcpy(fb.ids.p, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice), "ids");
            Dev x16_buf(xh.size() * 2u);
            ck(cudaMemcpy(x16_buf.p, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice), "x16");
            ck(cudaDeviceSynchronize(), "uploads");
            fused::group(fb.ids.as<int32_t>(), rows, K, E, fb.scratch.p, fb.slot.as<int32_t>(), fb.src.as<int32_t>(), s);
            const size_t h16_bytes = (size_t) rows * (size_t) FF * 2u;
            Dev ha16(h16_bytes);
            cudaEvent_t ea, eb;
            ck(cudaEventCreate(&ea), "ea");
            ck(cudaEventCreate(&eb), "eb");
            auto bench_mode = [&](const char* opt_v, const char* fast_v, const char* async_v = "0") -> float {
                set_env_s("STRATA_QWEN4_PF_F16A_OPT", opt_v);
                set_env_s("STRATA_QWEN4_PF_F16A_FAST", fast_v);
                set_env_s("STRATA_QWEN4_PF_MOE_ASYNC_PIPE", async_v);
                auto launch_once = [&] {
                    fused::p1a_input(x16_buf.p, h16_bytes);
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
                    if (async_v[0] == '1') fused::q4_f16a_set_tokens(T);
#endif
                    for (int e0 = 0; e0 < E; e0 += fused::kBatchRoom) {
                        fused::WideBatch wb;
                        wb.e0 = e0;
                        wb.e1 = std::min(E, e0 + fused::kBatchRoom);
                        for (int e = wb.e0; e < wb.e1; ++e) wb.blob[e - wb.e0] = blob_ptrs[(size_t) e];
                        fused::experts_native(wb, ng, E, rows, fb.scratch.p, fb.xa.p, fb.src.as<int32_t>(), ha16.p, fb.dm.as<float>(), s);
                    }
                    fused::p1a_input(nullptr, 0);
                };
                launch_once(); launch_once();
                ck(cudaStreamSynchronize(s), "warm");
                std::vector<float> times;
                for (int it = 0; it < 7; ++it) {
                    ck(cudaEventRecord(ea, s), "ea");
                    launch_once();
                    ck(cudaEventRecord(eb, s), "eb");
                    ck(cudaEventSynchronize(eb), "eb");
                    float ms = 0.0f;
                    ck(cudaEventElapsedTime(&ms, ea, eb), "elapsed");
                    times.push_back(ms);
                }
                std::sort(times.begin(), times.end());
                return times[times.size() / 2];
            };
            const float ms_base = bench_mode("0", "0", "0");
            const float ms_opt  = bench_mode("1", "0", "0");
            const float ms_f1   = bench_mode("1", "1", "0");
            const float ms_f2   = bench_mode("1", "2", "0");
            const float ms_f2a  = bench_mode("1", "2", "1");
            ck(cudaEventDestroy(ea), "da");
            ck(cudaEventDestroy(eb), "db");
            std::printf("  [BENCH] %-16s T=%dx8: base=%.3f ms | OPT=%.3f ms | FAST=1=%.3f ms | FAST=2=%.3f ms | ASYNC_PIPE=1=%.3f ms (%.3fx vs FAST=2, %.1f%% saved)\n",
                        pr.name, T, ms_base, ms_opt, ms_f1, ms_f2, ms_f2a, ms_f2 / ms_f2a, 100.0f * (ms_f2 - ms_f2a) / ms_f2);
        }
    }
    // Realistic small super-scale (d ~ 5e-4..2e-3) regression check for E4M3 K_W_SCALE=64.0f prescaling:
    // proves IQ3_XXS E4M3 subnormal loss collapses (both FAST=2 and ASYNC_PIPE=1, 0-ULP bitwise equal)
    // and T_IQ1_M (excluded from weight prescale) stays exact without 64x scale corruption.
    if (!only || std::string("IQ3_XXS / IQ3_XXS").find(only) != std::string::npos ||
        std::string("IQ1_M / IQ3_XXS").find(only) != std::string::npos) {
        auto fill_small_scale = [](uint8_t* m, ggml_type t, int64_t rows, int64_t cols, std::mt19937& rng, float lo, float hi) {
            const size_t bs = type_size(t), nb = (size_t) rows * (size_t) (cols / blck_size(t));
            std::uniform_int_distribution<int> byte(0, 255);
            std::uniform_real_distribution<float> sc(lo, hi);
            for (size_t i = 0; i < nb * bs; ++i) m[i] = (uint8_t) byte(rng);
            for (size_t b = 0; b < nb; ++b) {
                const ggml_fp16_t h = ggml_fp32_to_fp16(sc(rng));
                uint8_t* blk = m + b * bs;
                if (t == GGML_TYPE_IQ1_M) {
                    uint16_t s16[4];
                    std::memcpy(s16, blk + 48, 8);
                    for (int k = 0; k < 4; ++k) s16[k] = (uint16_t) ((s16[k] & 0x0fffu) | ((((unsigned) h >> (4 * k)) & 0xfu) << 12));
                    std::memcpy(blk + 48, s16, 8);
                } else {
                    std::memcpy(blk, &h, 2);
                }
            }
        };
        const int T = 257;
        const int64_t rows = (int64_t) T * K;
        std::mt19937 rng(20261221u);
        std::vector<float> xf = make_x(T, rng, -1);
        std::vector<uint16_t> xh(xf.size());
        for (size_t i = 0; i < xf.size(); ++i) xh[i] = ggml_fp32_to_fp16(xf[i]);
        const std::vector<int32_t> ids = make_ids(T, E, rng, 0, 0);
        FusedBufs fb(T, rows, E);
        ck(cudaMemcpy(fb.ids.p, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice), "small-d ids");
        Dev x16_buf(xh.size() * 2u);
        ck(cudaMemcpy(x16_buf.p, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice), "small-d x16");
        ck(cudaDeviceSynchronize(), "small-d uploads");
        fused::group(fb.ids.as<int32_t>(), rows, K, E, fb.scratch.p, fb.slot.as<int32_t>(), fb.src.as<int32_t>(), s);
        const size_t h16_bytes = (size_t) rows * (size_t) FF * 2u;
        Dev ha16(h16_bytes);

        // (a) IQ3_XXS / IQ3_XXS with realistic d in [5e-4, 2e-3]: E4M3 prescale keeps rel_rms tight.
        {
            const Pair pr{GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_XXS, "IQ3_XXS / IQ3_XXS (small-d)"};
            const Geo geo(pr);
            size_t unit = type_size(pr.gu);
            while (unit % 16 != 0) unit += type_size(pr.gu);
            const size_t stride = (geo.bytes + unit - 1) / unit * unit;
            Dev blobs((size_t) E * stride + 4096);
            ck(cudaMemset(blobs.p, 0, (size_t) E * stride + 4096), "small-d zero blobs");
            std::vector<uint8_t> b(geo.bytes);
            fill_small_scale(b.data(), pr.gu, 2 * FF, N, rng, 5e-4f, 2e-3f);
            fill_small_scale(b.data() + geo.down_off, pr.d, N, FF, rng, 5e-4f, 2e-3f);
            for (int e = 0; e < E; ++e) {
                b[4 + (size_t) (e % 16)] ^= (uint8_t) e;
                ck(cudaMemcpy(blobs.as<uint8_t>() + (size_t) e * stride, b.data(), geo.bytes, cudaMemcpyHostToDevice), "small-d blob");
            }
            std::vector<const uint8_t*> blob_ptrs((size_t) E);
            for (int e = 0; e < E; ++e) blob_ptrs[(size_t) e] = blobs.as<uint8_t>() + (size_t) e * stride;
            const fused::NativeGeom ng = geo.native(pr);
            auto run_sd = [&](const char* opt_v, const char* fast_v, const char* async_v) -> std::vector<float> {
                set_env_s("STRATA_QWEN4_PF_F16A_OPT", opt_v);
                set_env_s("STRATA_QWEN4_PF_F16A_FAST", fast_v);
                set_env_s("STRATA_QWEN4_PF_MOE_ASYNC_PIPE", async_v);
                ck(cudaMemsetAsync(fb.dm.p, 0, (size_t) rows * (size_t) N * 4, s), "small-d zero dm");
                fused::p1a_input(x16_buf.p, h16_bytes);
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
                if (async_v[0] == '1') fused::q4_f16a_set_tokens(T);
#endif
                for (int e0 = 0; e0 < E; e0 += fused::kBatchRoom) {
                    fused::WideBatch wb;
                    wb.e0 = e0;
                    wb.e1 = std::min(E, e0 + fused::kBatchRoom);
                    for (int e = wb.e0; e < wb.e1; ++e) wb.blob[e - wb.e0] = blob_ptrs[(size_t) e];
                    fused::experts_native(wb, ng, E, rows, fb.scratch.p, fb.xa.p, fb.src.as<int32_t>(), ha16.p, fb.dm.as<float>(), s);
                }
                fused::p1a_input(nullptr, 0);
                ck(cudaStreamSynchronize(s), "small-d sync");
                std::vector<float> out((size_t) rows * (size_t) N);
                ck(cudaMemcpy(out.data(), fb.dm.p, out.size() * 4, cudaMemcpyDeviceToHost), "small-d d2h");
                return out;
            };
            const std::vector<float> ref_opt = run_sd("1", "0", "0");
            const std::vector<float> got_f2  = run_sd("1", "2", "0");
            const std::vector<float> got_f2a = run_sd("1", "2", "1");
            double num = 0.0, den = 0.0;
            int nans = 0;
            bool eq_async = (got_f2.size() == got_f2a.size());
            for (size_t i = 0; i < ref_opt.size(); ++i) {
                if (!std::isfinite(ref_opt[i]) || !std::isfinite(got_f2[i])) { ++nans; continue; }
                const double d = (double) ref_opt[i] - (double) got_f2[i];
                num += d * d;
                den += (double) ref_opt[i] * (double) ref_opt[i];
                uint32_t a, bb;
                std::memcpy(&a, &got_f2[i], 4);
                std::memcpy(&bb, &got_f2a[i], 4);
                if (a != bb) eq_async = false;
            }
            const double rel_rms = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
            std::printf("  [PASS] %-28s T=%-4d rel_rms=%.4e nans=%d | ASYNC_PIPE=1 vs FAST=2: %s\n",
                        pr.name, T, rel_rms, nans, eq_async ? "0-ULP BITWISE" : "MISMATCH");
            // Normal-scale E4M3 quantization noise floor across all 9 IQ* pairs is ~6.40e-2..6.58e-2
            // (measured small-d with K_W_SCALE=64.0f: 6.4748e-2); unscaled subnormal underflow exceeds >2.5e-1.
            if (nans != 0 || den == 0.0 || rel_rms > 8.5e-2) {
                throw std::runtime_error("IQ3_XXS small-scale (d~5e-4..2e-3) E4M3 prescale accuracy fail");
            }
            if (!eq_async) {
                throw std::runtime_error("IQ3_XXS small-scale ASYNC_PIPE=1 != FAST=2");
            }
        }

        // (b) IQ1_M / IQ3_XXS (on kKqDownGeo FF % 256 == 0): verify T_IQ1_M stays excluded from K_W_SCALE=64.
        if constexpr ((FF % 256) == 0) {
            const Pair pr{GGML_TYPE_IQ1_M, GGML_TYPE_IQ3_XXS, "IQ1_M / IQ3_XXS (small-d)"};
            if (fused::native_supported((int) pr.gu, (int) pr.d)) {
                const Geo geo(pr);
                size_t unit = type_size(pr.gu);
                while (unit % type_size(pr.d) != 0 || unit % 16 != 0) unit += type_size(pr.gu);
                const size_t stride = (geo.bytes + unit - 1) / unit * unit;
                Dev blobs((size_t) E * stride + 4096);
                ck(cudaMemset(blobs.p, 0, (size_t) E * stride + 4096), "iq1m zero blobs");
                std::vector<uint8_t> b(geo.bytes);
                fill_small_scale(b.data(), pr.gu, 2 * FF, N, rng, 5e-4f, 2e-3f);
                fill_small_scale(b.data() + geo.down_off, pr.d, N, FF, rng, 5e-4f, 2e-3f);
                for (int e = 0; e < E; ++e) {
                    b[4 + (size_t) (e % 16)] ^= (uint8_t) e;
                    ck(cudaMemcpy(blobs.as<uint8_t>() + (size_t) e * stride, b.data(), geo.bytes, cudaMemcpyHostToDevice), "iq1m blob");
                }
                std::vector<const uint8_t*> blob_ptrs((size_t) E);
                for (int e = 0; e < E; ++e) blob_ptrs[(size_t) e] = blobs.as<uint8_t>() + (size_t) e * stride;
                const fused::NativeGeom ng = geo.native(pr);
                auto run_iq1m = [&](const char* iq1m_v) -> std::vector<float> {
                    set_env_s("STRATA_QWEN4_PF_F16A_OPT", "1");
                    set_env_s("STRATA_QWEN4_PF_F16A_FAST", "2");
                    set_env_s("STRATA_QWEN4_PF_MOE_ASYNC_PIPE", "1");
                    set_env_s("STRATA_QWEN4_PF_MOE_IQ1M_FUSED", iq1m_v);
                    ck(cudaMemsetAsync(fb.dm.p, 0, (size_t) rows * (size_t) N * 4, s), "iq1m zero dm");
                    if (iq1m_v[0] == '0') {
                        Dev x_f32(xf.size() * 4u);
                        ck(cudaMemcpyAsync(x_f32.p, xf.data(), xf.size() * 4u, cudaMemcpyHostToDevice, s), "iq1m xf");
                        fused::quantize_act_native(x_f32.as<float>(), T, N, fb.xa.p, s);
                        fused::p1a_input(nullptr, 0);
                    } else {
                        fused::p1a_input(x16_buf.p, h16_bytes);
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
                        fused::q4_f16a_set_tokens(T);
#endif
                    }
                    for (int e0 = 0; e0 < E; e0 += fused::kBatchRoom) {
                        fused::WideBatch wb;
                        wb.e0 = e0;
                        wb.e1 = std::min(E, e0 + fused::kBatchRoom);
                        for (int e = wb.e0; e < wb.e1; ++e) wb.blob[e - wb.e0] = blob_ptrs[(size_t) e];
                        fused::experts_native(wb, ng, E, rows, fb.scratch.p, fb.xa.p, fb.src.as<int32_t>(),
                                              iq1m_v[0] == '0' ? fb.ha.p : ha16.p, fb.dm.as<float>(), s);
                    }
                    fused::p1a_input(nullptr, 0);
                    ck(cudaStreamSynchronize(s), "iq1m sync");
                    std::vector<float> out((size_t) rows * (size_t) N);
                    ck(cudaMemcpy(out.data(), fb.dm.p, out.size() * 4, cudaMemcpyDeviceToHost), "iq1m d2h");
                    return out;
                };
                const std::vector<float> ref_nat  = run_iq1m("0");
                const std::vector<float> got_iq1m = run_iq1m("1");
                set_env_s("STRATA_QWEN4_PF_MOE_IQ1M_FUSED", "0");
                double num = 0.0, den = 0.0;
                int nans = 0;
                for (size_t i = 0; i < ref_nat.size(); ++i) {
                    if (!std::isfinite(ref_nat[i]) || !std::isfinite(got_iq1m[i])) { ++nans; continue; }
                    const double d = (double) ref_nat[i] - (double) got_iq1m[i];
                    num += d * d;
                    den += (double) ref_nat[i] * (double) ref_nat[i];
                }
                const double rel_rms = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
                std::printf("  [PASS] %-28s T=%-4d rel_rms=%.4e nans=%d (T_IQ1_M unprescaled)\n",
                            pr.name, T, rel_rms, nans);
                if (nans != 0 || den == 0.0 || rel_rms > 8.0e-2) {
                    throw std::runtime_error("IQ1_M / IQ3_XXS small-scale E4M3 exactness fail (check T_IQ1_M prescale exclusion!)");
                }
            }
        }
    }
    set_env_s("STRATA_QWEN4_PF_MOE_ASYNC_PIPE", "0");
    set_env_s("STRATA_QWEN4_PF_F16A_FAST", "0");
    set_env_s("STRATA_QWEN4_PF_F16A_OPT", "0");
}

#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
// Comprehensive parity + odd-tail + small-scale + cache-invalidation check for unified sm_80+
// IMMA.16832.S8.S8 IQ3_XXS/IQ3_S MoE prefill kernel (STRATA_QWEN4_PF_MOE_IQ3_I8TC=1|2).
void iq3_i8tc_part(bool do_timing, const char* only, bool racecheck_smoke, cudaStream_t s) {
    if constexpr ((FF % 256) != 0) {
        std::printf("  [SKIP] --iq3-i8tc requires FF %% 256 == 0 (kKqDownGeo)\n");
        return;
    } else {
        auto set_env_s = [](const char* k, const char* v) {
#ifdef _WIN32
            _putenv_s(k, v);
#else
            setenv(k, v, 1);
#endif
        };
        auto fill_small_scale = [](uint8_t* m, ggml_type t, int64_t rows, int64_t cols, std::mt19937& rng, float lo, float hi) {
            const size_t bs = type_size(t), nb = (size_t) rows * (size_t) (cols / blck_size(t));
            std::uniform_int_distribution<int> byte(0, 255);
            std::uniform_real_distribution<float> sc(lo, hi);
            for (size_t i = 0; i < nb * bs; ++i) m[i] = (uint8_t) byte(rng);
            for (size_t b = 0; b < nb; ++b) {
                const ggml_fp16_t h = ggml_fp32_to_fp16(sc(rng));
                std::memcpy(m + b * bs, &h, 2);
            }
        };
        auto cpu_fp32_ref = [](const Pair& pr, const Geo& geo, const std::vector<std::vector<uint8_t>>& host_blobs,
                               const std::vector<float>& xf_in, const std::vector<int32_t>& ids,
                               const std::vector<int32_t>& slot, int E, int64_t rows) -> std::vector<float> {
            std::vector<int> cnt((size_t) E, 0);
            for (int64_t i = 0; i < rows; ++i) ++cnt[(size_t) ids[(size_t) i]];
            std::vector<float> ref((size_t) rows * (size_t) N, 0.0f);
            const int nth = std::max(1, std::min(16, (int) std::thread::hardware_concurrency()));
            std::vector<std::thread> th;
            for (int w = 0; w < nth; ++w) {
                th.emplace_back([&, w] {
                    std::vector<float> gu, dn, h((size_t) FF);
                    for (int e = w; e < E; e += nth) {
                        if (cnt[(size_t) e] == 0) continue;
                        dequant(pr, geo, host_blobs[(size_t) e], gu, dn);
                        for (int64_t i = 0; i < rows; ++i) {
                            if (ids[(size_t) i] != e) continue;
                            const float* xr = xf_in.data() + (size_t) (i / K) * (size_t) N;
                            for (int f = 0; f < FF; ++f) {
                                double gt = 0.0, up = 0.0;
                                const float* wg = gu.data() + (size_t) f * (size_t) N;
                                const float* wu = gu.data() + (size_t) (FF + f) * (size_t) N;
                                for (int k = 0; k < N; ++k) {
                                    gt += (double) wg[k] * (double) xr[k];
                                    up += (double) wu[k] * (double) xr[k];
                                }
                                h[(size_t) f] = (float) ((gt / (1.0 + std::exp(-gt))) * up);
                            }
                            float* dst = ref.data() + (size_t) slot[(size_t) i] * (size_t) N;
                            for (int o = 0; o < N; ++o) {
                                double a = 0.0;
                                const float* wd = dn.data() + (size_t) o * (size_t) FF;
                                for (int k = 0; k < FF; ++k) a += (double) wd[k] * (double) h[(size_t) k];
                                dst[o] = (float) a;
                            }
                        }
                    }
                });
            }
            for (auto& t : th) t.join();
            return ref;
        };

        const Pair iq3_pairs[] = {
            {GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_XXS, "IQ3_XXS / IQ3_XXS"},
            {GGML_TYPE_IQ3_S,   GGML_TYPE_IQ3_XXS, "IQ3_S / IQ3_XXS"},
            {GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,   "IQ3_XXS / IQ3_S"},
            {GGML_TYPE_IQ3_S,   GGML_TYPE_IQ3_S,   "IQ3_S / IQ3_S"},
        };
        const int E = 64;
        set_env_s("STRATA_QWEN4_PF_F16A_OPT", "0");
        set_env_s("STRATA_QWEN4_PF_F16A_FAST", "0");
        set_env_s("STRATA_QWEN4_PF_MOE_ASYNC_PIPE", "0");
        set_env_s("STRATA_QWEN4_DECODE_MOE_FUSED_IQ", "0");

        for (const Pair& pr : iq3_pairs) {
            if (only && std::string(pr.name).find(only) == std::string::npos) continue;
            // --racecheck-smoke covers all 4 kernel instances (<IQ3_XXS|IQ3_S, GU|Down>) + q4_x16_to_q8_64_kernel
            // inside < 30s under compute-sanitizer --tool racecheck (T=97 exercises nrows > 64, nrows < 64, empty experts).
            if (racecheck_smoke && !only && pr.gu != pr.d) continue;
            set_env_s("STRATA_QWEN4_PF_MOE_IQ3_I8TC", "1");
            if (!fused::native_supported((int) pr.gu, (int) pr.d)) {
                set_env_s("STRATA_QWEN4_PF_MOE_IQ3_I8TC", "0");
                throw std::runtime_error(std::string(pr.name) + ": STRATA_QWEN4_PF_MOE_IQ3_I8TC=1 not supported on this device");
            }
            const Geo geo(pr);
            const fused::NativeGeom ng = geo.native(pr);
            std::mt19937 rng(20261221u ^ ((unsigned) pr.gu << 4) ^ (unsigned) pr.d);

            // Build both normal-scale and realistic small-scale (d ~ 5e-4..2e-3) expert blobs with 2-byte alignment stress.
            const int n_scale_cases = racecheck_smoke ? 1 : 2;
            for (int scale_case = 0; scale_case < n_scale_cases; ++scale_case) {
                const bool small_d = (scale_case == 1);
                std::vector<std::vector<uint8_t>> host_blobs((size_t) E);
                std::vector<std::unique_ptr<Dev>> dev_blobs;
                std::vector<const uint8_t*> blob_ptrs((size_t) E);
                for (int e = 0; e < E; ++e) {
                    if (!small_d) {
                        host_blobs[(size_t) e] = make_blob(pr, geo, rng);
                    } else {
                        host_blobs[(size_t) e].resize(geo.bytes);
                        fill_small_scale(host_blobs[(size_t) e].data(), pr.gu, 2 * FF, N, rng, 5e-4f, 2e-3f);
                        fill_small_scale(host_blobs[(size_t) e].data() + geo.down_off, pr.d, N, FF, rng, 5e-4f, 2e-3f);
                    }
                    dev_blobs.push_back(std::make_unique<Dev>(geo.bytes + 64u));
                    uint8_t* dst = dev_blobs.back()->as<uint8_t>() + 2u * (size_t) (e & 1);  // 2-byte alignment stress
                    ck(cudaMemcpy(dst, host_blobs[(size_t) e].data(), geo.bytes, cudaMemcpyHostToDevice), "iq3_i8tc blob");
                    blob_ptrs[(size_t) e] = dst;
                }

                const std::vector<int> case_ts = racecheck_smoke
                    ? std::vector<int>{97}
                    : (small_d ? std::vector<int>{257} : std::vector<int>{17, 63, 128, 257, 512});
                for (int T : case_ts) {
                    const bool force_mode2 = (T < 64);
                    const char* mode_v = force_mode2 ? "2" : "1";
                    set_env_s("STRATA_QWEN4_PF_MOE_IQ3_I8TC", mode_v);
                    const int zero_tok = (T > 5) ? 5 : 0;
                    const int64_t rows = (int64_t) T * K;
                    std::vector<float> xf = make_x(T, rng, zero_tok);
                    std::vector<uint16_t> xh(xf.size());
                    std::vector<float> x_fp16_ref(xf.size());
                    for (size_t i = 0; i < xf.size(); ++i) {
                        xh[i] = ggml_fp32_to_fp16(xf[i]);
                        x_fp16_ref[i] = ggml_fp16_to_fp32(xh[i]);
                    }
                    const std::vector<int32_t> ids = make_ids(T, E, rng, 2, 4);
                    FusedBufs fb(T, rows, E);
                    ck(cudaMemcpy(fb.ids.p, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice), "iq3_i8tc ids");
                    Dev x16_buf(xh.size() * 2u);
                    ck(cudaMemcpy(x16_buf.p, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice), "iq3_i8tc x16");
                    ck(cudaDeviceSynchronize(), "iq3_i8tc uploads");
                    fused::group(fb.ids.as<int32_t>(), rows, K, E, fb.scratch.p, fb.slot.as<int32_t>(), fb.src.as<int32_t>(), s);
                    const size_t h_bytes = fused::act_bytes(rows, FF);

                    auto run_iq3_wide = [&](bool use_batch_api) -> std::vector<float> {
                        ck(cudaMemsetAsync(fb.dm.p, 0xff, (size_t) rows * (size_t) N * 4, s), "iq3_i8tc sentinel dm");
                        fused::p1a_input(x16_buf.p, h_bytes);
                        fused::q4_f16a_set_tokens(T);
                        if (use_batch_api) {
                            for (int e0 = 0; e0 < E; e0 += fused::kMaxBatch) {
                                fused::Batch bt;
                                bt.e0 = e0;
                                bt.e1 = std::min(E, e0 + fused::kMaxBatch);
                                for (int e = bt.e0; e < bt.e1; ++e) bt.blob[e - bt.e0] = blob_ptrs[(size_t) e];
                                fused::experts_native(bt, ng, E, rows, fb.scratch.p, fb.xa.p, fb.src.as<int32_t>(), fb.ha.p, fb.dm.as<float>(), s);
                            }
                        } else {
                            for (int e0 = 0; e0 < E; e0 += fused::kBatchRoom) {
                                fused::WideBatch wb;
                                wb.e0 = e0;
                                wb.e1 = std::min(E, e0 + fused::kBatchRoom);
                                for (int e = wb.e0; e < wb.e1; ++e) wb.blob[e - wb.e0] = blob_ptrs[(size_t) e];
                                fused::experts_native(wb, ng, E, rows, fb.scratch.p, fb.xa.p, fb.src.as<int32_t>(), fb.ha.p, fb.dm.as<float>(), s);
                            }
                        }
                        fused::p1a_input(nullptr, 0);
                        ck(cudaStreamSynchronize(s), "iq3_i8tc sync");
                        std::vector<float> out((size_t) rows * (size_t) N);
                        ck(cudaMemcpy(out.data(), fb.dm.p, out.size() * 4, cudaMemcpyDeviceToHost), "iq3_i8tc d2h");
                        return out;
                    };

                    if (!fused::q4_f16a_will_use_async(ng.gu_type, ng.d_type, rows, h_bytes, x16_buf.p, fb.xa.p)) {
                        throw std::runtime_error(std::string(pr.name) + ": q4_f16a_will_use_async returned false for IQ3_I8TC");
                    }
                    const std::vector<float> got_wide = run_iq3_wide(false);
                    const std::vector<int32_t> slot = download_i(fb.slot, (size_t) rows);

                    // Verify IQ3_I8TC-v4 unified planar Q8_64 paired-sub-block INT32 accumulation identity (< 1e-11)
                    // and GU+SwiGLU Q8_64 H parity on downloaded xa/ha, plus Down alone (planar Q8_64, < 1e-5 rel L2).
                    {
                        const size_t xq_bytes = (size_t) T * (size_t) N;
                        const size_t xsc_cnt = (size_t) T * (size_t) (N / 64);
                        std::vector<uint8_t> xa_buf(xq_bytes + xsc_cnt * sizeof(float));
                        ck(cudaMemcpy(xa_buf.data(), fb.xa.p, xa_buf.size(), cudaMemcpyDeviceToHost), "iq3_i8tc download xa");
                        const int8_t* xq = reinterpret_cast<const int8_t*>(xa_buf.data());
                        const float* xsc = reinterpret_cast<const float*>(xa_buf.data() + xq_bytes);

                        // Zero token must produce exact zero Q8_64 codes and zero per-64 scales.
                        for (int k = 0; k < N; ++k) {
                            if (xq[(size_t) zero_tok * (size_t) N + (size_t) k] != 0) {
                                throw std::runtime_error(std::string(pr.name) + ": IQ3_I8TC-v4 zero_tok nonzero xa q8");
                            }
                        }
                        for (int st = 0; st < N / 64; ++st) {
                            if (xsc[(size_t) zero_tok * (size_t) (N / 64) + (size_t) st] != 0.0f) {
                                throw std::runtime_error(std::string(pr.name) + ": IQ3_I8TC-v4 zero_tok nonzero xa scale");
                            }
                        }

                        const size_t q_bytes = (size_t) rows * (size_t) FF;
                        const size_t sc_cnt = (size_t) rows * (size_t) (FF / 64);
                        std::vector<uint8_t> h_buf(q_bytes + sc_cnt * sizeof(float));
                        ck(cudaMemcpy(h_buf.data(), fb.ha.p, h_buf.size(), cudaMemcpyDeviceToHost), "iq3_i8tc download H");
                        const int8_t* hq = reinterpret_cast<const int8_t*>(h_buf.data());
                        const float* hsc = reinterpret_cast<const float*>(h_buf.data() + q_bytes);

                        auto check_iq3_sb_int32 = [&](ggml_type wt, const uint8_t* wrow_raw, const float* w_ggml,
                                                      int cols, const int8_t* aq, const float* afsc_64,
                                                      double& max_rel_sb) -> double {
                            const size_t bs = type_size(wt);
                            const int nsb = cols / 256;
                            double sb_sum = 0.0, ref_exact = 0.0, ref_ggml = 0.0, l1_exact = 0.0;
                            for (int bi = 0; bi < nsb; ++bi) {
                                const uint8_t* bp = wrow_raw + (size_t) bi * bs;
                                ggml_fp16_t dh = 0;
                                std::memcpy(&dh, bp, 2);
                                const double d_w = (double) ggml_fp16_to_fp32(dh);
                                const double dw_sb = (wt == GGML_TYPE_IQ3_XXS) ? (0.5 * d_w) : d_w;
                                for (int st = 0; st < 4; ++st) {
                                    const double dx_64 = (double) afsc_64[bi * 4 + st];
                                    int64_t st_acc = 0;
                                    for (int h = 0; h < 2; ++h) {
                                        const int ib = 2 * st + h;
                                        uint32_t s4 = 0;
                                        if (wt == GGML_TYPE_IQ3_XXS) {
                                            uint32_t aux32 = 0;
                                            std::memcpy(&aux32, bp + 66 + 4 * ib, 4);
                                            s4 = aux32 >> 28;
                                        } else {
                                            s4 = ((uint32_t) bp[106 + (ib >> 1)] >> (4 * (ib & 1))) & 15u;
                                        }
                                        const uint32_t sc5 = 2u * s4 + 1u;
                                        const double db = dw_sb * (double) sc5;
                                        int64_t dot = 0;
                                        for (int j = 0; j < 32; ++j) {
                                            const int idx = bi * 256 + ib * 32 + j;
                                            const int64_t qk = (db != 0.0) ? std::llround((double) w_ggml[idx] / db) : 0;
                                            const double w_exact = db * (double) qk;
                                            if (std::fabs((double) w_ggml[idx] - w_exact) > 1e-6 * std::fabs(w_exact) + 1e-12) {
                                                throw std::runtime_error("IQ3_I8TC-v4 weight exact-grid mismatch vs ggml to_float");
                                            }
                                            const double xv = (double) aq[idx] * dx_64;
                                            dot += qk * (int64_t) aq[idx];
                                            ref_exact += w_exact * xv;
                                            ref_ggml += (double) w_ggml[idx] * xv;
                                            l1_exact += std::fabs(w_exact * xv);
                                        }
                                        st_acc += (int64_t) sc5 * dot;
                                    }
                                    if (std::llabs(st_acc) > 7811008LL) {
                                        throw std::runtime_error("IQ3_I8TC-v4 K=64 st_acc exceeded theoretical INT32 bound");
                                    }
                                    sb_sum += dw_sb * dx_64 * (double) st_acc;
                                }
                            }
                            if (l1_exact > 1e-12) {
                                const double denom = std::max(std::fabs(ref_exact), 1e-3 * l1_exact);
                                max_rel_sb = std::max(max_rel_sb, std::fabs(sb_sum - ref_exact) / denom);
                            }
                            return ref_ggml;
                        };

                        std::vector<float> gu_w((size_t) N), x_dec((size_t) FF), weight((size_t) FF);
                        double max_rel_gu_sb = 0.0, max_rel_d_sb = 0.0;
                        double gu_err2 = 0.0, gu_ref2 = 0.0;
                        double err2 = 0.0, ref2 = 0.0, got2 = 0.0, dot = 0.0, max_abs = 0.0;
                        for (size_t i = 0; i < slot.size(); i += 127) {
                            const size_t row = (size_t) slot[i];
                            const int tok = (int) (i / (size_t) K);
                            const int exp_id = ids[i];
                            const int8_t* xq_r = xq + (size_t) tok * (size_t) N;
                            const float* xsc_r = xsc + (size_t) tok * (size_t) (N / 64);
                            for (int f = 0; f < FF; f += 16) {
                                const uint8_t* wg_raw = host_blobs[(size_t) exp_id].data() + (size_t) f * geo.gu_row;
                                const uint8_t* wu_raw = host_blobs[(size_t) exp_id].data() + geo.up_off + (size_t) f * geo.gu_row;
                                ggml_get_type_traits(pr.gu)->to_float(wg_raw, gu_w.data(), N);
                                const double gv = check_iq3_sb_int32(pr.gu, wg_raw, gu_w.data(), N, xq_r, xsc_r, max_rel_gu_sb);
                                ggml_get_type_traits(pr.gu)->to_float(wu_raw, gu_w.data(), N);
                                const double uv = check_iq3_sb_int32(pr.gu, wu_raw, gu_w.data(), N, xq_r, xsc_r, max_rel_gu_sb);
                                const double h_ref_v = (gv / (1.0 + std::exp(-gv))) * uv;
                                const double h_gpu_v = (double) hq[row * (size_t) FF + (size_t) f] *
                                                       (double) hsc[row * (size_t) (FF / 64) + (size_t) (f / 64)];
                                const double hd = h_gpu_v - h_ref_v;
                                gu_err2 += hd * hd;
                                gu_ref2 += h_ref_v * h_ref_v;
                            }
                            for (int k = 0; k < FF; ++k) {
                                x_dec[(size_t) k] = (float) hq[row * (size_t) FF + (size_t) k] *
                                                    hsc[row * (size_t) (FF / 64) + (size_t) (k / 64)];
                            }
                            const int8_t* hq_r = hq + row * (size_t) FF;
                            const float* hsc_r = hsc + row * (size_t) (FF / 64);
                            for (int o = 0; o < N; ++o) {
                                const uint8_t* wd_raw = host_blobs[(size_t) exp_id].data() + geo.down_off + (size_t) o * geo.d_row;
                                ggml_get_type_traits(pr.d)->to_float(wd_raw, weight.data(), FF);
                                double ref_v = 0.0;
                                if ((o & 31) == 0) {
                                    ref_v = check_iq3_sb_int32(pr.d, wd_raw, weight.data(), FF, hq_r, hsc_r, max_rel_d_sb);
                                } else {
                                    for (int k = 0; k < FF; ++k) ref_v += (double) x_dec[(size_t) k] * (double) weight[(size_t) k];
                                }
                                const double got_v = (double) got_wide[row * (size_t) N + (size_t) o];
                                const double delta = got_v - ref_v;
                                err2 += delta * delta;
                                ref2 += ref_v * ref_v;
                                got2 += got_v * got_v;
                                dot += ref_v * got_v;
                                max_abs = std::max(max_abs, std::fabs(delta));
                            }
                        }
                        const double gu_h_rel = gu_ref2 > 0.0 ? std::sqrt(gu_err2 / gu_ref2) : std::sqrt(gu_err2);
                        const double rel = std::sqrt(err2 / ref2), cosine = dot / std::sqrt(ref2 * got2);
                        std::printf("  sb_int32_id(GU=%.3e, D=%.3e)  gu_H(Q8_64->Q8_64)=%.4e  down(Q8_64): max_abs %.6g rel_L2 %.6g cos %.10f\n",
                                    max_rel_gu_sb, max_rel_d_sb, gu_h_rel, max_abs, rel, cosine);
                        if (!(max_rel_gu_sb < 1e-11 && max_rel_d_sb < 1e-11)) {
                            throw std::runtime_error(std::string(pr.name) + ": IQ3_I8TC-v4 K=64 integer identity failed (>= 1e-11)");
                        }
                        if (!(gu_h_rel < 1.5e-2)) {
                            throw std::runtime_error(std::string(pr.name) + ": IQ3_I8TC-v4 GU Q8_64->Q8_64 H drift");
                        }
                        if (!(rel < 1e-5 && cosine > 0.999999)) {
                            throw std::runtime_error(std::string(pr.name) + ": IQ3_I8TC planar Q8_64 down differs from ggml reference");
                        }
                    }

                    // Full GU+SwiGLU+Down against independent CPU FP64/FP32 ggml reference.
                    const std::vector<float> ref = cpu_fp32_ref(pr, geo, host_blobs, x_fp16_ref, ids, slot, E, rows);
                    double num = 0.0, den = 0.0;
                    int nans = 0, zero_bad = 0;
                    for (int64_t i = 0; i < rows; ++i) {
                        const int tok = (int) (i / K);
                        const size_t r = (size_t) slot[(size_t) i];
                        for (int o = 0; o < N; ++o) {
                            const float gv = got_wide[r * (size_t) N + (size_t) o];
                            const float rv = ref[r * (size_t) N + (size_t) o];
                            if (!std::isfinite(gv) || !std::isfinite(rv)) { ++nans; continue; }
                            if (tok == zero_tok && gv != 0.0f) ++zero_bad;
                            const double diff = (double) gv - (double) rv;
                            num += diff * diff;
                            den += (double) rv * (double) rv;
                        }
                    }
                    const double rel_rms = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
                    std::printf("  [PASS] IQ3_I8TC(%s) %-18s %-7s T=%-4d rel_rms=%.4e nans=%d zero_bad=%d\n",
                                mode_v, pr.name, small_d ? "small-d" : "std-d", T, rel_rms, nans, zero_bad);
                    if (nans != 0 || zero_bad != 0 || den == 0.0 || rel_rms > 2.5e-2) {
                        throw std::runtime_error(std::string(pr.name) + " T=" + std::to_string(T) +
                                                 ": IQ3_I8TC parity fail (rel_rms=" + std::to_string(rel_rms) + ")");
                    }

                    // Batch vs WideBatch entry-point 0-ULP bitwise identity + xa cache invalidation at T=257.
                    if (!small_d && T == 257) {
                        const std::vector<float> got_batch = run_iq3_wide(true);
                        for (size_t i = 0; i < got_wide.size(); ++i) {
                            uint32_t a, b;
                            std::memcpy(&a, &got_wide[i], 4);
                            std::memcpy(&b, &got_batch[i], 4);
                            if (a != b) {
                                throw std::runtime_error(std::string(pr.name) + ": IQ3_I8TC Batch != WideBatch");
                            }
                        }
                        // Mutate x16 in place and verify xa cache invalidates properly via p1a_input / q4_f16a_set_tokens.
                        for (size_t i = 0; i < xh.size(); ++i) {
                            const float mv = -xf[i] * 0.625f + 0.25f;
                            xh[i] = ggml_fp32_to_fp16(mv);
                            x_fp16_ref[i] = ggml_fp16_to_fp32(xh[i]);
                        }
                        ck(cudaMemcpyAsync(x16_buf.p, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice, s), "iq3_i8tc x16 mut");
                        ck(cudaStreamSynchronize(s), "iq3_i8tc x16 mut sync");
                        const std::vector<float> got_mut = run_iq3_wide(false);
                        const std::vector<float> ref_mut = cpu_fp32_ref(pr, geo, host_blobs, x_fp16_ref, ids, slot, E, rows);
                        double mnum = 0.0, mden = 0.0;
                        bool any_diff = false;
                        for (size_t i = 0; i < ref_mut.size(); ++i) {
                            if (!std::isfinite(got_mut[i])) throw std::runtime_error("IQ3_I8TC mutated NaN");
                            const double d = (double) got_mut[i] - (double) ref_mut[i];
                            mnum += d * d;
                            mden += (double) ref_mut[i] * (double) ref_mut[i];
                            if (got_mut[i] != got_wide[i]) any_diff = true;
                        }
                        const double mrel = mden > 0.0 ? std::sqrt(mnum / mden) : std::sqrt(mnum);
                        if (!any_diff || mrel > 2.5e-2) {
                            throw std::runtime_error(std::string(pr.name) + ": IQ3_I8TC stale xa cache after x16 update");
                        }
                        // Verify omitted q4_f16a_set_tokens does NOT overwrite xa when g_q4_f16a_tokens == 0.
                        const size_t xa_bytes = fused::act_bytes(T, N);
                        constexpr uint8_t kSentinel = 0x5Au;
                        ck(cudaMemsetAsync(fb.xa.p, (int) kSentinel, xa_bytes, s), "iq3_i8tc sentinel xa");
                        ck(cudaMemsetAsync(fb.dm.p, 0, (size_t) rows * (size_t) N * 4, s), "iq3_i8tc zero dm no-tok");
                        fused::p1a_input(x16_buf.p, h_bytes);
                        for (int e0 = 0; e0 < E; e0 += fused::kMaxBatch) {
                            fused::Batch bt;
                            bt.e0 = e0;
                            bt.e1 = std::min(E, e0 + fused::kMaxBatch);
                            for (int e = bt.e0; e < bt.e1; ++e) bt.blob[e - bt.e0] = blob_ptrs[(size_t) e];
                            fused::experts_native(bt, ng, E, rows, fb.scratch.p, fb.xa.p, fb.src.as<int32_t>(), fb.ha.p, fb.dm.as<float>(), s);
                        }
                        fused::p1a_input(nullptr, 0);
                        ck(cudaStreamSynchronize(s), "iq3_i8tc no-tok sync");
                        std::vector<uint8_t> xa_after(xa_bytes);
                        ck(cudaMemcpy(xa_after.data(), fb.xa.p, xa_bytes, cudaMemcpyDeviceToHost), "iq3_i8tc d2h xa");
                        for (size_t i = 0; i < xa_bytes; ++i) {
                            if (xa_after[i] != kSentinel) {
                                throw std::runtime_error(std::string(pr.name) + ": IQ3_I8TC overwrote xa despite omitted q4_f16a_set_tokens");
                            }
                        }
                    }
                }
            }

            if (do_timing && !racecheck_smoke && (pr.gu == GGML_TYPE_IQ3_XXS && pr.d == GGML_TYPE_IQ3_XXS)) {
                const int T = 2048;
                const int E_bench = (int) strata::core::kCompiledGeometry.n_expert;
                const int64_t rows = (int64_t) T * K;
                std::vector<float> xf = make_x(T, rng, -1);
                std::vector<uint16_t> xh(xf.size());
                for (size_t i = 0; i < xf.size(); ++i) xh[i] = ggml_fp32_to_fp16(xf[i]);
                const std::vector<int32_t> ids = make_ids(T, E_bench, rng, 0, 0);
                size_t unit = type_size(pr.gu);
                while (unit % 16 != 0) unit += type_size(pr.gu);
                const size_t stride = (geo.bytes + unit - 1) / unit * unit;
                Dev blobs((size_t) E_bench * stride + 4096u);
                std::vector<uint8_t> b = make_blob(pr, geo, rng);
                for (int e = 0; e < E_bench; ++e) {
                    b[4 + (size_t) (e % 16)] ^= (uint8_t) e;
                    ck(cudaMemcpy(blobs.as<uint8_t>() + (size_t) e * stride, b.data(), geo.bytes, cudaMemcpyHostToDevice), "bench blob");
                }
                std::vector<const uint8_t*> bptrs((size_t) E_bench);
                for (int e = 0; e < E_bench; ++e) bptrs[(size_t) e] = blobs.as<uint8_t>() + (size_t) e * stride;
                FusedBufs fb(T, rows, E_bench);
                ck(cudaMemcpy(fb.ids.p, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice), "bench ids");
                Dev x16_buf(xh.size() * 2u);
                ck(cudaMemcpy(x16_buf.p, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice), "bench x16");
                ck(cudaDeviceSynchronize(), "bench upload");
                fused::group(fb.ids.as<int32_t>(), rows, K, E_bench, fb.scratch.p, fb.slot.as<int32_t>(), fb.src.as<int32_t>(), s);
                const size_t h16_bytes = (size_t) rows * (size_t) FF * 2u;
                Dev ha_buf(h16_bytes);
                cudaEvent_t ea, eb;
                ck(cudaEventCreate(&ea), "ea");
                ck(cudaEventCreate(&eb), "eb");
                auto bench_iq3 = [&]() -> float {
                    set_env_s("STRATA_QWEN4_PF_MOE_IQ3_I8TC", "1");
                    auto run_once = [&] {
                        fused::p1a_input(x16_buf.p, h16_bytes);
                        fused::q4_f16a_set_tokens(T);
                        for (int e0 = 0; e0 < E_bench; e0 += fused::kBatchRoom) {
                            fused::WideBatch wb;
                            wb.e0 = e0;
                            wb.e1 = std::min(E_bench, e0 + fused::kBatchRoom);
                            for (int e = wb.e0; e < wb.e1; ++e) wb.blob[e - wb.e0] = bptrs[(size_t) e];
                            fused::experts_native(wb, ng, E_bench, rows, fb.scratch.p, fb.xa.p, fb.src.as<int32_t>(), ha_buf.p, fb.dm.as<float>(), s);
                        }
                        fused::p1a_input(nullptr, 0);
                    };
                    run_once(); run_once();
                    ck(cudaStreamSynchronize(s), "bench warm");
                    std::vector<float> times;
                    for (int it = 0; it < 7; ++it) {
                        ck(cudaEventRecord(ea, s), "ea");
                        run_once();
                        ck(cudaEventRecord(eb, s), "eb");
                        ck(cudaEventSynchronize(eb), "eb");
                        float ms = 0.0f;
                        ck(cudaEventElapsedTime(&ms, ea, eb), "elapsed");
                        times.push_back(ms);
                    }
                    std::sort(times.begin(), times.end());
                    return times[times.size() / 2];
                };
                const float ms_imma = bench_iq3();
                const char* grp_e = std::getenv("STRATA_QWEN4_PF_MOE_GROUPED");
                if (fused::native_wide() && grp_e != nullptr && grp_e[0] == '1') {
                    auto bench_f16a = [&](const char* fast_v, const char* async_v) -> float {
                        set_env_s("STRATA_QWEN4_PF_MOE_IQ3_I8TC", "0");
                        set_env_s("STRATA_QWEN4_PF_F16A_OPT", "1");
                        set_env_s("STRATA_QWEN4_PF_F16A_FAST", fast_v);
                        set_env_s("STRATA_QWEN4_PF_MOE_ASYNC_PIPE", async_v);
                        auto run_once = [&] {
                            fused::p1a_input(x16_buf.p, h16_bytes);
                            if (async_v[0] == '1') fused::q4_f16a_set_tokens(T);
                            for (int e0 = 0; e0 < E_bench; e0 += fused::kBatchRoom) {
                                fused::WideBatch wb;
                                wb.e0 = e0;
                                wb.e1 = std::min(E_bench, e0 + fused::kBatchRoom);
                                for (int e = wb.e0; e < wb.e1; ++e) wb.blob[e - wb.e0] = bptrs[(size_t) e];
                                fused::experts_native(wb, ng, E_bench, rows, fb.scratch.p, fb.xa.p, fb.src.as<int32_t>(), ha_buf.p, fb.dm.as<float>(), s);
                            }
                            fused::p1a_input(nullptr, 0);
                        };
                        run_once(); run_once();
                        ck(cudaStreamSynchronize(s), "bench warm");
                        std::vector<float> times;
                        for (int it = 0; it < 7; ++it) {
                            ck(cudaEventRecord(ea, s), "ea");
                            run_once();
                            ck(cudaEventRecord(eb, s), "eb");
                            ck(cudaEventSynchronize(eb), "eb");
                            float ms = 0.0f;
                            ck(cudaEventElapsedTime(&ms, ea, eb), "elapsed");
                            times.push_back(ms);
                        }
                        std::sort(times.begin(), times.end());
                        return times[times.size() / 2];
                    };
                    const float ms_hmma = bench_f16a("0", "0");
                    const float ms_e4m3 = bench_f16a("2", "1");
                    std::printf("  [BENCH] %-18s T=%dx8: HMMA=%.3f ms | E4M3_ASYNC=%.3f ms | IQ3_I8TC(IMMA.16832)=%.3f ms (%.2fx vs HMMA, %.2fx vs E4M3)\n",
                                pr.name, T, ms_hmma, ms_e4m3, ms_imma, ms_hmma / ms_imma, ms_e4m3 / ms_imma);
                } else {
                    std::printf("  [BENCH] %-18s T=%dx8: IQ3_I8TC(IMMA.16832)=%.3f ms\n", pr.name, T, ms_imma);
                }
                ck(cudaEventDestroy(ea), "da");
                ck(cudaEventDestroy(eb), "db");
            }
        }
        set_env_s("STRATA_QWEN4_PF_MOE_IQ3_I8TC", "0");
    }
}

// Comprehensive parity + odd-tail + 60x-crest + small-scale + cache-invalidation + micro-benchmark check for
// unified sm_80+ NT=256 (2 CTAs/SM) TR=128 WR=64 Q8_256_BFP INT8 TC MoE prefill kernel (STRATA_QWEN4_PF_IQ_INT8_2CTA=1|2).
void iq_int8_2cta_part(bool do_timing, const char* only, bool racecheck_smoke, cudaStream_t s) {
    if constexpr ((FF % 256) != 0) {
        std::printf("  [SKIP] --iq-int8-2cta requires FF %% 256 == 0 (kKqDownGeo)\n");
        return;
    } else {
        auto set_env_s = [](const char* k, const char* v) {
#ifdef _WIN32
            _putenv_s(k, v);
#else
            setenv(k, v, 1);
#endif
        };
        auto fill_iq_scaled = [](uint8_t* m, ggml_type t, int64_t rows, int64_t cols, std::mt19937& rng, float lo, float hi) {
            const size_t bs = type_size(t), nb = (size_t) rows * (size_t) (cols / blck_size(t));
            std::uniform_int_distribution<int> byte(0, 255);
            std::uniform_real_distribution<float> sc(lo, hi);
            for (size_t i = 0; i < nb * bs; ++i) m[i] = (uint8_t) byte(rng);
            for (size_t b = 0; b < nb; ++b) {
                const ggml_fp16_t h = ggml_fp32_to_fp16(sc(rng));
                if (t == GGML_TYPE_IQ1_M) {
                    uint8_t* bp = m + b * bs;
                    for (int k = 0; k < 4; ++k) {
                        uint16_t sv = 0;
                        std::memcpy(&sv, bp + 48 + 2 * k, 2);
                        sv = (uint16_t) ((sv & 0x0FFFu) | ((((uint16_t) h >> (4 * k)) & 0x000Fu) << 12));
                        std::memcpy(bp + 48 + 2 * k, &sv, 2);
                    }
                } else {
                    std::memcpy(m + b * bs, &h, 2);
                }
            }
        };
        auto cpu_fp32_ref = [](const Pair& pr, const Geo& geo, const std::vector<std::vector<uint8_t>>& host_blobs,
                               const std::vector<float>& xf_in, const std::vector<int32_t>& ids,
                               const std::vector<int32_t>& slot, int E, int64_t rows, int64_t row_step = 1) -> std::vector<float> {
            std::vector<int> cnt((size_t) E, 0);
            for (int64_t i = 0; i < rows; i += row_step) ++cnt[(size_t) ids[(size_t) i]];
            std::vector<float> ref((size_t) rows * (size_t) N, 0.0f);
            const int nth = std::max(1, std::min(16, (int) std::thread::hardware_concurrency()));
            std::vector<std::thread> th;
            for (int w = 0; w < nth; ++w) {
                th.emplace_back([&, w] {
                    std::vector<float> gu, dn, h((size_t) FF);
                    for (int e = w; e < E; e += nth) {
                        if (cnt[(size_t) e] == 0) continue;
                        dequant(pr, geo, host_blobs[(size_t) e], gu, dn);
                        for (int64_t i = 0; i < rows; i += row_step) {
                            if (ids[(size_t) i] != e) continue;
                            const float* xr = xf_in.data() + (size_t) (i / K) * (size_t) N;
                            for (int f = 0; f < FF; ++f) {
                                double gt = 0.0, up = 0.0;
                                const float* wg = gu.data() + (size_t) f * (size_t) N;
                                const float* wu = gu.data() + (size_t) (FF + f) * (size_t) N;
                                for (int k = 0; k < N; ++k) {
                                    gt += (double) wg[k] * (double) xr[k];
                                    up += (double) wu[k] * (double) xr[k];
                                }
                                h[(size_t) f] = (float) ((gt / (1.0 + std::exp(-gt))) * up);
                            }
                            float* dst = ref.data() + (size_t) slot[(size_t) i] * (size_t) N;
                            for (int o = 0; o < N; ++o) {
                                double a = 0.0;
                                const float* wd = dn.data() + (size_t) o * (size_t) FF;
                                for (int k = 0; k < FF; ++k) a += (double) wd[k] * (double) h[(size_t) k];
                                dst[o] = (float) a;
                            }
                        }
                    }
                });
            }
            for (auto& t : th) t.join();
            return ref;
        };

        const Pair iq2c_pairs[] = {
            {GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_XXS, "IQ3_XXS / IQ3_XXS"},
            {GGML_TYPE_IQ3_S,   GGML_TYPE_IQ3_S,   "IQ3_S / IQ3_S"},
            {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XXS, "IQ2_XXS / IQ2_XXS"},
            {GGML_TYPE_IQ2_XS,  GGML_TYPE_IQ2_XS,  "IQ2_XS / IQ2_XS"},
            {GGML_TYPE_IQ2_S,   GGML_TYPE_IQ2_S,   "IQ2_S / IQ2_S"},
            {GGML_TYPE_IQ2_S,   GGML_TYPE_IQ3_XXS, "IQ2_S / IQ3_XXS"},
            {GGML_TYPE_IQ1_M,   GGML_TYPE_IQ3_XXS, "IQ1_M / IQ3_XXS"},
            {GGML_TYPE_IQ1_M,   GGML_TYPE_IQ2_S,   "IQ1_M / IQ2_S"},
        };
        const int E = 64;
        set_env_s("STRATA_QWEN4_PF_F16A_OPT", "0");
        set_env_s("STRATA_QWEN4_PF_F16A_FAST", "0");
        set_env_s("STRATA_QWEN4_PF_MOE_ASYNC_PIPE", "0");
        set_env_s("STRATA_QWEN4_PF_MOE_IQ3_I8TC", "0");
        set_env_s("STRATA_QWEN4_PF_MOE_IQ1M_FUSED", "0");
        set_env_s("STRATA_QWEN4_DECODE_MOE_FUSED_IQ", "0");

        for (const Pair& pr : iq2c_pairs) {
            if (only && std::string(pr.name).find(only) == std::string::npos) continue;
            if (racecheck_smoke && !only &&
                !(pr.gu == GGML_TYPE_IQ3_XXS || pr.gu == GGML_TYPE_IQ2_S || (pr.gu == GGML_TYPE_IQ1_M && pr.d == GGML_TYPE_IQ3_XXS))) continue;
            set_env_s("STRATA_QWEN4_PF_IQ_INT8_2CTA", "1");
            if (!fused::native_supported((int) pr.gu, (int) pr.d)) {
                set_env_s("STRATA_QWEN4_PF_IQ_INT8_2CTA", "0");
                throw std::runtime_error(std::string(pr.name) + ": STRATA_QWEN4_PF_IQ_INT8_2CTA=1 not supported on this device");
            }
            const Geo geo(pr);
            const fused::NativeGeom ng = geo.native(pr);
            std::mt19937 rng(20261221u ^ ((unsigned) pr.gu << 6) ^ ((unsigned) pr.d << 1));

            // Regime 0: standard scale; Regime 1: 60x-crest realistic MoE activations + realistic small-d (5e-4..2e-3).
            const int n_regimes = racecheck_smoke ? 1 : 2;
            for (int regime = 0; regime < n_regimes; ++regime) {
                const bool crest_small_d = (regime == 1);
                std::vector<std::vector<uint8_t>> host_blobs((size_t) E);
                std::vector<std::unique_ptr<Dev>> dev_blobs;
                std::vector<const uint8_t*> blob_ptrs((size_t) E);
                for (int e = 0; e < E; ++e) {
                    host_blobs[(size_t) e].resize(geo.bytes);
                    const float gu_lo = crest_small_d ? 5e-4f : (pr.gu == GGML_TYPE_IQ3_S ? 4e-4f : 8e-4f);
                    const float gu_hi = crest_small_d ? 2e-3f : (6.0f * gu_lo);
                    const float d_lo = crest_small_d ? 5e-4f : (pr.d == GGML_TYPE_IQ3_S ? 4e-4f : 8e-4f);
                    const float d_hi = crest_small_d ? 2e-3f : (6.0f * d_lo);
                    fill_iq_scaled(host_blobs[(size_t) e].data(), pr.gu, 2 * FF, N, rng, gu_lo, gu_hi);
                    fill_iq_scaled(host_blobs[(size_t) e].data() + geo.down_off, pr.d, N, FF, rng, d_lo, d_hi);
                    dev_blobs.push_back(std::make_unique<Dev>(geo.bytes + 64u));
                    uint8_t* dst = dev_blobs.back()->as<uint8_t>() + 2u * (size_t) (e & 1);
                    ck(cudaMemcpy(dst, host_blobs[(size_t) e].data(), geo.bytes, cudaMemcpyHostToDevice), "iq2c blob");
                    blob_ptrs[(size_t) e] = dst;
                }

                std::vector<int> case_ts;
                if (racecheck_smoke) {
                    case_ts = {97};
                } else if (crest_small_d) {
                    case_ts = {257};
                } else if (pr.gu == GGML_TYPE_IQ3_XXS && pr.d == GGML_TYPE_IQ3_XXS) {
                    case_ts = {17, 65, 257, 2048};
                } else {
                    case_ts = {17, 65, 257};
                }

                for (int T : case_ts) {
                    const char* mode_v = (T < 64) ? "2" : "1";
                    set_env_s("STRATA_QWEN4_PF_IQ_INT8_2CTA", mode_v);
                    const int zero_tok = (T > 5) ? 5 : 0;
                    const int64_t rows = (int64_t) T * K;
                    std::vector<float> xf = make_x(T, rng, zero_tok);
                    if (crest_small_d) {
                        // Realistic post-RMSNorm MoE activation with exact 60x outlier crest (max/rms ~ 60x, |H| within FP16).
                        std::normal_distribution<float> nd_c(0.0f, 0.15f);
                        for (size_t i = 0; i < xf.size(); ++i) xf[i] = nd_c(rng);
                        const int outlier_cols[4] = {17, 301, 1023, 1800};
                        for (int t = 0; t < T; ++t) {
                            if (t == zero_tok) {
                                std::fill(xf.begin() + (size_t) t * (size_t) N, xf.begin() + (size_t) (t + 1) * (size_t) N, 0.0f);
                                continue;
                            }
                            for (int c : outlier_cols) {
                                if (c < N) xf[(size_t) t * (size_t) N + (size_t) c] = ((t + c) & 1 ? 9.0f : -9.0f);
                            }
                        }
                    }
                    std::vector<uint16_t> xh(xf.size());
                    std::vector<float> x_fp16_ref(xf.size());
                    for (size_t i = 0; i < xf.size(); ++i) {
                        xh[i] = ggml_fp32_to_fp16(xf[i]);
                        x_fp16_ref[i] = ggml_fp16_to_fp32(xh[i]);
                    }
                    const std::vector<int32_t> ids = make_ids(T, E, rng, 2, 4);
                    FusedBufs fb(T, rows, E);
                    ck(cudaMemcpy(fb.ids.p, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice), "iq2c ids");
                    Dev x16_buf(xh.size() * 2u);
                    ck(cudaMemcpy(x16_buf.p, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice), "iq2c x16");
                    const size_t h16_bytes = (size_t) rows * (size_t) FF * sizeof(uint16_t);
                    Dev h16_buf(h16_bytes);
                    ck(cudaDeviceSynchronize(), "iq2c uploads");
                    fused::group(fb.ids.as<int32_t>(), rows, K, E, fb.scratch.p, fb.slot.as<int32_t>(), fb.src.as<int32_t>(), s);

                    auto run_iq2c = [&](bool use_batch_api) -> std::vector<float> {
                        ck(cudaMemsetAsync(fb.dm.p, 0xff, (size_t) rows * (size_t) N * 4, s), "iq2c sentinel dm");
                        fused::p1a_input(x16_buf.p, h16_bytes);
                        fused::q4_f16a_set_tokens(T);
                        if (use_batch_api) {
                            for (int e0 = 0; e0 < E; e0 += fused::kMaxBatch) {
                                fused::Batch bt;
                                bt.e0 = e0;
                                bt.e1 = std::min(E, e0 + fused::kMaxBatch);
                                for (int e = bt.e0; e < bt.e1; ++e) bt.blob[e - bt.e0] = blob_ptrs[(size_t) e];
                                fused::experts_native(bt, ng, E, rows, fb.scratch.p, fb.xa.p, fb.src.as<int32_t>(), h16_buf.p, fb.dm.as<float>(), s);
                            }
                        } else {
                            for (int e0 = 0; e0 < E; e0 += fused::kBatchRoom) {
                                fused::WideBatch wb;
                                wb.e0 = e0;
                                wb.e1 = std::min(E, e0 + fused::kBatchRoom);
                                for (int e = wb.e0; e < wb.e1; ++e) wb.blob[e - wb.e0] = blob_ptrs[(size_t) e];
                                fused::experts_native(wb, ng, E, rows, fb.scratch.p, fb.xa.p, fb.src.as<int32_t>(), h16_buf.p, fb.dm.as<float>(), s);
                            }
                        }
                        fused::p1a_input(nullptr, 0);
                        ck(cudaStreamSynchronize(s), "iq2c sync");
                        std::vector<float> out((size_t) rows * (size_t) N);
                        ck(cudaMemcpy(out.data(), fb.dm.p, out.size() * 4, cudaMemcpyDeviceToHost), "iq2c d2h");
                        return out;
                    };

                    if (!fused::q4_f16a_will_use_async(ng.gu_type, ng.d_type, rows, h16_bytes, x16_buf.p, fb.xa.p)) {
                        throw std::runtime_error(std::string(pr.name) + ": q4_f16a_will_use_async returned false for IQ_INT8_2CTA");
                    }
                    const std::vector<float> got_wide = run_iq2c(false);
                    const std::vector<int32_t> slot = download_i(fb.slot, (size_t) rows);

                    // Exact Q8_64 planar activation & fused GU->Q8_64 H check + Down alone parity (< 1e-5 rel_L2).
                    if (!racecheck_smoke && T <= 257) {
                        const size_t xq_bytes = (size_t) T * (size_t) N;
                        const size_t xsc_cnt = (size_t) T * (size_t) (N / 64);
                        std::vector<uint8_t> xa_buf(xq_bytes + xsc_cnt * sizeof(float));
                        ck(cudaMemcpy(xa_buf.data(), fb.xa.p, xa_buf.size(), cudaMemcpyDeviceToHost), "iq2c download xa");
                        const int8_t* xq = reinterpret_cast<const int8_t*>(xa_buf.data());
                        const float* xsc = reinterpret_cast<const float*>(xa_buf.data() + xq_bytes);

                        for (int k = 0; k < N; ++k) {
                            if (xq[(size_t) zero_tok * (size_t) N + (size_t) k] != 0) {
                                throw std::runtime_error(std::string(pr.name) + ": IQ_INT8_2CTA zero_tok nonzero xa q8");
                            }
                        }
                        for (int b64 = 0; b64 < N / 64; ++b64) {
                            if (xsc[(size_t) zero_tok * (size_t) (N / 64) + (size_t) b64] != 0.0f) {
                                throw std::runtime_error(std::string(pr.name) + ": IQ_INT8_2CTA zero_tok nonzero xa sc");
                            }
                        }

                        const size_t hq_bytes = (size_t) rows * (size_t) FF;
                        const size_t hsc_cnt = (size_t) rows * (size_t) (FF / 64);
                        std::vector<uint8_t> h_buf(hq_bytes + hsc_cnt * sizeof(float));
                        ck(cudaMemcpy(h_buf.data(), h16_buf.p, h_buf.size(), cudaMemcpyDeviceToHost), "iq2c download H");
                        const int8_t* hq = reinterpret_cast<const int8_t*>(h_buf.data());
                        const float* hsc = reinterpret_cast<const float*>(h_buf.data() + hq_bytes);

                        std::vector<float> x_dec((size_t) FF), weight((size_t) FF);
                        double err2 = 0.0, ref2 = 0.0, got2 = 0.0, dot = 0.0, max_abs = 0.0;
                        for (size_t i = 0; i < slot.size(); i += 127) {
                            const size_t row = (size_t) slot[i];
                            const int exp_id = ids[i];
                            const int8_t* hq_r = hq + row * (size_t) FF;
                            const float* hsc_r = hsc + row * (size_t) (FF / 64);
                            for (int k = 0; k < FF; ++k) {
                                x_dec[(size_t) k] = (float) hq_r[k] * hsc_r[k / 64];
                            }
                            for (int o = 0; o < N; ++o) {
                                const uint8_t* wd_raw = host_blobs[(size_t) exp_id].data() + geo.down_off + (size_t) o * geo.d_row;
                                ggml_get_type_traits(pr.d)->to_float(wd_raw, weight.data(), FF);
                                double ref_v = 0.0;
                                for (int k = 0; k < FF; ++k) ref_v += (double) x_dec[(size_t) k] * (double) weight[(size_t) k];
                                const double got_v = (double) got_wide[row * (size_t) N + (size_t) o];
                                const double delta = got_v - ref_v;
                                err2 += delta * delta;
                                ref2 += ref_v * ref_v;
                                got2 += got_v * got_v;
                                dot += ref_v * got_v;
                                max_abs = std::max(max_abs, std::fabs(delta));
                            }
                        }
                        const double rel = ref2 > 0.0 ? std::sqrt(err2 / ref2) : std::sqrt(err2);
                        const double cosine = (ref2 > 0.0 && got2 > 0.0) ? (dot / std::sqrt(ref2 * got2)) : 1.0;
                        if (T == 257) {
                            std::printf("  down(Q8_64): max_abs=%.4g rel_L2=%.4g cos=%.10f\n", max_abs, rel, cosine);
                        }
                        if (!(rel < 1e-5 && cosine > 0.999999)) {
                            throw std::runtime_error(std::string(pr.name) + ": IQ_INT8_2CTA Q8_64 down differs from ggml reference (rel=" + std::to_string(rel) + ")");
                        }
                    }

                    // Full GU+SwiGLU+Down against independent CPU FP64/FP32 ggml reference (sampled stride=17 at T=2048).
                    const int64_t ref_step = (T >= 1024) ? 17 : 1;
                    const std::vector<float> ref = cpu_fp32_ref(pr, geo, host_blobs, x_fp16_ref, ids, slot, E, rows, ref_step);
                    double num = 0.0, den = 0.0;
                    int nans = 0, zero_bad = 0;
                    for (int64_t i = 0; i < rows; i += ref_step) {
                        const int tok = (int) (i / K);
                        const size_t r = (size_t) slot[(size_t) i];
                        for (int o = 0; o < N; ++o) {
                            const float gv = got_wide[r * (size_t) N + (size_t) o];
                            const float rv = ref[r * (size_t) N + (size_t) o];
                            if (!std::isfinite(gv) || !std::isfinite(rv)) { ++nans; continue; }
                            if (tok == zero_tok && gv != 0.0f) ++zero_bad;
                            const double diff = (double) gv - (double) rv;
                            num += diff * diff;
                            den += (double) rv * (double) rv;
                        }
                    }
                    const double rel_rms = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
                    std::printf("  [PASS] IQ_INT8_2CTA(%s) %-18s %-12s T=%-4d rel_rms=%.4e nans=%d zero_bad=%d\n",
                                mode_v, pr.name, crest_small_d ? "60x+small-d" : "std-d", T, rel_rms, nans, zero_bad);
                    const double rel_lim = crest_small_d ? 3.5e-2 : 2.5e-2;
                    if (nans != 0 || zero_bad != 0 || den == 0.0 || rel_rms > rel_lim) {
                        throw std::runtime_error(std::string(pr.name) + " T=" + std::to_string(T) +
                                                 ": IQ_INT8_2CTA parity fail (rel_rms=" + std::to_string(rel_rms) + ")");
                    }

                    // Batch vs WideBatch 0-ULP bitwise identity + xa cache invalidation at T=257.
                    if (!crest_small_d && T == 257) {
                        const std::vector<float> got_batch = run_iq2c(true);
                        for (size_t i = 0; i < got_wide.size(); ++i) {
                            uint32_t a, bv;
                            std::memcpy(&a, &got_wide[i], 4);
                            std::memcpy(&bv, &got_batch[i], 4);
                            if (a != bv) {
                                throw std::runtime_error(std::string(pr.name) + ": IQ_INT8_2CTA Batch != WideBatch");
                            }
                        }
                        for (size_t i = 0; i < xh.size(); ++i) {
                            const float mv = -xf[i] * 0.625f + 0.25f;
                            xh[i] = ggml_fp32_to_fp16(mv);
                            x_fp16_ref[i] = ggml_fp16_to_fp32(xh[i]);
                        }
                        ck(cudaMemcpyAsync(x16_buf.p, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice, s), "iq2c x16 mut");
                        ck(cudaStreamSynchronize(s), "iq2c x16 mut sync");
                        const std::vector<float> got_mut = run_iq2c(false);
                        const std::vector<float> ref_mut = cpu_fp32_ref(pr, geo, host_blobs, x_fp16_ref, ids, slot, E, rows);
                        double mnum = 0.0, mden = 0.0;
                        bool any_diff = false;
                        for (size_t i = 0; i < ref_mut.size(); ++i) {
                            if (!std::isfinite(got_mut[i])) throw std::runtime_error("IQ_INT8_2CTA mutated NaN");
                            const double d = (double) got_mut[i] - (double) ref_mut[i];
                            mnum += d * d;
                            mden += (double) ref_mut[i] * (double) ref_mut[i];
                            if (got_mut[i] != got_wide[i]) any_diff = true;
                        }
                        const double mrel = mden > 0.0 ? std::sqrt(mnum / mden) : std::sqrt(mnum);
                        if (!any_diff || mrel > 2.5e-2) {
                            throw std::runtime_error(std::string(pr.name) + ": IQ_INT8_2CTA stale xa cache after x16 update");
                        }
                    }
                }
            }

            // Built-in micro-benchmark at T=2048x8 comparing IQ_INT8_2CTA directly against E4M3_ASYNC / IQ3_I8TC / HMMA.
            if (do_timing && !racecheck_smoke &&
                ((pr.gu == GGML_TYPE_IQ3_XXS && pr.d == GGML_TYPE_IQ3_XXS) ||
                 (pr.gu == GGML_TYPE_IQ3_S && pr.d == GGML_TYPE_IQ3_S) ||
                 (pr.gu == GGML_TYPE_IQ2_S && pr.d == GGML_TYPE_IQ3_XXS) ||
                 (pr.gu == GGML_TYPE_IQ1_M && pr.d == GGML_TYPE_IQ3_XXS))) {
                const int T = 2048;
                const int E_bench = (int) strata::core::kCompiledGeometry.n_expert;
                const int64_t rows = (int64_t) T * K;
                std::vector<float> xf = make_x(T, rng, -1);
                std::vector<uint16_t> xh(xf.size());
                for (size_t i = 0; i < xf.size(); ++i) xh[i] = ggml_fp32_to_fp16(xf[i]);
                const std::vector<int32_t> ids = make_ids(T, E_bench, rng, 0, 0);
                size_t unit = type_size(pr.gu);
                while (unit % 16 != 0) unit += type_size(pr.gu);
                const size_t stride = (geo.bytes + unit - 1) / unit * unit;
                Dev blobs((size_t) E_bench * stride + 4096u);
                std::vector<uint8_t> b(geo.bytes);
                fill_iq_scaled(b.data(), pr.gu, 2 * FF, N, rng, 5e-4f, 2e-3f);
                fill_iq_scaled(b.data() + geo.down_off, pr.d, N, FF, rng, 5e-4f, 2e-3f);
                for (int e = 0; e < E_bench; ++e) {
                    b[4 + (size_t) (e % 16)] ^= (uint8_t) e;
                    ck(cudaMemcpy(blobs.as<uint8_t>() + (size_t) e * stride, b.data(), geo.bytes, cudaMemcpyHostToDevice), "bench blob");
                }
                std::vector<const uint8_t*> bptrs((size_t) E_bench);
                for (int e = 0; e < E_bench; ++e) bptrs[(size_t) e] = blobs.as<uint8_t>() + (size_t) e * stride;
                FusedBufs fb(T, rows, E_bench);
                ck(cudaMemcpy(fb.ids.p, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice), "bench ids");
                Dev x16_buf(xh.size() * 2u);
                ck(cudaMemcpy(x16_buf.p, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice), "bench x16");
                ck(cudaDeviceSynchronize(), "bench upload");
                fused::group(fb.ids.as<int32_t>(), rows, K, E_bench, fb.scratch.p, fb.slot.as<int32_t>(), fb.src.as<int32_t>(), s);
                const size_t h16_bytes = (size_t) rows * (size_t) FF * 2u;
                Dev ha_buf(h16_bytes);
                cudaEvent_t ea, eb;
                ck(cudaEventCreate(&ea), "ea");
                ck(cudaEventCreate(&eb), "eb");

                auto time_mode = [&](auto configure, bool set_tok) -> float {
                    configure();
                    auto run_once = [&] {
                        fused::p1a_input(x16_buf.p, h16_bytes);
                        if (set_tok) fused::q4_f16a_set_tokens(T);
                        for (int e0 = 0; e0 < E_bench; e0 += fused::kBatchRoom) {
                            fused::WideBatch wb;
                            wb.e0 = e0;
                            wb.e1 = std::min(E_bench, e0 + fused::kBatchRoom);
                            for (int e = wb.e0; e < wb.e1; ++e) wb.blob[e - wb.e0] = bptrs[(size_t) e];
                            fused::experts_native(wb, ng, E_bench, rows, fb.scratch.p, fb.xa.p, fb.src.as<int32_t>(), ha_buf.p, fb.dm.as<float>(), s);
                        }
                        fused::p1a_input(nullptr, 0);
                    };
                    run_once(); run_once();
                    ck(cudaStreamSynchronize(s), "bench warm");
                    std::vector<float> times;
                    for (int it = 0; it < 7; ++it) {
                        ck(cudaEventRecord(ea, s), "ea");
                        run_once();
                        ck(cudaEventRecord(eb, s), "eb");
                        ck(cudaEventSynchronize(eb), "eb");
                        float ms = 0.0f;
                        ck(cudaEventElapsedTime(&ms, ea, eb), "elapsed");
                        times.push_back(ms);
                    }
                    std::sort(times.begin(), times.end());
                    return times[times.size() / 2];
                };

                const float ms_2cta = time_mode([&] {
                    set_env_s("STRATA_QWEN4_PF_IQ_INT8_2CTA", "1");
                    set_env_s("STRATA_QWEN4_PF_MOE_IQ3_I8TC", "0");
                    set_env_s("STRATA_QWEN4_PF_MOE_IQ1M_FUSED", "0");
                    set_env_s("STRATA_QWEN4_PF_F16A_OPT", "0");
                    set_env_s("STRATA_QWEN4_PF_F16A_FAST", "0");
                    set_env_s("STRATA_QWEN4_PF_MOE_ASYNC_PIPE", "0");
                }, true);

                float ms_iq3v4 = 0.0f;
                if ((pr.gu == GGML_TYPE_IQ3_XXS || pr.gu == GGML_TYPE_IQ3_S) &&
                    (pr.d == GGML_TYPE_IQ3_XXS || pr.d == GGML_TYPE_IQ3_S)) {
                    ms_iq3v4 = time_mode([&] {
                        set_env_s("STRATA_QWEN4_PF_IQ_INT8_2CTA", "0");
                        set_env_s("STRATA_QWEN4_PF_MOE_IQ3_I8TC", "1");
                    }, true);
                }

                int cc_maj = 0, cc_min = 0;
                (void) cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, 0);
                (void) cudaDeviceGetAttribute(&cc_min, cudaDevAttrComputeCapabilityMinor, 0);
                const bool is_sm89 = (cc_maj * 10 + cc_min) >= 89;
                const char* grp_e = std::getenv("STRATA_QWEN4_PF_MOE_GROUPED");
                const bool grp_on = fused::native_wide() && grp_e != nullptr && grp_e[0] == '1';
                float ms_e4m3 = 0.0f, ms_hmma = 0.0f;
                if (pr.gu == GGML_TYPE_IQ1_M && is_sm89) {
                    ms_e4m3 = time_mode([&] {
                        set_env_s("STRATA_QWEN4_PF_IQ_INT8_2CTA", "0");
                        set_env_s("STRATA_QWEN4_PF_MOE_IQ3_I8TC", "0");
                        set_env_s("STRATA_QWEN4_PF_MOE_IQ1M_FUSED", "1");
                    }, true);
                } else if (pr.gu != GGML_TYPE_IQ1_M && grp_on) {
                    ms_hmma = time_mode([&] {
                        set_env_s("STRATA_QWEN4_PF_IQ_INT8_2CTA", "0");
                        set_env_s("STRATA_QWEN4_PF_MOE_IQ3_I8TC", "0");
                        set_env_s("STRATA_QWEN4_PF_F16A_OPT", "1");
                        set_env_s("STRATA_QWEN4_PF_F16A_FAST", "0");
                        set_env_s("STRATA_QWEN4_PF_MOE_ASYNC_PIPE", "0");
                    }, false);
                    if (is_sm89) {
                        ms_e4m3 = time_mode([&] {
                            set_env_s("STRATA_QWEN4_PF_IQ_INT8_2CTA", "0");
                            set_env_s("STRATA_QWEN4_PF_MOE_IQ3_I8TC", "0");
                            set_env_s("STRATA_QWEN4_PF_F16A_OPT", "1");
                            set_env_s("STRATA_QWEN4_PF_F16A_FAST", "2");
                            set_env_s("STRATA_QWEN4_PF_MOE_ASYNC_PIPE", "1");
                        }, true);
                    }
                }
                std::printf("  [BENCH] %-18s T=%dx8: IQ_INT8_2CTA=%.3f ms", pr.name, T, ms_2cta);
                if (ms_e4m3 > 0.0f) std::printf(" | E4M3_ASYNC=%.3f ms (%.2fx)", ms_e4m3, ms_e4m3 / ms_2cta);
                if (ms_iq3v4 > 0.0f) std::printf(" | IQ3_I8TC-v4=%.3f ms (%.2fx)", ms_iq3v4, ms_iq3v4 / ms_2cta);
                if (ms_hmma > 0.0f) std::printf(" | HMMA=%.3f ms (%.2fx)", ms_hmma, ms_hmma / ms_2cta);
                std::printf("\n");
                ck(cudaEventDestroy(ea), "da");
                ck(cudaEventDestroy(eb), "db");
            }
        }
        set_env_s("STRATA_QWEN4_PF_IQ_INT8_2CTA", "0");
        set_env_s("STRATA_QWEN4_PF_MOE_IQ3_I8TC", "0");
        set_env_s("STRATA_QWEN4_PF_MOE_IQ1M_FUSED", "0");
    }
}

// Comprehensive parity + odd-tail + 60x-crest activation/weight + cache-invalidation + micro-benchmark check for
// Ada sm_89+ 660.6 TFLOPS FP16-accum E4M3 async IQ MoE prefill kernel (STRATA_QWEN4_PF_E4M3_FP16ACC=1|2).
// Returns 0 on pass, 77 on sm < 89 (after verifying clean decline on Ampere sm_86).
int e4m3_fp16acc_part(bool do_timing, const char* only, bool racecheck_smoke, cudaStream_t s) {
    if constexpr ((FF % 256) != 0) {
        std::printf("  [SKIP] --e4m3-fp16acc requires FF %% 256 == 0 (kKqDownGeo)\n");
        return 77;
    } else {
        auto set_env_s = [](const char* k, const char* v) {
#ifdef _WIN32
            _putenv_s(k, v);
#else
            setenv(k, v, 1);
#endif
        };
        int cc_maj = 0, cc_min = 0;
        (void) cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, 0);
        (void) cudaDeviceGetAttribute(&cc_min, cudaDevAttrComputeCapabilityMinor, 0);
        const bool is_sm89 = (cc_maj * 10 + cc_min) >= 89;
        set_env_s("STRATA_QWEN4_PF_F16A_OPT", "0");
        set_env_s("STRATA_QWEN4_PF_F16A_FAST", "0");
        set_env_s("STRATA_QWEN4_PF_MOE_ASYNC_PIPE", "0");
        set_env_s("STRATA_QWEN4_PF_MOE_IQ3_I8TC", "0");
        set_env_s("STRATA_QWEN4_PF_IQ_INT8_2CTA", "0");
        set_env_s("STRATA_QWEN4_PF_MOE_IQ1M_FUSED", "0");
        set_env_s("STRATA_QWEN4_DECODE_MOE_FUSED_IQ", "0");
        if (!is_sm89) {
            set_env_s("STRATA_QWEN4_PF_E4M3_FP16ACC", "1");
            if (fused::native_supported((int) GGML_TYPE_IQ1_M, (int) GGML_TYPE_IQ3_XXS)) {
                set_env_s("STRATA_QWEN4_PF_E4M3_FP16ACC", "0");
                throw std::runtime_error("STRATA_QWEN4_PF_E4M3_FP16ACC=1 must decline on sm < 89 (IQ1_M reported supported!)");
            }
            set_env_s("STRATA_QWEN4_PF_E4M3_FP16ACC", "0");
            std::printf("  [SKIP] --e4m3-fp16acc requires sm_89+ (detected sm_%d%d; clean decline verified)\n", cc_maj, cc_min);
            return 77;
        }

        auto fill_iq_scaled = [](uint8_t* m, ggml_type t, int64_t rows, int64_t cols, std::mt19937& rng,
                                 float lo, float hi, bool crest_w = false) {
            const size_t bs = type_size(t), nb_row = (size_t) (cols / blck_size(t));
            const size_t nb = (size_t) rows * nb_row;
            std::uniform_int_distribution<int> byte(0, 255);
            std::uniform_real_distribution<float> sc(lo, hi);
            for (size_t i = 0; i < nb * bs; ++i) m[i] = (uint8_t) byte(rng);
            for (size_t r = 0; r < (size_t) rows; ++r) {
                for (size_t c = 0; c < nb_row; ++c) {
                    const size_t b = r * nb_row + c;
                    float sv_f = sc(rng);
                    if (crest_w && c == (nb_row / 2)) sv_f = std::min(sv_f * 15.0f, 3.0e-2f);
                    const ggml_fp16_t h = ggml_fp32_to_fp16(sv_f);
                    if (t == GGML_TYPE_IQ1_M) {
                        uint8_t* bp = m + b * bs;
                        for (int k = 0; k < 4; ++k) {
                            uint16_t sv = 0;
                            std::memcpy(&sv, bp + 48 + 2 * k, 2);
                            sv = (uint16_t) ((sv & 0x0FFFu) | ((((uint16_t) h >> (4 * k)) & 0x000Fu) << 12));
                            std::memcpy(bp + 48 + 2 * k, &sv, 2);
                        }
                    } else {
                        std::memcpy(m + b * bs, &h, 2);
                    }
                }
            }
        };
        auto cpu_fp32_ref = [](const Pair& pr, const Geo& geo, const std::vector<std::vector<uint8_t>>& host_blobs,
                               const std::vector<float>& xf_in, const std::vector<int32_t>& ids,
                               const std::vector<int32_t>& slot, int E, int64_t rows, int64_t row_step = 1) -> std::vector<float> {
            std::vector<int> cnt((size_t) E, 0);
            for (int64_t i = 0; i < rows; i += row_step) ++cnt[(size_t) ids[(size_t) i]];
            std::vector<float> ref((size_t) rows * (size_t) N, 0.0f);
            const int nth = std::max(1, std::min(16, (int) std::thread::hardware_concurrency()));
            std::vector<std::thread> th;
            for (int w = 0; w < nth; ++w) {
                th.emplace_back([&, w] {
                    std::vector<float> gu, dn, h((size_t) FF);
                    for (int e = w; e < E; e += nth) {
                        if (cnt[(size_t) e] == 0) continue;
                        dequant(pr, geo, host_blobs[(size_t) e], gu, dn);
                        for (int64_t i = 0; i < rows; i += row_step) {
                            if (ids[(size_t) i] != e) continue;
                            const float* xr = xf_in.data() + (size_t) (i / K) * (size_t) N;
                            for (int f = 0; f < FF; ++f) {
                                double gt = 0.0, up = 0.0;
                                const float* wg = gu.data() + (size_t) f * (size_t) N;
                                const float* wu = gu.data() + (size_t) (FF + f) * (size_t) N;
                                for (int k = 0; k < N; ++k) {
                                    gt += (double) wg[k] * (double) xr[k];
                                    up += (double) wu[k] * (double) xr[k];
                                }
                                h[(size_t) f] = (float) ((gt / (1.0 + std::exp(-gt))) * up);
                            }
                            float* dst = ref.data() + (size_t) slot[(size_t) i] * (size_t) N;
                            for (int o = 0; o < N; ++o) {
                                double a = 0.0;
                                const float* wd = dn.data() + (size_t) o * (size_t) FF;
                                for (int k = 0; k < FF; ++k) a += (double) wd[k] * (double) h[(size_t) k];
                                dst[o] = (float) a;
                            }
                        }
                    }
                });
            }
            for (auto& t : th) t.join();
            return ref;
        };

        const Pair fp16acc_pairs[] = {
            {GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_XXS, "IQ3_XXS / IQ3_XXS"},
            {GGML_TYPE_IQ3_S,   GGML_TYPE_IQ3_S,   "IQ3_S / IQ3_S"},
            {GGML_TYPE_IQ2_S,   GGML_TYPE_IQ2_S,   "IQ2_S / IQ2_S"},
            {GGML_TYPE_IQ2_XS,  GGML_TYPE_IQ2_XS,  "IQ2_XS / IQ2_XS"},
            {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XXS, "IQ2_XXS / IQ2_XXS"},
            {GGML_TYPE_IQ1_M,   GGML_TYPE_IQ1_M,   "IQ1_M / IQ1_M"},
            {GGML_TYPE_IQ1_M,   GGML_TYPE_IQ3_XXS, "IQ1_M / IQ3_XXS"},
            {GGML_TYPE_IQ2_S,   GGML_TYPE_IQ3_XXS, "IQ2_S / IQ3_XXS"},
        };
        const int E = 64;

        for (const Pair& pr : fp16acc_pairs) {
            if (only && std::string(pr.name).find(only) == std::string::npos) continue;
            if (racecheck_smoke && !only &&
                !(pr.gu == GGML_TYPE_IQ3_XXS || pr.gu == GGML_TYPE_IQ2_S ||
                  (pr.gu == GGML_TYPE_IQ1_M && pr.d == GGML_TYPE_IQ1_M))) continue;
            set_env_s("STRATA_QWEN4_PF_E4M3_FP16ACC", "1");
            if (!fused::native_supported((int) pr.gu, (int) pr.d)) {
                set_env_s("STRATA_QWEN4_PF_E4M3_FP16ACC", "0");
                throw std::runtime_error(std::string(pr.name) + ": STRATA_QWEN4_PF_E4M3_FP16ACC=1 not supported on sm_89+");
            }
            const Geo geo(pr);
            const fused::NativeGeom ng = geo.native(pr);
            std::mt19937 rng(20261221u ^ ((unsigned) pr.gu << 7) ^ ((unsigned) pr.d << 2));

            // Regime 0: standard scale; Regime 1: 60x-crest act + small-d; Regime 2: 60x-crest weights (overflow check).
            const int n_regimes = racecheck_smoke ? 1 : 3;
            for (int regime = 0; regime < n_regimes; ++regime) {
                const bool crest_act = (regime == 1);
                const bool crest_w = (regime == 2);
                const char* rname = crest_act ? "60x-act" : (crest_w ? "60x-wgt" : "std-d");
                std::vector<std::vector<uint8_t>> host_blobs((size_t) E);
                std::vector<std::unique_ptr<Dev>> dev_blobs;
                std::vector<const uint8_t*> blob_ptrs((size_t) E);
                for (int e = 0; e < E; ++e) {
                    host_blobs[(size_t) e].resize(geo.bytes);
                    const float gu_lo = (crest_act || crest_w) ? 5e-4f : (pr.gu == GGML_TYPE_IQ3_S ? 4e-4f : 8e-4f);
                    const float gu_hi = (crest_act || crest_w) ? 2e-3f : (6.0f * gu_lo);
                    const float d_lo  = (crest_act || crest_w) ? 5e-4f : (pr.d  == GGML_TYPE_IQ3_S ? 4e-4f : 8e-4f);
                    const float d_hi  = (crest_act || crest_w) ? 2e-3f : (6.0f * d_lo);
                    fill_iq_scaled(host_blobs[(size_t) e].data(), pr.gu, 2 * FF, N, rng, gu_lo, gu_hi, crest_w);
                    fill_iq_scaled(host_blobs[(size_t) e].data() + geo.down_off, pr.d, N, FF, rng, d_lo, d_hi, crest_w);
                    dev_blobs.push_back(std::make_unique<Dev>(geo.bytes + 64u));
                    uint8_t* dst = dev_blobs.back()->as<uint8_t>() + 2u * (size_t) (e & 1);
                    ck(cudaMemcpy(dst, host_blobs[(size_t) e].data(), geo.bytes, cudaMemcpyHostToDevice), "fp16acc blob");
                    blob_ptrs[(size_t) e] = dst;
                }

                std::vector<int> case_ts;
                if (racecheck_smoke) {
                    case_ts = {97};
                } else if (crest_act || crest_w) {
                    case_ts = {257};
                } else if (pr.gu == GGML_TYPE_IQ3_XXS && pr.d == GGML_TYPE_IQ3_XXS) {
                    case_ts = {17, 65, 257, 2048};
                } else {
                    case_ts = {17, 65, 257};
                }

                for (int T : case_ts) {
                    const char* mode_v = (T < 256) ? "2" : "1";
                    set_env_s("STRATA_QWEN4_PF_E4M3_FP16ACC", mode_v);
                    const int zero_tok = (T > 5) ? 5 : 0;
                    const int64_t rows = (int64_t) T * K;
                    std::vector<float> xf = make_x(T, rng, zero_tok);
                    if (crest_act) {
                        std::normal_distribution<float> nd_c(0.0f, 0.15f);
                        for (size_t i = 0; i < xf.size(); ++i) xf[i] = nd_c(rng);
                        const int outlier_cols[4] = {17, 301, 1023, 1800};
                        for (int t = 0; t < T; ++t) {
                            if (t == zero_tok) {
                                std::fill(xf.begin() + (size_t) t * (size_t) N, xf.begin() + (size_t) (t + 1) * (size_t) N, 0.0f);
                                continue;
                            }
                            for (int ci = 0; ci < 4; ++ci) {
                                const int c = outlier_cols[ci];
                                const float peak = (t == 0 && t != zero_tok && ci == 0) ? 128.0f : 9.0f;  // BOS/sink |X|=128 channel on t=0
                                if (c < N) xf[(size_t) t * (size_t) N + (size_t) c] = ((t + c) & 1 ? peak : -peak);
                            }
                        }
                    }
                    std::vector<uint16_t> xh(xf.size());
                    std::vector<float> x_fp16_ref(xf.size());
                    for (size_t i = 0; i < xf.size(); ++i) {
                        xh[i] = ggml_fp32_to_fp16(xf[i]);
                        x_fp16_ref[i] = ggml_fp16_to_fp32(xh[i]);
                    }
                    const std::vector<int32_t> ids = make_ids(T, E, rng, 2, 4);
                    FusedBufs fb(T, rows, E);
                    ck(cudaMemcpy(fb.ids.p, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice), "fp16acc ids");
                    Dev x16_buf(xh.size() * 2u);
                    ck(cudaMemcpy(x16_buf.p, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice), "fp16acc x16");
                    const size_t h16_bytes = (size_t) rows * (size_t) FF * sizeof(uint16_t);
                    Dev h16_buf(h16_bytes);
                    ck(cudaDeviceSynchronize(), "fp16acc uploads");
                    fused::group(fb.ids.as<int32_t>(), rows, K, E, fb.scratch.p, fb.slot.as<int32_t>(), fb.src.as<int32_t>(), s);

                    auto run_fp16acc = [&](bool use_batch_api) -> std::vector<float> {
                        ck(cudaMemsetAsync(fb.dm.p, 0xff, (size_t) rows * (size_t) N * 4, s), "fp16acc sentinel dm");
                        fused::p1a_input(x16_buf.p, h16_bytes);
                        fused::q4_f16a_set_tokens(T);
                        if (use_batch_api) {
                            for (int e0 = 0; e0 < E; e0 += fused::kMaxBatch) {
                                fused::Batch bt;
                                bt.e0 = e0;
                                bt.e1 = std::min(E, e0 + fused::kMaxBatch);
                                for (int e = bt.e0; e < bt.e1; ++e) bt.blob[e - bt.e0] = blob_ptrs[(size_t) e];
                                fused::experts_native(bt, ng, E, rows, fb.scratch.p, fb.xa.p, fb.src.as<int32_t>(), h16_buf.p, fb.dm.as<float>(), s);
                            }
                        } else {
                            for (int e0 = 0; e0 < E; e0 += fused::kBatchRoom) {
                                fused::WideBatch wb;
                                wb.e0 = e0;
                                wb.e1 = std::min(E, e0 + fused::kBatchRoom);
                                for (int e = wb.e0; e < wb.e1; ++e) wb.blob[e - wb.e0] = blob_ptrs[(size_t) e];
                                fused::experts_native(wb, ng, E, rows, fb.scratch.p, fb.xa.p, fb.src.as<int32_t>(), h16_buf.p, fb.dm.as<float>(), s);
                            }
                        }
                        fused::p1a_input(nullptr, 0);
                        ck(cudaStreamSynchronize(s), "fp16acc sync");
                        std::vector<float> out((size_t) rows * (size_t) N);
                        ck(cudaMemcpy(out.data(), fb.dm.p, out.size() * 4, cudaMemcpyDeviceToHost), "fp16acc d2h");
                        return out;
                    };

                    if (!fused::q4_f16a_will_use_async(ng.gu_type, ng.d_type, rows, h16_bytes, x16_buf.p, fb.xa.p)) {
                        throw std::runtime_error(std::string(pr.name) + ": q4_f16a_will_use_async returned false for E4M3_FP16ACC");
                    }
                    const std::vector<float> got_wide = run_fp16acc(false);
                    const std::vector<int32_t> slot = download_i(fb.slot, (size_t) rows);

                    // Full GU+SwiGLU+Down against independent CPU FP64/FP32 ggml reference (sampled stride=17 at T=2048).
                    const int64_t ref_step = (T >= 1024) ? 17 : 1;
                    const std::vector<float> ref = cpu_fp32_ref(pr, geo, host_blobs, x_fp16_ref, ids, slot, E, rows, ref_step);
                    double num = 0.0, den = 0.0;
                    int nans = 0, zero_bad = 0;
                    for (int64_t i = 0; i < rows; i += ref_step) {
                        const int tok = (int) (i / K);
                        const size_t r = (size_t) slot[(size_t) i];
                        for (int o = 0; o < N; ++o) {
                            const float gv = got_wide[r * (size_t) N + (size_t) o];
                            const float rv = ref[r * (size_t) N + (size_t) o];
                            if (!std::isfinite(gv) || !std::isfinite(rv)) { ++nans; continue; }
                            if (tok == zero_tok && gv != 0.0f) ++zero_bad;
                            const double diff = (double) gv - (double) rv;
                            num += diff * diff;
                            den += (double) rv * (double) rv;
                        }
                    }
                    const double rel_rms = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);

                    // When E4M3_ASYNC (FP32-acc) also covers this pair at T == 257, verify tight parity vs E4M3_ASYNC!
                    double e4m3_fp32_rel = -1.0, fp16_vs_e4m3_rel = -1.0;
                    const char* grp_e = std::getenv("STRATA_QWEN4_PF_MOE_GROUPED");
                    const bool e4m3_ref_avail =
                        !racecheck_smoke && T == 257 && pr.d != GGML_TYPE_IQ1_M &&
                        ((pr.gu == GGML_TYPE_IQ1_M) || (fused::native_wide() && grp_e != nullptr && grp_e[0] == '1'));
                    if (e4m3_ref_avail) {
                        set_env_s("STRATA_QWEN4_PF_E4M3_FP16ACC", "0");
                        if (pr.gu == GGML_TYPE_IQ1_M) {
                            set_env_s("STRATA_QWEN4_PF_MOE_IQ1M_FUSED", "1");
                        } else {
                            set_env_s("STRATA_QWEN4_PF_F16A_OPT", "1");
                            set_env_s("STRATA_QWEN4_PF_F16A_FAST", "2");
                            set_env_s("STRATA_QWEN4_PF_MOE_ASYNC_PIPE", "1");
                        }
                        const std::vector<float> ref_e4m3 = run_fp16acc(false);
                        set_env_s("STRATA_QWEN4_PF_MOE_IQ1M_FUSED", "0");
                        set_env_s("STRATA_QWEN4_PF_F16A_OPT", "0");
                        set_env_s("STRATA_QWEN4_PF_F16A_FAST", "0");
                        set_env_s("STRATA_QWEN4_PF_MOE_ASYNC_PIPE", "0");
                        set_env_s("STRATA_QWEN4_PF_E4M3_FP16ACC", mode_v);
                        double e_num = 0.0, d_num = 0.0, d_den = 0.0;
                        for (int64_t i = 0; i < rows; i += ref_step) {
                            const size_t r = (size_t) slot[(size_t) i];
                            for (int o = 0; o < N; ++o) {
                                const float ev = ref_e4m3[r * (size_t) N + (size_t) o];
                                const float gv = got_wide[r * (size_t) N + (size_t) o];
                                const float rv = ref[r * (size_t) N + (size_t) o];
                                if (!std::isfinite(ev) || !std::isfinite(gv) || !std::isfinite(rv)) continue;
                                const double de = (double) ev - (double) rv;
                                const double dg = (double) gv - (double) ev;
                                e_num += de * de;
                                d_num += dg * dg;
                                d_den += (double) ev * (double) ev;
                            }
                        }
                        e4m3_fp32_rel = den > 0.0 ? std::sqrt(e_num / den) : 0.0;
                        fp16_vs_e4m3_rel = d_den > 0.0 ? std::sqrt(d_num / d_den) : 0.0;
                    }

                    std::printf("  [PASS] E4M3_FP16ACC(%s) %-18s %-7s T=%-4d vsFP32=%.4e",
                                mode_v, pr.name, rname, T, rel_rms);
                    if (e4m3_fp32_rel >= 0.0) {
                        std::printf(" (E4M3_F32=%.4e, delta=%.2e, vsE4M3=%.4e)",
                                    e4m3_fp32_rel, std::fabs(rel_rms - e4m3_fp32_rel), fp16_vs_e4m3_rel);
                    }
                    std::printf(" nans=%d zero_bad=%d\n", nans, zero_bad);

                    // Intrinsic E4M3 quantization noise floor is ~5.0e-2..7.6e-2; crest-weights can saturate E4M3 on IQ3_S.
                    const double rel_lim = crest_w ? (e4m3_fp32_rel >= 0.0 ? (e4m3_fp32_rel + 5e-3) : 5.5e-1)
                                                   : ((pr.gu == GGML_TYPE_IQ1_M || pr.d == GGML_TYPE_IQ1_M) ? 9.5e-2 : 8.5e-2);
                    if (nans != 0 || zero_bad != 0 || den == 0.0 || rel_rms > rel_lim) {
                        throw std::runtime_error(std::string(pr.name) + " T=" + std::to_string(T) +
                                                 ": E4M3_FP16ACC parity fail (rel_rms=" + std::to_string(rel_rms) +
                                                 " lim=" + std::to_string(rel_lim) + ")");
                    }
                    if (e4m3_fp32_rel >= 0.0 && std::fabs(rel_rms - e4m3_fp32_rel) > 5.0e-3) {
                        throw std::runtime_error(std::string(pr.name) + " T=" + std::to_string(T) +
                                                 ": E4M3_FP16ACC drifted >5e-3 from E4M3_ASYNC vsFP32 (" +
                                                 std::to_string(rel_rms) + " vs " + std::to_string(e4m3_fp32_rel) + ")");
                    }

                    // Batch vs WideBatch 0-ULP bitwise identity + xa cache invalidation at T=257 (regime 0).
                    if (regime == 0 && T == 257) {
                        const std::vector<float> got_batch = run_fp16acc(true);
                        for (size_t i = 0; i < got_wide.size(); ++i) {
                            uint32_t a, bv;
                            std::memcpy(&a, &got_wide[i], 4);
                            std::memcpy(&bv, &got_batch[i], 4);
                            if (a != bv) {
                                throw std::runtime_error(std::string(pr.name) + ": E4M3_FP16ACC Batch != WideBatch");
                            }
                        }
                        for (size_t i = 0; i < xh.size(); ++i) {
                            const float mv = -xf[i] * 0.625f + 0.25f;
                            xh[i] = ggml_fp32_to_fp16(mv);
                            x_fp16_ref[i] = ggml_fp16_to_fp32(xh[i]);
                        }
                        ck(cudaMemcpyAsync(x16_buf.p, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice, s), "fp16acc x16 mut");
                        ck(cudaStreamSynchronize(s), "fp16acc x16 mut sync");
                        const std::vector<float> got_mut = run_fp16acc(false);
                        const std::vector<float> ref_mut = cpu_fp32_ref(pr, geo, host_blobs, x_fp16_ref, ids, slot, E, rows);
                        double mnum = 0.0, mden = 0.0;
                        bool any_diff = false;
                        for (size_t i = 0; i < ref_mut.size(); ++i) {
                            if (!std::isfinite(got_mut[i])) throw std::runtime_error("E4M3_FP16ACC mutated NaN");
                            const double dd = (double) got_mut[i] - (double) ref_mut[i];
                            mnum += dd * dd;
                            mden += (double) ref_mut[i] * (double) ref_mut[i];
                            if (got_mut[i] != got_wide[i]) any_diff = true;
                        }
                        const double mrel = mden > 0.0 ? std::sqrt(mnum / mden) : std::sqrt(mnum);
                        if (!any_diff || mrel > rel_lim) {
                            throw std::runtime_error(std::string(pr.name) + ": E4M3_FP16ACC stale xa cache after x16 update");
                        }
                    }
                }
            }

            // Direct micro-benchmark at T=2048x8 comparing E4M3_FP16ACC vs E4M3_ASYNC (FP32-acc) vs HMMA.
            if (do_timing && !racecheck_smoke &&
                ((pr.gu == GGML_TYPE_IQ3_XXS && pr.d == GGML_TYPE_IQ3_XXS) ||
                 (pr.gu == GGML_TYPE_IQ3_S   && pr.d == GGML_TYPE_IQ3_S)   ||
                 (pr.gu == GGML_TYPE_IQ2_S   && pr.d == GGML_TYPE_IQ3_XXS) ||
                 (pr.gu == GGML_TYPE_IQ2_XS  && pr.d == GGML_TYPE_IQ2_XS)  ||
                 (pr.gu == GGML_TYPE_IQ2_XXS && pr.d == GGML_TYPE_IQ2_XXS) ||
                 (pr.gu == GGML_TYPE_IQ1_M   && pr.d == GGML_TYPE_IQ3_XXS))) {
                const int T = 2048;
                const int E_bench = (int) strata::core::kCompiledGeometry.n_expert;
                const int64_t rows = (int64_t) T * K;
                std::vector<float> xf = make_x(T, rng, -1);
                std::vector<uint16_t> xh(xf.size());
                for (size_t i = 0; i < xf.size(); ++i) xh[i] = ggml_fp32_to_fp16(xf[i]);
                const std::vector<int32_t> ids = make_ids(T, E_bench, rng, 0, 0);
                size_t unit = type_size(pr.gu);
                while (unit % 16 != 0) unit += type_size(pr.gu);
                const size_t stride = (geo.bytes + unit - 1) / unit * unit;
                Dev blobs((size_t) E_bench * stride + 4096u);
                std::vector<uint8_t> b(geo.bytes);
                fill_iq_scaled(b.data(), pr.gu, 2 * FF, N, rng, 5e-4f, 2e-3f);
                fill_iq_scaled(b.data() + geo.down_off, pr.d, N, FF, rng, 5e-4f, 2e-3f);
                for (int e = 0; e < E_bench; ++e) {
                    b[4 + (size_t) (e % 16)] ^= (uint8_t) e;
                    ck(cudaMemcpy(blobs.as<uint8_t>() + (size_t) e * stride, b.data(), geo.bytes, cudaMemcpyHostToDevice), "fp16acc bench blob");
                }
                std::vector<const uint8_t*> bptrs((size_t) E_bench);
                for (int e = 0; e < E_bench; ++e) bptrs[(size_t) e] = blobs.as<uint8_t>() + (size_t) e * stride;
                FusedBufs fb(T, rows, E_bench);
                ck(cudaMemcpy(fb.ids.p, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice), "fp16acc bench ids");
                Dev x16_buf(xh.size() * 2u);
                ck(cudaMemcpy(x16_buf.p, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice), "fp16acc bench x16");
                ck(cudaDeviceSynchronize(), "fp16acc bench upload");
                fused::group(fb.ids.as<int32_t>(), rows, K, E_bench, fb.scratch.p, fb.slot.as<int32_t>(), fb.src.as<int32_t>(), s);
                const size_t h16_bytes = (size_t) rows * (size_t) FF * 2u;
                Dev ha_buf(h16_bytes);
                cudaEvent_t ea, eb;
                ck(cudaEventCreate(&ea), "ea");
                ck(cudaEventCreate(&eb), "eb");

                auto time_mode = [&](auto configure, bool set_tok) -> float {
                    configure();
                    auto run_once = [&] {
                        fused::p1a_input(x16_buf.p, h16_bytes);
                        if (set_tok) fused::q4_f16a_set_tokens(T);
                        for (int e0 = 0; e0 < E_bench; e0 += fused::kBatchRoom) {
                            fused::WideBatch wb;
                            wb.e0 = e0;
                            wb.e1 = std::min(E_bench, e0 + fused::kBatchRoom);
                            for (int e = wb.e0; e < wb.e1; ++e) wb.blob[e - wb.e0] = bptrs[(size_t) e];
                            fused::experts_native(wb, ng, E_bench, rows, fb.scratch.p, fb.xa.p, fb.src.as<int32_t>(), ha_buf.p, fb.dm.as<float>(), s);
                        }
                        fused::p1a_input(nullptr, 0);
                    };
                    run_once(); run_once();
                    ck(cudaStreamSynchronize(s), "fp16acc bench warm");
                    std::vector<float> times;
                    for (int it = 0; it < 7; ++it) {
                        ck(cudaEventRecord(ea, s), "ea");
                        run_once();
                        ck(cudaEventRecord(eb, s), "eb");
                        ck(cudaEventSynchronize(eb), "eb");
                        float ms = 0.0f;
                        ck(cudaEventElapsedTime(&ms, ea, eb), "elapsed");
                        times.push_back(ms);
                    }
                    std::sort(times.begin(), times.end());
                    return times[times.size() / 2];
                };

                const float ms_fp16acc = time_mode([&] {
                    set_env_s("STRATA_QWEN4_PF_E4M3_FP16ACC", "1");
                    set_env_s("STRATA_QWEN4_PF_MOE_IQ1M_FUSED", "0");
                    set_env_s("STRATA_QWEN4_PF_F16A_OPT", "0");
                    set_env_s("STRATA_QWEN4_PF_F16A_FAST", "0");
                    set_env_s("STRATA_QWEN4_PF_MOE_ASYNC_PIPE", "0");
                }, true);

                const char* grp_e = std::getenv("STRATA_QWEN4_PF_MOE_GROUPED");
                const bool grp_on = fused::native_wide() && grp_e != nullptr && grp_e[0] == '1';
                float ms_e4m3 = 0.0f, ms_hmma = 0.0f;
                if (pr.gu == GGML_TYPE_IQ1_M) {
                    ms_e4m3 = time_mode([&] {
                        set_env_s("STRATA_QWEN4_PF_E4M3_FP16ACC", "0");
                        set_env_s("STRATA_QWEN4_PF_MOE_IQ1M_FUSED", "1");
                    }, true);
                } else if (grp_on) {
                    ms_e4m3 = time_mode([&] {
                        set_env_s("STRATA_QWEN4_PF_E4M3_FP16ACC", "0");
                        set_env_s("STRATA_QWEN4_PF_F16A_OPT", "1");
                        set_env_s("STRATA_QWEN4_PF_F16A_FAST", "2");
                        set_env_s("STRATA_QWEN4_PF_MOE_ASYNC_PIPE", "1");
                    }, true);
                    ms_hmma = time_mode([&] {
                        set_env_s("STRATA_QWEN4_PF_E4M3_FP16ACC", "0");
                        set_env_s("STRATA_QWEN4_PF_F16A_OPT", "1");
                        set_env_s("STRATA_QWEN4_PF_F16A_FAST", "0");
                        set_env_s("STRATA_QWEN4_PF_MOE_ASYNC_PIPE", "0");
                    }, false);
                }
                const double gflop = 2.0 * (double) rows * ((double) (2 * FF) * (double) N + (double) N * (double) FF) * 1e-9;
                const double tflops = gflop / ((double) ms_fp16acc * 1e-3);
                std::printf("  [BENCH] %-18s T=%dx8: E4M3_FP16ACC=%.3f ms (%.1f TFLOPS)", pr.name, T, ms_fp16acc, tflops);
                if (ms_e4m3 > 0.0f) {
                    std::printf(" | E4M3_ASYNC=%.3f ms (%.3fx, %.1f%% faster)",
                                ms_e4m3, ms_e4m3 / ms_fp16acc, 100.0f * (ms_e4m3 - ms_fp16acc) / ms_e4m3);
                }
                if (ms_hmma > 0.0f) {
                    std::printf(" | HMMA=%.3f ms (%.2fx)", ms_hmma, ms_hmma / ms_fp16acc);
                }
                std::printf("\n");
                ck(cudaEventDestroy(ea), "da");
                ck(cudaEventDestroy(eb), "db");
            }
        }
        set_env_s("STRATA_QWEN4_PF_E4M3_FP16ACC", "0");
        set_env_s("STRATA_QWEN4_PF_MOE_IQ1M_FUSED", "0");
        set_env_s("STRATA_QWEN4_PF_F16A_OPT", "0");
        set_env_s("STRATA_QWEN4_PF_F16A_FAST", "0");
        set_env_s("STRATA_QWEN4_PF_MOE_ASYNC_PIPE", "0");
        return 0;
    }
}

// Parity + odd-tail + Batch==WideBatch check for sm_89+ E4M3_ASYNC DM16 FP16 down-projection stores
// across IQ (F16A_FAST=2 + MOE_ASYNC_PIPE=1), IQ1_M (IQ1M_FUSED=1), and K-scalar (KSCALAR_FP8=1).
// Returns 0 on pass, 77 on sm < 89 (after verifying clean decline on Ampere sm_86).
int e4m3_async_dm16_part(bool do_timing, const char* only, bool racecheck_smoke, cudaStream_t s) {
    (void) do_timing;
    if constexpr ((FF % 256) != 0) {
        std::printf("  [SKIP] --e4m3-async-dm16 requires FF %% 256 == 0 (kKqDownGeo)\n");
        return 77;
    } else {
        auto set_env_s = [](const char* k, const char* v) {
#ifdef _WIN32
            _putenv_s(k, v);
#else
            setenv(k, v, 1);
#endif
        };
        int cc_maj = 0, cc_min = 0;
        (void) cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, 0);
        (void) cudaDeviceGetAttribute(&cc_min, cudaDevAttrComputeCapabilityMinor, 0);
        const bool is_sm89 = (cc_maj * 10 + cc_min) >= 89;
        set_env_s("STRATA_QWEN4_PF_E4M3_FP16ACC", "0");
        set_env_s("STRATA_QWEN4_PF_MOE_IQ3_I8TC", "0");
        set_env_s("STRATA_QWEN4_PF_IQ_INT8_2CTA", "0");
        set_env_s("STRATA_QWEN4_PF_MOE_KSCALAR_I8TC", "0");
        set_env_s("STRATA_QWEN4_PF_MOE_KSCALAR_TR128", "0");
        set_env_s("STRATA_QWEN4_DECODE_MOE_FUSED_IQ", "0");
        set_env_s("STRATA_QWEN4_PF_F16A_OPT", "0");
        set_env_s("STRATA_QWEN4_PF_F16A_FAST", "0");
        set_env_s("STRATA_QWEN4_PF_MOE_ASYNC_PIPE", "0");
        set_env_s("STRATA_QWEN4_PF_MOE_IQ1M_FUSED", "0");
        set_env_s("STRATA_QWEN4_PF_MOE_KSCALAR_FP8", "0");
        if (!is_sm89) {
            set_env_s("STRATA_QWEN4_PF_MOE_IQ1M_FUSED", "1");
            if (fused::native_supported((int) GGML_TYPE_IQ1_M, (int) GGML_TYPE_IQ3_XXS)) {
                set_env_s("STRATA_QWEN4_PF_MOE_IQ1M_FUSED", "0");
                throw std::runtime_error("E4M3_ASYNC IQ1M_FUSED must decline on sm < 89");
            }
            set_env_s("STRATA_QWEN4_PF_MOE_IQ1M_FUSED", "0");
            std::printf("  [SKIP] --e4m3-async-dm16 requires sm_89+ (detected sm_%d%d; clean decline verified)\n", cc_maj, cc_min);
            return 77;
        }
        const char* grp_e = std::getenv("STRATA_QWEN4_PF_MOE_GROUPED");
        if (!fused::native_wide() || grp_e == nullptr || grp_e[0] != '1') {
            std::printf("  [SKIP] --e4m3-async-dm16 requires STRATA_QWEN4_PF_MOE_GROUPED=1 and STRATA_PF_FUSED_NT=256\n");
            return 77;
        }

        enum class AsyncKind { IQ_F16A, IQ1M, KSCALAR };
        struct Case { Pair pr; AsyncKind kind; };
        const std::vector<Case> cases = {
            {{GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_XXS, "IQ3_XXS/IQ3_XXS"}, AsyncKind::IQ_F16A},
            {{GGML_TYPE_IQ3_S,   GGML_TYPE_IQ3_S,   "IQ3_S/IQ3_S"},     AsyncKind::IQ_F16A},
            {{GGML_TYPE_IQ2_S,   GGML_TYPE_IQ2_S,   "IQ2_S/IQ2_S"},     AsyncKind::IQ_F16A},
            {{GGML_TYPE_IQ2_XS,  GGML_TYPE_IQ2_XS,  "IQ2_XS/IQ2_XS"},   AsyncKind::IQ_F16A},
            {{GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XXS, "IQ2_XXS/IQ2_XXS"}, AsyncKind::IQ_F16A},
            {{GGML_TYPE_IQ1_M,   GGML_TYPE_IQ3_XXS, "IQ1_M/IQ3_XXS"},   AsyncKind::IQ1M},
            {{GGML_TYPE_Q4_K,    GGML_TYPE_Q4_K,    "Q4_K/Q4_K"},       AsyncKind::KSCALAR},
            {{GGML_TYPE_Q2_0,    GGML_TYPE_Q2_0,    "Q2_0/Q2_0"},       AsyncKind::KSCALAR},
        };
        auto fill_iq1m_matrix = [](uint8_t* m, int64_t rows, int64_t cols, std::mt19937& rng) {
            const size_t bs = type_size(GGML_TYPE_IQ1_M);
            const size_t nb = (size_t) rows * (size_t) (cols / blck_size(GGML_TYPE_IQ1_M));
            std::uniform_int_distribution<int> byte(0, 255);
            std::uniform_real_distribution<float> sc(0.0008f, 0.0048f);
            for (size_t i = 0; i < nb * bs; ++i) m[i] = (uint8_t) byte(rng);
            for (size_t b = 0; b < nb; ++b) {
                const ggml_fp16_t h = ggml_fp32_to_fp16(sc(rng));
                uint8_t* bp = m + b * bs;
                for (int k = 0; k < 4; ++k) {
                    uint16_t sv = 0;
                    std::memcpy(&sv, bp + 48 + 2 * k, 2);
                    sv = (uint16_t) ((sv & 0x0FFFu) | ((((uint16_t) h >> (4 * k)) & 0x000Fu) << 12));
                    std::memcpy(bp + 48 + 2 * k, &sv, 2);
                }
            }
        };
        auto cpu_fp32_ref = [](const Pair& pr, const Geo& geo, const std::vector<std::vector<uint8_t>>& host_blobs,
                               const std::vector<float>& xf_in, const std::vector<int32_t>& ids,
                               const std::vector<int32_t>& slot, int E, int64_t rows, int64_t row_step = 1) -> std::vector<float> {
            std::vector<int> cnt((size_t) E, 0);
            for (int64_t i = 0; i < rows; i += row_step) ++cnt[(size_t) ids[(size_t) i]];
            std::vector<float> ref((size_t) rows * (size_t) N, 0.0f);
            const int nth = std::max(1, std::min(16, (int) std::thread::hardware_concurrency()));
            std::vector<std::thread> th;
            for (int w = 0; w < nth; ++w) {
                th.emplace_back([&, w] {
                    std::vector<float> gu, dn, h((size_t) FF);
                    for (int e = w; e < E; e += nth) {
                        if (cnt[(size_t) e] == 0) continue;
                        dequant(pr, geo, host_blobs[(size_t) e], gu, dn);
                        for (int64_t i = 0; i < rows; i += row_step) {
                            if (ids[(size_t) i] != e) continue;
                            const float* xr = xf_in.data() + (size_t) (i / K) * (size_t) N;
                            for (int f = 0; f < FF; ++f) {
                                double gt = 0.0, up = 0.0;
                                const float* wg = gu.data() + (size_t) f * (size_t) N;
                                const float* wu = gu.data() + (size_t) (FF + f) * (size_t) N;
                                for (int k = 0; k < N; ++k) {
                                    gt += (double) wg[k] * (double) xr[k];
                                    up += (double) wu[k] * (double) xr[k];
                                }
                                h[(size_t) f] = (float) ((gt / (1.0 + std::exp(-gt))) * up);
                            }
                            float* dst = ref.data() + (size_t) slot[(size_t) i] * (size_t) N;
                            for (int o = 0; o < N; ++o) {
                                double a = 0.0;
                                const float* wd = dn.data() + (size_t) o * (size_t) FF;
                                for (int k = 0; k < FF; ++k) a += (double) wd[k] * (double) h[(size_t) k];
                                dst[o] = (float) a;
                            }
                        }
                    }
                });
            }
            for (auto& t : th) t.join();
            return ref;
        };
        constexpr int E = 32;
        for (const Case& cs : cases) {
            const Pair& pr = cs.pr;
            if (only && std::string(pr.name).find(only) == std::string::npos) continue;
            if (racecheck_smoke && !only &&
                !(pr.gu == GGML_TYPE_IQ3_XXS || pr.gu == GGML_TYPE_IQ1_M || pr.gu == GGML_TYPE_Q4_K)) continue;

            set_env_s("STRATA_QWEN4_PF_F16A_OPT", cs.kind == AsyncKind::IQ_F16A ? "1" : "0");
            set_env_s("STRATA_QWEN4_PF_F16A_FAST", cs.kind == AsyncKind::IQ_F16A ? "2" : "0");
            set_env_s("STRATA_QWEN4_PF_MOE_ASYNC_PIPE", "1");
            set_env_s("STRATA_QWEN4_PF_MOE_IQ1M_FUSED", cs.kind == AsyncKind::IQ1M ? "1" : "0");
            set_env_s("STRATA_QWEN4_PF_MOE_KSCALAR_FP8", cs.kind == AsyncKind::KSCALAR ? "1" : "0");
            if (!fused::native_supported((int) pr.gu, (int) pr.d)) {
                throw std::runtime_error(std::string(pr.name) + ": E4M3_ASYNC not supported on sm_89+ device");
            }
            const Geo geo(pr);
            const fused::NativeGeom ng = geo.native(pr);
            std::mt19937 rng(20261221u ^ ((unsigned) pr.gu << 7) ^ ((unsigned) pr.d << 2));
            std::vector<std::vector<uint8_t>> host_blobs((size_t) E);
            std::vector<std::unique_ptr<Dev>> dev_blobs;
            std::vector<const uint8_t*> blob_ptrs((size_t) E);
            for (int e = 0; e < E; ++e) {
                host_blobs[(size_t) e] = make_blob(pr, geo, rng);
                if (pr.gu == GGML_TYPE_IQ1_M) fill_iq1m_matrix(host_blobs[(size_t) e].data(), 2 * FF, N, rng);
                dev_blobs.push_back(std::make_unique<Dev>(geo.bytes + 64u));
                uint8_t* dst = dev_blobs.back()->as<uint8_t>() + 2u * (size_t) (e & 1);
                ck(cudaMemcpy(dst, host_blobs[(size_t) e].data(), geo.bytes, cudaMemcpyHostToDevice), "dm16 blob");
                blob_ptrs[(size_t) e] = dst;
            }
            std::vector<int> case_ts;
            if (racecheck_smoke) case_ts = {257};
            else if (cs.kind == AsyncKind::IQ1M) case_ts = {17, 65, 257};
            else if (pr.gu == GGML_TYPE_IQ3_XXS) case_ts = {257, 513};
            else case_ts = {257};

            for (int T : case_ts) {
                const int zero_tok = (T > 5) ? 5 : 0;
                const int64_t rows = (int64_t) T * K;
                std::vector<float> xf = make_x(T, rng, zero_tok);
                std::vector<uint16_t> xh(xf.size());
                std::vector<float> x_fp16_ref(xf.size());
                for (size_t i = 0; i < xf.size(); ++i) {
                    xh[i] = ggml_fp32_to_fp16(xf[i]);
                    x_fp16_ref[i] = ggml_fp16_to_fp32(xh[i]);
                }
                const std::vector<int32_t> ids = make_ids(T, E, rng, 2, 4);
                FusedBufs fb(T, rows, E);
                ck(cudaMemcpy(fb.ids.p, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice), "dm16 ids");
                Dev x16_buf(xh.size() * 2u);
                ck(cudaMemcpy(x16_buf.p, xh.data(), xh.size() * 2, cudaMemcpyHostToDevice), "dm16 x16");
                const size_t h16_bytes = (size_t) rows * (size_t) FF * sizeof(uint16_t);
                Dev h16_buf(h16_bytes);
                ck(cudaDeviceSynchronize(), "dm16 upload");
                fused::group(fb.ids.as<int32_t>(), rows, K, E, fb.scratch.p, fb.slot.as<int32_t>(), fb.src.as<int32_t>(), s);

                auto run_f32 = [&]() -> std::vector<float> {
                    ck(cudaMemsetAsync(fb.dm.p, 0xff, (size_t) rows * (size_t) N * 4, s), "dm16 zero f32");
                    fused::want_dm_f16(false);
                    fused::p1a_input(x16_buf.p, h16_bytes);
                    fused::q4_f16a_set_tokens(T);
                    for (int e0 = 0; e0 < E; e0 += fused::kBatchRoom) {
                        fused::WideBatch wb;
                        wb.e0 = e0;
                        wb.e1 = std::min(E, e0 + fused::kBatchRoom);
                        for (int e = wb.e0; e < wb.e1; ++e) wb.blob[e - wb.e0] = blob_ptrs[(size_t) e];
                        fused::experts_native(wb, ng, E, rows, fb.scratch.p, fb.xa.p, fb.src.as<int32_t>(), h16_buf.p, fb.dm.as<float>(), s);
                        if (fused::dm_f16_used()) throw std::runtime_error(std::string(pr.name) + ": dm_f16_used() true when disabled");
                    }
                    fused::p1a_input(nullptr, 0);
                    ck(cudaStreamSynchronize(s), "dm16 f32 sync");
                    std::vector<float> out((size_t) rows * (size_t) N);
                    ck(cudaMemcpy(out.data(), fb.dm.p, out.size() * 4, cudaMemcpyDeviceToHost), "dm16 f32 d2h");
                    return out;
                };
                auto run_dm16 = [&](bool use_batch_api) -> std::vector<uint16_t> {
                    ck(cudaMemsetAsync(fb.dm.p, 0xff, (size_t) rows * (size_t) N * 2, s), "dm16 zero f16");
                    fused::want_dm_f16(true);
                    fused::p1a_input(x16_buf.p, h16_bytes);
                    fused::q4_f16a_set_tokens(T);
                    bool any_dm16 = false;
                    if (use_batch_api) {
                        for (int e0 = 0; e0 < E; e0 += fused::kMaxBatch) {
                            fused::Batch bt;
                            bt.e0 = e0;
                            bt.e1 = std::min(E, e0 + fused::kMaxBatch);
                            for (int e = bt.e0; e < bt.e1; ++e) bt.blob[e - bt.e0] = blob_ptrs[(size_t) e];
                            fused::experts_native(bt, ng, E, rows, fb.scratch.p, fb.xa.p, fb.src.as<int32_t>(), h16_buf.p, fb.dm.as<float>(), s);
                            any_dm16 = any_dm16 || fused::dm_f16_used();
                        }
                    } else {
                        for (int e0 = 0; e0 < E; e0 += fused::kBatchRoom) {
                            fused::WideBatch wb;
                            wb.e0 = e0;
                            wb.e1 = std::min(E, e0 + fused::kBatchRoom);
                            for (int e = wb.e0; e < wb.e1; ++e) wb.blob[e - wb.e0] = blob_ptrs[(size_t) e];
                            fused::experts_native(wb, ng, E, rows, fb.scratch.p, fb.xa.p, fb.src.as<int32_t>(), h16_buf.p, fb.dm.as<float>(), s);
                            any_dm16 = any_dm16 || fused::dm_f16_used();
                        }
                    }
                    fused::p1a_input(nullptr, 0);
                    fused::want_dm_f16(false);
                    if (!any_dm16) throw std::runtime_error(std::string(pr.name) + ": dm_f16_used() remained false on E4M3_ASYNC");
                    ck(cudaStreamSynchronize(s), "dm16 f16 sync");
                    std::vector<uint16_t> out((size_t) rows * (size_t) N);
                    ck(cudaMemcpy(out.data(), fb.dm.p, out.size() * 2, cudaMemcpyDeviceToHost), "dm16 f16 d2h");
                    return out;
                };

                const std::vector<float> got_f32 = run_f32();
                const std::vector<uint16_t> got_dm16 = run_dm16(false);
                const std::vector<int32_t> slot = download_i(fb.slot, (size_t) rows);

                double dnum = 0.0, dden = 0.0;
                int nans = 0, zero_bad = 0, ulp_bad = 0;
                for (int64_t i = 0; i < rows; ++i) {
                    const int tok = (int) (i / K);
                    const size_t r = (size_t) slot[(size_t) i];
                    for (int o = 0; o < N; ++o) {
                        const size_t idx = r * (size_t) N + (size_t) o;
                        const float v16 = ggml_fp16_to_fp32(got_dm16[idx]);
                        const float vf = got_f32[idx];
                        if (!std::isfinite(v16) || !std::isfinite(vf)) { ++nans; continue; }
                        if (tok == zero_tok && v16 != 0.0f) ++zero_bad;
                        const float clamped = std::fmin(std::fmax(vf, -65504.0f), 65504.0f);
                        const float expect = ggml_fp16_to_fp32(ggml_fp32_to_fp16(clamped));
                        if (std::fabs(v16 - expect) > 1e-4f * std::fmax(1.0f, std::fabs(expect))) ++ulp_bad;
                        const double diff = (double) v16 - (double) vf;
                        dnum += diff * diff;
                        dden += (double) vf * (double) vf;
                    }
                }
                const double rel_vs_f32 = dden > 0.0 ? std::sqrt(dnum / dden) : std::sqrt(dnum);
                const int64_t ref_step = (T >= 512) ? 7 : 1;
                const std::vector<float> ref = cpu_fp32_ref(pr, geo, host_blobs, x_fp16_ref, ids, slot, E, rows, ref_step);
                double rnum = 0.0, rden = 0.0;
                for (int64_t i = 0; i < rows; i += ref_step) {
                    const size_t r = (size_t) slot[(size_t) i];
                    for (int o = 0; o < N; ++o) {
                        const float v16 = ggml_fp16_to_fp32(got_dm16[r * (size_t) N + (size_t) o]);
                        const float rv = ref[r * (size_t) N + (size_t) o];
                        const double diff = (double) v16 - (double) rv;
                        rnum += diff * diff;
                        rden += (double) rv * (double) rv;
                    }
                }
                const double rel_vs_ref = rden > 0.0 ? std::sqrt(rnum / rden) : std::sqrt(rnum);
                std::printf("  [PASS] E4M3_ASYNC_DM16 %-18s T=%-4d rel_vs_f32=%.4e rel_vs_ref=%.4e nans=%d zero_bad=%d\n",
                            pr.name, T, rel_vs_f32, rel_vs_ref, nans, zero_bad);
                if (nans != 0 || zero_bad != 0 || ulp_bad != 0 || dden == 0.0 || rel_vs_f32 > 1e-3 || rel_vs_ref > 6e-2) {
                    throw std::runtime_error(std::string(pr.name) + " T=" + std::to_string(T) +
                                             ": E4M3_ASYNC DM16 parity fail (rel_f32=" + std::to_string(rel_vs_f32) +
                                             " rel_ref=" + std::to_string(rel_vs_ref) + ")");
                }
                if (T == 257) {
                    const std::vector<uint16_t> got_batch = run_dm16(true);
                    if (got_batch != got_dm16) {
                        throw std::runtime_error(std::string(pr.name) + ": E4M3_ASYNC DM16 Batch != WideBatch");
                    }
                }
            }
        }
        fused::want_dm_f16(false);
        set_env_s("STRATA_QWEN4_PF_F16A_OPT", "0");
        set_env_s("STRATA_QWEN4_PF_F16A_FAST", "0");
        set_env_s("STRATA_QWEN4_PF_MOE_ASYNC_PIPE", "0");
        set_env_s("STRATA_QWEN4_PF_MOE_IQ1M_FUSED", "0");
        set_env_s("STRATA_QWEN4_PF_MOE_KSCALAR_FP8", "0");
        return 0;
    }
}
#endif
#endif

int main(int argc, char** argv) {
    try {
        // --unset-pf-fused: STRATA_PF_FUSED unset, as the engine's default (the ctest entry for the opt-in STRATA_PF_FUSED_Q2N=1,
        // whose Q2_0 / Q2_0 pair the engine takes with the old variable unset or at 1)
        // --no-kq: STRATA_PF_FUSED_KQ left as it is (HIP: the ctest entry for STRATA_PF_FUSED_Q8D=1 on gfx12, which must cover the i-quant / Q8_0
        // pairs without the K-quant switch that also covers them there)
        // --turing: the Turing set only (STRATA_PF_FUSED_SM75=1; the ctest entry prefill_fused_iq_test_sm75): skipped (77) unless the card is a compute capability 7.5 one or emulates it (STRATA_EMULATE_CC=75)
        bool unset_pf = false, no_kq = false, turing_only = false;
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--unset-pf-fused") == 0) unset_pf = true;
            if (std::strcmp(argv[i], "--no-kq") == 0) no_kq = true;
            if (std::strcmp(argv[i], "--turing") == 0) turing_only = true;
        }
        if (turing_only) {
            int cmaj = 0, cmin = 0;
            if (cudaGetDeviceCount(&cmaj) != cudaSuccess || cmaj == 0) { std::printf("no CUDA device: skipped\n"); return 77; }
            (void)cudaDeviceGetAttribute(&cmaj, cudaDevAttrComputeCapabilityMajor, 0);
            (void)cudaDeviceGetAttribute(&cmin, cudaDevAttrComputeCapabilityMinor, 0);
            if (strata::cc_major_of(cmaj) != 7 || strata::cc_minor_of(cmin) != 5) { std::printf("--turing: not a compute capability 7.5 card (and no STRATA_EMULATE_CC=75): skipped\n"); return 77; }
        }
#ifdef _WIN32
        if (unset_pf) _putenv_s("STRATA_PF_FUSED", ""); else _putenv_s("STRATA_PF_FUSED", "1");   // (an empty value removes it)
        (void) no_kq;   // (Windows: the K-quant switch is not set here)
#else
        if (unset_pf) unsetenv("STRATA_PF_FUSED"); else setenv("STRATA_PF_FUSED", "1", 1);
        if (!no_kq) setenv("STRATA_PF_FUSED_KQ", "1", 1);   // (the HIP build's Q4_K / Q5_K / Q5_1 / Q8_0 pairs)
        setenv("STRATA_PF_FUSED_Q50", "1", 1);  // (gfx12's Q5_0 down pairs)
#endif
        int n = 0;
        if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) { std::printf("no CUDA device: skipped\n"); return 77; }
        // gfx12: only the native kernels exist (fused::available() is the Q2_0 pack's), so they decide there
        if (!fused::available() && !fused::native_supported(GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ4_NL)) {
            std::printf("the fused kernels need sm_80 or newer (or gfx11 / gfx12 matrix cores): skipped\n");
            return 77;
        }
        // --no-kq (the STRATA_PF_FUSED_Q8D entry): a device or build where the i-quant / Q8_0 pairs are not covered without the K-quant switch
        // (gfx11, or the switch unset) skips instead of failing
        // (with STRATA_PF_FUSED_Q8GU=1 the probe is the Q8_0 / Q8_0 pair: the Q8GU entry asks the same of its own switch)
        const char* q8gu_env = std::getenv("STRATA_PF_FUSED_Q8GU");
        const bool probe_q8gu = q8gu_env != nullptr && q8gu_env[0] == '1';
        if (no_kq && !fused::native_supported(probe_q8gu ? GGML_TYPE_Q8_0 : GGML_TYPE_IQ3_S, GGML_TYPE_Q8_0)) {
            std::printf("--no-kq: the %s pairs are not covered here without STRATA_PF_FUSED_KQ (skipped)\n", probe_q8gu ? "Q8_0 / Q8_0" : "i-quant / Q8_0");
            return 77;
        }
#if defined(__HIPCC__)
        // the trellis pairs on HIP are gfx12's (STRATA_PF_FUSED_TQ=1): another AMD card skips the _tq / _tqh entries instead of failing; on gfx12
        // the pairs must be covered (a host rule that does not take them fails below)
        const char* only_tq = nullptr;
        for (int i = 1; i < argc; ++i)
            if (std::strncmp(argv[i], "--only=", 7) == 0) only_tq = argv[i] + 7;
        if (only_tq != nullptr && std::strstr("TQK6 + TQK7 TQ2_T + TQ2_T Q6_K + Q8_0", only_tq) != nullptr) {   // (and the Q6_K pair: STRATA_PF_FUSED_Q6K=1 is gfx12's too)
            cudaDeviceProp prop{};
            // the trellis pairs also run on the gfx11 cards the host rule gives them (fused_tq_hip.hpp: gfx1151 by STRATA_PF_TQ_G1151, gfx1100-1102 by
            // STRATA_PF_TQ_G11, #6067): checked there instead of skipped when the rule takes both pairs
            const bool tq_here = std::strstr("Q6_K + Q8_0", only_tq) == nullptr &&
                                 fused::native_supported((ggml_type) 145, (ggml_type) 146) && fused::native_supported((ggml_type) 144, (ggml_type) 144);
            if (!tq_here && cudaGetDeviceProperties(&prop, 0) == cudaSuccess && std::strncmp(prop.gcnArchName, "gfx12", 5) != 0) {
                std::printf("the trellis / Q6_K pairs: gfx12 only on HIP (%s: skipped)\n", prop.gcnArchName);
                return 77;
            }
        }
#endif
        // with STRATA_PF_FUSED unset nothing is set up below sm_80 (Turing's pair is STRATA_PF_FUSED=1 STRATA_PF_FUSED_SM75=1's)
        if (unset_pf) {
            int major = 0;
            (void)cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0);
            if (strata::cc_major_of(major) < 8) { std::printf("STRATA_PF_FUSED unset: nothing is set up below sm_80 (skipped)\n"); return 77; }
        }
        // the opt-in kernel sets (STRATA_PF_FUSED_NT=256, _F16=1, _WS=1): a card that cannot set them up (shared memory,
        // occupancy) falls back to the 512-thread kernels, and a run of those would pass for the wrong kernels - skip it
        {
            const char* nt = std::getenv("STRATA_PF_FUSED_NT");
            const char* f16 = std::getenv("STRATA_PF_FUSED_F16");
            const char* ws = std::getenv("STRATA_PF_FUSED_WS");
            const bool asked = (nt && std::atoi(nt) == 256) || (f16 && f16[0] == '1') || (ws && ws[0] == '1');
            if (asked && !fused::native_wide()) {
                std::printf("STRATA_PF_FUSED_NT / _F16 / _WS: those kernels are not set up on this device (skipped)\n");
                return 77;
            }
        }
        if (!mmq::built()) std::printf("no MMQ in this build: the fused path against the references alone\n");
        const std::vector<Pair> pairs = {
            {GGML_TYPE_IQ2_S, GGML_TYPE_Q2_0, "IQ2_S / Q2_0"},       {GGML_TYPE_IQ2_XXS, GGML_TYPE_Q2_0, "IQ2_XXS / Q2_0"},
            {GGML_TYPE_IQ2_XS, GGML_TYPE_IQ4_NL, "IQ2_XS / IQ4_NL"}, {GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ4_NL, "IQ3_XXS / IQ4_NL"},
            {GGML_TYPE_IQ3_S, GGML_TYPE_IQ4_NL, "IQ3_S / IQ4_NL"},   {GGML_TYPE_IQ4_XS, GGML_TYPE_Q2_0, "IQ4_XS / Q2_0"},
            // (HIP only) UD-Q4_K_XL's: 47 layers Q4_K / Q5_1, 4 Q4_K / Q8_0, and the one Q5_K layer
            {GGML_TYPE_Q4_K, GGML_TYPE_Q5_1, "Q4_K / Q5_1"},         {GGML_TYPE_Q4_K, GGML_TYPE_Q8_0, "Q4_K / Q8_0"},
            {GGML_TYPE_Q5_K, GGML_TYPE_Q5_1, "Q5_K / Q5_1"},         {GGML_TYPE_Q5_K, GGML_TYPE_Q8_0, "Q5_K / Q8_0"},
            // the Coder IQ1_M pack's other pairs (appended: the default timing set takes pairs 0, 1, 4, 3 by index)
            {GGML_TYPE_IQ2_S, GGML_TYPE_IQ4_NL, "IQ2_S / IQ4_NL"},   {GGML_TYPE_IQ3_XXS, GGML_TYPE_Q2_0, "IQ3_XXS / Q2_0"},
            {GGML_TYPE_IQ3_S, GGML_TYPE_Q2_0, "IQ3_S / Q2_0"},       {GGML_TYPE_IQ4_XS, GGML_TYPE_IQ4_NL, "IQ4_XS / IQ4_NL"},
            // UD-IQ4_XS-v31's Q5_0 down layers (STRATA_PF_FUSED_Q50=1: HIP gfx12, and CUDA sm_80+ since phase 4 step 1; checked against the reference, the build has no Q5_0 MMQ)
            {GGML_TYPE_IQ3_XXS, GGML_TYPE_Q5_0, "IQ3_XXS / Q5_0"},   {GGML_TYPE_IQ4_XS, GGML_TYPE_Q5_0, "IQ4_XS / Q5_0"},
            // the canonical Q2_0 pack (gate/up and down Q2_0; CUDA)
            {GGML_TYPE_Q2_0, GGML_TYPE_Q2_0, "Q2_0 / Q2_0"},
            // the pinned UD-IQ4_XS's Q8_0 down layers (IQ3_S / Q8_0 4, IQ4_XS / Q8_0 1): STRATA_PF_FUSED_Q8D=1 on CUDA sm_80+ (opt-in)
            {GGML_TYPE_IQ3_S, GGML_TYPE_Q8_0, "IQ3_S / Q8_0"},       {GGML_TYPE_IQ4_XS, GGML_TYPE_Q8_0, "IQ4_XS / Q8_0"},
            // the Q8_0 set's layers (and UD-Q6_K_XL's one Q8_0 layer): STRATA_PF_FUSED_Q8GU=1 on CUDA sm_80+ (opt-in)
            {GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, "Q8_0 / Q8_0"},
            // UD-Q6_K_XL's layers (and UD-Q5_K_XL's one Q6_K layer): STRATA_PF_FUSED_Q6K=1 on CUDA sm_80+ (opt-in); MMQ = the K-quant library.
            // Named with "+" so the _kq entry's --only="K / Q" does not take it
            {GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, "Q6_K + Q8_0"},
            // Gyro-S (TQK6 gate/up, TQK7 down) and Gyro-M (TQ2_T both): STRATA_PF_FUSED_TQ=1 on CUDA sm_80+ (opt-in); MMQ = the overlay's trellis
            // instances; the ids are agentionai's (the pinned ggml.h has no enumerators for them)
            {(ggml_type) 145, (ggml_type) 146, "TQK6 + TQK7"},       {(ggml_type) 144, (ggml_type) 144, "TQ2_T + TQ2_T"},
            {GGML_TYPE_IQ3_S, GGML_TYPE_IQ2_XXS, "IQ down IQ2_XXS"},
            {GGML_TYPE_IQ3_S, GGML_TYPE_IQ2_XS, "IQ down IQ2_XS"},
            {GGML_TYPE_IQ3_S, GGML_TYPE_IQ2_S, "IQ down IQ2_S"},
            {GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_XXS, "IQ down IQ3_XXS"},
            {GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_S, "IQ down IQ3_S"},
            // NVFP4 (ModelOpt packs: gate/up and down NVFP4, the blob's tail = the per-expert scales); STRATA_PF_FUSED=1 as the test sets it; CUDA sm_80+; against the reference alone
            {GGML_TYPE_NVFP4, GGML_TYPE_NVFP4, "NVFP4 / NVFP4"}};
        const char* only = nullptr;   // --only=NAME: the pairs whose name contains NAME
        for (int i = 1; i < argc; ++i)
            if (std::strncmp(argv[i], "--only=", 7) == 0) only = argv[i] + 7;
        bool timing = true, ref = true;   // --no-timing, --no-ref: skip a part
        bool edge = false;                // --edge: the tails and tile boundaries (a handful of tokens, one token, 130 / 517 / 640) of the Q5_0 pairs, for every pair
        std::vector<int> chunks = {2048, 3584, 8192};   // --chunks=A,B: the timing part's chunk sizes
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--no-timing") == 0) timing = false;
            if (std::strcmp(argv[i], "--no-ref") == 0) ref = false;
            if (std::strcmp(argv[i], "--edge") == 0) edge = true;
            if (std::strncmp(argv[i], "--blob-shift=", 13) == 0) g_blob_shift = std::atoi(argv[i] + 13);
            if (std::strncmp(argv[i], "--host-blobs=", 13) == 0) g_host_blobs = std::atoi(argv[i] + 13);
            if (std::strcmp(argv[i], "--expect-fallback") == 0) g_expect_fallback = 1;
            if (std::strcmp(argv[i], "--expect-no-fallback") == 0) g_expect_fallback = -1;
            if (std::strcmp(argv[i], "--folded") == 0) g_folded = true;   // (the trellis pairs as Hadamard-folded experts: see g_folded)
            if (std::strncmp(argv[i], "--chunks=", 9) == 0) {
                chunks.clear();
                for (const char* c = argv[i] + 9; *c;) {
                    chunks.push_back(std::atoi(c));
                    while (*c && *c != ',') ++c;
                    if (*c == ',') ++c;
                }
            }
        }
        int pairs_run = 0;   // (the pairs whose kernels this device has; --turing insists on at least one)
        cudaStream_t s = nullptr;
        ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "stream");
        bool bits = false, f16a_fast = false, iq3_i8tc = false, iq_int8_2cta = false, e4m3_fp16acc = false, e4m3_async_dm16 = false;
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--bits-staged") == 0) bits = true;
            if (std::strcmp(argv[i], "--f16a-fast") == 0) f16a_fast = true;
            if (std::strcmp(argv[i], "--iq3-i8tc") == 0) iq3_i8tc = true;
            if (std::strcmp(argv[i], "--iq-int8-2cta") == 0) iq_int8_2cta = true;
            if (std::strcmp(argv[i], "--e4m3-fp16acc") == 0) e4m3_fp16acc = true;
            if (std::strcmp(argv[i], "--e4m3-async-dm16") == 0) e4m3_async_dm16 = true;
        }
#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__)
        if (f16a_fast) {
            f16a_fast_part(timing, only, s);
            ck(cudaStreamDestroy(s), "destroy");
            std::printf("prefill fused MoE F16A_FAST parity passed\n");
            return 0;
        }
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
        if (iq3_i8tc) {
            bool racecheck_smoke = false;
            for (int i = 1; i < argc; ++i) {
                if (std::strcmp(argv[i], "--racecheck-smoke") == 0) racecheck_smoke = true;
            }
            iq3_i8tc_part(timing, only, racecheck_smoke, s);
            ck(cudaStreamDestroy(s), "destroy");
            std::printf("prefill fused MoE IQ3_I8TC parity passed\n");
            return 0;
        }
        if (iq_int8_2cta) {
            bool racecheck_smoke = false;
            for (int i = 1; i < argc; ++i) {
                if (std::strcmp(argv[i], "--racecheck-smoke") == 0) racecheck_smoke = true;
            }
            iq_int8_2cta_part(timing, only, racecheck_smoke, s);
            ck(cudaStreamDestroy(s), "destroy");
            std::printf("prefill fused MoE IQ_INT8_2CTA parity passed\n");
            return 0;
        }
        if (e4m3_fp16acc) {
            bool racecheck_smoke = false;
            for (int i = 1; i < argc; ++i) {
                if (std::strcmp(argv[i], "--racecheck-smoke") == 0) racecheck_smoke = true;
            }
            const int rc = e4m3_fp16acc_part(timing, only, racecheck_smoke, s);
            ck(cudaStreamDestroy(s), "destroy");
            if (rc == 0) std::printf("prefill fused MoE E4M3_FP16ACC parity passed\n");
            return rc;
        }
        if (e4m3_async_dm16) {
            bool racecheck_smoke = false;
            for (int i = 1; i < argc; ++i) {
                if (std::strcmp(argv[i], "--racecheck-smoke") == 0) racecheck_smoke = true;
            }
            const int rc = e4m3_async_dm16_part(timing, only, racecheck_smoke, s);
            ck(cudaStreamDestroy(s), "destroy");
            if (rc == 0) std::printf("prefill fused MoE E4M3_ASYNC DM16 parity passed\n");
            return rc;
        }
#endif
#endif
        if (bits) {   // see bits_staged: tails (1, 33, 130, 517 tokens), a tile boundary and a real chunk
            if (!only) throw std::runtime_error("--bits-staged needs --only=NAME");
            std::vector<Pair> sel;
            for (const Pair& p : pairs) {
                if (std::string(p.name).find(only) == std::string::npos) continue;
                if (!fused::native_supported((int) p.gu, (int) p.d)) throw std::runtime_error(std::string(p.name) + ": not covered by the native kernels");
                sel.push_back(p);
            }
            if (sel.empty()) throw std::runtime_error("--bits-staged: no pair matches --only");
            bits_staged(sel, {1, 33, 130, 517, 640, 2048}, 64, s);
            ck(cudaStreamDestroy(s), "destroy");
            std::printf("prefill fused MoE (native formats) staged-vs-unstaged bit identity passed\n");
            return 0;
        }
        for (const Pair& p : pairs) {
            if (only ? std::string(p.name).find(only) == std::string::npos : p.gu == GGML_TYPE_Q4_K || p.gu == GGML_TYPE_Q5_K) continue;
            // the i-quant / Q8_0 and Q8_0 / Q8_0 pairs run only when --only names them (ctest prefill_fused_iq_test_q8d / _q8gu), so every
            // other entry runs what it ran
            if (!only && (signed_iq_down(p.d) || (p.d == GGML_TYPE_Q8_0 && !kq_gu(p)) || tq_type(p.gu) || nvfp4_pair(p))) continue;   // (and the trellis pairs: _tq; the NVFP4 pair: _nvfp4)
            if (!fused::native_supported((int) p.gu, (int) p.d)) {
                // the Q2_0 / Q2_0 pair is the Turing opt-in's (STRATA_PF_FUSED_SM75=1; the only pair set up there) or, on sm_80+,
                // STRATA_PF_FUSED_Q2N=1's: skip what this device does not take (--only=NAME still insists)
                const bool turing_pair = p.gu == GGML_TYPE_Q2_0 && p.d == GGML_TYPE_Q2_0;
                const bool q50_pair = p.d == GGML_TYPE_Q5_0;   // (STRATA_PF_FUSED_Q50=1 only: off by default on CUDA and gfx12)
                int major = 0;
                (void)cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0);
                major = strata::cc_major_of(major);   // (STRATA_EMULATE_CC=75 on a bigger card: the pairs Turing has no kernels for are skipped as on the real card)
                if ((major < 8 || turing_pair || q50_pair) && (!only || turing_only)) { std::printf("%s: not set up on this device (skipped)\n", p.name); continue; }
                throw std::runtime_error(std::string(p.name) + ": not covered by the native kernels");
            }
            ++pairs_run;
            const char* san_env = std::getenv("STRATA_SANITIZER_MODE");
            const bool sanitizer_mode = san_env != nullptr && std::strcmp(san_env, "1") == 0;
            if (ref && !sanitizer_mode) reference_part(p, s);
            // Q5_0 down (round 0217): tails and boundaries - a handful of tokens, one token, a tile's edge (63, 65 rows an expert is not controlled, the counts follow the routing)
            if (ref && (p.d == GGML_TYPE_Q5_0 || edge)) {
                reference_part(p, s, 33, 16, 5);
                reference_part(p, s, 1, 16, -1);
                reference_part(p, s, 130, 32, 77);
                if (!sanitizer_mode) {
                    reference_part(p, s, 517, 32, 300);
                    if (edge) reference_part(p, s, 640, 16, 300);   // five 64-row tiles an expert: the paired-tile (128-row) kernels
                }
            } else if (ref && sanitizer_mode) {
                reference_part(p, s, 33, 16, 5);
            }
        }
        if (turing_only && pairs_run == 0) throw std::runtime_error("--turing: no pair has kernels on this device (the Turing set was not set up)");
        if (timing) {
            // the IQ2_XS pack's layers (34 of 48 IQ2_S / Q2_0, 11 IQ2_XXS / Q2_0), the IQ3_S pack's most common, IQ3_XXS's
            for (const Pair& p : only ? pairs : std::vector<Pair>{pairs[0], pairs[1], pairs[4], pairs[3]}) {
                if (only && std::string(p.name).find(only) == std::string::npos) continue;
                if (!fused::native_supported((int) p.gu, (int) p.d)) continue;   // (Turing: the Q2_0 pair and the i-quant pairs the Turing set takes)
                for (int T : chunks) timing_part(p, T, s);
            }
        }
        ck(cudaStreamDestroy(s), "destroy");
        std::printf("prefill fused MoE (native formats) parity passed\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "prefill fused MoE (native formats) parity failed: %s\n", e.what());
        return 1;
    }
}
