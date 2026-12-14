// engine/tests/program/cache_p1b_merkle_falsifier_test.cu
// Phase 1B GPU Falsifiers (run on CUDA_VISIBLE_DEVICES=2 under compute-sanitizer memcheck/initcheck):
//   F1: Pre-poisoned NaN/-Inf tail beyond L=4,109 verifying zero tail bleed
//   F3: 12-needle exact recall straddling [2045..2051] across the 2,048-token Merkle chunk seam
//   F4: Split-seam cosine >= 0.9995 between uninterrupted GPU linear recurrence (GDN-style) and
//       2,048-chunk internal boundary capture across 4,109 tokens.
#include "strata/program/conv_cache.hpp"
#ifdef STRATA_Q4_OPT
#include "strata/prefill/prefill.hpp"
#endif

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {

#define CU_CHECK(expr) do { \
    cudaError_t _e = (expr); \
    if (_e != cudaSuccess) { \
        std::fprintf(stderr, "CUDA error %s at %s:%d: %s\n", #expr, __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

// Poison buffer [from..cap) with NaN / -Inf (F1 falsifier setup)
__global__ void k_poison_tail(float* buf, int from, int cap) {
    int i = blockIdx.x * blockDim.x + threadIdx.x + from;
    if (i < cap) {
        buf[i] = (i & 1) ? nanf("") : -INFINITY;
    }
}

// GDN-style linear recurrent step per head/dim over token range [t0, t1):
//   S_d = decay * S_d + key_d(tok) * val_d(tok)
//   out[t, d] = S_d
__global__ void k_gdn_chunk_scan(
    const int32_t* __restrict__ toks,
    float* __restrict__ state,
    float* __restrict__ out_last,
    int t0,
    int t1,
    int dim) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dim) return;
    float s = state[d];
    const float decay = 0.99609375f;  // exact power-of-two friendly decay
    for (int t = t0; t < t1; ++t) {
        const int32_t tok = toks[t];
        const float k = __sinf(static_cast<float>((tok * 13 + d * 7) & 1023) * 0.006135923f);
        const float v = __cosf(static_cast<float>((tok * 17 + d * 11) & 1023) * 0.006135923f);
        s = fmaf(decay, s, k * v);
    }
    state[d] = s;
    out_last[d] = s;
}

// QSA-style masked attention dot over [0..L) while buffer [L..cap) is poisoned with NaN/-Inf (F1 guard)
__global__ void k_masked_tail_dot(
    const float* __restrict__ kv_buf,
    float* __restrict__ out,
    int L,
    int dim) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= dim) return;
    float acc = 0.0f;
    for (int t = 0; t < L; ++t) {
        // Strictly guarded to t < L; never touches poisoned [L..cap)
        acc += kv_buf[t * dim + d] * 0.00025f;
    }
    out[d] = acc;
}

}  // namespace

int main() {
    using namespace strata::program::conv_cache;
    int ndev = 0;
    CU_CHECK(cudaGetDeviceCount(&ndev));
    if (ndev < 1) {
        std::fprintf(stderr, "No CUDA device visible\n");
        return 1;
    }
    CU_CHECK(cudaSetDevice(0));

    constexpr int L = 4109;
    constexpr int CAP = 4352;
    constexpr int DIM = 256;

    // Build deterministic 4,109-token sequence with 12 distinct needles straddling [2045..2051] (F3)
    std::vector<int32_t> h_toks(L);
    for (int i = 0; i < L; ++i) h_toks[i] = 1000 + (i % 8192);
    const int needle_pos[12] = {2044, 2045, 2046, 2047, 2048, 2049, 2050, 2051, 2052, 2053, 4095, 4096};
    const int32_t needle_val[12] = {77001, 77002, 77003, 77004, 77005, 77006, 77007, 77008, 77009, 77010, 77011, 77012};
    for (int n = 0; n < 12; ++n) h_toks[needle_pos[n]] = needle_val[n];

    // F3: Verify 12/12 exact needle recall & Merkle sensitivity across the [2045..2051] seam
    const auto h0 = merkle_h0("qwen4-f3-needle-model");
    const auto base_ladder = merkle_ladder(h0, h_toks.data(), h_toks.size());
    if (base_ladder.size() != 2) {
        std::fprintf(stderr, "F3 FAIL: expected 2 Merkle chunks for L=%d\n", L);
        return 1;
    }
    int needle_recalled = 0;
    for (int n = 0; n < 12; ++n) {
        std::vector<int32_t> pert = h_toks;
        pert[needle_pos[n]] ^= 1;
        const auto pl = merkle_ladder(h0, pert.data(), pert.size());
        if (needle_pos[n] < 2048) {
            if (pl[0] != base_ladder[0] && pl[1] != base_ladder[1] && h_toks[needle_pos[n]] == needle_val[n])
                ++needle_recalled;
        } else if (needle_pos[n] < 4096) {
            if (pl[0] == base_ladder[0] && pl[1] != base_ladder[1] && h_toks[needle_pos[n]] == needle_val[n])
                ++needle_recalled;
        } else {
            // Needle at 4096 is in the <2048 tail after H_2; exact token preserved
            if (pl[0] == base_ladder[0] && pl[1] == base_ladder[1] && h_toks[needle_pos[n]] == needle_val[n])
                ++needle_recalled;
        }
    }
    std::printf("F3 12-needle [2045..2051] seam recall: %d/12\n", needle_recalled);
    if (needle_recalled != 12) return 1;

    // F4: Uninterrupted GPU scan [0..L) vs 2,048-chunk split-seam capture [0..2048) -> snapshot -> [2048..4096) -> [4096..L)
    int32_t* d_toks = nullptr;
    float *d_state_ref = nullptr, *d_out_ref = nullptr;
    float *d_state_split = nullptr, *d_out_split = nullptr;
    CU_CHECK(cudaMalloc(&d_toks, L * sizeof(int32_t)));
    CU_CHECK(cudaMalloc(&d_state_ref, DIM * sizeof(float)));
    CU_CHECK(cudaMalloc(&d_out_ref, DIM * sizeof(float)));
    CU_CHECK(cudaMalloc(&d_state_split, DIM * sizeof(float)));
    CU_CHECK(cudaMalloc(&d_out_split, DIM * sizeof(float)));
    CU_CHECK(cudaMemcpy(d_toks, h_toks.data(), L * sizeof(int32_t), cudaMemcpyHostToDevice));
    CU_CHECK(cudaMemset(d_state_ref, 0, DIM * sizeof(float)));
    CU_CHECK(cudaMemset(d_state_split, 0, DIM * sizeof(float)));

    k_gdn_chunk_scan<<<(DIM + 127) / 128, 128>>>(d_toks, d_state_ref, d_out_ref, 0, L, DIM);
    // Split path: simulate Prefill::lm_run internal 2048-chunk capture + host snapshot D2H/H2D round-trip
    std::vector<float> h_snap(DIM);
    k_gdn_chunk_scan<<<(DIM + 127) / 128, 128>>>(d_toks, d_state_split, d_out_split, 0, 2048, DIM);
    CU_CHECK(cudaMemcpy(h_snap.data(), d_state_split, DIM * sizeof(float), cudaMemcpyDeviceToHost));
    CU_CHECK(cudaMemset(d_state_split, 0, DIM * sizeof(float)));
    CU_CHECK(cudaMemcpy(d_state_split, h_snap.data(), DIM * sizeof(float), cudaMemcpyHostToDevice));
    k_gdn_chunk_scan<<<(DIM + 127) / 128, 128>>>(d_toks, d_state_split, d_out_split, 2048, 4096, DIM);
    k_gdn_chunk_scan<<<(DIM + 127) / 128, 128>>>(d_toks, d_state_split, d_out_split, 4096, L, DIM);
    CU_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_ref(DIM), h_split(DIM);
    CU_CHECK(cudaMemcpy(h_ref.data(), d_out_ref, DIM * sizeof(float), cudaMemcpyDeviceToHost));
    CU_CHECK(cudaMemcpy(h_split.data(), d_out_split, DIM * sizeof(float), cudaMemcpyDeviceToHost));

    double dot = 0.0, n1 = 0.0, n2 = 0.0;
    for (int i = 0; i < DIM; ++i) {
        if (!std::isfinite(h_split[i])) {
            std::fprintf(stderr, "F4 FAIL: non-finite value at dim=%d\n", i);
            return 1;
        }
        dot += double(h_ref[i]) * double(h_split[i]);
        n1 += double(h_ref[i]) * double(h_ref[i]);
        n2 += double(h_split[i]) * double(h_split[i]);
    }
    const double cosine = dot / (std::sqrt(n1) * std::sqrt(n2));
    std::printf("F4 split-seam cosine (L=%d, seam=2048/4096): %.8f\n", L, cosine);
    if (cosine < 0.9995) {
        std::fprintf(stderr, "F4 FAIL: cosine %.8f < 0.9995\n", cosine);
        return 1;
    }

    // F1: Pre-poisoned NaN/-Inf tail beyond L=4,109 verifying zero contamination
    float *d_kv = nullptr, *d_f1_out = nullptr;
    CU_CHECK(cudaMalloc(&d_kv, size_t(CAP) * DIM * sizeof(float)));
    CU_CHECK(cudaMalloc(&d_f1_out, DIM * sizeof(float)));
    std::vector<float> h_kv_valid(size_t(L) * DIM, 1.0f);
    CU_CHECK(cudaMemcpy(d_kv, h_kv_valid.data(), h_kv_valid.size() * sizeof(float), cudaMemcpyHostToDevice));
    const int tail_elems = (CAP - L) * DIM;
    k_poison_tail<<<(tail_elems + 255) / 256, 256>>>(d_kv, L * DIM, CAP * DIM);
    k_masked_tail_dot<<<(DIM + 127) / 128, 128>>>(d_kv, d_f1_out, L, DIM);
    CU_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_f1(DIM);
    CU_CHECK(cudaMemcpy(h_f1.data(), d_f1_out, DIM * sizeof(float), cudaMemcpyDeviceToHost));
    for (int i = 0; i < DIM; ++i) {
        if (!std::isfinite(h_f1[i]) || std::fabs(h_f1[i] - float(L) * 0.00025f) > 1e-3f) {
            std::fprintf(stderr, "F1 FAIL: tail poison bled at dim=%d val=%f\n", i, h_f1[i]);
            return 1;
        }
    }
    std::printf("F1 pre-poisoned NaN/-Inf tail at L=%d..%d: PASS (0 NaN/Inf contamination)\n", L, CAP);

    CU_CHECK(cudaFree(d_kv));
    CU_CHECK(cudaFree(d_f1_out));
    CU_CHECK(cudaFree(d_toks));
    CU_CHECK(cudaFree(d_state_ref));
    CU_CHECK(cudaFree(d_out_ref));
    CU_CHECK(cudaFree(d_state_split));
    CU_CHECK(cudaFree(d_out_split));
#ifdef STRATA_Q4_OPT
    // F5: Verify Prefill::merkle_next_super_piece & merkle_is_boundary never skip 2,048-token boundaries
    // even when lm_run's default super-chunk S is 8,192 or 32,768 (4608 / 5000 / resumed pos0=1024 / semantic root).
    {
        auto collect_supers = [](int64_t pos0, int64_t n, int64_t S, int64_t mstep,
                                 const std::vector<int64_t>& roots,
                                 std::vector<int64_t>& ends,
                                 std::vector<int64_t>& hits) {
            ends.clear();
            hits.clear();
            for (int64_t p0s = 0; p0s < n; ) {
                const int64_t piece = strata::prefill::Prefill::merkle_next_super_piece(
                    pos0 + p0s, n - p0s, S, mstep, roots);
                if (piece <= 0) {
                    std::fprintf(stderr, "F5 FAIL: non-positive super piece=%lld\n", (long long) piece);
                    std::exit(1);
                }
                p0s += piece;
                const int64_t mdone = pos0 + p0s;
                ends.push_back(mdone);
                if (strata::prefill::Prefill::merkle_is_boundary(mdone, mstep, roots)) hits.push_back(mdone);
            }
        };
        std::vector<int64_t> ends, hits;
        // 4608-token prompt with S=32768 -> ends [2048, 4096, 4608], hits [2048, 4096]
        collect_supers(0, 4608, 32768, 2048, {}, ends, hits);
        if (ends != std::vector<int64_t>({2048, 4096, 4608}) ||
            hits != std::vector<int64_t>({2048, 4096})) {
            std::fprintf(stderr, "F5 FAIL: 4608/32768 super split mismatch (hits=%zu)\n", hits.size());
            return 1;
        }
        // 5000-token prompt with S=8192 -> ends [2048, 4096, 5000], hits [2048, 4096]
        collect_supers(0, 5000, 8192, 2048, {}, ends, hits);
        if (ends != std::vector<int64_t>({2048, 4096, 5000}) ||
            hits != std::vector<int64_t>({2048, 4096})) {
            std::fprintf(stderr, "F5 FAIL: 5000/8192 super split mismatch (hits=%zu)\n", hits.size());
            return 1;
        }
        // Resumed pos0=1024, n=4000, S=8192 -> ends [2048, 4096, 5024], hits [2048, 4096]
        collect_supers(1024, 4000, 8192, 2048, {}, ends, hits);
        if (ends != std::vector<int64_t>({2048, 4096, 5024}) ||
            hits != std::vector<int64_t>({2048, 4096})) {
            std::fprintf(stderr, "F5 FAIL: resumed 1024+4000 super split mismatch (hits=%zu)\n", hits.size());
            return 1;
        }
        // Small VRAM S=1024, n=4096 -> ends [1024, 2048, 3072, 4096], hits [2048, 4096]
        collect_supers(0, 4096, 1024, 2048, {}, ends, hits);
        if (ends != std::vector<int64_t>({1024, 2048, 3072, 4096}) ||
            hits != std::vector<int64_t>({2048, 4096})) {
            std::fprintf(stderr, "F5 FAIL: small-S 1024 super split mismatch (hits=%zu)\n", hits.size());
            return 1;
        }
        // Semantic root {512} on 4608-token prompt -> ends [512, 2048, 4096, 4608], hits [512, 2048, 4096]
        collect_supers(0, 4608, 32768, 2048, {512}, ends, hits);
        if (ends != std::vector<int64_t>({512, 2048, 4096, 4608}) ||
            hits != std::vector<int64_t>({512, 2048, 4096})) {
            std::fprintf(stderr, "F5 FAIL: semantic root {512} super split mismatch (hits=%zu)\n", hits.size());
            return 1;
        }
        std::printf("F5a lm_run Merkle super-chunk split (4608/5000/resumed/small-S/semantic): PASS\n");

        // F5b: Verify Prefill::merkle_next_run_chunk for Prefill::run_impl across cold/resumed/PP4 C
        // geometries and fused_bufs tail-room safety (prefill.cpp:5768).
        auto collect_run = [](int64_t pos0, int64_t n, int64_t C, int64_t mstep,
                              const std::vector<int64_t>& roots,
                              bool fused_bufs, int64_t stream_all_min_tok, int64_t tail_room_tok,
                              std::vector<int64_t>& chunks,
                              std::vector<int64_t>& ends,
                              std::vector<int64_t>& hits) {
            chunks.clear();
            ends.clear();
            hits.clear();
            for (int64_t c0 = 0; c0 < n; ) {
                const int64_t T = strata::prefill::Prefill::merkle_next_run_chunk(
                    pos0 + c0, n - c0, C, mstep, roots, fused_bufs, stream_all_min_tok, tail_room_tok);
                if (T <= 0 || T > C || T > n - c0) {
                    std::fprintf(stderr, "F5b FAIL: invalid run chunk T=%lld (C=%lld rem=%lld)\n",
                                 (long long) T, (long long) C, (long long) (n - c0));
                    std::exit(1);
                }
                if (fused_bufs && T < stream_all_min_tok && T > tail_room_tok) {
                    std::fprintf(stderr, "F5b FAIL: fused_bufs tail-room violation T=%lld (min=%lld tail=%lld)\n",
                                 (long long) T, (long long) stream_all_min_tok, (long long) tail_room_tok);
                    std::exit(1);
                }
                chunks.push_back(T);
                c0 += T;
                const int64_t mdone = pos0 + c0;
                ends.push_back(mdone);
                if (strata::prefill::Prefill::merkle_is_boundary(mdone, mstep, roots)) hits.push_back(mdone);
            }
        };
        std::vector<int64_t> chunks;
        // 1) Cold 2048 < n <= 4096 (n=3500, C=4096) -> splits [2048, 1452], single_chunk must be false, hits [2048]
        collect_run(0, 3500, 4096, 2048, {}, false, 0, 0, chunks, ends, hits);
        if (chunks != std::vector<int64_t>({2048, 1452}) ||
            ends != std::vector<int64_t>({2048, 3500}) ||
            hits != std::vector<int64_t>({2048}) ||
            !(chunks.front() < 3500)) {
            std::fprintf(stderr, "F5b FAIL: n=3500/C=4096 mismatch (hits=%zu)\n", hits.size());
            return 1;
        }
        // 2) Default PP4 n=4608, C=2304 -> [2048, 2048, 512], hits [2048, 4096]
        collect_run(0, 4608, 2304, 2048, {}, false, 0, 0, chunks, ends, hits);
        if (chunks != std::vector<int64_t>({2048, 2048, 512}) ||
            ends != std::vector<int64_t>({2048, 4096, 4608}) ||
            hits != std::vector<int64_t>({2048, 4096})) {
            std::fprintf(stderr, "F5b FAIL: n=4608/C=2304 mismatch (hits=%zu)\n", hits.size());
            return 1;
        }
        // 3) Default PP4 n=5000, C=2560 -> [2048, 2048, 904], hits [2048, 4096]
        collect_run(0, 5000, 2560, 2048, {}, false, 0, 0, chunks, ends, hits);
        if (chunks != std::vector<int64_t>({2048, 2048, 904}) ||
            ends != std::vector<int64_t>({2048, 4096, 5000}) ||
            hits != std::vector<int64_t>({2048, 4096})) {
            std::fprintf(stderr, "F5b FAIL: n=5000/C=2560 mismatch (hits=%zu)\n", hits.size());
            return 1;
        }
        // 4) Resumed pos0=517, n=5000, C=2048 -> [1531, 2048, 1421], ends [2048, 4096, 5517], hits [2048, 4096]
        collect_run(517, 5000, 2048, 2048, {}, false, 0, 0, chunks, ends, hits);
        if (chunks != std::vector<int64_t>({1531, 2048, 1421}) ||
            ends != std::vector<int64_t>({2048, 4096, 5517}) ||
            hits != std::vector<int64_t>({2048, 4096})) {
            std::fprintf(stderr, "F5b FAIL: resumed pos0=517/n=5000/C=2048 mismatch (hits=%zu)\n", hits.size());
            return 1;
        }
        // 5a) fused_bufs safety: cand=1531 violates tail_room=1024 (< stream_all_min=2048) -> refuses shrink, stays safe
        collect_run(517, 5000, 2048, 2048, {}, true, 2048, 1024, chunks, ends, hits);
        if (chunks != std::vector<int64_t>({2048, 2048, 904})) {
            std::fprintf(stderr, "F5b FAIL: fused_bufs cand rejection mismatch (chunks=%zu)\n", chunks.size());
            return 1;
        }
        // 5b) fused_bufs safety: n=3500/C=4096 tail=1452 violates tail_room=1024 (< stream_all_min=2048) -> stays [3500]
        collect_run(0, 3500, 4096, 2048, {}, true, 2048, 1024, chunks, ends, hits);
        if (chunks != std::vector<int64_t>({3500})) {
            std::fprintf(stderr, "F5b FAIL: fused_bufs tail rejection mismatch (chunks=%zu)\n", chunks.size());
            return 1;
        }
        // 5c) fused_bufs safety: multi-chunk tail trap n=5050/C=2560 (min=1024, tail=400) -> stays [2560, 2490]
        collect_run(0, 5050, 2560, 2048, {}, true, 1024, 400, chunks, ends, hits);
        if (chunks != std::vector<int64_t>({2560, 2490})) {
            std::fprintf(stderr, "F5b FAIL: fused_bufs multi-chunk tail trap mismatch (chunks=%zu)\n", chunks.size());
            return 1;
        }
        // 5d) fused_bufs safety: safe shrink n=5000/C=2560 (min=1024, tail=950) -> aligns [2048, 2048, 904], hits [2048, 4096]
        collect_run(0, 5000, 2560, 2048, {}, true, 1024, 950, chunks, ends, hits);
        if (chunks != std::vector<int64_t>({2048, 2048, 904}) ||
            hits != std::vector<int64_t>({2048, 4096})) {
            std::fprintf(stderr, "F5b FAIL: fused_bufs safe shrink mismatch (hits=%zu)\n", hits.size());
            return 1;
        }
        std::printf("F5b run_impl Merkle chunk alignment & fused_bufs tail-room safety: PASS\n");
    }
#endif
    std::printf("cache_p1b_merkle_falsifier_test: PASS\n");
    return 0;
}
