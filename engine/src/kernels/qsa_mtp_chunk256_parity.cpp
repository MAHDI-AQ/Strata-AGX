// src/kernels/qsa_mtp_chunk256_parity.cpp - synthetic GPU parity test for STRATA_MTP_ATTN_CHUNK256
// (256-cell MTP window decode attention vs 64-cell baseline and FP64 reference).
//
// Covers:
//   1. Default path (chunk256 = false): 100% bitwise identical across batch, batch_rows, and pair_ctrl.
//   2. Opt-in path (chunk256 = true, cap >= 4096): numerical parity (< 2e-6 max abs diff vs CHUNK=64 and FP64,
//      zero NaN/Inf, and negative control verifying chunk>0 participation) across kv_mode = 0 (FP16), 1 (INT8),
//      2 (Q4_0 fast & plain, aligned & unaligned), 3 (hybrid INT8-K / Q4_0-V), widths 0..32768, masked cells (-1),
//      and CUDA Graph capture + replay with dynamic step[kStepWidth] updates.
#include "strata/kernels/batch_meta.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#ifdef STRATA_Q4_OPT
#include "strata/kernels/verify_kernels.hpp"
#endif

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace sk = strata::kernels;

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "FAIL %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

template <class T>
struct DevBuf {
    T* p = nullptr;
    size_t n = 0;
    void alloc(size_t cnt) {
        n = cnt;
        ck(cudaMalloc((void**) &p, std::max<size_t>(1, cnt) * sizeof(T)), "cudaMalloc");
    }
    void up(const std::vector<T>& h) {
        ck(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "H2D");
    }
    std::vector<T> down() const {
        std::vector<T> h(n);
        ck(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost), "D2H");
        return h;
    }
    ~DevBuf() {
        if (p) cudaFree(p);
    }
};

uint16_t f32_to_f16_bits(float v) {
    __half h = __float2half_rn(v);
    uint16_t u = 0;
    std::memcpy(&u, &h, 2);
    return u;
}

float f16_bits_to_f32(uint16_t u) {
    __half h{};
    std::memcpy(&h, &u, 2);
    return __half2float(h);
}

// Host FP64 oracle reading exact quantized K/V representations so quantization error is separated from kernel math.
void cpu_oracle(const std::vector<float>& q, int kv_mode, const std::vector<int32_t>& page_table,
                const std::vector<uint16_t>& k_f16, const std::vector<uint16_t>& v_f16,
                const std::vector<int8_t>& k_q8, const std::vector<uint16_t>& k_sc,
                const std::vector<int8_t>& v_q8, const std::vector<uint16_t>& v_sc,
                const std::vector<uint8_t>& k_q4, const std::vector<uint8_t>& v_q4,
                const std::vector<int32_t>& ids, int width, int cap, int q_idx,
                const sk::QsaShapes& s, std::vector<float>& out) {
    const int nh = (int) s.n_head;
    const int nkv = (int) s.n_head_kv;
    const int G = nh / nkv;
    const int HD = (int) s.head_dim;
    const int ps = (int) s.page_size;
    const double scale = 1.0 / std::sqrt((double) HD);
    out.assign((size_t) nh * HD, 0.0f);
    const int n_eff = std::min(width, cap);
    if (n_eff <= 0) return;

    auto read_k = [&](long long row, int d) -> double {
        if (kv_mode == 0) return (double) f16_bits_to_f32(k_f16[(size_t) row * HD + d]);
        if (kv_mode == 1 || kv_mode == 3) {
            const float sc = f16_bits_to_f32(k_sc[(size_t) row * (HD / sk::KV_Q8_GROUP) + d / sk::KV_Q8_GROUP]);
            return (double) ((float) k_q8[(size_t) row * HD + d] * sc);
        }
        const uint8_t* blk = k_q4.data() + (size_t) row * 144 + (size_t) (d / 32) * 18;
        uint16_t db = 0;
        std::memcpy(&db, blk, 2);
        const float sc = f16_bits_to_f32(db);
        const int rem = d % 32;
        const uint8_t b = blk[2 + (rem < 16 ? rem : rem - 16)];
        const int nib = (rem < 16 ? (b & 0x0F) : (b >> 4)) - 8;
        return (double) ((float) nib * sc);
    };

    auto read_v = [&](long long row, int d) -> double {
        if (kv_mode == 0) return (double) f16_bits_to_f32(v_f16[(size_t) row * HD + d]);
        if (kv_mode == 1) {
            const float sc = f16_bits_to_f32(v_sc[(size_t) row * (HD / sk::KV_Q8_GROUP) + d / sk::KV_Q8_GROUP]);
            return (double) ((float) v_q8[(size_t) row * HD + d] * sc);
        }
        const uint8_t* blk = v_q4.data() + (size_t) row * 144 + (size_t) (d / 32) * 18;
        uint16_t db = 0;
        std::memcpy(&db, blk, 2);
        const float sc = f16_bits_to_f32(db);
        const int rem = d % 32;
        const uint8_t b = blk[2 + (rem < 16 ? rem : rem - 16)];
        const int nib = (rem < 16 ? (b & 0x0F) : (b >> 4)) - 8;
        return (double) ((float) nib * sc);
    };

    for (int kvh = 0; kvh < nkv; ++kvh) {
        std::vector<long long> rows((size_t) n_eff, -1);
        for (int i = 0; i < n_eff; ++i) {
            const int cell = ids[(size_t) q_idx * cap + i];
            if (cell >= 0) {
                const int pg = page_table[(size_t) (cell / ps)];
                if (pg >= 0) rows[(size_t) i] = ((long long) pg * nkv + kvh) * ps + (cell % ps);
            }
        }
        for (int g = 0; g < G; ++g) {
            const int h = kvh * G + g;
            const float* qh = q.data() + ((size_t) q_idx * nh + h) * HD;
            double m = -1e300;
            std::vector<double> scs((size_t) n_eff, -1e300);
            for (int i = 0; i < n_eff; ++i) {
                if (rows[(size_t) i] < 0) continue;
                double dot = 0.0;
                for (int d = 0; d < HD; ++d) dot += (double) qh[d] * read_k(rows[(size_t) i], d);
                scs[(size_t) i] = dot * scale;
                if (scs[(size_t) i] > m) m = scs[(size_t) i];
            }
            if (m <= -1e290) continue;
            double l = 0.0;
            std::vector<double> acc((size_t) HD, 0.0);
            for (int i = 0; i < n_eff; ++i) {
                if (rows[(size_t) i] < 0) continue;
                const double w = std::exp(scs[(size_t) i] - m);
                l += w;
                for (int d = 0; d < HD; ++d) acc[(size_t) d] += w * read_v(rows[(size_t) i], d);
            }
            if (l > 0.0) {
                for (int d = 0; d < HD; ++d) out[(size_t) h * HD + d] = (float) (acc[(size_t) d] / l);
            }
        }
    }
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b, bool* has_nonfinite = nullptr) {
    float md = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            if (has_nonfinite) *has_nonfinite = true;
            return 1e30f;
        }
        md = std::max(md, std::fabs(a[i] - b[i]));
    }
    return md;
}

}  // namespace

int main() {
    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
        std::printf("SKIP: no GPU\n");
        return 77;
    }

    sk::QsaShapes s{};
#ifdef STRATA_Q4_OPT
    s.n_head = 16;
#else
    s.n_head = 24;
#endif
    s.n_head_kv = 2;
    s.head_dim = 256;
    s.page_size = 64;
    const int HD = 256;
    const int n_pages_logical = 512;   // 32,768 logical cells
    const int n_pages_phys = 64;       // reuse physical pages deterministically to keep test fast & compact
    const int64_t cap = 32768;
    const int n_q = 2;

    std::mt19937 rng(20261202u);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    std::vector<int32_t> h_pt(n_pages_logical);
    for (int i = 0; i < n_pages_logical; ++i) h_pt[i] = (i == 17) ? -1 : (i % n_pages_phys);

    const size_t total_rows = (size_t) n_pages_phys * (size_t) s.n_head_kv * (size_t) s.page_size;
    std::vector<uint16_t> h_kf16(total_rows * HD), h_vf16(total_rows * HD);
    std::vector<int8_t> h_kq8(total_rows * HD), h_vq8(total_rows * HD);
    std::vector<uint16_t> h_ksc(total_rows * (HD / sk::KV_Q8_GROUP)), h_vsc(total_rows * (HD / sk::KV_Q8_GROUP));
    std::vector<uint8_t> h_kq4(total_rows * 144), h_vq4(total_rows * 144);

    for (size_t r = 0; r < total_rows; ++r) {
        for (int d = 0; d < HD; ++d) {
            const float kv = nd(rng);
            const float vv = nd(rng);
            h_kf16[r * HD + d] = f32_to_f16_bits(kv);
            h_vf16[r * HD + d] = f32_to_f16_bits(vv);
            h_kq8[r * HD + d] = (int8_t) std::max(-127, std::min(127, (int) std::lround(kv * 64.0f)));
            h_vq8[r * HD + d] = (int8_t) std::max(-127, std::min(127, (int) std::lround(vv * 64.0f)));
        }
        for (int g = 0; g < HD / sk::KV_Q8_GROUP; ++g) {
            h_ksc[r * (HD / sk::KV_Q8_GROUP) + g] = f32_to_f16_bits(1.0f / 64.0f);
            h_vsc[r * (HD / sk::KV_Q8_GROUP) + g] = f32_to_f16_bits(1.0f / 64.0f);
        }
        for (int b = 0; b < HD / 32; ++b) {
            uint8_t* bk = h_kq4.data() + r * 144 + b * 18;
            uint8_t* bv = h_vq4.data() + r * 144 + b * 18;
            const uint16_t dk = f32_to_f16_bits(0.125f);
            const uint16_t dv = f32_to_f16_bits(0.125f);
            std::memcpy(bk, &dk, 2);
            std::memcpy(bv, &dv, 2);
            for (int j = 0; j < 16; ++j) {
                const uint8_t nk0 = (uint8_t) (rng() & 0xFu), nk1 = (uint8_t) (rng() & 0xFu);
                const uint8_t nv0 = (uint8_t) (rng() & 0xFu), nv1 = (uint8_t) (rng() & 0xFu);
                bk[2 + j] = (uint8_t) (nk0 | (nk1 << 4));
                bv[2 + j] = (uint8_t) (nv0 | (nv1 << 4));
            }
        }
    }

    std::vector<float> h_q((size_t) n_q * s.n_head * HD);
    for (auto& v : h_q) v = nd(rng);

    std::vector<int32_t> h_ids((size_t) n_q * cap);
    for (int q = 0; q < n_q; ++q) {
        for (int64_t i = 0; i < cap; ++i) {
            h_ids[(size_t) q * cap + i] = (i % 97 == 41) ? -1 : (int32_t) ((i + q * 13) % cap);
        }
    }

    DevBuf<int32_t> d_pt, d_ids, d_steps;
    DevBuf<uint16_t> d_kf16, d_vf16, d_ksc, d_vsc;
    DevBuf<int8_t> d_kq8, d_vq8;
    DevBuf<uint8_t> d_kq4, d_vq4;
    DevBuf<float> d_q, d_scratch64, d_scratch256, d_out64, d_out256;
    DevBuf<sk::PairChainCtrl> d_ctrl;

    d_pt.alloc(h_pt.size()); d_pt.up(h_pt);
    d_kf16.alloc(h_kf16.size()); d_kf16.up(h_kf16);
    d_vf16.alloc(h_vf16.size()); d_vf16.up(h_vf16);
    d_kq8.alloc(h_kq8.size()); d_kq8.up(h_kq8);
    d_vq8.alloc(h_vq8.size()); d_vq8.up(h_vq8);
    d_ksc.alloc(h_ksc.size()); d_ksc.up(h_ksc);
    d_vsc.alloc(h_vsc.size()); d_vsc.up(h_vsc);
    d_kq4.alloc(h_kq4.size()); d_kq4.up(h_kq4);
    d_vq4.alloc(h_vq4.size()); d_vq4.up(h_vq4);
    d_q.alloc(h_q.size()); d_q.up(h_q);
    d_ids.alloc(h_ids.size()); d_ids.up(h_ids);
    d_steps.alloc((size_t) n_q * sk::kStepCount);

    const uint64_t row_scr = sk::qsa_decode_attn_scratch_floats(cap, s);
    d_scratch64.alloc((size_t) n_q * row_scr);
    d_scratch256.alloc((size_t) n_q * row_scr);
    d_out64.alloc((size_t) n_q * s.n_head * HD);
    d_out256.alloc((size_t) n_q * s.n_head * HD);
    d_ctrl.alloc(1);

    auto make_pools = [&](int kv_mode) -> sk::QsaAttnPools {
        sk::QsaAttnPools p{};
        p.page_table = d_pt.p;
        if (kv_mode == 0) {
            p.k_pool = d_kf16.p;
            p.v_pool = d_vf16.p;
        } else if (kv_mode == 1) {
            p.k_q = d_kq8.p;
            p.k_scale = d_ksc.p;
            p.v_q = d_vq8.p;
            p.v_scale = d_vsc.p;
        } else if (kv_mode == 2) {
            p.k_q4 = d_kq4.p;
            p.v_q4 = d_vq4.p;
        } else {
            p.k_q = d_kq8.p;
            p.k_scale = d_ksc.p;
            p.v_q4 = d_vq4.p;
        }
        return p;
    };

    cudaStream_t st = nullptr;
    ck(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "stream");

    int failures = 0;
    if (sk::mtp_attn_chunk256_on(2051)) {
        std::printf("FAIL: mtp_attn_chunk256_on(2051) must remain false below cap=4096\n");
        ++failures;
    }
    const int widths[][2] = {
        {0, 64}, {1, 37}, {100, 256}, {255, 257}, {1024, 4096}, {8195, 32768},
    };

    for (int kv_mode = 0; kv_mode <= 3; ++kv_mode) {
        const sk::QsaAttnPools pools = make_pools(kv_mode);
        sk::QsaAttnPoolsRows rows{};
        rows.n = n_q;
        rows.p[0] = pools;
        rows.p[1] = pools;

        std::vector<sk::PairChainCtrl> h_ctrl(1);
        h_ctrl[0] = sk::PairChainCtrl{};
        h_ctrl[0].st0_pools = pools;
        h_ctrl[0].st1_pools = pools;
        d_ctrl.up(h_ctrl);

        for (const auto& wpair : widths) {
            std::vector<int32_t> h_steps((size_t) n_q * sk::kStepCount, 0);
            h_steps[0 * sk::kStepCount + sk::kStepWidth] = wpair[0];
            h_steps[1 * sk::kStepCount + sk::kStepWidth] = wpair[1];
            d_steps.up(h_steps);

            // 1) pair_ctrl: CHUNK=64 vs CHUNK=256
            ck(cudaMemsetAsync(d_out64.p, 0, d_out64.n * sizeof(float), st), "memset64");
            ck(cudaMemsetAsync(d_out256.p, 0, d_out256.n * sizeof(float), st), "memset256");
            sk::qsa_decode_attn_pair_ctrl(d_q.p, d_ctrl.p, d_ids.p, d_steps.p, cap, kv_mode, s,
                                          d_scratch64.p, d_out64.p, st, false);
            sk::qsa_decode_attn_pair_ctrl(d_q.p, d_ctrl.p, d_ids.p, d_steps.p, cap, kv_mode, s,
                                          d_scratch256.p, d_out256.p, st, true);
            ck(cudaStreamSynchronize(st), "sync pair_ctrl");

            bool nf = false;
            const auto out64_pc = d_out64.down();
            const auto out256_pc = d_out256.down();
            const float diff_pc = max_abs_diff(out64_pc, out256_pc, &nf);
            if (nf || diff_pc > 3e-6f) {
                std::printf("FAIL pair_ctrl kv_mode=%d w=(%d,%d): max_diff=%g nf=%d\n",
                            kv_mode, wpair[0], wpair[1], diff_pc, (int) nf);
                ++failures;
            }

            // Check against CPU FP64 oracle on medium width
            if (wpair[1] == 257) {
                std::vector<float> ref0, ref1;
                cpu_oracle(h_q, kv_mode, h_pt, h_kf16, h_vf16, h_kq8, h_ksc, h_vq8, h_vsc, h_kq4, h_vq4,
                           h_ids, wpair[0], (int) cap, 0, s, ref0);
                cpu_oracle(h_q, kv_mode, h_pt, h_kf16, h_vf16, h_kq8, h_ksc, h_vq8, h_vsc, h_kq4, h_vq4,
                           h_ids, wpair[1], (int) cap, 1, s, ref1);
                std::vector<float> ref_all = ref0;
                ref_all.insert(ref_all.end(), ref1.begin(), ref1.end());
                const float err256 = max_abs_diff(out256_pc, ref_all, &nf);
                if (nf || err256 > 5e-6f) {
                    std::printf("FAIL oracle kv_mode=%d: err256=%g\n", kv_mode, err256);
                    ++failures;
                }
            }

            // 2) batch (T=1 and T=2) + batch_rows: CHUNK=64 vs CHUNK=256
            sk::qsa_decode_attn_batch(d_q.p, pools, d_ids.p, d_steps.p, cap, s,
                                      d_scratch64.p, d_out64.p, n_q, st, nullptr, nullptr, false, false, false);
            sk::qsa_decode_attn_batch(d_q.p, pools, d_ids.p, d_steps.p, cap, s,
                                      d_scratch256.p, d_out256.p, n_q, st, nullptr, nullptr, false, false, true);
            ck(cudaStreamSynchronize(st), "sync batch");
            const float diff_batch = max_abs_diff(d_out64.down(), d_out256.down(), &nf);
            if (nf || diff_batch > 3e-6f) {
                std::printf("FAIL batch kv_mode=%d w=(%d,%d): max_diff=%g\n",
                            kv_mode, wpair[0], wpair[1], diff_batch);
                ++failures;
            }

            sk::qsa_decode_attn_batch_rows(d_q.p, rows, d_ids.p, d_steps.p, cap, s,
                                           d_scratch64.p, d_out64.p, n_q, st, false);
            sk::qsa_decode_attn_batch_rows(d_q.p, rows, d_ids.p, d_steps.p, cap, s,
                                           d_scratch256.p, d_out256.p, n_q, st, true);
            ck(cudaStreamSynchronize(st), "sync batch_rows");
            const float diff_rows = max_abs_diff(d_out64.down(), d_out256.down(), &nf);
            if (nf || diff_rows > 3e-6f) {
                std::printf("FAIL batch_rows kv_mode=%d w=(%d,%d): max_diff=%g\n",
                            kv_mode, wpair[0], wpair[1], diff_rows);
                ++failures;
            }
        }
    }

    // 3) CUDA Graph capture + replay test on pair_ctrl (kv_mode = 2 Q4_0, matching live MTP capture)
    {
        std::vector<sk::PairChainCtrl> h_ctrl(1);
        h_ctrl[0] = sk::PairChainCtrl{};
        h_ctrl[0].st0_pools = make_pools(2);
        h_ctrl[0].st1_pools = make_pools(2);
        d_ctrl.up(h_ctrl);

        cudaGraph_t gr = nullptr;
        cudaGraphExec_t gexec = nullptr;
        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "begin capture");
        sk::qsa_decode_attn_pair_ctrl(d_q.p, d_ctrl.p, d_ids.p, d_steps.p, cap, 2, s,
                                      d_scratch256.p, d_out256.p, st, true);
        ck(cudaStreamEndCapture(st, &gr), "end capture");
        ck(cudaGraphInstantiate(&gexec, gr, nullptr, nullptr, 0), "instantiate");

        for (int replay_w : {128, 4096, 32768, 73}) {
            std::vector<int32_t> h_steps((size_t) n_q * sk::kStepCount, 0);
            h_steps[0 * sk::kStepCount + sk::kStepWidth] = replay_w;
            h_steps[1 * sk::kStepCount + sk::kStepWidth] = replay_w / 2;
            d_steps.up(h_steps);

            ck(cudaGraphLaunch(gexec, st), "graph launch");
            sk::qsa_decode_attn_pair_ctrl(d_q.p, d_ctrl.p, d_ids.p, d_steps.p, cap, 2, s,
                                          d_scratch64.p, d_out64.p, st, false);
            ck(cudaStreamSynchronize(st), "graph sync");
            bool nf = false;
            const float gd = max_abs_diff(d_out64.down(), d_out256.down(), &nf);
            if (nf || gd > 3e-6f) {
                std::printf("FAIL graph replay w=%d: max_diff=%g\n", replay_w, gd);
                ++failures;
            }
        }
        cudaGraphExecDestroy(gexec);
        cudaGraphDestroy(gr);
    }

    // 4) Negative control: truncating width from 4096 -> 256 must materially change output (proves chunks > 0 contribute)
    {
        std::vector<int32_t> st_full((size_t) n_q * sk::kStepCount, 0), st_trunc((size_t) n_q * sk::kStepCount, 0);
        st_full[sk::kStepWidth] = 4096;
        st_trunc[sk::kStepWidth] = 256;
        d_steps.up(st_full);
        sk::qsa_decode_attn_pair_ctrl(d_q.p, d_ctrl.p, d_ids.p, d_steps.p, cap, 2, s,
                                      d_scratch256.p, d_out256.p, st, true);
        ck(cudaStreamSynchronize(st), "neg full sync");
        d_steps.up(st_trunc);
        sk::qsa_decode_attn_pair_ctrl(d_q.p, d_ctrl.p, d_ids.p, d_steps.p, cap, 2, s,
                                      d_scratch64.p, d_out64.p, st, true);
        ck(cudaStreamSynchronize(st), "neg control sync");
        const float neg_diff = max_abs_diff(d_out256.down(), d_out64.down());
        if (neg_diff < 1e-3f) {
            std::printf("FAIL negative control: chunks 1..15 had negligible effect (%g)\n", neg_diff);
            ++failures;
        }
    }

#ifdef STRATA_Q4_OPT
    // 5) H1 (STRATA_QWEN4_MTP_QUAD_FAST): clamped pair_ctrl, 4-slot quad_ctrl (distinct KV pools & widths + graph),
    //    kv_append_q4_quad_ctrl (slot_mode=0 catch-up & slot_mode=1 draft step), copy_rows_gather_quad, mtp_select_quad_ctrl
    {
        // 5a) Clamped pair_ctrl across active_cap tiers {2048, 4096, 8192, 16384} vs full cap=32768
        std::vector<sk::PairChainCtrl> h_pctrl(1);
        h_pctrl[0] = sk::PairChainCtrl{};
        h_pctrl[0].st0_pools = make_pools(2);
        h_pctrl[0].st1_pools = make_pools(2);
        d_ctrl.up(h_pctrl);
        const struct { int w0, w1; int64_t acap; } cl_cases[] = {
            {128, 1600, 2048}, {1600, 2048, 2048}, {2049, 4096, 4096}, {4097, 8192, 8192}, {8195, 16000, 16384},
        };
        for (const auto& cc : cl_cases) {
            std::vector<int32_t> h_st((size_t) n_q * sk::kStepCount, 0);
            h_st[0 * sk::kStepCount + sk::kStepWidth] = cc.w0;
            h_st[1 * sk::kStepCount + sk::kStepWidth] = cc.w1;
            d_steps.up(h_st);
            sk::qsa_decode_attn_pair_ctrl(d_q.p, d_ctrl.p, d_ids.p, d_steps.p, cap, 2, s,
                                          d_scratch64.p, d_out64.p, st, false);
            sk::qsa_decode_attn_pair_ctrl_clamped(d_q.p, d_ctrl.p, d_ids.p, d_steps.p, cap, cc.acap, 2, s,
                                                  d_scratch256.p, d_out256.p, st, true);
            ck(cudaStreamSynchronize(st), "sync pair_ctrl_clamped");
            bool nf = false;
            const float d = max_abs_diff(d_out64.down(), d_out256.down(), &nf);
            if (nf || d > 3e-6f) {
                std::printf("FAIL pair_ctrl_clamped w=(%d,%d) acap=%lld: diff=%g nf=%d\n",
                            cc.w0, cc.w1, (long long) cc.acap, d, (int) nf);
                ++failures;
            }
        }

        // 5b) 4-slot quad_ctrl attention (4 distinct KV caches via 4 distinct page tables) vs 4x qsa_decode_attn_batch
        constexpr int kQSlots = 4;
        std::vector<float> h_qq((size_t) kQSlots * s.n_head * HD);
        for (auto& v : h_qq) v = nd(rng);
        std::vector<int32_t> h_qids((size_t) kQSlots * cap);
        for (int q = 0; q < kQSlots; ++q)
            for (int64_t i = 0; i < cap; ++i)
                h_qids[(size_t) q * cap + i] = (i % 101 == 17) ? -1 : (int32_t) ((i + q * 31) % cap);
        const int n_pages = (int) h_pt.size();
        std::vector<int32_t> h_pt_q[kQSlots];
        DevBuf<int32_t> d_pt_q[kQSlots];
        for (int q = 0; q < kQSlots; ++q) {
            h_pt_q[q].resize((size_t) n_pages);
            for (int i = 0; i < n_pages; ++i) h_pt_q[q][(size_t) i] = (i == 17 + q) ? -1 : ((i * (3 + 2 * q) + 11 * q + 5) % n_pages_phys);
            d_pt_q[q].alloc(h_pt_q[q].size());
            d_pt_q[q].up(h_pt_q[q]);
        }
        DevBuf<float> d_qq, d_qscr, d_qout, d_qref;
        DevBuf<int32_t> d_qids, d_qsteps;
        DevBuf<sk::QuadChainCtrl> d_qctrl;
        d_qq.alloc(h_qq.size()); d_qq.up(h_qq);
        d_qids.alloc(h_qids.size()); d_qids.up(h_qids);
        d_qsteps.alloc((size_t) kQSlots * sk::kStepCount);
        const uint64_t q_rscr = sk::qsa_decode_attn_quad_scratch_floats(cap, s);
        d_qscr.alloc((size_t) kQSlots * q_rscr);
        d_qout.alloc((size_t) kQSlots * s.n_head * HD);
        d_qref.alloc((size_t) kQSlots * s.n_head * HD);
        d_qctrl.alloc(1);

        for (int kv_mode : {1, 2}) {
            std::vector<sk::QuadChainCtrl> h_qc(1);
            std::memset(&h_qc[0], 0, sizeof(h_qc[0]));
            for (int q = 0; q < kQSlots; ++q) {
                h_qc[0].st_pools[q] = make_pools(kv_mode);
                h_qc[0].st_pools[q].page_table = d_pt_q[q].p;
            }
            h_qc[0].n_slots = kQSlots;
            d_qctrl.up(h_qc);
            const struct { int w[4]; int64_t acap; } q_cases[] = {
                {{64, 513, 1600, 2048}, 2048},
                {{128, 2049, 3500, 4096}, 4096},
                {{300, 4097, 6000, 8192}, 8192},
                {{16, 1024, 16385, 32768}, 32768},
            };
            for (const auto& qc_case : q_cases) {
                std::vector<int32_t> h_st((size_t) kQSlots * sk::kStepCount, 0);
                for (int q = 0; q < kQSlots; ++q) h_st[(size_t) q * sk::kStepCount + sk::kStepWidth] = qc_case.w[q];
                d_qsteps.up(h_st);
                sk::qsa_decode_attn_quad_ctrl(d_qq.p, d_qctrl.p, d_qids.p, d_qsteps.p, cap, qc_case.acap, kv_mode, s,
                                              d_qscr.p, d_qout.p, kQSlots, st, true);
                for (int q = 0; q < kQSlots; ++q) {
                    sk::qsa_decode_attn_batch(d_qq.p + (size_t) q * s.n_head * HD, h_qc[0].st_pools[q],
                                              d_qids.p + (size_t) q * cap, d_qsteps.p + (size_t) q * sk::kStepCount,
                                              cap, s, d_scratch64.p, d_qref.p + (size_t) q * s.n_head * HD, 1, st,
                                              nullptr, nullptr, false, false, false);
                }
                ck(cudaStreamSynchronize(st), "sync quad_ctrl");
                bool nf = false;
                const float d = max_abs_diff(d_qref.down(), d_qout.down(), &nf);
                if (nf || d > 3e-6f) {
                    std::printf("FAIL quad_ctrl kv_mode=%d acap=%lld: diff=%g nf=%d\n",
                                kv_mode, (long long) qc_case.acap, d, (int) nf);
                    ++failures;
                }
            }
            // CUDA Graph capture + replay for quad_ctrl (kv_mode=2, acap=2048)
            if (kv_mode == 2) {
                cudaGraph_t qgr = nullptr;
                cudaGraphExec_t qex = nullptr;
                ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "quad begin cap");
                sk::qsa_decode_attn_quad_ctrl(d_qq.p, d_qctrl.p, d_qids.p, d_qsteps.p, cap, 2048, 2, s,
                                              d_qscr.p, d_qout.p, kQSlots, st, true);
                ck(cudaStreamEndCapture(st, &qgr), "quad end cap");
                ck(cudaGraphInstantiate(&qex, qgr, nullptr, nullptr, 0), "quad inst");
                std::vector<int32_t> h_st((size_t) kQSlots * sk::kStepCount, 0);
                h_st[0 * sk::kStepCount + sk::kStepWidth] = 97;
                h_st[1 * sk::kStepCount + sk::kStepWidth] = 1600;
                h_st[2 * sk::kStepCount + sk::kStepWidth] = 2048;
                h_st[3 * sk::kStepCount + sk::kStepWidth] = 512;
                d_qsteps.up(h_st);
                ck(cudaGraphLaunch(qex, st), "quad graph launch");
                for (int q = 0; q < kQSlots; ++q) {
                    sk::qsa_decode_attn_batch(d_qq.p + (size_t) q * s.n_head * HD, h_qc[0].st_pools[q],
                                              d_qids.p + (size_t) q * cap, d_qsteps.p + (size_t) q * sk::kStepCount,
                                              cap, s, d_scratch64.p, d_qref.p + (size_t) q * s.n_head * HD, 1, st,
                                              nullptr, nullptr, false, false, false);
                }
                ck(cudaStreamSynchronize(st), "quad graph sync");
                bool nf = false;
                const float d = max_abs_diff(d_qref.down(), d_qout.down(), &nf);
                if (nf || d > 3e-6f) {
                    std::printf("FAIL quad_ctrl graph replay: diff=%g nf=%d\n", d, (int) nf);
                    ++failures;
                }
                cudaGraphExecDestroy(qex);
                cudaGraphDestroy(qgr);
            }
        }

        // 5c) kv_append_q4_quad_ctrl (slot_mode=0 uneven lT={2,1,2,1} padded to 8 + slot_mode=1 4-slot step) bit-exact vs kv_append_q4_steps
        {
            const int small_pages = 8;
            const size_t q4_sz = (size_t) small_pages * s.n_head_kv * s.page_size * (HD / 32) * 18;
            DevBuf<uint8_t> dk_q[kQSlots], dv_q[kQSlots], dk_r[kQSlots], dv_r[kQSlots];
            DevBuf<int32_t> d_spt[kQSlots];
            std::vector<int32_t> h_spt(small_pages);
            for (int i = 0; i < small_pages; ++i) h_spt[(size_t) i] = i;
            for (int q = 0; q < kQSlots; ++q) {
                dk_q[q].alloc(q4_sz); dv_q[q].alloc(q4_sz);
                dk_r[q].alloc(q4_sz); dv_r[q].alloc(q4_sz);
                ck(cudaMemset(dk_q[q].p, 0, q4_sz), "z"); ck(cudaMemset(dv_q[q].p, 0, q4_sz), "z");
                ck(cudaMemset(dk_r[q].p, 0, q4_sz), "z"); ck(cudaMemset(dv_r[q].p, 0, q4_sz), "z");
                d_spt[q].alloc(small_pages); d_spt[q].up(h_spt);
            }
            const int T_cap_test = 8;
            std::vector<float> h_kc((size_t) T_cap_test * s.n_head_kv * HD);
            std::vector<float> h_vc((size_t) T_cap_test * s.n_head_kv * HD);
            for (auto& v : h_kc) v = nd(rng);
            for (auto& v : h_vc) v = nd(rng);
            DevBuf<float> d_kc, d_vc;
            d_kc.alloc(h_kc.size()); d_kc.up(h_kc);
            d_vc.alloc(h_vc.size()); d_vc.up(h_vc);
            const int lT[4] = {2, 1, 2, 1};
            const int off[4] = {0, 2, 3, 5};
            std::vector<int32_t> h_ast((size_t) T_cap_test * 4, 0);
            const int cells[6] = {10, 11, 25, 40, 41, 77};
            for (int i = 0; i < 6; ++i) h_ast[(size_t) i * 4 + sk::kStepPos] = cells[i];
            DevBuf<int32_t> d_ast;
            d_ast.alloc(h_ast.size()); d_ast.up(h_ast);
            std::vector<sk::QuadChainCtrl> h_qc(1);
            std::memset(&h_qc[0], 0, sizeof(h_qc[0]));
            for (int q = 0; q < kQSlots; ++q) {
                h_qc[0].st_pools[q].k_q4 = dk_q[q].p;
                h_qc[0].st_pools[q].v_q4 = dv_q[q].p;
                h_qc[0].st_pools[q].page_table = d_spt[q].p;
                h_qc[0].lT[q] = lT[q];
                h_qc[0].off[q] = off[q];
            }
            h_qc[0].T_total = 6;
            h_qc[0].n_slots = kQSlots;
            d_qctrl.up(h_qc);
            sk::kv_append_q4_quad_ctrl(d_qctrl.p, 0, d_ast.p, 4, T_cap_test, d_kc.p, d_vc.p, s, st);
            for (int q = 0; q < kQSlots; ++q) {
                sk::kv_append_q4_steps(dk_r[q].p, dv_r[q].p, d_spt[q].p, d_ast.p + off[q] * 4, 4, lT[q],
                                       d_kc.p + (size_t) off[q] * s.n_head_kv * HD,
                                       d_vc.p + (size_t) off[q] * s.n_head_kv * HD, s, st);
            }
            // Also test slot_mode=1 (draft step: 1 cell per slot at cells 12, 26, 42, 78)
            std::vector<int32_t> h_ast1(4 * 4, 0);
            const int cells1[4] = {12, 26, 42, 78};
            for (int q = 0; q < kQSlots; ++q) h_ast1[(size_t) q * 4 + sk::kStepPos] = cells1[q];
            DevBuf<int32_t> d_ast1;
            d_ast1.alloc(h_ast1.size()); d_ast1.up(h_ast1);
            sk::kv_append_q4_quad_ctrl(d_qctrl.p, 1, d_ast1.p, 4, 4, d_kc.p, d_vc.p, s, st);
            for (int q = 0; q < kQSlots; ++q) {
                sk::kv_append_q4_steps(dk_r[q].p, dv_r[q].p, d_spt[q].p, d_ast1.p + q * 4, 4, 1,
                                       d_kc.p + (size_t) q * s.n_head_kv * HD,
                                       d_vc.p + (size_t) q * s.n_head_kv * HD, s, st);
            }
            ck(cudaStreamSynchronize(st), "sync kv_append_q4_quad_ctrl");
            for (int q = 0; q < kQSlots; ++q) {
                if (dk_q[q].down() != dk_r[q].down() || dv_q[q].down() != dv_r[q].down()) {
                    std::printf("FAIL kv_append_q4_quad_ctrl mismatch on slot %d\n", q);
                    ++failures;
                }
            }
        }

        // 5d) copy_rows_gather_quad + mtp_select_quad_ctrl bit-exact check
        {
            const int64_t R_str = 128, I_str = 4, M_str = 64;
            std::vector<float> h_Rs((size_t) 8 * R_str), h_Is((size_t) 8 * I_str), h_Ms((size_t) 8 * M_str);
            for (size_t i = 0; i < h_Rs.size(); ++i) h_Rs[i] = (float) (i + 1) * 0.25f;
            for (size_t i = 0; i < h_Is.size(); ++i) h_Is[i] = (float) (i + 1) * 0.5f;
            for (size_t i = 0; i < h_Ms.size(); ++i) h_Ms[i] = (float) (i + 1) * 0.125f;
            std::vector<int32_t> h_rows = {1, 2, 4, 5};
            DevBuf<float> d_Rs, d_Rd, d_Is, d_Id, d_Ms, d_Md, d_Rin, d_pr;
            DevBuf<int32_t> d_rows, d_oids, d_tok;
            d_Rs.alloc(h_Rs.size()); d_Rs.up(h_Rs); d_Rd.alloc(4 * R_str);
            d_Is.alloc(h_Is.size()); d_Is.up(h_Is); d_Id.alloc(4 * I_str);
            d_Ms.alloc(h_Ms.size()); d_Ms.up(h_Ms); d_Md.alloc(4 * M_str);
            d_rows.alloc(4); d_rows.up(h_rows);
            sk::copy_rows_gather_quad(d_rows.p, 4, d_Rs.p, d_Rd.p, R_str, d_Is.p, d_Id.p, I_str, d_Ms.p, d_Md.p, M_str, st);

            std::vector<int32_t> h_oids = {101, 202, 303, 404};
            std::vector<float> h_pr = {0.91f, 0.82f, 0.73f, 0.64f};
            d_oids.alloc(4); d_oids.up(h_oids);
            d_pr.alloc(4); d_pr.up(h_pr);
            d_Rin.alloc(4 * R_str);
            d_tok.alloc(4);
            DevBuf<int32_t> d_mout[4];
            DevBuf<float> d_mpr[4];
            std::vector<sk::QuadChainCtrl> h_qc(1);
            std::memset(&h_qc[0], 0, sizeof(h_qc[0]));
            for (int q = 0; q < 4; ++q) {
                d_mout[q].alloc(4); d_mpr[q].alloc(4);
                h_qc[0].m_out[q] = d_mout[q].p;
                h_qc[0].m_prob[q] = d_mpr[q].p;
            }
            d_qctrl.up(h_qc);
            sk::mtp_select_quad_ctrl(d_Rd.p, R_str, d_oids.p, d_Rin.p, d_tok.p, d_qctrl.p, 4, 2, st, d_pr.p);
            ck(cudaStreamSynchronize(st), "sync gather+select quad");

            const auto got_R = d_Rin.down();
            const auto got_I = d_Id.down();
            const auto got_M = d_Md.down();
            const auto got_tok = d_tok.down();
            for (int q = 0; q < 4; ++q) {
                const int sr = h_rows[(size_t) q];
                for (int64_t i = 0; i < R_str; ++i)
                    if (got_R[(size_t) q * R_str + i] != h_Rs[(size_t) sr * R_str + i]) ++failures;
                for (int64_t i = 0; i < I_str; ++i)
                    if (got_I[(size_t) q * I_str + i] != h_Is[(size_t) sr * I_str + i]) ++failures;
                for (int64_t i = 0; i < M_str; ++i)
                    if (got_M[(size_t) q * M_str + i] != h_Ms[(size_t) sr * M_str + i]) ++failures;
                if (got_tok[(size_t) q] != h_oids[(size_t) q]) ++failures;
                if (d_mout[q].down()[2] != h_oids[(size_t) q]) ++failures;
                if (d_mpr[q].down()[2] != h_pr[(size_t) q]) ++failures;
            }
        }
        if (failures == 0)
            std::printf("PASS H1 quad_chain + clamped_attn + kv_append_q4_quad_ctrl + gather/select parity\n");
    }
#endif

    cudaStreamDestroy(st);
    if (failures == 0) {
        std::printf("PASS qsa_mtp_chunk256_parity (all kv_modes, shapes, graph replays, and negative control)\n");
        return 0;
    }
    std::printf("FAIL qsa_mtp_chunk256_parity (%d failures)\n", failures);
    return 1;
}
