// src/core/mtp_ring_sink_test.cpp - Exhaustive unit, CUDA parity, non-pow2 wrap, truncate_to,
// and snapshot round-trip tests for STRATA_MTP_KV_RING_TOKENS & STRATA_MTP_KV_SINK_TOKENS (opt-in VRAM-only rolling MTP KV ring and sink pin).
#include "strata/core/conversation_cache.hpp"
#include "strata/core/conversation_file.hpp"
#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/conversation_spill.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/shared_kv_pool.hpp"
#include "strata/kernels/batch_meta.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#if !defined(_WIN32)
#include <unistd.h>
#endif
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#ifdef STRATA_Q4_OPT
namespace strata::kernels {
void kv_ring_sink_table_cuda(int32_t* page_table, int64_t n_blocks, int64_t n_slots, int64_t sink_pages,
                             void* stream);
void window_ids_ring_sink(int32_t* steps, int n, int window, int sink_tokens, int32_t* ids, int64_t ids_stride,
                          const int32_t* floor_cell, void* stream);
void window_ids_ring_sink_batch(int32_t* steps, int n, int window, int sink_tokens, int32_t* ids, int64_t ids_stride,
                                const int32_t* floors_per_row, void* stream);
void window_ids_ring_sink_pair_ctrl(int32_t* steps, int window, int sink_tokens, int32_t* ids, int64_t ids_stride,
                                    const int32_t* floor0, const PairChainCtrl* ctrl, void* stream);
void window_ids_ring_sink_quad_ctrl(int32_t* steps, int n_slots, int window, int sink_tokens, int32_t* ids,
                                    int64_t ids_stride, const QuadChainCtrl* ctrl, void* stream);
}  // namespace strata::kernels

namespace strata::core {
int64_t mtp_kv_ring_tokens_env();
int64_t mtp_kv_sink_tokens_env();
int64_t mtp_kv_ring_align_tokens(int64_t raw_tokens, int64_t page_size);
int64_t mtp_kv_sink_sanitize_tokens(int64_t raw_sink, int64_t ring_tokens, int64_t page_size);
int64_t mtp_ring_phys_page(int64_t logical_page, int64_t n_slots, int64_t sink_pages);
int64_t mtp_ring_phys_token(int64_t pos, int64_t cap_tokens, int64_t sink_tokens);
void mtp_ring_bind_floor_ptr(const QsaState& st, int32_t* h_floor, int64_t cell_floor);
bool mtp_ring_get_fields(const QsaState& st, int64_t* ring_tokens, int64_t* sink_tokens, int64_t* valid_floor,
                         int64_t* high_water, bool* vram_only, bool* sink_populated);
void mtp_ring_reset(const QsaState& st);
void mtp_ring_note_write(const QsaState& st, int64_t pos_begin, int64_t pos_end, bool sync_h_floor);
void mtp_ring_note_skipped(const QsaState& st, int64_t skipped_end, bool sync_h_floor);
int64_t mtp_ring_pre_launch_floor(const QsaState& st, int64_t round_write_end, int64_t cell_floor);
void mtp_ring_truncate_to(const QsaState& st, int64_t new_len, int64_t cell_floor);
void mtp_ring_set_restored(const QsaState& st, int64_t upto, int64_t valid_floor, bool sink_populated,
                           int64_t cell_floor);
}  // namespace strata::core
#endif

namespace {

int g_fail = 0;

void check_cond(bool cond, const char* msg, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL line %d: %s\n", line, msg);
        ++g_fail;
    }
}
#define CHECK(c) check_cond((c), #c, __LINE__)

void ck_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA FAIL (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

void set_env_str(const char* k, const char* v) {
#if defined(_WIN32)
    _putenv_s(k, v ? v : "");
#else
    if (v == nullptr) unsetenv(k);
    else setenv(k, v, 1);
#endif
}

#ifdef STRATA_Q4_OPT
using namespace strata::core;
using namespace strata::kernels;

ModelGeometry make_q4_mtp_geom() {
    ModelGeometry g = kCompiledGeometry;
    return g;
}

QsaShapes make_shapes(const ModelGeometry& g) {
    QsaShapes s = qsa_real_shapes();
    s.n_head = g.n_head;
    s.n_head_kv = g.n_head_kv;
    s.head_dim = g.head_dim;
    s.n_rot = g.n_rot;
    return s;
}

struct ManagedQsaState {
    void* arena = nullptr;
    QsaState st{};
    int32_t* h_floor = nullptr;
    int32_t* m_floor = nullptr;

    bool init(const ModelGeometry& g, int64_t max_cells, int64_t ring_cells) {
        const uint64_t bytes = qsa_state_bytes(g, max_cells, false, ring_cells);
        ck_cuda(cudaMalloc(&arena, (size_t) bytes), "malloc state arena");
        QsaState dummy_rope{};
        const uint64_t used = qsa_state_init(g, max_cells, arena, st, &dummy_rope, ring_cells);
        if (used == 0) return false;
        qsa_state_zero(st, g, nullptr);
        ck_cuda(cudaDeviceSynchronize(), "sync zero");
        ck_cuda(cudaHostAlloc((void**) &h_floor, 64, cudaHostAllocMapped), "alloc h_floor");
        std::memset(h_floor, 0, 64);
        ck_cuda(cudaHostGetDevicePointer((void**) &m_floor, h_floor, 0), "get m_floor");
        mtp_ring_bind_floor_ptr(st, h_floor, 0);
        return true;
    }

    ~ManagedQsaState() {
        qsa_kv_host_release(st);
        if (st.host_base != nullptr) {
            if (!st.host_registered) (void) cudaFreeHost(st.host_base);
        }
        if (h_floor != nullptr) (void) cudaFreeHost(h_floor);
        if (arena != nullptr) (void) cudaFree(arena);
    }
};

// Deterministic rotated vector for logical token `pos` and plane (`is_v` 0 or 1).
void fill_token_vec(int64_t pos, int is_v, int n_kv, int hd, std::vector<float>& out) {
    out.resize((size_t) n_kv * (size_t) hd);
    for (int h = 0; h < n_kv; ++h) {
        for (int d = 0; d < hd; ++d) {
            const uint64_t seed = (uint64_t) pos * 1315423911ull ^ (uint64_t) (h * 257 + d * 17 + is_v * 997);
            const int32_t s = (int32_t) (((seed * 2654435761ull) >> 24) & 0xFFu) - 128;
            out[(size_t) h * (size_t) hd + (size_t) d] = (float) s * 0.015625f;
        }
    }
}

float fp16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h >> 15) << 31;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t frac = h & 0x3FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (frac == 0) bits = sign;
        else {
            uint32_t f = frac;
            int e = -14;
            while ((f & 0x400u) == 0) { f <<= 1; --e; }
            f &= 0x3FFu;
            bits = sign | ((uint32_t) (e + 127) << 23) | (f << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (frac << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// Reference Q4_0 roundtrip
[[maybe_unused]] void ref_q4_roundtrip(const std::vector<float>& in, std::vector<float>& out) {
    out.resize(in.size());
    for (size_t base = 0; base < in.size(); base += 32) {
        float amax = -1.0f, mval = 0.0f;
        for (size_t i = 0; i < 32; ++i) {
            const float x = in[base + i];
            const float a = std::fabs(x);
            if (a > amax || (a == amax && x > mval)) { amax = a; mval = x; }
        }
        const float d = mval / -8.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        // Convert d through fp16 (exact round-to-nearest-even matching __float2half_rn)
        uint16_t dh = 0;
        {
            uint32_t u = 0;
            std::memcpy(&u, &d, 4);
            const uint32_t s = (u >> 16) & 0x8000u;
            int e = (int) ((u >> 23) & 0xFFu) - 127 + 15;
            uint32_t m = u & 0x7FFFFFu;
            if (e <= 0) dh = (uint16_t) s;
            else if (e >= 31) dh = (uint16_t) (s | 0x7C00u);
            else {
                const uint32_t rb = (m >> 12) & 1u;
                const uint32_t sticky = (m & 0xFFFu) != 0 ? 1u : 0u;
                const uint32_t lsb = (m >> 13) & 1u;
                uint32_t hfrac = (m >> 13) + ((rb && (sticky || lsb)) ? 1u : 0u);
                if (hfrac == 0x400u) { hfrac = 0; ++e; }
                dh = (uint16_t) (s | ((uint32_t) e << 10) | hfrac);
            }
        }
        const float df = fp16_to_f32(dh);
        for (size_t i = 0; i < 32; ++i) {
            int q = (int) std::trunc(in[base + i] * id + 8.5f);
            q = std::max(0, std::min(15, q));
            out[base + i] = (float) (q - 8) * df;
        }
    }
}

void test_default_zero_identity(const ModelGeometry& g) {
    std::printf("[Test 1] Default=0 byte-identical behavior...\n");
    set_env_str("STRATA_MTP_KV_RING_TOKENS", nullptr);
    set_env_str("STRATA_MTP_KV_SINK_TOKENS", nullptr);
    qsa_set_kv_q4(true);
    qsa_set_kv_int8(false);
    qsa_set_kv_hybrid(false);
    qsa_set_kv_resident(65536);

    const uint64_t host_before = qsa_kv_host_bytes();
    ManagedQsaState ms;
    CHECK(ms.init(g, 65536, 16384));
    CHECK(ms.st.kv_mode == 2);
    CHECK(ms.st.n_slots == 4096);
    CHECK(ms.st.host.present());
    CHECK(qsa_kv_host_bytes() > host_before);
    CHECK(!mtp_ring_get_fields(ms.st, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr));

    // Verify page_table matches legacy `i % n_slots`
    std::vector<int32_t> pt((size_t) ms.st.n_pages);
    ck_cuda(cudaMemcpy(pt.data(), ms.st.page_table, pt.size() * 4, cudaMemcpyDeviceToHost), "copy pt default");
    for (int64_t i = 0; i < ms.st.n_pages; ++i) {
        if (pt[(size_t) i] != (int32_t) (i % ms.st.n_slots)) {
            CHECK(false);
            break;
        }
    }

    // Verify window_ids_ring_sink(sink=0, floor=0) == window_ids across boundaries
    int32_t *d_st0 = nullptr, *d_st1 = nullptr, *d_id0 = nullptr, *d_id1 = nullptr, *d_fl = nullptr;
    const int cap = 16384;
    ck_cuda(cudaMalloc(&d_st0, 16), "d_st0");
    ck_cuda(cudaMalloc(&d_st1, 16), "d_st1");
    ck_cuda(cudaMalloc(&d_id0, (size_t) cap * 4), "d_id0");
    ck_cuda(cudaMalloc(&d_id1, (size_t) cap * 4), "d_id1");
    ck_cuda(cudaMalloc(&d_fl, 4), "d_fl");
    ck_cuda(cudaMemset(d_fl, 0, 4), "zero d_fl");
    const int tests[] = {0, 1, 64, 127, 128, 129, 16383, 16384, 16385, 32767, 32768, 500000};
    std::vector<int32_t> id0((size_t) cap), id1((size_t) cap);
    for (int n_kv : tests) {
        int32_t hst[4] = {std::max(0, n_kv - 1), n_kv, n_kv / 4, n_kv};
        ck_cuda(cudaMemcpy(d_st0, hst, 16, cudaMemcpyHostToDevice), "st0");
        ck_cuda(cudaMemcpy(d_st1, hst, 16, cudaMemcpyHostToDevice), "st1");
        window_ids(d_st0, 1, cap, d_id0, cap, nullptr);
        window_ids_ring_sink(d_st1, 1, cap, 0, d_id1, cap, d_fl, nullptr);
        ck_cuda(cudaDeviceSynchronize(), "sync cmp");
        int32_t o0[4]{}, o1[4]{};
        ck_cuda(cudaMemcpy(o0, d_st0, 16, cudaMemcpyDeviceToHost), "o0");
        ck_cuda(cudaMemcpy(o1, d_st1, 16, cudaMemcpyDeviceToHost), "o1");
        CHECK(o0[3] == o1[3]);
        if (o0[3] > 0) {
            ck_cuda(cudaMemcpy(id0.data(), d_id0, (size_t) o0[3] * 4, cudaMemcpyDeviceToHost), "id0");
            ck_cuda(cudaMemcpy(id1.data(), d_id1, (size_t) o1[3] * 4, cudaMemcpyDeviceToHost), "id1");
            CHECK(std::memcmp(id0.data(), id1.data(), (size_t) o0[3] * 4) == 0);
        }
    }
    cudaFree(d_st0); cudaFree(d_st1); cudaFree(d_id0); cudaFree(d_id1); cudaFree(d_fl);
}

void test_non_pow2_page_table_and_vram_only(const ModelGeometry& g) {
    std::printf("[Test 2] Non-power-of-two sink-pinned page_table & 0 B host RAM (16K & 32K)...\n");
    qsa_set_kv_q4(true);
    qsa_set_kv_int8(false);
    qsa_set_kv_hybrid(false);
    qsa_set_kv_resident(0);   // Must work EVEN with g_kv_resident == 0 when STRATA_MTP_KV_RING_TOKENS > 0!

    const int64_t caps[2] = {16384, 32768};
    const int64_t S = 128;
    const int64_t P = 4;
    const int64_t S_p = S / P;   // 32 pages [0..31]
    const int64_t max_cells = 524288;
    const int64_t mandatory_pos[] = {0, 1, 127, 128, 129, 16383, 16384, 16385, 32639, 32640, 32767, 32768, 32769, 500000, 524287};

    for (int64_t C : caps) {
        const std::string c_str = std::to_string(C);
        set_env_str("STRATA_MTP_KV_RING_TOKENS", c_str.c_str());
        set_env_str("STRATA_MTP_KV_SINK_TOKENS", "128");

        const uint64_t host_before = qsa_kv_host_bytes();
        ManagedQsaState ms;
        CHECK(ms.init(g, max_cells, C));
        const uint64_t host_after = qsa_kv_host_bytes();

        CHECK(ms.st.kv_mode == 2);
        CHECK(ms.st.n_slots == C / P);
        CHECK(!ms.st.host.present());
        CHECK(ms.st.host_bytes == 0);
        CHECK(host_after == host_before);   // 0 B pinned Host RAM allocated!

        int64_t ri_C = 0, ri_S = 0, ri_vf = -1;
        bool ri_vram = false;
        CHECK(mtp_ring_get_fields(ms.st, &ri_C, &ri_S, &ri_vf, nullptr, &ri_vram, nullptr));
        CHECK(ri_C == C && ri_S == S && ri_vf == 0 && ri_vram);

        // Download ALL 131,072 page_table entries and exhaustively check the non-power-of-two modulo mapping!
        std::vector<int32_t> pt((size_t) ms.st.n_pages);
        ck_cuda(cudaMemcpy(pt.data(), ms.st.page_table, pt.size() * 4, cudaMemcpyDeviceToHost), "copy pt");
        const int64_t R_p = (C / P) - S_p;   // 4064 or 8160 (non-power-of-two!)
        CHECK((R_p & (R_p - 1)) != 0);       // Prove R_p is truly non-power-of-two!

        int bad = 0;
        for (int64_t lp = 0; lp < ms.st.n_pages; ++lp) {
            const int64_t expect = (lp < S_p) ? lp : (S_p + (lp - S_p) % R_p);
            if (pt[(size_t) lp] != (int32_t) expect) ++bad;
            if (lp >= S_p && pt[(size_t) lp] < S_p) ++bad;   // NEVER touches pinned sink pages [0..31]!
            if (pt[(size_t) lp] < 0 || pt[(size_t) lp] >= ms.st.n_slots) ++bad;
        }
        CHECK(bad == 0);

        for (int64_t pos : mandatory_pos) {
            const int64_t lp = pos / P;
            const int64_t off = pos % P;
            const int64_t expect_tok = (pos < S) ? pos : (S + (pos - S) % (C - S));
            const int64_t got_tok = (int64_t) pt[(size_t) lp] * P + off;
            CHECK(got_tok == expect_tok);
            CHECK(mtp_ring_phys_token(pos, C, S) == expect_tok);
            if (pos < S) CHECK(pt[(size_t) lp] == lp);
            else CHECK(pt[(size_t) lp] >= S_p);
        }
    }
}

void test_kv_append_gather_and_sink_immutability(const ModelGeometry& g) {
    std::printf("[Test 3] GPU kv_append_q4 (batch/steps/pair_ctrl/quad_ctrl) + sink immutability up to pos=500000...\n");
    const int64_t C = 16384, S = 128, max_cells = 524288;
    set_env_str("STRATA_MTP_KV_RING_TOKENS", "16384");
    set_env_str("STRATA_MTP_KV_SINK_TOKENS", "128");
    qsa_set_kv_q4(true);
    qsa_set_kv_int8(false);
    qsa_set_kv_hybrid(false);

    const QsaShapes s = make_shapes(g);
    ManagedQsaState ms;
    CHECK(ms.init(g, max_cells, C));
    CHECK(!ms.st.host.present());

    const int n_kv = (int) g.n_head_kv;
    const int hd = (int) g.head_dim;
    const size_t cell_floats = (size_t) n_kv * (size_t) hd;

    // 1. Write sink tokens [0..127] using kv_append_q4 batch (host == nullptr)
    std::vector<float> hK_sink((size_t) S * cell_floats), hV_sink((size_t) S * cell_floats);
    for (int64_t pos = 0; pos < S; ++pos) {
        std::vector<float> k, v;
        fill_token_vec(pos, 0, n_kv, hd, k);
        fill_token_vec(pos, 1, n_kv, hd, v);
        std::memcpy(hK_sink.data() + (size_t) pos * cell_floats, k.data(), cell_floats * 4);
        std::memcpy(hV_sink.data() + (size_t) pos * cell_floats, v.data(), cell_floats * 4);
    }
    float *dK = nullptr, *dV = nullptr;
    ck_cuda(cudaMalloc(&dK, hK_sink.size() * 4), "dK");
    ck_cuda(cudaMalloc(&dV, hV_sink.size() * 4), "dV");
    ck_cuda(cudaMemcpy(dK, hK_sink.data(), hK_sink.size() * 4, cudaMemcpyHostToDevice), "cpK");
    ck_cuda(cudaMemcpy(dV, hV_sink.data(), hV_sink.size() * 4, cudaMemcpyHostToDevice), "cpV");
    kv_append_q4(ms.st.k_q4, ms.st.v_q4, ms.st.page_table, 0, S, dK, dV, s, nullptr, &ms.st.host, nullptr);
    ck_cuda(cudaDeviceSynchronize(), "sync sink append");

    // 2. Write wraparound boundary tokens via kv_append_q4_steps (with host == nullptr!)
    // Includes 128, 16383, 16384 (wraps to phys 128!), 16385, 32767, 32768, 32848 (old OOB boundary!), 499992..500000
    const std::vector<int64_t> wrap_positions = {
        128, 129, 16383, 16384, 16385, 32767, 32768, 32848, 499992, 499993, 499994, 499995, 499996, 499997, 499998, 499999
    };
    int32_t* d_step = nullptr;
    ck_cuda(cudaMalloc(&d_step, 16 * 4), "d_step");
    for (int64_t pos : wrap_positions) {
        std::vector<float> k, v;
        fill_token_vec(pos, 0, n_kv, hd, k);
        fill_token_vec(pos, 1, n_kv, hd, v);
        ck_cuda(cudaMemcpy(dK, k.data(), cell_floats * 4, cudaMemcpyHostToDevice), "cpK1");
        ck_cuda(cudaMemcpy(dV, v.data(), cell_floats * 4, cudaMemcpyHostToDevice), "cpV1");
        int32_t stp[4] = {(int32_t) pos, (int32_t) (pos + 1), (int32_t) ((pos + 1) / 4), (int32_t) (pos + 1)};
        ck_cuda(cudaMemcpy(d_step, stp, 16, cudaMemcpyHostToDevice), "cpStp");
        kv_append_q4_step(ms.st.k_q4, ms.st.v_q4, ms.st.page_table, d_step, dK, dV, s, nullptr, &ms.st.host);
    }
    ck_cuda(cudaDeviceSynchronize(), "sync wrap steps");

    // 3. Also test kv_append_q4_pair_ctrl and kv_append_q4_quad_ctrl at pos=500000 & 500001 with host == nullptr!
    {
        PairChainCtrl pc{};
        pc.st0_pools = qsa_attn_pools(ms.st);
        pc.st1_pools = qsa_attn_pools(ms.st);
        pc.host0 = ms.st.host;
        pc.host1 = ms.st.host;
        pc.lT0 = 1; pc.lT1 = 1; pc.T_total = 2;
        PairChainCtrl* d_pc = nullptr;
        ck_cuda(cudaMalloc(&d_pc, sizeof(PairChainCtrl)), "d_pc");
        ck_cuda(cudaMemcpy(d_pc, &pc, sizeof(PairChainCtrl), cudaMemcpyHostToDevice), "cp pc");
        std::vector<float> k0, v0;
        fill_token_vec(500000, 0, n_kv, hd, k0);
        fill_token_vec(500000, 1, n_kv, hd, v0);
        ck_cuda(cudaMemcpy(dK, k0.data(), cell_floats * 4, cudaMemcpyHostToDevice), "cpK500k");
        ck_cuda(cudaMemcpy(dV, v0.data(), cell_floats * 4, cudaMemcpyHostToDevice), "cpV500k");
        int32_t stp[4] = {500000, 500001, 500001 / 4, 500001};
        ck_cuda(cudaMemcpy(d_step, stp, 16, cudaMemcpyHostToDevice), "cpStp500k");
        kv_append_q4_pair_ctrl(d_pc, 1, d_step, 4, 1, dK, dV, s, nullptr);
        ck_cuda(cudaDeviceSynchronize(), "sync pair_ctrl");
        cudaFree(d_pc);

        QuadChainCtrl qc{};
        for (int q = 0; q < 4; ++q) {
            qc.st_pools[q] = qsa_attn_pools(ms.st);
            qc.host[q] = ms.st.host;
            qc.lT[q] = 1; qc.off[q] = q;
        }
        qc.T_total = 1; qc.n_slots = 1; qc.kv_q4 = 1;
        QuadChainCtrl* d_qc = nullptr;
        ck_cuda(cudaMalloc(&d_qc, sizeof(QuadChainCtrl)), "d_qc");
        ck_cuda(cudaMemcpy(d_qc, &qc, sizeof(QuadChainCtrl), cudaMemcpyHostToDevice), "cp qc");
        fill_token_vec(500001, 0, n_kv, hd, k0);
        fill_token_vec(500001, 1, n_kv, hd, v0);
        ck_cuda(cudaMemcpy(dK, k0.data(), cell_floats * 4, cudaMemcpyHostToDevice), "cpK500k1");
        ck_cuda(cudaMemcpy(dV, v0.data(), cell_floats * 4, cudaMemcpyHostToDevice), "cpV500k1");
        int32_t stp1[4] = {500001, 500002, 500002 / 4, 500002};
        ck_cuda(cudaMemcpy(d_step, stp1, 16, cudaMemcpyHostToDevice), "cpStp500k1");
        kv_append_q4_quad_ctrl(d_qc, 1, d_step, 4, 1, dK, dV, s, nullptr);
        ck_cuda(cudaDeviceSynchronize(), "sync quad_ctrl");
        cudaFree(d_qc);
    }

    // 4. Gather ALL 128 sink tokens [0..127] + recent tail [499992..500001] and assert bit-exact Q4_0 roundtrip!
    std::vector<int32_t> check_ids;
    for (int i = 0; i < S; ++i) check_ids.push_back(i);
    for (int i = 499992; i <= 500001; ++i) check_ids.push_back(i);
    const int n_ids = (int) check_ids.size();
    int32_t* d_ids = nullptr;
    uint16_t *d_ks = nullptr, *d_vs = nullptr;
    ck_cuda(cudaMalloc(&d_ids, (size_t) n_ids * 4), "d_ids");
    ck_cuda(cudaMalloc(&d_ks, (size_t) n_ids * cell_floats * 2), "d_ks");
    ck_cuda(cudaMalloc(&d_vs, (size_t) n_ids * cell_floats * 2), "d_vs");
    ck_cuda(cudaMemcpy(d_ids, check_ids.data(), (size_t) n_ids * 4, cudaMemcpyHostToDevice), "cp ids");
    int32_t gstep[4] = {500001, 500002, 500002 / 4, n_ids};
    ck_cuda(cudaMemcpy(d_step, gstep, 16, cudaMemcpyHostToDevice), "cp gstep");
    kv_gather_q4_step(ms.st.k_q4, ms.st.v_q4, ms.st.page_table, d_ids, d_step, n_ids, s, d_ks, d_vs, nullptr);
    ck_cuda(cudaDeviceSynchronize(), "sync gather");

    std::vector<uint16_t> h_ks((size_t) n_ids * cell_floats), h_vs((size_t) n_ids * cell_floats);
    ck_cuda(cudaMemcpy(h_ks.data(), d_ks, h_ks.size() * 2, cudaMemcpyDeviceToHost), "d2h ks");
    ck_cuda(cudaMemcpy(h_vs.data(), d_vs, h_vs.size() * 2, cudaMemcpyDeviceToHost), "d2h vs");

    // Compare bit-for-bit against an uncompressed flat kv_mode=0 GPU state populated with the exact same vectors!
    set_env_str("STRATA_MTP_KV_RING_TOKENS", nullptr);
    set_env_str("STRATA_MTP_KV_SINK_TOKENS", nullptr);
    qsa_set_kv_resident(0);
    ManagedQsaState flat_ref;
    CHECK(flat_ref.init(g, 256, 0));
    CHECK(flat_ref.st.kv_mode == 0);
    std::vector<float> refK((size_t) n_ids * cell_floats), refV((size_t) n_ids * cell_floats);
    std::vector<int32_t> ref_ids((size_t) n_ids);
    for (int idx = 0; idx < n_ids; ++idx) {
        std::vector<float> k, v;
        fill_token_vec(check_ids[(size_t) idx], 0, n_kv, hd, k);
        fill_token_vec(check_ids[(size_t) idx], 1, n_kv, hd, v);
        std::memcpy(refK.data() + (size_t) idx * cell_floats, k.data(), cell_floats * 4);
        std::memcpy(refV.data() + (size_t) idx * cell_floats, v.data(), cell_floats * 4);
        ref_ids[(size_t) idx] = idx;
    }
    float *dRK = nullptr, *dRV = nullptr;
    uint16_t *d_rks = nullptr, *d_rvs = nullptr;
    int32_t *d_rids = nullptr;
    ck_cuda(cudaMalloc(&dRK, refK.size() * 4), "dRK");
    ck_cuda(cudaMalloc(&dRV, refV.size() * 4), "dRV");
    ck_cuda(cudaMalloc(&d_rks, h_ks.size() * 2), "d_rks");
    ck_cuda(cudaMalloc(&d_rvs, h_vs.size() * 2), "d_rvs");
    ck_cuda(cudaMalloc(&d_rids, (size_t) n_ids * 4), "d_rids");
    ck_cuda(cudaMemcpy(dRK, refK.data(), refK.size() * 4, cudaMemcpyHostToDevice), "cpRK");
    ck_cuda(cudaMemcpy(dRV, refV.data(), refV.size() * 4, cudaMemcpyHostToDevice), "cpRV");
    ck_cuda(cudaMemcpy(d_rids, ref_ids.data(), (size_t) n_ids * 4, cudaMemcpyHostToDevice), "cpRids");
    kv_append_q4(flat_ref.st.k_q4, flat_ref.st.v_q4, flat_ref.st.page_table, 0, n_ids, dRK, dRV, s, nullptr, nullptr, nullptr);
    int32_t rstep[4] = {n_ids - 1, n_ids, n_ids / 4, n_ids};
    ck_cuda(cudaMemcpy(d_step, rstep, 16, cudaMemcpyHostToDevice), "cp rstep");
    kv_gather_q4_step(flat_ref.st.k_q4, flat_ref.st.v_q4, flat_ref.st.page_table, d_rids, d_step, n_ids, s, d_rks, d_rvs, nullptr);
    ck_cuda(cudaDeviceSynchronize(), "sync ref gather");
    std::vector<uint16_t> h_rks(h_ks.size()), h_rvs(h_vs.size());
    ck_cuda(cudaMemcpy(h_rks.data(), d_rks, h_rks.size() * 2, cudaMemcpyDeviceToHost), "d2h rks");
    ck_cuda(cudaMemcpy(h_rvs.data(), d_rvs, h_rvs.size() * 2, cudaMemcpyDeviceToHost), "d2h rvs");
    CHECK(h_ks == h_rks);
    CHECK(h_vs == h_rvs);
    float max_err = 0.0f;
    for (size_t j = 0; j < h_ks.size(); ++j) {
        max_err = std::max(max_err, std::fabs(fp16_to_f32(h_ks[j]) - fp16_to_f32(h_rks[j])));
        max_err = std::max(max_err, std::fabs(fp16_to_f32(h_vs[j]) - fp16_to_f32(h_rvs[j])));
    }
    CHECK(max_err == 0.0f);
    std::printf("  sink [0..127] + wrapped [499992..500001] vs flat GPU ref max_err = %.6g (bit-exact=%s)\n",
                max_err, (h_ks == h_rks && h_vs == h_rvs) ? "YES" : "NO");
    cudaFree(dRK); cudaFree(dRV); cudaFree(d_rks); cudaFree(d_rvs); cudaFree(d_rids);

    cudaFree(dK); cudaFree(dV); cudaFree(d_step); cudaFree(d_ids); cudaFree(d_ks); cudaFree(d_vs);
}

void test_truncate_to_valid_floor_and_attn_parity(const ModelGeometry& g) {
    std::printf("[Test 4] truncate_to floor invariant (rewind below valid_floor_), all 4 window_ids kernels, & bit-exact attn parity...\n");
    const int64_t C = 16384, S = 128, R = C - S, max_cells = 524288;
    set_env_str("STRATA_MTP_KV_RING_TOKENS", "16384");
    set_env_str("STRATA_MTP_KV_SINK_TOKENS", "128");
    qsa_set_kv_q4(true);
    qsa_set_kv_int8(false);
    qsa_set_kv_hybrid(false);

    ManagedQsaState ms;
    CHECK(ms.init(g, max_cells, C));

    // Verify valid_floor_ state machine across writes and shallow/deep/ultra-deep truncates
    mtp_ring_note_write(ms.st, 0, 128, true);
    int64_t vf = -1;
    CHECK(mtp_ring_get_fields(ms.st, nullptr, nullptr, &vf, nullptr, nullptr, nullptr) && vf == 0);
    mtp_ring_note_write(ms.st, 128, 16384, true);
    CHECK(mtp_ring_get_fields(ms.st, nullptr, nullptr, &vf, nullptr, nullptr, nullptr) && vf == 0);
    mtp_ring_note_write(ms.st, 16384, 16385, true);
    CHECK(mtp_ring_get_fields(ms.st, nullptr, nullptr, &vf, nullptr, nullptr, nullptr) && vf == 16385 - R);
    CHECK(*ms.h_floor == (int32_t) (16385 - R));

    // Advance to 25000 -> vf = 25000 - 16256 = 8744; shallow rewind to 10000 keeps vf == 8744
    mtp_ring_note_write(ms.st, 16385, 25000, true);
    CHECK(mtp_ring_get_fields(ms.st, nullptr, nullptr, &vf, nullptr, nullptr, nullptr) && vf == 8744);
    mtp_ring_truncate_to(ms.st, 10000, 0);
    CHECK(mtp_ring_get_fields(ms.st, nullptr, nullptr, &vf, nullptr, nullptr, nullptr) && vf == 8744);
    CHECK(*ms.h_floor == 8744);

    // Advance to 500000 -> vf = 483744; DEEP rewind to 5000 -> vf = max(128, 5000) = 5000!
    mtp_ring_note_write(ms.st, 10000, 500000, true);
    CHECK(mtp_ring_get_fields(ms.st, nullptr, nullptr, &vf, nullptr, nullptr, nullptr) && vf == 500000 - R);
    mtp_ring_truncate_to(ms.st, 5000, 0);
    CHECK(mtp_ring_get_fields(ms.st, nullptr, nullptr, &vf, nullptr, nullptr, nullptr) && vf == 5000);
    CHECK(*ms.h_floor == 5000);

    // Verify GPU window_ids_ring_sink kernel on deep rewind (n_kv=5000 -> [0..128), n_kv=5012 -> [0..128) U [5000..5012))
    int32_t *d_st = nullptr, *d_ids = nullptr;
    ck_cuda(cudaMalloc(&d_st, 4 * 16), "d_st");
    ck_cuda(cudaMalloc(&d_ids, 4 * (size_t) C * 4), "d_ids");
    std::vector<int32_t> h_ids((size_t) C);

    auto run_single = [&](int n_kv, int floor_val, int sink_val, int expect_w, int expect_roll_start, int expect_roll_n) {
        *ms.h_floor = floor_val;
        int32_t stp[4] = {std::max(0, n_kv - 1), n_kv, n_kv / 4, n_kv};
        ck_cuda(cudaMemcpy(d_st, stp, 16, cudaMemcpyHostToDevice), "cp st");
        window_ids_ring_sink(d_st, 1, (int) C, sink_val, d_ids, C, ms.m_floor, nullptr);
        ck_cuda(cudaDeviceSynchronize(), "sync wid");
        int32_t out_st[4]{};
        ck_cuda(cudaMemcpy(out_st, d_st, 16, cudaMemcpyDeviceToHost), "d2h st");
        CHECK(out_st[3] == expect_w);
        if (expect_w > 0) {
            ck_cuda(cudaMemcpy(h_ids.data(), d_ids, (size_t) expect_w * 4, cudaMemcpyDeviceToHost), "d2h ids");
            const int n_sink = std::min(n_kv, sink_val);
            for (int j = 0; j < n_sink; ++j) { if (h_ids[(size_t) j] != j) { CHECK(false); break; } }
            for (int j = 0; j < expect_roll_n; ++j) {
                if (h_ids[(size_t) (n_sink + j)] != expect_roll_start + j) { CHECK(false); break; }
            }
        }
    };

    run_single(127, 0, 128, 127, 127, 0);
    run_single(128, 0, 128, 128, 128, 0);
    run_single(16383, 0, 128, 16383, 128, 16255);
    run_single(16384, 0, 128, 16384, 128, 16256);
    run_single(16385, 129, 128, 16384, 129, 16256);
    run_single(32767, 16511, 128, 16384, 16511, 16256);
    run_single(32768, 16512, 128, 16384, 16512, 16256);
    run_single(500000, 483744, 128, 16384, 483744, 16256);
    // Deep rewind below valid_floor_
    run_single(5000, 5000, 128, 128, 5000, 0);          // ONLY [0..128), ZERO overwritten [128..4999]!
    run_single(5012, 5000, 128, 140, 5000, 12);         // [0..128) U [5000..5012)!
    // Ultra-deep rewind below S
    mtp_ring_truncate_to(ms.st, 64, 0);
    CHECK(mtp_ring_get_fields(ms.st, nullptr, nullptr, &vf, nullptr, nullptr, nullptr) && vf == 128);
    run_single(64, 128, 128, 64, 128, 0);               // [0..64)
    run_single(200, 128, 128, 200, 128, 72);            // [0..128) U [128..200)
    // No-sink (S=0) deep rewind
    run_single(5000, 5000, 0, 0, 5000, 0);
    run_single(5001, 5000, 0, 1, 5000, 1);

    // Verify quad_ctrl, pair_ctrl, and batch kernels with 4 independent slot floors simultaneously!
    int32_t *h_fls = nullptr, *m_fls = nullptr;
    ck_cuda(cudaHostAlloc((void**) &h_fls, 64, cudaHostAllocMapped), "h_fls");
    ck_cuda(cudaHostGetDevicePointer((void**) &m_fls, h_fls, 0), "m_fls");
    h_fls[0] = 0;        // slot 0: n_kv=127
    h_fls[1] = 129;      // slot 1: n_kv=16385
    h_fls[2] = 5000;     // slot 2: rewound n_kv=5012
    h_fls[3] = 483744;   // slot 3: n_kv=500000
    const int q_nkv[4] = {127, 16385, 5012, 500000};
    const int q_exp_w[4] = {127, 16384, 140, 16384};
    const int q_exp_rs[4] = {127, 129, 5000, 483744};
    int32_t q_steps[16]{};
    for (int q = 0; q < 4; ++q) {
        q_steps[q * 4 + 0] = q_nkv[q] - 1;
        q_steps[q * 4 + 1] = q_nkv[q];
        q_steps[q * 4 + 2] = q_nkv[q] / 4;
        q_steps[q * 4 + 3] = q_nkv[q];
    }
    QuadChainCtrl qc{};
    for (int q = 0; q < 4; ++q) qc.m_floor[q] = m_fls + q;
    QuadChainCtrl* d_qc = nullptr;
    ck_cuda(cudaMalloc(&d_qc, sizeof(QuadChainCtrl)), "d_qc");
    ck_cuda(cudaMemcpy(d_qc, &qc, sizeof(QuadChainCtrl), cudaMemcpyHostToDevice), "cp qc");
    ck_cuda(cudaMemcpy(d_st, q_steps, sizeof(q_steps), cudaMemcpyHostToDevice), "cp q_steps");
    window_ids_ring_sink_quad_ctrl(d_st, 4, (int) C, (int) S, d_ids, C, d_qc, nullptr);
    ck_cuda(cudaDeviceSynchronize(), "sync quad wid");
    int32_t q_out[16]{};
    ck_cuda(cudaMemcpy(q_out, d_st, sizeof(q_out), cudaMemcpyDeviceToHost), "d2h q_out");
    for (int q = 0; q < 4; ++q) {
        CHECK(q_out[q * 4 + 3] == q_exp_w[q]);
        ck_cuda(cudaMemcpy(h_ids.data(), d_ids + (size_t) q * (size_t) C, (size_t) q_exp_w[q] * 4, cudaMemcpyDeviceToHost), "d2h qids");
        const int ns = std::min(q_nkv[q], (int) S);
        CHECK(h_ids[0] == 0 && h_ids[(size_t) (ns - 1)] == ns - 1);
        if (q_exp_w[q] > ns) {
            CHECK(h_ids[(size_t) ns] == q_exp_rs[q]);
            CHECK(h_ids[(size_t) (q_exp_w[q] - 1)] == q_nkv[q] - 1);
        }
    }

    // Batch kernel check
    ck_cuda(cudaMemcpy(d_st, q_steps, sizeof(q_steps), cudaMemcpyHostToDevice), "cp b_steps");
    window_ids_ring_sink_batch(d_st, 4, (int) C, (int) S, d_ids, C, m_fls, nullptr);
    ck_cuda(cudaDeviceSynchronize(), "sync batch wid");
    ck_cuda(cudaMemcpy(q_out, d_st, sizeof(q_out), cudaMemcpyDeviceToHost), "d2h b_out");
    for (int q = 0; q < 4; ++q) CHECK(q_out[q * 4 + 3] == q_exp_w[q]);

    // Pair ctrl check (slots 2 and 3)
    PairChainCtrl pc{};
    pc.m_floor1 = m_fls + 3;
    PairChainCtrl* d_pc = nullptr;
    ck_cuda(cudaMalloc(&d_pc, sizeof(PairChainCtrl)), "d_pc");
    ck_cuda(cudaMemcpy(d_pc, &pc, sizeof(PairChainCtrl), cudaMemcpyHostToDevice), "cp pc");
    ck_cuda(cudaMemcpy(d_st, q_steps + 8, 8 * 4, cudaMemcpyHostToDevice), "cp p_steps");
    window_ids_ring_sink_pair_ctrl(d_st, (int) C, (int) S, d_ids, C, m_fls + 2, d_pc, nullptr);
    ck_cuda(cudaDeviceSynchronize(), "sync pair wid");
    int32_t p_out[8]{};
    ck_cuda(cudaMemcpy(p_out, d_st, sizeof(p_out), cudaMemcpyDeviceToHost), "d2h p_out");
    CHECK(p_out[3] == q_exp_w[2] && p_out[7] == q_exp_w[3]);

    // End-to-end dense attention parity: wrapped sink-pinned VRAM ring vs flat kv_mode=0 reference!
    {
        const QsaShapes s = make_shapes(g);
        const int nh = (int) g.n_head, nkv = (int) g.n_head_kv, hd = (int) g.head_dim;
        // Use small ring C=256, S=128 (R=128) and flat ref of size 512, write 0..319, rewind to 180 or stay at 320!
        // Specifically test non-pow2: C=384 (96 pages), S=128 (32 pages), R=256 (64 pages), or C=320 (80 pages), S=128 (32 pages), R=192 (48 pages - NON-POW2!)
        set_env_str("STRATA_MTP_KV_RING_TOKENS", "320");
        set_env_str("STRATA_MTP_KV_SINK_TOKENS", "128");
        ManagedQsaState ring_st;
        CHECK(ring_st.init(g, 1024, 320));
        CHECK(ring_st.st.kv_mode == 2 && ring_st.st.n_slots == 80 && !ring_st.st.host.present());

        set_env_str("STRATA_MTP_KV_RING_TOKENS", nullptr);
        set_env_str("STRATA_MTP_KV_SINK_TOKENS", nullptr);
        qsa_set_kv_resident(0);
        ManagedQsaState flat_st;
        CHECK(flat_st.init(g, 1024, 0));
        CHECK(flat_st.st.kv_mode == 0);

        // Append tokens 0..699 (wraps non-pow2 R=192 more than 3x!) into BOTH states
        const int N_TOT = 700;
        const size_t cf = (size_t) nkv * (size_t) hd;
        std::vector<float> hK((size_t) N_TOT * cf), hV((size_t) N_TOT * cf);
        for (int p = 0; p < N_TOT; ++p) {
            std::vector<float> kv, vv;
            fill_token_vec(p, 0, nkv, hd, kv);
            fill_token_vec(p, 1, nkv, hd, vv);
            std::memcpy(hK.data() + (size_t) p * cf, kv.data(), cf * 4);
            std::memcpy(hV.data() + (size_t) p * cf, vv.data(), cf * 4);
        }
        float *dK = nullptr, *dV = nullptr, *dQ = nullptr, *dO_ring = nullptr, *dO_flat = nullptr, *dScr = nullptr;
        ck_cuda(cudaMalloc(&dK, hK.size() * 4), "a dK");
        ck_cuda(cudaMalloc(&dV, hV.size() * 4), "a dV");
        ck_cuda(cudaMalloc(&dQ, (size_t) nh * (size_t) hd * 4), "a dQ");
        ck_cuda(cudaMalloc(&dO_ring, (size_t) nh * (size_t) hd * 4), "a dOr");
        ck_cuda(cudaMalloc(&dO_flat, (size_t) nh * (size_t) hd * 4), "a dOf");
        const uint64_t scr_f = qsa_decode_attn_scratch_floats(320, s);
        ck_cuda(cudaMalloc(&dScr, (size_t) scr_f * 4), "a dScr");
        ck_cuda(cudaMemcpy(dK, hK.data(), hK.size() * 4, cudaMemcpyHostToDevice), "a cpK");
        ck_cuda(cudaMemcpy(dV, hV.data(), hV.size() * 4, cudaMemcpyHostToDevice), "a cpV");

        std::vector<float> hQ((size_t) nh * (size_t) hd);
        for (size_t i = 0; i < hQ.size(); ++i) hQ[i] = std::sin((float) i * 0.031f) * 0.25f;
        ck_cuda(cudaMemcpy(dQ, hQ.data(), hQ.size() * 4, cudaMemcpyHostToDevice), "a cpQ");

        for (int pos0 = 0; pos0 < N_TOT; pos0 += 128) {
            const int chunk = std::min(128, N_TOT - pos0);
            kv_append_q4(ring_st.st.k_q4, ring_st.st.v_q4, ring_st.st.page_table, pos0, chunk,
                         dK + (size_t) pos0 * cf, dV + (size_t) pos0 * cf, s, nullptr, &ring_st.st.host, nullptr);
            kv_append_q4(flat_st.st.k_q4, flat_st.st.v_q4, flat_st.st.page_table, pos0, chunk,
                         dK + (size_t) pos0 * cf, dV + (size_t) pos0 * cf, s, nullptr, &flat_st.st.host, nullptr);
        }
        mtp_ring_note_write(ring_st.st, 0, N_TOT, true);

        int32_t stp[4] = {N_TOT - 1, N_TOT, N_TOT / 4, N_TOT};
        ck_cuda(cudaMemcpy(d_st, stp, 16, cudaMemcpyHostToDevice), "a stp");
        window_ids_ring_sink(d_st, 1, 320, 128, d_ids, 320, ring_st.m_floor, nullptr);
        qsa_decode_attn_batch(dQ, qsa_attn_pools(ring_st.st), d_ids, d_st, 320, s, dScr, dO_ring, 1, nullptr);
        qsa_decode_attn_batch(dQ, qsa_attn_pools(flat_st.st), d_ids, d_st, 320, s, dScr, dO_flat, 1, nullptr);
        ck_cuda(cudaDeviceSynchronize(), "sync attn parity");

        std::vector<float> o_r((size_t) nh * (size_t) hd), o_f((size_t) nh * (size_t) hd);
        ck_cuda(cudaMemcpy(o_r.data(), dO_ring, o_r.size() * 4, cudaMemcpyDeviceToHost), "d2h or");
        ck_cuda(cudaMemcpy(o_f.data(), dO_flat, o_f.size() * 4, cudaMemcpyDeviceToHost), "d2h of");
        float max_diff = 0.0f;
        for (size_t i = 0; i < o_r.size(); ++i) max_diff = std::max(max_diff, std::fabs(o_r[i] - o_f[i]));
        CHECK(max_diff == 0.0f);
        std::printf("  non-pow2 ring (C=320, S=128, R=192 @ pos=700) vs flat kv_mode=0 attn max_diff = %.6g\n", max_diff);

        cudaFree(dK); cudaFree(dV); cudaFree(dQ); cudaFree(dO_ring); cudaFree(dO_flat); cudaFree(dScr);
    }

    cudaFree(d_qc); cudaFree(d_pc); cudaFreeHost(h_fls); cudaFree(d_st); cudaFree(d_ids);
}

void test_snapshot_roundtrip_and_v1_compat(const ModelGeometry& g) {
    std::printf("[Test 5] Compact ring snapshot round-trip, prefix rewind, direct copy, & v1 backward-compat...\n");
    const int64_t C = 16384, S = 128, R = C - S, max_cells = 524288;
    const QsaShapes s = make_shapes(g);
    qsa_set_kv_q4(true);
    qsa_set_kv_int8(false);
    qsa_set_kv_hybrid(false);
    qsa_set_kv_resident(0);

    // 5a. Compact ring save & restore at upto=500000
    set_env_str("STRATA_MTP_KV_RING_TOKENS", "16384");
    set_env_str("STRATA_MTP_KV_SINK_TOKENS", "128");
    {
        ManagedQsaState st1, st2, st3;
        CHECK(st1.init(g, max_cells, C));
        CHECK(st2.init(g, max_cells, C));
        CHECK(st3.init(g, max_cells, C));

        // Fill st1 VRAM ring with deterministic unique page patterns for every physical page
        const size_t q4_pg = (size_t) g.n_head_kv * (size_t) s.page_size * (size_t) kv_q4_bytes_per_head((int) g.head_dim);
        const size_t ring_bytes = (size_t) st1.st.n_slots * q4_pg;
        std::vector<uint8_t> k_pat(ring_bytes), v_pat(ring_bytes);
        for (size_t b = 0; b < ring_bytes; ++b) {
            k_pat[b] = (uint8_t) ((b * 37u + b / q4_pg * 13u + 5u) & 0xFFu);
            v_pat[b] = (uint8_t) ((b * 53u + b / q4_pg * 29u + 11u) & 0xFFu);
        }
        ck_cuda(cudaMemcpy(st1.st.k_q4, k_pat.data(), ring_bytes, cudaMemcpyHostToDevice), "fill k_pat");
        ck_cuda(cudaMemcpy(st1.st.v_q4, v_pat.data(), ring_bytes, cudaMemcpyHostToDevice), "fill v_pat");
        mtp_ring_note_write(st1.st, 0, 500000, true);

        const size_t est_bytes = conversation_kv_bytes(st1.st, g, 500000, false);
        CHECK(est_bytes >= (size_t) C * 576u + 64u && est_bytes <= (size_t) C * 576u + 4096u);

        ConversationKv snap;
        std::string err;
        CHECK(conversation_kv_save(snap, st1.st, g, 500000, false, err));
        if (!err.empty()) std::fprintf(stderr, "  save err: %s\n", err.c_str());
        CHECK((snap.format & 64) != 0);
        CHECK(snap.cells == C);
        CHECK(snap.pooled.size() == 64);
        CHECK(snap.k.size() == (size_t) C * 288u && snap.v.size() == (size_t) C * 288u && snap.pooled.size() == 64u);
        CHECK(snap.bytes() == est_bytes);
        std::printf("  500K compact snapshot size = %.2f MiB (vs %.2f MiB linear)\n",
                    (double) snap.bytes() / 1048576.0, (500000.0 * 576.0) / 1048576.0);

        // Restore full 500000 into st2
        CHECK(conversation_kv_restore(snap, st2.st, g, 500000, false, err));
        if (!err.empty()) std::fprintf(stderr, "  restore err: %s\n", err.c_str());
        int64_t vf2 = -1;
        CHECK(mtp_ring_get_fields(st2.st, nullptr, nullptr, &vf2, nullptr, nullptr, nullptr));
        CHECK(vf2 == 500000 - R);
        CHECK(*st2.h_floor == (int32_t) (500000 - R));

        // Verify byte-exact match on GPU VRAM ring!
        uint64_t fp = 0;
        CHECK(conversation_kv_verify(snap, st2.st, g, 500000, false, fp, err));
        std::vector<uint8_t> k_got(ring_bytes), v_got(ring_bytes);
        ck_cuda(cudaMemcpy(k_got.data(), st2.st.k_q4, ring_bytes, cudaMemcpyDeviceToHost), "d2h k_got");
        ck_cuda(cudaMemcpy(v_got.data(), st2.st.v_q4, ring_bytes, cudaMemcpyDeviceToHost), "d2h v_got");
        CHECK(k_got == k_pat);
        CHECK(v_got == v_pat);

        // 5b. Deep prefix restore (500000 -> 5000): truncate_to floor invariant clamps valid_floor_ = max(128, 5000) = 5000!
        CHECK(conversation_kv_restore_prefix(snap, st3.st, g, 500000, 5000, false, err));
        int64_t vf3 = -1;
        CHECK(mtp_ring_get_fields(st3.st, nullptr, nullptr, &vf3, nullptr, nullptr, nullptr));
        CHECK(vf3 == 5000);
        CHECK(*st3.h_floor == 5000);
        // Sink pages [0..31] in st3 MUST match st1 bit-for-bit!
        const size_t sink_bytes = 32u * q4_pg;
        std::vector<uint8_t> k_sink3(sink_bytes), v_sink3(sink_bytes);
        ck_cuda(cudaMemcpy(k_sink3.data(), st3.st.k_q4, sink_bytes, cudaMemcpyDeviceToHost), "d2h sink3 k");
        ck_cuda(cudaMemcpy(v_sink3.data(), st3.st.v_q4, sink_bytes, cudaMemcpyDeviceToHost), "d2h sink3 v");
        CHECK(std::memcmp(k_sink3.data(), k_pat.data(), sink_bytes) == 0);
        CHECK(std::memcmp(v_sink3.data(), v_pat.data(), sink_bytes) == 0);

        // 5c. Persist a post-truncate_to valid_floor_ (5000) after appending 16 tokens (upto=5016)
        mtp_ring_truncate_to(st1.st, 5000, 0);
        mtp_ring_note_write(st1.st, 5000, 5016, true);
        ConversationKv snap_rewound;
        CHECK(conversation_kv_save(snap_rewound, st1.st, g, 5016, false, err));
        ManagedQsaState st_rw;
        CHECK(st_rw.init(g, max_cells, C));
        CHECK(conversation_kv_restore(snap_rewound, st_rw.st, g, 5016, false, err));
        int64_t vf_rw = -1;
        CHECK(mtp_ring_get_fields(st_rw.st, nullptr, nullptr, &vf_rw, nullptr, nullptr, nullptr));
        CHECK(vf_rw == 5000 && *st_rw.h_floor == 5000);

        // 5d. Direct D2D conversation_kv_copy between two VRAM-only rings
        ManagedQsaState st_cp;
        CHECK(st_cp.init(g, max_cells, C));
        CHECK(conversation_kv_copy(st2.st, st_cp.st, g, 500000, false, err, false, 0));
        int64_t vf_cp = -1;
        CHECK(mtp_ring_get_fields(st_cp.st, nullptr, nullptr, &vf_cp, nullptr, nullptr, nullptr));
        CHECK(vf_cp == 500000 - R && *st_cp.h_floor == (int32_t) (500000 - R));
        ck_cuda(cudaMemcpy(k_got.data(), st_cp.st.k_q4, ring_bytes, cudaMemcpyDeviceToHost), "d2h cp k");
        CHECK(k_got == k_pat);
    }

    // 5e. Backward-compatibility: restore a LEGACY v1 snapshot (format=2, no bit 64, empty pooled, full linear 20000 cells)
    //     into a NEW VRAM-only sink-pinned ring (16K + 128 sink)!
    {
        set_env_str("STRATA_MTP_KV_RING_TOKENS", nullptr);
        set_env_str("STRATA_MTP_KV_SINK_TOKENS", nullptr);
        qsa_set_kv_resident(65536);

        ManagedQsaState v1_src;
        CHECK(v1_src.init(g, 65536, 16384));
        CHECK(v1_src.st.kv_mode == 2 && v1_src.st.host.present());

        const int64_t upto_v1 = 20000;   // 5000 pages
        const size_t q4_pg = (size_t) g.n_head_kv * (size_t) s.page_size * (size_t) kv_q4_bytes_per_head((int) g.head_dim);
        const int64_t n_pg = upto_v1 / 4;
        std::vector<uint8_t> lin_k((size_t) n_pg * q4_pg), lin_v((size_t) n_pg * q4_pg);
        for (int64_t p = 0; p < n_pg; ++p) {
            std::memset(lin_k.data() + (size_t) p * q4_pg, (int) ((p * 7 + 3) & 0xFF), q4_pg);
            std::memset(lin_v.data() + (size_t) p * q4_pg, (int) ((p * 11 + 9) & 0xFF), q4_pg);
        }
        ck_cuda(cudaMemcpy(v1_src.st.host.k_q4, lin_k.data(), lin_k.size(), cudaMemcpyHostToDevice), "v1 k");
        ck_cuda(cudaMemcpy(v1_src.st.host.v_q4, lin_v.data(), lin_v.size(), cudaMemcpyHostToDevice), "v1 v");

        ConversationKv v1_snap;
        std::string err;
        CHECK(conversation_kv_save(v1_snap, v1_src.st, g, upto_v1, false, err));
        CHECK((v1_snap.format & 64) == 0);       // Confirm legacy v1 format!
        CHECK(v1_snap.pooled.empty());
        CHECK(v1_snap.cells == upto_v1);

        // Now restore legacy v1 snapshot into a NEW VRAM-only 16K + 128-sink ring!
        set_env_str("STRATA_MTP_KV_RING_TOKENS", "16384");
        set_env_str("STRATA_MTP_KV_SINK_TOKENS", "128");
        ManagedQsaState vram_dst;
        CHECK(vram_dst.init(g, 65536, 16384));
        CHECK(vram_dst.st.kv_mode == 2 && !vram_dst.st.host.present());

        CHECK(conversation_kv_restore(v1_snap, vram_dst.st, g, upto_v1, false, err));
        if (!err.empty()) std::fprintf(stderr, "  v1->vram err: %s\n", err.c_str());
        int64_t vf_v1 = -1;
        CHECK(mtp_ring_get_fields(vram_dst.st, nullptr, nullptr, &vf_v1, nullptr, nullptr, nullptr));
        CHECK(vf_v1 == upto_v1 - (16384 - 128));   // 20000 - 16256 = 3744!
        CHECK(*vram_dst.h_floor == 3744);

        uint64_t fp = 0;
        CHECK(conversation_kv_verify(v1_snap, vram_dst.st, g, upto_v1, false, fp, err));
        std::printf("  v1 legacy (20K) -> VRAM-only 16K+128-sink restore & verify PASS (valid_floor=%lld)\n",
                    (long long) vf_v1);
    }
}

// ============================================================================
// Test 6: Production main QSA SharedKvArena (p.mode == 0 && use_shared == true)
//         NEVER enters the MTP ring/sink path, NEVER overwrites dev_page_table,
//         and NEVER leaks into mtp_ring_map()!
// ============================================================================
void test_shared_kv_arena_mode0_untouched(const ModelGeometry& g) {
    std::printf("[Test 6] SharedKvArena main QSA layers (p.mode==0 && use_shared): dev_page_table untouched & mtp_ring_map empty...\n");
    set_env_str("STRATA_MTP_KV_RING_TOKENS", "16384");
    set_env_str("STRATA_MTP_KV_SINK_TOKENS", "128");
    qsa_set_kv_q4(true);
    qsa_set_kv_int8(false);
    qsa_set_kv_hybrid(false);
    qsa_set_kv_resident(0);

    const int64_t max_cells = 1024;
    const QsaShapes s = make_shapes(g);
    const int64_t pages = max_cells / s.page_size;

    std::string err;
    auto arena = shared_kv_create_arena(g, /*n_qsa_layers=*/2, /*qsa_ord0=*/0, /*total_cells=*/128,
                                        qsa_kv_format_configured(), qsa_kv_rot_configured(),
                                        /*idx_pooled_fp16=*/false, /*device=*/0, err, /*idx_pooled_fp8=*/false);
    CHECK(arena != nullptr);
    if (!arena) {
        std::fprintf(stderr, "  shared_kv_create_arena failed: %s\n", err.c_str());
        return;
    }

    const uint64_t bytes0 = qsa_state_bytes(g, max_cells, /*with_rope=*/false, /*ring_cells=*/0,
                                            /*external_kv_pool=*/true, /*with_page_table=*/true);
    const uint64_t bytes1 = qsa_state_bytes(g, max_cells, /*with_rope=*/false, /*ring_cells=*/0,
                                            /*external_kv_pool=*/true, /*with_page_table=*/false);
    void *mem0 = nullptr, *mem1 = nullptr;
    ck_cuda(cudaMalloc(&mem0, (size_t) bytes0), "malloc shared qsa0");
    ck_cuda(cudaMalloc(&mem1, (size_t) bytes1), "malloc shared qsa1");

    QsaState st0{}, st1{}, dummy_rope{};
    std::shared_ptr<SharedKvBinding> binding;

    const uint64_t used0 = qsa_state_init(g, max_cells, mem0, st0, &dummy_rope, /*ring_cells=*/0,
                                          arena, &binding, /*shared_layer_idx=*/0);
    CHECK(used0 > 0);
    CHECK(st0.kv_mode == 0);
    CHECK(binding != nullptr && st0.shared_kv == binding);
    CHECK(st0.page_table == binding->dev_page_table);

    // Every entry in binding->dev_page_table MUST remain -1 (unmapped), NOT 0..pages-1!
    std::vector<int32_t> h_pt((size_t) pages, 0);
    ck_cuda(cudaMemcpy(h_pt.data(), binding->dev_page_table, (size_t) pages * sizeof(int32_t), cudaMemcpyDeviceToHost),
            "d2h shared pt0");
    int bad0 = 0;
    for (int64_t i = 0; i < pages; ++i) {
        if (h_pt[(size_t) i] != -1) { ++bad0; break; }
    }
    CHECK(bad0 == 0);
    // mtp_ring_map() MUST NOT contain st0!
    CHECK(!mtp_ring_get_fields(st0, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr));

    // Write a sentinel entry at page 0, then init layer 1 sharing &binding and confirm untouched!
    const int32_t sentinel = 42;
    ck_cuda(cudaMemcpy(binding->dev_page_table, &sentinel, sizeof(int32_t), cudaMemcpyHostToDevice), "h2d sentinel");
    const uint64_t used1 = qsa_state_init(g, max_cells, mem1, st1, &dummy_rope, /*ring_cells=*/0,
                                          arena, &binding, /*shared_layer_idx=*/1);
    CHECK(used1 > 0);
    CHECK(st1.kv_mode == 0 && st1.shared_kv == binding && st1.page_table == binding->dev_page_table);
    ck_cuda(cudaMemcpy(h_pt.data(), binding->dev_page_table, (size_t) pages * sizeof(int32_t), cudaMemcpyDeviceToHost),
            "d2h shared pt1");
    int bad1 = (h_pt[0] != sentinel) ? 1 : 0;
    for (int64_t i = 1; i < pages; ++i) {
        if (h_pt[(size_t) i] != -1) { ++bad1; break; }
    }
    CHECK(bad1 == 0);
    CHECK(!mtp_ring_get_fields(st1, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr));

    qsa_kv_host_release(st1);
    qsa_kv_host_release(st0);
    binding.reset();
    arena.reset();
    ck_cuda(cudaFree(mem1), "free shared qsa1");
    ck_cuda(cudaFree(mem0), "free shared qsa0");
    std::printf("  SharedKvArena mode=0 dev_page_table (-1 + sentinel) & empty mtp_ring_map PASS\n");
}

// ============================================================================
// Test 7: P0 linear-path rejections (conversation_kv_source, conversation_kv_swap_prepare,
//         conversation_stream_hydrate_v2_to_sessions) + Medium #4 corrupt metadata overflow guards
// ============================================================================
void test_snapshot_rejection_and_corrupt_meta(const ModelGeometry& g) {
    std::printf("[Test 7] Snapshot linear-path rejections (source/swap/stream_hydrate) & corrupt meta overflow guards...\n");
    qsa_set_kv_q4(true);
    qsa_set_kv_int8(false);
    qsa_set_kv_hybrid(false);
    qsa_set_kv_resident(0);

    const int64_t max_cells = 4096;
    const int64_t ring_cells = 1024;   // 256 slots (32 sink + 224 rolling)
    const int64_t upto = 2048;         // > ring_cells: would overflow VRAM if treated linearly!
    std::string err;

    // Create a VRAM-only 1024 + 128-sink MTP ring
    set_env_str("STRATA_MTP_KV_RING_TOKENS", "1024");
    set_env_str("STRATA_MTP_KV_SINK_TOKENS", "128");
    ManagedQsaState vram_ring;
    CHECK(vram_ring.init(g, max_cells, ring_cells));
    CHECK(vram_ring.st.kv_mode == 2 && !vram_ring.st.host.present());
    mtp_ring_note_write(vram_ring.st, 0, upto, true);

    // 7a. conversation_kv_source MUST reject VRAM-only MTP ring cleanly!
    {
        SessionKvSource src{};
        err.clear();
        const bool ok = conversation_kv_source(src, vram_ring.st, g, upto, /*index=*/false, err);
        CHECK(!ok && !err.empty());
    }

    // Save a compact MTP ring snapshot at upto = 2048
    ConversationKv compact_snap;
    err.clear();
    CHECK(conversation_kv_save(compact_snap, vram_ring.st, g, upto, /*index=*/false, err));
    CHECK((compact_snap.format & 64) != 0);

    // Create a legacy host-backed mode-2 draft QsaState (max_cells=4096, ring=1024)
    set_env_str("STRATA_MTP_KV_RING_TOKENS", nullptr);
    set_env_str("STRATA_MTP_KV_SINK_TOKENS", nullptr);
    qsa_set_kv_resident(max_cells);
    ManagedQsaState host_draft;
    CHECK(host_draft.init(g, max_cells, ring_cells));
    CHECK(host_draft.st.kv_mode == 2 && host_draft.st.host.present());

    // Save a legacy linear snapshot at upto = 2048
    ConversationKv linear_snap;
    err.clear();
    CHECK(conversation_kv_save(linear_snap, host_draft.st, g, upto, /*index=*/false, err));
    CHECK((linear_snap.format & 64) == 0 && linear_snap.cells == upto);

    // 7b. conversation_kv_swap_prepare MUST reject compact MTP ring image against host-backed state
    //     AND reject VRAM-only ring state!
    {
        SessionState ss{};
        ss.max_cells = max_cells;
        ss.qsa_alloc = 0;
        ss.qsa_ord0 = 0;
        ss.qsa_states = nullptr;

        SavedConversation incoming_compact;
        incoming_compact.live.ids.assign((size_t) upto, 7);
        incoming_compact.kv.push_back(compact_snap);
        ConversationSwapPlan plan;
        err.clear();
        const bool ok_compact = conversation_kv_swap_prepare(plan, incoming_compact, ss, g, &host_draft.st, 512, err);
        CHECK(!ok_compact && !err.empty() && plan.layers.empty());

        SavedConversation incoming_linear;
        incoming_linear.live.ids.assign((size_t) upto, 7);
        incoming_linear.kv.push_back(linear_snap);
        ConversationSwapPlan plan2;
        err.clear();
        const bool ok_vram = conversation_kv_swap_prepare(plan2, incoming_linear, ss, g, &vram_ring.st, 512, err);
        CHECK(!ok_vram && !err.empty() && plan2.layers.empty());
    }

    // 7c. conversation_stream_hydrate_v2_to_sessions MUST cleanly reject:
    //     (i) legacy v2 linear file (2048 cells) -> VRAM-only 1024-cell ring (prevents GPU VRAM overflow!)
    //     (ii) compact v2 file (kFormatCompactMtpRing) -> host-backed mode-2 state AND VRAM-only ring!
#if !defined(_WIN32) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    {
        qsa_set_kv_resident(0);
        ManagedQsaState main_qsa;
        CHECK(main_qsa.init(g, max_cells, 0));
        CHECK(main_qsa.st.kv_mode == 0);

        ConversationKv main_snap;
        err.clear();
        CHECK(conversation_kv_save(main_snap, main_qsa.st, g, upto, /*index=*/true, err));
        CHECK(main_snap.idx_dim == g.idx_key_dim && main_snap.idx_dim > 0);

        auto write_v2 = [&](const std::string& path, const ConversationKv& draft_kv) -> bool {
            SavedConversation sc;
            sc.layer_lo = 0;
            sc.layer_hi = 4;
            sc.live.ids.assign((size_t) upto, 11);
            sc.kv.push_back(main_snap);
            ConversationKv dkv = draft_kv;
            dkv.idx_dim = 0;   // marks last KV layer as draft in STRSESS v2
            sc.kv.push_back(std::move(dkv));
            SessionFileIdentity id{0x123456789abcdef0ull, 0x0fedcba987654321ull};
            SessionV2WriteOptions wo;
            wo.io_threads = 2;
            size_t written = 0;
            std::string werr;
            const bool wok = session_file_write_v2(path, sc, id, written, werr, wo);
            if (!wok) std::fprintf(stderr, "  write_v2 failed: %s\n", werr.c_str());
            return wok;
        };

        const std::string base_tmp = "/tmp/mtp_ring_sink_test_" + std::to_string((long long) getpid());
        const std::string legacy_path = base_tmp + "_legacy.strsess";
        const std::string compact_path = base_tmp + "_compact.strsess";
        CHECK(write_v2(legacy_path, linear_snap));
        CHECK(write_v2(compact_path, compact_snap));

        SessionState ss{};
        ss.max_cells = max_cells;
        ss.qsa_alloc = 1;
        ss.qsa_ord0 = 0;
        ss.qsa_states = &main_qsa.st;
        SessionFileIdentity id{0x123456789abcdef0ull, 0x0fedcba987654321ull};

        std::vector<int32_t> out_toks;
        std::vector<ConversationImageKey> out_imgs;
        bool out_cvec = false;

        // (i) Legacy linear v2 file (2048 cells) -> VRAM-only 1024-cell ring target MUST reject in validate_kv_layer!
        {
            std::vector<StreamHydrateStageTarget> targets = {{&ss, &g, &vram_ring.st, 0}};
            err.clear();
            const bool ok = conversation_stream_hydrate_v2_to_sessions(
                legacy_path, id, targets, out_toks, out_imgs, out_cvec, err);
            CHECK(!ok);
            CHECK(err.find("VRAM-only/compact MTP ring") != std::string::npos);
        }

        // (ii) Compact v2 file -> host-backed mode-2 target MUST reject in validate_kv_layer!
        {
            std::vector<StreamHydrateStageTarget> targets = {{&ss, &g, &host_draft.st, 0}};
            err.clear();
            const bool ok = conversation_stream_hydrate_v2_to_sessions(
                compact_path, id, targets, out_toks, out_imgs, out_cvec, err);
            CHECK(!ok);
            CHECK(err.find("VRAM-only/compact MTP ring") != std::string::npos);
        }

        // (iii) Compact v2 file -> VRAM-only ring target MUST also reject cleanly in validate_kv_layer!
        {
            std::vector<StreamHydrateStageTarget> targets = {{&ss, &g, &vram_ring.st, 0}};
            err.clear();
            const bool ok = conversation_stream_hydrate_v2_to_sessions(
                compact_path, id, targets, out_toks, out_imgs, out_cvec, err);
            CHECK(!ok);
            CHECK(err.find("VRAM-only/compact MTP ring") != std::string::npos);
        }

        (void) std::remove(legacy_path.c_str());
        (void) std::remove(compact_path.c_str());
    }
#endif

    // 7d. Medium #4: Corrupt CompactMtpRingMetaV1 alignment & signed int64_t overflow guards
    {
        struct RawCompactMeta {
            uint64_t magic;
            uint32_t version;
            uint32_t flags;
            int64_t upto_cells;
            int64_t valid_floor;
            int64_t sink_tokens;
            int64_t ring_tokens;
            int64_t roll_begin_page;
            int64_t roll_pages;
        };
        static_assert(sizeof(RawCompactMeta) == 64, "meta size must be 64");

        auto read_meta = [](const ConversationBuffer& buf, RawCompactMeta& out) {
            uint8_t raw[64]{};
            buf.visit(0, 64, [&](const uint8_t* p, size_t n, size_t at) {
                std::memcpy(raw + at, p, n);
                return true;
            });
            std::memcpy(&out, raw, 64);
        };
        auto write_meta = [](ConversationBuffer& buf, const RawCompactMeta& in) {
            uint8_t raw[64]{};
            std::memcpy(raw, &in, 64);
            buf.resize_for_overwrite(64);
            buf.visit(0, 64, [&](uint8_t* p, size_t n, size_t at) {
                std::memcpy(p, raw + at, n);
                return true;
            });
        };

        RawCompactMeta base_meta{};
        read_meta(compact_snap.pooled, base_meta);

        // Unaligned sink_tokens (not multiple of page_size=4)
        {
            ConversationKv bad = compact_snap;
            RawCompactMeta m = base_meta;
            m.sink_tokens = 3;
            write_meta(bad.pooled, m);
            err.clear();
            CHECK(!conversation_kv_validate(bad, vram_ring.st, g, upto, /*index=*/false, err));
        }
        // roll_pages == INT64_MAX (would signed-overflow saved_sink_pages + meta.roll_pages)
        {
            ConversationKv bad = compact_snap;
            RawCompactMeta m = base_meta;
            m.roll_pages = INT64_MAX;
            write_meta(bad.pooled, m);
            err.clear();
            CHECK(!conversation_kv_validate(bad, vram_ring.st, g, upto, /*index=*/false, err));
        }
        // roll_begin_page == INT64_MAX with roll_pages == 1 (would signed-overflow roll_begin_page + roll_pages)
        {
            ConversationKv bad = compact_snap;
            RawCompactMeta m = base_meta;
            m.roll_begin_page = INT64_MAX;
            m.roll_pages = 1;
            write_meta(bad.pooled, m);
            err.clear();
            CHECK(!conversation_kv_validate(bad, vram_ring.st, g, upto, /*index=*/false, err));
        }
        // roll_begin_page > total_pages
        {
            ConversationKv bad = compact_snap;
            RawCompactMeta m = base_meta;
            m.roll_begin_page = 600;
            m.roll_pages = 10;
            write_meta(bad.pooled, m);
            err.clear();
            CHECK(!conversation_kv_validate(bad, vram_ring.st, g, upto, /*index=*/false, err));
        }
    }
    std::printf("  source / swap / stream_hydrate rejections & corrupt meta overflow guards PASS\n");
}

// ============================================================================
// Test 8: P1 M=16 and M=32 per-slot batch floor buffer (256 B = 64 x int32_t,
//         m_floor + 4) — zero stale floors at i >= 8 and zero OOB!
// ============================================================================
void test_batch_floor_m16_m32(const ModelGeometry& g) {
    std::printf("[Test 8] Batch per-row floor regression at M=16 and M=32 (256 B h_floor_/m_floor_, m_floor+4)...\n");
    (void) g;
    constexpr int C = 256;
    constexpr int S = 32;
    constexpr int R = C - S;   // 224
    constexpr size_t kFloorBytes = 256;   // 64 x int32_t (matches mtp.cpp)

    int32_t *h_floor = nullptr, *m_floor = nullptr;
    ck_cuda(cudaHostAlloc((void**) &h_floor, kFloorBytes, cudaHostAllocMapped), "alloc 256B h_floor");
    std::memset(h_floor, 0, kFloorBytes);
    ck_cuda(cudaHostGetDevicePointer((void**) &m_floor, h_floor, 0), "get 256B m_floor");

    for (const int M : {16, 32}) {
        int32_t *d_steps = nullptr, *d_ids = nullptr;
        ck_cuda(cudaMalloc(&d_steps, (size_t) M * 4 * sizeof(int32_t)), "d_steps M");
        ck_cuda(cudaMalloc(&d_ids, (size_t) M * (size_t) C * sizeof(int32_t)), "d_ids M");

        std::vector<int32_t> h_steps((size_t) M * 4);
        std::vector<int> exp_w((size_t) M), exp_n_sink((size_t) M), exp_roll_start((size_t) M), exp_roll_n((size_t) M);

        // Poison h_floor[0..3] with sentinel non-zero values to ensure kernel reads strictly from m_floor + 4 + q!
        h_floor[0] = 999999;
        h_floor[1] = 888888;
        h_floor[2] = 777777;
        h_floor[3] = 666666;
        for (int i = 0; i < M; ++i) {
            // Mix pre-wrap, post-wrap, rewound valid_floor_, and deep-rewind rows across ALL indices 0..31 (esp. 8..31!)
            int n_kv = 0;
            int fl = 0;
            if (i % 4 == 0) {
                n_kv = 20 + i * 5;        // pre-wrap / small
                fl = (i >= 8) ? (S + 10 + i) : 0;
            } else if (i % 4 == 1) {
                n_kv = 1000 + i * 37;     // post-wrap with normal rolling floo
                fl = n_kv - R;
            } else if (i % 4 == 2) {
                n_kv = 600 + i * 19;      // partial rewind: floor > n_kv - R and floor < n_kv
                fl = n_kv - 40 - (i % 7);
            } else {
                n_kv = 500 + i * 13;      // deep rewind: valid_floor_ == n_kv (only sink attended!)
                fl = n_kv;
            }
            ((volatile int32_t*) h_floor)[4 + i] = fl;
            h_steps[(size_t) i * 4 + 0] = std::max(0, n_kv - 1);
            h_steps[(size_t) i * 4 + 1] = n_kv;
            h_steps[(size_t) i * 4 + 2] = n_kv / 4;
            h_steps[(size_t) i * 4 + 3] = n_kv;

            const int n_sink = std::min(n_kv, S);
            const int start_raw = std::max(n_sink, n_kv - R);
            const int start = std::min(n_kv, std::max(start_raw, fl));
            const int roll_n = std::max(0, n_kv - start);
            exp_n_sink[(size_t) i] = n_sink;
            exp_roll_start[(size_t) i] = start;
            exp_roll_n[(size_t) i] = roll_n;
            exp_w[(size_t) i] = n_sink + roll_n;
        }
        std::atomic_thread_fence(std::memory_order_seq_cst);

        ck_cuda(cudaMemcpy(d_steps, h_steps.data(), h_steps.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d steps M");
        window_ids_ring_sink_batch(d_steps, M, C, S, d_ids, C, m_floor + 4, nullptr);
        ck_cuda(cudaDeviceSynchronize(), "sync batch M");

        std::vector<int32_t> out_steps((size_t) M * 4);
        std::vector<int32_t> out_ids((size_t) M * (size_t) C);
        ck_cuda(cudaMemcpy(out_steps.data(), d_steps, out_steps.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "d2h steps M");
        ck_cuda(cudaMemcpy(out_ids.data(), d_ids, out_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost), "d2h ids M");

        for (int i = 0; i < M; ++i) {
            CHECK(out_steps[(size_t) i * 4 + 3] == exp_w[(size_t) i]);
            const int32_t* row = out_ids.data() + (size_t) i * (size_t) C;
            for (int j = 0; j < exp_n_sink[(size_t) i]; ++j) {
                if (row[j] != j) { CHECK(false); break; }
            }
            for (int j = 0; j < exp_roll_n[(size_t) i]; ++j) {
                if (row[exp_n_sink[(size_t) i] + j] != exp_roll_start[(size_t) i] + j) { CHECK(false); break; }
            }
        }
        ck_cuda(cudaFree(d_ids), "free d_ids M");
        ck_cuda(cudaFree(d_steps), "free d_steps M");
    }

    ck_cuda(cudaFreeHost(h_floor), "free 256B h_floor");
    std::printf("  M=16 and M=32 per-slot batch floor (m_floor+4, 256 B) PASS\n");
}
#endif

}  // namespace

int main() {
#ifndef STRATA_Q4_OPT
    std::printf("mtp_ring_sink_test: skipped (STRATA_Q4_OPT not defined)\n");
    return 77;
#else
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::fprintf(stderr, "mtp_ring_sink_test: no CUDA device available\n");
        return 77;
    }
    const ModelGeometry g = make_q4_mtp_geom();
    test_default_zero_identity(g);
    test_non_pow2_page_table_and_vram_only(g);
    test_kv_append_gather_and_sink_immutability(g);
    test_truncate_to_valid_floor_and_attn_parity(g);
    test_snapshot_roundtrip_and_v1_compat(g);
    test_shared_kv_arena_mode0_untouched(g);
    test_snapshot_rejection_and_corrupt_meta(g);
    test_batch_floor_m16_m32(g);

    if (g_fail == 0) {
        std::printf("mtp_ring_sink_test: ALL PASS\n");
        return 0;
    }
    std::fprintf(stderr, "mtp_ring_sink_test: %d FAILED\n", g_fail);
    return 1;
#endif
}
