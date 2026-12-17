// engine/tests/qsa/qsa_idx_fp8_snapshot_helper.cpp
// C++20 helper for qsa_idx_fp8_parity: exercises conversation_snapshot FP8 E4M3 save/restore/copy/pin paths.
#include <cuda_runtime.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/layer.hpp"
#include "strata/core/session.hpp"
#include "strata/core/shared_kv_pool.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/qsa.hpp"

#define CHECK_CUDA_H(expr)                                                                                    \
    do {                                                                                                      \
        cudaError_t _ce = (expr);                                                                             \
        if (_ce != cudaSuccess) {                                                                             \
            std::fprintf(stderr, "CUDA ERROR %s:%d: %s (%s)\n", __FILE__, __LINE__, #expr,                    \
                         cudaGetErrorString(_ce));                                                            \
            return 1;                                                                                         \
        }                                                                                                     \
    } while (0)

#define REQUIRE_H(cond, msg)                                                                                  \
    do {                                                                                                      \
        if (!(cond)) {                                                                                        \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, (msg));                              \
            return 1;                                                                                         \
        }                                                                                                     \
    } while (0)

extern "C" int test_conversation_snapshot_fp8_roundtrip(void* stream_ptr) {
#ifndef STRATA_Q4_OPT
    (void) stream_ptr;
    return 0;
#else
    using namespace strata::kernels;
    cudaStream_t st = static_cast<cudaStream_t>(stream_ptr);
    const strata::core::ModelGeometry g = strata::core::kCompiledGeometry;
    const QsaShapes s = qsa_real_shapes();
    int dev = 0;
    CHECK_CUDA_H(cudaGetDevice(&dev));
    std::string err;

    const int64_t upto = 205;  // non-4-aligned: 52 pages (cells = 208), pooled_rows = 205/4 + 1 = 52
    const int64_t cells = ((upto + s.page_size - 1) / s.page_size) * s.page_size;
    const int64_t pooled_rows = upto / s.idx_block + 1;
    const size_t want_pooled_bytes = (size_t) pooled_rows * (size_t) g.idx_key_dim * 1u;
    const int64_t max_cells = 512;
    const int64_t max_pages = max_cells / s.page_size;

    // (a) SharedKvArena FP8 save / prefix_reusable / restore / pinned async save roundtrip
    auto arena = strata::core::shared_kv_create_arena(
        g, /*n_qsa_layers=*/1, /*qsa_ord0=*/0, /*total_cells=*/2048,
        kKvQ4, /*kv_rot=*/true, /*idx_pooled_fp16=*/true, dev, err, /*idx_pooled_fp8=*/true);
    REQUIRE_H(arena != nullptr, err.c_str());
    REQUIRE_H(arena->idx_pooled_fp8 && !arena->idx_pooled_fp16, "Arena must be FP8 only");

    int32_t *d_pt_a = nullptr, *d_pt_b = nullptr;
    CHECK_CUDA_H(cudaMalloc(&d_pt_a, (size_t) max_pages * sizeof(int32_t)));
    CHECK_CUDA_H(cudaMalloc(&d_pt_b, (size_t) max_pages * sizeof(int32_t)));
    auto bind_a = strata::core::shared_kv_create_binding(arena, d_pt_a, max_pages, err);
    auto bind_b = strata::core::shared_kv_create_binding(arena, d_pt_b, max_pages, err);
    REQUIRE_H(bind_a != nullptr && bind_b != nullptr, err.c_str());
    REQUIRE_H(strata::core::shared_kv_prepare_write(*bind_a, 0, upto, st, err), err.c_str());
    CHECK_CUDA_H(cudaStreamSynchronize(st));

    auto make_shared_qsa = [&](const std::shared_ptr<strata::core::SharedKvBinding>& bind) {
        strata::core::QsaState qs{};
        qs.k_q4 = arena->layers[0].k_q4;
        qs.v_q4 = arena->layers[0].v_q4;
        qs.idx_pooled = arena->layers[0].idx_pooled;
        qs.page_table = bind->dev_page_table;
        qs.max_cells = max_cells;
        qs.n_pages = max_pages;
        qs.n_slots = max_pages;
        qs.idx_pooled_rows = max_pages;
        qs.kv_q4 = true;
        qs.kv_rot = true;
        qs.idx_pooled_fp16 = false;
        qs.idx_pooled_fp8 = true;
        qs.shared_kv = bind;
        qs.shared_kv_layer_idx = 0;
        return qs;
    };
    strata::core::QsaState qs_a = make_shared_qsa(bind_a);
    strata::core::QsaState qs_b = make_shared_qsa(bind_b);

    // Fill logical pages [0..pooled_rows) of bind_a with deterministic FP8 byte patterns
    std::vector<uint8_t> h_want_pooled(want_pooled_bytes);
    for (size_t i = 0; i < want_pooled_bytes; ++i)
        h_want_pooled[i] = static_cast<uint8_t>(((i * 37u + 13u) & 0x7du) | ((i & 1u) ? 0x80u : 0u));
    uint8_t* arena_idx_base = reinterpret_cast<uint8_t*>(arena->layers[0].idx_pooled);
    for (int64_t lp = 0; lp < pooled_rows; ++lp) {
        const int32_t pp = bind_a->host_page_table[lp];
        REQUIRE_H(pp >= 0, "Logical page must be mapped");
        CHECK_CUDA_H(cudaMemcpy(arena_idx_base + (size_t) pp * 128u, h_want_pooled.data() + (size_t) lp * 128u,
                                128u, cudaMemcpyHostToDevice));
    }
    CHECK_CUDA_H(cudaDeviceSynchronize());

    std::array<uint64_t, 5> part_sz{};
    REQUIRE_H(strata::core::conversation_kv_part_sizes(qs_a, g, upto, true, part_sz, err), err.c_str());
    REQUIRE_H(part_sz[4] == want_pooled_bytes, "conversation_kv_part_sizes pooled bytes must be 1 B/elem (FP8)");

    strata::core::ConversationKv img;
    REQUIRE_H(strata::core::conversation_kv_save(img, qs_a, g, upto, true, err), err.c_str());
    REQUIRE_H(img.pooled.size() == want_pooled_bytes, "conversation_kv_save shared_kv pooled size must match 1 B/elem");

    std::vector<uint8_t> h_saved(want_pooled_bytes, 0);
    REQUIRE_H(img.pooled.visit(0, want_pooled_bytes, [&](const uint8_t* ptr, size_t n, size_t at) {
        std::memcpy(h_saved.data() + at, ptr, n);
        return true;
    }), "visit saved pooled buffer failed");
    REQUIRE_H(h_saved == h_want_pooled, "Saved FP8 pooled bytes diverged from device source");

    // Prefix reusability check (1-byte pooled element sizing)
    std::string why;
    REQUIRE_H(strata::core::conversation_kv_prefix_reusable(img, qs_a, g, upto, true, 128, why), why.c_str());
    // Truncating pooled below keep = (128/4)*128 = 4096 B must be rejected
    strata::core::ConversationKv img_short;
    img_short.format = img.format; img_short.cells = img.cells; img_short.heads = img.heads;
    img_short.head_dim = img.head_dim; img_short.page_size = img.page_size;
    img_short.pooled_rows = img.pooled_rows; img_short.idx_dim = img.idx_dim;
    img_short.k.resize_for_overwrite(img.k.size());
    img_short.v.resize_for_overwrite(img.v.size());
    img_short.pooled.resize_for_overwrite(128u * 10u);
    REQUIRE_H(!strata::core::conversation_kv_prefix_reusable(img_short, qs_a, g, upto, true, 128, why),
              "Truncated FP8 pooled prefix must fail conversation_kv_prefix_reusable");

    // Restore into fresh SharedKvBinding qs_b and verify byte-exact equality
    REQUIRE_H(strata::core::conversation_kv_restore(img, qs_b, g, upto, true, err), err.c_str());
    CHECK_CUDA_H(cudaDeviceSynchronize());
    std::vector<uint8_t> h_restored(want_pooled_bytes, 0);
    for (int64_t lp = 0; lp < pooled_rows; ++lp) {
        const int32_t pp = bind_b->host_page_table[lp];
        REQUIRE_H(pp >= 0, "Restored logical page must be mapped");
        CHECK_CUDA_H(cudaMemcpy(h_restored.data() + (size_t) lp * 128u, arena_idx_base + (size_t) pp * 128u,
                                128u, cudaMemcpyHostToDevice));
    }
    REQUIRE_H(h_restored == h_want_pooled, "Restored SharedKv FP8 pooled bytes diverged");

    // Pinned async base save (1-byte FP8 row sizing in save_single_pinned_layer)
    strata::core::SessionState ss_pin{};
    ss_pin.shared_kv = bind_a;
    strata::core::SharedKvBasePin pin;
    REQUIRE_H(strata::core::shared_kv_pin_prefix(ss_pin, upto, st, pin, err), err.c_str());
    strata::core::ConversationKv img_pin;
    REQUIRE_H(strata::core::conversation_kv_save_from_pin(img_pin, pin, 0, qs_a, g, upto, true, err), err.c_str());
    REQUIRE_H(img_pin.pooled.size() == want_pooled_bytes, "Pinned FP8 save size mismatch");
    std::vector<uint8_t> h_pin_saved(want_pooled_bytes, 0);
    REQUIRE_H(img_pin.pooled.visit(0, want_pooled_bytes, [&](const uint8_t* ptr, size_t n, size_t at) {
        std::memcpy(h_pin_saved.data() + at, ptr, n);
        return true;
    }), "visit pinned saved pooled failed");
    REQUIRE_H(h_pin_saved == h_want_pooled, "Pinned FP8 saved bytes diverged");
    pin.release();

    // (b) Non-shared contiguous FP8 QsaState with EXACT allocation size (0 slack -> catches any OOB under memcheck)
    const size_t q4_bytes = (size_t) max_cells * (size_t) g.n_head_kv * (size_t) kv_q4_bytes_per_head((int) g.head_dim);
    const size_t exact_pooled_alloc = (size_t) (max_cells / s.idx_block + 1) * (size_t) g.idx_key_dim * 1u;
    auto make_contig_qsa = [&](strata::core::QsaState& qs) -> int {
        qs = {};
        CHECK_CUDA_H(cudaMalloc(&qs.k_q4, q4_bytes));
        CHECK_CUDA_H(cudaMalloc(&qs.v_q4, q4_bytes));
        CHECK_CUDA_H(cudaMalloc(&qs.idx_pooled, exact_pooled_alloc));
        CHECK_CUDA_H(cudaMemset(qs.k_q4, 0x11, q4_bytes));
        CHECK_CUDA_H(cudaMemset(qs.v_q4, 0x22, q4_bytes));
        CHECK_CUDA_H(cudaMemset(qs.idx_pooled, 0, exact_pooled_alloc));
        qs.idx_pooled_allocation = qs.idx_pooled;
        qs.idx_pooled_allocation_bytes = exact_pooled_alloc;
        qs.max_cells = max_cells;
        qs.n_pages = max_pages;
        qs.n_slots = max_pages;
        qs.idx_pooled_rows = max_cells / s.idx_block + 1;
        qs.kv_q4 = true;
        qs.kv_rot = true;
        qs.idx_pooled_fp16 = false;
        qs.idx_pooled_fp8 = true;
        return 0;
    };
    strata::core::QsaState c_src{}, c_dst{};
    if (make_contig_qsa(c_src) != 0 || make_contig_qsa(c_dst) != 0) return 1;
    CHECK_CUDA_H(cudaMemcpy(c_src.idx_pooled, h_want_pooled.data(), want_pooled_bytes, cudaMemcpyHostToDevice));
    CHECK_CUDA_H(cudaDeviceSynchronize());

    strata::core::ConversationKv c_img;
    REQUIRE_H(strata::core::conversation_kv_save(c_img, c_src, g, upto, true, err), err.c_str());
    REQUIRE_H(c_img.pooled.size() == want_pooled_bytes, "Non-shared FP8 save size mismatch");
    // Incremental save with unchanged_tokens = 128 exercises incremental keep calculation
    size_t reused_b = 0;
    REQUIRE_H(strata::core::conversation_kv_save(c_img, c_src, g, upto, true, err, 128, &reused_b), err.c_str());
    REQUIRE_H(reused_b > 0, "Incremental FP8 save should reuse unchanged prefix bytes");
    // Non-shared direct copy with from_token = 64 exercises direct copy offset sizing
    REQUIRE_H(strata::core::conversation_kv_copy(c_src, c_dst, g, upto, true, err, false, 0), err.c_str());
    REQUIRE_H(strata::core::conversation_kv_copy(c_src, c_dst, g, upto, true, err, false, 64), err.c_str());
    CHECK_CUDA_H(cudaDeviceSynchronize());
    std::vector<uint8_t> h_copied(want_pooled_bytes, 0);
    CHECK_CUDA_H(cudaMemcpy(h_copied.data(), c_dst.idx_pooled, want_pooled_bytes, cudaMemcpyDeviceToHost));
    REQUIRE_H(h_copied == h_want_pooled, "Non-shared conversation_kv_copy FP8 bytes diverged");
    // Non-shared restore into zeroed c_dst
    CHECK_CUDA_H(cudaMemset(c_dst.idx_pooled, 0, exact_pooled_alloc));
    REQUIRE_H(strata::core::conversation_kv_restore(c_img, c_dst, g, upto, true, err), err.c_str());
    CHECK_CUDA_H(cudaDeviceSynchronize());
    CHECK_CUDA_H(cudaMemcpy(h_copied.data(), c_dst.idx_pooled, want_pooled_bytes, cudaMemcpyDeviceToHost));
    REQUIRE_H(h_copied == h_want_pooled, "Non-shared conversation_kv_restore FP8 bytes diverged");

    cudaFree(c_src.k_q4); cudaFree(c_src.v_q4); cudaFree(c_src.idx_pooled);
    cudaFree(c_dst.k_q4); cudaFree(c_dst.v_q4); cudaFree(c_dst.idx_pooled);
    qs_a.shared_kv.reset(); qs_b.shared_kv.reset(); ss_pin.shared_kv.reset();
    bind_a.reset(); bind_b.reset();
    cudaFree(d_pt_a); cudaFree(d_pt_b);
    (void) cells;
    std::printf("  [PASS] Test 6: conversation_snapshot FP8 (shared_kv + non-shared exact-alloc + incremental keep + copy + pinned save) 0 OOB\n");
    return 0;
#endif
}
