// tests/cuda/ple_vram_cache_parity.cu - O(1) Bijective 4-Way Quotient-Tag Hot VRAM + UVA PLE Cache parity test.
//
// Verifies on a real CUDA device (single-GPU, e.g. CUDA_VISIBLE_DEVICES=2):
//   1. Exact 0-ULP bitwise parity of ple_gather_hybrid_vram_uva_kernel (BF16 and Q8_0) vs host reference
//      across VRAM hits, host-UVA misses, 4-way colliding sets, evictions, and OOB rows (+0.0f).
//   2. Exact miss-ring / d_miss_head accounting (GPU-VRAM atomicAdd, zero PCIe atomics): misses logged
//      only on miss; 0 misses on promoted hits; 0 misses on OOB rows.
//   3. Stream-ordered ple_install_promoted updates d_vram_pool and d_tag4 cleanly between CUDA graph
//      replays with zero graph re-capture and 0-ULP bitwise parity before and after promotion.
//   4. default=0 invariance (STRATA_PLE_VRAM_CACHE_MIB unset / 0 -> disabled).
//
// Exit 77 when STRATA_Q4_OPT is disabled or no CUDA device is available.
#include "strata/artifact/dequant.hpp"
#include "strata/agx/env_decode.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/ple.hpp"

#include <cuda_runtime.h>

#if !defined(_WIN32)
#include <sys/mman.h>
#endif

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_checks = 0;
int g_fails = 0;

void check_cond(bool ok, const char* msg) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

#ifdef STRATA_Q4_OPT
using namespace strata::kernels;

void decode_ref_row(PleVramFormat fmt, const uint8_t* host_table, uint64_t n_rows, uint32_t row_id, float* out) {
    if (static_cast<uint64_t>(row_id) >= n_rows) {
        std::memset(out, 0, sizeof(float) * static_cast<size_t>(PLE_HEAD_DIM));
        return;
    }
    const uint32_t rb_host = ple_vram_row_stride_host(fmt);
    const uint8_t* row = host_table + static_cast<size_t>(row_id) * static_cast<size_t>(rb_host);
    if (fmt == PleVramFormat::BF16) {
        bf16_dequant_row(row, out);
    } else {
        for (int b = 0; b < PLE_HEAD_DIM / 32; ++b) {
            strata::dequantize_q8_0(row + static_cast<size_t>(b) * 34u, out + static_cast<size_t>(b) * 32u);
        }
    }
}

bool compare_bitwise(PleVramFormat fmt, const std::vector<float>& got, const std::vector<float>& want, const char* label) {
    if (got.size() != want.size()) {
        std::fprintf(stderr, "FAIL: %s: size mismatch (%zu vs %zu)\n", label, got.size(), want.size());
        ++g_fails;
        return false;
    }
    long long diffs = 0;
    long long first = -1;
    for (size_t i = 0; i < got.size(); ++i) {
        uint32_t a = 0, b = 0;
        std::memcpy(&a, &got[i], 4);
        std::memcpy(&b, &want[i], 4);
        if (fmt == PleVramFormat::Q8_0 && std::isnan(got[i]) && std::isnan(want[i])) continue;
        if (a != b) {
            if (first < 0) first = static_cast<long long>(i);
            ++diffs;
        }
    }
    ++g_checks;
    if (diffs != 0) {
        ++g_fails;
        uint32_t a = 0, b = 0;
        std::memcpy(&a, &got[static_cast<size_t>(first)], 4);
        std::memcpy(&b, &want[static_cast<size_t>(first)], 4);
        std::fprintf(stderr, "FAIL: %s: %lld bitwise diffs (first at %lld: got 0x%08x want 0x%08x)\n",
                     label, diffs, first, a, b);
        return false;
    }
    return true;
}

void fill_synthetic_table(PleVramFormat fmt, uint8_t* dst, uint64_t n_rows) {
    const uint32_t rb_host = ple_vram_row_stride_host(fmt);
    const size_t table_bytes = static_cast<size_t>(n_rows) * static_cast<size_t>(rb_host);
    std::mt19937 rng(fmt == PleVramFormat::BF16 ? 20261221u : 20261222u);
    for (size_t i = 0; i < table_bytes; ++i) {
        dst[i] = static_cast<uint8_t>(rng() & 0xFFu);
    }
    if (fmt == PleVramFormat::Q8_0) {
        // Keep fp16 scales finite across most rows while leaving some negative zero / edge values.
        for (uint64_t r = 0; r < n_rows; ++r) {
            for (int b = 0; b < PLE_HEAD_DIM / 32; ++b) {
                uint8_t* blk = dst + static_cast<size_t>(r) * rb_host + static_cast<size_t>(b) * 34u;
                uint16_t hbits = static_cast<uint16_t>((rng() & 0x3BFFu) | 0x0400u);
                if ((r & 63u) == 0u && b == 0) hbits = 0x8000u;  // -0.0f fp16 scale edge
                std::memcpy(blk, &hbits, 2);
            }
        }
    }
}

void run_format_suite(PleVramFormat fmt, const char* tag_name) {
    // 8192 rows, 64 sets (log2=6) -> 256 VRAM slots, 128 colliding tags per set (0..127 < 0xFF).
    constexpr uint64_t kNRows = 8192;
    constexpr uint32_t kLog2Sets = 6;
    constexpr uint32_t kNSets = 1u << kLog2Sets;
    constexpr uint64_t kBigramEnd = kNRows / 2;

    const uint32_t rb_host = ple_vram_row_stride_host(fmt);
    const uint32_t rb_dev = ple_vram_row_stride_dev(fmt);
    const size_t table_bytes = static_cast<size_t>(kNRows) * static_cast<size_t>(rb_host);
    const size_t pool_bytes = static_cast<size_t>(kPleVramWays) * static_cast<size_t>(kNSets) * static_cast<size_t>(rb_dev);
    const size_t tag_bytes = static_cast<size_t>(kNSets) * sizeof(uint32_t);

    uint8_t* h_table = nullptr;
    uint8_t* m_table = nullptr;
    check_cond(cudaHostAlloc(reinterpret_cast<void**>(&h_table), table_bytes,
                             cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess,
               "cudaHostAlloc synthetic host PLE table");
    check_cond(cudaHostGetDevicePointer(reinterpret_cast<void**>(&m_table), h_table, 0) == cudaSuccess,
               "cudaHostGetDevicePointer synthetic host PLE table");

    fill_synthetic_table(fmt, h_table, kNRows);

    uint32_t* d_tag4 = nullptr;
    uint8_t* d_pool = nullptr;
    uint32_t* d_miss_head = nullptr;
    uint32_t* h_miss_ring = nullptr;
    uint32_t* m_miss_ring = nullptr;
    uint8_t* d_prom_rows = nullptr;
    uint32_t* d_prom_set = nullptr;
    uint8_t* d_prom_way = nullptr;
    uint32_t* d_prom_tag4 = nullptr;

    check_cond(cudaMalloc(reinterpret_cast<void**>(&d_tag4), tag_bytes) == cudaSuccess, "cudaMalloc d_tag4");
    check_cond(cudaMemset(d_tag4, 0xFF, tag_bytes) == cudaSuccess, "cudaMemset d_tag4");
    check_cond(cudaMalloc(reinterpret_cast<void**>(&d_pool), pool_bytes) == cudaSuccess, "cudaMalloc d_pool");
    check_cond(cudaMemset(d_pool, 0xA5, pool_bytes) == cudaSuccess, "cudaMemset d_pool poison");
    check_cond(cudaMalloc(reinterpret_cast<void**>(&d_miss_head), sizeof(uint32_t)) == cudaSuccess, "cudaMalloc d_miss_head");
    check_cond(cudaMemset(d_miss_head, 0, sizeof(uint32_t)) == cudaSuccess, "cudaMemset d_miss_head");
    check_cond(cudaHostAlloc(reinterpret_cast<void**>(&h_miss_ring),
                             static_cast<size_t>(kPleVramMissRingCap) * sizeof(uint32_t),
                             cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess,
               "cudaHostAlloc miss_ring");
    check_cond(cudaHostGetDevicePointer(reinterpret_cast<void**>(&m_miss_ring), h_miss_ring, 0) == cudaSuccess,
               "cudaHostGetDevicePointer miss_ring");
    std::memset(h_miss_ring, 0xFF, static_cast<size_t>(kPleVramMissRingCap) * sizeof(uint32_t));

    check_cond(cudaMalloc(reinterpret_cast<void**>(&d_prom_rows),
                          static_cast<size_t>(kPleVramPromoteMax) * rb_dev) == cudaSuccess, "cudaMalloc d_prom_rows");
    check_cond(cudaMalloc(reinterpret_cast<void**>(&d_prom_set),
                          static_cast<size_t>(kPleVramPromoteMax) * sizeof(uint32_t)) == cudaSuccess, "cudaMalloc d_prom_set");
    check_cond(cudaMalloc(reinterpret_cast<void**>(&d_prom_way),
                          static_cast<size_t>(kPleVramPromoteMax) * sizeof(uint8_t)) == cudaSuccess, "cudaMalloc d_prom_way");
    check_cond(cudaMalloc(reinterpret_cast<void**>(&d_prom_tag4),
                          static_cast<size_t>(kPleVramPromoteMax) * sizeof(uint32_t)) == cudaSuccess, "cudaMalloc d_prom_tag4");

    cudaStream_t stream = nullptr;
    check_cond(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess, "cudaStreamCreate");

    PleVramCacheDev dev{};
    dev.tag4 = d_tag4;
    dev.vram_pool = d_pool;
    dev.host_uva_ple = m_table;
    dev.miss_ring = m_miss_ring;
    dev.miss_head = d_miss_head;
    dev.set_mask = kNSets - 1u;
    dev.log2_sets = kLog2Sets;
    dev.n_rows = kNRows;
    dev.rb_dev = rb_dev;
    dev.rb_host = rb_host;
    dev.fmt = fmt;

    PleVramCacheDir dir;
    check_cond(dir.init(kLog2Sets, kNRows, kBigramEnd, 1u << 14), "PleVramCacheDir::init");

    auto install_items = [&](const std::vector<PleVramPromoteItem>& items) {
        if (items.empty()) return;
        std::vector<uint8_t> h_rows(items.size() * rb_dev, 0u);
        std::vector<uint32_t> h_set(items.size());
        std::vector<uint8_t> h_way(items.size());
        std::vector<uint32_t> h_t4(items.size());
        for (size_t i = 0; i < items.size(); ++i) {
            std::memcpy(h_rows.data() + i * rb_dev,
                        h_table + static_cast<size_t>(items[i].row_id) * rb_host, rb_host);
            h_set[i] = items[i].set;
            h_way[i] = items[i].way;
            h_t4[i] = items[i].new_tag4;
        }
        check_cond(cudaMemcpyAsync(d_prom_rows, h_rows.data(), h_rows.size(), cudaMemcpyHostToDevice, stream) == cudaSuccess,
                   "H2D prom_rows");
        check_cond(cudaMemcpyAsync(d_prom_set, h_set.data(), h_set.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, stream) == cudaSuccess,
                   "H2D prom_set");
        check_cond(cudaMemcpyAsync(d_prom_way, h_way.data(), h_way.size() * sizeof(uint8_t), cudaMemcpyHostToDevice, stream) == cudaSuccess,
                   "H2D prom_way");
        check_cond(cudaMemcpyAsync(d_prom_tag4, h_t4.data(), h_t4.size() * sizeof(uint32_t), cudaMemcpyHostToDevice, stream) == cudaSuccess,
                   "H2D prom_tag4");
        ple_install_promoted(d_prom_rows, d_prom_set, d_prom_way, d_prom_tag4,
                             d_pool, d_tag4, rb_dev, static_cast<uint32_t>(items.size()), stream);
    };

    // Build a test batch of 387 rows (odd count, non-multiple of 8 warps/block) with:
    //   - 4 colliding rows per set on set 7 (tags 0, 1, 63, 127 -> fills all 4 ways!)
    //   - additional hits, host-UVA misses, and OOB rows (>= kNRows).
    std::vector<uint32_t> batch;
    const uint32_t collide_set = 7u;
    const uint32_t collide_rows[4] = {
        (0u << kLog2Sets) | collide_set,
        (1u << kLog2Sets) | collide_set,
        (63u << kLog2Sets) | collide_set,
        (127u << kLog2Sets) | collide_set,
    };
    for (uint32_t r : collide_rows) batch.push_back(r);
    // Add 128 distinct-set rows to promote + 128 distinct-set rows left as misses + 3 OOB rows + random tail.
    std::vector<uint32_t> to_promote;
    for (uint32_t s = 0; s < kNSets; ++s) {
        if (s == collide_set) continue;
        const uint32_t r_hit = ((s & 31u) << kLog2Sets) | s;
        const uint32_t r_miss = (((s & 31u) + 64u) << kLog2Sets) | s;
        to_promote.push_back(r_hit);
        batch.push_back(r_hit);
        batch.push_back(r_miss);
    }
    batch.push_back(static_cast<uint32_t>(kNRows));
    batch.push_back(static_cast<uint32_t>(kNRows + 17));
    batch.push_back(0xFFFFFFFEu);
    std::mt19937 rng(fmt == PleVramFormat::BF16 ? 20261231u : 20261232u);
    while (batch.size() < 387u) {
        batch.push_back(static_cast<uint32_t>(rng() % kNRows));
    }

    const size_t n_batch = batch.size();
    uint32_t* h_ids = nullptr;
    uint32_t* m_ids = nullptr;
    float* d_out = nullptr;
    check_cond(cudaHostAlloc(reinterpret_cast<void**>(&h_ids), n_batch * sizeof(uint32_t),
                             cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess, "alloc h_ids");
    check_cond(cudaHostGetDevicePointer(reinterpret_cast<void**>(&m_ids), h_ids, 0) == cudaSuccess, "get m_ids");
    std::memcpy(h_ids, batch.data(), n_batch * sizeof(uint32_t));
    check_cond(cudaMalloc(reinterpret_cast<void**>(&d_out), n_batch * PLE_HEAD_DIM * sizeof(float)) == cudaSuccess, "alloc d_out");

    std::vector<float> want(n_batch * PLE_HEAD_DIM);
    for (size_t i = 0; i < n_batch; ++i) {
        decode_ref_row(fmt, h_table, kNRows, batch[i], want.data() + i * PLE_HEAD_DIM);
    }
    std::vector<float> got(n_batch * PLE_HEAD_DIM);

    // 1. Capture ple_gather_hybrid_vram_uva into a CUDA graph (verifying graph-capture safety).
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    check_cond(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess, "begin capture");
    ple_gather_hybrid_vram_uva(m_ids, static_cast<int64_t>(n_batch), dev, d_out, stream);
    check_cond(cudaStreamEndCapture(stream, &graph) == cudaSuccess, "end capture");
    check_cond(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess, "instantiate graph");

    // 2. Cold replay (0% resident -> all in-range rows miss via host UVA, OOB -> +0.0f).
    check_cond(cudaMemsetAsync(d_out, 0xFF, n_batch * PLE_HEAD_DIM * sizeof(float), stream) == cudaSuccess, "poison d_out cold");
    check_cond(cudaGraphLaunch(exec, stream) == cudaSuccess, "graph launch cold");
    check_cond(cudaStreamSynchronize(stream) == cudaSuccess, "sync cold");
    check_cond(cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H cold");
    compare_bitwise(fmt, got, want, tag_name);

    uint32_t miss_head_cold = 0;
    check_cond(cudaMemcpy(&miss_head_cold, d_miss_head, sizeof(uint32_t), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H miss_head cold");
    // 3 rows are OOB -> expected misses = n_batch - 3.
    check_cond(miss_head_cold == static_cast<uint32_t>(n_batch - 3u), "cold replay logs exact in-range miss count");

    // 3. Promote 4 colliding rows into set 7 (4 sequential single-item batches so all 4 ways fill cleanly)
    //    plus all `to_promote` distinct-set rows, STRICTLY OUTSIDE the graph on the same stream.
    std::vector<PleVramPromoteItem> items;
    for (uint32_t r : collide_rows) {
        dir.pack_promote_batch(&r, 1, items, 1, true);
        check_cond(items.size() == 1u, "colliding set-7 row promoted");
        install_items(items);
    }
    dir.pack_promote_batch(to_promote.data(), to_promote.size(), items, kPleVramPromoteMax, true);
    check_cond(items.size() == to_promote.size(), "distinct-set rows packed in one batch");
    install_items(items);

    // 4. Replay the EXACT SAME captured graph (ZERO re-capture!) on mixed hit/miss/OOB batch.
    check_cond(cudaMemsetAsync(d_out, 0xFF, n_batch * PLE_HEAD_DIM * sizeof(float), stream) == cudaSuccess, "poison d_out warm");
    check_cond(cudaGraphLaunch(exec, stream) == cudaSuccess, "graph launch warm");
    check_cond(cudaStreamSynchronize(stream) == cudaSuccess, "sync warm");
    check_cond(cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H warm");
    compare_bitwise(fmt, got, want, tag_name);

    uint32_t miss_head_warm = 0;
    check_cond(cudaMemcpy(&miss_head_warm, d_miss_head, sizeof(uint32_t), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H miss_head warm");
    const uint32_t warm_misses = miss_head_warm - miss_head_cold;
    uint32_t expected_warm_misses = 0;
    for (uint32_t r : batch) {
        if (static_cast<uint64_t>(r) < kNRows && dir.lookup(r) < 0) ++expected_warm_misses;
    }
    check_cond(warm_misses == expected_warm_misses, "warm replay logs exact remaining miss count");

    // 5. Evict 1 way in full 4-way set 7 by promoting a 5th colliding row (tag 99) -> both evicted UVA row
    //    and newly promoted VRAM row must remain 0-ULP bitwise exact on graph replay!
    const uint32_t fifth_collide = (99u << kLog2Sets) | collide_set;
    dir.pack_promote_batch(&fifth_collide, 1, items, 1, true);
    check_cond(items.size() == 1u && dir.evictions() == 1u, "5th colliding row evicts 1 way in set 7");
    install_items(items);

    h_ids[n_batch - 1] = fifth_collide;
    decode_ref_row(fmt, h_table, kNRows, fifth_collide, want.data() + (n_batch - 1) * PLE_HEAD_DIM);
    check_cond(cudaGraphLaunch(exec, stream) == cudaSuccess, "graph launch post-evict");
    check_cond(cudaStreamSynchronize(stream) == cudaSuccess, "sync post-evict");
    check_cond(cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H post-evict");
    compare_bitwise(fmt, got, want, tag_name);

    // 6. Pure 100%-hit launch on the 4 resident rows of set 7 -> MUST log 0 misses!
    uint32_t miss_before_hits = 0;
    check_cond(cudaMemcpy(&miss_before_hits, d_miss_head, sizeof(uint32_t), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H miss_before_hits");
    std::vector<uint32_t> pure_hits;
    for (uint32_t r : collide_rows) {
        if (dir.lookup(r) >= 0) pure_hits.push_back(r);
    }
    pure_hits.push_back(fifth_collide);
    check_cond(pure_hits.size() == 4u, "4 resident rows in set 7 after eviction");
    std::memcpy(h_ids, pure_hits.data(), pure_hits.size() * sizeof(uint32_t));
    ple_gather_hybrid_vram_uva(m_ids, static_cast<int64_t>(pure_hits.size()), dev, d_out, stream);
    check_cond(cudaStreamSynchronize(stream) == cudaSuccess, "sync pure hits");
    uint32_t miss_after_hits = 0;
    check_cond(cudaMemcpy(&miss_after_hits, d_miss_head, sizeof(uint32_t), cudaMemcpyDeviceToHost) == cudaSuccess, "D2H miss_after_hits");
    check_cond(miss_after_hits == miss_before_hits, "100% VRAM hit batch logs 0 misses");

    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    cudaFree(d_out);
    cudaFreeHost(h_ids);
    cudaFree(d_prom_tag4);
    cudaFree(d_prom_way);
    cudaFree(d_prom_set);
    cudaFree(d_prom_rows);
    cudaFreeHost(h_miss_ring);
    cudaFree(d_miss_head);
    cudaFree(d_pool);
    cudaFree(d_tag4);
    cudaFreeHost(h_table);
}

// End-to-end PleVramCache stress test exercising the live background promoter_loop(),
// double-buffered strict FIFO staging, maybe_install_promoted(), interleaved promote_rows_sync(),
// stale h_miss_head (signed forward-wrap guard), CUDA graph replay, and Anti-Xid shutdown().
void run_e2e_async_cache_stress(PleVramFormat fmt, const char* tag_name) {
    constexpr uint32_t kLog2Sets = 9;    // 512 sets x 4 ways = 2048 resident rows
    constexpr uint64_t kNRows = 65536;   // quotient tags in [0, 127] < 0xFF
    constexpr uint64_t kBigramEnd = 32768;
    constexpr size_t kBatch = 512;
    const uint32_t rb_h = ple_vram_row_stride_host(fmt);
    const size_t table_bytes = static_cast<size_t>(kNRows) * rb_h;

    std::vector<uint8_t> raw_backing(table_bytes + 4096u, 0u);
    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(raw_backing.data());
    const uintptr_t aligned_addr = (base_addr + 4095u) & ~static_cast<uintptr_t>(4095u);
    uint8_t* raw_ptr = reinterpret_cast<uint8_t*>(aligned_addr);
    fill_synthetic_table(fmt, raw_ptr, kNRows);

    int cur_dev = 0;
    (void) cudaGetDevice(&cur_dev);
    PleVramCache cache;
    std::string err;
    check_cond(cache.init_raw_for_test(raw_ptr, kNRows, fmt, cur_dev, kLog2Sets, kBigramEnd, err, true),
               "PleVramCache::init_raw_for_test succeeded");
    if (!cache.active()) {
        std::fprintf(stderr, "FAIL: init_raw_for_test err=%s\n", err.c_str());
        return;
    }

    cudaStream_t stream = nullptr;
    check_cond(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess, "e2e stream create");

    uint32_t* h_ids = nullptr;
    uint32_t* m_ids = nullptr;
    float* d_out = nullptr;
    check_cond(cudaHostAlloc(reinterpret_cast<void**>(&h_ids), kBatch * sizeof(uint32_t),
                             cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess, "e2e alloc h_ids");
    check_cond(cudaHostGetDevicePointer(reinterpret_cast<void**>(&m_ids), h_ids, 0) == cudaSuccess, "e2e get m_ids");
    check_cond(cudaMalloc(reinterpret_cast<void**>(&d_out), kBatch * PLE_HEAD_DIM * sizeof(float)) == cudaSuccess, "e2e alloc d_out");

    // Capture a reusable CUDA graph against cache.dev() fixed pointers.
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    check_cond(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess, "e2e begin capture");
    ple_gather_hybrid_vram_uva(m_ids, static_cast<int64_t>(kBatch), cache.dev(), d_out, stream);
    check_cond(cudaStreamEndCapture(stream, &graph) == cudaSuccess, "e2e end capture");
    check_cond(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0) == cudaSuccess, "e2e instantiate graph");

    std::vector<float> want(kBatch * PLE_HEAD_DIM);
    std::vector<float> got(kBatch * PLE_HEAD_DIM);

    // 24-step stress loop mixing colliding sets, multi-wakeup waits while ready_buf is pending,
    // stale h_miss_head lag, maybe_install_promoted(), and interleaved promote_rows_sync().
    for (uint32_t step = 0; step < 24u; ++step) {
        for (size_t i = 0; i < 64u; ++i) {
            // 8 colliding bigram rows per set across sets 0..7 -> forces 4-way collisions & evictions.
            const uint32_t set = static_cast<uint32_t>(i & 7u);
            const uint32_t tag = static_cast<uint32_t>(((i >> 3) + step) & 31u);
            h_ids[i] = (tag << kLog2Sets) | set;
        }
        for (size_t i = 64u; i < kBatch - 3u; ++i) {
            h_ids[i] = static_cast<uint32_t>((step * 193u + i * 7u) % kNRows);
        }
        h_ids[kBatch - 3u] = static_cast<uint32_t>(kNRows);
        h_ids[kBatch - 2u] = static_cast<uint32_t>(kNRows + 5u);
        h_ids[kBatch - 1u] = 0xFFFFFFFEu;

        for (size_t i = 0; i < kBatch; ++i) {
            decode_ref_row(fmt, raw_ptr, kNRows, h_ids[i], want.data() + i * PLE_HEAD_DIM);
        }

        // Force multiple promoter_loop() wakeups while ready_buf is pending and h_miss_head lags.
        if (step % 3u == 0u) {
            std::this_thread::sleep_for(std::chrono::milliseconds(6));
        }

        // Interleave promote_rows_sync() directly over a pending async ready_buf (FIFO drain check).
        if (step > 0u && step % 4u == 0u) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            std::vector<uint32_t> sync_rows;
            sync_rows.reserve(32u);
            for (uint32_t j = 0; j < 32u; ++j) {
                sync_rows.push_back(((step + 40u) << kLog2Sets) | (j & 7u));
            }
            std::string sync_err;
            check_cond(cache.promote_rows_sync(sync_rows.data(), sync_rows.size(), stream, sync_err, true),
                       "e2e interleaved promote_rows_sync");
        }

        cache.maybe_install_promoted(stream);
        check_cond(cudaMemsetAsync(d_out, 0xFF, kBatch * PLE_HEAD_DIM * sizeof(float), stream) == cudaSuccess, "e2e poison d_out");
        check_cond(cudaGraphLaunch(exec, stream) == cudaSuccess, "e2e graph launch");
        check_cond(cudaStreamSynchronize(stream) == cudaSuccess, "e2e stream sync");
        check_cond(cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "e2e D2H");
        compare_bitwise(fmt, got, want, tag_name);
    }

    // Drain any final async promotions and confirm promoter did not wedge (misses & promotions > 0).
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    cache.maybe_install_promoted(stream);
    check_cond(cudaStreamSynchronize(stream) == cudaSuccess, "e2e final drain sync");
    check_cond(cache.total_misses_observed() > 0ull, "e2e promoter observed misses");
    check_cond(cache.promoted_rows() > 0ull, "e2e promoter installed rows (not wedged)");

    // Synchronously promote 16 distinct-set rows and verify 0-ULP + 0 new misses on replay.
    std::vector<uint32_t> hot16(16u);
    for (uint32_t i = 0; i < 16u; ++i) {
        hot16[i] = (11u << kLog2Sets) | (200u + i);
    }
    check_cond(cache.promote_rows_sync(hot16.data(), hot16.size(), stream, err, true), "e2e hot16 sync promote");
    uint32_t miss_before = 0;
    check_cond(cudaMemcpy(&miss_before, cache.dev().miss_head, sizeof(uint32_t), cudaMemcpyDeviceToHost) == cudaSuccess, "e2e miss_before");
    std::memcpy(h_ids, hot16.data(), hot16.size() * sizeof(uint32_t));
    for (size_t i = 0; i < hot16.size(); ++i) {
        decode_ref_row(fmt, raw_ptr, kNRows, hot16[i], want.data() + i * PLE_HEAD_DIM);
    }
    ple_gather_hybrid_vram_uva(m_ids, static_cast<int64_t>(hot16.size()), cache.dev(), d_out, stream);
    check_cond(cudaStreamSynchronize(stream) == cudaSuccess, "e2e hot16 sync");
    check_cond(cudaMemcpy(got.data(), d_out, hot16.size() * PLE_HEAD_DIM * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "e2e hot16 D2H");
    std::vector<float> got16(got.begin(), got.begin() + hot16.size() * PLE_HEAD_DIM);
    std::vector<float> want16(want.begin(), want.begin() + hot16.size() * PLE_HEAD_DIM);
    compare_bitwise(fmt, got16, want16, tag_name);
    uint32_t miss_after = 0;
    check_cond(cudaMemcpy(&miss_after, cache.dev().miss_head, sizeof(uint32_t), cudaMemcpyDeviceToHost) == cudaSuccess, "e2e miss_after");
    check_cond(miss_after == miss_before, "e2e hot16 hits logged 0 misses");

    // Clean teardown including cudaDeviceSynchronize() + cudaHostUnregister().
    cache.shutdown();
    check_cond(!cache.active(), "e2e cache inactive after shutdown");

    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    cudaStreamDestroy(stream);
    cudaFree(d_out);
    cudaFreeHost(h_ids);
}

#if !defined(_WIN32)
// Regression test for Linux anonymous 2 MiB THP mmap + PROT_READ|PROT_WRITE + cudaHostRegister UVA.
void run_posix_thp_mmap_uva_check() {
    constexpr uint32_t kLog2Sets = 8;    // 256 sets x 4 ways = 1024 slots
    constexpr uint64_t kNRows = 16384;   // 16384 * 256 B = 4 MiB (q4_lite) or 5 MiB (flash_next)
    const uint32_t rb_h = ple_vram_row_stride_host(PleVramFormat::BF16);
    const size_t table_bytes = static_cast<size_t>(kNRows) * rb_h;
    const size_t map_len = (table_bytes + (2ull << 20) - 1ull) & ~((2ull << 20) - 1ull);
    void* p = ::mmap(nullptr, map_len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    check_cond(p != MAP_FAILED, "posix anon mmap succeeded");
    if (p == MAP_FAILED) return;
#ifdef MADV_HUGEPAGE
    (void) ::madvise(p, map_len, MADV_HUGEPAGE);
#endif
    uint8_t* raw_ptr = static_cast<uint8_t*>(p);
    fill_synthetic_table(PleVramFormat::BF16, raw_ptr, kNRows);

    int cur_dev = 0;
    (void) cudaGetDevice(&cur_dev);
    PleVramCache cache;
    std::string err;
    check_cond(cache.init_raw_for_test(raw_ptr, kNRows, PleVramFormat::BF16, cur_dev, kLog2Sets, kNRows / 2, err, true),
               "posix anon THP mmap cudaHostRegister UVA succeeded");
    if (!cache.active()) {
        std::fprintf(stderr, "FAIL: posix THP UVA err=%s\n", err.c_str());
    } else {
        cudaStream_t stream = nullptr;
        check_cond(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess, "posix stream create");
        uint32_t* h_ids = nullptr;
        uint32_t* m_ids = nullptr;
        float* d_out = nullptr;
        constexpr size_t kN = 32;
        check_cond(cudaHostAlloc(reinterpret_cast<void**>(&h_ids), kN * sizeof(uint32_t),
                                 cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess, "posix alloc h_ids");
        check_cond(cudaHostGetDevicePointer(reinterpret_cast<void**>(&m_ids), h_ids, 0) == cudaSuccess, "posix get m_ids");
        check_cond(cudaMalloc(reinterpret_cast<void**>(&d_out), kN * PLE_HEAD_DIM * sizeof(float)) == cudaSuccess, "posix alloc d_out");
        std::vector<float> want(kN * PLE_HEAD_DIM), got(kN * PLE_HEAD_DIM);
        for (size_t i = 0; i < kN; ++i) {
            h_ids[i] = static_cast<uint32_t>((i * 257u) % kNRows);
            decode_ref_row(PleVramFormat::BF16, raw_ptr, kNRows, h_ids[i], want.data() + i * PLE_HEAD_DIM);
        }
        ple_gather_hybrid_vram_uva(m_ids, static_cast<int64_t>(kN), cache.dev(), d_out, stream);
        check_cond(cudaStreamSynchronize(stream) == cudaSuccess, "posix gather sync");
        check_cond(cudaMemcpy(got.data(), d_out, got.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess, "posix D2H");
        compare_bitwise(PleVramFormat::BF16, got, want, "posix THP mmap UVA BF16 0-ULP parity");
        cache.shutdown();
        cudaStreamDestroy(stream);
        cudaFree(d_out);
        cudaFreeHost(h_ids);
    }
    (void) ::munmap(p, map_len);
}
#endif
#endif

}  // namespace

int main() {
#ifndef STRATA_Q4_OPT
    std::printf("ple_vram_cache_parity: skipped (STRATA_Q4_OPT disabled)\n");
    return 77;
#else
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("ple_vram_cache_parity: skipped (no CUDA device)\n");
        return 77;
    }

    // Verify default=0 invariance before touching GPU
    check_cond(strata::kernels::ple_vram_select_log2_sets(0, strata::kernels::PleVramFormat::BF16, 160003584ull) == 0u,
               "budget=0 disables cache");
    if (std::getenv("STRATA_PLE_VRAM_CACHE_MIB") == nullptr) {
        check_cond(strata::core::ple_vram_cache_mib() == 0ull, "unset STRATA_PLE_VRAM_CACHE_MIB defaults to 0");
    }

    run_format_suite(strata::kernels::PleVramFormat::BF16, "BF16 hybrid VRAM+UVA 0-ULP parity");
    run_format_suite(strata::kernels::PleVramFormat::Q8_0, "Q8_0 hybrid VRAM+UVA 0-ULP parity");
    run_e2e_async_cache_stress(strata::kernels::PleVramFormat::BF16, "BF16 e2e PleVramCache async stress");
    run_e2e_async_cache_stress(strata::kernels::PleVramFormat::Q8_0, "Q8_0 e2e PleVramCache async stress");
#if !defined(_WIN32)
    run_posix_thp_mmap_uva_check();
#endif

    std::printf("ple_vram_cache_parity: %d checks, %d failed\n", g_checks, g_fails);
    return g_fails == 0 ? 0 : 1;
#endif
}
