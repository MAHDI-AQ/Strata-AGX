// engine/tests/program/mtp_zero_thrash_test.cpp
// Focused unit + GPU host-mirror parity test suite for MTP Zero-Thrash Indirect Front,
// Host-Mirror Q4_0 KV Append, Non-Blocking SAM NotReady Lifecycle, and Compact Staging:
//   1. STRATA_MTP_FAST_STAGE env parser & default=0 opt-in contract
//   2. Per-slot Xid-31-proof host-mirror eligibility guard (kv_mode!=1, never global lazy flag)
//   3. Zero-thrash gkey cardinality (<= 7 at d=1, <= 13 at d=2) + coupled slot anti-aliasing
//   4. Explicit GPU SAM init gate + non-blocking SAM NotReady lifecycle state machine
//   5. Compact DraftStepMeta[D] staging layout (+0 B VRAM delta) & zero-alloc chunk partitioner
//   6. Bit-exact (0.0-ULP, memcmp == 0) host-mirror kv_append_q4 parity (CPU oracle + live GPU)
//
// Build on GPU host (links strata_kernels + strata_core + cudart):
//   g++ -std=c++20 -O2 -Iengine/include -I/usr/local/cuda/include \
//       engine/tests/program/mtp_zero_thrash_test.cpp \
//       build/libstrata_kernels.a build/libstrata_core.a build/libstrata_engine.a \
//       -L/usr/local/cuda/lib64 -lcudart -lpthread -o build/mtp_zero_thrash_test
// Or CPU-only (no GPU / no archive link required):
//   g++ -std=c++20 -O2 -DSTRATA_MTP_ZERO_THRASH_CPU_ONLY=1 -Iengine/include -I/usr/local/cuda/include \
//       engine/tests/program/mtp_zero_thrash_test.cpp -lpthread -o mtp_zero_thrash_test_cpu

#include "strata/agx/mtp_merged_pass.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_stream.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_decode_attn.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <vector>

namespace {

int g_checks = 0;
int g_fails = 0;

void check_impl(bool cond, const char* expr, int line) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, line, expr);
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

// Exact CPU bit-model of `kv_q4.cu`'s `q4_group` + `q4_store`.
void cpu_q4_quantize_group32(const float* x32, strata::kernels::block_q4_0& out_blk) noexcept {
    float amax = std::fabs(x32[0]);
    float mval = x32[0];
    for (int i = 1; i < 32; ++i) {
        const float a = std::fabs(x32[i]);
        const float v = x32[i];
        if (a > amax || (a == amax && v > mval)) {
            amax = a;
            mval = v;
        }
    }
    const float d = mval / -8.0f;
    const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
    uint8_t q[32]{};
    for (int i = 0; i < 32; ++i) {
        const int qi = static_cast<int>(std::trunc(x32[i] * id + 8.5f));
        q[i] = static_cast<uint8_t>(qi < 0 ? 0 : (qi > 15 ? 15 : qi));
    }
    out_blk.d = strata::kernels::f16_from_f32(d);
    for (int j = 0; j < 16; ++j) {
        out_blk.qs[j] = static_cast<uint8_t>(q[j] | (q[j + 16] << 4));
    }
}

void cpu_q4_store_row(uint8_t* pool, int64_t row, int b, const strata::kernels::block_q4_0& blk) noexcept {
    auto* dst = reinterpret_cast<strata::kernels::block_q4_0*>(
                    pool + row * static_cast<int64_t>(sizeof(strata::kernels::block_q4_0)) * 8) +
                b;
    *dst = blk;
}

void fill_edge_test_kv(std::vector<float>& kcur, std::vector<float>& vcur,
                       int n_tokens, int kv_heads, int head_dim) {
    const size_t total = static_cast<size_t>(n_tokens) * static_cast<size_t>(kv_heads) * static_cast<size_t>(head_dim);
    kcur.assign(total, 0.0f);
    vcur.assign(total, 0.0f);
    uint32_t rng = 0x9E3779B9u ^ static_cast<uint32_t>(n_tokens * 2654435761u);
    auto next_f = [&]() -> float {
        rng ^= rng << 13;
        rng ^= rng >> 17;
        rng ^= rng << 5;
        const int32_t s = static_cast<int32_t>(rng >> 8) - (1 << 23);
        return static_cast<float>(s) * (1.0f / static_cast<float>(1 << 21));
    };
    for (size_t i = 0; i < total; ++i) {
        kcur[i] = next_f();
        vcur[i] = next_f();
    }
    // Inject exact edge cases into token 0 blocks:
    //   block 0: exact +-amax tie (negative at lane 3, positive at lane 19 -> positive must win!)
    //   block 1: all zeros (+0.0f and -0.0f)
    //   block 2: tiny subnormals
    if (n_tokens >= 1 && kv_heads >= 1 && head_dim == 256) {
        for (int t = 0; t < 32; ++t) kcur[static_cast<size_t>(t)] = (t % 2 == 0) ? 0.25f : -0.25f;
        kcur[3] = -3.75f;
        kcur[19] = 3.75f;
        for (int t = 0; t < 32; ++t) kcur[32u + static_cast<size_t>(t)] = (t % 2 == 0) ? 0.0f : -0.0f;
        for (int t = 0; t < 32; ++t) kcur[64u + static_cast<size_t>(t)] = (t == 7) ? 1.0e-38f : -1.0e-40f;
        // Same edge cases on V head 0
        for (int t = 0; t < 32; ++t) vcur[static_cast<size_t>(t)] = (t == 11) ? -2.5f : ((t == 27) ? 2.5f : 0.1f);
        for (int t = 0; t < 32; ++t) vcur[32u + static_cast<size_t>(t)] = -0.0f;
        for (int t = 0; t < 32; ++t) vcur[64u + static_cast<size_t>(t)] = (t == 5) ? -1.0e-39f : 1.0e-41f;
    }
}

void test_env_and_per_slot_guard() {
    using namespace strata::agx;

    // 1. STRATA_MTP_FAST_STAGE env parser (default=0)
    CHECK(!parse_mtp_fast_stage_value_agx(nullptr));
    CHECK(!parse_mtp_fast_stage_value_agx(""));
    CHECK(!parse_mtp_fast_stage_value_agx("0"));
    CHECK(!parse_mtp_fast_stage_value_agx("false"));
    CHECK(!parse_mtp_fast_stage_value_agx("FALSE"));
    CHECK(!parse_mtp_fast_stage_value_agx("off"));
    CHECK(!parse_mtp_fast_stage_value_agx("OFF"));
    CHECK(parse_mtp_fast_stage_value_agx("1"));
    CHECK(parse_mtp_fast_stage_value_agx("true"));
    CHECK(parse_mtp_fast_stage_value_agx("on"));

    // 2. Per-slot Xid-31-proof guard (NEVER uses process-global qsa_kv_host_lazy!)
    uint8_t dummy_k[16]{};
    uint8_t dummy_v[16]{};
    uint8_t dummy_dev[16]{};
    uint8_t dummy_cpu[16]{};

    // kv_mode=0 (pure VRAM Q4_0, no host mirror) -> ALLOWED
    CHECK(mtp_slot_q4_indirect_host_ok_agx(0, nullptr, nullptr, nullptr, nullptr, true, false, false, false));
    // kv_mode=2 (MTP ring window, eagerly pinned per layer.cpp:1652) -> ALLOWED
    CHECK(mtp_slot_q4_indirect_host_ok_agx(2, dummy_k, dummy_v, dummy_dev, dummy_cpu, true, false, false, false));
    // kv_mode=1 (main-model streamed lazy host KV) -> ALWAYS REJECTED (Xid-31-proof!)
    CHECK(!mtp_slot_q4_indirect_host_ok_agx(1, dummy_k, dummy_v, dummy_dev, dummy_cpu, true, false, false, false));
    CHECK(!mtp_slot_q4_indirect_host_ok_agx(1, nullptr, nullptr, nullptr, nullptr, true, false, false, false));
    // kv_mode=2 missing any required host mirror base pointer -> REJECTED
    CHECK(!mtp_slot_q4_indirect_host_ok_agx(2, dummy_k, nullptr, dummy_dev, dummy_cpu, true, false, false, false));
    CHECK(!mtp_slot_q4_indirect_host_ok_agx(2, dummy_k, dummy_v, nullptr, dummy_cpu, true, false, false, false));
    CHECK(!mtp_slot_q4_indirect_host_ok_agx(2, dummy_k, dummy_v, dummy_dev, nullptr, true, false, false, false));
    // kv_mode=0 with non-null host.k_q4 (inconsistent) -> REJECTED
    CHECK(!mtp_slot_q4_indirect_host_ok_agx(0, dummy_k, dummy_v, dummy_dev, dummy_cpu, true, false, false, false));
    // Non-Q4 / hybrid / FP8 / INT8 -> REJECTED
    CHECK(!mtp_slot_q4_indirect_host_ok_agx(2, dummy_k, dummy_v, dummy_dev, dummy_cpu, false, false, false, false));
    CHECK(!mtp_slot_q4_indirect_host_ok_agx(2, dummy_k, dummy_v, dummy_dev, dummy_cpu, true, true, false, false));
    CHECK(!mtp_slot_q4_indirect_host_ok_agx(2, dummy_k, dummy_v, dummy_dev, dummy_cpu, true, false, true, false));
    CHECK(!mtp_slot_q4_indirect_host_ok_agx(2, dummy_k, dummy_v, dummy_dev, dummy_cpu, true, false, false, true));
}

void test_gkey_cardinality_and_coupled_anti_aliasing() {
    using namespace strata::agx;

    const uintptr_t st_ptrs[6] = {0x1000u, 0x2000u, 0x3000u, 0x4000u, 0x5000u, 0x6000u};
    const uintptr_t sl_ptrs[6] = {0xA000u | 1u, 0xB000u | 1u, 0xC000u | 3u,
                                  0xD000u | 1u, 0xE000u | 0u, 0xF000u | 3u};

    // 1. Greedy indirect d=1: all 2^6 = 64 (keep_0..5) in {1,2}^6 patterns collapse to EXACTLY 7 keys (<= 7)!
    {
        std::set<MtpBatchGraphKey> uniq_batch;
        std::set<MtpBatchGraphKey> uniq_fc;
        for (int mask = 0; mask < 64; ++mask) {
            int keeps[6]{};
            int n_front = 0;
            for (int i = 0; i < 6; ++i) {
                keeps[i] = 1 + ((mask >> i) & 1);
                n_front += keeps[i];
            }
            uniq_batch.insert(mtp_make_batch_graph_key_agx(
                /*front_kv_indirect=*/true, /*any_coupled=*/false, n_front, 6, 1,
                /*kv_tag=*/9u, /*has_floor=*/false, /*write_mapped_out=*/false,
                32768, 32768, st_ptrs, keeps, sl_ptrs));
            uniq_fc.insert(mtp_make_full_chain_cond_graph_key_agx(
                /*front_kv_indirect=*/true, /*any_coupled=*/false, n_front, 6, 1,
                /*kv_tag=*/9u, /*tier_tag=*/0, /*has_floor=*/false,
                32768, 32768, 0xDEAD0000u, st_ptrs, keeps, sl_ptrs));
        }
        CHECK(uniq_batch.size() == 7u);
        CHECK(uniq_fc.size() == 7u);
    }

    // 2. Greedy & coupled indirect d=2: all 3^6 = 729 (keep_0..5) in {1,2,3}^6 patterns collapse to EXACTLY 13 keys!
    {
        std::set<MtpBatchGraphKey> uniq_greedy_d2;
        std::set<MtpBatchGraphKey> uniq_coupled_d2;
        std::set<MtpBatchGraphKey> uniq_coupled_d1;
        for (int code = 0; code < 729; ++code) {
            int tmp = code;
            int keeps[6]{};
            int n_front = 0;
            bool is_d1 = true;
            for (int i = 0; i < 6; ++i) {
                keeps[i] = 1 + (tmp % 3);
                if (keeps[i] > 2) is_d1 = false;
                n_front += keeps[i];
                tmp /= 3;
            }
            uniq_greedy_d2.insert(mtp_make_batch_graph_key_agx(
                true, false, n_front, 6, 2, 9u, false, false, 32768, 32768, st_ptrs, keeps, sl_ptrs));
            uniq_coupled_d2.insert(mtp_make_batch_graph_key_agx(
                true, true, n_front, 6, 2, 9u, false, false, 32768, 32768, st_ptrs, keeps, sl_ptrs));
            if (is_d1) {
                uniq_coupled_d1.insert(mtp_make_batch_graph_key_agx(
                    true, true, n_front, 6, 1, 9u, false, false, 32768, 32768, st_ptrs, keeps, sl_ptrs));
            }
        }
        CHECK(uniq_greedy_d2.size() == 13u);
        CHECK(uniq_coupled_d2.size() == 13u);
        CHECK(uniq_coupled_d1.size() == 7u);
    }

    // 3. Coupled anti-aliasing: swapped slot_ptrs [s0,s1] vs [s1,s0] MUST NOT alias!
    {
        const int keeps_ab[2] = {1, 2};
        const int keeps_ba[2] = {2, 1};
        const uintptr_t st2[2] = {0x1000u, 0x2000u};
        const uintptr_t sl_ab[2] = {0xA000u | 1u, 0xB000u | 1u};
        const uintptr_t sl_ba[2] = {0xB000u | 1u, 0xA000u | 1u};
        const uintptr_t sl_tag_diff[2] = {0xA000u | 3u, 0xB000u | 1u};

        const auto k_ab = mtp_make_batch_graph_key_agx(true, true, 3, 2, 1, 9u, false, false, 32768, 32768, st2, keeps_ab, sl_ab);
        const auto k_ba = mtp_make_batch_graph_key_agx(true, true, 3, 2, 1, 9u, false, false, 32768, 32768, st2, keeps_ab, sl_ba);
        const auto k_tag = mtp_make_batch_graph_key_agx(true, true, 3, 2, 1, 9u, false, false, 32768, 32768, st2, keeps_ab, sl_tag_diff);
        const auto k_same_slots_diff_keeps = mtp_make_batch_graph_key_agx(true, true, 3, 2, 1, 9u, false, false, 32768, 32768, st2, keeps_ba, sl_ab);
        const auto k_greedy = mtp_make_batch_graph_key_agx(true, false, 3, 2, 1, 9u, false, false, 32768, 32768, st2, keeps_ab, sl_ab);
        const auto k_direct_ab = mtp_make_batch_graph_key_agx(false, true, 3, 2, 1, 9u, false, false, 32768, 32768, st2, keeps_ab, sl_ab);
        const auto k_direct_ba = mtp_make_batch_graph_key_agx(false, true, 3, 2, 1, 9u, false, false, 32768, 32768, st2, keeps_ba, sl_ab);

        CHECK(k_ab != k_ba);
        CHECK(k_ab != k_tag);
        CHECK(k_ab == k_same_slots_diff_keeps);  // slot_t_acc dropped when front_kv_indirect==true!
        CHECK(k_ab != k_greedy);
        CHECK(k_ab != k_direct_ab);
        CHECK(k_direct_ab != k_direct_ba);       // direct mode preserves slot_t_acc!

        // Same anti-aliasing on full-chain-cond keys:
        const auto fc_ab = mtp_make_full_chain_cond_graph_key_agx(true, true, 3, 2, 1, 9u, 0, false, 32768, 32768, 0xCAFEu, st2, keeps_ab, sl_ab);
        const auto fc_ba = mtp_make_full_chain_cond_graph_key_agx(true, true, 3, 2, 1, 9u, 0, false, 32768, 32768, 0xCAFEu, st2, keeps_ab, sl_ba);
        const auto fc_diff_gate = mtp_make_full_chain_cond_graph_key_agx(true, true, 3, 2, 1, 9u, 0, false, 32768, 32768, 0xBEEFu, st2, keeps_ab, sl_ab);
        CHECK(fc_ab != fc_ba);
        CHECK(fc_ab != fc_diff_gate);
    }
}

void test_sam_init_gate_and_nonblocking_lifecycle() {
    using namespace strata::agx;

    // 1. Explicit GPU SAM init gate
    CHECK(!mtp_gpu_sam_init_requested_agx(/*fast_stage=*/true, false, false, false, false, /*full_chain=*/true));
    CHECK(mtp_gpu_sam_init_requested_agx(/*fast_stage=*/true, true, false, false, false, true));
    CHECK(mtp_gpu_sam_init_requested_agx(/*fast_stage=*/true, false, true, false, false, false));
    CHECK(mtp_gpu_sam_init_requested_agx(/*fast_stage=*/true, false, false, true, false, false));
    CHECK(mtp_gpu_sam_init_requested_agx(/*fast_stage=*/true, false, false, false, true, false));
    // Legacy default=0 preserves original behavior
    CHECK(mtp_gpu_sam_init_requested_agx(/*fast_stage=*/false, false, false, false, false, /*full_chain=*/true));

    // 2. Non-blocking SAM NotReady lifecycle state machine
    uint8_t pending = 0u;
    // Window 0: idle -> acquire succeeds -> GPU launch sets pending=1
    CHECK(mtp_sam_try_acquire_group_slot_agx(pending, 1));
    CHECK(pending == 0u);
    pending = 1u;  // launched async lookup; non-blocking harvest got NotReady -> remains 1

    // Window 1: event still NotReady -> acquire MUST skip (false) and preserve pending==1!
    CHECK(!mtp_sam_try_acquire_group_slot_agx(pending, /*event_ready=*/0));
    CHECK(pending == 1u);

    // Window 2: event now ready (cudaSuccess) -> drains pending to 0 and allows launch!
    CHECK(mtp_sam_try_acquire_group_slot_agx(pending, /*event_ready=*/1));
    CHECK(pending == 0u);

    // Fast-path CPU prefilter miss (pending==2, no GPU event) -> drains to 0 immediately
    pending = 2u;
    CHECK(mtp_sam_try_acquire_group_slot_agx(pending, /*event_ready=*/0));
    CHECK(pending == 0u);

    // CUDA error on event query (event_ready < 0) -> fail-closed reset to 0 (never wedges!)
    pending = 1u;
    CHECK(mtp_sam_try_acquire_group_slot_agx(pending, /*event_ready=*/-1));
    CHECK(pending == 0u);
}

void test_compact_staging_layout_and_zero_alloc_slicer() {
    using namespace strata::agx;

    // 1. Compact staging layout: +0 B GPU VRAM delta vs legacy 256B-padded carve while adding 512 B f_host_q4!
    const auto lay16 = mtp_compute_batch_stage_layout_agx(/*F=*/32, /*S=*/16, /*NH=*/16, /*NKV=*/2, /*D=*/8, 80u);
    CHECK(lay16.total_bytes == 20992u);
    CHECK(lay16.active_bytes(1, true, true, 8) < lay16.active_bytes(2, true, true, 8));
    CHECK(lay16.active_bytes(2, true, true, 8) < lay16.total_bytes);
    CHECK(lay16.active_bytes(1, true, true, 8) == lay16.prefix_bytes + lay16.step_bytes);
    CHECK(lay16.active_bytes(1, false, true, 8) == lay16.total_bytes);
    CHECK(lay16.active_bytes(1, true, false, 8) == lay16.total_bytes);

    const auto lay32 = mtp_compute_batch_stage_layout_agx(/*F=*/32, /*S=*/16, /*NH=*/32, /*NKV=*/4, /*D=*/8, 80u);
    CHECK(lay32.total_bytes == 32512u);
    CHECK(lay32.active_bytes(1, true, true, 8) * 2u < lay32.total_bytes);

    // 2. Zero-alloc chunk slicer matches std::vector partition_merged_chunks identically
    const int keeps[10] = {5, 6, 4, 6, 5, 6, 2, 3, 6, 4};
    const auto ref = partition_merged_chunks(keeps, 10, 6, 32);
    MtpMergedChunkSlice buf[16]{};
    const int n_slc = partition_merged_chunks_into(keeps, 10, 6, buf, 16, 32);
    CHECK(n_slc == static_cast<int>(ref.size()));
    for (int i = 0; i < n_slc; ++i) {
        CHECK(buf[i].base == ref[static_cast<size_t>(i)].base);
        CHECK(buf[i].count == ref[static_cast<size_t>(i)].count);
        CHECK(buf[i].front_rows == ref[static_cast<size_t>(i)].front_rows);
    }
}

void test_cpu_host_mirror_q4_oracle_parity() {
    using namespace strata::kernels;
    constexpr int kKvHeads = 2;
    constexpr int kHeadDim = 256;
    constexpr int kPageSize = 4;
    constexpr int kPhysPages = 8;
    constexpr int kLogPages = 16;
    constexpr size_t kRowBytes = static_cast<size_t>(kHeadDim / QK4_0) * sizeof(block_q4_0);  // 144 B
    const size_t vram_bytes = static_cast<size_t>(kPhysPages * kKvHeads * kPageSize) * kRowBytes;
    const size_t host_bytes = static_cast<size_t>(kLogPages * kKvHeads * kPageSize) * kRowBytes;

    // Non-identity scrambled VRAM page_table (proves VRAM uses page_table while host uses identity layout!)
    std::vector<int32_t> pt(kLogPages, -1);
    for (int p = 0; p < kLogPages; ++p) pt[static_cast<size_t>(p)] = (p * 5 + 3) % kPhysPages;

    const int cases[] = {1, 6, 7, 12, 13, 31, 32};
    for (int n_front : cases) {
        std::vector<float> kcur, vcur;
        fill_edge_test_kv(kcur, vcur, n_front, kKvHeads, kHeadDim);
        std::vector<uint8_t> vram_k_ref(vram_bytes, 0xA5u), vram_v_ref(vram_bytes, 0x5Au);
        std::vector<uint8_t> host_k_ref(host_bytes, 0x3Cu), host_v_ref(host_bytes, 0xC3u);
        std::vector<uint8_t> vram_k_ind = vram_k_ref, vram_v_ind = vram_v_ref;
        std::vector<uint8_t> host_k_ind = host_k_ref, host_v_ind = host_v_ref;
        std::vector<uint8_t> host_k_bad = host_k_ref;

        for (int s = 0; s < n_front; ++s) {
            const int64_t pos = (static_cast<int64_t>(s) * 2 + 1) % (kLogPages * kPageSize);
            const int64_t pg_idx = pos / kPageSize;
            const int64_t pg_off = pos % kPageSize;
            const int64_t phys = pt[static_cast<size_t>(pg_idx)];
            const bool has_host = ((s & 1) == 0);
            for (int h = 0; h < kKvHeads; ++h) {
                for (int b = 0; b < 8; ++b) {
                    block_q4_0 bk{}, bv{};
                    const size_t off = (static_cast<size_t>(s) * kKvHeads + static_cast<size_t>(h)) * kHeadDim +
                                       static_cast<size_t>(b) * 32u;
                    cpu_q4_quantize_group32(kcur.data() + off, bk);
                    cpu_q4_quantize_group32(vcur.data() + off, bv);
                    const int64_t vram_row = (phys * kKvHeads + h) * kPageSize + pg_off;
                    const int64_t host_row = (pg_idx * kKvHeads + h) * kPageSize + pg_off;
                    cpu_q4_store_row(vram_k_ref.data(), vram_row, b, bk);
                    cpu_q4_store_row(vram_v_ref.data(), vram_row, b, bv);
                    cpu_q4_store_row(vram_k_ind.data(), vram_row, b, bk);
                    cpu_q4_store_row(vram_v_ind.data(), vram_row, b, bv);
                    if (has_host) {
                        cpu_q4_store_row(host_k_ref.data(), host_row, b, bk);
                        cpu_q4_store_row(host_v_ref.data(), host_row, b, bv);
                        cpu_q4_store_row(host_k_ind.data(), host_row, b, bk);
                        cpu_q4_store_row(host_v_ind.data(), host_row, b, bv);
                        // Negative control: using VRAM page_table for host mirror MUST diverge!
                        cpu_q4_store_row(host_k_bad.data(), vram_row, b, bk);
                    }
                }
            }
        }
        CHECK(std::memcmp(vram_k_ref.data(), vram_k_ind.data(), vram_bytes) == 0);
        CHECK(std::memcmp(vram_v_ref.data(), vram_v_ind.data(), vram_bytes) == 0);
        CHECK(std::memcmp(host_k_ref.data(), host_k_ind.data(), host_bytes) == 0);
        CHECK(std::memcmp(host_v_ref.data(), host_v_ind.data(), host_bytes) == 0);
        CHECK(std::memcmp(host_k_ref.data(), host_k_bad.data(), host_bytes) != 0);
    }
}

#ifndef STRATA_MTP_ZERO_THRASH_CPU_ONLY
void test_gpu_host_mirror_q4_memcmp_parity() {
    using namespace strata::agx;
    using namespace strata::kernels;

    int ndev = 0;
    if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev <= 0) {
        (void) cudaGetLastError();
        std::printf("[SKIP GPU] no CUDA device available\n");
        return;
    }

    cudaStream_t cs = nullptr;
    CHECK(cudaStreamCreate(&cs) == cudaSuccess);
    if (cs == nullptr) return;

    constexpr int kKvHeads = 2;
    constexpr int kHeadDim = 256;
    constexpr int kPageSize = 4;
    constexpr int kPhysPages = 16;
    constexpr int kLogPages = 32;  // 128 logical cells, wraps ring of 64 VRAM cells
    constexpr int kNumSlots = 4;
    constexpr size_t kRowBytes = static_cast<size_t>(kHeadDim / QK4_0) * sizeof(block_q4_0);  // 144 B
    const size_t vram_bytes = static_cast<size_t>(kPhysPages * kKvHeads * kPageSize) * kRowBytes;
    const size_t host_bytes = static_cast<size_t>(kLogPages * kKvHeads * kPageSize) * kRowBytes;

    QsaShapes shapes{};
    shapes.n_head_kv = kKvHeads;
    shapes.head_dim = kHeadDim;
    shapes.page_size = kPageSize;

    struct SlotBufs {
        bool has_host = false;
        uint8_t* d_k_ref = nullptr;
        uint8_t* d_v_ref = nullptr;
        uint8_t* d_k_ind = nullptr;
        uint8_t* d_v_ind = nullptr;
        int32_t* d_pt = nullptr;
        uint8_t* h_k_ref = nullptr;
        uint8_t* m_k_ref = nullptr;
        uint8_t* h_v_ref = nullptr;
        uint8_t* m_v_ref = nullptr;
        uint8_t* h_k_ind = nullptr;
        uint8_t* m_k_ind = nullptr;
        uint8_t* h_v_ind = nullptr;
        uint8_t* m_v_ind = nullptr;
    };
    SlotBufs sb[kNumSlots]{};
    for (int i = 0; i < kNumSlots; ++i) {
        sb[i].has_host = (i % 2 == 1);  // Mixed VRAM-only (slots 0,2) and kv_mode==2 host-mirror (slots 1,3)!
        CHECK(cudaMalloc(&sb[i].d_k_ref, vram_bytes) == cudaSuccess);
        CHECK(cudaMalloc(&sb[i].d_v_ref, vram_bytes) == cudaSuccess);
        CHECK(cudaMalloc(&sb[i].d_k_ind, vram_bytes) == cudaSuccess);
        CHECK(cudaMalloc(&sb[i].d_v_ind, vram_bytes) == cudaSuccess);
        CHECK(cudaMalloc(&sb[i].d_pt, static_cast<size_t>(kLogPages) * sizeof(int32_t)) == cudaSuccess);

        std::vector<int32_t> h_pt(kLogPages, -1);
        for (int p = 0; p < kLogPages; ++p) {
            // Non-identity ring permutation per slot (plus one -1 non-resident page at p==31)
            h_pt[static_cast<size_t>(p)] = (p == kLogPages - 1) ? -1 : ((p * 7 + i * 3 + 5) % kPhysPages);
        }
        CHECK(cudaMemcpy(sb[i].d_pt, h_pt.data(), h_pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice) == cudaSuccess);

        if (sb[i].has_host) {
            CHECK(cudaHostAlloc(reinterpret_cast<void**>(&sb[i].h_k_ref), host_bytes, cudaHostAllocMapped) == cudaSuccess);
            CHECK(cudaHostAlloc(reinterpret_cast<void**>(&sb[i].h_v_ref), host_bytes, cudaHostAllocMapped) == cudaSuccess);
            CHECK(cudaHostAlloc(reinterpret_cast<void**>(&sb[i].h_k_ind), host_bytes, cudaHostAllocMapped) == cudaSuccess);
            CHECK(cudaHostAlloc(reinterpret_cast<void**>(&sb[i].h_v_ind), host_bytes, cudaHostAllocMapped) == cudaSuccess);
            CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&sb[i].m_k_ref), sb[i].h_k_ref, 0) == cudaSuccess);
            CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&sb[i].m_v_ref), sb[i].h_v_ref, 0) == cudaSuccess);
            CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&sb[i].m_k_ind), sb[i].h_k_ind, 0) == cudaSuccess);
            CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&sb[i].m_v_ind), sb[i].h_v_ind, 0) == cudaSuccess);
        }
    }

    constexpr int kMaxFront = 32;
    float* d_kcur = nullptr;
    float* d_vcur = nullptr;
    int32_t* d_steps = nullptr;
    QsaAttnPools* d_pools = nullptr;
    MtpIndirectHostQ4* d_hosts = nullptr;
    CHECK(cudaMalloc(&d_kcur, static_cast<size_t>(kMaxFront * kKvHeads * kHeadDim) * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&d_vcur, static_cast<size_t>(kMaxFront * kKvHeads * kHeadDim) * sizeof(float)) == cudaSuccess);
    CHECK(cudaMalloc(&d_steps, static_cast<size_t>(kMaxFront * 4) * sizeof(int32_t)) == cudaSuccess);
    CHECK(cudaMalloc(&d_pools, static_cast<size_t>(kMaxFront) * sizeof(QsaAttnPools)) == cudaSuccess);
    CHECK(cudaMalloc(&d_hosts, static_cast<size_t>(kMaxFront) * sizeof(MtpIndirectHostQ4)) == cudaSuccess);

    const int n_front_cases[] = {1, 6, 7, 12, 13, 31, 32};
    std::vector<uint8_t> h_vram_ref(vram_bytes), h_vram_ind(vram_bytes);
    for (int n_front : n_front_cases) {
        // Poison all buffers identically before each case
        for (int i = 0; i < kNumSlots; ++i) {
            CHECK(cudaMemsetAsync(sb[i].d_k_ref, 0xA5, vram_bytes, cs) == cudaSuccess);
            CHECK(cudaMemsetAsync(sb[i].d_v_ref, 0x5A, vram_bytes, cs) == cudaSuccess);
            CHECK(cudaMemsetAsync(sb[i].d_k_ind, 0xA5, vram_bytes, cs) == cudaSuccess);
            CHECK(cudaMemsetAsync(sb[i].d_v_ind, 0x5A, vram_bytes, cs) == cudaSuccess);
            if (sb[i].has_host) {
                std::memset(sb[i].h_k_ref, 0x3C, host_bytes);
                std::memset(sb[i].h_v_ref, 0xC3, host_bytes);
                std::memset(sb[i].h_k_ind, 0x3C, host_bytes);
                std::memset(sb[i].h_v_ind, 0xC3, host_bytes);
            }
        }

        std::vector<float> h_kcur, h_vcur;
        fill_edge_test_kv(h_kcur, h_vcur, n_front, kKvHeads, kHeadDim);
        CHECK(cudaMemcpyAsync(d_kcur, h_kcur.data(), h_kcur.size() * sizeof(float), cudaMemcpyHostToDevice, cs) == cudaSuccess);
        CHECK(cudaMemcpyAsync(d_vcur, h_vcur.data(), h_vcur.size() * sizeof(float), cudaMemcpyHostToDevice, cs) == cudaSuccess);

        // Partition `n_front` across up to 4 contiguous slot runs (exact multi-slot front layout)
        int slot_off[kNumSlots]{};
        int slot_cnt[kNumSlots]{};
        int rem = n_front;
        int cur = 0;
        for (int i = 0; i < kNumSlots; ++i) {
            const int take = (i == kNumSlots - 1) ? rem : ((rem + (kNumSlots - i) - 1) / (kNumSlots - i));
            slot_off[i] = cur;
            slot_cnt[i] = take;
            cur += take;
            rem -= take;
        }

        std::vector<int32_t> h_steps(static_cast<size_t>(n_front * 4), 0);
        std::vector<QsaAttnPools> h_pools(static_cast<size_t>(n_front));
        std::vector<MtpIndirectHostQ4> h_hosts(static_cast<size_t>(n_front));
        for (int i = 0; i < kNumSlots; ++i) {
            // Odd starting pos wrapping page_size=4 + hitting non-resident page 31 on last row
            const int64_t pos0 = (i == 3) ? 123 : (static_cast<int64_t>(i) * 19 + 3);
            for (int k = 0; k < slot_cnt[i]; ++k) {
                const int r = slot_off[i] + k;
                const int64_t pos = (pos0 + k) % (kLogPages * kPageSize);
                h_steps[static_cast<size_t>(r) * 4u + 0u] = static_cast<int32_t>(pos);
                h_steps[static_cast<size_t>(r) * 4u + 1u] = static_cast<int32_t>(pos + 1);
                h_steps[static_cast<size_t>(r) * 4u + 2u] = static_cast<int32_t>((pos + 1) / 4);
                h_steps[static_cast<size_t>(r) * 4u + 3u] = static_cast<int32_t>(pos + 1);

                QsaAttnPools p{};
                p.k_q4 = sb[i].d_k_ind;
                p.v_q4 = sb[i].d_v_ind;
                p.page_table = sb[i].d_pt;
                h_pools[static_cast<size_t>(r)] = p;
                h_hosts[static_cast<size_t>(r)] = sb[i].has_host
                    ? MtpIndirectHostQ4{sb[i].m_k_ind, sb[i].m_v_ind}
                    : MtpIndirectHostQ4{nullptr, nullptr};
            }
        }
        CHECK(cudaMemcpyAsync(d_steps, h_steps.data(), h_steps.size() * sizeof(int32_t), cudaMemcpyHostToDevice, cs) == cudaSuccess);
        CHECK(cudaMemcpyAsync(d_pools, h_pools.data(), h_pools.size() * sizeof(QsaAttnPools), cudaMemcpyHostToDevice, cs) == cudaSuccess);
        CHECK(cudaMemcpyAsync(d_hosts, h_hosts.data(), h_hosts.size() * sizeof(MtpIndirectHostQ4), cudaMemcpyHostToDevice, cs) == cudaSuccess);

        // Reference: per-slot `kv_append_q4_steps`
        const int cur_stride = kKvHeads * kHeadDim;
        for (int i = 0; i < kNumSlots; ++i) {
            if (slot_cnt[i] <= 0) continue;
            KvHostPools hp{};
            if (sb[i].has_host) {
                hp.k_q4 = sb[i].m_k_ref;
                hp.v_q4 = sb[i].m_v_ref;
            }
            kv_append_q4_steps(sb[i].d_k_ref, sb[i].d_v_ref, sb[i].d_pt,
                               d_steps + static_cast<size_t>(slot_off[i]) * 4u, 4, slot_cnt[i],
                               d_kcur + static_cast<size_t>(slot_off[i]) * cur_stride,
                               d_vcur + static_cast<size_t>(slot_off[i]) * cur_stride,
                               shapes, cs, sb[i].has_host ? &hp : nullptr);
        }

        // Candidate: single-launch `kv_append_q4_indirect_host_agx`
        cuda::kv_append_q4_indirect_host_agx(d_pools, d_hosts, d_steps, 4, d_kcur, d_vcur,
                                             cur_stride, n_front, shapes, cs);
        CHECK(cudaStreamSynchronize(cs) == cudaSuccess);

        for (int i = 0; i < kNumSlots; ++i) {
            CHECK(cudaMemcpy(h_vram_ref.data(), sb[i].d_k_ref, vram_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
            CHECK(cudaMemcpy(h_vram_ind.data(), sb[i].d_k_ind, vram_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
            CHECK(std::memcmp(h_vram_ref.data(), h_vram_ind.data(), vram_bytes) == 0);

            CHECK(cudaMemcpy(h_vram_ref.data(), sb[i].d_v_ref, vram_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
            CHECK(cudaMemcpy(h_vram_ind.data(), sb[i].d_v_ind, vram_bytes, cudaMemcpyDeviceToHost) == cudaSuccess);
            CHECK(std::memcmp(h_vram_ref.data(), h_vram_ind.data(), vram_bytes) == 0);

            if (sb[i].has_host) {
                CHECK(std::memcmp(sb[i].h_k_ref, sb[i].h_k_ind, host_bytes) == 0);
                CHECK(std::memcmp(sb[i].h_v_ref, sb[i].h_v_ind, host_bytes) == 0);
            }
        }
    }

    (void) cudaFree(d_kcur);
    (void) cudaFree(d_vcur);
    (void) cudaFree(d_steps);
    (void) cudaFree(d_pools);
    (void) cudaFree(d_hosts);
    for (int i = 0; i < kNumSlots; ++i) {
        (void) cudaFree(sb[i].d_k_ref);
        (void) cudaFree(sb[i].d_v_ref);
        (void) cudaFree(sb[i].d_k_ind);
        (void) cudaFree(sb[i].d_v_ind);
        (void) cudaFree(sb[i].d_pt);
        if (sb[i].has_host) {
            (void) cudaFreeHost(sb[i].h_k_ref);
            (void) cudaFreeHost(sb[i].h_v_ref);
            (void) cudaFreeHost(sb[i].h_k_ind);
            (void) cudaFreeHost(sb[i].h_v_ind);
        }
    }
    (void) cudaStreamDestroy(cs);
    std::printf("[PASS GPU] kv_append_q4_indirect_host_agx memcmp==0 across 7 n_front shapes\n");
}
#endif

}  // namespace

int main() {
    test_env_and_per_slot_guard();
    test_gkey_cardinality_and_coupled_anti_aliasing();
    test_sam_init_gate_and_nonblocking_lifecycle();
    test_compact_staging_layout_and_zero_alloc_slicer();
    test_cpu_host_mirror_q4_oracle_parity();
#ifndef STRATA_MTP_ZERO_THRASH_CPU_ONLY
    test_gpu_host_mirror_q4_memcmp_parity();
#endif
    std::printf("mtp_zero_thrash_test: %d checks, %d fails\n", g_checks, g_fails);
    return (g_fails == 0) ? 0 : 1;
}
