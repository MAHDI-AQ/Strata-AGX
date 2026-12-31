// src/agx/tests/agx_lora_static_merge_test.cpp - Pure-CPU ASan/UBSan unit tests for static-merged
// LoRA dense projections:
//   1. Native Q8_0 (type==8) separate STRATA_Q8_PACKED=1 copy eligibility & 600 MiB VRAM headroom.
//   2. L2HotArena narrow exclusion (only non-Q8_0 promoted tensors excluded; type==8 admitted)
//      and exact DenseArena capacity planning/carving parity.
//   3. WeightSwapSlot dual-swap (dev_ptr + packed_dev_ptr planar repack) on vision scale=0.0 and
//      default scale restoration (both H2D and D2D primary paths, plus negative controls).
//   4. Lazy GPU (d_a, d_b_unit) + d_mid_scratch allocation policy (0 B at boot & scale=0.0;
//      allocated only on non-default non-zero req_scale, exact-base mode, or online_only > 0).

#include "strata/agx/l2_hot_arena.hpp"
#include "strata/agx/lora_static_merge_policy.hpp"
#include "strata/core/dense_arena.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, msg); \
        ++g_fail; \
    } \
} while (0)

std::vector<uint8_t> make_synthetic_q8_0_gguf(int n_in, int n_out, uint8_t seed) {
    const size_t n_blocks = static_cast<size_t>(n_in / 32) * static_cast<size_t>(n_out);
    std::vector<uint8_t> buf(n_blocks * 34u, 0u);
    for (size_t b = 0; b < n_blocks; ++b) {
        uint8_t* blk = buf.data() + b * 34u;
        // 2-byte fp16 scale d
        blk[0] = static_cast<uint8_t>((b * 13u + seed) & 0xFFu);
        blk[1] = static_cast<uint8_t>(0x3Cu ^ ((b + seed) & 0x0Fu));
        // 32 int8 qs values
        for (size_t j = 0; j < 32u; ++j) {
            blk[2u + j] = static_cast<uint8_t>((b * 31u + j * 7u + seed * 5u) & 0xFFu);
        }
    }
    return buf;
}

void verify_planar_matches_gguf(const std::vector<uint8_t>& gguf,
                                const std::vector<uint8_t>& planar,
                                int n_in, int n_out, const char* tag) {
    const size_t n_blocks = static_cast<size_t>(n_in / 32) * static_cast<size_t>(n_out);
    const size_t qs_bytes = static_cast<size_t>(n_in) * static_cast<size_t>(n_out);
    CHECK(gguf.size() == n_blocks * 34u, tag);
    CHECK(planar.size() == n_blocks * 34u, tag);
    for (size_t b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = gguf.data() + b * 34u;
        const uint8_t* qs = planar.data() + b * 32u;
        const uint8_t* d  = planar.data() + qs_bytes + b * 2u;
        CHECK(std::memcmp(d, blk, 2u) == 0, tag);
        CHECK(std::memcmp(qs, blk + 2u, 32u) == 0, tag);
    }
}

void test_q8_packed_copy_eligibility() {
    using namespace strata::agx;
    constexpr uint64_t kMiB = 1ull << 20;
    constexpr uint64_t kNeed = 16ull * kMiB;

    // 1. Native Q8_0 (type==8), STRATA_Q8_PACKED=1, STRATA_Q8_INPLACE=0, free > need + 600 MiB -> eligible
    CHECK(lora_q8_packed_copy_eligible(
              8, false, false, true, true, false, false, false,
              617ull * kMiB, kNeed),
          "type==8 with 601 MiB remaining after need is eligible");

    // 2. Boundary: free == need + 600 MiB (strictly > required) -> rejected
    CHECK(!lora_q8_packed_copy_eligible(
              8, false, false, true, true, false, false, false,
              616ull * kMiB, kNeed),
          "exact 600 MiB boundary must reject");

    // 3. Low VRAM & overflow guard (need > free must not wrap unsigned)
    CHECK(!lora_q8_packed_copy_eligible(
              8, false, false, true, true, false, false, false,
              8ull * kMiB, kNeed),
          "need > free must reject without unsigned underflow");
    CHECK(!lora_q8_packed_headroom_ok(100ull * kMiB, 200ull * kMiB),
          "headroom_ok handles need > free safely");

    // 4. Already allocated in L2HotArena or preallocated DenseArena -> eligible even at 0 free
    CHECK(lora_q8_packed_copy_eligible(
              8, false, false, true, true, false, /*in_l2_hot_pack=*/true, false,
              0ull, kNeed),
          "L2HotArena-admitted packed slot requires 0 extra VRAM");
    CHECK(lora_q8_packed_copy_eligible(
              8, false, false, true, true, false, false, /*arena_preallocated=*/true,
              0ull, kNeed),
          "DenseArena-preallocated packed slot requires 0 extra VRAM");

    // 5. Non-Q8_0 promoted types (Q4_K=12, Q5_K=13, Q6_K=14, IQ4_XS=23) -> not eligible for Q8 packed copy
    for (int t : {2, 6, 11, 12, 13, 14, 20, 23, 30}) {
        CHECK(!lora_q8_packed_copy_eligible(
                  t, false, false, true, true, false, false, true,
                  10000ull * kMiB, kNeed),
              "non-type8 must reject separate Q8 packed copy");
    }

    // 6. STRATA_Q8_INPLACE=1 banned (both do_inplace and inplace_enabled_for_shape)
    CHECK(!lora_q8_packed_copy_eligible(
              8, false, /*do_inplace=*/true, true, true, false, true, true,
              10000ull * kMiB, kNeed),
          "do_inplace must reject separate packed copy");
    CHECK(!lora_q8_packed_copy_eligible(
              8, false, false, true, true, /*inplace_enabled_for_shape=*/true, true, true,
              10000ull * kMiB, kNeed),
          "inplace_enabled_for_shape must reject separate packed copy");

    // 7. PLE key excluded, packed disabled / shape ineligible rejected
    CHECK(!lora_q8_packed_copy_eligible(
              8, /*is_ple_key=*/true, false, true, true, false, false, true,
              10000ull * kMiB, kNeed),
          "ple_key excluded from Q8 packed copy");
    CHECK(!lora_q8_packed_copy_eligible(
              8, false, false, /*packed_enabled=*/false, true, false, false, true,
              10000ull * kMiB, kNeed),
          "packed_enabled=false must reject");
    CHECK(!lora_q8_packed_copy_eligible(
              8, false, false, true, /*packed_shape_eligible=*/false, false, false, true,
              10000ull * kMiB, kNeed),
          "ineligible shape must reject");

    // 8. Separate packed pointer resolution (never alias inplace)
    int dummy_gguf = 1;
    int dummy_pack = 2;
    CHECK(lora_resolve_separate_packed_ptr(&dummy_gguf, true, &dummy_pack, 2048, 512, 2048, 512) == &dummy_pack,
          "distinct packed pointer resolves cleanly");
    CHECK(lora_resolve_separate_packed_ptr(&dummy_gguf, true, &dummy_gguf, 2048, 512, 2048, 512) == nullptr,
          "inplace alias (packed == gguf) MUST resolve to nullptr");
    CHECK(lora_resolve_separate_packed_ptr(&dummy_gguf, true, &dummy_pack, 1024, 512, 2048, 512) == nullptr,
          "dimension mismatch resolves to nullptr");
    CHECK(lora_resolve_separate_packed_ptr(&dummy_gguf, false, &dummy_pack, 2048, 512, 2048, 512) == nullptr,
          "lookup miss resolves to nullptr");
}

void test_l2_hot_arena_narrow_exclusion_and_dense_arena() {
    using namespace strata::agx;
    using namespace strata::core;

    // Narrow exclusion truth table
    CHECK(!lora_l2_hot_arena_exclude(true, 8), "type==8 LoRA-promoted MUST stay eligible for L2HotArena");
    CHECK(lora_l2_hot_arena_exclude(true, 12), "type==12 Q4_K LoRA-promoted excluded from L2HotArena");
    CHECK(lora_l2_hot_arena_exclude(true, 14), "type==14 Q6_K LoRA-promoted excluded from L2HotArena");
    CHECK(lora_l2_hot_arena_exclude(true, 23), "type==23 IQ4_XS LoRA-promoted excluded from L2HotArena");
    CHECK(lora_l2_hot_arena_exclude(true, 30), "type==30 BF16 LoRA-promoted excluded from L2HotArena");
    CHECK(!lora_l2_hot_arena_exclude(false, 12), "non-LoRA Q4_K not excluded");
    CHECK(!lora_l2_hot_arena_exclude(false, 8), "non-LoRA Q8_0 not excluded");

    // Verify 10-layer stage (30 shexp Q8_0 tensors) lands in AD102 L2HotArena as kNativePacked
    // when STRATA_Q8_PACKED=1 and LoRA is active on type==8.
    constexpr uint64_t kShexpQ8Bytes = (2048ull / 32ull) * 34ull * 512ull;  // 1,114,112 B
    std::vector<L2HotCandidate> cands;
    for (int64_t l = 0; l < 10; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        for (const char* suf : {"ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"}) {
            const bool will_promote = true;
            const int ggml_type = 8;
            if (!lora_l2_hot_arena_exclude(will_promote, ggml_type)) {
                cands.push_back(L2HotCandidate{p + suf, kShexpQ8Bytes, L2HotSourceKind::kNativePacked});
            }
        }
        cands.push_back(L2HotCandidate{p + "ffn_gate_inp.weight", 1048576ull, L2HotSourceKind::kWeightTable});
    }
    const L2HotArchCaps ad102{8, 9, int64_t(72) << 20, 51904512ll, 134213632ll, true, false};
    const L2HotArenaPlan plan = plan_l2_hot_arena_admission(true, ad102, 0, 10, cands);
    CHECK(plan.enabled, "AD102 L2HotArena enabled");
    CHECK(plan.shexp_count == 30u, "all 30/30 stage shexp type==8 weights admitted into L2HotArena");
    CHECK(plan.router_count == 10u, "all 10/10 routers admitted");
    CHECK(plan.total_bytes <= kL2HotArenaHardCapBytes, "total bytes <= 48 MiB");
    CHECK(std::fabs(plan.hit_ratio - 1.0f) < 1e-6f, "hitRatio == 1.0");
    CHECK(plan.miss_prop_normal, "missProp == Normal");

    // Simulate DenseArena planning + carving matching NativeDense::load:
    //   - 1 shexp type==8 (in L2HotArena for packed, NOT for data) -> 1 slice in DenseArena
    //   - 1 attn_qkv type==8 (not in L2HotArena, packed copy enabled) -> 2 slices in DenseArena
    //   - 1 non-Q8_0 promoted type==14 (excluded from L2HotArena & packed) -> 1 q8b slice in DenseArena
    struct SimTensor {
        int type;
        uint64_t q8b;
        bool will_promote;
        bool packed_copy;
        bool l2_has_data;
        bool l2_has_pack;
    };
    const std::vector<SimTensor> sims = {
        {8,  kShexpQ8Bytes, true, true,  false, true},
        {8,  4456448ull,    true, true,  false, false},
        {14, 2228224ull,    true, false, true,  true},  // type!=8 MUST ignore l2_has_*!
    };
    DenseArena arena;
    for (const auto& s : sims) {
        const bool excl = lora_l2_hot_arena_exclude(s.will_promote, s.type);
        const bool in_data = !excl && s.l2_has_data;
        const bool in_pack = !excl && s.l2_has_pack;
        if (!in_data) CHECK(arena.plan_add(s.q8b), "plan_add data");
        if (s.packed_copy && !in_pack) CHECK(arena.plan_add(s.q8b), "plan_add packed");
    }
    CHECK(arena.count == 4u, "exact 4 slices planned (1 shexp data + 2 attn_qkv + 1 promoted Q6_K)");

    std::vector<uint8_t> backing(static_cast<size_t>(arena.cap), 0u);
    arena.bind(backing.data());
    for (const auto& s : sims) {
        const bool excl = lora_l2_hot_arena_exclude(s.will_promote, s.type);
        const bool in_data = !excl && s.l2_has_data;
        const bool in_pack = !excl && s.l2_has_pack;
        if (!in_data) CHECK(arena.carve(s.q8b) != nullptr, "carve data");
        if (s.packed_copy && !in_pack) CHECK(arena.carve(s.q8b) != nullptr, "carve packed");
    }
    CHECK(arena.used == arena.cap, "DenseArena carve matches planned capacity byte-for-byte");
}

void test_weight_swap_slot_dual_swap_on_scale_zero() {
    using namespace strata::agx;

    // 3 slots in one contiguous slab:
    //   Slot 0: Q8_0 (64 x 16) WITH separate packed_dev_ptr
    //   Slot 1: Q8_0 (128 x 8) WITHOUT packed_dev_ptr
    //   Slot 2: BF16 (64 x 4 = 512 B) (is_q8 == false)
    const auto base0   = make_synthetic_q8_0_gguf(64, 16, 11);
    const auto merged0 = make_synthetic_q8_0_gguf(64, 16, 97);
    const auto base1   = make_synthetic_q8_0_gguf(128, 8, 23);
    const auto merged1 = make_synthetic_q8_0_gguf(128, 8, 141);
    std::vector<uint8_t> base2(512u, 0x2Au);
    std::vector<uint8_t> merged2(512u, 0xD5u);

    std::vector<uint8_t> h_base;
    std::vector<uint8_t> h_merged;
    auto append_pair = [&](const std::vector<uint8_t>& b, const std::vector<uint8_t>& m) -> size_t {
        const size_t off = h_base.size();
        h_base.insert(h_base.end(), b.begin(), b.end());
        h_merged.insert(h_merged.end(), m.begin(), m.end());
        return off;
    };
    const size_t off0 = append_pair(base0, merged0);
    const size_t off1 = append_pair(base1, merged1);
    const size_t off2 = append_pair(base2, merged2);

    // Simulated device buffers starting in merged state (text default scale=0.5).
    std::vector<uint8_t> dev0 = merged0;
    std::vector<uint8_t> pack0(merged0.size(), 0u);
    CHECK(lora_pack_q8_0_gguf_to_planes(merged0.data(), pack0.data(), 64, 16), "init pack0");
    std::vector<uint8_t> dev1 = merged1;
    std::vector<uint8_t> dev2 = merged2;

    const std::vector<LoraDualSwapSlotView> slots = {
        {dev0.data(), pack0.data(), off0, base0.size(), 64,  16, true},
        {dev1.data(), nullptr,      off1, base1.size(), 128,  8, true},
        {dev2.data(), nullptr,      off2, base2.size(), 64,   4, false},
    };

    // Negative control: before swap, pack0 != base0 planar
    std::vector<uint8_t> expected_base0_planar(base0.size(), 0u);
    std::vector<uint8_t> expected_merged0_planar(merged0.size(), 0u);
    CHECK(lora_pack_q8_0_gguf_to_planes(base0.data(), expected_base0_planar.data(), 64, 16), "ref base0 planar");
    CHECK(lora_pack_q8_0_gguf_to_planes(merged0.data(), expected_merged0_planar.data(), 64, 16), "ref merged0 planar");
    CHECK(pack0 == expected_merged0_planar, "initial packed buffer holds merged planar weights");
    CHECK(pack0 != expected_base0_planar, "negative control: base != merged planar");

    // 1. Vision switch scale=0.0 via H2D path (d_src == nullptr)
    std::vector<uint8_t> packed_tmp;
    int primary_h2d = 0, primary_d2d = 0, packed_uploads = 0;
    for (const auto& sv : slots) {
        const bool did_pack = lora_apply_dual_swap_slot(
            sv, nullptr, h_base.data(), packed_tmp,
            [&](void* dst, const uint8_t* src, size_t nb, bool is_d2d) {
                std::memcpy(dst, src, nb);
                if (is_d2d) ++primary_d2d;
                else ++primary_h2d;
            },
            [](const void* g, void* p, int n_in, int n_out) {
                (void) lora_pack_q8_0_gguf_to_planes(g, p, n_in, n_out);
            },
            [&](void* dst, const uint8_t* src, size_t nb) {
                std::memcpy(dst, src, nb);
                ++packed_uploads;
            });
        CHECK(did_pack == (sv.packed_dev_ptr != nullptr), "packed repack matches packed_dev_ptr presence");
    }
    CHECK(primary_h2d == 3 && primary_d2d == 0 && packed_uploads == 1, "H2D swap counts exact");
    CHECK(dev0 == base0, "vision scale=0.0 restores exact GGUF base0");
    CHECK(dev1 == base1, "vision scale=0.0 restores exact GGUF base1");
    CHECK(dev2 == base2, "vision scale=0.0 restores exact BF16 base2");
    verify_planar_matches_gguf(base0, pack0, 64, 16, "vision scale=0.0 packed0 matches base0 planar");
    CHECK(pack0 == expected_base0_planar, "pack0 exact match with base0 planar");

    // 2. Return to text default scale=0.5 via D2D primary slab + host-slab packed repack
    primary_h2d = primary_d2d = packed_uploads = 0;
    for (const auto& sv : slots) {
        (void) lora_apply_dual_swap_slot(
            sv, h_merged.data(), h_merged.data(), packed_tmp,
            [&](void* dst, const uint8_t* src, size_t nb, bool is_d2d) {
                std::memcpy(dst, src, nb);
                if (is_d2d) ++primary_d2d;
                else ++primary_h2d;
            },
            [](const void* g, void* p, int n_in, int n_out) {
                (void) lora_pack_q8_0_gguf_to_planes(g, p, n_in, n_out);
            },
            [&](void* dst, const uint8_t* src, size_t nb) {
                std::memcpy(dst, src, nb);
                ++packed_uploads;
            });
    }
    CHECK(primary_d2d == 3 && primary_h2d == 0 && packed_uploads == 1, "D2D + packed repack counts exact");
    CHECK(dev0 == merged0 && dev1 == merged1 && dev2 == merged2, "default scale restores exact merged slabs");
    verify_planar_matches_gguf(merged0, pack0, 64, 16, "default scale packed0 matches merged0 planar");
    CHECK(pack0 == expected_merged0_planar, "pack0 exact match with merged0 planar");

    // 3. Malformed nbytes mismatch must NOT touch packed_dev_ptr or cause OOB under ASan
    std::vector<uint8_t> guard_pack(pack0.size(), 0xEEu);
    LoraDualSwapSlotView bad_slot{dev0.data(), guard_pack.data(), off0, base0.size(), 64, 8 /*mismatch*/, true};
    const bool bad_pack = lora_apply_dual_swap_slot(
        bad_slot, nullptr, h_base.data(), packed_tmp,
        [](void* dst, const uint8_t* src, size_t nb, bool) { std::memcpy(dst, src, nb); },
        [](const void* g, void* p, int n_in, int n_out) { (void) lora_pack_q8_0_gguf_to_planes(g, p, n_in, n_out); },
        [](void* dst, const uint8_t* src, size_t nb) { std::memcpy(dst, src, nb); });
    CHECK(!bad_pack, "mismatched shape/nbytes skips packed repack safely");
    CHECK(guard_pack == std::vector<uint8_t>(pack0.size(), 0xEEu), "guard_pack untouched on mismatch");
}

void test_lazy_gpu_allocation_policy() {
    using namespace strata::agx;

    // 1. Daily prod: static_merge_active=true, exact_base=false, online_only=0 -> defer ALL GPU pairs & scratch
    const auto p_prod = lora_stage_eager_gpu_policy(/*static_merge=*/true, /*exact_base=*/false, /*online=*/0);
    CHECK(!p_prod.upload_pairs_eagerly && !p_prod.alloc_scratch_eagerly,
          "static merge with online_only=0 defers (d_a,d_b_unit) and d_mid_scratch");

    // 2. Default scale and vision scale=0.0 never trigger lazy GPU allocation
    CHECK(!lora_scale_requires_lazy_gpu_alloc(0.5f, 0.5f, true, false),
          "default req_scale=0.5 needs 0 lazy GPU alloc");
    CHECK(!lora_scale_requires_lazy_gpu_alloc(0.0f, 0.5f, true, false),
          "vision req_scale=0.0 needs 0 lazy GPU alloc");

    // 3. Custom non-default non-zero scales DO trigger lazy GPU allocation
    CHECK(lora_scale_requires_lazy_gpu_alloc(0.25f, 0.5f, true, false),
          "custom req_scale=0.25 triggers lazy GPU alloc");
    CHECK(lora_scale_requires_lazy_gpu_alloc(1.0f, 0.5f, true, false),
          "custom req_scale=1.0 triggers lazy GPU alloc");
    CHECK(lora_scale_requires_lazy_gpu_alloc(-0.25f, 0.5f, true, false),
          "negative req_scale triggers lazy GPU alloc");

    // 4. STRATA_LORA_EXACT_BASE=1 -> eager GPU allocation at boot
    const auto p_exact = lora_stage_eager_gpu_policy(/*static_merge=*/false, /*exact_base=*/true, 0);
    CHECK(p_exact.upload_pairs_eagerly && p_exact.alloc_scratch_eagerly,
          "STRATA_LORA_EXACT_BASE=1 allocates eagerly");
    CHECK(lora_scale_requires_lazy_gpu_alloc(0.5f, 0.5f, false, true),
          "exact_base mode always requires GPU delta buffers");

    // 5. online_only > 0 fallback -> eager scratch allocation at boot
    const auto p_online = lora_stage_eager_gpu_policy(/*static_merge=*/true, /*exact_base=*/false, /*online=*/3);
    CHECK(p_online.upload_pairs_eagerly && p_online.alloc_scratch_eagerly,
          "online_only > 0 allocates GPU delta buffers eagerly");
}

}  // namespace

int main() {
    test_q8_packed_copy_eligibility();
    test_l2_hot_arena_narrow_exclusion_and_dense_arena();
    test_weight_swap_slot_dual_swap_on_scale_zero();
    test_lazy_gpu_allocation_policy();

    if (g_fail != 0) {
        std::fprintf(stderr, "agx_lora_static_merge_test: FAILED (%d failures)\n", g_fail);
        return 1;
    }
    std::printf("agx_lora_static_merge_test: ALL PASS\n");
    return 0;
}
