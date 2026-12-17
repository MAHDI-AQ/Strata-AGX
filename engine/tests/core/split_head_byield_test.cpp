// engine/tests/core/split_head_byield_test.cpp
// Unit + CUDA2 verification test for:
//   1. STRATA_QWEN4_SPLIT_HEAD_GPU0=1 peer device routing (GPU0 vs GPU2)
//   2. STRATA_ADAPTIVE_BYIELD=1 depth-adaptive chunk thresholds (<=128K->2048, 128K..256K->1024, >256K->512)
//   3. STRATA_MAIN_SS_AUTO_RELEASE / idle main_ss SharedKvArena release on non-blocking CUDA stream
#include "strata/core/q4_opt.hpp"
#include "strata/core/shared_kv_pool.hpp"
#include "strata/prefill/prefill.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

namespace {

int g_checks = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

void cuda_check(cudaError_t e, const char* msg) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA FAIL (%s): %s\n", msg, cudaGetErrorString(e));
        std::exit(1);
    }
}

void set_env_var(const char* name, const char* val) {
#ifdef _WIN32
    _putenv_s(name, val ? val : "");
#else
    if (val != nullptr) setenv(name, val, 1);
    else unsetenv(name);
#endif
}

#ifdef STRATA_Q4_OPT

void test_split_head_gpu0() {
    using namespace strata::core;
    set_env_var("STRATA_QWEN4_SPLIT_HEAD_GPU0", nullptr);
    check(!qwen4_split_head_gpu0_enabled(), "SPLIT_HEAD_GPU0 defaults to 0");
    set_env_var("STRATA_QWEN4_SPLIT_HEAD_GPU0", "0");
    check(!qwen4_split_head_gpu0_enabled(), "SPLIT_HEAD_GPU0=0 stays off");
    set_env_var("STRATA_QWEN4_SPLIT_HEAD_GPU0", "1");
    check(qwen4_split_head_gpu0_enabled(), "SPLIT_HEAD_GPU0=1 enables");
    set_env_var("STRATA_QWEN4_SPLIT_HEAD_GPU0", nullptr);

    // 4x RTX 4090 (--split-device 3,2,1): primary=0, prev_stage=2 (GPU2), last_stage=1 (GPU1)
    check(qwen4_resolve_split_head_peer_dev(true, true, false, 0, 2, 1) == 2,
          "SPLIT_HEAD_GPU0=0 keeps preceding stage GPU2");
    check(qwen4_resolve_split_head_peer_dev(true, true, true, 0, 2, 1) == 0,
          "SPLIT_HEAD_GPU0=1 routes peer head to GPU0 (+199 MiB on GPU2)");
    check(qwen4_resolve_split_head_peer_dev(false, true, true, 0, 2, 1) == -1,
          "non-last stage never splits head");
    check(qwen4_resolve_split_head_peer_dev(true, false, true, 0, 2, 1) == -1,
          "SPLIT_HEAD_HOST=0 disables peer split even if SPLIT_HEAD_GPU0=1");
    check(qwen4_resolve_split_head_peer_dev(true, true, true, 1, 2, 1) == 2,
          "primary == last_stage falls back safely to prev_stage");
}

void test_depth_adaptive_byield_and_main_ss_logic() {
    using namespace strata::core;
    using strata::prefill::Prefill;

    set_env_var("STRATA_ADAPTIVE_BYIELD", nullptr);
    set_env_var("STRATA_MAIN_SS_AUTO_RELEASE", nullptr);
    check(!qwen4_depth_adaptive_byield_enabled(), "STRATA_ADAPTIVE_BYIELD defaults to 0");
    check(!Prefill::depth_adaptive_byield_env(), "Prefill::depth_adaptive_byield_env defaults to 0");
    check(!qwen4_main_ss_auto_release_enabled(), "main_ss auto-release defaults to 0");

    set_env_var("STRATA_ADAPTIVE_BYIELD", "1");
    check(qwen4_depth_adaptive_byield_enabled(), "STRATA_ADAPTIVE_BYIELD=1 enables");
    check(Prefill::depth_adaptive_byield_env(), "Prefill::depth_adaptive_byield_env reflects =1");
    check(qwen4_main_ss_auto_release_enabled(), "STRATA_ADAPTIVE_BYIELD=1 enables main_ss auto-release");

    // Falsifier toggle: explicit STRATA_MAIN_SS_AUTO_RELEASE=0 overrides
    set_env_var("STRATA_MAIN_SS_AUTO_RELEASE", "0");
    check(!qwen4_main_ss_auto_release_enabled(), "STRATA_MAIN_SS_AUTO_RELEASE=0 overrides ADAPTIVE_BYIELD=1");
    set_env_var("STRATA_ADAPTIVE_BYIELD", "0");
    set_env_var("STRATA_MAIN_SS_AUTO_RELEASE", "1");
    check(qwen4_main_ss_auto_release_enabled(), "STRATA_MAIN_SS_AUTO_RELEASE=1 works standalone");
    set_env_var("STRATA_ADAPTIVE_BYIELD", nullptr);
    set_env_var("STRATA_MAIN_SS_AUTO_RELEASE", nullptr);

    // Exact depth-adaptive thresholds: <=128K -> 2048, 128K..256K -> 1024, >256K -> 512
    check(qwen4_depth_adaptive_byield_chunk(0) == 2048, "depth 0 -> 2048");
    check(qwen4_depth_adaptive_byield_chunk(65536) == 2048, "depth 64K -> 2048");
    check(qwen4_depth_adaptive_byield_chunk(131072) == 2048, "depth 128K exact -> 2048");
    check(qwen4_depth_adaptive_byield_chunk(131073) == 1024, "depth 128K+1 -> 1024");
    check(qwen4_depth_adaptive_byield_chunk(196608) == 1024, "depth 192K -> 1024");
    check(qwen4_depth_adaptive_byield_chunk(262144) == 1024, "depth 256K exact -> 1024");
    check(qwen4_depth_adaptive_byield_chunk(262145) == 512, "depth 256K+1 -> 512");
    check(qwen4_depth_adaptive_byield_chunk(393216) == 512, "depth 384K -> 512");
    check(qwen4_depth_adaptive_byield_chunk(524288) == 512, "depth 512K -> 512");

    // Prefill::resolve_depth_adaptive_chunk: 0% tax on solo, dynamic step-down under active decoders
    check(Prefill::resolve_depth_adaptive_chunk(400000, 16384, 4096, 0, false, false, 0, 0) == 4096,
          "solo prefill (0 decoders, no yield) keeps full base_C=4096");
    check(Prefill::resolve_depth_adaptive_chunk(65536, 16384, 4096, 15, false, false, 0, 0) == 2048,
          "15 decoders @ 64K -> 2048");
    check(Prefill::resolve_depth_adaptive_chunk(131072, 16384, 4096, 15, false, false, 0, 0) == 2048,
          "15 decoders @ 128K -> 2048");
    check(Prefill::resolve_depth_adaptive_chunk(131073, 16384, 4096, 15, false, false, 0, 0) == 1024,
          "15 decoders @ 128K+1 -> 1024");
    check(Prefill::resolve_depth_adaptive_chunk(262145, 16384, 4096, 15, false, false, 0, 0) == 512,
          "15 decoders @ >256K -> 512");
    check(Prefill::resolve_depth_adaptive_chunk(400000, 16384, 4096, 0, true, false, 0, 0) == 512,
          "want_yield @ 400K -> 512");
    // fused_bufs safety guard preserves stream_all_min / tail_room invariants across the full remainder walk
    check(Prefill::resolve_depth_adaptive_chunk(300000, 640, 4096, 15, false, true, 1024, 256) == 4096,
          "fused_bufs guard refuses unsafe sub-min step");
    check(Prefill::resolve_depth_adaptive_chunk(300000, 4096, 4096, 15, false, true, 1024, 256) == 4096,
          "fused_bufs guard refuses eff=512 when stream_all_min=1024 and tail_room=256");
    check(Prefill::resolve_depth_adaptive_chunk(300000, 4096, 4096, 15, false, true, 1024, 512) == 512,
          "fused_bufs guard allows eff=512 when tail_room >= 512");
    check(Prefill::resolve_depth_adaptive_chunk(131072, 2560, 4096, 15, false, true, 1024, 256) == 4096,
          "fused_bufs tail walk rejects cur_pos=131072 rem=2560 eff=2048 leaving 512 tail (>256, <1024)");
    check(Prefill::resolve_depth_adaptive_chunk(131072, 6656, 4096, 15, false, true, 1024, 256) == 4096,
          "fused_bufs tail walk rejects multi-step rem=6656 leaving 512 tail");
    check(Prefill::resolve_depth_adaptive_chunk(131072, 2304, 4096, 15, false, true, 1024, 256) == 2048,
          "fused_bufs tail walk allows rem=2304 (2048 + 256 <= tail_room)");
    check(Prefill::resolve_depth_adaptive_chunk(131072, 2200, 4096, 15, false, true, 1024, 256) == 2048,
          "fused_bufs tail walk allows rem=2200 (tail 152 merges into 2200 >= stream_all_min)");
    check(Prefill::resolve_depth_adaptive_chunk(131072, 4096, 4096, 15, false, true, 1024, 256) == 2048,
          "fused_bufs tail walk allows exact multiple rem=4096 -> 2048");
    check(Prefill::resolve_depth_adaptive_chunk(261632, 5320, 4096, 15, false, true, 1024, 0) == 4096,
          "fused_bufs tail walk rejects cross-256K threshold trap leaving 200-tok tail");
    check(Prefill::resolve_depth_adaptive_chunk(131072, 6344, 4096, 15, false, true, 1024, 0) == 4096,
          "fused_bufs tail walk rejects mid-run 1->0 base_C drop trap leaving 200-tok tail");

    // main_ss idle auto-release safety predicate
    check(qwen4_main_ss_can_auto_release(true, 1024, false, false, false, false, false, true, true),
          "idle main_ss handed to batch slot is auto-released");
    check(qwen4_main_ss_can_auto_release(true, 1024, false, false, false, false, false, false, false),
          "idle invalidated main_ss (!live_ok) is auto-released");
    check(!qwen4_main_ss_can_auto_release(false, 1024, false, false, false, false, false, true, true),
          "disabled flag never auto-releases main_ss");
    check(!qwen4_main_ss_can_auto_release(true, 0, false, false, false, false, false, true, true),
          "0 active pages is a no-op");
    check(!qwen4_main_ss_can_auto_release(true, 1024, true, false, false, false, false, true, true),
          "main_ss_in_use blocks auto-release");
    check(!qwen4_main_ss_can_auto_release(true, 1024, false, true, false, false, false, true, true),
          "in_prompt_read blocks auto-release");
    check(!qwen4_main_ss_can_auto_release(true, 1024, false, false, true, false, false, true, true),
          "in_conc_prompt_read blocks auto-release");
    check(!qwen4_main_ss_can_auto_release(true, 1024, false, false, false, true, false, true, true),
          "main_ss_copy_inflight blocks auto-release");
    check(!qwen4_main_ss_can_auto_release(true, 1024, false, false, false, false, true, true, true),
          "async_base_busy blocks auto-release");
    check(!qwen4_main_ss_can_auto_release(true, 1024, false, false, false, false, false, false, true),
          "solo cached main_ss (!handed_to_slot && live_ok) is preserved for turn-2");
}

void test_ple_lookahead_t_stability() {
    using strata::prefill::Prefill;

    // Simulate Prefill::run_impl chunk progression with live 1->0 and 0->1 active-decoder transitions
    // occurring strictly between ple_gather(c1, T1) and the next iteration's step_T / ple_land(c1, T).
    const int64_t pos0 = 300000;  // >256K: active_dec > 0 -> 512, active_dec == 0 -> 4096
    const int64_t n = 10240;
    const int64_t base_C = 4096;
    const std::vector<int64_t> no_roots;

    int live_dec = 1;
    int live_eval_calls = 0;
    auto run_chunk_len = [&](int64_t off) -> int64_t {
        ++live_eval_calls;
        const int64_t step_C = Prefill::resolve_depth_adaptive_chunk(
            pos0 + off, n - off, base_C, live_dec, false, false, 0, 0);
        return Prefill::resolve_run_chunk_len(
            pos0, off, n, step_C, base_C, /*is_first=*/true, /*adaptive_micro=*/step_C < base_C,
            /*merkle_active=*/false, 0, no_roots, /*fused_bufs=*/false, 0, 0);
    };

    int64_t ple_prefetched_T = 0;
    int64_t gathered_c = -1;
    int64_t gathered_T = -1;
    int chunks = 0;
    int64_t total_consumed = 0;

    for (int64_t c0 = 0, step_T = 0; c0 < n; c0 += step_T) {
        const int prev_evals = live_eval_calls;
        const bool had_prefetch = ple_prefetched_T > 0;
        step_T = Prefill::consume_or_resolve_run_chunk_len(ple_prefetched_T, [&] { return run_chunk_len(c0); });
        check(ple_prefetched_T == 0, "ple_prefetched_T resets to 0 immediately upon consumption");
        if (had_prefetch) {
            check(live_eval_calls == prev_evals, "committed PLE lookahead T bypasses live re-evaluation");
            check(c0 == gathered_c && step_T == gathered_T,
                  "ple_land T strictly matches ple_gather T1 across 1<->0 decoder transitions");
        } else {
            // Chunk 0 gathers synchronously for (c0, step_T)
            gathered_c = c0;
            gathered_T = step_T;
        }
        // Verify expected sizes across transitions:
        // chunk 0: live_dec=1 -> 512; lookahead chunk 1 with live_dec=1 -> 512, then live_dec flips 1->0 before chunk 1 lands!
        // chunk 1: MUST consume committed 512 (not 4096!); lookahead chunk 2 with live_dec=0 -> 4096, then live_dec flips 0->1!
        // chunk 2: MUST consume committed 4096 (not 512!); lookahead chunk 3 with live_dec=1 -> 512!
        if (chunks == 0) check(step_T == 512, "chunk 0 starts at 512 under active decoder");
        if (chunks == 1) check(step_T == 512, "chunk 1 keeps prefetched 512 even after 1->0 transition");
        if (chunks == 2) check(step_T == 4096, "chunk 2 keeps prefetched 4096 even after 0->1 transition");
        if (chunks == 3) check(step_T == 512, "chunk 3 adopts new 512 lookahead after 0->1 transition");

        total_consumed += step_T;
        if (c0 + step_T < n) {
            const int64_t c1 = c0 + step_T;
            const int64_t T1 = run_chunk_len(c1);
            ple_prefetched_T = T1;
            gathered_c = c1;
            gathered_T = T1;
            // Flip live decoder count AFTER lookahead launch and BEFORE next iteration's step_T:
            if (chunks == 0) live_dec = 0;       // 1 -> 0 transition mid-flight
            else if (chunks == 1) live_dec = 1;  // 0 -> 1 transition mid-flight
            else if (chunks == 3) live_dec = 0;  // 1 -> 0 transition again
        }
        ++chunks;
    }
    check(total_consumed == n, "PLE lookahead simulation covers all tokens cleanly");
    check(ple_prefetched_T == 0, "ple_prefetched_T is 0 at end of run");
}

void test_main_ss_auto_release_shared_kv_gpu() {
    using namespace strata::core;

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::fprintf(stderr, "SKIP GPU SharedKvArena main_ss check: no CUDA device\n");
        return;
    }

    cudaStream_t nonblock_cs = nullptr;
    cuda_check(cudaStreamCreateWithFlags(&nonblock_cs, cudaStreamNonBlocking), "create nonblock stream");

    ModelGeometry g{};
    g.n_layers = 4;
    g.n_head_kv = 2;
    g.head_dim = 256;
    g.idx_key_dim = 128;

    std::string err;
    auto arena = shared_kv_create_arena(g, /*n_qsa_layers=*/1, /*qsa_ord0=*/0, /*total_cells=*/128,
                                        strata::kernels::kKvQ4, /*kv_rot=*/false,
                                        /*idx_pooled_fp16=*/false, /*device=*/0, err);
    check(arena != nullptr, "create SharedKvArena on GPU");
    const int64_t total_pages = arena->total_pages;
    check(total_pages == 32 && arena->free_pages() == 32, "arena starts with 32 free pages");

    int32_t* dev_main_pt = nullptr;
    int32_t* dev_slot_pt = nullptr;
    cuda_check(cudaMalloc(&dev_main_pt, 16 * sizeof(int32_t)), "alloc main_ss dev_page_table");
    cuda_check(cudaMalloc(&dev_slot_pt, 16 * sizeof(int32_t)), "alloc slot dev_page_table");
    auto main_b = shared_kv_create_binding(arena, dev_main_pt, /*max_pages=*/16, err);
    auto slot_b = shared_kv_create_binding(arena, dev_slot_pt, /*max_pages=*/16, err);
    check(main_b != nullptr && slot_b != nullptr, "create main_ss and batch slot bindings");

    // 1. CoW handoff (STRATA_PREFIX_COW=1 path): main_ss allocates 12 pages -> share_prefix -> release main_ss
    check(shared_kv_prepare_write(*main_b, 0, 48, (void*) nonblock_cs, err), "main_ss prefill 48 tokens (12 pages)");
    check(main_b->active_pages == 12 && arena->free_pages() == 20, "12 pages allocated to main_ss");
    check(shared_kv_share_prefix(*main_b, *slot_b, 48, (void*) nonblock_cs, err), "CoW share_prefix main -> slot");
    check(slot_b->active_pages == 12 && arena->free_pages() == 20, "CoW share uses 0 extra pages (refcount=2)");

    // Release idle main_ss on non-blocking stream + immediate stream sync (matching maybe_auto_release_idle_main_ss):
    // slot retains exclusive ownership (refcount 2 -> 1) and dev_page_table is cleanly cleared before cross-stream reuse!
    shared_kv_release_from(*main_b, 0, (void*) nonblock_cs);
    cuda_check(cudaStreamSynchronize(nonblock_cs), "sync nonblock stream after main_ss release");
    check(main_b->active_pages == 0 && slot_b->active_pages == 12 && arena->free_pages() == 20,
          "main_ss auto-release drops refcount 2->1 while slot keeps all 12 pages");
    {
        int32_t host_verify[12] = {};
        cuda_check(cudaMemcpy(host_verify, dev_main_pt, sizeof(host_verify), cudaMemcpyDeviceToHost),
                   "read back cleared dev_main_pt");
        for (int i = 0; i < 12; ++i) {
            check(host_verify[i] == -1, "synced release leaves dev_main_pt entries cleared to -1");
        }
        cudaStream_t other_cs = nullptr;
        cuda_check(cudaStreamCreateWithFlags(&other_cs, cudaStreamNonBlocking), "create second nonblock stream");
        check(shared_kv_prepare_write(*main_b, 0, 16, (void*) other_cs, err),
              "cross-stream reuse of main_ss after synced release");
        cuda_check(cudaStreamSynchronize(other_cs), "sync second stream");
        cuda_check(cudaMemcpy(host_verify, dev_main_pt, 4 * sizeof(int32_t), cudaMemcpyDeviceToHost),
                   "read back reused dev_main_pt");
        for (int i = 0; i < 4; ++i) {
            check(host_verify[i] >= 0 && host_verify[i] == main_b->host_page_table[i],
                  "cross-stream dev_main_pt matches host_page_table with zero clobber");
        }
        shared_kv_release_from(*main_b, 0, (void*) other_cs);
        cuda_check(cudaStreamSynchronize(other_cs), "sync second stream release");
        cuda_check(cudaStreamDestroy(other_cs), "destroy second nonblock stream");
    }
    // Now writing to slot's last page (pos 47) requires ZERO CoW duplication (exclusive refcount=1)!
    check(shared_kv_prepare_write(*slot_b, 47, 1, (void*) nonblock_cs, err), "slot exclusive write without CoW copy");
    check(arena->free_pages() == 20, "slot write after main_ss release costs 0 extra CoW pages");
    // Releasing slot now frees all 12 pages immediately!
    shared_kv_release_from(*slot_b, 0, (void*) nonblock_cs);
    check(arena->free_pages() == total_pages, "slot release frees all 12 pages (zero leaked main_ss refs)");

    // 2. Clone handoff (PREFIX_COW=0 path): main_ss + slot hold 24 pages -> release main_ss reclaims 12 immediately!
    check(shared_kv_prepare_write(*main_b, 0, 48, (void*) nonblock_cs, err), "main_ss prefill 48 tokens (clone path)");
    check(shared_kv_clone_prefix(*main_b, *slot_b, 48, (void*) nonblock_cs, err), "clone_prefix main -> slot");
    check(arena->free_pages() == total_pages - 24, "clone holds 24 pages before main_ss auto-release");
    shared_kv_release_from(*main_b, 0, (void*) nonblock_cs);
    check(main_b->active_pages == 0 && slot_b->active_pages == 12 && arena->free_pages() == total_pages - 12,
          "main_ss auto-release immediately frees 12 duplicate pages on clone path");
    shared_kv_release_from(*slot_b, 0, (void*) nonblock_cs);
    check(arena->free_pages() == total_pages, "arena fully reclaimed");

    cuda_check(cudaStreamSynchronize(nonblock_cs), "sync nonblock stream");
    main_b.reset();
    slot_b.reset();
    arena.reset();
    cuda_check(cudaFree(dev_main_pt), "free main_ss dev_page_table");
    cuda_check(cudaFree(dev_slot_pt), "free slot dev_page_table");
    cuda_check(cudaStreamDestroy(nonblock_cs), "destroy nonblock stream");
}

#endif  // STRATA_Q4_OPT

}  // namespace

int main() {
#ifdef STRATA_Q4_OPT
    test_split_head_gpu0();
    test_depth_adaptive_byield_and_main_ss_logic();
    test_ple_lookahead_t_stability();
    test_main_ss_auto_release_shared_kv_gpu();
    std::printf("PASS: split_head_byield_test (%d checks passed)\n", g_checks);
#else
    std::printf("SKIP: split_head_byield_test (STRATA_Q4_OPT not defined)\n");
#endif
    return 0;
}
