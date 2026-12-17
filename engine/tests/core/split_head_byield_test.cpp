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
    // fused_bufs safety guard preserves stream_all_min / tail_room invariants
    check(Prefill::resolve_depth_adaptive_chunk(300000, 640, 4096, 15, false, true, 1024, 256) == 4096,
          "fused_bufs guard refuses unsafe sub-min step");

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

    // Release idle main_ss on non-blocking stream: slot retains exclusive ownership (refcount 2 -> 1)!
    shared_kv_release_from(*main_b, 0, (void*) nonblock_cs);
    check(main_b->active_pages == 0 && slot_b->active_pages == 12 && arena->free_pages() == 20,
          "main_ss auto-release drops refcount 2->1 while slot keeps all 12 pages");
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
    test_main_ss_auto_release_shared_kv_gpu();
    std::printf("PASS: split_head_byield_test (%d checks passed)\n", g_checks);
#else
    std::printf("SKIP: split_head_byield_test (STRATA_Q4_OPT not defined)\n");
#endif
    return 0;
}
