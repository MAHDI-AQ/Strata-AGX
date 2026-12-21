// src/core/shared_kv_pool.cpp - Opt-in Shared Paged KV Pool, Co-Paged idx_pooled, CoW, and Tier-0 H_k Index.
#include "strata/core/shared_kv_pool.hpp"

#include "strata/core/device.hpp"
#include "strata/core/layer.hpp"
#ifdef STRATA_Q4_OPT
#include "strata/core/on_device.hpp"
#include "strata/core/q4_opt.hpp"
#include "strata/kernels/batch_meta.hpp"
#include "strata/kernels/verify_kernels.hpp"
#endif
#include "strata/core/session.hpp"
#include "strata/kernels/kv_q4.hpp"
#include "strata/kernels/kv_q8.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#ifdef STRATA_Q4_OPT
#include <atomic>
#if defined(__linux__) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
#include <dlfcn.h>
#endif
#endif
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::core {
namespace {

uint64_t align256(uint64_t n) { return (n + 255ull) & ~255ull; }

struct ScopedDevice {
#ifdef STRATA_Q4_OPT
    OnDevice on;
    explicit ScopedDevice(int dev) : on(dev) {}
#else
    int prev = 0;
    bool switched = false;
    explicit ScopedDevice(int dev) {
        if (cudaGetDevice(&prev) == cudaSuccess && prev != dev) {
            if (cudaSetDevice(dev) == cudaSuccess) switched = true;
        }
    }
    ~ScopedDevice() {
        if (switched) (void) cudaSetDevice(prev);
    }
#endif
};

bool env_flag_set(const char* name, bool& val) {
    const char* e = std::getenv(name);
    if (e == nullptr || e[0] == '\0') return false;
    val = (e[0] != '0');
    return true;
}

uint64_t gdn_state_bytes_for_stage(const SessionState& s, const ModelGeometry& g) {
    const uint64_t floats_per_layer =
        (uint64_t) g.ssm_state_size * (uint64_t) g.ssm_v_heads * (uint64_t) g.ssm_state_size +
        (uint64_t) g.ssm_conv_channels * (uint64_t) (g.ssm_d_conv - 1);
    return (uint64_t) s.gdn_alloc * floats_per_layer * sizeof(float);
}

uint64_t ple_hist_bytes_for_stage() {
    return (uint64_t) strata::kernels::NG_HIST * (uint64_t) strata::kernels::NG_HC_DIM * sizeof(float);
}

#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
uint64_t align4096(uint64_t n) { return (n + 4095ull) & ~4095ull; }

bool ensure_shared_kv_arena_planes(SharedKvArena& a, cudaStream_t cs, std::string& err) {
    std::lock_guard<std::mutex> lk(a.mu);
    if (a.dev_plane_bases != nullptr && a.dev_plane_pbytes != nullptr) return true;
    std::vector<uint64_t> bases;
    std::vector<uint32_t> pbytes;
    bases.reserve((size_t) a.n_qsa_layers * 5u);
    pbytes.reserve((size_t) a.n_qsa_layers * 5u);
    for (int64_t l = 0; l < a.n_qsa_layers; ++l) {
        for (int arr = 0; arr < 5; ++arr) {
            const size_t pb = a.array_page_bytes[arr];
            if (pb == 0 || pb > UINT32_MAX) continue;
            void* base = a.layer_array_ptr(l, arr);
            if (base == nullptr) continue;
            bases.push_back(reinterpret_cast<uint64_t>(base));
            pbytes.push_back(static_cast<uint32_t>(pb));
        }
    }
    if (bases.empty()) {
        a.n_active_planes = 0;
        return true;
    }
    const ScopedDevice on(a.device);
    const size_t b_bytes = bases.size() * sizeof(uint64_t);
    const size_t p_bytes = pbytes.size() * sizeof(uint32_t);
    uint64_t* db = nullptr;
    uint32_t* dp = nullptr;
    if (cudaMalloc(reinterpret_cast<void**>(&db), b_bytes) != cudaSuccess ||
        cudaMalloc(reinterpret_cast<void**>(&dp), p_bytes) != cudaSuccess) {
        if (db) (void) cudaFree(db);
        if (dp) (void) cudaFree(dp);
        (void) cudaGetLastError();
        err = "shared_kv_pool: arena plane table cudaMalloc failed";
        return false;
    }
    const cudaError_t e1 = cudaMemcpyAsync(db, bases.data(), b_bytes, cudaMemcpyHostToDevice, cs);
    const cudaError_t e2 = (e1 == cudaSuccess)
        ? cudaMemcpyAsync(dp, pbytes.data(), p_bytes, cudaMemcpyHostToDevice, cs)
        : e1;
    const cudaError_t e3 = (e2 == cudaSuccess) ? cudaStreamSynchronize(cs) : e2;
    if (e3 != cudaSuccess) {
        (void) cudaFree(db);
        (void) cudaFree(dp);
        err = std::string("shared_kv_pool: arena plane table upload failed: ") + cudaGetErrorString(e3);
        return false;
    }
    a.dev_plane_bases = db;
    a.dev_plane_pbytes = dp;
    a.n_active_planes = static_cast<uint32_t>(bases.size());
    return true;
}

struct SharedKvBulkD2dPtx {
    using CuResult = int;
    using CuModule = void*;
    using CuFunction = void*;
    using CuStream = void*;
    using CuModuleLoadDataFn = CuResult (*)(CuModule*, const void*);
    using CuModuleGetFunctionFn = CuResult (*)(CuFunction*, CuModule, const char*);
    using CuLaunchKernelFn = CuResult (*)(CuFunction, unsigned int, unsigned int, unsigned int,
                                          unsigned int, unsigned int, unsigned int, unsigned int,
                                          CuStream, void**, void**);

    struct PerDev {
        std::mutex mu;
        bool attempted = false;
        bool ready = false;
        CuModule mod = nullptr;
        CuFunction fn_single = nullptr;
        CuFunction fn_pairs = nullptr;
    };

    static PerDev& per_dev(int dev) {
        static PerDev arr[16];
        return arr[(dev >= 0 && dev < 16) ? dev : 0];
    }

    static bool resolve_driver_fns(CuModuleLoadDataFn& load_fn,
                                   CuModuleGetFunctionFn& get_fn,
                                   CuLaunchKernelFn& launch_fn) {
#if defined(__linux__)
        static std::once_flag once;
        static CuModuleLoadDataFn s_load = nullptr;
        static CuModuleGetFunctionFn s_get = nullptr;
        static CuLaunchKernelFn s_launch = nullptr;
        std::call_once(once, [] {
            void* lib = ::dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
            if (!lib) lib = ::dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
            if (!lib) return;
            s_load = reinterpret_cast<CuModuleLoadDataFn>(::dlsym(lib, "cuModuleLoadData"));
            s_get = reinterpret_cast<CuModuleGetFunctionFn>(::dlsym(lib, "cuModuleGetFunction"));
            s_launch = reinterpret_cast<CuLaunchKernelFn>(::dlsym(lib, "cuLaunchKernel"));
        });
        load_fn = s_load;
        get_fn = s_get;
        launch_fn = s_launch;
        return load_fn && get_fn && launch_fn;
#else
        (void) load_fn; (void) get_fn; (void) launch_fn;
        return false;
#endif
    }

    static bool ensure_kernels(int dev, CuFunction& fn_single, CuFunction& fn_pairs, CuLaunchKernelFn& launch_fn) {
        CuModuleLoadDataFn load_fn = nullptr;
        CuModuleGetFunctionFn get_fn = nullptr;
        if (!resolve_driver_fns(load_fn, get_fn, launch_fn)) return false;
        PerDev& d = per_dev(dev);
        std::lock_guard<std::mutex> lk(d.mu);
        if (d.attempted) {
            fn_single = d.fn_single;
            fn_pairs = d.fn_pairs;
            return d.ready;
        }
        d.attempted = true;
        const ScopedDevice on(dev);
        if (cudaFree(nullptr) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        static const char kBulkD2dPtx[] =
            ".version 7.0\n"
            ".target sm_70\n"
            ".address_size 64\n"
            ".visible .entry strata_bulk_copy_single_page_d2d(\n"
            "    .param .u64 p_plane_bases,\n"
            "    .param .u64 p_plane_pbytes,\n"
            "    .param .u32 p_n_planes,\n"
            "    .param .s32 p_src_phys,\n"
            "    .param .s32 p_dst_phys\n"
            ") {\n"
            "    .reg .pred %p<7>;\n"
            "    .reg .s32 %s<2>;\n"
            "    .reg .u32 %r<12>;\n"
            "    .reg .u64 %rd<16>;\n"
            "    .reg .u32 %v<4>;\n"
            "    mov.u32 %r0, %ctaid.x;\n"
            "    ld.param.u32 %r1, [p_n_planes];\n"
            "    setp.ge.u32 %p0, %r0, %r1;\n"
            "    @%p0 bra S_DONE;\n"
            "    ld.param.s32 %s0, [p_src_phys];\n"
            "    ld.param.s32 %s1, [p_dst_phys];\n"
            "    setp.lt.s32 %p1, %s0, 0;\n"
            "    @%p1 bra S_DONE;\n"
            "    setp.lt.s32 %p1, %s1, 0;\n"
            "    @%p1 bra S_DONE;\n"
            "    setp.eq.s32 %p1, %s0, %s1;\n"
            "    @%p1 bra S_DONE;\n"
            "    ld.param.u64 %rd0, [p_plane_bases];\n"
            "    ld.param.u64 %rd1, [p_plane_pbytes];\n"
            "    cvt.u64.u32 %rd2, %r0;\n"
            "    shl.b64 %rd3, %rd2, 3;\n"
            "    add.u64 %rd4, %rd0, %rd3;\n"
            "    ld.global.u64 %rd5, [%rd4];\n"
            "    setp.eq.u64 %p1, %rd5, 0;\n"
            "    @%p1 bra S_DONE;\n"
            "    shl.b64 %rd3, %rd2, 2;\n"
            "    add.u64 %rd4, %rd1, %rd3;\n"
            "    ld.global.u32 %r3, [%rd4];\n"
            "    setp.eq.u32 %p1, %r3, 0;\n"
            "    @%p1 bra S_DONE;\n"
            "    cvt.u64.u32 %rd8, %r3;\n"
            "    cvt.u64.s32 %rd9, %s0;\n"
            "    mul.lo.u64 %rd10, %rd9, %rd8;\n"
            "    add.u64 %rd6, %rd5, %rd10;\n"
            "    cvt.u64.s32 %rd9, %s1;\n"
            "    mul.lo.u64 %rd11, %rd9, %rd8;\n"
            "    add.u64 %rd7, %rd5, %rd11;\n"
            "    and.b32 %r4, %r3, 15;\n"
            "    setp.ne.u32 %p2, %r4, 0;\n"
            "    @%p2 bra S_BYTE_INIT;\n"
            "    and.b64 %rd12, %rd6, 15;\n"
            "    setp.ne.u64 %p3, %rd12, 0;\n"
            "    @%p3 bra S_BYTE_INIT;\n"
            "    and.b64 %rd13, %rd7, 15;\n"
            "    setp.ne.u64 %p4, %rd13, 0;\n"
            "    @%p4 bra S_BYTE_INIT;\n"
            "    shr.u32 %r5, %r3, 4;\n"
            "    mov.u32 %r6, %tid.x;\n"
            "    mov.u32 %r7, %ntid.x;\n"
            "S_VEC16:\n"
            "    setp.ge.u32 %p5, %r6, %r5;\n"
            "    @%p5 bra S_DONE;\n"
            "    cvt.u64.u32 %rd12, %r6;\n"
            "    shl.b64 %rd13, %rd12, 4;\n"
            "    add.u64 %rd14, %rd6, %rd13;\n"
            "    add.u64 %rd15, %rd7, %rd13;\n"
            "    ld.global.v4.u32 {%v0, %v1, %v2, %v3}, [%rd14];\n"
            "    st.global.v4.u32 [%rd15], {%v0, %v1, %v2, %v3};\n"
            "    add.u32 %r6, %r6, %r7;\n"
            "    bra S_VEC16;\n"
            "S_BYTE_INIT:\n"
            "    mov.u32 %r6, %tid.x;\n"
            "    mov.u32 %r7, %ntid.x;\n"
            "S_BYTE:\n"
            "    setp.ge.u32 %p6, %r6, %r3;\n"
            "    @%p6 bra S_DONE;\n"
            "    cvt.u64.u32 %rd12, %r6;\n"
            "    add.u64 %rd14, %rd6, %rd12;\n"
            "    add.u64 %rd15, %rd7, %rd12;\n"
            "    ld.global.u8 %r8, [%rd14];\n"
            "    st.global.u8 [%rd15], %r8;\n"
            "    add.u32 %r6, %r6, %r7;\n"
            "    bra S_BYTE;\n"
            "S_DONE:\n"
            "    ret;\n"
            "}\n"
            ".visible .entry strata_bulk_copy_page_pairs_d2d(\n"
            "    .param .u64 p_plane_bases,\n"
            "    .param .u64 p_plane_pbytes,\n"
            "    .param .u64 p_src_pages,\n"
            "    .param .u64 p_dst_pages,\n"
            "    .param .u32 p_n_pairs,\n"
            "    .param .u32 p_n_planes\n"
            ") {\n"
            "    .reg .pred %p<7>;\n"
            "    .reg .s32 %s<2>;\n"
            "    .reg .u32 %r<12>;\n"
            "    .reg .u64 %rd<16>;\n"
            "    .reg .u32 %v<4>;\n"
            "    mov.u32 %r0, %ctaid.x;\n"
            "    mov.u32 %r1, %ctaid.y;\n"
            "    ld.param.u32 %r2, [p_n_pairs];\n"
            "    setp.ge.u32 %p0, %r0, %r2;\n"
            "    @%p0 bra P_DONE;\n"
            "    ld.param.u32 %r2, [p_n_planes];\n"
            "    setp.ge.u32 %p0, %r1, %r2;\n"
            "    @%p0 bra P_DONE;\n"
            "    ld.param.u64 %rd0, [p_src_pages];\n"
            "    ld.param.u64 %rd1, [p_dst_pages];\n"
            "    cvt.u64.u32 %rd2, %r0;\n"
            "    shl.b64 %rd3, %rd2, 2;\n"
            "    add.u64 %rd4, %rd0, %rd3;\n"
            "    ld.global.s32 %s0, [%rd4];\n"
            "    add.u64 %rd4, %rd1, %rd3;\n"
            "    ld.global.s32 %s1, [%rd4];\n"
            "    setp.lt.s32 %p1, %s0, 0;\n"
            "    @%p1 bra P_DONE;\n"
            "    setp.lt.s32 %p1, %s1, 0;\n"
            "    @%p1 bra P_DONE;\n"
            "    setp.eq.s32 %p1, %s0, %s1;\n"
            "    @%p1 bra P_DONE;\n"
            "    ld.param.u64 %rd0, [p_plane_bases];\n"
            "    ld.param.u64 %rd1, [p_plane_pbytes];\n"
            "    cvt.u64.u32 %rd2, %r1;\n"
            "    shl.b64 %rd3, %rd2, 3;\n"
            "    add.u64 %rd4, %rd0, %rd3;\n"
            "    ld.global.u64 %rd5, [%rd4];\n"
            "    setp.eq.u64 %p1, %rd5, 0;\n"
            "    @%p1 bra P_DONE;\n"
            "    shl.b64 %rd3, %rd2, 2;\n"
            "    add.u64 %rd4, %rd1, %rd3;\n"
            "    ld.global.u32 %r3, [%rd4];\n"
            "    setp.eq.u32 %p1, %r3, 0;\n"
            "    @%p1 bra P_DONE;\n"
            "    cvt.u64.u32 %rd8, %r3;\n"
            "    cvt.u64.s32 %rd9, %s0;\n"
            "    mul.lo.u64 %rd10, %rd9, %rd8;\n"
            "    add.u64 %rd6, %rd5, %rd10;\n"
            "    cvt.u64.s32 %rd9, %s1;\n"
            "    mul.lo.u64 %rd11, %rd9, %rd8;\n"
            "    add.u64 %rd7, %rd5, %rd11;\n"
            "    and.b32 %r4, %r3, 15;\n"
            "    setp.ne.u32 %p2, %r4, 0;\n"
            "    @%p2 bra P_BYTE_INIT;\n"
            "    and.b64 %rd12, %rd6, 15;\n"
            "    setp.ne.u64 %p3, %rd12, 0;\n"
            "    @%p3 bra P_BYTE_INIT;\n"
            "    and.b64 %rd13, %rd7, 15;\n"
            "    setp.ne.u64 %p4, %rd13, 0;\n"
            "    @%p4 bra P_BYTE_INIT;\n"
            "    shr.u32 %r5, %r3, 4;\n"
            "    mov.u32 %r6, %tid.x;\n"
            "    mov.u32 %r7, %ntid.x;\n"
            "P_VEC16:\n"
            "    setp.ge.u32 %p5, %r6, %r5;\n"
            "    @%p5 bra P_DONE;\n"
            "    cvt.u64.u32 %rd12, %r6;\n"
            "    shl.b64 %rd13, %rd12, 4;\n"
            "    add.u64 %rd14, %rd6, %rd13;\n"
            "    add.u64 %rd15, %rd7, %rd13;\n"
            "    ld.global.v4.u32 {%v0, %v1, %v2, %v3}, [%rd14];\n"
            "    st.global.v4.u32 [%rd15], {%v0, %v1, %v2, %v3};\n"
            "    add.u32 %r6, %r6, %r7;\n"
            "    bra P_VEC16;\n"
            "P_BYTE_INIT:\n"
            "    mov.u32 %r6, %tid.x;\n"
            "    mov.u32 %r7, %ntid.x;\n"
            "P_BYTE:\n"
            "    setp.ge.u32 %p6, %r6, %r3;\n"
            "    @%p6 bra P_DONE;\n"
            "    cvt.u64.u32 %rd12, %r6;\n"
            "    add.u64 %rd14, %rd6, %rd12;\n"
            "    add.u64 %rd15, %rd7, %rd12;\n"
            "    ld.global.u8 %r8, [%rd14];\n"
            "    st.global.u8 [%rd15], %r8;\n"
            "    add.u32 %r6, %r6, %r7;\n"
            "    bra P_BYTE;\n"
            "P_DONE:\n"
            "    ret;\n"
            "}\n";
        if (load_fn(&d.mod, kBulkD2dPtx) != 0 || d.mod == nullptr) {
            d.mod = nullptr;
            return false;
        }
        if (get_fn(&d.fn_single, d.mod, "strata_bulk_copy_single_page_d2d") != 0 || d.fn_single == nullptr ||
            get_fn(&d.fn_pairs, d.mod, "strata_bulk_copy_page_pairs_d2d") != 0 || d.fn_pairs == nullptr) {
            d.fn_single = nullptr;
            d.fn_pairs = nullptr;
            return false;
        }
        d.ready = true;
        fn_single = d.fn_single;
        fn_pairs = d.fn_pairs;
        return true;
    }

    static bool ensure_arena_planes(SharedKvArena& a, cudaStream_t cs, std::string& err) {
        return ensure_shared_kv_arena_planes(a, cs, err);
    }

    static bool launch_single(SharedKvArena& a, int32_t src_phys, int32_t dst_phys, cudaStream_t cs,
                              std::string& err) {
        if (src_phys < 0 || dst_phys < 0 || src_phys == dst_phys) return true;
        CuFunction fn_single = nullptr, fn_pairs = nullptr;
        CuLaunchKernelFn launch_fn = nullptr;
        if (!ensure_kernels(a.device, fn_single, fn_pairs, launch_fn)) return false;
        if (!ensure_arena_planes(a, cs, err)) return false;
        if (a.n_active_planes == 0) return true;
        const ScopedDevice on(a.device);
        uint64_t pbases = reinterpret_cast<uint64_t>(a.dev_plane_bases);
        uint64_t ppbytes = reinterpret_cast<uint64_t>(a.dev_plane_pbytes);
        uint32_t nplanes = a.n_active_planes;
        int32_t sp = src_phys;
        int32_t dp = dst_phys;
        void* params[5] = {&pbases, &ppbytes, &nplanes, &sp, &dp};
        const CuResult cr = launch_fn(fn_single, nplanes, 1u, 1u, 128u, 1u, 1u, 0u,
                                      reinterpret_cast<CuStream>(cs), params, nullptr);
        if (cr != 0) {
            err = "shared_kv_pool: bulk D2D single launch failed (" + std::to_string(cr) + ")";
            return false;
        }
        return true;
    }

    static bool launch_pairs(SharedKvArena& a, const int32_t* dev_src_pages, const int32_t* dev_dst_pages,
                             uint32_t n_pairs, cudaStream_t cs, std::string& err) {
        if (n_pairs == 0) return true;
        if (dev_src_pages == nullptr || dev_dst_pages == nullptr) return false;
        CuFunction fn_single = nullptr, fn_pairs = nullptr;
        CuLaunchKernelFn launch_fn = nullptr;
        if (!ensure_kernels(a.device, fn_single, fn_pairs, launch_fn)) return false;
        if (!ensure_arena_planes(a, cs, err)) return false;
        if (a.n_active_planes == 0) return true;
        const ScopedDevice on(a.device);
        uint64_t pbases = reinterpret_cast<uint64_t>(a.dev_plane_bases);
        uint64_t ppbytes = reinterpret_cast<uint64_t>(a.dev_plane_pbytes);
        uint64_t sp = reinterpret_cast<uint64_t>(dev_src_pages);
        uint64_t dp = reinterpret_cast<uint64_t>(dev_dst_pages);
        uint32_t np = n_pairs;
        uint32_t nplanes = a.n_active_planes;
        void* params[6] = {&pbases, &ppbytes, &sp, &dp, &np, &nplanes};
        const CuResult cr = launch_fn(fn_pairs, np, nplanes, 1u, 128u, 1u, 1u, 0u,
                                      reinterpret_cast<CuStream>(cs), params, nullptr);
        if (cr != 0) {
            err = "shared_kv_pool: bulk D2D pairs launch failed (" + std::to_string(cr) + ")";
            return false;
        }
        return true;
    }
};

struct Tier0PinnedPool {
    static constexpr int kMaxDevs = 16;
    static constexpr size_t kDefaultSlabBytes = size_t(1024) << 20;   // 1 GiB/GPU (4x1 GiB across 4 GPUs)
    static constexpr size_t kMinTmpDevBytes = size_t(16) << 20;       // 2x16 MiB double-buffered per-GPU tmp_dev

    struct Slot {
        uint8_t* host_ptr = nullptr;
        cudaEvent_t ready_ev = nullptr;
        std::mutex ev_mu;
        bool d2h_inflight = false;
        std::vector<cudaEvent_t> pending_h2d_evs;
        std::vector<cudaEvent_t> ev_pool;
        std::atomic<int32_t> dma_inflight_refs{0};
        bool leased = false;
        uint64_t release_seq = 0;
    };

    struct PerGpu {
        std::mutex mu;
        int device = 0;
        bool initialized = false;
        uint8_t* slab_base = nullptr;
        size_t slab_bytes = 0;
        size_t slot_stride = 0;
        void* tmp_dev[2] = {nullptr, nullptr};
        size_t tmp_bytes = 0;
        cudaEvent_t ev_compute_ready[2] = {nullptr, nullptr};
        cudaEvent_t ev_d2h_done[2] = {nullptr, nullptr};
        bool tmp_in_use[2] = {false, false};
        int next_tmp_buf = 0;
        cudaStream_t d2h_stream = nullptr;
        std::vector<std::unique_ptr<Slot>> slots;
        uint64_t release_clock = 1;

        uint64_t runtime_dev_allocs = 0;
        uint64_t runtime_dev_frees = 0;
        uint64_t capture_count = 0;
        uint64_t attach_count = 0;
        uint64_t slot_reuses = 0;
        uint64_t slot_wait_evictions = 0;
    };

    PerGpu gpus[kMaxDevs];

    static Tier0PinnedPool& instance() {
        static Tier0PinnedPool pool;
        return pool;
    }

    ~Tier0PinnedPool() {
        for (int d = 0; d < kMaxDevs; ++d) {
            destroy_device(d);
        }
    }

    static void destroy_device_locked(PerGpu& g, int dev) {
        if (!g.initialized && g.slab_base == nullptr && g.tmp_dev[0] == nullptr && g.tmp_dev[1] == nullptr &&
            g.d2h_stream == nullptr && g.ev_compute_ready[0] == nullptr && g.ev_compute_ready[1] == nullptr &&
            g.ev_d2h_done[0] == nullptr && g.ev_d2h_done[1] == nullptr && g.slots.empty()) {
            return;
        }
        const ScopedDevice on(dev);
        if (g.d2h_stream != nullptr) {
            (void) cudaStreamSynchronize(g.d2h_stream);
        }
        for (auto& sp : g.slots) {
            if (!sp) continue;
            std::lock_guard<std::mutex> elk(sp->ev_mu);
            for (cudaEvent_t e : sp->pending_h2d_evs) {
                if (e != nullptr) {
                    (void) cudaEventSynchronize(e);
                    (void) cudaEventDestroy(e);
                }
            }
            sp->pending_h2d_evs.clear();
            for (cudaEvent_t e : sp->ev_pool) {
                if (e != nullptr) (void) cudaEventDestroy(e);
            }
            sp->ev_pool.clear();
            if (sp->ready_ev != nullptr) {
                (void) cudaEventDestroy(sp->ready_ev);
                sp->ready_ev = nullptr;
            }
        }
        g.slots.clear();
        for (int i = 0; i < 2; ++i) {
            if (g.ev_compute_ready[i] != nullptr) {
                (void) cudaEventDestroy(g.ev_compute_ready[i]);
                g.ev_compute_ready[i] = nullptr;
            }
            if (g.ev_d2h_done[i] != nullptr) {
                (void) cudaEventDestroy(g.ev_d2h_done[i]);
                g.ev_d2h_done[i] = nullptr;
            }
            if (g.tmp_dev[i] != nullptr) {
                (void) cudaFree(g.tmp_dev[i]);
                g.tmp_dev[i] = nullptr;
            }
            g.tmp_in_use[i] = false;
        }
        if (g.d2h_stream != nullptr) {
            (void) cudaStreamDestroy(g.d2h_stream);
            g.d2h_stream = nullptr;
        }
        if (g.slab_base != nullptr) {
            (void) cudaFreeHost(g.slab_base);
            g.slab_base = nullptr;
        }
        g.slab_bytes = 0;
        g.slot_stride = 0;
        g.tmp_bytes = 0;
        g.next_tmp_buf = 0;
        g.release_clock = 1;
        g.runtime_dev_allocs = 0;
        g.runtime_dev_frees = 0;
        g.capture_count = 0;
        g.attach_count = 0;
        g.slot_reuses = 0;
        g.slot_wait_evictions = 0;
        g.initialized = false;
        (void) cudaGetLastError();
    }

    void destroy_device(int dev) {
        if (dev < 0 || dev >= kMaxDevs) return;
        PerGpu& g = gpus[dev];
        std::lock_guard<std::mutex> lk(g.mu);
        destroy_device_locked(g, dev);
    }

    static int32_t reap_slot_events(Slot& sl) {
        std::lock_guard<std::mutex> elk(sl.ev_mu);
        if (sl.d2h_inflight && sl.ready_ev != nullptr && cudaEventQuery(sl.ready_ev) == cudaSuccess) {
            sl.d2h_inflight = false;
            sl.dma_inflight_refs.fetch_sub(1, std::memory_order_acq_rel);
        }
        size_t i = 0;
        while (i < sl.pending_h2d_evs.size()) {
            cudaEvent_t ev = sl.pending_h2d_evs[i];
            if (ev != nullptr && cudaEventQuery(ev) == cudaSuccess) {
                sl.ev_pool.push_back(ev);
                sl.pending_h2d_evs[i] = sl.pending_h2d_evs.back();
                sl.pending_h2d_evs.pop_back();
                sl.dma_inflight_refs.fetch_sub(1, std::memory_order_acq_rel);
            } else {
                ++i;
            }
        }
        return sl.dma_inflight_refs.load(std::memory_order_acquire);
    }

    static bool wait_slot_all_dma(Slot& sl, std::string& err) {
        std::lock_guard<std::mutex> elk(sl.ev_mu);
        if (sl.d2h_inflight && sl.ready_ev != nullptr) {
            const cudaError_t se = cudaEventSynchronize(sl.ready_ev);
            if (se != cudaSuccess) {
                err = std::string("shared_kv_pool: tier0 slot ready_ev sync failed: ") + cudaGetErrorString(se);
                return false;
            }
            sl.d2h_inflight = false;
            sl.dma_inflight_refs.fetch_sub(1, std::memory_order_acq_rel);
        }
        for (cudaEvent_t ev : sl.pending_h2d_evs) {
            if (ev != nullptr) {
                const cudaError_t se = cudaEventSynchronize(ev);
                if (se != cudaSuccess) {
                    err = std::string("shared_kv_pool: tier0 slot H2D sync failed: ") + cudaGetErrorString(se);
                    return false;
                }
                sl.ev_pool.push_back(ev);
                sl.dma_inflight_refs.fetch_sub(1, std::memory_order_acq_rel);
            }
        }
        sl.pending_h2d_evs.clear();
        return true;
    }

    bool ensure_init_locked(PerGpu& g, int dev, size_t min_tmp_bytes, size_t req_slab_bytes,
                            bool count_as_runtime, std::string& err) {
        const ScopedDevice on(dev);
        const size_t want_tmp = align256(std::max<size_t>(kMinTmpDevBytes, min_tmp_bytes));
        if (!g.initialized) {
            g.device = dev;
            int least_prio = 0, greatest_prio = 0;
            (void) cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio);
            cudaError_t se = cudaStreamCreateWithPriority(&g.d2h_stream, cudaStreamNonBlocking, least_prio);
            if (se != cudaSuccess) {
                se = cudaStreamCreateWithFlags(&g.d2h_stream, cudaStreamNonBlocking);
            }
            if (se != cudaSuccess) {
                err = std::string("shared_kv_pool: tier0 d2h stream create failed: ") + cudaGetErrorString(se);
                destroy_device_locked(g, dev);
                return false;
            }
            for (int i = 0; i < 2; ++i) {
                if (cudaEventCreateWithFlags(&g.ev_compute_ready[i], cudaEventDisableTiming) != cudaSuccess ||
                    cudaEventCreateWithFlags(&g.ev_d2h_done[i], cudaEventDisableTiming) != cudaSuccess) {
                    err = "shared_kv_pool: tier0 sync event create failed";
                    destroy_device_locked(g, dev);
                    return false;
                }
            }
            size_t alloc_slab = req_slab_bytes > 0 ? align4096(req_slab_bytes) : kDefaultSlabBytes;
            void* hp = nullptr;
            cudaError_t he = cudaHostAlloc(&hp, alloc_slab, cudaHostAllocPortable);
            if (he != cudaSuccess && alloc_slab > (size_t(256) << 20)) {
                (void) cudaGetLastError();
                alloc_slab >>= 1;
                he = cudaHostAlloc(&hp, alloc_slab, cudaHostAllocPortable);
            }
            if (he != cudaSuccess || hp == nullptr) {
                err = std::string("shared_kv_pool: tier0 pinned slab cudaHostAlloc failed: ") + cudaGetErrorString(he);
                destroy_device_locked(g, dev);
                return false;
            }
            g.slab_base = static_cast<uint8_t*>(hp);
            g.slab_bytes = alloc_slab;
            for (int i = 0; i < 2; ++i) {
                const cudaError_t de = cudaMalloc(&g.tmp_dev[i], want_tmp);
                if (de != cudaSuccess) {
                    err = std::string("shared_kv_pool: tier0 tmp_dev prealloc failed: ") + cudaGetErrorString(de);
                    destroy_device_locked(g, dev);
                    return false;
                }
                if (count_as_runtime) ++g.runtime_dev_allocs;
            }
            g.tmp_bytes = want_tmp;
            g.initialized = true;
            return true;
        }
        if (want_tmp > g.tmp_bytes || g.tmp_dev[0] == nullptr || g.tmp_dev[1] == nullptr) {
            // Only happens if caller did not pass sufficient min_tmp_bytes at boot prealloc or after a prior grow OOM.
            if (g.d2h_stream != nullptr) (void) cudaStreamSynchronize(g.d2h_stream);
            for (int i = 0; i < 2; ++i) {
                if (g.tmp_dev[i] != nullptr) {
                    (void) cudaFree(g.tmp_dev[i]);
                    g.tmp_dev[i] = nullptr;
                    if (count_as_runtime) ++g.runtime_dev_frees;
                }
                g.tmp_in_use[i] = false;
            }
            g.tmp_bytes = 0;
            void* new_tmp[2] = {nullptr, nullptr};
            for (int i = 0; i < 2; ++i) {
                const cudaError_t de = cudaMalloc(&new_tmp[i], want_tmp);
                if (de != cudaSuccess) {
                    for (int j = 0; j < i; ++j) {
                        if (new_tmp[j] != nullptr) {
                            (void) cudaFree(new_tmp[j]);
                            new_tmp[j] = nullptr;
                            if (count_as_runtime) ++g.runtime_dev_frees;
                        }
                    }
                    (void) cudaGetLastError();
                    err = std::string("shared_kv_pool: tier0 tmp_dev grow failed: ") + cudaGetErrorString(de);
                    return false;
                }
                if (count_as_runtime) ++g.runtime_dev_allocs;
            }
            g.tmp_dev[0] = new_tmp[0];
            g.tmp_dev[1] = new_tmp[1];
            g.tmp_bytes = want_tmp;
        }
        return true;
    }

    bool prealloc(int dev, size_t min_tmp_bytes, size_t slab_bytes, std::string& err) {
        if (dev < 0 || dev >= kMaxDevs) {
            err = "shared_kv_pool: tier0 invalid device index";
            return false;
        }
        PerGpu& g = gpus[dev];
        std::lock_guard<std::mutex> lk(g.mu);
        return ensure_init_locked(g, dev, min_tmp_bytes, slab_bytes, /*count_as_runtime=*/false, err);
    }

    bool alloc_slot_locked(PerGpu& g, int dev, size_t payload_bytes, int32_t& out_idx, std::string& err) {
        const ScopedDevice on(dev);
        if (g.slots.empty()) {
            const size_t stride = align4096(std::max<size_t>(payload_bytes, 4096u));
            const size_t n_slots = g.slab_bytes / stride;
            if (n_slots == 0) {
                err = "shared_kv_pool: tier0 pinned slab too small for anchor payload";
                return false;
            }
            g.slot_stride = stride;
            g.slots.reserve(n_slots);
            for (size_t i = 0; i < n_slots; ++i) {
                auto sl = std::make_unique<Slot>();
                sl->host_ptr = g.slab_base + i * stride;
                if (cudaEventCreateWithFlags(&sl->ready_ev, cudaEventDisableTiming) != cudaSuccess) {
                    for (auto& sp_prev : g.slots) {
                        if (sp_prev && sp_prev->ready_ev != nullptr) {
                            (void) cudaEventDestroy(sp_prev->ready_ev);
                            sp_prev->ready_ev = nullptr;
                        }
                    }
                    g.slots.clear();
                    g.slot_stride = 0;
                    (void) cudaGetLastError();
                    err = "shared_kv_pool: tier0 slot ready_ev create failed";
                    return false;
                }
                g.slots.push_back(std::move(sl));
            }
        }
        if (payload_bytes > g.slot_stride) {
            err = "shared_kv_pool: tier0 anchor payload exceeds pinned slot stride";
            return false;
        }
        // Pass 1: zero-wait reuse of any unleased slot whose DMA refs are already 0 (oldest released first).
        int32_t best_idle = -1;
        uint64_t best_idle_seq = UINT64_MAX;
        int32_t best_busy = -1;
        uint64_t best_busy_seq = UINT64_MAX;
        for (size_t i = 0; i < g.slots.size(); ++i) {
            Slot& sl = *g.slots[i];
            if (sl.leased) continue;
            const int32_t refs = reap_slot_events(sl);
            if (refs == 0) {
                if (sl.release_seq < best_idle_seq) {
                    best_idle_seq = sl.release_seq;
                    best_idle = static_cast<int32_t>(i);
                    if (sl.release_seq == 0) break;  // brand-new never-used slot
                }
            } else if (sl.release_seq < best_busy_seq) {
                best_busy_seq = sl.release_seq;
                best_busy = static_cast<int32_t>(i);
            }
        }
        if (best_idle >= 0) {
            Slot& sl = *g.slots[(size_t) best_idle];
            if (sl.release_seq > 0) ++g.slot_reuses;
            sl.leased = true;
            out_idx = best_idle;
            return true;
        }
        if (best_busy >= 0) {
            Slot& sl = *g.slots[(size_t) best_busy];
            if (!wait_slot_all_dma(sl, err)) return false;
            ++g.slot_wait_evictions;
            ++g.slot_reuses;
            sl.leased = true;
            out_idx = best_busy;
            return true;
        }
        err = "shared_kv_pool: tier0 pinned slab exhausted (all slots leased)";
        return false;
    }

    static void lease_release_cb(void* owner, int32_t idx) {
        if (owner == nullptr || idx < 0) return;
        PerGpu* g = static_cast<PerGpu*>(owner);
        std::lock_guard<std::mutex> lk(g->mu);
        if ((size_t) idx >= g->slots.size() || !g->slots[(size_t) idx]) return;
        Slot& sl = *g->slots[(size_t) idx];
        sl.leased = false;
        sl.release_seq = ++g->release_clock;
    }

    static int32_t lease_refs_cb(void* owner, int32_t idx) {
        if (owner == nullptr || idx < 0) return 0;
        PerGpu* g = static_cast<PerGpu*>(owner);
        std::lock_guard<std::mutex> lk(g->mu);
        if ((size_t) idx >= g->slots.size() || !g->slots[(size_t) idx]) return 0;
        const ScopedDevice on(g->device);
        return reap_slot_events(*g->slots[(size_t) idx]);
    }

    static bool lease_ready_cb(void* owner, int32_t idx) {
        if (owner == nullptr || idx < 0) return true;
        PerGpu* g = static_cast<PerGpu*>(owner);
        std::lock_guard<std::mutex> lk(g->mu);
        if ((size_t) idx >= g->slots.size() || !g->slots[(size_t) idx]) return true;
        Slot& sl = *g->slots[(size_t) idx];
        const ScopedDevice on(g->device);
        (void) reap_slot_events(sl);
        std::lock_guard<std::mutex> elk(sl.ev_mu);
        return !sl.d2h_inflight;
    }

    static bool lease_wait_host_cb(void* owner, int32_t idx, std::string& err) {
        if (owner == nullptr || idx < 0) return true;
        PerGpu* g = static_cast<PerGpu*>(owner);
        Slot* slp = nullptr;
        int dev = 0;
        {
            std::lock_guard<std::mutex> lk(g->mu);
            if ((size_t) idx >= g->slots.size() || !g->slots[(size_t) idx]) return true;
            slp = g->slots[(size_t) idx].get();
            dev = g->device;
        }
        const ScopedDevice on(dev);
        std::lock_guard<std::mutex> elk(slp->ev_mu);
        if (slp->d2h_inflight && slp->ready_ev != nullptr) {
            const cudaError_t se = cudaEventSynchronize(slp->ready_ev);
            if (se != cudaSuccess) {
                err = std::string("shared_kv_pool: tier0 wait_d2h_host failed: ") + cudaGetErrorString(se);
                return false;
            }
            slp->d2h_inflight = false;
            slp->dma_inflight_refs.fetch_sub(1, std::memory_order_acq_rel);
        }
        return true;
    }

    bool record_h2d_on_lease(const SharedKvTier0PinnedLease& lease, cudaStream_t restore_s, std::string& err) {
        if (lease.pool_owner == nullptr || lease.slot_idx < 0) return true;
        PerGpu* g = static_cast<PerGpu*>(lease.pool_owner);
        Slot* slp = nullptr;
        int dev = 0;
        {
            std::lock_guard<std::mutex> lk(g->mu);
            if ((size_t) lease.slot_idx >= g->slots.size() || !g->slots[(size_t) lease.slot_idx]) return true;
            slp = g->slots[(size_t) lease.slot_idx].get();
            dev = g->device;
            ++g->attach_count;
        }
        const ScopedDevice on(dev);
        std::lock_guard<std::mutex> elk(slp->ev_mu);
        // Prune already-completed H2D events while holding ev_mu.
        size_t i = 0;
        while (i < slp->pending_h2d_evs.size()) {
            cudaEvent_t ev = slp->pending_h2d_evs[i];
            if (ev != nullptr && cudaEventQuery(ev) == cudaSuccess) {
                slp->ev_pool.push_back(ev);
                slp->pending_h2d_evs[i] = slp->pending_h2d_evs.back();
                slp->pending_h2d_evs.pop_back();
                slp->dma_inflight_refs.fetch_sub(1, std::memory_order_acq_rel);
            } else {
                ++i;
            }
        }
        cudaEvent_t ev = nullptr;
        if (!slp->ev_pool.empty()) {
            ev = slp->ev_pool.back();
            slp->ev_pool.pop_back();
        } else {
            const cudaError_t ce = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
            if (ce != cudaSuccess) {
                err = std::string("shared_kv_pool: tier0 H2D tracking event create failed: ") + cudaGetErrorString(ce);
                return false;
            }
        }
        const cudaError_t re = cudaEventRecord(ev, restore_s);
        if (re != cudaSuccess) {
            slp->ev_pool.push_back(ev);
            err = std::string("shared_kv_pool: tier0 H2D tracking event record failed: ") + cudaGetErrorString(re);
            return false;
        }
        slp->pending_h2d_evs.push_back(ev);
        slp->dma_inflight_refs.fetch_add(1, std::memory_order_acq_rel);
        return true;
    }

    SharedKvTier0PinnedStats stats(int dev) {
        SharedKvTier0PinnedStats st{};
        if (dev < 0 || dev >= kMaxDevs) return st;
        PerGpu& g = gpus[dev];
        std::lock_guard<std::mutex> lk(g.mu);
        st.runtime_dev_allocs = g.runtime_dev_allocs;
        st.runtime_dev_frees = g.runtime_dev_frees;
        st.capture_count = g.capture_count;
        st.attach_count = g.attach_count;
        st.slot_reuses = g.slot_reuses;
        st.slot_wait_evictions = g.slot_wait_evictions;
        st.slab_bytes = g.slab_bytes;
        st.slot_stride = g.slot_stride;
        st.total_slots = g.slots.size();
        for (const auto& sp : g.slots) {
            if (sp && sp->leased) ++st.active_slots;
        }
        return st;
    }

    size_t free_slots(int dev) {
        if (dev < 0 || dev >= kMaxDevs) return 0;
        PerGpu& g = gpus[dev];
        std::lock_guard<std::mutex> lk(g.mu);
        size_t free_n = 0;
        for (const auto& sp : g.slots) {
            if (sp && !sp->leased) ++free_n;
        }
        return free_n;
    }

    bool slab_full(int dev) {
        if (dev < 0 || dev >= kMaxDevs) return false;
        PerGpu& g = gpus[dev];
        std::lock_guard<std::mutex> lk(g.mu);
        if (!g.initialized || g.slots.empty()) return false;
        for (const auto& sp : g.slots) {
            if (sp && !sp->leased) return false;
        }
        return true;
    }
};
#endif

bool copy_physical_page_d2d(SharedKvArena& a, int32_t src_phys, int32_t dst_phys, cudaStream_t cs,
                            std::string& err) {
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    if (no_hot_dev_sync_enabled()) {
        std::string ptx_err;
        if (SharedKvBulkD2dPtx::launch_single(a, src_phys, dst_phys, cs, ptx_err)) {
            return true;
        }
    }
#endif
    for (int64_t l = 0; l < a.n_qsa_layers; ++l) {
        for (int arr = 0; arr < 5; ++arr) {
            const size_t pb = a.array_page_bytes[arr];
            if (pb == 0) continue;
            uint8_t* base = static_cast<uint8_t*>(a.layer_array_ptr(l, arr));
            if (base == nullptr) continue;
            const cudaError_t ce = cudaMemcpyAsync(base + (size_t) dst_phys * pb, base + (size_t) src_phys * pb, pb,
                                                   cudaMemcpyDeviceToDevice, cs);
            if (ce != cudaSuccess) {
                err = std::string("shared_kv_pool: CoW page copy failed: ") + cudaGetErrorString(ce);
                return false;
            }
        }
    }
    return true;
}

bool zero_physical_runs(SharedKvArena& a, const std::vector<SharedKvPhysRun>& runs, cudaStream_t cs,
                        std::string& err) {
    if (runs.empty()) return true;
    for (int64_t l = 0; l < a.n_qsa_layers; ++l) {
        for (int arr = 0; arr < 5; ++arr) {
            const size_t pb = a.array_page_bytes[arr];
            if (pb == 0) continue;
            uint8_t* base = static_cast<uint8_t*>(a.layer_array_ptr(l, arr));
            if (base == nullptr) continue;
            for (const SharedKvPhysRun& r : runs) {
                const cudaError_t ce = cudaMemsetAsync(base + (size_t) r.phys_start * pb, 0,
                                                       (size_t) r.count * pb, cs);
                if (ce != cudaSuccess) {
                    err = std::string("shared_kv_pool: fresh page zero failed: ") + cudaGetErrorString(ce);
                    return false;
                }
            }
        }
    }
    return true;
}

bool zero_physical_page_tail(SharedKvArena& a, int32_t phys, int64_t rem, cudaStream_t cs, std::string& err) {
    const int64_t ps = a.page_size;
    if (phys < 0 || rem <= 0 || rem >= ps) return true;
    const int64_t kh = a.n_head_kv;
    const size_t page_rows = (size_t) kh * (size_t) ps;
    const size_t idx_pb = a.array_page_bytes[kSharedKvIdxPooledArray];
    for (int64_t l = 0; l < a.n_qsa_layers; ++l) {
        for (int arr = 0; arr < a.n_kv_arrays; ++arr) {
            const size_t pb = a.array_page_bytes[arr];
            if (pb == 0 || page_rows == 0) continue;
            const size_t row_bytes = pb / page_rows;
            uint8_t* base = static_cast<uint8_t*>(a.layer_array_ptr(l, arr));
            if (base == nullptr) continue;
            for (int64_t h = 0; h < kh; ++h) {
                const size_t row = (size_t) ((phys * kh + h) * ps + rem);
                const cudaError_t ce = cudaMemsetAsync(base + row * row_bytes, 0,
                                                       (size_t) (ps - rem) * row_bytes, cs);
                if (ce != cudaSuccess) {
                    err = std::string("shared_kv_pool: CoW partial tail zero failed: ") + cudaGetErrorString(ce);
                    return false;
                }
            }
        }
        if (idx_pb > 0) {
            uint8_t* idx_base = static_cast<uint8_t*>(a.layer_array_ptr(l, kSharedKvIdxPooledArray));
            if (idx_base != nullptr) {
                const cudaError_t ce = cudaMemsetAsync(idx_base + (size_t) phys * idx_pb, 0, idx_pb, cs);
                if (ce != cudaSuccess) {
                    err = std::string("shared_kv_pool: CoW partial idx_pooled zero failed: ") + cudaGetErrorString(ce);
                    return false;
                }
            }
        }
    }
    return true;
}

}  // namespace

bool shared_kv_pool_enabled() {
#if defined(STRATA_GPU_METAL)
    // Metal's window and slot copies do not use the shared page table.
    return false;
#else
    static const bool on = [] {
        bool v = false;
        return env_flag_set("STRATA_SHARED_KV_POOL", v) && v;
    }();
#ifdef STRATA_Q4_OPT
    return q4_opt_enabled() && on;
#else
    return on;
#endif
#endif
}

bool prefix_cow_enabled() {
#if defined(STRATA_GPU_METAL)
    return false;
#else
    static const bool on = [] {
        bool v = false;
        if (env_flag_set("STRATA_PREFIX_COW", v)) return v;
        return shared_kv_pool_enabled();
    }();
    return shared_kv_pool_enabled() && on;
#endif
}

int64_t shared_kv_pool_cells_env() {
    static const int64_t n = [] {
        const char* e = std::getenv("STRATA_SHARED_KV_CELLS");
        if (e == nullptr || e[0] == '\0') return (int64_t) 0;
        const long long v = std::atoll(e);
        return v > 0 ? (int64_t) v : (int64_t) 0;
    }();
    return n;
}

#ifdef STRATA_Q4_OPT
bool tier0_pinned_async_enabled() {
    bool v = false;
    return env_flag_set("STRATA_TIER0_PINNED_ASYNC", v) && v;
}

bool no_hot_dev_sync_enabled() {
    bool v = false;
    return env_flag_set("STRATA_NO_HOT_DEV_SYNC", v) && v;
}
#endif

SharedKvArena::~SharedKvArena() {
#ifdef STRATA_Q4_OPT
    if (dev_plane_bases != nullptr || dev_plane_pbytes != nullptr ||
        dev_clone_src_pages != nullptr || clone_src_done_ev != nullptr) {
        const ScopedDevice on(device);
        if (clone_src_done_ev != nullptr) {
            (void) cudaEventDestroy(static_cast<cudaEvent_t>(clone_src_done_ev));
            clone_src_done_ev = nullptr;
        }
        if (dev_clone_src_pages != nullptr) {
            (void) cudaFree(dev_clone_src_pages);
            dev_clone_src_pages = nullptr;
        }
        dev_clone_src_cap = 0;
        if (dev_plane_bases != nullptr) {
            (void) cudaFree(dev_plane_bases);
            dev_plane_bases = nullptr;
        }
        if (dev_plane_pbytes != nullptr) {
            (void) cudaFree(dev_plane_pbytes);
            dev_plane_pbytes = nullptr;
        }
        n_active_planes = 0;
    }
#endif
    if (device_buf != nullptr) {
        const ScopedDevice on(device);
        (void) cudaFree(device_buf);
        device_buf = nullptr;
    }
}

SharedKvStats SharedKvArena::stats() {
    std::lock_guard<std::mutex> lk(mu);
    SharedKvStats s;
    s.total_pages = core.total_pages;
    s.used_pages = core.used_pages;
    s.peak_used_pages = core.peak_used_pages;
    s.page_size = core.page_size;
    s.pool_bytes = device_bytes;
    s.bytes_per_page_per_layer = page_bytes_per_layer();
    s.alloc_ops = core.alloc_ops;
    s.free_ops = core.free_ops;
    s.cow_page_copies = core.cow_page_copies;
    s.prefix_share_calls = core.prefix_share_calls;
    s.prefix_shared_pages = core.prefix_shared_pages;
    s.tier0_attach_hits = core.tier0_attach_hits;
    s.tier0_attach_pages = core.tier0_attach_pages;
    s.tier0_attach_misses = core.tier0_attach_misses;
    s.evict_ops = core.evict_ops;
    s.evicted_pages = core.evicted_pages;
    return s;
}

int64_t SharedKvArena::free_pages() {
    std::lock_guard<std::mutex> lk(mu);
    return core.free_pages();
}

void SharedKvArena::note_eviction(int64_t pages_freed) {
    std::lock_guard<std::mutex> lk(mu);
    ++core.evict_ops;
    if (pages_freed > 0) {
        core.evicted_pages += (uint64_t) pages_freed;
#ifdef STRATA_Q4_OPT
        ++prefix_cache_epoch;
#endif
    }
}

void* SharedKvArena::layer_array_ptr(int64_t local_layer, int array_idx) const {
    if (local_layer < 0 || local_layer >= (int64_t) layers.size()) return nullptr;
    const SharedKvLayer& ly = layers[(size_t) local_layer];
    if (array_idx == kSharedKvIdxPooledArray) return ly.idx_pooled;
    if (kv_format == strata::kernels::kKvHybrid) {
        if (array_idx == 0) return ly.k_q;
        if (array_idx == 1) return ly.v_q4;
        if (array_idx == 2) return ly.k_scale;
        return nullptr;
    }
    if (kv_format == strata::kernels::kKvQ4) {
        if (array_idx == 0) return ly.k_q4;
        if (array_idx == 1) return ly.v_q4;
        return nullptr;
    }
    if (kv_format == strata::kernels::kKvInt8) {
        if (array_idx == 0) return ly.k_q;
        if (array_idx == 1) return ly.v_q;
        if (array_idx == 2) return ly.k_scale;
        if (array_idx == 3) return ly.v_scale;
        return nullptr;
    }
    if (array_idx == 0) return ly.k_pool;
    if (array_idx == 1) return ly.v_pool;
    return nullptr;
}

size_t SharedKvArena::page_bytes_per_layer() const {
    size_t sum = 0;
    for (int i = 0; i < 5; ++i) sum += array_page_bytes[i];
    return sum;
}

SharedKvBinding::~SharedKvBinding() {
    if (arena && host_page_table != nullptr) {
        shared_kv_release_from(*this, 0, nullptr);
        const ScopedDevice on(arena->device);
        (void) cudaStreamSynchronize(nullptr);
    }
    if (host_page_table != nullptr) {
        if (host_pinned) {
            (void) cudaFreeHost(host_page_table);
        } else {
            delete[] host_page_table;
        }
        host_page_table = nullptr;
    }
}

// SharedKvTier0Index methods are defined inline in shared_kv_pool.hpp under STRATA_Q4_OPT.

std::shared_ptr<SharedKvArena> shared_kv_create_arena(const ModelGeometry& g, int64_t n_qsa_layers, int64_t qsa_ord0,
                                                      int64_t total_cells, int kv_format, bool kv_rot, int device,
                                                      std::string& err) {
    return shared_kv_create_arena(g, n_qsa_layers, qsa_ord0, total_cells, kv_format, kv_rot,
                                  /*idx_pooled_fp16=*/false, device, err);
}

#ifdef STRATA_Q4_OPT
std::shared_ptr<SharedKvArena> shared_kv_create_arena(const ModelGeometry& g, int64_t n_qsa_layers, int64_t qsa_ord0,
                                                      int64_t total_cells, int kv_format, bool kv_rot,
                                                      bool idx_pooled_fp16, int device, std::string& err,
                                                      bool idx_pooled_fp8) {
#else
std::shared_ptr<SharedKvArena> shared_kv_create_arena(const ModelGeometry& g, int64_t n_qsa_layers, int64_t qsa_ord0,
                                                      int64_t total_cells, int kv_format, bool kv_rot,
                                                      bool idx_pooled_fp16, int device, std::string& err) {
#endif
    if (n_qsa_layers <= 0 || total_cells <= 0) {
        err = "shared_kv_pool: invalid layer count or cell capacity";
        return nullptr;
    }
    const strata::kernels::QsaShapes s = qsa_shapes(g);
    const int64_t total_pages = (total_cells + s.page_size - 1) / s.page_size;
    auto arena = std::make_shared<SharedKvArena>();
    arena->device = device;
    arena->kv_format = kv_format;
    arena->kv_rot = kv_rot;
#ifdef STRATA_Q4_OPT
    arena->idx_pooled_fp8 = idx_pooled_fp8;
    arena->idx_pooled_fp16 = idx_pooled_fp8 ? false : idx_pooled_fp16;
#else
    arena->idx_pooled_fp16 = idx_pooled_fp16;
#endif
    arena->n_qsa_layers = n_qsa_layers;
    arena->qsa_ord0 = qsa_ord0;
    arena->total_pages = total_pages;
    arena->page_size = s.page_size;
    arena->n_head_kv = s.n_head_kv;
    arena->head_dim = s.head_dim;
    arena->idx_dim = s.idx_dim;

    const size_t page_rows = (size_t) s.n_head_kv * (size_t) s.page_size;
    const size_t q8_codes = page_rows * (size_t) s.head_dim;
    const size_t q8_scales = page_rows * (size_t) (s.head_dim / strata::kernels::KV_Q8_GROUP) * 2;
    const size_t q4_bytes = page_rows * (size_t) strata::kernels::kv_q4_bytes_per_head((int) s.head_dim);
    const size_t f16_bytes = page_rows * (size_t) s.head_dim * 2;
#ifdef STRATA_Q4_OPT
    const size_t idx_bytes = (size_t) s.idx_dim * (arena->idx_pooled_fp8 ? sizeof(uint8_t)
                                                  : (arena->idx_pooled_fp16 ? sizeof(uint16_t) : sizeof(float)));
#else
    const size_t idx_bytes = (size_t) s.idx_dim * (idx_pooled_fp16 ? sizeof(uint16_t) : sizeof(float));
#endif

    if (kv_format == strata::kernels::kKvHybrid) {
        arena->n_kv_arrays = 3;
        arena->array_page_bytes[0] = q8_codes;
        arena->array_page_bytes[1] = q4_bytes;
        arena->array_page_bytes[2] = q8_scales;
    } else if (kv_format == strata::kernels::kKvQ4) {
        arena->n_kv_arrays = 2;
        arena->array_page_bytes[0] = q4_bytes;
        arena->array_page_bytes[1] = q4_bytes;
    } else if (kv_format == strata::kernels::kKvInt8) {
        arena->n_kv_arrays = 4;
        arena->array_page_bytes[0] = q8_codes;
        arena->array_page_bytes[1] = q8_codes;
        arena->array_page_bytes[2] = q8_scales;
        arena->array_page_bytes[3] = q8_scales;
    } else {
        arena->n_kv_arrays = 2;
        arena->array_page_bytes[0] = f16_bytes;
        arena->array_page_bytes[1] = f16_bytes;
    }
    arena->array_page_bytes[kSharedKvIdxPooledArray] = idx_bytes;

    uint64_t per_layer_bytes = 0;
    for (int a = 0; a < 5; ++a) {
        if (arena->array_page_bytes[a] > 0)
            per_layer_bytes += align256((uint64_t) total_pages * (uint64_t) arena->array_page_bytes[a]);
    }
    const uint64_t total_bytes = per_layer_bytes * (uint64_t) n_qsa_layers;

    const ScopedDevice on(device);
    cudaError_t ce = cudaMalloc(&arena->device_buf, (size_t) total_bytes);
    if (ce != cudaSuccess) {
        err = std::string("shared_kv_pool: cudaMalloc failed (") +
              std::to_string((double) total_bytes / (1024.0 * 1024.0)) + " MiB): " + cudaGetErrorString(ce);
        return nullptr;
    }
    ce = cudaMemset(arena->device_buf, 0, (size_t) total_bytes);
    if (ce != cudaSuccess) {
        err = std::string("shared_kv_pool: cudaMemset failed: ") + cudaGetErrorString(ce);
        return nullptr;
    }
    arena->device_bytes = total_bytes;
    arena->layers.resize((size_t) n_qsa_layers);

    uint8_t* p = static_cast<uint8_t*>(arena->device_buf);
    auto take = [&](uint64_t bytes) -> uint8_t* {
        uint8_t* r = p;
        p += align256(bytes);
        return r;
    };
    for (int64_t l = 0; l < n_qsa_layers; ++l) {
        SharedKvLayer& ly = arena->layers[(size_t) l];
        if (kv_format == strata::kernels::kKvHybrid) {
            ly.k_q = reinterpret_cast<int8_t*>(take((uint64_t) total_pages * q8_codes));
            ly.v_q4 = take((uint64_t) total_pages * q4_bytes);
            ly.k_scale = reinterpret_cast<uint16_t*>(take((uint64_t) total_pages * q8_scales));
        } else if (kv_format == strata::kernels::kKvQ4) {
            ly.k_q4 = take((uint64_t) total_pages * q4_bytes);
            ly.v_q4 = take((uint64_t) total_pages * q4_bytes);
        } else if (kv_format == strata::kernels::kKvInt8) {
            ly.k_q = reinterpret_cast<int8_t*>(take((uint64_t) total_pages * q8_codes));
            ly.v_q = reinterpret_cast<int8_t*>(take((uint64_t) total_pages * q8_codes));
            ly.k_scale = reinterpret_cast<uint16_t*>(take((uint64_t) total_pages * q8_scales));
            ly.v_scale = reinterpret_cast<uint16_t*>(take((uint64_t) total_pages * q8_scales));
        } else {
            ly.k_pool = reinterpret_cast<uint16_t*>(take((uint64_t) total_pages * f16_bytes));
            ly.v_pool = reinterpret_cast<uint16_t*>(take((uint64_t) total_pages * f16_bytes));
        }
        ly.idx_pooled = reinterpret_cast<float*>(take((uint64_t) total_pages * idx_bytes));
    }

    arena->core.init(total_pages, s.page_size);
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    if (no_hot_dev_sync_enabled() || shared_kv_batch_prep_enabled()) {
        std::string ptx_err;
        (void) ensure_shared_kv_arena_planes(*arena, nullptr, ptx_err);
    }
#endif
    return arena;
}

std::shared_ptr<SharedKvBinding> shared_kv_create_binding(const std::shared_ptr<SharedKvArena>& arena,
                                                          int32_t* dev_page_table, int64_t max_pages,
                                                          std::string& err) {
    if (!arena || dev_page_table == nullptr || max_pages <= 0) {
        err = "shared_kv_pool: invalid binding arguments";
        return nullptr;
    }
    auto b = std::make_shared<SharedKvBinding>();
    b->arena = arena;
    b->dev_page_table = dev_page_table;
    b->max_pages = max_pages;
    b->active_pages = 0;
    const size_t bytes = (size_t) max_pages * sizeof(int32_t);
    const ScopedDevice on(arena->device);
    if (cudaHostAlloc(reinterpret_cast<void**>(&b->host_page_table), bytes, cudaHostAllocPortable) == cudaSuccess) {
        b->host_pinned = true;
    } else {
        (void) cudaGetLastError();
        b->host_page_table = new int32_t[(size_t) max_pages];
        b->host_pinned = false;
    }
    for (int64_t i = 0; i < max_pages; ++i) b->host_page_table[i] = -1;
    const cudaError_t ce = cudaMemcpy(b->dev_page_table, b->host_page_table, bytes, cudaMemcpyHostToDevice);
    if (ce != cudaSuccess) {
        err = std::string("shared_kv_pool: init page_table upload failed: ") + cudaGetErrorString(ce);
        return nullptr;
    }
    return b;
}

void shared_kv_release_from(SharedKvBinding& b, int64_t first_logical_page, void* stream) {
    if (!b.arena || b.host_page_table == nullptr) return;
    SharedKvArena& a = *b.arena;
    int64_t old_active = 0;
    {
        std::lock_guard<std::mutex> lk(a.mu);
        old_active = b.active_pages;
#ifdef STRATA_Q4_OPT
        const int64_t lo_safe = first_logical_page < 0 ? 0 : first_logical_page;
        bool shared_released = (lo_safe < b.cow_safe_prefix_pages);
        if (!shared_released && lo_safe < old_active) {
            const int64_t hi_chk = std::min<int64_t>(old_active, b.max_pages);
            for (int64_t p = lo_safe; p < hi_chk; ++p) {
                const int32_t phys = b.host_page_table[p];
                if (phys >= 0 && (size_t) phys < a.core.refcount.size() && a.core.refcount[(size_t) phys] > 1u) {
                    shared_released = true;
                    break;
                }
            }
        }
#endif
        a.core.release_from(b.host_page_table, b.active_pages, first_logical_page);
#ifdef STRATA_Q4_OPT
        if (lo_safe < b.cow_safe_prefix_pages) b.cow_safe_prefix_pages = lo_safe;
        ++b.pt_epoch;
        if (shared_released) {
            ++b.prefix_epoch;
            ++a.prefix_cache_epoch;
        } else if (!shared_kv_prefix_epoch_enabled()) {
            ++a.prefix_cache_epoch;
        }
#endif
    }
    // Clear released dev_page_table entries to -1 so any out-of-range paged read observes unmapped safely.
    const int64_t lo = first_logical_page < 0 ? 0 : first_logical_page;
    if (b.dev_page_table != nullptr && lo < old_active && lo < b.max_pages) {
        const int64_t hi = std::min<int64_t>(old_active, b.max_pages);
        const ScopedDevice on(a.device);
        (void) cudaMemcpyAsync(b.dev_page_table + lo, b.host_page_table + lo,
                               (size_t) (hi - lo) * sizeof(int32_t), cudaMemcpyHostToDevice,
                               static_cast<cudaStream_t>(stream));
    }
}

void shared_kv_truncate(SessionState& s, int64_t upto_cells, void* stream) {
    if (!s.shared_kv || !s.shared_kv->arena) return;
    const int64_t ps = s.shared_kv->arena->page_size;
    const int64_t keep_pages = upto_cells > 0 ? (upto_cells + ps - 1) / ps : 0;
    shared_kv_release_from(*s.shared_kv, keep_pages, stream);
}

int64_t shared_kv_estimate_write_pages(const SessionState& s, int64_t pos0, int64_t n_tokens) {
    if (!s.shared_kv || !s.shared_kv->arena || n_tokens <= 0) return 0;
    SharedKvBinding& b = *s.shared_kv;
    SharedKvArena& a = *b.arena;
    std::lock_guard<std::mutex> lk(a.mu);
    return a.core.estimate_write_pages(b.host_page_table, b.max_pages, pos0, n_tokens);
}

int64_t shared_kv_exclusive_pages(const SessionState& s) {
    if (!s.shared_kv || !s.shared_kv->arena) return 0;
    SharedKvBinding& b = *s.shared_kv;
    SharedKvArena& a = *b.arena;
    std::lock_guard<std::mutex> lk(a.mu);
    return a.core.exclusive_pages(b.host_page_table, b.active_pages);
}

bool shared_kv_prepare_write(SharedKvBinding& b, int64_t pos0, int64_t n_tokens, void* stream, std::string& err) {
    if (n_tokens <= 0 || !b.arena) return true;
    SharedKvArena& a = *b.arena;
    SharedKvPrepareResult res;
    {
        std::lock_guard<std::mutex> lk(a.mu);
        res = a.core.prepare_write(b.host_page_table, b.max_pages, b.active_pages, pos0, n_tokens, err);
#ifdef STRATA_Q4_OPT
        if (res.ok) {
            const int64_t p0 = pos0 / a.page_size;
            const bool clamped = (p0 < b.cow_safe_prefix_pages);
            if (clamped) b.cow_safe_prefix_pages = p0;
            const bool prefix_mutated = clamped || !res.cow_copies.empty() || res.had_shared_split;
            if (prefix_mutated || res.dirty_hi >= res.dirty_lo || !res.fresh_pages.empty()) {
                ++b.pt_epoch;
                if (prefix_mutated) {
                    ++b.prefix_epoch;
                    ++a.prefix_cache_epoch;
                }
            }
        }
#endif
    }
    if (!res.ok) return false;
    if (res.dirty_hi < res.dirty_lo && res.cow_copies.empty() && res.fresh_pages.empty()) return true;

    const ScopedDevice on(a.device);
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL)
    if (shared_kv_batch_prep_enabled()) {
        std::vector<SharedKvPhysRun> zero_runs;
        if (!res.fresh_pages.empty()) {
            shared_kv_coalesce_phys_runs(std::move(res.fresh_pages), zero_runs);
        }
        const bool have_dirty = (res.dirty_hi >= res.dirty_lo && b.dev_page_table != nullptr);
        const int64_t n_upload = have_dirty ? (res.dirty_hi - res.dirty_lo + 1) : 0;
        const bool fuse_pt = res.cow_copies.empty() && have_dirty && n_upload <= 8;
        strata::kernels::SharedKvZeroRun stack_runs[64];
        std::vector<strata::kernels::SharedKvZeroRun> heap_runs;
        const strata::kernels::SharedKvZeroRun* run_ptr = nullptr;
        const int n_runs = (int) zero_runs.size();
        if (n_runs > 0) {
            if (!ensure_shared_kv_arena_planes(a, cs, err)) return false;
            if (n_runs <= 64) {
                for (int i = 0; i < n_runs; ++i) {
                    stack_runs[i].phys_start = zero_runs[(size_t) i].phys_start;
                    stack_runs[i].count = (int32_t) zero_runs[(size_t) i].count;
                }
                run_ptr = stack_runs;
            } else {
                heap_runs.resize((size_t) n_runs);
                for (int i = 0; i < n_runs; ++i) {
                    heap_runs[(size_t) i].phys_start = zero_runs[(size_t) i].phys_start;
                    heap_runs[(size_t) i].count = (int32_t) zero_runs[(size_t) i].count;
                }
                run_ptr = heap_runs.data();
            }
        }
        strata::kernels::SharedKvPtUpdate pt_inline[8];
        int n_pt_inline = 0;
        if (fuse_pt) {
            for (int64_t p = res.dirty_lo; p <= res.dirty_hi; ++p) {
                pt_inline[n_pt_inline].dev_entry = b.dev_page_table + p;
                pt_inline[n_pt_inline].phys_page = b.host_page_table[p];
                ++n_pt_inline;
            }
        }
        if (n_runs > 0 || n_pt_inline > 0) {
            if (!strata::kernels::shared_kv_zero_pages(a.dev_plane_bases, a.dev_plane_pbytes, a.n_active_planes,
                                                       run_ptr, n_runs,
                                                       n_pt_inline > 0 ? pt_inline : nullptr, n_pt_inline, cs)) {
                err = "shared_kv_pool: fused fresh page zero kernel launch failed";
                return false;
            }
        }
        for (const SharedKvCowCopy& cc : res.cow_copies) {
            if (!copy_physical_page_d2d(a, cc.src, cc.dst, cs, err)) return false;
            if (cc.zero_tail_from > 0 && cc.zero_tail_from < a.page_size) {
                if (!zero_physical_page_tail(a, cc.dst, cc.zero_tail_from, cs, err)) return false;
            }
        }
        if (have_dirty && !fuse_pt) {
            const cudaError_t ce = cudaMemcpyAsync(b.dev_page_table + res.dirty_lo, b.host_page_table + res.dirty_lo,
                                                   (size_t) n_upload * sizeof(int32_t), cudaMemcpyHostToDevice, cs);
            if (ce != cudaSuccess) {
                err = std::string("shared_kv_pool: page_table H2D failed: ") + cudaGetErrorString(ce);
                return false;
            }
        }
        return true;
    }
#endif
    if (!res.fresh_pages.empty()) {
        std::vector<SharedKvPhysRun> zero_runs;
        shared_kv_coalesce_phys_runs(std::move(res.fresh_pages), zero_runs);
        if (!zero_physical_runs(a, zero_runs, cs, err)) return false;
    }
    for (const SharedKvCowCopy& cc : res.cow_copies) {
        if (!copy_physical_page_d2d(a, cc.src, cc.dst, cs, err)) return false;
        if (cc.zero_tail_from > 0 && cc.zero_tail_from < a.page_size) {
            if (!zero_physical_page_tail(a, cc.dst, cc.zero_tail_from, cs, err)) return false;
        }
    }
    if (res.dirty_hi >= res.dirty_lo) {
        const size_t n_upload = (size_t) (res.dirty_hi - res.dirty_lo + 1);
        const cudaError_t ce = cudaMemcpyAsync(b.dev_page_table + res.dirty_lo, b.host_page_table + res.dirty_lo,
                                               n_upload * sizeof(int32_t), cudaMemcpyHostToDevice, cs);
        if (ce != cudaSuccess) {
            err = std::string("shared_kv_pool: page_table H2D failed: ") + cudaGetErrorString(ce);
            return false;
        }
    }
    return true;
}

bool shared_kv_prepare_write(SessionState& s, int64_t pos0, int64_t n_tokens, void* stream, std::string& err) {
    if (!s.shared_kv) return true;
    return shared_kv_prepare_write(*s.shared_kv, pos0, n_tokens, stream, err);
}

#ifdef STRATA_Q4_OPT
bool shared_kv_prepare_write_batch(const SharedKvBatchWriteItem* items, int n_items, void* stream, std::string& err) {
    if (items == nullptr || n_items <= 0) return true;
#if defined(STRATA_USE_HIP) || defined(__HIPCC__) || defined(STRATA_HIP_GFX906) || defined(STRATA_GPU_METAL) || defined(STRATA_USE_SYCL)
    for (int i = 0; i < n_items; ++i) {
        if (items[i].binding != nullptr && items[i].n_tokens > 0 &&
            !shared_kv_prepare_write(*items[i].binding, items[i].pos0, items[i].n_tokens, stream, err)) {
            return false;
        }
    }
    return true;
#else
    SharedKvArena* common_arena = nullptr;
    int active_items = 0;
    for (int i = 0; i < n_items; ++i) {
        if (items[i].binding == nullptr || items[i].n_tokens <= 0 || !items[i].binding->arena) continue;
        SharedKvArena* ap = items[i].binding->arena.get();
        if (common_arena == nullptr) common_arena = ap;
        else if (common_arena != ap) {
            // Mixed arenas in one call: fall back cleanly per item.
            for (int j = 0; j < n_items; ++j) {
                if (items[j].binding != nullptr && items[j].n_tokens > 0 &&
                    !shared_kv_prepare_write(*items[j].binding, items[j].pos0, items[j].n_tokens, stream, err)) {
                    return false;
                }
            }
            return true;
        }
        ++active_items;
    }
    if (common_arena == nullptr || active_items == 0) return true;

    SharedKvArena& a = *common_arena;
    struct DirtyRange {
        SharedKvBinding* binding = nullptr;
        int64_t dirty_lo = 0;
        int64_t dirty_hi = -1;
    };
    std::vector<int32_t> all_fresh;
    std::vector<SharedKvCowCopy> all_cows;
    DirtyRange dirty_stack[64];
    std::vector<DirtyRange> dirty_heap;
    int n_dirty = 0;
    int64_t total_pt_entries = 0;
    bool planes_ready = false;
    bool prep_ok = true;
    {
        std::lock_guard<std::mutex> lk(a.mu);
        // Atomic read-only pre-flight pass: reject OOM or out-of-range before mutating ANY item's
        // host_page_table, refcounts, active_pages, or epochs (prevents mid-batch partial mutation).
        int64_t total_need = 0;
        for (int i = 0; i < n_items; ++i) {
            SharedKvBinding* bp = items[i].binding;
            const int64_t pos0 = items[i].pos0;
            const int64_t n_tokens = items[i].n_tokens;
            if (bp == nullptr || n_tokens <= 0 || !bp->arena) continue;
            const SharedKvBinding& b = *bp;
            if (pos0 < 0 || b.host_page_table == nullptr) {
                err = "shared_kv_pool: negative pos0 or null page_table";
                prep_ok = false;
                break;
            }
            const int64_t p1 = (pos0 + n_tokens - 1) / a.core.page_size;
            if (p1 >= b.max_pages) {
                err = "shared_kv_pool: logical page out of range";
                prep_ok = false;
                break;
            }
            const int64_t need = a.core.estimate_write_pages(b.host_page_table, b.max_pages, pos0, n_tokens);
            if (need < 0) {
                err = "shared_kv_pool: logical page out of range";
                prep_ok = false;
                break;
            }
            total_need += need;
        }
        if (prep_ok && total_need > (int64_t) a.core.free_list.size()) {
            err = "shared_kv_pool: out of physical pages (" + std::to_string(a.core.used_pages) + "/" +
                  std::to_string(a.core.total_pages) + " used, need " + std::to_string(total_need) +
                  "; increase STRATA_SHARED_KV_CELLS)";
            prep_ok = false;
        }
        for (int i = 0; prep_ok && i < n_items; ++i) {
            SharedKvBinding* bp = items[i].binding;
            const int64_t pos0 = items[i].pos0;
            const int64_t n_tokens = items[i].n_tokens;
            if (bp == nullptr || n_tokens <= 0 || !bp->arena) continue;
            SharedKvBinding& b = *bp;
            SharedKvPrepareResult res =
                a.core.prepare_write(b.host_page_table, b.max_pages, b.active_pages, pos0, n_tokens, err);
            if (!res.ok) {
                prep_ok = false;
                break;
            }
            const int64_t p0 = pos0 / a.page_size;
            const bool clamped = (p0 < b.cow_safe_prefix_pages);
            if (clamped) b.cow_safe_prefix_pages = p0;
            const bool prefix_mutated = clamped || !res.cow_copies.empty() || res.had_shared_split;
            if (prefix_mutated || res.dirty_hi >= res.dirty_lo || !res.fresh_pages.empty()) {
                ++b.pt_epoch;
                if (prefix_mutated) {
                    ++b.prefix_epoch;
                    ++a.prefix_cache_epoch;
                }
            }
            if (!res.fresh_pages.empty()) {
                all_fresh.insert(all_fresh.end(), res.fresh_pages.begin(), res.fresh_pages.end());
            }
            if (!res.cow_copies.empty()) {
                all_cows.insert(all_cows.end(), res.cow_copies.begin(), res.cow_copies.end());
            }
            if (res.dirty_hi >= res.dirty_lo && b.dev_page_table != nullptr) {
                DirtyRange dr;
                dr.binding = &b;
                dr.dirty_lo = res.dirty_lo;
                dr.dirty_hi = res.dirty_hi;
                if (n_dirty < 64 && dirty_heap.empty()) {
                    dirty_stack[n_dirty++] = dr;
                } else {
                    if (dirty_heap.empty()) {
                        dirty_heap.assign(dirty_stack, dirty_stack + n_dirty);
                    }
                    dirty_heap.push_back(dr);
                    ++n_dirty;
                }
                total_pt_entries += (res.dirty_hi - res.dirty_lo + 1);
            }
        }
        planes_ready = (a.dev_plane_bases != nullptr && a.dev_plane_pbytes != nullptr);
    }
    if (!prep_ok) return false;
    if (all_fresh.empty() && all_cows.empty() && n_dirty == 0) return true;

    const DirtyRange* dirty_ptr = dirty_heap.empty() ? dirty_stack : dirty_heap.data();
    const ScopedDevice on(a.device);
    cudaStream_t cs = static_cast<cudaStream_t>(stream);

    std::vector<SharedKvPhysRun> zero_runs;
    if (!all_fresh.empty()) {
        shared_kv_coalesce_phys_runs(std::move(all_fresh), zero_runs);
    }
    const int n_runs = (int) zero_runs.size();
    if (n_runs > 0 && !planes_ready) {
        if (!ensure_shared_kv_arena_planes(a, cs, err)) return false;
    }

    strata::kernels::SharedKvZeroRun stack_runs[64];
    std::vector<strata::kernels::SharedKvZeroRun> heap_runs;
    const strata::kernels::SharedKvZeroRun* run_ptr = nullptr;
    if (n_runs > 0) {
        if (n_runs <= 64) {
            for (int i = 0; i < n_runs; ++i) {
                stack_runs[i].phys_start = zero_runs[(size_t) i].phys_start;
                stack_runs[i].count = (int32_t) zero_runs[(size_t) i].count;
            }
            run_ptr = stack_runs;
        } else {
            heap_runs.resize((size_t) n_runs);
            for (int i = 0; i < n_runs; ++i) {
                heap_runs[(size_t) i].phys_start = zero_runs[(size_t) i].phys_start;
                heap_runs[(size_t) i].count = (int32_t) zero_runs[(size_t) i].count;
            }
            run_ptr = heap_runs.data();
        }
    }

    const bool fuse_pt = all_cows.empty() && total_pt_entries > 0 && total_pt_entries <= 8;
    strata::kernels::SharedKvPtUpdate pt_inline[8];
    int n_pt_inline = 0;
    if (fuse_pt) {
        for (int i = 0; i < n_dirty; ++i) {
            const DirtyRange& dr = dirty_ptr[i];
            for (int64_t p = dr.dirty_lo; p <= dr.dirty_hi; ++p) {
                pt_inline[n_pt_inline].dev_entry = dr.binding->dev_page_table + p;
                pt_inline[n_pt_inline].phys_page = dr.binding->host_page_table[p];
                ++n_pt_inline;
            }
        }
    }

    if (n_runs > 0 || n_pt_inline > 0) {
        if (!strata::kernels::shared_kv_zero_pages(a.dev_plane_bases, a.dev_plane_pbytes, a.n_active_planes,
                                                   run_ptr, n_runs,
                                                   n_pt_inline > 0 ? pt_inline : nullptr, n_pt_inline, cs)) {
            err = "shared_kv_pool: batch fused fresh page zero kernel launch failed";
            return false;
        }
    }

    for (const SharedKvCowCopy& cc : all_cows) {
        if (!copy_physical_page_d2d(a, cc.src, cc.dst, cs, err)) return false;
        if (cc.zero_tail_from > 0 && cc.zero_tail_from < a.page_size) {
            if (!zero_physical_page_tail(a, cc.dst, cc.zero_tail_from, cs, err)) return false;
        }
    }

    if (n_dirty > 0 && !fuse_pt) {
        if (total_pt_entries <= 8) {
            int n_pt_post = 0;
            for (int i = 0; i < n_dirty; ++i) {
                const DirtyRange& dr = dirty_ptr[i];
                for (int64_t p = dr.dirty_lo; p <= dr.dirty_hi; ++p) {
                    pt_inline[n_pt_post].dev_entry = dr.binding->dev_page_table + p;
                    pt_inline[n_pt_post].phys_page = dr.binding->host_page_table[p];
                    ++n_pt_post;
                }
            }
            if (!strata::kernels::shared_kv_zero_pages(nullptr, nullptr, 0u, nullptr, 0,
                                                       pt_inline, n_pt_post, cs)) {
                err = "shared_kv_pool: batch fused PT scatter kernel launch failed";
                return false;
            }
        } else {
            for (int i = 0; i < n_dirty; ++i) {
                const DirtyRange& dr = dirty_ptr[i];
                const size_t n_upload = (size_t) (dr.dirty_hi - dr.dirty_lo + 1);
                const cudaError_t ce = cudaMemcpyAsync(dr.binding->dev_page_table + dr.dirty_lo,
                                                       dr.binding->host_page_table + dr.dirty_lo,
                                                       n_upload * sizeof(int32_t), cudaMemcpyHostToDevice, cs);
                if (ce != cudaSuccess) {
                    err = std::string("shared_kv_pool: batch page_table H2D failed: ") + cudaGetErrorString(ce);
                    return false;
                }
            }
        }
    }
    return true;
#endif
}
#endif

bool shared_kv_share_prefix(SharedKvBinding& from, SharedKvBinding& to, int64_t upto_cells, void* stream,
                            std::string& err) {
    if (!from.arena || !to.arena || from.arena != to.arena) {
        err = "shared_kv_pool: share_prefix requires bindings on the same arena";
        return false;
    }
    if (&from == &to) return true;
    SharedKvArena& a = *from.arena;
    int64_t n_pages = 0;
    int64_t old_to_active = 0;
    {
        std::lock_guard<std::mutex> lk(a.mu);
        old_to_active = to.active_pages;
        if (!a.core.share_prefix(from.host_page_table, from.max_pages, to.host_page_table, to.max_pages,
                                 to.active_pages, upto_cells, n_pages, err))
            return false;
#ifdef STRATA_Q4_OPT
        // Floor to complete pages only: any partial boundary page (upto_cells % page_size != 0)
        // is strictly excluded from cross-slot shared-prefix dedup.
        const int64_t full_pages = upto_cells > 0 ? (upto_cells / a.page_size) : 0;
        to.cow_safe_prefix_pages = full_pages;
        if (full_pages > from.cow_safe_prefix_pages) from.cow_safe_prefix_pages = full_pages;
        ++from.pt_epoch;
        ++to.pt_epoch;
        ++from.prefix_epoch;
        ++to.prefix_epoch;
        ++a.prefix_cache_epoch;
#endif
    }
    const int64_t upload_pages = std::max<int64_t>(n_pages, old_to_active);
    if (upload_pages > 0) {
        const ScopedDevice on(a.device);
        const cudaError_t ce = cudaMemcpyAsync(to.dev_page_table, to.host_page_table,
                                               (size_t) std::min<int64_t>(upload_pages, to.max_pages) * sizeof(int32_t),
                                               cudaMemcpyHostToDevice, static_cast<cudaStream_t>(stream));
        if (ce != cudaSuccess) {
            err = std::string("shared_kv_pool: share_prefix page_table upload failed: ") + cudaGetErrorString(ce);
            return false;
        }
    }
    return true;
}

bool shared_kv_clone_prefix(SharedKvBinding& from, SharedKvBinding& to, int64_t upto_cells, void* stream,
                            std::string& err) {
    if (!from.arena || !to.arena || from.arena != to.arena) {
        err = "shared_kv_pool: clone_prefix requires bindings on the same arena";
        return false;
    }
    if (&from == &to) return true;
    SharedKvArena& a = *from.arena;
    std::vector<int32_t> src_pages, dst_pages;
    int64_t old_to_active = 0;
    {
        std::lock_guard<std::mutex> lk(a.mu);
        old_to_active = to.active_pages;
        if (!a.core.clone_prefix(from.host_page_table, from.max_pages, to.host_page_table, to.max_pages,
                                 to.active_pages, upto_cells, src_pages, dst_pages, err))
            return false;
#ifdef STRATA_Q4_OPT
        to.cow_safe_prefix_pages = 0;
        ++to.pt_epoch;
        ++to.prefix_epoch;
        ++a.prefix_cache_epoch;
#endif
    }
    const int64_t n_pages = (int64_t) src_pages.size();
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    if (no_hot_dev_sync_enabled() && n_pages > 0 && to.dev_page_table != nullptr) {
        const ScopedDevice on(a.device);
        cudaStream_t cs = static_cast<cudaStream_t>(stream);
        const int64_t upload_pages = std::max<int64_t>(n_pages, old_to_active);
        if (upload_pages > 0) {
            const cudaError_t ce = cudaMemcpyAsync(to.dev_page_table, to.host_page_table,
                                                   (size_t) std::min<int64_t>(upload_pages, to.max_pages) * sizeof(int32_t),
                                                   cudaMemcpyHostToDevice, cs);
            if (ce != cudaSuccess) {
                err = std::string("shared_kv_pool: clone_prefix page_table upload failed: ") + cudaGetErrorString(ce);
                return false;
            }
        }
        std::lock_guard<std::mutex> clk(a.clone_src_mu);
        bool src_buf_ok = true;
        if (a.clone_src_done_ev != nullptr) {
            if (cudaStreamWaitEvent(cs, static_cast<cudaEvent_t>(a.clone_src_done_ev), 0) != cudaSuccess) {
                (void) cudaGetLastError();
                src_buf_ok = false;
            }
        }
        if (src_buf_ok && (a.dev_clone_src_pages == nullptr || n_pages > a.dev_clone_src_cap)) {
            if (a.clone_src_done_ev != nullptr) {
                (void) cudaEventSynchronize(static_cast<cudaEvent_t>(a.clone_src_done_ev));
            }
            const int64_t new_cap = std::max<int64_t>(n_pages, std::max<int64_t>(a.dev_clone_src_cap * 2, 1024));
            if (a.dev_clone_src_pages != nullptr) {
                (void) cudaFree(a.dev_clone_src_pages);
                a.dev_clone_src_pages = nullptr;
                a.dev_clone_src_cap = 0;
            }
            if (cudaMalloc(reinterpret_cast<void**>(&a.dev_clone_src_pages), (size_t) new_cap * sizeof(int32_t)) == cudaSuccess) {
                a.dev_clone_src_cap = new_cap;
            } else {
                a.dev_clone_src_pages = nullptr;
                a.dev_clone_src_cap = 0;
                (void) cudaGetLastError();
                src_buf_ok = false;
            }
        }
        if (src_buf_ok && a.clone_src_done_ev == nullptr) {
            cudaEvent_t ev = nullptr;
            if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess) {
                a.clone_src_done_ev = static_cast<void*>(ev);
            } else {
                (void) cudaGetLastError();
            }
        }
        if (src_buf_ok && a.dev_clone_src_pages != nullptr) {
            const cudaError_t se = cudaMemcpyAsync(a.dev_clone_src_pages, src_pages.data(),
                                                   (size_t) n_pages * sizeof(int32_t), cudaMemcpyHostToDevice, cs);
            if (se == cudaSuccess) {
                std::string ptx_err;
                if (SharedKvBulkD2dPtx::launch_pairs(a, a.dev_clone_src_pages, to.dev_page_table,
                                                     static_cast<uint32_t>(n_pages), cs, ptx_err)) {
                    if (a.clone_src_done_ev != nullptr) {
                        (void) cudaEventRecord(static_cast<cudaEvent_t>(a.clone_src_done_ev), cs);
                    }
                    return true;
                }
            } else {
                (void) cudaGetLastError();
            }
        }
    }
#endif
    std::vector<SharedKvCopyRun> runs;
    shared_kv_coalesce_copy_runs(src_pages, dst_pages, runs);

    const ScopedDevice on(a.device);
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    for (int64_t l = 0; l < a.n_qsa_layers; ++l) {
        for (int arr = 0; arr < 5; ++arr) {
            const size_t pb = a.array_page_bytes[arr];
            if (pb == 0) continue;
            uint8_t* base = static_cast<uint8_t*>(a.layer_array_ptr(l, arr));
            if (base == nullptr) continue;
            for (const SharedKvCopyRun& r : runs) {
                const cudaError_t ce = cudaMemcpyAsync(base + (size_t) r.dst_start * pb,
                                                       base + (size_t) r.src_start * pb,
                                                       (size_t) r.count * pb, cudaMemcpyDeviceToDevice, cs);
                if (ce != cudaSuccess) {
                    err = std::string("shared_kv_pool: clone_prefix D2D failed: ") + cudaGetErrorString(ce);
                    return false;
                }
            }
        }
    }
    const int64_t upload_pages = std::max<int64_t>(n_pages, old_to_active);
    if (upload_pages > 0) {
        const cudaError_t ce = cudaMemcpyAsync(to.dev_page_table, to.host_page_table,
                                               (size_t) std::min<int64_t>(upload_pages, to.max_pages) * sizeof(int32_t),
                                               cudaMemcpyHostToDevice, cs);
        if (ce != cudaSuccess) {
            err = std::string("shared_kv_pool: clone_prefix page_table upload failed: ") + cudaGetErrorString(ce);
            return false;
        }
    }
    return true;
}

#ifdef STRATA_Q4_OPT
int32_t shared_kv_exclusive_phys_page(const SharedKvBinding& b, int64_t logical_page) {
    if (!b.arena || b.host_page_table == nullptr || logical_page < 0 || logical_page >= b.max_pages) return -1;
    SharedKvArena& a = *b.arena;
    std::lock_guard<std::mutex> lk(a.mu);
    const int32_t cand = b.host_page_table[logical_page];
    if (cand >= 0 && (size_t) cand < a.core.refcount.size() && a.core.refcount[(size_t) cand] == 1u) {
        return cand;
    }
    return -1;
}

void shared_kv_fill_prefix_dedup_meta(const std::vector<SessionState*>& slots,
                                      const int64_t* row_pos,
                                      strata::kernels::BatchStepMeta& m,
                                      int64_t min_blocks) {
    m.n_prefix_groups = 0;
    for (int t = 0; t < strata::kernels::kBatchMaxRows; ++t) m.row_shared_blocks[t] = 0;
    if (m.n_runs < 2 || slots.empty() || row_pos == nullptr) return;
    if (min_blocks < 1) min_blocks = 1;

    struct RunCand {
        int run_idx = -1;
        int slot = -1;
        SharedKvArena* arena = nullptr;
        const SharedKvBinding* bind = nullptr;
        int32_t p0_phys = -1;
        int64_t b_comm = 0;
    };
    RunCand cands[strata::kernels::kBatchMaxRuns]{};
    int n_cand = 0;
    const int n_runs = std::min<int>(m.n_runs, strata::kernels::kBatchMaxRuns);
    for (int r = 0; r < n_runs; ++r) {
        const int si = m.run_slot[r];
        const int first = m.run_first[r];
        const int ntok = m.run_ntok[r];
        if (si < 0 || si >= (int) slots.size() || slots[(size_t) si] == nullptr || ntok <= 0) continue;
        const SessionState& sx = *slots[(size_t) si];
        if (!sx.shared_kv || !sx.shared_kv->arena || sx.shared_kv->host_page_table == nullptr) continue;
        const SharedKvBinding& b = *sx.shared_kv;
        if (b.active_pages < min_blocks || b.cow_safe_prefix_pages < min_blocks) continue;
        const int64_t b_comm = row_pos[first] / b.arena->page_size;
        if (b_comm < min_blocks) continue;
        const int32_t p0 = b.host_page_table[0];
        if (p0 < 0) continue;
        cands[n_cand++] = {r, si, b.arena.get(), &b, p0, b_comm};
    }
    if (n_cand < 2) return;

    bool used[strata::kernels::kBatchMaxRuns]{};
    int flat_off = 0;
    for (int i = 0; i < n_cand && m.n_prefix_groups < strata::kernels::kBatchMaxRuns; ++i) {
        if (used[i]) continue;
        int grp[strata::kernels::kBatchMaxRuns];
        int g_n = 0;
        grp[g_n++] = i;
        for (int j = i + 1; j < n_cand; ++j) {
            if (!used[j] && cands[j].arena == cands[i].arena && cands[j].p0_phys == cands[i].p0_phys) {
                bool dup_slot = false;
                for (int k = 0; k < g_n; ++k) {
                    if (cands[grp[k]].slot == cands[j].slot) {
                        dup_slot = true;
                        break;
                    }
                }
                if (!dup_slot) grp[g_n++] = j;
            }
        }
        if (g_n < 2) continue;
        for (int k = 0; k < g_n; ++k) used[grp[k]] = true;

        SharedKvArena& arena = *cands[i].arena;
        const bool use_prefix_epoch = shared_kv_prefix_epoch_enabled();
        int64_t shared_blocks = 0;
        {
            std::lock_guard<std::mutex> lk(arena.mu);
            int64_t l_cap = INT64_MAX;
            uint64_t sig = 14695981039346656037ull;
            auto mix = [&](uint64_t v) {
                sig ^= v;
                sig *= 1099511628211ull;
            };
            mix(arena.prefix_cache_epoch);
            mix((uint64_t) g_n);
            for (int k = 0; k < g_n; ++k) {
                const RunCand& rc = cands[grp[k]];
                const int64_t lim = std::min<int64_t>({rc.bind->cow_safe_prefix_pages, rc.bind->active_pages, rc.b_comm});
                if (lim < l_cap) l_cap = lim;
                mix((uint64_t) rc.slot);
                mix(use_prefix_epoch ? rc.bind->prefix_epoch : rc.bind->pt_epoch);
                mix((uint64_t) lim);
            }
            if (l_cap >= min_blocks) {
                bool hit = false;
                for (size_t ci = 0; ci < SharedKvArena::kPrefixLenCacheSize; ++ci) {
                    if (arena.prefix_len_cache[ci].sig == sig) {
                        shared_blocks = arena.prefix_len_cache[ci].len;
                        hit = true;
                        break;
                    }
                }
                if (hit) {
                    ++arena.prefix_len_cache_hits;
                } else {
                    ++arena.prefix_len_cache_misses;
                    const int32_t* leader_pt = cands[grp[0]].bind->host_page_table;
                    const size_t rc_sz = arena.core.refcount.size();
                    const uint32_t min_rc = (uint32_t) g_n;
                    int64_t p = 0;
                    for (; p < l_cap; ++p) {
                        const int32_t phys = leader_pt[p];
                        if (phys < 0 || (size_t) phys >= rc_sz || arena.core.refcount[(size_t) phys] < min_rc) break;
                        bool all_match = true;
                        for (int k = 1; k < g_n; ++k) {
                            if (cands[grp[k]].bind->host_page_table[p] != phys) {
                                all_match = false;
                                break;
                            }
                        }
                        if (!all_match) break;
                    }
                    shared_blocks = p;
                    arena.prefix_len_cache[arena.prefix_len_cache_next] = {sig, shared_blocks};
                    arena.prefix_len_cache_next = (arena.prefix_len_cache_next + 1) % SharedKvArena::kPrefixLenCacheSize;
                }
            }
        }
        if (shared_blocks < min_blocks) continue;

        const int g_idx = m.n_prefix_groups++;
        m.pgrp_leader_slot[g_idx] = cands[grp[0]].slot;
        m.pgrp_shared_blocks[g_idx] = (int32_t) shared_blocks;
        m.pgrp_row_off[g_idx] = flat_off;
        int n_rows_g = 0;
        for (int k = 0; k < g_n; ++k) {
            const int r = cands[grp[k]].run_idx;
            const int first = m.run_first[r];
            const int ntok = m.run_ntok[r];
            for (int t = first; t < first + ntok && flat_off < strata::kernels::kBatchMaxRows; ++t) {
                m.pgrp_rows[flat_off++] = t;
                m.row_shared_blocks[t] = (int32_t) shared_blocks;
                ++n_rows_g;
            }
        }
        m.pgrp_n_rows[g_idx] = n_rows_g;
    }
}
#endif

bool shared_kv_zero_partial_page_tail(const SharedKvBinding& b, int64_t local_layer, int64_t L, void* stream,
                                      std::string& err) {
    if (!b.arena || L < 0) return true;
    SharedKvArena& a = *b.arena;
    const int64_t ps = a.page_size;
    const int64_t rem = L % ps;
    if (rem == 0) return true;
    const int64_t logical_p = L / ps;
    if (logical_p >= b.max_pages) return true;

    int32_t phys = -1;
    {
        std::lock_guard<std::mutex> lk(a.mu);
        const int32_t cand = b.host_page_table[logical_p];
        // Never mutate a page shared with another slot (refcount > 1).
        if (cand >= 0 && (size_t) cand < a.core.refcount.size() && a.core.refcount[(size_t) cand] == 1u) {
            phys = cand;
        }
    }
    if (phys < 0) return true;

    const ScopedDevice on(a.device);
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const int64_t kh = a.n_head_kv;
    const size_t page_rows = (size_t) kh * (size_t) ps;
    for (int arr = 0; arr < a.n_kv_arrays; ++arr) {
        const size_t pb = a.array_page_bytes[arr];
        if (pb == 0 || page_rows == 0) continue;
        const size_t row_bytes = pb / page_rows;
        uint8_t* base = static_cast<uint8_t*>(a.layer_array_ptr(local_layer, arr));
        if (base == nullptr) continue;
        for (int64_t h = 0; h < kh; ++h) {
            const size_t row = (size_t) ((phys * kh + h) * ps + rem);
            const cudaError_t ce = cudaMemsetAsync(base + row * row_bytes, 0,
                                                   (size_t) (ps - rem) * row_bytes, cs);
            if (ce != cudaSuccess) {
                err = std::string("shared_kv_pool: partial tail zero failed: ") + cudaGetErrorString(ce);
                return false;
            }
        }
    }
    // Clear incomplete block's co-paged idx_pooled row on exclusively owned page.
    const size_t idx_pb = a.array_page_bytes[kSharedKvIdxPooledArray];
    if (idx_pb > 0) {
        uint8_t* idx_base = static_cast<uint8_t*>(a.layer_array_ptr(local_layer, kSharedKvIdxPooledArray));
        if (idx_base != nullptr) {
            const cudaError_t ce = cudaMemsetAsync(idx_base + (size_t) phys * idx_pb, 0, idx_pb, cs);
            if (ce != cudaSuccess) {
                err = std::string("shared_kv_pool: partial idx_pooled zero failed: ") + cudaGetErrorString(ce);
                return false;
            }
        }
    }
    return true;
}

bool shared_kv_upload_gdn_paced(void* dev_dst, const void* host_src, size_t total_bytes, void* stream,
                                std::string& err, size_t max_slice_bytes) {
    if (total_bytes == 0) return true;
    if (dev_dst == nullptr || host_src == nullptr) {
        err = "shared_kv_pool: null buffer in paced GDN upload";
        return false;
    }
    const size_t slice = max_slice_bytes > 0 ? max_slice_bytes : kSharedKvGdnPacedSliceBytes;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    uint8_t* dst = static_cast<uint8_t*>(dev_dst);
    const uint8_t* src = static_cast<const uint8_t*>(host_src);
    size_t off = 0;
    while (off < total_bytes) {
        const size_t n = std::min<size_t>(slice, total_bytes - off);
        const cudaError_t ce = cudaMemcpyAsync(dst + off, src + off, n, cudaMemcpyHostToDevice, cs);
        if (ce != cudaSuccess) {
            err = std::string("shared_kv_pool: paced GDN H2D failed: ") + cudaGetErrorString(ce);
            return false;
        }
        off += n;
    }
    return true;
}

bool shared_kv_tier0_capture_stage(const SessionState& s, const ModelGeometry& g, int64_t prefix_tokens, int device,
                                   void* stream, SharedKvTier0StageAnchor& out, std::string& err) {
    if (!s.shared_kv || !s.shared_kv->arena || prefix_tokens <= 0) {
        err = "shared_kv_pool: tier0 capture requires active shared_kv binding";
        return false;
    }
    SharedKvBinding& b = *s.shared_kv;
    SharedKvArena& a = *b.arena;
    out = SharedKvTier0StageAnchor{};
    out.device = device;
    out.prefix_tokens = prefix_tokens;
    {
        std::lock_guard<std::mutex> lk(a.mu);
        if (!a.core.snapshot_pages(b.host_page_table, b.max_pages, prefix_tokens,
                                   out.phys_pages, out.page_gens, err)) {
            return false;
        }
    }

    const ScopedDevice on(device);
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const uint64_t gdn_bytes = gdn_state_bytes_for_stage(s, g);
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    if (tier0_pinned_async_enabled() && device >= 0 && device < Tier0PinnedPool::kMaxDevs &&
        s.qsa_alloc >= 0 && s.qsa_alloc <= 64) {
        const strata::kernels::QsaShapes qs = qsa_shapes(g);
        const size_t tail_bytes = (size_t) (qs.idx_block - 1) * (size_t) qs.idx_dim * sizeof(float);
        const size_t dead_bytes = (size_t) qs.idx_dim * sizeof(float);
        const size_t gdn_sz = (gdn_bytes > 0 && s.gdn_state != nullptr) ? (size_t) gdn_bytes : 0u;
        const size_t ple_sz = (s.ple_hist != nullptr) ? (size_t) ple_hist_bytes_for_stage() : 0u;
        const size_t gdn_off = 0u;
        const size_t tail_off = (size_t) align256(gdn_off + gdn_sz);
        const size_t dead_off = (size_t) align256(tail_off + (size_t) s.qsa_alloc * tail_bytes);
        const size_t bpos_off = (size_t) align256(dead_off + (size_t) s.qsa_alloc * dead_bytes);
        const size_t ple_off = (size_t) align256(bpos_off + (size_t) s.qsa_alloc * sizeof(int32_t));
        const size_t total_payload = (size_t) align256(ple_off + ple_sz);
        if (total_payload > 0) {
            Tier0PinnedPool& pool = Tier0PinnedPool::instance();
            Tier0PinnedPool::PerGpu& pg = pool.gpus[device];
            std::lock_guard<std::mutex> plk(pg.mu);
            if (!pool.ensure_init_locked(pg, device, total_payload, Tier0PinnedPool::kDefaultSlabBytes,
                                         /*count_as_runtime=*/true, err)) {
                return false;
            }
            int32_t slot_idx = -1;
            if (!pool.alloc_slot_locked(pg, device, total_payload, slot_idx, err)) {
                return false;
            }
            Tier0PinnedPool::Slot& sl = *pg.slots[(size_t) slot_idx];
            const int buf = pg.next_tmp_buf;
            pg.next_tmp_buf ^= 1;
            uint8_t* tmp_base = static_cast<uint8_t*>(pg.tmp_dev[buf]);

            // Gate double-buffered tmp_dev[buf] reuse on prior D2H completion (GPU-side, 0 CPU stall).
            if (pg.tmp_in_use[buf]) {
                const cudaError_t we = cudaStreamWaitEvent(cs, pg.ev_d2h_done[buf], 0);
                if (we != cudaSuccess) {
                    sl.leased = false;
                    err = std::string("shared_kv_pool: tier0 tmp_dev reuse wait failed: ") + cudaGetErrorString(we);
                    return false;
                }
            }
            // Stage GDN active state into tmp_dev[buf] on compute stream cs (0 runtime cudaMalloc/cudaFree!).
            if (gdn_sz > 0) {
                if (s.gdn_alloc > 0 && s.gdn_bf16_parity == nullptr &&
                    s.gdn_t2_parity != nullptr && s.gdn_state_alt != nullptr) {
                    const int64_t ssm_elems = (int64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
                    const int64_t layer_stride = ssm_elems + (int64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
                    strata::kernels::gdn_state_t2_active_copy(
                        s.gdn_state, s.gdn_state_alt, s.gdn_t2_parity,
                        reinterpret_cast<float*>(tmp_base + gdn_off),
                        s.gdn_alloc, ssm_elems, layer_stride, cs);
                    const cudaError_t ke = cudaGetLastError();
                    if (ke != cudaSuccess) {
                        sl.leased = false;
                        err = std::string("shared_kv_pool: tier0 GDN active gather failed: ") + cudaGetErrorString(ke);
                        return false;
                    }
                } else {
                    const cudaError_t ce = cudaMemcpyAsync(tmp_base + gdn_off, s.gdn_state, gdn_sz,
                                                           cudaMemcpyDeviceToDevice, cs);
                    if (ce != cudaSuccess) {
                        sl.leased = false;
                        err = std::string("shared_kv_pool: tier0 GDN D2D stage failed: ") + cudaGetErrorString(ce);
                        return false;
                    }
                }
            }
            // Pack QSA indexer metadata + PLE hist into the same tmp_dev[buf] slab via fast on-GPU D2D.
            uint64_t tail_mask = 0, dead_mask = 0, bpos_mask = 0;
            for (int64_t j = 0; j < s.qsa_alloc; ++j) {
                const QsaState& st = s.qsa_states[s.qsa_ord0 + j];
                if (st.idx_tail != nullptr) {
                    const cudaError_t ce = cudaMemcpyAsync(tmp_base + tail_off + (size_t) j * tail_bytes,
                                                           st.idx_tail, tail_bytes, cudaMemcpyDeviceToDevice, cs);
                    if (ce != cudaSuccess) {
                        sl.leased = false;
                        err = std::string("shared_kv_pool: tier0 idx_tail D2D stage failed: ") + cudaGetErrorString(ce);
                        return false;
                    }
                    tail_mask |= (1ull << j);
                }
                if (st.idx_dead != nullptr) {
                    const cudaError_t ce = cudaMemcpyAsync(tmp_base + dead_off + (size_t) j * dead_bytes,
                                                           st.idx_dead, dead_bytes, cudaMemcpyDeviceToDevice, cs);
                    if (ce != cudaSuccess) {
                        sl.leased = false;
                        err = std::string("shared_kv_pool: tier0 idx_dead D2D stage failed: ") + cudaGetErrorString(ce);
                        return false;
                    }
                    dead_mask |= (1ull << j);
                }
                if (st.idx_block_pos != nullptr) {
                    const cudaError_t ce = cudaMemcpyAsync(tmp_base + bpos_off + (size_t) j * sizeof(int32_t),
                                                           st.idx_block_pos, sizeof(int32_t),
                                                           cudaMemcpyDeviceToDevice, cs);
                    if (ce != cudaSuccess) {
                        sl.leased = false;
                        err = std::string("shared_kv_pool: tier0 idx_block_pos D2D stage failed: ") + cudaGetErrorString(ce);
                        return false;
                    }
                    bpos_mask |= (1ull << j);
                }
            }
            if (ple_sz > 0) {
                const cudaError_t ce = cudaMemcpyAsync(tmp_base + ple_off, s.ple_hist, ple_sz,
                                                       cudaMemcpyDeviceToDevice, cs);
                if (ce != cudaSuccess) {
                    sl.leased = false;
                    err = std::string("shared_kv_pool: tier0 ple_hist D2D stage failed: ") + cudaGetErrorString(ce);
                    return false;
                }
            }
            // Hand off tmp_dev[buf] -> low-priority async D2H stream with 1 single pinned DMA transfer (0 CPU sync!).
            bool d2h_queued = false;
            cudaError_t ce = cudaEventRecord(pg.ev_compute_ready[buf], cs);
            if (ce == cudaSuccess) ce = cudaStreamWaitEvent(pg.d2h_stream, pg.ev_compute_ready[buf], 0);
            if (ce == cudaSuccess) {
                ce = cudaMemcpyAsync(sl.host_ptr, tmp_base, total_payload, cudaMemcpyDeviceToHost, pg.d2h_stream);
                if (ce == cudaSuccess) d2h_queued = true;
            }
            if (ce == cudaSuccess) ce = cudaEventRecord(pg.ev_d2h_done[buf], pg.d2h_stream);
            if (ce == cudaSuccess) ce = cudaEventRecord(sl.ready_ev, pg.d2h_stream);
            if (ce != cudaSuccess) {
                if (d2h_queued && pg.d2h_stream != nullptr) {
                    (void) cudaStreamSynchronize(pg.d2h_stream);
                }
                sl.leased = false;
                err = std::string("shared_kv_pool: tier0 pinned async D2H enqueue failed: ") + cudaGetErrorString(ce);
                return false;
            }
            {
                std::lock_guard<std::mutex> elk(sl.ev_mu);
                sl.d2h_inflight = true;
                sl.dma_inflight_refs.fetch_add(1, std::memory_order_acq_rel);
            }
            pg.tmp_in_use[buf] = true;
            ++pg.capture_count;

            auto lease = std::make_shared<SharedKvTier0PinnedLease>();
            lease->device = device;
            lease->host_ptr = sl.host_ptr;
            lease->payload_bytes = total_payload;
            lease->gdn_bytes = gdn_sz;
            lease->ple_bytes = ple_sz;
            lease->tail_bytes = tail_bytes;
            lease->dead_bytes = dead_bytes;
            lease->gdn_off = gdn_off;
            lease->tail_off = tail_off;
            lease->dead_off = dead_off;
            lease->bpos_off = bpos_off;
            lease->ple_off = ple_off;
            lease->qsa_alloc = s.qsa_alloc;
            lease->qsa_tail_mask = tail_mask;
            lease->qsa_dead_mask = dead_mask;
            lease->qsa_bpos_mask = bpos_mask;
            lease->ready_ev = static_cast<void*>(sl.ready_ev);
            lease->pool_owner = static_cast<void*>(&pg);
            lease->slot_idx = slot_idx;
            lease->release_fn = &Tier0PinnedPool::lease_release_cb;
            lease->refs_fn = &Tier0PinnedPool::lease_refs_cb;
            lease->ready_fn = &Tier0PinnedPool::lease_ready_cb;
            lease->wait_host_fn = &Tier0PinnedPool::lease_wait_host_cb;
            out.pinned_lease = std::move(lease);
            return true;
        }
    }
#endif
    if (gdn_bytes > 0 && s.gdn_state != nullptr) {
        out.gdn_state.resize((size_t) gdn_bytes);
#ifdef STRATA_Q4_OPT
        if (s.gdn_alloc > 0 && s.gdn_bf16_parity == nullptr &&
            s.gdn_t2_parity != nullptr && s.gdn_state_alt != nullptr) {
            void* tmp_dev = nullptr;
            const cudaError_t ae = cudaMalloc(&tmp_dev, (size_t) gdn_bytes);
            if (ae != cudaSuccess) {
                err = std::string("shared_kv_pool: tier0 GDN active temp alloc failed: ") + cudaGetErrorString(ae);
                return false;
            }
            const int64_t ssm_elems = (int64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
            const int64_t layer_stride = ssm_elems + (int64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
            strata::kernels::gdn_state_t2_active_copy(
                s.gdn_state, s.gdn_state_alt, s.gdn_t2_parity, static_cast<float*>(tmp_dev),
                s.gdn_alloc, ssm_elems, layer_stride, cs);
            const cudaError_t ke = cudaGetLastError();
            cudaError_t ce = (ke == cudaSuccess)
                ? cudaMemcpyAsync(out.gdn_state.data(), tmp_dev, (size_t) gdn_bytes, cudaMemcpyDeviceToHost, cs)
                : ke;
            if (ce == cudaSuccess) ce = cudaStreamSynchronize(cs);
            (void) cudaFree(tmp_dev);
            if (ce != cudaSuccess) {
                err = std::string("shared_kv_pool: tier0 GDN active D2H failed: ") + cudaGetErrorString(ce);
                return false;
            }
        } else {
            const cudaError_t ce = cudaMemcpyAsync(out.gdn_state.data(), s.gdn_state, (size_t) gdn_bytes,
                                                   cudaMemcpyDeviceToHost, cs);
            if (ce != cudaSuccess) {
                err = std::string("shared_kv_pool: tier0 GDN D2H failed: ") + cudaGetErrorString(ce);
                return false;
            }
        }
#else
        const cudaError_t ce = cudaMemcpyAsync(out.gdn_state.data(), s.gdn_state, (size_t) gdn_bytes,
                                               cudaMemcpyDeviceToHost, cs);
        if (ce != cudaSuccess) {
            err = std::string("shared_kv_pool: tier0 GDN D2H failed: ") + cudaGetErrorString(ce);
            return false;
        }
#endif
    }
    const strata::kernels::QsaShapes qs = qsa_shapes(g);
    const size_t tail_bytes = (size_t) (qs.idx_block - 1) * (size_t) qs.idx_dim * sizeof(float);
    const size_t dead_bytes = (size_t) qs.idx_dim * sizeof(float);
    out.qsa_idx_tail.resize((size_t) s.qsa_alloc);
    out.qsa_idx_dead.resize((size_t) s.qsa_alloc);
    out.qsa_idx_block_pos.resize((size_t) s.qsa_alloc, 0);
    for (int64_t j = 0; j < s.qsa_alloc; ++j) {
        const QsaState& st = s.qsa_states[s.qsa_ord0 + j];
        if (st.idx_tail != nullptr) {
            out.qsa_idx_tail[(size_t) j].resize(tail_bytes);
            const cudaError_t ce = cudaMemcpyAsync(out.qsa_idx_tail[(size_t) j].data(), st.idx_tail, tail_bytes,
                                                   cudaMemcpyDeviceToHost, cs);
            if (ce != cudaSuccess) {
                err = std::string("shared_kv_pool: tier0 idx_tail D2H failed: ") + cudaGetErrorString(ce);
                return false;
            }
        }
        if (st.idx_dead != nullptr) {
            out.qsa_idx_dead[(size_t) j].resize(dead_bytes);
            const cudaError_t ce = cudaMemcpyAsync(out.qsa_idx_dead[(size_t) j].data(), st.idx_dead, dead_bytes,
                                                   cudaMemcpyDeviceToHost, cs);
            if (ce != cudaSuccess) {
                err = std::string("shared_kv_pool: tier0 idx_dead D2H failed: ") + cudaGetErrorString(ce);
                return false;
            }
        }
        if (st.idx_block_pos != nullptr) {
            const cudaError_t ce = cudaMemcpyAsync(&out.qsa_idx_block_pos[(size_t) j], st.idx_block_pos,
                                                   sizeof(int32_t), cudaMemcpyDeviceToHost, cs);
            if (ce != cudaSuccess) {
                err = std::string("shared_kv_pool: tier0 idx_block_pos D2H failed: ") + cudaGetErrorString(ce);
                return false;
            }
        }
    }
    if (s.ple_hist != nullptr) {
        const uint64_t pb = ple_hist_bytes_for_stage();
        out.ple_hist.resize((size_t) pb);
        const cudaError_t ce = cudaMemcpyAsync(out.ple_hist.data(), s.ple_hist, (size_t) pb,
                                               cudaMemcpyDeviceToHost, cs);
        if (ce != cudaSuccess) {
            err = std::string("shared_kv_pool: tier0 ple_hist D2H failed: ") + cudaGetErrorString(ce);
            return false;
        }
    }
    const cudaError_t se = cudaStreamSynchronize(cs);
    if (se != cudaSuccess) {
        err = std::string("shared_kv_pool: tier0 capture sync failed: ") + cudaGetErrorString(se);
        return false;
    }
    return true;
}

#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
SharedKvBasePin::SharedKvBasePin(SharedKvBasePin&& o) noexcept
    : arena(std::move(o.arena)),
      phys_pages(std::move(o.phys_pages)),
      prefix_tokens(o.prefix_tokens),
      device(o.device),
      ready_event(o.ready_event) {
    o.prefix_tokens = 0;
    o.device = -1;
    o.ready_event = nullptr;
}

SharedKvBasePin& SharedKvBasePin::operator=(SharedKvBasePin&& o) noexcept {
    if (this == &o) return *this;
    release();
    arena = std::move(o.arena);
    phys_pages = std::move(o.phys_pages);
    prefix_tokens = o.prefix_tokens;
    device = o.device;
    ready_event = o.ready_event;
    o.prefix_tokens = 0;
    o.device = -1;
    o.ready_event = nullptr;
    return *this;
}

void SharedKvBasePin::release() noexcept {
    if (ready_event != nullptr) {
        if (device >= 0) {
            const ScopedDevice on(device);
            (void) cudaEventDestroy(static_cast<cudaEvent_t>(ready_event));
            (void) cudaGetLastError();
        } else {
            (void) cudaEventDestroy(static_cast<cudaEvent_t>(ready_event));
            (void) cudaGetLastError();
        }
        ready_event = nullptr;
    }
    if (arena != nullptr && !phys_pages.empty()) {
        std::lock_guard<std::mutex> lk(arena->mu);
        arena->core.unpin_pages(phys_pages);
        ++arena->prefix_cache_epoch;
    }
    phys_pages.clear();
    arena.reset();
    prefix_tokens = 0;
    device = -1;
}

bool shared_kv_pin_prefix(const SessionState& s, int64_t prefix_tokens, void* compute_stream,
                          SharedKvBasePin& out, std::string& err) {
    out.release();
    if (!s.shared_kv || !s.shared_kv->arena || prefix_tokens <= 0) {
        err = "shared_kv_pool: pin_prefix requires active shared_kv binding and positive prefix_tokens";
        return false;
    }
    const SharedKvBinding& b = *s.shared_kv;
    std::shared_ptr<SharedKvArena> arena = b.arena;
    std::vector<int32_t> pinned;
    {
        std::lock_guard<std::mutex> lk(arena->mu);
        if (!arena->core.pin_pages(b.host_page_table, b.max_pages, prefix_tokens, pinned, err)) {
            return false;
        }
    }
    out.arena = std::move(arena);
    out.phys_pages = std::move(pinned);
    out.prefix_tokens = prefix_tokens;
    out.device = out.arena->device;

    const ScopedDevice on(out.device);
    cudaEvent_t ev = nullptr;
    cudaError_t ce = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
    if (ce != cudaSuccess) {
        err = std::string("shared_kv_pool: pin_prefix event create failed: ") + cudaGetErrorString(ce);
        out.release();
        return false;
    }
    ce = cudaEventRecord(ev, static_cast<cudaStream_t>(compute_stream));
    if (ce != cudaSuccess) {
        (void) cudaEventDestroy(ev);
        (void) cudaGetLastError();
        err = std::string("shared_kv_pool: pin_prefix event record failed: ") + cudaGetErrorString(ce);
        out.release();
        return false;
    }
    out.ready_event = static_cast<void*>(ev);
    return true;
}

bool shared_kv_save_pinned_layer_array(
    const SharedKvArena& arena, const std::vector<int32_t>& phys_pages, int64_t local_layer,
    int array_idx, int64_t n_pages,
    const std::function<bool(size_t logical_off, const void* dev_src, size_t bytes)>& emit,
    std::string& err) {
    if (array_idx < 0 || array_idx >= 5 || n_pages <= 0) return true;
    if ((int64_t) phys_pages.size() < n_pages) {
        err = "shared_kv_pool: pinned page table shorter than requested n_pages";
        return false;
    }
    const size_t pb = arena.array_page_bytes[array_idx];
    const uint8_t* base = static_cast<const uint8_t*>(arena.layer_array_ptr(local_layer, array_idx));
    if (pb == 0 || base == nullptr) return true;
    std::vector<SharedKvPageRun> runs;
    if (!shared_kv_coalesce_runs(phys_pages.data(), n_pages, runs, err)) return false;
    for (const SharedKvPageRun& r : runs) {
        if (!emit((size_t) r.logical_start * pb, base + (size_t) r.phys_start * pb, (size_t) r.count * pb))
            return false;
    }
    return true;
}
#endif

bool shared_kv_tier0_attach_stage(const SharedKvTier0StageAnchor& anchor, SessionState& dst, const ModelGeometry& g,
                                  void* stream, std::string& err, size_t max_slice_bytes) {
    if (!dst.shared_kv || !dst.shared_kv->arena || anchor.phys_pages.empty()) {
        return false;
    }
    const uint64_t gdn_bytes = gdn_state_bytes_for_stage(dst, g);
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    const size_t anchor_gdn_bytes = anchor.pinned_lease ? anchor.pinned_lease->gdn_bytes : anchor.gdn_state.size();
    if (gdn_bytes > 0 && (dst.gdn_state == nullptr || anchor_gdn_bytes != (size_t) gdn_bytes)) {
        err = "shared_kv_pool: tier0 anchor GDN state size mismatch (expected " +
              std::to_string(gdn_bytes) + ", got " + std::to_string(anchor_gdn_bytes) + ")";
        return false;
    }
#else
    if (gdn_bytes > 0 && (dst.gdn_state == nullptr || anchor.gdn_state.size() != (size_t) gdn_bytes)) {
        err = "shared_kv_pool: tier0 anchor GDN state size mismatch (expected " +
              std::to_string(gdn_bytes) + ", got " + std::to_string(anchor.gdn_state.size()) + ")";
        return false;
    }
#endif
    SharedKvBinding& b = *dst.shared_kv;
    SharedKvArena& a = *b.arena;
    int64_t n_pages = 0;
    int64_t old_active = 0;
    {
        std::lock_guard<std::mutex> lk(a.mu);
        old_active = b.active_pages;
        if (!a.core.attach_snapshot_pages(anchor.phys_pages, anchor.page_gens,
                                          b.host_page_table, b.max_pages, b.active_pages, n_pages, err)) {
            return false;
        }
#ifdef STRATA_Q4_OPT
        b.cow_safe_prefix_pages = anchor.prefix_tokens > 0 ? (anchor.prefix_tokens / a.page_size) : 0;
        ++b.pt_epoch;
        ++b.prefix_epoch;
        ++a.prefix_cache_epoch;
#endif
    }
    const ScopedDevice on(a.device);
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const int64_t upload_pages = std::max<int64_t>(n_pages, old_active);
    if (upload_pages > 0) {
        const cudaError_t ce = cudaMemcpyAsync(b.dev_page_table, b.host_page_table,
                                               (size_t) std::min<int64_t>(upload_pages, b.max_pages) * sizeof(int32_t),
                                               cudaMemcpyHostToDevice, cs);
        if (ce != cudaSuccess) {
            err = std::string("shared_kv_pool: tier0 page_table upload failed: ") + cudaGetErrorString(ce);
            return false;
        }
    }
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    if (anchor.pinned_lease != nullptr && anchor.pinned_lease->host_ptr != nullptr) {
        const SharedKvTier0PinnedLease& lease = *anchor.pinned_lease;
        // Restore stream waits on slot.ready_ev so sibling never reads half-DMA'd pinned RAM.
        if (lease.ready_ev != nullptr) {
            const cudaError_t we = cudaStreamWaitEvent(cs, static_cast<cudaEvent_t>(lease.ready_ev), 0);
            if (we != cudaSuccess) {
                err = std::string("shared_kv_pool: tier0 attach ready_ev wait failed: ") + cudaGetErrorString(we);
                return false;
            }
        }
        bool h2d_queued = false;
        bool h2d_recorded = false;
        struct LeaseH2dGuard {
            const SharedKvTier0PinnedLease& lease;
            cudaStream_t cs;
            bool& queued;
            bool& recorded;
            ~LeaseH2dGuard() {
                if (queued && !recorded) {
                    std::string ig_err;
                    if (!Tier0PinnedPool::instance().record_h2d_on_lease(lease, cs, ig_err)) {
                        (void) cudaStreamSynchronize(cs);
                    }
                    recorded = true;
                }
            }
        } h2d_guard{lease, cs, h2d_queued, h2d_recorded};
        if (gdn_bytes > 0) {
            h2d_queued = true;
            if (!shared_kv_upload_gdn_paced(dst.gdn_state, lease.host_ptr + lease.gdn_off, (size_t) gdn_bytes, cs, err,
                                            max_slice_bytes)) {
                return false;
            }
            if (dst.gdn_t2_parity != nullptr && dst.gdn_alloc > 0) {
                const cudaError_t pe = cudaMemsetAsync(dst.gdn_t2_parity, 0,
                                                       (size_t) dst.gdn_alloc * sizeof(int32_t), cs);
                if (pe != cudaSuccess) {
                    err = std::string("shared_kv_pool: tier0 GDN parity zero failed: ") + cudaGetErrorString(pe);
                    return false;
                }
            }
            dst.gdn_host_cur_buf = 0;
        }
        const int64_t n_qsa = std::min<int64_t>(dst.qsa_alloc, lease.qsa_alloc);
        for (int64_t j = 0; j < n_qsa && j < 64; ++j) {
            QsaState& st = dst.qsa_states[dst.qsa_ord0 + j];
            if (st.idx_tail != nullptr && (lease.qsa_tail_mask & (1ull << j)) != 0 && lease.tail_bytes > 0) {
                h2d_queued = true;
                const cudaError_t ce = cudaMemcpyAsync(st.idx_tail, lease.host_ptr + lease.tail_off + (size_t) j * lease.tail_bytes,
                                                       lease.tail_bytes, cudaMemcpyHostToDevice, cs);
                if (ce != cudaSuccess) {
                    err = std::string("shared_kv_pool: tier0 pinned idx_tail H2D failed: ") + cudaGetErrorString(ce);
                    return false;
                }
            }
            if (st.idx_dead != nullptr && (lease.qsa_dead_mask & (1ull << j)) != 0 && lease.dead_bytes > 0) {
                h2d_queued = true;
                const cudaError_t ce = cudaMemcpyAsync(st.idx_dead, lease.host_ptr + lease.dead_off + (size_t) j * lease.dead_bytes,
                                                       lease.dead_bytes, cudaMemcpyHostToDevice, cs);
                if (ce != cudaSuccess) {
                    err = std::string("shared_kv_pool: tier0 pinned idx_dead H2D failed: ") + cudaGetErrorString(ce);
                    return false;
                }
            }
            if (st.idx_block_pos != nullptr && (lease.qsa_bpos_mask & (1ull << j)) != 0) {
                h2d_queued = true;
                const cudaError_t ce = cudaMemcpyAsync(st.idx_block_pos, lease.host_ptr + lease.bpos_off + (size_t) j * sizeof(int32_t),
                                                       sizeof(int32_t), cudaMemcpyHostToDevice, cs);
                if (ce != cudaSuccess) {
                    err = std::string("shared_kv_pool: tier0 pinned idx_block_pos H2D failed: ") + cudaGetErrorString(ce);
                    return false;
                }
            }
        }
        if (dst.ple_hist != nullptr && lease.ple_bytes > 0) {
            h2d_queued = true;
            const cudaError_t ce = cudaMemcpyAsync(dst.ple_hist, lease.host_ptr + lease.ple_off, lease.ple_bytes,
                                                   cudaMemcpyHostToDevice, cs);
            if (ce != cudaSuccess) {
                err = std::string("shared_kv_pool: tier0 pinned ple_hist H2D failed: ") + cudaGetErrorString(ce);
                return false;
            }
        }
        // Track this sibling's in-flight H2D on restore stream so the slot cannot be overwritten until H2D completes.
        if (!Tier0PinnedPool::instance().record_h2d_on_lease(lease, cs, err)) {
            if (h2d_queued) (void) cudaStreamSynchronize(cs);
            h2d_recorded = true;
            return false;
        }
        h2d_recorded = true;
        return true;
    }
#endif
    // H2D-DMA ONLY the stage's private GDN Anchor Snapshot (paced <= 8 MiB slices) + QSA idx metadata.
    if (gdn_bytes > 0) {
        if (!shared_kv_upload_gdn_paced(dst.gdn_state, anchor.gdn_state.data(), (size_t) gdn_bytes, cs, err,
                                        max_slice_bytes)) {
            return false;
        }
#ifdef STRATA_Q4_OPT
        if (dst.gdn_t2_parity != nullptr && dst.gdn_alloc > 0) {
            const cudaError_t pe = cudaMemsetAsync(dst.gdn_t2_parity, 0,
                                                   (size_t) dst.gdn_alloc * sizeof(int32_t), cs);
            if (pe != cudaSuccess) {
                err = std::string("shared_kv_pool: tier0 GDN parity zero failed: ") + cudaGetErrorString(pe);
                return false;
            }
        }
        dst.gdn_host_cur_buf = 0;
#endif
    }
    for (int64_t j = 0; j < dst.qsa_alloc && (size_t) j < anchor.qsa_idx_tail.size(); ++j) {
        QsaState& st = dst.qsa_states[dst.qsa_ord0 + j];
        if (st.idx_tail != nullptr && !anchor.qsa_idx_tail[(size_t) j].empty()) {
            const cudaError_t ce = cudaMemcpyAsync(st.idx_tail, anchor.qsa_idx_tail[(size_t) j].data(),
                                                   anchor.qsa_idx_tail[(size_t) j].size(), cudaMemcpyHostToDevice, cs);
            if (ce != cudaSuccess) {
                err = std::string("shared_kv_pool: tier0 idx_tail H2D failed: ") + cudaGetErrorString(ce);
                return false;
            }
        }
        if (st.idx_dead != nullptr && (size_t) j < anchor.qsa_idx_dead.size() &&
            !anchor.qsa_idx_dead[(size_t) j].empty()) {
            const cudaError_t ce = cudaMemcpyAsync(st.idx_dead, anchor.qsa_idx_dead[(size_t) j].data(),
                                                   anchor.qsa_idx_dead[(size_t) j].size(), cudaMemcpyHostToDevice, cs);
            if (ce != cudaSuccess) {
                err = std::string("shared_kv_pool: tier0 idx_dead H2D failed: ") + cudaGetErrorString(ce);
                return false;
            }
        }
        if (st.idx_block_pos != nullptr && (size_t) j < anchor.qsa_idx_block_pos.size()) {
            const int32_t bp = anchor.qsa_idx_block_pos[(size_t) j];
            const cudaError_t ce = cudaMemcpyAsync(st.idx_block_pos, &bp, sizeof(int32_t), cudaMemcpyHostToDevice, cs);
            if (ce != cudaSuccess) {
                err = std::string("shared_kv_pool: tier0 idx_block_pos H2D failed: ") + cudaGetErrorString(ce);
                return false;
            }
        }
    }
    if (dst.ple_hist != nullptr && !anchor.ple_hist.empty()) {
        const cudaError_t ce = cudaMemcpyAsync(dst.ple_hist, anchor.ple_hist.data(), anchor.ple_hist.size(),
                                               cudaMemcpyHostToDevice, cs);
        if (ce != cudaSuccess) {
            err = std::string("shared_kv_pool: tier0 ple_hist H2D failed: ") + cudaGetErrorString(ce);
            return false;
        }
    }
    return true;
}

bool shared_kv_save_layer_array(const SharedKvBinding& b, int64_t local_layer, int array_idx, int64_t n_pages,
                                const std::function<bool(size_t logical_off, const void* dev_src, size_t bytes)>& emit,
                                std::string& err) {
    if (!b.arena || array_idx < 0 || array_idx >= 5) return true;
    const SharedKvArena& a = *b.arena;
    const size_t pb = a.array_page_bytes[array_idx];
    const uint8_t* base = static_cast<const uint8_t*>(a.layer_array_ptr(local_layer, array_idx));
    if (pb == 0 || base == nullptr || n_pages <= 0) return true;
    std::vector<SharedKvPageRun> runs;
    if (!shared_kv_coalesce_runs(b.host_page_table, n_pages, runs, err)) return false;
    for (const SharedKvPageRun& r : runs) {
        if (!emit((size_t) r.logical_start * pb, base + (size_t) r.phys_start * pb, (size_t) r.count * pb))
            return false;
    }
    return true;
}

bool shared_kv_restore_layer_array(const SharedKvBinding& b, int64_t local_layer, int array_idx, int64_t n_pages,
                                   const std::function<bool(size_t logical_off, void* dev_dst, size_t bytes)>& fill,
                                   std::string& err) {
    if (!b.arena || array_idx < 0 || array_idx >= 5) return true;
    const SharedKvArena& a = *b.arena;
    const size_t pb = a.array_page_bytes[array_idx];
    uint8_t* base = static_cast<uint8_t*>(a.layer_array_ptr(local_layer, array_idx));
    if (pb == 0 || base == nullptr || n_pages <= 0) return true;
    std::vector<SharedKvPageRun> runs;
    if (!shared_kv_coalesce_runs(b.host_page_table, n_pages, runs, err)) return false;
    for (const SharedKvPageRun& r : runs) {
        if (!fill((size_t) r.logical_start * pb, base + (size_t) r.phys_start * pb, (size_t) r.count * pb))
            return false;
    }
    return true;
}

bool shared_kv_check_vram_headroom(const std::vector<int>& devices, uint64_t min_free_bytes,
                                   int& worst_dev, uint64_t& worst_free_bytes, std::string& err) {
    worst_dev = -1;
    worst_free_bytes = UINT64_MAX;
    for (const int dev : devices) {
        const ScopedDevice on(dev);
        size_t fb = 0, tb = 0;
        const cudaError_t ce = cudaMemGetInfo(&fb, &tb);
        if (ce != cudaSuccess) {
            err = std::string("shared_kv_pool: cudaMemGetInfo failed on CUDA") + std::to_string(dev) + ": " +
                  cudaGetErrorString(ce);
            return false;
        }
        if ((uint64_t) fb < worst_free_bytes) {
            worst_free_bytes = (uint64_t) fb;
            worst_dev = dev;
        }
    }
    if (worst_dev >= 0 && worst_free_bytes < min_free_bytes) {
        err = "shared_kv_pool: post-boot VRAM headroom on CUDA" + std::to_string(worst_dev) + " is " +
              std::to_string(worst_free_bytes >> 20) + " MiB (< " + std::to_string(min_free_bytes >> 20) + " MiB floor)";
        return false;
    }
    return true;
}

#ifdef STRATA_Q4_OPT
bool shared_kv_tier0_pinned_prealloc(int device, size_t min_tmp_dev_bytes, std::string& err, size_t slab_bytes) {
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    return Tier0PinnedPool::instance().prealloc(device, min_tmp_dev_bytes, slab_bytes, err);
#else
    (void) device; (void) min_tmp_dev_bytes; (void) slab_bytes; (void) err;
    return true;
#endif
}

SharedKvTier0PinnedStats shared_kv_tier0_pinned_stats(int device) {
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    return Tier0PinnedPool::instance().stats(device);
#else
    (void) device;
    return SharedKvTier0PinnedStats{};
#endif
}

size_t shared_kv_tier0_pinned_free_slots(int device) {
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    return Tier0PinnedPool::instance().free_slots(device);
#else
    (void) device;
    return 0;
#endif
}

bool shared_kv_tier0_pinned_slab_full(int device) {
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    return Tier0PinnedPool::instance().slab_full(device);
#else
    (void) device;
    return false;
#endif
}

bool shared_kv_tier0_is_slab_exhausted_error(const std::string& err) {
    return err.find("tier0 pinned slab exhausted") != std::string::npos;
}

void shared_kv_tier0_pinned_reset_for_test(int device) {
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    Tier0PinnedPool::instance().destroy_device(device);
#else
    (void) device;
#endif
}

bool shared_kv_copy_page_d2d_for_test(SharedKvArena& a, int32_t src_phys, int32_t dst_phys,
                                      void* stream, std::string& err) {
    const ScopedDevice on(a.device);
    return copy_physical_page_d2d(a, src_phys, dst_phys, static_cast<cudaStream_t>(stream), err);
}
#endif

}  // namespace strata::core
