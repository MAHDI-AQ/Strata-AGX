// src/agx/core/sm86_green_ctx_agx.cpp - Runtime dynamic-loaded CUDA Green Context SM partitioner.
//
// Compiled into strata_engine only when STRATA_AGX_EXT=1. Default OFF (`STRATA_SM86_GREEN_CTX=""`).
// Dynamically resolves CUDA Driver API Green Context entry points from libcuda.so.1 / nvcuda.dll
// so CUDA 12.4+ toolkits and older/WDDM drivers degrade gracefully without link failures.

#include "strata/agx/sm86_green_ctx.hpp"

#include "strata/agx/device_profile.hpp"
#include "strata/agx/env_prefill.hpp"
#include "strata/agx/green_ctx_pp4_agx.hpp"
#include "strata/core/on_device.hpp"

#include <cuda.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace strata::agx {
namespace {

struct GreenCtxDriverApi {
    bool probed = false;
    bool available = false;

    CUresult(CUDAAPI* fn_init)(unsigned int) = nullptr;
    CUresult(CUDAAPI* fn_device_get)(CUdevice*, int) = nullptr;
    CUresult(CUDAAPI* fn_stream_destroy)(CUstream) = nullptr;
    CUresult(CUDAAPI* fn_stream_sync)(CUstream) = nullptr;
#if defined(CUDA_VERSION) && (CUDA_VERSION >= 12040)
    CUresult(CUDAAPI* fn_device_get_res)(CUdevice, CUdevResource*, CUdevResourceType) = nullptr;
    CUresult(CUDAAPI* fn_sm_split_by_count)(CUdevResource*, unsigned int*, const CUdevResource*,
                                            CUdevResource*, unsigned int, unsigned int) = nullptr;
    CUresult(CUDAAPI* fn_res_gen_desc)(CUdevResourceDesc*, CUdevResource*, unsigned int) = nullptr;
    CUresult(CUDAAPI* fn_green_ctx_create)(CUgreenCtx*, CUdevResourceDesc, CUdevice, unsigned int) = nullptr;
    CUresult(CUDAAPI* fn_green_ctx_destroy)(CUgreenCtx) = nullptr;
    CUresult(CUDAAPI* fn_green_ctx_stream_create)(CUstream*, CUgreenCtx, unsigned int, int) = nullptr;
    CUresult(CUDAAPI* fn_ctx_from_green_ctx)(CUcontext*, CUgreenCtx) = nullptr;
    CUresult(CUDAAPI* fn_green_ctx_get_res)(CUgreenCtx, CUdevResource*, CUdevResourceType) = nullptr;
#endif
};

void* load_cuda_driver_sym(void* lib, const char* name) noexcept {
    if (lib == nullptr) return nullptr;
#if defined(_WIN32)
    return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(lib), name));
#else
    return dlsym(lib, name);
#endif
}

const GreenCtxDriverApi& green_ctx_driver_api() noexcept {
    static GreenCtxDriverApi api = []() {
        GreenCtxDriverApi a{};
        a.probed = true;
#if defined(CUDA_VERSION) && (CUDA_VERSION >= 12040)
        void* lib = nullptr;
#if defined(_WIN32)
        lib = static_cast<void*>(LoadLibraryExW(L"nvcuda.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32));
#else
        lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (lib == nullptr) lib = dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
#endif
        if (lib == nullptr) return a;

        a.fn_init = reinterpret_cast<decltype(a.fn_init)>(load_cuda_driver_sym(lib, "cuInit"));
        a.fn_device_get = reinterpret_cast<decltype(a.fn_device_get)>(load_cuda_driver_sym(lib, "cuDeviceGet"));
        a.fn_stream_destroy =
            reinterpret_cast<decltype(a.fn_stream_destroy)>(load_cuda_driver_sym(lib, "cuStreamDestroy_v2"));
        if (a.fn_stream_destroy == nullptr) {
            a.fn_stream_destroy =
                reinterpret_cast<decltype(a.fn_stream_destroy)>(load_cuda_driver_sym(lib, "cuStreamDestroy"));
        }
        a.fn_stream_sync =
            reinterpret_cast<decltype(a.fn_stream_sync)>(load_cuda_driver_sym(lib, "cuStreamSynchronize"));
        a.fn_device_get_res =
            reinterpret_cast<decltype(a.fn_device_get_res)>(load_cuda_driver_sym(lib, "cuDeviceGetDevResource"));
        a.fn_sm_split_by_count = reinterpret_cast<decltype(a.fn_sm_split_by_count)>(
            load_cuda_driver_sym(lib, "cuDevSmResourceSplitByCount"));
        a.fn_res_gen_desc =
            reinterpret_cast<decltype(a.fn_res_gen_desc)>(load_cuda_driver_sym(lib, "cuDevResourceGenerateDesc"));
        a.fn_green_ctx_create =
            reinterpret_cast<decltype(a.fn_green_ctx_create)>(load_cuda_driver_sym(lib, "cuGreenCtxCreate"));
        a.fn_green_ctx_destroy =
            reinterpret_cast<decltype(a.fn_green_ctx_destroy)>(load_cuda_driver_sym(lib, "cuGreenCtxDestroy"));
        a.fn_green_ctx_stream_create = reinterpret_cast<decltype(a.fn_green_ctx_stream_create)>(
            load_cuda_driver_sym(lib, "cuGreenCtxStreamCreate"));
        a.fn_ctx_from_green_ctx =
            reinterpret_cast<decltype(a.fn_ctx_from_green_ctx)>(load_cuda_driver_sym(lib, "cuCtxFromGreenCtx"));
        a.fn_green_ctx_get_res =
            reinterpret_cast<decltype(a.fn_green_ctx_get_res)>(load_cuda_driver_sym(lib, "cuGreenCtxGetDevResource"));

        a.available =
            a.fn_init != nullptr && a.fn_device_get != nullptr && a.fn_stream_destroy != nullptr &&
            a.fn_stream_sync != nullptr && a.fn_device_get_res != nullptr && a.fn_sm_split_by_count != nullptr &&
            a.fn_res_gen_desc != nullptr && a.fn_green_ctx_create != nullptr && a.fn_green_ctx_destroy != nullptr &&
            (a.fn_green_ctx_stream_create != nullptr || green_ctx_has_124_fallback_agx()) &&
            a.fn_ctx_from_green_ctx != nullptr;
#endif
        return a;
    }();
    return api;
}

}  // namespace

Sm86GreenCtxPair::~Sm86GreenCtxPair() noexcept {
    reset();
}

Sm86GreenCtxPair::Sm86GreenCtxPair(Sm86GreenCtxPair&& other) noexcept
    : active_(other.active_),
      device_(other.device_),
      primary_sms_(other.primary_sms_),
      aux_sms_(other.aux_sms_),
      primary_gctx_(other.primary_gctx_),
      aux_gctx_(other.aux_gctx_),
      primary_stream_(other.primary_stream_),
      aux_stream_(other.aux_stream_),
      status_reason_(other.status_reason_) {
    other.active_ = false;
    other.device_ = -1;
    other.primary_sms_ = 0;
    other.aux_sms_ = 0;
    other.primary_gctx_ = nullptr;
    other.aux_gctx_ = nullptr;
    other.primary_stream_ = nullptr;
    other.aux_stream_ = nullptr;
    other.status_reason_ = "moved";
}

Sm86GreenCtxPair& Sm86GreenCtxPair::operator=(Sm86GreenCtxPair&& other) noexcept {
    if (this != &other) {
        reset();
        active_ = other.active_;
        device_ = other.device_;
        primary_sms_ = other.primary_sms_;
        aux_sms_ = other.aux_sms_;
        primary_gctx_ = other.primary_gctx_;
        aux_gctx_ = other.aux_gctx_;
        primary_stream_ = other.primary_stream_;
        aux_stream_ = other.aux_stream_;
        status_reason_ = other.status_reason_;
        other.active_ = false;
        other.device_ = -1;
        other.primary_sms_ = 0;
        other.aux_sms_ = 0;
        other.primary_gctx_ = nullptr;
        other.aux_gctx_ = nullptr;
        other.primary_stream_ = nullptr;
        other.aux_stream_ = nullptr;
        other.status_reason_ = "moved";
    }
    return *this;
}

void Sm86GreenCtxPair::reset() noexcept {
#if defined(CUDA_VERSION) && (CUDA_VERSION >= 12040)
    int probe_dev = -1;
    const cudaError_t probe = cudaGetDevice(&probe_dev);
    const bool unloading = (probe == cudaErrorCudartUnloading || probe == cudaErrorInitializationError);
    const auto& api = green_ctx_driver_api();
    if (!unloading && device_ >= 0) {
        const strata::core::OnDevice on(device_);
        if (primary_stream_ != nullptr) {
            if (api.fn_stream_sync != nullptr) (void) api.fn_stream_sync(static_cast<CUstream>(primary_stream_));
            if (api.fn_stream_destroy != nullptr) (void) api.fn_stream_destroy(static_cast<CUstream>(primary_stream_));
            primary_stream_ = nullptr;
        }
        if (aux_stream_ != nullptr) {
            if (api.fn_stream_sync != nullptr) (void) api.fn_stream_sync(static_cast<CUstream>(aux_stream_));
            if (api.fn_stream_destroy != nullptr) (void) api.fn_stream_destroy(static_cast<CUstream>(aux_stream_));
            aux_stream_ = nullptr;
        }
        if (aux_gctx_ != nullptr) {
            if (api.fn_green_ctx_destroy != nullptr) (void) api.fn_green_ctx_destroy(static_cast<CUgreenCtx>(aux_gctx_));
            aux_gctx_ = nullptr;
        }
        if (primary_gctx_ != nullptr) {
            if (api.fn_green_ctx_destroy != nullptr) (void) api.fn_green_ctx_destroy(static_cast<CUgreenCtx>(primary_gctx_));
            primary_gctx_ = nullptr;
        }
        (void) cudaGetLastError();
    }
#endif
    active_ = false;
    device_ = -1;
    primary_sms_ = 0;
    aux_sms_ = 0;
    primary_gctx_ = nullptr;
    aux_gctx_ = nullptr;
    primary_stream_ = nullptr;
    aux_stream_ = nullptr;
    status_reason_ = "reset";
}

bool Sm86GreenCtxPair::sync_outside_capture() const noexcept {
    if (!active_ || primary_stream_ == nullptr || aux_stream_ == nullptr) return false;
    const strata::core::OnDevice on(device_);
    cudaStreamCaptureStatus st_p = cudaStreamCaptureStatusNone;
    cudaStreamCaptureStatus st_a = cudaStreamCaptureStatusNone;
    if ((cudaStreamIsCapturing(static_cast<cudaStream_t>(primary_stream_), &st_p) == cudaSuccess &&
         st_p != cudaStreamCaptureStatusNone) ||
        (cudaStreamIsCapturing(static_cast<cudaStream_t>(aux_stream_), &st_a) == cudaSuccess &&
         st_a != cudaStreamCaptureStatusNone)) {
        return false;  // #385732: never sync across Green Contexts during active CUDA Graph capture.
    }
    const cudaError_t ep = cudaStreamSynchronize(static_cast<cudaStream_t>(primary_stream_));
    const cudaError_t ea = cudaStreamSynchronize(static_cast<cudaStream_t>(aux_stream_));
    if (ep != cudaSuccess || ea != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

bool Sm86GreenCtxPair::init(int device, const char* spec_override) noexcept {
    reset();
    const char* spec = (spec_override != nullptr) ? spec_override : prefill_env().sm86_green_ctx;
    if (spec == nullptr || spec[0] == '\0') {
        status_reason_ = "off";
        return false;
    }

#if !defined(CUDA_VERSION) || (CUDA_VERSION < 12040)
    (void) device;
    status_reason_ = "toolkit_lt_cuda124";
    return false;
#else
    int n_dev = 0;
    if (device < 0 || cudaGetDeviceCount(&n_dev) != cudaSuccess || device >= n_dev) {
        (void) cudaGetLastError();
        status_reason_ = "invalid_device";
        return false;
    }

    int maj = 0, mnr = 0, sm_cnt = 0;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&sm_cnt, cudaDevAttrMultiProcessorCount, device) != cudaSuccess) {
        (void) cudaGetLastError();
        status_reason_ = "attr_query_failed";
        return false;
    }

    // Validate static spec before touching driver API.
    Sm86GreenCtxInput pre_in{};
    pre_in.spec = spec;
    pre_in.total_sms = sm_cnt;
    pre_in.cc_major = maj;
    pre_in.cc_minor = mnr;
    const Sm86GreenCtxPlan pre_plan = plan_sm86_green_ctx_split(pre_in);
    if (!pre_plan.enabled) {
        status_reason_ = pre_plan.reason;
        return false;
    }

    const auto& api = green_ctx_driver_api();
    if (!api.available) {
        status_reason_ = "driver_api_unavailable";
        return false;
    }

    const strata::core::OnDevice on(device);
    // Ensure primary context is active on `device` before cuGreenCtxCreate (CUDA driver contract).
    if (cudaFree(nullptr) != cudaSuccess) {
        (void) cudaGetLastError();
        status_reason_ = "primary_ctx_init_failed";
        return false;
    }

    if (api.fn_init(0u) != CUDA_SUCCESS) {
        status_reason_ = "cuInit_failed";
        return false;
    }
    CUdevice cu_dev = 0;
    if (api.fn_device_get(&cu_dev, device) != CUDA_SUCCESS) {
        status_reason_ = "cuDeviceGet_failed";
        return false;
    }

    CUdevResource sm_res{};
    const CUresult r_get = api.fn_device_get_res(cu_dev, &sm_res, CU_DEV_RESOURCE_TYPE_SM);
    if (r_get == CUDA_ERROR_NOT_SUPPORTED) {
        status_reason_ = "driver_not_supported";
        return false;
    }
    if (r_get != CUDA_SUCCESS || sm_res.type != CU_DEV_RESOURCE_TYPE_SM) {
        status_reason_ = "get_sm_resource_failed";
        return false;
    }

    Sm86GreenCtxInput plan_in{};
    plan_in.spec = spec;
    plan_in.total_sms = static_cast<int>(sm_res.sm.smCount);
    plan_in.cc_major = maj;
    plan_in.cc_minor = mnr;
    // CUDA 12.4 CUdevSmResource exposes only smCount; CUDA 12.5+/13.x adds minSmPartitionSize
    // and smCoscheduledAlignment. Query via dependent C++20 requires so 12.4+ builds cleanly and
    // falls back to plan_sm86_green_ctx_split's arch-exact partition table when absent.
    [&](const auto& sm) {
        if constexpr (requires { sm.minSmPartitionSize; sm.smCoscheduledAlignment; }) {
            plan_in.min_sm_partition = static_cast<int>(sm.minSmPartitionSize);
            plan_in.cosched_align = static_cast<int>(sm.smCoscheduledAlignment);
        }
    }(sm_res.sm);
    const Sm86GreenCtxPlan plan = plan_sm86_green_ctx_split(plan_in);
    if (!plan.enabled) {
        status_reason_ = plan.reason;
        return false;
    }

    const DeviceProfile prof = device_profile_agx(device);
    const int driver_version = prof.driver_version;
    const unsigned int split_flags = (driver_version >= 12050) ? 1u : 0u;

    CUdevResource primary_res{};
    CUdevResource aux_res{};
    unsigned int nb_groups = 1u;
    CUresult r_split = api.fn_sm_split_by_count(
        &primary_res, &nb_groups, &sm_res, &aux_res, split_flags, static_cast<unsigned int>(plan.primary_sms));
    if (r_split == CUDA_ERROR_INVALID_VALUE && split_flags != 0u) {
        nb_groups = 1u;
        r_split = api.fn_sm_split_by_count(
            &primary_res, &nb_groups, &sm_res, &aux_res, 0u, static_cast<unsigned int>(plan.primary_sms));
    }
    if (r_split == CUDA_ERROR_NOT_SUPPORTED) {
        status_reason_ = "split_not_supported";
        return false;
    }
    if (r_split != CUDA_SUCCESS || nb_groups < 1u ||
        primary_res.type != CU_DEV_RESOURCE_TYPE_SM ||
        aux_res.type != CU_DEV_RESOURCE_TYPE_SM ||
        aux_res.sm.smCount < static_cast<unsigned int>(plan.min_sm_partition)) {
        status_reason_ = "split_failed";
        return false;
    }

    CUdevResourceDesc desc_p = nullptr;
    CUdevResourceDesc desc_a = nullptr;
    if (api.fn_res_gen_desc(&desc_p, &primary_res, 1u) != CUDA_SUCCESS) {
        status_reason_ = "gen_desc_failed";
        return false;
    }

    CUgreenCtx gctx_p = nullptr;
    CUgreenCtx gctx_a = nullptr;
    const CUresult r_cp = api.fn_green_ctx_create(&gctx_p, desc_p, cu_dev, CU_GREEN_CTX_DEFAULT_STREAM);
    if (r_cp == CUDA_ERROR_NOT_SUPPORTED) {
        status_reason_ = "green_ctx_not_supported";
        return false;
    }
    if (r_cp != CUDA_SUCCESS || gctx_p == nullptr) {
        status_reason_ = "green_ctx_primary_create_failed";
        return false;
    }

    // Create auxiliary Green Context from `aux_res`. On non-8-multiple SM counts (46/58/66/70/76/84/170/188)
    // and 12-SM GPCs (AD103/GB203), raw `aux_res` can fail direct creation: fall back to a 2nd aligned
    // split or multi-group `grps[64]` split with IGNORE_SM_COSCHEDULING.
    bool aux_ok = (api.fn_res_gen_desc(&desc_a, &aux_res, 1u) == CUDA_SUCCESS &&
                   api.fn_green_ctx_create(&gctx_a, desc_a, cu_dev, CU_GREEN_CTX_DEFAULT_STREAM) == CUDA_SUCCESS &&
                   gctx_a != nullptr);
    if (!aux_ok) {
        const unsigned int align_u = static_cast<unsigned int>(plan.cosched_align > 0 ? plan.cosched_align : 1);
        const unsigned int aligned_aux = (aux_res.sm.smCount / align_u) * align_u;
        CUdevResource aux2{}, rem2{};
        unsigned int nb2 = 1u;
        if (aligned_aux >= static_cast<unsigned int>(plan.min_sm_partition) &&
            api.fn_sm_split_by_count(&aux2, &nb2, &aux_res, &rem2, split_flags, aligned_aux) == CUDA_SUCCESS &&
            nb2 >= 1u &&
            api.fn_res_gen_desc(&desc_a, &aux2, 1u) == CUDA_SUCCESS &&
            api.fn_green_ctx_create(&gctx_a, desc_a, cu_dev, CU_GREEN_CTX_DEFAULT_STREAM) == CUDA_SUCCESS &&
            gctx_a != nullptr) {
            aux_ok = true;
        }
    }
    if (!aux_ok) {
        const unsigned int align_u = static_cast<unsigned int>(plan.cosched_align > 0 ? plan.cosched_align : 1);
        CUdevResource grps[64]{};
        CUdevResource rem3{};
        unsigned int nb_grps = 64u;
        if (api.fn_sm_split_by_count(grps, &nb_grps, &aux_res, &rem3, split_flags, align_u) == CUDA_SUCCESS &&
            nb_grps >= 1u) {
            if (nb_grps > 64u) nb_grps = 64u;
            if (api.fn_res_gen_desc(&desc_a, grps, nb_grps) == CUDA_SUCCESS &&
                api.fn_green_ctx_create(&gctx_a, desc_a, cu_dev, CU_GREEN_CTX_DEFAULT_STREAM) == CUDA_SUCCESS &&
                gctx_a != nullptr) {
                aux_ok = true;
            }
        }
    }
    if (!aux_ok) {
        (void) api.fn_green_ctx_destroy(gctx_p);
        status_reason_ = "green_ctx_aux_create_failed";
        return false;
    }

    // Verify cuCtxFromGreenCtx succeeds on both partitions (driver sanity).
    CUcontext ctx_p = nullptr, ctx_a = nullptr;
    if (api.fn_ctx_from_green_ctx(&ctx_p, gctx_p) != CUDA_SUCCESS ||
        api.fn_ctx_from_green_ctx(&ctx_a, gctx_a) != CUDA_SUCCESS) {
        (void) api.fn_green_ctx_destroy(gctx_a);
        (void) api.fn_green_ctx_destroy(gctx_p);
        status_reason_ = "ctx_from_green_ctx_failed";
        return false;
    }

    // Create two strictly separate CU_STREAM_NON_BLOCKING streams (#385732 separate-graph law),
    // supporting CUDA 12.4 via green_ctx_create_stream_124_agx when cuGreenCtxStreamCreate is absent.
    CUstream st_p = nullptr;
    CUstream st_a = nullptr;
    auto create_stream = [&](CUgreenCtx gctx, CUstream& out_st) noexcept -> bool {
        if (api.fn_green_ctx_stream_create != nullptr) {
            return api.fn_green_ctx_stream_create(&out_st, gctx, CU_STREAM_NON_BLOCKING, 0) == CUDA_SUCCESS &&
                   out_st != nullptr;
        }
        void* raw = nullptr;
        if (!green_ctx_create_stream_124_agx(reinterpret_cast<void*>(gctx), device, &raw, 0) || raw == nullptr) {
            return false;
        }
        out_st = reinterpret_cast<CUstream>(raw);
        return true;
    };
    if (!create_stream(gctx_p, st_p) || !create_stream(gctx_a, st_a)) {
        if (st_a != nullptr) (void) api.fn_stream_destroy(st_a);
        if (st_p != nullptr) (void) api.fn_stream_destroy(st_p);
        (void) api.fn_green_ctx_destroy(gctx_a);
        (void) api.fn_green_ctx_destroy(gctx_p);
        status_reason_ = "green_ctx_stream_create_failed";
        return false;
    }

    int actual_p = static_cast<int>(primary_res.sm.smCount);
    int actual_a = static_cast<int>(aux_res.sm.smCount);
    if (api.fn_green_ctx_get_res != nullptr) {
        CUdevResource qp{}, qa{};
        if (api.fn_green_ctx_get_res(gctx_p, &qp, CU_DEV_RESOURCE_TYPE_SM) == CUDA_SUCCESS) {
            actual_p = static_cast<int>(qp.sm.smCount);
        }
        if (api.fn_green_ctx_get_res(gctx_a, &qa, CU_DEV_RESOURCE_TYPE_SM) == CUDA_SUCCESS) {
            actual_a = static_cast<int>(qa.sm.smCount);
        }
    }

    device_ = device;
    primary_sms_ = actual_p;
    aux_sms_ = actual_a;
    primary_gctx_ = static_cast<void*>(gctx_p);
    aux_gctx_ = static_cast<void*>(gctx_a);
    primary_stream_ = static_cast<void*>(st_p);
    aux_stream_ = static_cast<void*>(st_a);
    active_ = true;
    status_reason_ = "ok";
    (void) cudaGetLastError();
    return true;
#endif
}

}  // namespace strata::agx
