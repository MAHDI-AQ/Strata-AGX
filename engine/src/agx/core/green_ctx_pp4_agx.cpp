// src/agx/core/green_ctx_pp4_agx.cpp - Multi-stage CUDA Green Context pool implementation.

#include "strata/agx/device_profile.hpp"
#include "strata/agx/env_prefill.hpp"
#include "strata/agx/green_ctx_pp4_agx.hpp"
#include "strata/core/green_ctx.hpp"
#include "strata/core/on_device.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unordered_set>

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_USE_SYCL)
#include <cuda_runtime.h>
#endif

namespace strata::agx {

GreenPartitionPoolAgx::GreenPartitionPoolAgx() noexcept = default;

GreenPartitionPoolAgx::~GreenPartitionPoolAgx() noexcept {
    destroy();
}

bool GreenPartitionPoolAgx::init(
    const std::vector<int>& stage_devs,
    int requested_prefill_sms,
    int64_t min_tokens,
    std::string& err) noexcept {
    destroy();
    if (stage_devs.empty() || requested_prefill_sms <= 0) {
        err = "green_ctx_pp4: empty stage device list or non-positive prefill SM request";
        return false;
    }

#if STRATA_HAVE_CUDA_GREEN_CTX
    // Guard against duplicate devices (e.g. --split-device 0 single-card debug split): fail closed.
    std::unordered_set<int> seen;
    for (int d : stage_devs) {
        if (!seen.insert(d).second) {
            err = "green_ctx_pp4: duplicate device in layer split (single-card split not partitioned)";
            return false;
        }
    }

    min_tokens_ = min_tokens > 0 ? min_tokens : 0;
    stages_.reserve(stage_devs.size());

    const int explicit_base_req =
        strata::core::green_prefill_sms_env(std::getenv("STRATA_GREEN_PREFILL_SMS"));

    for (size_t k = 0; k < stage_devs.size(); ++k) {
        const int dev = stage_devs[k];
        StageEntry entry{};
        entry.device = dev;
        entry.part = std::make_unique<strata::core::GreenPartition>();

        // Resolve requested_prefill_sms PER STAGE DEVICE so heterogeneous multi-GPU rigs
        // (e.g. 4090 + 3090 or 4090 + 4070) partition each GPU using its own SM count & alignment.
        int stage_req_pf = requested_prefill_sms;
        if (explicit_base_req <= 0) {
            const int per_dev_req = green_resolve_prefill_sms_agx(0, dev);
            if (per_dev_req > 0) stage_req_pf = per_dev_req;
        }

        std::string gerr;
        if (!entry.part->init(dev, stage_req_pf, gerr)) {
            err = "stage " + std::to_string(k) + " (CUDA" + std::to_string(dev) + "): " + gerr;
            destroy();
            return false;
        }

        const strata::core::OnDevice on(dev);
        int plo = 0, phi = 0;
        (void) cudaDeviceGetStreamPriorityRange(&plo, &phi);
        (void) phi;
        cudaStream_t pf_cs = nullptr;
        cudaStream_t pf_side = nullptr;
        if (!entry.part->create_prefill_stream(&pf_cs, plo) ||
            !entry.part->create_prefill_stream(&pf_side, plo)) {
            if (pf_cs != nullptr) (void) cudaStreamDestroy(pf_cs);
            if (pf_side != nullptr) (void) cudaStreamDestroy(pf_side);
            entry.part->destroy();
            err = "stage " + std::to_string(k) + " (CUDA" + std::to_string(dev) +
                  "): prefill Green Context stream creation failed";
            destroy();
            return false;
        }
        entry.pf_cs = reinterpret_cast<void*>(pf_cs);
        entry.pf_side = reinterpret_cast<void*>(pf_side);
        stages_.push_back(std::move(entry));
    }

    active_ = !stages_.empty();
    return active_;
#else
    (void) min_tokens;
    err = "CUDA Green Contexts are unavailable in this build";
    return false;
#endif
}

void* GreenPartitionPoolAgx::ensure_decode_stream(size_t stage_idx) noexcept {
#if STRATA_HAVE_CUDA_GREEN_CTX
    if (!active_ || stage_idx >= stages_.size()) return nullptr;
    StageEntry& e = stages_[stage_idx];
    if (e.dec_stream != nullptr) return e.dec_stream;
    if (!e.part || !e.part->active()) return nullptr;
    const strata::core::OnDevice on(e.device);
    int plo = 0, phi = 0;
    if (cudaDeviceGetStreamPriorityRange(&plo, &phi) != cudaSuccess) {
        (void) cudaGetLastError();
        phi = 0;
    }
    cudaStream_t s = nullptr;
    if (!e.part->create_decode_stream(&s, phi)) return nullptr;
    e.dec_stream = reinterpret_cast<void*>(s);
    return e.dec_stream;
#else
    (void) stage_idx;
    return nullptr;
#endif
}

void GreenPartitionPoolAgx::destroy() noexcept {
#if STRATA_HAVE_CUDA_GREEN_CTX
    if (stages_.empty()) {
        active_ = false;
        return;
    }
    int cur_dev = 0;
    const cudaError_t probe = cudaGetDevice(&cur_dev);
    if (probe == cudaErrorCudartUnloading) {
        // Process shutdown: driver is already unloading, never call CUDA destroy APIs.
        for (auto& e : stages_) {
            e.pf_cs = nullptr;
            e.pf_side = nullptr;
            e.dec_stream = nullptr;
            (void) e.part.release();
        }
        stages_.clear();
        active_ = false;
        return;
    }
    (void) cudaGetLastError();

    // Phase 1: destroy ALL pool-owned streams strictly BEFORE any Green Context destroy.
    for (auto& e : stages_) {
        const strata::core::OnDevice on(e.device);
        if (e.pf_cs != nullptr) {
            (void) cudaStreamDestroy(reinterpret_cast<cudaStream_t>(e.pf_cs));
            e.pf_cs = nullptr;
        }
        if (e.pf_side != nullptr) {
            (void) cudaStreamDestroy(reinterpret_cast<cudaStream_t>(e.pf_side));
            e.pf_side = nullptr;
        }
        if (e.dec_stream != nullptr) {
            (void) cudaStreamDestroy(reinterpret_cast<cudaStream_t>(e.dec_stream));
            e.dec_stream = nullptr;
        }
        (void) cudaGetLastError();
    }

    // Phase 2: destroy per-stage Green Context partitions.
    for (auto& e : stages_) {
        if (e.part) {
            const strata::core::OnDevice on(e.device);
            e.part->destroy();
        }
    }
    stages_.clear();
    active_ = false;
#else
    stages_.clear();
    active_ = false;
#endif
}

const strata::core::GreenPartition* GreenPartitionPoolAgx::stage_partition(size_t stage_idx) const noexcept {
    if (!active_ || stage_idx >= stages_.size()) return nullptr;
    return stages_[stage_idx].part.get();
}

const strata::core::GreenPartition* GreenPartitionPoolAgx::partition_for_device(int device) const noexcept {
    if (!active_) return nullptr;
    for (const auto& e : stages_) {
        if (e.device == device && e.part && e.part->active()) return e.part.get();
    }
    return nullptr;
}

void* GreenPartitionPoolAgx::prefill_cs(size_t stage_idx) const noexcept {
    if (!active_ || stage_idx >= stages_.size()) return nullptr;
    return stages_[stage_idx].pf_cs;
}

void* GreenPartitionPoolAgx::prefill_side(size_t stage_idx) const noexcept {
    if (!active_ || stage_idx >= stages_.size()) return nullptr;
    return stages_[stage_idx].pf_side;
}

int GreenPartitionPoolAgx::stage_device(size_t stage_idx) const noexcept {
    if (stage_idx >= stages_.size()) return -1;
    return stages_[stage_idx].device;
}

bool green_piped_concurrent_env_agx() noexcept {
    const char* v = std::getenv("STRATA_PIPED_CONCURRENT");
    return v != nullptr && std::atoi(v) != 0;
}

int green_resolve_prefill_sms_agx(int base_req, int primary_dev) noexcept {
    if (base_req > 0) return base_req;
    const char* spec = prefill_env().sm86_green_ctx;
    const bool mg_on = pp_micro_green_enabled_agx();
    if ((spec == nullptr || spec[0] == '\0') && !mg_on) return 0;

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_USE_SYCL)
    if (primary_dev < 0) return 0;
    const DeviceProfile prof = device_profile_agx(primary_dev);
    int total_sms = prof.is_initialized() ? prof.sm_count : 0;
    int cc_major  = prof.is_initialized() ? prof.cc_major() : 0;
    int cc_minor  = prof.is_initialized() ? prof.cc_minor() : 0;
    if (total_sms <= 0 || cc_major <= 0) {
        if (cudaDeviceGetAttribute(&total_sms, cudaDevAttrMultiProcessorCount, primary_dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, primary_dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&cc_minor, cudaDevAttrComputeCapabilityMinor, primary_dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return 0;
        }
    }

    Sm86GreenCtxInput in{};
    in.spec = spec;
    in.total_sms = total_sms;
    in.cc_major = cc_major;
    in.cc_minor = cc_minor;
    const Sm86GreenCtxPlan plan = plan_sm86_green_ctx_split(in);
    const int resolved = green_resolve_prefill_sms_from_spec_agx(0, spec, total_sms, cc_major, cc_minor, mg_on);

    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        if (plan.enabled && plan.secondary_sms > 0) {
            std::fprintf(stderr,
                         "strata-agx green_ctx: STRATA_SM86_GREEN_CTX=%s resolved on CUDA%d "
                         "(sm_%d%d, %d SMs) -> decode=%d SMs + prefill=%d SMs\n",
                         spec, primary_dev, cc_major, cc_minor, total_sms,
                         plan.primary_sms, plan.secondary_sms);
        } else if (mg_on && resolved > 0) {
            const PpMicroGreenSplitPlan mg = pp_micro_green_plan_sms_agx(total_sms, cc_major, cc_minor);
            std::fprintf(stderr,
                         "strata-agx green_ctx: STRATA_PP_MICRO_GREEN=1 resolved on CUDA%d "
                         "(sm_%d%d, %d SMs) -> idle-aware %d PF / %d DEC SMs "
                         "(idle=full %d SMs, preemptible %lld-tok slices)\n",
                         primary_dev, cc_major, cc_minor, total_sms,
                         mg.prefill_sms, mg.decode_sms, total_sms,
                         static_cast<long long>(pp_micro_green_slice_tokens_agx()));
        } else {
            std::fprintf(stderr,
                         "strata-agx green_ctx: STRATA_SM86_GREEN_CTX=%s ignored on CUDA%d "
                         "(sm_%d%d, %d SMs, reason=%s)\n",
                         spec ? spec : "", primary_dev, cc_major, cc_minor, total_sms,
                         plan.reason ? plan.reason : "invalid");
        }
    }
    return resolved;
#else
    (void) primary_dev;
    return 0;
#endif
}

bool green_pool_init_stages_agx(
    GreenPartitionPoolAgx& pool,
    int primary_dev,
    const std::vector<int>& extra_stage_devs,
    int requested_prefill_sms,
    int64_t min_tokens,
    bool eligible_mode) noexcept {
    if (requested_prefill_sms <= 0 || extra_stage_devs.empty()) return false;
    if (!eligible_mode) {
        std::fprintf(stderr,
                     "strata-agx batch: STRATA_GREEN_PREFILL_SMS=%d ignored on multi-stage split "
                     "(requires --serve --batch >=2, --no-prefill-borrow, "
                     "STRATA_BATCH_CONCURRENT_READ=1 or STRATA_PIPED_CONCURRENT=1, STRATA_SHARED_KV_POOL=0)\n",
                     requested_prefill_sms);
        return false;
    }

    std::vector<int> all_devs;
    all_devs.reserve(1u + extra_stage_devs.size());
    all_devs.push_back(primary_dev);
    for (int d : extra_stage_devs) all_devs.push_back(d);

    std::string gerr;
    if (!pool.init(all_devs, requested_prefill_sms, min_tokens, gerr)) {
        std::fprintf(stderr,
                     "strata-agx batch: multi-stage CUDA Green Contexts unavailable (%s); "
                     "falling back to default streams\n",
                     gerr.c_str());
        return false;
    }

    std::string summary;
    for (size_t k = 0; k < pool.size(); ++k) {
        const auto* p = pool.stage_partition(k);
        if (!p) continue;
        if (!summary.empty()) summary += ", ";
        summary += "S" + std::to_string(k) + "(CUDA" + std::to_string(p->device()) + ":" +
                   std::to_string(p->prefill_sms()) + "PF+" + std::to_string(p->decode_sms()) +
                   "DEC/" + std::to_string(p->total_sms()) + ")";
    }
    std::fprintf(stderr,
                 "strata-agx batch: multi-stage disjoint CUDA Green Contexts active (%zu stages: %s, "
                 "G3 chunk gate>=%lld tokens)\n",
                 pool.size(), summary.c_str(), static_cast<long long>(min_tokens));
    return true;
}

bool green_ctx_test_124_stream_roundtrip_agx(int device, int req_pf_sms, std::string& err) noexcept {
#if STRATA_AGX_HAVE_GREEN_CTX_124
    if (!green_ctx_has_124_fallback_agx()) {
        err = "CUDA 12.4 Green Context fallback symbols missing";
        return false;
    }
    const strata::core::OnDevice on(device);
    if (cudaFree(0) != cudaSuccess) {
        err = "cudaFree(0) failed";
        return false;
    }
#if defined(_WIN32)
    HMODULE h = GetModuleHandleA("nvcuda.dll");
    if (!h) h = LoadLibraryExW(L"nvcuda.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    if (!h) { err = "nvcuda.dll unavailable"; return false; }
    auto sym = [&](const char* name) -> void* { return reinterpret_cast<void*>(GetProcAddress(h, name)); };
#else
    void* h = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!h) { err = "libcuda.so.1 unavailable"; return false; }
    auto sym = [&](const char* name) -> void* { return dlsym(h, name); };
#endif
    using fn_dev_get = CUresult (CUDAAPI *)(CUdevice*, int);
    using fn_dev_res = CUresult (CUDAAPI *)(CUdevice, CUdevResource*, CUdevResourceType);
    using fn_split = CUresult (CUDAAPI *)(CUdevResource*, unsigned int*, const CUdevResource*, CUdevResource*, unsigned int, unsigned int);
    using fn_desc = CUresult (CUDAAPI *)(CUdevResourceDesc*, CUdevResource*, unsigned int);
    using fn_create = CUresult (CUDAAPI *)(CUgreenCtx*, CUdevResourceDesc, CUdevice, unsigned int);
    using fn_destroy = CUresult (CUDAAPI *)(CUgreenCtx);
    using fn_get_cur = CUresult (CUDAAPI *)(CUcontext*);

    auto p_dev_get = reinterpret_cast<fn_dev_get>(sym("cuDeviceGet"));
    auto p_dev_res = reinterpret_cast<fn_dev_res>(sym("cuDeviceGetDevResource"));
    auto p_split = reinterpret_cast<fn_split>(sym("cuDevSmResourceSplitByCount"));
    auto p_desc = reinterpret_cast<fn_desc>(sym("cuDevResourceGenerateDesc"));
    auto p_create = reinterpret_cast<fn_create>(sym("cuGreenCtxCreate"));
    auto p_destroy = reinterpret_cast<fn_destroy>(sym("cuGreenCtxDestroy"));
    auto p_get_cur = reinterpret_cast<fn_get_cur>(sym("cuCtxGetCurrent"));
    if (!p_dev_get || !p_dev_res || !p_split || !p_desc || !p_create || !p_destroy || !p_get_cur) {
        err = "missing CUDA driver Green Context creation symbols";
        return false;
    }

    CUcontext ctx_before = nullptr;
    (void) p_get_cur(&ctx_before);

    CUdevice cu_dev = 0;
    CUdevResource full_sm{}, res_pf{}, rem{};
    unsigned int nb = 1;
    CUdevResourceDesc desc_pf = nullptr;
    CUgreenCtx g_pf = nullptr;
    const unsigned int want = static_cast<unsigned int>(std::max(8, ((req_pf_sms + 7) / 8) * 8));
    const unsigned int split_flags = (device_profile_agx(device).driver_version >= 12050) ? 1u : 0u;
    if (p_dev_get(&cu_dev, device) != CUDA_SUCCESS ||
        p_dev_res(cu_dev, &full_sm, CU_DEV_RESOURCE_TYPE_SM) != CUDA_SUCCESS) {
        err = "failed to query device SM resource for 12.4 stream fallback";
        return false;
    }
    CUresult r_sp = p_split(&res_pf, &nb, &full_sm, &rem, split_flags, want);
    if (r_sp == CUDA_ERROR_INVALID_VALUE && split_flags != 0u) {
        nb = 1;
        r_sp = p_split(&res_pf, &nb, &full_sm, &rem, 0u, want);
    }
    if (r_sp != CUDA_SUCCESS || nb < 1 ||
        p_desc(&desc_pf, &res_pf, 1) != CUDA_SUCCESS ||
        p_create(&g_pf, desc_pf, cu_dev, CU_GREEN_CTX_DEFAULT_STREAM) != CUDA_SUCCESS || g_pf == nullptr) {
        if (g_pf) (void) p_destroy(g_pf);
        err = "failed to create test CUgreenCtx for 12.4 stream fallback";
        return false;
    }

    void* raw_s = nullptr;
    const bool s_ok = green_ctx_create_stream_124_agx(reinterpret_cast<void*>(g_pf), device, &raw_s, 0);
    CUcontext ctx_after = nullptr;
    (void) p_get_cur(&ctx_after);
    if (!s_ok || raw_s == nullptr || ctx_after != ctx_before) {
        if (raw_s != nullptr) (void) cudaStreamDestroy(reinterpret_cast<cudaStream_t>(raw_s));
        (void) p_destroy(g_pf);
        err = (ctx_after != ctx_before) ? "CUDA 12.4 stream fallback leaked thread context stack"
                                        : "green_ctx_create_stream_124_agx failed";
        return false;
    }

    cudaStream_t s124 = reinterpret_cast<cudaStream_t>(raw_s);
    uint8_t* d_buf = nullptr;
    uint8_t h_buf[256] = {};
    bool io_ok = (cudaMalloc(&d_buf, sizeof(h_buf)) == cudaSuccess &&
                  cudaMemsetAsync(d_buf, 0xA5, sizeof(h_buf), s124) == cudaSuccess &&
                  cudaMemcpyAsync(h_buf, d_buf, sizeof(h_buf), cudaMemcpyDeviceToHost, s124) == cudaSuccess &&
                  cudaStreamSynchronize(s124) == cudaSuccess);
    if (d_buf != nullptr) (void) cudaFree(d_buf);
    (void) cudaStreamDestroy(s124);
    (void) p_destroy(g_pf);
    if (!io_ok || h_buf[0] != 0xA5u || h_buf[255] != 0xA5u) {
        err = "CUDA 12.4 Green Context fallback stream async memset/D2H verification failed";
        return false;
    }
    return true;
#else
    (void) device;
    (void) req_pf_sms;
    err = "CUDA Green Contexts unavailable";
    return false;
#endif
}

namespace {

constexpr int kGreenFenceMaxSlots = 16;

struct GreenFenceEventPool {
    std::mutex mu;
    std::array<void*, kGreenFenceMaxSlots> ev{};
    std::array<int, kGreenFenceMaxSlots> dev{};

    GreenFenceEventPool() noexcept {
        ev.fill(nullptr);
        dev.fill(-1);
    }

    // Anti-Xid teardown invariant: NEVER invoke CUDA destroy APIs from a static destructor
    // during `__cxa_finalize`, when cudart may already be unloading.
    ~GreenFenceEventPool() noexcept = default;
};

GreenFenceEventPool& green_fence_event_pool() noexcept {
    static GreenFenceEventPool g{};
    return g;
}

}  // namespace

bool green_any_stream_capturing_agx(const int* devices, void* const* streams, int count) noexcept {
    if (count <= 0) return false;
    if (devices == nullptr || streams == nullptr) return true;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_USE_SYCL)
    for (int i = 0; i < count; ++i) {
        if (streams[i] == nullptr) return true;
        const strata::core::OnDevice on(devices[i]);
        cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
        const cudaError_t rc = cudaStreamIsCapturing(reinterpret_cast<cudaStream_t>(streams[i]), &st);
        if (rc != cudaSuccess) {
            (void) cudaGetLastError();
            return true;
        }
        if (st != cudaStreamCaptureStatusNone) return true;
    }
    return false;
#else
    return true;
#endif
}

GreenCrossCtxFenceStatus green_fence_streams_outside_capture_agx(
    int slot_idx,
    int device,
    void* src_stream,
    void* dst_stream) noexcept {
    if (slot_idx < 0 || slot_idx >= kGreenFenceMaxSlots || device < 0) {
        return GreenCrossCtxFenceStatus::kInvalidArgs;
    }
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_USE_SYCL)
    if (src_stream == nullptr || dst_stream == nullptr) return GreenCrossCtxFenceStatus::kInvalidArgs;
    if (src_stream == dst_stream) return GreenCrossCtxFenceStatus::kSameStreamAlias;

    const strata::core::OnDevice on(device);
    auto src_s = reinterpret_cast<cudaStream_t>(src_stream);
    auto dst_s = reinterpret_cast<cudaStream_t>(dst_stream);
    cudaStreamCaptureStatus src_cap = cudaStreamCaptureStatusNone;
    cudaStreamCaptureStatus dst_cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(src_s, &src_cap) != cudaSuccess ||
        cudaStreamIsCapturing(dst_s, &dst_cap) != cudaSuccess) {
        (void) cudaGetLastError();
        return GreenCrossCtxFenceStatus::kCudaError;
    }
    const GreenCrossCtxFenceStatus chk = green_cross_ctx_fence_check_agx(
        src_stream, dst_stream,
        src_cap != cudaStreamCaptureStatusNone,
        dst_cap != cudaStreamCaptureStatusNone);
    if (chk != GreenCrossCtxFenceStatus::kOk) return chk;

    auto& pool = green_fence_event_pool();
    std::lock_guard<std::mutex> lk(pool.mu);
    auto*& ev_raw = pool.ev[static_cast<size_t>(slot_idx)];
    int& ev_dev = pool.dev[static_cast<size_t>(slot_idx)];
    if (ev_raw != nullptr && ev_dev != device) {
        return GreenCrossCtxFenceStatus::kInvalidArgs;
    }
    cudaEvent_t ev = reinterpret_cast<cudaEvent_t>(ev_raw);
    if (ev == nullptr) {
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess || ev == nullptr) {
            (void) cudaGetLastError();
            return GreenCrossCtxFenceStatus::kCudaError;
        }
        ev_raw = reinterpret_cast<void*>(ev);
        ev_dev = device;
    }
    if (cudaEventRecord(ev, src_s) != cudaSuccess ||
        cudaStreamWaitEvent(dst_s, ev, 0) != cudaSuccess) {
        (void) cudaGetLastError();
        return GreenCrossCtxFenceStatus::kCudaError;
    }
    return GreenCrossCtxFenceStatus::kOk;
#else
    (void) src_stream;
    (void) dst_stream;
    return GreenCrossCtxFenceStatus::kCudaError;
#endif
}

}  // namespace strata::agx
