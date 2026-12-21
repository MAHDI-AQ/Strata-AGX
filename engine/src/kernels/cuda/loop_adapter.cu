// src/kernels/cuda/loop_adapter.cu - Looped Qwen3.8-Flash-Next (qwen4_exp) safetensors loader & CUDA kernels.
#include "strata/kernels/loop_adapter.hpp"
#include "strata/kernels/peft_lora_loader.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#ifdef STRATA_Q4_OPT
#include "strata/core/on_device.hpp"
#endif
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL)
#include "strata/core/boot_weight_crc.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include <cuda_bf16.h>
#define STRATA_LORA_FAST_CUDA 1
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#ifdef STRATA_Q4_OPT
#include <cstdlib>
#endif
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strata::kernels {
namespace {

constexpr int kChunkTok = 256;
constexpr int kMaxRank = 128;
constexpr int kMaxDevices = 16;
constexpr int kCublasMinTok = 8;
constexpr float kRmsEps = 1e-6f;

struct HostTensor {
    std::vector<int64_t> shape;
    std::vector<float> data;
};

// Minimal, zero-dependency JSON parser for safetensors header & sidecar ckpt_*.json.
struct JsonVal {
    enum Type { kNull, kBool, kNum, kStr, kArr, kObj } type = kNull;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;
};

struct JsonParser {
    const char* p = nullptr;
    const char* end = nullptr;

    void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
    }

    bool parse_str(std::string& out) {
        skip_ws();
        if (p >= end || *p != '"') return false;
        ++p;
        out.clear();
        while (p < end && *p != '"') {
            if (*p == '\\') {
                ++p;
                if (p >= end) return false;
                switch (*p) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    default: out.push_back(*p); break;
                }
                ++p;
            } else {
                out.push_back(*p++);
            }
        }
        if (p >= end || *p != '"') return false;
        ++p;
        return true;
    }

    bool parse_val(JsonVal& out) {
        skip_ws();
        if (p >= end) return false;
        if (*p == '"') {
            out.type = JsonVal::kStr;
            return parse_str(out.str);
        }
        if (*p == '{') {
            out.type = JsonVal::kObj;
            ++p;
            skip_ws();
            if (p < end && *p == '}') { ++p; return true; }
            for (;;) {
                std::string k;
                if (!parse_str(k)) return false;
                skip_ws();
                if (p >= end || *p != ':') return false;
                ++p;
                JsonVal v;
                if (!parse_val(v)) return false;
                out.obj.emplace(std::move(k), std::move(v));
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == '}') { ++p; return true; }
                return false;
            }
        }
        if (*p == '[') {
            out.type = JsonVal::kArr;
            ++p;
            skip_ws();
            if (p < end && *p == ']') { ++p; return true; }
            for (;;) {
                JsonVal v;
                if (!parse_val(v)) return false;
                out.arr.push_back(std::move(v));
                skip_ws();
                if (p < end && *p == ',') { ++p; continue; }
                if (p < end && *p == ']') { ++p; return true; }
                return false;
            }
        }
        if (end - p >= 4 && std::memcmp(p, "true", 4) == 0) {
            out.type = JsonVal::kBool; out.b = true; p += 4; return true;
        }
        if (end - p >= 5 && std::memcmp(p, "false", 5) == 0) {
            out.type = JsonVal::kBool; out.b = false; p += 5; return true;
        }
        if (end - p >= 4 && std::memcmp(p, "null", 4) == 0) {
            out.type = JsonVal::kNull; p += 4; return true;
        }
        char* ep = nullptr;
        out.type = JsonVal::kNum;
        out.num = std::strtod(p, &ep);
        if (ep == p) return false;
        p = ep;
        return true;
    }
};

bool parse_json(const std::string& text, JsonVal& root) {
    JsonParser jp{text.data(), text.data() + text.size()};
    return jp.parse_val(root);
}

bool load_safetensors_cpu(const std::string& path, std::map<std::string, HostTensor>& out, std::string& err,
                          std::map<std::string, std::string>* meta = nullptr) {
    std::ifstream f(path, std::ios::binary);
    if (!f) { err = "loop_adapter: cannot open " + path; return false; }
    uint64_t hdr_len = 0;
    f.read(reinterpret_cast<char*>(&hdr_len), 8);
    if (!f || hdr_len == 0 || hdr_len > (128ull << 20)) {
        err = "loop_adapter: invalid safetensors header length in " + path;
        return false;
    }
    std::string hdr((size_t) hdr_len, '\0');
    f.read(hdr.data(), (std::streamsize) hdr_len);
    if (!f) { err = "loop_adapter: truncated safetensors header in " + path; return false; }
    JsonVal root;
    if (!parse_json(hdr, root) || root.type != JsonVal::kObj) {
        err = "loop_adapter: failed to parse safetensors JSON header in " + path;
        return false;
    }
    const uint64_t data_base = 8ull + hdr_len;
    std::vector<uint8_t> raw;
    for (const auto& [name, val] : root.obj) {
        if (name == "__metadata__") {
            if (meta != nullptr && val.type == JsonVal::kObj)
                for (const auto& [mk, mv] : val.obj)
                    if (mv.type == JsonVal::kStr) (*meta)[mk] = mv.str;
            continue;
        }
        if (val.type != JsonVal::kObj) continue;
        auto it_dt = val.obj.find("dtype");
        auto it_sh = val.obj.find("shape");
        auto it_of = val.obj.find("data_offsets");
        if (it_dt == val.obj.end() || it_sh == val.obj.end() || it_of == val.obj.end() ||
            it_of->second.arr.size() != 2) {
            err = "loop_adapter: malformed tensor entry '" + name + "'";
            return false;
        }
        const std::string& dtype = it_dt->second.str;
        const uint64_t off0 = (uint64_t) it_of->second.arr[0].num;
        const uint64_t off1 = (uint64_t) it_of->second.arr[1].num;
        if (off1 < off0) { err = "loop_adapter: invalid offsets for " + name; return false; }
        const uint64_t nbytes = off1 - off0;
        HostTensor ht;
        uint64_t nelem = 1;
        for (const auto& d : it_sh->second.arr) {
            const int64_t dim = (int64_t) d.num;
            ht.shape.push_back(dim);
            nelem *= (uint64_t) dim;
        }
        raw.resize((size_t) nbytes);
        f.seekg((std::streamoff) (data_base + off0), std::ios::beg);
        f.read(reinterpret_cast<char*>(raw.data()), (std::streamsize) nbytes);
        if (!f) { err = "loop_adapter: truncated tensor data for " + name; return false; }

        ht.data.resize((size_t) nelem);
        if (dtype == "F32") {
            if (nbytes != nelem * 4) { err = "loop_adapter: F32 byte size mismatch for " + name; return false; }
            std::memcpy(ht.data.data(), raw.data(), (size_t) nbytes);
        } else if (dtype == "BF16") {
            if (nbytes != nelem * 2) { err = "loop_adapter: BF16 byte size mismatch for " + name; return false; }
            const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
            for (uint64_t i = 0; i < nelem; ++i) ht.data[i] = f32_from_bf16(src[i]);
        } else if (dtype == "F16") {
            if (nbytes != nelem * 2) { err = "loop_adapter: F16 byte size mismatch for " + name; return false; }
            const auto* src = reinterpret_cast<const uint16_t*>(raw.data());
            for (uint64_t i = 0; i < nelem; ++i) ht.data[i] = __half2float(*reinterpret_cast<const __half*>(&src[i]));
        } else {
            err = "loop_adapter: unsupported dtype '" + dtype + "' for " + name;
            return false;
        }
        out.emplace(name, std::move(ht));
    }
    return true;
}

int clamp_slot(int idx, int n_slots, int max_slot) {
    int cap = n_slots - 1;
    if (max_slot >= 0) cap = std::min(cap, max_slot);
    return std::max(0, std::min(idx, cap));
}

struct WorkspaceEntryDev {
    float* norm_s_w = nullptr;   // [hc_dim]
    float* norm_a_w = nullptr;   // [hc_dim]
    float* entry_a = nullptr;    // [entry_rank, 2 * hc_dim]
    float* entry_b = nullptr;    // [hc_dim, entry_rank]
    std::vector<float*> gs_eff;  // per extra pass [hc_dim] (already tanh-folded)
    std::vector<float*> gm_eff;  // per extra pass [hc_dim]
};

struct CrossPassMixerStepDev {
    float* norm_w = nullptr;     // [hc_dim]
    float* mix_a = nullptr;      // [mixer_rank, hc_dim]
    float* mix_b = nullptr;      // [hc_dim, mixer_rank]
    std::vector<float*> g_eff;   // per extra pass [hc_dim]
    std::vector<float*> dk_eff;  // per extra pass [hc_dim]
};

struct LoopAdapterStore {
    bool ready = false;
    int device = -1;
    cublasHandle_t blas = nullptr;
    cublasHandle_t sh_blas = nullptr;   // dedicated handle for shared-expert side stream (sh_cs_)
    std::vector<void*> dev_allocs;
    WorkspaceEntryDev we;
    std::vector<CrossPassMixerStepDev> mixers;  // [core_len]

    // Core LoRAs: [extra_passes][core_len][kCount]
    std::vector<LoopLoraPair> core_loras;
    // Coda LoRAs: [coda_lora_layers][kCount]
    std::vector<LoopLoraPair> coda_loras;
    // Single-pass PEFT LoRAs (--lora): [n_layers][kCount]
    std::vector<LoopLoraPair> single_pass_loras;
#ifdef STRATA_LORA_FAST_CUDA
    struct LoopLoraPairBf16 {
        const __nv_bfloat16* a = nullptr;      ///< device [rank, in_dim] BF16 row-major
        const __nv_bfloat16* b_eff = nullptr;  ///< device [out_dim, rank] BF16 row-major (UNTRANSPOSED)
        int in_dim = 0;
        int out_dim = 0;
        int rank = 0;
        bool valid() const { return a != nullptr && b_eff != nullptr && rank > 0; }
    };
    std::vector<LoopLoraPairBf16> single_pass_bf16;
    std::vector<uint8_t> merged_mask;
    std::vector<const void*> merged_ptrs;
    std::vector<const void*> premerged_ptrs;
    std::vector<uint8_t> prepared_layers;
    bool fast_bf16 = false;
    int online_hooks = 0;
    size_t vram_bytes = 0;
#endif

    // Fixed scratch buffers (zero token-path allocs, CUDA-Graph safe)
    float* d_lora_tmp = nullptr;     // [kChunkTok, kMaxRank]
    float* d_sh_lora_tmp = nullptr;  // [kChunkTok, kMaxRank] (dedicated for shared-expert stream!)
    float* d_f16_tmp = nullptr;      // [kChunkTok, max_f16_in_dim] (cuBLAS FP16->FP32 staging for prefill)
    int max_f16_in_dim = 0;
    float* d_sh_f16_tmp = nullptr;   // [kChunkTok, max_sh_f16_in_dim] (dedicated for shared-expert stream)
    int max_sh_f16_in_dim = 0;
    float* d_ws_ns = nullptr;        // [kChunkTok, hc_dim]
    float* d_ws_na = nullptr;        // [kChunkTok, hc_dim]
    float* d_ws_rms = nullptr;       // [kChunkTok, hc]
    float* d_zero = nullptr;         // [hc_dim] zeros (the dual-coda mixer has no delta_kappa term)

    void* alloc_dev(size_t bytes, std::string& err) {
        void* p = nullptr;
        const cudaError_t e = cudaMalloc(&p, bytes);
        if (e != cudaSuccess) {
            err = std::string("loop_adapter: cudaMalloc failed (") + std::to_string(bytes >> 20) + " MiB): " +
                  cudaGetErrorString(e);
            return nullptr;
        }
        dev_allocs.push_back(p);
        return p;
    }

    float* upload_f32(const std::vector<float>& v, std::string& err) {
        float* p = static_cast<float*>(alloc_dev(v.size() * sizeof(float), err));
        if (!p) return nullptr;
        const cudaError_t e = cudaMemcpy(p, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice);
        if (e != cudaSuccess) {
            err = std::string("loop_adapter: cudaMemcpy failed: ") + cudaGetErrorString(e);
            return nullptr;
        }
        return p;
    }

    void reset() {
        if (device >= 0) {
#ifdef STRATA_Q4_OPT
            const strata::core::OnDevice on_dev(device);
            if (blas != nullptr) { cublasDestroy(blas); blas = nullptr; }
            if (sh_blas != nullptr) { cublasDestroy(sh_blas); sh_blas = nullptr; }
            for (void* p : dev_allocs) cudaFree(p);
#else
            int prev = -1;
            cudaGetDevice(&prev);
            cudaSetDevice(device);
            if (blas != nullptr) { cublasDestroy(blas); blas = nullptr; }
            if (sh_blas != nullptr) { cublasDestroy(sh_blas); sh_blas = nullptr; }
            for (void* p : dev_allocs) cudaFree(p);
            if (prev >= 0 && prev != device) cudaSetDevice(prev);
#endif
        } else {
            if (blas != nullptr) { cublasDestroy(blas); blas = nullptr; }
            if (sh_blas != nullptr) { cublasDestroy(sh_blas); sh_blas = nullptr; }
            for (void* p : dev_allocs) cudaFree(p);
        }
        dev_allocs.clear();
        we = WorkspaceEntryDev{};
        mixers.clear();
        core_loras.clear();
        coda_loras.clear();
        single_pass_loras.clear();
#ifdef STRATA_LORA_FAST_CUDA
        single_pass_bf16.clear();
        merged_mask.clear();
        merged_ptrs.clear();
        premerged_ptrs.clear();
        prepared_layers.clear();
        fast_bf16 = false;
        online_hooks = 0;
        vram_bytes = 0;
#endif
        d_lora_tmp = nullptr;
        d_sh_lora_tmp = nullptr;
        d_f16_tmp = nullptr;
        max_f16_in_dim = 0;
        d_sh_f16_tmp = nullptr;
        max_sh_f16_in_dim = 0;
        d_ws_ns = nullptr;
        d_ws_na = nullptr;
        d_ws_rms = nullptr;
        d_zero = nullptr;
        ready = false;
        device = -1;
    }
};

LoopAdapter g_pub;
bool g_per_pass_cond = true;
LoopAdapterStore g_stores[kMaxDevices];

int current_dev() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxDevices) dev = 0;
    return dev;
}

LoopAdapterStore& current_store() { return g_stores[current_dev()]; }

// ================================ CUDA KERNELS ================================

__device__ __forceinline__ float warp_sum_f(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    return __shfl_sync(0xFFFFFFFFu, v, 0);
}

// Grouped RMSNorm: x [n_tok, hc * n_embd] -> out [n_tok, hc * n_embd]
// Optional rms_out [n_tok, hc] stores sqrt(mean(x^2) + eps) per (tok, stream).
// Launch: grid(hc, n_tok), block(256)
__global__ void grouped_rmsnorm_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                       float* __restrict__ out, float* __restrict__ rms_out, int n_embd, int hc,
                                       float eps) {
    const int c = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t base = ((size_t) t * (size_t) hc + (size_t) c) * (size_t) n_embd;
    const float* xr = x + base;
    const float* wr = w + (size_t) c * (size_t) n_embd;
    float* yr = out + base;

    float sum = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        const float v = xr[i];
        sum += v * v;
    }
    __shared__ float smem[8];
    const int lane = tid & 31, warp = tid >> 5;
    sum = warp_sum_f(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < (int) (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        tot = warp_sum_f(tot);
        if (tid == 0) {
            const float ms = tot / (float) n_embd + eps;
            smem[0] = rsqrtf(ms);
            if (rms_out != nullptr) rms_out[(size_t) t * (size_t) hc + (size_t) c] = sqrtf(ms);
        }
    }
    __syncthreads();
    const float inv = smem[0];
    for (int i = tid; i < n_embd; i += blockDim.x) {
        yr[i] = xr[i] * inv * wr[i];
    }
}
#ifdef STRATA_Q4_OPT
// Adapted from Niko1221/Strata PR #9090 (MIT License): opt-in weight-hoisted grouped RMSNorm for n_embd <= 2048.
__global__ void grouped_rmsnorm_hoist_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                             float* __restrict__ out, float* __restrict__ rms_out, int n_embd, int hc,
                                             float eps) {
    const int c = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t base = ((size_t) t * (size_t) hc + (size_t) c) * (size_t) n_embd;
    const float* xr = x + base;
    const float* wr = w + (size_t) c * (size_t) n_embd;
    float* yr = out + base;
    float xv[8];
    float wv[8];
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int i = tid + k * (int) blockDim.x;
        if (i < n_embd) {
            const float v = xr[i];
            xv[k] = v;
            wv[k] = wr[i];
            sum += v * v;
        }
    }
    __shared__ float smem[8];
    const int lane = tid & 31, warp = tid >> 5;
    sum = warp_sum_f(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < (int) (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        tot = warp_sum_f(tot);
        if (tid == 0) {
            const float ms = tot / (float) n_embd + eps;
            smem[0] = rsqrtf(ms);
            if (rms_out != nullptr) rms_out[(size_t) t * (size_t) hc + (size_t) c] = sqrtf(ms);
        }
    }
    __syncthreads();
    const float inv = smem[0];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int i = tid + k * (int) blockDim.x;
        if (i < n_embd) {
            yr[i] = xv[k] * inv * wv[k];
        }
    }
}
static bool loop_rmsnorm_hoist_enabled() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_RMSNORM_HOIST");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    return on;
}
static void launch_grouped_rmsnorm(dim3 grid, int block, cudaStream_t cs,
                                   const float* x, const float* w, float* out, float* rms_out,
                                   int n_embd, int hc, float eps) {
    if (block <= 256 && n_embd <= 8 * block && loop_rmsnorm_hoist_enabled()) {
        grouped_rmsnorm_hoist_kernel<<<grid, block, 0, cs>>>(x, w, out, rms_out, n_embd, hc, eps);
    } else {
        grouped_rmsnorm_kernel<<<grid, block, 0, cs>>>(x, w, out, rms_out, n_embd, hc, eps);
    }
}
#endif

// Project A: tmp[t, r] = sum_k x[t, k] * A[r, k]
// Launch: grid(rank, n_tok), block(256)
__global__ void lora_proj_a_f32_kernel(const float* __restrict__ x, int x_ld, const float* __restrict__ a,
                                       float* __restrict__ tmp, int in_dim, int rank) {
    const int r = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const float* xr = x + (size_t) t * (size_t) x_ld;
    const float* ar = a + (size_t) r * (size_t) in_dim;
    float sum = 0.0f;
    for (int k = tid; k < in_dim; k += blockDim.x) sum += xr[k] * ar[k];
    __shared__ float smem[8];
    const int lane = tid & 31, warp = tid >> 5;
    sum = warp_sum_f(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < (int) (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        tot = warp_sum_f(tot);
        if (tid == 0) tmp[(size_t) t * (size_t) rank + (size_t) r] = tot;
    }
}

__global__ void lora_proj_a_f16_kernel(const uint16_t* __restrict__ x_f16, int x_ld, const float* __restrict__ a,
                                       float* __restrict__ tmp, int in_dim, int rank) {
    const int r = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const uint16_t* xr = x_f16 + (size_t) t * (size_t) x_ld;
    const float* ar = a + (size_t) r * (size_t) in_dim;
    float sum = 0.0f;
    for (int k = tid; k < in_dim; k += blockDim.x) {
        const float xv = __half2float(*reinterpret_cast<const __half*>(&xr[k]));
        sum += xv * ar[k];
    }
    __shared__ float smem[8];
    const int lane = tid & 31, warp = tid >> 5;
    sum = warp_sum_f(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < (int) (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        tot = warp_sum_f(tot);
        if (tid == 0) tmp[(size_t) t * (size_t) rank + (size_t) r] = tot;
    }
}

// Project A over concatenated [ns, na] of width 2 * hc_dim
// Launch: grid(rank, n_tok), block(256)
__global__ void workspace_proj_a_kernel(const float* __restrict__ ns, const float* __restrict__ na,
                                        const float* __restrict__ entry_a, float* __restrict__ tmp, int hc_dim,
                                        int rank) {
    const int r = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const float* nsr = ns + (size_t) t * (size_t) hc_dim;
    const float* nar = na + (size_t) t * (size_t) hc_dim;
    const float* ar = entry_a + (size_t) r * (size_t) (2 * hc_dim);
    float sum = 0.0f;
    for (int k = tid; k < hc_dim; k += blockDim.x) {
        sum += nsr[k] * ar[k] + nar[k] * ar[hc_dim + k];
    }
    __shared__ float smem[8];
    const int lane = tid & 31, warp = tid >> 5;
    sum = warp_sum_f(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < (int) (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        tot = warp_sum_f(tot);
        if (tid == 0) tmp[(size_t) t * (size_t) rank + (size_t) r] = tot;
    }
}

// Project B and accumulate into y: y[t, o] += sum_r tmp[t, r] * b_eff[o, r]
// Launch: grid((out_dim + 255) / 256, n_tok), block(256)
__global__ void lora_proj_b_add_kernel(const float* __restrict__ tmp, const float* __restrict__ b_eff,
                                       float* __restrict__ y, int y_ld, int out_dim, int rank) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (o >= out_dim) return;
    const float* tr = tmp + (size_t) t * (size_t) rank;
    const float* br = b_eff + (size_t) o * (size_t) rank;
    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) acc += tr[r] * br[r];
    y[(size_t) t * (size_t) y_ld + (size_t) o] += acc;
}

#ifdef STRATA_LORA_FAST_CUDA
// ======================== ZERO-TAX LORA KERNELS ========================
// Opt-in switches (default 0 = byte-identical legacy path):
//   STRATA_LORA_STATIC_MERGE_Q8=1 : in-place post-load GPU merge into Q8_0 weights
//   STRATA_LORA_FAST_BF16=1       : stage-sharded BF16 online LoRA (untransposed B[out,r], coalesced/MMA)

static peft_lora::PeftLoraBundle g_host_lora_bundle;
static bool g_host_bundle_loaded = false;
static std::mutex g_premerged_mu;
static int g_dev_cc_cache[kMaxDevices] = {0};

static int device_cc_for(int dev) {
    if (dev < 0 || dev >= kMaxDevices) return 0;
    int cc = g_dev_cc_cache[dev];
    if (cc != 0) return cc;
    int maj = 0, min = 0;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
        cc = maj * 10 + min;
        g_dev_cc_cache[dev] = cc;
    }
    return cc;
}

__device__ __forceinline__ uint32_t f32x2_to_bf16x2_u32(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    uint32_t u = 0;
    memcpy(&u, &v, sizeof(u));
    return u;
}

__device__ __forceinline__ float2 bf16x2_u32_to_f32x2(uint32_t u) {
    __nv_bfloat162 v;
    memcpy(&v, &u, sizeof(v));
    return __bfloat1622float2(v);
}

__device__ __forceinline__ void bf16_add_inplace(uint16_t* dst, float delta) {
    const float cur = __uint_as_float((uint32_t) (*dst) << 16);
    const __nv_bfloat16 v = __float2bfloat16_rn(cur + delta);
    uint16_t u = 0;
    memcpy(&u, &v, sizeof(u));
    *dst = u;
}

__global__ void lora_proj_b_add_bf16out_kernel(const float* __restrict__ tmp, const float* __restrict__ b_eff,
                                               uint16_t* __restrict__ y_bf16, int y_ld, int out_dim, int rank) {
    const int o = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (o >= out_dim) return;
    const float* tr = tmp + (size_t) t * (size_t) rank;
    const float* br = b_eff + (size_t) o * (size_t) rank;
    float acc = 0.0f;
    for (int r = 0; r < rank; ++r) acc = fmaf(tr[r], br[r], acc);
    bf16_add_inplace(&y_bf16[(size_t) t * (size_t) y_ld + (size_t) o], acc);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void mma_m16n8k16_bf16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

// Static In-Place Post-Load GPU Q8_0 Merge Kernel:
//   W_new[o, k] = W_old[o, k] + sum_r B_eff[o, r] * A[r, k]  (in FP32)
//   Recomputes fresh block scale d' = amax(|W_new|) / 127.0f per 32-element Q8_0 block (fresh per-block scale rule).
//   When bf16_src != nullptr (attn_k / attn_v served as Q8_0 from BF16, #4741), reads exact BF16 directly before
//   quantizing once to Q8_0 (zero double-quant) and updates bf16_mut if provided.
//   When pk_qs_mut != nullptr && pk_d_mut != nullptr (STRATA_Q8_PACKED=1 separate copy), updates the split packed
//   qs/d planes bit-identically alongside the GGUF blocks in the same launch.
// Launch: grid(out_dim), block(256)  (8 warps/CTA, 1 warp per 32-elem Q8_0 block)
__global__ void lora_static_merge_q8_kernel(uint8_t* __restrict__ q8_data,
                                            int8_t* pk_qs_mut,
                                            __half* pk_d_mut,
                                            uint16_t* bf16_mut,
                                            const uint16_t* bf16_src,
                                            const float* __restrict__ a,
                                            const float* __restrict__ b_eff,
                                            int in_dim, int out_dim, int rank) {
    const int o = blockIdx.x;
    if (o >= out_dim) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float s_b[kMaxRank];
    for (int r = tid; r < rank; r += 256) {
        s_b[r] = b_eff[(size_t) o * (size_t) rank + (size_t) r];
    }
    __syncthreads();

    const int n_blocks = in_dim >> 5;
    uint8_t* row_q8 = q8_data + (size_t) o * (size_t) n_blocks * 34u;
    for (int b = warp; b < n_blocks; b += 8) {
        const int k = (b << 5) + lane;
        float delta = 0.0f;
        for (int r = 0; r < rank; ++r) {
            delta = fmaf(s_b[r], a[(size_t) r * (size_t) in_dim + (size_t) k], delta);
        }
        uint8_t* blk = row_q8 + (size_t) b * 34u;
        float w0 = 0.0f;
        if (bf16_src != nullptr) {
            const uint32_t u = (uint32_t) bf16_src[(size_t) o * (size_t) in_dim + (size_t) k] << 16;
            w0 = __uint_as_float(u);
        } else {
            float d0 = 0.0f;
            if (lane == 0) {
                __half dh;
                memcpy(&dh, blk, 2);
                d0 = __half2float(dh);
            }
            d0 = __shfl_sync(0xFFFFFFFFu, d0, 0);
            const int8_t q0 = static_cast<int8_t>(blk[2 + lane]);
            w0 = d0 * static_cast<float>(q0);
        }
        float w_new = w0 + delta;
        if (!isfinite(w_new)) w_new = 0.0f;

        float amax = fabsf(w_new);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
        }
        const float d_new = fminf(amax * (1.0f / 127.0f), 65504.0f);
        const __half d_h = __float2half_rn(d_new);
        const float d_stored = __half2float(d_h);
        const float id = (d_stored > 0.0f) ? (1.0f / d_stored) : 0.0f;
        int qi = __float2int_rn(w_new * id);
        if (qi > 127) qi = 127;
        else if (qi < -127) qi = -127;
        blk[2 + lane] = static_cast<uint8_t>(static_cast<int8_t>(qi));
        if (lane == 0) memcpy(blk, &d_h, 2);

        if (pk_qs_mut != nullptr && pk_d_mut != nullptr) {
            pk_qs_mut[(size_t) o * (size_t) in_dim + (size_t) k] = static_cast<int8_t>(qi);
            if (lane == 0) pk_d_mut[(size_t) o * (size_t) n_blocks + (size_t) b] = d_h;
        }

        if (bf16_mut != nullptr) {
            const __nv_bfloat16 bv = __float2bfloat16_rn(w_new);
            uint16_t bits = 0;
            memcpy(&bits, &bv, 2);
            bf16_mut[(size_t) o * (size_t) in_dim + (size_t) k] = bits;
        }
    }
}

// Static In-Place Post-Load GPU BF16 Merge Kernel (ssm_alpha, ssm_beta, ffn_gate_inp):
//   W_bf16[o, k] = bf16_rn(fp32(W_bf16[o, k]) + sum_r B_eff[o, r] * A[r, k])
// Launch: grid(out_dim), block(256)
__global__ void lora_static_merge_bf16_kernel(uint16_t* __restrict__ bf16_data,
                                              const float* __restrict__ a,
                                              const float* __restrict__ b_eff,
                                              int in_dim, int out_dim, int rank) {
    const int o = blockIdx.x;
    if (o >= out_dim) return;
    const int tid = threadIdx.x;
    __shared__ float s_b[kMaxRank];
    for (int r = tid; r < rank; r += 256) {
        s_b[r] = b_eff[(size_t) o * (size_t) rank + (size_t) r];
    }
    __syncthreads();
    uint16_t* row = bf16_data + (size_t) o * (size_t) in_dim;
    for (int k = tid; k < in_dim; k += 256) {
        float delta = 0.0f;
        for (int r = 0; r < rank; ++r) {
            delta = fmaf(s_b[r], a[(size_t) r * (size_t) in_dim + (size_t) k], delta);
        }
        const uint32_t u = (uint32_t) row[k] << 16;
        float w_new = __uint_as_float(u) + delta;
        if (!isfinite(w_new)) w_new = 0.0f;
        const __nv_bfloat16 bv = __float2bfloat16_rn(w_new);
        uint16_t bits = 0;
        memcpy(&bits, &bv, 2);
        row[k] = bits;
    }
}

// Legacy/fallback BF16 activation helpers for loop_lora_add_bf16 when STRATA_LORA_FAST_BF16=0
__global__ void bf16_to_f32_rows_kernel(const uint16_t* __restrict__ src, int src_ld, float* __restrict__ dst,
                                        int cols, int rows) {
    const size_t idx = (size_t) blockIdx.x * (size_t) blockDim.x + (size_t) threadIdx.x;
    const size_t total = (size_t) rows * (size_t) cols;
    if (idx >= total) return;
    const int r = (int) (idx / (size_t) cols);
    const int c = (int) (idx % (size_t) cols);
    const uint32_t u = (uint32_t) src[(size_t) r * (size_t) src_ld + (size_t) c] << 16;
    dst[idx] = __uint_as_float(u);
}

__global__ void lora_proj_a_bf16_kernel(const uint16_t* __restrict__ x_bf16, int x_ld, const float* __restrict__ a,
                                        float* __restrict__ tmp, int in_dim, int rank) {
    const int r = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const uint16_t* xr = x_bf16 + (size_t) t * (size_t) x_ld;
    const float* ar = a + (size_t) r * (size_t) in_dim;
    float sum = 0.0f;
    for (int k = tid; k < in_dim; k += blockDim.x) {
        const uint32_t u = (uint32_t) xr[k] << 16;
        sum += __uint_as_float(u) * ar[k];
    }
    __shared__ float smem[8];
    const int lane = tid & 31, warp = tid >> 5;
    sum = warp_sum_f(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < (int) (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        tot = warp_sum_f(tot);
        if (tid == 0) tmp[(size_t) t * (size_t) rank + (size_t) r] = tot;
    }
}

enum class LoraActKind : int { kF32 = 0, kF16 = 1, kBF16 = 2 };

struct LoraGroupA {
    const __nv_bfloat16 *a0, *a1, *a2;
    float *tmp0, *tmp1, *tmp2;
    int rank0, rank1, rank2;
    int r_off1, r_off2, r_total;
    int tile_off1, tile_off2, tile_total;
    int n_hooks;
};

struct LoraGroupB {
    const __nv_bfloat16 *b0, *b1, *b2;
    const float *tmp0, *tmp1, *tmp2;
    float *y0, *y1, *y2;
    int y_ld0, y_ld1, y_ld2;
    int out0, out1, out2;
    int rank0, rank1, rank2;
    int block_off1, block_off2, block_total;
    int n_hooks;
};

// Fused-Group A projection for M <= 64 (decode c=1..16 and short prefill):
//   Computes Tmp_h[t, r] = sum_k X[t, k] * A_h[r, k] across 1..3 hooks sharing X, reading A via 128-bit LDG.128
//   once across all M_UNROLL tokens in registers (0 local spills).
// Launch: grid(grp.r_off[n_hooks], ceil(n_tok / M_UNROLL)), block(256)
template <LoraActKind Act, int M_UNROLL>
__global__ void lora_a_bf16_small_m_kernel(const void* __restrict__ x_void, int x_ld,
                                           LoraGroupA grp, int in_dim, int n_tok) {
    const int g_r = blockIdx.x;
    const __nv_bfloat16* a_mat = grp.a0;
    float* tmp_out = grp.tmp0;
    int rank_h = grp.rank0;
    int r = g_r;
    if (grp.n_hooks > 1 && g_r >= grp.r_off1) {
        if (grp.n_hooks > 2 && g_r >= grp.r_off2) {
            a_mat = grp.a2; tmp_out = grp.tmp2; rank_h = grp.rank2; r = g_r - grp.r_off2;
        } else {
            a_mat = grp.a1; tmp_out = grp.tmp1; rank_h = grp.rank1; r = g_r - grp.r_off1;
        }
    }
    if (r >= rank_h) return;

    const int m0 = blockIdx.y * M_UNROLL;
    const int m_rem = n_tok - m0;
    if (m_rem <= 0) return;

    const __nv_bfloat16* ar = a_mat + (size_t) r * (size_t) in_dim;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    float acc[M_UNROLL];
    #pragma unroll
    for (int t = 0; t < M_UNROLL; ++t) acc[t] = 0.0f;

    const bool a_vec_ok = (((uintptr_t) ar & 15u) == 0u) && ((in_dim & 7) == 0);
    if (a_vec_ok) {
        const bool x_vec_ok = (Act == LoraActKind::kF32)
            ? ((((uintptr_t) x_void & 15u) == 0u) && ((x_ld & 3) == 0))
            : ((((uintptr_t) x_void & 15u) == 0u) && ((x_ld & 7) == 0));
        for (int k = tid * 8; k < in_dim; k += 256 * 8) {
            const uint4 av = *reinterpret_cast<const uint4*>(ar + k);
            const float2 a01 = bf16x2_u32_to_f32x2(av.x);
            const float2 a23 = bf16x2_u32_to_f32x2(av.y);
            const float2 a45 = bf16x2_u32_to_f32x2(av.z);
            const float2 a67 = bf16x2_u32_to_f32x2(av.w);

            #pragma unroll
            for (int t = 0; t < M_UNROLL; ++t) {
                if (t < m_rem) {
                    const int tm = m0 + t;
                    if constexpr (Act == LoraActKind::kF16) {
                        const uint16_t* xr = static_cast<const uint16_t*>(x_void) + (size_t) tm * (size_t) x_ld + k;
                        if (x_vec_ok) {
                            const uint4 xv = *reinterpret_cast<const uint4*>(xr);
                            __half2 h0, h1, h2, h3;
                            memcpy(&h0, &xv.x, 4); memcpy(&h1, &xv.y, 4);
                            memcpy(&h2, &xv.z, 4); memcpy(&h3, &xv.w, 4);
                            const float2 x01 = __half22float2(h0);
                            const float2 x23 = __half22float2(h1);
                            const float2 x45 = __half22float2(h2);
                            const float2 x67 = __half22float2(h3);
                            acc[t] = fmaf(x01.x, a01.x, fmaf(x01.y, a01.y,
                                     fmaf(x23.x, a23.x, fmaf(x23.y, a23.y,
                                     fmaf(x45.x, a45.x, fmaf(x45.y, a45.y,
                                     fmaf(x67.x, a67.x, fmaf(x67.y, a67.y, acc[t]))))))));
                        } else {
                            acc[t] = fmaf(__half2float(*reinterpret_cast<const __half*>(xr + 0)), a01.x,
                                     fmaf(__half2float(*reinterpret_cast<const __half*>(xr + 1)), a01.y,
                                     fmaf(__half2float(*reinterpret_cast<const __half*>(xr + 2)), a23.x,
                                     fmaf(__half2float(*reinterpret_cast<const __half*>(xr + 3)), a23.y,
                                     fmaf(__half2float(*reinterpret_cast<const __half*>(xr + 4)), a45.x,
                                     fmaf(__half2float(*reinterpret_cast<const __half*>(xr + 5)), a45.y,
                                     fmaf(__half2float(*reinterpret_cast<const __half*>(xr + 6)), a67.x,
                                     fmaf(__half2float(*reinterpret_cast<const __half*>(xr + 7)), a67.y, acc[t]))))))));
                        }
                    } else if constexpr (Act == LoraActKind::kBF16) {
                        const uint16_t* xr = static_cast<const uint16_t*>(x_void) + (size_t) tm * (size_t) x_ld + k;
                        if (x_vec_ok) {
                            const uint4 xv = *reinterpret_cast<const uint4*>(xr);
                            const float2 x01 = bf16x2_u32_to_f32x2(xv.x);
                            const float2 x23 = bf16x2_u32_to_f32x2(xv.y);
                            const float2 x45 = bf16x2_u32_to_f32x2(xv.z);
                            const float2 x67 = bf16x2_u32_to_f32x2(xv.w);
                            acc[t] = fmaf(x01.x, a01.x, fmaf(x01.y, a01.y,
                                     fmaf(x23.x, a23.x, fmaf(x23.y, a23.y,
                                     fmaf(x45.x, a45.x, fmaf(x45.y, a45.y,
                                     fmaf(x67.x, a67.x, fmaf(x67.y, a67.y, acc[t]))))))));
                        } else {
                            auto rd_bf = [&](int off) -> float {
                                return __uint_as_float((uint32_t) xr[off] << 16);
                            };
                            acc[t] = fmaf(rd_bf(0), a01.x, fmaf(rd_bf(1), a01.y,
                                     fmaf(rd_bf(2), a23.x, fmaf(rd_bf(3), a23.y,
                                     fmaf(rd_bf(4), a45.x, fmaf(rd_bf(5), a45.y,
                                     fmaf(rd_bf(6), a67.x, fmaf(rd_bf(7), a67.y, acc[t]))))))));
                        }
                    } else {
                        const float* xr = static_cast<const float*>(x_void) + (size_t) tm * (size_t) x_ld + k;
                        if (x_vec_ok) {
                            const float4 x0 = *reinterpret_cast<const float4*>(xr);
                            const float4 x1 = *reinterpret_cast<const float4*>(xr + 4);
                            acc[t] = fmaf(x0.x, a01.x, fmaf(x0.y, a01.y,
                                     fmaf(x0.z, a23.x, fmaf(x0.w, a23.y,
                                     fmaf(x1.x, a45.x, fmaf(x1.y, a45.y,
                                     fmaf(x1.z, a67.x, fmaf(x1.w, a67.y, acc[t]))))))));
                        } else {
                            acc[t] = fmaf(xr[0], a01.x, fmaf(xr[1], a01.y,
                                     fmaf(xr[2], a23.x, fmaf(xr[3], a23.y,
                                     fmaf(xr[4], a45.x, fmaf(xr[5], a45.y,
                                     fmaf(xr[6], a67.x, fmaf(xr[7], a67.y, acc[t]))))))));
                        }
                    }
                }
            }
        }
    } else {
        for (int k = tid; k < in_dim; k += 256) {
            const float av = __bfloat162float(ar[k]);
            #pragma unroll
            for (int t = 0; t < M_UNROLL; ++t) {
                if (t < m_rem) {
                    const int tm = m0 + t;
                    if constexpr (Act == LoraActKind::kF16) {
                        const uint16_t* xr = static_cast<const uint16_t*>(x_void) + (size_t) tm * (size_t) x_ld;
                        acc[t] = fmaf(__half2float(*reinterpret_cast<const __half*>(xr + k)), av, acc[t]);
                    } else if constexpr (Act == LoraActKind::kBF16) {
                        const uint16_t* xr = static_cast<const uint16_t*>(x_void) + (size_t) tm * (size_t) x_ld;
                        acc[t] = fmaf(__uint_as_float((uint32_t) xr[k] << 16), av, acc[t]);
                    } else {
                        const float* xr = static_cast<const float*>(x_void) + (size_t) tm * (size_t) x_ld;
                        acc[t] = fmaf(xr[k], av, acc[t]);
                    }
                }
            }
        }
    }

    __shared__ float smem[8][M_UNROLL];
    #pragma unroll
    for (int t = 0; t < M_UNROLL; ++t) {
        const float ws = warp_sum_f(acc[t]);
        if (lane == 0) smem[warp][t] = ws;
    }
    __syncthreads();
    if (warp == 0) {
        #pragma unroll
        for (int t = 0; t < M_UNROLL; ++t) {
            if (t < m_rem) {
                const float v = (lane < 8) ? smem[lane][t] : 0.0f;
                const float tot = warp_sum_f(v);
                if (lane == 0) tmp_out[(size_t) (m0 + t) * (size_t) rank_h + (size_t) r] = tot;
            }
        }
    }
}

template <LoraActKind Act>
__device__ __forceinline__ void load_x8_to_bf16x2(const void* x_void, int x_ld, int gm, int gk,
                                                  int in_dim, bool x_vec_ok,
                                                  uint32_t& xv0, uint32_t& xv1, uint32_t& xv2, uint32_t& xv3) {
    if constexpr (Act == LoraActKind::kF16) {
        const uint16_t* xr = static_cast<const uint16_t*>(x_void) + (size_t) gm * (size_t) x_ld + gk;
        if (x_vec_ok && gk + 7 < in_dim) {
            const uint4 raw = *reinterpret_cast<const uint4*>(xr);
            __half2 h0, h1, h2, h3;
            memcpy(&h0, &raw.x, 4); memcpy(&h1, &raw.y, 4);
            memcpy(&h2, &raw.z, 4); memcpy(&h3, &raw.w, 4);
            const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
            const float2 f2 = __half22float2(h2), f3 = __half22float2(h3);
            xv0 = f32x2_to_bf16x2_u32(f0.x, f0.y);
            xv1 = f32x2_to_bf16x2_u32(f1.x, f1.y);
            xv2 = f32x2_to_bf16x2_u32(f2.x, f2.y);
            xv3 = f32x2_to_bf16x2_u32(f3.x, f3.y);
        } else {
            auto rd = [&](int off) -> float {
                return (gk + off < in_dim) ? __half2float(*reinterpret_cast<const __half*>(xr + off)) : 0.0f;
            };
            xv0 = f32x2_to_bf16x2_u32(rd(0), rd(1));
            xv1 = f32x2_to_bf16x2_u32(rd(2), rd(3));
            xv2 = f32x2_to_bf16x2_u32(rd(4), rd(5));
            xv3 = f32x2_to_bf16x2_u32(rd(6), rd(7));
        }
    } else if constexpr (Act == LoraActKind::kBF16) {
        const uint16_t* xr = static_cast<const uint16_t*>(x_void) + (size_t) gm * (size_t) x_ld + gk;
        if (x_vec_ok && gk + 7 < in_dim) {
            const uint4 raw = *reinterpret_cast<const uint4*>(xr);
            xv0 = raw.x; xv1 = raw.y; xv2 = raw.z; xv3 = raw.w;
        } else {
            auto pack2 = [&](int off) -> uint32_t {
                const uint32_t lo = (gk + off < in_dim) ? (uint32_t) xr[off] : 0u;
                const uint32_t hi = (gk + off + 1 < in_dim) ? (uint32_t) xr[off + 1] : 0u;
                return lo | (hi << 16);
            };
            xv0 = pack2(0); xv1 = pack2(2); xv2 = pack2(4); xv3 = pack2(6);
        }
    } else {
        const float* xr = static_cast<const float*>(x_void) + (size_t) gm * (size_t) x_ld + gk;
        if (x_vec_ok && gk + 7 < in_dim) {
            const float4 f0 = *reinterpret_cast<const float4*>(xr);
            const float4 f1 = *reinterpret_cast<const float4*>(xr + 4);
            xv0 = f32x2_to_bf16x2_u32(f0.x, f0.y);
            xv1 = f32x2_to_bf16x2_u32(f0.z, f0.w);
            xv2 = f32x2_to_bf16x2_u32(f1.x, f1.y);
            xv3 = f32x2_to_bf16x2_u32(f1.z, f1.w);
        } else {
            auto rd = [&](int off) -> float { return (gk + off < in_dim) ? xr[off] : 0.0f; };
            xv0 = f32x2_to_bf16x2_u32(rd(0), rd(1));
            xv1 = f32x2_to_bf16x2_u32(rd(2), rd(3));
            xv2 = f32x2_to_bf16x2_u32(rd(4), rd(5));
            xv3 = f32x2_to_bf16x2_u32(rd(6), rd(7));
        }
    }
}

// Fused-Group A projection for M > 64 using native sm_80+ Tensor Core mma.m16n8k16.f32.bf16.bf16.f32:
//   Tile: BM=16 tokens, BN=16 ranks, BK=64 (4 warps = 128 threads: 2 along N x 2 splitting K -> 0 atomics).
//   Stride-36 uint32 SMEM -> 0 bank conflicts on mma fragment reads.
// Launch: grid(grp.tile_off[n_hooks], (n_tok + 15) / 16), block(128)
template <LoraActKind Act>
__global__ void lora_a_bf16_mma_kernel(const void* __restrict__ x_void, int x_ld,
                                       LoraGroupA grp, int in_dim, int n_tok) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int bx = blockIdx.x;
    const __nv_bfloat16* a_mat = grp.a0;
    float* tmp_out = grp.tmp0;
    int rank_h = grp.rank0;
    int r_base = bx * 16;
    if (grp.n_hooks > 1 && bx >= grp.tile_off1) {
        if (grp.n_hooks > 2 && bx >= grp.tile_off2) {
            a_mat = grp.a2; tmp_out = grp.tmp2; rank_h = grp.rank2; r_base = (bx - grp.tile_off2) * 16;
        } else {
            a_mat = grp.a1; tmp_out = grp.tmp1; rank_h = grp.rank1; r_base = (bx - grp.tile_off1) * 16;
        }
    }
    const int m_base = blockIdx.y * 16;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int warp_n = warp & 1;
    const int warp_k = warp >> 1;
    const int g = lane >> 2;
    const int t = lane & 3;

    // 16 rows x 64 bf16 (32 uint32), stride 36 uint32 -> 4*g + t mod 32 = 32 distinct banks (0 conflicts)
    __shared__ uint32_t s_x[16][36];
    __shared__ uint32_t s_a[16][36];
    __shared__ float s_red[16][16];

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    const int ld_row = tid >> 3;     // 0..15
    const int ld_col8 = tid & 7;     // 0..7 (8 elems = 4 uint32 per thread)
    const int gm = m_base + ld_row;
    const int gr = r_base + ld_row;
    const bool m_ok = (gm < n_tok);
    const bool r_ok = (gr < rank_h);
    const bool a_vec_ok = (((uintptr_t) a_mat & 15u) == 0u) && ((in_dim & 7) == 0);
    const bool x_vec_ok = (Act == LoraActKind::kF32)
        ? ((((uintptr_t) x_void & 15u) == 0u) && ((x_ld & 3) == 0))
        : ((((uintptr_t) x_void & 15u) == 0u) && ((x_ld & 7) == 0));

    for (int k0 = 0; k0 < in_dim; k0 += 64) {
        const int gk = k0 + ld_col8 * 8;
        // Load s_x[ld_row][ld_col8*4 + 0..3]
        uint32_t xv0 = 0u, xv1 = 0u, xv2 = 0u, xv3 = 0u;
        if (m_ok && gk < in_dim) {
            load_x8_to_bf16x2<Act>(x_void, x_ld, gm, gk, in_dim, x_vec_ok, xv0, xv1, xv2, xv3);
        }
        s_x[ld_row][ld_col8 * 4 + 0] = xv0;
        s_x[ld_row][ld_col8 * 4 + 1] = xv1;
        s_x[ld_row][ld_col8 * 4 + 2] = xv2;
        s_x[ld_row][ld_col8 * 4 + 3] = xv3;

        // Load s_a[ld_row][ld_col8*4 + 0..3]
        uint32_t av0 = 0u, av1 = 0u, av2 = 0u, av3 = 0u;
        if (r_ok && gk < in_dim) {
            const __nv_bfloat16* ar = a_mat + (size_t) gr * (size_t) in_dim + gk;
            if (a_vec_ok && gk + 7 < in_dim) {
                const uint4 raw = *reinterpret_cast<const uint4*>(ar);
                av0 = raw.x; av1 = raw.y; av2 = raw.z; av3 = raw.w;
            } else {
                auto rd_a = [&](int off) -> float {
                    return (gk + off < in_dim) ? __bfloat162float(ar[off]) : 0.0f;
                };
                av0 = f32x2_to_bf16x2_u32(rd_a(0), rd_a(1));
                av1 = f32x2_to_bf16x2_u32(rd_a(2), rd_a(3));
                av2 = f32x2_to_bf16x2_u32(rd_a(4), rd_a(5));
                av3 = f32x2_to_bf16x2_u32(rd_a(6), rd_a(7));
            }
        }
        s_a[ld_row][ld_col8 * 4 + 0] = av0;
        s_a[ld_row][ld_col8 * 4 + 1] = av1;
        s_a[ld_row][ld_col8 * 4 + 2] = av2;
        s_a[ld_row][ld_col8 * 4 + 3] = av3;

        __syncthreads();

        const int k_half = warp_k * 16;  // 0 or 16 uint32 (= 0 or 32 bf16)
        const int n_row = warp_n * 8 + g;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int ko = k_half + ks * 8;
            const uint32_t a0 = s_x[g][ko + t];
            const uint32_t a1 = s_x[g + 8][ko + t];
            const uint32_t a2 = s_x[g][ko + t + 4];
            const uint32_t a3 = s_x[g + 8][ko + t + 4];
            const uint32_t b0 = s_a[n_row][ko + t];
            const uint32_t b1 = s_a[n_row][ko + t + 4];
            mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }

        __syncthreads();
    }

    const int nc0 = warp_n * 8 + t * 2;
    if (warp_k == 1) {
        s_red[g][nc0]         = d0;
        s_red[g][nc0 + 1]     = d1;
        s_red[g + 8][nc0]     = d2;
        s_red[g + 8][nc0 + 1] = d3;
    }
    __syncthreads();
    if (warp_k == 0) {
        d0 += s_red[g][nc0];
        d1 += s_red[g][nc0 + 1];
        d2 += s_red[g + 8][nc0];
        d3 += s_red[g + 8][nc0 + 1];
        const int c0 = r_base + nc0;
        const int r0 = m_base + g;
        const int r1 = m_base + g + 8;
        if (r0 < n_tok) {
            if (c0 < rank_h)     tmp_out[(size_t) r0 * (size_t) rank_h + (size_t) c0]     = d0;
            if (c0 + 1 < rank_h) tmp_out[(size_t) r0 * (size_t) rank_h + (size_t) c0 + 1] = d1;
        }
        if (r1 < n_tok) {
            if (c0 < rank_h)     tmp_out[(size_t) r1 * (size_t) rank_h + (size_t) c0]     = d2;
            if (c0 + 1 < rank_h) tmp_out[(size_t) r1 * (size_t) rank_h + (size_t) c0 + 1] = d3;
        }
    }
#else
    (void) x_void; (void) x_ld; (void) grp; (void) in_dim; (void) n_tok;
#endif
}

// 2-Warp Dedicated r=8 A-Projection MMA Kernel (M > 64, all_r8, sm_80+):
//   Tile: BM=16 tokens, BN=8 ranks (exact match for r=8 -> 0% wasted warps, 2x higher SM occupancy vs BN=16),
//   BK=64 (2 warps = 64 threads splitting K=64 -> 0 atomics, 3.9 KiB SMEM, 0 local spills).
// Launch: grid(grp.n_hooks, (n_tok + 15) / 16), block(64)
template <LoraActKind Act>
__global__ void lora_a_bf16_mma_r8_kernel(const void* __restrict__ x_void, int x_ld,
                                          LoraGroupA grp, int in_dim, int n_tok) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int bx = blockIdx.x;
    const __nv_bfloat16* a_mat = (bx == 0) ? grp.a0 : ((bx == 1) ? grp.a1 : grp.a2);
    float* tmp_out = (bx == 0) ? grp.tmp0 : ((bx == 1) ? grp.tmp1 : grp.tmp2);
    const int m_base = blockIdx.y * 16;

    const int tid = threadIdx.x;     // 0..63
    const int lane = tid & 31;
    const int warp = tid >> 5;       // 0 or 1 (splits BK=64 into [0..31] and [32..63])
    const int g = lane >> 2;         // 0..7
    const int t = lane & 3;          // 0..3

    __shared__ uint32_t s_x[16][36];
    __shared__ uint32_t s_a[8][36];
    __shared__ float s_red[16][8];

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    const int ld_row0 = tid >> 3;    // 0..7
    const int ld_col8 = tid & 7;     // 0..7 (8 elems = 4 uint32 per thread)
    const bool a_vec_ok = (((uintptr_t) a_mat & 15u) == 0u) && ((in_dim & 7) == 0);
    const bool x_vec_ok = (Act == LoraActKind::kF32)
        ? ((((uintptr_t) x_void & 15u) == 0u) && ((x_ld & 3) == 0))
        : ((((uintptr_t) x_void & 15u) == 0u) && ((x_ld & 7) == 0));

    for (int k0 = 0; k0 < in_dim; k0 += 64) {
        const int gk = k0 + ld_col8 * 8;
        // Load s_x[0..15][0..31] in 2 passes of 8 rows across 64 threads
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int lrow = ld_row0 + (p << 3);
            const int gm = m_base + lrow;
            uint32_t xv0 = 0u, xv1 = 0u, xv2 = 0u, xv3 = 0u;
            if (gm < n_tok && gk < in_dim) {
                load_x8_to_bf16x2<Act>(x_void, x_ld, gm, gk, in_dim, x_vec_ok, xv0, xv1, xv2, xv3);
            }
            s_x[lrow][ld_col8 * 4 + 0] = xv0;
            s_x[lrow][ld_col8 * 4 + 1] = xv1;
            s_x[lrow][ld_col8 * 4 + 2] = xv2;
            s_x[lrow][ld_col8 * 4 + 3] = xv3;
        }

        // Load s_a[0..7][0..31]: exact 1:1 mapping (64 threads = 8 rows x 8 chunks of 8 bf16)
        uint32_t av0 = 0u, av1 = 0u, av2 = 0u, av3 = 0u;
        if (gk < in_dim) {
            const __nv_bfloat16* ar = a_mat + (size_t) ld_row0 * (size_t) in_dim + gk;
            if (a_vec_ok && gk + 7 < in_dim) {
                const uint4 raw = *reinterpret_cast<const uint4*>(ar);
                av0 = raw.x; av1 = raw.y; av2 = raw.z; av3 = raw.w;
            } else {
                auto rd_a = [&](int off) -> float {
                    return (gk + off < in_dim) ? __bfloat162float(ar[off]) : 0.0f;
                };
                av0 = f32x2_to_bf16x2_u32(rd_a(0), rd_a(1));
                av1 = f32x2_to_bf16x2_u32(rd_a(2), rd_a(3));
                av2 = f32x2_to_bf16x2_u32(rd_a(4), rd_a(5));
                av3 = f32x2_to_bf16x2_u32(rd_a(6), rd_a(7));
            }
        }
        s_a[ld_row0][ld_col8 * 4 + 0] = av0;
        s_a[ld_row0][ld_col8 * 4 + 1] = av1;
        s_a[ld_row0][ld_col8 * 4 + 2] = av2;
        s_a[ld_row0][ld_col8 * 4 + 3] = av3;

        __syncthreads();

        const int k_half = warp * 16;  // 0 or 16 uint32 (= 0 or 32 bf16)
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int ko = k_half + ks * 8;
            const uint32_t a0 = s_x[g][ko + t];
            const uint32_t a1 = s_x[g + 8][ko + t];
            const uint32_t a2 = s_x[g][ko + t + 4];
            const uint32_t a3 = s_x[g + 8][ko + t + 4];
            const uint32_t b0 = s_a[g][ko + t];
            const uint32_t b1 = s_a[g][ko + t + 4];
            mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }

        __syncthreads();
    }

    const int nc0 = t * 2;  // 0, 2, 4, 6
    if (warp == 1) {
        s_red[g][nc0]         = d0;
        s_red[g][nc0 + 1]     = d1;
        s_red[g + 8][nc0]     = d2;
        s_red[g + 8][nc0 + 1] = d3;
    }
    __syncthreads();
    if (warp == 0) {
        d0 += s_red[g][nc0];
        d1 += s_red[g][nc0 + 1];
        d2 += s_red[g + 8][nc0];
        d3 += s_red[g + 8][nc0 + 1];
        const int r0 = m_base + g;
        const int r1 = m_base + g + 8;
        if (r0 < n_tok) {
            tmp_out[(size_t) r0 * 8u + (size_t) nc0]     = d0;
            tmp_out[(size_t) r0 * 8u + (size_t) nc0 + 1] = d1;
        }
        if (r1 < n_tok) {
            tmp_out[(size_t) r1 * 8u + (size_t) nc0]     = d2;
            tmp_out[(size_t) r1 * 8u + (size_t) nc0 + 1] = d3;
        }
    }
#else
    (void) x_void; (void) x_ld; (void) grp; (void) in_dim; (void) n_tok;
#endif
}

// Fast Register-Only BF16 B Kernel for rank == 8 (ALL token counts M = 1..256: decode c=1..16 AND prefill!):
//   1 row of untransposed BF16 B[out_dim][8] = exactly 16 B (1x uint4 LDG.128 per thread!).
//   1 thread = 1 output row -> 100% coalesced 512 B/warp, ZERO warp shuffles, ZERO SMEM for B,
//   ZERO acc[] register array (accumulates & stores per token while reusing the 8 B weights M_UNROLL times!).
//   ~28 registers/thread -> 0 local spills, 100% SM occupancy on both sm_89 and sm_86.
// Launch: grid(g256.block_total, ceil(n_tok / M_UNROLL)), block(256)
template <int M_UNROLL, bool Y_BF16 = false>
__global__ void lora_b_bf16_r8_kernel(LoraGroupB grp, int n_tok) {
    const int bx = blockIdx.x;
    const __nv_bfloat16* b_mat = grp.b0;
    const float* tmp_h = grp.tmp0;
    float* y_h = grp.y0;
    int y_ld = grp.y_ld0;
    int out_dim = grp.out0;
    int o_base = bx * 256;
    if (grp.n_hooks > 1 && bx >= grp.block_off1) {
        if (grp.n_hooks > 2 && bx >= grp.block_off2) {
            b_mat = grp.b2; tmp_h = grp.tmp2; y_h = grp.y2; y_ld = grp.y_ld2; out_dim = grp.out2;
            o_base = (bx - grp.block_off2) * 256;
        } else {
            b_mat = grp.b1; tmp_h = grp.tmp1; y_h = grp.y1; y_ld = grp.y_ld1; out_dim = grp.out1;
            o_base = (bx - grp.block_off1) * 256;
        }
    }

    const int m0 = blockIdx.y * M_UNROLL;
    const int m_rem = n_tok - m0;
    if (m_rem <= 0) return;

    const int tid = threadIdx.x;
    __shared__ alignas(16) float s_tmp[M_UNROLL][8];
    const int m_tile = (m_rem < M_UNROLL) ? m_rem : M_UNROLL;
    const int n_load = m_tile * 8;
    const float* tmp_base = tmp_h + (size_t) m0 * 8u;
    for (int i = tid; i < n_load; i += 256) {
        s_tmp[i >> 3][i & 7] = tmp_base[i];
    }
    __syncthreads();

    const int o = o_base + tid;
    if (o >= out_dim) return;

    const uint4 b_raw = *reinterpret_cast<const uint4*>(b_mat + (size_t) o * 8u);
    const float2 b01 = bf16x2_u32_to_f32x2(b_raw.x);
    const float2 b23 = bf16x2_u32_to_f32x2(b_raw.y);
    const float2 b45 = bf16x2_u32_to_f32x2(b_raw.z);
    const float2 b67 = bf16x2_u32_to_f32x2(b_raw.w);

    #pragma unroll
    for (int t = 0; t < M_UNROLL; ++t) {
        if (t < m_tile) {
            const float4 t0 = *reinterpret_cast<const float4*>(&s_tmp[t][0]);
            const float4 t1 = *reinterpret_cast<const float4*>(&s_tmp[t][4]);
            const float acc = fmaf(t0.x, b01.x, fmaf(t0.y, b01.y,
                              fmaf(t0.z, b23.x, fmaf(t0.w, b23.y,
                              fmaf(t1.x, b45.x, fmaf(t1.y, b45.y,
                              fmaf(t1.z, b67.x, t1.w * b67.y)))))));
            if constexpr (Y_BF16) {
                uint16_t* const yb = reinterpret_cast<uint16_t*>(y_h);
                bf16_add_inplace(&yb[(size_t) (m0 + t) * (size_t) y_ld + (size_t) o], acc);
            } else {
                y_h[(size_t) (m0 + t) * (size_t) y_ld + (size_t) o] += acc;
            }
        }
    }
}

// Fast Register-Only BF16 B Kernel for rank == 16, M <= 8 (decode c=1..8):
//   1 row of untransposed BF16 B[out_dim][16] = 32 B (2x uint4 -> 2 lanes/row, 128 output rows/CTA).
//   1x LDG.128 per lane (512 B coalesced/warp) + 1x uniform __shfl_xor_sync(..., 1), ZERO acc[] array -> 0 spills.
// Launch: grid(g128.block_total), block(256)
template <int M_UNROLL, bool Y_BF16 = false>
__global__ void lora_b_bf16_r16_small_m_kernel(LoraGroupB grp, int n_tok) {
    const int bx = blockIdx.x;
    const __nv_bfloat16* b_mat = grp.b0;
    const float* tmp_h = grp.tmp0;
    float* y_h = grp.y0;
    int y_ld = grp.y_ld0;
    int out_dim = grp.out0;
    int o_base = bx * 128;
    if (grp.n_hooks > 1 && bx >= grp.block_off1) {
        if (grp.n_hooks > 2 && bx >= grp.block_off2) {
            b_mat = grp.b2; tmp_h = grp.tmp2; y_h = grp.y2; y_ld = grp.y_ld2; out_dim = grp.out2;
            o_base = (bx - grp.block_off2) * 128;
        } else {
            b_mat = grp.b1; tmp_h = grp.tmp1; y_h = grp.y1; y_ld = grp.y_ld1; out_dim = grp.out1;
            o_base = (bx - grp.block_off1) * 128;
        }
    }

    const int tid = threadIdx.x;
    __shared__ alignas(16) float s_tmp[M_UNROLL][16];
    for (int i = tid; i < n_tok * 16; i += 256) {
        s_tmp[i >> 4][i & 15] = tmp_h[i];
    }
    __syncthreads();

    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row_in_warp = lane >> 1;   // 0..15
    const int k_half = lane & 1;         // 0 or 1 -> 8 bf16 = 16 B
    const int k_base = k_half << 3;      // 0 or 8
    const int o = o_base + (warp << 4) + row_in_warp;

    uint4 b_raw = {0u, 0u, 0u, 0u};
    if (o < out_dim) {
        b_raw = *reinterpret_cast<const uint4*>(b_mat + (size_t) o * 16u + (size_t) k_base);
    }
    const float2 b01 = bf16x2_u32_to_f32x2(b_raw.x);
    const float2 b23 = bf16x2_u32_to_f32x2(b_raw.y);
    const float2 b45 = bf16x2_u32_to_f32x2(b_raw.z);
    const float2 b67 = bf16x2_u32_to_f32x2(b_raw.w);

    #pragma unroll
    for (int t = 0; t < M_UNROLL; ++t) {
        float acc = 0.0f;
        if (t < n_tok) {
            const float4 t0 = *reinterpret_cast<const float4*>(&s_tmp[t][k_base]);
            const float4 t1 = *reinterpret_cast<const float4*>(&s_tmp[t][k_base + 4]);
            acc = fmaf(t0.x, b01.x, fmaf(t0.y, b01.y,
                  fmaf(t0.z, b23.x, fmaf(t0.w, b23.y,
                  fmaf(t1.x, b45.x, fmaf(t1.y, b45.y,
                  fmaf(t1.z, b67.x, t1.w * b67.y)))))));
        }
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
        if (t < n_tok && k_half == 0 && o < out_dim) {
            if constexpr (Y_BF16) {
                uint16_t* const yb = reinterpret_cast<uint16_t*>(y_h);
                bf16_add_inplace(&yb[(size_t) t * (size_t) y_ld + (size_t) o], acc);
            } else {
                y_h[(size_t) t * (size_t) y_ld + (size_t) o] += acc;
            }
        }
    }
}

// Fast BF16 B kernel (M <= 8, rank == 32):
//   UNTRANSPOSED bf16 B[out_dim][32] (64 B/row): 4 lanes/row (row = lane >> 2, k = lane & 3),
//   issuing 1x LDG.128 at lane*16 bytes = 512 B 100% coalesced per warp + 2x __shfl_xor_sync.
//   Supports 1..3 fused output hooks in ONE launch; all M_UNROLL accumulators in pure registers (0 spills).
// Launch: grid(grp.block_off[n_hooks]), block(256)
template <int M_UNROLL, bool Y_BF16 = false>
__global__ void lora_b_bf16_r32_small_m_kernel(LoraGroupB grp, int n_tok) {
    const int bx = blockIdx.x;
    const __nv_bfloat16* b_mat = grp.b0;
    const float* tmp_h = grp.tmp0;
    float* y_h = grp.y0;
    int y_ld = grp.y_ld0;
    int out_dim = grp.out0;
    int o_base = bx * 64;
    if (grp.n_hooks > 1 && bx >= grp.block_off1) {
        if (grp.n_hooks > 2 && bx >= grp.block_off2) {
            b_mat = grp.b2; tmp_h = grp.tmp2; y_h = grp.y2; y_ld = grp.y_ld2; out_dim = grp.out2;
            o_base = (bx - grp.block_off2) * 64;
        } else {
            b_mat = grp.b1; tmp_h = grp.tmp1; y_h = grp.y1; y_ld = grp.y_ld1; out_dim = grp.out1;
            o_base = (bx - grp.block_off1) * 64;
        }
    }

    const int tid = threadIdx.x;
    __shared__ float s_tmp[M_UNROLL][32];
    for (int i = tid; i < n_tok * 32; i += 256) {
        s_tmp[i >> 5][i & 31] = tmp_h[i];
    }
    __syncthreads();

    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row_in_warp = lane >> 2;   // 0..7
    const int k_quarter = lane & 3;      // 0..3 -> 8 bf16 = 16 B
    const int k_base = k_quarter << 3;   // 0, 8, 16, 24
    const int o = o_base + (warp << 3) + row_in_warp;

    uint4 b_raw = {0u, 0u, 0u, 0u};
    if (o < out_dim) {
        b_raw = *reinterpret_cast<const uint4*>(b_mat + (size_t) o * 32u + (size_t) k_base);
    }
    const float2 b01 = bf16x2_u32_to_f32x2(b_raw.x);
    const float2 b23 = bf16x2_u32_to_f32x2(b_raw.y);
    const float2 b45 = bf16x2_u32_to_f32x2(b_raw.z);
    const float2 b67 = bf16x2_u32_to_f32x2(b_raw.w);

    float acc[M_UNROLL];
    #pragma unroll
    for (int t = 0; t < M_UNROLL; ++t) {
        if (t < n_tok) {
            const float4 t0 = *reinterpret_cast<const float4*>(&s_tmp[t][k_base]);
            const float4 t1 = *reinterpret_cast<const float4*>(&s_tmp[t][k_base + 4]);
            acc[t] = fmaf(t0.x, b01.x, fmaf(t0.y, b01.y,
                     fmaf(t0.z, b23.x, fmaf(t0.w, b23.y,
                     fmaf(t1.x, b45.x, fmaf(t1.y, b45.y,
                     fmaf(t1.z, b67.x, t1.w * b67.y)))))));
        } else {
            acc[t] = 0.0f;
        }
    }
    // Uniform warp-wide quarter-warp reduction (all 32 lanes participate -> 0 divergence!)
    #pragma unroll
    for (int t = 0; t < M_UNROLL; ++t) {
        acc[t] += __shfl_xor_sync(0xFFFFFFFFu, acc[t], 1);
        acc[t] += __shfl_xor_sync(0xFFFFFFFFu, acc[t], 2);
    }
    if (k_quarter == 0 && o < out_dim) {
        #pragma unroll
        for (int t = 0; t < M_UNROLL; ++t) {
            if (t < n_tok) {
                if constexpr (Y_BF16) {
                    uint16_t* const yb = reinterpret_cast<uint16_t*>(y_h);
                    bf16_add_inplace(&yb[(size_t) t * (size_t) y_ld + (size_t) o], acc[t]);
                } else {
                    y_h[(size_t) t * (size_t) y_ld + (size_t) o] += acc[t];
                }
            }
        }
    }
}

// Fast BF16 B MMA kernel (M >= 9, rank % 16 == 0, sm_80+):
//   Native mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 directly on UNTRANSPOSED bf16 B[out_dim][rank]!
//   Tile: BM=32 tokens (2 MMA M-tiles/warp for 2x weight reuse), BN=64 out_dim (8 warps x 8 cols), BK=16.
//   Stride-12 uint32 SMEM -> 0 bank conflicts on all MMA fragment reads.
// Launch: grid(grp.block_off[n_hooks], (n_tok + 31) / 32), block(256)
template <bool Y_BF16 = false>
__global__ void lora_b_bf16_mma_add_kernel(LoraGroupB grp, int n_tok) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int bx = blockIdx.x;
    const __nv_bfloat16* b_mat = grp.b0;
    const float* tmp_h = grp.tmp0;
    float* y_h = grp.y0;
    int y_ld = grp.y_ld0;
    int out_dim = grp.out0;
    int rank = grp.rank0;
    int o_base = bx * 64;
    if (grp.n_hooks > 1 && bx >= grp.block_off1) {
        if (grp.n_hooks > 2 && bx >= grp.block_off2) {
            b_mat = grp.b2; tmp_h = grp.tmp2; y_h = grp.y2; y_ld = grp.y_ld2; out_dim = grp.out2; rank = grp.rank2;
            o_base = (bx - grp.block_off2) * 64;
        } else {
            b_mat = grp.b1; tmp_h = grp.tmp1; y_h = grp.y1; y_ld = grp.y_ld1; out_dim = grp.out1; rank = grp.rank1;
            o_base = (bx - grp.block_off1) * 64;
        }
    }
    const int m_base = blockIdx.y * 32;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int g = lane >> 2;
    const int t = lane & 3;

    __shared__ uint32_t s_tmp[32][12];
    __shared__ uint32_t s_b[64][12];

    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;

    const int tm = tid >> 3;           // 0..31 (32 rows of s_tmp)
    const int tk = tid & 7;            // 0..7  (8 uint32 = 16 bf16)
    const int br = tid >> 2;           // 0..63 (64 rows of s_b)
    const int bk = (tid & 3) * 2;      // 0, 2, 4, 6 (2 uint32 = 4 bf16 = 8 B)

    for (int k0 = 0; k0 < rank; k0 += 16) {
        if (m_base + tm < n_tok) {
            const float2 v = *reinterpret_cast<const float2*>(tmp_h + (size_t) (m_base + tm) * (size_t) rank + k0 + tk * 2);
            s_tmp[tm][tk] = f32x2_to_bf16x2_u32(v.x, v.y);
        } else {
            s_tmp[tm][tk] = 0u;
        }
        if (o_base + br < out_dim) {
            const uint2 v = *reinterpret_cast<const uint2*>(b_mat + (size_t) (o_base + br) * (size_t) rank + k0 + bk * 2);
            s_b[br][bk]     = v.x;
            s_b[br][bk + 1] = v.y;
        } else {
            s_b[br][bk]     = 0u;
            s_b[br][bk + 1] = 0u;
        }
        __syncthreads();

        const uint32_t b0 = s_b[warp * 8 + g][t];
        const uint32_t b1 = s_b[warp * 8 + g][t + 4];
        // Tile 0: m_base + [0..15]
        {
            const uint32_t a0 = s_tmp[g][t];
            const uint32_t a1 = s_tmp[g + 8][t];
            const uint32_t a2 = s_tmp[g][t + 4];
            const uint32_t a3 = s_tmp[g + 8][t + 4];
            mma_m16n8k16_bf16_f32(d0_0, d0_1, d0_2, d0_3, a0, a1, a2, a3, b0, b1);
        }
        // Tile 1: m_base + [16..31]
        {
            const uint32_t a0 = s_tmp[16 + g][t];
            const uint32_t a1 = s_tmp[24 + g][t];
            const uint32_t a2 = s_tmp[16 + g][t + 4];
            const uint32_t a3 = s_tmp[24 + g][t + 4];
            mma_m16n8k16_bf16_f32(d1_0, d1_1, d1_2, d1_3, a0, a1, a2, a3, b0, b1);
        }
        __syncthreads();
    }

    const int o0 = o_base + warp * 8 + t * 2;
    const bool o0_ok = (o0 < out_dim);
    const bool o1_ok = (o0 + 1 < out_dim);
    const int r0 = m_base + g;
    const int r1 = m_base + g + 8;
    const int r2 = m_base + 16 + g;
    const int r3 = m_base + 24 + g;
    if constexpr (Y_BF16) {
        uint16_t* const yb = reinterpret_cast<uint16_t*>(y_h);
        auto add_bf16_pair = [&](int row, float v0, float v1) {
            if (row < n_tok) {
                uint16_t* const p = yb + (size_t) row * (size_t) y_ld + (size_t) o0;
                if (o0_ok && o1_ok && (((uintptr_t) p) & 3u) == 0u) {
                    const float2 cur = bf16x2_u32_to_f32x2(*reinterpret_cast<const uint32_t*>(p));
                    *reinterpret_cast<uint32_t*>(p) = f32x2_to_bf16x2_u32(cur.x + v0, cur.y + v1);
                } else {
                    if (o0_ok) bf16_add_inplace(p, v0);
                    if (o1_ok) bf16_add_inplace(p + 1, v1);
                }
            }
        };
        add_bf16_pair(r0, d0_0, d0_1);
        add_bf16_pair(r1, d0_2, d0_3);
        add_bf16_pair(r2, d1_0, d1_1);
        add_bf16_pair(r3, d1_2, d1_3);
    } else {
        if (r0 < n_tok) {
            if (o0_ok) y_h[(size_t) r0 * (size_t) y_ld + (size_t) o0]     += d0_0;
            if (o1_ok) y_h[(size_t) r0 * (size_t) y_ld + (size_t) o0 + 1] += d0_1;
        }
        if (r1 < n_tok) {
            if (o0_ok) y_h[(size_t) r1 * (size_t) y_ld + (size_t) o0]     += d0_2;
            if (o1_ok) y_h[(size_t) r1 * (size_t) y_ld + (size_t) o0 + 1] += d0_3;
        }
        if (r2 < n_tok) {
            if (o0_ok) y_h[(size_t) r2 * (size_t) y_ld + (size_t) o0]     += d1_0;
            if (o1_ok) y_h[(size_t) r2 * (size_t) y_ld + (size_t) o0 + 1] += d1_1;
        }
        if (r3 < n_tok) {
            if (o0_ok) y_h[(size_t) r3 * (size_t) y_ld + (size_t) o0]     += d1_2;
            if (o1_ok) y_h[(size_t) r3 * (size_t) y_ld + (size_t) o0 + 1] += d1_3;
        }
    }
#else
    (void) grp; (void) n_tok;
#endif
}

// Generic BF16 B fallback (arbitrary rank != 32 at M <= 8, rank % 16 != 0, or < sm_80)
// Launch: grid(grp.block_off[n_hooks], n_tok), block(256)
template <bool Y_BF16 = false>
__global__ void lora_b_bf16_generic_add_kernel(LoraGroupB grp, int n_tok) {
    const int bx = blockIdx.x;
    const int tok = blockIdx.y;
    if (tok >= n_tok) return;
    const __nv_bfloat16* b_mat = grp.b0;
    const float* tmp_h = grp.tmp0;
    float* y_h = grp.y0;
    int y_ld = grp.y_ld0;
    int out_dim = grp.out0;
    int rank = grp.rank0;
    int o_base = bx * 64;
    if (grp.n_hooks > 1 && bx >= grp.block_off1) {
        if (grp.n_hooks > 2 && bx >= grp.block_off2) {
            b_mat = grp.b2; tmp_h = grp.tmp2; y_h = grp.y2; y_ld = grp.y_ld2; out_dim = grp.out2; rank = grp.rank2;
            o_base = (bx - grp.block_off2) * 64;
        } else {
            b_mat = grp.b1; tmp_h = grp.tmp1; y_h = grp.y1; y_ld = grp.y_ld1; out_dim = grp.out1; rank = grp.rank1;
            o_base = (bx - grp.block_off1) * 64;
        }
    }
    const float* tr = tmp_h + (size_t) tok * (size_t) rank;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int row_in_warp = lane >> 2;
    const int k_quarter = lane & 3;
    const int o = o_base + (warp << 3) + row_in_warp;

    float acc = 0.0f;
    if (o < out_dim) {
        const __nv_bfloat16* br = b_mat + (size_t) o * (size_t) rank;
        for (int r = k_quarter; r < rank; r += 4) {
            acc = fmaf(tr[r], __bfloat162float(br[r]), acc);
        }
    }
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
    if (k_quarter == 0 && o < out_dim) {
        if constexpr (Y_BF16) {
            uint16_t* const yb = reinterpret_cast<uint16_t*>(y_h);
            bf16_add_inplace(&yb[(size_t) tok * (size_t) y_ld + (size_t) o], acc);
        } else {
            y_h[(size_t) tok * (size_t) y_ld + (size_t) o] += acc;
        }
    }
}

template <LoraActKind Act>
static void launch_lora_a_bf16_group(const void* x, int x_ld, const LoraGroupA& grp, int in_dim,
                                     int n_tok, int dev, cudaStream_t cs) {
    if (grp.n_hooks <= 0 || n_tok <= 0) return;
    if (n_tok <= 1) {
        lora_a_bf16_small_m_kernel<Act, 1><<<dim3((unsigned) grp.r_total, 1u), 256, 0, cs>>>(
            x, x_ld, grp, in_dim, n_tok);
    } else if (n_tok <= 4) {
        lora_a_bf16_small_m_kernel<Act, 4><<<dim3((unsigned) grp.r_total, 1u), 256, 0, cs>>>(
            x, x_ld, grp, in_dim, n_tok);
    } else if (n_tok <= 64 || device_cc_for(dev) < 80 || in_dim < 16) {
        const dim3 grid((unsigned) grp.r_total, (unsigned) ((n_tok + 7) / 8));
        lora_a_bf16_small_m_kernel<Act, 8><<<grid, 256, 0, cs>>>(x, x_ld, grp, in_dim, n_tok);
    } else {
        const bool all_r8 = (grp.rank0 == 8) &&
                            (grp.n_hooks < 2 || grp.rank1 == 8) &&
                            (grp.n_hooks < 3 || grp.rank2 == 8);
        if (all_r8) {
            const dim3 grid((unsigned) grp.n_hooks, (unsigned) ((n_tok + 15) / 16));
            lora_a_bf16_mma_r8_kernel<Act><<<grid, 64, 0, cs>>>(x, x_ld, grp, in_dim, n_tok);
        } else {
            const dim3 grid((unsigned) grp.tile_total, (unsigned) ((n_tok + 15) / 16));
            lora_a_bf16_mma_kernel<Act><<<grid, 128, 0, cs>>>(x, x_ld, grp, in_dim, n_tok);
        }
    }
}

template <bool Y_BF16 = false>
static void launch_lora_b_bf16_group(const LoraGroupB& grp, int n_tok, int dev, cudaStream_t cs) {
    if (grp.n_hooks <= 0 || n_tok <= 0) return;
    bool all_r8  = (grp.rank0 == 8);
    bool all_r16 = (grp.rank0 == 16);
    bool all_r32 = (grp.rank0 == 32);
    bool all_r_mult16 = ((grp.rank0 & 15) == 0);
    if (grp.n_hooks > 1) {
        if (grp.rank1 != 8)  all_r8  = false;
        if (grp.rank1 != 16) all_r16 = false;
        if (grp.rank1 != 32) all_r32 = false;
        if ((grp.rank1 & 15) != 0) all_r_mult16 = false;
    }
    if (grp.n_hooks > 2) {
        if (grp.rank2 != 8)  all_r8  = false;
        if (grp.rank2 != 16) all_r16 = false;
        if (grp.rank2 != 32) all_r32 = false;
        if ((grp.rank2 & 15) != 0) all_r_mult16 = false;
    }
    if (all_r8) {
        LoraGroupB g256 = grp;
        g256.block_off1 = (grp.out0 + 255) / 256;
        g256.block_off2 = g256.block_off1 + (grp.n_hooks > 1 ? (grp.out1 + 255) / 256 : 0);
        g256.block_total = g256.block_off2 + (grp.n_hooks > 2 ? (grp.out2 + 255) / 256 : 0);
        if (n_tok <= 1) {
            lora_b_bf16_r8_kernel<1, Y_BF16><<<dim3((unsigned) g256.block_total, 1u), 256, 0, cs>>>(g256, n_tok);
        } else if (n_tok <= 4) {
            lora_b_bf16_r8_kernel<4, Y_BF16><<<dim3((unsigned) g256.block_total, 1u), 256, 0, cs>>>(g256, n_tok);
        } else if (n_tok <= 8) {
            lora_b_bf16_r8_kernel<8, Y_BF16><<<dim3((unsigned) g256.block_total, 1u), 256, 0, cs>>>(g256, n_tok);
        } else {
            const dim3 grid((unsigned) g256.block_total, (unsigned) ((n_tok + 15) / 16));
            lora_b_bf16_r8_kernel<16, Y_BF16><<<grid, 256, 0, cs>>>(g256, n_tok);
        }
    } else if (n_tok <= 8 && all_r16) {
        LoraGroupB g128 = grp;
        g128.block_off1 = (grp.out0 + 127) / 128;
        g128.block_off2 = g128.block_off1 + (grp.n_hooks > 1 ? (grp.out1 + 127) / 128 : 0);
        g128.block_total = g128.block_off2 + (grp.n_hooks > 2 ? (grp.out2 + 127) / 128 : 0);
        if (n_tok <= 1) {
            lora_b_bf16_r16_small_m_kernel<1, Y_BF16><<<dim3((unsigned) g128.block_total), 256, 0, cs>>>(g128, n_tok);
        } else if (n_tok <= 4) {
            lora_b_bf16_r16_small_m_kernel<4, Y_BF16><<<dim3((unsigned) g128.block_total), 256, 0, cs>>>(g128, n_tok);
        } else {
            lora_b_bf16_r16_small_m_kernel<8, Y_BF16><<<dim3((unsigned) g128.block_total), 256, 0, cs>>>(g128, n_tok);
        }
    } else if (n_tok <= 8 && all_r32) {
        if (n_tok <= 1) {
            lora_b_bf16_r32_small_m_kernel<1, Y_BF16><<<dim3((unsigned) grp.block_total), 256, 0, cs>>>(grp, n_tok);
        } else if (n_tok <= 4) {
            lora_b_bf16_r32_small_m_kernel<4, Y_BF16><<<dim3((unsigned) grp.block_total), 256, 0, cs>>>(grp, n_tok);
        } else {
            lora_b_bf16_r32_small_m_kernel<8, Y_BF16><<<dim3((unsigned) grp.block_total), 256, 0, cs>>>(grp, n_tok);
        }
    } else if (n_tok >= 9 && all_r_mult16 && device_cc_for(dev) >= 80) {
        const dim3 grid((unsigned) grp.block_total, (unsigned) ((n_tok + 31) / 32));
        lora_b_bf16_mma_add_kernel<Y_BF16><<<grid, 256, 0, cs>>>(grp, n_tok);
    } else {
        const dim3 grid((unsigned) grp.block_total, (unsigned) n_tok);
        lora_b_bf16_generic_add_kernel<Y_BF16><<<grid, 256, 0, cs>>>(grp, n_tok);
    }
}

static __nv_bfloat16* upload_f32_as_bf16(LoopAdapterStore& st, const std::vector<float>& v, std::string& err) {
    std::vector<uint16_t> h_bf16(v.size());
    for (size_t i = 0; i < v.size(); ++i) h_bf16[i] = bf16_from_f32(v[i]);
    const size_t bytes = h_bf16.size() * sizeof(uint16_t);
    void* p = st.alloc_dev(bytes, err);
    if (!p) return nullptr;
    const cudaError_t e = cudaMemcpy(p, h_bf16.data(), bytes, cudaMemcpyHostToDevice);
    if (e != cudaSuccess) {
        err = std::string("loop_adapter: bf16 cudaMemcpy failed: ") + cudaGetErrorString(e);
        return nullptr;
    }
    st.vram_bytes += bytes;
    return static_cast<__nv_bfloat16*>(p);
}

static bool upload_single_pass_stage(LoopAdapterStore& st, int dev, const peft_lora::PeftLoraBundle& bundle,
                                     int64_t layer_lo, int64_t layer_hi, bool use_bf16,
                                     const std::vector<uint8_t>* skip_merged,
                                     bool mark_stage_prepared, std::string& err) {
    const std::vector<uint8_t> saved_merged = st.merged_mask;
    const std::vector<const void*> saved_ptrs = st.merged_ptrs;
    const std::vector<const void*> saved_premerged_ptrs = st.premerged_ptrs;
    std::vector<uint8_t> saved_prepared = st.prepared_layers;
    const int64_t n_layers = g_pub.n_layers;
    const int64_t lo = std::max<int64_t>(0, layer_lo);
    const int64_t hi = std::min<int64_t>(n_layers, layer_hi);
    if (mark_stage_prepared && n_layers > 0) {
        if (saved_prepared.size() < (size_t) n_layers) saved_prepared.resize((size_t) n_layers, 0u);
        for (int64_t l = lo; l < hi; ++l) saved_prepared[(size_t) l] = 1u;
    }
    st.reset();
    st.device = dev;
    (void) device_cc_for(dev);  // pre-warm SM capability cache outside CUDA graph capture
    st.fast_bf16 = use_bf16;
    st.merged_mask = saved_merged;
    st.merged_ptrs = saved_ptrs;
    st.premerged_ptrs = saved_premerged_ptrs;
    st.prepared_layers = saved_prepared;

    const size_t n_tgt = (size_t) LoopTarget::kCount;
    const size_t total_slots = (size_t) n_layers * n_tgt;
    st.single_pass_loras.resize(total_slots);
    if (use_bf16) st.single_pass_bf16.resize(total_slots);

    int online_hooks = 0;
    bool any_non_sh = false;
    bool any_sh = false;
    int max_in_dim = 1;
    int max_sh_in_dim = 1;

    for (const auto& m : bundle.matrices) {
        if (m.layer < 0 || m.layer >= n_layers) continue;
        const bool in_stage = mark_stage_prepared
                                  ? ((size_t) m.layer < st.prepared_layers.size() && st.prepared_layers[(size_t) m.layer] != 0u)
                                  : (m.layer >= lo && m.layer < hi);
        if (!in_stage) continue;
        const size_t idx = (size_t) m.layer * n_tgt + (size_t) m.target;
        if (skip_merged != nullptr && idx < skip_merged->size() && (*skip_merged)[idx] != 0) continue;

        const bool is_sh =
            (m.target == LoopTarget::kShGate || m.target == LoopTarget::kShUp || m.target == LoopTarget::kShDown);
        if (is_sh) any_sh = true;
        else any_non_sh = true;

        if (use_bf16) {
            LoopAdapterStore::LoopLoraPairBf16& bf = st.single_pass_bf16[idx];
            bf.a = upload_f32_as_bf16(st, m.a, err);
            if (!bf.a) { st.reset(); return false; }
            bf.b_eff = upload_f32_as_bf16(st, m.b_eff, err);
            if (!bf.b_eff) { st.reset(); return false; }
            bf.in_dim = m.in_dim;
            bf.out_dim = m.out_dim;
            bf.rank = m.rank;
            // Mirror non-null sentinel pointers into single_pass_loras so LoopAdapter::lora()/has_lora() stay exact
            LoopLoraPair& dst = st.single_pass_loras[idx];
            dst.a = reinterpret_cast<const float*>(bf.a);
            dst.b_eff = reinterpret_cast<const float*>(bf.b_eff);
            dst.in_dim = m.in_dim;
            dst.out_dim = m.out_dim;
            dst.rank = m.rank;
        } else {
            LoopLoraPair& dst = st.single_pass_loras[idx];
            dst.a = st.upload_f32(m.a, err);
            if (!dst.a) { st.reset(); return false; }
            st.vram_bytes += m.a.size() * sizeof(float);
            dst.b_eff = st.upload_f32(m.b_eff, err);
            if (!dst.b_eff) { st.reset(); return false; }
            st.vram_bytes += m.b_eff.size() * sizeof(float);
            dst.in_dim = m.in_dim;
            dst.out_dim = m.out_dim;
            dst.rank = m.rank;
        }
        ++online_hooks;
        if (m.in_dim > max_in_dim) max_in_dim = m.in_dim;
        if (is_sh && m.in_dim > max_sh_in_dim) max_sh_in_dim = m.in_dim;
    }

    st.online_hooks = online_hooks;
    if (online_hooks > 0) {
        if (use_bf16) {
            // Contiguous per-slot L2 slabs (3 slots main = 384 KiB, 2 slots sh = 256 KiB; ZERO d_f16_tmp, ZERO cuBLAS!)
            if (any_non_sh) {
                const size_t bytes = 3u * (size_t) kChunkTok * (size_t) kMaxRank * sizeof(float);
                st.d_lora_tmp = static_cast<float*>(st.alloc_dev(bytes, err));
                if (!st.d_lora_tmp) { st.reset(); return false; }
                st.vram_bytes += bytes;
            }
            if (any_sh) {
                const size_t bytes = 2u * (size_t) kChunkTok * (size_t) kMaxRank * sizeof(float);
                st.d_sh_lora_tmp = static_cast<float*>(st.alloc_dev(bytes, err));
                if (!st.d_sh_lora_tmp) { st.reset(); return false; }
                st.vram_bytes += bytes;
            }
        } else {
            st.max_f16_in_dim = max_in_dim;
            st.max_sh_f16_in_dim = max_sh_in_dim;
            const size_t t_bytes = (size_t) kChunkTok * (size_t) kMaxRank * sizeof(float);
            const size_t f_bytes = (size_t) kChunkTok * (size_t) max_in_dim * sizeof(float);
            const size_t sf_bytes = (size_t) kChunkTok * (size_t) max_sh_in_dim * sizeof(float);
            st.d_lora_tmp = static_cast<float*>(st.alloc_dev(t_bytes, err));
            st.d_sh_lora_tmp = static_cast<float*>(st.alloc_dev(t_bytes, err));
            st.d_f16_tmp = static_cast<float*>(st.alloc_dev(f_bytes, err));
            st.d_sh_f16_tmp = static_cast<float*>(st.alloc_dev(sf_bytes, err));
            if (!st.d_lora_tmp || !st.d_sh_lora_tmp || !st.d_f16_tmp || !st.d_sh_f16_tmp) {
                st.reset();
                return false;
            }
            st.vram_bytes += 2u * t_bytes + f_bytes + sf_bytes;
            if (cublasCreate(&st.blas) != CUBLAS_STATUS_SUCCESS) st.blas = nullptr;
            if (cublasCreate(&st.sh_blas) != CUBLAS_STATUS_SUCCESS) st.sh_blas = nullptr;
        }
    }
    st.ready = true;
    return true;
}

static void ensure_single_pass_ready_lazy(LoopAdapterStore& st, int dev) {
    std::lock_guard<std::mutex> lk(g_premerged_mu);
    if (st.ready || !g_host_bundle_loaded || !g_pub.has_single_pass_lora()) return;
    std::string ignore_err;
    const bool use_bf16 = loop_lora_fast_bf16_enabled();
    (void) upload_single_pass_stage(st, dev, g_host_lora_bundle, 0, g_pub.n_layers, use_bf16,
                                    st.merged_mask.empty() ? nullptr : &st.merged_mask,
                                    /*mark_stage_prepared=*/false, ignore_err);
}
#endif

// WorkspaceEntry combine:
//   s_hat[t, j] = ns[t, j] * rms_a[t, j / n_embd]
//   delta[t, j] = sum_r tmp[t, r] * entry_b[j, r]
//   R_out[t, j] = anchor[t, j] + gs_eff[j] * (s_hat - anchor[t, j]) + gm_eff[j] * delta
// Launch: grid((hc_dim + 255) / 256, n_tok), block(256)
__global__ void workspace_combine_kernel(const float* __restrict__ anchor, const float* __restrict__ ns,
                                         const float* __restrict__ rms_a, const float* __restrict__ tmp,
                                         const float* __restrict__ entry_b, const float* __restrict__ gs_eff,
                                         const float* __restrict__ gm_eff, float* __restrict__ R_out, int n_embd,
                                         int hc, int hc_dim, int rank) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (j >= hc_dim) return;
    const int c = j / n_embd;
    const size_t idx = (size_t) t * (size_t) hc_dim + (size_t) j;
    const float a = anchor[idx];
    const float s_hat = ns[idx] * rms_a[(size_t) t * (size_t) hc + (size_t) c];
    const float* tr = tmp + (size_t) t * (size_t) rank;
    const float* br = entry_b + (size_t) j * (size_t) rank;
    float delta = 0.0f;
    for (int r = 0; r < rank; ++r) delta += tr[r] * br[r];
    R_out[idx] = a + gs_eff[j] * (s_hat - a) + gm_eff[j] * delta;
}

// CrossPassMixer combine:
//   delta[t, j] = sum_r tmp[t, r] * mix_b[j, r]
//   R_out[t, j] = x[t, j] + dk_eff[j] * x[t, j] + g_eff[j] * delta
// Launch: grid((hc_dim + 255) / 256, n_tok), block(256)
__global__ void mixer_combine_kernel(const float* __restrict__ x, const float* __restrict__ tmp,
                                     const float* __restrict__ mix_b, const float* __restrict__ g_eff,
                                     const float* __restrict__ dk_eff, float* __restrict__ R_out, int hc_dim,
                                     int rank) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (j >= hc_dim) return;
    const size_t idx = (size_t) t * (size_t) hc_dim + (size_t) j;
    const float xv = x[idx];
    const float* tr = tmp + (size_t) t * (size_t) rank;
    const float* br = mix_b + (size_t) j * (size_t) rank;
    float delta = 0.0f;
    for (int r = 0; r < rank; ++r) delta += tr[r] * br[r];
    R_out[idx] = xv + dk_eff[j] * xv + g_eff[j] * delta;
}

// Elementwise FP16 -> FP32 row pack for cuBLAS prefill LoRA path
__global__ void f16_to_f32_rows_kernel(const uint16_t* __restrict__ src, int src_ld, float* __restrict__ dst,
                                       int cols, int rows) {
    const size_t idx = (size_t) blockIdx.x * (size_t) blockDim.x + (size_t) threadIdx.x;
    const size_t total = (size_t) rows * (size_t) cols;
    if (idx >= total) return;
    const int r = (int) (idx / (size_t) cols);
    const int c = (int) (idx % (size_t) cols);
    dst[idx] = __half2float(*reinterpret_cast<const __half*>(&src[(size_t) r * (size_t) src_ld + (size_t) c]));
}

// WorkspaceEntry elementwise combine after cuBLAS computed delta [nt, hc_dim]
__global__ void workspace_combine_delta_kernel(const float* __restrict__ anchor, const float* __restrict__ ns,
                                               const float* __restrict__ rms_a, const float* __restrict__ delta,
                                               const float* __restrict__ gs_eff, const float* __restrict__ gm_eff,
                                               float* __restrict__ R_out, int n_embd, int hc, int hc_dim) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (j >= hc_dim) return;
    const int c = j / n_embd;
    const size_t idx = (size_t) t * (size_t) hc_dim + (size_t) j;
    const float a = anchor[idx];
    const float s_hat = ns[idx] * rms_a[(size_t) t * (size_t) hc + (size_t) c];
    R_out[idx] = a + gs_eff[j] * (s_hat - a) + gm_eff[j] * delta[idx];
}

// CrossPassMixer elementwise combine after cuBLAS computed delta [nt, hc_dim]
__global__ void mixer_combine_delta_kernel(const float* __restrict__ x, const float* __restrict__ delta,
                                           const float* __restrict__ g_eff, const float* __restrict__ dk_eff,
                                           float* __restrict__ R_out, int hc_dim) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (j >= hc_dim) return;
    const size_t idx = (size_t) t * (size_t) hc_dim + (size_t) j;
    const float xv = x[idx];
    R_out[idx] = xv + dk_eff[j] * xv + g_eff[j] * delta[idx];
}

// GDN alpha/beta epilogue: gate = softplus(alpha + dt) * ssm_a; beta = sigmoid(beta)
__global__ void gdn_ab_epilogue_kernel(const float* __restrict__ alpha, const float* __restrict__ beta,
                                       const float* __restrict__ dt, const float* __restrict__ ssm_a,
                                       float* __restrict__ gate_out, float* __restrict__ beta_out, int hv,
                                       int n_tok) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_tok * hv) return;
    const int h = idx % hv;
    const float a = alpha[idx] + dt[h];
    const float sp = (a > 20.0f) ? a : log1pf(expf(a));
    gate_out[idx] = sp * ssm_a[h];
    const float b = beta[idx];
    beta_out[idx] = 1.0f / (1.0f + expf(-b));
}

// Ratio-preserving LoopCD-Hidden with per-stream RMS match
// Launch: grid(hc, n_tok), block(256)
__global__ void loop_cd_hidden_kernel(const float* __restrict__ m_cur, const float* __restrict__ m_ref,
                                      float* __restrict__ R_out, float omega, int n_embd, int hc) {
    const int c = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t base = ((size_t) t * (size_t) hc + (size_t) c) * (size_t) n_embd;
    const float* cr = m_cur + base;
    const float* rr = m_ref + base;
    float* yr = R_out + base;

    float sc = 0.0f, sb = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        const float cv = cr[i];
        const float bv = cv + omega * (cv - rr[i]);
        sc += cv * cv;
        sb += bv * bv;
    }
    __shared__ float s1[8], s2[8];
    const int lane = tid & 31, warp = tid >> 5;
    sc = warp_sum_f(sc);
    sb = warp_sum_f(sb);
    if (lane == 0) { s1[warp] = sc; s2[warp] = sb; }
    __syncthreads();
    if (warp == 0) {
        float t1 = (tid < (int) (blockDim.x >> 5)) ? s1[tid] : 0.0f;
        float t2 = (tid < (int) (blockDim.x >> 5)) ? s2[tid] : 0.0f;
        t1 = warp_sum_f(t1);
        t2 = warp_sum_f(t2);
        if (tid == 0) {
            const float rms_c = sqrtf(t1 / (float) n_embd + 1e-6f);
            const float rms_b = sqrtf(t2 / (float) n_embd + 1e-6f);
            s1[0] = rms_c / rms_b;
        }
    }
    __syncthreads();
    const float scale = s1[0];
    for (int i = tid; i < n_embd; i += blockDim.x) {
        const float cv = cr[i];
        const float bv = cv + omega * (cv - rr[i]);
        yr[i] = bv * scale;
    }
}

// Per-token ratio-preserving LoopCD-Hidden (CUDA-graph safe: reads live omega_per_tok[t] from device memory).
// Tokens with omega == 0.0f exit immediately with R_out bit-identical to m_cur.
// Launch: grid(hc, n_tok), block(256)
__global__ void loop_cd_hidden_per_tok_kernel(const float* __restrict__ m_cur, const float* __restrict__ m_ref,
                                              float* __restrict__ R_out, const float* __restrict__ omega_per_tok,
                                              int n_embd, int hc) {
    const int c = blockIdx.x;
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const float omega = omega_per_tok[t];
    const size_t base = ((size_t) t * (size_t) hc + (size_t) c) * (size_t) n_embd;
    const float* cr = m_cur + base;
    float* yr = R_out + base;
    if (omega == 0.0f) {
        if (yr != cr) {
            for (int i = tid; i < n_embd; i += blockDim.x) yr[i] = cr[i];
        }
        return;
    }
    const float* rr = m_ref + base;

    float sc = 0.0f, sb = 0.0f;
    for (int i = tid; i < n_embd; i += blockDim.x) {
        const float cv = cr[i];
        const float bv = cv + omega * (cv - rr[i]);
        sc += cv * cv;
        sb += bv * bv;
    }
    __shared__ float s1[8], s2[8];
    const int lane = tid & 31, warp = tid >> 5;
    sc = warp_sum_f(sc);
    sb = warp_sum_f(sb);
    if (lane == 0) { s1[warp] = sc; s2[warp] = sb; }
    __syncthreads();
    if (warp == 0) {
        float t1 = (tid < (int) (blockDim.x >> 5)) ? s1[tid] : 0.0f;
        float t2 = (tid < (int) (blockDim.x >> 5)) ? s2[tid] : 0.0f;
        t1 = warp_sum_f(t1);
        t2 = warp_sum_f(t2);
        if (tid == 0) {
            const float rms_c = sqrtf(t1 / (float) n_embd + 1e-6f);
            const float rms_b = sqrtf(t2 / (float) n_embd + 1e-6f);
            s1[0] = rms_c / rms_b;
        }
    }
    __syncthreads();
    const float scale = s1[0];
    for (int i = tid; i < n_embd; i += blockDim.x) {
        const float cv = cr[i];
        const float bv = cv + omega * (cv - rr[i]);
        yr[i] = bv * scale;
    }
}

// strata_dual_coda_loop_v1 mixer, step 1: dn[t, j] = (m[t, j] - x[t, j]) * rsqrt(mean_j (m - x)^2 + eps) * w1[j]
// (one RMS over the whole hc_dim vector, w1 = 1 + mix_norm).  Launch: grid(n_tok), block(256)
__global__ void dual_mix_norm_kernel(const float* __restrict__ x, const float* __restrict__ m,
                                     const float* __restrict__ w1, float* __restrict__ dn, int hc_dim, float eps) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const size_t base = (size_t) t * (size_t) hc_dim;
    float sum = 0.0f;
    for (int k = tid; k < hc_dim; k += blockDim.x) {
        const float d = m[base + k] - x[base + k];
        sum += d * d;
    }
    __shared__ float smem[8];
    const int lane = tid & 31, warp = tid >> 5;
    sum = warp_sum_f(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        float tot = (tid < (int) (blockDim.x >> 5)) ? smem[tid] : 0.0f;
        tot = warp_sum_f(tot);
        if (tid == 0) smem[0] = rsqrtf(tot / (float) hc_dim + eps);
    }
    __syncthreads();
    const float inv = smem[0];
    for (int k = tid; k < hc_dim; k += blockDim.x) dn[base + k] = (m[base + k] - x[base + k]) * inv * w1[k];
}

__global__ void silu_inplace_kernel(float* __restrict__ v, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float a = v[i];
    v[i] = a / (1.0f + expf(-a));
}

// tmp[t, :] *= cd where flag[t] > 0.5 (the coda LoRA's after-</think> attenuation; the LoRA is linear in tmp)
__global__ void scale_rows_flag_kernel(float* __restrict__ tmp, int rank, int rows, const float* __restrict__ flag,
                                       float cd) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= rows * rank) return;
    if (flag[idx / rank] > 0.5f) tmp[idx] *= cd;
}

std::string g_coda_sel = "universal";

const char* target_suffix(LoopTarget t) {
    switch (t) {
        case LoopTarget::kGdnQkv: return "linear_attn.in_proj_qkv";
        case LoopTarget::kGdnZ: return "linear_attn.in_proj_z";
        case LoopTarget::kGdnA: return "linear_attn.in_proj_a";
        case LoopTarget::kGdnB: return "linear_attn.in_proj_b";
        case LoopTarget::kGdnOut: return "linear_attn.out_proj";
        case LoopTarget::kQsaQ: return "self_attn.q_proj";
        case LoopTarget::kQsaK: return "self_attn.k_proj";
        case LoopTarget::kQsaV: return "self_attn.v_proj";
        case LoopTarget::kQsaO: return "self_attn.o_proj";
        case LoopTarget::kMoeGate: return "mlp.gate";
        case LoopTarget::kShGate: return "mlp.shared_expert.gate_proj";
        case LoopTarget::kShUp: return "mlp.shared_expert.up_proj";
        case LoopTarget::kShDown: return "mlp.shared_expert.down_proj";
        default: return "";
    }
}

bool upload_folded_lora(LoopAdapterStore& st, const std::map<std::string, HostTensor>& tensors,
                        const std::string& pfx, float lora_alpha, int p_idx, int rem_idx, bool per_pass, int max_slot,
                        LoopLoraPair& dst, std::string& err) {
    auto ita = tensors.find(pfx + ".lora_a");
    auto itb = tensors.find(pfx + ".lora_b");
    if (ita == tensors.end() || itb == tensors.end()) return true;  // absent is normal (e.g. GDN vs QSA)
    const HostTensor& ta = ita->second;
    const HostTensor& tb = itb->second;
    if (ta.shape.size() != 2 || tb.shape.size() != 2 || ta.shape[0] != tb.shape[1]) {
        err = "loop_adapter: invalid LoRA shapes for " + pfx;
        return false;
    }
    const int rank = (int) ta.shape[0];
    const int in_dim = (int) ta.shape[1];
    const int out_dim = (int) tb.shape[0];
    if (rank <= 0 || rank > kMaxRank) {
        err = "loop_adapter: unsupported LoRA rank " + std::to_string(rank) + " for " + pfx;
        return false;
    }
    const float scale = (lora_alpha > 0.0f) ? (lora_alpha / (float) rank) : 1.0f;
    std::vector<float> gate((size_t) rank, 1.0f);
    if (per_pass && p_idx >= 0 && rem_idx >= 0) {
        auto itp = tensors.find(pfx + ".pass_delta");
        auto itr = tensors.find(pfx + ".rem_delta");
        if (itp != tensors.end() && itr != tensors.end() && itp->second.shape.size() == 2 &&
            itp->second.shape[1] == rank) {
            const int ns = (int) itp->second.shape[0];
            const int pi = clamp_slot(p_idx, ns, max_slot);
            const int ri = clamp_slot(rem_idx, ns, max_slot);
            for (int r = 0; r < rank; ++r) {
                gate[(size_t) r] += itp->second.data[(size_t) pi * (size_t) rank + (size_t) r] +
                                    itr->second.data[(size_t) ri * (size_t) rank + (size_t) r];
            }
        }
    }
    std::vector<float> b_eff((size_t) out_dim * (size_t) rank);
    for (int o = 0; o < out_dim; ++o) {
        for (int r = 0; r < rank; ++r) {
            b_eff[(size_t) o * (size_t) rank + (size_t) r] =
                tb.data[(size_t) o * (size_t) rank + (size_t) r] * (gate[(size_t) r] * scale);
        }
    }
    dst.a = st.upload_f32(ta.data, err);
    if (!dst.a) return false;
    dst.b_eff = st.upload_f32(b_eff, err);
    if (!dst.b_eff) return false;
    dst.in_dim = in_dim;
    dst.out_dim = out_dim;
    dst.rank = rank;
    return true;
}

// Fixed scratch buffers + cuBLAS handle (shared by both adapter formats).
bool finish_store(LoopAdapterStore& st, LoopAdapter& cfg, int total_hooks, int max_in_dim, std::string& err) {
    st.max_f16_in_dim = max_in_dim;
    st.max_sh_f16_in_dim = max_in_dim;
    st.d_lora_tmp = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * kMaxRank * sizeof(float), err));
    st.d_sh_lora_tmp = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * kMaxRank * sizeof(float), err));
    st.d_f16_tmp = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * (size_t) max_in_dim * sizeof(float), err));
    st.d_sh_f16_tmp = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * (size_t) max_in_dim * sizeof(float), err));
    st.d_ws_ns = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * (size_t) cfg.hc_dim * sizeof(float), err));
    st.d_ws_na = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * (size_t) cfg.hc_dim * sizeof(float), err));
    st.d_ws_rms = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * (size_t) cfg.hc * sizeof(float), err));
    if (!st.d_lora_tmp || !st.d_sh_lora_tmp || !st.d_f16_tmp || !st.d_sh_f16_tmp || !st.d_ws_ns || !st.d_ws_na || !st.d_ws_rms) {
        st.reset();
        return false;
    }
    if (cublasCreate(&st.blas) != CUBLAS_STATUS_SUCCESS) {
        st.blas = nullptr;  // graceful fallback to custom kernels
    }
    if (cublasCreate(&st.sh_blas) != CUBLAS_STATUS_SUCCESS) {
        st.sh_blas = nullptr;
    }
    cfg.total_lora_hooks = total_hooks;
    st.ready = true;
    return true;
}

// strata_dual_coda_loop_v1 (03_train_dual_coda_loop.py): mixers.{il}.{norm,mix_a,mix_b,gate}, core_lora.pass_{1,2}.{il}.
// {attn,mlp}_{a,b}, coda_lora.{sel}.{il}.{attn,mlp}_{a,b}, meta.cd_omega. Every LoRA delta is scaled by 0.25.
bool upload_dual_parts(LoopAdapterStore& st, const std::map<std::string, HostTensor>& T, LoopAdapter& cfg,
                       int& total_hooks, int& max_in_dim, std::string& err) {
    constexpr float kLoraScale = 0.25f;
    const int hc_dim = (int) cfg.hc_dim;
    const int core_len = cfg.core_end - cfg.core_start;
    const int extra_p = cfg.num_passes - 1;
    if (extra_p > 2) { err = "loop_adapter: the dual-coda file holds core_lora.pass_1 and pass_2 only (--loop-passes <= 3)"; return false; }
    auto get = [&](const std::string& n) -> const HostTensor* {
        auto it = T.find(n);
        if (it == T.end()) { err = "loop_adapter: missing tensor '" + n + "'"; return nullptr; }
        return &it->second;
    };
    {
        std::vector<float> zeros((size_t) hc_dim, 0.0f);
        st.d_zero = st.upload_f32(zeros, err);
        if (!st.d_zero) return false;
    }
    st.mixers.resize((size_t) core_len);
    for (int i = 0; i < core_len; ++i) {
        const std::string p = "mixers." + std::to_string(cfg.core_start + i) + ".";
        const HostTensor *nw = get(p + "norm.weight"), *ma = get(p + "mix_a.weight"), *mb = get(p + "mix_b.weight"),
                         *gt = get(p + "gate.weight");
        if (!nw || !ma || !mb || !gt) return false;
        if ((int) nw->data.size() != hc_dim || ma->shape.size() != 2 || ma->shape[1] != hc_dim || mb->shape.size() != 2 ||
            mb->shape[0] != hc_dim || mb->shape[1] != ma->shape[0] || (int) gt->data.size() != hc_dim) {
            err = "loop_adapter: dual-coda mixer shape mismatch at layer " + std::to_string(cfg.core_start + i);
            return false;
        }
        cfg.mixer_rank = (int) ma->shape[0];
        std::vector<float> w1(nw->data), gs(gt->data);
        for (float& v : w1) v += 1.0f;                       // rms_norm_f32(delta, 1 + mix_norm)
        for (float& v : gs) v = 1.0f / (1.0f + std::exp(-v));  // g = sigmoid(mix_gate)
        auto& mx = st.mixers[(size_t) i];
        mx.norm_w = st.upload_f32(w1, err);
        mx.mix_a = st.upload_f32(ma->data, err);
        mx.mix_b = st.upload_f32(mb->data, err);
        float* g = st.upload_f32(gs, err);
        if (!mx.norm_w || !mx.mix_a || !mx.mix_b || !g) return false;
        mx.g_eff.assign((size_t) extra_p, g);
        mx.dk_eff.assign((size_t) extra_p, st.d_zero);
    }
    auto pair = [&](const std::string& an, const std::string& bn, LoopLoraPair& dst) -> bool {
        const HostTensor *ta = get(an), *tb = get(bn);
        if (!ta || !tb) return false;
        if (ta->shape.size() != 2 || tb->shape.size() != 2 || ta->shape[0] != tb->shape[1] || ta->shape[0] > kMaxRank) {
            err = "loop_adapter: invalid LoRA shapes for " + an;
            return false;
        }
        std::vector<float> b_eff(tb->data);
        for (float& v : b_eff) v *= kLoraScale;
        dst.a = st.upload_f32(ta->data, err);
        dst.b_eff = st.upload_f32(b_eff, err);
        if (!dst.a || !dst.b_eff) return false;
        dst.rank = (int) ta->shape[0];
        dst.in_dim = (int) ta->shape[1];
        dst.out_dim = (int) tb->shape[0];
        ++total_hooks;
        max_in_dim = std::max(max_in_dim, dst.in_dim);
        return true;
    };
    const size_t n_tgt = (size_t) LoopTarget::kCount;
    const char* kinds[2] = {"attn", "mlp"};
    const LoopTarget tg[2] = {LoopTarget::kAttn, LoopTarget::kMlp};
    st.core_loras.resize((size_t) extra_p * (size_t) core_len * n_tgt);
    for (int p = 0; p < extra_p; ++p)
        for (int i = 0; i < core_len; ++i)
            for (int k = 0; k < 2; ++k) {
                const std::string b = "core_lora.pass_" + std::to_string(p + 1) + "." + std::to_string(cfg.core_start + i) + "." + kinds[k];
                if (!pair(b + "_a.weight", b + "_b.weight",
                          st.core_loras[((size_t) p * (size_t) core_len + (size_t) i) * n_tgt + (size_t) tg[k]]))
                    return false;
            }
    st.coda_loras.resize((size_t) cfg.coda_lora_layers * n_tgt);
    for (int j = 0; j < cfg.coda_lora_layers; ++j)
        for (int k = 0; k < 2; ++k) {
            const std::string b = "coda_lora." + cfg.coda_sel + "." + std::to_string(cfg.core_end + j) + "." + kinds[k];
            if (!pair(b + "_a.weight", b + "_b.weight", st.coda_loras[(size_t) j * n_tgt + (size_t) tg[k]])) return false;
        }
    const HostTensor* cd = get("meta.cd_omega");
    if (!cd) return false;
    cfg.coda_cd = cd->data;
    for (float& v : cfg.coda_cd) v = std::min(1.0f, std::max(0.0f, v));   // .clamp(0, 1)
    if ((int) cfg.coda_cd.size() < cfg.coda_lora_layers) { err = "loop_adapter: meta.cd_omega is shorter than the coda"; return false; }
    return true;
}

bool upload_to_store(LoopAdapterStore& st, int dev, const std::map<std::string, HostTensor>& tensors, LoopAdapter& cfg,
                     bool per_pass_cond, std::string& err) {
    st.reset();
    st.device = dev;
    if (cfg.dual_coda) {
        int total_hooks = 0, max_in_dim = (int) cfg.n_embd;
        if (!upload_dual_parts(st, tensors, cfg, total_hooks, max_in_dim, err)) { st.reset(); return false; }
        return finish_store(st, cfg, total_hooks, max_in_dim, err);
    }

    auto req = [&](const std::string& name) -> const HostTensor* {
        auto it = tensors.find(name);
        if (it == tensors.end()) { err = "loop_adapter: missing tensor '" + name + "'"; return nullptr; }
        return &it->second;
    };

    const int num_passes = cfg.num_passes;
    const int extra_p = num_passes - 1;
    const int core_len = cfg.core_end - cfg.core_start;
    const int max_slot = (cfg.t_max >= 2) ? std::max(0, cfg.t_max - 2) : -1;

    // 1. WorkspaceEntry (shared norm_s, norm_a, entry_a, entry_b + per-pass gs_eff, gm_eff)
    {
        const HostTensor* ns_w = req("workspace_entry.norm_s.weight");
        const HostTensor* na_w = req("workspace_entry.norm_a.weight");
        const HostTensor* ea = req("workspace_entry.entry_a");
        const HostTensor* eb = req("workspace_entry.entry_b");
        const HostTensor* gsb = req("workspace_entry.g_state_base");
        const HostTensor* gmb = req("workspace_entry.g_mix_base");
        if (!ns_w || !na_w || !ea || !eb || !gsb || !gmb) { st.reset(); return false; }
        if ((int64_t) ns_w->data.size() != cfg.hc_dim || (int64_t) na_w->data.size() != cfg.hc_dim ||
            ea->shape.size() != 2 || ea->shape[1] != 2 * cfg.hc_dim || eb->shape.size() != 2 ||
            eb->shape[0] != cfg.hc_dim || eb->shape[1] != ea->shape[0]) {
            err = "loop_adapter: workspace_entry tensor shape mismatch";
            st.reset();
            return false;
        }
        cfg.entry_rank = (int) ea->shape[0];
        if (cfg.entry_rank > kMaxRank) {
            err = "loop_adapter: workspace_entry rank exceeds " + std::to_string(kMaxRank);
            st.reset();
            return false;
        }
        st.we.norm_s_w = st.upload_f32(ns_w->data, err);
        st.we.norm_a_w = st.upload_f32(na_w->data, err);
        st.we.entry_a = st.upload_f32(ea->data, err);
        st.we.entry_b = st.upload_f32(eb->data, err);
        if (!st.we.norm_s_w || !st.we.norm_a_w || !st.we.entry_a || !st.we.entry_b) {
            st.reset();
            return false;
        }
        st.we.gs_eff.resize((size_t) extra_p, nullptr);
        st.we.gm_eff.resize((size_t) extra_p, nullptr);
        auto it_gsp = tensors.find("workspace_entry.g_state_pass");
        auto it_gsr = tensors.find("workspace_entry.g_state_rem");
        auto it_gmp = tensors.find("workspace_entry.g_mix_pass");
        auto it_gmr = tensors.find("workspace_entry.g_mix_rem");
        for (int p = 1; p < num_passes; ++p) {
            const int p_idx = p - 1;
            const int rem_idx = num_passes - 1 - p;
            std::vector<float> gs = gsb->data;
            std::vector<float> gm = gmb->data;
            if (per_pass_cond && it_gsp != tensors.end() && it_gsr != tensors.end() && it_gmp != tensors.end() &&
                it_gmr != tensors.end()) {
                const int nsl = (int) it_gsp->second.shape[0];
                const int pi = clamp_slot(p_idx, nsl, max_slot);
                const int ri = clamp_slot(rem_idx, nsl, max_slot);
                for (int64_t j = 0; j < cfg.hc_dim; ++j) {
                    gs[(size_t) j] += it_gsp->second.data[(size_t) pi * (size_t) cfg.hc_dim + (size_t) j] +
                                      it_gsr->second.data[(size_t) ri * (size_t) cfg.hc_dim + (size_t) j];
                    gm[(size_t) j] += it_gmp->second.data[(size_t) pi * (size_t) cfg.hc_dim + (size_t) j] +
                                      it_gmr->second.data[(size_t) ri * (size_t) cfg.hc_dim + (size_t) j];
                }
            }
            for (float& v : gs) v = std::tanh(v);
            st.we.gs_eff[(size_t) p_idx] = st.upload_f32(gs, err);
            st.we.gm_eff[(size_t) p_idx] = st.upload_f32(gm, err);
            if (!st.we.gs_eff[(size_t) p_idx] || !st.we.gm_eff[(size_t) p_idx]) {
                st.reset();
                return false;
            }
        }
    }

    // 2. CrossPassMixers [core_len]
    st.mixers.resize((size_t) core_len);
    for (int i = 0; i < core_len; ++i) {
        const std::string pfx = "core_steps." + std::to_string(i) + ".mixer.";
        const HostTensor* nw = req(pfx + "norm.weight");
        const HostTensor* ma = req(pfx + "mix_a");
        const HostTensor* mb = req(pfx + "mix_b");
        const HostTensor* gm = req(pfx + "gamma");
        const HostTensor* dk = req(pfx + "delta_kappa");
        if (!nw || !ma || !mb || !gm || !dk) { st.reset(); return false; }
        if ((int64_t) nw->data.size() != cfg.hc_dim || ma->shape.size() != 2 || ma->shape[1] != cfg.hc_dim ||
            mb->shape.size() != 2 || mb->shape[0] != cfg.hc_dim || mb->shape[1] != ma->shape[0]) {
            err = "loop_adapter: mixer shape mismatch at core step " + std::to_string(i);
            st.reset();
            return false;
        }
        cfg.mixer_rank = (int) ma->shape[0];
        auto& mx = st.mixers[(size_t) i];
        mx.norm_w = st.upload_f32(nw->data, err);
        mx.mix_a = st.upload_f32(ma->data, err);
        mx.mix_b = st.upload_f32(mb->data, err);
        if (!mx.norm_w || !mx.mix_a || !mx.mix_b) { st.reset(); return false; }
        mx.g_eff.resize((size_t) extra_p, nullptr);
        mx.dk_eff.resize((size_t) extra_p, nullptr);
        auto it_gp = tensors.find(pfx + "gamma_pass");
        auto it_gr = tensors.find(pfx + "gamma_rem");
        auto it_dp = tensors.find(pfx + "dkappa_pass");
        auto it_dr = tensors.find(pfx + "dkappa_rem");
        for (int p = 1; p < num_passes; ++p) {
            const int p_idx = p - 1;
            const int rem_idx = num_passes - 1 - p;
            std::vector<float> gv = gm->data;
            std::vector<float> dv = dk->data;
            if (per_pass_cond && it_gp != tensors.end() && it_gr != tensors.end() && it_dp != tensors.end() &&
                it_dr != tensors.end()) {
                const int nsl = (int) it_gp->second.shape[0];
                const int pi = clamp_slot(p_idx, nsl, max_slot);
                const int ri = clamp_slot(rem_idx, nsl, max_slot);
                for (int64_t j = 0; j < cfg.hc_dim; ++j) {
                    gv[(size_t) j] += it_gp->second.data[(size_t) pi * (size_t) cfg.hc_dim + (size_t) j] +
                                      it_gr->second.data[(size_t) ri * (size_t) cfg.hc_dim + (size_t) j];
                    dv[(size_t) j] += it_dp->second.data[(size_t) pi * (size_t) cfg.hc_dim + (size_t) j] +
                                      it_dr->second.data[(size_t) ri * (size_t) cfg.hc_dim + (size_t) j];
                }
            }
            mx.g_eff[(size_t) p_idx] = st.upload_f32(gv, err);
            mx.dk_eff[(size_t) p_idx] = st.upload_f32(dv, err);
            if (!mx.g_eff[(size_t) p_idx] || !mx.dk_eff[(size_t) p_idx]) { st.reset(); return false; }
        }
    }

    // 3. Core per-pass LoRAs
    const size_t n_tgt = (size_t) LoopTarget::kCount;
    st.core_loras.resize((size_t) extra_p * (size_t) core_len * n_tgt);
    int total_hooks = 0;
    int max_in_dim = (int) cfg.n_embd;
    for (int p = 1; p < num_passes; ++p) {
        const int p_idx = p - 1;
        const int rem_idx = num_passes - 1 - p;
        for (int i = 0; i < core_len; ++i) {
            const std::string lpfx = "core_steps." + std::to_string(i) + ".layer.";
            for (int t = 0; t < (int) LoopTarget::kCount; ++t) {
                LoopLoraPair& dst =
                    st.core_loras[((size_t) p_idx * (size_t) core_len + (size_t) i) * n_tgt + (size_t) t];
                if (!upload_folded_lora(st, tensors, lpfx + target_suffix((LoopTarget) t), cfg.lora_alpha, p_idx,
                                        rem_idx, per_pass_cond, max_slot, dst, err)) {
                    st.reset();
                    return false;
                }
                if (dst.valid()) {
                    ++total_hooks;
                    if (dst.in_dim > max_in_dim) max_in_dim = dst.in_dim;
                }
            }
        }
    }

    // 4. Coda LoRAs
    const int n_coda = std::min(cfg.coda_lora_layers, (int) (cfg.n_layers - cfg.core_end));
    cfg.coda_lora_layers = std::max(0, n_coda);
    st.coda_loras.resize((size_t) cfg.coda_lora_layers * n_tgt);
    for (int j = 0; j < cfg.coda_lora_layers; ++j) {
        const std::string cpfx = "coda." + std::to_string(j) + ".";
        for (int t = 0; t < (int) LoopTarget::kCount; ++t) {
            LoopLoraPair& dst = st.coda_loras[(size_t) j * n_tgt + (size_t) t];
            if (!upload_folded_lora(st, tensors, cpfx + target_suffix((LoopTarget) t), cfg.lora_alpha, -1, -1, false,
                                    max_slot, dst, err)) {
                st.reset();
                return false;
            }
            if (dst.valid()) {
                ++total_hooks;
                if (dst.in_dim > max_in_dim) max_in_dim = dst.in_dim;
            }
        }
    }

    // 5. Fixed scratch buffers + cuBLAS handle for fast batched prefill
    return finish_store(st, cfg, total_hooks, max_in_dim, err);
}

}  // namespace

const LoopAdapter& loop_adapter() { return g_pub; }

bool upload_single_pass_to_store(LoopAdapterStore& st, int dev, const peft_lora::PeftLoraBundle& bundle,
                                 LoopAdapter& cfg, std::string& err) {
    st.reset();
    st.device = dev;
    const size_t n_tgt = (size_t) LoopTarget::kCount;
    st.single_pass_loras.resize((size_t) cfg.n_layers * n_tgt);
    int total_hooks = 0;
    int max_in_dim = std::max(1, (int) cfg.n_embd);
    int max_sh_in_dim = 1;
    for (const auto& m : bundle.matrices) {
        const size_t idx = (size_t) m.layer * n_tgt + (size_t) m.target;
        LoopLoraPair& dst = st.single_pass_loras[idx];
        dst.a = st.upload_f32(m.a, err);
        if (!dst.a) { st.reset(); return false; }
        dst.b_eff = st.upload_f32(m.b_eff, err);
        if (!dst.b_eff) { st.reset(); return false; }
        dst.in_dim = m.in_dim;
        dst.out_dim = m.out_dim;
        dst.rank = m.rank;
        ++total_hooks;
        if (m.in_dim > max_in_dim) max_in_dim = m.in_dim;
        if (m.target == LoopTarget::kShGate || m.target == LoopTarget::kShUp || m.target == LoopTarget::kShDown) {
            if (m.in_dim > max_sh_in_dim) max_sh_in_dim = m.in_dim;
        }
    }
    st.max_f16_in_dim = max_in_dim;
    st.max_sh_f16_in_dim = max_sh_in_dim;
    st.d_lora_tmp = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * kMaxRank * sizeof(float), err));
    st.d_sh_lora_tmp = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * kMaxRank * sizeof(float), err));
    st.d_f16_tmp = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * (size_t) max_in_dim * sizeof(float), err));
    st.d_sh_f16_tmp = static_cast<float*>(st.alloc_dev((size_t) kChunkTok * (size_t) max_sh_in_dim * sizeof(float), err));
    if (!st.d_lora_tmp || !st.d_sh_lora_tmp || !st.d_f16_tmp || !st.d_sh_f16_tmp) {
        st.reset();
        return false;
    }
    if (cublasCreate(&st.blas) != CUBLAS_STATUS_SUCCESS) {
        st.blas = nullptr;
    }
    if (cublasCreate(&st.sh_blas) != CUBLAS_STATUS_SUCCESS) {
        st.sh_blas = nullptr;
    }
    cfg.total_lora_hooks = total_hooks;
    st.ready = true;
    return true;
}

const LoopLoraPair* LoopAdapter::lora(int pass, int64_t layer, LoopTarget target) const {
    if (has_single_pass_lora()) {
        if (pass != 0 || layer < 0 || layer >= n_layers) return nullptr;
#ifdef STRATA_LORA_FAST_CUDA
        const int dev = current_dev();
        LoopAdapterStore& st = g_stores[dev];
        if (!st.ready) ensure_single_pass_ready_lazy(st, dev);
#else
        const LoopAdapterStore& st = current_store();
#endif
        if (!st.ready) return nullptr;
        const int ti = (int) target;
        if (ti < 0 || ti >= (int) LoopTarget::kCount) return nullptr;
        const size_t idx = (size_t) layer * (size_t) LoopTarget::kCount + (size_t) ti;
        if (idx < st.single_pass_loras.size() && st.single_pass_loras[idx].valid())
            return &st.single_pass_loras[idx];
        return nullptr;
    }
    if (!loaded()) return nullptr;
    const LoopAdapterStore& st = current_store();
    if (!st.ready) return nullptr;
    const int ti = (int) target;
    if (ti < 0 || ti >= (int) LoopTarget::kCount) return nullptr;
    if (pass >= 1 && pass < num_passes && layer >= core_start && layer < core_end) {
        const size_t idx =
            ((size_t) (pass - 1) * (size_t) core_len() + (size_t) (layer - core_start)) * (size_t) LoopTarget::kCount +
            (size_t) ti;
        if (idx < st.core_loras.size() && st.core_loras[idx].valid()) return &st.core_loras[idx];
        return nullptr;
    }
    if (pass == 0 && layer >= core_end && layer < core_end + coda_lora_layers) {
        const size_t idx = (size_t) (layer - core_end) * (size_t) LoopTarget::kCount + (size_t) ti;
        if (idx < st.coda_loras.size() && st.coda_loras[idx].valid()) return &st.coda_loras[idx];
        return nullptr;
    }
    return nullptr;
}

static LoraGeometrySpec g_lora_geo{};

void loop_adapter_free() {
#ifdef STRATA_LORA_FAST_CUDA
    std::lock_guard<std::mutex> lk(g_premerged_mu);
#endif
    for (int d = 0; d < kMaxDevices; ++d) g_stores[d].reset();
    g_pub = LoopAdapter{};
    g_lora_geo = LoraGeometrySpec{};
#ifdef STRATA_LORA_FAST_CUDA
    g_host_lora_bundle = peft_lora::PeftLoraBundle{};
    g_host_bundle_loaded = false;
#endif
}

bool loop_adapter_load(const std::string& safetensors_path, int num_passes, float cd_omega, int64_t n_layers,
                       int64_t n_embd, int64_t hc, std::string& summary, std::string& err, bool cd_thinking,
                       int32_t think_start_id, int32_t think_end_id) {
    loop_adapter_free();
    if (num_passes < 2) {
        err = "loop_adapter: --loop-passes must be >= 2 (got " + std::to_string(num_passes) + ")";
        return false;
    }
    if (num_passes > 8) {
        err = "loop_adapter: --loop-passes > 8 is not supported";
        return false;
    }
    if (!std::isfinite(cd_omega)) {
        err = "loop_adapter: --loop-cd-omega must be finite";
        return false;
    }
    if (cd_thinking && (think_start_id < 0 || think_end_id < 0 || think_start_id == think_end_id)) {
        err = "loop_adapter: --loop-cd-think-ids requires two distinct non-negative token IDs";
        return false;
    }

    LoopAdapter cfg;
    cfg.num_passes = num_passes;
    cfg.cd_omega = cd_omega;
    cfg.cd_thinking = cd_thinking;
    cfg.think_start_id = think_start_id;
    cfg.think_end_id = think_end_id;
    cfg.n_layers = n_layers;
    cfg.n_embd = n_embd;
    cfg.hc = hc;
    cfg.hc_dim = n_embd * hc;
    cfg.ckpt_path = safetensors_path;
    bool per_pass_cond = true;

    // Try sidecar JSON (<stem>.json) for core_start, core_end, coda_lora_layers, lora_alpha, t_max, mode.
    {
        std::string jpath = safetensors_path;
        const size_t dot = jpath.rfind(".safetensors");
        if (dot != std::string::npos && dot + 12 == jpath.size()) jpath.replace(dot, 12, ".json");
        std::ifstream jf(jpath);
        if (jf) {
            std::string jtxt((std::istreambuf_iterator<char>(jf)), std::istreambuf_iterator<char>());
            JsonVal jroot;
            if (parse_json(jtxt, jroot) && jroot.type == JsonVal::kObj) {
                auto get_int = [&](const char* k, int& dst) {
                    auto it = jroot.obj.find(k);
                    if (it != jroot.obj.end() && it->second.type == JsonVal::kNum) dst = (int) it->second.num;
                };
                auto get_flt = [&](const char* k, float& dst) {
                    auto it = jroot.obj.find(k);
                    if (it != jroot.obj.end() && it->second.type == JsonVal::kNum) dst = (float) it->second.num;
                };
                auto get_bool = [&](const char* k, bool& dst) {
                    auto it = jroot.obj.find(k);
                    if (it != jroot.obj.end() && it->second.type == JsonVal::kBool) dst = it->second.b;
                };
                auto get_str = [&](const char* k, std::string& dst) {
                    auto it = jroot.obj.find(k);
                    if (it != jroot.obj.end() && it->second.type == JsonVal::kStr) dst = it->second.str;
                };
                get_int("core_start", cfg.core_start);
                get_int("core_end", cfg.core_end);
                get_int("coda_lora_layers", cfg.coda_lora_layers);
                get_int("t_max", cfg.t_max);
                get_flt("lora_alpha", cfg.lora_alpha);
                get_bool("per_pass_conditioning", per_pass_cond);
                get_str("mode", cfg.mode);
            }
        }
    }

    std::map<std::string, HostTensor> tensors;
    std::map<std::string, std::string> meta;
    if (!load_safetensors_cpu(safetensors_path, tensors, err, &meta)) return false;

    // The owner's Qwen4-35B-A3B-Loop.safetensors: metadata format = strata_dual_coda_loop_v1.
    if (meta.count("format") != 0 && meta["format"] == "strata_dual_coda_loop_v1") {
        auto range = [&](const char* key, int& lo, int& hi_excl) {
            const auto it = meta.find(key);   // "12..27" (inclusive)
            int a = 0, b = 0;
            if (it == meta.end() || std::sscanf(it->second.c_str(), "%d..%d", &a, &b) != 2) return false;
            lo = a;
            hi_excl = b + 1;
            return true;
        };
        int cs = 0, ce = 0, ds = 0, de = 0;
        if (!range("core_layers", cs, ce) || !range("coda_layers", ds, de) || ds != ce) {
            err = "loop_adapter: dual-coda metadata core_layers / coda_layers missing or not adjacent";
            return false;
        }
        if (g_coda_sel != "universal" && g_coda_sel != "compact") {
            err = "loop_adapter: coda selection must be 'universal' or 'compact' (got '" + g_coda_sel + "')";
            return false;
        }
        if (num_passes > 3) {
            err = "loop_adapter: the dual-coda file supports --loop-passes 2 or 3";
            return false;
        }
        cfg.dual_coda = true;
        cfg.core_start = cs;
        cfg.core_end = ce;
        cfg.coda_lora_layers = de - ds;
        cfg.coda_sel = g_coda_sel;
        cfg.mode = "dual_coda";
        cfg.t_max = 3;
        // LoopCD-Hidden is not part of this format; the per-token flag is "seen </think>" (sticky), see loop_adapter.hpp.
        // (cd_omega stays non-zero so the callers' "LoopCD on" test uploads the per-token flag vector; the cd-hidden kernels are no-ops here)
        cfg.cd_omega = 1.0f;
        cfg.cd_thinking = true;
        cfg.think_start_id = kLoopStickyClose;
        cfg.think_end_id = 248069;
    }

    if (cfg.core_start < 0 || cfg.core_end <= cfg.core_start || cfg.core_end > n_layers) {
        err = "loop_adapter: invalid core range [" + std::to_string(cfg.core_start) + ", " +
              std::to_string(cfg.core_end) + ") for n_layers=" + std::to_string(n_layers);
        return false;
    }
    if (cfg.mode != "gated_workspace" && !cfg.dual_coda) {
        err = "loop_adapter: only mode='gated_workspace' is currently implemented (got '" + cfg.mode + "')";
        return false;
    }

    const int dev = current_dev();
    if (!upload_to_store(g_stores[dev], dev, tensors, cfg, per_pass_cond, err)) return false;

    cfg.is_loaded = true;
    g_pub = cfg;
    g_per_pass_cond = per_pass_cond;

    char buf[320];
    if (cfg.cd_thinking) {
        std::snprintf(buf, sizeof buf, "T=%d core=[%d,%d) coda=%d hooks=%d mode=%s cd_omega=%.3f cd_thinking=1(%d,%d)",
                      cfg.num_passes, cfg.core_start, cfg.core_end, cfg.coda_lora_layers, cfg.total_lora_hooks,
                      cfg.mode.c_str(), cfg.cd_omega, (int) cfg.think_start_id, (int) cfg.think_end_id);
    } else {
        std::snprintf(buf, sizeof buf, "T=%d core=[%d,%d) coda=%d hooks=%d mode=%s cd_omega=%.3f", cfg.num_passes,
                      cfg.core_start, cfg.core_end, cfg.coda_lora_layers, cfg.total_lora_hooks, cfg.mode.c_str(),
                      cfg.cd_omega);
    }
    summary = buf;
    return true;
}

bool loop_lora_load(const std::string& spec, const LoraGeometrySpec& geo,
                    std::string& summary, std::string& err) {
    loop_adapter_free();
    std::string path;
    float user_scale = 1.0f;
    if (!peft_lora::parse_lora_spec(spec, path, user_scale, err)) return false;
    peft_lora::PeftLoraBundle bundle;
    if (!peft_lora::load_peft_lora_host(path, user_scale, geo.n_layers, kMaxRank, bundle, err, &geo)) return false;

    LoopAdapter cfg;
    cfg.num_passes = 1;
    cfg.single_pass_lora = true;
    cfg.lora_scale = user_scale;
    cfg.lora_content_hash = bundle.content_hash;
    cfg.lora_alpha = bundle.config_alpha;
    cfg.n_layers = geo.n_layers;
    cfg.n_embd = geo.n_embd;
    cfg.hc = geo.hc;
    cfg.hc_dim = geo.hc * geo.n_embd;
    cfg.core_start = 0;
    cfg.core_end = 0;
    cfg.coda_lora_layers = 0;
    cfg.mode = "peft_lora";
    cfg.ckpt_path = bundle.safetensors_path;

#ifdef STRATA_LORA_FAST_CUDA
    if (loop_lora_static_merge_q8_enabled() || loop_lora_fast_bf16_enabled() ||
        loop_lora_static_merge_promote_q8_enabled()) {
        // Defer GPU upload until per-stage loop_lora_prepare_stage() so each GPU only merges/uploads its own [lb, le)
        // layers (eliminates 4x whole-adapter replication and frees ~600-648 MiB VRAM before split/session sizing!).
        cfg.total_lora_hooks = (int) bundle.matrices.size();
        cfg.is_loaded = true;
        g_pub = cfg;
        g_lora_geo = geo;
        g_host_lora_bundle = std::move(bundle);
        g_host_bundle_loaded = true;

        char buf[384];
        if (g_host_lora_bundle.skipped_tensors > 0) {
            std::snprintf(buf, sizeof buf,
                          "passes=1 hooks=%d r=%d alpha=%g scale=%g mode=peft_lora skipped=%d (%s)",
                          cfg.total_lora_hooks, g_host_lora_bundle.config_r, g_host_lora_bundle.config_alpha, user_scale,
                          g_host_lora_bundle.skipped_tensors, g_host_lora_bundle.first_skipped.c_str());
        } else {
            std::snprintf(buf, sizeof buf, "passes=1 hooks=%d r=%d alpha=%g scale=%g mode=peft_lora",
                          cfg.total_lora_hooks, g_host_lora_bundle.config_r, g_host_lora_bundle.config_alpha, user_scale);
        }
        summary = buf;
        return true;
    }
#endif
    const int dev = current_dev();
    if (!upload_single_pass_to_store(g_stores[dev], dev, bundle, cfg, err)) return false;
    cfg.is_loaded = true;
    g_pub = cfg;
    g_lora_geo = geo;

    char buf[384];
    if (bundle.skipped_tensors > 0) {
        std::snprintf(buf, sizeof buf,
                      "passes=1 hooks=%d r=%d alpha=%g scale=%g mode=peft_lora skipped=%d (%s)",
                      cfg.total_lora_hooks, bundle.config_r, bundle.config_alpha, user_scale,
                      bundle.skipped_tensors, bundle.first_skipped.c_str());
    } else {
        std::snprintf(buf, sizeof buf, "passes=1 hooks=%d r=%d alpha=%g scale=%g mode=peft_lora",
                      cfg.total_lora_hooks, bundle.config_r, bundle.config_alpha, user_scale);
    }
    summary = buf;
    return true;
}

bool loop_adapter_replicate(std::string& err) {
    if (!g_pub.has_any_adapter()) return true;
    const int dev = current_dev();
    if (g_stores[dev].ready) return true;
    if (g_pub.has_single_pass_lora()) {
#ifdef STRATA_LORA_FAST_CUDA
        if (g_host_bundle_loaded && (loop_lora_static_merge_q8_enabled() || loop_lora_fast_bf16_enabled() ||
                                     loop_lora_static_merge_promote_q8_enabled())) {
            // Stage-sharded mode: each stage uploads/merges only its own [lb, le) layers in loop_lora_prepare_stage().
            return true;
        }
#endif
        peft_lora::PeftLoraBundle bundle;
        if (!peft_lora::load_peft_lora_host(g_pub.ckpt_path, g_pub.lora_scale, g_pub.n_layers, kMaxRank,
                                            bundle, err, &g_lora_geo))
            return false;
        LoopAdapter cfg_copy = g_pub;
        return upload_single_pass_to_store(g_stores[dev], dev, bundle, cfg_copy, err);
    }
    std::map<std::string, HostTensor> tensors;
    if (!load_safetensors_cpu(g_pub.ckpt_path, tensors, err)) return false;
    LoopAdapter cfg_copy = g_pub;   // (dual_coda, coda_sel, core range and cd table travel in the copy)
    return upload_to_store(g_stores[dev], dev, tensors, cfg_copy, g_per_pass_cond, err);
}

int64_t loop_extra_gdn_slots(int64_t layer_lo, int64_t layer_hi, int64_t qsa_interval) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded()) return 0;
    const int64_t I = std::max<int64_t>(qsa_interval, 1);
    int64_t n_core_gdn = 0;
    for (int64_t l = std::max<int64_t>(layer_lo, la.core_start); l < std::min<int64_t>(layer_hi, la.core_end); ++l) {
        if ((l % I) != (I - 1)) ++n_core_gdn;
    }
    return n_core_gdn * (int64_t) la.extra_passes();
}

int64_t loop_extra_qsa_slots(int64_t layer_lo, int64_t layer_hi, int64_t qsa_interval) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded()) return 0;
    const int64_t I = std::max<int64_t>(qsa_interval, 1);
    int64_t n_core_qsa = 0;
    for (int64_t l = std::max<int64_t>(layer_lo, la.core_start); l < std::min<int64_t>(layer_hi, la.core_end); ++l) {
        if ((l % I) == (I - 1)) ++n_core_qsa;
    }
    return n_core_qsa * (int64_t) la.extra_passes();
}

std::vector<LoopStep> build_loop_schedule(int64_t n_layers, int64_t qsa_interval, int64_t layer_lo, int64_t layer_hi,
                                          bool bypass) {
    const int64_t I = std::max<int64_t>(qsa_interval, 1);
    if (layer_hi < 0 || layer_hi > n_layers) layer_hi = n_layers;
    if (layer_lo < 0) layer_lo = 0;

    std::vector<int64_t> base_gdn((size_t) n_layers, -1);
    std::vector<int64_t> base_qsa((size_t) n_layers, -1);
    int64_t gi = 0, qi = 0;
    for (int64_t l = 0; l < n_layers; ++l) {
        if ((l % I) == (I - 1)) base_qsa[(size_t) l] = qi++;
        else base_gdn[(size_t) l] = gi++;
    }

    const LoopAdapter& la = g_pub;
    std::vector<LoopStep> out;
    if (!la.loaded() || bypass) {
        out.reserve((size_t) (layer_hi - layer_lo));
        for (int64_t l = layer_lo; l < layer_hi; ++l) {
            LoopStep s;
            s.layer = l;
            s.pass = 0;
            s.gdn_slot = base_gdn[(size_t) l];
            s.qsa_slot = base_qsa[(size_t) l];
            s.materialize_after = (l == n_layers - 1) || (l == layer_hi - 1 && layer_hi < n_layers);
            s.pending_before = (l > layer_lo);
            out.push_back(s);
        }
        return out;
    }

    // Extra slots in SessionState immediately follow this stage's base range [ord0, ord0 + base_range).
    int64_t next_extra_gdn = layer_hi - layer_hi / I;
    int64_t next_extra_qsa = layer_hi / I;
    // Prelude + Core pass 0
    for (int64_t l = layer_lo; l < std::min<int64_t>(layer_hi, (int64_t) la.core_end); ++l) {
        LoopStep s;
        s.layer = l;
        s.pass = 0;
        s.gdn_slot = base_gdn[(size_t) l];
        s.qsa_slot = base_qsa[(size_t) l];
        s.save_anchor_before = (layer_lo == la.core_start && l == la.core_start);
        s.save_anchor_after = (l == la.core_start - 1 && layer_hi >= la.core_end);
        s.save_mprev_after = (l == la.core_end - 1 && layer_lo <= la.core_start);
        out.push_back(s);
    }
    // Extra passes p = 1..T-1 over [core_start, core_end)
    if (layer_lo <= la.core_start && layer_hi >= la.core_end) {
        for (int p = 1; p < la.num_passes; ++p) {
            for (int i = 0; i < la.core_len(); ++i) {
                const int64_t l = la.core_start + i;
                LoopStep s;
                s.layer = l;
                s.pass = p;
                s.core_step = i;
                if ((l % I) == (I - 1)) s.qsa_slot = next_extra_qsa++;
                else s.gdn_slot = next_extra_gdn++;
                s.run_workspace_entry = (i == 0);
                s.run_cross_pass_mixer = true;
                s.save_mprev_after = (i == la.core_len() - 1);
                out.push_back(s);
            }
        }
    }
    // Coda [core_end, layer_hi)
    for (int64_t l = std::max<int64_t>(layer_lo, (int64_t) la.core_end); l < layer_hi; ++l) {
        LoopStep s;
        s.layer = l;
        s.pass = 0;
        s.gdn_slot = base_gdn[(size_t) l];
        s.qsa_slot = base_qsa[(size_t) l];
        out.push_back(s);
    }

    // Mark materialization and pending FFN write flags consistently across all step boundaries
    for (size_t idx = 0; idx < out.size(); ++idx) {
        LoopStep& cur = out[idx];
        const bool next_needs_r =
            (idx + 1 < out.size()) &&
            (out[idx + 1].run_workspace_entry || out[idx + 1].run_cross_pass_mixer || out[idx + 1].save_anchor_before);
        const bool stage_exit = (idx + 1 == out.size() && layer_hi < n_layers);
        cur.materialize_after = (cur.layer == n_layers - 1 && cur.pass == 0) || stage_exit || cur.save_anchor_after ||
                                cur.save_mprev_after || next_needs_r;
        cur.pending_before = (idx > 0) && !out[idx - 1].materialize_after;
    }
    return out;
}

bool loop_split_cyclic(const std::vector<int64_t>& stage_begin) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded()) return false;
    for (size_t i = 1; i < stage_begin.size(); ++i)
        if (stage_begin[i] > la.core_start && stage_begin[i] < la.core_end) return true;
    return false;
}

std::vector<LoopVisit> build_loop_itinerary(int64_t n_layers, int64_t qsa_interval, const std::vector<int64_t>& stage_begin) {
    std::vector<LoopVisit> visits;
    const LoopAdapter& la = g_pub;
    if (!la.loaded() || stage_begin.empty() || stage_begin[0] != 0) return visits;
    const int64_t I = std::max<int64_t>(qsa_interval, 1);
    const int64_t A = la.core_start, B = la.core_end;
    const int P = la.num_passes;
    const int S = (int) stage_begin.size();
    auto is_q = [&](int64_t l) { return (l % I) == (I - 1); };
    auto owner_of = [&](int64_t l) {
        int o = 0;
        while (o + 1 < S && l >= stage_begin[(size_t) o + 1]) ++o;
        return o;
    };
    auto stage_end = [&](int o) { return o + 1 < S ? stage_begin[(size_t) o + 1] : n_layers; };
    auto F = [&](bool q, int64_t x) { return q ? x / I : x - x / I; };   // layers of the type in [0, x)
    // per owner and type: the core layers it holds (h) and each one's rank (r)
    std::vector<int64_t> rank((size_t) n_layers, 0), h_g((size_t) S, 0), h_q((size_t) S, 0);
    for (int64_t l = A; l < B; ++l) {
        const int o = owner_of(l);
        rank[(size_t) l] = is_q(l) ? h_q[(size_t) o]++ : h_g[(size_t) o]++;
    }
    auto base_step = [&](int64_t l) {
        LoopStep s;
        s.layer = l;
        s.pass = 0;
        if (is_q(l)) s.qsa_slot = F(true, l);
        else s.gdn_slot = F(false, l);
        return s;
    };
    std::vector<LoopStep> order;
    for (int64_t l = 0; l < B; ++l) order.push_back(base_step(l));
    for (int p = 1; p < P; ++p)
        for (int64_t l = A; l < B; ++l) {
            const int o = owner_of(l);
            const bool q = is_q(l);
            LoopStep s;
            s.layer = l;
            s.pass = p;
            s.core_step = (int) (l - A);
            const int64_t slot = F(q, stage_end(o)) + (int64_t) (p - 1) * (q ? h_q[(size_t) o] : h_g[(size_t) o]) + rank[(size_t) l];
            if (q) s.qsa_slot = slot;
            else s.gdn_slot = slot;
            s.run_workspace_entry = l == A;
            s.run_cross_pass_mixer = true;
            order.push_back(s);
        }
    for (int64_t l = B; l < n_layers; ++l) order.push_back(base_step(l));
    // the anchor is the core's materialized input on pass 0, kept by the core's first owner
    if (A > 0 && owner_of(A - 1) == owner_of(A)) order[(size_t) A - 1].save_anchor_after = true;
    else order[(size_t) A].save_anchor_before = true;
    for (LoopStep& s : order)
        if (s.layer == B - 1) s.save_mprev_after = true;   // every pass: the next pass's m_prev, and LoopCD on the last
    // coalesce consecutive steps of one owner
    for (const LoopStep& s : order) {
        const int o = owner_of(s.layer);
        if (visits.empty() || visits.back().owner != o) {
            visits.emplace_back();
            visits.back().owner = o;
        }
        visits.back().steps.push_back(s);
    }
    const int last_core_owner = owner_of(B - 1);
    std::vector<bool> seen((size_t) S, false);
    for (size_t j = 0; j < visits.size(); ++j) {
        LoopVisit& v = visits[j];
        v.embed = j == 0;
        v.head = j + 1 == visits.size();
        v.owner_first = !seen[(size_t) v.owner];
        seen[(size_t) v.owner] = true;
        const LoopStep& first = v.steps.front();
        if (first.pass >= 1) {
            if (first.run_workspace_entry) v.mprev_in = 1;
            else if (v.owner != last_core_owner) {
                v.mprev_in = 2;
                visits[j - 1].mprev_out = true;
            }
        }
        for (const LoopStep& s : v.steps) v.ple = v.ple || (s.layer == 1 && s.pass == 0);
        for (size_t i = 0; i < v.steps.size(); ++i) {
            LoopStep& cur = v.steps[i];
            const bool next_needs_r = i + 1 < v.steps.size() &&
                                      (v.steps[i + 1].run_workspace_entry || v.steps[i + 1].run_cross_pass_mixer ||
                                       v.steps[i + 1].save_anchor_before);
            const bool exit = i + 1 == v.steps.size() && !v.head;
            cur.materialize_after = (cur.layer == n_layers - 1 && cur.pass == 0) || exit || cur.save_anchor_after ||
                                    cur.save_mprev_after || next_needs_r;
            cur.pending_before = i > 0 && !v.steps[i - 1].materialize_after;
        }
    }
    std::fill(seen.begin(), seen.end(), false);
    for (size_t j = visits.size(); j-- > 0;) {
        visits[j].owner_last = !seen[(size_t) visits[j].owner];
        seen[(size_t) visits[j].owner] = true;
    }
    return visits;
}

void loop_workspace_entry(const float* anchor, const float* m_prev, float* R_out, int pass_idx, int n_tok,
                          void* stream) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded() || n_tok <= 0) return;
    LoopAdapterStore& st = current_store();
    if (!st.ready) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (la.dual_coda) {   // the trainer restarts every extra pass from the core's entry state (R_entries[12])
        if (R_out != anchor)
            cudaMemcpyAsync(R_out, anchor, (size_t) n_tok * (size_t) la.hc_dim * sizeof(float), cudaMemcpyDeviceToDevice, cs);
        return;
    }
    const int hc_dim = (int) la.hc_dim;
    const int n_embd = (int) la.n_embd;
    const int hc = (int) la.hc;
    const int rank = la.entry_rank;
    const bool use_blas = (n_tok >= kCublasMinTok && st.blas != nullptr);
    const float one = 1.0f, zero = 0.0f;
    if (use_blas) cublasSetStream(st.blas, cs);

    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const float* a_ptr = anchor + (size_t) t0 * (size_t) hc_dim;
        const float* s_ptr = m_prev + (size_t) t0 * (size_t) hc_dim;
        float* o_ptr = R_out + (size_t) t0 * (size_t) hc_dim;

#ifdef STRATA_Q4_OPT
        launch_grouped_rmsnorm(dim3((unsigned) hc, (unsigned) nt), 256, cs,
                               s_ptr, st.we.norm_s_w, st.d_ws_ns, nullptr, n_embd, hc, kRmsEps);
        launch_grouped_rmsnorm(dim3((unsigned) hc, (unsigned) nt), 256, cs,
                               a_ptr, st.we.norm_a_w, st.d_ws_na, st.d_ws_rms, n_embd, hc, kRmsEps);
#else
        grouped_rmsnorm_kernel<<<dim3((unsigned) hc, (unsigned) nt), 256, 0, cs>>>(
            s_ptr, st.we.norm_s_w, st.d_ws_ns, nullptr, n_embd, hc, kRmsEps);
        grouped_rmsnorm_kernel<<<dim3((unsigned) hc, (unsigned) nt), 256, 0, cs>>>(
            a_ptr, st.we.norm_a_w, st.d_ws_na, st.d_ws_rms, n_embd, hc, kRmsEps);
#endif
        if (use_blas) {
            // entry_a is [rank, 2*hc_dim] row-major; split into A_left and A_right with lda = 2*hc_dim
            cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, rank, nt, hc_dim, &one, st.we.entry_a, 2 * hc_dim,
                        st.d_ws_ns, hc_dim, &zero, st.d_lora_tmp, rank);
            cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, rank, nt, hc_dim, &one, st.we.entry_a + hc_dim, 2 * hc_dim,
                        st.d_ws_na, hc_dim, &one, st.d_lora_tmp, rank);
            // Reuse st.d_ws_na as delta [nt, hc_dim] = tmp @ entry_b^T
            cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, hc_dim, nt, rank, &one, st.we.entry_b, rank, st.d_lora_tmp,
                        rank, &zero, st.d_ws_na, hc_dim);
            workspace_combine_delta_kernel<<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                a_ptr, st.d_ws_ns, st.d_ws_rms, st.d_ws_na, st.we.gs_eff[(size_t) pass_idx],
                st.we.gm_eff[(size_t) pass_idx], o_ptr, n_embd, hc, hc_dim);
        } else {
            workspace_proj_a_kernel<<<dim3((unsigned) rank, (unsigned) nt), 256, 0, cs>>>(
                st.d_ws_ns, st.d_ws_na, st.we.entry_a, st.d_lora_tmp, hc_dim, rank);
            workspace_combine_kernel<<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                a_ptr, st.d_ws_ns, st.d_ws_rms, st.d_lora_tmp, st.we.entry_b, st.we.gs_eff[(size_t) pass_idx],
                st.we.gm_eff[(size_t) pass_idx], o_ptr, n_embd, hc, hc_dim, rank);
        }
    }
}

void loop_cross_pass_mixer(const float* x, const float* m_prev, float* R_out, int pass_idx, int core_step, int n_tok,
                           void* stream) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded() || n_tok <= 0) return;
    LoopAdapterStore& st = current_store();
    if (!st.ready) return;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const auto& mx = st.mixers[(size_t) core_step];
    const int hc_dim = (int) la.hc_dim;
    const int n_embd = (int) la.n_embd;
    const int hc = (int) la.hc;
    const int rank = la.mixer_rank;
    const bool use_blas = (n_tok >= kCublasMinTok && st.blas != nullptr);
    const float one = 1.0f, zero = 0.0f;
    if (use_blas) cublasSetStream(st.blas, cs);

    if (la.dual_coda) {
        // R_out = x + sigmoid(gate) * mix_b(silu(mix_a(rms(m_prev - x) * (1 + norm))))   (trainer: apply_mixer)
        for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
            const int nt = std::min(kChunkTok, n_tok - t0);
            const float* x_ptr = x + (size_t) t0 * (size_t) hc_dim;
            const float* mp_ptr = m_prev + (size_t) t0 * (size_t) hc_dim;
            float* o_ptr = R_out + (size_t) t0 * (size_t) hc_dim;
            dual_mix_norm_kernel<<<(unsigned) nt, 256, 0, cs>>>(x_ptr, mp_ptr, mx.norm_w, st.d_ws_ns, hc_dim, kRmsEps);
            if (use_blas) {
                cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, rank, nt, hc_dim, &one, mx.mix_a, hc_dim, st.d_ws_ns,
                            hc_dim, &zero, st.d_lora_tmp, rank);
                silu_inplace_kernel<<<(unsigned) ((nt * rank + 255) / 256), 256, 0, cs>>>(st.d_lora_tmp, nt * rank);
                cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, hc_dim, nt, rank, &one, mx.mix_b, rank, st.d_lora_tmp,
                            rank, &zero, st.d_ws_na, hc_dim);
                mixer_combine_delta_kernel<<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                    x_ptr, st.d_ws_na, mx.g_eff[(size_t) pass_idx], mx.dk_eff[(size_t) pass_idx], o_ptr, hc_dim);
            } else {
                lora_proj_a_f32_kernel<<<dim3((unsigned) rank, (unsigned) nt), 256, 0, cs>>>(
                    st.d_ws_ns, hc_dim, mx.mix_a, st.d_lora_tmp, hc_dim, rank);
                silu_inplace_kernel<<<(unsigned) ((nt * rank + 255) / 256), 256, 0, cs>>>(st.d_lora_tmp, nt * rank);
                mixer_combine_kernel<<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                    x_ptr, st.d_lora_tmp, mx.mix_b, mx.g_eff[(size_t) pass_idx], mx.dk_eff[(size_t) pass_idx], o_ptr,
                    hc_dim, rank);
            }
        }
        return;
    }

    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const float* x_ptr = x + (size_t) t0 * (size_t) hc_dim;
        const float* mp_ptr = m_prev + (size_t) t0 * (size_t) hc_dim;
        float* o_ptr = R_out + (size_t) t0 * (size_t) hc_dim;

#ifdef STRATA_Q4_OPT
        launch_grouped_rmsnorm(dim3((unsigned) hc, (unsigned) nt), 256, cs,
                               mp_ptr, mx.norm_w, st.d_ws_ns, nullptr, n_embd, hc, kRmsEps);
#else
        grouped_rmsnorm_kernel<<<dim3((unsigned) hc, (unsigned) nt), 256, 0, cs>>>(
            mp_ptr, mx.norm_w, st.d_ws_ns, nullptr, n_embd, hc, kRmsEps);
#endif
        if (use_blas) {
            cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, rank, nt, hc_dim, &one, mx.mix_a, hc_dim, st.d_ws_ns,
                        hc_dim, &zero, st.d_lora_tmp, rank);
            cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, hc_dim, nt, rank, &one, mx.mix_b, rank, st.d_lora_tmp, rank,
                        &zero, st.d_ws_na, hc_dim);
            mixer_combine_delta_kernel<<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                x_ptr, st.d_ws_na, mx.g_eff[(size_t) pass_idx], mx.dk_eff[(size_t) pass_idx], o_ptr, hc_dim);
        } else {
            lora_proj_a_f32_kernel<<<dim3((unsigned) rank, (unsigned) nt), 256, 0, cs>>>(
                st.d_ws_ns, hc_dim, mx.mix_a, st.d_lora_tmp, hc_dim, rank);
            mixer_combine_kernel<<<dim3((unsigned) ((hc_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                x_ptr, st.d_lora_tmp, mx.mix_b, mx.g_eff[(size_t) pass_idx], mx.dk_eff[(size_t) pass_idx], o_ptr,
                hc_dim, rank);
        }
    }
}

void loop_lora_add(const float* x, int x_ld, float* y, int y_ld, int pass, int64_t layer, LoopTarget target,
                   int n_tok, void* stream) {
    const LoopLoraPair* lp = g_pub.lora(pass, layer, target);
    if (!lp || n_tok <= 0) return;
    if (lp->in_dim > x_ld || lp->out_dim > y_ld) return;
    LoopAdapterStore& st = current_store();
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const bool is_sh =
        (target == LoopTarget::kShGate || target == LoopTarget::kShUp || target == LoopTarget::kShDown);
    float* tmp = is_sh ? st.d_sh_lora_tmp : st.d_lora_tmp;
#ifdef STRATA_LORA_FAST_CUDA
    if (st.fast_bf16 && pass == 0 && g_pub.has_single_pass_lora()) {
        const size_t idx = (size_t) layer * (size_t) LoopTarget::kCount + (size_t) target;
        if (idx >= st.single_pass_bf16.size() || !st.single_pass_bf16[idx].valid() || tmp == nullptr) return;
        const auto& bf = st.single_pass_bf16[idx];
        const int dev = st.device >= 0 ? st.device : current_dev();
        for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
            const int nt = std::min(kChunkTok, n_tok - t0);
            const float* xp = x + (size_t) t0 * (size_t) x_ld;
            float* yp = y + (size_t) t0 * (size_t) y_ld;
            LoraGroupA ga{};
            ga.a0 = bf.a; ga.tmp0 = tmp; ga.rank0 = bf.rank;
            ga.r_total = bf.rank;
            ga.tile_total = (bf.rank + 15) / 16;
            ga.n_hooks = 1;
            launch_lora_a_bf16_group<LoraActKind::kF32>(xp, x_ld, ga, bf.in_dim, nt, dev, cs);

            LoraGroupB gb{};
            gb.b0 = bf.b_eff; gb.tmp0 = tmp; gb.y0 = yp;
            gb.y_ld0 = y_ld; gb.out0 = bf.out_dim; gb.rank0 = bf.rank;
            gb.block_total = (bf.out_dim + 63) / 64;
            gb.n_hooks = 1;
            launch_lora_b_bf16_group(gb, nt, dev, cs);
        }
        return;
    }
#endif
    cublasHandle_t blas = is_sh ? st.sh_blas : st.blas;
    // Never invoke cuBLAS while recording a CUDA graph (e.g., --batch 16 verify capture): use our deterministic custom
    // kernels so cuBLAS lazy workspace init never races, and keep cs/sh_cs_ on dedicated cuBLAS handles when eager.
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(cs, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone);
    const bool use_blas = !capturing && (n_tok >= kCublasMinTok && blas != nullptr);
    const float one = 1.0f, zero = 0.0f;
    if (use_blas) cublasSetStream(blas, cs);

    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const float* xp = x + (size_t) t0 * (size_t) x_ld;
        float* yp = y + (size_t) t0 * (size_t) y_ld;
        if (use_blas) {
            cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, lp->rank, nt, lp->in_dim, &one, lp->a, lp->in_dim, xp, x_ld,
                        &zero, tmp, lp->rank);
            cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, lp->out_dim, nt, lp->rank, &one, lp->b_eff, lp->rank, tmp,
                        lp->rank, &one, yp, y_ld);
        } else {
            lora_proj_a_f32_kernel<<<dim3((unsigned) lp->rank, (unsigned) nt), 256, 0, cs>>>(xp, x_ld, lp->a, tmp,
                                                                                             lp->in_dim, lp->rank);
            lora_proj_b_add_kernel<<<dim3((unsigned) ((lp->out_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                tmp, lp->b_eff, yp, y_ld, lp->out_dim, lp->rank);
        }
    }
}

void loop_lora_add_f16(const uint16_t* x_f16, int x_ld, float* y, int y_ld, int pass, int64_t layer,
                       LoopTarget target, int n_tok, void* stream) {
    const LoopLoraPair* lp = g_pub.lora(pass, layer, target);
    if (!lp || n_tok <= 0) return;
    if (lp->in_dim > x_ld || lp->out_dim > y_ld) return;
    LoopAdapterStore& st = current_store();
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const bool is_sh =
        (target == LoopTarget::kShGate || target == LoopTarget::kShUp || target == LoopTarget::kShDown);
    float* tmp = is_sh ? st.d_sh_lora_tmp : st.d_lora_tmp;
#ifdef STRATA_LORA_FAST_CUDA
    if (st.fast_bf16 && pass == 0 && g_pub.has_single_pass_lora()) {
        const size_t idx = (size_t) layer * (size_t) LoopTarget::kCount + (size_t) target;
        if (idx >= st.single_pass_bf16.size() || !st.single_pass_bf16[idx].valid() || tmp == nullptr) return;
        const auto& bf = st.single_pass_bf16[idx];
        const int dev = st.device >= 0 ? st.device : current_dev();
        for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
            const int nt = std::min(kChunkTok, n_tok - t0);
            const uint16_t* xp = x_f16 + (size_t) t0 * (size_t) x_ld;
            float* yp = y + (size_t) t0 * (size_t) y_ld;
            LoraGroupA ga{};
            ga.a0 = bf.a; ga.tmp0 = tmp; ga.rank0 = bf.rank;
            ga.r_total = bf.rank;
            ga.tile_total = (bf.rank + 15) / 16;
            ga.n_hooks = 1;
            launch_lora_a_bf16_group<LoraActKind::kF16>(xp, x_ld, ga, bf.in_dim, nt, dev, cs);

            LoraGroupB gb{};
            gb.b0 = bf.b_eff; gb.tmp0 = tmp; gb.y0 = yp;
            gb.y_ld0 = y_ld; gb.out0 = bf.out_dim; gb.rank0 = bf.rank;
            gb.block_total = (bf.out_dim + 63) / 64;
            gb.n_hooks = 1;
            launch_lora_b_bf16_group(gb, nt, dev, cs);
        }
        return;
    }
#endif
    cublasHandle_t blas = is_sh ? st.sh_blas : st.blas;
    float* f16_tmp = is_sh ? st.d_sh_f16_tmp : st.d_f16_tmp;
    const int f16_cap = is_sh ? st.max_sh_f16_in_dim : st.max_f16_in_dim;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(cs, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone);
    const bool use_blas = !capturing && (n_tok >= kCublasMinTok && blas != nullptr && f16_tmp != nullptr &&
                           lp->in_dim <= f16_cap);
    const float one = 1.0f, zero = 0.0f;
    if (use_blas) cublasSetStream(blas, cs);

    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const uint16_t* xp = x_f16 + (size_t) t0 * (size_t) x_ld;
        float* yp = y + (size_t) t0 * (size_t) y_ld;
        if (use_blas) {
            const size_t total = (size_t) nt * (size_t) lp->in_dim;
            f16_to_f32_rows_kernel<<<(unsigned) ((total + 255) / 256), 256, 0, cs>>>(xp, x_ld, f16_tmp,
                                                                                     lp->in_dim, nt);
            cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, lp->rank, nt, lp->in_dim, &one, lp->a, lp->in_dim,
                        f16_tmp, lp->in_dim, &zero, tmp, lp->rank);
            cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, lp->out_dim, nt, lp->rank, &one, lp->b_eff, lp->rank, tmp,
                        lp->rank, &one, yp, y_ld);
        } else {
            lora_proj_a_f16_kernel<<<dim3((unsigned) lp->rank, (unsigned) nt), 256, 0, cs>>>(xp, x_ld, lp->a, tmp,
                                                                                             lp->in_dim, lp->rank);
            lora_proj_b_add_kernel<<<dim3((unsigned) ((lp->out_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                tmp, lp->b_eff, yp, y_ld, lp->out_dim, lp->rank);
        }
    }
}

void loop_adapter_set_coda(const std::string& sel) { g_coda_sel = sel; }

void loop_lora_add_gated(const float* x, int x_ld, float* y, int y_ld, int pass, int64_t layer, LoopTarget target,
                         int n_tok, void* stream, const float* flag) {
    const LoopLoraPair* lp = g_pub.lora(pass, layer, target);
    if (!lp || n_tok <= 0) return;
    if (lp->in_dim > x_ld || lp->out_dim > y_ld) return;
    const bool coda = layer >= g_pub.core_end;
    float cd = 1.0f;
    if (coda && flag != nullptr) {
        const size_t j = (size_t) (layer - g_pub.core_end);
        if (j < g_pub.coda_cd.size()) cd = g_pub.coda_cd[j];
    }
    const bool gate = coda && flag != nullptr && cd != 1.0f;
    LoopAdapterStore& st = current_store();
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    float* tmp = st.d_lora_tmp;
    const bool use_blas = (n_tok >= kCublasMinTok && st.blas != nullptr);
    const float one = 1.0f, zero = 0.0f;
    if (use_blas) cublasSetStream(st.blas, cs);
    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const float* xp = x + (size_t) t0 * (size_t) x_ld;
        float* yp = y + (size_t) t0 * (size_t) y_ld;
        if (use_blas)
            cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, lp->rank, nt, lp->in_dim, &one, lp->a, lp->in_dim, xp, x_ld,
                        &zero, tmp, lp->rank);
        else
            lora_proj_a_f32_kernel<<<dim3((unsigned) lp->rank, (unsigned) nt), 256, 0, cs>>>(xp, x_ld, lp->a, tmp,
                                                                                             lp->in_dim, lp->rank);
        if (gate)
            scale_rows_flag_kernel<<<(unsigned) ((nt * lp->rank + 255) / 256), 256, 0, cs>>>(tmp, lp->rank, nt,
                                                                                             flag + t0, cd);
        if (use_blas)
            cublasSgemm(st.blas, CUBLAS_OP_T, CUBLAS_OP_N, lp->out_dim, nt, lp->rank, &one, lp->b_eff, lp->rank, tmp,
                        lp->rank, &one, yp, y_ld);
        else
            lora_proj_b_add_kernel<<<dim3((unsigned) ((lp->out_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                tmp, lp->b_eff, yp, y_ld, lp->out_dim, lp->rank);
    }
}

void loop_gdn_ab_epilogue(const float* alpha, const float* beta, const float* dt, const float* ssm_a,
                          float* gate_out, float* beta_out, int hv, int n_tok, void* stream) {
    if (n_tok <= 0 || hv <= 0) return;
    const int n = n_tok * hv;
    gdn_ab_epilogue_kernel<<<(unsigned) ((n + 127) / 128), 128, 0, static_cast<cudaStream_t>(stream)>>>(
        alpha, beta, dt, ssm_a, gate_out, beta_out, hv, n_tok);
}

void loop_cd_hidden(const float* m_cur, const float* m_ref, float* R_out, float omega, int n_tok, void* stream) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded() || la.dual_coda || omega == 0.0f || n_tok <= 0) return;
    loop_cd_hidden_kernel<<<dim3((unsigned) la.hc, (unsigned) n_tok), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        m_cur, m_ref, R_out, omega, (int) la.n_embd, (int) la.hc);
}

void loop_cd_hidden_per_tok(const float* m_cur, const float* m_ref, float* R_out, const float* omega_per_tok,
                            int n_tok, void* stream) {
    const LoopAdapter& la = g_pub;
    if (!la.loaded() || la.dual_coda || omega_per_tok == nullptr || n_tok <= 0) return;   // (dual-coda: the flag gates the coda LoRA instead)
    loop_cd_hidden_per_tok_kernel<<<dim3((unsigned) la.hc, (unsigned) n_tok), 256, 0,
                                    static_cast<cudaStream_t>(stream)>>>(m_cur, m_ref, R_out, omega_per_tok,
                                                                         (int) la.n_embd, (int) la.hc);
}

#ifdef STRATA_LORA_FAST_CUDA
bool loop_lora_static_merge_promote_q8_enabled() {
    const char* v = std::getenv("STRATA_LORA_STATIC_MERGE_PROMOTE_Q8");
    return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
}

bool loop_lora_static_merge_q8_enabled() {
    if (loop_lora_static_merge_promote_q8_enabled()) return true;
    const char* v = std::getenv("STRATA_LORA_STATIC_MERGE_Q8");
    return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
}

bool loop_lora_fast_bf16_enabled() {
    const char* v = std::getenv("STRATA_LORA_FAST_BF16");
    return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
}

bool loop_lora_host_matrix_view(int64_t layer, LoopTarget target, int in_dim, int out_dim,
                                const float** a_out, const float** b_eff_out, int* rank_out) {
    if (!g_host_bundle_loaded || !g_pub.has_single_pass_lora()) return false;
    if (layer < 0 || layer >= g_pub.n_layers || in_dim <= 0 || out_dim <= 0) return false;
    for (const auto& m : g_host_lora_bundle.matrices) {
        if (m.layer == layer && m.target == target) {
            if (m.in_dim != in_dim || m.out_dim != out_dim || m.rank <= 0 || m.rank > kMaxRank) return false;
            if (m.a.size() != (size_t) m.rank * (size_t) m.in_dim ||
                m.b_eff.size() != (size_t) m.out_dim * (size_t) m.rank) return false;
            if (a_out != nullptr) *a_out = m.a.data();
            if (b_eff_out != nullptr) *b_eff_out = m.b_eff.data();
            if (rank_out != nullptr) *rank_out = m.rank;
            return true;
        }
    }
    return false;
}

void loop_lora_mark_premerged(int dev, int64_t layer, LoopTarget target, const void* dev_ptr) {
    if (dev < 0 || dev >= kMaxDevices || !g_pub.has_single_pass_lora()) return;
    if (layer < 0 || layer >= g_pub.n_layers) return;
    const int ti = (int) target;
    if (ti < 0 || ti >= (int) LoopTarget::kCount) return;
    std::lock_guard<std::mutex> lk(g_premerged_mu);
    LoopAdapterStore& st = g_stores[dev];
    const size_t n_tgt = (size_t) LoopTarget::kCount;
    const size_t total_slots = (size_t) g_pub.n_layers * n_tgt;
    if (st.merged_mask.size() < total_slots) st.merged_mask.resize(total_slots, 0u);
    st.merged_mask[(size_t) layer * n_tgt + (size_t) ti] = 2u;
    if (dev_ptr != nullptr) {
        if (std::find(st.merged_ptrs.begin(), st.merged_ptrs.end(), dev_ptr) == st.merged_ptrs.end()) {
            st.merged_ptrs.push_back(dev_ptr);
        }
        if (std::find(st.premerged_ptrs.begin(), st.premerged_ptrs.end(), dev_ptr) == st.premerged_ptrs.end()) {
            st.premerged_ptrs.push_back(dev_ptr);
        }
    }
}

void loop_lora_clear_premerged_device(int dev) {
    if (dev < 0 || dev >= kMaxDevices) return;
    std::lock_guard<std::mutex> lk(g_premerged_mu);
    LoopAdapterStore& st = g_stores[dev];
    bool any_cleared = false;
    for (uint8_t& flag : st.merged_mask) {
        if (flag == 2u) {
            flag = 0u;
            any_cleared = true;
        }
    }
    if (!st.premerged_ptrs.empty()) {
        for (const void* p : st.premerged_ptrs) {
            st.merged_ptrs.erase(std::remove(st.merged_ptrs.begin(), st.merged_ptrs.end(), p), st.merged_ptrs.end());
        }
        st.premerged_ptrs.clear();
        any_cleared = true;
    }
    if (any_cleared) {
        st.prepared_layers.clear();
    }
}

bool loop_lora_prepare_stage(int64_t layer_lo, int64_t layer_hi,
                             const LoraWeightTargetDesc* targets, size_t n_targets,
                             std::string& err) {
    if (!g_pub.has_single_pass_lora()) return true;
    const bool do_merge = loop_lora_static_merge_q8_enabled();
    const bool do_bf16 = loop_lora_fast_bf16_enabled();
    if (!do_merge && !do_bf16) return true;
    if (!g_host_bundle_loaded) return true;

    const int dev = current_dev();
    LoopAdapterStore& st = g_stores[dev];
    const int64_t lo = std::max<int64_t>(0, layer_lo);
    const int64_t hi = std::min<int64_t>(g_pub.n_layers, layer_hi);
    if (lo >= hi) return true;

    const size_t n_tgt = (size_t) LoopTarget::kCount;
    const size_t total_slots = (size_t) g_pub.n_layers * n_tgt;

    struct MergeItem {
        size_t idx = 0;
        const peft_lora::PeftLoraMatrix* m = nullptr;
        LoraWeightTargetDesc td{};
        bool is_bf16_only = false;
        int8_t* pk_qs_mut = nullptr;
        __half* pk_d_mut = nullptr;
    };
    std::vector<MergeItem> merge_items;

    int newly_merged_q8 = 0;
    int newly_merged_bf16 = 0;
    int dual_packed = 0;
    int skipped_packed = 0;
    {
        std::lock_guard<std::mutex> lk(g_premerged_mu);
        bool all_prepared = st.ready && st.prepared_layers.size() >= (size_t) hi;
        if (all_prepared) {
            for (int64_t l = lo; l < hi; ++l) {
                if (st.prepared_layers[(size_t) l] == 0u) {
                    all_prepared = false;
                    break;
                }
            }
        }
        if (all_prepared) {
            return true;  // idempotent across multiple Verifier::init() on already-prepared stage layers
        }

        if (st.merged_mask.size() < total_slots) st.merged_mask.resize(total_slots, 0u);

        if (do_merge && targets != nullptr && n_targets > 0) {
            std::vector<const peft_lora::PeftLoraMatrix*> bmap(total_slots, nullptr);
            for (const auto& m : g_host_lora_bundle.matrices) {
                if (m.layer >= lo && m.layer < hi) {
                    const size_t idx = (size_t) m.layer * n_tgt + (size_t) m.target;
                    if (idx < bmap.size()) bmap[idx] = &m;
                }
            }

            std::vector<const void*> batch_ptrs;
            std::vector<uint8_t> batch_idx_seen(total_slots, 0u);
            auto ptr_already_seen = [&](const void* p) -> bool {
                if (p == nullptr) return false;
                for (const void* s : st.merged_ptrs) if (s == p) return true;
                for (const void* s : batch_ptrs) if (s == p) return true;
                return false;
            };

            for (size_t i = 0; i < n_targets; ++i) {
                const LoraWeightTargetDesc& td = targets[i];
                if (td.layer < lo || td.layer >= hi) continue;
                const bool is_bf16_only = (td.native_q8_data == nullptr && td.bf16_mut_data != nullptr);
                if (!is_bf16_only && td.native_q8_data == nullptr) continue;
                if (td.in_dim <= 0 || td.out_dim <= 0) continue;
                if (!is_bf16_only && (td.in_dim & 31) != 0) continue;
                const size_t idx = (size_t) td.layer * n_tgt + (size_t) td.target;
                if (idx >= total_slots || bmap[idx] == nullptr) continue;
                if (st.merged_mask[idx] != 0 || batch_idx_seen[idx] != 0) continue;

                const void* key_ptr = is_bf16_only ? td.bf16_mut_data : td.native_q8_data;
                if (ptr_already_seen(key_ptr)) continue;
                if (!is_bf16_only && td.bf16_mut_data != nullptr && ptr_already_seen(td.bf16_mut_data)) continue;

                const peft_lora::PeftLoraMatrix& m = *bmap[idx];
                if (m.in_dim != td.in_dim || m.out_dim != td.out_dim || m.rank <= 0 || m.rank > kMaxRank) continue;

                int8_t* pk_qs_mut = nullptr;
                __half* pk_d_mut = nullptr;
                if (is_bf16_only) {
                    const uint64_t expected_bf16_bytes = (uint64_t) m.out_dim * (uint64_t) m.in_dim * sizeof(uint16_t);
                    if (td.native_bytes != 0 && td.native_bytes != expected_bf16_bytes) continue;
                } else {
                    const uint64_t expected_q8_bytes = (uint64_t) m.out_dim * ((uint64_t) m.in_dim / 32u) * 34u;
                    if (td.native_bytes != expected_q8_bytes) continue;
                    const int8_t* pk_qs = nullptr;
                    const void* pk_d = nullptr;
                    int pk_in = 0, pk_out = 0;
                    if (native_q8_0_packed_lookup(td.native_q8_data, &pk_qs, &pk_d, &pk_in, &pk_out)) {
                        // Only separate packed copies (STRATA_Q8_PACKED=1) keep intact GGUF blocks for dual-update;
                        // in-place packed matrices (STRATA_Q8_INPLACE=1: pk_qs == native_q8_data) stay online.
                        if ((const void*) pk_qs == td.native_q8_data || pk_qs == nullptr || pk_d == nullptr ||
                            pk_in != td.in_dim || pk_out != td.out_dim || ptr_already_seen(pk_qs)) {
                            ++skipped_packed;
                            continue;
                        }
                        pk_qs_mut = const_cast<int8_t*>(pk_qs);
                        pk_d_mut = const_cast<__half*>(static_cast<const __half*>(pk_d));
                    }
                }

                batch_idx_seen[idx] = 1u;
                batch_ptrs.push_back(key_ptr);
                if (!is_bf16_only && td.bf16_mut_data != nullptr) batch_ptrs.push_back(td.bf16_mut_data);
                if (pk_qs_mut != nullptr) batch_ptrs.push_back(pk_qs_mut);
                merge_items.push_back(MergeItem{idx, &m, td, is_bf16_only, pk_qs_mut, pk_d_mut});
            }
        }
    }

    if (!merge_items.empty()) {
        std::vector<strata::core::BootCrcDeviceRange> crc_ranges;
        if (strata::core::boot_weight_crc_enabled()) {
            crc_ranges.reserve(merge_items.size() * 3);
            for (const MergeItem& it : merge_items) {
                if (!it.is_bf16_only) {
                    crc_ranges.push_back(strata::core::BootCrcDeviceRange{it.td.native_q8_data, it.td.native_bytes});
                    if (it.pk_qs_mut != nullptr) {
                        crc_ranges.push_back(strata::core::BootCrcDeviceRange{it.pk_qs_mut, it.td.native_bytes});
                    }
                }
                if (it.td.bf16_mut_data != nullptr) {
                    const uint64_t bf16_bytes = (uint64_t) it.m->out_dim * (uint64_t) it.m->in_dim * sizeof(uint16_t);
                    crc_ranges.push_back(strata::core::BootCrcDeviceRange{it.td.bf16_mut_data, bf16_bytes});
                }
            }
            if (!strata::core::boot_crc_verify_device_ranges(dev, crc_ranges.data(), crc_ranges.size(), err)) {
                return false;
            }
        }

        float* d_a_tmp = nullptr;
        float* d_b_tmp = nullptr;
        size_t a_cap = 0, b_cap = 0;
        auto cleanup_tmps = [&]() {
            if (d_a_tmp) { cudaFree(d_a_tmp); d_a_tmp = nullptr; }
            if (d_b_tmp) { cudaFree(d_b_tmp); d_b_tmp = nullptr; }
        };

        for (const MergeItem& it : merge_items) {
            const peft_lora::PeftLoraMatrix& m = *it.m;
            const LoraWeightTargetDesc& td = it.td;
            const size_t a_bytes = m.a.size() * sizeof(float);
            const size_t b_bytes = m.b_eff.size() * sizeof(float);
            if (a_bytes > a_cap) {
                if (d_a_tmp) cudaFree(d_a_tmp);
                d_a_tmp = nullptr;
                if (cudaMalloc(&d_a_tmp, a_bytes) != cudaSuccess) {
                    cleanup_tmps();
                    err = "loop_lora_prepare_stage: cudaMalloc failed for merge A scratch";
                    return false;
                }
                a_cap = a_bytes;
            }
            if (b_bytes > b_cap) {
                if (d_b_tmp) cudaFree(d_b_tmp);
                d_b_tmp = nullptr;
                if (cudaMalloc(&d_b_tmp, b_bytes) != cudaSuccess) {
                    cleanup_tmps();
                    err = "loop_lora_prepare_stage: cudaMalloc failed for merge B scratch";
                    return false;
                }
                b_cap = b_bytes;
            }
            if (cudaMemcpy(d_a_tmp, m.a.data(), a_bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
                cudaMemcpy(d_b_tmp, m.b_eff.data(), b_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                cleanup_tmps();
                err = "loop_lora_prepare_stage: cudaMemcpy failed for static merge";
                return false;
            }

            if (it.is_bf16_only) {
                lora_static_merge_bf16_kernel<<<(unsigned) m.out_dim, 256, 0, nullptr>>>(
                    static_cast<uint16_t*>(td.bf16_mut_data),
                    d_a_tmp, d_b_tmp, m.in_dim, m.out_dim, m.rank);
            } else {
                lora_static_merge_q8_kernel<<<(unsigned) m.out_dim, 256, 0, nullptr>>>(
                    static_cast<uint8_t*>(td.native_q8_data),
                    it.pk_qs_mut,
                    it.pk_d_mut,
                    static_cast<uint16_t*>(td.bf16_mut_data),
                    static_cast<const uint16_t*>(td.bf16_data),
                    d_a_tmp, d_b_tmp, m.in_dim, m.out_dim, m.rank);
            }
            const cudaError_t ke = cudaGetLastError();
            if (ke != cudaSuccess) {
                cleanup_tmps();
                err = std::string("loop_lora_prepare_stage: merge kernel launch failed: ") + cudaGetErrorString(ke);
                return false;
            }
            {
                std::lock_guard<std::mutex> lk(g_premerged_mu);
                if (st.merged_mask.size() <= it.idx) st.merged_mask.resize(total_slots, 0u);
                st.merged_mask[it.idx] = 1u;
                if (it.is_bf16_only) {
                    st.merged_ptrs.push_back(td.bf16_mut_data);
                } else {
                    st.merged_ptrs.push_back(td.native_q8_data);
                    if (td.bf16_mut_data != nullptr) st.merged_ptrs.push_back(td.bf16_mut_data);
                    if (it.pk_qs_mut != nullptr) {
                        st.merged_ptrs.push_back(it.pk_qs_mut);
                    }
                }
            }
            if (it.is_bf16_only) {
                ++newly_merged_bf16;
            } else {
                if (it.pk_qs_mut != nullptr) ++dual_packed;
                ++newly_merged_q8;
            }
        }
        if (newly_merged_q8 > 0 || newly_merged_bf16 > 0) {
            const cudaError_t se = cudaDeviceSynchronize();
            strata::core::tls_cuda_dev_invalidate();
            if (se != cudaSuccess) {
                cleanup_tmps();
                err = std::string("loop_lora_prepare_stage: merge sync failed: ") + cudaGetErrorString(se);
                return false;
            }
        }
        cleanup_tmps();

        if (!crc_ranges.empty()) {
            if (!strata::core::boot_crc_refresh_device_ranges(dev, crc_ranges.data(), crc_ranges.size(), err)) {
                return false;
            }
        }
    }

    int premerged_q8 = 0;
    int online_hooks_out = 0;
    size_t vram_bytes_out = 0;
    {
        std::lock_guard<std::mutex> lk(g_premerged_mu);
        if (!upload_single_pass_stage(st, dev, g_host_lora_bundle, lo, hi, do_bf16, &st.merged_mask,
                                      /*mark_stage_prepared=*/true, err)) {
            return false;
        }
        for (int64_t l = lo; l < hi; ++l) {
            for (size_t t = 0; t < n_tgt; ++t) {
                const size_t idx = (size_t) l * n_tgt + t;
                if (idx < st.merged_mask.size() && st.merged_mask[idx] == 2u) ++premerged_q8;
            }
        }
        online_hooks_out = st.online_hooks;
        vram_bytes_out = st.vram_bytes;
    }

    std::fprintf(stderr,
                 "strata lora: CUDA%d stage [%lld, %lld): premerged_q8=%d static_merged_q8=%d static_merged_bf16=%d "
                 "(dual_packed=%d skipped_packed=%d) online_hooks=%d (%s, %.2f MiB VRAM)\n",
                 dev, (long long) lo, (long long) hi, premerged_q8, newly_merged_q8, newly_merged_bf16,
                 dual_packed, skipped_packed, online_hooks_out,
                 do_bf16 ? "bf16-fast" : "f32", (double) vram_bytes_out / (1024.0 * 1024.0));
    return true;
}

bool loop_lora_stage_has_online_hooks(int64_t layer_lo, int64_t layer_hi) {
    if (!g_pub.has_single_pass_lora()) return false;
    const int dev = current_dev();
    LoopAdapterStore& st = g_stores[dev];
    if (!st.ready) ensure_single_pass_ready_lazy(st, dev);
    if (!st.ready) return false;
    const size_t n_tgt = (size_t) LoopTarget::kCount;
    const int64_t lo = std::max<int64_t>(0, layer_lo);
    const int64_t hi = std::min<int64_t>(g_pub.n_layers, layer_hi);
    for (int64_t l = lo; l < hi; ++l) {
        for (size_t t = 0; t < n_tgt; ++t) {
            const size_t idx = (size_t) l * n_tgt + t;
            if (idx < st.single_pass_loras.size() && st.single_pass_loras[idx].valid()) return true;
        }
    }
    return false;
}

bool loop_lora_any_online_hooks() {
    if (!g_pub.has_single_pass_lora()) return false;
    bool any_ready = false;
    for (int d = 0; d < kMaxDevices; ++d) {
        if (g_stores[d].ready) {
            any_ready = true;
            if (g_stores[d].online_hooks > 0) return true;
        }
    }
    return !any_ready;
}

void loop_lora_add_bf16(const uint16_t* x_bf16, int x_ld, float* y, int y_ld, int pass, int64_t layer,
                        LoopTarget target, int n_tok, void* stream) {
    const LoopLoraPair* lp = g_pub.lora(pass, layer, target);
    if (!lp || n_tok <= 0) return;
    if (lp->in_dim > x_ld || lp->out_dim > y_ld) return;
    LoopAdapterStore& st = current_store();
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const bool is_sh =
        (target == LoopTarget::kShGate || target == LoopTarget::kShUp || target == LoopTarget::kShDown);
    float* tmp = is_sh ? st.d_sh_lora_tmp : st.d_lora_tmp;
    if (st.fast_bf16 && pass == 0 && g_pub.has_single_pass_lora()) {
        const size_t idx = (size_t) layer * (size_t) LoopTarget::kCount + (size_t) target;
        if (idx >= st.single_pass_bf16.size() || !st.single_pass_bf16[idx].valid() || tmp == nullptr) return;
        const auto& bf = st.single_pass_bf16[idx];
        const int dev = st.device >= 0 ? st.device : current_dev();
        for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
            const int nt = std::min(kChunkTok, n_tok - t0);
            const uint16_t* xp = x_bf16 + (size_t) t0 * (size_t) x_ld;
            float* yp = y + (size_t) t0 * (size_t) y_ld;
            LoraGroupA ga{};
            ga.a0 = bf.a; ga.tmp0 = tmp; ga.rank0 = bf.rank;
            ga.r_total = bf.rank;
            ga.tile_total = (bf.rank + 15) / 16;
            ga.n_hooks = 1;
            launch_lora_a_bf16_group<LoraActKind::kBF16>(xp, x_ld, ga, bf.in_dim, nt, dev, cs);

            LoraGroupB gb{};
            gb.b0 = bf.b_eff; gb.tmp0 = tmp; gb.y0 = yp;
            gb.y_ld0 = y_ld; gb.out0 = bf.out_dim; gb.rank0 = bf.rank;
            gb.block_total = (bf.out_dim + 63) / 64;
            gb.n_hooks = 1;
            launch_lora_b_bf16_group(gb, nt, dev, cs);
        }
        return;
    }
    cublasHandle_t blas = is_sh ? st.sh_blas : st.blas;
    float* f16_tmp = is_sh ? st.d_sh_f16_tmp : st.d_f16_tmp;
    const int f16_cap = is_sh ? st.max_sh_f16_in_dim : st.max_f16_in_dim;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(cs, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone);
    const bool use_blas = !capturing && (n_tok >= kCublasMinTok && blas != nullptr && f16_tmp != nullptr &&
                           lp->in_dim <= f16_cap);
    const float one = 1.0f, zero = 0.0f;
    if (use_blas) cublasSetStream(blas, cs);

    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const uint16_t* xp = x_bf16 + (size_t) t0 * (size_t) x_ld;
        float* yp = y + (size_t) t0 * (size_t) y_ld;
        if (use_blas) {
            const size_t total = (size_t) nt * (size_t) lp->in_dim;
            bf16_to_f32_rows_kernel<<<(unsigned) ((total + 255) / 256), 256, 0, cs>>>(xp, x_ld, f16_tmp,
                                                                                     lp->in_dim, nt);
            cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, lp->rank, nt, lp->in_dim, &one, lp->a, lp->in_dim,
                        f16_tmp, lp->in_dim, &zero, tmp, lp->rank);
            cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, lp->out_dim, nt, lp->rank, &one, lp->b_eff, lp->rank, tmp,
                        lp->rank, &one, yp, y_ld);
        } else {
            lora_proj_a_bf16_kernel<<<dim3((unsigned) lp->rank, (unsigned) nt), 256, 0, cs>>>(xp, x_ld, lp->a, tmp,
                                                                                              lp->in_dim, lp->rank);
            lora_proj_b_add_kernel<<<dim3((unsigned) ((lp->out_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
                tmp, lp->b_eff, yp, y_ld, lp->out_dim, lp->rank);
        }
    }
}

void loop_lora_add_pair(const float* x, int x_ld,
                        float* y0, int y0_ld, float* y1, int y1_ld,
                        int pass, int64_t layer, LoopTarget t0, LoopTarget t1,
                        int n_tok, void* stream) {
    if (n_tok <= 0) return;
    const LoopLoraPair* p0 = g_pub.lora(pass, layer, t0);
    const LoopLoraPair* p1 = g_pub.lora(pass, layer, t1);
    if (!p0 && !p1) return;
    if (!p0) { loop_lora_add(x, x_ld, y1, y1_ld, pass, layer, t1, n_tok, stream); return; }
    if (!p1) { loop_lora_add(x, x_ld, y0, y0_ld, pass, layer, t0, n_tok, stream); return; }

    LoopAdapterStore& st = current_store();
    const bool is_sh0 = (t0 == LoopTarget::kShGate || t0 == LoopTarget::kShUp || t0 == LoopTarget::kShDown);
    const bool is_sh1 = (t1 == LoopTarget::kShGate || t1 == LoopTarget::kShUp || t1 == LoopTarget::kShDown);
    if (!st.fast_bf16 || pass != 0 || !g_pub.has_single_pass_lora() || is_sh0 != is_sh1 ||
        p0->in_dim != p1->in_dim || p0->in_dim > x_ld || p0->out_dim > y0_ld || p1->out_dim > y1_ld) {
        loop_lora_add(x, x_ld, y0, y0_ld, pass, layer, t0, n_tok, stream);
        loop_lora_add(x, x_ld, y1, y1_ld, pass, layer, t1, n_tok, stream);
        return;
    }

    const size_t idx0 = (size_t) layer * (size_t) LoopTarget::kCount + (size_t) t0;
    const size_t idx1 = (size_t) layer * (size_t) LoopTarget::kCount + (size_t) t1;
    if (idx0 >= st.single_pass_bf16.size() || idx1 >= st.single_pass_bf16.size()) return;
    const auto& bf0 = st.single_pass_bf16[idx0];
    const auto& bf1 = st.single_pass_bf16[idx1];
    float* tmp_base = is_sh0 ? st.d_sh_lora_tmp : st.d_lora_tmp;
    if (!bf0.valid() || !bf1.valid() || tmp_base == nullptr) return;

    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const int dev = st.device >= 0 ? st.device : current_dev();
    const size_t slot_floats = (size_t) kChunkTok * (size_t) kMaxRank;
    float* tmp0 = tmp_base;
    float* tmp1 = tmp_base + slot_floats;

    for (int tok0 = 0; tok0 < n_tok; tok0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - tok0);
        const float* xp = x + (size_t) tok0 * (size_t) x_ld;
        float* yp0 = y0 + (size_t) tok0 * (size_t) y0_ld;
        float* yp1 = y1 + (size_t) tok0 * (size_t) y1_ld;

        LoraGroupA ga{};
        ga.a0 = bf0.a; ga.a1 = bf1.a;
        ga.tmp0 = tmp0; ga.tmp1 = tmp1;
        ga.rank0 = bf0.rank; ga.rank1 = bf1.rank;
        ga.r_off1 = bf0.rank; ga.r_total = bf0.rank + bf1.rank;
        ga.tile_off1 = (bf0.rank + 15) / 16;
        ga.tile_total = ga.tile_off1 + (bf1.rank + 15) / 16;
        ga.n_hooks = 2;
        launch_lora_a_bf16_group<LoraActKind::kF32>(xp, x_ld, ga, bf0.in_dim, nt, dev, cs);

        LoraGroupB gb{};
        gb.b0 = bf0.b_eff; gb.b1 = bf1.b_eff;
        gb.tmp0 = tmp0; gb.tmp1 = tmp1;
        gb.y0 = yp0; gb.y1 = yp1;
        gb.y_ld0 = y0_ld; gb.y_ld1 = y1_ld;
        gb.out0 = bf0.out_dim; gb.out1 = bf1.out_dim;
        gb.rank0 = bf0.rank; gb.rank1 = bf1.rank;
        gb.block_off1 = (bf0.out_dim + 63) / 64;
        gb.block_total = gb.block_off1 + (bf1.out_dim + 63) / 64;
        gb.n_hooks = 2;
        launch_lora_b_bf16_group(gb, nt, dev, cs);
    }
}

void loop_lora_add_pair_f16(const uint16_t* x_f16, int x_ld,
                            float* y0, int y0_ld, float* y1, int y1_ld,
                            int pass, int64_t layer, LoopTarget t0, LoopTarget t1,
                            int n_tok, void* stream) {
    if (n_tok <= 0) return;
    const LoopLoraPair* p0 = g_pub.lora(pass, layer, t0);
    const LoopLoraPair* p1 = g_pub.lora(pass, layer, t1);
    if (!p0 && !p1) return;
    if (!p0) { loop_lora_add_f16(x_f16, x_ld, y1, y1_ld, pass, layer, t1, n_tok, stream); return; }
    if (!p1) { loop_lora_add_f16(x_f16, x_ld, y0, y0_ld, pass, layer, t0, n_tok, stream); return; }

    LoopAdapterStore& st = current_store();
    const bool is_sh0 = (t0 == LoopTarget::kShGate || t0 == LoopTarget::kShUp || t0 == LoopTarget::kShDown);
    const bool is_sh1 = (t1 == LoopTarget::kShGate || t1 == LoopTarget::kShUp || t1 == LoopTarget::kShDown);
    if (!st.fast_bf16 || pass != 0 || !g_pub.has_single_pass_lora() || is_sh0 != is_sh1 ||
        p0->in_dim != p1->in_dim || p0->in_dim > x_ld || p0->out_dim > y0_ld || p1->out_dim > y1_ld) {
        loop_lora_add_f16(x_f16, x_ld, y0, y0_ld, pass, layer, t0, n_tok, stream);
        loop_lora_add_f16(x_f16, x_ld, y1, y1_ld, pass, layer, t1, n_tok, stream);
        return;
    }

    const size_t idx0 = (size_t) layer * (size_t) LoopTarget::kCount + (size_t) t0;
    const size_t idx1 = (size_t) layer * (size_t) LoopTarget::kCount + (size_t) t1;
    if (idx0 >= st.single_pass_bf16.size() || idx1 >= st.single_pass_bf16.size()) return;
    const auto& bf0 = st.single_pass_bf16[idx0];
    const auto& bf1 = st.single_pass_bf16[idx1];
    float* tmp_base = is_sh0 ? st.d_sh_lora_tmp : st.d_lora_tmp;
    if (!bf0.valid() || !bf1.valid() || tmp_base == nullptr) return;

    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const int dev = st.device >= 0 ? st.device : current_dev();
    const size_t slot_floats = (size_t) kChunkTok * (size_t) kMaxRank;
    float* tmp0 = tmp_base;
    float* tmp1 = tmp_base + slot_floats;

    for (int tok0 = 0; tok0 < n_tok; tok0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - tok0);
        const uint16_t* xp = x_f16 + (size_t) tok0 * (size_t) x_ld;
        float* yp0 = y0 + (size_t) tok0 * (size_t) y0_ld;
        float* yp1 = y1 + (size_t) tok0 * (size_t) y1_ld;

        LoraGroupA ga{};
        ga.a0 = bf0.a; ga.a1 = bf1.a;
        ga.tmp0 = tmp0; ga.tmp1 = tmp1;
        ga.rank0 = bf0.rank; ga.rank1 = bf1.rank;
        ga.r_off1 = bf0.rank; ga.r_total = bf0.rank + bf1.rank;
        ga.tile_off1 = (bf0.rank + 15) / 16;
        ga.tile_total = ga.tile_off1 + (bf1.rank + 15) / 16;
        ga.n_hooks = 2;
        launch_lora_a_bf16_group<LoraActKind::kF16>(xp, x_ld, ga, bf0.in_dim, nt, dev, cs);

        LoraGroupB gb{};
        gb.b0 = bf0.b_eff; gb.b1 = bf1.b_eff;
        gb.tmp0 = tmp0; gb.tmp1 = tmp1;
        gb.y0 = yp0; gb.y1 = yp1;
        gb.y_ld0 = y0_ld; gb.y_ld1 = y1_ld;
        gb.out0 = bf0.out_dim; gb.out1 = bf1.out_dim;
        gb.rank0 = bf0.rank; gb.rank1 = bf1.rank;
        gb.block_off1 = (bf0.out_dim + 63) / 64;
        gb.block_total = gb.block_off1 + (bf1.out_dim + 63) / 64;
        gb.n_hooks = 2;
        launch_lora_b_bf16_group(gb, nt, dev, cs);
    }
}

bool loop_lora_a_pair_precompute(const float* x, int x_ld, int pass, int64_t layer,
                                 LoopTarget t0, LoopTarget t1, int n_tok, void* stream) {
    if (n_tok <= 0 || n_tok > kChunkTok || pass != 0 || !g_pub.has_single_pass_lora()) return false;
    const LoopLoraPair* p0 = g_pub.lora(pass, layer, t0);
    const LoopLoraPair* p1 = g_pub.lora(pass, layer, t1);
    if (!p0 || !p1 || p0->in_dim != p1->in_dim || p0->in_dim > x_ld) return false;
    LoopAdapterStore& st = current_store();
    const bool is_sh0 = (t0 == LoopTarget::kShGate || t0 == LoopTarget::kShUp || t0 == LoopTarget::kShDown);
    const bool is_sh1 = (t1 == LoopTarget::kShGate || t1 == LoopTarget::kShUp || t1 == LoopTarget::kShDown);
    if (!st.fast_bf16 || is_sh0 != is_sh1) return false;

    const size_t idx0 = (size_t) layer * (size_t) LoopTarget::kCount + (size_t) t0;
    const size_t idx1 = (size_t) layer * (size_t) LoopTarget::kCount + (size_t) t1;
    if (idx0 >= st.single_pass_bf16.size() || idx1 >= st.single_pass_bf16.size()) return false;
    const auto& bf0 = st.single_pass_bf16[idx0];
    const auto& bf1 = st.single_pass_bf16[idx1];
    float* tmp_base = is_sh0 ? st.d_sh_lora_tmp : st.d_lora_tmp;
    if (!bf0.valid() || !bf1.valid() || tmp_base == nullptr) return false;

    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const int dev = st.device >= 0 ? st.device : current_dev();
    const size_t slot_floats = (size_t) kChunkTok * (size_t) kMaxRank;

    LoraGroupA ga{};
    ga.a0 = bf0.a; ga.a1 = bf1.a;
    ga.tmp0 = tmp_base;
    ga.tmp1 = tmp_base + slot_floats;
    ga.rank0 = bf0.rank; ga.rank1 = bf1.rank;
    ga.r_off1 = bf0.rank; ga.r_total = bf0.rank + bf1.rank;
    ga.tile_off1 = (bf0.rank + 15) / 16;
    ga.tile_total = ga.tile_off1 + (bf1.rank + 15) / 16;
    ga.n_hooks = 2;
    launch_lora_a_bf16_group<LoraActKind::kF32>(x, x_ld, ga, bf0.in_dim, n_tok, dev, cs);
    return true;
}

void loop_lora_b_from_tmp(float* y, int y_ld, int pass, int64_t layer,
                          LoopTarget target, int slot, int n_tok, void* stream) {
    if (n_tok <= 0 || n_tok > kChunkTok || slot < 0 || slot > 1 || pass != 0 || !g_pub.has_single_pass_lora()) return;
    LoopAdapterStore& st = current_store();
    if (!st.fast_bf16) return;
    const size_t idx = (size_t) layer * (size_t) LoopTarget::kCount + (size_t) target;
    if (idx >= st.single_pass_bf16.size() || !st.single_pass_bf16[idx].valid()) return;
    const auto& bf = st.single_pass_bf16[idx];
    if (bf.out_dim > y_ld) return;
    const bool is_sh = (target == LoopTarget::kShGate || target == LoopTarget::kShUp || target == LoopTarget::kShDown);
    float* tmp_base = is_sh ? st.d_sh_lora_tmp : st.d_lora_tmp;
    if (tmp_base == nullptr) return;

    const size_t slot_floats = (size_t) kChunkTok * (size_t) kMaxRank;
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const int dev = st.device >= 0 ? st.device : current_dev();

    LoraGroupB gb{};
    gb.b0 = bf.b_eff;
    gb.tmp0 = tmp_base + (size_t) slot * slot_floats;
    gb.y0 = y;
    gb.y_ld0 = y_ld;
    gb.out0 = bf.out_dim;
    gb.rank0 = bf.rank;
    gb.block_total = (bf.out_dim + 63) / 64;
    gb.n_hooks = 1;
    launch_lora_b_bf16_group(gb, n_tok, dev, cs);
}

void loop_lora_add_bf16_out(const float* x, int x_ld, uint16_t* y_bf16, int y_ld, int pass, int64_t layer,
                            LoopTarget target, int n_tok, void* stream) {
    const LoopLoraPair* lp = g_pub.lora(pass, layer, target);
    if (!lp || n_tok <= 0) return;
    if (lp->in_dim > x_ld || lp->out_dim > y_ld) return;
    LoopAdapterStore& st = current_store();
    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const bool is_sh =
        (target == LoopTarget::kShGate || target == LoopTarget::kShUp || target == LoopTarget::kShDown);
    float* tmp = is_sh ? st.d_sh_lora_tmp : st.d_lora_tmp;
    if (st.fast_bf16 && pass == 0 && g_pub.has_single_pass_lora()) {
        const size_t idx = (size_t) layer * (size_t) LoopTarget::kCount + (size_t) target;
        if (idx >= st.single_pass_bf16.size() || !st.single_pass_bf16[idx].valid() || tmp == nullptr) return;
        const auto& bf = st.single_pass_bf16[idx];
        const int dev = st.device >= 0 ? st.device : current_dev();
        for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
            const int nt = std::min(kChunkTok, n_tok - t0);
            const float* xp = x + (size_t) t0 * (size_t) x_ld;
            uint16_t* yp = y_bf16 + (size_t) t0 * (size_t) y_ld;
            LoraGroupA ga{};
            ga.a0 = bf.a; ga.tmp0 = tmp; ga.rank0 = bf.rank;
            ga.r_total = bf.rank;
            ga.tile_total = (bf.rank + 15) / 16;
            ga.n_hooks = 1;
            launch_lora_a_bf16_group<LoraActKind::kF32>(xp, x_ld, ga, bf.in_dim, nt, dev, cs);

            LoraGroupB gb{};
            gb.b0 = bf.b_eff; gb.tmp0 = tmp; gb.y0 = reinterpret_cast<float*>(yp);
            gb.y_ld0 = y_ld; gb.out0 = bf.out_dim; gb.rank0 = bf.rank;
            gb.block_total = (bf.out_dim + 63) / 64;
            gb.n_hooks = 1;
            launch_lora_b_bf16_group<true>(gb, nt, dev, cs);
        }
        return;
    }
    cublasHandle_t blas = is_sh ? st.sh_blas : st.blas;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(cs, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone);
    const bool use_blas = !capturing && (n_tok >= kCublasMinTok && blas != nullptr);
    const float one = 1.0f, zero = 0.0f;
    if (use_blas) cublasSetStream(blas, cs);
    for (int t0 = 0; t0 < n_tok; t0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - t0);
        const float* xp = x + (size_t) t0 * (size_t) x_ld;
        uint16_t* yp = y_bf16 + (size_t) t0 * (size_t) y_ld;
        if (use_blas) {
            cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, lp->rank, nt, lp->in_dim, &one, lp->a, lp->in_dim, xp, x_ld,
                        &zero, tmp, lp->rank);
        } else {
            lora_proj_a_f32_kernel<<<dim3((unsigned) lp->rank, (unsigned) nt), 256, 0, cs>>>(xp, x_ld, lp->a, tmp,
                                                                                             lp->in_dim, lp->rank);
        }
        lora_proj_b_add_bf16out_kernel<<<dim3((unsigned) ((lp->out_dim + 255) / 256), (unsigned) nt), 256, 0, cs>>>(
            tmp, lp->b_eff, yp, y_ld, lp->out_dim, lp->rank);
    }
}

void loop_lora_add_pair_bf16_out(const float* x, int x_ld,
                                 uint16_t* y0_bf16, int y0_ld, uint16_t* y1_bf16, int y1_ld,
                                 int pass, int64_t layer, LoopTarget t0, LoopTarget t1,
                                 int n_tok, void* stream) {
    if (n_tok <= 0) return;
    const LoopLoraPair* p0 = g_pub.lora(pass, layer, t0);
    const LoopLoraPair* p1 = g_pub.lora(pass, layer, t1);
    if (!p0 && !p1) return;
    if (!p0) { loop_lora_add_bf16_out(x, x_ld, y1_bf16, y1_ld, pass, layer, t1, n_tok, stream); return; }
    if (!p1) { loop_lora_add_bf16_out(x, x_ld, y0_bf16, y0_ld, pass, layer, t0, n_tok, stream); return; }

    LoopAdapterStore& st = current_store();
    const bool is_sh0 = (t0 == LoopTarget::kShGate || t0 == LoopTarget::kShUp || t0 == LoopTarget::kShDown);
    const bool is_sh1 = (t1 == LoopTarget::kShGate || t1 == LoopTarget::kShUp || t1 == LoopTarget::kShDown);
    if (!st.fast_bf16 || pass != 0 || !g_pub.has_single_pass_lora() || is_sh0 != is_sh1 ||
        p0->in_dim != p1->in_dim || p0->in_dim > x_ld || p0->out_dim > y0_ld || p1->out_dim > y1_ld) {
        loop_lora_add_bf16_out(x, x_ld, y0_bf16, y0_ld, pass, layer, t0, n_tok, stream);
        loop_lora_add_bf16_out(x, x_ld, y1_bf16, y1_ld, pass, layer, t1, n_tok, stream);
        return;
    }

    const size_t idx0 = (size_t) layer * (size_t) LoopTarget::kCount + (size_t) t0;
    const size_t idx1 = (size_t) layer * (size_t) LoopTarget::kCount + (size_t) t1;
    if (idx0 >= st.single_pass_bf16.size() || idx1 >= st.single_pass_bf16.size()) return;
    const auto& bf0 = st.single_pass_bf16[idx0];
    const auto& bf1 = st.single_pass_bf16[idx1];
    float* tmp_base = is_sh0 ? st.d_sh_lora_tmp : st.d_lora_tmp;
    if (!bf0.valid() || !bf1.valid() || tmp_base == nullptr) return;

    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    const int dev = st.device >= 0 ? st.device : current_dev();
    const size_t slot_floats = (size_t) kChunkTok * (size_t) kMaxRank;
    float* tmp0 = tmp_base;
    float* tmp1 = tmp_base + slot_floats;

    for (int tok0 = 0; tok0 < n_tok; tok0 += kChunkTok) {
        const int nt = std::min(kChunkTok, n_tok - tok0);
        const float* xp = x + (size_t) tok0 * (size_t) x_ld;
        uint16_t* yp0 = y0_bf16 + (size_t) tok0 * (size_t) y0_ld;
        uint16_t* yp1 = y1_bf16 + (size_t) tok0 * (size_t) y1_ld;

        LoraGroupA ga{};
        ga.a0 = bf0.a; ga.a1 = bf1.a;
        ga.tmp0 = tmp0; ga.tmp1 = tmp1;
        ga.rank0 = bf0.rank; ga.rank1 = bf1.rank;
        ga.r_off1 = bf0.rank; ga.r_total = bf0.rank + bf1.rank;
        ga.tile_off1 = (bf0.rank + 15) / 16;
        ga.tile_total = ga.tile_off1 + (bf1.rank + 15) / 16;
        ga.n_hooks = 2;
        launch_lora_a_bf16_group<LoraActKind::kF32>(xp, x_ld, ga, bf0.in_dim, nt, dev, cs);

        LoraGroupB gb{};
        gb.b0 = bf0.b_eff; gb.b1 = bf1.b_eff;
        gb.tmp0 = tmp0; gb.tmp1 = tmp1;
        gb.y0 = reinterpret_cast<float*>(yp0); gb.y1 = reinterpret_cast<float*>(yp1);
        gb.y_ld0 = y0_ld; gb.y_ld1 = y1_ld;
        gb.out0 = bf0.out_dim; gb.out1 = bf1.out_dim;
        gb.rank0 = bf0.rank; gb.rank1 = bf1.rank;
        gb.block_off1 = (bf0.out_dim + 63) / 64;
        gb.block_total = gb.block_off1 + (bf1.out_dim + 63) / 64;
        gb.n_hooks = 2;
        launch_lora_b_bf16_group<true>(gb, nt, dev, cs);
    }
}
#endif

}  // namespace strata::kernels
