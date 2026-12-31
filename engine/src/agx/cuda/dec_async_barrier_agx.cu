// src/agx/cuda/dec_async_barrier_agx.cu - Zero-reg-spill fused deferred-commit row snapshot & mapped completion sentinel.
//
// Strictly standalone -rdc=false CUDA sidecar TU compiled for sm_86;sm_89.
// All kernel arguments are passed as scalars (zero dynamic local arrays, zero pointer escapes) to
// guarantee STACK=0, LOCAL=0, SHARED=0 across sm_86 and sm_89 (REG=8 sentinel, REG=48 fused copy, 4 CTAs/SM).

#include "strata/agx/dec_async_barrier.hpp"

#include <cuda_runtime.h>

#include <cstdint>

namespace strata::agx::cuda {
namespace {

__global__ void __launch_bounds__(256, 4)
dc_save_rows_fused_agx_kernel(
    float* __restrict__ dc_qkv,
    const float* __restrict__ qkv_l_base,
    float* __restrict__ dc_h,
    const float* __restrict__ h_l_base,
    float* __restrict__ dc_gate,
    const float* __restrict__ gate_l_base,
    float* __restrict__ dc_beta,
    const float* __restrict__ beta_l_base,
    float* __restrict__ dc_idx,
    const float* __restrict__ idx_l_base,
    float* __restrict__ dc_hist,
    const float* __restrict__ hist_snap,
    int32_t n_gdn,
    int32_t n_qsa,
    int32_t dc_rows,
    int32_t max_t,
    int32_t hbase,
    int32_t S,
    int32_t C,
    int32_t HV,
    int32_t ID,
    int32_t HS,
    int32_t has_ple) {
    const int32_t seg = static_cast<int32_t>(blockIdx.y);
    float* dst = nullptr;
    const float* src = nullptr;
    int64_t count = 0;

    if (seg < n_gdn) {
        const int64_t lg = static_cast<int64_t>(seg);
        dst   = dc_qkv     + (lg * dc_rows + hbase) * static_cast<int64_t>(C);
        src   = qkv_l_base + (lg * max_t)           * static_cast<int64_t>(C);
        count = static_cast<int64_t>(S) * static_cast<int64_t>(C);
    } else if (seg < 2 * n_gdn) {
        const int64_t lg = static_cast<int64_t>(seg - n_gdn);
        dst   = dc_h     + (lg * dc_rows + hbase) * static_cast<int64_t>(C);
        src   = h_l_base + (lg * max_t)           * static_cast<int64_t>(C);
        count = static_cast<int64_t>(S) * static_cast<int64_t>(C);
    } else if (seg < 3 * n_gdn) {
        const int64_t lg = static_cast<int64_t>(seg - 2 * n_gdn);
        dst   = dc_gate     + (lg * dc_rows + hbase) * static_cast<int64_t>(HV);
        src   = gate_l_base + (lg * max_t)           * static_cast<int64_t>(HV);
        count = static_cast<int64_t>(S) * static_cast<int64_t>(HV);
    } else if (seg < 4 * n_gdn) {
        const int64_t lg = static_cast<int64_t>(seg - 3 * n_gdn);
        dst   = dc_beta     + (lg * dc_rows + hbase) * static_cast<int64_t>(HV);
        src   = beta_l_base + (lg * max_t)           * static_cast<int64_t>(HV);
        count = static_cast<int64_t>(S) * static_cast<int64_t>(HV);
    } else if (seg < 4 * n_gdn + n_qsa) {
        const int64_t lq = static_cast<int64_t>(seg - 4 * n_gdn);
        dst   = dc_idx     + (lq * dc_rows + hbase) * static_cast<int64_t>(ID);
        src   = idx_l_base + (lq * max_t)           * static_cast<int64_t>(ID);
        count = static_cast<int64_t>(S) * static_cast<int64_t>(ID);
    } else if (has_ple != 0 && seg == 4 * n_gdn + n_qsa) {
        dst   = dc_hist + static_cast<int64_t>(hbase) * static_cast<int64_t>(HS);
        src   = hist_snap;
        count = static_cast<int64_t>(S) * static_cast<int64_t>(HS);
    } else {
        return;
    }

    if (dst == nullptr || src == nullptr || count <= 0) return;

    const int64_t tid = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
                        static_cast<int64_t>(threadIdx.x);
    const int64_t stride = static_cast<int64_t>(gridDim.x) * static_cast<int64_t>(blockDim.x);

    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u);

    if (aligned16) {
        const int64_t n4 = count >> 2;
        float4* __restrict__ d4 = reinterpret_cast<float4*>(dst);
        const float4* __restrict__ s4 = reinterpret_cast<const float4*>(src);
        for (int64_t i = tid; i < n4; i += stride) {
            d4[i] = s4[i];
        }
        const int64_t tail_base = n4 << 2;
        for (int64_t i = tail_base + tid; i < count; i += stride) {
            dst[i] = src[i];
        }
    } else {
        for (int64_t i = tid; i < count; i += stride) {
            dst[i] = src[i];
        }
    }
}

__global__ void __launch_bounds__(32, 1)
dec_done_seq_signal_agx_kernel(uint32_t* __restrict__ m_done_seq, uint32_t target_seq) {
    if (blockIdx.x == 0 && threadIdx.x == 0 && m_done_seq != nullptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile("st.release.sys.global.u32 [%0], %1;"
                     :
                     : "l"(m_done_seq), "r"(target_seq)
                     : "memory");
#else
        __threadfence_system();
        *const_cast<volatile uint32_t*>(m_done_seq) = target_seq;
#endif
    }
}

}  // namespace

bool try_dc_save_rows_fused_agx(const DcSaveFusedArgs& a) noexcept {
    if (a.S <= 0 || a.dc_rows <= 0 || a.max_t <= 0 || a.S > a.max_t ||
        a.hbase < 0 || static_cast<int64_t>(a.hbase) + static_cast<int64_t>(a.S) > static_cast<int64_t>(a.dc_rows) ||
        a.n_gdn < 0 || a.n_qsa < 0) {
        return false;
    }
    const int32_t n_seg = 4 * a.n_gdn + a.n_qsa + (a.has_ple ? 1 : 0);
    if (n_seg <= 0 || n_seg > 65535) return false;
    if (a.n_gdn > 0 && (a.dc_qkv == nullptr || a.qkv_l_base == nullptr ||
                        a.dc_h == nullptr || a.h_l_base == nullptr ||
                        a.dc_gate == nullptr || a.gate_l_base == nullptr ||
                        a.dc_beta == nullptr || a.beta_l_base == nullptr)) {
        return false;
    }
    if (a.n_qsa > 0 && (a.dc_idx == nullptr || a.idx_l_base == nullptr)) {
        return false;
    }
    if (a.has_ple && (a.dc_hist == nullptr || a.hist_snap == nullptr || a.HS <= 0)) {
        return false;
    }

    int64_t max_elems = 0;
    if (a.n_gdn > 0) {
        const int64_t c_elems = static_cast<int64_t>(a.S) * static_cast<int64_t>(a.C);
        const int64_t hv_elems = static_cast<int64_t>(a.S) * static_cast<int64_t>(a.HV);
        if (c_elems > max_elems) max_elems = c_elems;
        if (hv_elems > max_elems) max_elems = hv_elems;
    }
    if (a.n_qsa > 0) {
        const int64_t id_elems = static_cast<int64_t>(a.S) * static_cast<int64_t>(a.ID);
        if (id_elems > max_elems) max_elems = id_elems;
    }
    if (a.has_ple) {
        const int64_t hs_elems = static_cast<int64_t>(a.S) * static_cast<int64_t>(a.HS);
        if (hs_elems > max_elems) max_elems = hs_elems;
    }
    if (max_elems <= 0) return false;

    constexpr int32_t kThreads = 256;
    const int64_t max_vec4 = (max_elems + 3) >> 2;
    int32_t blocks_x = static_cast<int32_t>((max_vec4 + kThreads - 1) / kThreads);
    if (blocks_x < 1) blocks_x = 1;
    if (blocks_x > 64) blocks_x = 64;

    const dim3 grid(static_cast<unsigned>(blocks_x), static_cast<unsigned>(n_seg), 1u);
    const cudaStream_t cs = static_cast<cudaStream_t>(a.stream);
    dc_save_rows_fused_agx_kernel<<<grid, kThreads, 0, cs>>>(
        a.dc_qkv, a.qkv_l_base,
        a.dc_h, a.h_l_base,
        a.dc_gate, a.gate_l_base,
        a.dc_beta, a.beta_l_base,
        a.dc_idx, a.idx_l_base,
        a.dc_hist, a.hist_snap,
        a.n_gdn, a.n_qsa, a.dc_rows, a.max_t, a.hbase, a.S,
        a.C, a.HV, a.ID, a.HS, a.has_ple ? 1 : 0);

    if (cudaPeekAtLastError() != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

bool try_dec_done_seq_signal_agx(uint32_t* m_done_seq, uint32_t target_seq, void* stream) noexcept {
    if (m_done_seq == nullptr) return false;
    const cudaStream_t cs = static_cast<cudaStream_t>(stream);
    dec_done_seq_signal_agx_kernel<<<1, 1, 0, cs>>>(m_done_seq, target_seq);
    if (cudaPeekAtLastError() != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

}  // namespace strata::agx::cuda
