// src/agx/cuda/batch_meta_kernels_agx.cu - CUDA-Graph Batch Metadata & GDN Ping-Pong Commit Sidecar.
//
// Graph-capturable GDN ping-pong parity flip + QSA slot-table scatter kernels.
// Self-contained -rdc=false CUDA TU compiled into strata_kernels (0 B ptxas reg-spills on sm_86 & sm_89).

#include <cuda_runtime.h>

#include <cstdint>

namespace strata::agx::cuda {
namespace {

// 1-CTA graph-capturable parity-flip kernel for GDN ping-pong recurrence:
// Updates per-layer active buffer parity bit across all GDN layers on this stage when n_acc == 1.
__global__ void __launch_bounds__(256, 4)
gdn_pingpong_commit_parity_agx_kernel(uint8_t* __restrict__ parity_bits,
                                      const int32_t* __restrict__ n_acc_dev,
                                      int n_layers) {
    const int l = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (l >= n_layers) return;
    if (n_acc_dev != nullptr && n_acc_dev[0] == 1) {
        parity_bits[l] ^= 1u;
    }
}

constexpr int32_t kQsaSlotTableMaxPos = 1 << 20;

// Graph-capturable slot table indirect scatter for QSA slot resolution.
__global__ void __launch_bounds__(256, 4)
qsa_slot_table_update_agx_kernel(int32_t* __restrict__ slot_table,
                                 const int32_t* __restrict__ logical_pos,
                                 const int32_t* __restrict__ physical_slot,
                                 int count,
                                 int max_slots) {
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int32_t lp = logical_pos[i];
    if (lp >= 0 && lp < max_slots) slot_table[lp] = physical_slot[i];
}

}  // namespace

bool gdn_pingpong_commit_parity_agx(uint8_t* parity_bits, const int32_t* n_acc_dev,
                                    int n_layers, void* stream) noexcept {
    if (parity_bits == nullptr || n_layers <= 0) return false;
    if (n_acc_dev != nullptr && (reinterpret_cast<uintptr_t>(n_acc_dev) & 3u) != 0u) return false;
    const unsigned blocks = static_cast<unsigned>((n_layers + 255) / 256);
    gdn_pingpong_commit_parity_agx_kernel<<<blocks, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        parity_bits, n_acc_dev, n_layers);
    return cudaGetLastError() == cudaSuccess;
}

bool qsa_slot_table_update_agx(int32_t* slot_table, const int32_t* logical_pos,
                               const int32_t* physical_slot, int count, void* stream) noexcept {
    if (slot_table == nullptr || logical_pos == nullptr || physical_slot == nullptr ||
        count <= 0 || count > kQsaSlotTableMaxPos) {
        return false;
    }
    if (((reinterpret_cast<uintptr_t>(slot_table) |
          reinterpret_cast<uintptr_t>(logical_pos) |
          reinterpret_cast<uintptr_t>(physical_slot)) & 3u) != 0u) {
        return false;
    }
    const unsigned blocks = static_cast<unsigned>((count + 255) / 256);
    qsa_slot_table_update_agx_kernel<<<blocks, 256u, 0, static_cast<cudaStream_t>(stream)>>>(
        slot_table, logical_pos, physical_slot, count, kQsaSlotTableMaxPos);
    return cudaGetLastError() == cudaSuccess;
}

}  // namespace strata::agx::cuda
