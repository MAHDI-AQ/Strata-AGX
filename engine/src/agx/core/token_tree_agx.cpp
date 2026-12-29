// src/agx/core/token_tree_agx.cpp - Runtime Verifier Sidecar Driver for Exact KL = 0.000000
// Multi-Branch & Dual-Source Token-Tree Rejection Sampling (`STRATA_TOKEN_TREE=1`, default=0).

#include "strata/agx/token_tree.hpp"
#include "strata/core/on_device.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <mutex>

namespace strata::agx {

namespace {

struct ThreadTreeSpec {
    bool active = false;
    int T = 0;
    std::array<TokenTreeNodeDesc, kTokenTreeMaxW> nodes{};
};

thread_local ThreadTreeSpec g_tls_tree_spec{};

struct DeviceTreeSamplerScratch {
    int device = -1;
    TokenTreeNodeDesc* d_nodes = nullptr;
    void* d_scratch = nullptr;
    size_t scratch_bytes = 0;

    void release() noexcept {
        if (device >= 0) {
            int cur_dev = -1;
            if (cudaGetDevice(&cur_dev) == cudaSuccess) {
                if (cudaSetDevice(device) == cudaSuccess) {
                    if (d_nodes != nullptr) { (void) cudaFree(d_nodes); d_nodes = nullptr; }
                    if (d_scratch != nullptr) { (void) cudaFree(d_scratch); d_scratch = nullptr; }
                    if (cur_dev >= 0 && cur_dev != device) (void) cudaSetDevice(cur_dev);
                }
            }
            (void) cudaGetLastError();
        }
        d_nodes = nullptr;
        d_scratch = nullptr;
        scratch_bytes = 0;
        device = -1;
    }

    ~DeviceTreeSamplerScratch() { release(); }
};

std::mutex g_scratch_mu;
std::array<DeviceTreeSamplerScratch, 16> g_dev_scratch{};

DeviceTreeSamplerScratch* get_device_scratch(int dev, size_t need_bytes) noexcept {
    if (dev < 0 || dev >= static_cast<int>(g_dev_scratch.size())) return nullptr;
    std::lock_guard<std::mutex> lk(g_scratch_mu);
    auto& slot = g_dev_scratch[static_cast<size_t>(dev)];
    const strata::core::OnDevice on_d(dev);
    if (slot.d_nodes == nullptr) {
        if (cudaMalloc(reinterpret_cast<void**>(&slot.d_nodes),
                       static_cast<size_t>(kTokenTreeMaxW) * sizeof(TokenTreeNodeDesc)) != cudaSuccess) {
            (void) cudaGetLastError();
            return nullptr;
        }
        slot.device = dev;
    }
    if (need_bytes > slot.scratch_bytes) {
        if (slot.d_scratch != nullptr) {
            (void) cudaDeviceSynchronize();
            (void) cudaFree(slot.d_scratch);
            slot.d_scratch = nullptr;
            slot.scratch_bytes = 0;
        }
        if (cudaMalloc(&slot.d_scratch, need_bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            return nullptr;
        }
        slot.scratch_bytes = need_bytes;
        slot.device = dev;
    }
    return &slot;
}

}  // namespace

void verifier_set_token_tree_spec_agx(const TokenTreeNodeDesc* nodes, int T) noexcept {
    if (nodes == nullptr || T < 1 || T > kTokenTreeMaxW) {
        g_tls_tree_spec.active = false;
        g_tls_tree_spec.T = 0;
        return;
    }
    g_tls_tree_spec.T = T;
    for (int i = 0; i < T; ++i) g_tls_tree_spec.nodes[static_cast<size_t>(i)] = nodes[i];
    g_tls_tree_spec.active = true;
}

void verifier_clear_token_tree_spec_agx() noexcept {
    g_tls_tree_spec.active = false;
    g_tls_tree_spec.T = 0;
}

bool verifier_try_sample_token_tree_agx(const ExtPtr<VerifierExt>& /*ext*/,
                                        const float* d_head_logits, int T, int n_vocab,
                                        const int32_t* d_hist, int hist_len,
                                        const strata::kernels::SamplerParams& sp,
                                        const strata::spec::TreePlan16& tree,
                                        int32_t* m_out, void* stream) noexcept {
    if (!token_tree_enabled_agx() || d_head_logits == nullptr || m_out == nullptr ||
        T < 2 || T > kTokenTreeMaxW || n_vocab <= 0) {
        return false;
    }
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
        (void) cudaGetLastError();
        return false;
    }
    const size_t need = cuda::token_tree_sample_scratch_bytes_agx(T, n_vocab);
    if (need == 0u) return false;
    DeviceTreeSamplerScratch* sc = get_device_scratch(dev, need);
    if (sc == nullptr || sc->d_nodes == nullptr || sc->d_scratch == nullptr) return false;

    std::array<TokenTreeNodeDesc, kTokenTreeMaxW> host_nodes{};
    if (g_tls_tree_spec.active && g_tls_tree_spec.T == T) {
        host_nodes = g_tls_tree_spec.nodes;
        g_tls_tree_spec.active = false;
    } else {
        const TokenTreeRejectMode mode =
            (sp.greedy || strata::kernels::sampler_temperature_greedy(sp.temperature))
                ? TokenTreeRejectMode::Greedy
                : TokenTreeRejectMode::TargetOnly;
        build_token_tree_node_descs(tree, T, mode, nullptr, host_nodes.data());
    }

    cudaStream_t cs = static_cast<cudaStream_t>(stream);
    if (cudaMemcpyAsync(sc->d_nodes, host_nodes.data(),
                        static_cast<size_t>(T) * sizeof(TokenTreeNodeDesc),
                        cudaMemcpyHostToDevice, cs) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return cuda::token_tree_sample_logits_agx(
        d_head_logits, T, n_vocab, d_hist, hist_len, sp,
        sc->d_nodes, sc->d_scratch, sc->scratch_bytes,
        m_out, nullptr, stream);
}

}  // namespace strata::agx
