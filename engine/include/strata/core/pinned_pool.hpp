#pragma once
#ifdef STRATA_Q4_OPT

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <unordered_map>
#include <vector>

#include <cuda_runtime.h>

namespace strata::core {

/// Boot-allocated mapped+portable pinned host slab pool for STRATA_QWEN4_BATCH_GROUP_GRAPHS=1.
/// Eliminates mid-run cudaHostAlloc() context-lock stalls and implicit cudaFreeHost() syncs
/// for small per-slot/MTP/verifier control descriptors.
class PinnedPool {
public:
    static PinnedPool& global();

    /// Pre-allocate a single pinned mapped+portable slab at boot (idempotent if already sized).
    bool prewarm(size_t bytes = 8u << 20);

    /// Sub-allocate `bytes` (256-byte aligned, zeroed). Returns cudaSuccess on success.
    /// If `dev_out` is non-null, writes the mapped device pointer without calling cudaHostGetDevicePointer.
    cudaError_t alloc(void** host_out, size_t bytes, unsigned int flags, void** dev_out = nullptr);

    /// Return `ptr` to the pool if pool-owned (no cudaFreeHost), otherwise calls cudaFreeHost(ptr).
    /// Returns true if `ptr` belonged to the pool.
    bool free_or_cuda_free(void* ptr);

    bool owns(const void* ptr) const;

    uint64_t pool_hits() const;
    uint64_t overflow_allocs() const;
    size_t slab_bytes() const;
    size_t used_bytes() const;

    /// Test-only helper: release all slabs back to CUDA (only safe when all callers have stopped).
    void reset_for_test();

private:
    struct Slab {
        uint8_t* host_base = nullptr;
        uint8_t* dev_base = nullptr;
        size_t cap = 0;
        size_t used = 0;
    };
    struct Block {
        uint8_t* host = nullptr;
        uint8_t* dev = nullptr;
        size_t size = 0;
    };

    bool add_slab_locked(size_t bytes, unsigned int flags);

    mutable std::mutex mu_;
    std::vector<Slab> slabs_;
    std::vector<Block> free_list_;
    std::unordered_map<void*, Block> live_;
    uint64_t pool_hits_ = 0;
    uint64_t overflow_allocs_ = 0;
    bool prewarmed_ = false;
};

}  // namespace strata::core

#endif  // STRATA_Q4_OPT
