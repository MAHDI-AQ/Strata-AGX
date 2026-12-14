// Phase 1A CUDA PinnedBounceRing + SegPool V2 MADV_NOHUGEPAGE + WAR Fence + Graph-Capture Guard Test
// Run with CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 (and under compute-sanitizer --tool memcheck).
#include "strata/core/conversation_segment_pool.hpp"
#include "strata/core/pinned_bounce_ring.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace strata::core;

namespace {

int g_checks = 0;
void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL [%d]: %s\n", g_checks, msg);
        std::exit(1);
    }
}

__global__ void fill_pattern_kernel(uint32_t* dst, size_t n, uint32_t seed) {
    const size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = seed ^ static_cast<uint32_t>(idx * 2654435761u);
}

}  // namespace

int main() {
    int count = 0;
    check(cudaGetDeviceCount(&count) == cudaSuccess && count >= 1, "CUDA device visible");
    check(cudaSetDevice(0) == cudaSuccess, "cudaSetDevice(0) on CUDA_VISIBLE_DEVICES=2");

    // 1. Reserve SegPool V2 (MADV_NOHUGEPAGE, NO_MLOCK, unpinned)
    LinuxSegmentPoolOs os_v2(true);
    SegmentPool segpool(os_v2, size_t(32) << 20);
    check(segpool.active(), "SegPool V2 active");

    // 2. Configure PinnedBounceRing with chipset pacing enabled for dev 0 so multi-slice <= 8 MiB path is tested!
    PinnedBounceRingConfig cfg;
    cfg.slab_count = 4;
    cfg.slab_bytes = size_t(16) << 20;           // 16 MiB slabs (64 MiB total for fast sanitizer test)
    cfg.chipset_slice_bytes = size_t(4) << 20;   // 4 MiB slices -> forces 5 slices for 20 MiB payload
    cfg.chipset_pair_dev_a = 0;
    cfg.chipset_pair_dev_b = 3;
    PinnedBounceRing ring(cfg);

    constexpr size_t kBytes = size_t(20) << 20;  // 20 MiB > slab_bytes & > chipset_slice_bytes
    constexpr size_t kElems = kBytes / sizeof(uint32_t);

    uint32_t* d_src = nullptr;
    uint32_t* d_dst = nullptr;
    check(cudaMalloc(&d_src, kBytes) == cudaSuccess, "cudaMalloc d_src");
    check(cudaMalloc(&d_dst, kBytes) == cudaSuccess, "cudaMalloc d_dst");
    check(cudaMemset(d_dst, 0, kBytes) == cudaSuccess, "cudaMemset d_dst");

    cudaStream_t compute_stream = nullptr;
    check(cudaStreamCreateWithFlags(&compute_stream, cudaStreamNonBlocking) == cudaSuccess, "create compute_stream");
    const int threads = 256;
    const int blocks = static_cast<int>((kElems + threads - 1) / threads);
    fill_pattern_kernel<<<blocks, threads, 0, compute_stream>>>(d_src, kElems, 0xCAFEBABEu);
    check(cudaGetLastError() == cudaSuccess, "fill_pattern_kernel launch");

    // Record compute retirement on compute_stream (WAR fence test)
    std::string err;
    check(ring.record_compute_retired(0, 1, 0, compute_stream, err), "record_compute_retired ver");
    check(cudaStreamSynchronize(compute_stream) == cudaSuccess, "sync compute_stream");

    // Allocate unpinned host buffer from SegPool V2 (MADV_NOHUGEPAGE) and pin its extents during DMA!
    void* host_seg = segpool.allocate(kBytes);
    check(host_seg != nullptr, "allocate 20 MiB from SegPool V2");
    {
        SegmentPool::IoExtentPin pin(&segpool, host_seg, kBytes);
        check(pin.active(), "IoExtentPin active during DMA");
        check(ring.d2h_paced(0, host_seg, d_src, kBytes, err), "d2h_paced GPU -> PinnedBounceRing -> SegPool V2");
        check(ring.d2h_bytes() == kBytes, "d2h_bytes accounted");

        // Verify H2D paced back to d_dst with WAR fence on slot 1
        check(ring.h2d_paced(0, 1, d_dst, host_seg, kBytes, err), "h2d_paced SegPool V2 -> PinnedBounceRing -> GPU");
        check(ring.h2d_bytes() == kBytes, "h2d_bytes accounted");
    }

    // Verify 0-byte diff between d_src -> host_seg -> d_dst!
    std::vector<uint32_t> check_buf(kElems, 0);
    check(cudaMemcpy(check_buf.data(), d_dst, kBytes, cudaMemcpyDeviceToHost) == cudaSuccess, "readback d_dst");
    const auto* host_u32 = static_cast<const uint32_t*>(host_seg);
    for (size_t i = 0; i < kElems; i += 1021) {
        const uint32_t expected = 0xCAFEBABEu ^ static_cast<uint32_t>(i * 2654435761u);
        check(host_u32[i] == expected && check_buf[i] == expected, "bit-exact D2H + H2D parity");
    }
    check(std::memcmp(host_seg, check_buf.data(), kBytes) == 0, "full 20 MiB memcmp == 0");

    // 3. Verify strict CUDA graph-capture guard refuses DMA during active capture!
    cudaStream_t cap_stream = nullptr;
    check(cudaStreamCreateWithFlags(&cap_stream, cudaStreamNonBlocking) == cudaSuccess, "create cap_stream");
    check(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeRelaxed) == cudaSuccess, "begin graph capture");
    std::string cap_err;
    const bool allowed_during_capture = PinnedBounceRing::assert_not_capturing(cap_stream, cap_err);
    cudaGraph_t graph = nullptr;
    check(cudaStreamEndCapture(cap_stream, &graph) == cudaSuccess, "end graph capture");
    if (graph) (void) cudaGraphDestroy(graph);
    (void) cudaStreamDestroy(cap_stream);
    check(!allowed_during_capture, "assert_not_capturing strictly refuses active graph capture");

    check(segpool.deallocate(host_seg, kBytes), "deallocate SegPool V2 buffer");
    check(segpool.shrink(kBytes) >= kBytes, "shrink SegPool V2 post-DMA");
    (void) cudaStreamDestroy(compute_stream);
    (void) cudaFree(d_src);
    (void) cudaFree(d_dst);
    ring.shutdown();

    std::printf("PASS: cache_p1a_bounce_ring_cuda_test (%d checks, 20 MiB bit-exact roundtrip)\n", g_checks);
    return 0;
}
