// src/agx/cuda/agx_packed_conveyor_64gc_gpu_test.cu
// Real CUDA GPU parity, isolation & GreenCtx test for packed-conveyor (`STRATA_PF_PACKED_CONVEYOR=1`,
// `STRATA_PP_MICRO_GREEN=1`, and `kv_mode==1` multicast + host mirror reset).
// Safe to run on single GPU (e.g. CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2) and under
// `compute-sanitizer --tool memcheck`.

#include "strata/agx/contig_snapshot_clone.hpp"
#include "strata/agx/green_ctx_pp4_agx.hpp"
#include "strata/agx/prefill_conveyor_pp4_agx.hpp"
#include "strata/kernels/kv_stream.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

#define GPU_CHECK(cond, msg)                                                                       \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                 \
            ++g_fail;                                                                              \
        }                                                                                          \
    } while (0)

constexpr uint32_t kCanaryMagic = 0xDEADC0DEu;

// Batched row-independent dense transform at M = T_tot across packed multi-agent slices.
__global__ void batched_dense_proj_kernel(const float* __restrict__ in_packed,
                                          float* __restrict__ out_packed,
                                          int T_tot, int D) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = T_tot * D;
    if (idx >= total) return;
    const int col = idx % D;
    const float v = in_packed[idx];
    out_packed[idx] = fmaf(v, 1.0f + 0.00390625f * static_cast<float>(col & 15), 0.125f);
}

// Per-slice stateful recurrent update targeting strictly one isolated agent state buffer
// surrounded by front/back poison canaries.
__global__ void slice_recurrent_update_kernel(const float* __restrict__ x_slice,
                                              float* __restrict__ agent_state,
                                              float* __restrict__ y_slice,
                                              int n_tok, int D) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    float s = agent_state[d];
    for (int t = 0; t < n_tok; ++t) {
        s = fmaf(s, 0.875f, x_slice[t * D + d]);
        y_slice[t * D + d] = s;
    }
    agent_state[d] = s;
}

__global__ void simple_noop_capture_kernel(float* dst, float val) {
    if (threadIdx.x == 0 && blockIdx.x == 0) dst[0] = val;
}

void test_gpu_packed_slice_dual_canary_isolation() {
    using namespace strata::agx;
    constexpr int kAgents = 12;
    constexpr int kD = 128;
    constexpr int kCanaryElems = 64;
    const int64_t lens_tbl[6] = {1, 13, 63, 127, 257, 513};  // odd tails.

    std::vector<int64_t> seg_lens(kAgents), seg_pos0(kAgents);
    std::vector<std::vector<float>> h_in(kAgents);
    std::vector<std::vector<float>> h_ref_state(kAgents, std::vector<float>(kD));
    std::vector<std::vector<float>> h_ref_y(kAgents);

    for (int a = 0; a < kAgents; ++a) {
        seg_lens[a] = lens_tbl[a % 6];
        seg_pos0[a] = static_cast<int64_t>(a * 11);
        h_in[a].resize(static_cast<size_t>(seg_lens[a] * kD));
        h_ref_y[a].resize(static_cast<size_t>(seg_lens[a] * kD));
        for (int d = 0; d < kD; ++d) {
            h_ref_state[a][d] = static_cast<float>(a + 1) * 0.5f + static_cast<float>(d) * 0.01f;
        }
        for (int64_t t = 0; t < seg_lens[a]; ++t) {
            for (int d = 0; d < kD; ++d) {
                const float v = static_cast<float>((a + 1) * 7 + (t % 29) - (d % 13)) * 0.03125f;
                h_in[a][static_cast<size_t>(t * kD + d)] = v;
                const float proj = std::fmaf(v, 1.0f + 0.00390625f * static_cast<float>(d & 15), 0.125f);
                h_ref_state[a][d] = std::fmaf(h_ref_state[a][d], 0.875f, proj);
                h_ref_y[a][static_cast<size_t>(t * kD + d)] = h_ref_state[a][d];
            }
        }
    }

    const int64_t pack_cap = 512;
    const auto batches = plan_packed_conveyor_batches_agx(seg_lens, seg_pos0, pack_cap);
    GPU_CHECK(!batches.empty(), "GPU packed batches planned");

    cudaStream_t stream = nullptr;
    GPU_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess, "stream create");

    // Allocate reusable packed buffers ONCE (0 extra allocations per super-batch) + dual-canary per-agent states.
    float *d_in = nullptr, *d_proj = nullptr, *d_y = nullptr;
    GPU_CHECK(cudaMalloc(&d_in, static_cast<size_t>(pack_cap * kD) * sizeof(float)) == cudaSuccess, "d_in alloc");
    GPU_CHECK(cudaMalloc(&d_proj, static_cast<size_t>(pack_cap * kD) * sizeof(float)) == cudaSuccess, "d_proj alloc");
    GPU_CHECK(cudaMalloc(&d_y, static_cast<size_t>(pack_cap * kD) * sizeof(float)) == cudaSuccess, "d_y alloc");

    const size_t agent_stride = static_cast<size_t>(2 * kCanaryElems + kD);
    std::vector<uint32_t> h_states_init(static_cast<size_t>(kAgents) * agent_stride, kCanaryMagic);
    for (int a = 0; a < kAgents; ++a) {
        float* st_ptr = reinterpret_cast<float*>(h_states_init.data() + static_cast<size_t>(a) * agent_stride + kCanaryElems);
        for (int d = 0; d < kD; ++d) {
            st_ptr[d] = static_cast<float>(a + 1) * 0.5f + static_cast<float>(d) * 0.01f;
        }
    }
    uint32_t* d_states_raw = nullptr;
    GPU_CHECK(cudaMalloc(&d_states_raw, h_states_init.size() * sizeof(uint32_t)) == cudaSuccess, "d_states alloc");
    GPU_CHECK(cudaMemcpyAsync(d_states_raw, h_states_init.data(), h_states_init.size() * sizeof(uint32_t),
                              cudaMemcpyHostToDevice, stream) == cudaSuccess,
              "d_states H2D");

    std::vector<float> h_pack_in(static_cast<size_t>(pack_cap * kD));
    std::vector<float> h_pack_y(static_cast<size_t>(pack_cap * kD));
    std::vector<std::vector<float>> h_gpu_y(kAgents);
    for (int a = 0; a < kAgents; ++a) h_gpu_y[a].resize(static_cast<size_t>(seg_lens[a] * kD), -999.0f);

    for (const auto& sb : batches) {
        for (const auto& sl : sb.slices) {
            std::memcpy(h_pack_in.data() + static_cast<size_t>(sl.off * kD),
                        h_in[sl.seg_idx].data() + static_cast<size_t>(sl.seg_c0 * kD),
                        static_cast<size_t>(sl.n * kD) * sizeof(float));
        }
        GPU_CHECK(cudaMemcpyAsync(d_in, h_pack_in.data(), static_cast<size_t>(sb.total_tokens * kD) * sizeof(float),
                                  cudaMemcpyHostToDevice, stream) == cudaSuccess,
                  "packed H2D");
        const int tot_elems = static_cast<int>(sb.total_tokens * kD);
        batched_dense_proj_kernel<<<(tot_elems + 255) / 256, 256, 0, stream>>>(
            d_in, d_proj, static_cast<int>(sb.total_tokens), kD);
        for (const auto& sl : sb.slices) {
            float* agent_st = reinterpret_cast<float*>(
                d_states_raw + sl.seg_idx * agent_stride + kCanaryElems);
            slice_recurrent_update_kernel<<<(kD + 127) / 128, 128, 0, stream>>>(
                d_proj + sl.off * kD, agent_st, d_y + sl.off * kD, static_cast<int>(sl.n), kD);
        }
        GPU_CHECK(cudaMemcpyAsync(h_pack_y.data(), d_y, static_cast<size_t>(sb.total_tokens * kD) * sizeof(float),
                                  cudaMemcpyDeviceToHost, stream) == cudaSuccess,
                  "packed D2H");
        GPU_CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "batch sync");
        for (const auto& sl : sb.slices) {
            std::memcpy(h_gpu_y[sl.seg_idx].data() + static_cast<size_t>(sl.seg_c0 * kD),
                        h_pack_y.data() + static_cast<size_t>(sl.off * kD),
                        static_cast<size_t>(sl.n * kD) * sizeof(float));
        }
    }

    std::vector<uint32_t> h_states_out(h_states_init.size(), 0);
    GPU_CHECK(cudaMemcpy(h_states_out.data(), d_states_raw, h_states_out.size() * sizeof(uint32_t),
                         cudaMemcpyDeviceToHost) == cudaSuccess,
              "states D2H");

    int canary_corrupt = 0;
    int ulp_mismatch = 0;
    for (int a = 0; a < kAgents; ++a) {
        const uint32_t* base = h_states_out.data() + static_cast<size_t>(a) * agent_stride;
        for (int c = 0; c < kCanaryElems; ++c) {
            if (base[c] != kCanaryMagic) ++canary_corrupt;
            if (base[kCanaryElems + kD + c] != kCanaryMagic) ++canary_corrupt;
        }
        const float* st_out = reinterpret_cast<const float*>(base + kCanaryElems);
        for (int d = 0; d < kD; ++d) {
            if (std::fabs(st_out[d] - h_ref_state[a][d]) > 1e-5f) ++ulp_mismatch;
        }
        for (size_t i = 0; i < h_ref_y[a].size(); ++i) {
            if (std::fabs(h_gpu_y[a][i] - h_ref_y[a][i]) > 1e-5f) ++ulp_mismatch;
        }
    }
    GPU_CHECK(canary_corrupt == 0, "0 dual-canary corruptions across 12 odd-tail agents");
    GPU_CHECK(ulp_mismatch == 0, "0 cross-tenant bleed / exact parity vs serial reference");

    cudaFree(d_states_raw);
    cudaFree(d_y);
    cudaFree(d_proj);
    cudaFree(d_in);
    cudaStreamDestroy(stream);
}

void test_gpu_idle_aware_green_ctx_and_capture_rejection() {
    using namespace strata::agx;

    int dev = 0;
    cudaDeviceProp prop{};
    GPU_CHECK(cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&prop, dev) == cudaSuccess,
              "cudaGetDeviceProperties");

    const auto plan = pp_micro_green_plan_sms_agx(prop.multiProcessorCount, prop.major, prop.minor);
    std::printf("  GPU dev=%d (%s, sm_%d%d, %d SMs) -> pp_micro_green plan: valid=%d pf=%d dec=%d\n",
                dev, prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<int>(plan.valid), plan.prefill_sms, plan.decode_sms);

    if (prop.major >= 8 && plan.valid) {
        GreenPartitionPoolAgx pool;
        std::string gerr;
        const bool inited = pool.init(std::vector<int>{dev}, plan.prefill_sms, 512, gerr);
        if (inited) {
            void* pf_s = pool.prefill_cs(0);
            void* dec_s = pool.ensure_decode_stream(0);
            GPU_CHECK(pf_s != nullptr && dec_s != nullptr && pf_s != dec_s,
                      "GreenCtx pool creates distinct prefill & decode streams");
            // Idle (0 slots) -> do not bind prefill_cs; active (>=1 slot) -> bind prefill_cs.
            GPU_CHECK(!green_idle_aware_bind_prefill_agx(true, pool.active(), false, false),
                      "idle stays on full SMs");
            GPU_CHECK(green_idle_aware_bind_prefill_agx(true, pool.active(), true, false),
                      "active decode binds 64/64 (or 40/40) prefill_cs");

            // Outside capture: cross-GC event fence MUST succeed.
            const auto st_ok = green_fence_streams_outside_capture_agx(0, dev, dec_s, pf_s);
            GPU_CHECK(st_ok == GreenCrossCtxFenceStatus::kOk, "outside-capture cross-GC event fence succeeds");

            // Active CUDA Graph capture on dec_s MUST be detected & rejected (#385732).
            float* d_tmp = nullptr;
            GPU_CHECK(cudaMalloc(&d_tmp, sizeof(float)) == cudaSuccess, "d_tmp alloc");
            cudaStream_t cap_s = static_cast<cudaStream_t>(dec_s);
            if (cudaStreamBeginCapture(cap_s, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
                simple_noop_capture_kernel<<<1, 1, 0, cap_s>>>(d_tmp, 1.0f);
                const int devs[2] = {dev, dev};
                void* const streams[2] = {dec_s, pf_s};
                GPU_CHECK(green_any_stream_capturing_agx(devs, streams, 2),
                          "green_any_stream_capturing_agx detects active capture");
                const auto st_cap = green_fence_streams_outside_capture_agx(1, dev, dec_s, pf_s);
                GPU_CHECK(st_cap == GreenCrossCtxFenceStatus::kCaptureActive,
                          "cross-GC fence rejects active capture (#385732)");
                cudaGraph_t graph = nullptr;
                (void) cudaStreamEndCapture(cap_s, &graph);
                if (graph != nullptr) cudaGraphDestroy(graph);
            }
            cudaFree(d_tmp);
            pool.destroy();
        } else {
            std::printf("  [NOTE] GreenPartitionPoolAgx::init skipped on driver (%s)\n", gerr.c_str());
        }
    }
}

void test_gpu_kv_mode1_multicast_and_stream_reset() {
    using namespace strata::agx;

    // Verify GPU multicast copy kernel + kv_stream_reset cleanly isolate 4 destinations.
    constexpr int kFanout = 4;
    constexpr size_t kBytes = 4096;
    cudaStream_t stream = nullptr;
    GPU_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess, "mc stream");

    void* d_src = nullptr;
    void* d_dsts[kFanout] = {};
    GPU_CHECK(cudaMalloc(&d_src, kBytes) == cudaSuccess, "d_src alloc");
    std::vector<uint8_t> h_src(kBytes);
    for (size_t i = 0; i < kBytes; ++i) h_src[i] = static_cast<uint8_t>((i * 37 + 11) & 0xFFu);
    GPU_CHECK(cudaMemcpyAsync(d_src, h_src.data(), kBytes, cudaMemcpyHostToDevice, stream) == cudaSuccess, "src H2D");
    for (int f = 0; f < kFanout; ++f) {
        GPU_CHECK(cudaMalloc(&d_dsts[f], kBytes) == cudaSuccess, "d_dst alloc");
        GPU_CHECK(cudaMemsetAsync(d_dsts[f], 0xEE, kBytes, stream) == cudaSuccess, "dst poison");
    }

    int dev = 0;
    GPU_CHECK(cudaGetDevice(&dev) == cudaSuccess, "mc getDevice");

    ContigCopyRegion region{};
    region.src = d_src;
    for (int f = 0; f < kFanout; ++f) region.dsts[f] = d_dsts[f];
    region.bytes = kBytes;
    GPU_CHECK(cuda::contig_snapshot_multicast_copy_cuda(&region, 1, kFanout, true, dev, stream),
              "multicast copy launch");

    // Verify kv_stream_reset clears a KvStreamMap cleanly on GPU without OOB.
    strata::kernels::KvStreamMap smap{};
    smap.n_blocks = 16;
    smap.n_slots = 4;
    GPU_CHECK(cudaMalloc(&smap.page_table, 16 * sizeof(int32_t)) == cudaSuccess, "page_table alloc");
    GPU_CHECK(cudaMalloc(&smap.slot_block, 4 * sizeof(int32_t)) == cudaSuccess, "slot_block alloc");
    GPU_CHECK(cudaMalloc(&smap.slot_stamp, 4 * sizeof(int32_t)) == cudaSuccess, "slot_stamp alloc");
    GPU_CHECK(cudaMalloc(&smap.slot_ref, 4 * sizeof(int32_t)) == cudaSuccess, "slot_ref alloc");
    GPU_CHECK(cudaMalloc(&smap.ctl, strata::kernels::kKvCtlInts * sizeof(int32_t)) == cudaSuccess, "ctl alloc");
    GPU_CHECK(cudaMalloc(&smap.miss_block, 4 * sizeof(int32_t)) == cudaSuccess, "miss_block alloc");
    GPU_CHECK(cudaMalloc(&smap.miss_slot, 4 * sizeof(int32_t)) == cudaSuccess, "miss_slot alloc");
    GPU_CHECK(cudaMemsetAsync(smap.page_table, 0x11, 16 * sizeof(int32_t), stream) == cudaSuccess, "pt poison");
    GPU_CHECK(cudaMemsetAsync(smap.slot_block, 0x22, 4 * sizeof(int32_t), stream) == cudaSuccess, "sb poison");
    GPU_CHECK(cudaMemsetAsync(smap.ctl, 0x33, strata::kernels::kKvCtlInts * sizeof(int32_t), stream) == cudaSuccess, "ctl poison");
    strata::kernels::kv_stream_reset(smap, stream);

    GPU_CHECK(cudaStreamSynchronize(stream) == cudaSuccess, "mc+reset sync");
    std::vector<uint8_t> h_chk(kBytes);
    for (int f = 0; f < kFanout; ++f) {
        GPU_CHECK(cudaMemcpy(h_chk.data(), d_dsts[f], kBytes, cudaMemcpyDeviceToHost) == cudaSuccess, "dst D2H");
        GPU_CHECK(std::memcmp(h_chk.data(), h_src.data(), kBytes) == 0, "multicast bit-exact");
    }
    int32_t h_pt[16] = {};
    int32_t h_sb[4] = {};
    int32_t h_ctl[strata::kernels::kKvCtlInts] = {};
    GPU_CHECK(cudaMemcpy(h_pt, smap.page_table, sizeof(h_pt), cudaMemcpyDeviceToHost) == cudaSuccess, "pt D2H");
    GPU_CHECK(cudaMemcpy(h_sb, smap.slot_block, sizeof(h_sb), cudaMemcpyDeviceToHost) == cudaSuccess, "sb D2H");
    GPU_CHECK(cudaMemcpy(h_ctl, smap.ctl, sizeof(h_ctl), cudaMemcpyDeviceToHost) == cudaSuccess, "ctl D2H");
    for (int i = 0; i < 16; ++i) GPU_CHECK(h_pt[i] == -1, "page_table reset to -1");
    for (int i = 0; i < 4; ++i) GPU_CHECK(h_sb[i] == -1, "slot_block reset to -1");
    GPU_CHECK(h_ctl[0] == 0 && h_ctl[1] == 0, "epoch & clock hand reset to 0");

    cuda::contig_snapshot_release_cuda_staging();
    cudaFree(smap.miss_slot);
    cudaFree(smap.miss_block);
    cudaFree(smap.ctl);
    cudaFree(smap.slot_ref);
    cudaFree(smap.slot_stamp);
    cudaFree(smap.slot_block);
    cudaFree(smap.page_table);
    for (int f = 0; f < kFanout; ++f) cudaFree(d_dsts[f]);
    cudaFree(d_src);
    cudaStreamDestroy(stream);
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::fprintf(stderr, "agx_packed_conveyor_64gc_gpu_test: no CUDA device available\n");
        return 1;
    }
    test_gpu_packed_slice_dual_canary_isolation();
    test_gpu_idle_aware_green_ctx_and_capture_rejection();
    test_gpu_kv_mode1_multicast_and_stream_reset();
    if (g_fail > 0) {
        std::fprintf(stderr, "agx_packed_conveyor_64gc_gpu_test: %d FAILURE(S)\n", g_fail);
        return 1;
    }
    std::printf("agx_packed_conveyor_64gc_gpu_test: ALL PASS\n");
    return 0;
}
