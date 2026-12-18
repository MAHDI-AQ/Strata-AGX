// src/core/boot_weight_crc_test.cu - CUDA boot weight CRC verification + fail-closed 1-bit VRAM flip test.
#include "strata/core/boot_weight_crc.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

__global__ void flip_vram_bit_kernel(uint8_t* ptr, uint64_t byte_offset, uint8_t bit_mask) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        ptr[byte_offset] ^= bit_mask;
    }
}

#ifdef STRATA_Q4_OPT
__global__ void async_pack_hcq_stress_kernel(uint8_t* __restrict__ dst, const uint8_t* __restrict__ src,
                                               size_t n, uint8_t xor_key, uint64_t delay_cycles) {
    const uint64_t t0 = clock64();
    while ((clock64() - t0) < delay_cycles) {}
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        dst[i] = static_cast<uint8_t>(src[i] ^ xor_key);
    }
}
#endif

}  // namespace

int main() {
    int n_devs = 0;
    if (cudaGetDeviceCount(&n_devs) != cudaSuccess || n_devs <= 0) {
        std::printf("SKIPPED: no CUDA device available\n");
        return 77;
    }
    if (cudaSetDevice(0) != cudaSuccess) {
        std::printf("SKIPPED: cudaSetDevice(0) failed\n");
        return 77;
    }

    strata::core::boot_crc_clear_all();

    const uint64_t big_sz = (4ULL << 20) + 13ULL;
    const uint64_t mis_sz = 2055ULL;
    std::vector<uint8_t> h_big((size_t) big_sz);
    std::vector<uint8_t> h_mis((size_t) mis_sz);
    for (size_t i = 0; i < h_big.size(); ++i) h_big[i] = static_cast<uint8_t>((i * 29 + 3) ^ (i >> 11));
    for (size_t i = 0; i < h_mis.size(); ++i) h_mis[i] = static_cast<uint8_t>((i * 97 + 11) ^ (i >> 4));

    uint8_t* d_big = nullptr;
    uint8_t* d_mis = nullptr;
    if (cudaMalloc(&d_big, (size_t) big_sz) != cudaSuccess ||
        cudaMalloc(&d_mis, (size_t) (mis_sz + 16)) != cudaSuccess) {
        if (d_big) cudaFree(d_big);
        if (d_mis) cudaFree(d_mis);
        std::fprintf(stderr, "FAIL: cudaMalloc failed\n");
        return 1;
    }

    const uint8_t* h_mis_unaligned = h_mis.data();
    uint8_t* d_mis_unaligned = d_mis + 3;  // deliberately unaligned in both device and tail

    if (cudaMemcpy(d_big, h_big.data(), (size_t) big_sz, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_mis_unaligned, h_mis_unaligned, (size_t) mis_sz, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaDeviceSynchronize() != cudaSuccess) {
        cudaFree(d_big);
        cudaFree(d_mis);
        std::fprintf(stderr, "FAIL: cudaMemcpy failed\n");
        return 1;
    }

    strata::core::boot_crc_record(0, "wt", "test.big", d_big, big_sz, h_big.data());
    strata::core::boot_crc_record(0, "dense", "test.mis", d_mis_unaligned, mis_sz, h_mis_unaligned);

    std::string err;
    if (!strata::core::boot_weight_crc_verify_all(err)) {
        cudaFree(d_big);
        cudaFree(d_mis);
        std::fprintf(stderr, "FAIL: intact VRAM verification failed: %s\n", err.c_str());
        return 1;
    }

    // Flip 1 single bit in the 3rd slice tail (byte big_sz - 1) and verify fail-closed detection.
    flip_vram_bit_kernel<<<1, 1>>>(d_big, big_sz - 1, 0x04);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        cudaFree(d_big);
        cudaFree(d_mis);
        std::fprintf(stderr, "FAIL: flip_vram_bit_kernel sync failed\n");
        return 1;
    }

    std::string fail_err;
    if (strata::core::boot_weight_crc_verify_all(fail_err)) {
        cudaFree(d_big);
        cudaFree(d_mis);
        std::fprintf(stderr, "FAIL: 1-bit VRAM flip was NOT caught!\n");
        return 1;
    }
    if (fail_err.find("CUDA0") == std::string::npos || fail_err.find("wt:test.big#2") == std::string::npos) {
        cudaFree(d_big);
        cudaFree(d_mis);
        std::fprintf(stderr, "FAIL: unexpected mismatch error message: %s\n", fail_err.c_str());
        return 1;
    }

    strata::core::boot_crc_clear_all();
    cudaFree(d_big);
    cudaFree(d_mis);

#ifdef STRATA_Q4_OPT
    // Multi-iteration stress check (>=20 iters): async H2D + in-flight pack kernel on both legacy
    // default stream (0) and a cudaStreamNonBlocking stream into an exact 2,228,224-byte HC Q8_0
    // SoA128 buffer (#0=2097152 B, #1=131072 B) followed immediately by boot_weight_crc_verify_all()
    // and boot_crc_verify_device_ranges() with ZERO caller-side cudaDeviceSynchronize() -> 0 flakes.
    {
        constexpr size_t kHcqBytes = (size_t) (8192 / 32) * 34u * 256u;  // 2,228,224 B
        constexpr int kIters = 24;
        uint8_t* h_pin = nullptr;
        uint8_t* d_src = nullptr;
        uint8_t* d_dst = nullptr;
        cudaStream_t nb_stream = nullptr;
        auto cleanup_stress = [&]() {
            strata::core::boot_crc_clear_all();
            if (nb_stream) cudaStreamDestroy(nb_stream);
            if (d_src) cudaFree(d_src);
            if (d_dst) cudaFree(d_dst);
            if (h_pin) cudaFreeHost(h_pin);
        };
        if (cudaMallocHost(&h_pin, kHcqBytes) != cudaSuccess ||
            cudaMalloc(&d_src, kHcqBytes) != cudaSuccess ||
            cudaMalloc(&d_dst, kHcqBytes) != cudaSuccess ||
            cudaStreamCreateWithFlags(&nb_stream, cudaStreamNonBlocking) != cudaSuccess) {
            cleanup_stress();
            std::fprintf(stderr, "FAIL: stress alloc/stream setup failed\n");
            return 1;
        }
        std::vector<uint8_t> h_expected(kHcqBytes);
        for (size_t i = 0; i < kHcqBytes; ++i) {
            h_pin[i] = static_cast<uint8_t>((i * 131u + 17u) ^ (i >> 9));
        }

        for (int it = 0; it < kIters; ++it) {
            const uint8_t key = static_cast<uint8_t>(0x35u + (unsigned) it * 7u);
            for (size_t i = 0; i < kHcqBytes; ++i) h_expected[i] = static_cast<uint8_t>(h_pin[i] ^ key);

            // Poison destination synchronously so any premature non-blocking CRC read fails deterministically.
            if (cudaMemset(d_dst, static_cast<int>((key ^ 0xA5u) & 0xFFu), kHcqBytes) != cudaSuccess ||
                cudaDeviceSynchronize() != cudaSuccess) {
                cleanup_stress();
                std::fprintf(stderr, "FAIL: stress poison failed at iter %d\n", it);
                return 1;
            }

            strata::core::boot_crc_clear_all();
            strata::core::boot_crc_record(0, "dense", "blk.0.hc_attn_down.weight#hcq", d_dst, kHcqBytes, h_expected.data());

            // Alternate legacy default stream (even) and non-blocking stream (odd) with ZERO caller sync.
            cudaStream_t work_st = (it & 1) ? nb_stream : nullptr;
            if (cudaMemcpyAsync(d_src, h_pin, kHcqBytes, cudaMemcpyHostToDevice, work_st) != cudaSuccess) {
                cleanup_stress();
                std::fprintf(stderr, "FAIL: stress H2D failed at iter %d\n", it);
                return 1;
            }
            async_pack_hcq_stress_kernel<<<128, 256, 0, work_st>>>(d_dst, d_src, kHcqBytes, key, 8000000ULL);
            if (cudaPeekAtLastError() != cudaSuccess) {
                cleanup_stress();
                std::fprintf(stderr, "FAIL: stress kernel launch failed at iter %d\n", it);
                return 1;
            }

            std::string s_err;
            if (!strata::core::boot_weight_crc_verify_all(s_err)) {
                cleanup_stress();
                std::fprintf(stderr, "FAIL: async copy/pack CRC stress flaked at iter %d (stream=%s): %s\n",
                             it, (it & 1) ? "nonblocking" : "default", s_err.c_str());
                return 1;
            }
            if ((it & 3) == 3) {
                // Also test boot_crc_verify_device_ranges() immediately after async pack with zero caller sync.
                const uint8_t key2 = static_cast<uint8_t>(key ^ 0x11u);
                for (size_t i = 0; i < kHcqBytes; ++i) h_expected[i] = static_cast<uint8_t>(h_pin[i] ^ key2);
                strata::core::boot_crc_clear_all();
                strata::core::boot_crc_record(0, "dense", "blk.0.hc_attn_down.weight#hcq", d_dst, kHcqBytes, h_expected.data());
                async_pack_hcq_stress_kernel<<<128, 256, 0, nb_stream>>>(d_dst, d_src, kHcqBytes, key2, 8000000ULL);
                strata::core::BootCrcDeviceRange rng{d_dst, kHcqBytes};
                if (!strata::core::boot_crc_verify_device_ranges(0, &rng, 1, s_err)) {
                    cleanup_stress();
                    std::fprintf(stderr, "FAIL: async range CRC stress flaked at iter %d: %s\n", it, s_err.c_str());
                    return 1;
                }
            }
        }
        cleanup_stress();
        std::printf("boot_weight_crc_cuda_test async stress PASS (%d/%d iters, default+nonblocking, 0 flakes)\n",
                    kIters, kIters);
    }
#endif

    std::printf("boot_weight_crc_cuda_test PASS (intact PASS + 1-bit VRAM flip fail-closed: %s)\n", fail_err.c_str());
    return 0;
}
