// src/kernels/ple_q8_0_dequant_test.cpp - STRATA_QWEN4_PLE_COMPACT_Q8: ple_q8_0_dequant (raw Q8_0 PLE rows
// to floats on the device) against strata::dequantize_q8_0, bit for bit. Synthetic bytes, no model.
// Exit 77 without a CUDA device or when STRATA_Q4_OPT is not compiled in.
#include "strata/artifact/dequant.hpp"
#include "strata/kernels/ngram.hpp"
#include "strata/kernels/ple.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#ifndef STRATA_Q4_OPT
int main() {
    std::printf("ple_q8_0_dequant_test: skipped (STRATA_Q4_OPT not defined)\n");
    return 77;
}
#else
namespace {
using namespace strata::kernels;

void host_dequant_q8_0_row(const uint8_t* row, float* out) {
    for (int b = 0; b < PLE_HEAD_DIM / 32; ++b) {
        strata::dequantize_q8_0(row + (size_t) b * 34, out + (size_t) b * 32);
    }
}

int check(const std::vector<uint8_t>& raw, int64_t rows, const char* what) {
    float* dout = nullptr;
    uint8_t* draw = nullptr;
    if (cudaMalloc((void**) &dout, (size_t) rows * PLE_HEAD_DIM * 4) != cudaSuccess ||
        cudaMalloc((void**) &draw, raw.size()) != cudaSuccess ||
        cudaMemcpy(draw, raw.data(), raw.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
        std::printf("CUDA setup failed for %s\n", what);
        return 1;
    }
    cudaMemset(dout, 0xff, (size_t) rows * PLE_HEAD_DIM * 4);
    ple_q8_0_dequant(draw, rows, dout, nullptr);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        std::printf("CUDA error for %s: %s\n", what, cudaGetErrorString(cudaGetLastError()));
        cudaFree(dout);
        cudaFree(draw);
        return 1;
    }
    std::vector<float> got((size_t) rows * PLE_HEAD_DIM), want(got.size());
    cudaMemcpy(got.data(), dout, got.size() * 4, cudaMemcpyDeviceToHost);
    cudaFree(dout);
    cudaFree(draw);
    for (int64_t r = 0; r < rows; ++r) {
        host_dequant_q8_0_row(raw.data() + (size_t) r * PLE_ROW_BYTES_Q8_0,
                              want.data() + (size_t) r * PLE_HEAD_DIM);
    }
    long long diff = 0, first = -1;
    for (size_t i = 0; i < got.size(); ++i) {
        uint32_t a, b;
        std::memcpy(&a, &got[i], 4);
        std::memcpy(&b, &want[i], 4);
        if (std::isnan(got[i]) && std::isnan(want[i])) continue;
        if (a != b) {
            if (first < 0) first = (long long) i;
            ++diff;
        }
    }
    std::printf("  %-52s %lld rows: %s\n", what, (long long) rows, diff ? "*** DIFFERS ***" : "bitwise equal");
    if (diff) std::printf("      %lld values differ, first at %lld\n", diff, first);
    return diff ? 1 : 0;
}
}  // namespace

int main() {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev < 1) {
        std::printf("no CUDA device (skipped)\n");
        return 77;
    }
    int bad = 0;
    std::mt19937 rng(20261213u);
    const int n_blk = PLE_HEAD_DIM / 32;
    {   // all 65,536 fp16 scale patterns across all block positions, with random int8 codes
        const int64_t rows = (65536 + n_blk - 1) / n_blk;
        std::vector<uint8_t> raw((size_t) rows * PLE_ROW_BYTES_Q8_0);
        for (auto& b : raw) b = (uint8_t) (rng() & 0xff);
        uint32_t pat = 0;
        for (int64_t r = 0; r < rows; ++r) {
            for (int b = 0; b < n_blk; ++b) {
                const uint16_t d = (uint16_t) (pat < 65536u ? pat++ : 0u);
                uint8_t* blk = &raw[(size_t) r * PLE_ROW_BYTES_Q8_0 + (size_t) b * 34];
                blk[0] = (uint8_t) (d & 0xff);
                blk[1] = (uint8_t) (d >> 8);
            }
        }
        bad += check(raw, rows, "all 65536 fp16 scale patterns, random int8");
    }
    {   // random bytes, odd row count (non-multiple of 256)
        const int64_t rows = 4096 + 37;
        std::vector<uint8_t> raw((size_t) rows * PLE_ROW_BYTES_Q8_0);
        for (auto& b : raw) b = (uint8_t) (rng() & 0xff);
        bad += check(raw, rows, "random bytes (odd row count)");
    }
    {   // zero-filled out-of-table row (PleTable::gather_raw_q8_0) must decode to +0.0f bit-exact
        const int64_t rows = 16;
        std::vector<uint8_t> raw((size_t) rows * PLE_ROW_BYTES_Q8_0, 0);
        bad += check(raw, rows, "out-of-table row (zero-filled -> +0.0f)");
        std::vector<float> want(PLE_HEAD_DIM);
        host_dequant_q8_0_row(raw.data(), want.data());
        for (float v : want) {
            uint32_t a;
            std::memcpy(&a, &v, 4);
            if (a != 0u) {
                std::printf("  *** out-of-table row did not decode to +0.0f\n");
                ++bad;
                break;
            }
        }
    }
    std::printf("ple_q8_0_dequant_test: %s\n", bad ? "FAILED" : "OK");
    return bad ? 1 : 0;
}
#endif
