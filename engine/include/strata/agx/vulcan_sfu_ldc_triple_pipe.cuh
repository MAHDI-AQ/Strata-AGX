#pragma once
// include/strata/agx/vulcan_sfu_ldc_triple_pipe.cuh - Intra-Quadrant Triple-Pipe SASS Overlap
// (`INT32 ALU [LOP3+PRMT]` || `Tensor Core [IMMA.16832]` || `LD/ST+LDGSTS [cp.async.cg]`)
// for IQ4_XS (136 B, unaligned-safe!) and Q4_K (144 B) Short-Batch Decode GEMM (`sm_86;sm_89`).
//
// Silicon & Safety Invariants:
//   - Self-contained sidecar header with zero modifications to upstream `moe_tc_kq_w64.cuh`.
//   - STRICT <= 128 registers/thread, 0 B STACK / 0 B LOCAL spills across sm_86 & sm_89
//     (enforced via `#pragma unroll 1` — NEVER 8x unroll spill explosion!).
//   - IQ4_XS 136 B misalignment-proof `cp.async.cg`: every 16 B `LDGSTS` source address is
//     rounded down via `base16 = raw & ~uintptr_t(15)` into `SB_S = 160 B` SMEM stride
//     (`kSegs = 10`), with blob-boundary clamp + edge fixup on `kb == 0 || kb == nb256 - 1`.
//   - Anti-`ptxas`-sinking fences: `asm volatile` on `mma.sync` & `cp.async.cg` + opaque
//     register barrier (`asm volatile("" : "+r"(...))`) + optional NathenFernandes `%clock`
//     `vulcan_sm_order_point` never-taken basic-block split.
//   - 0-ULP BIT-EXACT accumulation order vs `moe_decode_short_mma_agx.cu:eval_sb_m16n8k32`!

#include <cstddef>
#include <cstdint>

namespace strata::agx {

// Mirror canonical Q8_1 block & quant type IDs (matches ggml-common.h & moe_decode_short_mma_agx.cu).
inline constexpr int kVulcanTypeQ4K   = 12;
inline constexpr int kVulcanTypeIQ4XS = 23;
inline constexpr int kVulcanTripleBN  = 8;

struct alignas(4) VulcanQ81Block {
    uint16_t d_bits;   // FP16 scale d
    uint16_t s_bits;   // FP16 weighted sum s = d * sum(qs)
    int8_t   qs[32];
};
static_assert(sizeof(VulcanQ81Block) == 36, "VulcanQ81Block must match ggml block_q8_1 (36 B)");

// Triple-pipe variant selector for A/B SASS & ncu pipe-overlap benchmarking.
enum class VulcanTriplePipeVariant : int {
    kBaselineUnpipelined = 0,  // Reference unpipelined eval_sb_m16n8k32 schedule (0-ULP oracle)
    kDesignA_4Cta_2Stage = 1,  // 4 CTAs/SM, 2-stage sw[2], fine-grained 1/8-slice LDGSTS inside IMMA shadow
    kDesignB_3Cta_3Stage = 2,  // 3 CTAs/SM, 3-stage circular ring sw[3], cp.async.wait_group 1 + 1/8-slice LDGSTS
};

#if defined(__CUDACC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)

// Single-cycle PTX `lop3.b32` primitives (INT32 ALU pipe):
//   0xC0 = a & b
//   0xEA = (a & b) | c
//   0xF8 = a | (b & c)
__device__ __forceinline__ uint32_t vulcan_lop3_and(uint32_t a, uint32_t b) noexcept {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, 0, 0xC0;" : "=r"(d) : "r"(a), "r"(b));
    return d;
}

__device__ __forceinline__ uint32_t vulcan_lop3_and_or(uint32_t a, uint32_t b, uint32_t c) noexcept {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ uint32_t vulcan_lop3_or_and(uint32_t a, uint32_t b, uint32_t c) noexcept {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xF8;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

// 16-entry signed-int8 `kvalues_iq4nl` decode via `LOP3 + PRMT` consuming 4 uniform words
// (`kv0..kv3`) broadcast ONCE from `__constant__ c_vulcan_iq4nl_pack[0..3]` (0 divergent LDC!).
__device__ __forceinline__ int2 vulcan_iq4nl_unpack_8_ur(uint32_t q4,
                                                         uint32_t kv0, uint32_t kv1,
                                                         uint32_t kv2, uint32_t kv3) noexcept {
    const uint32_t sel = vulcan_lop3_and_or(q4 >> 1, 0x44444444u, 0x32103210u);
    const uint32_t lo0 = __byte_perm(kv0, kv1, q4);
    const uint32_t hi0 = __byte_perm(kv2, kv3, q4);
    const uint32_t w0  = __byte_perm(lo0, hi0, sel);
    const uint32_t q4h = q4 >> 16;
    const uint32_t lo1 = __byte_perm(kv0, kv1, q4h);
    const uint32_t hi1 = __byte_perm(kv2, kv3, q4h);
    const uint32_t w1  = __byte_perm(lo1, hi1, sel >> 16);
    return make_int2(static_cast<int>(__byte_perm(w0, w1, 0x6420u)),
                     static_cast<int>(__byte_perm(w0, w1, 0x7531u)));
}

// Compact 3-op 6-bit IQ4_XS sub-block scale extractor using hoisted `sl_u32` + `sh_u16` + `LOP3 0xEA`.
__device__ __forceinline__ int vulcan_iq4xs_scale6(uint32_t sl_u32, uint32_t sh_u16, int b) noexcept {
    const uint32_t lo4 = (sl_u32 >> (b * 4)) & 0x0Fu;
    const uint32_t hi2 = (sh_u16 >> (b * 2)) << 4;
    return static_cast<int>(vulcan_lop3_and_or(hi2, 0x30u, lo4)) - 32;
}

// Non-blocking Tensor Core `IMMA.16832` (16-cycle issue, ~24-cycle latency shadow).
__device__ __forceinline__ void vulcan_mma_s8_s8_m16n8k32(int32_t (&d)[4],
                                                          uint32_t a0, uint32_t a1,
                                                          uint32_t a2, uint32_t a3,
                                                          uint32_t b0, uint32_t b1) noexcept {
    d[0] = 0; d[1] = 0; d[2] = 0; d[3] = 0;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void vulcan_mma_u8_s8_m16n8k32(int32_t (&d)[4],
                                                          uint32_t a0, uint32_t a1,
                                                          uint32_t a2, uint32_t a3,
                                                          uint32_t b0, uint32_t b1) noexcept {
    d[0] = 0; d[1] = 0; d[2] = 0; d[3] = 0;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Opaque anti-ptxas-sinking register barrier: pins `a_nxt` / `b_nxt` production strictly
// inside the preceding `IMMA` latency shadow before `d_cur[0..3]` is consumed by FP32 FMAs.
// Intentionally omits `memory` clobber so ptxas keeps SMEM pointers and scales live in GPRs.
__device__ __forceinline__ void vulcan_pipe_fence_u32x4(uint32_t& r0, uint32_t& r1,
                                                        uint32_t& r2, uint32_t& r3) noexcept {
    asm volatile("" : "+r"(r0), "+r"(r1), "+r"(r2), "+r"(r3));
}

// Never-taken out-of-line trap + `%clock` basic-block split (NathenFernandes `sm_order_point`)
// to stop `ptxas` from sinking `LDGSTS` (`cp.async.cg`) past `IMMA` when needed.
__device__ __noinline__ void vulcan_sm_never_trap() noexcept {
    asm volatile("trap;");
}

__device__ __forceinline__ void vulcan_sm_order_point(uint32_t runtime_nonzero_small) noexcept {
    uint32_t clk;
    asm volatile("mov.u32 %0, %%clock;" : "=r"(clk));
    if (__builtin_expect((clk & runtime_nonzero_small) == 0x7FFFFFFFu, 0)) {
        vulcan_sm_never_trap();
    }
}

#endif  // __CUDACC__ && __CUDA_ARCH__ >= 800

namespace cuda {

/// Launch Triple-Pipe Short-Batch Gate+Up GEMM (`IQ4_XS` or `Q4_K`) writing exact FP32
/// `[r_cnt, n_ff]` gate & up outputs (or fused SwiGLU output when `out_swiglu != nullptr`).
/// Single-expert tile driver supporting arbitrary odd `r_cnt in [1..8]`, odd `m_tiles`,
/// odd `nb256`, and arbitrary non-16B-aligned weight blob boundaries (memcheck-clean!).
bool vulcan_triple_pipe_gu_agx(int ggml_type, VulcanTriplePipeVariant variant,
                               const uint8_t* w_blob, size_t blob_bytes,
                               size_t gu_row_bytes, size_t up_off,
                               const VulcanQ81Block* x_q8, const int32_t* ent_tok,
                               int r_cnt, int n_embd, int n_ff,
                               float* out_gate, float* out_up,
                               void* stream) noexcept;

}  // namespace cuda
}  // namespace strata::agx
