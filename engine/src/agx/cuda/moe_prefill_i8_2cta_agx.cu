// engine/src/agx/cuda/moe_prefill_i8_2cta_agx.cu - Lane A unified sm_80+ INT8 TC MoE prefill sidecar (B-12).
//
// Transplants IQ3_I8TC-v4 (TR128-blk32, KL=0.0, 0 spills) + KSCALAR_I8TC TR128. Excludes rejected lossy 2-CTA INT8 variant.
// Standalone -rdc=false CUDA sidecar TU (0 new __global__ kernels in upstream moe_fused_iq.cu).
// Strictly gated behind STRATA_AGX_EXT (q4_lite only -> flash_next 0-byte / 0-symbol diff)
// and runtime opt-in flags (default 0). 100% CUDA 12.4 legal (PTX <= 8.4), 0 register spills.

#if defined(STRATA_AGX_EXT) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)

#include "strata/agx/dispatch_prefill.hpp"
#include "strata/agx/env_prefill.hpp"
#include "strata/core/emulate.hpp"
#include "strata/core/geometry.hpp"
#include "strata/prefill/fused_tile_rule.hpp"
#include "strata/prefill/moe_fused_iq.hpp"
#include "strata/quant/types.hpp"

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::agx::prefill {
namespace {

using strata::prefill::fused::NativeGeom;
using strata::prefill::fused::WideBatch;
using strata::prefill::fused::kBatchRoom;
using strata::prefill::fused::kTileRows;
using strata::prefill::fused::kMoeEmbd;
using strata::prefill::fused::kMoeFF;
using strata::prefill::fused::kMoeGuRows;
using strata::prefill::fused::act_bytes;

#ifndef STRATA_Q4_OPT
#define STRATA_Q4_OPT 1
#define _STRATA_AGX_UNDEF_Q4_OPT 1
#endif
constexpr int AB = 80;                  // activation bytes per 64 values: 64 codes, {d0, d1}, 8 unused
constexpr int MAGIC = 0x4B400000;       // the bits of 1.5 * 2^23
constexpr float MAGICF = 12582912.0f;
// 16 warps, each 64 weight rows x 16 routed rows; WW of them along the weight rows and 16 / WW along the routed rows: a
// work item is (WR = 64 WW weight rows) x (TR = 256 / WW routed rows of one expert) - 256 x 64 or 128 x 128, chosen
// per launch by the rows per expert (pick_ww)
constexpr int THREADS = 512;
constexpr int WLD = 80;                 // bytes per decoded weight row of a stage: 64 int8 + 16 (no bank conflicts)
__host__ __device__ constexpr int tile_rows(int ww, int nt = THREADS) { return nt / 32 / ww * 16; }
__host__ __device__ constexpr int weight_rows(int ww) { return 64 * ww; }
constexpr int ASTAGES = 4;              // cp.async depth of the activations (64 values of K a stage)
// Turing: 2 (its copies are plain loads, so depth buys nothing, and 4 does not fit its 64 KB of shared memory)
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
constexpr int ASTAGES_DEV = 2;
constexpr bool T75_DEV = true;    // the Q2_0 stage epilogue in native_kernel: fewer instructions, its sums in another order
#else
constexpr int ASTAGES_DEV = ASTAGES;
constexpr bool T75_DEV = false;
#endif
constexpr int GU_ROWS_K = kMoeEmbd, D_ROWS_K = kMoeFF;   // K of gate/up (n_embd) and of down (n_ff): the compiled geometry's (2560 and 640 for Flash-Next)
// The K-quant DOWNS of UD-Q4_K_XL / UD-IQ4_XS / UD-IQ3_XXS (a Q4_K or Q5_K gate/up with a Q5_K or Q6_K down) on the fused tensor-core kernels of this copy (STRATA_PF_FUSED_KQD, native_supported,
// experts_native).  A K-quant down row is walked in 256-value super-blocks, so K of the down (n_ff) must be a multiple of 256: the q4_lite geometry (Qwen4-35B-A3B, n_ff 512).  Flash-Next's
// 640 is not (its UD-Q4_K_XL has Q5_1 / Q8_0 downs: the pairs above), and the Qwen3.6 copy of this file (STRATA_FUSED_GEO_N_EMBD set by moe_fused_iq_q36.cu) has its own dispatch for the same
// pairs (native_supported_ext), so both keep the code they had: this is false there and every line it guards is discarded at compile time.
#if !defined(STRATA_FUSED_GEO_N_EMBD)
constexpr bool kKqDownGeo = D_ROWS_K % 256 == 0;
#else
constexpr bool kKqDownGeo = false;
#endif
constexpr bool kKqDownDefault = false;   // STRATA_PF_FUSED_KQD unset, any card: off; compute capability 12.0, 8.9 and 8.6 (measured, phaseA-tests/notes-q4-bw.md) take it on top of this (dev_info)
// the weight rows of a product: gate/up 2 n_ff (1280), down n_embd (2560)
constexpr int GU_ROWS_N = kMoeGuRows, D_ROWS_N = kMoeEmbd;
constexpr int H_ROW_BYTES = D_ROWS_K / 64 * AB;   // bytes of a row of H in the int8 activation layout (800 for Flash-Next)
static_assert(GU_ROWS_K % 256 == 0 && D_ROWS_K % 64 == 0, "the native expert kernels: K of gate/up is whole 256-value super-blocks, K of down whole 64-value stages");

// the formats (ggml type ids)
static_assert((int) strata::quant::Type::IQ2_XXS == strata::prefill::fused_tile::kTypeIq2Xxs && (int) strata::quant::Type::IQ2_XS == strata::prefill::fused_tile::kTypeIq2Xs &&
              (int) strata::quant::Type::IQ2_S == strata::prefill::fused_tile::kTypeIq2S && (int) strata::quant::Type::IQ3_XXS == strata::prefill::fused_tile::kTypeIq3Xxs &&
              (int) strata::quant::Type::IQ3_S == strata::prefill::fused_tile::kTypeIq3S && (int) strata::quant::Type::IQ4_XS == strata::prefill::fused_tile::kTypeIq4Xs,
              "fused_tile_rule.hpp's default_gate_format uses ggml's type ids");
static_assert((int) strata::quant::Type::Q5_1 == strata::prefill::fused_tile::kTypeQ5_1 && (int) strata::quant::Type::Q8_0 == strata::prefill::fused_tile::kTypeQ8_0 && (int) strata::quant::Type::Q4_K == strata::prefill::fused_tile::kTypeQ4K &&
              (int) strata::quant::Type::Q5_K == strata::prefill::fused_tile::kTypeQ5K && (int) strata::quant::Type::Q6_K == strata::prefill::fused_tile::kTypeQ6K,
              "fused_tile_rule.hpp's wide_pair and kq_flash_kind use ggml's type ids");
constexpr int T_IQ2_XXS = (int) strata::quant::Type::IQ2_XXS, T_IQ2_XS = (int) strata::quant::Type::IQ2_XS, T_IQ2_S = (int) strata::quant::Type::IQ2_S,
              T_IQ3_XXS = (int) strata::quant::Type::IQ3_XXS, T_IQ3_S = (int) strata::quant::Type::IQ3_S, T_IQ4_XS = (int) strata::quant::Type::IQ4_XS,
              T_IQ4_NL = (int) strata::quant::Type::IQ4_NL, T_IQ1_M = (int) strata::quant::Type::IQ1_M, T_Q2_0 = (int) strata::quant::Type::Q2_0,
              // Aurora (opt-in, HIP gfx11 only): Unsloth UD-Q4_K_XL's experts - gate/up Q4_K (one layer Q5_K), down Q5_1
              // (five layers Q8_0).  Their weights are w = d_w q + m_w (a minimum), so a sub-block's dot is
              //   sum w x = d_x (d_w sum q a + m_w sum a):
              // the activation blocks carry sum a per 32 values in their eight spare bytes (quant_act_nat_kernel and
              // the H epilogue write it for every path; no other format reads it)
              T_Q4_K = (int) strata::quant::Type::Q4_K, T_Q5_K = (int) strata::quant::Type::Q5_K, T_Q5_0 = (int) strata::quant::Type::Q5_0, T_Q5_1 = (int) strata::quant::Type::Q5_1, T_Q8_0 = (int) strata::quant::Type::Q8_0,
              // CUDA opt-in (STRATA_PF_FUSED_Q6K=1): UD-Q6_K_XL's gate/up (47 layers; UD-Q5_K_XL's one Q6_K layer): w = d sc (q - 32), an
              // int8 scale per 16 values, no minimum
              T_Q6_K = (int) strata::quant::Type::Q6_K,
              // CUDA opt-in (STRATA_PF_FUSED_TQ=1): the Gyro trellis types (agentionai's ids, cmake/strata_ggml_tq_overlay.cmake; the pinned
              // ggml.h has no enumerators for them): 128 weights a block, {fp16 d; qs}; Gyro-M TQ2_T, Gyro-S TQK6 gate/up + TQK7 down
              T_TQ2_T = 144, T_TQK6 = 145, T_TQK7 = 146,
              // NVFP4 (ModelOpt's packs): 64-value blocks {4 UE4M3 scales, 32 bytes of E2M1 codes}, one block a stage.  Its int8 weights are the E2M1 values
              // doubled (kvalues_fp4: 0, 1, 2, 3, 4, 6, 8, 12 with signs), one scale d_ue4m3 / 2 per 16 values (the per-16 path); the per-expert weight_scale_2
              // values (s_gate, s_up, s_down: the blob's 16-byte tail) go on the FP32 products in the epilogues
              T_NVFP4 = (int) strata::quant::Type::NVFP4;
// These signed codebooks have no additive minimum. Down uses the same per-16
// or per-32 decoder and activation scales as gate/up, four stages per block.
__host__ __device__ constexpr bool iq_down_format(int t) {
    return t == T_IQ2_XXS || t == T_IQ2_XS || t == T_IQ2_S || t == T_IQ3_XXS || t == T_IQ3_S;
}
// Turing (sm_75, STRATA_PF_FUSED_SM75): the i-quant gate/up formats and the IQ4_NL down that have a set-up instance of native_kernel there, one bit each (DevInfo::t75_set; a down's bits are
// 8 up).  The kernels are the same source as sm_80+'s (the Turing MMAs are m8n8k16, mma32 / mma16 below); the block gets 64 KB of shared memory there, so a format is set up only if its
// instance fits (setup_ww), and its 64-row (WW 4) instance only if that fits too (t75_w4).  kT75Formats is the list of formats taken on Turing (a commit adds one format at a time).
__host__ __device__ constexpr int t75_slot(int t) {
    return t == T_IQ2_XXS ? 0 : t == T_IQ2_XS ? 1 : t == T_IQ2_S ? 2 : t == T_IQ3_XXS ? 3 : t == T_IQ3_S ? 4 : t == T_IQ4_XS ? 5 : t == T_IQ4_NL ? 6 : -1;
}
__host__ __device__ constexpr unsigned t75_bit(int t, bool gu) { return t75_slot(t) < 0 ? 0u : 1u << (t75_slot(t) + (gu ? 0 : 8)); }
constexpr unsigned kT75Formats = t75_bit(T_IQ3_S, true) | t75_bit(T_IQ4_NL, false) | t75_bit(T_IQ2_S, true) | t75_bit(T_IQ3_XXS, true) | t75_bit(T_IQ4_XS, true) |
                                 t75_bit(T_IQ2_XXS, true) | t75_bit(T_IQ2_XS, true);
// the trellis types: 128-value blocks (32 steps of 4 weights), two 32-value sub-blocks a 64-value stage
__host__ __device__ constexpr bool is_tq(int t) { return t == T_TQ2_T || t == T_TQK6 || t == T_TQK7; }
__host__ __device__ constexpr int tq_k(int t) { return t == T_TQK6 ? 6 : t == T_TQK7 ? 7 : 8; }
static_assert(sizeof(block_iq2_xxs) == 66 && sizeof(block_iq2_xs) == 74 && sizeof(block_iq2_s) == 82 &&
              sizeof(block_iq3_xxs) == 98 && sizeof(block_iq3_s) == 110 && sizeof(block_iq4_xs) == 136 &&
              sizeof(block_iq4_nl) == 18 && sizeof(block_iq1_m) == 56 && sizeof(block_q2_0) == 18 && sizeof(block_q4_K) == 144 &&
              sizeof(block_q5_K) == 176 && sizeof(block_q5_0) == 22 && sizeof(block_q5_1) == 24 && sizeof(block_q8_0) == 34 &&
              sizeof(block_q6_K) == 210 && sizeof(block_nvfp4) == 36,
              "the block layouts this file decodes");

// block bytes, scale per 16 values, codebook bytes in shared memory
__host__ __device__ constexpr int block_bytes(int t) {
    return t == T_IQ1_M ? 56 : t == T_IQ2_XXS ? 66 : t == T_IQ2_XS ? 74 : t == T_IQ2_S ? 82 : t == T_IQ3_XXS ? 98 : t == T_IQ3_S ? 110
         : t == T_IQ4_XS ? 136 : t == T_Q4_K ? 144 : t == T_Q5_K ? 176 : t == T_Q5_0 ? 22 : t == T_Q5_1 ? 24 : t == T_Q8_0 ? 34
         : t == T_Q6_K ? 210 : t == T_NVFP4 ? 36 : t == T_TQ2_T ? 34 : t == T_TQK6 ? 26 : t == T_TQK7 ? 30 : 18;
}
// the formats with a minimum (w = d q + m), and the raw words a sub-block's load stage holds
__host__ __device__ constexpr bool has_min(int t) { return t == T_Q4_K || t == T_Q5_K || t == T_Q5_1; }
__host__ __device__ constexpr int raw_words(int t) {
    return t == T_Q4_K ? 10 : t == T_Q5_K ? 18 : t == T_Q5_0 ? 6 : t == T_Q5_1 ? 6 : t == T_Q8_0 ? 9 : t == T_Q6_K ? 18 : t == T_TQ2_T ? 4 : 5;
}
__host__ __device__ constexpr bool per16(int t) { return t == T_IQ1_M || t == T_IQ2_XS || t == T_IQ2_S || t == T_Q6_K || t == T_NVFP4; }
__host__ __device__ constexpr int grid_bytes(int t) {
    return t == T_IQ2_XXS ? 256 * 8 : t == T_IQ2_XS ? 512 * 8 : t == T_IQ2_S ? 1024 * 8 : t == T_IQ3_XXS ? 256 * 4
         : t == T_IQ3_S ? 512 * 4 : is_tq(t) ? 2048 * 2 : 0;   // (the trellis types: the int8 codebook tq_lut_i8, 2,048 points of two int8)
}
// ---- weight staging (CUDA sm_80+): the 512-thread 128-row instances of the formats below copy each weight row's slot into shared memory with 16-byte
// cp.async (a ring of two slots, issued two slots ahead) instead of every decode thread reading it from global memory in 2- and 4-byte loads; the decode
// then runs the same load_unit on the shared-memory address, so the bits are the same.  It is chosen per instance at compile time, only where it was measured
// faster (RTX A4000, one layer: +10..+16% for these pairs); every other instance keeps its code and its shared memory unchanged.
// A slot is the bytes of SPB stages (64 values of K each) of a row: a 256-value block for the gate/up i-quants, two stages of 32-value blocks (four blocks) for IQ4_NL / Q5_0 / Q8_0 on either side,
// and for the Q6_K gate/up half a super-block gathered from three windows (ql, qh, scales + d).  The GGUF blocks are only 2-byte aligned, so a slot is copied as the 16-byte chunks of the aligned
// window around it (SW_CHUNKS of them).
constexpr int kSwAst = 3;               // the staged instances' activation stages (the ring needs SPB >= AST - 1; 4 stages would not fit the ring beside it)
constexpr size_t kSmemOptIn = 101376;   // 99 KB: the opt-in shared memory a block gets on sm_86 / sm_89 / sm_120 / sm_121
__host__ __device__ constexpr bool sw_on(int t, bool gu) {
#if defined(__HIPCC__)
    (void) t; (void) gu;
    return false;
#else
    // (the K-quant downs: Q5_K / Q6_K rows of 256-value super-blocks, i.e. a K that is a multiple of 256 - Qwen3.6's n_ff 512; the Flash-Next geometry (640) has none; the K-quant gate/up Q4_K / Q5_K:
    // their K is the model width, 2,560 / 2,048 = 10 / 8 super-blocks)
    return gu ? (t == T_IQ3_XXS || t == T_IQ3_S || t == T_IQ4_XS || t == T_Q8_0 || t == T_Q6_K || t == T_Q4_K || t == T_Q5_K)
              : (t == T_IQ4_NL || t == T_Q8_0 || t == T_Q5_0 || ((t == T_Q5_K || t == T_Q6_K || t == T_IQ4_XS) && D_ROWS_K % 256 == 0));
#endif
}
__host__ __device__ constexpr bool sw_inst(int t, bool gu, int ww, int nt, bool f16) { return sw_on(t, gu) && ww == 2 && nt == THREADS && !f16; }
// the 32-value-block formats (two blocks a 64-value stage), gate/up (Q8_0) or down
__host__ __device__ constexpr bool sw_b32(int t) { return t == T_IQ4_NL || t == T_Q5_0 || t == T_Q8_0; }
// the gate/up formats whose block spans 256 values (the kernel's GU256: one block per four stages)
// (a K-quant down with K a multiple of 256 walks its super-blocks the same way: Q5_K / Q6_K)
__host__ __device__ constexpr bool sw_gu256(int t, bool gu) {
    return (gu || ((t == T_Q5_K || t == T_Q6_K || t == T_IQ4_XS) && D_ROWS_K % 256 == 0)) && t != T_Q2_0 && t != T_Q8_0 && t != T_NVFP4 && !is_tq(t);
}
// stages a slot: a whole 256-value block (gate/up i-quants), else two (four 32-value blocks; the Q6_K gate/up and the Q5_K / Q6_K downs: half a super-block)
__host__ __device__ constexpr int sw_spb(int t, bool gu) { return sw_gu256(t, gu) && t != T_Q6_K && t != T_Q5_K ? 4 : 2; }
__host__ __device__ constexpr int sw_slot_bytes(int t, bool gu) { return sw_gu256(t, gu) ? block_bytes(t) : sw_spb(t, gu) * 2 * block_bytes(t); }   // (Q6_K: unused, its slot is three windows)
// 16-byte chunks of a row's slot: the aligned window is at most slot + 14 bytes; Q6_K: ql 64 B (5) + qh 32 B (3) + scales and d, at most 18 B (2);
// Q5_K (down only): qs 64 B (5) + qh 32 B (3) + d, dmin and the 12 scale bytes 16 B (2)
__host__ __device__ constexpr int sw_chunks(int t, bool gu) { return (t == T_Q6_K || t == T_Q5_K) ? 10 : (sw_slot_bytes(t, gu) + 14 + 15) / 16; }
constexpr int WLDH = 144;               // F16: bytes per decoded weight row of a stage: 64 halves + 16 (ldmatrix rows apart)
// shared memory of an instance.  `astages` is the device's depth (host_astages()); a staged instance takes kSwAst instead and adds its ring, sized for ITS side
// (gu) only: a failed shared-memory set-up makes dev_info() drop every fused kernel
__host__ __device__ constexpr size_t smem_bytes(int t, int ww, int astages, int nt, bool f16, bool gu) {
    const bool sw = sw_inst(t, gu, ww, nt, f16) && astages == ASTAGES;
    return (size_t) 2 * weight_rows(ww) * (f16 ? WLDH : WLD + 16) + (size_t) (sw ? kSwAst : astages) * tile_rows(ww, nt) * AB +
           (size_t) tile_rows(ww, nt) * 4 + grid_bytes(t) + (sw ? (size_t) 2 * weight_rows(ww) * 16 * sw_chunks(t, gu) : 0);
}

// moe_fused.cu's grouping tables (the same layout: fused::group writes them)
struct Tables {
    int32_t *cnt, *off, *fill, *ts;
    int2* tiles;
};
size_t tiles_at(int n_expert) { return ((size_t) (4 * n_expert + 2) * 4 + 15) / 16 * 16; }
Tables tables(void* scratch, int n_expert) {
    int32_t* p = (int32_t*) scratch;
    return {p, p + n_expert, p + 2 * n_expert + 1, p + 3 * n_expert + 1,
            (int2*) ((uint8_t*) scratch + tiles_at(n_expert))};
}


#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void cp16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void pf_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p)); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
// d = MAGIC + A (16 x 32 s8, row) * B (32 x 8 s8, col): the int32 dot with the magic bias already added (the C
// operand), so as_float(d) - 1.5 * 2^23 is the dot as a float
__device__ __forceinline__ void mma32(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(MAGIC));
}
// the same at m16n8k16 (A 16 x 16, B 16 x 8)
__device__ __forceinline__ void mma16(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0), "r"(MAGIC));
}
__device__ __forceinline__ float dotf(int d) { return __int_as_float(d) - MAGICF; }
// F16 (STRATA_PF_FUSED_F16): d += A (16 x 16 f16, row) * B (16 x 8 f16, col), FP32 accumulators in place
__device__ __forceinline__ void mma16h(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// four int8 (bytes 0-3) times a scale as two half2: lo = bytes 0, 1, hi = bytes 2, 3.  The flipped sign bit makes
// x + 128 the mantissa of 1024 (exact), minus 1152 is x, then one packed multiply.
__device__ __forceinline__ void i8x4_h2(uint32_t w, __half2 sc, uint32_t& lo, uint32_t& hi) {
    const uint32_t c = w ^ 0x80808080u;
    const __half2 m = __floats2half2_rn(1152.0f, 1152.0f);
    const uint32_t l = __byte_perm(c, 0x64646464u, 0x4140), h = __byte_perm(c, 0x64646464u, 0x4342);
    const __half2 lv = __hmul2(__hsub2(*(const __half2*) &l, m), sc), hv = __hmul2(__hsub2(*(const __half2*) &h, m), sc);
    lo = *(const uint32_t*) &lv;
    hi = *(const uint32_t*) &hv;
}
// four 8 x 16-byte matrices, row addresses from lanes 0-7, 8-15, 16-23, 24-31: lane (g, t) gets bytes 4t..4t+3 of row g
// of each - an mma fragment
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned) __cvta_generic_to_shared(p))
                 : "memory");
}

#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
// Turing (STRATA_PF_FUSED_SM75): plain copies instead of cp.async (the same bytes; the barriers around them stay), and
// the s8 MMAs as m8n8k16 - m16n8k32 is four (rows g / g + 8 by k 0-15 / 16-31), m16n8k16 two (rows g / g + 8), each
// pair starting from MAGIC.  The int32 sums are exact in any order: the same d as the sm_80 instructions.
__device__ __forceinline__ void cp16(void* dst, const void* src) { *(uint4*) dst = __ldg((const uint4*) src); }
__device__ __forceinline__ void cp_commit() {}
__device__ __forceinline__ void pf_l2(const void* p) { asm volatile("prefetch.global.L2 [%0];\n" ::"l"(p)); }
template <int N> __device__ __forceinline__ void cp_wait() {}
__device__ __forceinline__ void mma8_s8(int& c0, int& c1, uint32_t a, uint32_t b) {
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
        : "+r"(c0), "+r"(c1) : "r"(a), "r"(b));
}
__device__ __forceinline__ void mma8_s8_c(int& d0, int& d1, uint32_t a, uint32_t b, int c) {
    asm("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%4};\n"
        : "=r"(d0), "=r"(d1) : "r"(a), "r"(b), "r"(c));
}
__device__ __forceinline__ void mma32(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    mma8_s8_c(d[0], d[1], a[0], b0, MAGIC);
    mma8_s8(d[0], d[1], a[2], b1);
    mma8_s8_c(d[2], d[3], a[1], b0, MAGIC);
    mma8_s8(d[2], d[3], a[3], b1);
}
__device__ __forceinline__ void mma16(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    mma8_s8_c(d[0], d[1], a0, b0, MAGIC);
    mma8_s8_c(d[2], d[3], a1, b0, MAGIC);
}
__device__ __forceinline__ float dotf(int d) { return __int_as_float(d) - MAGICF; }
// F16 (STRATA_PF_FUSED_F16) is sm_80+ only (dev_info stops before the NT = 256 setup on Turing): stubs so that its
// native_kernel instantiations compile here
__device__ __forceinline__ void mma16h(float (&)[4], const uint32_t (&)[4], uint32_t, uint32_t) { __trap(); }
__device__ __forceinline__ void i8x4_h2(uint32_t, __half2, uint32_t&, uint32_t&) { __trap(); }
__device__ __forceinline__ void ldsm4(uint32_t (&r)[4], const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"((unsigned) __cvta_generic_to_shared(p))
                 : "memory");
}
#endif
#if defined(__HIPCC__)
__device__ __forceinline__ float dotf(int d) { return __int_as_float(d) - MAGICF; }
#endif

constexpr int kDownEpBytes = 1152;
__device__ __forceinline__ uint32_t ld16(const uint8_t* p) { return *(const uint16_t*) p; }
__device__ __forceinline__ float half_at(uint32_t w) { return __half2float(__ushort_as_half((unsigned short) w)); }
template <int T> __device__ __forceinline__ const void* grid_src() {
    if constexpr (T == T_IQ2_XXS) return iq2xxs_grid;
    else if constexpr (T == T_IQ2_XS) return iq2xs_grid;
    else if constexpr (T == T_IQ2_S) return iq2s_grid;
    else if constexpr (T == T_IQ3_XXS) return iq3xxs_grid;
    else if constexpr (T == T_IQ3_S) return iq3s_grid;
    else return nullptr;
}
template <int WW, int NB, bool HAS_SCALE, bool DM16 = false>
__device__ __forceinline__ void down_epilogue_coalesced(uint8_t* __restrict__ smem_base, float* __restrict__ dm,
                                                        const float (&acc)[4][NB][4], int row0, int nrows, int rbase,
                                                        float scale) {
    const int ep_tid = threadIdx.x;
    const int ep_lane = ep_tid & 31;
    const int ep_warp = ep_tid >> 5;
    const int ep_g = ep_lane >> 2;
    const int ep_tig = ep_lane & 3;
    const int ep_wf = ep_warp % WW;
    const int ep_nb0 = 16 * (ep_warp / WW);
    const bool ep_on1 = ep_nb0 + 8 < nrows;
    float* ep32 = reinterpret_cast<float*>(smem_base + ep_warp * kDownEpBytes);
    const int col_base = rbase + 64 * ep_wf;
    const int c_lane = ep_lane & 7;
    const int r_off = ep_lane >> 3;
#pragma unroll
    for (int n = 0; n < NB; ++n) {
        if (n == 0 || (n == 1 ? ep_on1 : (ep_nb0 + 8 * n < nrows))) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
#pragma unroll
                for (int ii = 0; ii < 2; ++ii) {
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        float v = acc[2 * p + ii][n][q];
                        if constexpr (HAS_SCALE) v *= scale;
                        ep32[(2 * ep_tig + (q & 1)) * 36 + 16 * ii + 8 * (q >> 1) + ep_g] = v;
                    }
                }
                __syncwarp();
                const int col = col_base + 32 * p + 4 * c_lane;
#pragma unroll
                for (int rh = 0; rh < 2; ++rh) {
                    const int lr = r_off + 4 * rh;
                    const int r = ep_nb0 + 8 * n + lr;
                    if (r < nrows) {
                        const float4 v4 = *reinterpret_cast<const float4*>(ep32 + lr * 36 + 4 * c_lane);
                        if constexpr (DM16) {
                            const __half2 lo = __floats2half2_rn(v4.x, v4.y);
                            const __half2 hi = __floats2half2_rn(v4.z, v4.w);
                            uint2 pk;
                            pk.x = *reinterpret_cast<const uint32_t*>(&lo);
                            pk.y = *reinterpret_cast<const uint32_t*>(&hi);
                            *reinterpret_cast<uint2*>(reinterpret_cast<uint16_t*>(dm) + (size_t) (row0 + r) * kMoeEmbd + col) = pk;
                        } else {
                            *reinterpret_cast<float4*>(dm + (size_t) (row0 + r) * kMoeEmbd + col) = v4;
                        }
                    }
                }
                __syncwarp();
            }
        }
    }
}
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
constexpr int T_Q2_K = (int) strata::quant::Type::Q2_K;
constexpr int T_Q3_K = (int) strata::quant::Type::Q3_K;
static_assert(sizeof(block_q2_K) == 84 && sizeof(block_q3_K) == 110, "K-scalar FP8 MoE block sizes");
__host__ __device__ constexpr bool q4_kscalar_fp8_type(int t) {
    return t == T_Q2_K || t == T_Q3_K || t == T_Q2_0 || t == T_Q4_K || t == T_Q5_K;
}
__host__ __device__ constexpr int q4_f16a_block_bytes(int t) {
    return t == T_Q2_K ? 84 : t == T_Q3_K ? 110 : block_bytes(t);
}
#else
__host__ __device__ constexpr bool q4_kscalar_fp8_type(int) { return false; }
__host__ __device__ constexpr int q4_f16a_block_bytes(int t) { return block_bytes(t); }
#endif
// Prescale signed IQ + K-scalar weights by K_W_SCALE=64.0f before E4M3 conversion so realistic
// small super-scales (d ~ 5e-4..2e-3) stay in E4M3's full-mantissa normal range.
// Strictly excludes T_IQ1_M (whose super-scale d is applied in FP32 on the MMA accumulator).
__host__ __device__ constexpr bool q4_fp8_w_prescale(int t) {
    return q4_kscalar_fp8_type(t) || t == T_IQ2_XXS || t == T_IQ2_XS || t == T_IQ2_S || t == T_IQ3_XXS || t == T_IQ3_S;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
// Aligned 16 B slab reader with blob-edge guard: never casts a 2-byte-aligned block pointer
// (odd 110 B Q3_K or 18 B Q2_0 blocks) to uint32_t*/uint4* and never reads past row_end.
__device__ __forceinline__ uint4 q4_ld16_aligned_guarded(const uint8_t* __restrict__ sp,
                                                         const uint8_t* __restrict__ lo_valid,
                                                         const uint8_t* __restrict__ row_end) {
    if (sp + 16 <= row_end) {
        return __ldg(reinterpret_cast<const uint4*>(sp));
    }
    uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
    const uint8_t* p0 = sp + 0;
    if (p0 >= lo_valid && p0 + 2 <= row_end) w0 |= ld16(p0);
    if (p0 + 2 >= lo_valid && p0 + 4 <= row_end) w0 |= (ld16(p0 + 2) << 16);
    const uint8_t* p1 = sp + 4;
    if (p1 >= lo_valid && p1 + 2 <= row_end) w1 |= ld16(p1);
    if (p1 + 2 >= lo_valid && p1 + 4 <= row_end) w1 |= (ld16(p1 + 2) << 16);
    const uint8_t* p2 = sp + 8;
    if (p2 >= lo_valid && p2 + 2 <= row_end) w2 |= ld16(p2);
    if (p2 + 2 >= lo_valid && p2 + 4 <= row_end) w2 |= (ld16(p2 + 2) << 16);
    const uint8_t* p3 = sp + 12;
    if (p3 >= lo_valid && p3 + 2 <= row_end) w3 |= ld16(p3);
    if (p3 + 2 >= lo_valid && p3 + 4 <= row_end) w3 |= (ld16(p3 + 2) << 16);
    return make_uint4(w0, w1, w2, w3);
}

// Read 16 consecutive bytes (4 uint32_t words) from 2-byte-aligned p (p + 16 <= row_end)
// via aligned 16 B slabs + __funnelshift_r (0 dynamic indexing, 0 local memory).
__device__ __forceinline__ void q4_ld4_slab16(const uint8_t* __restrict__ p,
                                              const uint8_t* __restrict__ row_end,
                                              uint32_t (&out)[4]) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    const uint32_t off = (uint32_t) (addr & 15u);
    const uint8_t* base = reinterpret_cast<const uint8_t*>(addr & ~(uintptr_t) 15u);
    const uint4 v0 = __ldg(reinterpret_cast<const uint4*>(base));
    if (off == 0u) {
        out[0] = v0.x; out[1] = v0.y; out[2] = v0.z; out[3] = v0.w;
        return;
    }
    const uint4 v1 = q4_ld16_aligned_guarded(base + 16, p, row_end);
    uint32_t r0 = v0.x, r1 = v0.y, r2 = v0.z, r3 = v0.w;
    uint32_t r4 = v1.x, r5 = v1.y, r6 = v1.z, r7 = v1.w;
    const uint32_t w0 = off >> 2;
    if (w0 & 2u) { r0 = r2; r1 = r3; r2 = r4; r3 = r5; r4 = r6; r5 = r7; }
    if (w0 & 1u) { r0 = r1; r1 = r2; r2 = r3; r3 = r4; r4 = r5; }
    if (off & 2u) {
        out[0] = __funnelshift_r(r0, r1, 16);
        out[1] = __funnelshift_r(r1, r2, 16);
        out[2] = __funnelshift_r(r2, r3, 16);
        out[3] = __funnelshift_r(r3, r4, 16);
    } else {
        out[0] = r0; out[1] = r1; out[2] = r2; out[3] = r3;
    }
}

// Read 4 consecutive bytes (1 uint32_t word) from 2-byte-aligned p (p + 4 <= row_end)
// via aligned 16 B slab(s) + __funnelshift_r (0 dynamic indexing, 0 local memory).
__device__ __forceinline__ uint32_t q4_ld1_slab16(const uint8_t* __restrict__ p,
                                                  const uint8_t* __restrict__ row_end) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    const uint32_t off = (uint32_t) (addr & 15u);
    const uint8_t* base = reinterpret_cast<const uint8_t*>(addr & ~(uintptr_t) 15u);
    const uint4 v0 = q4_ld16_aligned_guarded(base, p, row_end);
    if (off == 14u) {
        const uint4 v1 = q4_ld16_aligned_guarded(base + 16, p, row_end);
        return __funnelshift_r(v0.w, v1.x, 16);
    }
    uint32_t r0 = v0.x, r1 = v0.y, r2 = v0.z, r3 = v0.w;
    const uint32_t w0 = off >> 2;
    if (w0 & 2u) { r0 = r2; r1 = r3; }
    if (w0 & 1u) { r0 = r1; r1 = r2; }
    return (off & 2u) ? __funnelshift_r(r0, r1, 16) : r0;
}

__device__ __forceinline__ uint32_t q4_q2_byte_to_prmt_sel(uint32_t b) {
    const uint32_t t0 = (b & 0x0Fu) | ((b & 0xF0u) << 4);
    return (t0 & 0x0303u) | ((t0 & 0x0C0Cu) << 2);
}

// Exact integer weight decoder for K-scalar formats (Q2_K, Q3_K, Q2_0, Q4_K, Q5_K) into SMEM wt (int8) + ws (FP32):
//   - Q2_K: q * sc in [0..45] (exact int8, 1x IMUL/4 weights) + ws = {d, pack_u16(m0,m1), -dmin, pack_u16(m2,m3)}
//   - Q2_0: (q - 1) in {-1, 0, +1, +2} (exact int8, 1x PRMT/4 weights) + ws[0] = d
//   - Q3_K: q in {-4..+3} (exact int8, zero (-4)*(-32)=+128 overflow!) + ws[0..3] = d * sc6 per 16-elem sub-block
//   - Q4_K/Q5_K: q in [0..15]/[0..31] (exact int8) + ws[2*uj+0] = d*sc, ws[2*uj+1] = -dmin*mn
template <int WT, int HALF>
__device__ __forceinline__ void q4_kscalar_i8_put_half(const uint8_t* __restrict__ bp,
                                                       const uint8_t* __restrict__ row_end,
                                                       int ib, int ur, int uj,
                                                       uint8_t* __restrict__ wt_buf,
                                                       float* __restrict__ ws_buf,
                                                       int wt_off0) {
    uint4 out_v = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (WT == T_Q2_K) {
        const int n = ib >> 2;
        const int shift = 2 * (ib & 3);
        const uint32_t sc_b = (uint32_t) bp[2 * ib + HALF];
        const uint32_t sc = sc_b & 0xFu;
        const uint32_t mn = sc_b >> 4;
        uint32_t qw[4];
        q4_ld4_slab16(bp + 16 + 32 * n + 16 * HALF, row_end, qw);
#pragma unroll
        for (int k = 0; k < 4; ++k) qw[k] = ((qw[k] >> shift) & 0x03030303u) * sc;
        out_v = make_uint4(qw[0], qw[1], qw[2], qw[3]);
        uint16_t* ws_m = reinterpret_cast<uint16_t*>(ws_buf + ur * 4 + (uj == 0 ? 1 : 3));
        ws_m[HALF] = (uint16_t) mn;
        if constexpr (HALF == 0) {
            if (uj == 0) ws_buf[ur * 4 + 0] = half_at(ld16(bp + 80));
            else ws_buf[ur * 4 + 2] = -half_at(ld16(bp + 82));
        }
    } else if constexpr (WT == T_Q2_0) {
        constexpr uint32_t kQ20Lut = 0x020100FFu;  // {-1, 0, +1, +2} as int8
        const uint32_t q4b = q4_ld1_slab16(bp + 2 + 8 * ib + 4 * HALF, row_end);
        out_v = make_uint4(
            __byte_perm(kQ20Lut, 0u, q4_q2_byte_to_prmt_sel(q4b & 0xFFu)),
            __byte_perm(kQ20Lut, 0u, q4_q2_byte_to_prmt_sel((q4b >> 8) & 0xFFu)),
            __byte_perm(kQ20Lut, 0u, q4_q2_byte_to_prmt_sel((q4b >> 16) & 0xFFu)),
            __byte_perm(kQ20Lut, 0u, q4_q2_byte_to_prmt_sel(q4b >> 24)));
        if constexpr (HALF == 0) {
            if (uj == 0) ws_buf[ur * 4 + 0] = half_at(ld16(bp));
        }
    } else if constexpr (WT == T_Q3_K) {
        const int n = ib >> 2;
        const int shift = 2 * (ib & 3);
        const int is = 2 * ib + HALF;
        const uint32_t lo4 = ((uint32_t) bp[96 + (is & 7)] >> (4 * (is >> 3))) & 0xFu;
        const uint32_t hi2 = ((uint32_t) bp[104 + (is & 3)] >> (2 * (is >> 2))) & 3u;
        const int sc6 = (int) (lo4 | (hi2 << 4)) - 32;
        ws_buf[ur * 4 + 2 * uj + HALF] = half_at(ld16(bp + 108)) * (float) sc6;
        uint32_t qw[4], hm[4];
        q4_ld4_slab16(bp + 32 + 32 * n + 16 * HALF, row_end, qw);
        q4_ld4_slab16(bp + 16 * HALF, row_end, hm);
        uint32_t e[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t c = ((qw[k] >> shift) & 0x03030303u) | (((hm[k] >> ib) & 0x01010101u) << 2);
            // Map unsigned c in [0..7] -> signed (c - 4) in [-4..+3] across all 4 bytes with zero carry.
            e[k] = (c + 0x7C7C7C7Cu) ^ 0x80808080u;
        }
        out_v = make_uint4(e[0], e[1], e[2], e[3]);
    } else if constexpr (WT == T_Q4_K || WT == T_Q5_K) {
        constexpr int QS_OFF = (WT == T_Q4_K) ? 16 : 48;
        const int j64 = ib >> 1;
        const int hi_sh = 4 * (ib & 1);
        if constexpr (HALF == 0) {
            uint32_t sc, mn;
            if (ib < 4) {
                sc = bp[4 + ib] & 63u;
                mn = bp[8 + ib] & 63u;
            } else {
                sc = (bp[8 + ib] & 0xFu) | ((bp[ib] >> 6) << 4);
                mn = (bp[8 + ib] >> 4) | ((bp[4 + ib] >> 6) << 4);
            }
            ws_buf[ur * 4 + 2 * uj + 0] = half_at(ld16(bp)) * (float) sc;
            ws_buf[ur * 4 + 2 * uj + 1] = -(half_at(ld16(bp + 2)) * (float) mn);
        }
        uint32_t qw[4];
        q4_ld4_slab16(bp + QS_OFF + 32 * j64 + 16 * HALF, row_end, qw);
        if constexpr (WT == T_Q5_K) {
            uint32_t hw[4];
            q4_ld4_slab16(bp + 16 + 16 * HALF, row_end, hw);
            out_v = make_uint4(
                ((qw[0] >> hi_sh) & 0x0F0F0F0Fu) | (((hw[0] >> ib) & 0x01010101u) << 4),
                ((qw[1] >> hi_sh) & 0x0F0F0F0Fu) | (((hw[1] >> ib) & 0x01010101u) << 4),
                ((qw[2] >> hi_sh) & 0x0F0F0F0Fu) | (((hw[2] >> ib) & 0x01010101u) << 4),
                ((qw[3] >> hi_sh) & 0x0F0F0F0Fu) | (((hw[3] >> ib) & 0x01010101u) << 4));
        } else {
            out_v = make_uint4(
                (qw[0] >> hi_sh) & 0x0F0F0F0Fu,
                (qw[1] >> hi_sh) & 0x0F0F0F0Fu,
                (qw[2] >> hi_sh) & 0x0F0F0F0Fu,
                (qw[3] >> hi_sh) & 0x0F0F0F0Fu);
        }
    }
    *reinterpret_cast<uint4*>(wt_buf + (HALF == 0 ? wt_off0 : (wt_off0 ^ 16))) = out_v;
}
#endif
#endif



__host__ __device__ constexpr bool q4_iq_type_ok_agx(int t) {
    return t == T_IQ2_XXS || t == T_IQ2_XS || t == T_IQ2_S ||
           t == T_IQ3_XXS || t == T_IQ3_S || t == T_IQ1_M;
}
__host__ inline int agx_query_cc(int& out_dev) noexcept {
    int dev = -1, maj = 0, mn = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64 ||
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&mn, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0;
    }
    out_dev = dev;
    return strata::cc_of(maj, mn);
}
__host__ inline Tables make_tables_agx(const void* scratch, int n_expert) noexcept {
    return tables(const_cast<void*>(scratch), n_expert);
}

static inline bool q4_pf_moe_preempt_active() noexcept { return flags().moe_preempt_nonpersistent; }
__global__ void __launch_bounds__(256, 4)
q4_x16_to_q8s16_kernel(const uint16_t* __restrict__ x16, uint8_t* __restrict__ xa, int64_t nblk64) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int lane = threadIdx.x & 31;
    const int64_t warps_per_blk = (int64_t) (blockDim.x >> 5);
    const int64_t stride = (int64_t) gridDim.x * warps_per_blk;
    for (int64_t w = (int64_t) blockIdx.x * warps_per_blk + (threadIdx.x >> 5); w < nblk64; w += stride) {
        const float r0 = __half2float(__ushort_as_half(x16[w * 64 + lane]));
        const float r1 = __half2float(__ushort_as_half(x16[w * 64 + 32 + lane]));
        const float v0 = isfinite(r0) ? r0 : 0.0f;
        const float v1 = isfinite(r1) ? r1 : 0.0f;
        float a0 = fabsf(v0), a1 = fabsf(v1);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            a0 = fmaxf(a0, __shfl_xor_sync(0xffffffffu, a0, o));
            a1 = fmaxf(a1, __shfl_xor_sync(0xffffffffu, a1, o));
        }
        const float inv0 = (a0 > 0.0f && isfinite(a0)) ? __fdiv_rn(127.0f, a0) : 0.0f;
        const float inv1 = (a1 > 0.0f && isfinite(a1)) ? __fdiv_rn(127.0f, a1) : 0.0f;
        const int c0 = (inv0 != 0.0f) ? max(-127, min(127, __float2int_rn(v0 * inv0))) : 0;
        const int c1 = (inv1 != 0.0f) ? max(-127, min(127, __float2int_rn(v1 * inv1))) : 0;
        uint8_t* out = xa + w * 80;
        out[lane] = (uint8_t) (int8_t) c0;
        out[32 + lane] = (uint8_t) (int8_t) c1;
        // Exact 16-element sums: half-warp XOR (o=8,4,2,1) leaves sum(0..15) in lane 0 and sum(16..31) in lane 16.
        int h0 = c0, h1 = c1;
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            h0 += __shfl_xor_sync(0xffffffffu, h0, o);
            h1 += __shfl_xor_sync(0xffffffffu, h1, o);
        }
        const int s0_hi = __shfl_xor_sync(0xffffffffu, h0, 16);
        const int s1_hi = __shfl_xor_sync(0xffffffffu, h1, 16);
        if (lane == 0) {
            const uint32_t d0_u = __float_as_uint(isfinite(a0) ? __fdiv_rn(a0, 127.0f) : 0.0f);
            const uint32_t d1_u = __float_as_uint(isfinite(a1) ? __fdiv_rn(a1, 127.0f) : 0.0f);
            const uint32_t pk01 = ((uint32_t) (uint16_t) (int16_t) h0) | (((uint32_t) (uint16_t) (int16_t) s0_hi) << 16);
            const uint32_t pk23 = ((uint32_t) (uint16_t) (int16_t) h1) | (((uint32_t) (uint16_t) (int16_t) s1_hi) << 16);
            *reinterpret_cast<uint4*>(out + 64) = make_uint4(d0_u, d1_u, pk01, pk23);
        }
    }
#else
    (void) x16; (void) xa; (void) nblk64;
#endif
}


//   0 extra VRAM/SMEM/MMAs, unified with q4_x16_to_q8s16_kernel kind=2).
__host__ __device__ constexpr size_t q4_kscalar_i8tc_tr128_smem_bytes() {
    constexpr size_t wt_b = (size_t) 2 * 128 * 64;     // 16,384 B
    constexpr size_t ws_b = (size_t) 2 * 128 * 16;     //  4,096 B
    constexpr size_t aq_b = (size_t) 2 * 128 * 64;     // 16,384 B
    constexpr size_t am_b = (size_t) 2 * 128 * 16;     //  4,096 B
    constexpr size_t ps_b = (((size_t) (kBatchRoom + 1) * sizeof(int32_t)) + 15u) & ~(size_t) 15u;  // 2,064 B
    return wt_b + ws_b + aq_b + am_b + ps_b;           // 43,024 B (42.02 KiB <= 48 KiB -> 2 CTAs/SM!)
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
template <int WW>
__device__ __forceinline__ void down_epilogue_coalesced_split64(
    uint8_t* __restrict__ smem_base, float* __restrict__ dm, const float (&acc)[4][4][4],
    int row0, int nrows, int rbase) {
    static_assert((kMoeEmbd & 7) == 0, "down_epilogue_coalesced_split64 requires kMoeEmbd % 8 == 0");
    const int ep_tid = threadIdx.x;
    const int ep_lane = ep_tid & 31;
    const int ep_warp = ep_tid >> 5;
    const int ep_g = ep_lane >> 2;
    const int ep_tig = ep_lane & 3;
    const int ep_wf = ep_warp % WW;
    const int ep_nb0 = 16 * (ep_warp / WW);
    float* ep32 = reinterpret_cast<float*>(smem_base + ep_warp * kDownEpBytes);
    const int col_base = rbase + 64 * ep_wf;
    const int c_lane = ep_lane & 7;
    const int r_off = ep_lane >> 3;
#pragma unroll
    for (int n = 0; n < 4; ++n) {
        const int rbase_n = 64 * (n >> 1) + ep_nb0 + 8 * (n & 1);
        if (rbase_n < nrows) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
#pragma unroll
                for (int ii = 0; ii < 2; ++ii) {
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const int c = 16 * ii + 8 * (q >> 1) + ep_g;
                        const int r = 2 * ep_tig + (q & 1);
                        ep32[r * 36 + c] = acc[2 * p + ii][n][q];
                    }
                }
                __syncwarp();
#pragma unroll
                for (int s = 0; s < 2; ++s) {
                    const int r = 4 * s + r_off;
                    const int gr = rbase_n + r;
                    if (gr < nrows) {
                        *reinterpret_cast<float4*>(dm + (size_t) (row0 + gr) * D_ROWS_N + col_base + 32 * p + 4 * c_lane) =
                            *reinterpret_cast<const float4*>(ep32 + r * 36 + 4 * c_lane);
                    }
                }
                __syncwarp();
            }
        }
    }
}
#endif

template <int WT, bool GU>
__global__ void __launch_bounds__(256, 2)
native_kscalar_i8tc_tr128_kernel(const WideBatch b, const NativeGeom geo, const Tables tb, const uint8_t* __restrict__ act_u8,
                                 const int32_t* __restrict__ src, uint8_t* __restrict__ out, float* __restrict__ dm) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int NT = 256, WW = 2, WR = 128, TR = 128, WLD_E8 = 64, AB_E8 = 64;
    constexpr int WT_BYTES = WR * WLD_E8;      //  8,192 B (2x = 16 KiB)
    constexpr int WS_FLOATS = WR * 4;          //    512 floats = 2,048 B (2x = 4 KiB)
    constexpr int ACT_HALF = 64 * AB_E8;       //  4,096 B
    constexpr int ACT_STAGE = 2 * ACT_HALF;    //  8,192 B (2x = 16 KiB)
    constexpr int META_HALF = 64 * 16;         //  1,024 B
    constexpr int META_STAGE = 2 * META_HALF;  //  2,048 B (2x = 4 KiB)
    constexpr int OFF_WS = 2 * WT_BYTES;
    constexpr int OFF_AQ = OFF_WS + 2 * WS_FLOATS * 4;
    constexpr int OFF_AM = OFF_AQ + 2 * ACT_STAGE;
    constexpr int OFF_PS = OFF_AM + 2 * META_STAGE;
    constexpr int NS = (GU ? GU_ROWS_K : D_ROWS_K) / 64;
    constexpr int NFB = (GU ? GU_ROWS_N : D_ROWS_N) / WR;
    constexpr bool IS_BLK64 = (WT == T_Q2_0);
    constexpr int BS = q4_f16a_block_bytes(WT);
    static_assert(kBatchRoom <= 512, "tr128 pair_ps scan assumes kBatchRoom <= 512");
    static_assert((size_t) (NT / 32) * kDownEpBytes <= (size_t) OFF_PS,
                  "down epilogue scratch overlaps tr128 pair_ps");

    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* const wt_base = smem;
    float*   const ws_base = reinterpret_cast<float*>(smem + OFF_WS);
    uint8_t* const aq_base = smem + OFF_AQ;
    uint8_t* const am_base = smem + OFF_AM;
    int32_t* const pair_ps = reinterpret_cast<int32_t*>(smem + OFF_PS);

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, tig = lane & 3;
    const int wf = warp % WW, nb0 = 16 * (warp / WW);
    const int ur = tid >> 1, uj = tid & 1;
    const int dr = tid >> 2, dq = tid & 3;

    // Build exact contiguous prefix sum of 128-row paired tiles per expert in [b.e0, b.e1) using wt_base as scratch.
    const int n_exp = b.e1 - b.e0;
    int32_t* scan_tmp = reinterpret_cast<int32_t*>(wt_base);
#pragma unroll
    for (int c = 0; c < 2; ++c) {
        const int idx = c * NT + tid;
        int32_t v = (idx < n_exp) ? ((tb.off[b.e0 + idx + 1] - tb.off[b.e0 + idx] + (TR - 1)) >> 7) : 0;
        int32_t inc = v;
#pragma unroll
        for (int off_s = 1; off_s < 32; off_s <<= 1) {
            const int32_t up = __shfl_up_sync(0xffffffffu, inc, off_s);
            if (lane >= off_s) inc += up;
        }
        if (lane == 31) scan_tmp[c * 8 + warp] = inc;
        if (idx < n_exp) scan_tmp[16 + idx] = inc - v;
    }
    __syncthreads();
    if (tid < 16) {
        const int32_t wv = scan_tmp[tid];
        int32_t winc = wv;
#pragma unroll
        for (int off_s = 1; off_s < 16; off_s <<= 1) {
            const int32_t up = __shfl_up_sync(0x0000ffffu, winc, off_s);
            if (tid >= off_s) winc += up;
        }
        scan_tmp[tid] = winc - wv;
        if (tid == 15) pair_ps[n_exp] = winc;
    }
    __syncthreads();
#pragma unroll
    for (int c = 0; c < 2; ++c) {
        const int idx = c * NT + tid;
        if (idx < n_exp) pair_ps[idx] = scan_tmp[c * 8 + warp] + scan_tmp[16 + idx];
    }
    __syncthreads();

    const int nwork = pair_ps[n_exp] * NFB;
    const int wt_off0 = ur * WLD_E8 + 16 * ((2 * uj) ^ ((ur >> 1) & 3));
    const int act_dst_off = dr * AB_E8 + 16 * (dq ^ ((dr >> 1) & 3));
    const int lm = lane >> 3, l8 = lane & 7;
    const int swiz_l8 = l8 >> 1;
    const int a_off0 = (64 * wf + 8 * (lm & 1) + l8) * WLD_E8 + 16 * ((lm >> 1) ^ swiz_l8);
    const int b_off0 = (nb0 + 8 * (lm >> 1) + l8) * AB_E8 + 16 * ((lm & 1) ^ swiz_l8);
    constexpr size_t ROW_BYTES = (size_t) NS * 80u;

    for (int work = blockIdx.x; work < nwork; work += gridDim.x) {
        const int pair_idx = work / NFB;
        const int fb = work - pair_idx * NFB;
        int lo = 0, hi = n_exp;
        while (lo + 1 < hi) {
            const int mid = (lo + hi) >> 1;
            if (pair_ps[mid] <= pair_idx) lo = mid;
            else hi = mid;
        }
        const int e = b.e0 + lo;
        const int row0 = tb.off[e] + (pair_idx - pair_ps[lo]) * TR;
        const int nrows = min(TR, tb.off[e + 1] - row0);
        const bool has_hi = nrows > 64;
        const uint8_t* blob = b.blob[lo];
        const uint8_t* wrow = GU ? blob + ((ur & 8) ? geo.up_off : 0) +
                                       (size_t) (fb * (WR / 2) + 8 * (ur >> 4) + (ur & 7)) * geo.gu_row
                                 : blob + geo.down_off + (size_t) (fb * WR + ur) * geo.d_row;

        auto unit = [&](int s) -> const uint8_t* {
            if constexpr (IS_BLK64) return wrow + (size_t) s * BS;
            else return wrow + (size_t) (s >> 2) * BS;
        };
        auto sub = [&](int s) -> int {
            if constexpr (IS_BLK64) return uj;
            else return 2 * (s & 3) + uj;
        };
        auto prefetch_sb = [&](int sb) {
            if constexpr (IS_BLK64) {
                if (sb * 4 >= NS) return;
                const uint8_t* p = wrow + (size_t) (sb * 4) * BS;
                pf_l2(p);
                pf_l2(p + 64);
            } else {
                if (sb >= NS / 4) return;
                const uint8_t* p = wrow + (size_t) sb * BS;
                pf_l2(p);
                if (BS > 64) pf_l2(p + 64);
                if (BS > 128) pf_l2(p + 128);
            }
        };
        constexpr int PF = 2;
        if constexpr (GU) {
            if (uj == 0) { prefetch_sb(0); prefetch_sb(1); }
        } else if (uj == 0) {
            for (int o = 0; o < geo.d_row + 127; o += 256) pf_l2(wrow + min(o, (int) geo.d_row - 1));
        }

        const int sr_lo = dr < nrows ? (GU ? src[row0 + dr] : (row0 + dr)) : -1;
        const uint8_t* act_row_lo = sr_lo >= 0 ? (act_u8 + (size_t) sr_lo * ROW_BYTES) : nullptr;
        const int sr_hi = (has_hi && (64 + dr) < nrows) ? (GU ? src[row0 + 64 + dr] : (row0 + 64 + dr)) : -1;
        const uint8_t* act_row_hi = sr_hi >= 0 ? (act_u8 + (size_t) sr_hi * ROW_BYTES) : nullptr;

        auto load_act = [&](int s) {
            const int buf = s & 1;
            uint8_t* dst_q0 = aq_base + buf * ACT_STAGE + act_dst_off;
            uint8_t* dst_m0 = am_base + buf * META_STAGE + dr * 16;
            if (act_row_lo != nullptr) {
                const uint8_t* blk = act_row_lo + (size_t) s * 80u;
                cp16(dst_q0, blk + dq * 16);
                if (dq == 0) cp16(dst_m0, blk + 64);
            } else {
                *reinterpret_cast<uint4*>(dst_q0) = make_uint4(0u, 0u, 0u, 0u);
                if (dq == 0) *reinterpret_cast<uint4*>(dst_m0) = make_uint4(0u, 0u, 0u, 0u);
            }
            if (has_hi) {
                uint8_t* dst_q1 = dst_q0 + ACT_HALF;
                uint8_t* dst_m1 = dst_m0 + META_HALF;
                if (act_row_hi != nullptr) {
                    const uint8_t* blk = act_row_hi + (size_t) s * 80u;
                    cp16(dst_q1, blk + dq * 16);
                    if (dq == 0) cp16(dst_m1, blk + 64);
                } else {
                    *reinterpret_cast<uint4*>(dst_q1) = make_uint4(0u, 0u, 0u, 0u);
                    if (dq == 0) *reinterpret_cast<uint4*>(dst_m1) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        };
        auto put_ks = [&](auto tag_h, int s_stage, int buf) {
            constexpr int H = decltype(tag_h)::value;
            const uint8_t* rend = wrow + (GU ? geo.gu_row : geo.d_row);
            q4_kscalar_i8_put_half<WT, H>(unit(s_stage), rend, sub(s_stage), ur, uj,
                                          wt_base + buf * WT_BYTES, ws_base + buf * WS_FLOATS, wt_off0);
        };

        load_act(0);
        cp_commit();
        put_ks(std::integral_constant<int, 0>{}, 0, 0);
        put_ks(std::integral_constant<int, 1>{}, 0, 0);

        float acc[4][4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int n = 0; n < 4; ++n)
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[i][n][q] = 0.0f;

#pragma unroll 1
        for (int s = 0; s < NS; ++s) {
            cp_wait<0>();
            __syncthreads();
            if (s + 1 < NS) {
                load_act(s + 1);
                cp_commit();
            }
            if constexpr (GU) {
                if ((s & 3) == 0 && uj == 0) prefetch_sb((s >> 2) + PF);
            }
            const int cur_buf = s & 1;

            // Unified TR=128 i-outer mma_half(0..1) across all 5 K-scalar formats (Q2_K, Q2_0, Q3_K, Q4_K, Q5_K):
            // - Reuses each weight ldsm4 across all 4 token-tile slots (4x fewer weight ldsm4)
            // - Q2_K: exact q*sc in [0..45] mma32 + PRMT+DP2A per-16-elem s16 subtraction (0 I2F)
            // - Q2_0: exact int8 {-1,0,+1,+2} mma32 + per-32 blk32 activation scale
            // - Q3_K: NEVER pre-scales q*sc into int8 ((-4)*(-32)=+128 wraps) -> exact mma16 per 16 elems
            // - Q4_K / Q5_K: exact int8 mma32 + paired s16 min subtraction
            // -> 0 stack/local spills across all 10 templates on BOTH sm_89 and sm_86!
            auto mma_half = [&](auto tag_h) {
                constexpr int H = decltype(tag_h)::value;
                if (nb0 >= nrows) return;
                const bool on1 = (nb0 + 8) < nrows;
                const bool on2 = (64 + nb0) < nrows;
                const bool on3 = (64 + nb0 + 8) < nrows;
                const uint8_t* W = wt_base + cur_buf * WT_BYTES + (a_off0 ^ (H * 32));
                const float* Sbuf = ws_base + cur_buf * WS_FLOATS;
                const uint8_t* Abuf0 = aq_base + cur_buf * ACT_STAGE;
                const uint8_t* Mbuf0 = am_base + cur_buf * META_STAGE;
                uint32_t bq0[4], bq1[4];
                ldsm4(bq0, Abuf0 + (b_off0 ^ (H * 32)));
                if (on2) ldsm4(bq1, Abuf0 + ACT_HALF + (b_off0 ^ (H * 32)));
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    uint32_t a[4];
                    ldsm4(a, W + 16 * i * WLD_E8);
                    const int ra = 64 * wf + 16 * i + g;
                    const int rb = ra + 8;
                    if constexpr (WT == T_Q2_K) {
                        const float dwa = Sbuf[ra * 4 + 0];
                        const float nma = Sbuf[ra * 4 + 2];
                        const uint32_t mpa = __byte_perm(__float_as_uint(Sbuf[ra * 4 + (H == 0 ? 1 : 3)]), 0u, 0x4420u);
                        auto flush_q2k = [&](int n_slot, const uint8_t* Mbuf, int tr0, uint32_t b0, uint32_t b1) {
                            int d[4];
                            mma32(d, a, b0, b1);
                            const uint4 m0 = *reinterpret_cast<const uint4*>(Mbuf + tr0 * 16);
                            const uint4 m1 = *reinterpret_cast<const uint4*>(Mbuf + (tr0 + 1) * 16);
                            const float dx0 = __uint_as_float(H == 0 ? m0.x : m0.y);
                            const float dx1 = __uint_as_float(H == 0 ? m1.x : m1.y);
                            const uint32_t sp0 = (H == 0) ? m0.z : m0.w;
                            const uint32_t sp1 = (H == 0) ? m1.z : m1.w;
                            int ms = MAGIC;
                            asm("dp2a.lo.s32.u32 %0, %1, %2, %0;" : "+r"(ms) : "r"(sp0), "r"(mpa));
                            acc[i][n_slot][0] = fmaf(dx0, fmaf(nma, dotf(ms), dwa * dotf(d[0])), acc[i][n_slot][0]);
                            ms = MAGIC;
                            asm("dp2a.lo.s32.u32 %0, %1, %2, %0;" : "+r"(ms) : "r"(sp1), "r"(mpa));
                            acc[i][n_slot][1] = fmaf(dx1, fmaf(nma, dotf(ms), dwa * dotf(d[1])), acc[i][n_slot][1]);
                            const float dwb = Sbuf[rb * 4 + 0];
                            const float nmb = Sbuf[rb * 4 + 2];
                            const uint32_t mpb = __byte_perm(__float_as_uint(Sbuf[rb * 4 + (H == 0 ? 1 : 3)]), 0u, 0x4420u);
                            ms = MAGIC;
                            asm("dp2a.lo.s32.u32 %0, %1, %2, %0;" : "+r"(ms) : "r"(sp0), "r"(mpb));
                            acc[i][n_slot][2] = fmaf(dx0, fmaf(nmb, dotf(ms), dwb * dotf(d[2])), acc[i][n_slot][2]);
                            ms = MAGIC;
                            asm("dp2a.lo.s32.u32 %0, %1, %2, %0;" : "+r"(ms) : "r"(sp1), "r"(mpb));
                            acc[i][n_slot][3] = fmaf(dx1, fmaf(nmb, dotf(ms), dwb * dotf(d[3])), acc[i][n_slot][3]);
                        };
                        flush_q2k(0, Mbuf0, nb0 + 2 * tig, bq0[0], bq0[1]);
                        if (on1) flush_q2k(1, Mbuf0, nb0 + 8 + 2 * tig, bq0[2], bq0[3]);
                        if (on2) {
                            flush_q2k(2, Mbuf0 + META_HALF, nb0 + 2 * tig, bq1[0], bq1[1]);
                            if (on3) flush_q2k(3, Mbuf0 + META_HALF, nb0 + 8 + 2 * tig, bq1[2], bq1[3]);
                        }
                    } else if constexpr (WT == T_Q2_0) {
                        const float dwa = Sbuf[ra * 4 + 0];
                        const float dwb = Sbuf[rb * 4 + 0];
                        auto flush_q20 = [&](int n_slot, const uint8_t* Mbuf, int tr0, uint32_t b0, uint32_t b1) {
                            int d[4];
                            mma32(d, a, b0, b1);
                            const float dx0 = *reinterpret_cast<const float*>(Mbuf + tr0 * 16 + (H == 0 ? 0 : 4));
                            const float dx1 = *reinterpret_cast<const float*>(Mbuf + (tr0 + 1) * 16 + (H == 0 ? 0 : 4));
                            acc[i][n_slot][0] = fmaf(dwa * dx0, dotf(d[0]), acc[i][n_slot][0]);
                            acc[i][n_slot][1] = fmaf(dwa * dx1, dotf(d[1]), acc[i][n_slot][1]);
                            acc[i][n_slot][2] = fmaf(dwb * dx0, dotf(d[2]), acc[i][n_slot][2]);
                            acc[i][n_slot][3] = fmaf(dwb * dx1, dotf(d[3]), acc[i][n_slot][3]);
                        };
                        flush_q20(0, Mbuf0, nb0 + 2 * tig, bq0[0], bq0[1]);
                        if (on1) flush_q20(1, Mbuf0, nb0 + 8 + 2 * tig, bq0[2], bq0[3]);
                        if (on2) {
                            flush_q20(2, Mbuf0 + META_HALF, nb0 + 2 * tig, bq1[0], bq1[1]);
                            if (on3) flush_q20(3, Mbuf0 + META_HALF, nb0 + 8 + 2 * tig, bq1[2], bq1[3]);
                        }
                    } else {
                        const float sa0 = Sbuf[ra * 4 + 2 * H + 0];
                        const float sa1 = Sbuf[ra * 4 + 2 * H + 1];
                        const float sb0 = Sbuf[rb * 4 + 2 * H + 0];
                        const float sb1 = Sbuf[rb * 4 + 2 * H + 1];
                        auto flush_nn = [&](int n_slot, const uint8_t* Mbuf, int tr0, uint32_t b0, uint32_t b1) {
                            const uint4 m0 = *reinterpret_cast<const uint4*>(Mbuf + tr0 * 16);
                            const uint4 m1 = *reinterpret_cast<const uint4*>(Mbuf + (tr0 + 1) * 16);
                            const float dx0 = __uint_as_float(H == 0 ? m0.x : m0.y);
                            const float dx1 = __uint_as_float(H == 0 ? m1.x : m1.y);
                            if constexpr (WT == T_Q3_K) {
                                int d0[4], d1[4];
                                mma16(d0, a[0], a[1], b0);
                                mma16(d1, a[2], a[3], b1);
                                acc[i][n_slot][0] = fmaf(sa1 * dx0, dotf(d1[0]), fmaf(sa0 * dx0, dotf(d0[0]), acc[i][n_slot][0]));
                                acc[i][n_slot][1] = fmaf(sa1 * dx1, dotf(d1[1]), fmaf(sa0 * dx1, dotf(d0[1]), acc[i][n_slot][1]));
                                acc[i][n_slot][2] = fmaf(sb1 * dx0, dotf(d1[2]), fmaf(sb0 * dx0, dotf(d0[2]), acc[i][n_slot][2]));
                                acc[i][n_slot][3] = fmaf(sb1 * dx1, dotf(d1[3]), fmaf(sb0 * dx1, dotf(d0[3]), acc[i][n_slot][3]));
                            } else {  // T_Q4_K / T_Q5_K
                                const uint32_t sp0 = (H == 0) ? m0.z : m0.w;
                                const uint32_t sp1 = (H == 0) ? m1.z : m1.w;
                                const int qs0 = (int) (int16_t) (sp0 & 0xFFFFu) + (int) (int16_t) (sp0 >> 16);
                                const int qs1 = (int) (int16_t) (sp1 & 0xFFFFu) + (int) (int16_t) (sp1 >> 16);
                                const float sx0 = dx0 * dotf(MAGIC + qs0);
                                const float sx1 = dx1 * dotf(MAGIC + qs1);
                                int d[4];
                                mma32(d, a, b0, b1);
                                acc[i][n_slot][0] = fmaf(sa1, sx0, fmaf(sa0 * dx0, dotf(d[0]), acc[i][n_slot][0]));
                                acc[i][n_slot][1] = fmaf(sa1, sx1, fmaf(sa0 * dx1, dotf(d[1]), acc[i][n_slot][1]));
                                acc[i][n_slot][2] = fmaf(sb1, sx0, fmaf(sb0 * dx0, dotf(d[2]), acc[i][n_slot][2]));
                                acc[i][n_slot][3] = fmaf(sb1, sx1, fmaf(sb0 * dx1, dotf(d[3]), acc[i][n_slot][3]));
                            }
                        };
                        flush_nn(0, Mbuf0, nb0 + 2 * tig, bq0[0], bq0[1]);
                        if (on1) flush_nn(1, Mbuf0, nb0 + 8 + 2 * tig, bq0[2], bq0[3]);
                        if (on2) {
                            flush_nn(2, Mbuf0 + META_HALF, nb0 + 2 * tig, bq1[0], bq1[1]);
                            if (on3) flush_nn(3, Mbuf0 + META_HALF, nb0 + 8 + 2 * tig, bq1[2], bq1[3]);
                        }
                    }
                }
            };
            mma_half(std::integral_constant<int, 0>{});
            if (s + 1 < NS) put_ks(std::integral_constant<int, 0>{}, s + 1, (s + 1) & 1);
            mma_half(std::integral_constant<int, 1>{});
            if (s + 1 < NS) put_ks(std::integral_constant<int, 1>{}, s + 1, (s + 1) & 1);
        }

        __syncthreads();
        if constexpr (GU) {
            // Fused SwiGLU + per-32 blk32 Q8_1+s16 quantization via dead smem[0..32768] (disjoint from pair_ps at OFF_PS=40960).
            // Staging h[128][64] releases all 64 acc registers immediately (0 spills!) and enables coalesced 32B + uint4 STG.128 stores.
            static_assert((size_t) TR * 64 * sizeof(float) <= (size_t) OFF_PS,
                          "GU ep_h[128][64] overlaps tr128 pair_ps");
            float (*ep_h)[64] = reinterpret_cast<float (*)[64]>(smem);
            if (nb0 < nrows) {
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const int rbase_n = 64 * (n >> 1) + nb0 + 8 * (n & 1);
                    if (rbase_n >= nrows) continue;
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int r = rbase_n + 2 * tig + c;
                        if (r < nrows) {
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                const float gv = acc[i][n][c];
                                const float uv = acc[i][n][2 + c];
                                const float hv = __fdiv_rn(gv, 1.0f + __expf(-gv)) * uv;
                                ep_h[r][32 * wf + 8 * i + g] = isfinite(hv) ? hv : 0.0f;
                            }
                        }
                    }
                }
            }
            __syncthreads();
            constexpr size_t H_ROW_BYTES = (size_t) (D_ROWS_K / 64) * 80u;
            for (int r = warp; r < nrows; r += 8) {
                const float v0 = ep_h[r][lane];
                const float v1 = ep_h[r][32 + lane];
                float a0 = fabsf(v0), a1 = fabsf(v1);
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    a0 = fmaxf(a0, __shfl_xor_sync(0xffffffffu, a0, o));
                    a1 = fmaxf(a1, __shfl_xor_sync(0xffffffffu, a1, o));
                }
                const float inv0 = (a0 > 0.0f && isfinite(a0)) ? __fdiv_rn(127.0f, a0) : 0.0f;
                const float inv1 = (a1 > 0.0f && isfinite(a1)) ? __fdiv_rn(127.0f, a1) : 0.0f;
                const int q0 = (inv0 != 0.0f) ? max(-127, min(127, __float2int_rn(v0 * inv0))) : 0;
                const int q1 = (inv1 != 0.0f) ? max(-127, min(127, __float2int_rn(v1 * inv1))) : 0;
                uint8_t* hblk = out + (size_t) (row0 + r) * H_ROW_BYTES + (size_t) fb * 80u;
                hblk[lane] = (uint8_t) (int8_t) q0;
                hblk[32 + lane] = (uint8_t) (int8_t) q1;
                int h0 = q0, h1 = q1;
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) {
                    h0 += __shfl_xor_sync(0xffffffffu, h0, o);
                    h1 += __shfl_xor_sync(0xffffffffu, h1, o);
                }
                const int s0_hi = __shfl_xor_sync(0xffffffffu, h0, 16);
                const int s1_hi = __shfl_xor_sync(0xffffffffu, h1, 16);
                if (lane == 0) {
                    const uint32_t d0_u = __float_as_uint(isfinite(a0) ? __fdiv_rn(a0, 127.0f) : 0.0f);
                    const uint32_t d1_u = __float_as_uint(isfinite(a1) ? __fdiv_rn(a1, 127.0f) : 0.0f);
                    const uint32_t pk01 = ((uint32_t) (uint16_t) (int16_t) h0) | (((uint32_t) (uint16_t) (int16_t) s0_hi) << 16);
                    const uint32_t pk23 = ((uint32_t) (uint16_t) (int16_t) h1) | (((uint32_t) (uint16_t) (int16_t) s1_hi) << 16);
                    *reinterpret_cast<uint4*>(hblk + 64) = make_uint4(d0_u, d1_u, pk01, pk23);
                }
            }
            __syncthreads();
        } else {
            if (nb0 < nrows) down_epilogue_coalesced_split64<2>(smem, dm, acc, row0, nrows, fb * WR);
            __syncthreads();
        }
    }
#else
    (void) b; (void) geo; (void) tb; (void) act_u8; (void) src; (void) out; (void) dm;
#endif
}

// STRATA_QWEN4_PF_MOE_IQ3_I8TC=1|2 (opt-in under STRATA_Q4_OPT, default 0, unified sm_80+ [sm_86 + sm_89]):
// IQ3_I8TC-v4: NT=512 (16 warps, 1 CTA/SM), TR=128, WR=128, WW=2, unified planar Q8_64 INT8 Tensor Core (IMMA.16832.S8.S8)
// MoE prefill kernel for IQ3_XXS and IQ3_S:
// - Both formats are exact signed int8 (min == 0, 1 fp16 super-scale d per K=256, 4-bit unsigned sub-scales s4 -> exact
//   5-bit odd integer sc5 = 2*s4 + 1 in {1,3..31} per k=32 sub-block; IQ3_XXS codebook bytes are all even in {4..62} so
//   sgrid is pre-halved >> 1 on CTA entry with d_sb = 0.5*d -> |q| <= 31; IQ3_S uses raw grid |q| <= 15 with d_sb = d).
// - Eliminates TR=64 Poisson(64) tail tile tax (256 tiles vs 381 at T=2048x8 -> 1.00x weight DRAM reads & decodes):
//   * 16 warps (4 warps/sub-core, 1 CTA/SM, 38.4/39.4 KiB SMEM leaving 36 KiB L1 cache): each warp owns only 16 token rows
//     (32 float acc regs, ZERO sb_acc[32] array -> true min reg floor 109..112 <= 128, STACK=0 LOCAL=0 on sm_86 & sm_89).
//   * Each thread decodes only 16 weights (1 uint4, warp-uniform uh = warp & 1 -> 2 signed8, 4 sgrid LDS, 1 STS.128, 0 H0/H1
//     split) and issues 1 cp.async.cg 16B activation load (0 has_hi branch, zero-filled tail rows -> 0 WARPSYNC in hot loop).
//   * Unified planar Q8_64 (1 fp32 scale per K=64 = 68 B/64 <= 80 B act_bytes()) for BOTH GU and fused Down: merges both k=32
//     IMMA.16832 halves in exact int32 (sca0*d0 + sca1*d1, worst 7.81M << INT32_MAX [275x IQ3_XXS / 568x IQ3_S margin], 0 loss)
//     with ONE FP32 rescale per K=64 stage (~401-ins hot loop, every non-TC pipe strictly below 256-cyc IMMA roof).
// - Retains symbol name native_iq3_i8tc_tr128_kernel so CMake's --require-zero-spills-for regex keeps enforcing STACK=0 LOCAL=0.
__host__ __device__ constexpr size_t q4_q8_64_planar_bytes(int64_t rows, int64_t cols) {
    return (size_t) rows * (size_t) cols + (size_t) rows * (size_t) (cols / 64) * sizeof(float);

}
__host__ __device__ constexpr size_t q4_iq3_i8tc_tr128_smem_bytes(int t) {
    constexpr size_t wt_b = (size_t) 2 * 128 * 64;     // 16,384 B
    constexpr size_t aq_b = (size_t) 2 * 128 * 64;     // 16,384 B (TR=128)
    constexpr size_t wd_b = (size_t) 2 * 128 * 4;      //  1,024 B (1 fp32 super-block scale d_sb per row)
    constexpr size_t ws_b = (size_t) 2 * 128 * 2;      //    512 B (uint8_t sc5[2] per row)
    constexpr size_t am_b = (size_t) 2 * 128 * 4;      //  1,024 B (1 fp32 Q8_64 scale per token row)
    // wt + aq + wd + ws + am = 35,328 B >= ep_h[128][68] (34,816 B, 0-way bank conflict) and down epilogue (18,432 B).
    const size_t grid_b = (size_t) grid_bytes(t);      //  1,024 B (IQ3_XXS) / 2,048 B (IQ3_S)
    constexpr size_t ps_b = (((size_t) (kBatchRoom + 1) * sizeof(int32_t)) + 15u) & ~(size_t) 15u;  // 2,064 B (512 experts)
    return wt_b + aq_b + wd_b + ws_b + am_b + grid_b + ps_b;  // 38,416 B / 39,440 B <= 48 KiB
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void q4_cp4(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)),
                 "l"(src));
}
// Exact int32 IMMA.16832.S8.S8 with C = {0,0,0,0} (RZ) for exact K=64 paired-sub-block integer accumulation.
__device__ __forceinline__ void q4_mma32_s32(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0));
}
// Fast branchless bytewise two's complement for 8 nonzero grid bytes (IQ3_XXS halved in 2..31, IQ3_S in 1..15 -> zero carry).
// Replaces emulated __vcmpne4/__vsub4 on sm_80+ with 1 IMAD + 4 INT32 ops per 4 bytes.
__device__ __forceinline__ void q4_signed8_fast(uint32_t gx, uint32_t gy, uint32_t s8, uint32_t& qx, uint32_t& qy) {
    const uint32_t c0 = ((s8 & 15u) * 0x00204081u) & 0x01010101u;
    const uint32_t m0 = (c0 << 8) - c0;
    qx = (gx ^ m0) + c0;
    const uint32_t c1 = (((s8 >> 4) & 15u) * 0x00204081u) & 0x01010101u;
    const uint32_t m1 = (c1 << 8) - c1;
    qy = (gy ^ m1) + c1;
}
__device__ __forceinline__ void q4_signed8_parity(uint32_t gx, uint32_t gy, uint32_t s7, uint32_t& qx, uint32_t& qy) {
    const uint32_t s7m = s7 & 127u;
    const uint32_t v = s7m ^ ((__popc(s7m) & 1u) << 7);
    q4_signed8_fast(gx, gy, v, qx, qy);
}
template <int WT, int NP_IQ>
__device__ __forceinline__ void q4_iq3_512_issue(const uint8_t* __restrict__ bp, int ib, int uh, bool load_d,
                                                 uint32_t (&pc)[NP_IQ]) {
    static_assert(WT == T_IQ3_XXS || WT == T_IQ3_S, "q4_iq3_512_issue supports T_IQ3_XXS and T_IQ3_S only");
    pc[0] = *(const uint16_t*) (bp + 2 + 8 * ib + 4 * uh);
    pc[1] = *(const uint16_t*) (bp + 4 + 8 * ib + 4 * uh);
    if constexpr (WT == T_IQ3_XXS) {
        pc[2] = *(const uint16_t*) (bp + 66 + 4 * ib);
        pc[3] = *(const uint16_t*) (bp + 68 + 4 * ib);
        if (load_d) pc[4] = *(const uint16_t*) (bp);
    } else {  // T_IQ3_S
        pc[2] = *(const uint16_t*) (bp + 74 + 4 * ib + 2 * uh);
        pc[3] = (uint32_t) bp[66 + ib];
        if (load_d) pc[4] = *(const uint16_t*) (bp);
        if (uh == 0) pc[5] = (uint32_t) bp[106 + (ib >> 1)];
    }
}
template <int WT, int NP_IQ>
__device__ __forceinline__ void q4_iq3_512_put(const uint32_t (&pc)[NP_IQ], int ur, int uj, int uh, bool store_d,
                                               const uint8_t* __restrict__ sgrid,
                                               uint8_t* __restrict__ wt_buf, uint8_t* __restrict__ ws_sc_buf,
                                               float* __restrict__ ws_d_buf, int wt_off) {
    const uint32_t* g = reinterpret_cast<const uint32_t*>(sgrid);
    const uint32_t ww = pc[0] | (pc[1] << 16);
    uint32_t q0 = 0, q1 = 0, q2 = 0, q3 = 0;
    if constexpr (WT == T_IQ3_XXS) {
        const uint32_t s14 = uh ? ((pc[2] >> 14) | (pc[3] << 2)) : pc[2];
        q4_signed8_parity(g[ww & 255u], g[(ww >> 8) & 255u], s14, q0, q1);
        q4_signed8_parity(g[(ww >> 16) & 255u], g[ww >> 24], s14 >> 7, q2, q3);
        if (uh == 0) {
            ws_sc_buf[ur * 2 + uj] = (uint8_t) ((pc[3] >> 11) | 1u);
            if (store_d) ws_d_buf[ur] = half_at(pc[4]) * 0.5f;
        }
    } else {  // T_IQ3_S
        const uint32_t qh4 = uh ? (pc[3] >> 4) : pc[3];
        const uint32_t sg2 = pc[2];
        const uint32_t i0 = (ww & 255u) | ((qh4 << 8) & 256u);
        const uint32_t i1 = ((ww >> 8) & 255u) | ((qh4 << 7) & 256u);
        const uint32_t i2 = ((ww >> 16) & 255u) | ((qh4 << 6) & 256u);
        const uint32_t i3 = (ww >> 24) | ((qh4 << 5) & 256u);
        q4_signed8_fast(g[i0], g[i1], sg2, q0, q1);
        q4_signed8_fast(g[i2], g[i3], sg2 >> 8, q2, q3);
        if (uh == 0) {
            ws_sc_buf[ur * 2 + uj] = (uint8_t) ((((pc[5] >> (4 * uj)) & 15u) << 1) | 1u);
            if (store_d) ws_d_buf[ur] = half_at(pc[4]);
        }
    }
    *reinterpret_cast<uint4*>(wt_buf + wt_off) = make_uint4(q0, q1, q2, q3);
}
#endif

// Vectorized planar per-64 FP16 -> INT8 + FP32 scale quantizer (8 lanes/block: LDG.128 -> 3-shuffle max -> STG.64).
// Planar layout: x_q8[nblk64 * 64] followed by x_sc[nblk64] (68 B/64-elem <= 80 B act_bytes()).
__global__ void __launch_bounds__(256, 4)
q4_x16_to_q8_64_kernel(const uint16_t* __restrict__ x16, uint8_t* __restrict__ x_q8,
                       float* __restrict__ x_sc, int64_t nblk64) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int tid = threadIdx.x;
    const int blk_in_cta = tid >> 3;
    const int sl = tid & 7;
    const int64_t stride = (int64_t) gridDim.x * 32;
    const int64_t nblk_pad = (nblk64 + 3) & ~(int64_t) 3;
    const uint4* __restrict__ src4 = reinterpret_cast<const uint4*>(x16);
    uint2* __restrict__ dst2 = reinterpret_cast<uint2*>(x_q8);
    for (int64_t b = (int64_t) blockIdx.x * 32 + blk_in_cta; b < nblk_pad; b += stride) {
        const bool active = b < nblk64;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f, v4 = 0.0f, v5 = 0.0f, v6 = 0.0f, v7 = 0.0f;
        if (active) {
            const uint4 raw = src4[b * 8 + sl];
            const float2 p0 = __half22float2(*reinterpret_cast<const __half2*>(&raw.x));
            const float2 p1 = __half22float2(*reinterpret_cast<const __half2*>(&raw.y));
            const float2 p2 = __half22float2(*reinterpret_cast<const __half2*>(&raw.z));
            const float2 p3 = __half22float2(*reinterpret_cast<const __half2*>(&raw.w));
            v0 = isfinite(p0.x) ? p0.x : 0.0f; v1 = isfinite(p0.y) ? p0.y : 0.0f;
            v2 = isfinite(p1.x) ? p1.x : 0.0f; v3 = isfinite(p1.y) ? p1.y : 0.0f;
            v4 = isfinite(p2.x) ? p2.x : 0.0f; v5 = isfinite(p2.y) ? p2.y : 0.0f;
            v6 = isfinite(p3.x) ? p3.x : 0.0f; v7 = isfinite(p3.y) ? p3.y : 0.0f;
        }
        float am = fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                         fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
        if (active) {
            const float inv = (am > 0.0f && isfinite(am)) ? __fdiv_rn(127.0f, am) : 0.0f;
            auto q8_pack4 = [&](float a, float bv, float c, float d) -> uint32_t {
                const uint32_t q0 = (uint32_t) (uint8_t) (int8_t) max(-127, min(127, __float2int_rn(a * inv)));
                const uint32_t q1 = (uint32_t) (uint8_t) (int8_t) max(-127, min(127, __float2int_rn(bv * inv)));
                const uint32_t q2 = (uint32_t) (uint8_t) (int8_t) max(-127, min(127, __float2int_rn(c * inv)));
                const uint32_t q3 = (uint32_t) (uint8_t) (int8_t) max(-127, min(127, __float2int_rn(d * inv)));
                return q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
            };
            dst2[b * 8 + sl] = make_uint2(q8_pack4(v0, v1, v2, v3), q8_pack4(v4, v5, v6, v7));
            if (sl == 0) x_sc[b] = isfinite(am) ? __fdiv_rn(am, 127.0f) : 0.0f;
        }
    }
#else
    (void) x16; (void) x_q8; (void) x_sc; (void) nblk64;
#endif
}

template <int WT, bool GU>
__global__ void __launch_bounds__(512, 1)
native_iq3_i8tc_tr128_kernel(const WideBatch b, const NativeGeom geo, const Tables tb,
                             const uint8_t* __restrict__ act_u8, const float* __restrict__ act_sc,
                             const int32_t* __restrict__ src,
                             uint8_t* __restrict__ out, float* __restrict__ out_sc,
                             float* __restrict__ dm) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(WT == T_IQ3_XXS || WT == T_IQ3_S, "native_iq3_i8tc_tr128_kernel supports T_IQ3_XXS and T_IQ3_S only");
    constexpr int NT = 512, WW = 2, WR = 128, TR = 128, WLD_E8 = 64, AB_E8 = 64;
    constexpr int KD = GU ? GU_ROWS_K : D_ROWS_K;
    constexpr int NS = KD / 64;
    [[maybe_unused]] constexpr int NSB = KD / 256;
    constexpr int NFB = (GU ? GU_ROWS_N : D_ROWS_N) / WR;
    constexpr int BS = block_bytes(WT);
    constexpr int NP_IQ = (WT == T_IQ3_XXS) ? 5 : 6;
    constexpr int WT_BYTES = WR * WLD_E8;         //  8,192 B (2x = 16 KiB)
    constexpr int ACT_STAGE = TR * AB_E8;         //  8,192 B (2x = 16 KiB)
    constexpr int WS_SC_BYTES = WR * 2;           //    256 B (2x = 512 B)
    constexpr int AM_STAGE = TR;                  //    128 floats = 512 B (2x = 1 KiB)
    constexpr int OFF_AQ = 2 * WT_BYTES;                         // 16,384 B
    constexpr int OFF_WD = OFF_AQ + 2 * ACT_STAGE;               // 32,768 B
    constexpr int OFF_WS = OFF_WD + 2 * WR * (int) sizeof(float);// 33,792 B
    constexpr int OFF_AM = OFF_WS + 2 * WS_SC_BYTES;             // 34,304 B
    constexpr int OFF_GRID = OFF_AM + 2 * AM_STAGE * 4;          // 35,328 B
    constexpr int GRID_B = grid_bytes(WT);                       //  1,024 B / 2,048 B
    constexpr int OFF_PS = OFF_GRID + GRID_B;                    // 36,352 B / 37,376 B
    static_assert(kBatchRoom <= NT, "IQ3_I8TC-v4 1-pass prefix scan requires kBatchRoom <= NT");
    static_assert((KD % 256) == 0, "IQ3_I8TC-v4 requires K % 256 == 0");
    static_assert((OFF_AQ & 15) == 0 && (OFF_WD & 15) == 0 && (OFF_WS & 15) == 0 && (OFF_AM & 15) == 0 &&
                  (OFF_GRID & 15) == 0 && (OFF_PS & 15) == 0,
                  "IQ3_I8TC-v4 SMEM alignment");
    static_assert((size_t) TR * 68u * sizeof(float) <= (size_t) OFF_GRID, "GU ep_h[128][68] overlaps iq3 sgrid");
    static_assert((size_t) (NT / 32) * (size_t) kDownEpBytes <= (size_t) OFF_GRID, "down epilogue overlaps iq3 sgrid");
    static_assert((size_t) (16 + kBatchRoom) * sizeof(int32_t) <= (size_t) OFF_AQ, "pair_ps scan_tmp exceeds wt_base");
    static_assert(q4_q8_64_planar_bytes(1, 64) <= 80u, "planar Q8_64 must fit within act_bytes()");

    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* const wt_base = smem;
    uint8_t* const aq_base = smem + OFF_AQ;
    float*   const ws_d_base = reinterpret_cast<float*>(smem + OFF_WD);
    uint8_t* const ws_sc_base = smem + OFF_WS;
    float*   const am_base = reinterpret_cast<float*>(smem + OFF_AM);
    uint8_t* const sgrid_base = smem + OFF_GRID;
    int32_t* const pair_ps = reinterpret_cast<int32_t*>(smem + OFF_PS);

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, tig = lane & 3;
    const int wf = warp % WW, nb0 = 16 * (warp / WW);
    const int ur = ((warp >> 1) << 4) | (lane >> 1), uj = lane & 1, uh = warp & 1;
    const int dr = tid >> 2, dq = tid & 3;

    // Load IQ3 codebook once per CTA into persistent SMEM above epilogue scratch (pre-halved >> 1 for IQ3_XXS).
    {
        const uint32_t* gs = reinterpret_cast<const uint32_t*>(grid_src<WT>());
        if (tid < GRID_B / 4) {
            const uint32_t v = gs[tid];
            reinterpret_cast<uint32_t*>(sgrid_base)[tid] = (WT == T_IQ3_XXS) ? (v >> 1) : v;
        }
    }

    // 1-pass 512-thread exclusive prefix scan of TR=128 tiles per expert in [b.e0, b.e1).
    const int n_exp = b.e1 - b.e0;
    int32_t* scan_tmp = reinterpret_cast<int32_t*>(wt_base);
    {
        const int32_t v = (tid < n_exp) ? ((tb.off[b.e0 + tid + 1] - tb.off[b.e0 + tid] + (TR - 1)) >> 7) : 0;
        int32_t inc = v;
#pragma unroll
        for (int off_s = 1; off_s < 32; off_s <<= 1) {
            const int32_t up = __shfl_up_sync(0xffffffffu, inc, off_s);
            if (lane >= off_s) inc += up;
        }
        if (lane == 31) scan_tmp[warp] = inc;
        if (tid < n_exp) scan_tmp[16 + tid] = inc - v;
    }
    __syncthreads();
    if (warp == 0) {
        const int32_t wv = (lane < 16) ? scan_tmp[lane] : 0;
        int32_t winc = wv;
#pragma unroll
        for (int off_s = 1; off_s < 16; off_s <<= 1) {
            const int32_t up = __shfl_up_sync(0xffffffffu, winc, off_s);
            if (lane >= off_s) winc += up;
        }
        if (lane < 16) scan_tmp[lane] = winc - wv;
        if (lane == 15) pair_ps[n_exp] = winc;
    }
    __syncthreads();
    if (tid < n_exp) pair_ps[tid] = scan_tmp[warp] + scan_tmp[16 + tid];
    __syncthreads();

    const int nwork = pair_ps[n_exp] * NFB;
    const int lm = lane >> 3, l8 = lane & 7, swiz_l8 = l8 >> 1;
    const int a_off0 = (64 * wf + 8 * (lm & 1) + l8) * WLD_E8 + 16 * ((lm >> 1) ^ swiz_l8);
    const int b_off0 = (nb0 + 8 * (lm >> 1) + l8) * AB_E8 + 16 * ((lm & 1) ^ swiz_l8);
    const int wt_off = ur * WLD_E8 + 16 * ((2 * uj + uh) ^ ((ur >> 1) & 3));
    const int act_dst_off = dr * AB_E8 + 16 * (dq ^ ((dr >> 1) & 3));

    for (int work = blockIdx.x; work < nwork; work += gridDim.x) {
        const int pair_idx = work / NFB, fb = work % NFB;
        int lo = 0, hi = n_exp;
        while (lo + 1 < hi) {
            const int mid = (lo + hi) >> 1;
            if (pair_ps[mid] <= pair_idx) lo = mid;
            else hi = mid;
        }
        const int e = b.e0 + lo;
        const int row0 = tb.off[e] + (pair_idx - pair_ps[lo]) * TR;
        const int nrows = min(TR, tb.off[e + 1] - row0);
        const bool on0 = nb0 < nrows;
        const uint8_t* blob = b.blob[lo];
        const uint8_t* wrow = GU ? blob + ((ur & 8) ? geo.up_off : 0) +
                                       (size_t) (fb * (WR / 2) + 8 * (ur >> 4) + (ur & 7)) * geo.gu_row
                                 : blob + geo.down_off + (size_t) (fb * WR + ur) * geo.d_row;

        auto unit = [&](int s) -> const uint8_t* {
            return wrow + (size_t) (s >> 2) * BS;
        };
        auto sub = [&](int s) -> int {
            return 2 * (s & 3) + uj;
        };
        auto prefetch_sb = [&](int sb) {
            if (sb >= NSB) return;
            const uint8_t* p = wrow + (size_t) sb * BS;
            pf_l2(p);
            if constexpr (BS > 64) pf_l2(p + 64);
        };
        if constexpr (GU) {
            if (uj == 0 && uh == 0) { prefetch_sb(0); prefetch_sb(1); }
        } else if (uj == 0 && uh == 0) {
            for (int o = 0; o < (int) geo.d_row + 127; o += 256) pf_l2(wrow + min(o, (int) geo.d_row - 1));
        }

        const int sr = dr < nrows ? (GU ? src[row0 + dr] : (row0 + dr)) : -1;
        const uint8_t* const act_row = (sr >= 0) ? (act_u8 + (size_t) sr * (size_t) KD + (size_t) dq * 16u) : nullptr;
        const float* const act_sc_row = (sr >= 0) ? (act_sc + (size_t) sr * (size_t) NS) : nullptr;

        if (work != (int) blockIdx.x) __syncthreads();

        auto load_act = [&](int s) {
            const int buf = s & 1;
            uint8_t* dst_q = aq_base + buf * ACT_STAGE + act_dst_off;
            float* dst_m = am_base + buf * AM_STAGE + dr;
            if (act_row != nullptr) {
                cp16(dst_q, act_row + (size_t) s * 64u);
                if (dq == 0) q4_cp4(dst_m, act_sc_row + s);
            } else {
                *reinterpret_cast<uint4*>(dst_q) = make_uint4(0u, 0u, 0u, 0u);
                if (dq == 0) *dst_m = 0.0f;
            }
        };

        uint32_t pc[NP_IQ] = {};
        load_act(0);
        cp_commit();
        const bool ld0 = (uj == 0) && (uh == 0);
        q4_iq3_512_issue<WT>(unit(0), sub(0), uh, ld0, pc);
        q4_iq3_512_put<WT>(pc, ur, uj, uh, ld0, sgrid_base, wt_base, ws_sc_base, ws_d_base, wt_off);
        if (1 < NS) q4_iq3_512_issue<WT>(unit(1), sub(1), uh, false, pc);

        float acc[4][2][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int n = 0; n < 2; ++n)
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[i][n][q] = 0.0f;

#pragma unroll 1
        for (int s = 0; s < NS; ++s) {
            cp_wait<0>();
            __syncthreads();
            if (s + 1 < NS) {
                load_act(s + 1);
                cp_commit();
            }
            if constexpr (GU) {
                if ((s & 3) == 0 && uj == 0 && uh == 0) prefetch_sb((s >> 2) + 2);
            }
            const int cur_buf = s & 1, nxt_buf = cur_buf ^ 1;
            const uint8_t* W0 = wt_base + cur_buf * WT_BYTES + a_off0;
            const uint8_t* W1 = wt_base + cur_buf * WT_BYTES + (a_off0 ^ 32);
            const uint8_t* Abuf = aq_base + cur_buf * ACT_STAGE;
            const uint16_t* Sbuf16 = reinterpret_cast<const uint16_t*>(ws_sc_base + cur_buf * WS_SC_BYTES);
            const float* Dbuf = ws_d_base + ((s >> 2) & 1) * WR;
            const float2* Mbuf2 = reinterpret_cast<const float2*>(am_base + cur_buf * AM_STAGE);

            uint32_t bq0[4], bq1[4];
            float2 dx0 = make_float2(0.0f, 0.0f), dx1 = make_float2(0.0f, 0.0f);
            if (on0) {
                ldsm4(bq0, Abuf + b_off0);
                ldsm4(bq1, Abuf + (b_off0 ^ 32));
                dx0 = Mbuf2[(nb0 >> 1) + tig];
                dx1 = Mbuf2[((nb0 + 8) >> 1) + tig];
            }

            auto run_pair = [&](int i0) {
                if (!on0) return;
#pragma unroll
                for (int di = 0; di < 2; ++di) {
                    const int i = i0 + di;
                    const int ra = 64 * wf + 16 * i + g;
                    const uint32_t sca_pk = (uint32_t) Sbuf16[ra];
                    const uint32_t scb_pk = (uint32_t) Sbuf16[ra + 8];
                    const int sca0 = (int) (sca_pk & 255u), sca1 = (int) (sca_pk >> 8);
                    const int scb0 = (int) (scb_pk & 255u), scb1 = (int) (scb_pk >> 8);
                    const float dwa = Dbuf[ra], dwb = Dbuf[ra + 8];
                    uint32_t a0[4], a1[4];
                    ldsm4(a0, W0 + 16 * i * WLD_E8);
                    ldsm4(a1, W1 + 16 * i * WLD_E8);
                    int d0[4], d1[4];
                    q4_mma32_s32(d0, a0, bq0[0], bq0[1]);
                    q4_mma32_s32(d1, a1, bq1[0], bq1[1]);
                    acc[i][0][0] = fmaf(dwa * dx0.x, (float) (sca0 * d0[0] + sca1 * d1[0]), acc[i][0][0]);
                    acc[i][0][1] = fmaf(dwa * dx0.y, (float) (sca0 * d0[1] + sca1 * d1[1]), acc[i][0][1]);
                    acc[i][0][2] = fmaf(dwb * dx0.x, (float) (scb0 * d0[2] + scb1 * d1[2]), acc[i][0][2]);
                    acc[i][0][3] = fmaf(dwb * dx0.y, (float) (scb0 * d0[3] + scb1 * d1[3]), acc[i][0][3]);
                    q4_mma32_s32(d0, a0, bq0[2], bq0[3]);
                    q4_mma32_s32(d1, a1, bq1[2], bq1[3]);
                    acc[i][1][0] = fmaf(dwa * dx1.x, (float) (sca0 * d0[0] + sca1 * d1[0]), acc[i][1][0]);
                    acc[i][1][1] = fmaf(dwa * dx1.y, (float) (sca0 * d0[1] + sca1 * d1[1]), acc[i][1][1]);
                    acc[i][1][2] = fmaf(dwb * dx1.x, (float) (scb0 * d0[2] + scb1 * d1[2]), acc[i][1][2]);
                    acc[i][1][3] = fmaf(dwb * dx1.y, (float) (scb0 * d0[3] + scb1 * d1[3]), acc[i][1][3]);
                }
            };

            run_pair(0);
            if (s + 1 < NS) {
                const int sn = s + 1;
                q4_iq3_512_put<WT>(pc, ur, uj, uh, ((sn & 3) == 0) && (uj == 0) && (uh == 0), sgrid_base,
                                   wt_base + nxt_buf * WT_BYTES, ws_sc_base + nxt_buf * WS_SC_BYTES,
                                   ws_d_base + ((sn >> 2) & 1) * WR, wt_off);
            }
            run_pair(2);
            if (s + 2 < NS) {
                const int sn2 = s + 2;
                q4_iq3_512_issue<WT>(unit(sn2), sub(sn2), uh, ((sn2 & 3) == 0) && (uj == 0) && (uh == 0), pc);
            }
        }

        __syncthreads();
        if constexpr (GU) {
            // Bank-conflict-free ep_h[128][68] (34,816 B <= OFF_GRID, 0-way conflict on write & LDS.128 read).
            float (*ep_h)[68] = reinterpret_cast<float (*)[68]>(smem);
            if (on0) {
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    const int rbase_n = nb0 + 8 * n;
                    if (rbase_n >= nrows) continue;
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int r = rbase_n + 2 * tig + c;
                        if (r < nrows) {
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                const float gv = acc[i][n][c];
                                const float uv = acc[i][n][2 + c];
                                const float hv = gv * __frcp_rn(1.0f + __expf(-gv)) * uv;
                                ep_h[r][32 * wf + 8 * i + g] = isfinite(hv) ? hv : 0.0f;
                            }
                        }
                    }
                }
            }
            __syncthreads();
            constexpr int H_NS = D_ROWS_K / 64;
            const int sr_e = lane >> 3, sl = lane & 7;
            const int nrows_pad = (nrows + 63) & ~63;
            for (int r_base = warp * 4; r_base < nrows_pad; r_base += 64) {
                const int r = r_base + sr_e;
                float4 v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float4 v1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (r < nrows) {
                    v0 = *reinterpret_cast<const float4*>(&ep_h[r][4 * sl]);
                    v1 = *reinterpret_cast<const float4*>(&ep_h[r][32 + 4 * sl]);
                }
                float am = fmaxf(fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))),
                                 fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 4));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
                if (r < nrows) {
                    const float inv = (am > 0.0f && isfinite(am)) ? __fdiv_rn(127.0f, am) : 0.0f;
                    auto q8_pack4 = [&](float a, float bv, float c, float d) -> uint32_t {
                        const uint32_t q0 = (uint32_t) (uint8_t) (int8_t) max(-127, min(127, __float2int_rn(a * inv)));
                        const uint32_t q1 = (uint32_t) (uint8_t) (int8_t) max(-127, min(127, __float2int_rn(bv * inv)));
                        const uint32_t q2 = (uint32_t) (uint8_t) (int8_t) max(-127, min(127, __float2int_rn(c * inv)));
                        const uint32_t q3 = (uint32_t) (uint8_t) (int8_t) max(-127, min(127, __float2int_rn(d * inv)));
                        return q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
                    };
                    uint8_t* hq = out + (size_t) (row0 + r) * (size_t) D_ROWS_K + (size_t) fb * 64u;
                    *reinterpret_cast<uint32_t*>(hq + 4 * sl) = q8_pack4(v0.x, v0.y, v0.z, v0.w);
                    *reinterpret_cast<uint32_t*>(hq + 32 + 4 * sl) = q8_pack4(v1.x, v1.y, v1.z, v1.w);
                    if (sl == 0) out_sc[(size_t) (row0 + r) * (size_t) H_NS + fb] = isfinite(am) ? __fdiv_rn(am, 127.0f) : 0.0f;
                }
            }
        } else {
            if (on0) down_epilogue_coalesced<2, 2, false>(smem, dm, acc, row0, nrows, fb * WR, 1.0f);
        }
    }
#else
    (void) b; (void) geo; (void) tb; (void) act_u8; (void) act_sc; (void) src; (void) out; (void) out_sc; (void) dm;
#endif
}

template <int WT, bool GU>
static bool setup_kscalar_tr128_kernel(int dev, int& out_occ) noexcept {
    static std::atomic<int> s_occ[64]{};
    if (dev < 0 || dev >= 64) return false;
    int cached = s_occ[dev].load(std::memory_order_acquire);
    if (cached != 0) { if (cached < 0) return false; out_occ = cached; return true; }
    const size_t sm = q4_kscalar_i8tc_tr128_smem_bytes();
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, native_kscalar_i8tc_tr128_kernel<WT, GU>) != cudaSuccess || fa.ptxVersion < 80) {
        (void) cudaGetLastError(); s_occ[dev].store(-1); return false;
    }
    (void) cudaFuncSetAttribute(native_kscalar_i8tc_tr128_kernel<WT, GU>,
                                cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    if (sm > 49152u)
        (void) cudaFuncSetAttribute(native_kscalar_i8tc_tr128_kernel<WT, GU>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm);
    int o = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, native_kscalar_i8tc_tr128_kernel<WT, GU>, 256, sm) != cudaSuccess || o < 1) {
        (void) cudaGetLastError(); s_occ[dev].store(-1); return false;
    }
    s_occ[dev].store(o, std::memory_order_release);
    out_occ = o;
    return true;
}

template <int WT, bool GU>
static bool setup_iq3_tr128_kernel(int dev, int& out_occ) noexcept {
    static std::atomic<int> s_occ[64]{};
    if (dev < 0 || dev >= 64) return false;
    int cached = s_occ[dev].load(std::memory_order_acquire);
    if (cached != 0) { if (cached < 0) return false; out_occ = cached; return true; }
    const size_t sm = q4_iq3_i8tc_tr128_smem_bytes(WT);
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, native_iq3_i8tc_tr128_kernel<WT, GU>) != cudaSuccess || fa.ptxVersion < 80) {
        (void) cudaGetLastError(); s_occ[dev].store(-1); return false;
    }
    (void) cudaFuncSetAttribute(native_iq3_i8tc_tr128_kernel<WT, GU>,
                                cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxL1);
    if (sm > 49152u)
        (void) cudaFuncSetAttribute(native_iq3_i8tc_tr128_kernel<WT, GU>,
                                    cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm);
    int o = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, native_iq3_i8tc_tr128_kernel<WT, GU>, 512, sm) != cudaSuccess || o < 1) {
        (void) cudaGetLastError(); s_occ[dev].store(-1); return false;
    }
    s_occ[dev].store(o, std::memory_order_release);
    out_occ = o;
    return true;
}

static inline bool is_iq3_pair(int gu, int d) noexcept {
    return (gu == T_IQ3_XXS || gu == T_IQ3_S) && (d == T_IQ3_XXS || d == T_IQ3_S);
}
static inline bool is_kscalar_pair(int gu, int d) noexcept {
    return q4_kscalar_fp8_type(gu) && q4_kscalar_fp8_type(d);
}

#ifdef _STRATA_AGX_UNDEF_Q4_OPT
#undef STRATA_Q4_OPT
#undef _STRATA_AGX_UNDEF_Q4_OPT
#endif

}  // namespace

// Implemented in moe_prefill_dm16_agx.cu (same strata_pf_own static archive)
void agx_get_moe_f16a_context(const void*& x16, size_t& h_bytes, int64_t& n_tok, void*& stream) noexcept;

bool moe_i8tc_supported(int gu_type, int d_type) noexcept {
    if constexpr (!kKqDownGeo) return false;
    const auto& fl = flags();
    if (!fl.moe_iq3_i8tc && !fl.moe_kscalar_i8tc) return false;
    int dev = -1;
    if (!i8tc_moe_allowed_on_cc(agx_query_cc(dev))) return false;
    if (fl.moe_iq3_i8tc && is_iq3_pair(gu_type, d_type)) return true;
    if (fl.moe_kscalar_i8tc && is_kscalar_pair(gu_type, d_type)) return true;
    return false;
}

bool moe_i8tc_wide_ready() noexcept {
    if constexpr (!kKqDownGeo) return false;
    const auto& fl = flags();
    if (!fl.moe_iq3_i8tc && !fl.moe_kscalar_i8tc) return false;
    int dev = -1;
    return i8tc_moe_allowed_on_cc(agx_query_cc(dev));
}

bool try_moe_i8tc_wide(const WideBatch& b, const NativeGeom& g,
                       int n_expert, int64_t n, const void* scratch, const void* xa,
                       const int32_t* src, void* ha, float* dm, void* stream) {
    if constexpr (!kKqDownGeo) return false;
    const auto& fl = flags();
    const bool want_iq3 = fl.moe_iq3_i8tc && is_iq3_pair(g.gu_type, g.d_type);
    const bool want_ks = fl.moe_kscalar_i8tc && is_kscalar_pair(g.gu_type, g.d_type);
    if (!want_iq3 && !want_ks) return false;

    const void* x16_ptr = nullptr;
    size_t h_bytes = 0;
    int64_t ctx_tok = 0;
    void* ctx_stream = nullptr;
    agx_get_moe_f16a_context(x16_ptr, h_bytes, ctx_tok, ctx_stream);
    (void) ctx_stream;

    const int64_t k_used = strata::core::kCompiledGeometry.n_expert_used;
    const int64_t n_tok = (ctx_tok > 0) ? ctx_tok : (n / std::max<int64_t>(1, k_used));
    if (n_tok < std::max<int64_t>(256, fl.moe_kscalar_min_t)) return false;
    if (!x16_ptr || !xa || xa == x16_ptr || !ha || !dm) return false;
    if (((reinterpret_cast<uintptr_t>(x16_ptr) | reinterpret_cast<uintptr_t>(xa) |
          reinterpret_cast<uintptr_t>(ha)) & 15u) != 0u) return false;
    if (h_bytes < act_bytes(n, D_ROWS_K)) return false;

    int dev = -1, sms = 0;
    if (!i8tc_moe_allowed_on_cc(agx_query_cc(dev))) return false;
    if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess || sms <= 0) {
        (void) cudaGetLastError();
        return false;
    }

    auto sf = static_cast<cudaStream_t>(stream);
    const Tables tb = make_tables_agx(scratch, n_expert);
    const bool preempt = q4_pf_moe_preempt_active();
    const int64_t tiles = (n + 127) / 128 + (b.e1 - b.e0);
    const uint16_t* x16 = static_cast<const uint16_t*>(x16_ptr);

    if (want_iq3) {
        uint8_t* x_q8 = const_cast<uint8_t*>(static_cast<const uint8_t*>(xa));
        float* x_sc = reinterpret_cast<float*>(x_q8 + (size_t) n_tok * (size_t) GU_ROWS_K);
        const int64_t nblk64 = (n_tok * (int64_t) GU_ROWS_K) / 64;
        if (nblk64 > 0) {
            const unsigned qg = (unsigned) std::min<int64_t>((nblk64 + 31) / 32, (int64_t) sms * 16);
            q4_x16_to_q8_64_kernel<<<qg, 256, 0, sf>>>(x16, x_q8, x_sc, nblk64);
        }
        uint8_t* h_q8 = static_cast<uint8_t*>(ha);
        float* h_sc = reinterpret_cast<float*>(h_q8 + (size_t) n * (size_t) D_ROWS_K);

        int occ_gu = 1, occ_d = 1;
        const bool ok_gu = (g.gu_type == T_IQ3_XXS) ? setup_iq3_tr128_kernel<T_IQ3_XXS, true>(dev, occ_gu)
                                                    : setup_iq3_tr128_kernel<T_IQ3_S, true>(dev, occ_gu);
        const bool ok_d = (g.d_type == T_IQ3_XXS) ? setup_iq3_tr128_kernel<T_IQ3_XXS, false>(dev, occ_d)
                                                  : setup_iq3_tr128_kernel<T_IQ3_S, false>(dev, occ_d);
        if (!ok_gu || !ok_d) return false;
        const int64_t work_gu = tiles * (GU_ROWS_N / 128);
        const int64_t work_d = tiles * (D_ROWS_N / 128);
        const unsigned g_gu = preempt ? (unsigned) work_gu : (unsigned) std::min<int64_t>(work_gu, (int64_t) sms * occ_gu);
        const unsigned g_d = preempt ? (unsigned) work_d : (unsigned) std::min<int64_t>(work_d, (int64_t) sms * occ_d);
        if (g.gu_type == T_IQ3_XXS) {
            native_iq3_i8tc_tr128_kernel<T_IQ3_XXS, true><<<g_gu, 512, q4_iq3_i8tc_tr128_smem_bytes(T_IQ3_XXS), sf>>>(
                b, g, tb, x_q8, x_sc, src, h_q8, h_sc, nullptr);
        } else {
            native_iq3_i8tc_tr128_kernel<T_IQ3_S, true><<<g_gu, 512, q4_iq3_i8tc_tr128_smem_bytes(T_IQ3_S), sf>>>(
                b, g, tb, x_q8, x_sc, src, h_q8, h_sc, nullptr);
        }
        if (g.d_type == T_IQ3_XXS) {
            native_iq3_i8tc_tr128_kernel<T_IQ3_XXS, false><<<g_d, 512, q4_iq3_i8tc_tr128_smem_bytes(T_IQ3_XXS), sf>>>(
                b, g, tb, h_q8, h_sc, src, nullptr, nullptr, dm);
        } else {
            native_iq3_i8tc_tr128_kernel<T_IQ3_S, false><<<g_d, 512, q4_iq3_i8tc_tr128_smem_bytes(T_IQ3_S), sf>>>(
                b, g, tb, h_q8, h_sc, src, nullptr, nullptr, dm);
        }
        return cudaGetLastError() == cudaSuccess;
    }

    if (want_ks) {
        uint8_t* x_q8 = const_cast<uint8_t*>(static_cast<const uint8_t*>(xa));
        const int64_t nblk64 = (n_tok * (int64_t) GU_ROWS_K) / 64;
        if (nblk64 > 0) {
            const unsigned qg = (unsigned) std::min<int64_t>((nblk64 + 7) / 8, (int64_t) sms * 16);
            q4_x16_to_q8s16_kernel<<<qg, 256, 0, sf>>>(x16, x_q8, nblk64);
        }
        uint8_t* h_q8 = static_cast<uint8_t*>(ha);
        const size_t sm = q4_kscalar_i8tc_tr128_smem_bytes();
#define AGX_LAUNCH_KS_GU(T) do { \
    int occ = 1; \
    if (!setup_kscalar_tr128_kernel<T, true>(dev, occ)) return false; \
    const int64_t work = tiles * (GU_ROWS_N / 128); \
    const unsigned grid = preempt ? (unsigned) work : (unsigned) std::min<int64_t>(work, (int64_t) sms * occ); \
    native_kscalar_i8tc_tr128_kernel<T, true><<<grid, 256, sm, sf>>>(b, g, tb, x_q8, src, h_q8, nullptr); \
} while (0)
#define AGX_LAUNCH_KS_D(T) do { \
    int occ = 1; \
    if (!setup_kscalar_tr128_kernel<T, false>(dev, occ)) return false; \
    const int64_t work = tiles * (D_ROWS_N / 128); \
    const unsigned grid = preempt ? (unsigned) work : (unsigned) std::min<int64_t>(work, (int64_t) sms * occ); \
    native_kscalar_i8tc_tr128_kernel<T, false><<<grid, 256, sm, sf>>>(b, g, tb, h_q8, src, nullptr, dm); \
} while (0)
        switch (g.gu_type) {
            case T_Q2_K: AGX_LAUNCH_KS_GU(T_Q2_K); break;
            case T_Q3_K: AGX_LAUNCH_KS_GU(T_Q3_K); break;
            case T_Q2_0: AGX_LAUNCH_KS_GU(T_Q2_0); break;
            case T_Q4_K: AGX_LAUNCH_KS_GU(T_Q4_K); break;
            case T_Q5_K: AGX_LAUNCH_KS_GU(T_Q5_K); break;
            default: return false;
        }
        switch (g.d_type) {
            case T_Q2_K: AGX_LAUNCH_KS_D(T_Q2_K); break;
            case T_Q3_K: AGX_LAUNCH_KS_D(T_Q3_K); break;
            case T_Q2_0: AGX_LAUNCH_KS_D(T_Q2_0); break;
            case T_Q4_K: AGX_LAUNCH_KS_D(T_Q4_K); break;
            case T_Q5_K: AGX_LAUNCH_KS_D(T_Q5_K); break;
            default: return false;
        }
#undef AGX_LAUNCH_KS_GU
#undef AGX_LAUNCH_KS_D
        return cudaGetLastError() == cudaSuccess;
    }
    return false;
}

}  // namespace strata::agx::prefill

#endif  // STRATA_AGX_EXT && !HIP
