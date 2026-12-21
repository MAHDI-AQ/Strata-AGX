// src/prefill/moe_fused_iq.cu - see include/strata/prefill/moe_fused_iq.hpp (#136: the native packs' prompt experts on
// the fused int8 kernels of moe_fused.cu).
//
// The arithmetic.  An activation block of 32 values is x = d_x * a, a = round(x / d_x) in -127..127, stored in natural
// order (per 64 values: 64 codes, then {d_0, d_1} and 8 unused bytes - 80 bytes, the Q2_0 path's size).  A weight
// block of 32 (or 16) values is w = d_w * q with q an int8: the i-quants' codebook entries with their signs applied
// (IQ2_XXS / IQ2_XS / IQ2_S: 0..43, IQ3_XXS: 0..62, IQ3_S: 0..15, IQ4_XS / IQ4_NL: -127..113), Q2_0's code - 1.  So
//     sum w x = d_w * d_x * sum q a,     |sum q a| <= 32 * 127 * 127 < 2^22,
// and the int32 dot becomes a float exactly with one float add: the mma starts from C = 0x4B400000 (the bits of
// 1.5 * 2^23), so as_float(D) - 1.5 * 2^23 is the dot.  Per output and 32 values: that add, d_w * d_x, one fma (the
// formats with a scale per 16 values: two dots, each times its d_w, then d_x).  d_w is llama.cpp's own: IQ2_XXS
// d (2s + 1) / 8, IQ2_XS / IQ2_S d (2s + 1) / 8 per 16, IQ3_XXS d (2s + 1) / 4, IQ3_S d (2s + 1), IQ4_XS d (s - 32),
// IQ4_NL and Q2_0 d (dequantize_row_* in ggml-quants.c, mmq-load-tiles.cuh).
//
// The load stage.  Per 64 values of K (a stage), a thread decodes one 32-value sub-block of one of the work item's
// weight rows: its block bytes are read from the blob with 16-bit loads (the GGUF blocks are 2-byte aligned: 66 / 74 /
// 82 / 98 / 110 / 136 / 18 bytes) one stage ahead into registers (and two 256-value blocks ahead into L2), then turned
// into 32 int8 and the sub-block's scales in shared memory, double-buffered.  The codebooks live in shared memory (up
// to 8 KB, IQ2_S).  The activations arrive by cp.async, four stages deep, as in moe_fused.cu; the fragments come by
// ldmatrix.  The products are mma.sync m16n8k32 (m16n8k16 for the formats with a scale per 16 values); the epilogues
// (SwiGLU, H to int8 per 32 features; down into the per-slot rows) are moe_fused.cu's.
#include "strata/prefill/moe_fused_iq.hpp"
#include "strata/prefill/moe_mmq.hpp"
#include "strata/prefill/nvfp4_prefill_mode.hpp"
#include "strata/prefill/pf_fused_override.hpp"
#include "strata/prefill/fused_tile_rule.hpp"
#include "strata/prefill/fused_tq_default.hpp"
#include "strata/prefill/fused_tq_hip.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/core/emulate.hpp"
#ifdef STRATA_Q4_OPT
#include "strata/core/q4_opt.hpp"
#endif
#include "strata/core/rdna23_opt.hpp"
#include "strata/core/halo_q4.hpp"
#include "strata/core/r9700_q4_pf.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/gfx12_platform_defaults.hpp"

#if defined(__HIPCC__)
#include "moe_f16_common.cuh"
#include "moe_f16_kq.hpp"
#include "moe_p1a.hpp"
#endif

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include "strata/quant/types.hpp"   // the type ids (GGUF's numbers, the same as ggml's): Strata's own table, no ggml.h

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"
// (STRATA_PF_FUSED_TQ=1: CUDA sm_80+, HIP gfx12) the trellis types' int8 codebook, the same table the decode kernels and the trellis MMQ tiles
// read (tq.cuh's tq_lane_to_q8): the fused kernels take MMQ's int8 weight values exactly
#include "../kernels/cuda/tq_lut_i8.cuh"

#include <algorithm>
#include <atomic>
#include <vector>
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
#if (defined(__GNUC__) || defined(__clang__)) && !defined(_WIN32)
// Weak hook into strata::prefill::Gemm::active_decodes() (defined in strata_prefill/gemm.cu,
// updated live by generate.cpp). Standalone strata_pf_own tests resolve nullptr -> 0.
extern "C" int _ZN6strata7prefill4Gemm14active_decodesEv() __attribute__((weak));
#endif
#endif
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <type_traits>

#if !defined(STRATA_FUSED_DECODE_ONLY) && !defined(STRATA_FUSED_GEO_N_EMBD)
namespace strata::prefill::fp4_tc {
bool available();
bool wanted();
}  // namespace strata::prefill::fp4_tc
#endif

namespace strata::prefill::fused {
namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "prefill fused experts (native): %s: %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

// STRATA_PF_SYNC_DEBUG=1 (a diagnostic, #7115): the launch check ck() after a launch reports the first error the process has pending, which can come from
// any earlier kernel of any stream (an "illegal memory access" at "experts_native" names the check, not the kernel).  With the switch on every launch of the
// native fused kernels is followed by a stream synchronize and, on an error, a line that names THIS launch: stage, pair, rows, experts, tile, grid and the memory
// kind of the batch's blobs.  Off by default (the synchronize stalls the stream); the default launches and bits are unchanged.
bool sync_debug() {
    static const bool on = [] { const char* v = std::getenv("STRATA_PF_SYNC_DEBUG"); return v != nullptr && v[0] == '1'; }();
    return on;
}
template <class B>
void dbg_sync(cudaStream_t s, const char* stage, const B& b, int gu_type, int d_type, int64_t n, int n_expert, int ww, unsigned grid) {
    if (!sync_debug()) return;
    std::vector<int> kind;   // the blobs' memory kinds are asked before the synchronize: after a fault the context answers nothing
    for (int i = b.e0; i < b.e1; ++i) {
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
        hipPointerAttribute_t pa{};   // the HIP build has no mapping for the CUDA names (fnx_hip.h maps the same two)
        if (hipPointerGetAttributes(&pa, b.blob[i - b.e0]) == hipSuccess) kind.push_back((int) pa.type);
#else
        cudaPointerAttributes pa{};
        if (cudaPointerGetAttributes(&pa, b.blob[i - b.e0]) == cudaSuccess) kind.push_back((int) pa.type);
#endif
        else { cudaGetLastError(); kind.push_back(-1); }
    }
    const cudaError_t e = cudaStreamSynchronize(s);
    if (e == cudaSuccess) return;
    std::fprintf(stderr, "prefill fused experts (native): STRATA_PF_SYNC_DEBUG: %s of pair %d / %d failed: %s (rows %lld, %d experts in the layer, batch experts [%d, %d), tile ww %d, grid %u)\n",
                 stage, gu_type, d_type, cudaGetErrorString(e), (long long) n, n_expert, b.e0, b.e1, ww, grid);
    for (int i = b.e0; i < b.e1; ++i)
        std::fprintf(stderr, "  blob of expert %d: %p memory type %d%s\n", i, (const void*) b.blob[i - b.e0], kind[(size_t) (i - b.e0)], kind[(size_t) (i - b.e0)] < 0 ? " (not known to the driver)" : "");
    std::exit(1);
}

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

// ---- activations in natural order: one warp per 64 values
__global__ void quant_act_nat_kernel(const float* __restrict__ x, int64_t nblk, uint8_t* __restrict__ xa) {
    const int lane = threadIdx.x & 31;
    const int64_t warps_per_blk = (int64_t) (blockDim.x / 32);
    const int64_t stride = (int64_t) gridDim.x * warps_per_blk;
    for (int64_t w = (int64_t) blockIdx.x * warps_per_blk + threadIdx.x / 32; w < nblk; w += stride) {
        const float r0 = x[w * 64 + lane], r1 = x[w * 64 + 32 + lane];
        const float v0 = isfinite(r0) ? r0 : 0.0f, v1 = isfinite(r1) ? r1 : 0.0f;
        float a0 = fabsf(v0), a1 = fabsf(v1);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            a0 = fmaxf(a0, __shfl_xor_sync(0xffffffffu, a0, o));
            a1 = fmaxf(a1, __shfl_xor_sync(0xffffffffu, a1, o));
        }
        uint8_t* out = xa + w * AB;
        const int c0 = (a0 > 0.0f && isfinite(a0)) ? max(-127, min(127, __float2int_rn(v0 * (127.0f / a0)))) : 0;
        const int c1 = (a1 > 0.0f && isfinite(a1)) ? max(-127, min(127, __float2int_rn(v1 * (127.0f / a1)))) : 0;
        out[lane] = (uint8_t) (int8_t) c0;
        out[32 + lane] = (uint8_t) (int8_t) c1;
        int s0 = c0, s1 = c1;   // the codes' sums per 32 values (the formats with a minimum read them)
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            s0 += __shfl_xor_sync(0xffffffffu, s0, o);
            s1 += __shfl_xor_sync(0xffffffffu, s1, o);
        }
        if (lane == 0) *(float4*) (out + 64) = make_float4(isfinite(a0) ? a0 / 127.0f : 0.0f, isfinite(a1) ? a1 / 127.0f : 0.0f, (float) s0, (float) s1);
    }
}

// (STRATA_PF_FUSED_TQ=1: CUDA sm_80+, HIP gfx12, wave32) the block-Hadamard rotation of a Hadamard-folded expert's input (include/strata/kernels/cpu/hadamard.hpp):
// y = H_128 (s * x) / sqrt(128) per block of 128 values, H the Sylvester-Walsh-Hadamard matrix.  One warp a block: lane l holds values
// 32 k + l (k = 0..3); the in-place fast transform's butterflies over strides 1-16 by shuffles, 32 and 64 between the registers.
__device__ __forceinline__ void fwht128_warp(float (&v)[4], int lane) {
#pragma unroll
    for (int st = 1; st < 32; st <<= 1) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float o = __shfl_xor_sync(0xffffffffu, v[k], st);
            v[k] = (lane & st) ? o - v[k] : v[k] + o;
        }
    }
    const float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = (a0 + a2) * 0.08838834764831845f; v[1] = (a1 + a3) * 0.08838834764831845f;   // (1 / sqrt(128))
    v[2] = (a0 - a2) * 0.08838834764831845f; v[3] = (a1 - a3) * 0.08838834764831845f;
}
// in place, rows x cols (cols a multiple of 128): every row's blocks rotated (signs: nullptr = identity)
__global__ void hadamard128_kernel(float* __restrict__ x, int64_t nblk, int cols, const float* __restrict__ signs) {
    const int64_t w = (int64_t) blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (w >= nblk) return;
    float* p = x + w * 128;
    const int c0 = (int) ((w * 128) % cols);
    float v[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) v[k] = p[32 * k + lane] * (signs ? signs[c0 + 32 * k + lane] : 1.0f);
    fwht128_warp(v, lane);
#pragma unroll
    for (int k = 0; k < 4; ++k) p[32 * k + lane] = v[k];
}
// the FP32 H rows the trellis gate/up wrote (a folded down; n_ff values at the start of each row's n_embd-float down-output row): rotated,
// then int8 per 32 values into the down product's activation layout (quant_act_nat_kernel's: 64 codes, the two scales, the two code sums
// per 80 bytes), for the rows of experts e0..e1 only (tb.off on the device)
__global__ void rot_quant_h_kernel(const float* __restrict__ hf, const int32_t* __restrict__ off, int e0, int e1, int64_t n,
                                   const float* __restrict__ signs, uint8_t* __restrict__ ha) {
    constexpr int BLK = D_ROWS_K / 128;   // Hadamard blocks a row (5 for n_ff 640)
    const int lane = threadIdx.x & 31;
    const int64_t warps_per_blk = (int64_t) (blockDim.x / 32);
    const int64_t stride = (int64_t) gridDim.x * warps_per_blk;
    const int64_t total = n * BLK;
    for (int64_t w = (int64_t) blockIdx.x * warps_per_blk + threadIdx.x / 32; w < total; w += stride) {
        const int64_t row = w / BLK;
        const int b = (int) (w % BLK);
        if (row < off[e0] || row >= off[e1]) continue;
        const float* p = hf + row * D_ROWS_N + 128 * b;
        float v[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float rv = p[32 * k + lane] * (signs ? signs[128 * b + 32 * k + lane] : 1.0f);
            v[k] = isfinite(rv) ? rv : 0.0f;
        }
        fwht128_warp(v, lane);
#pragma unroll
        for (int k = 0; k < 4; ++k) {   // value 128 b + 32 k + lane: AB block (128 b + 32 k) / 64, half k & 1
            const float vk = isfinite(v[k]) ? v[k] : 0.0f;
            float am = fabsf(vk);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
            const int code = (am > 0.0f && isfinite(am)) ? max(-127, min(127, __float2int_rn(vk * (127.0f / am)))) : 0;
            int cs = code;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) cs += __shfl_xor_sync(0xffffffffu, cs, o);
            uint8_t* o = ha + row * H_ROW_BYTES + ((128 * b + 32 * k) / 64) * AB;
            const int hh = k & 1;
            o[32 * hh + lane] = (uint8_t) (int8_t) code;
            if (lane == 0) { *(float*) (o + 64 + 4 * hh) = isfinite(am) ? am / 127.0f : 0.0f; *(float*) (o + 72 + 4 * hh) = (float) cs; }
        }
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void cp16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)),
                 "l"(src));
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
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750) || defined(__HIPCC__)
#if defined(__HIPCC__)
__device__ __forceinline__ float dotf(int d) { return __int_as_float(d) - MAGICF; }
#endif
// ---- the load stage: a 32-value sub-block's bytes into registers, then int8 and scales
__device__ __forceinline__ uint32_t ld16(const uint8_t* p) { return *(const uint16_t*) p; }
__device__ __forceinline__ uint32_t ld32(const uint8_t* p) { return ld16(p) | (ld16(p + 2) << 16); }
__device__ __forceinline__ float half_at(uint32_t w) { return __half2float(__ushort_as_half((unsigned short) w)); }
// NVFP4's UE4M3 scale byte, halved (the E2M1 values are doubled): ggml_cuda_ue4m3_to_fp32 and iq_kernels.cu's ue4m3_to_f32_half, from the bits (every such value is exact in FP32);
// 0 and 0x7F (NaN) are 0.  Normal: 2^(exp - 8) (1 + man / 8) = exponent field exp + 119, mantissa man << 20; exp 0: man / 1024.
__device__ __forceinline__ float ue4m3_half(uint32_t x) {
    x &= 0xFF;
    if (x == 0 || x == 0x7F) return 0.0f;
    const uint32_t ex = (x >> 3) & 0xF, man = x & 0x7;
    return ex == 0 ? (float) man * 0.0009765625f : __uint_as_float(((ex + 119u) << 23) | (man << 20));
}
// llama.cpp's sign unpacking: 7 bits of signs, the 8th their parity (bit 7 of v may be anything)
__device__ __forceinline__ uint32_t unpack_ksigns(uint32_t v) {
    v &= 0xFF;
    const uint32_t p = __popc(v) & 1;
    return (v ^ p << 7) * 0x01010101u;
}
// 8 bytes of a codebook entry with the sign byte `s` (broadcast) applied: bits 0-3 to .x, 4-7 to .y
__device__ __forceinline__ void signed8(uint32_t gx, uint32_t gy, uint32_t s, uint32_t& qx, uint32_t& qy) {
    const uint32_t m0 = __vcmpne4(s & 0x08040201u, 0), m1 = __vcmpne4(s & 0x80402010u, 0);
    qx = __vsub4(gx ^ m0, m0);
    qy = __vsub4(gy ^ m1, m1);
}
#if defined(__HIPCC__)
// gfx11 (Aurora): the signs from a shared-memory table instead of the compare / subtract emulation.  An entry (one per
// sign byte b; for the 7-bit sign formats per 7 bits, the parity bit folded in) is {m0, c0, m1, c1}: m = 0xFF in the
// bytes whose sign bit is set (bits 0-3 for .x, 4-7 for .y), c = m & 0x01010101.  q = (g ^ m) + c is -g where the sign
// is set - the two's complement, byte-wise - and g elsewhere; no byte carries into the next, because no codebook entry
// has a zero byte (256 - g with g in 1..127; the grids' bytes are 1..62), so it is the bytes signed8 gives.
__device__ __forceinline__ void signed8t(uint32_t gx, uint32_t gy, const uint4 sg, uint32_t& qx, uint32_t& qy) {
    qx = (gx ^ sg.x) + sg.y;
    qy = (gy ^ sg.z) + sg.w;
}
__host__ __device__ constexpr int sign_entries(int t) { return t == T_IQ2_S || t == T_IQ3_S ? 256 : 128; }
__device__ __forceinline__ uint4 sign_entry(int i, bool parity) {
    uint32_t b = (uint32_t) i;
    if (parity) b ^= (__popc(b) & 1) << 7;
    const uint32_t m0 = __vcmpne4(((b & 15) * 0x01010101u) & 0x08040201u, 0),
                   m1 = __vcmpne4(((b >> 4) * 0x01010101u) & 0x08040201u, 0);
    return make_uint4(m0, m0 & 0x01010101u, m1, m1 & 0x01010101u);
}
#endif
// 8 nibbles of q4 through a 16-entry int8 table (4 words): the low nibbles' values in .x, the high ones' in .y
// W (X5): direct-selector form on gfx: p = low 3 bits of each nibble picks within the table half, bit 3 picks the half;
// exhaustively bit-exact over all 2^32 inputs (X5). Disable with -DSTRATA_W_NO_T16.
#if defined(__HIPCC__) && !defined(STRATA_W_NO_T16)
__device__ __forceinline__ uint32_t table16_one(uint32_t x, const uint32_t (&t)[4]) {
    const uint32_t p = x & 0x07070707u;
    const uint32_t a = __builtin_amdgcn_perm(t[1], t[0], p), b = __builtin_amdgcn_perm(t[3], t[2], p);
    return __builtin_amdgcn_perm(b, a, ((x >> 1) & 0x04040404u) | 0x03020100u);
}
__device__ __forceinline__ void table16(uint32_t q4, const uint32_t (&t)[4], uint32_t& lo, uint32_t& hi) {
    lo = table16_one(q4, t);
    hi = table16_one(q4 >> 4, t);
}
#else
__device__ __forceinline__ void table16(uint32_t q4, const uint32_t (&t)[4], uint32_t& lo, uint32_t& hi) {
    uint32_t tmp[2];
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t sh = 16 * i;
        const uint32_t l = __byte_perm(t[0], t[1], q4 >> sh), h = __byte_perm(t[2], t[3], q4 >> sh);
        tmp[i] = __byte_perm(l, h, sel >> sh);
    }
    lo = __byte_perm(tmp[0], tmp[1], 0x6420);
    hi = __byte_perm(tmp[0], tmp[1], 0x7531);
}
#endif

// Raw bytes of sub-block `ib` of the block at `bp` (IQ: the 256-value super-block, ib 0..7; Q2_0: the 64-value block,
// ib 0..1; IQ4_NL: the 32-value block).
// 32 bits at a 2-byte aligned address (one load when it is 4-byte aligned)
__device__ __forceinline__ uint32_t ld32a(const uint8_t* p) {
    return ((uintptr_t) p & 3) == 0 ? *(const uint32_t*) p : ld32(p);
}
template <int T, int NW> __device__ __forceinline__ void load_unit(const uint8_t* bp, int ib, uint32_t (&w)[NW]) {
    static_assert(NW >= raw_words(T), "raw words");
    if constexpr (T == T_IQ1_M) {
        w[0] = ld32(bp + 4 * ib);
        w[1] = ld16(bp + 32 + 2 * ib);
        const uint32_t sc0 = ld16(bp + 48), sc1 = ld16(bp + 50), sc2 = ld16(bp + 52), sc3 = ld16(bp + 54);
        const uint32_t d16 = (sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u);
        const uint32_t sc_ib = ld16(bp + 48 + 2 * (ib >> 1));
        const uint32_t tmp6 = (sc_ib >> (6 * (ib & 1))) & 0x3Fu;
        w[2] = d16 | (tmp6 << 16);
    } else if constexpr (T == T_IQ2_XXS) {
        w[0] = ld32(bp + 2 + 8 * ib); w[1] = ld32(bp + 6 + 8 * ib); w[2] = ld16(bp);
    } else if constexpr (T == T_IQ2_XS) {
        w[0] = ld32(bp + 2 + 8 * ib); w[1] = ld32(bp + 6 + 8 * ib); w[2] = ld16(bp) | ((uint32_t) bp[66 + ib] << 16);
    } else if constexpr (T == T_IQ2_S) {
        w[0] = ld32(bp + 2 + 4 * ib); w[1] = ld32(bp + 34 + 4 * ib);
        w[2] = ld16(bp) | ((uint32_t) bp[66 + ib] << 16) | ((uint32_t) bp[74 + ib] << 24);
    } else if constexpr (T == T_IQ3_XXS) {
        w[0] = ld32(bp + 2 + 8 * ib); w[1] = ld32(bp + 6 + 8 * ib); w[2] = ld32(bp + 66 + 4 * ib); w[3] = ld16(bp);
    } else if constexpr (T == T_IQ3_S) {
        w[0] = ld32(bp + 2 + 8 * ib); w[1] = ld32(bp + 6 + 8 * ib); w[2] = ld32(bp + 74 + 4 * ib);
        w[3] = ld16(bp) | ((uint32_t) bp[66 + ib] << 16) | ((uint32_t) ((bp[106 + ib / 2] >> (4 * (ib & 1))) & 15) << 24);
    } else if constexpr (T == T_IQ4_XS) {
#pragma unroll
        for (int k = 0; k < 4; ++k) w[k] = ld32(bp + 8 + 16 * ib + 4 * k);
        const uint32_t ls = ((bp[4 + ib / 2] >> (4 * (ib & 1))) & 15) | (((ld16(bp + 2) >> (2 * ib)) & 3) << 4);
        w[4] = ld16(bp) | (ls << 16);
    } else if constexpr (T == T_IQ4_NL) {
#pragma unroll
        for (int k = 0; k < 4; ++k) w[k] = ld32(bp + 2 + 4 * k);
        w[4] = ld16(bp);
    } else if constexpr (T == T_NVFP4) {   // d[4], qs[32] (36 bytes): sub-block ib (0, 1) = values 32 ib.. = qs bytes 16 ib.. and the scale bytes 2 ib, 2 ib + 1
#pragma unroll
        for (int k = 0; k < 4; ++k) w[k] = ld32a(bp + 4 + 16 * ib + 4 * k);
        w[4] = ld16(bp + 2 * ib);
    } else if constexpr (T == T_Q4_K || T == T_Q5_K) {
        // qs: 32 bytes of the sub-block pair (ib / 2), the nibble chosen in convert; w[8] = d | dmin << 16; w[9]: the
        // scale/min bytes (get_scale_min_k4's: ib < 4: sc[ib], sc[ib + 4]; else sc[ib + 4], sc[ib - 4], sc[ib]), ib << 24
        constexpr int QS = T == T_Q4_K ? 16 : 48;
        const uint8_t* q = bp + QS + 32 * (ib >> 1);
#pragma unroll
        for (int k = 0; k < 8; ++k) w[k] = ld32a(q + 4 * k);
        w[8] = ld32a(bp);
        const uint8_t* sc = bp + 4;
        w[9] = ib < 4 ? (uint32_t) sc[ib] | ((uint32_t) sc[ib + 4] << 8)
                      : (uint32_t) sc[ib + 4] | ((uint32_t) sc[ib - 4] << 8) | ((uint32_t) sc[ib] << 16);
        w[9] |= (uint32_t) ib << 24;
        if constexpr (T == T_Q5_K) {
#pragma unroll
            for (int k = 0; k < 8; ++k) w[10 + k] = ld32a(bp + 16 + 4 * k);   // qh
        }
    } else if constexpr (T == T_Q5_0) {   // d, qh, qs[16] (22 bytes: 2-byte aligned only)
#pragma unroll
        for (int k = 0; k < 4; ++k) w[k] = ld32(bp + 6 + 4 * k);
        w[4] = ld32(bp + 2);
        w[5] = ld16(bp);
    } else if constexpr (T == T_Q5_1) {   // d, m, qh, qs[16]
#pragma unroll
        for (int k = 0; k < 4; ++k) w[k] = ld32a(bp + 8 + 4 * k);
        w[4] = ld32a(bp + 4);
        w[5] = ld32a(bp);
    } else if constexpr (T == T_Q8_0) {   // d, qs[32]
#pragma unroll
        for (int k = 0; k < 8; ++k) w[k] = ld32(bp + 2 + 4 * k);
        w[8] = ld16(bp);
    } else if constexpr (T == T_Q6_K) {
        // ql[128], qh[64], scales[16] (int8), d (210 bytes: 2-byte aligned only).  Sub-block ib = values 32 ib.. of the 256: half
        // n = ib / 4, quarter r = ib % 4 (ggml's dequantize_row_q6_K): low nibbles from ql[64 n + 32 (r & 1) ..] (bits 4 (r >> 1)..),
        // two high bits from qh[32 n ..] (bits 2 r..), scales[8 n + 2 r] for values 0-15 and [.. + 1] for 16-31.  w[0..7] ql, w[8..15]
        // qh, w[16] = d | the two scales << 16, w[17] = r
        const int n = ib >> 2, r = ib & 3;
#pragma unroll
        for (int k = 0; k < 8; ++k) w[k] = ld32(bp + 64 * n + 32 * (r & 1) + 4 * k);
#pragma unroll
        for (int k = 0; k < 8; ++k) w[8 + k] = ld32(bp + 128 + 32 * n + 4 * k);
        w[16] = ld16(bp + 208) | (ld16(bp + 192 + 8 * n + 2 * r) << 16);
        w[17] = (uint32_t) r;
    } else if constexpr (T == T_TQ2_T) {
        // (STRATA_PF_FUSED_TQ=1) sub-block ib = steps 8 ib .. 8 ib + 7 of the block {fp16 d; qs[32]}: step t's state is
        // qs[(t + 31) % 32] << 8 | qs[t] (tq.cuh tq_states4), so the 8 bytes qs[8 ib ..] and the byte before them (circular)
        w[0] = ld32(bp + 2 + 8 * ib); w[1] = ld32(bp + 6 + 8 * ib); w[2] = bp[2 + ((8 * ib + 31) & 31)]; w[3] = ld16(bp);
    } else if constexpr (T == T_TQK6 || T == T_TQK7) {
        // (STRATA_PF_FUSED_TQ=1) {fp16 d; qs[4 K]}, qs a circular stream of 32 K bits (2 K u16 words, LSB first); step t's state is the 16
        // bits from stream bit (31 - t) K (tq.cuh tq_states4).  Steps 8 ib .. 8 ib + 7 lie in the 8 K + 15 bits from bit (24 - 8 ib) K: six u16
        // words from word (24 - 8 ib) K / 16, wrapped modulo 2 K, into w[0..2]; w[3] = d, w[4] = the start bit inside the first word
        constexpr int K = tq_k(T), NWD = 2 * K;   // (the u16 words of qs; NWD: NW is the template parameter)
        const int s0 = (24 - 8 * ib) * K, wb = s0 >> 4;
        uint32_t h[6];
#pragma unroll
        for (int k = 0; k < 6; ++k) h[k] = ld16(bp + 2 + 2 * ((wb + k) % NWD));
        w[0] = h[0] | (h[1] << 16); w[1] = h[2] | (h[3] << 16); w[2] = h[4] | (h[5] << 16);
        w[3] = ld16(bp);
        w[4] = (uint32_t) (s0 & 15);
    } else {   // Q2_0
        w[0] = ld32(bp + 2 + 8 * ib); w[1] = ld32(bp + 6 + 8 * ib); w[2] = ld16(bp);
    }
}

// load_unit's bytes in two passes (native_kernel's opt-in NT = 256 instances only, CUDA): `issue` loads the 16-bit and
// 8-bit pieces into registers and `take` assembles the words from them a stage later, so no instruction waits on the
// loads in the stage that issues them (in one pass the shifts and ORs right after the loads stalled every stage on a
// memory round trip).  The same bytes in the same words as load_unit.
constexpr int NP = 12;   // pieces: at most IQ4_XS's 10 halves and a byte
struct LdIssue {
    uint32_t* pc; int k;
    __device__ __forceinline__ uint32_t h(const uint8_t* p) { pc[k++] = *(const uint16_t*) p; return 0; }
    __device__ __forceinline__ uint32_t b(const uint8_t* p) { pc[k++] = *p; return 0; }
};
struct LdTake {
    const uint32_t* pc; int k;
    __device__ __forceinline__ uint32_t h(const uint8_t*) { return pc[k++]; }
    __device__ __forceinline__ uint32_t b(const uint8_t*) { return pc[k++]; }
};
template <class L> __device__ __forceinline__ uint32_t lw(L& l, const uint8_t* p) {
    const uint32_t lo = l.h(p);
    const uint32_t hi = l.h(p + 2);
    return lo | (hi << 16);
}
template <int T, class L, int NW> __device__ __forceinline__ void load_unit_l(L& l, const uint8_t* bp, int ib, uint32_t (&w)[NW]) {
    static_assert(NW >= raw_words(T), "raw words");
#ifdef STRATA_Q4_OPT
    if constexpr (T == T_IQ1_M) {
        w[0] = lw(l, bp + 4 * ib);
        w[1] = l.h(bp + 32 + 2 * ib);
        const uint32_t sc0 = l.h(bp + 48), sc1 = l.h(bp + 50), sc2 = l.h(bp + 52), sc3 = l.h(bp + 54);
        const uint32_t d16 = (sc0 >> 12) | ((sc1 >> 8) & 0x00F0u) | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u);
        const uint32_t sc_ib = (ib < 2) ? sc0 : ((ib < 4) ? sc1 : ((ib < 6) ? sc2 : sc3));
        const uint32_t tmp6 = (sc_ib >> (6 * (ib & 1))) & 0x3Fu;
        w[2] = d16 | (tmp6 << 16);
    } else
#endif
    if constexpr (T == T_IQ2_XXS || T == T_Q2_0) {
        w[0] = lw(l, bp + 2 + 8 * ib); w[1] = lw(l, bp + 6 + 8 * ib); w[2] = l.h(bp);
    } else if constexpr (T == T_IQ2_XS) {
        w[0] = lw(l, bp + 2 + 8 * ib); w[1] = lw(l, bp + 6 + 8 * ib);
        const uint32_t d = l.h(bp); const uint32_t s = l.b(bp + 66 + ib);
        w[2] = d | (s << 16);
    } else if constexpr (T == T_IQ2_S) {
        w[0] = lw(l, bp + 2 + 4 * ib); w[1] = lw(l, bp + 34 + 4 * ib);
        const uint32_t d = l.h(bp); const uint32_t qh = l.b(bp + 66 + ib); const uint32_t sc = l.b(bp + 74 + ib);
        w[2] = d | (qh << 16) | (sc << 24);
    } else if constexpr (T == T_IQ3_XXS) {
        w[0] = lw(l, bp + 2 + 8 * ib); w[1] = lw(l, bp + 6 + 8 * ib); w[2] = lw(l, bp + 66 + 4 * ib); w[3] = l.h(bp);
    } else if constexpr (T == T_IQ3_S) {
        w[0] = lw(l, bp + 2 + 8 * ib); w[1] = lw(l, bp + 6 + 8 * ib); w[2] = lw(l, bp + 74 + 4 * ib);
        const uint32_t d = l.h(bp); const uint32_t qh = l.b(bp + 66 + ib); const uint32_t sc = l.b(bp + 106 + ib / 2);
        w[3] = d | (qh << 16) | (((sc >> (4 * (ib & 1))) & 15) << 24);
    } else if constexpr (T == T_IQ4_XS) {
#pragma unroll
        for (int k = 0; k < 4; ++k) w[k] = lw(l, bp + 8 + 16 * ib + 4 * k);
        const uint32_t lo = l.b(bp + 4 + ib / 2); const uint32_t hi = l.h(bp + 2); const uint32_t d = l.h(bp);
        const uint32_t ls = ((lo >> (4 * (ib & 1))) & 15) | (((hi >> (2 * ib)) & 3) << 4);
        w[4] = d | (ls << 16);
    } else {   // IQ4_NL
        static_assert(T == T_IQ4_NL, "the CUDA native formats");
#pragma unroll
        for (int k = 0; k < 4; ++k) w[k] = lw(l, bp + 2 + 4 * k);
        w[4] = l.h(bp);
    }
}

// The sub-block as 32 int8 (q[0..7], natural order) and its scales (s0: values 0-15, s1: 16-31).
template <int T, int NW>
__device__ __forceinline__ void convert(const uint32_t (&w)[NW], const uint8_t* grid, const uint32_t (&kv)[4],
                                        uint32_t (&q)[8], float& s0, float& s1, const uint4* sgn = nullptr) {
    if constexpr (T == T_Q4_K || T == T_Q5_K) {
        const int ib = (int) (w[9] >> 24), sh = 4 * (ib & 1);
        uint32_t sc, mn;
        if (ib < 4) { sc = w[9] & 63; mn = (w[9] >> 8) & 63; }
        else {
            sc = ((w[9] & 0xF) | (((w[9] >> 8) & 0xC0) >> 2));   // sc[ib + 4] & 15 | (sc[ib - 4] >> 6) << 4
            mn = (((w[9]) >> 4) & 0xF) | (((w[9] >> 16) & 0xC0) >> 2);   // sc[ib + 4] >> 4 | (sc[ib] >> 6) << 4
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            q[k] = (w[k] >> sh) & 0x0F0F0F0Fu;
            if constexpr (T == T_Q5_K) q[k] |= ((w[10 + k] >> ib) & 0x01010101u) << 4;
        }
        s0 = half_at(w[8]) * (float) sc;
        s1 = -(half_at(w[8] >> 16) * (float) mn);
    } else if constexpr (T == T_NVFP4) {
        // each 16-value group is 8 bytes, split-half (byte j: low nibble value j, high nibble value 8 + j): the low nibbles of w[0], w[1] are values 0-7, their high
        // nibbles 8-15 (the second group: w[2], w[3]); table16 turns a word's low / high nibbles into 4 int8 each (the doubled E2M1 values, signs included)
        uint32_t l0, h0, l1, h1, l2, h2, l3, h3;
        table16(w[0], kv, l0, h0);
        table16(w[1], kv, l1, h1);
        table16(w[2], kv, l2, h2);
        table16(w[3], kv, l3, h3);
        q[0] = l0; q[1] = l1; q[2] = h0; q[3] = h1;
        q[4] = l2; q[5] = l3; q[6] = h2; q[7] = h3;
        s0 = ue4m3_half(w[4]);
        s1 = ue4m3_half(w[4] >> 8);
    } else if constexpr (T == T_Q5_0) {   // w = d (q - 16): the signed codes (like Q8_0's), no minimum
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t lo = ((w[4] >> (4 * k)) & 0xF) * 0x00204081u, hi = ((w[4] >> (16 + 4 * k)) & 0xF) * 0x00204081u;
            const uint32_t a = (w[k] & 0x0F0F0F0Fu) | ((lo & 0x01010101u) << 4);
            const uint32_t b = ((w[k] >> 4) & 0x0F0F0F0Fu) | ((hi & 0x01010101u) << 4);
            q[k] = ((a | 0x80808080u) - 0x10101010u) ^ 0x80808080u;       // a byte a in 0..31 -> the int8 a - 16
            q[4 + k] = ((b | 0x80808080u) - 0x10101010u) ^ 0x80808080u;
        }
        s0 = s1 = half_at(w[5]);
    } else if constexpr (T == T_Q5_1) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t lo = ((w[4] >> (4 * k)) & 0xF) * 0x00204081u, hi = ((w[4] >> (16 + 4 * k)) & 0xF) * 0x00204081u;
            q[k] = (w[k] & 0x0F0F0F0Fu) | ((lo & 0x01010101u) << 4);
            q[4 + k] = ((w[k] >> 4) & 0x0F0F0F0Fu) | ((hi & 0x01010101u) << 4);
        }
        s0 = half_at(w[5]);
        s1 = half_at(w[5] >> 16);
    } else if constexpr (T == T_Q8_0) {
#pragma unroll
        for (int k = 0; k < 8; ++k) q[k] = w[k];
        s0 = s1 = half_at(w[8]);
    } else if constexpr (T == T_Q6_K) {   // w = d sc (q - 32): the signed codes, an int8 scale per 16 values, no minimum
        const int r = (int) w[17], sl = 4 * (r >> 1), sh = 2 * r;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t a = ((w[k] >> sl) & 0x0F0F0F0Fu) | (((w[8 + k] >> sh) & 0x03030303u) << 4);   // 0..63 a byte
            q[k] = ((a | 0x80808080u) - 0x20202020u) ^ 0x80808080u;                                   // the int8 a - 32
        }
        const float d = half_at(w[16]);
        s0 = d * (float) (int8_t) (w[16] >> 16);
        s1 = d * (float) (int8_t) (w[16] >> 24);
    } else if constexpr (is_tq(T)) {
        // (STRATA_PF_FUSED_TQ=1) the 8 steps' 15-bit states, each x = s * 0x9e3779b1 -> codebook points x >> 21 and (x >> 10) & 2047, two
        // int8 each (tq_lut_i8 in shared memory): 4 weights a step, in weight order, as tq.cuh's tq_lane_to_q8 packs them for MMQ; one scale
        // d * TQ_LUT_I8_SCALE for the block
        const uint16_t* lut = (const uint16_t*) grid;
        uint32_t st[8];
        if constexpr (T == T_TQ2_T) {
            uint32_t prev = w[2];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t b = (w[j >> 2] >> (8 * (j & 3))) & 0xFFu;
                st[j] = (prev << 8) | b;
                prev = b;
            }
        } else {
            constexpr int K = tq_k(T);
            const uint64_t lo = (uint64_t) w[0] | ((uint64_t) w[1] << 32), hi = (uint64_t) w[1] | ((uint64_t) w[2] << 32);
            const int r = (int) w[4];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int rel = r + (7 - j) * K;   // <= 15 + 7 K: inside the 96 bits
                st[j] = (uint32_t) ((rel <= 48 ? lo >> rel : hi >> (rel - 32)) & 0xFFFFu);
            }
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t x = (st[j] & 0x7FFFu) * 0x9e3779b1u;   // (TQ_STATE_MASK: 15 state bits)
            q[j] = (uint32_t) lut[x >> 21] | ((uint32_t) lut[(x >> 10) & 2047u] << 16);
        }
        s0 = s1 = half_at(w[3]) * TQ_LUT_I8_SCALE;
    } else if constexpr (T == T_IQ1_M) {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qs_l = (w[0] >> (8 * l)) & 0xFFu;
            const uint32_t qh_l = (w[1] >> (4 * l)) & 0x0Fu;
            const uint32_t g = iq1s_grid_gpu[qs_l | ((qh_l & 7u) << 8)];
            const uint32_t g0 = g & 0x0F0F0F0Fu;
            const uint32_t g1 = (g >> 4) & 0x0F0F0F0Fu;
            const uint32_t off = (qh_l & 8u) ? 0x09090909u : 0x07070707u;
            q[2 * l]     = (((g0 << 3) | 0x80808080u) - off) ^ 0x80808080u;
            q[2 * l + 1] = (((g1 << 3) | 0x80808080u) - off) ^ 0x80808080u;
        }
        const float d = half_at(w[2] & 0xFFFFu) * 0.125f;
        const uint32_t tmp6 = (w[2] >> 16) & 0x3Fu;
        s0 = d * (float) (2 * (tmp6 & 7u) + 1);
        s1 = d * (float) (2 * ((tmp6 >> 3) & 7u) + 1);
    } else if constexpr (T == T_IQ2_XXS) {
        const uint2* g = (const uint2*) grid;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 e = g[(w[0] >> (8 * l)) & 255];
#if defined(__HIPCC__)
            signed8t(e.x, e.y, sgn[(w[1] >> (7 * l)) & 127], q[2 * l], q[2 * l + 1]);
#else
            signed8(e.x, e.y, unpack_ksigns(w[1] >> (7 * l)), q[2 * l], q[2 * l + 1]);
#endif
        }
        s0 = s1 = half_at(w[2]) * (float) ((w[1] >> 27) | 1) * 0.125f;
    } else if constexpr (T == T_IQ2_XS) {
        const uint2* g = (const uint2*) grid;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t c = (w[l >> 1] >> (16 * (l & 1))) & 0xFFFF;
            const uint2 e = g[c & 511];
#if defined(__HIPCC__)
            signed8t(e.x, e.y, sgn[(c >> 9) & 127], q[2 * l], q[2 * l + 1]);
#else
            signed8(e.x, e.y, unpack_ksigns(c >> 9), q[2 * l], q[2 * l + 1]);
#endif
        }
        const float d = half_at(w[2]);
        const uint32_t sc = w[2] >> 16;
        s0 = d * (float) (2 * (sc & 15) + 1) * 0.125f;
        s1 = d * (float) (2 * ((sc >> 4) & 15) + 1) * 0.125f;
    } else if constexpr (T == T_IQ2_S) {
        const uint2* g = (const uint2*) grid;
        const uint32_t qh = (w[2] >> 16) & 255;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 e = g[((w[0] >> (8 * l)) & 255) | ((qh << (8 - 2 * l)) & 0x300)];
#if defined(__HIPCC__)
            signed8t(e.x, e.y, sgn[(w[1] >> (8 * l)) & 255], q[2 * l], q[2 * l + 1]);
#else
            signed8(e.x, e.y, ((w[1] >> (8 * l)) & 255) * 0x01010101u, q[2 * l], q[2 * l + 1]);
#endif
        }
        const float d = half_at(w[2]);
        const uint32_t sc = w[2] >> 24;
        s0 = d * (float) (2 * (sc & 15) + 1) * 0.125f;
        s1 = d * (float) (2 * (sc >> 4) + 1) * 0.125f;
    } else if constexpr (T == T_IQ3_XXS) {
        const uint32_t* g = (const uint32_t*) grid;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t i0 = (w[l >> 1] >> (16 * (l & 1))) & 255, i1 = (w[l >> 1] >> (16 * (l & 1) + 8)) & 255;
#if defined(__HIPCC__)
            signed8t(g[i0], g[i1], sgn[(w[2] >> (7 * l)) & 127], q[2 * l], q[2 * l + 1]);
#else
            signed8(g[i0], g[i1], unpack_ksigns(w[2] >> (7 * l)), q[2 * l], q[2 * l + 1]);
#endif
        }
        s0 = s1 = half_at(w[3]) * (float) (2 * (w[2] >> 28) + 1) * 0.25f;
    } else if constexpr (T == T_IQ3_S) {
        const uint32_t* g = (const uint32_t*) grid;
        const uint32_t qh = (w[3] >> 16) & 255;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t i0 = (w[l >> 1] >> (16 * (l & 1))) & 255, i1 = (w[l >> 1] >> (16 * (l & 1) + 8)) & 255;
#if defined(__HIPCC__)
            signed8t(g[i0 | ((qh << (8 - 2 * l)) & 256)], g[i1 | ((qh << (7 - 2 * l)) & 256)],
                     sgn[(w[2] >> (8 * l)) & 255], q[2 * l], q[2 * l + 1]);
#else
            signed8(g[i0 | ((qh << (8 - 2 * l)) & 256)], g[i1 | ((qh << (7 - 2 * l)) & 256)],
                    ((w[2] >> (8 * l)) & 255) * 0x01010101u, q[2 * l], q[2 * l + 1]);
#endif
        }
        s0 = s1 = half_at(w[3]) * (float) (1 + 2 * (w[3] >> 24));
    } else if constexpr (T == T_IQ4_XS || T == T_IQ4_NL) {
#pragma unroll
        for (int k = 0; k < 4; ++k) table16(w[k], kv, q[k], q[4 + k]);
        s0 = s1 = T == T_IQ4_XS ? half_at(w[4]) * (float) ((int) (w[4] >> 16) - 32) : half_at(w[4]);
    } else {   // Q2_0: code - 1 via a byte table {-1, 0, 1, 2}
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const uint32_t c = (w[h >> 1] >> (16 * (h & 1))) & 0xFFFF;
            const uint32_t qe = __byte_perm(0x020100FFu, 0x020100FFu, c & 0x7777);
            const uint32_t qo = __byte_perm(0x020100FFu, 0x020100FFu, (c >> 2) & 0x7777);
            q[2 * h] = __byte_perm(qe, qo, 0x5140);
            q[2 * h + 1] = __byte_perm(qe, qo, 0x7362);
        }
        s0 = s1 = half_at(w[2]);
    }
}

template <int T> __device__ __forceinline__ const void* grid_src() {
    if constexpr (T == T_IQ2_XXS) return iq2xxs_grid;
    else if constexpr (T == T_IQ2_XS) return iq2xs_grid;
    else if constexpr (T == T_IQ2_S) return iq2s_grid;
    else if constexpr (T == T_IQ3_XXS) return iq3xxs_grid;
    else if constexpr (T == T_IQ3_S) return iq3s_grid;
    else if constexpr (is_tq(T)) return tq_lut_i8;   // (STRATA_PF_FUSED_TQ=1)
    else return nullptr;
}
#endif
#if !defined(STRATA_FUSED_DECODE_ONLY)   // (tests/cuda/prefill_decode_golden.cu: the decode above only)
// One work item = (TR routed rows of expert e - one or two of group()'s 64-row tiles -, a block of WR weight rows);
// a persistent grid walks the batch's items.  GU: gate/up rows of WR / 2 features (format WT) against the rows'
// tokens' activations, SwiGLU, H to int8 per 32 features into `out`.  !GU: down rows (format WT) against H, FP32 into
// `dm`.  Warp (wf, wt): weight rows 64 wf.. as four m16 tiles (GU: a tile = 8 features, gate rows as mma rows 0-7 and
// up rows as 8-15, so a lane holds gate and up of one feature), routed rows 16 wt.. as two n8.
// NT (STRATA_PF_FUSED_NT=256, sm_80+ opt-in): 256 threads, two blocks a multiprocessor - one block's products run while
// the other waits at a barrier.  WW 2 only (its 2 WR = 256 decode units are the block's threads); a work item is 128
// weight rows x one 64-row tile.  Every output is the same thread's sum in the same order: the same bits.  The NT = 256
// instances take a WideBatch (STRATA_PF_BATCH up to kBatchRoom experts a launch), the default ones Batch.
//
// F16 (STRATA_PF_FUSED_F16=1, NT 256 only; changes the output at rounding level): the decoded weights times their
// scales as F16 and the activations times theirs as F16, m16n8k16 F16 products into FP32 accumulators - no FP32 work
// per 32 values.  The k order inside a 16-value group is permuted the same way for both operands (stored half2 word t
// holds values 4t, 4t + 1 and word 4 + t values 4t + 2, 4t + 3), so the activations' int8 ldmatrix fragments become
// the F16 B fragments in registers; the accumulator layout, and so the epilogues, are the int8 kernel's.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
// (CUDA, STRATA_PF_FUSED_KQ=1, A1b) a register-lean load of the K-quant gate/up sub-blocks.  The row's two decode threads (uj 0
// and 1, adjacent lanes) read the same 32 qs bytes (Q5_K also the same 32 qh bytes) and each keeps one nibble (one bit) of every
// byte: here each loads only its half (16 bytes: bytes 16 uj ..) and the two halves are swapped by a shuffle when the stage is
// decoded (kq_lean_expand), so a thread holds 6 (Q4_K) / 10 (Q5_K) raw words across a stage instead of load_unit's 10 / 18.
// The words kq_lean_expand gives are load_unit's: convert<WT> and so the arithmetic are unchanged.
template <int T> __host__ __device__ constexpr int kq_lean_words() { return T == T_Q4_K ? 6 : 10; }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
__device__ __forceinline__ void kq_unpack_hdr16(uint4 hdr, int ib, uint32_t& w4, uint32_t& w5) {
    w4 = hdr.x;
    const int sh = (ib & 3) << 3;
    const uint32_t b0 = (hdr.y >> sh) & 0xFFu;
    const uint32_t b1 = (hdr.z >> sh) & 0xFFu;
    if (ib < 4) {
        w5 = b0 | (b1 << 8) | ((uint32_t) ib << 24);
    } else {
        const uint32_t b2 = (hdr.w >> sh) & 0xFFu;
        w5 = b2 | (b0 << 8) | (b1 << 16) | ((uint32_t) ib << 24);
    }
}
template <int T> __device__ __forceinline__ void kq_lean_load_al16(const uint8_t* bp, int ib, int uj, uint32_t (&w)[kq_lean_words<T>()]) {
    constexpr int QS = T == T_Q4_K ? 16 : 48;
    const uint4 qv = *reinterpret_cast<const uint4*>(bp + QS + 32 * (ib >> 1) + 16 * uj);
    w[0] = qv.x; w[1] = qv.y; w[2] = qv.z; w[3] = qv.w;
    kq_unpack_hdr16(*reinterpret_cast<const uint4*>(bp), ib, w[4], w[5]);
    if constexpr (T == T_Q5_K) {
        const uint4 hv = *reinterpret_cast<const uint4*>(bp + 16 + 16 * uj);
        w[6] = hv.x; w[7] = hv.y; w[8] = hv.z; w[9] = hv.w;
    }
}
#endif
template <int T> __device__ __forceinline__ void kq_lean_load(const uint8_t* bp, int ib, int uj, uint32_t (&w)[kq_lean_words<T>()]) {
    constexpr int QS = T == T_Q4_K ? 16 : 48;
    const uint8_t* q = bp + QS + 32 * (ib >> 1) + 16 * uj;
#pragma unroll
    for (int k = 0; k < 4; ++k) w[k] = ld32a(q + 4 * k);
    w[4] = ld32a(bp);
    const uint8_t* sc = bp + 4;
    w[5] = ib < 4 ? (uint32_t) sc[ib] | ((uint32_t) sc[ib + 4] << 8)
                  : (uint32_t) sc[ib + 4] | ((uint32_t) sc[ib - 4] << 8) | ((uint32_t) sc[ib] << 16);
    w[5] |= (uint32_t) ib << 24;
    if constexpr (T == T_Q5_K) {
#pragma unroll
        for (int k = 0; k < 4; ++k) w[6 + k] = ld32a(bp + 16 + 16 * uj + 4 * k);   // qh
    }
}
// load_unit's words from the lean ones and the partner thread's (lane ^ 1: every lane of the warp calls this)
template <int T> __device__ __forceinline__ void kq_lean_expand(const uint32_t (&w)[kq_lean_words<T>()], int uj, uint32_t (&f)[raw_words(T)]) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t o = __shfl_xor_sync(0xffffffffu, w[k], 1);
        f[k] = uj ? o : w[k];
        f[4 + k] = uj ? w[k] : o;
    }
    f[8] = w[4];
    f[9] = w[5];
    if constexpr (T == T_Q5_K) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t o = __shfl_xor_sync(0xffffffffu, w[6 + k], 1);
            f[10 + k] = uj ? o : w[6 + k];
            f[14 + k] = uj ? w[6 + k] : o;
        }
    }
}
// (CUDA, STRATA_PF_FUSED_Q6K=1) the same for the Q6_K gate/up: the row's two decode threads take sub-blocks 2 k and 2 k + 1 of a stage,
// whose low nibbles are different ql bytes (each loads its own 32) but whose two high bits come from the same 32 qh bytes: each loads
// half of them (bytes 16 uj ..) and the halves are swapped when the stage is decoded.  14 raw words across a stage instead of 18; the
// words kq_lean_expand gives are load_unit<T_Q6_K>'s, so convert and the arithmetic are unchanged.  (Explicit specializations: the
// Q4_K / Q5_K forms above are not touched.)
template <> __host__ __device__ constexpr int kq_lean_words<T_Q6_K>() { return 14; }
template <> __device__ __forceinline__ void kq_lean_load<T_Q6_K>(const uint8_t* bp, int ib, int uj, uint32_t (&w)[14]) {
    const int n = ib >> 2, r = ib & 3;
#pragma unroll
    for (int k = 0; k < 8; ++k) w[k] = ld32(bp + 64 * n + 32 * (r & 1) + 4 * k);
#pragma unroll
    for (int k = 0; k < 4; ++k) w[8 + k] = ld32(bp + 128 + 32 * n + 16 * uj + 4 * k);
    w[12] = ld16(bp + 208) | (ld16(bp + 192 + 8 * n + 2 * r) << 16);
    w[13] = (uint32_t) r;
}
template <> __device__ __forceinline__ void kq_lean_expand<T_Q6_K>(const uint32_t (&w)[14], int uj, uint32_t (&f)[raw_words(T_Q6_K)]) {
#pragma unroll
    for (int k = 0; k < 8; ++k) f[k] = w[k];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t o = __shfl_xor_sync(0xffffffffu, w[8 + k], 1);
        f[8 + k] = uj ? o : w[8 + k];
        f[12 + k] = uj ? w[8 + k] : o;
    }
    f[16] = w[12];
    f[17] = w[13];
}
#endif

#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// Unified coalesced FP32 down-projection epilogue aliasing wt SMEM (1,152 B/warp <= 2 * WT_BYTES for every WW/NT/F16).
// Stages 8x32 FP32 into padded stride-36 SMEM (144 B/row, 0 bank conflicts), releasing all 32 acc regs immediately,
// then performs coalesced float4 (128 B/row full cache line, 100% bit-exact) stores.
constexpr int kDownEpBytes = 1152;
template <int WW, int NB, bool HAS_SCALE, bool DM16 = false>
__device__ __forceinline__ void down_epilogue_coalesced(uint8_t* __restrict__ smem_base, float* __restrict__ dm,
                                                        const float (&acc)[4][NB][4], int row0, int nrows, int rbase,
                                                        float scale) {
    static_assert((kMoeEmbd & 7) == 0, "down_epilogue_coalesced requires kMoeEmbd % 8 == 0");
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
#endif

template <int NT> using BatchOf = std::conditional_t<NT == THREADS, Batch, WideBatch>;
template <int WT, bool GU, int WW, int NT = THREADS, bool F16 = false>
__global__ void __launch_bounds__(NT, NT == THREADS ? 1 : 2)
native_kernel(const BatchOf<NT> b, const NativeGeom geo, const Tables tb, const uint8_t* __restrict__ act,
              const int32_t* __restrict__ src, uint8_t* __restrict__ out, float* __restrict__ dm) {
    [[maybe_unused]] constexpr bool DM16 = false;
#include "moe_fused_iq_body.inc"
}

#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__)
// Pure FP16-activation WideBatch fused MoE kernel (STRATA_QWEN4_PF_MOE_GROUPED=1):
// Reads FP16 X (m.mixed_h / lb.mixed_h) directly, dequantizes IQ2/IQ3 weights to exact FP16 in SMEM
// (matching iq_dequant_gu_f16 / iq_dequant_f16 precision with FP32 scale*code before FP16 round),
// runs FP16->FP32 Tensor Core MMA (mma16h), writes FP16 SwiGLU H (zero INT8 activation quant loss),
// and runs FP16->FP32 down projection into FP32 Dm. __launch_bounds__(256, 1) guarantees 0 spills
// across all 5 signed IQ formats on sm_86/sm_89.
__host__ __device__ constexpr size_t q4_f16a_smem_bytes(int t) {
    return (size_t) 2 * 128 * WLDH + (size_t) 3 * 64 * WLDH + (size_t) 64 * 4 + grid_bytes(t);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void q4_i8x4_f32_h2(uint32_t w, float sc, uint32_t& lo, uint32_t& hi) {
    const float f0 = (float) (int8_t) (w & 0xFFu) * sc;
    const float f1 = (float) (int8_t) ((w >> 8) & 0xFFu) * sc;
    const float f2 = (float) (int8_t) ((w >> 16) & 0xFFu) * sc;
    const float f3 = (float) (int8_t) (w >> 24) * sc;
    const __half2 lv = __floats2half2_rn(f0, f1);
    const __half2 hv = __floats2half2_rn(f2, f3);
    lo = *(const uint32_t*) &lv;
    hi = *(const uint32_t*) &hv;
}
#endif

template <int WT, bool GU, bool EXACT_SMALLM = false>
__global__ void __launch_bounds__(256, 1)
native_f16a_kernel(const WideBatch b, const NativeGeom geo, const Tables tb, const uint16_t* __restrict__ act,
                   const int32_t* __restrict__ src, uint16_t* __restrict__ out, float* __restrict__ dm) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int NT = 256, WW = 2, WR = 128, TR = 64, AST = 3;
    constexpr int WT_BYTES = WR * WLDH;
    constexpr int ACT_STAGE = TR * WLDH;
    constexpr int NS = (GU ? GU_ROWS_K : D_ROWS_K) / 64;
    constexpr int NFB = (GU ? GU_ROWS_N : D_ROWS_N) / WR;
    constexpr int ACT_LD_H = GU ? GU_ROWS_K : D_ROWS_K;
    constexpr int BS = block_bytes(WT);
    constexpr int RAW = raw_words(WT) > 5 ? raw_words(WT) : 5;


    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* wt = smem;                                       // [2][WR][WLDH] FP16 decoded weights
    uint8_t* stages = wt + 2 * WT_BYTES;                      // [3][TR][WLDH] FP16 activations
    int* srow = (int*) (stages + AST * ACT_STAGE);            // [TR] row indices
    uint8_t* sgrid = (uint8_t*) (srow + TR);                  // codebook

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, tig = lane & 3;
    const int wf = warp % WW, nb0 = 16 * (warp / WW);
    if constexpr (grid_bytes(WT) > 0) {
        const uint32_t* gs = (const uint32_t*) grid_src<WT>();
        for (int i = tid; i < grid_bytes(WT) / 4; i += NT) ((uint32_t*) sgrid)[i] = gs[i];
    }
    uint32_t kv[4] = {};
    const int lm = lane >> 3, l8 = lane & 7;
    const int a_off = (64 * wf + 8 * (lm & 1) + l8) * WLDH + 16 * (lm >> 1);
    const int b_off = (nb0 + 8 * (lm >> 1) + l8) * WLDH + 16 * (lm & 1);
    const int ur = tid >> 1, uj = tid & 1;

    const int t0 = tb.ts[b.e0], nwork = (tb.ts[b.e1] - t0) * NFB;
    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const int2 tl = tb.tiles[t0 + w / NFB];
        const int fb = w % NFB, e = tl.x, row0 = tl.y;
        int sk_mask = 31;
        if constexpr (EXACT_SMALLM) {
            const int m_exp = tb.off[e + 1] - tb.off[e];
            if (m_exp < 2) continue;
            if constexpr (GU) {
                // Match cuBLAS sm_89 CUBLAS_COMPUTE_32F split-K accumulation order:
                // M in [2,16]: splitK=1 (no flush); M in [17,32]: splitK=8 (every 4 stages = 256 cols);
                // M >= 33: splitK=4 (every 8 stages = 512 cols). Down (K=512) uses splitK=1 for all M>=2.
                if (m_exp >= 33 && (NS % 8) == 0) sk_mask = 7;
                else if (m_exp >= 17 && (NS % 4) == 0) sk_mask = 3;
            }
        }
        const int nrows = min(TR, tb.off[e + 1] - row0);
        const uint8_t* blob = b.blob[e - b.e0];
        const int rbase = fb * WR;
        const uint8_t* wrow = GU ? blob + ((ur & 8) ? geo.up_off : 0) +
                                       (size_t) (fb * (WR / 2) + 8 * (ur >> 4) + (ur & 7)) * geo.gu_row
                                 : blob + geo.down_off + (size_t) (rbase + ur) * geo.d_row;

        auto unit = [&](int s) -> const uint8_t* { return wrow + (s >> 2) * BS; };
        auto sub = [&](int s) -> int { return 2 * (s & 3) + uj; };
        auto prefetch_sb = [&](int sb) {
            if (sb >= NS / 4) return;
            const uint8_t* p = wrow + sb * BS;
            pf_l2(p);
            if (BS > 64) pf_l2(p + 64);
        };
        constexpr int PF = 1;
        if constexpr (GU) {
            if (uj == 0) prefetch_sb(0);
        } else if (uj == 0) {
            for (int o = 0; o < geo.d_row + 127; o += 256) pf_l2(wrow + min(o, (int) geo.d_row - 1));
        }

        __syncthreads();
        if (tid < TR) srow[tid] = tid < nrows ? (GU ? src[row0 + tid] : row0 + tid) : -1;
        __syncthreads();

        auto load_act = [&](int s) {
            uint8_t* st = stages + (s % AST) * ACT_STAGE;
            for (int c = tid; c < TR * 8; c += NT) {
                const int r = c >> 3, q = c & 7;
                if (r < nrows) {
                    cp16(st + r * WLDH + q * 16, act + (size_t) srow[r] * ACT_LD_H + s * 64 + q * 8);
                } else {
                    *(uint4*) (st + r * WLDH + q * 16) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        };
        auto put = [&](const uint32_t (&raw)[RAW], int buf) {
            uint32_t q[8];
            float s0, s1;
            convert<WT>(raw, sgrid, kv, q, s0, s1);
            uint4* dst = (uint4*) (wt + buf * WT_BYTES + ur * WLDH + 64 * uj);
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const float sc = k ? s1 : s0;
                uint32_t lo[4], hi[4];
#pragma unroll
                for (int ww = 0; ww < 4; ++ww) q4_i8x4_f32_h2(q[4 * k + ww], sc, lo[ww], hi[ww]);
                dst[2 * k] = make_uint4(lo[0], hi[0], lo[1], hi[1]);
                dst[2 * k + 1] = make_uint4(lo[2], hi[2], lo[3], hi[3]);
            }
        };

#pragma unroll
        for (int s = 0; s < AST - 1; ++s) {
            if (s < NS) load_act(s);
            cp_commit();
        }
        uint32_t raw[RAW] = {};
        uint32_t pc[NP];
        auto issue = [&](int s) { LdIssue l{pc, 0}; uint32_t tmp[5]; load_unit_l<WT>(l, unit(s), sub(s), tmp); };
        auto take = [&](int s) { LdTake l{pc, 0}; load_unit_l<WT>(l, unit(s), sub(s), raw); };
        load_unit<WT>(unit(0), sub(0), raw);
        if (2 < NS) issue(2);
        put(raw, 0);
        load_unit<WT>(unit(1), sub(1), raw);

        const bool on0 = nb0 < nrows, on1 = nb0 + 8 < nrows;
        float acc[4][2][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int n = 0; n < 2; ++n)
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[i][n][q] = 0.0f;
        float tot[4][2][4];
        if constexpr (EXACT_SMALLM && GU) {
            if (sk_mask < 31) {
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int n = 0; n < 2; ++n)
#pragma unroll
                        for (int q = 0; q < 4; ++q) tot[i][n][q] = 0.0f;
            }
        }

        for (int s = 0; s < NS; ++s) {
            cp_wait<AST - 2>();
            __syncthreads();
            if (s + AST - 1 < NS) load_act(s + AST - 1);
            cp_commit();
            if constexpr (GU) {
                if ((s & 3) == 0 && uj == 0) prefetch_sb((s >> 2) + PF);
            }
            if (on0) {
                const uint8_t* W = wt + (s & 1) * WT_BYTES;
                const uint8_t* sa = stages + (s % AST) * ACT_STAGE;
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    uint32_t bv[4];
                    ldsm4(bv, sa + b_off + 32 * kk);
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        uint32_t a[4];
                        ldsm4(a, W + a_off + 16 * i * WLDH + 32 * kk);
                        mma16h(acc[i][0], a, bv[0], bv[1]);
                        if (on1) mma16h(acc[i][1], a, bv[2], bv[3]);
                    }
                }
                if constexpr (EXACT_SMALLM && GU) {
                    if (sk_mask < 31 && ((s & sk_mask) == sk_mask)) {
#pragma unroll
                        for (int i = 0; i < 4; ++i)
#pragma unroll
                            for (int n = 0; n < 2; ++n)
#pragma unroll
                                for (int q = 0; q < 4; ++q) {
                                    tot[i][n][q] += acc[i][n][q];
                                    acc[i][n][q] = 0.0f;
                                }
                    }
                }
            }
            if (s + 1 < NS) {
                put(raw, (s + 1) & 1);
                if (s + 2 < NS) {
                    take(s + 2);
                    if (s + 3 < NS) issue(s + 3);
                }
            }
        }
        cp_wait<0>();
        if constexpr (!GU) __syncthreads();
        if (on0) {
            if constexpr (GU) {
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    if (n == 1 && !on1) break;
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int r = nb0 + 8 * n + 2 * tig + c;
                        if (r < nrows) {
                            uint16_t* oh = out + (size_t) (row0 + r) * D_ROWS_K + (WR / 2) * fb + 32 * wf + g;
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                const float gt = (EXACT_SMALLM && sk_mask < 31) ? tot[i][n][c] : acc[i][n][c];
                                const float up = (EXACT_SMALLM && sk_mask < 31) ? tot[i][n][2 + c] : acc[i][n][2 + c];
                                const float hv = (EXACT_SMALLM ? __fdiv_rn(gt, 1.0f + __expf(-gt)) : (gt / (1.0f + expf(-gt)))) * up;
                                oh[8 * i] = __half_as_ushort(__float2half(isfinite(hv) ? fminf(fmaxf(hv, -65504.0f), 65504.0f) : 0.0f));
                            }
                        }
                    }
                }
            } else {
                down_epilogue_coalesced<2, 2, false>(smem, dm, acc, row0, nrows, rbase, 1.0f);
            }
        }
        if constexpr (!GU) __syncthreads();
    }
#else
    (void) b; (void) geo; (void) tb; (void) act; (void) src; (void) out; (void) dm;
#endif
}

// STRATA_QWEN4_PF_F16A_OPT=1 (opt-in under STRATA_Q4_OPT, default 0):
// 2-CTA/SM occupancy-tuned pure FP16-activation WideBatch fused MoE kernel (0-ULP bit-exact with native_f16a_kernel):
// - 128-byte XOR-swizzled SMEM rows (zero bank conflicts on cp.async.cg.16, STS.128, and ldmatrix.x4; saves 16 B/row)
// - AST=2 double-buffered cp.async activation staging (saves 11.25 KB SMEM vs AST=3)
// - Register-resident activation row pointers (eliminates srow[64] SMEM + 1 __syncthreads() per tile)
// - Fits <= 49 KB SMEM -> 2 resident CTAs/SM on Ada sm_89 (100 KB SMEM/SM, <= 128 regs/thread, 0 spills)
// - Hoisted on1 branch + double-buffered ldsm4 fragments in inner MMA loop
__host__ __device__ constexpr bool q4_f16a_opt_sgrid_in_smem(int t) {
    return grid_bytes(t) > 0;
}
__host__ __device__ constexpr size_t q4_f16a_opt_smem_bytes(int t) {
    return (size_t) 2 * 128 * 128 + (size_t) 2 * 64 * 128 + (q4_f16a_opt_sgrid_in_smem(t) ? (size_t) grid_bytes(t) : 0);
}

template <int WT, bool GU>
__global__ void __launch_bounds__(256, 2)
native_f16a_opt_kernel(const WideBatch b, const NativeGeom geo, const Tables tb, const uint16_t* __restrict__ act,
                       const int32_t* __restrict__ src, uint16_t* __restrict__ out, float* __restrict__ dm) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int NT = 256, WW = 2, WR = 128, TR = 64, AST = 2, WLD_OPT = 128;
    constexpr int WT_BYTES = WR * WLD_OPT;
    constexpr int ACT_STAGE = TR * WLD_OPT;
    constexpr int NS = (GU ? GU_ROWS_K : D_ROWS_K) / 64;
    constexpr int NFB = (GU ? GU_ROWS_N : D_ROWS_N) / WR;
    constexpr int ACT_LD_H = GU ? GU_ROWS_K : D_ROWS_K;
    constexpr int BS = block_bytes(WT);
    constexpr int RAW = raw_words(WT) > 5 ? raw_words(WT) : 5;
    constexpr bool USE_SGRID = q4_f16a_opt_sgrid_in_smem(WT);

    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* wt = smem;                                       // [2][WR][128] XOR-swizzled FP16 decoded weights
    uint8_t* stages = wt + 2 * WT_BYTES;                      // [2][TR][128] XOR-swizzled FP16 activations
    uint8_t* sgrid_sm = stages + AST * ACT_STAGE;             // optional 1 KB codebook (IQ3_XXS)

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, tig = lane & 3;
    const int wf = warp % WW, nb0 = 16 * (warp / WW);
    const uint8_t* sgrid = nullptr;
    if constexpr (USE_SGRID) {
        const uint32_t* gs = (const uint32_t*) grid_src<WT>();
        for (int i = tid; i < grid_bytes(WT) / 4; i += NT) ((uint32_t*) sgrid_sm)[i] = gs[i];
        sgrid = sgrid_sm;
    } else if constexpr (grid_bytes(WT) > 0) {
        sgrid = (const uint8_t*) grid_src<WT>();
    }
    uint32_t kv[4] = {};
    const int lm = lane >> 3, l8 = lane & 7;
    const int a_row_base = (64 * wf + 8 * (lm & 1) + l8) * WLD_OPT;
    const int a_q0 = (lm >> 1) ^ l8;
    const int b_row_base = (nb0 + 8 * (lm >> 1) + l8) * WLD_OPT;
    const int b_q0 = (lm & 1) ^ l8;
    const int ur = tid >> 1, uj = tid & 1;
    const int ur_swz = ur & 7;
    const int r0 = tid >> 3, q_act = tid & 7;
    const int r1 = r0 + 32;
    const int dst0_off = r0 * WLD_OPT + ((q_act ^ (r0 & 7)) << 4);
    const int dst1_off = r1 * WLD_OPT + ((q_act ^ (r1 & 7)) << 4);

    if constexpr (USE_SGRID) __syncthreads();

    const int t0 = tb.ts[b.e0], nwork = (tb.ts[b.e1] - t0) * NFB;
    bool need_entry_sync = false;
    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const int2 tl = tb.tiles[t0 + w / NFB];
        const int fb = w % NFB, e = tl.x, row0 = tl.y;
        const int nrows = min(TR, tb.off[e + 1] - row0);
        const uint8_t* blob = b.blob[e - b.e0];
        const int rbase = fb * WR;
        const uint8_t* wrow = GU ? blob + ((ur & 8) ? geo.up_off : 0) +
                                       (size_t) (fb * (WR / 2) + 8 * (ur >> 4) + (ur & 7)) * geo.gu_row
                                 : blob + geo.down_off + (size_t) (rbase + ur) * geo.d_row;

        auto unit = [&](int s) -> const uint8_t* { return wrow + (s >> 2) * BS; };
        auto sub = [&](int s) -> int { return 2 * (s & 3) + uj; };
        auto prefetch_sb = [&](int sb) {
            if (sb >= NS / 4) return;
            const uint8_t* p = wrow + sb * BS;
            pf_l2(p);
            if (BS > 64) pf_l2(p + 64);
        };
        constexpr int PF = 1;
        if constexpr (GU) {
            if (uj == 0) prefetch_sb(0);
        } else if (uj == 0) {
            for (int o = 0; o < geo.d_row + 127; o += 256) pf_l2(wrow + min(o, (int) geo.d_row - 1));
        }

        const int sr0 = r0 < nrows ? (GU ? src[row0 + r0] : row0 + r0) : -1;
        const int sr1 = r1 < nrows ? (GU ? src[row0 + r1] : row0 + r1) : -1;
        const uint16_t* ap0 = sr0 >= 0 ? (act + (size_t) sr0 * ACT_LD_H + q_act * 8) : nullptr;
        const uint16_t* ap1 = sr1 >= 0 ? (act + (size_t) sr1 * ACT_LD_H + q_act * 8) : nullptr;

        if constexpr (GU) {
            if (need_entry_sync) __syncthreads();
            need_entry_sync = true;
        }

        auto load_act = [&](int s) {
            uint8_t* st = stages + (s & 1) * ACT_STAGE;
            if (ap0 != nullptr) cp16(st + dst0_off, ap0 + s * 64);
            else *(uint4*) (st + dst0_off) = make_uint4(0u, 0u, 0u, 0u);
            if (ap1 != nullptr) cp16(st + dst1_off, ap1 + s * 64);
            else *(uint4*) (st + dst1_off) = make_uint4(0u, 0u, 0u, 0u);
        };
        auto put = [&](const uint32_t (&raw)[RAW], int buf) {
            uint32_t q[8];
            float s0, s1;
            convert<WT>(raw, sgrid, kv, q, s0, s1);
            uint8_t* dst_row = wt + buf * WT_BYTES + ur * WLD_OPT;
            const int qbase = 4 * uj;
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const float sc = k ? s1 : s0;
                uint32_t lo[4], hi[4];
#pragma unroll
                for (int ww = 0; ww < 4; ++ww) q4_i8x4_f32_h2(q[4 * k + ww], sc, lo[ww], hi[ww]);
                *(uint4*) (dst_row + (((qbase + 2 * k) ^ ur_swz) << 4)) = make_uint4(lo[0], hi[0], lo[1], hi[1]);
                *(uint4*) (dst_row + (((qbase + 2 * k + 1) ^ ur_swz) << 4)) = make_uint4(lo[2], hi[2], lo[3], hi[3]);
            }
        };

        load_act(0);
        cp_commit();

        uint32_t raw[RAW] = {};
        uint32_t pc[NP];
        auto issue = [&](int s) { LdIssue l{pc, 0}; uint32_t tmp[5]; load_unit_l<WT>(l, unit(s), sub(s), tmp); };
        auto take = [&](int s) { LdTake l{pc, 0}; load_unit_l<WT>(l, unit(s), sub(s), raw); };
        load_unit<WT>(unit(0), sub(0), raw);
        if (2 < NS) issue(2);
        put(raw, 0);
        if (1 < NS) load_unit<WT>(unit(1), sub(1), raw);

        const bool on0 = nb0 < nrows, on1 = nb0 + 8 < nrows;
        float acc[4][2][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int n = 0; n < 2; ++n)
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[i][n][q] = 0.0f;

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
            if (on0) {
                const uint8_t* W = wt + (s & 1) * WT_BYTES + a_row_base;
                const uint8_t* sa = stages + (s & 1) * ACT_STAGE + b_row_base;
                if (on1) {
#pragma unroll
                    for (int kk = 0; kk < 4; ++kk) {
                        uint32_t bv[4];
                        ldsm4(bv, sa + ((b_q0 ^ (2 * kk)) << 4));
                        const int a_off_k = (a_q0 ^ (2 * kk)) << 4;
                        uint32_t a[2][4];
                        ldsm4(a[0], W + a_off_k);
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            if (i + 1 < 4) ldsm4(a[(i + 1) & 1], W + 16 * (i + 1) * WLD_OPT + a_off_k);
                            mma16h(acc[i][0], a[i & 1], bv[0], bv[1]);
                            mma16h(acc[i][1], a[i & 1], bv[2], bv[3]);
                        }
                    }
                } else {
#pragma unroll
                    for (int kk = 0; kk < 4; ++kk) {
                        uint32_t bv[4];
                        ldsm4(bv, sa + ((b_q0 ^ (2 * kk)) << 4));
                        const int a_off_k = (a_q0 ^ (2 * kk)) << 4;
                        uint32_t a[2][4];
                        ldsm4(a[0], W + a_off_k);
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            if (i + 1 < 4) ldsm4(a[(i + 1) & 1], W + 16 * (i + 1) * WLD_OPT + a_off_k);
                            mma16h(acc[i][0], a[i & 1], bv[0], bv[1]);
                        }
                    }
                }
            }
            if (s + 1 < NS) {
                put(raw, (s + 1) & 1);
                if (s + 2 < NS) {
                    take(s + 2);
                    if (s + 3 < NS) issue(s + 3);
                }
            }
        }
        if constexpr (!GU) __syncthreads();
        if (on0) {
            if constexpr (GU) {
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    if (n == 1 && !on1) break;
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int r = nb0 + 8 * n + 2 * tig + c;
                        if (r < nrows) {
                            uint16_t* oh = out + (size_t) (row0 + r) * D_ROWS_K + (WR / 2) * fb + 32 * wf + g;
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                const float gt = acc[i][n][c], up = acc[i][n][2 + c];
                                const float hv = (gt / (1.0f + expf(-gt))) * up;
                                oh[8 * i] = __half_as_ushort(__float2half(isfinite(hv) ? fminf(fmaxf(hv, -65504.0f), 65504.0f) : 0.0f));
                            }
                        }
                    }
                }
            } else {
                down_epilogue_coalesced<2, 2, false>(smem, dm, acc, row0, nrows, rbase, 1.0f);
            }
        }
        if constexpr (!GU) __syncthreads();
    }
#else
    (void) b; (void) geo; (void) tb; (void) act; (void) src; (void) out; (void) dm;
#endif
}

// STRATA_QWEN4_PF_F16A_FAST=1 (opt-in under STRATA_Q4_OPT, default 0, T>=256):
// 0-ULP bit-exact 2-CTA/SM acceleration of native_f16a_opt_kernel across ALL 5 signed IQ formats WITH sgrid IN SMEM:
// - Single-buffered 128-byte XOR-swizzled FP16 weight tile (16 KB vs 32 KB) + double-buffered cp.async activation stages (16 KB)
//   + sgrid IN SMEM (1..8 KB) = 33..40 KB SMEM -> 2 resident CTAs/SM (grid=256) across IQ3_S / IQ2_S / IQ2_XS / IQ2_XXS / IQ3_XXS!
// - Zero L1 codebook cache thrashing, 0 spills, 100% 0-ULP bit-exact with native_f16a_kernel / native_f16a_opt_kernel.
__host__ __device__ constexpr size_t q4_f16a_fast_smem_bytes(int t) {
    return (size_t) 128 * 128 + (size_t) 2 * 64 * 128 + (size_t) grid_bytes(t);
}

template <int WT, bool GU>
__global__ void __launch_bounds__(256, 2)
native_f16a_fast_kernel(const WideBatch b, const NativeGeom geo, const Tables tb, const uint16_t* __restrict__ act,
                        const int32_t* __restrict__ src, uint16_t* __restrict__ out, float* __restrict__ dm) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int NT = 256, WW = 2, WR = 128, TR = 64, AST = 2, WLD_OPT = 128;
    constexpr int WT_BYTES = WR * WLD_OPT;
    constexpr int ACT_STAGE = TR * WLD_OPT;
    constexpr int NS = (GU ? GU_ROWS_K : D_ROWS_K) / 64;
    constexpr int NFB = (GU ? GU_ROWS_N : D_ROWS_N) / WR;
    constexpr int ACT_LD_H = GU ? GU_ROWS_K : D_ROWS_K;
    constexpr int BS = block_bytes(WT);
    constexpr int RAW = raw_words(WT) > 5 ? raw_words(WT) : 5;

    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* wt = smem;                                       // [1][128][128] XOR-swizzled FP16 decoded weights (16 KB)
    uint8_t* stages = wt + WT_BYTES;                          // [2][64][128] XOR-swizzled FP16 activations (16 KB)
    uint8_t* sgrid_sm = stages + AST * ACT_STAGE;             // IQ codebook IN SMEM (1..8 KB)

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, tig = lane & 3;
    const int wf = warp % WW, nb0 = 16 * (warp / WW);
    const uint8_t* sgrid = nullptr;
    if constexpr (grid_bytes(WT) > 0) {
        const uint32_t* gs = (const uint32_t*) grid_src<WT>();
        for (int i = tid; i < grid_bytes(WT) / 4; i += NT) ((uint32_t*) sgrid_sm)[i] = gs[i];
        sgrid = sgrid_sm;
        __syncthreads();
    }
    uint32_t kv[4] = {};
    const int lm = lane >> 3, l8 = lane & 7;
    const int a_row_base = (64 * wf + 8 * (lm & 1) + l8) * WLD_OPT;
    const int a_q0 = (lm >> 1) ^ l8;
    const int b_row_base = (nb0 + 8 * (lm >> 1) + l8) * WLD_OPT;
    const int b_q0 = (lm & 1) ^ l8;
    const int ur = tid >> 1, uj = tid & 1;
    const int ur_swz = ur & 7;
    const int r0 = tid >> 3, q_act = tid & 7;
    const int r1 = r0 + 32;
    const int dst0_off = r0 * WLD_OPT + ((q_act ^ (r0 & 7)) << 4);
    const int dst1_off = r1 * WLD_OPT + ((q_act ^ (r1 & 7)) << 4);

    const int t0 = tb.ts[b.e0], nwork = (tb.ts[b.e1] - t0) * NFB;
    bool need_entry_sync = false;
    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const int2 tl = tb.tiles[t0 + w / NFB];
        const int fb = w % NFB, e = tl.x, row0 = tl.y;
        const int nrows = min(TR, tb.off[e + 1] - row0);
        const uint8_t* blob = b.blob[e - b.e0];
        const int rbase = fb * WR;
        const uint8_t* wrow = GU ? blob + ((ur & 8) ? geo.up_off : 0) +
                                       (size_t) (fb * (WR / 2) + 8 * (ur >> 4) + (ur & 7)) * geo.gu_row
                                 : blob + geo.down_off + (size_t) (rbase + ur) * geo.d_row;

        auto unit = [&](int s) -> const uint8_t* { return wrow + (s >> 2) * BS; };
        auto sub = [&](int s) -> int { return 2 * (s & 3) + uj; };
        auto prefetch_sb = [&](int sb) {
            if (sb >= NS / 4) return;
            const uint8_t* p = wrow + sb * BS;
            pf_l2(p);
            if (BS > 64) pf_l2(p + 64);
        };
        constexpr int PF = 2;
        if constexpr (GU) {
            if (uj == 0) { prefetch_sb(0); prefetch_sb(1); }
        } else if (uj == 0) {
            for (int o = 0; o < geo.d_row + 127; o += 256) pf_l2(wrow + min(o, (int) geo.d_row - 1));
        }

        const int sr0 = r0 < nrows ? (GU ? src[row0 + r0] : row0 + r0) : -1;
        const int sr1 = r1 < nrows ? (GU ? src[row0 + r1] : row0 + r1) : -1;
        const uint16_t* ap0 = sr0 >= 0 ? (act + (size_t) sr0 * ACT_LD_H + q_act * 8) : nullptr;
        const uint16_t* ap1 = sr1 >= 0 ? (act + (size_t) sr1 * ACT_LD_H + q_act * 8) : nullptr;

        if constexpr (GU) {
            if (need_entry_sync) __syncthreads();
            need_entry_sync = true;
        }

        auto load_act = [&](int s) {
            uint8_t* st = stages + (s & 1) * ACT_STAGE;
            if (ap0 != nullptr) cp16(st + dst0_off, ap0 + s * 64);
            else *(uint4*) (st + dst0_off) = make_uint4(0u, 0u, 0u, 0u);
            if (ap1 != nullptr) cp16(st + dst1_off, ap1 + s * 64);
            else *(uint4*) (st + dst1_off) = make_uint4(0u, 0u, 0u, 0u);
        };
        auto put = [&](const uint32_t (&raw)[RAW]) {
            uint32_t q[8];
            float s0, s1;
            convert<WT>(raw, sgrid, kv, q, s0, s1);
            uint8_t* dst_row = wt + ur * WLD_OPT;
            const int qbase = 4 * uj;
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const float sc = k ? s1 : s0;
                uint32_t lo[4], hi[4];
#pragma unroll
                for (int ww = 0; ww < 4; ++ww) q4_i8x4_f32_h2(q[4 * k + ww], sc, lo[ww], hi[ww]);
                *(uint4*) (dst_row + (((qbase + 2 * k) ^ ur_swz) << 4)) = make_uint4(lo[0], hi[0], lo[1], hi[1]);
                *(uint4*) (dst_row + (((qbase + 2 * k + 1) ^ ur_swz) << 4)) = make_uint4(lo[2], hi[2], lo[3], hi[3]);
            }
        };

        load_act(0);
        cp_commit();

        uint32_t raw[RAW] = {};
        uint32_t pc[NP];
        auto issue = [&](int s) { LdIssue l{pc, 0}; uint32_t tmp[5]; load_unit_l<WT>(l, unit(s), sub(s), tmp); };
        auto take = [&](int s) { LdTake l{pc, 0}; load_unit_l<WT>(l, unit(s), sub(s), raw); };
        load_unit<WT>(unit(0), sub(0), raw);
        if (2 < NS) issue(2);
        put(raw);
        if (1 < NS) load_unit<WT>(unit(1), sub(1), raw);

        const bool on0 = nb0 < nrows, on1 = nb0 + 8 < nrows;
        float acc[4][2][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int n = 0; n < 2; ++n)
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[i][n][q] = 0.0f;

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
            if (on0) {
                const uint8_t* W = wt + a_row_base;
                const uint8_t* sa = stages + (s & 1) * ACT_STAGE + b_row_base;
                if (on1) {
#pragma unroll
                    for (int kk = 0; kk < 4; ++kk) {
                        uint32_t bv[4];
                        ldsm4(bv, sa + ((b_q0 ^ (2 * kk)) << 4));
                        const int a_off_k = (a_q0 ^ (2 * kk)) << 4;
                        uint32_t a[2][4];
                        ldsm4(a[0], W + a_off_k);
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            if (i + 1 < 4) ldsm4(a[(i + 1) & 1], W + 16 * (i + 1) * WLD_OPT + a_off_k);
                            mma16h(acc[i][0], a[i & 1], bv[0], bv[1]);
                            mma16h(acc[i][1], a[i & 1], bv[2], bv[3]);
                        }
                    }
                } else {
#pragma unroll
                    for (int kk = 0; kk < 4; ++kk) {
                        uint32_t bv[4];
                        ldsm4(bv, sa + ((b_q0 ^ (2 * kk)) << 4));
                        const int a_off_k = (a_q0 ^ (2 * kk)) << 4;
                        uint32_t a[2][4];
                        ldsm4(a[0], W + a_off_k);
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            if (i + 1 < 4) ldsm4(a[(i + 1) & 1], W + 16 * (i + 1) * WLD_OPT + a_off_k);
                            mma16h(acc[i][0], a[i & 1], bv[0], bv[1]);
                        }
                    }
                }
            }
            if (s + 1 < NS) {
                __syncthreads(); // single-buffered wt: ensure all warps finished reading wt before overwrite
                put(raw);
                if (s + 2 < NS) {
                    take(s + 2);
                    if (s + 3 < NS) issue(s + 3);
                }
            }
        }
        if constexpr (!GU) __syncthreads();
        if (on0) {
            if constexpr (GU) {
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    if (n == 1 && !on1) break;
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int r = nb0 + 8 * n + 2 * tig + c;
                        if (r < nrows) {
                            uint16_t* oh = out + (size_t) (row0 + r) * D_ROWS_K + (WR / 2) * fb + 32 * wf + g;
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                const float gt = acc[i][n][c], up = acc[i][n][2 + c];
                                const float hv = (gt / (1.0f + expf(-gt))) * up;
                                oh[8 * i] = __half_as_ushort(__float2half(isfinite(hv) ? fminf(fmaxf(hv, -65504.0f), 65504.0f) : 0.0f));
                            }
                        }
                    }
                }
            } else {
                down_epilogue_coalesced<2, 2, false>(smem, dm, acc, row0, nrows, rbase, 1.0f);
            }
        }
        if constexpr (!GU) __syncthreads();
    }
#else
    (void) b; (void) geo; (void) tb; (void) act; (void) src; (void) out; (void) dm;
#endif
}

// STRATA_QWEN4_PF_F16A_FAST=2 (opt-in under STRATA_Q4_OPT, default 0, sm_89 Ada FP8 E4M3 TC, T>=256 -> Suite A KL == 0.0):
// 330 TFLOPS sm_89 FP8 E4M3 Tensor Core (mma.m16n8k32.f32.e4m3.e4m3.f32, 2x peak vs mma16h):
// - Hardware cvt.rn.satfinite.e4m3x2.f32 converts weights AND activations to E4M3 directly (zero amax/shfl, zero K-loop rescale!)
// - Double-buffered wt (20 KB, WLD=80) + double-buffered stages (10 KB, AB=80) + sgrid IN SMEM (1..8 KB) = 31..38 KB SMEM
//   -> 2 resident CTAs/SM (grid=256) on ALL 5 signed IQ formats, 1 barrier/stage, 2x fewer ldsm4 + 2x fewer MMAs, 0 spills!
// - GU reads RMSNorm FP16 activations at scale=1.0; Down scales SwiGLU FP16 by 1/8.0 (range +-3584) and rescales by 8.0 in epilogue.
__host__ __device__ constexpr size_t q4_f16a_i8tc_smem_bytes(int t) {
    const size_t body = (size_t) 2 * 128 * 80 + (size_t) 2 * 64 * 80 + (size_t) grid_bytes(t);
    return body > 32768u ? body : 32768u;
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

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
__device__ __forceinline__ void mma32_e4m3(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
__device__ __forceinline__ void mma32_e4m3_f16acc(uint32_t (&d)[2], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
        : "+r"(d[0]), "+r"(d[1])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
#endif
__device__ __forceinline__ uint32_t q4_i8x4_f32_e4m3x4(uint32_t w, float sc) {
    const float f0 = (float) (int8_t) (w & 0xFFu) * sc;
    const float f1 = (float) (int8_t) ((w >> 8) & 0xFFu) * sc;
    const float f2 = (float) (int8_t) ((w >> 16) & 0xFFu) * sc;
    const float f3 = (float) (int8_t) (w >> 24) * sc;
    uint16_t lo16, hi16;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(lo16) : "f"(f1), "f"(f0));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(hi16) : "f"(f3), "f"(f2));
    return (uint32_t) lo16 | ((uint32_t) hi16 << 16);
}
__device__ __forceinline__ uint2 q4_f16x8_e4m3x8(uint4 v) {
    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
    const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
    const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
    uint16_t c0, c1, c2, c3;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(c0) : "f"(f0.y * 0.5f), "f"(f0.x * 0.5f));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(c1) : "f"(f1.y * 0.5f), "f"(f1.x * 0.5f));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(c2) : "f"(f2.y * 0.5f), "f"(f2.x * 0.5f));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(c3) : "f"(f3.y * 0.5f), "f"(f3.x * 0.5f));
    return make_uint2((uint32_t) c0 | ((uint32_t) c1 << 16), (uint32_t) c2 | ((uint32_t) c3 << 16));
}
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
__device__ __forceinline__ uint32_t q4_u8x4_affine_e4m3x4(uint32_t u4, float sc, float neg_m) {
    // u4 holds 4 unsigned codes in [0..31]; converts exact (float)u via 2^23 trick without folding -m into -2^23*sc.
    constexpr float kBias = 8388608.0f;
    const float f0 = fmaf(__uint_as_float(__byte_perm(u4, 0x4B000000u, 0x7650u)) - kBias, sc, neg_m);
    const float f1 = fmaf(__uint_as_float(__byte_perm(u4, 0x4B000000u, 0x7651u)) - kBias, sc, neg_m);
    const float f2 = fmaf(__uint_as_float(__byte_perm(u4, 0x4B000000u, 0x7652u)) - kBias, sc, neg_m);
    const float f3 = fmaf(__uint_as_float(__byte_perm(u4, 0x4B000000u, 0x7653u)) - kBias, sc, neg_m);
    uint16_t lo16, hi16;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(lo16) : "f"(f1), "f"(f0));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(hi16) : "f"(f3), "f"(f2));
    return (uint32_t) lo16 | ((uint32_t) hi16 << 16);
}

// Register-LUT PRMT converter for GSQ-RCO K-scalar formats (Q2_K, Q3_K, Q2_0, Q4_K, Q5_K):
// Pre-scales weights by exact K_W_SCALE = 64.0f (2^6) to keep |w| in [2^-12, 7.0] in full-precision
// normal E4M3 with satfinite saturation (never 0x7f NaN), undone by exact * 0.015625f (1/64) in epilogue.
template <int WT, int HALF>
__device__ __forceinline__ uint4 q4_kscalar_e4m3_half(const uint8_t* __restrict__ bp,
                                                      const uint8_t* __restrict__ row_end,
                                                      int ib) {
    constexpr float K_W_SCALE = 64.0f;
    if constexpr (WT == T_Q2_K) {
        const int n = ib >> 2;
        const int shift = 2 * (ib & 3);
        const uint32_t sc_b = (uint32_t) bp[2 * ib + HALF];
        const float d = half_at(ld16(bp + 80));
        const float dmin = half_at(ld16(bp + 82));
        const float S_j = (K_W_SCALE * d) * (float) (sc_b & 0xFu);
        const float M_j = (K_W_SCALE * dmin) * (float) (sc_b >> 4);
        uint16_t lo16, hi16;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(lo16) : "f"(S_j - M_j), "f"(-M_j));
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(hi16) : "f"(fmaf(3.0f, S_j, -M_j)), "f"(fmaf(2.0f, S_j, -M_j)));
        const uint32_t lut4 = (uint32_t) lo16 | ((uint32_t) hi16 << 16);
        uint32_t qw[4];
        q4_ld4_slab16(bp + 16 + 32 * n + 16 * HALF, row_end, qw);
        uint32_t e[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t c = (qw[k] >> shift) & 0x03030303u;
            const uint32_t sel = __byte_perm(c | (c >> 4), 0u, 0x4420u);
            e[k] = __byte_perm(lut4, 0u, sel);
        }
        return make_uint4(e[0], e[1], e[2], e[3]);
    } else if constexpr (WT == T_Q2_0) {
        // PrismML Q2_0: (q - 1) * d -> {-1, 0, +1, +2} * d (NOT q - 2).
        const float S = K_W_SCALE * half_at(ld16(bp));
        uint16_t lo16, hi16;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(lo16) : "f"(0.0f), "f"(-S));
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(hi16) : "f"(2.0f * S), "f"(S));
        const uint32_t lut4 = (uint32_t) lo16 | ((uint32_t) hi16 << 16);
        const uint32_t q4b = q4_ld1_slab16(bp + 2 + 8 * ib + 4 * HALF, row_end);
        return make_uint4(__byte_perm(lut4, 0u, q4_q2_byte_to_prmt_sel(q4b & 0xFFu)),
                          __byte_perm(lut4, 0u, q4_q2_byte_to_prmt_sel((q4b >> 8) & 0xFFu)),
                          __byte_perm(lut4, 0u, q4_q2_byte_to_prmt_sel((q4b >> 16) & 0xFFu)),
                          __byte_perm(lut4, 0u, q4_q2_byte_to_prmt_sel(q4b >> 24)));
    } else if constexpr (WT == T_Q3_K) {
        const int n = ib >> 2;
        const int shift = 2 * (ib & 3);
        const int is = 2 * ib + HALF;
        const uint32_t lo4 = ((uint32_t) bp[96 + (is & 7)] >> (4 * (is >> 3))) & 0xFu;
        const uint32_t hi2 = ((uint32_t) bp[104 + (is & 3)] >> (2 * (is >> 2))) & 3u;
        const int sc6 = (int) (lo4 | (hi2 << 4)) - 32;
        const float S_j = (K_W_SCALE * half_at(ld16(bp + 108))) * (float) sc6;
        uint16_t h01, h23, m4_pad;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(h01) : "f"(S_j), "f"(0.0f));
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(h23) : "f"(3.0f * S_j), "f"(2.0f * S_j));
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(m4_pad) : "f"(0.0f), "f"(-4.0f * S_j));
        const uint32_t lut_hi = (uint32_t) h01 | ((uint32_t) h23 << 16);
        const uint32_t lut_lo = __byte_perm(lut_hi, (uint32_t) m4_pad, 0x1234u) ^ 0x80808000u;
        uint32_t qw[4], hm[4];
        q4_ld4_slab16(bp + 32 + 32 * n + 16 * HALF, row_end, qw);
        q4_ld4_slab16(bp + 16 * HALF, row_end, hm);
        uint32_t e[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t c = ((qw[k] >> shift) & 0x03030303u) | (((hm[k] >> ib) & 0x01010101u) << 2);
            const uint32_t sel = __byte_perm(c | (c >> 4), 0u, 0x4420u);
            e[k] = __byte_perm(lut_lo, lut_hi, sel);
        }
        return make_uint4(e[0], e[1], e[2], e[3]);
    } else if constexpr (WT == T_Q4_K || WT == T_Q5_K) {
        constexpr int QS_OFF = (WT == T_Q4_K) ? 16 : 48;
        const int j64 = ib >> 1;
        const int hi_sh = 4 * (ib & 1);
        uint32_t sc, mn;
        if (ib < 4) {
            sc = bp[4 + ib] & 63u;
            mn = bp[8 + ib] & 63u;
        } else {
            sc = (bp[8 + ib] & 0xFu) | ((bp[ib] >> 6) << 4);
            mn = (bp[8 + ib] >> 4) | ((bp[4 + ib] >> 6) << 4);
        }
        const float S_j = (K_W_SCALE * half_at(ld16(bp))) * (float) sc;
        const float neg_M_j = -((K_W_SCALE * half_at(ld16(bp + 2))) * (float) mn);
        uint32_t qw[4];
        q4_ld4_slab16(bp + QS_OFF + 32 * j64 + 16 * HALF, row_end, qw);
        if constexpr (WT == T_Q5_K) {
            uint32_t hw[4];
            q4_ld4_slab16(bp + 16 + 16 * HALF, row_end, hw);
            return make_uint4(
                q4_u8x4_affine_e4m3x4(((qw[0] >> hi_sh) & 0x0F0F0F0Fu) | (((hw[0] >> ib) & 0x01010101u) << 4), S_j, neg_M_j),
                q4_u8x4_affine_e4m3x4(((qw[1] >> hi_sh) & 0x0F0F0F0Fu) | (((hw[1] >> ib) & 0x01010101u) << 4), S_j, neg_M_j),
                q4_u8x4_affine_e4m3x4(((qw[2] >> hi_sh) & 0x0F0F0F0Fu) | (((hw[2] >> ib) & 0x01010101u) << 4), S_j, neg_M_j),
                q4_u8x4_affine_e4m3x4(((qw[3] >> hi_sh) & 0x0F0F0F0Fu) | (((hw[3] >> ib) & 0x01010101u) << 4), S_j, neg_M_j));
        } else {
            return make_uint4(
                q4_u8x4_affine_e4m3x4((qw[0] >> hi_sh) & 0x0F0F0F0Fu, S_j, neg_M_j),
                q4_u8x4_affine_e4m3x4((qw[1] >> hi_sh) & 0x0F0F0F0Fu, S_j, neg_M_j),
                q4_u8x4_affine_e4m3x4((qw[2] >> hi_sh) & 0x0F0F0F0Fu, S_j, neg_M_j),
                q4_u8x4_affine_e4m3x4((qw[3] >> hi_sh) & 0x0F0F0F0Fu, S_j, neg_M_j));
        }
    } else {
        return make_uint4(0u, 0u, 0u, 0u);
    }
}
#endif

// Coalesced down epilogue with per-row FP32 scale (for in-place per-row scaled E4M3 H activations).
template <int WW, int NB, bool K_W_INV = false>
__device__ __forceinline__ void down_epilogue_coalesced_rowscale(uint8_t* __restrict__ smem_base, float* __restrict__ dm,
                                                                 const float (&acc)[4][NB][4], int row0, int nrows,
                                                                 int rbase, const uint8_t* __restrict__ h_e8_base) {
    static_assert((kMoeEmbd & 7) == 0, "down_epilogue_coalesced_rowscale requires kMoeEmbd % 8 == 0");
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
    constexpr size_t H_STRIDE = (size_t) D_ROWS_K * 2u;
#pragma unroll
    for (int n = 0; n < NB; ++n) {
        if (n == 0 || (n == 1 ? ep_on1 : (ep_nb0 + 8 * n < nrows))) {
            const int r_a = ep_nb0 + 8 * n + 2 * ep_tig;
            const int r_b = r_a + 1;
            float sc_a = (r_a < nrows) ? *reinterpret_cast<const float*>(h_e8_base + (size_t) (row0 + r_a) * H_STRIDE + D_ROWS_K) : 0.0f;
            float sc_b = (r_b < nrows) ? *reinterpret_cast<const float*>(h_e8_base + (size_t) (row0 + r_b) * H_STRIDE + D_ROWS_K) : 0.0f;
            if constexpr (K_W_INV) { sc_a *= 0.015625f; sc_b *= 0.015625f; }
#pragma unroll
            for (int p = 0; p < 2; ++p) {
#pragma unroll
                for (int ii = 0; ii < 2; ++ii) {
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float sc = (q & 1) ? sc_b : sc_a;
                        ep32[(2 * ep_tig + (q & 1)) * 36 + 16 * ii + 8 * (q >> 1) + ep_g] = acc[2 * p + ii][n][q] * sc;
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
                        *reinterpret_cast<float4*>(dm + (size_t) (row0 + r) * kMoeEmbd + col) = v4;
                    }
                }
                __syncwarp();
            }
        }
    }
}
#endif

// In-place FP16 -> per-row-scaled E4M3 quantization of H ([rows][D_ROWS_K] at 2*D_ROWS_K-byte row stride).
// Each CTA (128 threads) owns one row exclusively: loads all D_ROWS_K FP16s into registers, computes exact row amax,
// writes D_ROWS_K E4M3 bytes at offset 0 and float row_scale = amax/kHMax at offset D_ROWS_K. Zero extra VRAM!
template <int kHMaxInt>
__device__ __forceinline__ void q4_h16_inplace_e4m3_body(uint8_t* __restrict__ h_buf, const int32_t* __restrict__ off, int e0, int e1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    constexpr float kHMax = (float) kHMaxInt;
    const int64_t r_start = (int64_t) off[e0];
    const int64_t r_end = (int64_t) off[e1];
    constexpr int ELEMS = D_ROWS_K;
    constexpr int PER_T = ELEMS / 128; // 4 for D_ROWS_K=512
    static_assert(ELEMS % 128 == 0 && (PER_T == 4 || PER_T == 8), "q4_h16_inplace_e4m3_kernel expects D_ROWS_K=512 or 1024");
    const int tid = threadIdx.x;
    __shared__ float smax[4];
    for (int64_t row = r_start + (int64_t) blockIdx.x; row < r_end; row += (int64_t) gridDim.x) {
        uint8_t* row_p = h_buf + row * (size_t) (ELEMS * 2);
        float vals[PER_T];
        float am = 0.0f;
        if constexpr (PER_T == 4) {
            const uint2 v = *reinterpret_cast<const uint2*>(row_p + tid * 8);
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
            vals[0] = f0.x; vals[1] = f0.y; vals[2] = f1.x; vals[3] = f1.y;
            am = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
        } else {
            const uint4 v = *reinterpret_cast<const uint4*>(row_p + tid * 16);
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z));
            const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
            vals[0] = f0.x; vals[1] = f0.y; vals[2] = f1.x; vals[3] = f1.y;
            vals[4] = f2.x; vals[5] = f2.y; vals[6] = f3.x; vals[7] = f3.y;
            am = fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                       fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));
        }
        for (int off_s = 16; off_s > 0; off_s >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off_s));
        if ((tid & 31) == 0) smax[tid >> 5] = am;
        __syncthreads();
        if (tid < 4) {
            float bm = smax[tid];
            bm = fmaxf(bm, __shfl_xor_sync(0x0fu, bm, 1));
            bm = fmaxf(bm, __shfl_xor_sync(0x0fu, bm, 2));
            if (tid == 0) smax[0] = bm;
        }
        __syncthreads();
        const float row_am = smax[0];
        const float scale = row_am * (1.0f / kHMax);
        const float inv = (row_am > 0.0f) ? (kHMax / row_am) : 0.0f;
        if constexpr (PER_T == 4) {
            uint16_t c0, c1;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(c0) : "f"(vals[1] * inv), "f"(vals[0] * inv));
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(c1) : "f"(vals[3] * inv), "f"(vals[2] * inv));
            *reinterpret_cast<uint32_t*>(row_p + tid * 4) = (uint32_t) c0 | ((uint32_t) c1 << 16);
        } else {
            uint16_t c0, c1, c2, c3;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(c0) : "f"(vals[1] * inv), "f"(vals[0] * inv));
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(c1) : "f"(vals[3] * inv), "f"(vals[2] * inv));
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(c2) : "f"(vals[5] * inv), "f"(vals[4] * inv));
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(c3) : "f"(vals[7] * inv), "f"(vals[6] * inv));
            *reinterpret_cast<uint2*>(row_p + tid * 8) = make_uint2((uint32_t) c0 | ((uint32_t) c1 << 16),
                                                                    (uint32_t) c2 | ((uint32_t) c3 << 16));
        }
        if (tid == 0) *reinterpret_cast<float*>(row_p + ELEMS) = scale;
        __syncthreads();
    }
#else
    (void) h_buf; (void) off; (void) e0; (void) e1;
#endif
}

__global__ void __launch_bounds__(128, 4)
q4_h16_inplace_e4m3_kernel(uint8_t* __restrict__ h_buf, const int32_t* __restrict__ off, int e0, int e1) {
    q4_h16_inplace_e4m3_body<448>(h_buf, off, e0, e1);
}

#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
// Exact power-of-two shifted H quantizer (kHMax = 7.0f = 448.0f / 64.0f) for STRATA_QWEN4_PF_E4M3_FP16ACC=1:
// Keeps every normal E4M3 mantissa bit identical down to row_am/448 (7.5x above min-normal even at 60x crest)
// while guaranteeing Down FP16 accumulators stay >>16x below 65504 across all 6 IQ formats (zero INF/NaN).
__global__ void __launch_bounds__(128, 4)
q4_h16_inplace_e4m3_fp16acc_kernel(uint8_t* __restrict__ h_buf, const int32_t* __restrict__ off, int e0, int e1) {
    q4_h16_inplace_e4m3_body<7>(h_buf, off, e0, e1);
}
#endif

template <int WT, bool GU>
__global__ void __launch_bounds__(256, 2)
native_f16a_i8tc_kernel(const WideBatch b, const NativeGeom geo, const Tables tb, const uint16_t* __restrict__ act,
                        const int32_t* __restrict__ src, uint16_t* __restrict__ out, float* __restrict__ dm) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    constexpr int NT = 256, WW = 2, WR = 128, TR = 64, WLD_E8 = 80, AB_E8 = 80;
    constexpr int WT_BYTES = WR * WLD_E8;
    constexpr int ACT_STAGE = TR * AB_E8;
    constexpr int NS = (GU ? GU_ROWS_K : D_ROWS_K) / 64;
    constexpr int NFB = (GU ? GU_ROWS_N : D_ROWS_N) / WR;
    constexpr int ACT_LD_H = GU ? GU_ROWS_K : D_ROWS_K;
    constexpr bool IS_KSCALAR = q4_kscalar_fp8_type(WT);
    constexpr bool USE_W_PRESCALE = q4_fp8_w_prescale(WT);
    constexpr bool IS_BLK64 = (WT == T_Q2_0);
    constexpr int BS = q4_f16a_block_bytes(WT);
    constexpr int RAW = IS_KSCALAR ? 1 : (raw_words(WT) > 5 ? raw_words(WT) : 5);
    constexpr int NP_K = IS_KSCALAR ? 1 : NP;

    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* wt = smem;                                       // [2][128][80] E4M3 weights (20 KB)
    uint8_t* stages = wt + 2 * WT_BYTES;                      // [2][64][80] E4M3 activations (10 KB)
    uint8_t* sgrid_sm = stages + 2 * ACT_STAGE;               // IQ codebook IN SMEM (1..8 KB)

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, tig = lane & 3;
    const int wf = warp % WW, nb0 = 16 * (warp / WW);
    const uint8_t* sgrid = nullptr;
    if constexpr (grid_bytes(WT) > 0) {
        const uint32_t* gs = (const uint32_t*) grid_src<WT>();
        for (int i = tid; i < grid_bytes(WT) / 4; i += NT) ((uint32_t*) sgrid_sm)[i] = gs[i];
        sgrid = sgrid_sm;
        __syncthreads();
    }
    uint32_t kv[4] = {};
    const int lm = lane >> 3, l8 = lane & 7;
    const int a_off = (64 * wf + 8 * (lm & 1) + l8) * WLD_E8 + 16 * (lm >> 1);
    const int b_off = (nb0 + 8 * (lm >> 1) + l8) * AB_E8 + 16 * (lm & 1);
    const int ur = tid >> 1, uj = tid & 1;
    // For GU: 256 threads convert 64x64 FP16 -> E4M3 (r0=tid>>3, r1=r0+32, q_act=tid&7, 8 elems/thread).
    // For Down: 256 threads cp.async 64x64 E4M3 bytes directly (d_r=tid>>2 [0..63], d_q=tid&3 [0..3], 16 B/thread)!
    const int r0 = tid >> 3, q_act = tid & 7;
    const int r1 = r0 + 32;
    const int dr = tid >> 2, dq = tid & 3;

    const int t0 = tb.ts[b.e0], nwork = (tb.ts[b.e1] - t0) * NFB;
    bool need_entry_sync = false;
    const uint8_t* act_u8 = reinterpret_cast<const uint8_t*>(act);
    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const int2 tl = tb.tiles[t0 + w / NFB];
        const int fb = w % NFB, e = tl.x, row0 = tl.y;
        const int nrows = min(TR, tb.off[e + 1] - row0);
        const uint8_t* blob = b.blob[e - b.e0];
        const int rbase = fb * WR;
        const uint8_t* wrow = GU ? blob + ((ur & 8) ? geo.up_off : 0) +
                                       (size_t) (fb * (WR / 2) + 8 * (ur >> 4) + (ur & 7)) * geo.gu_row
                                 : blob + geo.down_off + (size_t) (rbase + ur) * geo.d_row;
        const uint8_t* row_end = wrow + (GU ? geo.gu_row : geo.d_row);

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

        const int sr0 = r0 < nrows ? src[row0 + r0] : -1;
        const int sr1 = r1 < nrows ? src[row0 + r1] : -1;
        const uint16_t* ap0 = (GU && sr0 >= 0) ? (act + (size_t) sr0 * ACT_LD_H + q_act * 8) : nullptr;
        const uint16_t* ap1 = (GU && sr1 >= 0) ? (act + (size_t) sr1 * ACT_LD_H + q_act * 8) : nullptr;
        const uint8_t* dp_e8 = (!GU && dr < nrows) ? (act_u8 + (size_t) (row0 + dr) * ((size_t) D_ROWS_K * 2u) + dq * 16) : nullptr;

        if constexpr (GU) {
            if (need_entry_sync) __syncthreads();
            need_entry_sync = true;
        }

        auto load_v = [](const uint16_t* ap, int s) -> uint4 {
            return ap != nullptr ? *reinterpret_cast<const uint4*>(ap + s * 64) : make_uint4(0u, 0u, 0u, 0u);
        };
        auto store_act_gu = [&](int buf, uint4 v0, uint4 v1) {
            uint8_t* st = stages + buf * ACT_STAGE;
            *reinterpret_cast<uint2*>(st + r0 * AB_E8 + q_act * 8) = q4_f16x8_e4m3x8(v0);
            *reinterpret_cast<uint2*>(st + r1 * AB_E8 + q_act * 8) = q4_f16x8_e4m3x8(v1);
        };
        auto load_act_down = [&](int s) {
            uint8_t* st = stages + (s & 1) * ACT_STAGE;
            if (dp_e8 != nullptr) cp16(st + dr * AB_E8 + dq * 16, dp_e8 + s * 64);
            else *reinterpret_cast<uint4*>(st + dr * AB_E8 + dq * 16) = make_uint4(0u, 0u, 0u, 0u);
        };
        auto put = [&](const uint32_t (&raw)[RAW], int buf) {
            if constexpr (!IS_KSCALAR) {
                uint32_t q[8];
                float s0, s1;
                convert<WT>(raw, sgrid, kv, q, s0, s1);
                if constexpr (USE_W_PRESCALE) {
                    s0 *= 64.0f;
                    s1 *= 64.0f;
                }
                uint4* d = reinterpret_cast<uint4*>(wt + buf * WT_BYTES + ur * WLD_E8 + 32 * uj);
                d[0] = make_uint4(q4_i8x4_f32_e4m3x4(q[0], s0), q4_i8x4_f32_e4m3x4(q[1], s0),
                                  q4_i8x4_f32_e4m3x4(q[2], s0), q4_i8x4_f32_e4m3x4(q[3], s0));
                d[1] = make_uint4(q4_i8x4_f32_e4m3x4(q[4], s1), q4_i8x4_f32_e4m3x4(q[5], s1),
                                  q4_i8x4_f32_e4m3x4(q[6], s1), q4_i8x4_f32_e4m3x4(q[7], s1));
            }
        };
        auto put_kscalar = [&](int s_stage, int buf) {
            if constexpr (IS_KSCALAR) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
                uint4* d = reinterpret_cast<uint4*>(wt + buf * WT_BYTES + ur * WLD_E8 + 32 * uj);
                const uint8_t* bp = unit(s_stage);
                const int ib = sub(s_stage);
                d[0] = q4_kscalar_e4m3_half<WT, 0>(bp, row_end, ib);
                d[1] = q4_kscalar_e4m3_half<WT, 1>(bp, row_end, ib);
#endif
            }
        };

        if constexpr (GU) {
            store_act_gu(0, load_v(ap0, 0), load_v(ap1, 0));
        } else {
            load_act_down(0);
            cp_commit();
        }

        uint32_t raw[RAW] = {};
        uint32_t pc[NP_K];
        auto issue = [&](int s) {
            if constexpr (!IS_KSCALAR) { LdIssue l{pc, 0}; uint32_t tmp[5]; load_unit_l<WT>(l, unit(s), sub(s), tmp); }
        };
        auto take = [&](int s) {
            if constexpr (!IS_KSCALAR) { LdTake l{pc, 0}; load_unit_l<WT>(l, unit(s), sub(s), raw); }
        };
        if constexpr (IS_KSCALAR) {
            put_kscalar(0, 0);
        } else {
            load_unit<WT>(unit(0), sub(0), raw);
            if (2 < NS) issue(2);
            put(raw, 0);
            if (1 < NS) load_unit<WT>(unit(1), sub(1), raw);
        }

        const bool on0 = nb0 < nrows, on1 = nb0 + 8 < nrows;
        float acc[4][2][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int n = 0; n < 2; ++n)
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[i][n][q] = 0.0f;

        for (int s = 0; s < NS; ++s) {
            if constexpr (!GU) cp_wait<0>();
            __syncthreads();
            uint4 v0_next = make_uint4(0u, 0u, 0u, 0u), v1_next = make_uint4(0u, 0u, 0u, 0u);
            if (s + 1 < NS) {
                if constexpr (GU) {
                    v0_next = load_v(ap0, s + 1);
                    v1_next = load_v(ap1, s + 1);
                } else {
                    load_act_down(s + 1);
                    cp_commit();
                }
            }
            if constexpr (GU) {
                if ((s & 3) == 0 && uj == 0) prefetch_sb((s >> 2) + PF);
            }
            if (on0) {
                const uint8_t* W = wt + (s & 1) * WT_BYTES + a_off;
                const uint8_t* sa = stages + (s & 1) * ACT_STAGE + b_off;
                if (on1) {
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        uint32_t bq[4];
                        ldsm4(bq, sa + 32 * h);
                        uint32_t a[2][4];
                        ldsm4(a[0], W + 32 * h);
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            if (i + 1 < 4) ldsm4(a[(i + 1) & 1], W + 16 * (i + 1) * WLD_E8 + 32 * h);
                            mma32_e4m3(acc[i][0], a[i & 1], bq[0], bq[1]);
                            mma32_e4m3(acc[i][1], a[i & 1], bq[2], bq[3]);
                        }
                    }
                } else {
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        uint32_t bq[4];
                        ldsm4(bq, sa + 32 * h);
                        uint32_t a[2][4];
                        ldsm4(a[0], W + 32 * h);
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            if (i + 1 < 4) ldsm4(a[(i + 1) & 1], W + 16 * (i + 1) * WLD_E8 + 32 * h);
                            mma32_e4m3(acc[i][0], a[i & 1], bq[0], bq[1]);
                        }
                    }
                }
            }
            if (s + 1 < NS) {
                if constexpr (GU) store_act_gu((s + 1) & 1, v0_next, v1_next);
                if constexpr (IS_KSCALAR) {
                    put_kscalar(s + 1, (s + 1) & 1);
                } else {
                    put(raw, (s + 1) & 1);
                    if (s + 2 < NS) {
                        take(s + 2);
                        if (s + 3 < NS) issue(s + 3);
                    }
                }
            }
        }
        if constexpr (!GU) __syncthreads();
        if (on0) {
            if constexpr (GU) {
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    if (n == 1 && !on1) break;
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int r = nb0 + 8 * n + 2 * tig + c;
                        if (r < nrows) {
                            uint16_t* oh = out + (size_t) (row0 + r) * D_ROWS_K + (WR / 2) * fb + 32 * wf + g;
#pragma unroll
                            constexpr float kGuScale = USE_W_PRESCALE ? 0.03125f : 2.0f;
                            for (int i = 0; i < 4; ++i) {
                                const float gt = acc[i][n][c] * kGuScale, up = acc[i][n][2 + c] * kGuScale;
                                const float hv = (gt / (1.0f + expf(-gt))) * up;
                                oh[8 * i] = __half_as_ushort(__float2half(isfinite(hv) ? fminf(fmaxf(hv, -65504.0f), 65504.0f) : 0.0f));
                            }
                        }
                    }
                }
            } else {
                down_epilogue_coalesced_rowscale<2, 2, USE_W_PRESCALE>(smem, dm, acc, row0, nrows, rbase, act_u8);
            }
        }
        if constexpr (!GU) __syncthreads();
    }
#else
    (void) b; (void) geo; (void) tb; (void) act; (void) src; (void) out; (void) dm;
#endif
}


#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
// STRATA_QWEN4_PF_MOE_ASYNC_PIPE=1 (opt-in under STRATA_Q4_OPT, default 0, sm_89 Ada FP8 E4M3 TC, T>=256):
// 0-ULP bit-identical speedup over native_f16a_i8tc_kernel (STRATA_QWEN4_PF_F16A_FAST=2):
// - Pre-quantizes mixed_h ([T][GU_ROWS_K] FP16 -> E4M3 with exact 0.5f scale via q4_f16x8_e4m3x8) once per layer
//   into xa (0 extra VRAM), switching GU activation load to 16B cp.async (matching Down) and eliminating K=8x
//   redundant FP16 loads/conversions + 8 live v0_next/v1_next registers.
// - Eliminates signed8 (__vcmpne4/__vsub4) and all 32 I2F XU instructions per K-step by decoding unsigned IQ grid
//   bytes directly via PRMT + exact-power-of-two FFMA (kBias=2^23=8388608.0f -> 0-ULP bit-exact to float(u)*sc)
//   + cvt.rn.satfinite.e4m3x2.f32 + sign-bit XOR ((sgn4 * 0x10204080u) & 0x80808080u), streamed in two halves
//   interleaved between h=0 and h=1 MMA blocks to overlap Tensor Core execution with ALU/XU/LDG.
// - Pairs two 64-row tiles per expert (TR=128 split-64) with XOR-swizzled WLD_E8=64 / AB_E8=64 (zero bank
//   conflicts on cp.async, STS.128, and ldmatrix.x4; 35-42 KB SMEM, 2 CTAs/SM, 123-128 regs, 0 spills), reusing each
//   dequanted weight tile and ldmatrix W fragment across up to 128 token rows while skipping high-half work when nrows<=64.
__host__ __device__ constexpr size_t q4_f16a_i8tc_async_smem_bytes(int t) {
    constexpr size_t pair_ps_bytes = (((size_t) (kBatchRoom + 1) * sizeof(int32_t)) + 15u) & ~(size_t) 15u;
    const size_t iq1m_d_bytes = (t == T_IQ1_M) ? ((size_t) 2 * 128 * sizeof(float)) : 0u;
    return (size_t) 2 * 128 * 64 + (size_t) 4 * 64 * 64 + (size_t) grid_bytes(t) + iq1m_d_bytes + pair_ps_bytes;
}

#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
__host__ __device__ constexpr size_t q4_f16a_e4m3_fp16acc_smem_bytes(int t) {
    if (t == T_IQ1_M) {
        constexpr size_t pair_ps_bytes = (((size_t) (kBatchRoom + 1) * sizeof(int32_t)) + 15u) & ~(size_t) 15u;
        return (size_t) 2 * 64 * 64 + (size_t) 4 * 64 * 64 + (size_t) 2 * 64 * sizeof(float) + pair_ps_bytes;
    }
    return q4_f16a_i8tc_async_smem_bytes(t);
}
#endif

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
__device__ __forceinline__ uint32_t q4_ksign8(uint32_t v) {
    const uint32_t b = v & 0x7Fu;
    return b | ((__popc(b) & 1u) << 7);
}

__device__ __forceinline__ uint32_t q4_u8x4_f32_e4m3x4_sign(uint32_t u4, float sc, float neg_bias_sc, uint32_t sgn4) {
    // u4 holds 4 unsigned IQ grid bytes in [1..62]; sgn4 low 4 bits hold signs (1 = negative).
    // Because 8388608.0f = 2^23 is an exact power of two, neg_bias_sc = -8388608.0f * sc is exact in FP32, so
    // fmaf(2^23 + u, sc, -(2^23 * sc)) is 0-ULP bit-identical to (float)u * sc with zero I2F and zero FADD.
    const float f0 = fmaf(__uint_as_float(__byte_perm(u4, 0x4B000000u, 0x7650u)), sc, neg_bias_sc);
    const float f1 = fmaf(__uint_as_float(__byte_perm(u4, 0x4B000000u, 0x7651u)), sc, neg_bias_sc);
    const float f2 = fmaf(__uint_as_float(__byte_perm(u4, 0x4B000000u, 0x7652u)), sc, neg_bias_sc);
    const float f3 = fmaf(__uint_as_float(__byte_perm(u4, 0x4B000000u, 0x7653u)), sc, neg_bias_sc);
    uint16_t lo16, hi16;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(lo16) : "f"(f1), "f"(f0));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;\n" : "=h"(hi16) : "f"(f3), "f"(f2));
    const uint32_t smask = ((sgn4 & 0xFu) * 0x10204080u) & 0x80808080u;
    return ((uint32_t) lo16 | ((uint32_t) hi16 << 16)) ^ smask;
}

__device__ __forceinline__ uint32_t q4_s8x4_scale_e4m3x4(uint32_t q4, float sc) {
    // q4 holds 4 signed int8 values in {-9,-7,-1,+1,+7,+9}; sc = (2*sc3+1)*0.125f in [0.125..1.875].
    // Result lies in +/-[0.125..16.875] (e4m3 normal range; fp16 super-scale d is NEVER folded here!).
    // 8388736 = 2^23 + 128; sc has <=4 mantissa bits -> -8388736.0f * sc is 0-ULP bit-exact in FP32 with 0 I2F.
    const uint32_t u4 = q4 ^ 0x80808080u;
    const float neg_bias = sc * -8388736.0f;
    const float f0 = fmaf(__uint_as_float(__byte_perm(u4, 0x4B000000u, 0x7650u)), sc, neg_bias);
    const float f1 = fmaf(__uint_as_float(__byte_perm(u4, 0x4B000000u, 0x7651u)), sc, neg_bias);
    const float f2 = fmaf(__uint_as_float(__byte_perm(u4, 0x4B000000u, 0x7652u)), sc, neg_bias);
    const float f3 = fmaf(__uint_as_float(__byte_perm(u4, 0x4B000000u, 0x7653u)), sc, neg_bias);
    uint16_t lo16, hi16;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo16) : "f"(f0), "f"(f1));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi16) : "f"(f2), "f"(f3));
    return (uint32_t) lo16 | ((uint32_t) hi16 << 16);
}

template <int WT, int HALF, int NW>
__device__ __forceinline__ uint4 q4_iq_e4m3_half(const uint32_t (&w)[NW], const uint8_t* __restrict__ grid) {
    constexpr int L0 = 2 * HALF;
    constexpr int L1 = 2 * HALF + 1;
    if constexpr (WT == T_IQ1_M) {
        // IQ1_M: shifted ternary grid * (2*sc+1) * 0.125 in +/-[0.125..16.875] (e4m3 normal range).
        // Super-scale d (~1e-4) is multiplied on the FP32 MMA accumulator per stage (never folded into e4m3!).
        const uint32_t qs_a = (w[0] >> (8 * L0)) & 0xFFu;
        const uint32_t qh_a = (w[1] >> (4 * L0)) & 0x0Fu;
        const uint32_t ga = iq1s_grid_gpu[qs_a | ((qh_a & 7u) << 8)];
        const uint32_t off_a = (qh_a & 8u) ? 0x09090909u : 0x07070707u;
        const uint32_t q0 = ((((ga & 0x0F0F0F0Fu) << 3) | 0x80808080u) - off_a) ^ 0x80808080u;
        const uint32_t q1 = (((((ga >> 4) & 0x0F0F0F0Fu) << 3) | 0x80808080u) - off_a) ^ 0x80808080u;
        const uint32_t qs_b = (w[0] >> (8 * L1)) & 0xFFu;
        const uint32_t qh_b = (w[1] >> (4 * L1)) & 0x0Fu;
        const uint32_t gb = iq1s_grid_gpu[qs_b | ((qh_b & 7u) << 8)];
        const uint32_t off_b = (qh_b & 8u) ? 0x09090909u : 0x07070707u;
        const uint32_t q2 = ((((gb & 0x0F0F0F0Fu) << 3) | 0x80808080u) - off_b) ^ 0x80808080u;
        const uint32_t q3 = (((((gb >> 4) & 0x0F0F0F0Fu) << 3) | 0x80808080u) - off_b) ^ 0x80808080u;
        const uint32_t sc3 = (w[2] >> (16 + 3 * HALF)) & 7u;
        const float sc_u = (float) (2u * sc3 + 1u) * 0.125f;
        return make_uint4(q4_s8x4_scale_e4m3x4(q0, sc_u), q4_s8x4_scale_e4m3x4(q1, sc_u),
                          q4_s8x4_scale_e4m3x4(q2, sc_u), q4_s8x4_scale_e4m3x4(q3, sc_u));
    }
    uint32_t u0, u1, u2, u3;
    uint32_t s_a, s_b;
    float sc;
    if constexpr (WT == T_IQ3_XXS) {
        const uint32_t* g = reinterpret_cast<const uint32_t*>(grid);
        const uint32_t ww = w[HALF];
        u0 = g[ww & 255u];
        u1 = g[(ww >> 8) & 255u];
        u2 = g[(ww >> 16) & 255u];
        u3 = g[ww >> 24];
        s_a = q4_ksign8(w[2] >> (7 * L0));
        s_b = q4_ksign8(w[2] >> (7 * L1));
        sc = half_at(w[3]) * (float) (2 * (w[2] >> 28) + 1) * 16.0f;
    } else if constexpr (WT == T_IQ3_S) {
        const uint32_t* g = reinterpret_cast<const uint32_t*>(grid);
        const uint32_t ww = w[HALF];
        const uint32_t qh = (w[3] >> 16) & 255u;
        u0 = g[(ww & 255u) | ((qh << (8 - 2 * L0)) & 256u)];
        u1 = g[((ww >> 8) & 255u) | ((qh << (7 - 2 * L0)) & 256u)];
        u2 = g[((ww >> 16) & 255u) | ((qh << (8 - 2 * L1)) & 256u)];
        u3 = g[(ww >> 24) | ((qh << (7 - 2 * L1)) & 256u)];
        s_a = (w[2] >> (8 * L0)) & 255u;
        s_b = (w[2] >> (8 * L1)) & 255u;
        sc = (half_at(w[3]) * 64.0f) * (float) (1 + 2 * (w[3] >> 24));
    } else if constexpr (WT == T_IQ2_XXS) {
        const uint2* g = reinterpret_cast<const uint2*>(grid);
        const uint2 ea = g[(w[0] >> (8 * L0)) & 255u];
        const uint2 eb = g[(w[0] >> (8 * L1)) & 255u];
        u0 = ea.x; u1 = ea.y; u2 = eb.x; u3 = eb.y;
        s_a = q4_ksign8(w[1] >> (7 * L0));
        s_b = q4_ksign8(w[1] >> (7 * L1));
        sc = half_at(w[2]) * (float) ((w[1] >> 27) | 1u) * 8.0f;
    } else if constexpr (WT == T_IQ2_XS) {
        const uint2* g = reinterpret_cast<const uint2*>(grid);
        const uint32_t ca = w[HALF] & 0xFFFFu;
        const uint32_t cb = w[HALF] >> 16;
        const uint2 ea = g[ca & 511u];
        const uint2 eb = g[cb & 511u];
        u0 = ea.x; u1 = ea.y; u2 = eb.x; u3 = eb.y;
        s_a = q4_ksign8(ca >> 9);
        s_b = q4_ksign8(cb >> 9);
        const uint32_t sc4 = (w[2] >> (16 + 4 * HALF)) & 15u;
        sc = half_at(w[2]) * (float) (2 * sc4 + 1) * 8.0f;
    } else {  // T_IQ2_S
        const uint2* g = reinterpret_cast<const uint2*>(grid);
        const uint32_t qh = (w[2] >> 16) & 255u;
        const uint2 ea = g[((w[0] >> (8 * L0)) & 255u) | ((qh << (8 - 2 * L0)) & 0x300u)];
        const uint2 eb = g[((w[0] >> (8 * L1)) & 255u) | ((qh << (8 - 2 * L1)) & 0x300u)];
        u0 = ea.x; u1 = ea.y; u2 = eb.x; u3 = eb.y;
        s_a = (w[1] >> (8 * L0)) & 255u;
        s_b = (w[1] >> (8 * L1)) & 255u;
        const uint32_t sc4 = (w[2] >> (24 + 4 * HALF)) & 15u;
        sc = half_at(w[2]) * (float) (2 * sc4 + 1) * 8.0f;
    }
    const float neg_bias_sc = sc * -8388608.0f;
    return make_uint4(q4_u8x4_f32_e4m3x4_sign(u0, sc, neg_bias_sc, s_a),
                      q4_u8x4_f32_e4m3x4_sign(u1, sc, neg_bias_sc, s_a >> 4),
                      q4_u8x4_f32_e4m3x4_sign(u2, sc, neg_bias_sc, s_b),
                      q4_u8x4_f32_e4m3x4_sign(u3, sc, neg_bias_sc, s_b >> 4));
}

template <int WW, bool K_W_INV = false, bool DM16 = false>
__device__ __forceinline__ void down_epilogue_coalesced_rowscale_split64(
    uint8_t* __restrict__ smem_base, float* __restrict__ dm, const float (&acc)[4][4][4],
    int row0, int nrows, int rbase, const uint8_t* __restrict__ h_e8_base) {
    static_assert((kMoeEmbd & 7) == 0, "down_epilogue_coalesced_rowscale_split64 requires kMoeEmbd % 8 == 0");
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
    constexpr size_t H_STRIDE = (size_t) D_ROWS_K * 2u;
#pragma unroll
    for (int n = 0; n < 4; ++n) {
        const int rbase_n = 64 * (n >> 1) + ep_nb0 + 8 * (n & 1);
        if (rbase_n < nrows) {
            const int r_a = rbase_n + 2 * ep_tig;
            const int r_b = r_a + 1;
            float sc_a = (r_a < nrows) ? *reinterpret_cast<const float*>(h_e8_base + (size_t) (row0 + r_a) * H_STRIDE + D_ROWS_K) : 0.0f;
            float sc_b = (r_b < nrows) ? *reinterpret_cast<const float*>(h_e8_base + (size_t) (row0 + r_b) * H_STRIDE + D_ROWS_K) : 0.0f;
            if constexpr (K_W_INV) { sc_a *= 0.015625f; sc_b *= 0.015625f; }
#pragma unroll
            for (int p = 0; p < 2; ++p) {
#pragma unroll
                for (int ii = 0; ii < 2; ++ii) {
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const float sc = (q & 1) ? sc_b : sc_a;
                        ep32[(2 * ep_tig + (q & 1)) * 36 + 16 * ii + 8 * (q >> 1) + ep_g] = acc[2 * p + ii][n][q] * sc;
                    }
                }
                __syncwarp();
                const int col = col_base + 32 * p + 4 * c_lane;
#pragma unroll
                for (int rh = 0; rh < 2; ++rh) {
                    const int lr = r_off + 4 * rh;
                    const int r = rbase_n + lr;
                    if (r < nrows) {
                        const float4 v4 = *reinterpret_cast<const float4*>(ep32 + lr * 36 + 4 * c_lane);
                        if constexpr (DM16) {
                            const __half2 lo = __floats2half2_rn(fminf(fmaxf(v4.x, -65504.0f), 65504.0f),
                                                                 fminf(fmaxf(v4.y, -65504.0f), 65504.0f));
                            const __half2 hi = __floats2half2_rn(fminf(fmaxf(v4.z, -65504.0f), 65504.0f),
                                                                 fminf(fmaxf(v4.w, -65504.0f), 65504.0f));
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
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
template <int NW>
__device__ __forceinline__ uint4 q4_iq1m_e4m3_half_dyn(const uint32_t (&w)[NW], int half_id) {
    const int l0 = 2 * half_id;
    const int l1 = l0 + 1;
    const uint32_t qs_a = (w[0] >> (8 * l0)) & 0xFFu;
    const uint32_t qh_a = (w[1] >> (4 * l0)) & 0x0Fu;
    const uint32_t ga = iq1s_grid_gpu[qs_a | ((qh_a & 7u) << 8)];
    const uint32_t off_a = (qh_a & 8u) ? 0x09090909u : 0x07070707u;
    const uint32_t q0 = ((((ga & 0x0F0F0F0Fu) << 3) | 0x80808080u) - off_a) ^ 0x80808080u;
    const uint32_t q1 = (((((ga >> 4) & 0x0F0F0F0Fu) << 3) | 0x80808080u) - off_a) ^ 0x80808080u;
    const uint32_t qs_b = (w[0] >> (8 * l1)) & 0xFFu;
    const uint32_t qh_b = (w[1] >> (4 * l1)) & 0x0Fu;
    const uint32_t gb = iq1s_grid_gpu[qs_b | ((qh_b & 7u) << 8)];
    const uint32_t off_b = (qh_b & 8u) ? 0x09090909u : 0x07070707u;
    const uint32_t q2 = ((((gb & 0x0F0F0F0Fu) << 3) | 0x80808080u) - off_b) ^ 0x80808080u;
    const uint32_t q3 = (((((gb >> 4) & 0x0F0F0F0Fu) << 3) | 0x80808080u) - off_b) ^ 0x80808080u;
    const uint32_t sc3 = (w[2] >> (16 + 3 * half_id)) & 7u;
    const float sc_u = (float) (2u * sc3 + 1u) * 0.125f;
    return make_uint4(q4_s8x4_scale_e4m3x4(q0, sc_u), q4_s8x4_scale_e4m3x4(q1, sc_u),
                      q4_s8x4_scale_e4m3x4(q2, sc_u), q4_s8x4_scale_e4m3x4(q3, sc_u));
}

template <int WW, bool K_W_INV = false>
__device__ __forceinline__ void down_epilogue_coalesced_rowscale_split64_f16acc(
    uint8_t* __restrict__ smem_base, float* __restrict__ dm, const uint32_t (&hacc)[4][4][2],
    int row0, int nrows, int rbase, const uint8_t* __restrict__ h_e8_base) {
    static_assert((kMoeEmbd & 7) == 0, "down_epilogue_coalesced_rowscale_split64_f16acc requires kMoeEmbd % 8 == 0");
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
    constexpr size_t H_STRIDE = (size_t) D_ROWS_K * 2u;
#pragma unroll
    for (int n = 0; n < 4; ++n) {
        const int rbase_n = 64 * (n >> 1) + ep_nb0 + 8 * (n & 1);
        if (rbase_n < nrows) {
            const int r_a = rbase_n + 2 * ep_tig;
            const int r_b = r_a + 1;
            float sc_a = (r_a < nrows) ? *reinterpret_cast<const float*>(h_e8_base + (size_t) (row0 + r_a) * H_STRIDE + D_ROWS_K) : 0.0f;
            float sc_b = (r_b < nrows) ? *reinterpret_cast<const float*>(h_e8_base + (size_t) (row0 + r_b) * H_STRIDE + D_ROWS_K) : 0.0f;
            if constexpr (K_W_INV) { sc_a *= 0.015625f; sc_b *= 0.015625f; }
#pragma unroll
            for (int p = 0; p < 2; ++p) {
#pragma unroll
                for (int ii = 0; ii < 2; ++ii) {
                    const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[2 * p + ii][n][0]));
                    const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[2 * p + ii][n][1]));
                    ep32[(2 * ep_tig + 0) * 36 + 16 * ii + 0 + ep_g] = f01.x * sc_a;
                    ep32[(2 * ep_tig + 1) * 36 + 16 * ii + 0 + ep_g] = f01.y * sc_b;
                    ep32[(2 * ep_tig + 0) * 36 + 16 * ii + 8 + ep_g] = f23.x * sc_a;
                    ep32[(2 * ep_tig + 1) * 36 + 16 * ii + 8 + ep_g] = f23.y * sc_b;
                }
                __syncwarp();
                const int col = col_base + 32 * p + 4 * c_lane;
#pragma unroll
                for (int rh = 0; rh < 2; ++rh) {
                    const int lr = r_off + 4 * rh;
                    const int r = rbase_n + lr;
                    if (r < nrows) {
                        const float4 v4 = *reinterpret_cast<const float4*>(ep32 + lr * 36 + 4 * c_lane);
                        *reinterpret_cast<float4*>(dm + (size_t) (row0 + r) * kMoeEmbd + col) = v4;
                    }
                }
                __syncwarp();
            }
        }
    }
}

template <int WW, bool K_W_INV = false>
__device__ __forceinline__ void down_epilogue_coalesced_rowscale_split64_wr64(
    uint8_t* __restrict__ smem_base, float* __restrict__ dm, const float (&acc)[2][4][4],
    int row0, int nrows, int rbase, const uint8_t* __restrict__ h_e8_base) {
    static_assert((kMoeEmbd & 7) == 0, "down_epilogue_coalesced_rowscale_split64_wr64 requires kMoeEmbd % 8 == 0");
    const int ep_tid = threadIdx.x;
    const int ep_lane = ep_tid & 31;
    const int ep_warp = ep_tid >> 5;
    const int ep_g = ep_lane >> 2;
    const int ep_tig = ep_lane & 3;
    const int ep_wf = ep_warp % WW;
    const int ep_nb0 = 16 * (ep_warp / WW);
    float* ep32 = reinterpret_cast<float*>(smem_base + ep_warp * kDownEpBytes);
    const int col_base = rbase + 32 * ep_wf;
    const int c_lane = ep_lane & 7;
    const int r_off = ep_lane >> 3;
    constexpr size_t H_STRIDE = (size_t) D_ROWS_K * 2u;
#pragma unroll
    for (int n = 0; n < 4; ++n) {
        const int rbase_n = 64 * (n >> 1) + ep_nb0 + 8 * (n & 1);
        if (rbase_n < nrows) {
            const int r_a = rbase_n + 2 * ep_tig;
            const int r_b = r_a + 1;
            float sc_a = (r_a < nrows) ? *reinterpret_cast<const float*>(h_e8_base + (size_t) (row0 + r_a) * H_STRIDE + D_ROWS_K) : 0.0f;
            float sc_b = (r_b < nrows) ? *reinterpret_cast<const float*>(h_e8_base + (size_t) (row0 + r_b) * H_STRIDE + D_ROWS_K) : 0.0f;
            if constexpr (K_W_INV) { sc_a *= 0.015625f; sc_b *= 0.015625f; }
#pragma unroll
            for (int ii = 0; ii < 2; ++ii) {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float sc = (q & 1) ? sc_b : sc_a;
                    ep32[(2 * ep_tig + (q & 1)) * 36 + 16 * ii + 8 * (q >> 1) + ep_g] = acc[ii][n][q] * sc;
                }
            }
            __syncwarp();
            const int col = col_base + 4 * c_lane;
#pragma unroll
            for (int rh = 0; rh < 2; ++rh) {
                const int lr = r_off + 4 * rh;
                const int r = rbase_n + lr;
                if (r < nrows) {
                    const float4 v4 = *reinterpret_cast<const float4*>(ep32 + lr * 36 + 4 * c_lane);
                    *reinterpret_cast<float4*>(dm + (size_t) (row0 + r) * kMoeEmbd + col) = v4;
                }
            }
            __syncwarp();
        }
    }
}
#endif
#endif

__global__ void __launch_bounds__(256, 4)
q4_x16_to_e4m3_kernel(const uint16_t* __restrict__ x16, uint8_t* __restrict__ x_e8, int64_t n_vec16) {
    static_assert((GU_ROWS_K % 16) == 0, "q4_x16_to_e4m3_kernel requires GU_ROWS_K % 16 == 0");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    const uint4* __restrict__ src4 = reinterpret_cast<const uint4*>(x16);
    uint4* __restrict__ dst4 = reinterpret_cast<uint4*>(x_e8);
    for (int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x; i < n_vec16; i += (int64_t) gridDim.x * 256) {
        const uint2 e0 = q4_f16x8_e4m3x8(src4[2 * i]);
        const uint2 e1 = q4_f16x8_e4m3x8(src4[2 * i + 1]);
        dst4[i] = make_uint4(e0.x, e0.y, e1.x, e1.y);
    }
#else
    (void) x16; (void) x_e8; (void) n_vec16;
#endif
}

template <int WT, bool GU, bool FP16_ACC, bool DM16 = false>
__device__ __forceinline__ void
native_f16a_i8tc_async_body(const WideBatch b, const NativeGeom geo, const Tables tb, const uint8_t* __restrict__ act_u8,
                            const int32_t* __restrict__ src, uint16_t* __restrict__ out, float* __restrict__ dm) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    constexpr bool IQ1M_FP16 = FP16_ACC && (WT == T_IQ1_M);
    constexpr int NT = 256, WW = 2, WR = IQ1M_FP16 ? 64 : 128, TR = 128, WLD_E8 = 64, AB_E8 = 64;
    constexpr int WI = WR / (16 * WW);        // 2 for IQ1M_FP16 (WR=64), 4 otherwise (WR=128)
    constexpr int WT_BYTES = WR * WLD_E8;     // 4096 B (WR=64) or 8192 B (WR=128), 2x double-buffered
    constexpr int ACT_HALF = 64 * AB_E8;      // 4096 B (one 64-row tile half)
    constexpr int ACT_STAGE = 2 * ACT_HALF;   // 8192 B (128-row paired tile, 2x = 16 KB)
    constexpr int NS = (GU ? GU_ROWS_K : D_ROWS_K) / 64;
    constexpr int NFB = (GU ? GU_ROWS_N : D_ROWS_N) / WR;
    constexpr bool IS_KSCALAR = q4_kscalar_fp8_type(WT);
    constexpr bool USE_W_PRESCALE = q4_fp8_w_prescale(WT);
    constexpr bool IS_BLK64 = (WT == T_Q2_0);
    constexpr int BS = q4_f16a_block_bytes(WT);
    constexpr int RAW = IS_KSCALAR ? 1 : (WT == T_IQ1_M ? raw_words(WT) : (raw_words(WT) > 5 ? raw_words(WT) : 5));
    constexpr int NP_K = (IS_KSCALAR || IQ1M_FP16) ? 1 : (WT == T_IQ1_M ? 7 : NP);
    static_assert(kBatchRoom <= 512, "pair_ps scan assumes kBatchRoom <= 512");
    static_assert(!FP16_ACC || (NS % 4) == 0, "FP16_ACC expects K to be a multiple of 256");
    static_assert((size_t) (NT / 32) * kDownEpBytes <= (size_t) 2 * WT_BYTES + (size_t) 2 * ACT_STAGE,
                  "down epilogue scratch exceeds wt+stages SMEM");

    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* wt = smem;                                       // [2][WR][64] XOR-swizzled E4M3 weights (8 or 16 KB)
    uint8_t* stages = wt + 2 * WT_BYTES;                      // [2][2][64][64] XOR-swizzled E4M3 acts (16 KB)
    uint8_t* sgrid_sm = stages + 2 * ACT_STAGE;               // IQ codebook IN SMEM (0..8 KB)
    constexpr size_t IQ1M_D_BYTES = (WT == T_IQ1_M) ? ((size_t) 2 * WR * sizeof(float)) : 0u;
    [[maybe_unused]] float* iq1m_d = reinterpret_cast<float*>(sgrid_sm + grid_bytes(WT)); // [2][WR] FP32 d for T_IQ1_M
    int32_t* pair_ps = reinterpret_cast<int32_t*>(sgrid_sm + grid_bytes(WT) + IQ1M_D_BYTES); // [kBatchRoom + 1] paired-tile prefix sum

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int nb0 = 16 * (warp / WW);
    const uint8_t* sgrid = nullptr;
    if constexpr (grid_bytes(WT) > 0) {
        const uint32_t* gs = (const uint32_t*) grid_src<WT>();
        for (int i = tid; i < grid_bytes(WT) / 4; i += NT) ((uint32_t*) sgrid_sm)[i] = gs[i];
        sgrid = sgrid_sm;
    }

    // Build exact contiguous prefix sum of 128-row paired tiles per expert in [b.e0, b.e1) using wt as scratch.
    const int n_exp = b.e1 - b.e0;
    int32_t* scan_tmp = reinterpret_cast<int32_t*>(wt);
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

    const int lm = lane >> 3, l8 = lane & 7;
    const int swiz_l8 = l8 >> 1;
    const int a_off0 = ((WR / WW) * (warp % WW) + 8 * (lm & 1) + l8) * WLD_E8 + 16 * ((lm >> 1) ^ swiz_l8);
    const int b_off0 = (nb0 + 8 * (lm >> 1) + l8) * AB_E8 + 16 * ((lm & 1) ^ swiz_l8);
    const int ur = IQ1M_FP16 ? (tid >> 2) : (tid >> 1);
    const int uj = IQ1M_FP16 ? (tid & 3)  : (tid & 1);
    const int wt_off0 = IQ1M_FP16 ? (ur * WLD_E8 + 16 * (uj ^ ((ur >> 1) & 3)))
                                  : (ur * WLD_E8 + 16 * ((2 * uj) ^ ((ur >> 1) & 3)));
    const int dr = tid >> 2, dq = tid & 3;
    const int act_dst_off = dr * AB_E8 + 16 * (dq ^ ((dr >> 1) & 3));

    const int total_pairs = pair_ps[n_exp];
    const int nwork = total_pairs * NFB;
    bool need_entry_sync = false;
    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const int pair_idx = w / NFB;
        const int fb = w % NFB;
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
        const uint8_t* row_end = wrow + (GU ? geo.gu_row : geo.d_row);

        auto unit = [&](int s) -> const uint8_t* {
            if constexpr (IS_BLK64) return wrow + (size_t) s * BS;
            else return wrow + (size_t) (s >> 2) * BS;
        };
        auto sub = [&](int s) -> int {
            if constexpr (IS_BLK64) return uj;
            else if constexpr (IQ1M_FP16) return 2 * (s & 3) + (uj >> 1);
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

        const uint8_t* dp_e8_lo = nullptr;
        const uint8_t* dp_e8_hi = nullptr;
        if (dr < nrows) {
            if constexpr (GU) {
                const int sr0 = src[row0 + dr];
                if (sr0 >= 0) dp_e8_lo = act_u8 + (size_t) sr0 * (size_t) GU_ROWS_K + dq * 16;
            } else {
                dp_e8_lo = act_u8 + (size_t) (row0 + dr) * ((size_t) D_ROWS_K * 2u) + dq * 16;
            }
        }
        if (has_hi && (64 + dr) < nrows) {
            if constexpr (GU) {
                const int sr1 = src[row0 + 64 + dr];
                if (sr1 >= 0) dp_e8_hi = act_u8 + (size_t) sr1 * (size_t) GU_ROWS_K + dq * 16;
            } else {
                dp_e8_hi = act_u8 + (size_t) (row0 + 64 + dr) * ((size_t) D_ROWS_K * 2u) + dq * 16;
            }
        }

        if constexpr (GU) {
            if (need_entry_sync) __syncthreads();
            need_entry_sync = true;
        }

        auto load_act = [&](int s) {
            uint8_t* dst0 = stages + (s & 1) * ACT_STAGE + act_dst_off;
            if (dp_e8_lo != nullptr) cp16(dst0, dp_e8_lo + s * 64);
            else *reinterpret_cast<uint4*>(dst0) = make_uint4(0u, 0u, 0u, 0u);
            if (has_hi) {
                uint8_t* dst1 = dst0 + ACT_HALF;
                if (dp_e8_hi != nullptr) cp16(dst1, dp_e8_hi + s * 64);
                else *reinterpret_cast<uint4*>(dst1) = make_uint4(0u, 0u, 0u, 0u);
            }
        };
        auto put_h0 = [&](const uint32_t (&raw)[RAW], int buf) {
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
            if constexpr (IQ1M_FP16) {
                *reinterpret_cast<uint4*>(wt + buf * WT_BYTES + wt_off0) = q4_iq1m_e4m3_half_dyn(raw, uj & 1);
                if (uj == 0) iq1m_d[buf * WR + ur] = half_at(raw[2] & 0xFFFFu);
            } else
#endif
            if constexpr (!IS_KSCALAR) {
                *reinterpret_cast<uint4*>(wt + buf * WT_BYTES + wt_off0) = q4_iq_e4m3_half<WT, 0>(raw, sgrid);
                if constexpr (WT == T_IQ1_M) {
                    if (uj == 0) iq1m_d[buf * WR + ur] = half_at(raw[2] & 0xFFFFu);
                }
            }
        };
        auto put_h1 = [&](const uint32_t (&raw)[RAW], int buf) {
            if constexpr (!IS_KSCALAR && !IQ1M_FP16) {
                *reinterpret_cast<uint4*>(wt + buf * WT_BYTES + (wt_off0 ^ 16)) = q4_iq_e4m3_half<WT, 1>(raw, sgrid);
            }
        };
        auto put_ks_h0 = [&](int s_stage, int buf) {
            if constexpr (IS_KSCALAR) {
                *reinterpret_cast<uint4*>(wt + buf * WT_BYTES + wt_off0) = q4_kscalar_e4m3_half<WT, 0>(unit(s_stage), row_end, sub(s_stage));
            }
        };
        auto put_ks_h1 = [&](int s_stage, int buf) {
            if constexpr (IS_KSCALAR) {
                *reinterpret_cast<uint4*>(wt + buf * WT_BYTES + (wt_off0 ^ 16)) = q4_kscalar_e4m3_half<WT, 1>(unit(s_stage), row_end, sub(s_stage));
            }
        };

        load_act(0);
        cp_commit();

        uint32_t raw[RAW] = {};
        uint32_t pc[NP_K];
        auto issue = [&](int s) {
            if constexpr (!IS_KSCALAR && !IQ1M_FP16) { LdIssue l{pc, 0}; uint32_t tmp[5]; load_unit_l<WT>(l, unit(s), sub(s), tmp); }
        };
        auto take = [&](int s) {
            if constexpr (!IS_KSCALAR && !IQ1M_FP16) { LdTake l{pc, 0}; load_unit_l<WT>(l, unit(s), sub(s), raw); }
        };
        if constexpr (IS_KSCALAR) {
            put_ks_h0(0, 0);
            put_ks_h1(0, 0);
        } else if constexpr (IQ1M_FP16) {
            load_unit<T_IQ1_M>(unit(0), sub(0), raw);
            put_h0(raw, 0);
            if (1 < NS) load_unit<T_IQ1_M>(unit(1), sub(1), raw);
        } else {
            load_unit<WT>(unit(0), sub(0), raw);
            if (2 < NS) issue(2);
            put_h0(raw, 0);
            put_h1(raw, 0);
            if (1 < NS) load_unit<WT>(unit(1), sub(1), raw);
        }

        const bool on0 = nb0 < nrows;
        const bool on1 = nb0 + 8 < nrows;
        const bool on2 = (64 + nb0) < nrows;
        const bool on3 = (64 + nb0 + 8) < nrows;

#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
        if constexpr (FP16_ACC) {
            // Ada sm_89 FULL 2x RATE (660.6 TFLOPS) FP16-accum E4M3 Tensor Core path:
            // - For pre-scaled signed IQ formats (WT != T_IQ1_M): accumulates directly in packed f16x2 hacc[4][4][2]
            //   (32 regs — HALF of FP32 acc!) across the K-loop with zero inner-K32 ALU stalls.
            // - For T_IQ1_M (WR=64, WI=2): accumulates 8x K32 MMAs per K256 superblock in hacc[2][4][2] (16 regs) and
            //   flushes once per K256 superblock multiplied by iq1m_d into persistent FP32 acc[2][4][4] (32 regs).
            uint32_t hacc[WI][4][2];
            [[maybe_unused]] float acc_iq1m[IQ1M_FP16 ? 2 : 1][4][4];
#pragma unroll
            for (int i = 0; i < WI; ++i)
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    hacc[i][n][0] = 0u;
                    hacc[i][n][1] = 0u;
                    if constexpr (IQ1M_FP16) {
                        acc_iq1m[i][n][0] = 0.0f;
                        acc_iq1m[i][n][1] = 0.0f;
                        acc_iq1m[i][n][2] = 0.0f;
                        acc_iq1m[i][n][3] = 0.0f;
                    }
                }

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
                const uint8_t* Wbuf = wt + (s & 1) * WT_BYTES;
                const uint8_t* Abuf0 = stages + (s & 1) * ACT_STAGE;
                const uint8_t* Abuf1 = Abuf0 + ACT_HALF;
                auto mma_half_f16 = [&](int h) {
                    if (!on0) return;
                    const uint8_t* W = Wbuf + (h == 0 ? a_off0 : (a_off0 ^ 32));
                    const uint8_t* sa0 = Abuf0 + (h == 0 ? b_off0 : (b_off0 ^ 32));
                    uint32_t bq0[4];
                    ldsm4(bq0, sa0);
                    if (on2) {
                        const uint8_t* sa1 = Abuf1 + (h == 0 ? b_off0 : (b_off0 ^ 32));
                        uint32_t bq1[4];
                        ldsm4(bq1, sa1);
                        uint32_t a[4];
                        if (on3) {
#pragma unroll
                            for (int i = 0; i < WI; ++i) {
                                ldsm4(a, W + 16 * i * WLD_E8);
                                mma32_e4m3_f16acc(hacc[i][0], a, bq0[0], bq0[1]);
                                mma32_e4m3_f16acc(hacc[i][1], a, bq0[2], bq0[3]);
                                mma32_e4m3_f16acc(hacc[i][2], a, bq1[0], bq1[1]);
                                mma32_e4m3_f16acc(hacc[i][3], a, bq1[2], bq1[3]);
                            }
                        } else {
#pragma unroll
                            for (int i = 0; i < WI; ++i) {
                                ldsm4(a, W + 16 * i * WLD_E8);
                                mma32_e4m3_f16acc(hacc[i][0], a, bq0[0], bq0[1]);
                                mma32_e4m3_f16acc(hacc[i][1], a, bq0[2], bq0[3]);
                                mma32_e4m3_f16acc(hacc[i][2], a, bq1[0], bq1[1]);
                            }
                        }
                    } else if (on1) {
                        uint32_t a[4];
#pragma unroll
                        for (int i = 0; i < WI; ++i) {
                            ldsm4(a, W + 16 * i * WLD_E8);
                            mma32_e4m3_f16acc(hacc[i][0], a, bq0[0], bq0[1]);
                            mma32_e4m3_f16acc(hacc[i][1], a, bq0[2], bq0[3]);
                        }
                    } else {
                        uint32_t a[4];
#pragma unroll
                        for (int i = 0; i < WI; ++i) {
                            ldsm4(a, W + 16 * i * WLD_E8);
                            mma32_e4m3_f16acc(hacc[i][0], a, bq0[0], bq0[1]);
                        }
                    }
                };
                mma_half_f16(0);
                if (s + 1 < NS) {
                    if constexpr (IS_KSCALAR) put_ks_h0(s + 1, (s + 1) & 1);
                    else put_h0(raw, (s + 1) & 1);
                }
                mma_half_f16(1);
                if constexpr (IQ1M_FP16) {
                    if (on0 && ((s & 3) == 3)) {
                        const float* Wd = iq1m_d + (s & 1) * WR;
                        const int row_base = (WR / WW) * (warp % WW) + (lane >> 2);
#pragma unroll
                        for (int i = 0; i < 2; ++i) {
                            const float da = Wd[row_base + 16 * i];
                            const float db = Wd[row_base + 16 * i + 8];
#pragma unroll
                            for (int n = 0; n < 4; ++n) {
                                if ((n == 1 && !on1) || (n == 2 && !on2) || (n == 3 && !on3)) continue;
                                const float2 f01 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[i][n][0]));
                                const float2 f23 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[i][n][1]));
                                acc_iq1m[i][n][0] = fmaf(da, f01.x, acc_iq1m[i][n][0]);
                                acc_iq1m[i][n][1] = fmaf(da, f01.y, acc_iq1m[i][n][1]);
                                acc_iq1m[i][n][2] = fmaf(db, f23.x, acc_iq1m[i][n][2]);
                                acc_iq1m[i][n][3] = fmaf(db, f23.y, acc_iq1m[i][n][3]);
                                hacc[i][n][0] = 0u;
                                hacc[i][n][1] = 0u;
                            }
                        }
                    }
                    if (s + 2 < NS) load_unit<T_IQ1_M>(unit(s + 2), sub(s + 2), raw);
                } else if (s + 1 < NS) {
                    if constexpr (IS_KSCALAR) {
                        put_ks_h1(s + 1, (s + 1) & 1);
                    } else {
                        put_h1(raw, (s + 1) & 1);
                        if (s + 2 < NS) {
                            take(s + 2);
                            if (s + 3 < NS) issue(s + 3);
                        }
                    }
                }
            }
            if constexpr (!GU) __syncthreads();
            if (on0) {
                if constexpr (GU) {
                    const int ep_lane = threadIdx.x & 31;
                    const int ep_g = ep_lane >> 2, ep_tig = ep_lane & 3;
                    const int ep_wf = (threadIdx.x >> 5) % WW;
                    constexpr float kGuScale = USE_W_PRESCALE ? 0.03125f : 2.0f;
                    if constexpr (IQ1M_FP16) {
#pragma unroll
                        for (int n = 0; n < 4; ++n) {
                            const int rbase_n = 64 * (n >> 1) + nb0 + 8 * (n & 1);
                            if (rbase_n >= nrows) continue;
#pragma unroll
                            for (int c = 0; c < 2; ++c) {
                                const int r = rbase_n + 2 * ep_tig + c;
                                if (r < nrows) {
                                    uint16_t* oh = out + (size_t) (row0 + r) * D_ROWS_K + (WR / 2) * fb + 16 * ep_wf + ep_g;
#pragma unroll
                                    for (int i = 0; i < 2; ++i) {
                                        const float gt = acc_iq1m[i][n][c] * kGuScale, up = acc_iq1m[i][n][2 + c] * kGuScale;
                                        const float hv = (gt / (1.0f + expf(-gt))) * up;
                                        oh[8 * i] = __half_as_ushort(__float2half(isfinite(hv) ? fminf(fmaxf(hv, -65504.0f), 65504.0f) : 0.0f));
                                    }
                                }
                            }
                        }
                    } else {
#pragma unroll
                        for (int n = 0; n < 4; ++n) {
                            const int rbase_n = 64 * (n >> 1) + nb0 + 8 * (n & 1);
                            if (rbase_n >= nrows) continue;
                            const int r0 = rbase_n + 2 * ep_tig;
                            const int r1 = r0 + 1;
                            uint16_t* oh0 = (r0 < nrows) ? (out + (size_t) (row0 + r0) * D_ROWS_K + (WR / 2) * fb + 32 * ep_wf + ep_g) : nullptr;
                            uint16_t* oh1 = (r1 < nrows) ? (out + (size_t) (row0 + r1) * D_ROWS_K + (WR / 2) * fb + 32 * ep_wf + ep_g) : nullptr;
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                const float2 gt01 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[i][n][0]));
                                const float2 up01 = __half22float2(*reinterpret_cast<const __half2*>(&hacc[i][n][1]));
                                if (oh0 != nullptr) {
                                    const float gt = (isnan(gt01.x) ? 0.0f : fminf(fmaxf(gt01.x, -65504.0f), 65504.0f)) * kGuScale;
                                    const float up = (isnan(up01.x) ? 0.0f : fminf(fmaxf(up01.x, -65504.0f), 65504.0f)) * kGuScale;
                                    const float hv = (gt / (1.0f + expf(-gt))) * up;
                                    oh0[8 * i] = __half_as_ushort(__float2half(isnan(hv) ? 0.0f : fminf(fmaxf(hv, -65504.0f), 65504.0f)));
                                }
                                if (oh1 != nullptr) {
                                    const float gt = (isnan(gt01.y) ? 0.0f : fminf(fmaxf(gt01.y, -65504.0f), 65504.0f)) * kGuScale;
                                    const float up = (isnan(up01.y) ? 0.0f : fminf(fmaxf(up01.y, -65504.0f), 65504.0f)) * kGuScale;
                                    const float hv = (gt / (1.0f + expf(-gt))) * up;
                                    oh1[8 * i] = __half_as_ushort(__float2half(isnan(hv) ? 0.0f : fminf(fmaxf(hv, -65504.0f), 65504.0f)));
                                }
                            }
                        }
                    }
                } else {
                    if constexpr (IQ1M_FP16) {
                        down_epilogue_coalesced_rowscale_split64_wr64<2, USE_W_PRESCALE>(smem, dm, acc_iq1m, row0, nrows, fb * WR, act_u8);
                    } else {
                        down_epilogue_coalesced_rowscale_split64_f16acc<2, USE_W_PRESCALE>(smem, dm, hacc, row0, nrows, fb * WR, act_u8);
                    }
                }
            }
            if constexpr (!GU) __syncthreads();
        } else {
#else
        {
#endif

        float acc[4][4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int n = 0; n < 4; ++n)
#pragma unroll
                for (int q = 0; q < 4; ++q) acc[i][n][q] = 0.0f;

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
            const uint8_t* Wbuf = wt + (s & 1) * WT_BYTES;
            const uint8_t* Abuf0 = stages + (s & 1) * ACT_STAGE;
            const uint8_t* Abuf1 = Abuf0 + ACT_HALF;
            auto mma_half = [&](int h) {
                if (!on0) return;
                const uint8_t* W = Wbuf + (h == 0 ? a_off0 : (a_off0 ^ 32));
                if constexpr (WT == T_IQ1_M) {
                    const float* Wd = iq1m_d + (s & 1) * WR;
                    const int row_base = 64 * (warp % WW) + (lane >> 2);
                    uint32_t bq[4];
                    ldsm4(bq, Abuf0 + (h == 0 ? b_off0 : (b_off0 ^ 32)));
                    uint32_t a[4];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        ldsm4(a, W + 16 * i * WLD_E8);
                        const float da = Wd[row_base + 16 * i];
                        const float db = Wd[row_base + 16 * i + 8];
                        {
                            float tacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            mma32_e4m3(tacc, a, bq[0], bq[1]);
                            acc[i][0][0] = fmaf(da, tacc[0], acc[i][0][0]);
                            acc[i][0][1] = fmaf(da, tacc[1], acc[i][0][1]);
                            acc[i][0][2] = fmaf(db, tacc[2], acc[i][0][2]);
                            acc[i][0][3] = fmaf(db, tacc[3], acc[i][0][3]);
                        }
                        if (on1) {
                            float tacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            mma32_e4m3(tacc, a, bq[2], bq[3]);
                            acc[i][1][0] = fmaf(da, tacc[0], acc[i][1][0]);
                            acc[i][1][1] = fmaf(da, tacc[1], acc[i][1][1]);
                            acc[i][1][2] = fmaf(db, tacc[2], acc[i][1][2]);
                            acc[i][1][3] = fmaf(db, tacc[3], acc[i][1][3]);
                        }
                    }
                    if (on2) {
                        ldsm4(bq, Abuf1 + (h == 0 ? b_off0 : (b_off0 ^ 32)));
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            ldsm4(a, W + 16 * i * WLD_E8);
                            const float da = Wd[row_base + 16 * i];
                            const float db = Wd[row_base + 16 * i + 8];
                            {
                                float tacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                                mma32_e4m3(tacc, a, bq[0], bq[1]);
                                acc[i][2][0] = fmaf(da, tacc[0], acc[i][2][0]);
                                acc[i][2][1] = fmaf(da, tacc[1], acc[i][2][1]);
                                acc[i][2][2] = fmaf(db, tacc[2], acc[i][2][2]);
                                acc[i][2][3] = fmaf(db, tacc[3], acc[i][2][3]);
                            }
                            if (on3) {
                                float tacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                                mma32_e4m3(tacc, a, bq[2], bq[3]);
                                acc[i][3][0] = fmaf(da, tacc[0], acc[i][3][0]);
                                acc[i][3][1] = fmaf(da, tacc[1], acc[i][3][1]);
                                acc[i][3][2] = fmaf(db, tacc[2], acc[i][3][2]);
                                acc[i][3][3] = fmaf(db, tacc[3], acc[i][3][3]);
                            }
                        }
                    }
                } else {
                    const uint8_t* sa0 = Abuf0 + (h == 0 ? b_off0 : (b_off0 ^ 32));
                    uint32_t bq0[4];
                    ldsm4(bq0, sa0);
                    if (on2) {
                        const uint8_t* sa1 = Abuf1 + (h == 0 ? b_off0 : (b_off0 ^ 32));
                        uint32_t bq1[4];
                        ldsm4(bq1, sa1);
                        uint32_t a[4];
                        if (on3) {
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                ldsm4(a, W + 16 * i * WLD_E8);
                                mma32_e4m3(acc[i][0], a, bq0[0], bq0[1]);
                                mma32_e4m3(acc[i][1], a, bq0[2], bq0[3]);
                                mma32_e4m3(acc[i][2], a, bq1[0], bq1[1]);
                                mma32_e4m3(acc[i][3], a, bq1[2], bq1[3]);
                            }
                        } else {
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                ldsm4(a, W + 16 * i * WLD_E8);
                                mma32_e4m3(acc[i][0], a, bq0[0], bq0[1]);
                                mma32_e4m3(acc[i][1], a, bq0[2], bq0[3]);
                                mma32_e4m3(acc[i][2], a, bq1[0], bq1[1]);
                            }
                        }
                    } else if (on1) {
                        uint32_t a[4];
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            ldsm4(a, W + 16 * i * WLD_E8);
                            mma32_e4m3(acc[i][0], a, bq0[0], bq0[1]);
                            mma32_e4m3(acc[i][1], a, bq0[2], bq0[3]);
                        }
                    } else {
                        uint32_t a[4];
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            ldsm4(a, W + 16 * i * WLD_E8);
                            mma32_e4m3(acc[i][0], a, bq0[0], bq0[1]);
                        }
                    }
                }
            };
            // Interleave h=0 MMA with next-stage half-0 weight dequant, then h=1 MMA with half-1 + take/issue
            mma_half(0);
            if (s + 1 < NS) {
                if constexpr (IS_KSCALAR) put_ks_h0(s + 1, (s + 1) & 1);
                else put_h0(raw, (s + 1) & 1);
            }
            mma_half(1);
            if (s + 1 < NS) {
                if constexpr (IS_KSCALAR) {
                    put_ks_h1(s + 1, (s + 1) & 1);
                } else {
                    put_h1(raw, (s + 1) & 1);
                    if (s + 2 < NS) {
                        take(s + 2);
                        if (s + 3 < NS) issue(s + 3);
                    }
                }
            }
        }
        if constexpr (!GU) __syncthreads();
        if (on0) {
            if constexpr (GU) {
                const int ep_lane = threadIdx.x & 31;
                const int ep_g = ep_lane >> 2, ep_tig = ep_lane & 3;
                const int ep_wf = (threadIdx.x >> 5) % WW;
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const int rbase_n = 64 * (n >> 1) + nb0 + 8 * (n & 1);
                    if (rbase_n >= nrows) continue;
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int r = rbase_n + 2 * ep_tig + c;
                        if (r < nrows) {
                            uint16_t* oh = out + (size_t) (row0 + r) * D_ROWS_K + (WR / 2) * fb + 32 * ep_wf + ep_g;
#pragma unroll
                            constexpr float kGuScale = USE_W_PRESCALE ? 0.03125f : 2.0f;
                            for (int i = 0; i < 4; ++i) {
                                const float gt = acc[i][n][c] * kGuScale, up = acc[i][n][2 + c] * kGuScale;
                                const float hv = (gt / (1.0f + expf(-gt))) * up;
                                oh[8 * i] = __half_as_ushort(__float2half(isfinite(hv) ? fminf(fmaxf(hv, -65504.0f), 65504.0f) : 0.0f));
                            }
                        }
                    }
                }
            } else {
                down_epilogue_coalesced_rowscale_split64<2, USE_W_PRESCALE, DM16>(smem, dm, acc, row0, nrows, fb * WR, act_u8);
            }
        }
        if constexpr (!GU) __syncthreads();
        }
    }
#else
    (void) b; (void) geo; (void) tb; (void) act_u8; (void) src; (void) out; (void) dm;
#endif
}

template <int WT, bool GU>
__global__ void __launch_bounds__(256, 2)
native_f16a_i8tc_async_kernel(const WideBatch b, const NativeGeom geo, const Tables tb, const uint8_t* __restrict__ act_u8,
                              const int32_t* __restrict__ src, uint16_t* __restrict__ out, float* __restrict__ dm) {
    native_f16a_i8tc_async_body<WT, GU, false, false>(b, geo, tb, act_u8, src, out, dm);
}

#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
template <int WT>
__global__ void __launch_bounds__(256, 2)
native_f16a_i8tc_async_dm16_kernel(const WideBatch b, const NativeGeom geo, const Tables tb, const uint8_t* __restrict__ act_u8,
                                   const int32_t* __restrict__ src, uint16_t* __restrict__ out, float* __restrict__ dm) {
    native_f16a_i8tc_async_body<WT, false, false, true>(b, geo, tb, act_u8, src, out, dm);
}

template <int WT, bool GU>
__global__ void __launch_bounds__(256, 2)
native_f16a_e4m3_fp16acc_async_kernel(const WideBatch b, const NativeGeom geo, const Tables tb, const uint8_t* __restrict__ act_u8,
                                      const int32_t* __restrict__ src, uint16_t* __restrict__ out, float* __restrict__ dm) {
    native_f16a_i8tc_async_body<WT, GU, true>(b, geo, tb, act_u8, src, out, dm);
}
#endif
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
// STRATA_QWEN4_PF_MOE_KSCALAR_I8TC=1 (opt-in under STRATA_Q4_OPT, default 0, unified sm_80+ [sm_86 284 TOPS + sm_89 660.6 TOPS]):
// Exact integer INT8 Tensor Core MoE prefill (mma.m16n8k32.s8 / mma.m16n8k16.s8) for all 5 K-scalar formats
// (Q2_K, Q3_K, Q2_0, Q4_K, Q5_K):
// - 80 B/64-elem Q8_1+s16 activation blocks ({64x int8, float2{d0,d1}, short4{s16_0..3}}) fitting existing act_bytes() (0 extra VRAM).
// - 64x128 tile double-buffered SMEM = 30,720 B (30 KiB <= 48 KiB -> 2 resident CTAs/SM & 0 stack spills on BOTH sm_86 and sm_89!).
// - GU writes Q8_1+s16 directly into ha in epilogue (eliminates intermediate H-quantize launch).
__host__ __device__ constexpr size_t q4_kscalar_i8tc_smem_bytes() {
    constexpr size_t wt_b = (size_t) 2 * 128 * 64;     // 16,384 B
    constexpr size_t ws_b = (size_t) 2 * 128 * 16;     //  4,096 B
    constexpr size_t aq_b = (size_t) 2 * 64 * 64;      //  8,192 B
    constexpr size_t am_b = (size_t) 2 * 64 * 16;      //  2,048 B
    return wt_b + ws_b + aq_b + am_b;                  // 30,720 B (30.0 KiB -> 2 CTAs/SM on sm_86 & sm_89!)
}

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

template <int WT, bool GU>
__global__ void __launch_bounds__(256, 2)
native_kscalar_i8tc_kernel(const WideBatch b, const NativeGeom geo, const Tables tb, const uint8_t* __restrict__ act_u8,
                           const int32_t* __restrict__ src, uint8_t* __restrict__ out, float* __restrict__ dm) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int NT = 256, WW = 2, WR = 128, TR = 64, WLD_E8 = 64, AB_E8 = 64;
    constexpr int WT_BYTES = WR * WLD_E8;      //  8,192 B (2x = 16 KiB)
    constexpr int WS_FLOATS = WR * 4;          //    512 floats = 2,048 B (2x = 4 KiB)
    constexpr int ACT_STAGE = TR * AB_E8;      //  4,096 B (2x = 8 KiB)
    constexpr int META_STAGE = TR * 16;        //  1,024 B (2x = 2 KiB)
    constexpr int OFF_WS = 2 * WT_BYTES;
    constexpr int OFF_AQ = OFF_WS + 2 * WS_FLOATS * 4;
    constexpr int OFF_AM = OFF_AQ + 2 * ACT_STAGE;
    constexpr int NS = (GU ? GU_ROWS_K : D_ROWS_K) / 64;
    constexpr int NFB = (GU ? GU_ROWS_N : D_ROWS_N) / WR;
    constexpr bool IS_BLK64 = (WT == T_Q2_0);
    constexpr int BS = q4_f16a_block_bytes(WT);
    static_assert(TR == kTileRows, "native_kscalar_i8tc_kernel TR must match kTileRows");
    static_assert((size_t) (NT / 32) * kDownEpBytes <= q4_kscalar_i8tc_smem_bytes(),
                  "down epilogue scratch exceeds i8tc SMEM");

    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* const wt_base = smem;
    float*   const ws_base = reinterpret_cast<float*>(smem + OFF_WS);
    uint8_t* const aq_base = smem + OFF_AQ;
    uint8_t* const am_base = smem + OFF_AM;

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, tig = lane & 3;
    const int wf = warp % WW, nb0 = 16 * (warp / WW);
    const int ur = tid >> 1, uj = tid & 1;
    const int dr = tid >> 2, dq = tid & 3;
    const int wt_off0 = ur * WLD_E8 + 16 * ((2 * uj) ^ ((ur >> 1) & 3));
    const int act_dst_off = dr * AB_E8 + 16 * (dq ^ ((dr >> 1) & 3));
    const int lm = lane >> 3, l8 = lane & 7, swiz_l8 = l8 >> 1;
    const int a_off0 = (64 * wf + 8 * (lm & 1) + l8) * WLD_E8 + 16 * ((lm >> 1) ^ swiz_l8);
    const int b_off0 = (nb0 + 8 * (lm >> 1) + l8) * AB_E8 + 16 * ((lm & 1) ^ swiz_l8);

    const int t0 = tb.ts[b.e0], nwork = (tb.ts[b.e1] - t0) * NFB;
    bool need_entry_sync = false;
    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const int2 tl = tb.tiles[t0 + w / NFB];
        const int fb = w % NFB, e = tl.x, row0 = tl.y;
        const int nrows = min(TR, tb.off[e + 1] - row0);
        const uint8_t* blob = b.blob[e - b.e0];
        const int rbase = fb * WR;
        const uint8_t* wrow = GU ? blob + ((ur & 8) ? geo.up_off : 0) +
                                       (size_t) (fb * (WR / 2) + 8 * (ur >> 4) + (ur & 7)) * geo.gu_row
                                 : blob + geo.down_off + (size_t) (rbase + ur) * geo.d_row;
        const uint8_t* row_end = wrow + (GU ? geo.gu_row : geo.d_row);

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

        constexpr size_t ROW_BYTES = (size_t) NS * 80u;
        const int sr = dr < nrows ? (GU ? src[row0 + dr] : (row0 + dr)) : -1;
        const uint8_t* act_row = sr >= 0 ? (act_u8 + (size_t) sr * ROW_BYTES) : nullptr;
        const bool on0 = nb0 < nrows;
        const bool on1 = nb0 + 8 < nrows;

        if constexpr (GU) {
            if (need_entry_sync) __syncthreads();
            need_entry_sync = true;
        }

        auto load_act = [&](int s) {
            const int buf = s & 1;
            uint8_t* dst_q = aq_base + buf * ACT_STAGE + act_dst_off;
            uint8_t* dst_m = am_base + buf * META_STAGE + dr * 16;
            if (act_row != nullptr) {
                const uint8_t* blk = act_row + (size_t) s * 80u;
                cp16(dst_q, blk + dq * 16);
                if (dq == 0) cp16(dst_m, blk + 64);
            } else {
                *reinterpret_cast<uint4*>(dst_q) = make_uint4(0u, 0u, 0u, 0u);
                if (dq == 0) *reinterpret_cast<uint4*>(dst_m) = make_uint4(0u, 0u, 0u, 0u);
            }
        };
        auto put_ks = [&](auto tag_h, int s_stage, int buf) {
            constexpr int H = decltype(tag_h)::value;
            q4_kscalar_i8_put_half<WT, H>(unit(s_stage), row_end, sub(s_stage), ur, uj,
                                          wt_base + buf * WT_BYTES, ws_base + buf * WS_FLOATS, wt_off0);
        };

        load_act(0);
        cp_commit();
        put_ks(std::integral_constant<int, 0>{}, 0, 0);
        put_ks(std::integral_constant<int, 1>{}, 0, 0);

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
                if ((s & 3) == 0 && uj == 0) prefetch_sb((s >> 2) + PF);
            }
            const int cur_buf = s & 1;

            auto mma_half = [&](auto tag_h) {
                constexpr int H = decltype(tag_h)::value;
                if (!on0) return;
                const uint8_t* W = wt_base + cur_buf * WT_BYTES + (a_off0 ^ (H * 32));
                const float* Sbuf = ws_base + cur_buf * WS_FLOATS;
                const uint8_t* Abuf = aq_base + cur_buf * ACT_STAGE;
                const uint8_t* Mbuf = am_base + cur_buf * META_STAGE;
                uint32_t bq[4];
                ldsm4(bq, Abuf + (b_off0 ^ (H * 32)));
#pragma unroll
                for (int nn = 0; nn < 2; ++nn) {
                    if (nn == 1 && !on1) break;
                    const int tr0 = nb0 + 8 * nn + 2 * tig;
                    const uint4 m0 = *reinterpret_cast<const uint4*>(Mbuf + tr0 * 16);
                    const uint4 m1 = *reinterpret_cast<const uint4*>(Mbuf + (tr0 + 1) * 16);
                    const float dx0 = __uint_as_float(H == 0 ? m0.x : m0.y);
                    const float dx1 = __uint_as_float(H == 0 ? m1.x : m1.y);
                    [[maybe_unused]] const uint32_t sp0 = (H == 0) ? m0.z : m0.w;
                    [[maybe_unused]] const uint32_t sp1 = (H == 0) ? m1.z : m1.w;
                    [[maybe_unused]] float sx0 = 0.0f, sx1 = 0.0f;
                    if constexpr (WT == T_Q4_K || WT == T_Q5_K) {
                        sx0 = dx0 * (float) ((int) (int16_t) (sp0 & 0xFFFFu) + (int) (int16_t) (sp0 >> 16));
                        sx1 = dx1 * (float) ((int) (int16_t) (sp1 & 0xFFFFu) + (int) (int16_t) (sp1 >> 16));
                    }
                    const uint32_t b0 = bq[2 * nn], b1 = bq[2 * nn + 1];
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        uint32_t a[4];
                        ldsm4(a, W + 16 * i * WLD_E8);
                        const int ra = 64 * wf + 16 * i + g;
                        const int rb = ra + 8;
                        if constexpr (WT == T_Q2_K) {
                            int d[4];
                            mma32(d, a, b0, b1);
                            const float dwa = Sbuf[ra * 4 + 0];
                            const float ndma = Sbuf[ra * 4 + 2];
                            const uint32_t mpka = __float_as_uint(Sbuf[ra * 4 + (H == 0 ? 1 : 3)]);
                            const int msa0 = (int) (mpka & 0xFFFFu) * (int) (int16_t) (sp0 & 0xFFFFu) +
                                             (int) (mpka >> 16) * (int) (int16_t) (sp0 >> 16);
                            const int msa1 = (int) (mpka & 0xFFFFu) * (int) (int16_t) (sp1 & 0xFFFFu) +
                                             (int) (mpka >> 16) * (int) (int16_t) (sp1 >> 16);
                            acc[i][nn][0] = fmaf(dx0, fmaf(ndma, (float) msa0, dwa * dotf(d[0])), acc[i][nn][0]);
                            acc[i][nn][1] = fmaf(dx1, fmaf(ndma, (float) msa1, dwa * dotf(d[1])), acc[i][nn][1]);

                            const float dwb = Sbuf[rb * 4 + 0];
                            const float ndmb = Sbuf[rb * 4 + 2];
                            const uint32_t mpkb = __float_as_uint(Sbuf[rb * 4 + (H == 0 ? 1 : 3)]);
                            const int msb0 = (int) (mpkb & 0xFFFFu) * (int) (int16_t) (sp0 & 0xFFFFu) +
                                             (int) (mpkb >> 16) * (int) (int16_t) (sp0 >> 16);
                            const int msb1 = (int) (mpkb & 0xFFFFu) * (int) (int16_t) (sp1 & 0xFFFFu) +
                                             (int) (mpkb >> 16) * (int) (int16_t) (sp1 >> 16);
                            acc[i][nn][2] = fmaf(dx0, fmaf(ndmb, (float) msb0, dwb * dotf(d[2])), acc[i][nn][2]);
                            acc[i][nn][3] = fmaf(dx1, fmaf(ndmb, (float) msb1, dwb * dotf(d[3])), acc[i][nn][3]);
                        } else if constexpr (WT == T_Q3_K) {
                            const float2 swa = *reinterpret_cast<const float2*>(Sbuf + ra * 4 + 2 * H);
                            const float2 swb = *reinterpret_cast<const float2*>(Sbuf + rb * 4 + 2 * H);
                            int d0[4];
                            mma16(d0, a[0], a[1], b0);
                            acc[i][nn][0] = fmaf(swa.x * dx0, dotf(d0[0]), acc[i][nn][0]);
                            acc[i][nn][1] = fmaf(swa.x * dx1, dotf(d0[1]), acc[i][nn][1]);
                            acc[i][nn][2] = fmaf(swb.x * dx0, dotf(d0[2]), acc[i][nn][2]);
                            acc[i][nn][3] = fmaf(swb.x * dx1, dotf(d0[3]), acc[i][nn][3]);
                            mma16(d0, a[2], a[3], b1);
                            acc[i][nn][0] = fmaf(swa.y * dx0, dotf(d0[0]), acc[i][nn][0]);
                            acc[i][nn][1] = fmaf(swa.y * dx1, dotf(d0[1]), acc[i][nn][1]);
                            acc[i][nn][2] = fmaf(swb.y * dx0, dotf(d0[2]), acc[i][nn][2]);
                            acc[i][nn][3] = fmaf(swb.y * dx1, dotf(d0[3]), acc[i][nn][3]);
                        } else if constexpr (WT == T_Q2_0) {
                            const float wa = Sbuf[ra * 4];
                            const float wb = Sbuf[rb * 4];
                            int d[4];
                            mma32(d, a, b0, b1);
                            acc[i][nn][0] = fmaf(wa * dx0, dotf(d[0]), acc[i][nn][0]);
                            acc[i][nn][1] = fmaf(wa * dx1, dotf(d[1]), acc[i][nn][1]);
                            acc[i][nn][2] = fmaf(wb * dx0, dotf(d[2]), acc[i][nn][2]);
                            acc[i][nn][3] = fmaf(wb * dx1, dotf(d[3]), acc[i][nn][3]);
                        } else {  // Q4_K / Q5_K
                            const float2 swa = *reinterpret_cast<const float2*>(Sbuf + ra * 4 + 2 * H);
                            const float2 swb = *reinterpret_cast<const float2*>(Sbuf + rb * 4 + 2 * H);
                            int d[4];
                            mma32(d, a, b0, b1);
                            acc[i][nn][0] = fmaf(swa.y, sx0, fmaf(swa.x * dx0, dotf(d[0]), acc[i][nn][0]));
                            acc[i][nn][1] = fmaf(swa.y, sx1, fmaf(swa.x * dx1, dotf(d[1]), acc[i][nn][1]));
                            acc[i][nn][2] = fmaf(swb.y, sx0, fmaf(swb.x * dx0, dotf(d[2]), acc[i][nn][2]));
                            acc[i][nn][3] = fmaf(swb.y, sx1, fmaf(swb.x * dx1, dotf(d[3]), acc[i][nn][3]));
                        }
                    }
                }
            };

            mma_half(std::integral_constant<int, 0>{});
            if (s + 1 < NS) put_ks(std::integral_constant<int, 0>{}, s + 1, (s + 1) & 1);
            mma_half(std::integral_constant<int, 1>{});
            if (s + 1 < NS) put_ks(std::integral_constant<int, 1>{}, s + 1, (s + 1) & 1);
        }

        if constexpr (!GU) __syncthreads();
        if (on0) {
            if constexpr (GU) {
                // Fused SwiGLU + exact Q8_1+s16 write directly into ha ([n][D_ROWS_K/64][80 B]).
                constexpr size_t H_ROW_BYTES = (size_t) (D_ROWS_K / 64) * 80u;
                auto emit_gu_row = [&](int r, float g0, float u0, float g1, float u1, float g2, float u2, float g3, float u3) {
                    const float v0 = __fdiv_rn(g0, 1.0f + __expf(-g0)) * u0;
                    const float v1 = __fdiv_rn(g1, 1.0f + __expf(-g1)) * u1;
                    const float v2 = __fdiv_rn(g2, 1.0f + __expf(-g2)) * u2;
                    const float v3 = __fdiv_rn(g3, 1.0f + __expf(-g3)) * u3;
                    const float h0 = isfinite(v0) ? v0 : 0.0f;
                    const float h1 = isfinite(v1) ? v1 : 0.0f;
                    const float h2 = isfinite(v2) ? v2 : 0.0f;
                    const float h3 = isfinite(v3) ? v3 : 0.0f;
                    float am = fmaxf(fmaxf(fabsf(h0), fabsf(h1)), fmaxf(fabsf(h2), fabsf(h3)));
#pragma unroll
                    for (int o = 4; o < 32; o <<= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                    const float inv = (am > 0.0f && isfinite(am)) ? __fdiv_rn(127.0f, am) : 0.0f;
                    const int q0 = (inv != 0.0f) ? max(-127, min(127, __float2int_rn(h0 * inv))) : 0;
                    const int q1 = (inv != 0.0f) ? max(-127, min(127, __float2int_rn(h1 * inv))) : 0;
                    const int q2 = (inv != 0.0f) ? max(-127, min(127, __float2int_rn(h2 * inv))) : 0;
                    const int q3 = (inv != 0.0f) ? max(-127, min(127, __float2int_rn(h3 * inv))) : 0;
                    int s_lo = q0 + q1;
                    int s_hi = q2 + q3;
#pragma unroll
                    for (int o = 4; o < 32; o <<= 1) {
                        s_lo += __shfl_xor_sync(0xffffffffu, s_lo, o);
                        s_hi += __shfl_xor_sync(0xffffffffu, s_hi, o);
                    }
                    if (r < nrows) {
                        uint8_t* hblk = out + (size_t) (row0 + r) * H_ROW_BYTES + (size_t) fb * 80u;
                        uint8_t* qdst = hblk + 32 * wf;
                        qdst[0 + g] = (uint8_t) (int8_t) q0;
                        qdst[8 + g] = (uint8_t) (int8_t) q1;
                        qdst[16 + g] = (uint8_t) (int8_t) q2;
                        qdst[24 + g] = (uint8_t) (int8_t) q3;
                        if (g == 0) {
                            *reinterpret_cast<float*>(hblk + 64 + 4 * wf) = isfinite(am) ? __fdiv_rn(am, 127.0f) : 0.0f;
                            const uint32_t spk_w = ((uint32_t) (uint16_t) (int16_t) s_lo) |
                                                   (((uint32_t) (uint16_t) (int16_t) s_hi) << 16);
                            *reinterpret_cast<uint32_t*>(hblk + 72 + 4 * wf) = spk_w;
                        }
                    }
                };
#pragma unroll
                for (int n = 0; n < 2; ++n) {
                    const int rbase_n = nb0 + 8 * n;
                    if (rbase_n < nrows) {
                        emit_gu_row(rbase_n + 2 * tig + 0,
                                    acc[0][n][0], acc[0][n][2], acc[1][n][0], acc[1][n][2],
                                    acc[2][n][0], acc[2][n][2], acc[3][n][0], acc[3][n][2]);
                        emit_gu_row(rbase_n + 2 * tig + 1,
                                    acc[0][n][1], acc[0][n][3], acc[1][n][1], acc[1][n][3],
                                    acc[2][n][1], acc[2][n][3], acc[3][n][1], acc[3][n][3]);
                    }
                }
            } else {
                down_epilogue_coalesced<2, 2, false>(smem, dm, acc, row0, nrows, rbase, 1.0f);
            }
        }
        if constexpr (!GU) __syncthreads();
    }
#else
    (void) b; (void) geo; (void) tb; (void) act_u8; (void) src; (void) out; (void) dm;
#endif
}

// STRATA_QWEN4_PF_MOE_KSCALAR_TR128=1 (opt-in under STRATA_Q4_OPT, default 0, unified sm_80+ [sm_86 + sm_89]):
// Paired TR=128 INT8 TC K-scalar MoE prefill with per-32 blk32 activation scales (matching I8TC TR=64):
// - 42.02 KiB SMEM (<= 48 KiB -> 2 resident CTAs/SM and 0 stack spills on BOTH sm_86 and sm_89!).
// - Exact q*sc in [0..45] per-32 mma32 accumulation on Q2_K (keeping -dmin*m_j*s16[j] paired with per-32
//   dx0/dx1) and Q2_0 (single fp16 d per 64 elems, per-32 mma32 half steps); Q3_K NEVER pre-scales q*sc
//   into int8 (stays mma16 per 16-elem sub-block so (-4)*(-32)=+128 never wraps!).
// - Independent per-32 blk32 activation scales (d0 in m.x, d1 in m.y of existing 80 B/64-elem block,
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

// STRATA_QWEN4_PF_IQ_INT8_2CTA=1|2 (opt-in under STRATA_Q4_OPT, default 0, unified sm_80+ [sm_86 284 TOPS + sm_89 660.6 TOPS]):
// NT=256 (8 warps, 2 CTAs/SM -> 512 thr/SM, 4 warps/sub-core), WW=2, WR=128, TR=128 paired tiles (identical tile geometry
// to E4M3_ASYNC with 100% active warps at nrows<=64 and 0-cycle Abuf1 skip when nrows<=64), full-rate INT8 Tensor Core
// (IMMA.16832.S8.S8 for per-32 formats IQ3_XXS/IQ3_S/IQ2_XXS; IMMA.16816.S8.S8 for per-16 formats IQ2_XS/IQ2_S/IQ1_M):
// - Solves Ada's half-rate FP8 wall (330 TFLOPS E4M3 -> 660 TOPS full-rate INT8 TC) at 2 CTAs/SM (SMEM 37.0..47.0 KiB <= 48 KiB,
//   <= 128 regs/thread, STACK=0 LOCAL=0 on BOTH sm_86 and sm_89) while preserving 1.00x weight DRAM and 1.00x act DRAM reads.
// - Pre-scales per-sub-block weight scales (fsc = d_sb * sc) once during weight decode and uses MAGIC/dotf IMMA accumulation
//   (0 I2F instructions, 0 IMUL/IMAD rescaling instructions in the inner loop) with exact Q8_64 activations (rel_rms ~1.9e-2).
// - Fused bank-conflict-free SwiGLU -> Q8_64 GU epilogue in SMEM (ep_h[128][68] <= OFF_GRID) eliminates intermediate FP16 H
//   traffic and eliminates the separate H-quantize kernel launch; Down uses coalesced float4 stores via down_epilogue_coalesced_split64.
__host__ __device__ constexpr bool q4_iq_int8_2cta_gu_type(int t) {
    return t == T_IQ3_XXS || t == T_IQ3_S || t == T_IQ2_XXS || t == T_IQ2_XS || t == T_IQ2_S || t == T_IQ1_M;
}
__host__ __device__ constexpr bool q4_iq_int8_2cta_d_type(int t) {
    return t == T_IQ3_XXS || t == T_IQ3_S || t == T_IQ2_XXS || t == T_IQ2_XS || t == T_IQ2_S;
}
__host__ __device__ constexpr size_t q4_iq_int8_2cta_smem_bytes(int t) {
    constexpr size_t wt_b = (size_t) 2 * 128 * 64;                         // 16,384 B (WR=128 double-buffered)
    constexpr size_t aq_b = (size_t) 2 * 128 * 64;                         // 16,384 B (TR=128 double-buffered)
    const size_t fsc_b = (size_t) 2 * 128 * (per16(t) ? 4u : 2u) * sizeof(float); // 2,048 B (per32) / 4,096 B (per16)
    constexpr size_t am_b = (size_t) 2 * 128 * sizeof(float);              //  1,024 B (Q8_64 act_sc per row x 2 stages)
    const size_t grid_b = (t == T_IQ1_M) ? 0u : (size_t) grid_bytes(t);    //  0..8,192 B
    constexpr size_t ps_b = (((size_t) (kBatchRoom + 1) * sizeof(int32_t)) + 15u) & ~(size_t) 15u;  // 2,064 B
    return wt_b + aq_b + fsc_b + am_b + grid_b + ps_b;                     // 38,928..48,144 B <= 48 KiB (2 CTAs/SM)
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ int q4_fresh_tid() {
    int t = threadIdx.x;
    asm("" : "+r"(t));
    return t;
}
template <int WT>
__device__ __forceinline__ void q4_iq2cta_put_h0(const uint8_t* __restrict__ bp, int ib, int ur, int uj,
                                                 const uint8_t* __restrict__ sgrid,
                                                 uint8_t* __restrict__ wt_buf, float* __restrict__ ws_fsc_buf,
                                                 int wt_off0) {
    uint32_t q0 = 0, q1 = 0, q2 = 0, q3 = 0;
    if constexpr (WT == T_IQ3_XXS) {
        const uint32_t* g = reinterpret_cast<const uint32_t*>(sgrid);
        const uint32_t ww = ld32(bp + 2 + 8 * ib);
        const uint32_t aux = ld32(bp + 66 + 4 * ib);
        q4_signed8_parity(g[ww & 255u], g[(ww >> 8) & 255u], aux, q0, q1);
        q4_signed8_parity(g[(ww >> 16) & 255u], g[ww >> 24], aux >> 7, q2, q3);
        const float d_sb = half_at(ld16(bp)) * 0.5f;
        ws_fsc_buf[ur * 2 + uj] = d_sb * (float) ((aux >> 27) | 1u);
    } else if constexpr (WT == T_IQ3_S) {
        const uint32_t* g = reinterpret_cast<const uint32_t*>(sgrid);
        const uint32_t ww = ld32(bp + 2 + 8 * ib);
        const uint32_t qh4 = (uint32_t) bp[66 + ib];
        const uint32_t sg = ld16(bp + 74 + 4 * ib);
        const uint32_t i0 = (ww & 255u) | ((qh4 << 8) & 256u);
        const uint32_t i1 = ((ww >> 8) & 255u) | ((qh4 << 7) & 256u);
        const uint32_t i2 = ((ww >> 16) & 255u) | ((qh4 << 6) & 256u);
        const uint32_t i3 = (ww >> 24) | ((qh4 << 5) & 256u);
        q4_signed8_fast(g[i0], g[i1], sg, q0, q1);
        q4_signed8_fast(g[i2], g[i3], sg >> 8, q2, q3);
        const float d_sb = half_at(ld16(bp));
        const uint32_t sc4 = ((uint32_t) bp[106 + (ib >> 1)] >> (4 * uj)) & 15u;
        ws_fsc_buf[ur * 2 + uj] = d_sb * (float) ((sc4 << 1) | 1u);
    } else if constexpr (WT == T_IQ2_XXS) {
        const uint2* g = reinterpret_cast<const uint2*>(sgrid);
        const uint32_t q16 = ld16(bp + 2 + 8 * ib);
        const uint32_t aux = ld32(bp + 6 + 8 * ib);
        const uint2 ea = g[q16 & 255u];
        const uint2 eb = g[q16 >> 8];
        q4_signed8_parity(ea.x, ea.y, aux, q0, q1);
        q4_signed8_parity(eb.x, eb.y, aux >> 7, q2, q3);
        const float d_sb = half_at(ld16(bp)) * 0.125f;
        ws_fsc_buf[ur * 2 + uj] = d_sb * (float) ((aux >> 27) | 1u);
    } else if constexpr (WT == T_IQ2_XS) {
        const uint2* g = reinterpret_cast<const uint2*>(sgrid);
        const uint32_t c0 = ld16(bp + 2 + 8 * ib);
        const uint32_t c1 = ld16(bp + 4 + 8 * ib);
        const uint2 ea = g[c0 & 511u];
        const uint2 eb = g[c1 & 511u];
        q4_signed8_parity(ea.x, ea.y, c0 >> 9, q0, q1);
        q4_signed8_parity(eb.x, eb.y, c1 >> 9, q2, q3);
        const float d_sb = half_at(ld16(bp)) * 0.125f;
        const uint32_t scb = (uint32_t) bp[66 + ib];
        reinterpret_cast<float2*>(ws_fsc_buf)[ur * 2 + uj] =
            make_float2(d_sb * (float) (((scb & 15u) << 1) | 1u), d_sb * (float) ((((scb >> 4) & 15u) << 1) | 1u));
    } else if constexpr (WT == T_IQ2_S) {
        const uint2* g = reinterpret_cast<const uint2*>(sgrid);
        const uint32_t qs16 = ld16(bp + 2 + 4 * ib);
        const uint32_t sg16 = ld16(bp + 34 + 4 * ib);
        const uint32_t qh4 = (uint32_t) bp[66 + ib];
        const uint2 ea = g[(qs16 & 255u) | ((qh4 << 8) & 0x300u)];
        const uint2 eb = g[(qs16 >> 8) | ((qh4 << 6) & 0x300u)];
        q4_signed8_fast(ea.x, ea.y, sg16, q0, q1);
        q4_signed8_fast(eb.x, eb.y, sg16 >> 8, q2, q3);
        const float d_sb = half_at(ld16(bp)) * 0.125f;
        const uint32_t scb = (uint32_t) bp[74 + ib];
        reinterpret_cast<float2*>(ws_fsc_buf)[ur * 2 + uj] =
            make_float2(d_sb * (float) (((scb & 15u) << 1) | 1u), d_sb * (float) ((((scb >> 4) & 15u) << 1) | 1u));
    } else {  // T_IQ1_M
        const uint32_t qs16 = ld16(bp + 4 * ib);
        const uint32_t qh8 = (uint32_t) bp[32 + 2 * ib];
        const uint32_t qs_a = qs16 & 0xFFu, qs_b = qs16 >> 8;
        const uint32_t qh_a = qh8 & 0x0Fu, qh_b = qh8 >> 4;
        const uint32_t ga = iq1s_grid_gpu[qs_a | ((qh_a & 7u) << 8)];
        const uint32_t off_a = (qh_a & 8u) ? 0x09090909u : 0x07070707u;
        q0 = ((((ga & 0x0F0F0F0Fu) << 3) | 0x80808080u) - off_a) ^ 0x80808080u;
        q1 = (((((ga >> 4) & 0x0F0F0F0Fu) << 3) | 0x80808080u) - off_a) ^ 0x80808080u;
        const uint32_t gb = iq1s_grid_gpu[qs_b | ((qh_b & 7u) << 8)];
        const uint32_t off_b = (qh_b & 8u) ? 0x09090909u : 0x07070707u;
        q2 = ((((gb & 0x0F0F0F0Fu) << 3) | 0x80808080u) - off_b) ^ 0x80808080u;
        q3 = (((((gb >> 4) & 0x0F0F0F0Fu) << 3) | 0x80808080u) - off_b) ^ 0x80808080u;
        const uint32_t d16 = (ld16(bp + 48) >> 12) | ((ld16(bp + 50) >> 8) & 0x00F0u) |
                             ((ld16(bp + 52) >> 4) & 0x0F00u) | (ld16(bp + 54) & 0xF000u);
        const float d_sb = half_at(d16) * 0.125f;
        const uint32_t tmp6 = (ld16(bp + 48 + 2 * (ib >> 1)) >> (6 * uj)) & 0x3Fu;
        reinterpret_cast<float2*>(ws_fsc_buf)[ur * 2 + uj] =
            make_float2(d_sb * (float) (((tmp6 & 7u) << 1) | 1u), d_sb * (float) ((((tmp6 >> 3) & 7u) << 1) | 1u));
    }
    *reinterpret_cast<uint4*>(wt_buf + wt_off0) = make_uint4(q0, q1, q2, q3);
}
template <int WT>
__device__ __forceinline__ void q4_iq2cta_put_h1(const uint8_t* __restrict__ bp, int ib,
                                                 const uint8_t* __restrict__ sgrid,
                                                 uint8_t* __restrict__ wt_buf, int wt_off0) {
    uint32_t q0 = 0, q1 = 0, q2 = 0, q3 = 0;
    if constexpr (WT == T_IQ3_XXS) {
        const uint32_t* g = reinterpret_cast<const uint32_t*>(sgrid);
        const uint32_t ww = ld32(bp + 6 + 8 * ib);
        const uint32_t aux = ld32(bp + 66 + 4 * ib);
        const uint32_t s14 = aux >> 14;
        q4_signed8_parity(g[ww & 255u], g[(ww >> 8) & 255u], s14, q0, q1);
        q4_signed8_parity(g[(ww >> 16) & 255u], g[ww >> 24], s14 >> 7, q2, q3);
    } else if constexpr (WT == T_IQ3_S) {
        const uint32_t* g = reinterpret_cast<const uint32_t*>(sgrid);
        const uint32_t ww = ld32(bp + 6 + 8 * ib);
        const uint32_t qh4 = ((uint32_t) bp[66 + ib]) >> 4;
        const uint32_t sg = ld16(bp + 76 + 4 * ib);
        const uint32_t i0 = (ww & 255u) | ((qh4 << 8) & 256u);
        const uint32_t i1 = ((ww >> 8) & 255u) | ((qh4 << 7) & 256u);
        const uint32_t i2 = ((ww >> 16) & 255u) | ((qh4 << 6) & 256u);
        const uint32_t i3 = (ww >> 24) | ((qh4 << 5) & 256u);
        q4_signed8_fast(g[i0], g[i1], sg, q0, q1);
        q4_signed8_fast(g[i2], g[i3], sg >> 8, q2, q3);
    } else if constexpr (WT == T_IQ2_XXS) {
        const uint2* g = reinterpret_cast<const uint2*>(sgrid);
        const uint32_t q16 = ld16(bp + 4 + 8 * ib);
        const uint32_t s14 = ld32(bp + 6 + 8 * ib) >> 14;
        const uint2 ea = g[q16 & 255u];
        const uint2 eb = g[q16 >> 8];
        q4_signed8_parity(ea.x, ea.y, s14, q0, q1);
        q4_signed8_parity(eb.x, eb.y, s14 >> 7, q2, q3);
    } else if constexpr (WT == T_IQ2_XS) {
        const uint2* g = reinterpret_cast<const uint2*>(sgrid);
        const uint32_t c2 = ld16(bp + 6 + 8 * ib);
        const uint32_t c3 = ld16(bp + 8 + 8 * ib);
        const uint2 ea = g[c2 & 511u];
        const uint2 eb = g[c3 & 511u];
        q4_signed8_parity(ea.x, ea.y, c2 >> 9, q0, q1);
        q4_signed8_parity(eb.x, eb.y, c3 >> 9, q2, q3);
    } else if constexpr (WT == T_IQ2_S) {
        const uint2* g = reinterpret_cast<const uint2*>(sgrid);
        const uint32_t qs16 = ld16(bp + 4 + 4 * ib);
        const uint32_t sg16 = ld16(bp + 36 + 4 * ib);
        const uint32_t qh4 = ((uint32_t) bp[66 + ib]) >> 4;
        const uint2 ea = g[(qs16 & 255u) | ((qh4 << 8) & 0x300u)];
        const uint2 eb = g[(qs16 >> 8) | ((qh4 << 6) & 0x300u)];
        q4_signed8_fast(ea.x, ea.y, sg16, q0, q1);
        q4_signed8_fast(eb.x, eb.y, sg16 >> 8, q2, q3);
    } else {  // T_IQ1_M
        const uint32_t qs16 = ld16(bp + 4 * ib + 2);
        const uint32_t qh8 = (uint32_t) bp[32 + 2 * ib + 1];
        const uint32_t qs_a = qs16 & 0xFFu, qs_b = qs16 >> 8;
        const uint32_t qh_a = qh8 & 0x0Fu, qh_b = qh8 >> 4;
        const uint32_t ga = iq1s_grid_gpu[qs_a | ((qh_a & 7u) << 8)];
        const uint32_t off_a = (qh_a & 8u) ? 0x09090909u : 0x07070707u;
        q0 = ((((ga & 0x0F0F0F0Fu) << 3) | 0x80808080u) - off_a) ^ 0x80808080u;
        q1 = (((((ga >> 4) & 0x0F0F0F0Fu) << 3) | 0x80808080u) - off_a) ^ 0x80808080u;
        const uint32_t gb = iq1s_grid_gpu[qs_b | ((qh_b & 7u) << 8)];
        const uint32_t off_b = (qh_b & 8u) ? 0x09090909u : 0x07070707u;
        q2 = ((((gb & 0x0F0F0F0Fu) << 3) | 0x80808080u) - off_b) ^ 0x80808080u;
        q3 = (((((gb >> 4) & 0x0F0F0F0Fu) << 3) | 0x80808080u) - off_b) ^ 0x80808080u;
    }
    *reinterpret_cast<uint4*>(wt_buf + (wt_off0 ^ 16)) = make_uint4(q0, q1, q2, q3);
}
#endif

template <int WT, bool GU>
__global__ void __launch_bounds__(256, 2)
native_iq_int8_2cta_kernel(const WideBatch b, const NativeGeom geo, const Tables tb,
                           const uint8_t* __restrict__ act_u8, const float* __restrict__ act_sc,
                           const int32_t* __restrict__ src,
                           uint8_t* __restrict__ out, float* __restrict__ out_sc,
                           float* __restrict__ dm) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(GU ? q4_iq_int8_2cta_gu_type(WT) : q4_iq_int8_2cta_d_type(WT),
                  "native_iq_int8_2cta_kernel supports exact integer-codebook IQ formats");
    constexpr int NT = 256, WW = 2, WR = 128, TR = 128, WLD_E8 = 64, AB_E8 = 64;
    constexpr int KD = GU ? GU_ROWS_K : D_ROWS_K;
    constexpr int NS = KD / 64;
    constexpr int NSB = KD / 256;
    constexpr int NFB = (GU ? GU_ROWS_N : D_ROWS_N) / WR;
    constexpr int BS = block_bytes(WT);
    constexpr bool IS_PER16 = per16(WT);
    constexpr int WT_BYTES = WR * WLD_E8;                           //  8,192 B (2x = 16 KiB)
    constexpr int ACT_HALF = 64 * AB_E8;                            //  4,096 B
    constexpr int ACT_STAGE = 2 * ACT_HALF;                         //  8,192 B (2x = 16 KiB)
    constexpr int FSC_FLOATS = WR * (IS_PER16 ? 4 : 2);             //    256 / 512 floats (1,024 / 2,048 B per stage)
    constexpr int OFF_AQ = 2 * WT_BYTES;                            // 16,384 B
    constexpr int OFF_FSC = OFF_AQ + 2 * ACT_STAGE;                 // 32,768 B
    constexpr int OFF_AM = OFF_FSC + 2 * FSC_FLOATS * (int) sizeof(float);  // 34,816 B / 36,864 B
    constexpr int OFF_GRID = OFF_AM + 2 * TR * (int) sizeof(float); // 35,840 B / 37,888 B
    constexpr int GRID_B = (WT == T_IQ1_M) ? 0 : grid_bytes(WT);
    constexpr int OFF_PS = OFF_GRID + GRID_B;
    static_assert(kBatchRoom <= 512, "iq_int8_2cta pair_ps scan assumes kBatchRoom <= 512");
    static_assert((KD % 256) == 0, "iq_int8_2cta requires K % 256 == 0");
    static_assert((OFF_AQ & 15) == 0 && (OFF_FSC & 15) == 0 && (OFF_AM & 15) == 0 &&
                  (OFF_GRID & 15) == 0 && (OFF_PS & 15) == 0,
                  "iq_int8_2cta SMEM alignment");
    static_assert((size_t) TR * 68u * sizeof(float) <= (size_t) OFF_GRID,
                  "GU ep_h[128][68] overlaps iq_int8_2cta sgrid");
    static_assert((size_t) (NT / 32) * (size_t) kDownEpBytes <= (size_t) OFF_GRID,
                  "down epilogue overlaps iq_int8_2cta sgrid");
    static_assert((size_t) (16 + kBatchRoom) * sizeof(int32_t) <= (size_t) OFF_AQ,
                  "pair_ps scan_tmp exceeds wt_base");

    extern __shared__ __align__(16) uint8_t smem[];

    // Load IQ codebook once per CTA into persistent SMEM above epilogue scratch (pre-halved >> 1 for IQ3_XXS).
    if constexpr (GRID_B > 0) {
        const int tid0 = q4_fresh_tid();
        const uint32_t* gs = reinterpret_cast<const uint32_t*>(grid_src<WT>());
        uint32_t* gd = reinterpret_cast<uint32_t*>(smem + OFF_GRID);
        for (int i = tid0; i < GRID_B / 4; i += NT) {
            const uint32_t v = gs[i];
            gd[i] = (WT == T_IQ3_XXS) ? ((v >> 1) & 0x7F7F7F7Fu) : v;
        }
    }

    // 2-chunk 256-thread exclusive prefix scan of TR=128 paired tiles per expert in [b.e0, b.e1).
    {
        const int tid0 = q4_fresh_tid(), lane0 = tid0 & 31, warp0 = tid0 >> 5;
        const int n_exp = b.e1 - b.e0;
        int32_t* const pair_ps = reinterpret_cast<int32_t*>(smem + OFF_PS);
        int32_t* scan_tmp = reinterpret_cast<int32_t*>(smem);
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int idx = c * NT + tid0;
            int32_t v = (idx < n_exp) ? ((tb.off[b.e0 + idx + 1] - tb.off[b.e0 + idx] + (TR - 1)) >> 7) : 0;
            int32_t inc = v;
#pragma unroll
            for (int off_s = 1; off_s < 32; off_s <<= 1) {
                const int32_t up = __shfl_up_sync(0xffffffffu, inc, off_s);
                if (lane0 >= off_s) inc += up;
            }
            if (lane0 == 31) scan_tmp[c * 8 + warp0] = inc;
            if (idx < n_exp) scan_tmp[16 + idx] = inc - v;
        }
        __syncthreads();
        if (tid0 < 16) {
            const int32_t wv = scan_tmp[tid0];
            int32_t winc = wv;
#pragma unroll
            for (int off_s = 1; off_s < 16; off_s <<= 1) {
                const int32_t up = __shfl_up_sync(0x0000ffffu, winc, off_s);
                if (tid0 >= off_s) winc += up;
            }
            scan_tmp[tid0] = winc - wv;
            if (tid0 == 15) pair_ps[n_exp] = winc;
        }
        __syncthreads();
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const int idx = c * NT + tid0;
            if (idx < n_exp) pair_ps[idx] = scan_tmp[c * 8 + warp0] + scan_tmp[16 + idx];
        }
        __syncthreads();
    }

    for (int work = blockIdx.x;; work += gridDim.x) {
        const int n_exp = b.e1 - b.e0;
        const int32_t* const pair_ps = reinterpret_cast<const int32_t*>(smem + OFF_PS);
        if (work >= pair_ps[n_exp] * NFB) break;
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
        const uint8_t* wrow;
        {
            const int ur = q4_fresh_tid() >> 1;
            const uint8_t* blob = b.blob[lo];
            wrow = GU ? blob + ((ur & 8) ? geo.up_off : 0) +
                            (size_t) (fb * (WR / 2) + 8 * (ur >> 4) + (ur & 7)) * geo.gu_row
                      : blob + geo.down_off + (size_t) (fb * WR + ur) * geo.d_row;
        }

        auto prefetch_sb = [&](int sb) {
            if (sb >= NSB) return;
            const uint8_t* p = wrow + (size_t) sb * BS;
            pf_l2(p);
            if constexpr (BS > 64) pf_l2(p + 64);
        };
        if constexpr (GU) {
            if ((q4_fresh_tid() & 1) == 0) { prefetch_sb(0); prefetch_sb(1); }
        } else if ((q4_fresh_tid() & 1) == 0) {
            for (int o = 0; o < (int) geo.d_row + 127; o += 256) pf_l2(wrow + min(o, (int) geo.d_row - 1));
        }

        if (work != (int) blockIdx.x) __syncthreads();

        auto load_act = [&](int s) {
            const int t_la = q4_fresh_tid();
            const int buf = s & 1;
            const int dr = t_la >> 2, dq = t_la & 3;
            const int act_dst_off = dr * AB_E8 + 16 * (dq ^ ((dr >> 1) & 3));
            uint8_t* dst_q0 = smem + OFF_AQ + buf * ACT_STAGE + act_dst_off;
            float* dst_m0 = reinterpret_cast<float*>(smem + OFF_AM) + buf * TR + dr;
            if (dr < nrows) {
                const int sr0 = GU ? src[row0 + dr] : (row0 + dr);
                cp16(dst_q0, act_u8 + (size_t) sr0 * (size_t) KD + (size_t) s * 64u + (size_t) dq * 16u);
                if (dq == 0) q4_cp4(dst_m0, act_sc + (size_t) sr0 * (size_t) NS + s);
            } else {
                *reinterpret_cast<uint4*>(dst_q0) = make_uint4(0u, 0u, 0u, 0u);
                if (dq == 0) *dst_m0 = 0.0f;
            }
            if (nrows > 64) {
                uint8_t* dst_q1 = dst_q0 + ACT_HALF;
                float* dst_m1 = dst_m0 + 64;
                if (64 + dr < nrows) {
                    const int sr1 = GU ? src[row0 + 64 + dr] : (row0 + 64 + dr);
                    cp16(dst_q1, act_u8 + (size_t) sr1 * (size_t) KD + (size_t) s * 64u + (size_t) dq * 16u);
                    if (dq == 0) q4_cp4(dst_m1, act_sc + (size_t) sr1 * (size_t) NS + s);
                } else {
                    *reinterpret_cast<uint4*>(dst_q1) = make_uint4(0u, 0u, 0u, 0u);
                    if (dq == 0) *dst_m1 = 0.0f;
                }
            }
        };

        load_act(0);
        cp_commit();
        {
            const int t_w0 = q4_fresh_tid();
            const int ur = t_w0 >> 1, uj = t_w0 & 1;
            const int wt_off0 = ur * WLD_E8 + 16 * ((2 * uj) ^ ((ur >> 1) & 3));
            q4_iq2cta_put_h0<WT>(wrow, uj, ur, uj, smem + OFF_GRID, smem,
                                 reinterpret_cast<float*>(smem + OFF_FSC), wt_off0);
            q4_iq2cta_put_h1<WT>(wrow, uj, smem + OFF_GRID, smem, wt_off0);
        }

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
                if ((s & 3) == 0 && (q4_fresh_tid() & 1) == 0) prefetch_sb((s >> 2) + 2);
            }
            const int cur_buf = s & 1, nxt_buf = cur_buf ^ 1;

            auto mma_half_abuf = [&](auto h_tag, auto ab_tag) {
                constexpr int H = decltype(h_tag)::value;
                constexpr int AB = decltype(ab_tag)::value;
                const int t_m = q4_fresh_tid(), lane_m = t_m & 31, warp_m = t_m >> 5;
                const int wf = warp_m & 1, nb0 = 16 * (warp_m >> 1);
                const int r_ab = 64 * AB + nb0;
                if (r_ab >= nrows) return;
                const bool on1 = (r_ab + 8) < nrows;
                const int g = lane_m >> 2, tig = lane_m & 3;
                const int lm = lane_m >> 3, l8 = lane_m & 7, swiz_l8 = l8 >> 1;
                const int a_off = ((64 * wf + 8 * (lm & 1) + l8) * WLD_E8 + 16 * ((lm >> 1) ^ swiz_l8)) ^ (H ? 32 : 0);
                const int b_off = ((nb0 + 8 * (lm >> 1) + l8) * AB_E8 + 16 * ((lm & 1) ^ swiz_l8)) ^ (H ? 32 : 0);
                uint32_t bq[4];
                ldsm4(bq, smem + OFF_AQ + cur_buf * ACT_STAGE + AB * ACT_HALF + b_off);
                const float* Fsc = reinterpret_cast<const float*>(smem + OFF_FSC) + cur_buf * FSC_FLOATS;
                const float2* Mbuf2 = reinterpret_cast<const float2*>(reinterpret_cast<const float*>(smem + OFF_AM) + cur_buf * TR);
                const float2 dx0 = Mbuf2[(r_ab >> 1) + tig];
                const float2 dx1 = on1 ? Mbuf2[((r_ab + 8) >> 1) + tig] : make_float2(0.0f, 0.0f);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int ra = 64 * wf + 16 * i + g;
                    const int rb = ra + 8;
                    uint32_t a[4];
                    ldsm4(a, smem + cur_buf * WT_BYTES + a_off + 16 * i * WLD_E8);
                    if constexpr (!IS_PER16) {
                        const float fa = Fsc[ra * 2 + H];
                        const float fb_s = Fsc[rb * 2 + H];
                        int d[4];
                        mma32(d, a, bq[0], bq[1]);
                        acc[i][2 * AB][0] = fmaf(fa * dx0.x, dotf(d[0]), acc[i][2 * AB][0]);
                        acc[i][2 * AB][1] = fmaf(fa * dx0.y, dotf(d[1]), acc[i][2 * AB][1]);
                        acc[i][2 * AB][2] = fmaf(fb_s * dx0.x, dotf(d[2]), acc[i][2 * AB][2]);
                        acc[i][2 * AB][3] = fmaf(fb_s * dx0.y, dotf(d[3]), acc[i][2 * AB][3]);
                        if (on1) {
                            mma32(d, a, bq[2], bq[3]);
                            acc[i][2 * AB + 1][0] = fmaf(fa * dx1.x, dotf(d[0]), acc[i][2 * AB + 1][0]);
                            acc[i][2 * AB + 1][1] = fmaf(fa * dx1.y, dotf(d[1]), acc[i][2 * AB + 1][1]);
                            acc[i][2 * AB + 1][2] = fmaf(fb_s * dx1.x, dotf(d[2]), acc[i][2 * AB + 1][2]);
                            acc[i][2 * AB + 1][3] = fmaf(fb_s * dx1.y, dotf(d[3]), acc[i][2 * AB + 1][3]);
                        }
                    } else {
                        {
                            const float sa0 = Fsc[ra * 4 + 2 * H];
                            const float sb0 = Fsc[rb * 4 + 2 * H];
                            int d[4];
                            mma16(d, a[0], a[1], bq[0]);
                            acc[i][2 * AB][0] = fmaf(sa0 * dx0.x, dotf(d[0]), acc[i][2 * AB][0]);
                            acc[i][2 * AB][1] = fmaf(sa0 * dx0.y, dotf(d[1]), acc[i][2 * AB][1]);
                            acc[i][2 * AB][2] = fmaf(sb0 * dx0.x, dotf(d[2]), acc[i][2 * AB][2]);
                            acc[i][2 * AB][3] = fmaf(sb0 * dx0.y, dotf(d[3]), acc[i][2 * AB][3]);
                            if (on1) {
                                mma16(d, a[0], a[1], bq[2]);
                                acc[i][2 * AB + 1][0] = fmaf(sa0 * dx1.x, dotf(d[0]), acc[i][2 * AB + 1][0]);
                                acc[i][2 * AB + 1][1] = fmaf(sa0 * dx1.y, dotf(d[1]), acc[i][2 * AB + 1][1]);
                                acc[i][2 * AB + 1][2] = fmaf(sb0 * dx1.x, dotf(d[2]), acc[i][2 * AB + 1][2]);
                                acc[i][2 * AB + 1][3] = fmaf(sb0 * dx1.y, dotf(d[3]), acc[i][2 * AB + 1][3]);
                            }
                        }
                        {
                            const float sa1 = Fsc[ra * 4 + 2 * H + 1];
                            const float sb1 = Fsc[rb * 4 + 2 * H + 1];
                            int d[4];
                            mma16(d, a[2], a[3], bq[1]);
                            acc[i][2 * AB][0] = fmaf(sa1 * dx0.x, dotf(d[0]), acc[i][2 * AB][0]);
                            acc[i][2 * AB][1] = fmaf(sa1 * dx0.y, dotf(d[1]), acc[i][2 * AB][1]);
                            acc[i][2 * AB][2] = fmaf(sb1 * dx0.x, dotf(d[2]), acc[i][2 * AB][2]);
                            acc[i][2 * AB][3] = fmaf(sb1 * dx0.y, dotf(d[3]), acc[i][2 * AB][3]);
                            if (on1) {
                                mma16(d, a[2], a[3], bq[3]);
                                acc[i][2 * AB + 1][0] = fmaf(sa1 * dx1.x, dotf(d[0]), acc[i][2 * AB + 1][0]);
                                acc[i][2 * AB + 1][1] = fmaf(sa1 * dx1.y, dotf(d[1]), acc[i][2 * AB + 1][1]);
                                acc[i][2 * AB + 1][2] = fmaf(sb1 * dx1.x, dotf(d[2]), acc[i][2 * AB + 1][2]);
                                acc[i][2 * AB + 1][3] = fmaf(sb1 * dx1.y, dotf(d[3]), acc[i][2 * AB + 1][3]);
                            }
                        }
                    }
                }
            };

            mma_half_abuf(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
            if (nrows > 64) mma_half_abuf(std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{});
            if (s + 1 < NS) {
                const int sn = s + 1;
                const int t_w = q4_fresh_tid();
                const int ur = t_w >> 1, uj = t_w & 1;
                const int wt_off0 = ur * WLD_E8 + 16 * ((2 * uj) ^ ((ur >> 1) & 3));
                q4_iq2cta_put_h0<WT>(wrow + (size_t) (sn >> 2) * BS, 2 * (sn & 3) + uj, ur, uj, smem + OFF_GRID,
                                     smem + nxt_buf * WT_BYTES,
                                     reinterpret_cast<float*>(smem + OFF_FSC) + nxt_buf * FSC_FLOATS, wt_off0);
            }
            mma_half_abuf(std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{});
            if (nrows > 64) mma_half_abuf(std::integral_constant<int, 1>{}, std::integral_constant<int, 1>{});
            if (s + 1 < NS) {
                const int sn = s + 1;
                const int t_w = q4_fresh_tid();
                const int ur = t_w >> 1, uj = t_w & 1;
                const int wt_off0 = ur * WLD_E8 + 16 * ((2 * uj) ^ ((ur >> 1) & 3));
                q4_iq2cta_put_h1<WT>(wrow + (size_t) (sn >> 2) * BS, 2 * (sn & 3) + uj, smem + OFF_GRID,
                                     smem + nxt_buf * WT_BYTES, wt_off0);
            }
        }

        __syncthreads();
        const int ep_fb = work % NFB;
        const int ep_tid = q4_fresh_tid(), ep_lane = ep_tid & 31, ep_warp = ep_tid >> 5;
        if constexpr (GU) {
            // Bank-conflict-free ep_h[128][68] (34,816 B <= OFF_GRID, 0-way conflict on write & LDS.128 read).
            float (*ep_h)[68] = reinterpret_cast<float (*)[68]>(smem);
            const int ep_wf = ep_warp & 1, ep_nb0 = 16 * (ep_warp >> 1);
            if (ep_nb0 < nrows) {
                const int ep_g = ep_lane >> 2, ep_tig = ep_lane & 3;
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const int rbase_n = 64 * (n >> 1) + ep_nb0 + 8 * (n & 1);
                    if (rbase_n >= nrows) continue;
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const int r = rbase_n + 2 * ep_tig + c;
                        if (r < nrows) {
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                const float gv = acc[i][n][c];
                                const float uv = acc[i][n][2 + c];
                                const float hv = gv * __frcp_rn(1.0f + __expf(-gv)) * uv;
                                ep_h[r][32 * ep_wf + 8 * i + ep_g] = isfinite(hv) ? hv : 0.0f;
                            }
                        }
                    }
                }
            }
            __syncthreads();
            constexpr int H_NS = D_ROWS_K / 64;
            const int sr_e = ep_lane >> 3, sl = ep_lane & 7;
            const int nrows_pad = (nrows + 31) & ~31;
            for (int r_base = ep_warp * 4; r_base < nrows_pad; r_base += 32) {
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
                    uint8_t* hq = out + (size_t) (row0 + r) * (size_t) D_ROWS_K + (size_t) ep_fb * 64u;
                    *reinterpret_cast<uint32_t*>(hq + 4 * sl) = q8_pack4(v0.x, v0.y, v0.z, v0.w);
                    *reinterpret_cast<uint32_t*>(hq + 32 + 4 * sl) = q8_pack4(v1.x, v1.y, v1.z, v1.w);
                    if (sl == 0) out_sc[(size_t) (row0 + r) * (size_t) H_NS + ep_fb] = isfinite(am) ? __fdiv_rn(am, 127.0f) : 0.0f;
                }
            }
        } else {
            if (16 * (ep_warp >> 1) < nrows) down_epilogue_coalesced_split64<WW>(smem, dm, acc, row0, nrows, ep_fb * WR);
        }
    }
#else
    (void) b; (void) geo; (void) tb; (void) act_u8; (void) act_sc; (void) src; (void) out; (void) out_sc; (void) dm;
#endif
}
#endif
#endif

// STRATA_QWEN4_DECODE_MOE_FUSED_IQ=1 (opt-in under STRATA_Q4_OPT, default 0):
// Register-level signed-IQ LUT dequant + indirect-indexed small-M grouped GEMM for small-M (m_e <= 32, T < 256)
// batched/MTP decode and short-prompt prefill. Eliminates global FP16 weight dequant (dequant_gu/dequant_flat),
// cuBLAS cutlass_80_wmma per-expert launches, and weight SMEM round-trips:
// - Weights stay 100% in registers from SMEM codebook LUT -> exact FP32 FMA accumulation -> exact FP32 SwiGLU.
// - Activations live in bank-conflict-free SMEM (BM = 16 rows/chunk, double-buffered cp.async on GU, single-load
//   all K = D_ROWS_K on Down); handles arbitrary nrows up to kTileRows (64) via outer BM-chunk loop with L1 reuse.
// - __launch_bounds__(256, 2) guarantees 0 spills across all 5 signed IQ formats on sm_86/sm_89.
__host__ __device__ constexpr size_t q4_f16a_smallm_smem_bytes(int t) {
    // Max of BM=8 rows (8 x max(512, D_ROWS_K) half) and M==1 exact (kActCols act + 8 warps x 512 weight half) + codebook.
    constexpr size_t kActCols = 512 > D_ROWS_K ? 512 : D_ROWS_K;
    constexpr size_t kDataHalfs = (8 * kActCols) > (kActCols + 8 * 512) ? (8 * kActCols) : (kActCols + 8 * 512);
    return kDataHalfs * sizeof(uint16_t) + (size_t) grid_bytes(t);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// Decode 4 signed int8 weights, scale by sc, and round to exact FP16 (0-ULP identical to iq_dequant_f16 / native_f16a_kernel),
// returning FP32 values for FMA accumulation without intermediate FP32-vs-FP16 weight drift across MoE layers.
__device__ __forceinline__ void q4_i8x4_f16_f32x4(uint32_t q, float sc,
                                                  float& f0, float& f1, float& f2, float& f3) {
    const uint32_t u = q ^ 0x80808080u;
    constexpr float kBias = 8388736.0f;  // 2^23 + 128: exact int8 -> float via PRMT + FADD
    const float t0 = (__uint_as_float(__byte_perm(u, 0x4B000000u, 0x7650u)) - kBias) * sc;
    const float t1 = (__uint_as_float(__byte_perm(u, 0x4B000000u, 0x7651u)) - kBias) * sc;
    const float t2 = (__uint_as_float(__byte_perm(u, 0x4B000000u, 0x7652u)) - kBias) * sc;
    const float t3 = (__uint_as_float(__byte_perm(u, 0x4B000000u, 0x7653u)) - kBias) * sc;
    const float2 p01 = __half22float2(__floats2half2_rn(t0, t1));
    const float2 p23 = __half22float2(__floats2half2_rn(t2, t3));
    f0 = p01.x;
    f1 = p01.y;
    f2 = p23.x;
    f3 = p23.y;
}

template <int WT>
__device__ __forceinline__ void q4_smallm_decode_8(const uint8_t* __restrict__ bp, int lane,
                                                   const uint8_t* __restrict__ sgrid,
                                                   float (&wf)[8]) {
    const int ib = lane >> 2;
    const int sub8 = lane & 3;
    const float d = half_at(ld16(bp));
    uint32_t q0 = 0, q1 = 0;
    float sc = 0.0f;
    if constexpr (WT == T_IQ3_XXS) {
        const uint32_t qs16 = ld16(bp + 2 + 2 * lane);
        const uint32_t aux = ld32(bp + 66 + 4 * ib);
        const uint32_t* g = (const uint32_t*) sgrid;
        signed8(g[qs16 & 255u], g[qs16 >> 8], unpack_ksigns(aux >> (7 * sub8)), q0, q1);
        sc = d * (float) (2 * (aux >> 28) + 1) * 0.25f;
    } else if constexpr (WT == T_IQ3_S) {
        const uint32_t qs16 = ld16(bp + 2 + 2 * lane);
        const uint32_t qh = (uint32_t) bp[66 + ib];
        const uint32_t sg = (uint32_t) bp[74 + lane];
        const uint32_t sc4 = ((uint32_t) bp[106 + (ib >> 1)] >> (4 * (ib & 1))) & 15u;
        const uint32_t* g = (const uint32_t*) sgrid;
        const uint32_t i0 = (qs16 & 255u) | ((qh << (8 - 2 * sub8)) & 256u);
        const uint32_t i1 = (qs16 >> 8) | ((qh << (7 - 2 * sub8)) & 256u);
        signed8(g[i0], g[i1], sg * 0x01010101u, q0, q1);
        sc = d * (float) (1 + 2 * sc4);
    } else if constexpr (WT == T_IQ2_XXS) {
        const uint32_t idx = (uint32_t) bp[2 + 8 * ib + sub8];
        const uint32_t aux = ld32(bp + 6 + 8 * ib);
        const uint2 e = ((const uint2*) sgrid)[idx];
        signed8(e.x, e.y, unpack_ksigns(aux >> (7 * sub8)), q0, q1);
        sc = d * (float) ((aux >> 27) | 1u) * 0.125f;
    } else if constexpr (WT == T_IQ2_XS) {
        const uint32_t c = ld16(bp + 2 + 2 * lane);
        const uint32_t sc_b = (uint32_t) bp[66 + ib];
        const uint2 e = ((const uint2*) sgrid)[c & 511u];
        signed8(e.x, e.y, unpack_ksigns(c >> 9), q0, q1);
        const uint32_t sc4 = (sub8 >= 2) ? ((sc_b >> 4) & 15u) : (sc_b & 15u);
        sc = d * (float) (2 * sc4 + 1) * 0.125f;
    } else {
        static_assert(WT == T_IQ2_S, "signed IQ small-M formats");
        const uint32_t qs8 = (uint32_t) bp[2 + lane];
        const uint32_t sg8 = (uint32_t) bp[34 + lane];
        const uint32_t qh = (uint32_t) bp[66 + ib];
        const uint32_t sc_b = (uint32_t) bp[74 + ib];
        const uint2 e = ((const uint2*) sgrid)[qs8 | ((qh << (8 - 2 * sub8)) & 0x300u)];
        signed8(e.x, e.y, sg8 * 0x01010101u, q0, q1);
        const uint32_t sc4 = (sub8 >= 2) ? ((sc_b >> 4) & 15u) : (sc_b & 15u);
        sc = d * (float) (2 * sc4 + 1) * 0.125f;
    }
    q4_i8x4_f16_f32x4(q0, sc, wf[0], wf[1], wf[2], wf[3]);
    q4_i8x4_f16_f32x4(q1, sc, wf[4], wf[5], wf[6], wf[7]);
}

__device__ __forceinline__ void q4_smallm_dot8_pair(const float (&w0)[8],
                                                    const float (&w1)[8],
                                                    const uint16_t* __restrict__ xp,
                                                    float& a0, float& a1) {
    const uint4 xv = *(const uint4*) xp;
    float2 xf = __half22float2(*reinterpret_cast<const __half2*>(&xv.x));
    a0 = fmaf(w0[0], xf.x, a0); a1 = fmaf(w1[0], xf.x, a1);
    a0 = fmaf(w0[1], xf.y, a0); a1 = fmaf(w1[1], xf.y, a1);
    xf = __half22float2(*reinterpret_cast<const __half2*>(&xv.y));
    a0 = fmaf(w0[2], xf.x, a0); a1 = fmaf(w1[2], xf.x, a1);
    a0 = fmaf(w0[3], xf.y, a0); a1 = fmaf(w1[3], xf.y, a1);
    xf = __half22float2(*reinterpret_cast<const __half2*>(&xv.z));
    a0 = fmaf(w0[4], xf.x, a0); a1 = fmaf(w1[4], xf.x, a1);
    a0 = fmaf(w0[5], xf.y, a0); a1 = fmaf(w1[5], xf.y, a1);
    xf = __half22float2(*reinterpret_cast<const __half2*>(&xv.w));
    a0 = fmaf(w0[6], xf.x, a0); a1 = fmaf(w1[6], xf.x, a1);
    a0 = fmaf(w0[7], xf.y, a0); a1 = fmaf(w1[7], xf.y, a1);
}

__device__ __forceinline__ uint4 q4_i8x8_to_h8(uint32_t q0, uint32_t q1, float sc) {
    constexpr float kBias = 8388736.0f;
    const uint32_t u0 = q0 ^ 0x80808080u;
    const uint32_t u1 = q1 ^ 0x80808080u;
    const __half2 h0 = __floats2half2_rn(
        (__uint_as_float(__byte_perm(u0, 0x4B000000u, 0x7650u)) - kBias) * sc,
        (__uint_as_float(__byte_perm(u0, 0x4B000000u, 0x7651u)) - kBias) * sc);
    const __half2 h1 = __floats2half2_rn(
        (__uint_as_float(__byte_perm(u0, 0x4B000000u, 0x7652u)) - kBias) * sc,
        (__uint_as_float(__byte_perm(u0, 0x4B000000u, 0x7653u)) - kBias) * sc);
    const __half2 h2 = __floats2half2_rn(
        (__uint_as_float(__byte_perm(u1, 0x4B000000u, 0x7650u)) - kBias) * sc,
        (__uint_as_float(__byte_perm(u1, 0x4B000000u, 0x7651u)) - kBias) * sc);
    const __half2 h3 = __floats2half2_rn(
        (__uint_as_float(__byte_perm(u1, 0x4B000000u, 0x7652u)) - kBias) * sc,
        (__uint_as_float(__byte_perm(u1, 0x4B000000u, 0x7653u)) - kBias) * sc);
    return make_uint4(*reinterpret_cast<const uint32_t*>(&h0),
                      *reinterpret_cast<const uint32_t*>(&h1),
                      *reinterpret_cast<const uint32_t*>(&h2),
                      *reinterpret_cast<const uint32_t*>(&h3));
}

template <int WT>
__device__ __forceinline__ uint4 q4_smallm_decode_8_h8(const uint8_t* __restrict__ bp, int lane,
                                                       const uint8_t* __restrict__ sgrid) {
    const int ib = lane >> 2;
    const int sub8 = lane & 3;
    const float d = half_at(ld16(bp));
    uint32_t q0 = 0, q1 = 0;
    float sc = 0.0f;
    if constexpr (WT == T_IQ3_XXS) {
        const uint32_t qs16 = ld16(bp + 2 + 2 * lane);
        const uint32_t aux = ld32(bp + 66 + 4 * ib);
        const uint32_t* g = (const uint32_t*) sgrid;
        signed8(g[qs16 & 255u], g[qs16 >> 8], unpack_ksigns(aux >> (7 * sub8)), q0, q1);
        sc = d * (float) (2 * (aux >> 28) + 1) * 0.25f;
    } else if constexpr (WT == T_IQ3_S) {
        const uint32_t qs16 = ld16(bp + 2 + 2 * lane);
        const uint32_t qh = (uint32_t) bp[66 + ib];
        const uint32_t sg = (uint32_t) bp[74 + lane];
        const uint32_t sc4 = ((uint32_t) bp[106 + (ib >> 1)] >> (4 * (ib & 1))) & 15u;
        const uint32_t* g = (const uint32_t*) sgrid;
        const uint32_t i0 = (qs16 & 255u) | ((qh << (8 - 2 * sub8)) & 256u);
        const uint32_t i1 = (qs16 >> 8) | ((qh << (7 - 2 * sub8)) & 256u);
        signed8(g[i0], g[i1], sg * 0x01010101u, q0, q1);
        sc = d * (float) (1 + 2 * sc4);
    } else if constexpr (WT == T_IQ2_XXS) {
        const uint32_t idx = (uint32_t) bp[2 + 8 * ib + sub8];
        const uint32_t aux = ld32(bp + 6 + 8 * ib);
        const uint2 e = ((const uint2*) sgrid)[idx];
        signed8(e.x, e.y, unpack_ksigns(aux >> (7 * sub8)), q0, q1);
        sc = d * (float) ((aux >> 27) | 1u) * 0.125f;
    } else if constexpr (WT == T_IQ2_XS) {
        const uint32_t c = ld16(bp + 2 + 2 * lane);
        const uint32_t sc_b = (uint32_t) bp[66 + ib];
        const uint2 e = ((const uint2*) sgrid)[c & 511u];
        signed8(e.x, e.y, unpack_ksigns(c >> 9), q0, q1);
        const uint32_t sc4 = (sub8 >= 2) ? ((sc_b >> 4) & 15u) : (sc_b & 15u);
        sc = d * (float) (2 * sc4 + 1) * 0.125f;
    } else {
        static_assert(WT == T_IQ2_S, "signed IQ small-M formats");
        const uint32_t qs8 = (uint32_t) bp[2 + lane];
        const uint32_t sg8 = (uint32_t) bp[34 + lane];
        const uint32_t qh = (uint32_t) bp[66 + ib];
        const uint32_t sc_b = (uint32_t) bp[74 + ib];
        const uint2 e = ((const uint2*) sgrid)[qs8 | ((qh << (8 - 2 * sub8)) & 0x300u)];
        signed8(e.x, e.y, sg8 * 0x01010101u, q0, q1);
        const uint32_t sc4 = (sub8 >= 2) ? ((sc_b >> 4) & 15u) : (sc_b & 15u);
        sc = d * (float) (2 * sc4 + 1) * 0.125f;
    }
    return q4_i8x8_to_h8(q0, q1, sc);
}

__device__ __forceinline__ float q4_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}
#endif

template <int WT, bool GU>
__global__ void __launch_bounds__(256, 2)
native_f16a_smallm_kernel(const WideBatch b, const NativeGeom geo, const Tables tb,
                          const uint16_t* __restrict__ act, const int32_t* __restrict__ src,
                          uint16_t* __restrict__ out, float* __restrict__ dm, int m_filter = 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (!kKqDownGeo) {
        (void) b; (void) geo; (void) tb; (void) act; (void) src; (void) out; (void) dm; (void) m_filter;
        return;
    } else {
        constexpr int NT = 256, NW = 8, BM = 8;
        // GU: 2 features (gate+up pair x 2 = 4 rows) per warp -> 16 features/CTA (NFB = 32 for FF=512).
        // Down: 4 rows per warp -> 32 rows/CTA (NFB = 64 for N=2048).
        constexpr int NFB = GU ? (D_ROWS_K / (2 * NW)) : (D_ROWS_N / (4 * NW));
        constexpr int NSB = (GU ? GU_ROWS_K : D_ROWS_K) / 256;
        constexpr int BS = block_bytes(WT);
        constexpr size_t kActCols = 512 > D_ROWS_K ? 512 : D_ROWS_K;
        constexpr size_t kDataHalfs = (BM * kActCols) > (kActCols + NW * 512) ? (BM * kActCols) : (kActCols + NW * 512);
        constexpr size_t kActBytes = kDataHalfs * sizeof(uint16_t);

        const int t0 = tb.ts[b.e0], nwork = (tb.ts[b.e1] - t0) * NFB;
        if ((int) blockIdx.x >= nwork) return;

        extern __shared__ __align__(16) uint8_t smem[];
        uint16_t* act_sm = reinterpret_cast<uint16_t*>(smem);
        uint8_t* sgrid_sm = smem + kActBytes;

        const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
        if constexpr (grid_bytes(WT) > 0) {
            const uint32_t* gs = (const uint32_t*) grid_src<WT>();
            for (int i = tid; i < grid_bytes(WT) / 4; i += NT) ((uint32_t*) sgrid_sm)[i] = gs[i];
            __syncthreads();
        }

        bool need_sync = false;
        for (int w = (int) blockIdx.x; w < nwork; w += (int) gridDim.x) {
            const int2 tl = tb.tiles[t0 + w / NFB];
            const int fb = w % NFB, e = tl.x, row0 = tl.y;
            if (m_filter == 1) {
                const int m_exp = tb.off[e + 1] - tb.off[e];
                if (m_exp != 1) continue;
                // 0-ULP bit-exact M==1 GEMV matching cuBLAS sm_89 CUBLAS_COMPUTE_32F:
                // - GU (N=1024, K=2048): 16-lane strided (k = lk + 16*j), 4-step half-warp tree reduce (s=8,4,2,1).
                //   Lanes 0..15 accumulate gate, lanes 16..31 accumulate up in parallel (100% warp utilization).
                // - Down (N=2048, K=512): 32-lane contiguous (k = 16*lane + 0..15), 5-step warp tree reduce (s=16..1).
                const uint8_t* blob = b.blob[e - b.e0];
                uint16_t* w_sm = act_sm + kActCols + (size_t) warp * 512;
                if constexpr (GU) {
                    const int f0 = fb * (2 * NW) + 2 * warp;
                    const uint8_t* wg0 = blob + (size_t) f0 * geo.gu_row;
                    const uint8_t* wg1 = wg0 + geo.gu_row;
                    const uint8_t* wu0 = wg0 + geo.up_off;
                    const uint8_t* wu1 = wg1 + geo.up_off;
                    if (lane == 0) { pf_l2(wg0); pf_l2(wu0); pf_l2(wg1); pf_l2(wu1); }
                    const uint16_t* pA = (warp == 0) ? (act + (size_t) src[row0] * GU_ROWS_K + 8 * lane) : nullptr;
                    if (need_sync) __syncthreads();
                    need_sync = true;
                    if (pA != nullptr) cp16(act_sm + 8 * lane, pA);
                    cp_commit();
                    const int lk = lane & 15;
                    const int is_up = lane >> 4;
                    float v0 = 0.0f, v1 = 0.0f;
                    for (int sb = 0; sb < NSB; ++sb) {
                        cp_wait<0>();
                        __syncthreads();
                        if (sb + 1 < NSB) {
                            if (pA != nullptr) cp16(act_sm + (size_t) ((sb + 1) & 1) * 256 + 8 * lane, pA + (sb + 1) * 256);
                            cp_commit();
                        }
                        if (lane == 0 && sb + 2 < NSB) {
                            const size_t pf_off = (size_t) (sb + 2) * BS;
                            pf_l2(wg0 + pf_off); pf_l2(wu0 + pf_off); pf_l2(wg1 + pf_off); pf_l2(wu1 + pf_off);
                        }
                        const size_t sb_off = (size_t) sb * BS;
                        const uint16_t* a_sb = act_sm + (size_t) (sb & 1) * 256;
                        const uint16_t* wp = w_sm + (size_t) is_up * 256;
                        *(uint4*) (w_sm + 8 * lane) = q4_smallm_decode_8_h8<WT>(wg0 + sb_off, lane, sgrid_sm);
                        *(uint4*) (w_sm + 256 + 8 * lane) = q4_smallm_decode_8_h8<WT>(wu0 + sb_off, lane, sgrid_sm);
                        __syncwarp();
#pragma unroll
                        for (int j = 0; j < 16; ++j) {
                            const int idx = j * 16 + lk;
                            v0 = fmaf(__half2float(__ushort_as_half(wp[idx])),
                                      __half2float(__ushort_as_half(a_sb[idx])), v0);
                        }
                        __syncwarp();
                        *(uint4*) (w_sm + 8 * lane) = q4_smallm_decode_8_h8<WT>(wg1 + sb_off, lane, sgrid_sm);
                        *(uint4*) (w_sm + 256 + 8 * lane) = q4_smallm_decode_8_h8<WT>(wu1 + sb_off, lane, sgrid_sm);
                        __syncwarp();
#pragma unroll
                        for (int j = 0; j < 16; ++j) {
                            const int idx = j * 16 + lk;
                            v1 = fmaf(__half2float(__ushort_as_half(wp[idx])),
                                      __half2float(__ushort_as_half(a_sb[idx])), v1);
                        }
                        __syncwarp();
                    }
#pragma unroll
                    for (int off = 8; off > 0; off >>= 1) {
                        v0 += __shfl_down_sync(0xffffffffu, v0, off, 16);
                        v1 += __shfl_down_sync(0xffffffffu, v1, off, 16);
                    }
                    const float up0 = __shfl_sync(0xffffffffu, v0, 16);
                    const float up1 = __shfl_sync(0xffffffffu, v1, 16);
                    if (lane == 0) {
                        const float hv0 = __fdiv_rn(v0, 1.0f + __expf(-v0)) * up0;
                        const float hv1 = __fdiv_rn(v1, 1.0f + __expf(-v1)) * up1;
                        const __half2 h2 = __floats2half2_rn(
                            isfinite(hv0) ? fminf(fmaxf(hv0, -65504.0f), 65504.0f) : 0.0f,
                            isfinite(hv1) ? fminf(fmaxf(hv1, -65504.0f), 65504.0f) : 0.0f);
                        *(uint32_t*) (out + (size_t) row0 * D_ROWS_K + f0) = *reinterpret_cast<const uint32_t*>(&h2);
                    }
                } else {
                    const int r0_out = fb * (4 * NW) + 4 * warp;
                    const uint8_t* wd0 = blob + geo.down_off + (size_t) r0_out * geo.d_row;
                    const uint8_t* wd1 = wd0 + geo.d_row;
                    const uint8_t* wd2 = wd1 + geo.d_row;
                    const uint8_t* wd3 = wd2 + geo.d_row;
                    if (lane == 0) { pf_l2(wd0); pf_l2(wd1); pf_l2(wd2); pf_l2(wd3); }
                    if (need_sync) __syncthreads();
                    need_sync = true;
                    if (warp == 0) {
                        const uint16_t* pA = act + (size_t) row0 * D_ROWS_K + 8 * lane;
#pragma unroll
                        for (int sb = 0; sb < NSB; ++sb)
                            cp16(act_sm + sb * 256 + 8 * lane, pA + sb * 256);
                    }
                    cp_commit();
                    cp_wait<0>();
                    __syncthreads();
                    auto acc_u4 = [](float& acc, const uint4& wv, const uint4& av) {
                        const float2 wf0 = __half22float2(*reinterpret_cast<const __half2*>(&wv.x));
                        const float2 af0 = __half22float2(*reinterpret_cast<const __half2*>(&av.x));
                        acc = fmaf(wf0.x, af0.x, acc); acc = fmaf(wf0.y, af0.y, acc);
                        const float2 wf1 = __half22float2(*reinterpret_cast<const __half2*>(&wv.y));
                        const float2 af1 = __half22float2(*reinterpret_cast<const __half2*>(&av.y));
                        acc = fmaf(wf1.x, af1.x, acc); acc = fmaf(wf1.y, af1.y, acc);
                        const float2 wf2 = __half22float2(*reinterpret_cast<const __half2*>(&wv.z));
                        const float2 af2 = __half22float2(*reinterpret_cast<const __half2*>(&av.z));
                        acc = fmaf(wf2.x, af2.x, acc); acc = fmaf(wf2.y, af2.y, acc);
                        const float2 wf3 = __half22float2(*reinterpret_cast<const __half2*>(&wv.w));
                        const float2 af3 = __half22float2(*reinterpret_cast<const __half2*>(&av.w));
                        acc = fmaf(wf3.x, af3.x, acc); acc = fmaf(wf3.y, af3.y, acc);
                    };
                    float r0, r1, r2, r3;
                    if constexpr (NSB == 2) {
                        const uint4 a0v = *(const uint4*) (act_sm + 16 * lane);
                        const uint4 a1v = *(const uint4*) (act_sm + 16 * lane + 8);
                        auto dot_row_exact = [&](const uint8_t* wd) -> float {
                            *(uint4*) (w_sm + 8 * lane) = q4_smallm_decode_8_h8<WT>(wd, lane, sgrid_sm);
                            *(uint4*) (w_sm + 256 + 8 * lane) = q4_smallm_decode_8_h8<WT>(wd + BS, lane, sgrid_sm);
                            __syncwarp();
                            const uint4 w0v = *(const uint4*) (w_sm + 16 * lane);
                            const uint4 w1v = *(const uint4*) (w_sm + 16 * lane + 8);
                            float acc = 0.0f;
                            acc_u4(acc, w0v, a0v);
                            acc_u4(acc, w1v, a1v);
                            const float res = q4_warp_sum(acc);
                            __syncwarp();
                            return res;
                        };
                        r0 = dot_row_exact(wd0);
                        r1 = dot_row_exact(wd1);
                        r2 = dot_row_exact(wd2);
                        r3 = dot_row_exact(wd3);
                    } else {
                        auto dot_row_nsb = [&](const uint8_t* wd) -> float {
                            float acc = 0.0f;
#pragma unroll
                            for (int sb = 0; sb < NSB; ++sb) {
                                const uint4 wv = q4_smallm_decode_8_h8<WT>(wd + (size_t) sb * BS, lane, sgrid_sm);
                                const uint4 av = *(const uint4*) (act_sm + (size_t) sb * 256 + 8 * lane);
                                acc_u4(acc, wv, av);
                            }
                            return q4_warp_sum(acc);
                        };
                        r0 = dot_row_nsb(wd0);
                        r1 = dot_row_nsb(wd1);
                        r2 = dot_row_nsb(wd2);
                        r3 = dot_row_nsb(wd3);
                    }
                    if (lane == 0) {
                        *(float4*) (dm + (size_t) row0 * D_ROWS_N + r0_out) = make_float4(r0, r1, r2, r3);
                    }
                }
                continue;
            }
            const int nrows = min(kTileRows, tb.off[e + 1] - row0);
            const uint8_t* blob = b.blob[e - b.e0];

            if constexpr (GU) {
                const int f0 = fb * (2 * NW) + 2 * warp;
                const uint8_t* wg0 = blob + (size_t) f0 * geo.gu_row;
                const uint8_t* wg1 = wg0 + geo.gu_row;
                const uint8_t* wu0 = wg0 + geo.up_off;
                const uint8_t* wu1 = wg1 + geo.up_off;
                if (lane == 0) {
                    pf_l2(wg0); pf_l2(wu0);
                    pf_l2(wg1); pf_l2(wu1);
                }
                for (int r_base = 0; r_base < nrows; r_base += BM) {
                    const int m_cnt = min(BM, nrows - r_base);
                    const uint16_t* pA = (warp < m_cnt) ? (act + (size_t) src[row0 + r_base + warp] * GU_ROWS_K + 8 * lane) : nullptr;

                    if (need_sync) __syncthreads();
                    need_sync = true;

                    auto load_stage = [&](int sb) {
                        if (pA != nullptr) cp16(act_sm + ((size_t) (sb & 1) * BM + warp) * 256 + 8 * lane, pA + sb * 256);
                    };

                    load_stage(0);
                    cp_commit();

                    float ag0[BM], au0[BM], ag1[BM], au1[BM];
#pragma unroll
                    for (int m = 0; m < BM; ++m) { ag0[m] = 0.0f; au0[m] = 0.0f; ag1[m] = 0.0f; au1[m] = 0.0f; }

                    for (int sb = 0; sb < NSB; ++sb) {
                        cp_wait<0>();
                        __syncthreads();
                        if (sb + 1 < NSB) {
                            load_stage(sb + 1);
                            cp_commit();
                        }
                        if (lane == 0 && sb + 2 < NSB) {
                            const size_t pf_off = (size_t) (sb + 2) * BS;
                            pf_l2(wg0 + pf_off); pf_l2(wu0 + pf_off);
                            pf_l2(wg1 + pf_off); pf_l2(wu1 + pf_off);
                        }
                        const uint16_t* st = act_sm + (size_t) (sb & 1) * BM * 256 + 8 * lane;
                        const size_t sb_off = (size_t) sb * BS;

                        float wa[8], wb[8];
                        q4_smallm_decode_8<WT>(wg0 + sb_off, lane, sgrid_sm, wa);
                        q4_smallm_decode_8<WT>(wu0 + sb_off, lane, sgrid_sm, wb);
#pragma unroll
                        for (int m = 0; m < BM; ++m) {
                            if (m >= m_cnt) break;
                            q4_smallm_dot8_pair(wa, wb, st + m * 256, ag0[m], au0[m]);
                        }

                        q4_smallm_decode_8<WT>(wg1 + sb_off, lane, sgrid_sm, wa);
                        q4_smallm_decode_8<WT>(wu1 + sb_off, lane, sgrid_sm, wb);
#pragma unroll
                        for (int m = 0; m < BM; ++m) {
                            if (m >= m_cnt) break;
                            q4_smallm_dot8_pair(wa, wb, st + m * 256, ag1[m], au1[m]);
                        }
                    }

#pragma unroll
                    for (int m = 0; m < BM; ++m) {
                        if (m >= m_cnt) break;
                        const float gt0 = q4_warp_sum(ag0[m]), up0 = q4_warp_sum(au0[m]);
                        const float gt1 = q4_warp_sum(ag1[m]), up1 = q4_warp_sum(au1[m]);
                        if (lane == 0) {
                            const float hv0 = __fdiv_rn(gt0, 1.0f + __expf(-gt0)) * up0;
                            const float hv1 = __fdiv_rn(gt1, 1.0f + __expf(-gt1)) * up1;
                            const __half2 h2 = __floats2half2_rn(
                                isfinite(hv0) ? fminf(fmaxf(hv0, -65504.0f), 65504.0f) : 0.0f,
                                isfinite(hv1) ? fminf(fmaxf(hv1, -65504.0f), 65504.0f) : 0.0f);
                            *(uint32_t*) (out + (size_t) (row0 + r_base + m) * D_ROWS_K + f0) = *reinterpret_cast<const uint32_t*>(&h2);
                        }
                    }
                }
            } else {
                const int r0_out = fb * (4 * NW) + 4 * warp;
                const uint8_t* wd0 = blob + geo.down_off + (size_t) r0_out * geo.d_row;
                const uint8_t* wd1 = wd0 + geo.d_row;
                const uint8_t* wd2 = wd1 + geo.d_row;
                const uint8_t* wd3 = wd2 + geo.d_row;
                if (lane == 0) {
                    pf_l2(wd0); pf_l2(wd1); pf_l2(wd2); pf_l2(wd3);
                }
                for (int r_base = 0; r_base < nrows; r_base += BM) {
                    const int m_cnt = min(BM, nrows - r_base);

                    if (need_sync) __syncthreads();
                    need_sync = true;

                    if (warp < m_cnt) {
                        const uint16_t* pA = act + (size_t) (row0 + r_base + warp) * D_ROWS_K + 8 * lane;
#pragma unroll
                        for (int sb = 0; sb < NSB; ++sb)
                            cp16(act_sm + warp * D_ROWS_K + sb * 256 + 8 * lane, pA + sb * 256);
                    }
                    cp_commit();
                    cp_wait<0>();
                    __syncthreads();

                    float a0[BM], a1[BM], a2[BM], a3[BM];
#pragma unroll
                    for (int m = 0; m < BM; ++m) { a0[m] = 0.0f; a1[m] = 0.0f; a2[m] = 0.0f; a3[m] = 0.0f; }

#pragma unroll 1
                    for (int sb = 0; sb < NSB; ++sb) {
                        const uint16_t* st = act_sm + sb * 256 + 8 * lane;
                        const size_t sb_off = (size_t) sb * BS;
                        float wa[8], wb[8];
                        q4_smallm_decode_8<WT>(wd0 + sb_off, lane, sgrid_sm, wa);
                        q4_smallm_decode_8<WT>(wd1 + sb_off, lane, sgrid_sm, wb);
#pragma unroll
                        for (int m = 0; m < BM; ++m) {
                            if (m >= m_cnt) break;
                            q4_smallm_dot8_pair(wa, wb, st + m * D_ROWS_K, a0[m], a1[m]);
                        }
                        q4_smallm_decode_8<WT>(wd2 + sb_off, lane, sgrid_sm, wa);
                        q4_smallm_decode_8<WT>(wd3 + sb_off, lane, sgrid_sm, wb);
#pragma unroll
                        for (int m = 0; m < BM; ++m) {
                            if (m >= m_cnt) break;
                            q4_smallm_dot8_pair(wa, wb, st + m * D_ROWS_K, a2[m], a3[m]);
                        }
                    }

#pragma unroll
                    for (int m = 0; m < BM; ++m) {
                        if (m >= m_cnt) break;
                        const float v0 = q4_warp_sum(a0[m]);
                        const float v1 = q4_warp_sum(a1[m]);
                        const float v2 = q4_warp_sum(a2[m]);
                        const float v3 = q4_warp_sum(a3[m]);
                        if (lane == 0) {
                            *(float4*) (dm + (size_t) (row0 + r_base + m) * D_ROWS_N + r0_out) = make_float4(v0, v1, v2, v3);
                        }
                    }
                }
            }
        }
    }
#else
    (void) b; (void) geo; (void) tb; (void) act; (void) src; (void) out; (void) dm;
#endif
}
#endif

#if !defined(__HIPCC__)
template <int WT, int WW>
__global__ void __launch_bounds__(THREADS, 1)
native_kernel_dm16(const Batch b, const NativeGeom geo, const Tables tb, const uint8_t* __restrict__ act,
                   const int32_t* __restrict__ src, uint8_t* __restrict__ out, float* __restrict__ dm) {
    [[maybe_unused]] constexpr bool GU = false;
    [[maybe_unused]] constexpr int NT = THREADS;
    [[maybe_unused]] constexpr bool F16 = false;
    [[maybe_unused]] constexpr bool DM16 = true;
#include "moe_fused_iq_body.inc"
}
#endif

#if !defined(__HIPCC__)
// STRATA_PF_FUSED_WS=1 (sm_80+, opt-in; the F16 products of native_kernel's F16 path, so the same rounding as
// STRATA_PF_FUSED_F16): warp-specialized.  16 warps at the defaults: warps 8-15 (the producers, STRATA_WS_PROD threads)
// decode the weights to F16 and copy the activations into a ring of WS_SLOTS stages; warps 0-7 (the consumers, WS_CONS
// threads, native_kernel's NT = 256 tiling: 128 weight rows x 64 routed rows) run the products.  Named barriers per
// slot (full: producers arrive, consumers wait; empty: the reverse) replace the block-wide barrier per stage, and the
// ring runs on across work items, so the decode of the next stages and of the next item overlaps the products and the
// epilogue.
#ifndef STRATA_WS_PROD
#define STRATA_WS_PROD 256
#endif
#ifndef STRATA_WS_SLOTS
#define STRATA_WS_SLOTS 2
#endif
// STRATA_WS_NB: n8 tiles a consumer warp (2: 8 consumer warps of 16 routed rows; 4: 4 warps of 32 rows, each weight
// fragment read from shared memory once for twice the products)
#ifndef STRATA_WS_NB
#define STRATA_WS_NB 2
#endif
constexpr int WS_NB = STRATA_WS_NB;
constexpr int WS_CONS = 32 * 2 * (64 / (8 * WS_NB)), WS_PROD = STRATA_WS_PROD, WS_THREADS = WS_CONS + WS_PROD, WS_SLOTS = STRATA_WS_SLOTS;
// STRATA_WS_KS: 64-value stages per ring slot (one handshake per slot: fewer barriers per product)
#ifndef STRATA_WS_KS
#define STRATA_WS_KS 2
#endif
constexpr int WS_KS = STRATA_WS_KS;
// STRATA_WS_HTAB (default 0, off; 1 or 2 on): IQ3_XXS / IQ3_S producers decode through one table of (codebook entry,
// 4 sign bits) -> the four signed values as F16 (32 / 64 KB of shared memory): one 8-byte load and two packed multiplies
// a quad instead of the codebook load, the sign masks, the int8 -> F16 conversion.  Exact small integers either way: the
// same bits.
#ifndef STRATA_WS_HTAB
#define STRATA_WS_HTAB 0
#endif
__host__ __device__ constexpr bool ws_htab(int t) { return STRATA_WS_HTAB && (t == T_IQ3_XXS || t == T_IQ3_S); }
__host__ __device__ constexpr size_t ws_htab_bytes(int t) {
    return !ws_htab(t) ? 0 : STRATA_WS_HTAB == 2 ? (size_t) (t == T_IQ3_S ? 512 : 256) * 8 + 16 * 8
                                                : (size_t) (t == T_IQ3_S ? 512 : 256) * 16 * 8;
}
__host__ __device__ constexpr size_t ws_smem_bytes(int t) {
    return (size_t) WS_SLOTS * WS_KS * (128 * WLDH + 64 * AB) + 2 * 64 * 4 + grid_bytes(t) + ws_htab_bytes(t);
}
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void nbar_sync(int id, int n) { asm volatile("bar.sync %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void nbar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;\n" ::"r"(id), "r"(n) : "memory"); }
#endif
template <int WT, bool GU>
__global__ void __launch_bounds__(WS_THREADS, 1)
native_ws_kernel(const WideBatch b, const NativeGeom geo, const Tables tb, const uint8_t* __restrict__ act,
                 const int32_t* __restrict__ src, uint8_t* __restrict__ out, float* __restrict__ dm) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int WS_UPT = 256 / WS_PROD;   // decode units (sub-blocks) a producer thread takes per stage
    constexpr int TR = 64, WR = 128, WW = 2;
    constexpr int NS = (GU ? GU_ROWS_K : D_ROWS_K) / 64;
    constexpr int NFB = (GU ? GU_ROWS_N : D_ROWS_N) / WR;
    constexpr int ACT_LD = NS * AB;
    constexpr int BS = block_bytes(WT);
    constexpr int WT_BYTES = WR * WLDH, ACT_STAGE = TR * AB;
    constexpr bool GU256 = GU && WT != T_Q2_0;
    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* wt = smem;                                         // [SLOTS][WR][WLDH] F16 weights
    uint8_t* stages = smem + WS_SLOTS * WS_KS * WT_BYTES;       // [SLOTS * KS][TR][AB] activations
    int* srow = (int*) (stages + WS_SLOTS * WS_KS * ACT_STAGE); // [2][TR] (producers only)
    static_assert(NS % WS_KS == 0, "whole slots");
    uint8_t* sgrid = (uint8_t*) (srow + 2 * TR);
    uint2* htab = (uint2*) (sgrid + grid_bytes(WT));            // ws_htab: [entry][4 sign bits] four F16
    const int tid = threadIdx.x;
    if constexpr (grid_bytes(WT) > 0) {
        const uint32_t* gs = (const uint32_t*) grid_src<WT>();
        for (int i = tid; i < grid_bytes(WT) / 4; i += WS_THREADS) ((uint32_t*) sgrid)[i] = gs[i];
    }
    if constexpr (ws_htab(WT) && STRATA_WS_HTAB == 2) {
        const uint32_t* gs = (const uint32_t*) grid_src<WT>();
        constexpr int NE = WT == T_IQ3_S ? 512 : 256;
        for (int i = tid; i < NE + 16; i += WS_THREADS) {
            if (i < NE) {   // the codebook entry's four values as F16 (exact small integers)
                const uint32_t gw = gs[i];
                const __half2 lo = __floats2half2_rn((float) (gw & 255), (float) ((gw >> 8) & 255)),
                              hi = __floats2half2_rn((float) ((gw >> 16) & 255), (float) (gw >> 24));
                htab[i] = make_uint2(*(const uint32_t*) &lo, *(const uint32_t*) &hi);
            } else {        // four sign bits as the F16 sign-bit masks of the two half2
                const uint32_t sg = (uint32_t) (i - NE);
                htab[i] = make_uint2(((sg & 1) << 15) | ((sg & 2) << 30), ((sg & 4) << 13) | ((sg & 8) << 28));
            }
        }
    } else if constexpr (ws_htab(WT)) {
        const uint32_t* gs = (const uint32_t*) grid_src<WT>();
        for (int i = tid; i < (int) (ws_htab_bytes(WT) / 8); i += WS_THREADS) {
            const uint32_t gw = gs[i >> 4], sg = (uint32_t) i & 15;
            __half h[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float v = (float) ((gw >> (8 * j)) & 255);
                h[j] = __float2half_rn((sg >> j) & 1 ? -v : v);
            }
            const __half2 lo = __halves2half2(h[0], h[1]), hi = __halves2half2(h[2], h[3]);
            htab[i] = make_uint2(*(const uint32_t*) &lo, *(const uint32_t*) &hi);
        }
    }
    __syncthreads();
    const int t0 = tb.ts[b.e0], nwork = (tb.ts[b.e1] - t0) * NFB;
    const int nmine = (int) blockIdx.x < nwork ? (nwork - 1 - (int) blockIdx.x) / (int) gridDim.x + 1 : 0;
    const int qtotal = nmine * NS;
    auto item = [&](int k, int& e, int& row0, int& nrows, int& fb) {
        const int w = (int) blockIdx.x + k * (int) gridDim.x;
        const int2 tl = tb.tiles[t0 + w / NFB];
        fb = w % NFB; e = tl.x; row0 = tl.y;
        nrows = min(TR, tb.off[e + 1] - row0);
    };
    if (tid >= WS_CONS) {
        // ---- producers: weight row ur (both 32-value sub-blocks of a stage), and a share of the activation copies
        const int p = tid - WS_CONS, ur = WS_UPT == 2 ? p : p >> 1, uj0 = WS_UPT == 2 ? 0 : p & 1;
        uint32_t kv[4] = {0, 0, 0, 0};
        if constexpr (WT == T_IQ4_XS || WT == T_IQ4_NL) {
#pragma unroll
            for (int k = 0; k < 16; ++k) kv[k >> 2] |= (uint32_t) (uint8_t) kvalues_iq4nl[k] << (8 * (k & 3));
        }
        int q = 0;
        for (int k = 0; k < nmine; ++k) {
            int e, row0, nrows, fb;
            item(k, e, row0, nrows, fb);
            const uint8_t* blob = b.blob[e - b.e0];
            const uint8_t* wrow = GU ? blob + ((ur & 8) ? geo.up_off : 0) +
                                           (size_t) (fb * (WR / 2) + 8 * (ur >> 4) + (ur & 7)) * geo.gu_row
                                     : blob + geo.down_off + (size_t) (fb * WR + ur) * geo.d_row;
            auto unit = [&](int s, int uj) -> const uint8_t* {
                if (GU256) return wrow + (s >> 2) * BS;
                return WT == T_IQ4_NL ? wrow + (2 * s + uj) * BS : wrow + s * BS;
            };
            auto sub = [&](int s, int uj) { return GU256 ? 2 * (s & 3) + uj : uj; };
            int* sr = srow + (k & 1) * TR;
            if (p < TR) sr[p] = p < nrows ? (GU ? src[row0 + p] : row0 + p) : -1;
            if (GU) {
                for (int sb = 0; sb < 2; ++sb) pf_l2(wrow + sb * BS + (uj0 ? BS - 1 : 0));
            } else {
                for (size_t o = 128 * (size_t) uj0; o < geo.d_row; o += 128 * (3 - WS_UPT)) pf_l2(wrow + o);
            }
            nbar_sync(1 + 2 * WS_SLOTS, WS_PROD);   // sr
            uint32_t raw[WS_UPT][5], pc[WS_UPT][NP];
            auto issue = [&](int s) {
#pragma unroll
                for (int u = 0; u < WS_UPT; ++u) { LdIssue l{pc[u], 0}; uint32_t w5[5]; load_unit_l<WT>(l, unit(s, uj0 + u), sub(s, uj0 + u), w5); }
            };
            auto take = [&](int s) {
#pragma unroll
                for (int u = 0; u < WS_UPT; ++u) { LdTake l{pc[u], 0}; load_unit_l<WT>(l, unit(s, uj0 + u), sub(s, uj0 + u), raw[u]); }
            };
#pragma unroll
            for (int u = 0; u < WS_UPT; ++u) load_unit<WT>(unit(0, uj0 + u), sub(0, uj0 + u), raw[u]);
            if (1 < NS) issue(1);
#pragma unroll WS_KS
            for (int s = 0; s < NS; ++s, ++q) {
                const int qs = q / WS_KS, slot = qs % WS_SLOTS, ks = q % WS_KS, buf = slot * WS_KS + ks;
                if (ks == 0 && qs >= WS_SLOTS) nbar_sync(1 + WS_SLOTS + slot, WS_THREADS);   // the consumers are done with the slot
                uint8_t* st = stages + buf * ACT_STAGE;
                for (int c = p; c < TR * 5; c += WS_PROD) {
                    const int r = c / 5, qq = c % 5;
                    if (r < nrows) cp16(st + r * AB + qq * 16, act + (size_t) sr[r] * ACT_LD + s * AB + qq * 16);
                }
                cp_commit();
                if (GU && (s & 3) == 0 && (s >> 2) + 2 < GU_ROWS_K / 256) pf_l2(wrow + ((s >> 2) + 2) * BS + (uj0 ? BS - 1 : 0));
#pragma unroll
                for (int u = 0; u < WS_UPT; ++u) {
                    if constexpr (ws_htab(WT)) {
                        const uint32_t* w = raw[u];
                        const float sf = WT == T_IQ3_XXS ? half_at(w[3]) * (float) (2 * (w[2] >> 28) + 1) * 0.25f
                                                         : half_at(w[3]) * (float) (1 + 2 * (w[3] >> 24));
                        const __half2 sc = __float2half2_rn(sf);
                        uint32_t lo[8], hi[8];
#pragma unroll
                        for (int l = 0; l < 4; ++l) {
                            uint32_t i0 = (w[l >> 1] >> (16 * (l & 1))) & 255, i1 = (w[l >> 1] >> (16 * (l & 1) + 8)) & 255, s8;
                            if constexpr (WT == T_IQ3_XXS) {
                                const uint32_t v = (w[2] >> (7 * l)) & 127;
                                s8 = v | ((__popc(v) & 1) << 7);
                            } else {
                                const uint32_t qh = (w[3] >> 16) & 255;
                                i0 |= (qh << (8 - 2 * l)) & 256;
                                i1 |= (qh << (7 - 2 * l)) & 256;
                                s8 = (w[2] >> (8 * l)) & 255;
                            }
                            uint2 e0, e1;
                            if constexpr (STRATA_WS_HTAB == 2) {
                                constexpr int NE = WT == T_IQ3_S ? 512 : 256;
                                const uint2 g0 = htab[i0], g1 = htab[i1], m0 = htab[NE + (s8 & 15)], m1 = htab[NE + (s8 >> 4)];
                                e0 = make_uint2(g0.x ^ m0.x, g0.y ^ m0.y);
                                e1 = make_uint2(g1.x ^ m1.x, g1.y ^ m1.y);
                            } else {
                                e0 = htab[i0 * 16 + (s8 & 15)];
                                e1 = htab[i1 * 16 + (s8 >> 4)];
                            }
                            const __half2 a0 = __hmul2(*(const __half2*) &e0.x, sc), b0 = __hmul2(*(const __half2*) &e0.y, sc),
                                          a1 = __hmul2(*(const __half2*) &e1.x, sc), b1 = __hmul2(*(const __half2*) &e1.y, sc);
                            lo[2 * l] = *(const uint32_t*) &a0; hi[2 * l] = *(const uint32_t*) &b0;
                            lo[2 * l + 1] = *(const uint32_t*) &a1; hi[2 * l + 1] = *(const uint32_t*) &b1;
                        }
                        uint4* d = (uint4*) (wt + buf * WT_BYTES + ur * WLDH + 64 * (uj0 + u));
#pragma unroll
                        for (int k = 0; k < 2; ++k) {
                            d[2 * k] = make_uint4(lo[4 * k], lo[4 * k + 1], lo[4 * k + 2], lo[4 * k + 3]);
                            d[2 * k + 1] = make_uint4(hi[4 * k], hi[4 * k + 1], hi[4 * k + 2], hi[4 * k + 3]);
                        }
                        continue;
                    }
                    uint32_t qv[8];
                    float s0, s1;
                    convert<WT>(raw[u], sgrid, kv, qv, s0, s1);
                    uint4* d = (uint4*) (wt + buf * WT_BYTES + ur * WLDH + 64 * (uj0 + u));
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const __half2 sc = __float2half2_rn(h ? s1 : s0);
                        uint32_t lo[4], hi[4];
#pragma unroll
                        for (int w = 0; w < 4; ++w) i8x4_h2(qv[4 * h + w], sc, lo[w], hi[w]);
                        d[2 * h] = make_uint4(lo[0], lo[1], lo[2], lo[3]);
                        d[2 * h + 1] = make_uint4(hi[0], hi[1], hi[2], hi[3]);
                    }
                }
                if (s + 1 < NS) {
                    take(s + 1);
                    if (s + 2 < NS) issue(s + 2);
                }
                if (ks == WS_KS - 1) {
                    cp_wait<0>();
                    nbar_arrive(1 + slot, WS_THREADS);   // the slot is full
                }
            }
        }
        return;
    }
    // ---- consumers: WS_NB n8 tiles (8 WS_NB routed rows) by 64 weight rows a warp, F16 products
    constexpr int NB = WS_NB;
    const int lane = tid & 31, warp = tid >> 5, g = lane >> 2, tig = lane & 3;
    const int wf = warp % WW, nb0 = 8 * NB * (warp / WW);
    const int lm = lane >> 3, l8 = lane & 7;
    const int a_off = (64 * wf + 8 * (lm & 1) + l8) * WLDH + 16 * (lm >> 1);
    const int b_off = (nb0 + 8 * (lm >> 1) + l8) * AB + 16 * (lm & 1);
    int q = 0;
    for (int k = 0; k < nmine; ++k) {
        int e, row0, nrows, fb;
        item(k, e, row0, nrows, fb);
        const bool on0 = nb0 < nrows;
        float acc[4][NB][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int n = 0; n < NB; ++n)
#pragma unroll
                for (int c = 0; c < 4; ++c) acc[i][n][c] = 0.0f;
        for (int s = 0; s < NS; ++s, ++q) {
            const int qs = q / WS_KS, slot = qs % WS_SLOTS, ks = q % WS_KS, buf = slot * WS_KS + ks;
            if (ks == 0) nbar_sync(1 + slot, WS_THREADS);   // the slot is full
            if (on0) {
                const uint8_t* W = wt + buf * WT_BYTES;
                const uint8_t* sa = stages + buf * ACT_STAGE;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    uint32_t bh[NB][2][2];
#pragma unroll
                    for (int pr = 0; pr < NB / 2; ++pr) {
                        uint32_t bq[4];
                        ldsm4(bq, sa + b_off + 16 * pr * AB + 32 * h);
#pragma unroll
                        for (int nn = 0; nn < 2; ++nn) {
                            const int n = 2 * pr + nn;
                            const __half2 dxh = __float2half2_rn(*(const float*) (sa + (nb0 + 8 * n + g) * AB + 64 + 4 * h));
#pragma unroll
                            for (int kk = 0; kk < 2; ++kk) i8x4_h2(bq[2 * nn + kk], dxh, bh[n][kk][0], bh[n][kk][1]);
                        }
                    }
#pragma unroll
                    for (int i = 0; i < 4; ++i)
#pragma unroll
                        for (int kk = 0; kk < 2; ++kk) {
                            uint32_t a[4];
                            ldsm4(a, W + a_off + 16 * i * WLDH + 64 * h + 32 * kk);
#pragma unroll
                            for (int n = 0; n < NB; ++n)
                                if (n == 0 || nb0 + 8 * n < nrows) mma16h(acc[i][n], a, bh[n][kk][0], bh[n][kk][1]);
                        }
                }
            }
            if (ks == WS_KS - 1 && (qs + WS_SLOTS) * WS_KS < qtotal) nbar_arrive(1 + WS_SLOTS + slot, WS_THREADS);   // the slot is free
        }
        if (!on0) continue;
        if (GU) {
            const int blk = WW * fb + wf;
#pragma unroll
            for (int n = 0; n < NB; ++n) {
                if (nb0 + 8 * n >= nrows) break;
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    float h[4], am = 0.0f;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float gt = acc[i][n][c], up = acc[i][n][2 + c];
                        h[i] = gt / (1.0f + __expf(-gt)) * up;
                        am = fmaxf(am, fabsf(h[i]));
                    }
#pragma unroll
                    for (int o = 4; o < 32; o <<= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
                    const float inv = am > 0.0f ? 127.0f / am : 0.0f;
                    const int r = nb0 + 8 * n + 2 * tig + c;
                    if (r < nrows) {
                        uint8_t* o = out + (size_t) (row0 + r) * H_ROW_BYTES + (blk >> 1) * AB;
                        const int hh = blk & 1;
#pragma unroll
                        for (int i = 0; i < 4; ++i) o[32 * hh + 8 * i + g] = (uint8_t) (int8_t) __float2int_rn(h[i] * inv);
                        if (g == 0) *(float*) (o + 64 + 4 * hh) = am / 127.0f;
                    }
                }
            }
        } else {
            const int rbase = fb * WR;
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int n = 0; n < NB; ++n) {
                    if (nb0 + 8 * n >= nrows) break;
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const int r = nb0 + 8 * n + 2 * tig + (c & 1);
                        if (r < nrows) dm[(size_t) (row0 + r) * kMoeEmbd + rbase + 64 * wf + 16 * i + 8 * (c >> 1) + g] = acc[i][n][c];
                    }
                }
        }
    }
#endif
}
#endif  // !__HIPCC__

#if defined(__HIPCC__)
// ---- Aurora (S23): the native packs' fused experts on gfx11 (RDNA3 / RDNA3.5) matrix cores, v_wmma_i32_16x16x16_iu8
// (wave32).  The CUDA kernel's arithmetic: a 32-value sub-block decoded to int8 (load_unit / convert above) and its
// scales; per 32 values the int32 dot starts from MAGIC (the C operand), so as_float(d) - 1.5 * 2^23 is the dot; the
// formats with a scale per 16 values take each 16-value k-step's dot alone.  Fragments (gfx11): A lane l holds the 16
// k of row l % 16 (lanes 16..31 repeat lanes 0..15), B lane l the 16 k of column l % 16, C/D lane l holds
// D[2i + l / 16][l % 16].  Both operands are in natural order: the decoded weights (LDS, double-buffered) and the
// activations (quant_act_nat_kernel; read by each lane from global/L2, a stage ahead).
// A work item = NW_ROWS weight rows x a 64-row tile; 8 waves: 4 along the weight rows (32 each) x 2 along the tile
// (32 each), each 2 x 2 WMMA tiles.  Gate/up: local row r is feature r / 2, its gate (r even) or up (r odd) row, so a
// lane pair l, l + 16 holds gate and up of one feature.
// gfx12 (RDNA4: gfx1200 / gfx1201, wave32) has the same instruction with another layout (checked on gfx1201, R9700):
// A lane l holds A[l % 16][8 (l / 16) + j], B lane l B[8 (l / 16) + j][l % 16] (j = 0..7: 8 int8, two VGPRs, no
// replication), C/D lane l holds D[8 (l / 16) + i][l % 16].  A WMMA still contracts 16 k; lane half hi supplies k
// 8 hi .. 8 hi + 7 of them, so a 16-value k-step is still one WMMA (the K16 scales stay per WMMA).  NW_DROW is the
// D row of a lane's element i; on gfx12 a lane's 8 rows are consecutive, so a feature's gate (even local row) and up
// (odd) sit in one lane (elements 2j, 2j + 1) and the SwiGLU needs no cross-lane exchange.
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
#define STRATA_NAT_W11 1
#else
#define STRATA_NAT_W11 0
#endif
#if defined(__gfx1200__) || defined(__gfx1201__)
#define STRATA_NAT_W12 1
#else
#define STRATA_NAT_W12 0
#endif
#define STRATA_NAT_WMMA (STRATA_NAT_W11 || STRATA_NAT_W12)
#if STRATA_NAT_W12
#define NW_DROW(i, hi) (8 * (hi) + (i))
#else
#define NW_DROW(i, hi) (2 * (i) + (hi))
#endif
// The VGPR cap of the occupancy variant (amdgpu_waves_per_eu).  8 was measured against a clang before 22; clang 22
// (ROCm 7.10) computes wrong results with it (#1180: gfx1100, every run), so from clang 22 the cap is off - except for
// gfx1151 on clang 23, where the capped kernels give the same bits and take less time (measured with ROCm 7.14.1's
// clang 23, hip_prefill_fused_iq, one layer, 2048-8192 tokens: gate/up IQ2_XXS / IQ3_XXS / IQ3_S / IQ4_XS with down
// Q2_0 / IQ4_NL 8-15%; IQ2_S / Q2_0 2-4%, from its Q2_0 down: IQ2_S's LDS leaves room for 3 blocks per WGP, so the
// compiler keeps its 238 VGPRs).  Two formats stay uncapped there: IQ2_XS gate/up spills 104 VGPRs under the cap and
// takes 61-66% more time, and Q8_0 down (18 spilled) took -1.9% to +1.9% time.  The test is the clang major version:
// other clang 23 builds are not measured, and clang 24 and newer keep the clang 22 rule.  NW_LB is the variant's
// template argument, the same in the host and every device pass (the launch names that instance); whether its cap
// applies is decided per architecture and format in the device pass (nw_capped).  -DSTRATA_W_LB=N sets the cap on
// every architecture and format.
#if defined(STRATA_W_LB)
constexpr int NW_LB = STRATA_W_LB;
#else
constexpr int NW_LB = 8;
#endif
constexpr bool nw_capped(int wt) {
#if defined(STRATA_W_LB) || !defined(__clang_major__) || __clang_major__ < 22
    (void) wt;
    return true;
#elif defined(__gfx1151__) && (__clang_major__ == 23 || (__clang_major__ >= 24 && !defined(STRATA_W_NOCAP24)))
    return wt != T_IQ2_XS && wt != T_Q8_0;
#else
    (void) wt;
    return false;
#endif
}
typedef int nw_i4 __attribute__((ext_vector_type(4)));
typedef int nw_i2 __attribute__((ext_vector_type(2)));
typedef int nw_i8 __attribute__((ext_vector_type(8)));
constexpr int NW_ROWS = 128;
constexpr int NW_THREADS = 256;

// one A / B fragment: gfx11 16 int8 per lane (uint4), gfx12 8 (uint2)
#if STRATA_NAT_W12
typedef uint2 nw_frag;
typedef nw_i2 nw_ab;
__device__ __forceinline__ nw_ab nw_v(uint2 v) { return nw_ab{(int) v.x, (int) v.y}; }
#else
typedef uint4 nw_frag;
typedef nw_i4 nw_ab;
__device__ __forceinline__ nw_ab nw_v(uint4 v) { return nw_ab{(int) v.x, (int) v.y, (int) v.z, (int) v.w}; }
#endif
// Workgroup barrier with the LDS wait written out (idea and wording of libstrix's barrier(), asf0/libstrix, MIT): in WGP mode
// the compiler may drop the s_waitcnt before __syncthreads()'s s_barrier (llvm/llvm-project#220357), so a read after the
// barrier can overtake another wave's LDS store.  Release/acquire fences keep LDS accesses from moving across it.
__device__ __forceinline__ void nw_barrier() {
#if STRATA_NAT_W11
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_waitcnt(0x7 | (0x3f << 10));   // gfx11 simm16: expcnt [2:0], lgkmcnt [9:4], vmcnt [15:10]: lgkmcnt(0) only
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#elif STRATA_NAT_W12
    // #6515: gfx12 runs in WGP mode too; write the explicit LDS wait (s_wait_dscnt 0x0) with local workgroup fences
    // so stage weight stores are ordered before the barrier without global_inv scope:SCOPE_SE.
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    asm volatile("s_wait_dscnt 0x0" ::: "memory");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}
__device__ __forceinline__ nw_i8 nw_wmma(nw_ab a, nw_ab b, nw_i8 c) {
#if STRATA_NAT_W11
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
#elif STRATA_NAT_W12
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
#else
    __builtin_trap();
    return c;
#endif
}

// W (X1): ALIAS = the H tile lives on the weight buffers (one extra barrier); LB > 0 = amdgpu_waves_per_eu(LB) (VGPR cap)
// where nw_capped(WT) says the cap applies.
// Disable both with -DSTRATA_W_NO_OCC (the launch sites then use <WT, GU, false, 0> and grid factor wgp_blocks).
template <int WT, bool GU, bool ALIAS = false, int LB = 0>
__global__ void __launch_bounds__(NW_THREADS) __attribute__((amdgpu_waves_per_eu(LB > 0 && nw_capped(WT) ? LB : 1)))
native_w11_kernel(const Batch b, const NativeGeom geo, const Tables tb, const uint8_t* __restrict__ act,
                  const int32_t* __restrict__ src, uint8_t* __restrict__ out, float* __restrict__ dm) {
#if STRATA_NAT_WMMA
    constexpr int NS = (GU ? GU_ROWS_K : D_ROWS_K) / 64;  // 64-value stages along K
    constexpr int NFB = (GU ? GU_ROWS_N : D_ROWS_N) / NW_ROWS;     // work items per tile
    constexpr int ACT_LD = NS * AB;
    constexpr int BS = block_bytes(WT);
    constexpr bool K16 = per16(WT);
    constexpr int GB = grid_bytes(WT) > 0 ? grid_bytes(WT) : 16;
    __shared__ __align__(16) uint8_t wtbuf[2 * NW_ROWS * WLD];
    uint8_t(*wt)[NW_ROWS][WLD] = reinterpret_cast<uint8_t(*)[NW_ROWS][WLD]>(wtbuf);
    __shared__ __align__(16) float ws[2][NW_ROWS][4];           // their scales per 16 values
    __shared__ __align__(16) uint8_t sgrid[GB];
    constexpr int SGN = (WT == T_IQ2_XXS || WT == T_IQ2_XS || WT == T_IQ2_S || WT == T_IQ3_XXS || WT == T_IQ3_S)
                            ? sign_entries(WT) : 1;
    __shared__ __align__(16) uint4 ssign[SGN];                   // the signs of a sign byte, as byte masks
    __shared__ int srow[kTileRows];
    __shared__ float hs_sep[(GU && !ALIAS) ? kTileRows : 1][65];
    static_assert(!ALIAS || (size_t) kTileRows * 65 * 4 <= (size_t) 2 * NW_ROWS * WLD, "H tile must fit the weight buffers");
    float(*hs)[65] = ALIAS ? reinterpret_cast<float(*)[65]>(wtbuf) : hs_sep;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int wm = wave & 3, wn = wave >> 2, l16 = lane & 15, hi = lane >> 4;
    if constexpr (grid_bytes(WT) > 0) {
        const uint32_t* gs = (const uint32_t*) grid_src<WT>();
        for (int i = tid; i < grid_bytes(WT) / 4; i += NW_THREADS) ((uint32_t*) sgrid)[i] = gs[i];
    }
    if constexpr (SGN > 1) {
        for (int i = tid; i < SGN; i += NW_THREADS) ssign[i] = sign_entry(i, SGN == 128);
    }
    uint32_t kv[4] = {0, 0, 0, 0};
    if constexpr (WT == T_IQ4_XS || WT == T_IQ4_NL) {
#pragma unroll
        for (int k = 0; k < 16; ++k) kv[k >> 2] |= (uint32_t) (uint8_t) kvalues_iq4nl[k] << (8 * (k & 3));
    }
    const int ur = tid >> 1, uj = tid & 1;                       // this thread's decode unit: row ur, sub-block uj
    const int t0 = tb.ts[b.e0], nwork = (tb.ts[b.e1] - t0) * NFB;
    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const int2 tl = tb.tiles[t0 + w / NFB];
        const int fb = w % NFB, e = tl.x, row0 = tl.y, nrows = min(kTileRows, tb.off[e + 1] - row0);
        const uint8_t* blob = b.blob[e - b.e0];
        const int rbase = fb * NW_ROWS;
        const uint8_t* wrow = GU ? blob + ((ur & 1) ? geo.up_off : 0) + (size_t) (fb * (NW_ROWS / 2) + (ur >> 1)) * geo.gu_row
                                 : blob + geo.down_off + (size_t) (rbase + ur) * geo.d_row;
        constexpr bool B128 = is_tq(WT);   // (STRATA_PF_FUSED_TQ=1, gfx12) 128-value blocks, gate/up and down: a block per two stages, sub-blocks 0-3
        // (STRATA_PF_FUSED_Q8GU=1, gfx12) a Q8_0 gate/up has 32-value blocks, two a stage, like its down: not a 256-value superblock
        // (K-quant DOWN, gfx12 Qwen3.6 copy: n_ff 512 = two whole 256-value super-blocks a row, UD-Q4_K_XL's Q5_K / Q6_K downs) the same walk for a down row: a Q4_K / Q5_K / Q6_K down with K a multiple
        // of 256, as the CUDA kernel's GU256 (D_ROWS_K % 256 == 0).  False for every other instance: GU instances keep their value, and the downs that exist (Q2_0, Q5_0, Q5_1, Q8_0, IQ4_NL,
        // the trellis types) are no K-quants.
        constexpr bool KQD256 = !GU && (WT == T_Q4_K || WT == T_Q5_K || WT == T_Q6_K || WT == T_IQ4_XS || iq_down_format(WT)) && D_ROWS_K % 256 == 0;
        constexpr bool GU256 = (GU && WT != T_Q2_0 && WT != T_Q8_0) || KQD256;
        auto unit = [&](int s) -> const uint8_t* {
            if constexpr (B128) return wrow + (s >> 1) * BS;
            if (GU256) return wrow + (s >> 2) * BS;   // (Q2_0 gate/up: 64-value blocks, one a stage, like its down)
            return (WT == T_IQ4_NL || WT == T_Q5_0 || WT == T_Q5_1 || WT == T_Q8_0) ? wrow + (2 * s + uj) * BS : wrow + s * BS;
        };
        auto sub = [&](int s) { return B128 ? 2 * (s & 1) + uj : GU256 ? 2 * (s & 3) + uj : uj; };
        auto put = [&](const uint32_t (&raw)[raw_words(WT)], int buf) {
            uint32_t q[8];
            float s0, s1;
            convert<WT>(raw, sgrid, kv, q, s0, s1, ssign);
            uint4* d = (uint4*) &wt[buf][ur][32 * uj];
            d[0] = make_uint4(q[0], q[1], q[2], q[3]);
            d[1] = make_uint4(q[4], q[5], q[6], q[7]);
            *(float2*) &ws[buf][ur][2 * uj] = make_float2(s0, s1);
        };
        __syncthreads();                                          // the previous item is done with the buffers
        if (tid < kTileRows) {
            const int r = row0 + min(tid, nrows - 1);             // rows past the tile's end repeat its last one
            srow[tid] = GU ? src[r] : r;
        }
        uint32_t raw[raw_words(WT)] = {};
        load_unit<WT>(unit(0), sub(0), raw);
        put(raw, 0);
        if (NS > 1) load_unit<WT>(unit(1), sub(1), raw);
        __syncthreads();                                          // srow
        const bool on = 32 * wn < nrows;
        const uint8_t* brow[2];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) brow[nt] = act + (size_t) srow[32 * wn + 16 * nt + l16] * ACT_LD;
        float acc[2][2][8];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[mt][nt][i] = 0.0f;
        nw_frag bq[2][4];        // B per 16-value k-step: bq[nt][2 h + kk] = k 32 h + 16 kk .. (gfx12: this lane's 8 of them)
        float2 bx[2], bsum[2];   // the activation scales, and (the formats with a minimum) the codes' sums per 32 values
        auto fetch_b = [&](int s, nw_frag (&q)[2][4], float2 (&x)[2], float2 (&sm)[2]) {
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
#if STRATA_NAT_W12
                const uint2* p = reinterpret_cast<const uint2*>(brow[nt] + s * AB + 8 * hi);   // k 16 j + 8 hi .. + 7
                q[nt][0] = p[0]; q[nt][1] = p[2]; q[nt][2] = p[4]; q[nt][3] = p[6];
#else
                const uint4* p = reinterpret_cast<const uint4*>(brow[nt] + s * AB);
                q[nt][0] = p[0]; q[nt][1] = p[1]; q[nt][2] = p[2]; q[nt][3] = p[3];
#endif
                x[nt] = *reinterpret_cast<const float2*>(brow[nt] + s * AB + 64);
                if constexpr (has_min(WT)) sm[nt] = *reinterpret_cast<const float2*>(brow[nt] + s * AB + 72);
                else sm[nt] = make_float2(0.0f, 0.0f);
            }
        };
        if (on) fetch_b(0, bq, bx, bsum);
        for (int s = 0; s < NS; ++s) {
#ifndef STRATA_Q_TWOBAR
            nw_barrier();                                         // stage s's weights are in buffer s & 1
#else
            __syncthreads();                                      // stage s's weights are in buffer s & 1
#endif
            nw_frag nbq[2][4];
            float2 nbx[2], nbsum[2];
            if (on && s + 1 < NS) fetch_b(s + 1, nbq, nbx, nbsum);
            if (on) {
                const int bf = s & 1;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        const int rb = 32 * wm + 16 * mt;
#if STRATA_NAT_W12
                        // k 32 h + 8 hi .. + 7 (A0) and 32 h + 16 + 8 hi .. + 7 (A1) of row rb + l16
                        const uint2* ap = reinterpret_cast<const uint2*>(&wt[bf][rb + l16][32 * h + 8 * hi]);
                        const nw_ab A0 = nw_v(ap[0]), A1 = nw_v(ap[2]);
#else
                        const uint4* ap = reinterpret_cast<const uint4*>(&wt[bf][rb + l16][32 * h]);
                        const nw_ab A0 = nw_v(ap[0]), A1 = nw_v(ap[1]);
#endif
                        float w0[8], w1[8];
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float2 sw = *reinterpret_cast<const float2*>(&ws[bf][rb + NW_DROW(i, hi)][2 * h]);
                            w0[i] = sw.x; w1[i] = sw.y;
                        }
#pragma unroll
                        for (int nt = 0; nt < 2; ++nt) {
                            const float dx = h ? bx[nt].y : bx[nt].x;
                            const nw_ab B0 = nw_v(bq[nt][2 * h]), B1 = nw_v(bq[nt][2 * h + 1]);
                            const nw_i8 m = nw_i8{MAGIC, MAGIC, MAGIC, MAGIC, MAGIC, MAGIC, MAGIC, MAGIC};
                            if constexpr (K16) {
                                const nw_i8 d0 = nw_wmma(A0, B0, m), d1 = nw_wmma(A1, B1, m);
#pragma unroll
                                for (int i = 0; i < 8; ++i) {
                                    const float v = fmaf(w1[i], dotf(d1[i]), w0[i] * dotf(d0[i]));
                                    acc[mt][nt][i] = fmaf(dx, v, acc[mt][nt][i]);
                                }
                            } else {
                                const nw_i8 d = nw_wmma(A1, B1, nw_wmma(A0, B0, m));
#pragma unroll
                                for (int i = 0; i < 8; ++i) {
                                    acc[mt][nt][i] = fmaf(w0[i] * dx, dotf(d[i]), acc[mt][nt][i]);
                                    if constexpr (has_min(WT)) acc[mt][nt][i] = fmaf(w1[i] * dx, h ? bsum[nt].y : bsum[nt].x, acc[mt][nt][i]);
                                }
                            }
                        }
                    }
                }
            }
            if (s + 1 < NS) {
                put(raw, (s + 1) & 1);                            // the other buffer: its readers passed this barrier
#ifndef STRATA_Q_TWOBAR
                // (the next stage's first barrier orders these writes: nw_barrier waits for them explicitly)
#else
                __syncthreads();                                      // the writes of every thread are in LDS before the next stage reads them (#1180)
#endif
                if (s + 2 < NS) load_unit<WT>(unit(s + 2), sub(s + 2), raw);
                if (on) {
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        bx[nt] = nbx[nt];
                        bsum[nt] = nbsum[nt];
#pragma unroll
                        for (int j = 0; j < 4; ++j) bq[nt][j] = nbq[nt][j];
                    }
                }
            }
        }
        if constexpr (GU) {
            if constexpr (ALIAS) __syncthreads();                 // every wave is done reading the weight buffers
            if (on) {
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
#if STRATA_NAT_W12
                        // lane l: local rows rb + 8 hi + i = features 16 wm + 8 mt + 4 hi + j, gate (i = 2j) and up (2j + 1)
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float gt = acc[mt][nt][2 * j], up = acc[mt][nt][2 * j + 1];
                            hs[32 * wn + 16 * nt + l16][16 * wm + 8 * mt + 4 * hi + j] = gt / (1.0f + __expf(-gt)) * up;
                        }
#else
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            const float up = __shfl_xor_sync(0xffffffffu, acc[mt][nt][i], 16);
                            const float gt = acc[mt][nt][i];
                            if (hi == 0) hs[32 * wn + 16 * nt + l16][16 * wm + 8 * mt + i] = gt / (1.0f + __expf(-gt)) * up;
                        }
#endif
                    }
            }
            __syncthreads();
            if constexpr (is_tq(WT)) {
                // (STRATA_PF_FUSED_TQ=1, gfx12, a Hadamard-folded down: set_down_rotation) H as FP32, n_ff values at the start of the row's own
                // down-output row in `dm` (n_embd floats a row; the down product rewrites it only after rot_quant_h_kernel has read it), as
                // CUDA's native_kernel does (the dm-row invariant: RESULTS-OWN-4X section 8): rotated and quantized there before the down product
                if (dm != nullptr) {
                    if (tid < 2 * kTileRows) {
                        const int r = tid >> 1, hh = tid & 1;
                        if (r < nrows) {
                            float* o = dm + (size_t) (row0 + r) * kMoeEmbd + (NW_ROWS / 2) * fb + 32 * hh;
#pragma unroll 8
                            for (int j = 0; j < 32; ++j) o[j] = hs[r][32 * hh + j];
                        }
                    }
                    continue;   // (the next work item: its first barrier orders these reads of hs before the buffers are reused)
                }
            }
            // H block fb (features 64 fb ..) to int8 per 32, natural order: a thread per (tile row, half)
            if (tid < 2 * kTileRows) {
                const int r = tid >> 1, hh = tid & 1;
                if (r < nrows) {
                    float am = 0.0f;
#pragma unroll 8
                    for (int j = 0; j < 32; ++j) am = fmaxf(am, fabsf(hs[r][32 * hh + j]));
                    const float inv = am > 0.0f ? 127.0f / am : 0.0f;
                    uint8_t* o = out + (size_t) (row0 + r) * H_ROW_BYTES + (size_t) fb * AB;
                    uint32_t wd[8] = {};
                    int csum = 0;
#pragma unroll
                    for (int j = 0; j < 32; ++j) {
                        const int c = __float2int_rn(hs[r][32 * hh + j] * inv);
                        csum += c;
                        wd[j >> 2] |= (uint32_t) (uint8_t) (int8_t) c << (8 * (j & 3));
                    }
                    uint4* o4 = reinterpret_cast<uint4*>(o + 32 * hh);
                    o4[0] = make_uint4(wd[0], wd[1], wd[2], wd[3]);
                    o4[1] = make_uint4(wd[4], wd[5], wd[6], wd[7]);
                    *reinterpret_cast<float*>(o + 64 + 4 * hh) = am / 127.0f;
                    *reinterpret_cast<float*>(o + 72 + 4 * hh) = (float) csum;   // (the formats with a minimum)
                }
            }
        } else {
            if (on) {
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                    for (int nt = 0; nt < 2; ++nt) {
                        const int r = 32 * wn + 16 * nt + l16;
                        if (r < nrows) {
#if STRATA_NAT_W12
                            // columns rbase + 32 wm + 16 mt + 8 hi .. + 7: contiguous, 32-byte aligned (dm: 16, checked in experts_native)
                            float4* d = reinterpret_cast<float4*>(dm + (size_t) (row0 + r) * kMoeEmbd + rbase + 32 * wm + 16 * mt + 8 * hi);
                            d[0] = make_float4(acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3]);
                            d[1] = make_float4(acc[mt][nt][4], acc[mt][nt][5], acc[mt][nt][6], acc[mt][nt][7]);
#else
                            float* d = dm + (size_t) (row0 + r) * kMoeEmbd + rbase + 32 * wm + 16 * mt + hi;
#pragma unroll
                            for (int i = 0; i < 8; ++i) d[2 * i] = acc[mt][nt][i];
#endif
                        }
                    }
            }
        }
    }
#else
    __builtin_trap();
#endif
}

// Strix Halo (gfx1151, STRATA_HALO_Q4=1 fast mode): Register-Direct Wave32 INT8 WMMA (`118.8 TOPS`,
// `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32`) for `Q6_K` (`UD-Q6_K_XL`) and `Q8_0` (`UD-Q8_K_XL`) routed experts.
// Zero weight LDS, zero K-loop workgroup barriers, 128 threads (4 Wave32 warps) per CTA.
template <bool GU, bool D16 = false>
__global__ void __launch_bounds__(128)
k_gfx1151_regdirect_wmma_q6k_t(const Batch b, const NativeGeom geo, const Tables tb, const uint8_t* __restrict__ act,
                               const int32_t* __restrict__ src, uint8_t* __restrict__ out, float* __restrict__ dm) {
#if STRATA_NAT_W11
    constexpr int NS = (GU ? GU_ROWS_K : D_ROWS_K) / 64;
    constexpr int NFB = GU ? (GU_ROWS_N / 128) : (D_ROWS_N / 128);
    constexpr int ACT_LD = NS * AB;
    __shared__ int srow[kTileRows];
    __shared__ float hs[GU ? kTileRows : 1][GU ? 65 : 1];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int l16 = lane & 15, hi = lane >> 4;
    const int t0 = tb.ts[b.e0], nwork = (tb.ts[b.e1] - t0) * NFB;
    const nw_i8 m_magic = nw_i8{MAGIC, MAGIC, MAGIC, MAGIC, MAGIC, MAGIC, MAGIC, MAGIC};
    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const int2 tl = tb.tiles[t0 + w / NFB];
        const int fb = w % NFB, e = tl.x, row0 = tl.y, nrows = min(kTileRows, tb.off[e + 1] - row0);
        const uint8_t* blob = b.blob[e - b.e0];
        if constexpr (GU) __syncthreads();
        if (tid < kTileRows) {
            const int r = row0 + min(tid, nrows - 1);
            srow[tid] = GU ? src[r] : r;
        }
        __syncthreads();
        const uint8_t* brow[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) brow[q] = act + (size_t) srow[16 * q + l16] * ACT_LD;
        const int nq_act = (nrows + 15) >> 4;
        const uint8_t* wrow[2];
        if constexpr (GU) {
            const int feat = fb * 64 + wave * 16 + l16;
            wrow[0] = blob + (size_t) feat * geo.gu_row;
            wrow[1] = blob + geo.up_off + (size_t) feat * geo.gu_row;
        } else {
            const int rbase = fb * 128 + wave * 32;
            wrow[0] = blob + geo.down_off + (size_t) (rbase + l16) * geo.d_row;
            wrow[1] = blob + geo.down_off + (size_t) (rbase + 16 + l16) * geo.d_row;
        }
        float acc[2][4][8];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int q = 0; q < 4; ++q)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[mt][q][i] = 0.0f;

        for (int s = 0; s < NS; ++s) {
            const int sb = s >> 2;
            float2 bx[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                if (q < nq_act) bx[q] = *reinterpret_cast<const float2*>(brow[q] + s * AB + 64);
                else bx[q] = make_float2(0.0f, 0.0f);
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int ib = 2 * (s & 3) + h;
                const int n_half = ib >> 2, rq = ib & 3;
                const int sl = 4 * (rq >> 1), sh = 2 * rq;
                const int ql_off = 64 * n_half + 32 * (rq & 1);
                const int qh_off = 128 + 32 * n_half;
                const int sc_off = 192 + 8 * n_half + 2 * rq;
                nw_ab B0[4], B1[4];
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    if (q < nq_act) {
                        const uint4* bp_act = reinterpret_cast<const uint4*>(brow[q] + s * AB + 32 * h);
                        B0[q] = nw_v(bp_act[0]);
                        B1[q] = nw_v(bp_act[1]);
                    }
                }
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const uint8_t* bp = wrow[mt] + (size_t) sb * 210;
                    const float d_sb = half_at(ld16(bp + 208));
                    const float sc0 = d_sb * (float) (int8_t) bp[sc_off];
                    const float sc1 = d_sb * (float) (int8_t) bp[sc_off + 1];
                    nw_ab A0, A1;
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const uint32_t ql0 = ld32(bp + ql_off + 4 * k);
                        const uint32_t qh0 = ld32(bp + qh_off + 4 * k);
                        const uint32_t a0 = ((ql0 >> sl) & 0x0F0F0F0Fu) | (((qh0 >> sh) & 0x03030303u) << 4);
                        A0[k] = (int) (((a0 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
                        const uint32_t ql1 = ld32(bp + ql_off + 16 + 4 * k);
                        const uint32_t qh1 = ld32(bp + qh_off + 16 + 4 * k);
                        const uint32_t a1 = ((ql1 >> sl) & 0x0F0F0F0Fu) | (((qh1 >> sh) & 0x03030303u) << 4);
                        A1[k] = (int) (((a1 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
                    }
                    float w0[8], w1[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        w0[i] = __shfl_sync(0xffffffffu, sc0, 2 * i + hi);
                        w1[i] = __shfl_sync(0xffffffffu, sc1, 2 * i + hi);
                    }
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        if (q < nq_act) {
                            const float dx = h ? bx[q].y : bx[q].x;
                            const nw_i8 d0 = nw_wmma(A0, B0[q], m_magic);
                            const nw_i8 d1 = nw_wmma(A1, B1[q], m_magic);
#pragma unroll
                            for (int i = 0; i < 8; ++i)
                                acc[mt][q][i] = fmaf(dx, fmaf(w1[i], dotf(d1[i]), w0[i] * dotf(d0[i])), acc[mt][q][i]);
                        }
                    }
                }
            }
        }
        if constexpr (GU) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int r = 16 * q + l16;
                if (r < nrows) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float gt = acc[0][q][i], up = acc[1][q][i];
                        hs[r][16 * wave + 2 * i + hi] = gt / (1.0f + __expf(-gt)) * up;
                    }
                }
            }
            __syncthreads();
            const int r = tid >> 1, hh = tid & 1;
            if (r < nrows) {
                float am = 0.0f;
#pragma unroll 8
                for (int j = 0; j < 32; ++j) am = fmaxf(am, fabsf(hs[r][32 * hh + j]));
                const float inv = am > 0.0f ? 127.0f / am : 0.0f;
                uint8_t* o = out + (size_t) (row0 + r) * H_ROW_BYTES + (size_t) fb * AB;
                uint32_t wd[8] = {};
                int csum = 0;
#pragma unroll
                for (int j = 0; j < 32; ++j) {
                    const int c = __float2int_rn(hs[r][32 * hh + j] * inv);
                    csum += c;
                    wd[j >> 2] |= (uint32_t) (uint8_t) (int8_t) c << (8 * (j & 3));
                }
                uint4* o4 = reinterpret_cast<uint4*>(o + 32 * hh);
                o4[0] = make_uint4(wd[0], wd[1], wd[2], wd[3]);
                o4[1] = make_uint4(wd[4], wd[5], wd[6], wd[7]);
                *reinterpret_cast<float*>(o + 64 + 4 * hh) = am / 127.0f;
                *reinterpret_cast<float*>(o + 72 + 4 * hh) = (float) csum;
            }
        } else {
            const int rbase = fb * 128 + wave * 32;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int r = 16 * q + l16;
                if (r < nrows) {
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        if constexpr (D16) {
                            _Float16* d16p = reinterpret_cast<_Float16*>(dm) + (size_t) (row0 + r) * kMoeEmbd + rbase + 16 * mt + hi;
#pragma unroll
                            for (int i = 0; i < 8; ++i)
                                d16p[2 * i] = (_Float16) fminf(fmaxf(acc[mt][q][i], -65504.0f), 65504.0f);
                        } else {
                            float* dp = dm + (size_t) (row0 + r) * kMoeEmbd + rbase + 16 * mt + hi;
#pragma unroll
                            for (int i = 0; i < 8; ++i) dp[2 * i] = acc[mt][q][i];
                        }
                    }
                }
            }
        }
    }
#else
    (void) b; (void) geo; (void) tb; (void) act; (void) src; (void) out; (void) dm;
    __builtin_trap();
#endif
}

template <bool GU, bool D16 = false>
__global__ void __launch_bounds__(128)
k_gfx1151_regdirect_wmma_q8_0_t(const Batch b, const NativeGeom geo, const Tables tb, const uint8_t* __restrict__ act,
                                const int32_t* __restrict__ src, uint8_t* __restrict__ out, float* __restrict__ dm) {
#if STRATA_NAT_W11
    constexpr int NS = (GU ? GU_ROWS_K : D_ROWS_K) / 64;
    constexpr int NFB = GU ? (GU_ROWS_N / 128) : (D_ROWS_N / 128);
    constexpr int ACT_LD = NS * AB;
    __shared__ int srow[kTileRows];
    __shared__ float hs[GU ? kTileRows : 1][GU ? 65 : 1];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int l16 = lane & 15, hi = lane >> 4;
    const int t0 = tb.ts[b.e0], nwork = (tb.ts[b.e1] - t0) * NFB;
    const nw_i8 m_magic = nw_i8{MAGIC, MAGIC, MAGIC, MAGIC, MAGIC, MAGIC, MAGIC, MAGIC};
    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const int2 tl = tb.tiles[t0 + w / NFB];
        const int fb = w % NFB, e = tl.x, row0 = tl.y, nrows = min(kTileRows, tb.off[e + 1] - row0);
        const uint8_t* blob = b.blob[e - b.e0];
        if constexpr (GU) __syncthreads();
        if (tid < kTileRows) {
            const int r = row0 + min(tid, nrows - 1);
            srow[tid] = GU ? src[r] : r;
        }
        __syncthreads();
        const uint8_t* brow[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) brow[q] = act + (size_t) srow[16 * q + l16] * ACT_LD;
        const int nq_act = (nrows + 15) >> 4;
        const uint8_t* wrow[2];
        if constexpr (GU) {
            const int feat = fb * 64 + wave * 16 + l16;
            wrow[0] = blob + (size_t) feat * geo.gu_row;
            wrow[1] = blob + geo.up_off + (size_t) feat * geo.gu_row;
        } else {
            const int rbase = fb * 128 + wave * 32;
            wrow[0] = blob + geo.down_off + (size_t) (rbase + l16) * geo.d_row;
            wrow[1] = blob + geo.down_off + (size_t) (rbase + 16 + l16) * geo.d_row;
        }
        float acc[2][4][8];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int q = 0; q < 4; ++q)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[mt][q][i] = 0.0f;

        for (int s = 0; s < NS; ++s) {
            float2 bx[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                if (q < nq_act) bx[q] = *reinterpret_cast<const float2*>(brow[q] + s * AB + 64);
                else bx[q] = make_float2(0.0f, 0.0f);
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int bi = 2 * s + h;
                nw_ab B0[4], B1[4];
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    if (q < nq_act) {
                        const uint4* bp_act = reinterpret_cast<const uint4*>(brow[q] + s * AB + 32 * h);
                        B0[q] = nw_v(bp_act[0]);
                        B1[q] = nw_v(bp_act[1]);
                    }
                }
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const uint8_t* bp = wrow[mt] + (size_t) bi * 34;
                    const float sc = half_at(ld16(bp));
                    nw_ab A0, A1;
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        A0[k] = (int) ld32(bp + 2 + 4 * k);
                        A1[k] = (int) ld32(bp + 18 + 4 * k);
                    }
                    float w0[8];
#pragma unroll
                    for (int i = 0; i < 8; ++i) w0[i] = __shfl_sync(0xffffffffu, sc, 2 * i + hi);
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        if (q < nq_act) {
                            const float dx = h ? bx[q].y : bx[q].x;
                            const nw_i8 d = nw_wmma(A1, B1[q], nw_wmma(A0, B0[q], m_magic));
#pragma unroll
                            for (int i = 0; i < 8; ++i) acc[mt][q][i] = fmaf(w0[i] * dx, dotf(d[i]), acc[mt][q][i]);
                        }
                    }
                }
            }
        }
        if constexpr (GU) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int r = 16 * q + l16;
                if (r < nrows) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float gt = acc[0][q][i], up = acc[1][q][i];
                        hs[r][16 * wave + 2 * i + hi] = gt / (1.0f + __expf(-gt)) * up;
                    }
                }
            }
            __syncthreads();
            const int r = tid >> 1, hh = tid & 1;
            if (r < nrows) {
                float am = 0.0f;
#pragma unroll 8
                for (int j = 0; j < 32; ++j) am = fmaxf(am, fabsf(hs[r][32 * hh + j]));
                const float inv = am > 0.0f ? 127.0f / am : 0.0f;
                uint8_t* o = out + (size_t) (row0 + r) * H_ROW_BYTES + (size_t) fb * AB;
                uint32_t wd[8] = {};
                int csum = 0;
#pragma unroll
                for (int j = 0; j < 32; ++j) {
                    const int c = __float2int_rn(hs[r][32 * hh + j] * inv);
                    csum += c;
                    wd[j >> 2] |= (uint32_t) (uint8_t) (int8_t) c << (8 * (j & 3));
                }
                uint4* o4 = reinterpret_cast<uint4*>(o + 32 * hh);
                o4[0] = make_uint4(wd[0], wd[1], wd[2], wd[3]);
                o4[1] = make_uint4(wd[4], wd[5], wd[6], wd[7]);
                *reinterpret_cast<float*>(o + 64 + 4 * hh) = am / 127.0f;
                *reinterpret_cast<float*>(o + 72 + 4 * hh) = (float) csum;
            }
        } else {
            const int rbase = fb * 128 + wave * 32;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int r = 16 * q + l16;
                if (r < nrows) {
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        if constexpr (D16) {
                            _Float16* d16p = reinterpret_cast<_Float16*>(dm) + (size_t) (row0 + r) * kMoeEmbd + rbase + 16 * mt + hi;
#pragma unroll
                            for (int i = 0; i < 8; ++i)
                                d16p[2 * i] = (_Float16) fminf(fmaxf(acc[mt][q][i], -65504.0f), 65504.0f);
                        } else {
                            float* dp = dm + (size_t) (row0 + r) * kMoeEmbd + rbase + 16 * mt + hi;
#pragma unroll
                            for (int i = 0; i < 8; ++i) dp[2 * i] = acc[mt][q][i];
                        }
                    }
                }
            }
        }
    }
#else
    (void) b; (void) geo; (void) tb; (void) act; (void) src; (void) out; (void) dm;
    __builtin_trap();
#endif
}

// STRATA_PF_F16=2 (gfx1100..gfx1151): 128-token pair FP16 WMMA kernel (native_h11p_kernel, MIT, ported from Strata-rdna3).
// Decodes each 64-value K stage once for 128 routed tokens (halving VALU decode/FLOP), stages B[128][72] in LDS, skips empty
// 16-token columns (STRATA_NH_COLSKIP), uses FP16 IQ codebooks + 128-byte nibble sign-bit masks (STRATA_NH_HGRID -> 3 blocks/WGP),
// and writes FP16 H directly from accumulators plus FP16 down rows when DM16=true (moe_combine16).
#ifndef STRATA_NH_COLSKIP
#define STRATA_NH_COLSKIP 1
#endif
#ifndef STRATA_NH_Q2FAST
#define STRATA_NH_Q2FAST 1
#endif
#ifndef STRATA_NH_HGRID
#define STRATA_NH_HGRID 1
#endif
#ifndef STRATA_NH_WPE
#define STRATA_NH_WPE 1
#endif
typedef _Float16 nh_h16 __attribute__((ext_vector_type(16)));
typedef _Float16 nh_h2 __attribute__((ext_vector_type(2)));
typedef float nh_f8 __attribute__((ext_vector_type(8)));
constexpr int HLD = 72;   // 64 halves + 8 pad for bank-conflict-free 32B loads
__device__ __forceinline__ nh_f8 nh_wmma(nh_h16 a, nh_h16 b, nh_f8 c) {
#if STRATA_NAT_W11
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    (void) a; (void) b;
    __builtin_trap();
    return c;
#endif
}
__device__ __forceinline__ uint32_t nh_pack(float a, float b) {
    const nh_h2 v = {(_Float16) a, (_Float16) b};
    return __builtin_bit_cast(uint32_t, v);
}
__device__ __forceinline__ nh_h16 nh_ld(const _Float16* p) {
    const uint4* q = reinterpret_cast<const uint4*>(p);
    const uint4 a = q[0], b = q[1];
    struct { uint4 x, y; } t{a, b};
    return __builtin_bit_cast(nh_h16, t);
}

template <int T, bool SS = false>
__device__ __forceinline__ void nh_put_fast(const uint32_t (&w)[raw_words(T)], const uint8_t* grid, const uint4* sgn,
                                            uint32_t (&hw)[16]) {
    const nh_h2 z2 = {(_Float16) 0.0f, (_Float16) 0.0f};
    if constexpr (T == T_Q2_0) {
        const _Float16 d = (_Float16) half_at(w[2]);
        const nh_h2 s2 = {d, d};
        const nh_h2 k256 = {(_Float16) 0.00390625f, (_Float16) 0.00390625f}, m5 = {(_Float16) -5.0f, (_Float16) -5.0f};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t x = w[h];
            const uint32_t A = (x & 0x03030303u) | 0x64646464u, B = ((x >> 2) & 0x03030303u) | 0x64646464u;
            const uint32_t C = ((x >> 4) & 0x03030303u) | 0x64646464u, D = ((x >> 6) & 0x03030303u) | 0x64646464u;
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t sel = 0x0Cu | ((uint32_t) b << 8) | (0x0Cu << 16) | ((uint32_t) (4 + b) << 24);
                const nh_h2 p0 = __builtin_bit_cast(nh_h2, __builtin_amdgcn_perm(B, A, sel));
                const nh_h2 p1 = __builtin_bit_cast(nh_h2, __builtin_amdgcn_perm(D, C, sel));
                const nh_h2 q0 = p0 * k256 + m5, q1 = p1 * k256 + m5;
                hw[8 * h + 2 * b] = __builtin_bit_cast(uint32_t, q0 * s2 + z2);
                hw[8 * h + 2 * b + 1] = __builtin_bit_cast(uint32_t, q1 * s2 + z2);
            }
        }
    } else {
        float s0, s1;
        uint32_t gi[8], si[4];
        if constexpr (T == T_IQ2_XXS) {
#pragma unroll
            for (int l = 0; l < 4; ++l) { gi[l] = (w[0] >> (8 * l)) & 255; si[l] = (w[1] >> (7 * l)) & 127; }
            s0 = s1 = half_at(w[2]) * (float) ((w[1] >> 27) | 1) * 0.125f;
        } else if constexpr (T == T_IQ2_XS) {
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t c = (w[l >> 1] >> (16 * (l & 1))) & 0xFFFF;
                gi[l] = c & 511; si[l] = (c >> 9) & 127;
            }
            const float d = half_at(w[2]);
            const uint32_t sc = w[2] >> 16;
            s0 = d * (float) (2 * (sc & 15) + 1) * 0.125f;
            s1 = d * (float) (2 * ((sc >> 4) & 15) + 1) * 0.125f;
        } else if constexpr (T == T_IQ2_S) {
            const uint32_t qh = (w[2] >> 16) & 255;
#pragma unroll
            for (int l = 0; l < 4; ++l) { gi[l] = ((w[0] >> (8 * l)) & 255) | ((qh << (8 - 2 * l)) & 0x300); si[l] = (w[1] >> (8 * l)) & 255; }
            const float d = half_at(w[2]);
            const uint32_t sc = w[2] >> 24;
            s0 = d * (float) (2 * (sc & 15) + 1) * 0.125f;
            s1 = d * (float) (2 * (sc >> 4) + 1) * 0.125f;
        } else if constexpr (T == T_IQ3_XXS) {
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                gi[2 * l] = (w[l >> 1] >> (16 * (l & 1))) & 255; gi[2 * l + 1] = (w[l >> 1] >> (16 * (l & 1) + 8)) & 255;
                si[l] = (w[2] >> (7 * l)) & 127;
            }
            s0 = s1 = half_at(w[3]) * (float) (2 * (w[2] >> 28) + 1) * 0.25f;
        } else {   // IQ3_S
            const uint32_t qh = (w[3] >> 16) & 255;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                gi[2 * l] = ((w[l >> 1] >> (16 * (l & 1))) & 255) | ((qh << (8 - 2 * l)) & 256);
                gi[2 * l + 1] = ((w[l >> 1] >> (16 * (l & 1) + 8)) & 255) | ((qh << (7 - 2 * l)) & 256);
                si[l] = (w[2] >> (8 * l)) & 255;
            }
            s0 = s1 = half_at(w[3]) * (float) (1 + 2 * (w[3] >> 24));
        }
        const nh_h2 sa = {(_Float16) s0, (_Float16) s0}, sb = {(_Float16) s1, (_Float16) s1};
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            uint32_t g[4];
            if constexpr (T == T_IQ3_XXS || T == T_IQ3_S) {
                const uint2 a = ((const uint2*) grid)[gi[2 * l]], b = ((const uint2*) grid)[gi[2 * l + 1]];
                g[0] = a.x; g[1] = a.y; g[2] = b.x; g[3] = b.y;
            } else {
                const uint4 a = ((const uint4*) grid)[gi[l]];
                g[0] = a.x; g[1] = a.y; g[2] = a.z; g[3] = a.w;
            }
            uint4 sg;
            if constexpr (SS) {
                const uint2 a = reinterpret_cast<const uint2*>(sgn)[si[l] & 15], b = reinterpret_cast<const uint2*>(sgn)[si[l] >> 4];
                sg = make_uint4(a.x, a.y, b.x, b.y);
            } else {
                sg = sgn[si[l]];
            }
            const nh_h2 sc = (per16(T) && l >= 2) ? sb : sa;
            hw[4 * l + 0] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(nh_h2, g[0] ^ sg.x) * sc + z2);
            hw[4 * l + 1] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(nh_h2, g[1] ^ sg.y) * sc + z2);
            hw[4 * l + 2] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(nh_h2, g[2] ^ sg.z) * sc + z2);
            hw[4 * l + 3] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(nh_h2, g[3] ^ sg.w) * sc + z2);
        }
    }
}

__host__ __device__ constexpr int nh_wpe(int t, bool gu) {
    return STRATA_NH_WPE && !gu && t == T_Q2_0 ? 6 : 1;
}

template <int WT, bool GU, bool D16 = false>
__global__ void __launch_bounds__(NW_THREADS) __attribute__((amdgpu_waves_per_eu(nh_wpe(WT, GU))))
native_h11p_kernel(const Batch b, const NativeGeom geo, const Tables tb, const _Float16* __restrict__ act,
                   const int32_t* __restrict__ src, _Float16* __restrict__ out, float* __restrict__ dm) {
#if STRATA_NAT_W11
    constexpr int KD = GU ? GU_ROWS_K : D_ROWS_K;
    constexpr int NS = KD / 64;
    constexpr int NFB = (GU ? GU_ROWS_N : D_ROWS_N) / NW_ROWS;
    constexpr int BS = block_bytes(WT);
    constexpr bool K16 = per16(WT);
    constexpr int GB = grid_bytes(WT) > 0 ? grid_bytes(WT) : 16;
    constexpr int TP = 2 * kTileRows;
    constexpr int NTH = NW_THREADS;
    __shared__ __align__(32) _Float16 smem[(NW_ROWS + TP) * HLD];
    _Float16(*wt)[HLD] = reinterpret_cast<_Float16(*)[HLD]>(smem);
    _Float16(*bt)[HLD] = reinterpret_cast<_Float16(*)[HLD]>(smem + NW_ROWS * HLD);
    constexpr bool HG = STRATA_NH_HGRID && grid_bytes(WT) > 0;
    __shared__ __align__(16) uint8_t sgrid[HG ? 2 * GB : GB];
    constexpr bool SS = HG && sign_entries(WT) == 256;
    constexpr int SGN = SS ? 8 : (WT == T_IQ2_XXS || WT == T_IQ2_XS || WT == T_IQ2_S || WT == T_IQ3_XXS || WT == T_IQ3_S)
                            ? sign_entries(WT) : 1;
    __shared__ __align__(16) uint4 ssign[SGN];
    __shared__ int srow[TP];
    __shared__ int spp[kMaxBatch + 1];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int wm = wave & 3, wn = wave >> 2, l16 = lane & 15, hi = lane >> 4;
    if constexpr (grid_bytes(WT) > 0) {
        const uint32_t* gs = (const uint32_t*) grid_src<WT>();
        if constexpr (HG) {
            for (int i = tid; i < grid_bytes(WT) / 4; i += NTH) {
                const uint32_t g = gs[i];
                const nh_h2 lo = {(_Float16) (float) (g & 255), (_Float16) (float) ((g >> 8) & 255)};
                const nh_h2 hi2 = {(_Float16) (float) ((g >> 16) & 255), (_Float16) (float) (g >> 24)};
                ((uint2*) sgrid)[i] = make_uint2(__builtin_bit_cast(uint32_t, lo), __builtin_bit_cast(uint32_t, hi2));
            }
        } else {
            for (int i = tid; i < grid_bytes(WT) / 4; i += NTH) ((uint32_t*) sgrid)[i] = gs[i];
        }
    }
    if constexpr (SGN > 1) {
        if constexpr (SS) {
            uint2* t = reinterpret_cast<uint2*>(ssign);
            for (int i = tid; i < 16; i += NTH)
                t[i] = make_uint2((i & 1) * 0x8000u | ((i >> 1) & 1) * 0x80000000u, ((i >> 2) & 1) * 0x8000u | ((i >> 3) & 1) * 0x80000000u);
        } else if constexpr (HG) {
            for (int i = tid; i < SGN; i += NTH) {
                uint32_t bb = (uint32_t) i;
                if (SGN == 128) bb ^= (__popc(bb) & 1) << 7;
                uint32_t m[4];
#pragma unroll
                for (int p = 0; p < 4; ++p) m[p] = ((bb >> (2 * p)) & 1) * 0x8000u | ((bb >> (2 * p + 1)) & 1) * 0x80000000u;
                ssign[i] = make_uint4(m[0], m[1], m[2], m[3]);
            }
        } else {
            for (int i = tid; i < SGN; i += NTH) ssign[i] = sign_entry(i, SGN == 128);
        }
    }
    const int ne = b.e1 - b.e0;
    if (tid < ne) spp[tid + 1] = (tb.ts[b.e0 + tid + 1] - tb.ts[b.e0 + tid] + 1) >> 1;
    nw_barrier();
    if (tid == 0) {
        spp[0] = 0;
        for (int i = 1; i <= ne; ++i) spp[i] += spp[i - 1];
    }
    uint32_t kv[4] = {0, 0, 0, 0};
    if constexpr (WT == T_IQ4_XS || WT == T_IQ4_NL) {
#pragma unroll
        for (int k = 0; k < 16; ++k) kv[k >> 2] |= (uint32_t) (uint8_t) kvalues_iq4nl[k] << (8 * (k & 3));
    }
    if constexpr (WT == T_NVFP4) {
#pragma unroll
        for (int k = 0; k < 16; ++k) kv[k >> 2] |= (uint32_t) (uint8_t) kvalues_fp4[k] << (8 * (k & 3));
    }
    nw_barrier();
    const int ur = tid >> 1, uj = tid & 1;
    const int nwork = spp[ne] * NFB;
    constexpr bool KQD256 = !GU && (WT == T_Q4_K || WT == T_Q5_K || WT == T_Q6_K) && D_ROWS_K % 256 == 0;
    constexpr bool GU256 = (GU && WT != T_Q2_0 && WT != T_Q8_0 && WT != T_NVFP4) || KQD256;
    for (int w = blockIdx.x; w < nwork; w += gridDim.x) {
        const int p = w / NFB, fb = w % NFB;
        int lo = 0, hi2 = ne - 1;
        while (lo < hi2) {
            const int mid = (lo + hi2 + 1) >> 1;
            if (spp[mid] <= p) lo = mid; else hi2 = mid - 1;
        }
        const int t = tb.ts[b.e0 + lo] + 2 * (p - spp[lo]);
        const int2 tl = tb.tiles[t];
        const int e = tl.x, row0 = tl.y, nrows = min(TP, tb.off[e + 1] - row0);
        const uint8_t* blob = b.blob[e - b.e0];
        float t_gate = 1.0f, t_up = 1.0f, t_down = 1.0f;
        if constexpr (WT == T_NVFP4) {
            const uint8_t* tlp = blob + geo.down_off + geo.d_row * (size_t) D_ROWS_N;
            if constexpr (GU) { t_gate = __uint_as_float(ld32(tlp)); t_up = __uint_as_float(ld32(tlp + 4)); }
            else t_down = __uint_as_float(ld32(tlp + 8));
        }
        const int rbase = fb * NW_ROWS;
        const uint8_t* wrow = GU ? blob + ((ur & 1) ? geo.up_off : 0) + (size_t) (fb * (NW_ROWS / 2) + (ur >> 1)) * geo.gu_row
                                 : blob + geo.down_off + (size_t) (rbase + ur) * geo.d_row;
        auto unit = [&](int s) -> const uint8_t* {
            if (GU256) return wrow + (s >> 2) * BS;
            return (WT == T_IQ4_NL || WT == T_Q5_0 || WT == T_Q5_1 || WT == T_Q8_0) ? wrow + (2 * s + uj) * BS : wrow + s * BS;
        };
        auto sub = [&](int s) { return GU256 ? 2 * (s & 3) + uj : uj; };
        auto put = [&](const uint32_t (&raw)[raw_words(WT)]) {
            if constexpr (HG || (STRATA_NH_Q2FAST && WT == T_Q2_0)) {
                uint32_t hw[16];
                nh_put_fast<WT, SS>(raw, sgrid, ssign, hw);
                uint4* d = reinterpret_cast<uint4*>(&wt[ur][32 * uj]);
#pragma unroll
                for (int k = 0; k < 4; ++k) d[k] = make_uint4(hw[4 * k], hw[4 * k + 1], hw[4 * k + 2], hw[4 * k + 3]);
                return;
            }
            uint32_t q[8];
            float s0, s1;
            convert<WT>(raw, sgrid, kv, q, s0, s1, ssign);
            const nh_h2 sa = {(_Float16) s0, (_Float16) s0};
            const nh_h2 sb = {(_Float16) (K16 ? s1 : s0), (_Float16) (K16 ? s1 : s0)};
            const _Float16 mh = (_Float16) (has_min(WT) ? s1 : 0.0f);
            const nh_h2 mn2 = {mh, mh};
            const nh_h2 off = {(_Float16) -1152.0f, (_Float16) -1152.0f};
            uint32_t hw[16];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint32_t u = q[k] ^ 0x80808080u;
                const uint32_t lo_p = __builtin_amdgcn_perm(0x64646464u, u, 0x07010700u);
                const uint32_t hi_p = __builtin_amdgcn_perm(0x64646464u, u, 0x07030702u);
                const nh_h2 sc = (K16 && k >= 4) ? sb : sa;
                const nh_h2 a0 = __builtin_bit_cast(nh_h2, lo_p) + off, a1 = __builtin_bit_cast(nh_h2, hi_p) + off;
                hw[2 * k] = __builtin_bit_cast(uint32_t, a0 * sc + mn2);
                hw[2 * k + 1] = __builtin_bit_cast(uint32_t, a1 * sc + mn2);
            }
            uint4* d = reinterpret_cast<uint4*>(&wt[ur][32 * uj]);
#pragma unroll
            for (int k = 0; k < 4; ++k) d[k] = make_uint4(hw[4 * k], hw[4 * k + 1], hw[4 * k + 2], hw[4 * k + 3]);
        };
        nw_barrier();
        if (tid < TP) {
            const int r = row0 + min(tid, nrows - 1);
            srow[tid] = GU ? src[r] : r;
        }
        uint32_t raw[raw_words(WT)] = {};
        load_unit<WT>(unit(0), sub(0), raw);
        nw_barrier();
        const uint4* bsrc = reinterpret_cast<const uint4*>(act + (size_t) srow[ur] * KD + 32 * uj);
        uint4 b0 = bsrc[0], b1 = bsrc[1], b2 = bsrc[2], b3 = bsrc[3];
        uint4* bdst = reinterpret_cast<uint4*>(&bt[ur][32 * uj]);
        put(raw);
        bdst[0] = b0; bdst[1] = b1; bdst[2] = b2; bdst[3] = b3;
        if (NS > 1) {
            load_unit<WT>(unit(1), sub(1), raw);
            b0 = bsrc[8]; b1 = bsrc[9]; b2 = bsrc[10]; b3 = bsrc[11];
        }
        const bool on = 64 * wn < nrows;
        nh_f8 acc[2][4];
#pragma unroll
        for (int mt = 0; mt < 2; ++mt)
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) acc[mt][nt] = nh_f8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll 1
        for (int s = 0; s < NS; ++s) {
            nw_barrier();
            if (on) {
#if STRATA_NH_COLSKIP
                const int ncol = min(4, (nrows - 64 * wn + 15) >> 4);
                if (ncol == 4) {
#endif
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const nh_h16 B0 = nh_ld(&bt[64 * wn + l16][16 * q]), B1 = nh_ld(&bt[64 * wn + 16 + l16][16 * q]);
                    const nh_h16 B2 = nh_ld(&bt[64 * wn + 32 + l16][16 * q]), B3 = nh_ld(&bt[64 * wn + 48 + l16][16 * q]);
                    const nh_h16 A0 = nh_ld(&wt[32 * wm + l16][16 * q]), A1 = nh_ld(&wt[32 * wm + 16 + l16][16 * q]);
                    acc[0][0] = nh_wmma(A0, B0, acc[0][0]);
                    acc[0][1] = nh_wmma(A0, B1, acc[0][1]);
                    acc[0][2] = nh_wmma(A0, B2, acc[0][2]);
                    acc[0][3] = nh_wmma(A0, B3, acc[0][3]);
                    acc[1][0] = nh_wmma(A1, B0, acc[1][0]);
                    acc[1][1] = nh_wmma(A1, B1, acc[1][1]);
                    acc[1][2] = nh_wmma(A1, B2, acc[1][2]);
                    acc[1][3] = nh_wmma(A1, B3, acc[1][3]);
                }
#if STRATA_NH_COLSKIP
                } else {
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const nh_h16 A0 = nh_ld(&wt[32 * wm + l16][16 * q]), A1 = nh_ld(&wt[32 * wm + 16 + l16][16 * q]);
#pragma unroll
                        for (int nt = 0; nt < 3; ++nt) {
                            if (nt < ncol) {
                                const nh_h16 Bn = nh_ld(&bt[64 * wn + 16 * nt + l16][16 * q]);
                                acc[0][nt] = nh_wmma(A0, Bn, acc[0][nt]);
                                acc[1][nt] = nh_wmma(A1, Bn, acc[1][nt]);
                            }
                        }
                    }
                }
#endif
            }
            if (s + 1 < NS) {
                nw_barrier();
                put(raw);
                bdst[0] = b0; bdst[1] = b1; bdst[2] = b2; bdst[3] = b3;
                if (s + 2 < NS) {
                    load_unit<WT>(unit(s + 2), sub(s + 2), raw);
                    b0 = bsrc[8 * (s + 2)]; b1 = bsrc[8 * (s + 2) + 1]; b2 = bsrc[8 * (s + 2) + 2]; b3 = bsrc[8 * (s + 2) + 3];
                }
            }
        }
        if constexpr (GU) {
            if (on) {
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        float hv[8];
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            float up = __int_as_float(__builtin_amdgcn_permlanex16(
                                __float_as_int(acc[mt][nt][i]), __float_as_int(acc[mt][nt][i]), 0x76543210u, 0xfedcba98u, false, false));
                            float gt = acc[mt][nt][i];
                            if constexpr (WT == T_NVFP4) { gt *= t_gate; up *= t_up; }
                            hv[i] = gt / (1.0f + __expf(-gt)) * up;
                        }
                        const int r = 64 * wn + 16 * nt + l16;
                        if (hi == 0 && r < nrows) {
                            uint32_t hw[4];
#pragma unroll
                            for (int j = 0; j < 4; ++j)
                                hw[j] = nh_pack(fminf(fmaxf(hv[2 * j], -65504.0f), 65504.0f),
                                                fminf(fmaxf(hv[2 * j + 1], -65504.0f), 65504.0f));
                            *reinterpret_cast<uint4*>(out + (size_t) (row0 + r) * kMoeFF + fb * 64 + 16 * wm + 8 * mt) =
                                make_uint4(hw[0], hw[1], hw[2], hw[3]);
                        }
                    }
            }
        } else {
            if (on) {
#pragma unroll
                for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        const int r = 64 * wn + 16 * nt + l16;
                        if (r < nrows) {
                            if constexpr (D16) {
                                _Float16* d16p = reinterpret_cast<_Float16*>(dm) + (size_t) (row0 + r) * kMoeEmbd + rbase + 32 * wm + 16 * mt + hi;
#pragma unroll
                                for (int i = 0; i < 8; ++i) {
                                    float v = acc[mt][nt][i];
                                    if constexpr (WT == T_NVFP4) v *= t_down;
                                    d16p[2 * i] = (_Float16) fminf(fmaxf(v, -65504.0f), 65504.0f);
                                }
                            } else {
                                float* d = dm + (size_t) (row0 + r) * kMoeEmbd + rbase + 32 * wm + 16 * mt + hi;
#pragma unroll
                                for (int i = 0; i < 8; ++i) {
                                    float v = acc[mt][nt][i];
                                    if constexpr (WT == T_NVFP4) v *= t_down;
                                    d[2 * i] = v;
                                }
                            }
                        }
                    }
            }
        }
    }
#else
    (void) b; (void) geo; (void) tb; (void) act; (void) src; (void) out; (void) dm;
    __builtin_trap();
#endif
}

template <int T, bool GU, bool D16 = false>
int nh_blocks_wgp() {
    static const int v = [] {
        hipFuncAttributes fa{};
        if (hipFuncGetAttributes(&fa, reinterpret_cast<const void*>(native_h11p_kernel<T, GU, D16>)) != hipSuccess || fa.numRegs <= 0) {
            (void) hipGetLastError();
            return 2;
        }
        const int lds = std::max<int>(1, (int) fa.sharedSizeBytes);
        const int waves = std::min(16, 1536 / ((fa.numRegs + 23) / 24 * 24));
        return std::max(1, std::min({3, 131072 / lds, waves / 2}));
    }();
    return v;
}

#include "moe_h12p_r9700.inc"

// STRATA_PF_F16=1 (gfx11): the other native formats on the F16 matrix cores - moe_f16_common.cuh's work item,
// staged activations and epilogues.  load_unit / convert decode each sub-block once into the weight tile in LDS (int8
// codes, the scales as half2), and each wave turns its own 16 rows into F16 before its products.  Gate/up rows 0..63
// are the item's gate rows, 64..127 its up rows; down rows are output rows.  The output differs from
// native_w11_kernel's (F16 products instead of int8 dots with float scales).
// gfx1151, IQ3_S / IQ4_NL, 16384 tokens x top 10 over 512 experts, one 128-expert launch (ms, native_w11_kernel ->
// this): gate/up 11.65 -> 9.87, down 6.11 -> 4.71; weights decoded to F16 in LDS (18 KB a block) were 9.83 and 5.71.
template <int WT, bool GU, int BN, bool D16 = false>
__global__ void __launch_bounds__(f16::THREADS)
native_f16_kernel(const Batch b, const NativeGeom geo, const Tables tb, const uint8_t* __restrict__ act,
                  const int32_t* __restrict__ src, uint8_t* __restrict__ out, float* __restrict__ dm) {
#if STRATA_F16_DEVICE
    // (moe_fused_iq.cu has its own THREADS and AB: the f16 names are qualified where they collide)
    using namespace f16;
    constexpr int NS = (GU ? GU_ROWS_K : D_ROWS_K) / 64;  // 64-value stages along K
    constexpr int NFB = GU ? GU_NFB : D_NFB;
    constexpr int RW = raw_words(WT);
    constexpr int BS = block_bytes(WT);
    constexpr bool K16 = per16(WT);
    constexpr int GB = grid_bytes(WT) > 0 ? grid_bytes(WT) : 16;
    constexpr int SGN = (WT == T_IQ2_XXS || WT == T_IQ2_XS || WT == T_IQ2_S || WT == T_IQ3_XXS || WT == T_IQ3_S)
                            ? sign_entries(WT) : 1;
    constexpr int WLD8 = 80;   // bytes per weight row: 64 int8 codes + 16 (rows 80 bytes apart spread a fragment read)
    constexpr int W_BYTES = ROWS * WLD8 + 2 * ROWS * 4;   // the codes, then the (s0, s1) half2 per row and sub-block
    constexpr int STAGE_BYTES = W_BYTES + ActStage<BN>::BYTES;
    static_assert(GU_EPI_BYTES <= STAGE_BYTES && D_EPI_BYTES <= STAGE_BYTES, "the epilogues fit the stage");
    __shared__ __align__(16) uint8_t lds[STAGE_BYTES];
    __shared__ __align__(16) uint8_t sgrid[GB];
    __shared__ __align__(16) uint4 ssign[SGN];
    __shared__ int srow[BN];
    uint8_t* s_w = lds;
    auto* s_sc = reinterpret_cast<uint32_t*>(lds + ROWS * WLD8);
    auto* s_act = reinterpret_cast<uint4*>(lds + W_BYTES);
    const int tid = threadIdx.x, wave = tid >> 5, sub_lane = tid & 15;

    int fb, e, row0, nrows;
    if (!work_item<BN, NFB>(b, tb.ts, tb.tiles, tb.off, blockIdx.x, fb, e, row0, nrows)) return;
    if constexpr (grid_bytes(WT) > 0) {
        const uint32_t* gs = (const uint32_t*) grid_src<WT>();
        for (int i = tid; i < grid_bytes(WT) / 4; i += f16::THREADS) ((uint32_t*) sgrid)[i] = gs[i];
    }
    if constexpr (SGN > 1) {
        for (int i = tid; i < SGN; i += f16::THREADS) ssign[i] = sign_entry(i, SGN == 128);
    }
    uint32_t kv[4] = {0, 0, 0, 0};
    if constexpr (WT == T_IQ4_XS || WT == T_IQ4_NL) {
#pragma unroll
        for (int k = 0; k < 16; ++k) kv[k >> 2] |= (uint32_t) (uint8_t) kvalues_iq4nl[k] << (8 * (k & 3));
    }
    const int live_tiles = (nrows + 15) / 16;
    const uint8_t* blob = b.blob[e - b.e0];
    if (tid < BN) srow[tid] = tid < nrows ? (GU ? src[row0 + tid] : row0 + tid) : -1;   // tokens; H by routed row
    __syncthreads();

    const int ur = tid >> 1, uj = tid & 1;   // this thread's decode unit: weight-tile row ur, sub-block uj of a stage
    const uint8_t* wrow = GU ? blob + (ur >= 64 ? geo.up_off : 0) + (size_t) (fb * 64 + (ur & 63)) * geo.gu_row
                             : blob + geo.down_off + (size_t) (fb * ROWS + ur) * geo.d_row;
    constexpr bool KQD256 = !GU && WT == T_Q6_K && D_ROWS_K % 256 == 0;
    const auto unit = [&](int s) -> const uint8_t* {
        if (GU || KQD256) return wrow + (s >> 2) * BS;
        return (WT == T_IQ4_NL || WT == T_Q5_0 || WT == T_Q8_0) ? wrow + (2 * s + uj) * BS : wrow + s * BS;
    };
    const auto sub = [&](int s) { return (GU || KQD256) ? 2 * (s & 3) + uj : uj; };
    uint32_t raw[RW];
    ActStage<BN> as;
    as.init(act, GU ? GU_ACT_LD : H_LD, srow, tid);
    const auto fetch_stage = [&](int s) {
        load_unit<WT>(unit(s), sub(s), raw);
        as.fetch(s);
    };
    // the sub-block as int8 codes and its scales into the weight tile
    const auto commit_stage = [&]() {
        uint32_t q[8];
        float s0, s1;
        convert<WT, RW>(raw, sgrid, kv, q, s0, s1, ssign);
        uint4* d = reinterpret_cast<uint4*>(s_w + ur * WLD8 + 32 * uj);
        d[0] = make_uint4(q[0], q[1], q[2], q[3]);
        d[1] = make_uint4(q[4], q[5], q[6], q[7]);
        s_sc[uj * ROWS + ur] = __builtin_bit_cast(uint32_t, __floats2half2_rn(s0, K16 ? s1 : s0));
        as.commit(s_act);
    };
    v8f acc[BN / 16];
#pragma unroll
    for (int j = 0; j < BN / 16; ++j) acc[j] = v8f{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    // int8 codes to F16 per wave (gufo's Q8_0 decode): the sign bit flipped carries q + 128, a byte permute makes it
    // the mantissa of 1024 (exact), minus 1152 is q, then one packed multiply by the sub-block's scale
    const __half2 magic = __floats2half2_rn(-1152.0f, -1152.0f), zero2 = __floats2half2_rn(0.0f, 0.0f);
    const auto compute_stage = [&]() {
        const int row = wave * 16 + sub_lane;
        const uint4* wp = reinterpret_cast<const uint4*>(s_w + row * WLD8);
#pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
            const uint4 c0 = wp[2 * kb], c1 = wp[2 * kb + 1];
            const __half2 sc = __builtin_bit_cast(__half2, s_sc[kb * ROWS + row]);
            const __half2 sc0 = __low2half2(sc), sc1 = __high2half2(sc);
            const uint32_t words[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
            uint32_t hw[16];
#pragma unroll
            for (int i = 0; i < 8; ++i) {   // values 4i .. 4i + 3 (s0: values 0-15, s1: 16-31)
                const uint32_t c = words[i] ^ 0x80808080u;
                const uint32_t p0 = __builtin_amdgcn_perm(c, 0x64646464u, 0x01050004u);
                const uint32_t p1 = __builtin_amdgcn_perm(c, 0x64646464u, 0x03070206u);
                const __half2 s2 = i < 4 ? sc0 : sc1;
                hw[2 * i] = __builtin_bit_cast(uint32_t, __hfma2(__hadd2(__builtin_bit_cast(__half2, p0), magic), s2, zero2));
                hw[2 * i + 1] = __builtin_bit_cast(uint32_t, __hfma2(__hadd2(__builtin_bit_cast(__half2, p1), magic), s2, zero2));
            }
            v16h a_lo, a_hi;
            __builtin_memcpy(&a_lo, &hw[0], 32);
            __builtin_memcpy(&a_hi, &hw[8], 32);
            mma_tiles<BN>(acc, a_lo, a_hi, s_act, kb, sub_lane, live_tiles);
        }
    };
    fetch_stage(0);
    for (int s = 0; s < NS; ++s) {
        commit_stage();
        __syncthreads();
        if (s + 1 < NS) fetch_stage(s + 1);
        compute_stage();
        __syncthreads();
    }
    if constexpr (GU) gu_epilogue<BN>(acc, lds, tid, live_tiles, nrows, row0, fb, out);
    else down_epilogue<BN, D16>(acc, lds, tid, live_tiles, nrows, row0, fb, dm);
#else
    (void) b; (void) geo; (void) tb; (void) act; (void) src; (void) out; (void) dm;
    __builtin_trap();
#endif
}
#endif  // __HIPCC__

unsigned blocks(int64_t n, int per) { return (unsigned) ((n + per - 1) / per); }

// per device: whether every kernel here runs (sm_80+, device code in this build, fits), and their occupancy
struct DevInfo {
    bool done = false, ok = false;
    bool g1151 = false; // gfx1151 (Strix Halo): Q8_0 down layers on the F16 kernel by default (q8d_f16_default)
    bool g11_wmma = false; // gfx1100..gfx1151 (incl. gfx1103 780M & gfx1150 Strix Point): RDNA3/3.5 matrix-core targets
    bool w12 = false;   // gfx12 (RDNA4): the native kernels only - the Q2_0 pack's (moe_fused.cu) are not ported there
    bool g11 = false;   // gfx1100 / gfx1101 / gfx1102 (RDNA3 cards): the trellis pairs by fused_tq_hip::g11_on (#6067)
    bool g1103 = false; // the Radeon 780M: the trellis pairs only with STRATA_PF_TQ_G11=1 (fused_tq_hip::g1103_on)
    bool t75 = false;   // Turing (STRATA_PF_FUSED_SM75): the Q2_0 / Q2_0 layers only (what was set up and checked there)
    unsigned t75_set = 0, t75_w4 = 0;   // Turing: the i-quant gate/up and IQ4_NL down instances set up (t75_bit), and those whose 64-row (WW 4) instance fits 64 KB too
    bool q2n = false;   // sm_80+ with STRATA_PF_FUSED_Q2N=1: the native Q2_0 pack's Q2_0 gate/up is set up as well (opt-in)
    bool s120 = false;  // compute capability 12.0 (sm120_series.hpp): the default for the formats measured there
    bool s121 = false;  // GB10 (sm_121, DGX Spark): 128-row tiles win from 65,536 routed rows a launch up (pick_ww)
    bool s86 = false;   // the sm_86 rule class, compute capability 8.0 / 8.6 / 8.9 (RTX A6000 / A40 / RTX 3090 class; A100 and RTX 40 since 11-12): the same default as s120 with 80+ SMs (STRATA_PF_FUSED_SM86=0 off)
    bool s120_mid_all = false;   // sm_120 with 150+ SMs takes the mid rule of the 100-149 SM cards (fused_tile::Card::mid_all; STRATA_PF_S120_MID_ALL)
    int sms = 0, occ = 1;
    int occ_nt = 0;     // blocks per multiprocessor of the NT = 256 kernels (0: not set up)
    int occ_nt_type[64][2] = {};   // opt-in: queried blocks/SM of each (ggml type id, gate/up) NT=256 instance
    bool ws = false;    // STRATA_PF_FUSED_WS: the warp-specialized kernels are set up
#if !defined(__HIPCC__)
    bool q50 = false;   // sm_80+ with STRATA_PF_FUSED_Q50=1: the Q5_0 down kernels are set up (opt-in, phase 4 step 1)
    int occ_q50 = 1;
    bool iq4xs_d = false; // sm_80+ (D_ROWS_K % 256 == 0): IQ4_XS down kernels are set up
    int occ_iq4xs_d = 1;    // their blocks per multiprocessor (kept apart, so the other formats' grids do not change)
    bool kq = false;    // the K-quant kernels (Q4_K / Q5_K gate/up, Q5_1 / Q8_0 down) are set up: by default on the cards of fused_tile::kq_takes, STRATA_PF_FUSED_KQ=1 on any sm_80+ card, =0 off
    int occ_kq = 1;     // their blocks per multiprocessor (their own, as occ_q50)
    bool kq8 = false;   // with kq: the Q8_0 down kernels are set up too (A2; UD-Q4_K_XL's five Q8_0-down layers)
    int occ_kq8 = 1;
    bool kqd = false;   // with kq: the Q5_K / Q6_K down kernels are set up too (kKqDownGeo only: Qwen4's UD-Q4_K_XL, STRATA_PF_FUSED_KQD)
    int occ_kqd5 = 1, occ_kqd6 = 1;   // their blocks per multiprocessor (the Q5_K and the Q6_K down's own)
    int occ_iq_down = 0;  // minimum occupancy of both tile sizes across the signed IQ downs
#ifdef STRATA_Q4_OPT
    int occ_nt_iq_down = 0;  // blocks/SM for NT=256 WideBatch signed IQ down kernels (STRATA_QWEN4_PF_MOE_GROUPED=1)
    int occ_f16a = 0;        // blocks/SM for pure FP16-activation WideBatch IQ kernels (STRATA_QWEN4_PF_MOE_GROUPED=1)
    int occ_f16a_opt = 0;    // min blocks/SM for swizzled F16A kernels (STRATA_QWEN4_PF_F16A_OPT=1)
    int occ_f16a_opt_type[64][2] = {}; // per-format [type][GU] blocks/SM so 2-CTA formats never throttle to 1
    int occ_f16a_fast = 0;   // min blocks/SM for 2-CTA/SM 0-ULP F16A fast kernels (STRATA_QWEN4_PF_F16A_FAST=1)
    int occ_f16a_fast_type[64][2] = {};
    int occ_f16a_i8tc = 0;   // min blocks/SM for 2-CTA/SM INT8-TC F16A kernels (STRATA_QWEN4_PF_F16A_FAST=2)
    int occ_f16a_i8tc_type[64][2] = {};
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    int occ_f16a_i8tc_async = 0; // min blocks/SM for swizzled async-pipe FP8-TC F16A kernels (STRATA_QWEN4_PF_MOE_ASYNC_PIPE=1)
    int occ_f16a_i8tc_async_type[64][2] = {};
    int occ_kscalar_fp8_sync = 0;  // min blocks/SM for K-scalar FP8 E4M3 sync kernels (STRATA_QWEN4_PF_MOE_KSCALAR_FP8=1)
    int occ_kscalar_fp8_async = 0; // min blocks/SM for K-scalar FP8 E4M3 async kernels (STRATA_QWEN4_PF_MOE_KSCALAR_FP8=1)
    int occ_kscalar_i8tc = 0;      // min blocks/SM for sm_80+ K-scalar INT8 TC kernels (STRATA_QWEN4_PF_MOE_KSCALAR_I8TC=1)
    int occ_kscalar_i8tc_type[64][2] = {};
    int occ_kscalar_i8tc_tr128 = 0; // min blocks/SM for sm_80+ paired TR=128 blk32 INT8 TC (STRATA_QWEN4_PF_MOE_KSCALAR_TR128=1)
    int occ_kscalar_i8tc_tr128_type[64][2] = {};
    int occ_iq3_i8tc_tr128 = 0;     // min blocks/SM for sm_80+ NT=512 TR=128 Q8_64 IQ3_XXS/IQ3_S INT8 TC (STRATA_QWEN4_PF_MOE_IQ3_I8TC=1)
    int occ_iq3_i8tc_tr128_type[64][2] = {};
    int occ_iq_int8_2cta = 0;       // min blocks/SM for sm_80+ NT=256 (2 CTA/SM) TR=128 WR=64 Q8_256_BFP IQ INT8 TC (STRATA_QWEN4_PF_IQ_INT8_2CTA=1)
    int occ_iq_int8_2cta_type[64][2] = {};
    int occ_f16a_iq1m_async = 0;    // blocks/SM for sm_89+ IQ1_M e4m3 async GU kernel (STRATA_QWEN4_PF_MOE_IQ1M_FUSED=1)
    int occ_f16a_i8tc_async_dm16_type[64] = {};     // blocks/SM for sm_89+ DM16 FP16-down E4M3 async kernels (STRATA_PF_DM16=1)
    int occ_f16a_e4m3_fp16acc = 0;  // min blocks/SM for sm_89+ 660.6 TFLOPS FP16-accum E4M3 async IQ kernels (STRATA_QWEN4_PF_E4M3_FP16ACC=1)
    int occ_f16a_e4m3_fp16acc_type[64][2] = {};
#endif
    int occ_f16a_smallm = 0; // min blocks/SM for small-M register-LUT F16A kernels (STRATA_QWEN4_DECODE_MOE_FUSED_IQ=1|2)
    int occ_f16a_exact = 0;  // min blocks/SM for exact M in [2,16] HMMA+__expf F16A kernels (STRATA_QWEN4_DECODE_MOE_FUSED_IQ=1)
    int occ_f16a_smallm_type[64][2] = {};
#endif
    bool kqd4 = false;  // the Q4_K down kernel is set up too (UD-IQ4_XS: an IQ4_XS gate/up with a Q4_K down; kKqDownGeo, STRATA_PF_FUSED_KQD)
    int occ_kqd4 = 1;
    bool q8d = false;   // sm_80+ with STRATA_PF_FUSED_Q8D=1: the same Q8_0 down kernels behind an i-quant gate/up (opt-in, phase 4; their occupancy is occ_kq8)
    bool q8gu = false;  // sm_80+ with STRATA_PF_FUSED_Q8GU=1: the Q8_0 gate/up kernels, and the Q8_0 down ones behind them (opt-in, phase 4)
    int occ_q8gu = 1;   // the Q8_0 gate/up kernels' blocks per multiprocessor (the down keeps occ_kq8)
    bool q6k = false;   // sm_80+ with STRATA_PF_FUSED_Q6K=1: the Q6_K gate/up kernels, and the Q8_0 down ones behind them (opt-in, phase 4)
    int occ_q6k = 1;    // the Q6_K gate/up kernels' blocks per multiprocessor (the down keeps occ_kq8)
    bool tq = false;    // the trellis kernels (TQK6 / TQ2_T gate/up, TQK7 / TQ2_T down) are set up: by default on sm_86 with 80+ SMs, STRATA_PF_FUSED_TQ=1 on any sm_80+ (fused_tq_default.hpp)
    int occ_tq_gu = 1, occ_tq_d = 1;   // their blocks per multiprocessor (their own)
    bool nvfp4 = false; // the NVFP4 kernels (gate/up and down) are set up on this sm_80+ card (whether a layer takes them: native_supported)
    int occ_nvfp4_gu = 1, occ_nvfp4_d = 1;   // their blocks per multiprocessor (their own)
    bool dm16_q5k = false, dm16_q6k = false, dm16_q4k = false;
#endif
};
std::mutex g_mu;
DevInfo g_dev[32];

// nvcc before 12.1 caps kernel parameters at 4096 bytes; the WideBatch kernels (STRATA_PF_FUSED_NT=256 / _F16 / _WS,
// all opt-in) take 4216, so such a build leaves them out and their setup reports them unavailable
#if !defined(__HIPCC__) && defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ < 12 || (__CUDACC_VER_MAJOR__ == 12 && __CUDACC_VER_MINOR__ < 1))
#define STRATA_PF_WIDE_PARAMS 0
#else
#define STRATA_PF_WIDE_PARAMS 1
#endif

#if !defined(__HIPCC__)
// the activation stages of native_kernel on the current device: its ASTAGES_DEV (2 below sm_80)
int host_astages() {
    static int per[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return ASTAGES; }
    if (!per[dev]) {
        int major = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        per[dev] = strata::cc_major_of(major) < 8 ? 2 : ASTAGES;
    }
    return per[dev];
}
// STRATA_PF_FUSED_Q50 on CUDA: "1" sets the Q5_0 down kernels up (dev_info) and lets native_supported take the Q5_0-down layers on
// any sm_80+ card; anything else (unset, "0") keeps those layers on the dequantize + FP16 GEMM path (the default)
bool q50_cuda_requested() {
    static const bool on = [] { const char* v = std::getenv("STRATA_PF_FUSED_Q50"); return v != nullptr && v[0] == '1'; }();
    return on;
}
// STRATA_PF_FUSED_Q8D on CUDA: "1" sets the Q8_0 down kernels up (dev_info) and lets native_supported take a Q8_0 down behind an i-quant
// gate/up (the pinned UD-IQ4_XS: IQ3_S / Q8_0 in 4 layers, IQ4_XS / Q8_0 in 1) on any sm_80+ card; anything else keeps those layers on MMQ
bool q8d_cuda_requested() {
    static const bool on = [] { const char* v = std::getenv("STRATA_PF_FUSED_Q8D"); return v != nullptr && v[0] == '1'; }();
    return on;
}
// STRATA_PF_FUSED_Q8GU on CUDA: "1" sets the Q8_0 gate/up kernels up (dev_info) and lets native_supported take a Q8_0 gate/up with a Q8_0
// down (the Q8_0 set's 48 layers, UD-Q6_K_XL's one Q8_0 layer) on any sm_80+ card; anything else keeps those layers on MMQ
bool q8gu_cuda_requested() {
    static const bool on = [] { const char* v = std::getenv("STRATA_PF_FUSED_Q8GU"); return v != nullptr && v[0] == '1'; }();
    return on;
}
// STRATA_PF_FUSED_Q6K on CUDA: "1" sets the Q6_K gate/up kernels up (dev_info) and lets native_supported take a Q6_K gate/up with a Q8_0
// down (UD-Q6_K_XL's 47 layers, UD-Q5_K_XL's one Q6_K layer) on any sm_80+ card; anything else keeps those layers on MMQ
bool q6k_cuda_requested() {
    static const bool on = [] { const char* v = std::getenv("STRATA_PF_FUSED_Q6K"); return v != nullptr && v[0] == '1'; }();
    return on;
}
// STRATA_PF_FUSED_TQ on CUDA (the rule is include/strata/prefill/fused_tq_default.hpp, pinned by tests/prefill/fused_tq_default_test.cpp): unset = the trellis kernels are
// set up (dev_info) and native_supported takes Gyro-S's TQK6 / TQK7 layers on a card of the sm_86 class (compute capability 8.6, and 8.0 / 8.9 since 11-12; fused_tile::s86_class) with 80+ SMs (RTX A6000 class; the A6000 gate series is
// Gyro-S); "1" takes them on any sm_80+ card, and Gyro-M's TQ2_T / TQ2_T layers too (no gate series: they are never taken by default); any other value ("0") and every other card: MMQ.  The Hadamard rotations of a folded layer run inside
// experts_native (set_down_rotation), the gate/up input arrives rotated.
int tq_env() {
    static const int v = strata::prefill::fused_tq::env_value();
    return v;
}
[[maybe_unused]] bool kq_on();   // STRATA_PF_FUSED_KQ (below): the HIP builds' reading of the switch (the CUDA builds decide in dev_info with fused_tile::kq_takes)
template <int T, bool GU, int WW, int NT = THREADS, bool F16 = false> bool setup_ww(int& occ, int* own = nullptr) {
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, native_kernel<T, GU, WW, NT, F16>) != cudaSuccess || fa.ptxVersion < 75) return false;
    const size_t sm = smem_bytes(T, WW, host_astages(), NT, F16, GU);
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    {   // the block's shared memory on the card as the code sees it (STRATA_EMULATE_CC=75 on a bigger card: 64 KB, so the Turing set-up does not accept what a real Turing card refuses)
        int optin = 0;
        if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess && sm > (size_t) strata::smem_optin_of(optin)) return false;
    }
    if (cudaFuncSetAttribute(native_kernel<T, GU, WW, NT, F16>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm) != cudaSuccess)
        return false;
    int o = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, native_kernel<T, GU, WW, NT, F16>, NT, sm) != cudaSuccess || o < 1)
        return false;
    // Legal hardware limits only: 128 regs x 256 threads x 2 blocks = 65,536 fits the sm_89 register file exactly.
    int max_regs_block = 0, max_regs_sm = 0;
    if (cudaDeviceGetAttribute(&max_regs_block, cudaDevAttrMaxRegistersPerBlock, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&max_regs_sm, cudaDevAttrMaxRegistersPerMultiprocessor, dev) != cudaSuccess)
        return false;
    if ((int64_t) fa.numRegs * NT > max_regs_block || (int64_t) o * fa.numRegs * NT > max_regs_sm)
        return false;
    if (own != nullptr) *own = o;
    occ = std::min(occ, o);
    return true;
}
template <int T, bool GU> bool setup_one(int& occ) { return setup_ww<T, GU, 4>(occ) && setup_ww<T, GU, 2>(occ); }
#if !defined(__HIPCC__)
template <int T, int WW> bool setup_dm16_ww() {
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, native_kernel_dm16<T, WW>) != cudaSuccess || fa.ptxVersion < 75) {
        (void) cudaGetLastError();
        return false;
    }
    const size_t sm = smem_bytes(T, WW, host_astages(), THREADS, false, false);
    int dev = 0, optin = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess && sm > (size_t) strata::smem_optin_of(optin)) return false;
    if (cudaFuncSetAttribute(native_kernel_dm16<T, WW>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    int o = 0;
    const bool ok = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, native_kernel_dm16<T, WW>, THREADS, sm) == cudaSuccess && o >= 1;
    if (!ok) (void) cudaGetLastError();
    return ok;
}
template <int T> bool setup_dm16() { return setup_dm16_ww<T, 4>() && setup_dm16_ww<T, 2>(); }
#else
template <int T> bool setup_dm16() { return false; }
#endif
// Turing: one i-quant instance pair.  The 128-row (WW 2) instance must fit and be set up; the 64-row one (WW 4: 256 weight rows, about 6 KB more shared memory) only if it fits 64 KB too.
// A format not in kT75Formats is left out.  A failed WW 2 set-up leaves occ as it was.
template <int T, bool GU> void t75_setup(DevInfo& d, int& occ) {
    if ((kT75Formats & t75_bit(T, GU)) == 0) return;
    int o = occ;
    if (!setup_ww<T, GU, 2>(o)) return;
    int o4 = o;
    if (setup_ww<T, GU, 4>(o4)) { d.t75_w4 |= t75_bit(T, GU); o = o4; }
    occ = o;
    d.t75_set |= t75_bit(T, GU);
}
// STRATA_PF_FUSED_NT=256 (sm_80+, opt-in): the 256-thread kernels (native_kernel's NT)
// STRATA_PF_FUSED_F16=1 (sm_80+, opt-in, changes the output at rounding level): the NT = 256 kernels' F16 products
bool f16c_requested() {
    static const bool on = [] { const char* v = std::getenv("STRATA_PF_FUSED_F16"); return v != nullptr && v[0] == '1'; }();
    return on;
}
bool nt256_requested() {
    static const bool on = [] { const char* v = std::getenv("STRATA_PF_FUSED_NT"); return v != nullptr && std::atoi(v) == 256; }();
    return on || f16c_requested();
}
bool ws_requested() {
    static const bool on = [] { const char* v = std::getenv("STRATA_PF_FUSED_WS"); return v != nullptr && v[0] == '1'; }();
    return on;
}
bool per_format_occ_requested() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PF_FUSED_PER_FORMAT_OCC");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}
template <int T, bool GU> bool setup_ws() {
#if !STRATA_PF_WIDE_PARAMS
    return false;
#else
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, native_ws_kernel<T, GU>) != cudaSuccess || fa.ptxVersion < 80) return false;
    if (cudaFuncSetAttribute(native_ws_kernel<T, GU>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) ws_smem_bytes(T)) !=
        cudaSuccess) return false;
    int o = 0;
    return cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, native_ws_kernel<T, GU>, WS_THREADS, ws_smem_bytes(T)) == cudaSuccess && o >= 1;
#endif
}
template <int T, bool GU> bool setup_nt(int& occ, DevInfo* d = nullptr) {
#if !STRATA_PF_WIDE_PARAMS
    (void) occ;
    (void) d;
    return false;
#else
    int own = 1 << 20;
    const bool ok = f16c_requested() ? setup_ww<T, GU, 2, 256, true>(occ, &own)
                                     : setup_ww<T, GU, 2, 256>(occ, &own);
    if (ok && d != nullptr && per_format_occ_requested() && T >= 0 && T < 64)
        d->occ_nt_type[T][GU ? 1 : 0] = own;
    return ok;
#endif
}
#ifdef STRATA_Q4_OPT
inline bool q4_pf_moe_grouped() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_QWEN4_PF_MOE_GROUPED");
        return v != nullptr && v[0] == '1';
    }();
    return on;
}
inline bool q4_pf_f16a_opt() {
    const char* v = std::getenv("STRATA_QWEN4_PF_F16A_OPT");
    return strata::core::q4_opt_enabled() && v != nullptr && v[0] == '1' && v[1] == '\0';
}
inline int q4_pf_f16a_fast() {
    const char* v = std::getenv("STRATA_QWEN4_PF_F16A_FAST");
    if (!strata::core::q4_opt_enabled() || v == nullptr || v[0] == '\0') return 0;
    const int m = std::atoi(v);
    return (m >= 0 && m <= 2) ? m : 0;
}
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
inline bool q4_pf_moe_async_pipe() {
    const char* v = std::getenv("STRATA_QWEN4_PF_MOE_ASYNC_PIPE");
    return strata::core::q4_opt_enabled() && v != nullptr && v[0] == '1' && v[1] == '\0';
}
inline bool q4_pf_moe_kscalar_fp8() {
    const char* v = std::getenv("STRATA_QWEN4_PF_MOE_KSCALAR_FP8");
    return strata::core::q4_opt_enabled() && v != nullptr && v[0] == '1' && v[1] == '\0';
}
inline bool q4_pf_moe_kscalar_i8tc() {
    const char* v = std::getenv("STRATA_QWEN4_PF_MOE_KSCALAR_I8TC");
    return strata::core::q4_opt_enabled() && v != nullptr && v[0] == '1' && v[1] == '\0';
}
inline bool q4_pf_moe_kscalar_tr128() {
    const char* v = std::getenv("STRATA_QWEN4_PF_MOE_KSCALAR_TR128");
    return strata::core::q4_opt_enabled() && v != nullptr && v[0] == '1' && v[1] == '\0';
}
inline bool q4_pf_moe_iq1m_fused() {
    const char* v = std::getenv("STRATA_QWEN4_PF_MOE_IQ1M_FUSED");
    return strata::core::q4_opt_enabled() && v != nullptr && v[0] == '1' && v[1] == '\0';
}
inline int q4_pf_moe_iq3_i8tc_mode() {
    const char* v = std::getenv("STRATA_QWEN4_PF_MOE_IQ3_I8TC");
    if (!strata::core::q4_opt_enabled() || v == nullptr || v[0] == '\0' || v[1] != '\0') return 0;
    if (v[0] == '1') return 1;  // prefill: active at T >= 64 (respects small-M decode when STRATA_QWEN4_DECODE_MOE_FUSED_IQ is on)
    if (v[0] == '2') return 2;  // force all T >= 1 (odd-tail parity / microbench)
    return 0;
}
inline bool q4_pf_moe_iq3_i8tc() {
    return q4_pf_moe_iq3_i8tc_mode() > 0;
}
inline int q4_pf_iq_int8_2cta_mode() {
    const char* v = std::getenv("STRATA_QWEN4_PF_IQ_INT8_2CTA");
    if (!strata::core::q4_opt_enabled() || v == nullptr || v[0] == '\0' || v[1] != '\0') return 0;
    if (v[0] == '1') return 1;  // prefill: active at T >= 64 (respects small-M decode when STRATA_QWEN4_DECODE_MOE_FUSED_IQ is on)
    if (v[0] == '2') return 2;  // force all T >= 1 (odd-tail parity / microbench)
    return 0;
}
inline bool q4_pf_iq_int8_2cta() {
    return q4_pf_iq_int8_2cta_mode() > 0;
}
inline int q4_pf_e4m3_fp16acc_mode() {
    const char* v = std::getenv("STRATA_QWEN4_PF_E4M3_FP16ACC");
    if (!strata::core::q4_opt_enabled() || v == nullptr || v[0] == '\0' || v[1] != '\0') return 0;
    if (v[0] == '1') return 1;  // prefill: active at T >= 256 (matching E4M3_ASYNC / IQ1M_FUSED)
    if (v[0] == '2') return 2;  // force all T >= 1 (odd-tail parity / microbench)
    return 0;
}
inline bool q4_pf_e4m3_fp16acc() {
    return q4_pf_e4m3_fp16acc_mode() > 0;
}
inline int64_t q4_e4m3_fp16acc_min_t() {
    return q4_pf_e4m3_fp16acc_mode() == 2 ? 1 : 256;
}
__host__ __device__ constexpr bool q4_e4m3_fp16acc_iq_type(int t) {
    return t == T_IQ3_XXS || t == T_IQ3_S || t == T_IQ2_XXS || t == T_IQ2_XS || t == T_IQ2_S || t == T_IQ1_M;
}
__host__ __device__ constexpr bool q4_iq3_i8tc_type(int t) {
    return t == T_IQ3_XXS || t == T_IQ3_S;
}
inline int q4_decode_moe_fused_iq_mode();
inline int64_t q4_iq3_i8tc_min_t() {
    const int m = q4_pf_moe_iq3_i8tc_mode();
    if (m == 2) return 1;
    const int dec = q4_decode_moe_fused_iq_mode();
    if (dec == 1) return 128;
    if (dec == 2) return 161;
    return 64;
}
inline int64_t q4_iq_int8_2cta_min_t() {
    const int m = q4_pf_iq_int8_2cta_mode();
    if (m == 2) return 1;
    const int dec = q4_decode_moe_fused_iq_mode();
    if (dec == 1) return 128;
    if (dec == 2) return 161;
    return 64;
}
#if (defined(__GNUC__) || defined(__clang__)) && !defined(_WIN32)
inline int q4_pf_active_decodes() noexcept {
    return (&::_ZN6strata7prefill4Gemm14active_decodesEv != nullptr)
        ? ::_ZN6strata7prefill4Gemm14active_decodesEv() : 0;
}
#else
inline int q4_pf_active_decodes() noexcept { return 0; }
#endif
inline int q4_pf_moe_preempt_nonpersistent_mode() {
    const char* v = std::getenv("STRATA_PF_MOE_PREEMPT_NONPERSISTENT");
    if (!strata::core::q4_opt_enabled() || v == nullptr || v[0] == '\0' || v[1] != '\0') return 0;
    if (v[0] == '1') return 1;  // auto: non-persistent 1-tile-per-CTA when active_decodes >= 1
    if (v[0] == '2') return 2;  // force: always non-persistent (parity / microbench)
    return 0;
}
inline bool q4_pf_moe_preempt_active() {
    const int m = q4_pf_moe_preempt_nonpersistent_mode();
    if (m <= 0) return false;
    return (m == 2) || (q4_pf_active_decodes() >= 1);
}
inline int64_t q4_pf_moe_kscalar_min_t() {
    const int64_t dflt = q4_pf_moe_kscalar_tr128() ? 64 : 256;
    const char* v = std::getenv("STRATA_QWEN4_PF_MOE_KSCALAR_MIN_T");
    if (v == nullptr || v[0] == '\0') return dflt;
    char* end = nullptr;
    const long long parsed = std::strtoll(v, &end, 10);
    if (end == v || *end != '\0' || parsed < 0) return dflt;
    return (int64_t) parsed;
}
inline bool q4_kscalar_i8tc_pair_active(int gu_type, int d_type, const DevInfo& d) {
    if constexpr (!kKqDownGeo) return false;
    const bool tr128_ok = q4_pf_moe_kscalar_tr128() && d.occ_kscalar_i8tc_tr128 > 0;
    const bool tr64_ok = q4_pf_moe_kscalar_i8tc() && d.occ_kscalar_i8tc > 0;
    return (tr128_ok || tr64_ok) && !d.ws &&
           q4_kscalar_fp8_type(gu_type) && q4_kscalar_fp8_type(d_type);
}
inline bool q4_iq3_i8tc_pair_active(int gu_type, int d_type, const DevInfo& d) {
    if constexpr (!kKqDownGeo) return false;
    return q4_pf_moe_iq3_i8tc() && !d.ws && d.occ_iq3_i8tc_tr128 > 0 &&
           q4_iq3_i8tc_type(gu_type) && q4_iq3_i8tc_type(d_type);
}
inline bool q4_iq_int8_2cta_pair_active(int gu_type, int d_type, const DevInfo& d) {
    if constexpr (!kKqDownGeo) return false;
    return q4_pf_iq_int8_2cta() && !d.ws && d.occ_iq_int8_2cta > 0 &&
           q4_iq_int8_2cta_gu_type(gu_type) && q4_iq_int8_2cta_d_type(d_type) &&
           gu_type >= 0 && gu_type < 64 && d.occ_iq_int8_2cta_type[gu_type][1] > 0 &&
           d_type >= 0 && d_type < 64 && d.occ_iq_int8_2cta_type[d_type][0] > 0;
}
inline bool q4_kscalar_fp8_pair_active(int gu_type, int d_type, const DevInfo& d) {
    if constexpr (!kKqDownGeo) return false;
    return q4_pf_moe_kscalar_fp8() && !d.ws && d.occ_kscalar_fp8_sync > 0 &&
           q4_kscalar_fp8_type(gu_type) && q4_kscalar_fp8_type(d_type);
}
inline bool q4_iq1m_fused_pair_active(int gu_type, int d_type, const DevInfo& d) {
    if constexpr (!kKqDownGeo) return false;
    return q4_pf_moe_iq1m_fused() && !d.ws && d.occ_f16a_iq1m_async > 0 &&
           strata::prefill::fused_tile::default_gate_format_opt(gu_type, true) && gu_type == T_IQ1_M &&
           iq_down_format(d_type) && d_type >= 0 && d_type < 64 && d.occ_f16a_i8tc_async_type[d_type][0] > 0;
}
inline bool q4_e4m3_fp16acc_pair_active(int gu_type, int d_type, const DevInfo& d) {
    if constexpr (!kKqDownGeo) return false;
    return q4_pf_e4m3_fp16acc() && !d.ws && d.occ_f16a_e4m3_fp16acc > 0 &&
           q4_e4m3_fp16acc_iq_type(gu_type) && q4_e4m3_fp16acc_iq_type(d_type) &&
           gu_type >= 0 && gu_type < 64 && d.occ_f16a_e4m3_fp16acc_type[gu_type][1] > 0 &&
           d_type >= 0 && d_type < 64 && d.occ_f16a_e4m3_fp16acc_type[d_type][0] > 0;
}
#endif
inline int q4_decode_moe_fused_iq_mode() {
    const char* v = std::getenv("STRATA_QWEN4_DECODE_MOE_FUSED_IQ");
    if (!strata::core::q4_opt_enabled() || v == nullptr || v[0] == '\0' || v[1] != '\0') return 0;
    if (v[0] == '1') return 1; // Hybrid exact: M==1 GEMV + M>=2 split-K HMMA (0-ULP vs cuBLAS across M in [1,64])
    if (v[0] == '2') return 2; // Pure small-M FMA across all M <= 160
    return 0;
}
inline bool q4_decode_moe_fused_iq() {
    return q4_decode_moe_fused_iq_mode() > 0;
}
__host__ __device__ constexpr bool q4_iq_down_nt256(int t) {
    return t == T_IQ3_XXS || t == T_IQ3_S;
}
template <int T> bool setup_nt_iq_down(int& occ, DevInfo* d = nullptr) {
#if !STRATA_PF_WIDE_PARAMS
    (void) occ;
    (void) d;
    return false;
#else
    int own = 1 << 20;
    const bool ok = setup_ww<T, false, 2, 256, false>(occ, &own);
    if (ok && d != nullptr && per_format_occ_requested() && T >= 0 && T < 64)
        d->occ_nt_type[T][0] = own;
    return ok;
#endif
}
template <int T, bool GU, bool EXACT_SMALLM = false> bool setup_f16a(int& occ) {
#if !STRATA_PF_WIDE_PARAMS
    (void) occ;
    return false;
#else
    const size_t sm = q4_f16a_smem_bytes(T);
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, native_f16a_kernel<T, GU, EXACT_SMALLM>) != cudaSuccess || fa.ptxVersion < 80) return false;
    if (sm > 49152 && cudaFuncSetAttribute(native_f16a_kernel<T, GU, EXACT_SMALLM>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm) != cudaSuccess)
        return false;
    int o = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, native_f16a_kernel<T, GU, EXACT_SMALLM>, 256, sm) != cudaSuccess || o < 1)
        return false;
    occ = std::min(occ, o);
    return true;
#endif
}
template <int T, bool GU> bool setup_f16a_opt(int& occ, DevInfo* d = nullptr) {
#if !STRATA_PF_WIDE_PARAMS
    (void) occ; (void) d;
    return false;
#else
    const size_t sm = q4_f16a_opt_smem_bytes(T);
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, native_f16a_opt_kernel<T, GU>) != cudaSuccess || fa.ptxVersion < 80) return false;
    if (sm > 49152 && cudaFuncSetAttribute(native_f16a_opt_kernel<T, GU>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm) != cudaSuccess)
        return false;
    int o = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, native_f16a_opt_kernel<T, GU>, 256, sm) != cudaSuccess || o < 1)
        return false;
    occ = std::min(occ, o);
    if (d != nullptr && T >= 0 && T < 64) d->occ_f16a_opt_type[T][GU ? 1 : 0] = o;
    return true;
#endif
}
template <int T, bool GU> bool setup_f16a_fast(int& occ, DevInfo* d = nullptr) {
#if !STRATA_PF_WIDE_PARAMS
    (void) occ; (void) d;
    return false;
#else
    const size_t sm = q4_f16a_fast_smem_bytes(T);
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, native_f16a_fast_kernel<T, GU>) != cudaSuccess || fa.ptxVersion < 80) return false;
    if (sm > 49152 && cudaFuncSetAttribute(native_f16a_fast_kernel<T, GU>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm) != cudaSuccess)
        return false;
    int o = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, native_f16a_fast_kernel<T, GU>, 256, sm) != cudaSuccess || o < 1)
        return false;
    occ = std::min(occ, o);
    if (d != nullptr && T >= 0 && T < 64) d->occ_f16a_fast_type[T][GU ? 1 : 0] = o;
    return true;
#endif
}
template <int T, bool GU> bool setup_f16a_i8tc(int& occ, DevInfo* d = nullptr) {
#if !STRATA_PF_WIDE_PARAMS
    (void) occ; (void) d;
    return false;
#else
    const size_t sm = q4_f16a_i8tc_smem_bytes(T);
    int cc_maj = 0, cc_min = 0, cur_dev = 0;
    if (cudaGetDevice(&cur_dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, cur_dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&cc_min, cudaDevAttrComputeCapabilityMinor, cur_dev) != cudaSuccess ||
        (cc_maj * 10 + cc_min) < 89)
        return false;
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, native_f16a_i8tc_kernel<T, GU>) != cudaSuccess || fa.binaryVersion < 89) return false;
    if (sm > 49152 && cudaFuncSetAttribute(native_f16a_i8tc_kernel<T, GU>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm) != cudaSuccess)
        return false;
    int o = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, native_f16a_i8tc_kernel<T, GU>, 256, sm) != cudaSuccess || o < 1)
        return false;
    occ = std::min(occ, o);
    if (d != nullptr && T >= 0 && T < 64) d->occ_f16a_i8tc_type[T][GU ? 1 : 0] = o;
    return true;
#endif
}
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
template <int T, bool GU> bool setup_f16a_i8tc_async(int& occ, DevInfo* d = nullptr) {
#if !STRATA_PF_WIDE_PARAMS
    (void) occ; (void) d;
    return false;
#else
    const size_t sm = q4_f16a_i8tc_async_smem_bytes(T);
    int cc_maj = 0, cc_min = 0, cur_dev = 0;
    if (cudaGetDevice(&cur_dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, cur_dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&cc_min, cudaDevAttrComputeCapabilityMinor, cur_dev) != cudaSuccess ||
        (cc_maj * 10 + cc_min) < 89)
        return false;
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, native_f16a_i8tc_async_kernel<T, GU>) != cudaSuccess || fa.binaryVersion < 89) return false;
    (void) cudaFuncSetAttribute(native_f16a_i8tc_async_kernel<T, GU>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                cudaSharedmemCarveoutMaxShared);
    if (sm > 49152 && cudaFuncSetAttribute(native_f16a_i8tc_async_kernel<T, GU>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm) != cudaSuccess)
        return false;
    int o = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, native_f16a_i8tc_async_kernel<T, GU>, 256, sm) != cudaSuccess || o < 1)
        return false;
    occ = std::min(occ, o);
    if (d != nullptr && T >= 0 && T < 64) d->occ_f16a_i8tc_async_type[T][GU ? 1 : 0] = o;
    return true;
#endif
}
template <int T, bool GU> bool setup_f16a_e4m3_fp16acc(int& occ, DevInfo* d = nullptr) {
#if !STRATA_PF_WIDE_PARAMS
    (void) occ; (void) d;
    return false;
#else
    const size_t sm = q4_f16a_e4m3_fp16acc_smem_bytes(T);
    int cc_maj = 0, cc_min = 0, cur_dev = 0;
    if (cudaGetDevice(&cur_dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, cur_dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&cc_min, cudaDevAttrComputeCapabilityMinor, cur_dev) != cudaSuccess ||
        (cc_maj * 10 + cc_min) < 89)
        return false;
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, native_f16a_e4m3_fp16acc_async_kernel<T, GU>) != cudaSuccess || fa.binaryVersion < 89) return false;
    (void) cudaFuncSetAttribute(native_f16a_e4m3_fp16acc_async_kernel<T, GU>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                cudaSharedmemCarveoutMaxShared);
    if (sm > 49152 && cudaFuncSetAttribute(native_f16a_e4m3_fp16acc_async_kernel<T, GU>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm) != cudaSuccess)
        return false;
    int o = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, native_f16a_e4m3_fp16acc_async_kernel<T, GU>, 256, sm) != cudaSuccess || o < 1)
        return false;
    occ = std::min(occ, o);
    if (d != nullptr && T >= 0 && T < 64) d->occ_f16a_e4m3_fp16acc_type[T][GU ? 1 : 0] = o;
    return true;
#endif
}
template <int T> bool setup_f16a_i8tc_async_dm16(DevInfo* d) {
#if !STRATA_PF_WIDE_PARAMS
    (void) d;
    return false;
#else
    const size_t sm = q4_f16a_i8tc_async_smem_bytes(T);
    int cc_maj = 0, cc_min = 0, cur_dev = 0;
    if (cudaGetDevice(&cur_dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, cur_dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&cc_min, cudaDevAttrComputeCapabilityMinor, cur_dev) != cudaSuccess ||
        (cc_maj * 10 + cc_min) < 89)
        return false;
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, native_f16a_i8tc_async_dm16_kernel<T>) != cudaSuccess || fa.binaryVersion < 89) return false;
    (void) cudaFuncSetAttribute(native_f16a_i8tc_async_dm16_kernel<T>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                cudaSharedmemCarveoutMaxShared);
    if (sm > 49152 && cudaFuncSetAttribute(native_f16a_i8tc_async_dm16_kernel<T>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm) != cudaSuccess)
        return false;
    int o = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, native_f16a_i8tc_async_dm16_kernel<T>, 256, sm) != cudaSuccess || o < 1)
        return false;
    if (d != nullptr && T >= 0 && T < 64) d->occ_f16a_i8tc_async_dm16_type[T] = o;
    return true;
#endif
}
template <int T, bool GU> bool setup_kscalar_i8tc(int& occ, DevInfo* d = nullptr) {
#if !STRATA_PF_WIDE_PARAMS
    (void) occ; (void) d;
    return false;
#else
    const size_t sm = q4_kscalar_i8tc_smem_bytes();
    int cc_maj = 0, cc_min = 0, cur_dev = 0;
    if (cudaGetDevice(&cur_dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, cur_dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&cc_min, cudaDevAttrComputeCapabilityMinor, cur_dev) != cudaSuccess ||
        (cc_maj * 10 + cc_min) < 80)
        return false;
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, native_kscalar_i8tc_kernel<T, GU>) != cudaSuccess || fa.ptxVersion < 80) return false;
    (void) cudaFuncSetAttribute(native_kscalar_i8tc_kernel<T, GU>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                cudaSharedmemCarveoutMaxShared);
    if (sm > 49152 && cudaFuncSetAttribute(native_kscalar_i8tc_kernel<T, GU>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm) != cudaSuccess)
        return false;
    int o = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, native_kscalar_i8tc_kernel<T, GU>, 256, sm) != cudaSuccess || o < 1)
        return false;
    occ = std::min(occ, o);
    if (d != nullptr && T >= 0 && T < 64) d->occ_kscalar_i8tc_type[T][GU ? 1 : 0] = o;
    return true;
#endif
}
template <int T, bool GU> bool setup_kscalar_i8tc_tr128(int& occ, DevInfo* d = nullptr) {
#if !STRATA_PF_WIDE_PARAMS
    (void) occ; (void) d;
    return false;
#else
    const size_t sm = q4_kscalar_i8tc_tr128_smem_bytes();
    int cc_maj = 0, cc_min = 0, cur_dev = 0;
    if (cudaGetDevice(&cur_dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, cur_dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&cc_min, cudaDevAttrComputeCapabilityMinor, cur_dev) != cudaSuccess ||
        (cc_maj * 10 + cc_min) < 80)
        return false;
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, native_kscalar_i8tc_tr128_kernel<T, GU>) != cudaSuccess || fa.ptxVersion < 80) return false;
    (void) cudaFuncSetAttribute(native_kscalar_i8tc_tr128_kernel<T, GU>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                cudaSharedmemCarveoutMaxShared);
    if (sm > 49152 && cudaFuncSetAttribute(native_kscalar_i8tc_tr128_kernel<T, GU>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm) != cudaSuccess)
        return false;
    int o = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, native_kscalar_i8tc_tr128_kernel<T, GU>, 256, sm) != cudaSuccess || o < 1)
        return false;
    occ = std::min(occ, o);
    if (d != nullptr && T >= 0 && T < 64) d->occ_kscalar_i8tc_tr128_type[T][GU ? 1 : 0] = o;
    return true;
#endif
}
template <int T, bool GU> bool setup_iq3_i8tc_tr128(int& occ, DevInfo* d = nullptr) {
#if !STRATA_PF_WIDE_PARAMS
    (void) occ; (void) d;
    return false;
#else
    const size_t sm = q4_iq3_i8tc_tr128_smem_bytes(T);
    int cc_maj = 0, cc_min = 0, cur_dev = 0;
    if (cudaGetDevice(&cur_dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, cur_dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&cc_min, cudaDevAttrComputeCapabilityMinor, cur_dev) != cudaSuccess ||
        (cc_maj * 10 + cc_min) < 80)
        return false;
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, native_iq3_i8tc_tr128_kernel<T, GU>) != cudaSuccess || fa.ptxVersion < 80) return false;
    (void) cudaFuncSetAttribute(native_iq3_i8tc_tr128_kernel<T, GU>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                cudaSharedmemCarveoutMaxL1);
    if (sm > 49152 && cudaFuncSetAttribute(native_iq3_i8tc_tr128_kernel<T, GU>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm) != cudaSuccess)
        return false;
    int o = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, native_iq3_i8tc_tr128_kernel<T, GU>, 512, sm) != cudaSuccess || o < 1)
        return false;
    occ = std::min(occ, o);
    if (d != nullptr && T >= 0 && T < 64) d->occ_iq3_i8tc_tr128_type[T][GU ? 1 : 0] = o;
    return true;
#endif
}
template <int T, bool GU> bool setup_iq_int8_2cta(int& occ, DevInfo* d = nullptr) {
#if !STRATA_PF_WIDE_PARAMS
    (void) occ; (void) d;
    return false;
#else
    const size_t sm = q4_iq_int8_2cta_smem_bytes(T);
    int cc_maj = 0, cc_min = 0, cur_dev = 0;
    if (cudaGetDevice(&cur_dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, cur_dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&cc_min, cudaDevAttrComputeCapabilityMinor, cur_dev) != cudaSuccess ||
        (cc_maj * 10 + cc_min) < 80)
        return false;
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, native_iq_int8_2cta_kernel<T, GU>) != cudaSuccess || fa.ptxVersion < 80) return false;
    (void) cudaFuncSetAttribute(native_iq_int8_2cta_kernel<T, GU>, cudaFuncAttributePreferredSharedMemoryCarveout,
                                cudaSharedmemCarveoutMaxShared);
    if (sm > 49152 && cudaFuncSetAttribute(native_iq_int8_2cta_kernel<T, GU>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm) != cudaSuccess)
        return false;
    int o = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, native_iq_int8_2cta_kernel<T, GU>, 256, sm) != cudaSuccess || o < 1)
        return false;
    occ = std::min(occ, o);
    if (d != nullptr && T >= 0 && T < 64) d->occ_iq_int8_2cta_type[T][GU ? 1 : 0] = o;
    return true;
#endif
}
#endif
template <int T, bool GU> bool setup_f16a_smallm(int& occ, DevInfo* d = nullptr) {
#if !STRATA_PF_WIDE_PARAMS
    (void) occ; (void) d;
    return false;
#else
    const size_t sm = q4_f16a_smallm_smem_bytes(T);
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, native_f16a_smallm_kernel<T, GU>) != cudaSuccess || fa.ptxVersion < 80) return false;
    if (sm > 49152 && cudaFuncSetAttribute(native_f16a_smallm_kernel<T, GU>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm) != cudaSuccess)
        return false;
    int o = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&o, native_f16a_smallm_kernel<T, GU>, 256, sm) != cudaSuccess || o < 1)
        return false;
    occ = std::min(occ, o);
    if (d != nullptr && T >= 0 && T < 64) d->occ_f16a_smallm_type[T][GU ? 1 : 0] = o;
    return true;
#endif
}
#endif
#endif

#if defined(__HIPCC__)
// Resident blocks per multiprocessor for the gfx11 WMMA prompt-expert kernels' persistent grids.  HIP counts a gfx11
// WGP (two CUs, which these kernels use as one in the default WGP mode) as one multiprocessor, and the occupancy query
// answers 1 block for these kernels where 2 run side by side - so the grid was half the GPU's room.  gfx1151 (20
// WGPs), 8192 tokens x top 10, IQ3_S / IQ4_NL, one layer: 1 block per WGP 60.7 ms, 2 44.7, 3 49.9, 4 45.2 (the same
// work items and arithmetic: the results do not change).  STRATA_PF_OCC=N sets the blocks per WGP (an experiment knob).
static int wgp_blocks(int occ) {
    static const int env = [] {
        const char* v = std::getenv("STRATA_PF_OCC");
        return v != nullptr ? std::atoi(v) : 0;
    }();
    return env > 0 ? env : 2 * std::max(occ, 1);
}
// The occupancy variants' (W, X1) blocks per WGP: as many as are resident at once, so the persistent grid has no second
// wave.  gfx12 (a WGP: 128 KB of LDS, 1536 VGPRs per SIMD; the compiler's occupancy, -Rpass-analysis=kernel-resource-usage,
// clang 23): gate/up IQ2_S (37,120 B of LDS) and IQ2_XS (203 VGPRs) 3, every other one 4.  R9700, IQ2_S / IQ4_NL, one
// layer, 4 runs each: 4K 8.80-8.93 ms at 4, 8.18-8.33 at 3; 16K -3%; IQ3_S / IQ4_NL 2-3% slower at 3.  gfx11 keeps 4
// (measured on gfx1151).  Not from the occupancy API: it counts 64 KB of LDS per multiprocessor (37,120 B -> 1 block).
// STRATA_PF_OCC_W=N sets it for every occupancy variant (an experiment knob).
static int occ_blocks(bool w12, int type, bool gu) {
    static const int env = [] {
        const char* v = std::getenv("STRATA_PF_OCC_W");
        return v != nullptr ? std::atoi(v) : 0;
    }();
    if (env > 0) return env;
    // gfx11 too (gfx1151, IQ2_S gate/up: 235 VGPRs and 37,120 B of LDS leave room for 3 blocks of 8 waves per WGP; a grid of 4 per WGP
    // ran a second, lopsided wave: 16K tokens, one layer, IQ2_S / IQ4_NL 81.7 -> 76.5 ms)
    // The K-quant kernels (Q4_K / Q5_K gate/up, Q5_1 down) reach this launch only with the trial switch STRATA_PF_KQ_OCC=1 (experts_native):
    // 3 blocks per WGP, measured on gfx1201 (R9700, hip_prefill_fused_iq, one layer, 8,192 tokens x top 10 over 512 experts): Q4_K / Q5_1 16.57 ms
    // on the default launch, 15.96 at 4 blocks, 15.54 at 3, 16.52 at 2; Q5_K / Q5_1 17.25 / 16.69 / 16.20 / 17.18; parity and outputs unchanged.
    if (type == T_Q4_K || type == T_Q5_K || type == T_Q5_1) return 3;
    return gu && (type == T_IQ2_S || type == T_IQ2_XS) ? 3 : 4;
}
#endif
const DevInfo& dev_info() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) {
        (void) cudaGetLastError();
        static const DevInfo unavailable{};
        return unavailable;
    }
    std::lock_guard<std::mutex> lk(g_mu);
    DevInfo& d = g_dev[dev];
    if (d.done) return d;
    d.done = true;
#if defined(STRATA_HIP_GFX906)
    // gfx906 reports compute capability 9.0 through HIP, but the mma.sync bodies above are CUDA sm_80+ only and
    // empty in a hipcc build: never available here (the prompt path keeps its own expert GEMMs)
    return d;
#elif defined(__HIPCC__)
    {   // gfx11 / gfx12 with this build's code: the WMMA kernels (one occupancy for all: the same shape and LDS budget)
        cudaDeviceGetAttribute(&d.sms, cudaDevAttrMultiProcessorCount, dev);
        cudaDeviceProp prop;
        hipFuncAttributes fa{};
        const bool props = cudaGetDeviceProperties(&prop, dev) == cudaSuccess;
        d.w12 = props && strata::kernels::gfx_arch_is_gfx12_wmma(prop.gcnArchName);
        d.g1151 = props && strata::kernels::gfx_arch_is_gfx1151(prop.gcnArchName);
        d.g11_wmma = props && strata::kernels::gfx_arch_is_gfx11_wmma(prop.gcnArchName);
        d.g11 = props && strata::kernels::gfx_arch_is_discrete_rdna3(prop.gcnArchName);
        d.g1103 = props && strata::kernels::gfx_arch_is(prop.gcnArchName, "gfx1103");
        // the arch lists of STRATA_NAT_W11 / STRATA_NAT_W12 (gfx_arch.hpp: never a prefix - another gfx11 / gfx12 part
        // has the trapping body, which hipFuncGetAttributes and the occupancy query still accept).  And the body this
        // build loaded for the device is the real one: the __builtin_trap() stub (a gfx11-generic / gfx12-generic or
        // SPIR-V build on a listed card) declares no LDS, the real kernel at least its weight buffers.
        if (!props || !(strata::kernels::gfx_arch_is_gfx11_wmma(prop.gcnArchName) || d.w12) ||
            hipFuncGetAttributes(&fa, reinterpret_cast<const void*>(native_w11_kernel<T_IQ3_XXS, true>)) != hipSuccess ||
            fa.sharedSizeBytes < (size_t) 2 * NW_ROWS * WLD) {
            cudaGetLastError();
            return d;
        }
        int o = 0;
        if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&o, native_w11_kernel<T_IQ2_S, true>, NW_THREADS, 0) != hipSuccess)
            o = 0;
        d.ok = o >= 1;
        d.occ = d.ok ? o : 1;
        cudaGetLastError();
        return d;
    }
#else
    int major = 0, minor = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
    d.s120 = strata::sm120_default(major, minor);   // (takes the raw attributes, as is_sm120 does)
    d.s121 = strata::is_sm121(major, minor);        // GB10 (DGX Spark): its own tile threshold, see pick_ww
    // the sm_86 rule class (raw attributes, as s120; fused_tile::s86_class: compute capability 8.6, and since 11-12 8.0 and 8.9): STRATA_PF_FUSED_SM86=0 is a diagnostic for bug reports (MMQ on these cards again); it goes with MMQ
    static const bool sm86_off = [] { const char* v = std::getenv("STRATA_PF_FUSED_SM86"); return v != nullptr && v[0] == '0'; }();
    d.s86 = strata::prefill::fused_tile::s86_class(major, minor, sm86_off);
    // STRATA_PF_S120_MID_ALL=0|1 (the 150+ SM sm_120 cards, RTX 5090 / RTX PRO 6000, take 128 routed rows from above 112 an expert like the 100-149 SM ones; the 64-row tile is what they ran there before;
    // the output bits are the same at either tile).  Only the wide K-quant pairs (pick's `wide`) take it.  Unset = on in the q4_lite build (kKqDownGeo: Qwen4's UD-Q4_K_XL pairs, measured on an RTX 5090
    // and an RTX PRO 6000), else fused_tile::kS120MidAllDefault (off: no other model's launches change).
    static const bool mid_all = [] {
        const char* v = std::getenv("STRATA_PF_S120_MID_ALL");
        return v == nullptr || v[0] == '\0' ? (kKqDownGeo || strata::prefill::fused_tile::kS120MidAllDefault) : v[0] != '0';
    }();
    d.s120_mid_all = mid_all;
    major = strata::cc_major_of(major);   // STRATA_EMULATE_CC counts (tests)
    minor = strata::cc_minor_of(minor);
    cudaDeviceGetAttribute(&d.sms, cudaDevAttrMultiProcessorCount, dev);
    // Turing (sm_75): the same kernels with plain copies and m8n8k16 MMAs, opt-in (STRATA_PF_FUSED_SM75=1)
    static const bool sm75 = [] { const char* v = std::getenv("STRATA_PF_FUSED_SM75"); return v != nullptr && v[0] == '1'; }();
    if (major < 8 && !(major == 7 && minor == 5 && sm75)) return d;
    int occ = 1 << 20;
    if (major < 8) {   // Turing: the canonical Q2_0 pack's kernels (the codebook formats' do not fit 64 KB at 4 warps a row)
        d.t75 = true;
        d.ok = setup_one<T_Q2_0, true>(occ) && setup_one<T_Q2_0, false>(occ);
        // the i-quant pairs (kT75Formats) on the same kernels, in a build that takes the Turing set (STRATA_PF_FUSED_SM75); STRATA_PF_FUSED_SM75_IQ=0 leaves them off (a diagnostic: the int8 dp4a kernels again)
        static const bool iq_off = [] { const char* v = std::getenv("STRATA_PF_FUSED_SM75_IQ"); return v != nullptr && v[0] == '0'; }();
        if (d.ok && !iq_off) {
            t75_setup<T_IQ2_XXS, true>(d, occ); t75_setup<T_IQ2_XS, true>(d, occ); t75_setup<T_IQ2_S, true>(d, occ);
            t75_setup<T_IQ3_XXS, true>(d, occ); t75_setup<T_IQ3_S, true>(d, occ); t75_setup<T_IQ4_XS, true>(d, occ);
            t75_setup<T_IQ4_NL, false>(d, occ);
        }
        // TUNE-0216: the K-quant pairs on Turing (UD-Q4_K_XL / UD-Q6_K_XL of Flash-Next, Qwen3.6's UD-Q4_K_XL through the Qwen3.6 copy), under the same switches as sm_80+ (a build
        // without MMQ sets them before main: own_only_switches.hpp; a build with MMQ keeps them off unless asked).  Without these instances a Turing card ran those layers on the plain
        // int8 dp4a kernels, 0.45-0.57 of MMQ's time at 8,192-26,000 tokens (RTX 2080 Ti, one layer).  Only the 128-row (WW 2) instance is set up (t75_ww takes it for every format
        // outside kT75Formats), and only where it fits the card's 64 KB; each family has its own occupancy, as on sm_80+.  STRATA_PF_FUSED_SM75_KQ=0 leaves them off (a diagnostic:
        // the int8 kernels again).
        static const bool kq75_off = [] { const char* v = std::getenv("STRATA_PF_FUSED_SM75_KQ"); return v != nullptr && v[0] == '0'; }();
        if (d.ok && !kq75_off) {
            const char* kqv = std::getenv("STRATA_PF_FUSED_KQ");
            if (int o4 = 1 << 20; kqv != nullptr && kqv[0] == '1' && setup_ww<T_Q4_K, true, 2>(o4) && setup_ww<T_Q5_K, true, 2>(o4) && setup_ww<T_Q5_1, false, 2>(o4)) {
                d.kq = true;
                d.occ_kq = o4;
                if (int o5 = 1 << 20; setup_ww<T_Q8_0, false, 2>(o5)) { d.kq8 = true; d.occ_kq8 = o5; }
            }
            if (int o6 = 1 << 20; q8d_cuda_requested() && setup_ww<T_Q8_0, false, 2>(o6)) { d.q8d = true; d.occ_kq8 = o6; }
            if (int o7 = 1 << 20, o8 = 1 << 20; q8gu_cuda_requested() && setup_ww<T_Q8_0, true, 2>(o7) && setup_ww<T_Q8_0, false, 2>(o8)) {
                d.q8gu = true;
                d.occ_q8gu = o7;
                d.occ_kq8 = o8;
            }
            if (int o9 = 1 << 20, o10 = 1 << 20; q6k_cuda_requested() && setup_ww<T_Q6_K, true, 2>(o9) && setup_ww<T_Q8_0, false, 2>(o10)) {
                d.q6k = true;
                d.occ_q6k = o9;
                d.occ_kq8 = o10;
            }
        }
        d.occ = d.ok ? occ : 1;
        cudaGetLastError();
        return d;
    }
    d.ok = setup_one<T_IQ2_XXS, true>(occ) && setup_one<T_IQ2_XS, true>(occ) && setup_one<T_IQ2_S, true>(occ) &&
           setup_one<T_IQ3_XXS, true>(occ) && setup_one<T_IQ3_S, true>(occ) && setup_one<T_IQ4_XS, true>(occ) &&
           setup_one<T_Q2_0, false>(occ) && setup_one<T_IQ4_NL, false>(occ);   // (Q2_0 gate/up: the Turing opt-in's, or below)
    // STRATA_PF_FUSED_Q2N=1: the native Q2_0 pack's Q2_0 gate/up on these kernels here too (what #2145 took with
    // STRATA_PF_FUSED=1 on every CUDA card until b6443f3a kept it to Turing).  Its own variable, so STRATA_PF_FUSED=1 keeps
    // its bits: unset, the kernel is not set up and the Q2_0 layers keep MMQ.  A failed setup leaves occ as it was.
    static const bool q2n = [] { const char* v = std::getenv("STRATA_PF_FUSED_Q2N"); return v != nullptr && v[0] == '1'; }();
    if (int o2 = occ; q2n && d.ok && setup_one<T_Q2_0, true>(o2)) { d.q2n = true; occ = o2; }
    d.occ = d.ok ? occ : 1;
    if constexpr (kKqDownGeo) {
        int iq_occ = 1 << 20;
        if (d.ok && setup_one<T_IQ2_XXS, false>(iq_occ) && setup_one<T_IQ2_XS, false>(iq_occ) &&
            setup_one<T_IQ2_S, false>(iq_occ) && setup_one<T_IQ3_XXS, false>(iq_occ) && setup_one<T_IQ3_S, false>(iq_occ))
            d.occ_iq_down = iq_occ;
    }
    // STRATA_PF_FUSED_Q50=1 (opt-in on CUDA, off by default): the Q5_0 down projections (UD-IQ4_XS v31: 33 of 48 layers, which have
    // no MMQ tile here and otherwise take the dequantize + FP16 GEMM path) on native_kernel - the decode is the HIP kernels'
    // (load_unit / convert<T_Q5_0>: int8 codes q - 16, one scale per 32 values), the products the IQ4_NL down's (int8 mma.sync,
    // FP32 scales and sums).  Their occupancy is their own (occ_q50), so the other formats' launches do not change; a failed
    // setup leaves those layers on the FP16 path.
    if (int o3 = 1 << 20; d.ok && q50_cuda_requested() && setup_one<T_Q5_0, false>(o3)) { d.q50 = true; d.occ_q50 = o3; }
    if constexpr (D_ROWS_K % 256 == 0) {
        if (int oi = 1 << 20; d.ok && setup_one<T_IQ4_XS, false>(oi)) { d.iq4xs_d = true; d.occ_iq4xs_d = oi; }
    }
    // The K-quant experts of UD-Q4_K_XL - gate/up Q4_K / Q5_K, down Q5_1 (or Q8_0) - on native_kernel instead of MMQ (libstrata_kq).  On CUDA they are the
    // default on the cards the i-quant default rule takes (fused_tile::kq_takes: sm_86-class and sm_120 with 80+ SMs, the staged launches on 40-79 SMs unless
    // STRATA_PF_FUSED_SM40=0), STRATA_PF_FUSED_KQ=1 sets them up on every sm_80+ card, STRATA_PF_FUSED_KQ=0 (or STRATA_PF_FUSED=0, native_supported) leaves them on MMQ.
    // The decode is the HIP kernels' (load_unit / convert: int8 codes, a scale and a minimum per 32 values); the minimum enters as s1 d_x (sum of the activation
    // codes), from the sums quant_act_nat_kernel and the K-quant gate/up epilogue store in the spare bytes.  Their own occupancy (occ_kq); a failed setup leaves
    // those layers on MMQ.  (kq_on() below is the HIP builds' reading of the switch; strata-q36 sets STRATA_PF_FUSED_KQ=1 itself, so its cards are unchanged.)
    static const int kq_env = strata::prefill::fused_tile::pf_env(std::getenv("STRATA_PF_FUSED_KQ"));
    static const int kq_sm40_env = strata::prefill::fused_tile::sm40_env_of(std::getenv("STRATA_PF_FUSED_SM40"));
    const bool kq_want = strata::prefill::fused_tile::kq_takes(kq_env, {d.s120, d.s121, d.sms, d.s86}, kq_sm40_env);
    // STRATA_PF_FUSED_KQD (kKqDownGeo, the q4_lite shape): Qwen4's K-quant, Q6_K and Q8_0 expert pairs on these kernels instead of the int8 dp4a ones.  Unset: on for compute capability 12.0 (RTX 5090 / PRO 6000 / 5070),
    // 8.9 (RTX 4090) and 8.6 (RTX 3090), measured; else off (8.0 / A100: not measured); 1 on any sm_80+ card that sets up the K-quant kernels, 0 off.
    bool kqd_on = false;
    if constexpr (kKqDownGeo) {
        const char* kqd_v = std::getenv("STRATA_PF_FUSED_KQD");
        kqd_on = kqd_v == nullptr || kqd_v[0] == '\0' ? (kKqDownDefault || d.s120 || (major == 8 && (minor == 6 || minor == 9))) : kqd_v[0] != '0';
    }
    if (int o4 = 1 << 20; d.ok && kq_want && setup_one<T_Q4_K, true>(o4) && setup_one<T_Q5_K, true>(o4) && setup_one<T_Q5_1, false>(o4)) {
        d.kq = true;
        d.occ_kq = o4;
        // (A2) the Q8_0 down behind a K-quant gate/up: int8 codes and one scale per 32 values, no minimum (load_unit / convert<T_Q8_0>);
        // its own occupancy, and a failed setup leaves those layers on MMQ
        if (int o5 = 1 << 20; setup_one<T_Q8_0, false>(o5)) { d.kq8 = true; d.occ_kq8 = o5; }
        // the Q5_K / Q6_K downs (kKqDownGeo: n_ff a whole number of 256-value super-blocks): the same instances the Qwen3.6 copy sets up for its UD-Q4_K_XL (kqdown_info); their own occupancies.
        // STRATA_PF_FUSED_KQD=0 leaves them off (those layers stay on the int8 dp4a kernels), =1 sets them up, unset = the per-card default above.
        if constexpr (kKqDownGeo) {
            if (int o5 = 1 << 20, o6 = 1 << 20; kqd_on && setup_one<T_Q5_K, false>(o5) && setup_one<T_Q6_K, false>(o6)) {
                d.kqd = true; d.occ_kqd5 = o5; d.occ_kqd6 = o6;
                d.dm16_q5k = setup_dm16<T_Q5_K>();
                d.dm16_q6k = setup_dm16<T_Q6_K>();
            }
            if (int o4d = 1 << 20; kqd_on && setup_one<T_Q4_K, false>(o4d)) {
                d.kqd4 = true; d.occ_kqd4 = o4d;
                d.dm16_q4k = setup_dm16<T_Q4_K>();
            }
        }
    }
    // STRATA_PF_FUSED_Q8D=1 (opt-in on CUDA, off by default): the Q8_0 down behind an i-quant gate/up on the same Q8_0 down instances as
    // A2's.  The Q8_0 down reads no code sums (has_min is false), so the i-quant gate/up epilogue's H feeds it unchanged.  The occupancy is
    // the one A2 found for the same instances (occ_kq8); a failed setup leaves those layers on MMQ.
    if (int o6 = 1 << 20; d.ok && q8d_cuda_requested() && setup_one<T_Q8_0, false>(o6)) { d.q8d = true; d.occ_kq8 = o6; }
    // STRATA_PF_FUSED_Q8GU=1 (opt-in on CUDA, off by default): a Q8_0 gate/up (int8 codes, one scale per 32 values: two blocks a 64-value
    // stage, as the Q8_0 down reads them) with a Q8_0 down on A2's down instances.  Both set up or neither; the gate/up's occupancy is its own.
    if (int o7 = 1 << 20, o8 = 1 << 20; d.ok && (q8gu_cuda_requested() || (kKqDownGeo && kqd_on && d.kq)) && setup_one<T_Q8_0, true>(o7) && setup_one<T_Q8_0, false>(o8)) {   // (kKqDownGeo: the Q8_0 / Q8_0 pair of Qwen4 Q8_0 / UD-Q8_K_XL with STRATA_PF_FUSED_KQD)
        d.q8gu = true;
        d.occ_q8gu = o7;
        d.occ_kq8 = o8;
    }
    // STRATA_PF_FUSED_Q6K=1 (opt-in on CUDA, off by default): a Q6_K gate/up (int8 codes q - 32, an int8 scale times d per 16 values: the
    // per-16-value scale path of IQ2_XS / IQ2_S) with a Q8_0 down on A2's down instances.  Both set up or neither; its own occupancy.
    if (int o9 = 1 << 20, o10 = 1 << 20; d.ok && (q6k_cuda_requested() || (kKqDownGeo && kqd_on && d.kq)) && setup_one<T_Q6_K, true>(o9) && setup_one<T_Q8_0, false>(o10)) {   // (kKqDownGeo: the Q6_K gate/up of UD-Q6_K / UD-Q6_K_XL with STRATA_PF_FUSED_KQD)
        d.q6k = true;
        d.occ_q6k = o9;
        d.occ_kq8 = o10;
    }
    // the trellis experts (Gyro-S TQK6 gate/up + TQK7 down, Gyro-M TQ2_T both) on native_kernel, by default on sm_86 with 80+ SMs, STRATA_PF_FUSED_TQ=1 on any sm_80+ card, =0 off:
    // the decode is MMQ's (tq.cuh: 15-bit states, the int8 codebook tq_lut_i8, one scale d * TQ_LUT_I8_SCALE a 128-value block), the products the int8
    // mma.sync path.  All four instance pairs set up or none; their own occupancy.
    if (int og = 1 << 20, od = 1 << 20; d.ok && strata::prefill::fused_tq::on(tq_env(), d.s86, d.sms) && setup_one<T_TQK6, true>(og) && setup_one<T_TQ2_T, true>(og) &&
                                       setup_one<T_TQK7, false>(od) && setup_one<T_TQ2_T, false>(od)) {
        d.tq = true;
        d.occ_tq_gu = og;
        d.occ_tq_d = od;
    }
    // NVFP4 (ModelOpt packs: gate/up and down both NVFP4): 64-value blocks, a scale per 16 values on the per-16 path, the per-expert scales on the FP32 products.  Set up on every
    // sm_80+ card; native_supported decides which layers take it (STRATA_PF_FUSED=1 as given or as a build without MMQ sets it, STRATA_PREFILL_NVFP4 unset or w4a8).
    if (int og = 1 << 20, od = 1 << 20; d.ok && setup_one<T_NVFP4, true>(og) && setup_one<T_NVFP4, false>(od)) {
        d.nvfp4 = true;
        d.occ_nvfp4_gu = og;
        d.occ_nvfp4_d = od;
    }
    if (d.ok && nt256_requested()) {
        int o2 = 1 << 20;
        const bool ok2 = setup_nt<T_IQ2_XXS, true>(o2, &d) && setup_nt<T_IQ2_XS, true>(o2, &d) && setup_nt<T_IQ2_S, true>(o2, &d) &&
                         setup_nt<T_IQ3_XXS, true>(o2, &d) && setup_nt<T_IQ3_S, true>(o2, &d) && setup_nt<T_IQ4_XS, true>(o2, &d) &&
                         setup_nt<T_Q2_0, false>(o2, &d) && setup_nt<T_IQ4_NL, false>(o2, &d) &&
                         (!d.q2n || setup_nt<T_Q2_0, true>(o2, &d));   // (the Q2_0 gate/up of STRATA_PF_FUSED_Q2N=1 too)
        d.occ_nt = ok2 ? o2 : 0;
        if (!ok2) std::fprintf(stderr, "prefill fused experts (native): STRATA_PF_FUSED_NT=256 is not available here\n");
#ifdef STRATA_Q4_OPT
        if constexpr (kKqDownGeo) {
            if (d.occ_nt > 0 && (q4_pf_moe_grouped() || q4_decode_moe_fused_iq()) && !f16c_requested()) {
                int oiq = 1 << 20;
                const bool ok_iq =
                    setup_nt_iq_down<T_IQ3_XXS>(oiq, &d) && setup_nt_iq_down<T_IQ3_S>(oiq, &d);
                d.occ_nt_iq_down = ok_iq ? oiq : 0;
                int of16 = 1 << 20;
                const bool ok_f16a =
                    setup_f16a<T_IQ2_XXS, true>(of16) && setup_f16a<T_IQ2_XS, true>(of16) &&
                    setup_f16a<T_IQ2_S, true>(of16) && setup_f16a<T_IQ3_XXS, true>(of16) &&
                    setup_f16a<T_IQ3_S, true>(of16) &&
                    setup_f16a<T_IQ2_XXS, false>(of16) && setup_f16a<T_IQ2_XS, false>(of16) &&
                    setup_f16a<T_IQ2_S, false>(of16) && setup_f16a<T_IQ3_XXS, false>(of16) &&
                    setup_f16a<T_IQ3_S, false>(of16);
                d.occ_f16a = ok_f16a ? of16 : 0;
                int of16_opt = 1 << 20;
                const bool ok_f16a_opt =
                    setup_f16a_opt<T_IQ2_XXS, true>(of16_opt, &d) && setup_f16a_opt<T_IQ2_XS, true>(of16_opt, &d) &&
                    setup_f16a_opt<T_IQ2_S, true>(of16_opt, &d) && setup_f16a_opt<T_IQ3_XXS, true>(of16_opt, &d) &&
                    setup_f16a_opt<T_IQ3_S, true>(of16_opt, &d) &&
                    setup_f16a_opt<T_IQ2_XXS, false>(of16_opt, &d) && setup_f16a_opt<T_IQ2_XS, false>(of16_opt, &d) &&
                    setup_f16a_opt<T_IQ2_S, false>(of16_opt, &d) && setup_f16a_opt<T_IQ3_XXS, false>(of16_opt, &d) &&
                    setup_f16a_opt<T_IQ3_S, false>(of16_opt, &d);
                d.occ_f16a_opt = ok_f16a_opt ? of16_opt : 0;
                int of16_fast = 1 << 20;
                const bool ok_f16a_fast =
                    setup_f16a_fast<T_IQ2_XXS, true>(of16_fast, &d) && setup_f16a_fast<T_IQ2_XS, true>(of16_fast, &d) &&
                    setup_f16a_fast<T_IQ2_S, true>(of16_fast, &d) && setup_f16a_fast<T_IQ3_XXS, true>(of16_fast, &d) &&
                    setup_f16a_fast<T_IQ3_S, true>(of16_fast, &d) &&
                    setup_f16a_fast<T_IQ2_XXS, false>(of16_fast, &d) && setup_f16a_fast<T_IQ2_XS, false>(of16_fast, &d) &&
                    setup_f16a_fast<T_IQ2_S, false>(of16_fast, &d) && setup_f16a_fast<T_IQ3_XXS, false>(of16_fast, &d) &&
                    setup_f16a_fast<T_IQ3_S, false>(of16_fast, &d);
                d.occ_f16a_fast = ok_f16a_fast ? of16_fast : 0;
                int of16_i8tc = 1 << 20;
                const bool ok_f16a_i8tc =
                    setup_f16a_i8tc<T_IQ2_XXS, true>(of16_i8tc, &d) && setup_f16a_i8tc<T_IQ2_XS, true>(of16_i8tc, &d) &&
                    setup_f16a_i8tc<T_IQ2_S, true>(of16_i8tc, &d) && setup_f16a_i8tc<T_IQ3_XXS, true>(of16_i8tc, &d) &&
                    setup_f16a_i8tc<T_IQ3_S, true>(of16_i8tc, &d) &&
                    setup_f16a_i8tc<T_IQ2_XXS, false>(of16_i8tc, &d) && setup_f16a_i8tc<T_IQ2_XS, false>(of16_i8tc, &d) &&
                    setup_f16a_i8tc<T_IQ2_S, false>(of16_i8tc, &d) && setup_f16a_i8tc<T_IQ3_XXS, false>(of16_i8tc, &d) &&
                    setup_f16a_i8tc<T_IQ3_S, false>(of16_i8tc, &d);
                d.occ_f16a_i8tc = ok_f16a_i8tc ? of16_i8tc : 0;
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
                int of16_i8tc_async = 1 << 20;
                const bool ok_f16a_i8tc_async =
                    setup_f16a_i8tc_async<T_IQ2_XXS, true>(of16_i8tc_async, &d) && setup_f16a_i8tc_async<T_IQ2_XS, true>(of16_i8tc_async, &d) &&
                    setup_f16a_i8tc_async<T_IQ2_S, true>(of16_i8tc_async, &d) && setup_f16a_i8tc_async<T_IQ3_XXS, true>(of16_i8tc_async, &d) &&
                    setup_f16a_i8tc_async<T_IQ3_S, true>(of16_i8tc_async, &d) &&
                    setup_f16a_i8tc_async<T_IQ2_XXS, false>(of16_i8tc_async, &d) && setup_f16a_i8tc_async<T_IQ2_XS, false>(of16_i8tc_async, &d) &&
                    setup_f16a_i8tc_async<T_IQ2_S, false>(of16_i8tc_async, &d) && setup_f16a_i8tc_async<T_IQ3_XXS, false>(of16_i8tc_async, &d) &&
                    setup_f16a_i8tc_async<T_IQ3_S, false>(of16_i8tc_async, &d);
                d.occ_f16a_i8tc_async = ok_f16a_i8tc_async ? of16_i8tc_async : 0;
                if (ok_f16a_i8tc_async) {
                    (void) setup_f16a_i8tc_async_dm16<T_IQ2_XXS>(&d);
                    (void) setup_f16a_i8tc_async_dm16<T_IQ2_XS>(&d);
                    (void) setup_f16a_i8tc_async_dm16<T_IQ2_S>(&d);
                    (void) setup_f16a_i8tc_async_dm16<T_IQ3_XXS>(&d);
                    (void) setup_f16a_i8tc_async_dm16<T_IQ3_S>(&d);
                }
#endif
                int of16_sm = 1 << 20;
                const bool ok_f16a_sm =
                    setup_f16a_smallm<T_IQ2_XXS, true>(of16_sm, &d) && setup_f16a_smallm<T_IQ2_XS, true>(of16_sm, &d) &&
                    setup_f16a_smallm<T_IQ2_S, true>(of16_sm, &d) && setup_f16a_smallm<T_IQ3_XXS, true>(of16_sm, &d) &&
                    setup_f16a_smallm<T_IQ3_S, true>(of16_sm, &d) &&
                    setup_f16a_smallm<T_IQ2_XXS, false>(of16_sm, &d) && setup_f16a_smallm<T_IQ2_XS, false>(of16_sm, &d) &&
                    setup_f16a_smallm<T_IQ2_S, false>(of16_sm, &d) && setup_f16a_smallm<T_IQ3_XXS, false>(of16_sm, &d) &&
                    setup_f16a_smallm<T_IQ3_S, false>(of16_sm, &d);
                d.occ_f16a_smallm = ok_f16a_sm ? of16_sm : 0;
                int of16_ex = 1 << 20;
                const bool ok_f16a_ex =
                    setup_f16a<T_IQ2_XXS, true, true>(of16_ex) && setup_f16a<T_IQ2_XS, true, true>(of16_ex) &&
                    setup_f16a<T_IQ2_S, true, true>(of16_ex) && setup_f16a<T_IQ3_XXS, true, true>(of16_ex) &&
                    setup_f16a<T_IQ3_S, true, true>(of16_ex) &&
                    setup_f16a<T_IQ2_XXS, false, true>(of16_ex) && setup_f16a<T_IQ2_XS, false, true>(of16_ex) &&
                    setup_f16a<T_IQ2_S, false, true>(of16_ex) && setup_f16a<T_IQ3_XXS, false, true>(of16_ex) &&
                    setup_f16a<T_IQ3_S, false, true>(of16_ex);
                d.occ_f16a_exact = ok_f16a_ex ? of16_ex : 0;
            }
        }
#endif
    }
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    if constexpr (kKqDownGeo) {
        if (d.ok && !f16c_requested()) {
            int oks_sync = 1 << 20;
            const bool ok_ks_sync =
                setup_f16a_i8tc<T_Q2_K, true>(oks_sync, &d) && setup_f16a_i8tc<T_Q3_K, true>(oks_sync, &d) &&
                setup_f16a_i8tc<T_Q2_0, true>(oks_sync, &d) && setup_f16a_i8tc<T_Q4_K, true>(oks_sync, &d) &&
                setup_f16a_i8tc<T_Q5_K, true>(oks_sync, &d) &&
                setup_f16a_i8tc<T_Q2_K, false>(oks_sync, &d) && setup_f16a_i8tc<T_Q3_K, false>(oks_sync, &d) &&
                setup_f16a_i8tc<T_Q2_0, false>(oks_sync, &d) && setup_f16a_i8tc<T_Q4_K, false>(oks_sync, &d) &&
                setup_f16a_i8tc<T_Q5_K, false>(oks_sync, &d);
            d.occ_kscalar_fp8_sync = ok_ks_sync ? oks_sync : 0;
            int oks_async = 1 << 20;
            const bool ok_ks_async =
                setup_f16a_i8tc_async<T_Q2_K, true>(oks_async, &d) && setup_f16a_i8tc_async<T_Q3_K, true>(oks_async, &d) &&
                setup_f16a_i8tc_async<T_Q2_0, true>(oks_async, &d) && setup_f16a_i8tc_async<T_Q4_K, true>(oks_async, &d) &&
                setup_f16a_i8tc_async<T_Q5_K, true>(oks_async, &d) &&
                setup_f16a_i8tc_async<T_Q2_K, false>(oks_async, &d) && setup_f16a_i8tc_async<T_Q3_K, false>(oks_async, &d) &&
                setup_f16a_i8tc_async<T_Q2_0, false>(oks_async, &d) && setup_f16a_i8tc_async<T_Q4_K, false>(oks_async, &d) &&
                setup_f16a_i8tc_async<T_Q5_K, false>(oks_async, &d);
            d.occ_kscalar_fp8_async = ok_ks_async ? oks_async : 0;
            if (ok_ks_async) {
                (void) setup_f16a_i8tc_async_dm16<T_Q2_K>(&d);
                (void) setup_f16a_i8tc_async_dm16<T_Q3_K>(&d);
                (void) setup_f16a_i8tc_async_dm16<T_Q2_0>(&d);
                (void) setup_f16a_i8tc_async_dm16<T_Q4_K>(&d);
                (void) setup_f16a_i8tc_async_dm16<T_Q5_K>(&d);
            }
            int oks_i8 = 1 << 20;
            const bool ok_ks_i8 =
                setup_kscalar_i8tc<T_Q2_K, true>(oks_i8, &d) && setup_kscalar_i8tc<T_Q3_K, true>(oks_i8, &d) &&
                setup_kscalar_i8tc<T_Q2_0, true>(oks_i8, &d) && setup_kscalar_i8tc<T_Q4_K, true>(oks_i8, &d) &&
                setup_kscalar_i8tc<T_Q5_K, true>(oks_i8, &d) &&
                setup_kscalar_i8tc<T_Q2_K, false>(oks_i8, &d) && setup_kscalar_i8tc<T_Q3_K, false>(oks_i8, &d) &&
                setup_kscalar_i8tc<T_Q2_0, false>(oks_i8, &d) && setup_kscalar_i8tc<T_Q4_K, false>(oks_i8, &d) &&
                setup_kscalar_i8tc<T_Q5_K, false>(oks_i8, &d);
            d.occ_kscalar_i8tc = ok_ks_i8 ? oks_i8 : 0;
            int oks_i8_tr128 = 1 << 20;
            const bool ok_ks_i8_tr128 =
                setup_kscalar_i8tc_tr128<T_Q2_K, true>(oks_i8_tr128, &d) && setup_kscalar_i8tc_tr128<T_Q3_K, true>(oks_i8_tr128, &d) &&
                setup_kscalar_i8tc_tr128<T_Q2_0, true>(oks_i8_tr128, &d) && setup_kscalar_i8tc_tr128<T_Q4_K, true>(oks_i8_tr128, &d) &&
                setup_kscalar_i8tc_tr128<T_Q5_K, true>(oks_i8_tr128, &d) &&
                setup_kscalar_i8tc_tr128<T_Q2_K, false>(oks_i8_tr128, &d) && setup_kscalar_i8tc_tr128<T_Q3_K, false>(oks_i8_tr128, &d) &&
                setup_kscalar_i8tc_tr128<T_Q2_0, false>(oks_i8_tr128, &d) && setup_kscalar_i8tc_tr128<T_Q4_K, false>(oks_i8_tr128, &d) &&
                setup_kscalar_i8tc_tr128<T_Q5_K, false>(oks_i8_tr128, &d);
            d.occ_kscalar_i8tc_tr128 = ok_ks_i8_tr128 ? oks_i8_tr128 : 0;
            int oiq3_i8_tr128 = 1 << 20;
            const bool ok_iq3_i8_tr128 =
                setup_iq3_i8tc_tr128<T_IQ3_XXS, true>(oiq3_i8_tr128, &d) && setup_iq3_i8tc_tr128<T_IQ3_S, true>(oiq3_i8_tr128, &d) &&
                setup_iq3_i8tc_tr128<T_IQ3_XXS, false>(oiq3_i8_tr128, &d) && setup_iq3_i8tc_tr128<T_IQ3_S, false>(oiq3_i8_tr128, &d);
            d.occ_iq3_i8tc_tr128 = ok_iq3_i8_tr128 ? oiq3_i8_tr128 : 0;
            int oiq_2cta = 1 << 20;
            const bool ok_iq_2cta =
                setup_iq_int8_2cta<T_IQ3_XXS, true>(oiq_2cta, &d) && setup_iq_int8_2cta<T_IQ3_S, true>(oiq_2cta, &d) &&
                setup_iq_int8_2cta<T_IQ2_XXS, true>(oiq_2cta, &d) && setup_iq_int8_2cta<T_IQ2_XS, true>(oiq_2cta, &d) &&
                setup_iq_int8_2cta<T_IQ2_S, true>(oiq_2cta, &d) && setup_iq_int8_2cta<T_IQ1_M, true>(oiq_2cta, &d) &&
                setup_iq_int8_2cta<T_IQ3_XXS, false>(oiq_2cta, &d) && setup_iq_int8_2cta<T_IQ3_S, false>(oiq_2cta, &d) &&
                setup_iq_int8_2cta<T_IQ2_XXS, false>(oiq_2cta, &d) && setup_iq_int8_2cta<T_IQ2_XS, false>(oiq_2cta, &d) &&
                setup_iq_int8_2cta<T_IQ2_S, false>(oiq_2cta, &d);
            d.occ_iq_int8_2cta = ok_iq_2cta ? oiq_2cta : 0;
            int oiq1m_async = 1 << 20;
            const bool ok_iq1m_async =
                setup_f16a_i8tc_async<T_IQ1_M, true>(oiq1m_async, &d) &&
                setup_f16a_i8tc_async<T_IQ2_XXS, false>(oiq1m_async, &d) && setup_f16a_i8tc_async<T_IQ2_XS, false>(oiq1m_async, &d) &&
                setup_f16a_i8tc_async<T_IQ2_S, false>(oiq1m_async, &d) && setup_f16a_i8tc_async<T_IQ3_XXS, false>(oiq1m_async, &d) &&
                setup_f16a_i8tc_async<T_IQ3_S, false>(oiq1m_async, &d);
            d.occ_f16a_iq1m_async = ok_iq1m_async ? oiq1m_async : 0;
            if (ok_iq1m_async) {
                (void) setup_f16a_i8tc_async_dm16<T_IQ2_XXS>(&d);
                (void) setup_f16a_i8tc_async_dm16<T_IQ2_XS>(&d);
                (void) setup_f16a_i8tc_async_dm16<T_IQ2_S>(&d);
                (void) setup_f16a_i8tc_async_dm16<T_IQ3_XXS>(&d);
                (void) setup_f16a_i8tc_async_dm16<T_IQ3_S>(&d);
            }
            int oe4_fp16acc = 1 << 20;
            const bool ok_e4_fp16acc =
                setup_f16a_e4m3_fp16acc<T_IQ3_XXS, true>(oe4_fp16acc, &d) && setup_f16a_e4m3_fp16acc<T_IQ3_S, true>(oe4_fp16acc, &d) &&
                setup_f16a_e4m3_fp16acc<T_IQ2_S, true>(oe4_fp16acc, &d) && setup_f16a_e4m3_fp16acc<T_IQ2_XS, true>(oe4_fp16acc, &d) &&
                setup_f16a_e4m3_fp16acc<T_IQ2_XXS, true>(oe4_fp16acc, &d) && setup_f16a_e4m3_fp16acc<T_IQ1_M, true>(oe4_fp16acc, &d) &&
                setup_f16a_e4m3_fp16acc<T_IQ3_XXS, false>(oe4_fp16acc, &d) && setup_f16a_e4m3_fp16acc<T_IQ3_S, false>(oe4_fp16acc, &d) &&
                setup_f16a_e4m3_fp16acc<T_IQ2_S, false>(oe4_fp16acc, &d) && setup_f16a_e4m3_fp16acc<T_IQ2_XS, false>(oe4_fp16acc, &d) &&
                setup_f16a_e4m3_fp16acc<T_IQ2_XXS, false>(oe4_fp16acc, &d) && setup_f16a_e4m3_fp16acc<T_IQ1_M, false>(oe4_fp16acc, &d);
            d.occ_f16a_e4m3_fp16acc = ok_e4_fp16acc ? oe4_fp16acc : 0;
        }
    }
#endif
    if (d.ok && ws_requested()) {
        d.ws = setup_ws<T_IQ2_XXS, true>() && setup_ws<T_IQ2_XS, true>() && setup_ws<T_IQ2_S, true>() &&
               setup_ws<T_IQ3_XXS, true>() && setup_ws<T_IQ3_S, true>() && setup_ws<T_IQ4_XS, true>() &&
               setup_ws<T_Q2_0, false>() && setup_ws<T_IQ4_NL, false>() &&
               (!d.q2n || setup_ws<T_Q2_0, true>());   // (the Q2_0 gate/up of STRATA_PF_FUSED_Q2N=1 too)
        if (!d.ws) std::fprintf(stderr, "prefill fused experts (native): STRATA_PF_FUSED_WS=1 is not available here\n");
    }
    cudaGetLastError();
#endif
    return d;
}

// opt-in on top of STRATA_PF_FUSED=1: STRATA_PF_FUSED_KQ=1 takes UD-Q4_K_XL's formats (the output differs from the FP16
// expert path's at rounding level; KL-gated, see aurora_s23.md)
bool kq_on() {
    // The explicit switch is process-wide; the default depends on the current device and must not be
    // frozen by whichever GPU happened to call first.
    static const int env = [] {
        const char* v = std::getenv("STRATA_PF_FUSED_KQ");
        return (v != nullptr && v[0] != '\0') ? (v[0] == '1' ? 1 : 0) : -1;
    }();
    if (env >= 0) return env == 1;
#if defined(__HIPCC__)
    if (strata::core::rdna23_rx7900xt() && !strata::core::rdna23_exact()) return true;
#if !defined(_WIN32)
    if (!strata::core::halo_q4_fast()) return false;   // Linux: the gfx1151 default only under the Strix Halo switch (STRATA_HALO_Q4=1 fast form)
#endif
    // Round 0215 (STRIX-FIT): on a Strix Halo (gfx1151) under Windows (Linux: STRATA_HALO_Q4=1 fast form) the K-quant experts of UD-Q4_K_XL (Q4_K / Q5_K gate/up, Q5_1 / Q8_0 down)
    // take the fused matrix-core kernels (the F16 ones with STRATA_PF_F16=1, which the gfx1151 prompt set turns on) by default.
    // STRATA_PF_FUSED_KQ=0 or STRATA_GFX1151_DEFAULTS=0 keeps the earlier route.
    // kq_on() is asked per layer and prompt chunk: the device answer is read once per device (0 unknown, else 1 + answer), as 0.1.75.1's whole-answer
    // cache did, and not with a cudaGetDeviceProperties on every call.
    static const bool gfx1151_off = [] {
        const char* off = std::getenv("STRATA_GFX1151_DEFAULTS");
        return off != nullptr && off[0] == '0';
    }();
    if (gfx1151_off) return false;
    static std::atomic<int> per_dev[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    int cached = per_dev[dev].load(std::memory_order_relaxed);
    if (cached == 0) {
        cudaDeviceProp prop;
        bool is1151 = false;
        if (cudaGetDeviceProperties(&prop, dev) == cudaSuccess) is1151 = strata::kernels::gfx_arch_is_gfx1151(prop.gcnArchName);
        else cudaGetLastError();
        cached = 1 + (is1151 ? 1 : 0);
        per_dev[dev].store(cached, std::memory_order_relaxed);
    }
    return cached == 2;
#endif
    return false;
}
// STRATA_PF_F16=1 (gfx11): the formats native_f16_kernel takes (the K-quants are moe_f16_kq.cu's)
bool f16_gu(int t) {
    return t == T_IQ2_XXS || t == T_IQ2_XS || t == T_IQ2_S || t == T_IQ3_XXS || t == T_IQ3_S || t == T_IQ4_XS;
}
bool f16_d(int t) { return t == T_Q2_0 || t == T_IQ4_NL || t == T_Q8_0 || t == T_Q5_0 || (t == T_Q6_K && D_ROWS_K % 256 == 0); }
#if defined(__HIPCC__)
bool tq_hip_requested();   // (STRATA_PF_FUSED_TQ on HIP: below)
bool tq_hip_device(const DevInfo& d);   // (the trellis instances on this device: gfx12, gfx1151 by its own rule; below)
bool q8gu_hip_requested();   // (STRATA_PF_FUSED_Q8GU on HIP: below)
bool q6k_hip_requested();    // (STRATA_PF_FUSED_Q6K on HIP: below)
bool r9700_exact_moe_on() {
    return strata::core::r9700_pf_exact() && strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_EXACT_MOE", false);
}
bool r9700_fused_moe_on() {
    return (strata::core::r9700_pf_fast() && strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_MOE", true)) ||
           r9700_exact_moe_on();
}
bool r9700_w12p_wanted() {
    return r9700_fused_moe_on() && strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_W12P", false);
}
bool r9700_h12p_wanted() {
    return !r9700_w12p_wanted() && r9700_fused_moe_on() && strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_MOE_H12P", true);
}
bool r9700_gu_ok(int t) {
    return t == T_IQ1_M || t == T_IQ2_XXS || t == T_IQ2_XS || t == T_IQ2_S || t == T_IQ3_XXS || t == T_IQ3_S ||
           t == T_IQ4_XS || t == T_Q2_0 || t == T_Q4_K || t == T_Q5_K || t == T_Q6_K || t == T_Q8_0;
}
bool r9700_d_ok(int t) {
    if (t == T_Q2_0 || t == T_IQ4_NL || t == T_Q5_0 || t == T_Q5_1 || t == T_Q8_0) return true;
    if constexpr (D_ROWS_K % 256 == 0) {
        if (t == T_IQ1_M || t == T_Q4_K || t == T_Q5_K || t == T_Q6_K || t == T_IQ4_XS || iq_down_format(t)) return true;
    }
    return false;
}
bool r9700_takes_pair(int gu_type, int d_type) {
    return r9700_gu_ok(gu_type) && r9700_d_ok(d_type);
}
#endif
bool gu_covered(int t) {
    return t == T_IQ2_XXS || t == T_IQ2_XS || t == T_IQ2_S || t == T_IQ3_XXS || t == T_IQ3_S || t == T_IQ4_XS
#if !defined(__HIPCC__)
           || (t == T_Q2_0 && (dev_info().t75 || dev_info().q2n))   // Q2_0 gate/up: the Turing opt-in, or STRATA_PF_FUSED_Q2N=1 on sm_80+
           || ((t == T_Q4_K || t == T_Q5_K) && dev_info().kq)       // STRATA_PF_FUSED_KQ=1 and its kernels set up
           || (t == T_Q8_0 && dev_info().q8gu)                      // STRATA_PF_FUSED_Q8GU=1 and its kernels set up
           || (t == T_Q6_K && dev_info().q6k)                       // STRATA_PF_FUSED_Q6K=1 and its kernels set up
           || ((t == T_TQK6 || t == T_TQ2_T) && dev_info().tq)      // the trellis kernels set up (default on sm_86 with 80+ SMs, or STRATA_PF_FUSED_TQ=1)
           || (t == T_NVFP4 && dev_info().nvfp4)                    // the NVFP4 kernels set up (native_supported: the NVFP4 / NVFP4 pair, its switches)
#endif
#if defined(__HIPCC__)
           || (t == T_Q2_0 && dev_info().w12)   // gfx12: the native Q2_0 pack's gate/up on native_w11_kernel (64-value blocks)
           || ((t == T_Q4_K || t == T_Q5_K) && kq_on())   // the gfx11 kernels only
           || ((t == T_TQK6 || t == T_TQ2_T) && tq_hip_device(dev_info()))   // STRATA_PF_FUSED_TQ=1 on gfx12; gfx1151 by fused_tq_hip.hpp
           || (t == T_Q8_0 && (((dev_info().w12 || (dev_info().g11_wmma && strata::core::rdna23_rx7900xt())) && q8gu_hip_requested()) || (dev_info().g1151 && strata::core::halo_q4_fast())))   // STRATA_PF_FUSED_Q8GU=1 on gfx12 / RX 7900 XT fast mode; STRATA_HALO_Q4=1 fast form on gfx1151
           || (t == T_Q6_K && (((dev_info().w12 || (dev_info().g11_wmma && strata::core::rdna23_rx7900xt())) && q6k_hip_requested()) || (dev_info().g1151 && strata::core::halo_q4_fast())))    // STRATA_PF_FUSED_Q6K=1 on gfx12 / RX 7900 XT fast mode; STRATA_HALO_Q4=1 fast form on gfx1151
           || (t == T_NVFP4 && dev_info().g11_wmma && !dev_info().w12 && h11p_wanted())   // gfx11 WMMA (STRATA_PF_F16=2): native_h11p_kernel<T_NVFP4>
           || (dev_info().w12 && r9700_fused_moe_on() && r9700_gu_ok(t))
#endif
        ;
}
bool d_covered(int t) {
    return t == T_Q2_0 || t == T_IQ4_NL
#if defined(__HIPCC__)
           || ((t == T_Q5_1 || t == T_Q8_0 || ((t == T_Q5_K || t == T_Q6_K) && D_ROWS_K % 256 == 0)) && kq_on())
#endif
        ;
}
// d_covered on this device: STRATA_PF_F16=1 also takes Q8_0 down on gfx11 without STRATA_PF_FUSED_KQ - the F16 kernel
// has no minimum term, and its output already differs from the int8 kernels' (UD-IQ4_XS: the five Q8_0-down layers
// would otherwise leave the fused path for MMQ).
// gfx1151: a Q8_0 down (UD-IQ4_XS and UD-Q4_K_XL keep five layers of it) takes the F16 matrix-core kernel without STRATA_PF_F16,
// whose output differs from the int8 kernels' only for that layer; every other format keeps the bits it has.  Without it those
// layers leave the fused path for MMQ: UD-IQ4_XS 4K / 8K prompts 1,057 / 1,128 against 1,192 / 1,257 tok/s with it (Windows
// gfx1151, eng034 with STRATA_PF_F16=1, which also covers these layers; A/B in phaseA-tests/strix-u).  STRATA_PF_Q8D_F16=0 turns it off.
bool q8d_f16_default(const DevInfo& d) {
#if defined(__HIPCC__)
    if (d.w12 || !(d.g1151 || d.g11)) return false;
    if (d.g11) {
        const char* off11 = std::getenv("STRATA_GFX11_DEFAULTS");
        if (off11 != nullptr && off11[0] == '0') return false;
    }
    static const bool off = [] { const char* v = std::getenv("STRATA_PF_Q8D_F16"); return v != nullptr && v[0] == '0'; }();
    return !off;
#else
    (void) d;
    return false;
#endif
}
// Q5_0 down (UD-IQ4_XS-v31: 33 of 48 layers, with IQ3_XXS or IQ4_XS gate/up).  Round 0217 (Strix Halo): on gfx1151 under Windows these layers take the F16
// matrix-core kernel (native_f16_kernel, the K-quant experts' route: int8 codes q - 16 times the block scale, F16 products, FP16 down rows for the combine) instead
// of leaving the fused path for gather + FP16 dequantize + hipBLASLt (RESULTS-STRIX2.md: 24-29% of the prompt).  It needs the F16 prompt set (STRATA_PF_F16, on by
// default there), so with STRATA_PF_F16=0 the layers keep the earlier route.  STRATA_PF_FUSED_Q50=0 (or STRATA_GFX1151_DEFAULTS=0) turns it off; =1 turns it on
// for any gfx1151 build (Linux: opt-in).  gfx12 (RDNA4) keeps its int8 kernel (native_w11_kernel, int8 codes q - 16: its WMMA layout), reached through the same
// switch.  gfx12 under Linux: ON by default since 0.2.15 (owner 11-10; R9700, UD-IQ4_XS-v31: prompt x1.31 / x1.47 / x1.16 at 4K / 8K / 20K, first-token KL
// against the FP16 path level with the default's, the neutral-writer forced-token gate PASS, first-8K reads PASS in 64 starts); gfx12 under Windows: opt-in
// (not measured there).  STRATA_PF_FUSED_Q50=0 keeps the layers on gather + FP16 dequantize + hipBLASLt (the earlier route, kept two releases).
// The switch means the same everywhere: 1 on, 0 off, unset = the platform's default.
bool q50_on(const DevInfo& d) {
#if defined(__HIPCC__)
    if (!d.w12 && !d.g1151 && !d.g11) return false;
    static const int env = [] { const char* v = std::getenv("STRATA_PF_FUSED_Q50"); return v == nullptr || v[0] == '\0' ? -1 : (v[0] == '1' ? 1 : 0); }();
    if (env >= 0) return env == 1;
    if (d.w12) return strata::core::kGfx12PromptDefaultsOn;   // gfx12: on by default under Linux, opt-in under Windows
    if (d.g11) {
        const char* off11 = std::getenv("STRATA_GFX11_DEFAULTS");
        return !(off11 != nullptr && off11[0] == '0');
    }
#if defined(_WIN32)
    const char* off = std::getenv("STRATA_GFX1151_DEFAULTS");
    return !(off != nullptr && off[0] == '0');
#else
    return false;
#endif
#else
    (void) d;
    return false;
#endif
}
#if defined(__HIPCC__)
// STRATA_PF_FUSED_Q8D on HIP (phase 4, opt-in, gfx12 only): "1" lets a Q8_0 down behind an i-quant gate/up (the pinned UD-IQ4_XS's five Q8_0-down layers:
// IQ3_S / Q8_0 4, IQ4_XS / Q8_0 1) take native_w11_kernel's Q8_0 down instead of MMQ, without STRATA_PF_FUSED_KQ (whose meaning is the K-quant experts).
// The same switch as CUDA's.  No new kernel: the gfx12 int8 Q8_0 down instances exist for the K-quant route.  gfx11 keeps its own rules (q8d_f16_default,
// STRATA_PF_F16): not measured with this switch.
bool q8d_hip_requested() {
    static const bool on = [] { const char* v = std::getenv("STRATA_PF_FUSED_Q8D"); return v != nullptr && v[0] == '1'; }();
    return on;
}
// STRATA_PF_FUSED_TQ on HIP (phase 4, opt-in, gfx12 only): "1" lets Gyro-S's TQK6 / TQK7 and Gyro-M's TQ2_T / TQ2_T layers take native_w11_kernel's
// trellis instances instead of MMQ (the decode is CUDA's: 15-bit states, MMQ's int8 codebook tq_lut_i8, one scale a 128-value block; Hadamard-folded
// downs through the FP32-H epilogue and rot_quant_h_kernel, as on CUDA).  The same switch as CUDA's.  gfx1151: STRATA_PF_TQ_G1151 (below); other gfx11: keeps its path.
bool tq_hip_requested() {
    static const bool on = [] { const char* v = std::getenv("STRATA_PF_FUSED_TQ"); return v != nullptr && v[0] == '1'; }();
    return on;
}
// STRATA_PF_TQ_G1151 (internal): gfx1151 (Strix Halo) takes the trellis instances too, with STRATA_PF_FUSED_TQ=1 (a build without MMQ sets it): 1 on, any other value
// off, unset = fused_tq_hip::kG1151DefaultOn under Windows (STRATA_GFX1151_DEFAULTS=0 off).  The rule: include/strata/prefill/fused_tq_hip.hpp, pinned by
// tests/prefill/fused_tq_hip_test.cpp.  gfx12 is unchanged (STRATA_PF_FUSED_TQ=1 alone); every other HIP device keeps its path.
static int tq_g1151_switch() {
    static const int v = strata::prefill::fused_tq_hip::parse_switch(std::getenv("STRATA_PF_TQ_G1151"));
    return v;
}
static bool tq_g1151_defaults_off() {
    static const bool off = [] { const char* v = std::getenv("STRATA_GFX1151_DEFAULTS"); return v != nullptr && v[0] == '0'; }();
    return off;
}
#if defined(_WIN32)
constexpr bool kTqWin = true;
#else
constexpr bool kTqWin = false;
#endif
// STRATA_PF_TQ_G11 (internal, #6067): gfx1100 / gfx1101 / gfx1102 take both trellis pairs with STRATA_PF_FUSED_TQ=1 (a build without MMQ sets it): 1 on, any other
// value off, unset = fused_tq_hip::kG11DefaultOn.
static int tq_g11_switch() {
    static const int v = strata::prefill::fused_tq_hip::parse_switch(std::getenv("STRATA_PF_TQ_G11"));
    return v;
}
static bool tq_g11(const DevInfo& d) {
    return strata::prefill::fused_tq_hip::g11_on(d.g11, tq_hip_requested(), tq_g11_switch(), strata::prefill::fused_tq_hip::kG11DefaultOn) ||
           strata::prefill::fused_tq_hip::g1103_on(d.g1103, tq_hip_requested(), tq_g11_switch());
}
bool tq_hip_device(const DevInfo& d) {
    return strata::prefill::fused_tq_hip::device_on(d.w12, d.g1151, kTqWin, tq_hip_requested(), tq_g1151_switch(), tq_g1151_defaults_off(),
                                                   strata::prefill::fused_tq_hip::kG1151DefaultOn) || tq_g11(d);
}
static bool tq_hip_pair(const DevInfo& d, bool gyro_s, bool gyro_m) {
    return strata::prefill::fused_tq_hip::pair_on(d.w12, d.g1151, kTqWin, tq_hip_requested(), tq_g1151_switch(), tq_g1151_defaults_off(),
                                                 strata::prefill::fused_tq_hip::kG1151DefaultOn, gyro_s, gyro_m) || (tq_g11(d) && (gyro_s || gyro_m));
}
// STRATA_PF_FUSED_Q8GU on HIP (phase 4, opt-in, gfx12 only): "1" lets a Q8_0 gate/up with a Q8_0 down (the Q8_0 set's 48 layers, UD-Q6_K_XL's one Q8_0
// layer) take native_w11_kernel's Q8_0 gate/up instance instead of MMQ (32-value blocks, two a stage, like the Q8_0 down; the same decode as CUDA's).  The
// same switch as CUDA's.  gfx11: not measured, keeps MMQ.
bool q8gu_hip_requested() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_PF_FUSED_Q8GU");
        return (v != nullptr && v[0] != '\0') ? (v[0] == '1' ? 1 : 0) : -1;
    }();
    if (env >= 0) return env == 1;
    return strata::core::rdna23_rx7900xt() && !strata::core::rdna23_exact();
}
// STRATA_PF_FUSED_Q6K on HIP: "1" lets a Q6_K gate/up take native_w11_kernel's Q6_K gate/up instance instead of MMQ.
bool q6k_hip_requested() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_PF_FUSED_Q6K");
        return (v != nullptr && v[0] != '\0') ? (v[0] == '1' ? 1 : 0) : -1;
    }();
    if (env >= 0) return env == 1;
    return strata::core::rdna23_rx7900xt() && !strata::core::rdna23_exact();
}
#endif
bool d_covered_on(int t, const DevInfo& d) {
#if defined(__HIPCC__)
    if (t == T_Q5_0) return d.w12 ? q50_on(d) : q50_on(d) && f16::requested();   // gfx1151 has no int8 kernel for Q5_0 down (the F16 prompt set must be on); gfx12 has only the int8 one
    if (t == T_Q8_0 && !d.w12 && (f16::requested() || q8d_f16_default(d) || (d.g11_wmma && strata::core::rdna23_rx7900xt() && (q8gu_hip_requested() || q6k_hip_requested())))) return true;
    if (t == T_Q8_0 && d.w12 && (q8d_hip_requested() || q8gu_hip_requested() || q6k_hip_requested())) return true;   // (behind an i-quant gate/up with Q8D, a Q8_0 one with Q8GU, a Q6_K one with Q6K: native_supported)
    if (t == T_Q6_K && d.g11_wmma && !d.w12 && D_ROWS_K % 256 == 0 && strata::core::rdna23_rx7900xt() && q6k_hip_requested()) return true;
    if (t == T_TQK7 || t == T_TQ2_T) return tq_hip_device(d);   // STRATA_PF_FUSED_TQ=1 on gfx12, gfx1151 by fused_tq_hip.hpp (behind a trellis gate/up only: native_supported)
    if (t == T_NVFP4) return d.g11_wmma && !d.w12 && h11p_wanted();   // gfx11 WMMA (STRATA_PF_F16=2): behind an NVFP4 gate/up only (native_supported)
    if (d.w12 && r9700_fused_moe_on() && r9700_d_ok(t)) return true;
#else
#ifdef STRATA_Q4_OPT
    if (iq_down_format(t) && (q4_pf_moe_grouped() || q4_decode_moe_fused_iq())) {
        if (d.occ_nt > 0) return (d.occ_nt_iq_down > 0 || d.occ_iq_down > 0) && !d.ws;
        return d.occ_iq_down > 0 && !d.ws;
    }
#endif
    if (iq_down_format(t)) return d.occ_iq_down > 0 && d.occ_nt <= 0 && !d.ws;
    if (t == T_Q5_0) return d.q50;   // STRATA_PF_FUSED_Q50=1 and its kernels set up (dev_info)
    if (t == T_IQ4_XS) return d.iq4xs_d;
    if (t == T_Q5_1) return d.kq;    // STRATA_PF_FUSED_KQ=1 (behind a K-quant gate/up only: native_supported)
    if (t == T_TQK7 || t == T_TQ2_T) return d.tq;   // STRATA_PF_FUSED_TQ=1 (behind a trellis gate/up only: native_supported)
    if (t == T_NVFP4) return d.nvfp4;               // (behind an NVFP4 gate/up only: native_supported)
    if (t == T_Q8_0) return d.kq8 || d.q8d || d.q8gu || d.q6k;   // STRATA_PF_FUSED_KQ=1, A2 (behind a K-quant gate/up), STRATA_PF_FUSED_Q8D=1 (behind an i-quant one), _Q8GU=1 (behind a Q8_0 one) or _Q6K=1 (behind a Q6_K one): native_supported
#endif
    (void) d;
    return d_covered(t);
}

#if !defined(__HIPCC__)
// Turing: whether the pair has set-up kernels here - the canonical Q2_0 pair, or an i-quant gate/up of kT75Formats (t75_set) with an IQ4_NL (t75_set) or Q2_0 down
// (TUNE-0216: and the K-quant / Q8_0 families dev_info set up on Turing: Q4_K / Q5_K with Q5_1 or Q8_0, Q6_K / Q8_0 gate/up with Q8_0, an i-quant gate/up with Q8_0)
bool t75_pair_ok(const DevInfo& d, int gu_type, int d_type) {
    if (gu_type == T_Q2_0) return d_type == T_Q2_0;
    if (gu_type == T_Q4_K || gu_type == T_Q5_K) return d.kq && (d_type == T_Q5_1 || (d_type == T_Q8_0 && d.kq8));
    if (gu_type == T_Q6_K) return d.q6k && d_type == T_Q8_0;
    if (gu_type == T_Q8_0) return d.q8gu && d_type == T_Q8_0;
    if (t75_bit(gu_type, true) == 0 || (d.t75_set & t75_bit(gu_type, true)) == 0) return false;
    return d_type == T_Q2_0 || (d_type == T_Q8_0 && d.q8d) || (t75_bit(d_type, false) != 0 && (d.t75_set & t75_bit(d_type, false)) != 0);
}
// Turing: the instances a launch can run.  The 64-row (WW 4) instance of a format that did not fit 64 KB does not exist, so such a launch takes the 128-row one
int t75_ww(const DevInfo& d, const NativeGeom& g, int ww) {
    if (ww != 4) return ww;
    const bool gu4 = g.gu_type == T_Q2_0 || (d.t75_w4 & t75_bit(g.gu_type, true)) != 0;
    const bool d4 = g.d_type == T_Q2_0 || (d.t75_w4 & t75_bit(g.d_type, false)) != 0;
    return gu4 && d4 ? 4 : 2;
}
#endif
#if defined(__HIPCC__)
int host_astages() { return ASTAGES; }   // (#2145 defines it for CUDA above; HIP keeps the one depth)
#endif
template <int T, bool GU>
void launch(int ww, unsigned grid, const Batch& b, const NativeGeom& g, const Tables& tb, const void* act,
            const int32_t* src, void* out, float* dm, cudaStream_t s, bool dm16 = false) {
    (void) dm16;
    const uint8_t* a = (const uint8_t*) act;
    uint8_t* o = (uint8_t*) out;
#if !defined(__HIPCC__)
    if constexpr (!GU && (T == T_Q4_K || T == T_Q5_K || T == T_Q6_K)) {
        if (dm16) {
            if (ww == 4) native_kernel_dm16<T, 4><<<grid, THREADS, smem_bytes(T, 4, host_astages(), THREADS, false, GU), s>>>(b, g, tb, a, src, o, dm);
            else native_kernel_dm16<T, 2><<<grid, THREADS, smem_bytes(T, 2, host_astages(), THREADS, false, GU), s>>>(b, g, tb, a, src, o, dm);
            return;
        }
    }
#endif
    if (ww == 4) native_kernel<T, GU, 4><<<grid, THREADS, smem_bytes(T, 4, host_astages(), THREADS, false, GU), s>>>(b, g, tb, a, src, o, dm);
    else native_kernel<T, GU, 2><<<grid, THREADS, smem_bytes(T, 2, host_astages(), THREADS, false, GU), s>>>(b, g, tb, a, src, o, dm);
}
// the NT = 256 kernels (WW 2), their F16 form (STRATA_PF_FUSED_F16) or the warp-specialized kernel (ws:
// STRATA_PF_FUSED_WS)
template <int T, bool GU>
void launch(bool ws, unsigned grid, const WideBatch& b, const NativeGeom& g, const Tables& tb, const void* act,
            const int32_t* src, void* out, float* dm, cudaStream_t s) {
    const uint8_t* a = (const uint8_t*) act;
    uint8_t* o = (uint8_t*) out;
#if STRATA_PF_WIDE_PARAMS
#if !defined(__HIPCC__)   // (native_ws_kernel and the F16 path are CUDA only; d.ws is never set on HIP)
    if (ws)
        native_ws_kernel<T, GU><<<grid, WS_THREADS, ws_smem_bytes(T), s>>>(b, g, tb, a, src, o, dm);
    else if (f16c_requested())
        native_kernel<T, GU, 2, 256, true><<<grid, 256, smem_bytes(T, 2, host_astages(), 256, true, GU), s>>>(b, g, tb, a, src, o, dm);
    else
#else
    (void) ws;
#endif
    native_kernel<T, GU, 2, 256><<<grid, 256, smem_bytes(T, 2, host_astages(), 256, false, GU), s>>>(b, g, tb, a, src, o, dm);
#else   // (never reached: setup_nt / setup_ws report the wide kernels unavailable)
    (void) ws; (void) grid; (void) b; (void) g; (void) tb; (void) a; (void) src; (void) o; (void) dm; (void) s;
#endif
}
#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__)
template <int T>
void launch_nt_iq_down(unsigned grid, const WideBatch& b, const NativeGeom& g, const Tables& tb, const void* act,
                       const int32_t* src, float* dm, cudaStream_t s) {
#if STRATA_PF_WIDE_PARAMS
    native_kernel<T, false, 2, 256, false><<<grid, 256, smem_bytes(T, 2, host_astages(), 256, false, false), s>>>(
        b, g, tb, (const uint8_t*) act, src, nullptr, dm);
#else
    (void) grid; (void) b; (void) g; (void) tb; (void) act; (void) src; (void) dm; (void) s;
#endif
}
template <int T, bool GU>
void launch_f16a(unsigned grid, const WideBatch& b, const NativeGeom& g, const Tables& tb, const uint16_t* act,
                 const int32_t* src, uint16_t* out, float* dm, cudaStream_t s, int f16a_mode = 0, unsigned grid2 = 0,
                 bool dm16 = false) {
#if STRATA_PF_WIDE_PARAMS
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    if (f16a_mode == 7) {
        if constexpr (!GU) {
            if (dm16) {
                native_f16a_i8tc_async_dm16_kernel<T><<<grid, 256, q4_f16a_i8tc_async_smem_bytes(T), s>>>(
                    b, g, tb, reinterpret_cast<const uint8_t*>(act), src, out, dm);
            } else {
                native_f16a_i8tc_async_kernel<T, GU><<<grid, 256, q4_f16a_i8tc_async_smem_bytes(T), s>>>(
                    b, g, tb, reinterpret_cast<const uint8_t*>(act), src, out, dm);
            }
        } else {
            native_f16a_i8tc_async_kernel<T, GU><<<grid, 256, q4_f16a_i8tc_async_smem_bytes(T), s>>>(
                b, g, tb, reinterpret_cast<const uint8_t*>(act), src, out, dm);
        }
    } else
#else
    (void) dm16;
#endif
    if (f16a_mode == 6) {
        native_f16a_smallm_kernel<T, GU><<<grid, 256, q4_f16a_smallm_smem_bytes(T), s>>>(b, g, tb, act, src, out, dm, 1);
    } else if (f16a_mode == 5) {
        native_f16a_kernel<T, GU, true><<<grid, 256, q4_f16a_smem_bytes(T), s>>>(b, g, tb, act, src, out, dm);
        native_f16a_smallm_kernel<T, GU><<<grid2, 256, q4_f16a_smallm_smem_bytes(T), s>>>(b, g, tb, act, src, out, dm, 1);
    } else if (f16a_mode == 4)
        native_f16a_smallm_kernel<T, GU><<<grid, 256, q4_f16a_smallm_smem_bytes(T), s>>>(b, g, tb, act, src, out, dm, 0);
    else if (f16a_mode == 3)
        native_f16a_i8tc_kernel<T, GU><<<grid, 256, q4_f16a_i8tc_smem_bytes(T), s>>>(b, g, tb, act, src, out, dm);
    else if (f16a_mode == 2) {
        if constexpr (T == T_IQ3_XXS)
            native_f16a_opt_kernel<T, GU><<<grid, 256, q4_f16a_opt_smem_bytes(T), s>>>(b, g, tb, act, src, out, dm);
        else
            native_f16a_fast_kernel<T, GU><<<grid, 256, q4_f16a_fast_smem_bytes(T), s>>>(b, g, tb, act, src, out, dm);
    }
    else if (f16a_mode == 1)
        native_f16a_opt_kernel<T, GU><<<grid, 256, q4_f16a_opt_smem_bytes(T), s>>>(b, g, tb, act, src, out, dm);
    else
        native_f16a_kernel<T, GU><<<grid, 256, q4_f16a_smem_bytes(T), s>>>(b, g, tb, act, src, out, dm);
#else
    (void) grid; (void) b; (void) g; (void) tb; (void) act; (void) src; (void) out; (void) dm; (void) s; (void) f16a_mode; (void) grid2;
#endif
}
#endif

// The work item's shape for a layer of `n` routed rows over `n_expert` experts: 128 routed rows when an expert has
// about one such tile (56 to 112 rows on average), else 64.  Measured on the RTX 5070 (tests/cuda/prefill_fused_iq_test,
// a layer of 2048 / 3584 / 8192 tokens, ms, 64 -> 128): IQ2_S 5.2 -> 6.7, 9.5 -> 9.3, 17.5 -> 19.5; IQ2_XXS 4.2 ->
// 5.8, 7.4 -> 7.6, 13.6 -> 16.5; IQ3_S 5.6 -> 6.6, 10.2 -> 8.8, 18.4 -> 19.0; IQ3_XXS 5.1 -> 6.3, 9.1 -> 8.3, 16.5 ->
// 17.5 (256 rows was slower still).  STRATA_PF_FUSED_TILE=64|128 forces one.
#if !defined(__HIPCC__)
// (staging) what the weight copies assume of a launch: the expert blobs are device memory (the prompt path's expert cache slots and its stage ring), not a host-mapped
// pointer, and every row and offset is 2-byte aligned (the decode reads 16-bit words at the same offsets inside the shared-memory window).  A launch that breaks it
// does not end the process: it takes the unstaged 64-row kernel of the same formats (same output bits), whatever STRATA_PF_FUSED_TILE says, and the first such launch of a
// process logs one line.  Checked on the first 256 launches of a process only (a pointer query is a driver call); once one launch failed, every later launch of the process
// takes the unstaged kernel without asking (fused_tile::StagedGuard: the decision is a pure function, tests/prefill/fused_tile_rule_test.cpp).
std::mutex g_staged_mu;
strata::prefill::fused_tile::StagedGuard g_staged_guard;
int g_staged_fallbacks = 0;   // launches that took the unstaged kernel for this reason (the GPU test reads it)

bool staged_blobs_ok(const Batch& b, const NativeGeom& g) {
    namespace ft = strata::prefill::fused_tile;
    {
        std::lock_guard<std::mutex> lk(g_staged_mu);
        const ft::StagedGuard::Step st = g_staged_guard.next();
        if (st == ft::StagedGuard::Step::kTrust) return true;
        if (st == ft::StagedGuard::Step::kUnstaged) { ++g_staged_fallbacks; return false; }
    }
    char why[256];
    why[0] = 0;
    bool ok = ft::staged_geometry_ok(g.gu_row, g.d_row, g.up_off, g.down_off);
    if (!ok) {
        std::snprintf(why, sizeof why, "rows and offsets must be 2-byte aligned (gu_row %zu d_row %zu up_off %zu down_off %zu)", g.gu_row, g.d_row, g.up_off, g.down_off);
    } else {
        for (int e = b.e0; e < b.e1; ++e) {
            const uint8_t* p = b.blob[e - b.e0];
            if (p == nullptr) {
                std::fprintf(stderr, "prefill fused experts (native): null device blob for expert %d\n", e);
                std::exit(1);
            }
            cudaPointerAttributes pa{};
            ft::BlobMem m = ft::BlobMem::kUnknown;
            if (cudaPointerGetAttributes(&pa, p) != cudaSuccess) cudaGetLastError();   // (not a pointer the driver knows: the launch's own error says so)
            else m = pa.type == cudaMemoryTypeDevice ? ft::BlobMem::kDevice : pa.type == cudaMemoryTypeManaged ? ft::BlobMem::kManaged : pa.type == cudaMemoryTypeHost ? ft::BlobMem::kHost : ft::BlobMem::kUnregistered;
            if (!ft::staged_blob_ok(m, reinterpret_cast<uintptr_t>(p))) {
                std::snprintf(why, sizeof why, "expert blobs must be in device memory at 2-byte aligned addresses (expert %d: %p, memory type %d)", e, (const void*) p, (int) pa.type);
                ok = false;
                break;
            }
        }
    }
    std::lock_guard<std::mutex> lk(g_staged_mu);
    if (g_staged_guard.report(ok))
        std::fprintf(stderr, "prefill fused experts (native): %s; this launch and every later one in this process take the unstaged kernel (same results, slower)\n", why);
    if (!ok) ++g_staged_fallbacks;
    return ok;
}
#endif
// `staged`: the launch's gate/up kernel is a weight-staging instance (sw_on); the rule then takes 128 rows from every size on the sm_86 / sm_120 cards under 80 SMs.
// `wide`: the launch's gate/up is Q6_K or Q8_0: on sm_86 cards with 40+ SMs the rule takes 128 rows above 112 rows an expert (fused_tile_rule.hpp).
// `kq`: 0, or the launch's pair is one of Flash-Next's K-quant pairs (fused_tile::kq_flash_kind: 1 a Q5_1 down, 2 a Q8_0 down): on sm_86-class cards with 80-99 SMs the rule takes 128 rows from 5.8 rows an expert up.
// STRATA_PF_FUSED_TILE=64|128 as a work item (4 / 2), 0 when the variable does not force one.  Read once.
int forced_ww() {
    static const int forced = [] {
        const char* v = std::getenv("STRATA_PF_FUSED_TILE");
        const int t = v ? std::atoi(v) : 0;
        return t == 64 ? 4 : t == 128 ? 2 : 0;
    }();
    return forced;
}
int pick_ww(int64_t n, int n_expert, bool staged, bool wide, int kq) {
    const int forced = forced_ww();
    if (forced) return forced;
    // the rule itself (the card classes, the thresholds and the measurements behind them) is include/strata/prefill/fused_tile_rule.hpp, a pure function the unit test
    // tests/prefill/fused_tile_rule_test.cpp pins for every measured card class.  STRATA_PF_TILE_DEBUG=1 prints the choice of every launch of a class that has its own rule.
    const DevInfo& d = dev_info();
    const strata::prefill::fused_tile::Pick pk = strata::prefill::fused_tile::pick({d.s120, d.s121, d.sms, d.s86, d.s120_mid_all}, n, n_expert, staged, wide, kq);
    using strata::prefill::fused_tile::Why;
    if (pk.why != Why::kBand) {
        static const bool dbg = [] { const char* v = std::getenv("STRATA_PF_TILE_DEBUG"); return v != nullptr && v[0] == '1'; }();
        if (dbg) {
            const double avg = (double) n / std::max(n_expert, 1);
            const char* cls = pk.why == Why::kS121 ? "s121" : pk.why == Why::kS120Small ? "s120 small" : pk.why == Why::kStaged ? "staged" : pk.why == Why::kS86Wide ? "s86 wide" : pk.why == Why::kS86Kq ? "s86 kq" : pk.why == Why::kS120Kq ? "s120 kq" : "s120";
            std::fprintf(stderr, "strata: fused tile: rows %lld experts %d avg %.1f %s yes -> ww %d\n", (long long) n, n_expert, avg, cls, pk.ww);
        }
    }
    return pk.ww;
}

// The work item of one launch of the native kernels: pick_ww's, unless the launch has a weight-staging kernel (`staged`: its gate/up kernel is one; the down's is looked at here) and
// the staging check fails (staged_blobs_ok), in which case the unstaged 64-row instances run (fused_tile::kUnstagedWw), also when STRATA_PF_FUSED_TILE=128 forces the 128-row tile.
// Every call site that launches `launch<...>` with a ww from pick_ww on a batch of blobs takes its ww from here.
int launch_ww(const Batch& b, const NativeGeom& g, int64_t n, int n_expert, bool staged, bool wide, int kq = 0) {
#if !defined(__HIPCC__)
    {   // Turing has no staging kernels (no cp.async: ASTAGES_DEV 2), so the blob check does not apply; only the instances that fit 64 KB exist.  Its own tile rule
        // (fused_tile::t75_pick: an i-quant gate/up takes 128 rows from above 56 rows an expert, a Q2_0 gate/up keeps the band); STRATA_PF_FUSED_TILE still forces one.
        const DevInfo& dv = dev_info();
        if (dv.t75) {
            const int f = forced_ww();
            return t75_ww(dv, g, f != 0 ? f : strata::prefill::fused_tile::t75_pick(n, n_expert, g.gu_type == T_Q2_0));
        }
    }
    if ((staged || sw_on(g.d_type, false)) && !staged_blobs_ok(b, g)) return strata::prefill::fused_tile::kUnstagedWw;
#else
    (void) b;
    (void) g;
#endif
    return pick_ww(n, n_expert, staged, wide, kq);
}
#endif
}  // namespace
#if !defined(STRATA_FUSED_DECODE_ONLY)

// Launches that took the unstaged kernel because the staging check failed (see staged_blobs_ok); 0 in a HIP build, which has no staging kernels.
int staged_blob_fallbacks() {
#if !defined(__HIPCC__)
    std::lock_guard<std::mutex> lk(g_staged_mu);
    return g_staged_fallbacks;
#else
    return 0;
#endif
}

bool gfx12_iq2s_default() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PF_FUSED_IQ2S");
        const char* all = std::getenv("STRATA_PF_FUSED");
        // ON by default on gfx12 (owner decision 11-01, amd-q RESULTS.md section 12; the quick quality suite lost 2 of 19 tasks with it on, the full suite
        // decided).  STRATA_PF_FUSED_IQ2S=0 turns it off, as does STRATA_PF_FUSED=0.
        return strata::core::kGfx12PromptDefaultsOn && !(v != nullptr && v[0] == '0') && !(all != nullptr && all[0] == '0');
    }();
    return on;
}

#if defined(__HIPCC__)
// IQ2_XXS / IQ2_XS gate/up on gfx12 (the IQ3_XXS pack's 19 layers that kept MMQ, and the IQ2_XS sets): ON by default under Linux since 0.2.15 (owner 11-10;
// R9700, IQ3_XXS: prompt x1.17 / x1.14 / x1.13 at 4K / 8K / 20K, first-token KL against the FP16 path level with the default's, the neutral-writer forced-token
// gate PASS, first-8K reads PASS).  STRATA_PF_FUSED_IQ2X=0 keeps these layers on MMQ (the earlier route, kept two releases), as does STRATA_PF_FUSED=0.
// Windows gfx12: opt-in (STRATA_PF_FUSED=1), as before.  Like gfx12_iq2s_default, native_supported applies it to gfx12 cards only (d.w12).
static bool gfx12_iq2x_default() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PF_FUSED_IQ2X");
        const char* all = std::getenv("STRATA_PF_FUSED");
        return strata::core::kGfx12PromptDefaultsOn && !(v != nullptr && v[0] == '0') && !(all != nullptr && all[0] == '0');
    }();
    return on;
}
#endif

#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
static bool native_supported_legacy(int gu_type, int d_type, int env_set, int env);
#endif

bool native_supported(int gu_type, int d_type) {
    static const bool off = [] {   // STRATA_PF_FUSED_NATIVE=0: the native packs keep MMQ under STRATA_PF_FUSED=1 (A/B)
        const char* v = std::getenv("STRATA_PF_FUSED_NATIVE");
        return v != nullptr && v[0] == '0';
    }();
    // gfx12: fused::available() (the Q2_0 pack's expert_w11_kernel, not ported) stays false, so requested() does too; the
    // same opt-in (STRATA_PF_FUSED=1) is read here.  Every other device: requested() as before.
    // unset: on by default on gfx12 for IQ3_S, IQ3_XXS and (148-amd) Q2_0 gate/up (R9700: prompt +13..+20%, first-token KL against the FP16
    // prompt path equal to MMQ's within noise, 96 prompts each; Q2_0: prompt 4K +16.7%, 20K +19.0%, teacher-forced KL 0.0004 / 0.0016,
    // tasks equal to MMQ's); STRATA_PF_FUSED=0 turns it off, =1 keeps the opt-in for every covered format
    static const int env_set = [] {
        const char* v = std::getenv("STRATA_PF_FUSED");
        return v == nullptr || v[0] == '\0' ? -1 : (v[0] == '1' ? 1 : 0);
    }();
    // the small-card prompt path (pf_fused_override.hpp) reads an unset STRATA_PF_FUSED as 1
    const int env = strata::prefill::pf_fused_env_effective(env_set, strata::prefill::pf_fused_override().load(std::memory_order_relaxed));
    if (off || env == 0) return false;
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    {
        const DevInfo& d = dev_info();
        if (q4_kscalar_i8tc_pair_active(gu_type, d_type, d) || q4_kscalar_fp8_pair_active(gu_type, d_type, d) ||
            q4_iq1m_fused_pair_active(gu_type, d_type, d) || q4_iq3_i8tc_pair_active(gu_type, d_type, d) ||
            q4_iq_int8_2cta_pair_active(gu_type, d_type, d) || q4_e4m3_fp16acc_pair_active(gu_type, d_type, d)) {
            return strata::prefill::pf_fused_override().load(std::memory_order_relaxed) != 0 && d.ok;
        }
    }
    return native_supported_legacy(gu_type, d_type, env_set, env);
}

static bool native_supported_legacy(int gu_type, int d_type, int env_set, int env) {
#endif
    bool covered = gu_covered(gu_type);
#if !defined(__HIPCC__) && !defined(STRATA_FUSED_GEO_N_EMBD)
    // The native W4A4 kernels are independent of W4A8 setup: a failed W4A8 occupancy check must not
    // suppress W4A4 on a capable device. wanted() also checks the model's input scales.
    if (!covered && gu_type == T_NVFP4 && d_type == T_NVFP4) covered = strata::prefill::fp4_tc::wanted();
#endif
    if (!covered) return false;
    if (strata::prefill::pf_fused_override().load(std::memory_order_relaxed) == 0) return false;   // the small-card prompt path (pf_fused_override.hpp)
#if !defined(__HIPCC__)
    if (iq_down_format(d_type)) {
        const DevInfo& d = dev_info();
        return strata::prefill::fused_tile::default_gate_format(gu_type) && d_covered_on(d_type, d) &&
               (env == 1 || strata::prefill::fused_tile::takes_by_default({d.s120, d.s121, d.sms, d.s86}, false, false, false));
    }
    // CUDA, a K-quant gate/up: a Q4_K / Q5_K gate/up with a Q5_1 (or, with the Q8_0 down kernels set up, Q8_0) down takes the fused
    // kernels on any sm_80+ card whose K-quant kernels were set up: by default on the cards of fused_tile::kq_takes (dev_info), with
    // STRATA_PF_FUSED_KQ=1 on every card, never with STRATA_PF_FUSED_KQ=0; other downs keep MMQ for now.  A Q5_1
    // down needs the code sums only the K-quant gate/up epilogue writes, so it is never taken behind another gate/up.  Not with the
    // NT = 256 / warp-specialized opt-ins (no K-quant form): MMQ.
    // CUDA, a Q8_0 down behind an i-quant gate/up (phase 4, opt-in): with STRATA_PF_FUSED_Q8D=1 such a layer takes the fused kernels on
    // any sm_80+ card whose Q8_0 down kernels were set up, whatever the 80-SM rule says (the pinned UD-IQ4_XS's five Q8_0-down layers;
    // its other 43 layers follow their own rule).  Not behind the Q2_0 gate/up of STRATA_PF_FUSED_Q2N, not with the NT = 256 /
    // warp-specialized opt-ins (no Q8_0 form): MMQ.
    // A Q8_0 gate/up (phase 4, opt-in STRATA_PF_FUSED_Q8GU=1; gu_covered checked q8gu above): with a Q8_0 down only, same conditions.
    if (gu_type == T_Q8_0) {
        const DevInfo& d = dev_info();
        return d_type == T_Q8_0 && d.ok && d.q8gu && d.occ_nt <= 0 && !d.ws;
    }
    // A Q6_K gate/up (phase 4, opt-in STRATA_PF_FUSED_Q6K=1; gu_covered checked q6k above): with a Q8_0 down only, same conditions.
    if (gu_type == T_Q6_K) {
        const DevInfo& d = dev_info();
        // (kKqDownGeo: UD-Q6_K_XL / UD-Q6_K, a Q6_K gate/up with a Q6_K down, on the Q6_K down instance of the K-quant set (d.kqd); no minimum, so no code sums are read)
        return (d_type == T_Q8_0 || (kKqDownGeo && d_type == T_Q6_K && d.kqd)) && d.ok && d.q6k && d.occ_nt <= 0 && !d.ws;
    }
    // The trellis pairs (phase 4; default on sm_86 with 80+ SMs, STRATA_PF_FUSED_TQ=1 on any sm_80+ card; d.tq): Gyro-S's TQK6 / TQK7 and Gyro-M's TQ2_T / TQ2_T only, same conditions.  (A trellis
    // down behind any other gate/up, or the reverse: MMQ.)
    if (is_tq(gu_type) || is_tq(d_type)) {
        // the compiled geometry must suit the trellis path: whole 128-value blocks along both K, and (a folded down) the FP32 H of a row,
        // n_ff floats, inside the row's own n_embd-float down-output row (set_down_rotation's invariant); the geometry checks allow n_ff up to
        // 1,100 and n_embd down to 1,024, so a geometry that breaks it declines the trellis fused path (MMQ) instead of overrunning the row
        constexpr bool geo_ok = D_ROWS_K <= D_ROWS_N && D_ROWS_K % 128 == 0 && GU_ROWS_K % 128 == 0;
        const DevInfo& d = dev_info();
        // Gyro-S's pair follows the default rule (d.tq); Gyro-M's TQ2_T / TQ2_T has no gate series yet: only with STRATA_PF_FUSED_TQ=1 (fused_tq::gyro_m_on)
        const bool pair = (gu_type == T_TQK6 && d_type == T_TQK7) || (gu_type == T_TQ2_T && d_type == T_TQ2_T && strata::prefill::fused_tq::gyro_m_on(tq_env()));
        return geo_ok && pair && d.ok && d.tq && !d.t75 && d.occ_nt <= 0 && !d.ws;
    }
    // NVFP4 (ModelOpt packs), the NVFP4 / NVFP4 pair only (a mixed pair keeps MMQ or the FP16 path): taken when STRATA_PF_FUSED is 1 AS SET (by the user, or by a build without MMQ, whose
    // start-up sets it) - so a build with MMQ keeps its MMQ w4a8 default unless the switch is given - and STRATA_PREFILL_NVFP4 is unset or w4a8 (fp16 asks for the exact reference
    // path, w4a4 for Blackwell's FP4 MMA: both stay as they are).  The kernels' arithmetic is MMQ's w4a8 class (int8 products, FP32 scales, the weight_scale_2 values on the FP32 products).
    // Not with the NT = 256 / warp-specialized opt-ins (no NVFP4 form of theirs).
    if (gu_type == T_NVFP4 || d_type == T_NVFP4) {
#if !defined(STRATA_FUSED_GEO_N_EMBD)
        const bool fp4_avail = strata::prefill::fp4_tc::available();
#else
        constexpr bool fp4_avail = false;
#endif
        bool degraded = false;
        // This branch requires explicit STRATA_PF_FUSED=1 below. Prefer its W4A8 kernels on a non-FP4
        // device even if an MMQ build is present; fp16 still explicitly selects the reference path.
        const bool mode_ok = strata::prefill::nvfp4_fused_covers(std::getenv("STRATA_PREFILL_NVFP4"), fp4_avail,
                                                                 false, &degraded);
        const DevInfo& d = dev_info();
        const bool dev_covers = fp4_avail || (d.ok && d.nvfp4);
        const bool takes = gu_type == T_NVFP4 && d_type == T_NVFP4 && env_set == 1 && mode_ok && dev_covers &&
                           !d.t75 && d.occ_nt <= 0 && !d.ws;
        if (degraded && takes) {
            static std::atomic_flag said_deg = ATOMIC_FLAG_INIT;
            if (!said_deg.test_and_set(std::memory_order_relaxed)) {
                std::fprintf(stderr, "strata: STRATA_PREFILL_NVFP4=w4a4 requested, but native Blackwell FP4 tensor-core "
                                     "prompt kernels are not active on this device/build; staying on fused W4A8 tensor "
                                     "cores instead of falling back to FP16 cuBLAS\n");
            }
        }
        return takes;
    }
    if (d_type == T_Q8_0 && gu_type != T_Q4_K && gu_type != T_Q5_K) {
        const DevInfo& d = dev_info();
        return gu_type != T_Q2_0 && d.ok && d.q8d && (!d.t75 || (d.t75_set & t75_bit(gu_type, true)) != 0) && d.occ_nt <= 0 && !d.ws;
    }
    if constexpr (kKqDownGeo) {   // Qwen4's UD-Q4_K_XL: a Q4_K / Q5_K gate/up with a Q5_K / Q6_K down (STRATA_PF_FUSED_KQD; the minimum's code sums come from the same gate/up epilogue as the Q5_1 down's)
        if ((gu_type == T_Q4_K || gu_type == T_Q5_K) && (d_type == T_Q5_K || d_type == T_Q6_K)) {
            const DevInfo& d = dev_info();
            return d.ok && d.kq && d.kqd && !d.t75 && d.occ_nt <= 0 && !d.ws;
        }
        if (gu_type == T_IQ4_XS && d_type == T_Q4_K) {   // UD-IQ4_XS: the i-quant gate/up writes the code sums the Q4_K down's minimum reads (kKqDownGeo, above); the card class is the K-quant set's (d.kq)
            const DevInfo& d = dev_info();
            return d.ok && d.kq && d.kqd4 && !d.t75 && d.occ_nt <= 0 && !d.ws;
        }
    }
    if (gu_type == T_Q4_K || gu_type == T_Q5_K || d_type == T_Q5_1 || d_type == T_Q8_0) {
        const DevInfo& d = dev_info();
        return (gu_type == T_Q4_K || gu_type == T_Q5_K) && (d_type == T_Q5_1 || (d_type == T_Q8_0 && d.kq8)) && d.ok && d.kq &&
               d.occ_nt <= 0 && !d.ws;
    }
    // CUDA, a Q5_0 down (phase 4 step 1, opt-in): with STRATA_PF_FUSED_Q50=1 such a layer takes the fused kernels on any sm_80+ card
    // whose Q5_0 kernels were set up, whatever the 80-SM rule below says (STRATA_PF_FUSED=0 still turns every fused kernel off, above).
    // Not with the NT = 256 / warp-specialized opt-ins (their kernels have no Q5_0 form): those layers keep the FP16 path.
    if (d_type == T_Q5_0) {
        const DevInfo& d = dev_info();
        return d.ok && d.q50 && !d.t75 && d.occ_nt <= 0 && !d.ws;
    }
    if (d_type == T_IQ4_XS) {
        const DevInfo& d = dev_info();
        if (!d.ok || !d.iq4xs_d || d.t75 || d.occ_nt > 0 || d.ws) return false;
    }
    // CUDA: unset, on by default on a compute capability 12.0 card with 80+ SMs (sm120_series.hpp, STRATA_SM120_PERF=0 off) for the gate/up
    // formats measured there - the IQ3_S pack's IQ2_S, IQ3_XXS, IQ3_S and IQ4_XS layers with IQ4_NL / Q2_0 down (RTX PRO 5000:
    // prompt +7.0% 4K, +5.2% 20K, +3.4% 98K; teacher-forced KL against MMQ 0.0002 over 5998 positions, 0.0010 over 1760 long
    // ones; first-token KL against the FP16 prompt path 0.01181 vs MMQ's 0.01236 over 48 prompts; HumanEval, reasoning,
    // agent, needles, CJK and tool calls the same).  The same on a compute capability 8.6 card with 80+ SMs (RTX A6000, 84 SMs, IQ3_S pack, 11-11: prompt +6.7% 4K, +3.6% 8K,
    // +1.0% 20K, 5/5 each; first-token KL against the FP16 prompt path at or below MMQ's at 2,048 / 4K / 8K / 20K; neutral-writer
    // forced-token gate PASS over 48 prompts; small chunks, agent, first 8K read, backstop as MMQ; STRATA_PF_FUSED_SM86=0 off).
    // IQ2_XXS / IQ2_XS gate/up (the IQ3_XXS and IQ2_XS packs) joined on 11-12 on the owner's word (RTX A6000, IQ3_XXS pack: prompt time fused / MMQ-mixed 0.874-0.976 from 300 to 8,193
    // tokens on the integration head, 5 rounds; teacher-forced KL vs the FP16 prompt path 0.965 / 1.062 / 1.072 / 1.008 at 512 / 1,000 / 2,048 / 8,192 ids; the rule: fused_tile_rule.hpp).
    // Every other CUDA card (and the 40-79 SM cards for every launch outside the staged class): opt-in as before.
    if (env < 0) {
        // the native Q2_0 pack's Q2_0 / Q2_0 layers: only with STRATA_PF_FUSED_Q2N=1 (d.q2n), on any sm_80+ card
        if (gu_type == T_Q2_0) { const DevInfo& d = dev_info(); return d.ok && d.q2n && d_type == T_Q2_0 && d_covered_on(d_type, d); }
        if (!strata::prefill::fused_tile::default_gate_format(gu_type)) return false;   // IQ2_XXS / IQ2_XS joined 11-12 (owner), see fused_tile_rule.hpp
        const DevInfo& d = dev_info();
        // 12.0 and 8.6 cards with 80+ SMs (RTX PRO 5000 / 6000, RTX 5080 / 5090; RTX A6000 / A40, RTX 3090 / 3090 Ti / 3080 Ti), and since 11-12 8.0 and 8.9 cards (A100; RTX 4090 / 4080 Super, RTX 6000 Ada: the same code, no card run) take every format of the default list;
        // on an RTX 5070 (48 SMs, IQ2_XS pack, experts partly in RAM) the fused kernels were 4.7% slower on 20K prompts (0/6 pairs), so the 40-79 SM cards take only the staged launches below
        // (the unstaged formats keep MMQ there unless STRATA_PF_FUSED=1)
        // The sm_86 / sm_120 cards with 40-79 SMs (RTX A4000, RTX 5070 class) also take the launches with a staged gate/up kernel (IQ3_XXS / IQ3_S / IQ4_XS) and an IQ4_NL / Q2_0 down, by default since
        // the owner's word of 11-12 (RTX A4000, IQ3_XXS set, end to end: prompt time MMQ / fused 1.000 / 1.003 / 1.028 / 1.012 at 2K / 4K / 8K / 20K, forced-token KL against the FP16 prompt path
        // 0.930 [0.881, 0.988] at 2,048 and 0.973 [0.898, 1.057] at 8,192 ids); STRATA_PF_FUSED_SM40=0 takes them back to MMQ (a diagnostic like STRATA_PF_FUSED_SM86=0).  The rule itself is
        // fused_tile::default_takes_env (unit-tested over every card flag, SM count, switch state and launch kind).  This whole branch is CUDA-only (the #if !defined(__HIPCC__) above): a HIP build never reads it.
        static const int sm40_env = [] { const char* v = std::getenv("STRATA_PF_FUSED_SM40"); return v == nullptr ? -1 : (v[0] == '0' ? 0 : 1); }();
        return d.ok && strata::prefill::fused_tile::default_takes_env(env, {d.s120, d.s121, d.sms, d.s86}, sm40_env, sw_on(gu_type, true), d_type == T_IQ4_NL || d_type == T_Q2_0 || (d_type == T_IQ4_XS && d.iq4xs_d), gu_type) && !d.t75 &&
               d_covered_on(d_type, d);
    }
    if (gu_type == T_Q2_0 && d_type != T_Q2_0) return false;   // the opt-in (STRATA_PF_FUSED=1 as well) takes the Q2_0 / Q2_0 pair only
#endif
#if defined(__HIPCC__)
    // The trellis pairs on gfx12 (opt-in STRATA_PF_FUSED_TQ=1; gu_covered checked it above) and on gfx1151 (tq_hip_pair): Gyro-S's TQK6 / TQK7 and Gyro-M's TQ2_T / TQ2_T only, with
    // CUDA's geometry rule (whole 128-value blocks along both K; a folded down's FP32 H row inside the row's own n_embd-float output row).  Any other
    // pairing with a trellis format: MMQ.
    if (is_tq(gu_type) || is_tq(d_type)) {
        constexpr bool geo_ok = D_ROWS_K <= D_ROWS_N && D_ROWS_K % 128 == 0 && GU_ROWS_K % 128 == 0;
        const DevInfo& d = dev_info();
        // gfx1151 (fused_tq_hip.hpp): Gyro-S's pair by STRATA_PF_TQ_G1151 and its default, Gyro-M's only with STRATA_PF_TQ_G1151=1
        return geo_ok && d.ok && tq_hip_pair(d, gu_type == T_TQK6 && d_type == T_TQK7, gu_type == T_TQ2_T && d_type == T_TQ2_T);
    }
    // A Q8_0 gate/up on gfx12 (opt-in STRATA_PF_FUSED_Q8GU=1), RX 7900 XT fast mode, or the Strix Halo (STRATA_HALO_Q4=1 fast form): with a Q8_0 down only.
    if (gu_type == T_Q8_0) {
        const DevInfo& d = dev_info();
        const bool arch_ok = d.w12 || (d.g11_wmma && strata::core::rdna23_rx7900xt());
        return d_type == T_Q8_0 && d.ok && ((arch_ok && q8gu_hip_requested()) || (d.g1151 && strata::core::halo_q4_fast()));
    }
    // A Q6_K gate/up on gfx12 (opt-in STRATA_PF_FUSED_Q6K=1) or RX 7900 XT fast mode: with Q8_0 (or Q6_K on gfx1100 when D_ROWS_K % 256 == 0) down; on the Strix Halo (STRATA_HALO_Q4=1 fast form):
    // Q6_K or Q8_0 down (e.g. UD-Q6_K_XL).
    if (gu_type == T_Q6_K) {
        const DevInfo& d = dev_info();
        const bool arch_ok = d.w12 || (d.g11_wmma && strata::core::rdna23_rx7900xt());
        const bool d_ok = d_type == T_Q8_0 || (d.g11_wmma && !d.w12 && D_ROWS_K % 256 == 0 && d_type == T_Q6_K);
        const bool halo_q6 = d.g1151 && strata::core::halo_q4_fast() &&
                             (d_type == T_Q8_0 || (d_type == T_Q6_K && D_ROWS_K % 256 == 0));
        return d.ok && ((d_ok && arch_ok && q6k_hip_requested()) || halo_q6);
    }
    // NVFP4 / NVFP4 pair on gfx11 WMMA (STRATA_PF_F16=2): native_h11p_kernel<T_NVFP4> (applies per-expert s_gate/s_up/s_down tail in FP32 epilogue).
    if (gu_type == T_NVFP4 || d_type == T_NVFP4) {
        static const bool mode_ok = [] { const char* v = std::getenv("STRATA_PREFILL_NVFP4"); return v == nullptr || v[0] == '\0' || std::strcmp(v, "w4a8") == 0; }();
        const DevInfo& d = dev_info();
        return gu_type == T_NVFP4 && d_type == T_NVFP4 && mode_ok && d.ok && d.g11_wmma && !d.w12 && h11p_wanted();
    }
    // K-quant pairs on RX 7900 XT (gfx1100) fast mode (!STRATA_RDNA23_EXACT): opt into native_w11_kernel without needing STRATA_PF_FUSED=1.
    if ((gu_type == T_Q4_K || gu_type == T_Q5_K) && strata::core::rdna23_rx7900xt() && !strata::core::rdna23_exact() && kq_on()) {
        const DevInfo& d = dev_info();
        return d.ok && d.g11_wmma && !d.w12 && d_covered_on(d_type, d);
    }
    // R9700 (gfx1201, >=30 GiB, STRATA_R9700_Q4=1 fast mode): unlock fused MoE for GSQ-RCO-IQ3_S and UD-Q*_K_XL pairs.
    if (r9700_fused_moe_on()) {
        const DevInfo& d = dev_info();
        if (d.ok && d.w12 && r9700_takes_pair(gu_type, d_type)) return true;
    }
#endif
    // default: only these three; the Q2_0 one (148-amd) is on Linux only: on Windows it is opt-in (STRATA_PF_FUSED=1) until tested there.
    // AMD-Q (owner decision 10-31): the IQ2_S and IQ4_XS gate/up layers too (the IQ3_S pack's 21 layers that kept MMQ), Linux only like the Q2_0 entry.
    // R9700 (p620, IQ3_S, serve, 3 interleaved pairs): prompt 2K +9.7%, 8K +12.2%, 32K +8.8%; first-token KL against the MMQ default 0.017 (29 prompts of
    // 1,025 tokens, top-1 28 of 29), the answers are not the MMQ bytes.  STRATA_PF_FUSED_IQ2S=0 turns it off; STRATA_PF_FUSED=0 turns all fused kernels off.
    if (env < 0 && gu_type != T_IQ3_S && gu_type != T_IQ3_XXS && !(gu_type == T_Q2_0 && strata::core::kGfx12PromptDefaultsOn) &&
        !(gfx12_iq2s_default() && (gu_type == T_IQ2_S || gu_type == T_IQ4_XS))
#if defined(__HIPCC__)
        && !(gfx12_iq2x_default() && (gu_type == T_IQ2_XXS || gu_type == T_IQ2_XS))   // (0.2.15, Linux gfx12: above)
#endif
        ) return false;
    const DevInfo& d = dev_info();
#if defined(__HIPCC__)
    // STRATA_PF_FUSED_Q8D=1 on gfx12 covers the Q8_0 down behind an i-quant gate/up only (as on CUDA): a Q2_0 gate/up with a Q8_0 down keeps MMQ there
    // unless STRATA_PF_FUSED_KQ=1 (the K-quant route's wider rule, unchanged; gfx11's rules unchanged)
    if (d.w12 && gu_type == T_Q2_0 && d_type == T_Q8_0 && !kq_on()) return false;
    // d_covered_on takes a Q8_0 down on gfx12 for STRATA_PF_FUSED_Q8GU=1 too (behind a Q8_0 gate/up, returned above): an i-quant / K-quant gate/up
    // keeps its own rule (STRATA_PF_FUSED_Q8D=1 or the K-quant route's)
    if (d.w12 && d_type == T_Q8_0 && !kq_on() && !q8d_hip_requested()) return false;
#endif
    if (!d.ok || !d_covered_on(d_type, d)) return false;
#if !defined(__HIPCC__)
    if (d.t75 && !t75_pair_ok(d, gu_type, d_type)) return false;
#endif
    if (env < 0) return d.w12;
    return requested() || d.w12;
}

void quantize_act_native(const float* x, int64_t rows, int64_t cols, void* xa, void* stream) {
    if (rows <= 0) return;
    const int64_t nblk = rows * (cols / 64);
    quant_act_nat_kernel<<<blocks(nblk, 8), 256, 0, (cudaStream_t) stream>>>(x, nblk, (uint8_t*) xa);
    ck(cudaGetLastError(), "quantize_act_native");
}

// The down rows as FP16 (opt-in per call: the prompt path asks, STRATA_PF_DM16): dm_f16_used() tells which form the last call wrote.
// Per host thread, like g_rot_* below: on a layer split each stage reads its chunks on a thread of its own, at the same time as the
// others (prefill.cpp run_impl hands the next stage its chunk and goes on), and asks, launches and reads back on that thread.
static thread_local bool g_dm16_want = false, g_dm16_used = false;
void want_dm_f16(bool on) { g_dm16_want = on; }
bool dm_f16_used() { return g_dm16_used; }

// STRATA_PF_P1A=1 (gfx1151, HIP; a default on Windows gfx1151, arch_defaults.cpp): the Q4_K gate/up + Q5_1 down layers on moe_p1a.cu's kernels (F16 activations from the
// layer's FP16 input rows, F16 H, FP16 down rows); STRATA_PF_P1A_L2=1 adds the Q5_K gate/up and Q8_0 down layers.  Taken per call only
// when the prompt path handed over the FP16 input (p1a_input), the down rows go out as FP16 (want_dm_f16) and H has room for FP16 rows;
// every other call, and every call with the switch off, runs as before.
#if defined(__HIPCC__)
static thread_local const void* g_p1a_x16 = nullptr;   // (per host thread: a stage's own device's FP16 rows, see g_dm16_want)
static thread_local size_t g_p1a_h_bytes = 0;
#elif defined(STRATA_Q4_OPT)
static thread_local const void* g_q4_f16a_x16 = nullptr;
static thread_local size_t g_q4_f16a_h_bytes = 0;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
static thread_local int64_t g_q4_f16a_tokens = 0;
static thread_local const void* g_q4_f16a_e8_src = nullptr;
static thread_local const void* g_q4_f16a_e8_dst = nullptr;
static thread_local int64_t g_q4_f16a_e8_tok = 0;
static thread_local const void* g_q4_f16a_e8_stream = nullptr;
static thread_local int g_q4_f16a_e8_kind = 0; // 0 = none, 1 = e4m3, 2 = q8s16, 3 = q8_64 planar
#endif
#endif
static thread_local bool g_p1a_used = false;
bool p1a_wanted() {
#if defined(__HIPCC__)
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PF_P1A");
        return v != nullptr && v[0] == '1' && v[1] == '\0';
    }();
    return on && dev_info().g11_wmma;
#else
    return false;
#endif
}
[[maybe_unused]] static bool p1a_l2() {
#if defined(__HIPCC__)
    static const bool on = [] { const char* v = std::getenv("STRATA_PF_P1A_L2"); return v != nullptr && v[0] == '1' && v[1] == '\0'; }();
    return on;
#else
    return false;   // (the P1A kernels run on gfx1151 only: p1a_wanted)
#endif
}
bool h11p_wanted() {
#if defined(__HIPCC__)
    static const bool on = [] {
        const char* v = std::getenv("STRATA_PF_F16");
        return v != nullptr && v[0] == '2';
    }();
    const DevInfo& d = dev_info();
    if (d.w12 && r9700_h12p_wanted()) return true;
    return on && d.g11_wmma && !d.w12;
#else
    return false;
#endif
}
bool h11p_takes_pair(int gu_type, int d_type) {
#if defined(__HIPCC__)
    if (!h11p_wanted()) return false;
    if (dev_info().w12 && r9700_h12p_wanted()) return r9700_takes_pair(gu_type, d_type);
    if (gu_type == T_NVFP4 && d_type == T_NVFP4) return true;
    const bool gu_ok = gu_type == T_IQ2_XXS || gu_type == T_IQ2_XS || gu_type == T_IQ2_S ||
                       gu_type == T_IQ3_XXS || gu_type == T_IQ3_S || gu_type == T_IQ4_XS ||
                       gu_type == T_Q2_0 || gu_type == T_Q4_K || gu_type == T_Q5_K;
    const bool d_ok = d_type == T_Q2_0 || d_type == T_IQ4_NL || d_type == T_Q5_0 || d_type == T_Q5_1 || d_type == T_Q8_0 ||
                      ((d_type == T_Q5_K || d_type == T_Q6_K) && D_ROWS_K % 256 == 0);
    return gu_ok && d_ok;
#else
    (void) gu_type; (void) d_type;
    return false;
#endif
}
void p1a_input(const void* x16, size_t h_bytes) {
#if defined(__HIPCC__)
    g_p1a_x16 = (p1a_wanted() || h11p_wanted()) ? x16 : nullptr;
    g_p1a_h_bytes = g_p1a_x16 != nullptr ? h_bytes : 0;
#elif defined(STRATA_Q4_OPT)
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    g_q4_f16a_x16 = (q4_pf_moe_grouped() || q4_decode_moe_fused_iq() || q4_pf_moe_kscalar_fp8() ||
                     q4_pf_moe_kscalar_i8tc() || q4_pf_moe_kscalar_tr128() || q4_pf_moe_iq1m_fused() ||
                     q4_pf_moe_iq3_i8tc() || q4_pf_iq_int8_2cta()) ? x16 : nullptr;
#else
    g_q4_f16a_x16 = (q4_pf_moe_grouped() || q4_decode_moe_fused_iq()) ? x16 : nullptr;
#endif
    g_q4_f16a_h_bytes = g_q4_f16a_x16 != nullptr ? h_bytes : 0;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    g_q4_f16a_tokens = 0;
    g_q4_f16a_e8_src = nullptr;
    g_q4_f16a_e8_dst = nullptr;
    g_q4_f16a_e8_tok = 0;
    g_q4_f16a_e8_stream = nullptr;
    g_q4_f16a_e8_kind = 0;
#endif
#else
    (void) x16; (void) h_bytes;
#endif
}
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
void q4_f16a_set_tokens(int64_t n_tok) {
    g_q4_f16a_tokens = n_tok > 0 ? n_tok : 0;
    g_q4_f16a_e8_src = nullptr;
    g_q4_f16a_e8_dst = nullptr;
    g_q4_f16a_e8_tok = 0;
    g_q4_f16a_e8_stream = nullptr;
    g_q4_f16a_e8_kind = 0;
}
#endif
bool p1a_used() { return g_p1a_used; }
#if defined(__HIPCC__)
bool p1a_takes_pair(int gu_type, int d_type) { return p1a_wanted() && p1a::takes(gu_type, d_type, p1a_l2()); }
#else
bool p1a_takes_pair(int, int) { return false; }   // (namespace p1a, moe_p1a.hpp, exists in HIP builds only)
#endif

// (CUDA, STRATA_PF_FUSED_TQ=1) a Hadamard-folded down (set_down_rotation): on, and the down input's sign vector.
// Per host thread: the sign vector lives on the device of the stage that set it (hadamard_device_signs), and on a layer split the
// stages' threads set and clear it per layer at the same time; one process-wide copy let CUDA0's kernels read CUDA1's vector
// (an illegal address without peer access, another layer's signs with it).  prefill.cpp sets, launches and clears on one thread.
static thread_local const float* g_rot_signs = nullptr;
static thread_local bool g_rot_on = false;
void set_down_rotation(bool on, const float* signs) { g_rot_on = on; g_rot_signs = on ? signs : nullptr; }
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
bool q4_kscalar_prefill_t_ok(int gu_type, int d_type, int64_t n_tok) {
    const DevInfo& d = dev_info();
    if ((gu_type == T_IQ1_M || d_type == T_IQ1_M) && q4_e4m3_fp16acc_pair_active(gu_type, d_type, d)) {
        return n_tok >= q4_e4m3_fp16acc_min_t();
    }
    if (gu_type == T_IQ1_M && q4_iq_int8_2cta_pair_active(gu_type, d_type, d)) {
        return n_tok >= q4_iq_int8_2cta_min_t();
    }
    if (q4_iq1m_fused_pair_active(gu_type, d_type, d)) {
        return n_tok >= 256;
    }
    if (!q4_kscalar_i8tc_pair_active(gu_type, d_type, d) && !q4_kscalar_fp8_pair_active(gu_type, d_type, d)) {
        return true;
    }
    if (n_tok >= q4_pf_moe_kscalar_min_t()) return true;
    static const int env_set = [] {
        const char* v = std::getenv("STRATA_PF_FUSED");
        return v == nullptr || v[0] == '\0' ? -1 : (v[0] == '1' ? 1 : 0);
    }();
    const int env = strata::prefill::pf_fused_env_effective(env_set, strata::prefill::pf_fused_override().load(std::memory_order_relaxed));
    return env != 0 && native_supported_legacy(gu_type, d_type, env_set, env);
}
bool q4_f16a_will_use_async(int gu_type, int d_type, int64_t n, size_t h_bytes, const void* x16, const void* xa) {
    if constexpr (!kKqDownGeo) return false;
    if (g_rot_on) return false;
    {
        const DevInfo& d = dev_info();
        const int64_t k_used = strata::core::kCompiledGeometry.n_expert_used;
        const bool t_met = n >= q4_pf_moe_kscalar_min_t() * k_used;
        auto legacy_ok = [&]() -> bool {
            static const int env_set = [] {
                const char* v = std::getenv("STRATA_PF_FUSED");
                return v == nullptr || v[0] == '\0' ? -1 : (v[0] == '1' ? 1 : 0);
            }();
            const int env = strata::prefill::pf_fused_env_effective(env_set, strata::prefill::pf_fused_override().load(std::memory_order_relaxed));
            return env != 0 && native_supported_legacy(gu_type, d_type, env_set, env);
        };
        if (q4_kscalar_i8tc_pair_active(gu_type, d_type, d)) {
            if (!t_met && legacy_ok()) return false;
            if (x16 == nullptr || xa == nullptr || xa == x16) return false;
            if (((reinterpret_cast<uintptr_t>(x16) | reinterpret_cast<uintptr_t>(xa)) & 15u) != 0) return false;
            return h_bytes >= act_bytes(n, D_ROWS_K);
        }
        if (q4_kscalar_fp8_pair_active(gu_type, d_type, d)) {
            if (!t_met && legacy_ok()) return false;
            if (x16 == nullptr) return false;
            return h_bytes >= (size_t) n * (size_t) D_ROWS_K * sizeof(uint16_t);
        }
        if (q4_iq_int8_2cta_pair_active(gu_type, d_type, d)) {
            if ((n >= q4_iq_int8_2cta_min_t() * k_used ||
                 (gu_type == T_IQ1_M && !q4_iq1m_fused_pair_active(gu_type, d_type, d))) &&
                x16 != nullptr && xa != nullptr && xa != x16 &&
                ((reinterpret_cast<uintptr_t>(x16) | reinterpret_cast<uintptr_t>(xa)) & 15u) == 0 &&
                h_bytes >= act_bytes(n, D_ROWS_K)) {
                return true;
            }
        }
        if (q4_iq3_i8tc_pair_active(gu_type, d_type, d)) {
            if (n >= q4_iq3_i8tc_min_t() * k_used &&
                x16 != nullptr && xa != nullptr && xa != x16 &&
                ((reinterpret_cast<uintptr_t>(x16) | reinterpret_cast<uintptr_t>(xa)) & 15u) == 0 &&
                h_bytes >= act_bytes(n, D_ROWS_K)) {
                return true;
            }
        }
        if (q4_e4m3_fp16acc_pair_active(gu_type, d_type, d)) {
            const bool iq1m_only_tail = (gu_type == T_IQ1_M || d_type == T_IQ1_M) &&
                                        !q4_iq1m_fused_pair_active(gu_type, d_type, d) &&
                                        !q4_iq_int8_2cta_pair_active(gu_type, d_type, d);
            if ((n >= q4_e4m3_fp16acc_min_t() * k_used || iq1m_only_tail) &&
                x16 != nullptr && xa != nullptr && xa != x16 &&
                ((reinterpret_cast<uintptr_t>(x16) | reinterpret_cast<uintptr_t>(xa)) & 15u) == 0 &&
                h_bytes >= (size_t) n * (size_t) D_ROWS_K * sizeof(uint16_t)) {
                return true;
            }
        }
        if (q4_iq1m_fused_pair_active(gu_type, d_type, d)) {
            if (x16 == nullptr || xa == nullptr || xa == x16) return false;
            if (((reinterpret_cast<uintptr_t>(x16) | reinterpret_cast<uintptr_t>(xa)) & 15u) != 0) return false;
            return h_bytes >= (size_t) n * (size_t) D_ROWS_K * sizeof(uint16_t);
        }
    }
    if (!q4_pf_moe_async_pipe() || q4_pf_f16a_fast() != 2) return false;
    if (!(q4_pf_moe_grouped() || q4_decode_moe_fused_iq())) return false;
    const int64_t k_used = strata::core::kCompiledGeometry.n_expert_used;
    if (n < (int64_t) 256 * k_used) return false;
    const DevInfo& d = dev_info();
    if (d.ws || d.occ_nt <= 0 || d.occ_f16a <= 0 || d.occ_f16a_i8tc_async <= 0) return false;
    if (!iq_down_format(gu_type) || !iq_down_format(d_type)) return false;
    if (x16 == nullptr || xa == nullptr || xa == x16) return false;
    if (((reinterpret_cast<uintptr_t>(x16) | reinterpret_cast<uintptr_t>(xa)) & 15u) != 0) return false;
    return h_bytes >= (size_t) n * (size_t) D_ROWS_K * sizeof(uint16_t);
}
#endif
void hadamard128_rows(float* x, int64_t rows, int64_t cols, const float* signs, void* stream) {
    if (rows <= 0) return;
    if (cols % 128 != 0) { std::fprintf(stderr, "hadamard128_rows: %lld columns are not whole 128-value blocks\n", (long long) cols); std::exit(1); }
    const int64_t nblk = rows * (cols / 128);
    hadamard128_kernel<<<blocks(nblk, 8), 256, 0, (cudaStream_t) stream>>>(x, nblk, (int) cols, signs);
    ck(cudaGetLastError(), "hadamard128_rows");
}

void experts_native(const Batch& b, const NativeGeom& g, int n_expert, int64_t n, const void* scratch, const void* xa,
                    const int32_t* src, void* ha, float* dm, void* stream) {
    g_dm16_used = false;
    g_p1a_used = false;
    if (b.e1 <= b.e0 || n <= 0) return;
    for (int e = b.e0; e < b.e1; ++e) {
        if (b.blob[e - b.e0] == nullptr) {
            std::fprintf(stderr, "prefill fused experts (native): null device blob for expert %d\n", e);
            std::exit(1);
        }
    }
    const DevInfo& d = dev_info();
#if !defined(__HIPCC__)
    const bool t75_missing = d.t75 && !t75_pair_ok(d, g.gu_type, g.d_type);   // (Turing: an instance that was not set up would fail to launch)
#else
    constexpr bool t75_missing = false;
#endif
#if !defined(__HIPCC__)
    // (d_covered_on says nothing for a K-quant down by itself: behind an i-quant gate/up it has no code sums to read, native_supported only takes it behind Q4_K / Q5_K)
    const bool kqd_pair = kKqDownGeo && d.kqd && ((g.gu_type == T_Q4_K || g.gu_type == T_Q5_K) && (g.d_type == T_Q5_K || g.d_type == T_Q6_K) || (g.gu_type == T_Q6_K && g.d_type == T_Q6_K && d.q6k) || (g.gu_type == T_IQ4_XS && g.d_type == T_Q4_K && d.kqd4));
#else
    constexpr bool kqd_pair = false;
#endif
    const bool gu_ok = gu_covered(g.gu_type) &&
                       (!iq_down_format(g.d_type) || strata::prefill::fused_tile::default_gate_format(g.gu_type)
#if defined(__HIPCC__)
                        || (d.w12 && r9700_fused_moe_on())
#endif
                       );
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    const bool kscalar_i8tc_pair = q4_kscalar_i8tc_pair_active(g.gu_type, g.d_type, d);
    const bool kscalar_fp8_pair = !kscalar_i8tc_pair && q4_kscalar_fp8_pair_active(g.gu_type, g.d_type, d);
    const bool iq1m_fused_pair = q4_iq1m_fused_pair_active(g.gu_type, g.d_type, d);
    const bool iq3_i8tc_pair = q4_iq3_i8tc_pair_active(g.gu_type, g.d_type, d);
    const bool iq_2cta_pair = q4_iq_int8_2cta_pair_active(g.gu_type, g.d_type, d);
    const bool e4m3_fp16acc_pair = q4_e4m3_fp16acc_pair_active(g.gu_type, g.d_type, d);
    const bool kq_gu_b = (g.gu_type == T_Q4_K || g.gu_type == T_Q5_K);
    const bool kqd_legacy_ok = kqd_pair && d.occ_nt <= 0 && !d.ws;
    const bool kq_legacy_ok = !kq_gu_b ||
                              (d.occ_nt <= 0 && !d.ws &&
                               (kqd_legacy_ok || g.d_type == T_Q5_1 || (g.d_type == T_Q8_0 && d.kq8)));
    const bool legacy_pair_ok = gu_ok && kq_legacy_ok && (d_covered_on(g.d_type, d) || kqd_legacy_ok) && !t75_missing;
    if (!d.ok || (!legacy_pair_ok && !kscalar_i8tc_pair && !kscalar_fp8_pair && !iq1m_fused_pair && !iq3_i8tc_pair && !iq_2cta_pair && !e4m3_fp16acc_pair)) {
        std::fprintf(stderr, "prefill fused experts (native): types %d / %d are not covered here\n", g.gu_type, g.d_type);
        std::exit(1);
    }
#else
    if (!d.ok || !gu_ok || (!d_covered_on(g.d_type, d) && !kqd_pair) || t75_missing) {
        std::fprintf(stderr, "prefill fused experts (native): types %d / %d are not covered here\n", g.gu_type, g.d_type);
        std::exit(1);
    }
#endif
    const cudaStream_t s = (cudaStream_t) stream;
    const Tables tb = tables(const_cast<void*>(scratch), n_expert);
#if defined(__HIPCC__)
    {
        const int64_t tiles = (n + kTileRows - 1) / kTileRows + (b.e1 - b.e0);
        // STRATA_PF_P1A=1 (gfx11 WMMA; p1a_input set only then): gate/up and down on moe_p1a.cu's kernels, H as FP16 in `ha`, the down rows as FP16 in `dm`
        if (g_p1a_x16 != nullptr && g_dm16_want && !g_rot_on && d.g11_wmma && p1a::takes(g.gu_type, g.d_type, p1a_l2()) && tiles <= 65535 &&
            (size_t) n * kMoeFF * 2 <= g_p1a_h_bytes) {
            p1a::gate_up(b, g, tb.ts, tb.tiles, tb.off, tiles, g_p1a_x16, src, ha, s);
            p1a::down(b, g, tb.ts, tb.tiles, tb.off, tiles, ha, dm, s);
            g_dm16_used = true;
            g_p1a_used = true;
            ck(cudaGetLastError(), "experts_native (P1A)");
            return;
        }
        // R9700 (gfx1201, STRATA_R9700_Q4=1 fast mode): 128-token-pair RDNA4 INT8 WMMA kernel (native_w12p_kernel, 382 TOPS!)
        // Covers 40/40 layers of GSQ-RCO-IQ3_S (including Layer 1 IQ1_M!) + UD-Q4/5/6_K_XL with 2-3 CTAs/CU & FP16 down output!
        if (d.w12 && r9700_w12p_wanted() && !g_rot_on && r9700_takes_pair(g.gu_type, g.d_type)) {
            const int64_t gp_gu_items = (tiles / 2 + (b.e1 - b.e0)) * (GU_ROWS_N / NW_ROWS);
            const int64_t gp_d_items = (tiles / 2 + (b.e1 - b.e0)) * (D_ROWS_N / NW_ROWS);
            const uint8_t* xa8 = (const uint8_t*) xa;
            uint8_t* ha8 = (uint8_t*) ha;
            const bool d16_h = g_dm16_want;
            g_dm16_used = d16_h;
#define STRATA_NW12_GU(T) native_w12p_kernel<T, true, false><<<(unsigned) std::min<int64_t>(gp_gu_items, (int64_t) d.sms * nw12_blocks_wgp<T, true, false>()), NW_THREADS, 0, s>>>(b, g, tb, xa8, src, ha8, nullptr)
            switch (g.gu_type) {
                case T_IQ1_M:   STRATA_NW12_GU(T_IQ1_M);   break;
                case T_IQ2_XXS: STRATA_NW12_GU(T_IQ2_XXS); break;
                case T_IQ2_XS:  STRATA_NW12_GU(T_IQ2_XS);  break;
                case T_IQ2_S:   STRATA_NW12_GU(T_IQ2_S);   break;
                case T_IQ3_XXS: STRATA_NW12_GU(T_IQ3_XXS); break;
                case T_IQ3_S:   STRATA_NW12_GU(T_IQ3_S);   break;
                case T_Q2_0:    STRATA_NW12_GU(T_Q2_0);    break;
                case T_Q4_K:    STRATA_NW12_GU(T_Q4_K);    break;
                case T_Q5_K:    STRATA_NW12_GU(T_Q5_K);    break;
                case T_Q6_K:    STRATA_NW12_GU(T_Q6_K);    break;
                case T_Q8_0:    STRATA_NW12_GU(T_Q8_0);    break;
                default:        STRATA_NW12_GU(T_IQ4_XS);  break;
            }
#undef STRATA_NW12_GU
#define STRATA_NW12_D(T) do { \
    if (d16_h) native_w12p_kernel<T, false, true><<<(unsigned) std::min<int64_t>(gp_d_items, (int64_t) d.sms * nw12_blocks_wgp<T, false, true>()), NW_THREADS, 0, s>>>(b, g, tb, ha8, src, nullptr, dm); \
    else native_w12p_kernel<T, false, false><<<(unsigned) std::min<int64_t>(gp_d_items, (int64_t) d.sms * nw12_blocks_wgp<T, false, false>()), NW_THREADS, 0, s>>>(b, g, tb, ha8, src, nullptr, dm); \
} while (0)
            if (g.d_type == T_Q2_0) STRATA_NW12_D(T_Q2_0);
            else if (g.d_type == T_Q5_0) STRATA_NW12_D(T_Q5_0);
            else if (g.d_type == T_Q5_1) STRATA_NW12_D(T_Q5_1);
            else if (g.d_type == T_Q8_0) STRATA_NW12_D(T_Q8_0);
            else if constexpr (D_ROWS_K % 256 == 0) {
                if (g.d_type == T_IQ1_M) STRATA_NW12_D(T_IQ1_M);
                else if (g.d_type == T_IQ2_XXS) STRATA_NW12_D(T_IQ2_XXS);
                else if (g.d_type == T_IQ2_XS) STRATA_NW12_D(T_IQ2_XS);
                else if (g.d_type == T_IQ2_S) STRATA_NW12_D(T_IQ2_S);
                else if (g.d_type == T_IQ3_XXS) STRATA_NW12_D(T_IQ3_XXS);
                else if (g.d_type == T_IQ3_S) STRATA_NW12_D(T_IQ3_S);
                else if (g.d_type == T_IQ4_XS) STRATA_NW12_D(T_IQ4_XS);
                else if (g.d_type == T_Q4_K) STRATA_NW12_D(T_Q4_K);
                else if (g.d_type == T_Q5_K) STRATA_NW12_D(T_Q5_K);
                else if (g.d_type == T_Q6_K) STRATA_NW12_D(T_Q6_K);
                else STRATA_NW12_D(T_IQ4_NL);
            } else STRATA_NW12_D(T_IQ4_NL);
#undef STRATA_NW12_D
            ck(cudaGetLastError(), "experts_native (w12p)");
            return;
        }
        // R9700 (gfx1201, STRATA_R9700_Q4_PF_W12P=0 fallback): 128-token-pair RDNA4 FP16 WMMA kernel (native_h12p_kernel)
        if (d.w12 && r9700_h12p_wanted() && g_p1a_x16 != nullptr && !g_rot_on && r9700_takes_pair(g.gu_type, g.d_type) &&
            (size_t) n * kMoeFF * 2 <= g_p1a_h_bytes) {
            const int64_t gp_gu_items = (tiles / 2 + (b.e1 - b.e0)) * (GU_ROWS_N / NW_ROWS);
            const int64_t gp_d_items = (tiles / 2 + (b.e1 - b.e0)) * (D_ROWS_N / NW_ROWS);
            const _Float16* x16 = (const _Float16*) g_p1a_x16;
            _Float16* h16 = (_Float16*) ha;
            const bool exact_moe = r9700_exact_moe_on() ||
                (strata::core::r9700_pf_fast() && strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_EXACT_UNPACK", false));
            const bool d16_h = g_dm16_want && !exact_moe;
            g_dm16_used = d16_h;
            static const bool bk32_on = strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_H12P_BK32", true);
            static const bool t64_on = strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_H12P_T64", false);
            static const bool dirb_on = strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_H12P_DIRB", false);
            const int64_t t64_gu_items = tiles * (GU_ROWS_N / NW_ROWS);
            const int64_t t64_d_items = tiles * (D_ROWS_N / NW_ROWS);
#define STRATA_NH12_GU(T) do { \
    if (exact_moe) native_h12p_bk32_kernel<T, true, false, true><<<(unsigned) std::min<int64_t>(gp_gu_items, (int64_t) d.sms * nh12_bk32_blocks_wgp<T, true, false>()), NW_THREADS, 0, s>>>(b, g, tb, x16, src, h16, nullptr); \
    else if (dirb_on) native_h12p_dirb_kernel<T, true, false><<<(unsigned) std::min<int64_t>(gp_gu_items, (int64_t) d.sms * nh12_dirb_blocks_wgp<T, true, false>()), NW_THREADS, 0, s>>>(b, g, tb, x16, src, h16, nullptr); \
    else if (t64_on && grid_bytes(T) <= 4096) native_h12p_t64_kernel<T, true, false><<<(unsigned) std::min<int64_t>(t64_gu_items, (int64_t) d.sms * nh12_t64_blocks_wgp<T, true, false>()), NW_THREADS, 0, s>>>(b, g, tb, x16, src, h16, nullptr); \
    else if (bk32_on) native_h12p_bk32_kernel<T, true, false, false><<<(unsigned) std::min<int64_t>(gp_gu_items, (int64_t) d.sms * nh12_bk32_blocks_wgp<T, true, false>()), NW_THREADS, 0, s>>>(b, g, tb, x16, src, h16, nullptr); \
    else native_h12p_kernel<T, true, false><<<(unsigned) std::min<int64_t>(gp_gu_items, (int64_t) d.sms * nh12_blocks_wgp<T, true, false>()), NW_THREADS, 0, s>>>(b, g, tb, x16, src, h16, nullptr); \
} while (0)
            switch (g.gu_type) {
                case T_IQ1_M:   STRATA_NH12_GU(T_IQ1_M);   break;
                case T_IQ2_XXS: STRATA_NH12_GU(T_IQ2_XXS); break;
                case T_IQ2_XS:  STRATA_NH12_GU(T_IQ2_XS);  break;
                case T_IQ2_S:   STRATA_NH12_GU(T_IQ2_S);   break;
                case T_IQ3_XXS: STRATA_NH12_GU(T_IQ3_XXS); break;
                case T_IQ3_S:   STRATA_NH12_GU(T_IQ3_S);   break;
                case T_Q2_0:    STRATA_NH12_GU(T_Q2_0);    break;
                case T_Q4_K:    STRATA_NH12_GU(T_Q4_K);    break;
                case T_Q5_K:    STRATA_NH12_GU(T_Q5_K);    break;
                case T_Q6_K:    STRATA_NH12_GU(T_Q6_K);    break;
                case T_Q8_0:    STRATA_NH12_GU(T_Q8_0);    break;
                default:        STRATA_NH12_GU(T_IQ4_XS);  break;
            }
#undef STRATA_NH12_GU
#define STRATA_NH12_D(T) do { \
    if (exact_moe) { \
        native_h12p_bk32_kernel<T, false, false, true><<<(unsigned) std::min<int64_t>(gp_d_items, (int64_t) d.sms * nh12_bk32_blocks_wgp<T, false, false>()), NW_THREADS, 0, s>>>(b, g, tb, h16, src, nullptr, dm); \
    } else if (dirb_on) { \
        if (d16_h) native_h12p_dirb_kernel<T, false, true><<<(unsigned) std::min<int64_t>(gp_d_items, (int64_t) d.sms * nh12_dirb_blocks_wgp<T, false, true>()), NW_THREADS, 0, s>>>(b, g, tb, h16, src, nullptr, dm); \
        else native_h12p_dirb_kernel<T, false, false><<<(unsigned) std::min<int64_t>(gp_d_items, (int64_t) d.sms * nh12_dirb_blocks_wgp<T, false, false>()), NW_THREADS, 0, s>>>(b, g, tb, h16, src, nullptr, dm); \
    } else if (t64_on && grid_bytes(T) <= 4096) { \
        if (d16_h) native_h12p_t64_kernel<T, false, true><<<(unsigned) std::min<int64_t>(t64_d_items, (int64_t) d.sms * nh12_t64_blocks_wgp<T, false, true>()), NW_THREADS, 0, s>>>(b, g, tb, h16, src, nullptr, dm); \
        else native_h12p_t64_kernel<T, false, false><<<(unsigned) std::min<int64_t>(t64_d_items, (int64_t) d.sms * nh12_t64_blocks_wgp<T, false, false>()), NW_THREADS, 0, s>>>(b, g, tb, h16, src, nullptr, dm); \
    } else if (bk32_on) { \
        if (d16_h) native_h12p_bk32_kernel<T, false, true, false><<<(unsigned) std::min<int64_t>(gp_d_items, (int64_t) d.sms * nh12_bk32_blocks_wgp<T, false, true>()), NW_THREADS, 0, s>>>(b, g, tb, h16, src, nullptr, dm); \
        else native_h12p_bk32_kernel<T, false, false, false><<<(unsigned) std::min<int64_t>(gp_d_items, (int64_t) d.sms * nh12_bk32_blocks_wgp<T, false, false>()), NW_THREADS, 0, s>>>(b, g, tb, h16, src, nullptr, dm); \
    } else { \
        if (d16_h) native_h12p_kernel<T, false, true><<<(unsigned) std::min<int64_t>(gp_d_items, (int64_t) d.sms * nh12_blocks_wgp<T, false, true>()), NW_THREADS, 0, s>>>(b, g, tb, h16, src, nullptr, dm); \
        else native_h12p_kernel<T, false, false><<<(unsigned) std::min<int64_t>(gp_d_items, (int64_t) d.sms * nh12_blocks_wgp<T, false, false>()), NW_THREADS, 0, s>>>(b, g, tb, h16, src, nullptr, dm); \
    } \
} while (0)
            if (g.d_type == T_Q2_0) STRATA_NH12_D(T_Q2_0);
            else if (g.d_type == T_Q5_0) STRATA_NH12_D(T_Q5_0);
            else if (g.d_type == T_Q5_1) STRATA_NH12_D(T_Q5_1);
            else if (g.d_type == T_Q8_0) STRATA_NH12_D(T_Q8_0);
            else if constexpr (D_ROWS_K % 256 == 0) {
                if (g.d_type == T_IQ1_M) STRATA_NH12_D(T_IQ1_M);
                else if (g.d_type == T_IQ2_XXS) STRATA_NH12_D(T_IQ2_XXS);
                else if (g.d_type == T_IQ2_XS) STRATA_NH12_D(T_IQ2_XS);
                else if (g.d_type == T_IQ2_S) STRATA_NH12_D(T_IQ2_S);
                else if (g.d_type == T_IQ3_XXS) STRATA_NH12_D(T_IQ3_XXS);
                else if (g.d_type == T_IQ3_S) STRATA_NH12_D(T_IQ3_S);
                else if (g.d_type == T_IQ4_XS) STRATA_NH12_D(T_IQ4_XS);
                else if (g.d_type == T_Q4_K) STRATA_NH12_D(T_Q4_K);
                else if (g.d_type == T_Q5_K) STRATA_NH12_D(T_Q5_K);
                else if (g.d_type == T_Q6_K) STRATA_NH12_D(T_Q6_K);
                else STRATA_NH12_D(T_IQ4_NL);
            } else STRATA_NH12_D(T_IQ4_NL);
#undef STRATA_NH12_D
            ck(cudaGetLastError(), "experts_native (h12p)");
            return;
        }
        // STRATA_PF_F16=2 (gfx11 WMMA): 128-token pair FP16 WMMA kernel (native_h11p_kernel) on FP16 layer input (m.mixed_h)
        // with empty-column skip, 128B nibble sign LUT (3 blocks/WGP), and optional FP16 down output (moe_combine16).
        if (h11p_wanted() && g_p1a_x16 != nullptr && !g_rot_on && d.g11_wmma && !d.w12 && h11p_takes_pair(g.gu_type, g.d_type) &&
            (size_t) n * kMoeFF * 2 <= g_p1a_h_bytes) {
            const int64_t gp_gu_items = (tiles / 2 + (b.e1 - b.e0)) * (GU_ROWS_N / NW_ROWS);
            const int64_t gp_d_items = (tiles / 2 + (b.e1 - b.e0)) * (D_ROWS_N / NW_ROWS);
            const _Float16* x16 = (const _Float16*) g_p1a_x16;
            _Float16* h16 = (_Float16*) ha;
            const bool d16_h = g_dm16_want;
            g_dm16_used = d16_h;
#define STRATA_NH_GU(T) native_h11p_kernel<T, true, false><<<(unsigned) std::min<int64_t>(gp_gu_items, (int64_t) d.sms * nh_blocks_wgp<T, true, false>()), NW_THREADS, 0, s>>>(b, g, tb, x16, src, h16, nullptr)
            switch (g.gu_type) {
                case T_IQ2_XXS: STRATA_NH_GU(T_IQ2_XXS); break;
                case T_IQ2_XS: STRATA_NH_GU(T_IQ2_XS); break;
                case T_IQ2_S: STRATA_NH_GU(T_IQ2_S); break;
                case T_IQ3_XXS: STRATA_NH_GU(T_IQ3_XXS); break;
                case T_IQ3_S: STRATA_NH_GU(T_IQ3_S); break;
                case T_Q2_0: STRATA_NH_GU(T_Q2_0); break;
                case T_Q4_K: STRATA_NH_GU(T_Q4_K); break;
                case T_Q5_K: STRATA_NH_GU(T_Q5_K); break;
                case T_NVFP4: STRATA_NH_GU(T_NVFP4); break;
                default: STRATA_NH_GU(T_IQ4_XS); break;
            }
#undef STRATA_NH_GU
#define STRATA_NH_D(T) do { \
    if (d16_h) native_h11p_kernel<T, false, true><<<(unsigned) std::min<int64_t>(gp_d_items, (int64_t) d.sms * nh_blocks_wgp<T, false, true>()), NW_THREADS, 0, s>>>(b, g, tb, h16, src, nullptr, dm); \
    else native_h11p_kernel<T, false, false><<<(unsigned) std::min<int64_t>(gp_d_items, (int64_t) d.sms * nh_blocks_wgp<T, false, false>()), NW_THREADS, 0, s>>>(b, g, tb, h16, src, nullptr, dm); \
} while (0)
            if (g.d_type == T_Q2_0) STRATA_NH_D(T_Q2_0);
            else if (g.d_type == T_Q5_0) STRATA_NH_D(T_Q5_0);
            else if (g.d_type == T_Q5_1) STRATA_NH_D(T_Q5_1);
            else if (g.d_type == T_Q8_0) STRATA_NH_D(T_Q8_0);
            else if (g.d_type == T_NVFP4) STRATA_NH_D(T_NVFP4);
            else if constexpr (D_ROWS_K % 256 == 0) {
                if (g.d_type == T_Q5_K) STRATA_NH_D(T_Q5_K);
                else if (g.d_type == T_Q6_K) STRATA_NH_D(T_Q6_K);
                else STRATA_NH_D(T_IQ4_NL);
            }
            else STRATA_NH_D(T_IQ4_NL);
#undef STRATA_NH_D
            ck(cudaGetLastError(), "experts_native (h11p)");
            return;
        }
        // Strix Halo (gfx1151, STRATA_HALO_Q4=1 fast mode): Register-Direct Wave32 INT8 WMMA for UD-Q6_K_XL (Q6_K/Q6_K,
        // Q6_K/Q8_0) and UD-Q8_K_XL (Q8_0/Q8_0) routed experts (zero weight LDS, zero K-loop barriers, 118.8 TOPS INT8 WMMA).
        if (d.g1151 && !d.w12 && strata::core::halo_q4_fast() && !g_rot_on &&
            ((g.gu_type == T_Q8_0 && g.d_type == T_Q8_0) ||
             (g.gu_type == T_Q6_K && (g.d_type == T_Q8_0 || (g.d_type == T_Q6_K && D_ROWS_K % 256 == 0))))) {
            const uint8_t* xa8 = (const uint8_t*) xa;
            uint8_t* ha8 = (uint8_t*) ha;
            const unsigned g_rd_gu = (unsigned) std::min<int64_t>(tiles * (GU_ROWS_N / 128), (int64_t) d.sms * 8);
            const unsigned g_rd_d = (unsigned) std::min<int64_t>(tiles * (D_ROWS_N / 128), (int64_t) d.sms * 8);
            const bool d16_rd = g_dm16_want;
            g_dm16_used = d16_rd;
            if (g.gu_type == T_Q6_K)
                k_gfx1151_regdirect_wmma_q6k_t<true, false><<<g_rd_gu, 128, 0, s>>>(b, g, tb, xa8, src, ha8, nullptr);
            else
                k_gfx1151_regdirect_wmma_q8_0_t<true, false><<<g_rd_gu, 128, 0, s>>>(b, g, tb, xa8, src, ha8, nullptr);
            if (g.d_type == T_Q6_K) {
                if constexpr (D_ROWS_K % 256 == 0) {
                    if (d16_rd) k_gfx1151_regdirect_wmma_q6k_t<false, true><<<g_rd_d, 128, 0, s>>>(b, g, tb, ha8, src, nullptr, dm);
                    else k_gfx1151_regdirect_wmma_q6k_t<false, false><<<g_rd_d, 128, 0, s>>>(b, g, tb, ha8, src, nullptr, dm);
                }
            } else {
                if (d16_rd) k_gfx1151_regdirect_wmma_q8_0_t<false, true><<<g_rd_d, 128, 0, s>>>(b, g, tb, ha8, src, nullptr, dm);
                else k_gfx1151_regdirect_wmma_q8_0_t<false, false><<<g_rd_d, 128, 0, s>>>(b, g, tb, ha8, src, nullptr, dm);
            }
            ck(cudaGetLastError(), "experts_native (gfx1151 regdirect wmma)");
            return;
        }
        // W (X1): LDS alias of the H tile + waves_per_eu(8) (192 VGPRs) + 4 blocks per WGP, only for the types whose
        // kernels do not spill under the cap (measured: gate/up IQ2_*, IQ3_*, IQ4_XS 0-5 regs; down IQ4_NL 11, Q8_0 / Q2_0 0;
        // Q4_K / Q5_K gate/up and Q5_1 down spill 100+ and keep the old launch).
        // Those counts are from a clang before 22; from clang 22 nw_capped decides which of these kernels get the cap
        // (above NW_LB), and the launch is the same.
#ifdef STRATA_W_NO_OCC
        const bool occ_gu = false, occ_d = false;
#else
        // STRATA_PF_KQ_OCC=1 (a trial switch, off by default, HIP only): the K-quant kernels too (Q4_K / Q5_K gate/up, Q5_1 down) take the
        // occupancy launch above (the H tile on the weight buffers, occ_blocks per WGP; the VGPR cap only where nw_capped says so).
        static const bool kq_occ = [] { const char* v = std::getenv("STRATA_PF_KQ_OCC"); return v != nullptr && v[0] == '1'; }();
        const bool occ_gu = g.gu_type == T_IQ2_XXS || g.gu_type == T_IQ2_XS || g.gu_type == T_IQ2_S ||
                            g.gu_type == T_IQ3_XXS || g.gu_type == T_IQ3_S || g.gu_type == T_IQ4_XS || g.gu_type == T_Q2_0 ||
                            (kq_occ && (g.gu_type == T_Q4_K || g.gu_type == T_Q5_K));
        const bool occ_d = g.d_type == T_Q2_0 || g.d_type == T_Q8_0 || g.d_type == T_IQ4_NL || (kq_occ && g.d_type == T_Q5_1);
#endif
        if (d.w12 && (reinterpret_cast<uintptr_t>(dm) & 15) != 0) {   // gfx12's down store: two float4 per lane
            std::fprintf(stderr, "prefill fused experts (native): the down rows (%p) must be 16-byte aligned\n", (void*) dm);
            std::exit(1);
        }
        const unsigned g_gu = (unsigned) std::min<int64_t>(tiles * (GU_ROWS_N / NW_ROWS),
                                                           (int64_t) d.sms * (occ_gu ? occ_blocks(d.w12, g.gu_type, true) : wgp_blocks(d.occ)));
        const unsigned g_d = (unsigned) std::min<int64_t>(tiles * (D_ROWS_N / NW_ROWS),
                                                          (int64_t) d.sms * (occ_d ? occ_blocks(d.w12, g.d_type, false) : wgp_blocks(d.occ)));
        const uint8_t* xa8 = (const uint8_t*) xa;
        uint8_t* ha8 = (uint8_t*) ha;
#define STRATA_NW_GU(T) do { if (occ_gu) native_w11_kernel<T, true, true, NW_LB><<<g_gu, NW_THREADS, 0, s>>>(b, g, tb, xa8, src, ha8, nullptr); else native_w11_kernel<T, true><<<g_gu, NW_THREADS, 0, s>>>(b, g, tb, xa8, src, ha8, nullptr); } while (0)
        // STRATA_PF_F16=1: gfx11's F16 matrix cores - the K-quants' kernels (moe_f16_kq.cu) and native_f16_kernel for
        // f16_gu / f16_d (gfx12's WMMA layout differs, so it keeps the int8 kernels)
        const bool f16 = !d.w12 && f16::requested();
        const bool f16_q8d = !f16 && g.d_type == T_Q8_0 && q8d_f16_default(d);   // (the Q8_0 down only)
        const bool f16_wide = f16::pick_bn(n, n_expert) == 2 * kTileRows;
        // STRATA_PF_DM16 (the prompt path asks per call): when this layer's down runs on an F16 kernel its rows go to `dm` as FP16 (moe_combine16 reads them)
        const bool d16 = g_dm16_want && ((f16 && (f16kq::covers_down(g.d_type) || f16_d(g.d_type))) || f16_q8d);
        g_dm16_used = d16;
#define STRATA_F16_LAUNCH(T, GU, NFB, ACT, OUT, DM) do { \
    const unsigned grid_f = (unsigned) std::max<int64_t>(1, tiles * (NFB)); \
    if (d16 && !(GU)) { \
        if (f16_wide) native_f16_kernel<T, GU, 2 * kTileRows, !(GU)><<<grid_f, f16::THREADS, 0, s>>>(b, g, tb, ACT, src, OUT, DM); \
        else native_f16_kernel<T, GU, kTileRows, !(GU)><<<grid_f, f16::THREADS, 0, s>>>(b, g, tb, ACT, src, OUT, DM); \
    } else if (f16_wide) native_f16_kernel<T, GU, 2 * kTileRows><<<grid_f, f16::THREADS, 0, s>>>(b, g, tb, ACT, src, OUT, DM); \
    else native_f16_kernel<T, GU, kTileRows><<<grid_f, f16::THREADS, 0, s>>>(b, g, tb, ACT, src, OUT, DM); \
} while (0)
        if (f16 && f16kq::covers(g.gu_type)) f16kq::gate_up(b, g, tb.ts, tb.tiles, tb.off, n, n_expert, tiles, xa8, src, ha8, s);
        else if (f16 && f16_gu(g.gu_type)) {
#define STRATA_F16_GU(T) STRATA_F16_LAUNCH(T, true, f16::GU_NFB, xa8, ha8, nullptr)
            switch (g.gu_type) {
                case T_IQ2_XXS: STRATA_F16_GU(T_IQ2_XXS); break;
                case T_IQ2_XS: STRATA_F16_GU(T_IQ2_XS); break;
                case T_IQ2_S: STRATA_F16_GU(T_IQ2_S); break;
                case T_IQ3_XXS: STRATA_F16_GU(T_IQ3_XXS); break;
                case T_IQ3_S: STRATA_F16_GU(T_IQ3_S); break;
                default: STRATA_F16_GU(T_IQ4_XS); break;
            }
#undef STRATA_F16_GU
        }
        else switch (g.gu_type) {
            case T_IQ2_XXS: STRATA_NW_GU(T_IQ2_XXS); break;
            case T_IQ2_XS: STRATA_NW_GU(T_IQ2_XS); break;
            case T_IQ2_S: STRATA_NW_GU(T_IQ2_S); break;
            case T_IQ3_XXS: STRATA_NW_GU(T_IQ3_XXS); break;
            case T_IQ3_S: STRATA_NW_GU(T_IQ3_S); break;
            case T_Q2_0: STRATA_NW_GU(T_Q2_0); break;
            case T_Q4_K: STRATA_NW_GU(T_Q4_K); break;
            case T_Q5_K: STRATA_NW_GU(T_Q5_K); break;
            // (STRATA_PF_FUSED_TQ=1, gfx12) the trellis gate/up: the plain launch; a folded down (set_down_rotation) takes H as FP32 rows in dm
            // (STRATA_PF_FUSED_Q8GU=1, gfx12) the Q8_0 gate/up (a Q8_0 down behind it): the plain launch
            case T_Q8_0: native_w11_kernel<T_Q8_0, true><<<g_gu, NW_THREADS, 0, s>>>(b, g, tb, xa8, src, ha8, nullptr); break;
            // (STRATA_PF_FUSED_Q6K=1, gfx12) the Q6_K gate/up (a Q8_0 down behind it): the plain launch
            case T_Q6_K: native_w11_kernel<T_Q6_K, true><<<g_gu, NW_THREADS, 0, s>>>(b, g, tb, xa8, src, ha8, nullptr); break;
            case T_TQK6: native_w11_kernel<T_TQK6, true><<<g_gu, NW_THREADS, 0, s>>>(b, g, tb, xa8, src, ha8, g_rot_on ? dm : nullptr); break;
            case T_TQ2_T: native_w11_kernel<T_TQ2_T, true><<<g_gu, NW_THREADS, 0, s>>>(b, g, tb, xa8, src, ha8, g_rot_on ? dm : nullptr); break;
            default: STRATA_NW_GU(T_IQ4_XS); break;
        }
#undef STRATA_NW_GU
#define STRATA_NW_D(T) do { if (occ_d) native_w11_kernel<T, false, true, NW_LB><<<g_d, NW_THREADS, 0, s>>>(b, g, tb, ha8, src, nullptr, dm); else native_w11_kernel<T, false><<<g_d, NW_THREADS, 0, s>>>(b, g, tb, ha8, src, nullptr, dm); } while (0)
        if (f16 && f16kq::covers_down(g.d_type)) f16kq::down(b, g, tb.ts, tb.tiles, tb.off, n, n_expert, tiles, ha8, dm, s, d16);
        else if ((f16 && f16_d(g.d_type)) || f16_q8d) {
            if (g.d_type == T_Q2_0) STRATA_F16_LAUNCH(T_Q2_0, false, f16::D_NFB, ha8, nullptr, dm);
            else if (g.d_type == T_Q8_0) STRATA_F16_LAUNCH(T_Q8_0, false, f16::D_NFB, ha8, nullptr, dm);
            else if (g.d_type == T_Q5_0) STRATA_F16_LAUNCH(T_Q5_0, false, f16::D_NFB, ha8, nullptr, dm);
            else if constexpr (D_ROWS_K % 256 == 0) {
                if (g.d_type == T_Q6_K) STRATA_F16_LAUNCH(T_Q6_K, false, f16::D_NFB, ha8, nullptr, dm);
                else STRATA_F16_LAUNCH(T_IQ4_NL, false, f16::D_NFB, ha8, nullptr, dm);
            }
            else STRATA_F16_LAUNCH(T_IQ4_NL, false, f16::D_NFB, ha8, nullptr, dm);
        }
        else if (g.d_type == T_TQK7 || g.d_type == T_TQ2_T) {   // (STRATA_PF_FUSED_TQ=1, gfx12; d_covered_on checked it above)
            if (g_rot_on) {   // a folded down: the FP32 H rows of this call's experts (in dm), rotated and quantized into ha, as on CUDA
                const int64_t nw = n * (D_ROWS_K / 128);
                rot_quant_h_kernel<<<blocks(nw, 8), 256, 0, s>>>(dm, tb.off, b.e0, b.e1, n, g_rot_signs, ha8);
            }
            if (g.d_type == T_TQK7) native_w11_kernel<T_TQK7, false><<<g_d, NW_THREADS, 0, s>>>(b, g, tb, ha8, src, nullptr, dm);
            else native_w11_kernel<T_TQ2_T, false><<<g_d, NW_THREADS, 0, s>>>(b, g, tb, ha8, src, nullptr, dm);
        }
        else if (g.d_type == T_Q2_0) STRATA_NW_D(T_Q2_0);
        else if (g.d_type == T_Q5_0) STRATA_NW_D(T_Q5_0);
        else if (g.d_type == T_Q5_1) STRATA_NW_D(T_Q5_1);
        else if (g.d_type == T_Q8_0) STRATA_NW_D(T_Q8_0);
        else if constexpr (D_ROWS_K % 256 == 0) {
            if (g.d_type == T_IQ2_XXS) native_w11_kernel<T_IQ2_XXS, false><<<g_d, NW_THREADS, 0, s>>>(b, g, tb, ha8, src, nullptr, dm);
            else if (g.d_type == T_IQ2_XS) native_w11_kernel<T_IQ2_XS, false><<<g_d, NW_THREADS, 0, s>>>(b, g, tb, ha8, src, nullptr, dm);
            else if (g.d_type == T_IQ2_S) native_w11_kernel<T_IQ2_S, false><<<g_d, NW_THREADS, 0, s>>>(b, g, tb, ha8, src, nullptr, dm);
            else if (g.d_type == T_IQ3_XXS) native_w11_kernel<T_IQ3_XXS, false><<<g_d, NW_THREADS, 0, s>>>(b, g, tb, ha8, src, nullptr, dm);
            else if (g.d_type == T_IQ3_S) native_w11_kernel<T_IQ3_S, false><<<g_d, NW_THREADS, 0, s>>>(b, g, tb, ha8, src, nullptr, dm);
            else if (g.d_type == T_IQ4_XS) native_w11_kernel<T_IQ4_XS, false><<<g_d, NW_THREADS, 0, s>>>(b, g, tb, ha8, src, nullptr, dm);
            else if (g.d_type == T_Q4_K) native_w11_kernel<T_Q4_K, false><<<g_d, NW_THREADS, 0, s>>>(b, g, tb, ha8, src, nullptr, dm);
            else if (g.d_type == T_Q5_K) native_w11_kernel<T_Q5_K, false><<<g_d, NW_THREADS, 0, s>>>(b, g, tb, ha8, src, nullptr, dm);
            else if (g.d_type == T_Q6_K) native_w11_kernel<T_Q6_K, false><<<g_d, NW_THREADS, 0, s>>>(b, g, tb, ha8, src, nullptr, dm);
            else STRATA_NW_D(T_IQ4_NL);
        }
        else STRATA_NW_D(T_IQ4_NL);
#undef STRATA_NW_D
#undef STRATA_F16_LAUNCH
        ck(cudaGetLastError(), "experts_native");
        return;
    }
#endif
#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__)
    const bool q4_iq_moe = q4_pf_moe_grouped() || q4_decode_moe_fused_iq();
    const int64_t k_used_b = strata::core::kCompiledGeometry.n_expert_used;
    const int dec_mode_b = q4_decode_moe_fused_iq_mode();
    const bool smallm_b = (dec_mode_b == 1 && n < (int64_t) 128 * k_used_b && d.occ_f16a_smallm > 0) ||
                          (dec_mode_b == 2 && n <= (int64_t) 160 * k_used_b && d.occ_f16a_smallm > 0);
    const bool f16a_ok = kKqDownGeo && q4_iq_moe && (d.occ_f16a > 0 || smallm_b) &&
                         iq_down_format(g.gu_type) && iq_down_format(g.d_type) &&
                         g_q4_f16a_x16 != nullptr &&
                         g_q4_f16a_h_bytes >= (size_t) n * (size_t) D_ROWS_K * sizeof(uint16_t);
    if (q4_decode_moe_fused_iq() && !f16a_ok && iq_down_format(g.gu_type) && iq_down_format(g.d_type)) {
        static std::atomic<int> fb_batch_logged{0};
        if (fb_batch_logged.fetch_add(1, std::memory_order_relaxed) < 4) {
            int dev_id = -1;
            (void) cudaGetDevice(&dev_id);
            std::fprintf(stderr,
                         "[QWEN4-MOE-F16A-FALLBACK] batch dev=%d n=%lld gu=%d d=%d x16=%p h_bytes=%zu need=%zu occ=%d/%d/%d\n",
                         dev_id, (long long) n, g.gu_type, g.d_type, g_q4_f16a_x16, g_q4_f16a_h_bytes,
                         (size_t) n * (size_t) D_ROWS_K * sizeof(uint16_t),
                         d.occ_f16a, d.occ_f16a_smallm, d.occ_f16a_exact);
        }
    }
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    const int64_t ks_tok_b = (g_q4_f16a_tokens > 0) ? g_q4_f16a_tokens : (n / std::max<int64_t>(1, k_used_b));
    const bool kscalar_t_active_b = (ks_tok_b >= q4_pf_moe_kscalar_min_t()) || !legacy_pair_ok;
    const size_t kscalar_i8_need_h = act_bytes(n, D_ROWS_K);
    const bool kscalar_i8tc_b = kscalar_i8tc_pair && kscalar_t_active_b && !g_rot_on &&
                                g_q4_f16a_x16 != nullptr && xa != nullptr && xa != g_q4_f16a_x16 && ha != nullptr &&
                                ((reinterpret_cast<uintptr_t>(g_q4_f16a_x16) | reinterpret_cast<uintptr_t>(xa) | reinterpret_cast<uintptr_t>(ha)) & 15u) == 0 &&
                                g_q4_f16a_tokens > 0 &&
                                g_q4_f16a_h_bytes >= kscalar_i8_need_h;
    if (kscalar_i8tc_pair && kscalar_t_active_b && !kscalar_i8tc_b &&
        (!legacy_pair_ok || g.gu_type == T_Q2_K || g.gu_type == T_Q3_K || g.d_type == T_Q2_K || g.d_type == T_Q3_K)) {
        std::fprintf(stderr,
                     "prefill fused experts (native, KSCALAR_I8TC): types %d / %d require aligned FP16 input/xa/H scratch "
                     "(rot=%d x16=%p xa=%p ha=%p tok=%lld h_bytes=%zu need=%zu)\n",
                     g.gu_type, g.d_type, g_rot_on ? 1 : 0, g_q4_f16a_x16, xa, ha,
                     (long long) g_q4_f16a_tokens, g_q4_f16a_h_bytes, kscalar_i8_need_h);
        std::exit(1);
    }
    const size_t kscalar_need_h = (size_t) n * (size_t) D_ROWS_K * sizeof(uint16_t);
    const bool kscalar_fp8_b = kscalar_fp8_pair && kscalar_t_active_b && !g_rot_on &&
                               g_q4_f16a_x16 != nullptr &&
                               g_q4_f16a_h_bytes >= kscalar_need_h;
    if (kscalar_fp8_pair && kscalar_t_active_b && !kscalar_fp8_b &&
        (!legacy_pair_ok || g.gu_type == T_Q2_K || g.gu_type == T_Q3_K || g.d_type == T_Q2_K || g.d_type == T_Q3_K)) {
        std::fprintf(stderr,
                     "prefill fused experts (native, KSCALAR_FP8): types %d / %d require FP16 input/H scratch "
                     "(rot=%d x16=%p h_bytes=%zu need=%zu)\n",
                     g.gu_type, g.d_type, g_rot_on ? 1 : 0, g_q4_f16a_x16, g_q4_f16a_h_bytes, kscalar_need_h);
        std::exit(1);
    }
    const size_t iq1m_need_h_b = (size_t) n * (size_t) D_ROWS_K * sizeof(uint16_t);
    const bool iq1m_fused_b = iq1m_fused_pair && !g_rot_on && g_q4_f16a_x16 != nullptr && xa != nullptr &&
                              xa != g_q4_f16a_x16 && ha != nullptr && g_q4_f16a_tokens > 0 &&
                              ((reinterpret_cast<uintptr_t>(g_q4_f16a_x16) | reinterpret_cast<uintptr_t>(xa) | reinterpret_cast<uintptr_t>(ha)) & 15u) == 0 &&
                              g_q4_f16a_h_bytes >= iq1m_need_h_b;
    if (iq1m_fused_pair && !iq1m_fused_b) {
        std::fprintf(stderr,
                     "prefill fused experts (native, IQ1_M): types %d / %d require aligned FP16/xa/H scratch "
                     "(rot=%d x16=%p xa=%p ha=%p tok=%lld h_bytes=%zu need=%zu)\n",
                     g.gu_type, g.d_type, g_rot_on ? 1 : 0, g_q4_f16a_x16, xa, ha,
                     (long long) g_q4_f16a_tokens, g_q4_f16a_h_bytes, iq1m_need_h_b);
        std::exit(1);
    }
    const bool iq_2cta_b = iq_2cta_pair &&
                           ((ks_tok_b >= q4_iq_int8_2cta_min_t()) ||
                            (g.gu_type == T_IQ1_M && !q4_iq1m_fused_pair_active(g.gu_type, g.d_type, d))) &&
                           !g_rot_on &&
                           g_q4_f16a_x16 != nullptr && xa != nullptr && xa != g_q4_f16a_x16 && ha != nullptr &&
                           ((reinterpret_cast<uintptr_t>(g_q4_f16a_x16) | reinterpret_cast<uintptr_t>(xa) | reinterpret_cast<uintptr_t>(ha)) & 15u) == 0 &&
                           g_q4_f16a_tokens > 0 &&
                           g_q4_f16a_h_bytes >= kscalar_i8_need_h;
    if (iq_2cta_pair && g.gu_type == T_IQ1_M && !iq_2cta_b && !iq1m_fused_b) {
        std::fprintf(stderr,
                     "prefill fused experts (native, IQ_INT8_2CTA): types %d / %d require aligned FP16/xa/H scratch "
                     "(rot=%d x16=%p xa=%p ha=%p tok=%lld h_bytes=%zu need=%zu)\n",
                     g.gu_type, g.d_type, g_rot_on ? 1 : 0, g_q4_f16a_x16, xa, ha,
                     (long long) g_q4_f16a_tokens, g_q4_f16a_h_bytes, kscalar_i8_need_h);
        std::exit(1);
    }
    const bool iq3_i8tc_b = iq3_i8tc_pair && (ks_tok_b >= q4_iq3_i8tc_min_t()) && !g_rot_on &&
                            g_q4_f16a_x16 != nullptr && xa != nullptr && xa != g_q4_f16a_x16 && ha != nullptr &&
                            ((reinterpret_cast<uintptr_t>(g_q4_f16a_x16) | reinterpret_cast<uintptr_t>(xa) | reinterpret_cast<uintptr_t>(ha)) & 15u) == 0 &&
                            g_q4_f16a_tokens > 0 &&
                            g_q4_f16a_h_bytes >= kscalar_i8_need_h;
    const bool e4m3_fp16acc_iq1m_tail_b = (g.gu_type == T_IQ1_M || g.d_type == T_IQ1_M) && !iq1m_fused_b && !iq_2cta_b;
    const bool e4m3_fp16acc_b = e4m3_fp16acc_pair &&
                                ((ks_tok_b >= q4_e4m3_fp16acc_min_t()) || e4m3_fp16acc_iq1m_tail_b) &&
                                !g_rot_on &&
                                g_q4_f16a_x16 != nullptr && xa != nullptr && xa != g_q4_f16a_x16 && ha != nullptr &&
                                ((reinterpret_cast<uintptr_t>(g_q4_f16a_x16) | reinterpret_cast<uintptr_t>(xa) | reinterpret_cast<uintptr_t>(ha)) & 15u) == 0 &&
                                g_q4_f16a_tokens > 0 &&
                                g_q4_f16a_h_bytes >= iq1m_need_h_b;
    if (e4m3_fp16acc_pair && (g.gu_type == T_IQ1_M || g.d_type == T_IQ1_M) && !e4m3_fp16acc_b && !iq1m_fused_b && !iq_2cta_b) {
        std::fprintf(stderr,
                     "prefill fused experts (native, E4M3_FP16ACC): types %d / %d require aligned FP16/xa/H scratch "
                     "(rot=%d x16=%p xa=%p ha=%p tok=%lld h_bytes=%zu need=%zu)\n",
                     g.gu_type, g.d_type, g_rot_on ? 1 : 0, g_q4_f16a_x16, xa, ha,
                     (long long) g_q4_f16a_tokens, g_q4_f16a_h_bytes, iq1m_need_h_b);
        std::exit(1);
    }
#else
    constexpr bool kscalar_i8tc_b = false;
    constexpr bool kscalar_fp8_b = false;
    constexpr bool iq1m_fused_b = false;
    constexpr bool iq_2cta_b = false;
    constexpr bool iq3_i8tc_b = false;
    constexpr bool e4m3_fp16acc_b = false;
#endif
    const bool wide_not_covered =
        g.d_type == T_Q5_0 || g.gu_type == T_Q4_K || g.gu_type == T_Q5_K || g.d_type == T_Q5_1 || g.d_type == T_Q8_0 ||
        g.d_type == T_IQ4_XS || is_tq(g.gu_type) || is_tq(g.d_type) || g.gu_type == T_NVFP4 ||
        g.gu_type == T_IQ1_M || g.d_type == T_IQ1_M || g.gu_type == T_Q2_K || g.gu_type == T_Q3_K || g.gu_type == T_Q6_K ||
        g.d_type == T_Q2_K || g.d_type == T_Q3_K || g.d_type == T_Q4_K || g.d_type == T_Q5_K || g.d_type == T_Q6_K;
    const bool wide_legacy_ok =
        !wide_not_covered && gu_covered(g.gu_type) && d_covered_on(g.d_type, d) &&
        ((d.occ_nt > 0 && (!iq_down_format(g.d_type) || (q4_iq_moe && q4_iq_down_nt256(g.d_type) && d.occ_nt_iq_down > 0))) ||
         (d.ws && !iq_down_format(g.d_type)));
    const bool use_wide = f16a_ok || iq_2cta_b || iq3_i8tc_b || kscalar_i8tc_b || kscalar_fp8_b || iq1m_fused_b || e4m3_fp16acc_b || wide_legacy_ok;
    if (use_wide) {
#else
    if (d.occ_nt > 0 || d.ws) {   // STRATA_PF_FUSED_NT=256 / _F16 / _WS: the kernels that take a WideBatch
#endif
        WideBatch w;
        w.e0 = b.e0;
        w.e1 = b.e1;
        std::copy(b.blob, b.blob + (b.e1 - b.e0), w.blob);
        experts_native(w, g, n_expert, n, scratch, xa, src, ha, dm, stream);
        return;
    }
    // the launch's gate/up kernel is a staging instance: the tile rule then takes 128 rows (the gate/up is about two thirds of the layer; a down that is not staged, Q2_0 or Q8_0 or Q5_0,
    // still ran faster in the 128-row tile with it: IQ3_S / Q2_0 on the RTX A4000, RESULTS-P4-SM.md S1).  Either kernel staged: the blob check.
    // (kKqDownGeo: Qwen4's K-quant pairs are wide_pair too, the class the Qwen3.6 engine measured its 128-row tile line on: the same shapes, 256 experts top 8, K = 2048 / 512)
    const bool staged = sw_on(g.gu_type, true) || (kKqDownGeo && sw_on(g.d_type, false) && strata::prefill::fused_tile::wide_pair(g.gu_type, g.d_type));
    const bool wide = g.gu_type == T_Q6_K || g.gu_type == T_Q8_0 || (kKqDownGeo && strata::prefill::fused_tile::wide_pair(g.gu_type, g.d_type));   // wide: the Q6_K / Q8_0 gate/up class of the sm_86 tile line (40+ SMs)
    const int ww = launch_ww(b, g, n, n_expert, staged, wide, strata::prefill::fused_tile::kq_flash_kind(g.gu_type, g.d_type));   // (the staging check inside: a launch that fails it takes the unstaged 64-row kernel; the last argument: Flash-Next's K-quant pairs)
    // the most 64-row tiles the batch can have (every row in it, plus a partial tile per expert) - the items of the
    // ones inside a larger item end at once
    const int64_t tiles = (n + kTileRows - 1) / kTileRows + (b.e1 - b.e0);
    const unsigned g_gu = (unsigned) std::min<int64_t>(tiles * (GU_ROWS_N / weight_rows(ww)), (int64_t) d.sms * d.occ);
    const unsigned g_d = (unsigned) std::min<int64_t>(tiles * (D_ROWS_N / weight_rows(ww)), (int64_t) d.sms * d.occ);
#if !defined(__HIPCC__)   // (a HIP build returns above; no K-quant instance of native_kernel in its code objects)
    if (g.gu_type == T_NVFP4) {   // the NVFP4 / NVFP4 pair (native_supported); its own occupancy; the per-expert scales are applied inside the kernels
        if (g.d_type != T_NVFP4) {
            std::fprintf(stderr, "prefill fused experts (native): NVFP4 gate/up with down type %d is not covered here\n", g.d_type);
            std::exit(1);
        }
        const unsigned n_gu = (unsigned) std::min<int64_t>(tiles * (GU_ROWS_N / weight_rows(ww)), (int64_t) d.sms * d.occ_nvfp4_gu);
        const unsigned n_d = (unsigned) std::min<int64_t>(tiles * (D_ROWS_N / weight_rows(ww)), (int64_t) d.sms * d.occ_nvfp4_d);
        launch<T_NVFP4, true>(ww, n_gu, b, g, tb, xa, src, ha, nullptr, s);
        launch<T_NVFP4, false>(ww, n_d, b, g, tb, ha, src, nullptr, dm, s);
        ck(cudaGetLastError(), "experts_native");
        return;
    }
    if (g.gu_type == T_Q4_K || g.gu_type == T_Q5_K) {   // STRATA_PF_FUSED_KQ=1 (gu_covered / d_covered_on checked d.kq above); their own occupancy
        const unsigned k_gu = (unsigned) std::min<int64_t>(tiles * (GU_ROWS_N / weight_rows(ww)), (int64_t) d.sms * d.occ_kq);
        const unsigned k_d = (unsigned) std::min<int64_t>(tiles * (D_ROWS_N / weight_rows(ww)), (int64_t) d.sms * d.occ_kq);
        const bool kqd_down = kKqDownGeo && d.kqd && (g.d_type == T_Q5_K || g.d_type == T_Q6_K);   // the Q5_K / Q6_K down (STRATA_PF_FUSED_KQD)
        if (g.d_type != T_Q5_1 && !(g.d_type == T_Q8_0 && d.kq8) && !kqd_down) {
            std::fprintf(stderr, "prefill fused experts (native): K-quant gate/up with down type %d is not covered here\n", g.d_type);
            std::exit(1);
        }
        if (g.gu_type == T_Q4_K) launch<T_Q4_K, true>(ww, k_gu, b, g, tb, xa, src, ha, nullptr, s);
        else launch<T_Q5_K, true>(ww, k_gu, b, g, tb, xa, src, ha, nullptr, s);
        dbg_sync(s, "gate/up", b, g.gu_type, g.d_type, n, n_expert, ww, k_gu);
        if constexpr (kKqDownGeo) {
            if (kqd_down) {   // a K-quant down row is walked in 256-value super-blocks (two a row at K = 512), reading the code sums the gate/up epilogue stored in H's spare bytes
                const unsigned kk = (unsigned) std::min<int64_t>(tiles * (D_ROWS_N / weight_rows(ww)), (int64_t) d.sms * (g.d_type == T_Q5_K ? d.occ_kqd5 : d.occ_kqd6));
                const bool d16 = g_dm16_want && (g.d_type == T_Q5_K ? d.dm16_q5k : d.dm16_q6k);
                if (g.d_type == T_Q5_K) launch<T_Q5_K, false>(ww, kk, b, g, tb, ha, src, nullptr, dm, s, d16);
                else launch<T_Q6_K, false>(ww, kk, b, g, tb, ha, src, nullptr, dm, s, d16);
                if (d16) g_dm16_used = true;
                dbg_sync(s, "down", b, g.gu_type, g.d_type, n, n_expert, ww, kk);
                ck(cudaGetLastError(), "experts_native");
                return;
            }
        }
        if (g.d_type == T_Q8_0) {   // (A2) its own occupancy
            const unsigned k8 = (unsigned) std::min<int64_t>(tiles * (D_ROWS_N / weight_rows(ww)), (int64_t) d.sms * d.occ_kq8);
            launch<T_Q8_0, false>(ww, k8, b, g, tb, ha, src, nullptr, dm, s);
            dbg_sync(s, "down", b, g.gu_type, g.d_type, n, n_expert, ww, k8);
        } else {
            launch<T_Q5_1, false>(ww, k_d, b, g, tb, ha, src, nullptr, dm, s);
            dbg_sync(s, "down", b, g.gu_type, g.d_type, n, n_expert, ww, k_d);
        }
        ck(cudaGetLastError(), "experts_native");
        return;
    }
#endif
    switch (g.gu_type) {
        case T_IQ2_XXS: launch<T_IQ2_XXS, true>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_IQ2_XS: launch<T_IQ2_XS, true>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_IQ2_S: launch<T_IQ2_S, true>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_IQ3_XXS: launch<T_IQ3_XXS, true>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_IQ3_S: launch<T_IQ3_S, true>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_Q2_0: launch<T_Q2_0, true>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
#if !defined(__HIPCC__)   // (STRATA_PF_FUSED_Q8GU=1, gu_covered checked d.q8gu above; a HIP build returns above and has no such instance)
        case T_Q8_0:
            launch<T_Q8_0, true>(ww, (unsigned) std::min<int64_t>(tiles * (GU_ROWS_N / weight_rows(ww)), (int64_t) d.sms * d.occ_q8gu), b, g, tb,
                                 xa, src, ha, nullptr, s);
            break;
        case T_Q6_K:   // (STRATA_PF_FUSED_Q6K=1, gu_covered checked d.q6k above)
            launch<T_Q6_K, true>(ww, (unsigned) std::min<int64_t>(tiles * (GU_ROWS_N / weight_rows(ww)), (int64_t) d.sms * d.occ_q6k), b, g, tb,
                                 xa, src, ha, nullptr, s);
            break;
        case T_TQK6:   // (STRATA_PF_FUSED_TQ=1, gu_covered checked d.tq above; native_supported pairs it with a TQK7 down)
            launch<T_TQK6, true>(ww, (unsigned) std::min<int64_t>(tiles * (GU_ROWS_N / weight_rows(ww)), (int64_t) d.sms * d.occ_tq_gu), b, g, tb,
                                 xa, src, ha, g_rot_on ? dm : nullptr, s);   // (a folded down: the FP32 H rows into dm; else H as int8, as every format)
            break;
        case T_TQ2_T:   // (the same; with a TQ2_T down)
            launch<T_TQ2_T, true>(ww, (unsigned) std::min<int64_t>(tiles * (GU_ROWS_N / weight_rows(ww)), (int64_t) d.sms * d.occ_tq_gu), b, g, tb,
                                  xa, src, ha, g_rot_on ? dm : nullptr, s);
            break;
#endif
        default: launch<T_IQ4_XS, true>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
    }
#if !defined(__HIPCC__)
    if constexpr (kKqDownGeo) {
        if (iq_down_format(g.d_type)) {
            const unsigned grid = (unsigned) std::min<int64_t>(tiles * (D_ROWS_N / weight_rows(ww)), (int64_t) d.sms * d.occ_iq_down);
            switch (g.d_type) {
                case T_IQ2_XXS: launch<T_IQ2_XXS, false>(ww, grid, b, g, tb, ha, src, nullptr, dm, s); break;
                case T_IQ2_XS: launch<T_IQ2_XS, false>(ww, grid, b, g, tb, ha, src, nullptr, dm, s); break;
                case T_IQ2_S: launch<T_IQ2_S, false>(ww, grid, b, g, tb, ha, src, nullptr, dm, s); break;
                case T_IQ3_XXS: launch<T_IQ3_XXS, false>(ww, grid, b, g, tb, ha, src, nullptr, dm, s); break;
                case T_IQ3_S: launch<T_IQ3_S, false>(ww, grid, b, g, tb, ha, src, nullptr, dm, s); break;
            }
            ck(cudaGetLastError(), "experts_native IQ down");
            return;
        }
    }
#endif
    if (g.d_type == T_Q2_0) launch<T_Q2_0, false>(ww, g_d, b, g, tb, ha, src, nullptr, dm, s);
#if !defined(__HIPCC__)   // (a HIP build returns above; no Q5_0 instance of native_kernel in its code objects)
    else if (g.d_type == T_Q5_0) {   // STRATA_PF_FUSED_Q50=1 (d_covered_on checked d.q50 above); its own occupancy
        const unsigned g_q = (unsigned) std::min<int64_t>(tiles * (D_ROWS_N / weight_rows(ww)), (int64_t) d.sms * d.occ_q50);
        launch<T_Q5_0, false>(ww, g_q, b, g, tb, ha, src, nullptr, dm, s);
    } else if (g.d_type == T_Q8_0) {   // STRATA_PF_FUSED_Q8D=1 (d_covered_on checked d.q8d above); A2's instances and occupancy
        const unsigned g8 = (unsigned) std::min<int64_t>(tiles * (D_ROWS_N / weight_rows(ww)), (int64_t) d.sms * d.occ_kq8);
        launch<T_Q8_0, false>(ww, g8, b, g, tb, ha, src, nullptr, dm, s);
    } else if (g.d_type == T_TQK7 || g.d_type == T_TQ2_T) {   // STRATA_PF_FUSED_TQ=1 (d_covered_on checked d.tq above); their own occupancy
        if (g_rot_on) {   // a folded down (set_down_rotation): the FP32 H rows of this call's experts (in dm), rotated and quantized into ha
            const int64_t nw = n * (D_ROWS_K / 128);
            rot_quant_h_kernel<<<blocks(nw, 8), 256, 0, s>>>(dm, tb.off, b.e0, b.e1, n, g_rot_signs, (uint8_t*) ha);
        }
        const unsigned gt = (unsigned) std::min<int64_t>(tiles * (D_ROWS_N / weight_rows(ww)), (int64_t) d.sms * d.occ_tq_d);
        if (g.d_type == T_TQK7) launch<T_TQK7, false>(ww, gt, b, g, tb, ha, src, nullptr, dm, s);
        else launch<T_TQ2_T, false>(ww, gt, b, g, tb, ha, src, nullptr, dm, s);
    } else {
        bool kq_done = false;
        if constexpr (kKqDownGeo) {
            if (g.d_type == T_Q4_K) {   // UD-IQ4_XS: an IQ4_XS gate/up (whose epilogue wrote the code sums) with a Q4_K down (kqd_pair checked d.kqd4 above)
                const unsigned g4 = (unsigned) std::min<int64_t>(tiles * (D_ROWS_N / weight_rows(ww)), (int64_t) d.sms * d.occ_kqd4);
                const bool d16 = g_dm16_want && d.dm16_q4k;
                launch<T_Q4_K, false>(ww, g4, b, g, tb, ha, src, nullptr, dm, s, d16);
                if (d16) g_dm16_used = true;
                kq_done = true;
            } else if (g.d_type == T_Q6_K) {   // a Q6_K gate/up (UD-Q6_K_XL) with a Q6_K down (kqd_pair checked d.kqd above): the K-quant set's Q6_K down instance and occupancy
                const unsigned g6 = (unsigned) std::min<int64_t>(tiles * (D_ROWS_N / weight_rows(ww)), (int64_t) d.sms * d.occ_kqd6);
                const bool d16 = g_dm16_want && d.dm16_q6k;
                launch<T_Q6_K, false>(ww, g6, b, g, tb, ha, src, nullptr, dm, s, d16);
                if (d16) g_dm16_used = true;
                kq_done = true;
            }
        }
        if (!kq_done) {
            if constexpr (D_ROWS_K % 256 == 0) {
                if (g.d_type == T_IQ4_XS) {
                    const unsigned gi = (unsigned) std::min<int64_t>(tiles * (D_ROWS_N / weight_rows(ww)), (int64_t) d.sms * d.occ_iq4xs_d);
                    launch<T_IQ4_XS, false>(ww, gi, b, g, tb, ha, src, nullptr, dm, s);
                } else {
                    launch<T_IQ4_NL, false>(ww, g_d, b, g, tb, ha, src, nullptr, dm, s);
                }
            } else {
                launch<T_IQ4_NL, false>(ww, g_d, b, g, tb, ha, src, nullptr, dm, s);
            }
        }
    }
#else
    else launch<T_IQ4_NL, false>(ww, g_d, b, g, tb, ha, src, nullptr, dm, s);
#endif
    dbg_sync(s, "gate/up + down", b, g.gu_type, g.d_type, n, n_expert, ww, g_d);
    ck(cudaGetLastError(), "experts_native");
}

bool native_wide() { const DevInfo& d = dev_info(); return d.occ_nt > 0 || d.ws; }

void experts_native(const WideBatch& b, const NativeGeom& g, int n_expert, int64_t n, const void* scratch, const void* xa,
                    const int32_t* src, void* ha, float* dm, void* stream) {
    g_dm16_used = false;
    if (b.e1 <= b.e0 || n <= 0) return;
    for (int e = b.e0; e < b.e1; ++e) {
        if (b.blob[e - b.e0] == nullptr) {
            std::fprintf(stderr, "prefill fused experts (native): null device blob for expert %d\n", e);
            std::exit(1);
        }
    }
    const DevInfo& d = dev_info();
#if defined(STRATA_Q4_OPT) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
    if constexpr (kKqDownGeo) {
        const int64_t k_used_ks = strata::core::kCompiledGeometry.n_expert_used;
        const bool ks_legacy_wide_ok =
            (d.occ_nt > 0 || d.ws) && gu_covered(g.gu_type) && d_covered_on(g.d_type, d) &&
            !(g.gu_type == T_Q2_K || g.gu_type == T_Q3_K || g.gu_type == T_Q4_K || g.gu_type == T_Q5_K ||
              g.d_type == T_Q2_K || g.d_type == T_Q3_K || g.d_type == T_Q4_K || g.d_type == T_Q5_K);
        const int64_t ks_tok = (g_q4_f16a_tokens > 0) ? g_q4_f16a_tokens : (n / std::max<int64_t>(1, k_used_ks));
        const bool ks_t_active = (ks_tok >= q4_pf_moe_kscalar_min_t()) || !ks_legacy_wide_ok;
        if (ks_t_active && q4_kscalar_i8tc_pair_active(g.gu_type, g.d_type, d)) {
            const size_t i8_need_h = act_bytes(n, D_ROWS_K);
            const bool i8_bufs_ok =
                !g_rot_on && g_q4_f16a_x16 != nullptr && xa != nullptr && xa != g_q4_f16a_x16 && ha != nullptr &&
                ((reinterpret_cast<uintptr_t>(g_q4_f16a_x16) | reinterpret_cast<uintptr_t>(xa) | reinterpret_cast<uintptr_t>(ha)) & 15u) == 0 &&
                g_q4_f16a_tokens > 0 && g_q4_f16a_h_bytes >= i8_need_h;
            if (!i8_bufs_ok) {
                if (!ks_legacy_wide_ok) {
                    std::fprintf(stderr,
                                 "prefill fused experts (native, wide KSCALAR_I8TC): types %d / %d require aligned FP16 input/xa/H scratch "
                                 "(rot=%d x16=%p xa=%p ha=%p tok=%lld h_bytes=%zu need=%zu)\n",
                                 g.gu_type, g.d_type, g_rot_on ? 1 : 0, g_q4_f16a_x16, xa, ha,
                                 (long long) g_q4_f16a_tokens, g_q4_f16a_h_bytes, i8_need_h);
                    std::exit(1);
                }
            } else {
                const cudaStream_t sf = (cudaStream_t) stream;
                const Tables tbf = tables(const_cast<void*>(scratch), n_expert);
                const bool use_tr128 = q4_pf_moe_kscalar_tr128() && d.occ_kscalar_i8tc_tr128 > 0;
                const bool preempt_np = q4_pf_moe_preempt_active();
                const int64_t tiles_tr = use_tr128 ? ((n + 127) / 128 + (b.e1 - b.e0))
                                                   : ((n + kTileRows - 1) / kTileRows + (b.e1 - b.e0));
                const int occ_gu_i8 = use_tr128
                    ? (d.occ_kscalar_i8tc_tr128_type[g.gu_type][1] > 0 ? d.occ_kscalar_i8tc_tr128_type[g.gu_type][1] : d.occ_kscalar_i8tc_tr128)
                    : (d.occ_kscalar_i8tc_type[g.gu_type][1] > 0 ? d.occ_kscalar_i8tc_type[g.gu_type][1] : d.occ_kscalar_i8tc);
                const int occ_d_i8 = use_tr128
                    ? (d.occ_kscalar_i8tc_tr128_type[g.d_type][0] > 0 ? d.occ_kscalar_i8tc_tr128_type[g.d_type][0] : d.occ_kscalar_i8tc_tr128)
                    : (d.occ_kscalar_i8tc_type[g.d_type][0] > 0 ? d.occ_kscalar_i8tc_type[g.d_type][0] : d.occ_kscalar_i8tc);
                const int64_t work_gu_i8 = tiles_tr * (GU_ROWS_N / weight_rows(2));
                const int64_t work_d_i8 = tiles_tr * (D_ROWS_N / weight_rows(2));
                const unsigned g_gu_i8 = preempt_np
                    ? (unsigned) work_gu_i8
                    : (unsigned) std::min<int64_t>(work_gu_i8, (int64_t) d.sms * std::max(1, occ_gu_i8));
                const unsigned g_d_i8 = preempt_np
                    ? (unsigned) work_d_i8
                    : (unsigned) std::min<int64_t>(work_d_i8, (int64_t) d.sms * std::max(1, occ_d_i8));
                const uint16_t* x16 = static_cast<const uint16_t*>(g_q4_f16a_x16);
                uint8_t* x_q8 = const_cast<uint8_t*>(static_cast<const uint8_t*>(xa));
                const int64_t n_tok = g_q4_f16a_tokens;
                if (g_q4_f16a_e8_kind != 2 || g_q4_f16a_e8_src != g_q4_f16a_x16 || g_q4_f16a_e8_dst != xa ||
                    g_q4_f16a_e8_tok < n_tok || g_q4_f16a_e8_stream != stream) {
                    const int64_t nblk64 = (n_tok * (int64_t) GU_ROWS_K) / 64;
                    if (nblk64 > 0) {
                        const unsigned qgrid = (unsigned) std::min<int64_t>((nblk64 + 7) / 8, (int64_t) d.sms * 16);
                        q4_x16_to_q8s16_kernel<<<qgrid, 256, 0, sf>>>(x16, x_q8, nblk64);
                    }
                    g_q4_f16a_e8_src = g_q4_f16a_x16;
                    g_q4_f16a_e8_dst = xa;
                    g_q4_f16a_e8_tok = n_tok;
                    g_q4_f16a_e8_stream = stream;
                    g_q4_f16a_e8_kind = 2;
                }
                uint8_t* h_q8 = static_cast<uint8_t*>(ha);
                constexpr size_t sm_i8 = q4_kscalar_i8tc_smem_bytes();
                constexpr size_t sm_tr128 = q4_kscalar_i8tc_tr128_smem_bytes();
                auto launch_i8 = [&](auto tag_wt, auto tag_gu, unsigned grid_k, const uint8_t* act_k, uint8_t* out_k, float* dm_k) {
                    constexpr int WT = decltype(tag_wt)::value;
                    constexpr bool GU = decltype(tag_gu)::value;
                    if (use_tr128) {
                        native_kscalar_i8tc_tr128_kernel<WT, GU><<<grid_k, 256, sm_tr128, sf>>>(b, g, tbf, act_k, src, out_k, dm_k);
                    } else {
                        native_kscalar_i8tc_kernel<WT, GU><<<grid_k, 256, sm_i8, sf>>>(b, g, tbf, act_k, src, out_k, dm_k);
                    }
                };
                switch (g.gu_type) {
                    case T_Q2_K: launch_i8(std::integral_constant<int, T_Q2_K>{}, std::true_type{}, g_gu_i8, x_q8, h_q8, nullptr); break;
                    case T_Q3_K: launch_i8(std::integral_constant<int, T_Q3_K>{}, std::true_type{}, g_gu_i8, x_q8, h_q8, nullptr); break;
                    case T_Q2_0: launch_i8(std::integral_constant<int, T_Q2_0>{}, std::true_type{}, g_gu_i8, x_q8, h_q8, nullptr); break;
                    case T_Q4_K: launch_i8(std::integral_constant<int, T_Q4_K>{}, std::true_type{}, g_gu_i8, x_q8, h_q8, nullptr); break;
                    default:     launch_i8(std::integral_constant<int, T_Q5_K>{}, std::true_type{}, g_gu_i8, x_q8, h_q8, nullptr); break;
                }
                switch (g.d_type) {
                    case T_Q2_K: launch_i8(std::integral_constant<int, T_Q2_K>{}, std::false_type{}, g_d_i8, h_q8, nullptr, dm); break;
                    case T_Q3_K: launch_i8(std::integral_constant<int, T_Q3_K>{}, std::false_type{}, g_d_i8, h_q8, nullptr, dm); break;
                    case T_Q2_0: launch_i8(std::integral_constant<int, T_Q2_0>{}, std::false_type{}, g_d_i8, h_q8, nullptr, dm); break;
                    case T_Q4_K: launch_i8(std::integral_constant<int, T_Q4_K>{}, std::false_type{}, g_d_i8, h_q8, nullptr, dm); break;
                    default:     launch_i8(std::integral_constant<int, T_Q5_K>{}, std::false_type{}, g_d_i8, h_q8, nullptr, dm); break;
                }
                ck(cudaGetLastError(), "experts_native (KSCALAR_I8TC)");
                return;
            }
        }
        if (((ks_tok >= q4_iq_int8_2cta_min_t()) ||
             (g.gu_type == T_IQ1_M && !q4_iq1m_fused_pair_active(g.gu_type, g.d_type, d))) &&
            q4_iq_int8_2cta_pair_active(g.gu_type, g.d_type, d)) {
            const size_t iq2c_need_h = act_bytes(n, D_ROWS_K);
            const bool iq2c_bufs_ok =
                !g_rot_on && g_q4_f16a_x16 != nullptr && xa != nullptr && xa != g_q4_f16a_x16 && ha != nullptr &&
                ((reinterpret_cast<uintptr_t>(g_q4_f16a_x16) | reinterpret_cast<uintptr_t>(xa) | reinterpret_cast<uintptr_t>(ha)) & 15u) == 0 &&
                g_q4_f16a_tokens > 0 && g_q4_f16a_h_bytes >= iq2c_need_h;
            if (!iq2c_bufs_ok && g.gu_type == T_IQ1_M && !q4_iq1m_fused_pair_active(g.gu_type, g.d_type, d)) {
                std::fprintf(stderr,
                             "prefill fused experts (native, wide IQ_INT8_2CTA): types %d / %d require aligned FP16/xa/H scratch "
                             "(rot=%d x16=%p xa=%p ha=%p tok=%lld h_bytes=%zu need=%zu)\n",
                             g.gu_type, g.d_type, g_rot_on ? 1 : 0, g_q4_f16a_x16, xa, ha,
                             (long long) g_q4_f16a_tokens, g_q4_f16a_h_bytes, iq2c_need_h);
                std::exit(1);
            }
            if (iq2c_bufs_ok) {
                const cudaStream_t sf = (cudaStream_t) stream;
                const Tables tbf = tables(const_cast<void*>(scratch), n_expert);
                const bool preempt_np = q4_pf_moe_preempt_active();
                const int64_t tiles_tr = (n + 127) / 128 + (b.e1 - b.e0);
                const int occ_gu_2c =
                    d.occ_iq_int8_2cta_type[g.gu_type][1] > 0 ? d.occ_iq_int8_2cta_type[g.gu_type][1] : d.occ_iq_int8_2cta;
                const int occ_d_2c =
                    d.occ_iq_int8_2cta_type[g.d_type][0] > 0 ? d.occ_iq_int8_2cta_type[g.d_type][0] : d.occ_iq_int8_2cta;
                const int64_t work_gu_2c = tiles_tr * (GU_ROWS_N / weight_rows(2));
                const int64_t work_d_2c = tiles_tr * (D_ROWS_N / weight_rows(2));
                const unsigned g_gu_2c = preempt_np
                    ? (unsigned) work_gu_2c
                    : (unsigned) std::min<int64_t>(work_gu_2c, (int64_t) d.sms * std::max(1, occ_gu_2c));
                const unsigned g_d_2c = preempt_np
                    ? (unsigned) work_d_2c
                    : (unsigned) std::min<int64_t>(work_d_2c, (int64_t) d.sms * std::max(1, occ_d_2c));
                const uint16_t* x16 = static_cast<const uint16_t*>(g_q4_f16a_x16);
                uint8_t* x_q8 = const_cast<uint8_t*>(static_cast<const uint8_t*>(xa));
                const int64_t n_tok = g_q4_f16a_tokens;
                float* x_sc = reinterpret_cast<float*>(x_q8 + (size_t) n_tok * (size_t) GU_ROWS_K);
                if (g_q4_f16a_e8_kind != 3 || g_q4_f16a_e8_src != g_q4_f16a_x16 || g_q4_f16a_e8_dst != xa ||
                    g_q4_f16a_e8_tok != n_tok || g_q4_f16a_e8_stream != stream) {
                    const int64_t nblk64 = (n_tok * (int64_t) GU_ROWS_K) / 64;
                    if (nblk64 > 0) {
                        const unsigned qgrid = (unsigned) std::min<int64_t>((nblk64 + 31) / 32, (int64_t) d.sms * 16);
                        q4_x16_to_q8_64_kernel<<<qgrid, 256, 0, sf>>>(x16, x_q8, x_sc, nblk64);
                    }
                    g_q4_f16a_e8_src = g_q4_f16a_x16;
                    g_q4_f16a_e8_dst = xa;
                    g_q4_f16a_e8_tok = n_tok;
                    g_q4_f16a_e8_stream = stream;
                    g_q4_f16a_e8_kind = 3;
                }
                uint8_t* h_q8 = static_cast<uint8_t*>(ha);
                float* h_sc = reinterpret_cast<float*>(h_q8 + (size_t) n * (size_t) D_ROWS_K);
                switch (g.gu_type) {
                    case T_IQ3_XXS: native_iq_int8_2cta_kernel<T_IQ3_XXS, true><<<g_gu_2c, 256, q4_iq_int8_2cta_smem_bytes(T_IQ3_XXS), sf>>>(b, g, tbf, x_q8, x_sc, src, h_q8, h_sc, nullptr); break;
                    case T_IQ3_S:   native_iq_int8_2cta_kernel<T_IQ3_S,   true><<<g_gu_2c, 256, q4_iq_int8_2cta_smem_bytes(T_IQ3_S),   sf>>>(b, g, tbf, x_q8, x_sc, src, h_q8, h_sc, nullptr); break;
                    case T_IQ2_XXS: native_iq_int8_2cta_kernel<T_IQ2_XXS, true><<<g_gu_2c, 256, q4_iq_int8_2cta_smem_bytes(T_IQ2_XXS), sf>>>(b, g, tbf, x_q8, x_sc, src, h_q8, h_sc, nullptr); break;
                    case T_IQ2_XS:  native_iq_int8_2cta_kernel<T_IQ2_XS,  true><<<g_gu_2c, 256, q4_iq_int8_2cta_smem_bytes(T_IQ2_XS),  sf>>>(b, g, tbf, x_q8, x_sc, src, h_q8, h_sc, nullptr); break;
                    case T_IQ2_S:   native_iq_int8_2cta_kernel<T_IQ2_S,   true><<<g_gu_2c, 256, q4_iq_int8_2cta_smem_bytes(T_IQ2_S),   sf>>>(b, g, tbf, x_q8, x_sc, src, h_q8, h_sc, nullptr); break;
                    default:        native_iq_int8_2cta_kernel<T_IQ1_M,   true><<<g_gu_2c, 256, q4_iq_int8_2cta_smem_bytes(T_IQ1_M),   sf>>>(b, g, tbf, x_q8, x_sc, src, h_q8, h_sc, nullptr); break;
                }
                switch (g.d_type) {
                    case T_IQ3_XXS: native_iq_int8_2cta_kernel<T_IQ3_XXS, false><<<g_d_2c, 256, q4_iq_int8_2cta_smem_bytes(T_IQ3_XXS), sf>>>(b, g, tbf, h_q8, h_sc, src, nullptr, nullptr, dm); break;
                    case T_IQ3_S:   native_iq_int8_2cta_kernel<T_IQ3_S,   false><<<g_d_2c, 256, q4_iq_int8_2cta_smem_bytes(T_IQ3_S),   sf>>>(b, g, tbf, h_q8, h_sc, src, nullptr, nullptr, dm); break;
                    case T_IQ2_XXS: native_iq_int8_2cta_kernel<T_IQ2_XXS, false><<<g_d_2c, 256, q4_iq_int8_2cta_smem_bytes(T_IQ2_XXS), sf>>>(b, g, tbf, h_q8, h_sc, src, nullptr, nullptr, dm); break;
                    case T_IQ2_XS:  native_iq_int8_2cta_kernel<T_IQ2_XS,  false><<<g_d_2c, 256, q4_iq_int8_2cta_smem_bytes(T_IQ2_XS),  sf>>>(b, g, tbf, h_q8, h_sc, src, nullptr, nullptr, dm); break;
                    default:        native_iq_int8_2cta_kernel<T_IQ2_S,   false><<<g_d_2c, 256, q4_iq_int8_2cta_smem_bytes(T_IQ2_S),   sf>>>(b, g, tbf, h_q8, h_sc, src, nullptr, nullptr, dm); break;
                }
                ck(cudaGetLastError(), "experts_native (IQ_INT8_2CTA)");
                return;
            }
        }
        if ((ks_tok >= q4_iq3_i8tc_min_t()) && q4_iq3_i8tc_pair_active(g.gu_type, g.d_type, d)) {
            const size_t iq3_need_h = act_bytes(n, D_ROWS_K);
            const bool iq3_bufs_ok =
                !g_rot_on && g_q4_f16a_x16 != nullptr && xa != nullptr && xa != g_q4_f16a_x16 && ha != nullptr &&
                ((reinterpret_cast<uintptr_t>(g_q4_f16a_x16) | reinterpret_cast<uintptr_t>(xa) | reinterpret_cast<uintptr_t>(ha)) & 15u) == 0 &&
                g_q4_f16a_tokens > 0 && g_q4_f16a_h_bytes >= iq3_need_h;
            if (iq3_bufs_ok) {
                const cudaStream_t sf = (cudaStream_t) stream;
                const Tables tbf = tables(const_cast<void*>(scratch), n_expert);
                const bool preempt_np = q4_pf_moe_preempt_active();
                const int64_t tiles_tr = (n + 127) / 128 + (b.e1 - b.e0);
                const int occ_gu_i8 =
                    d.occ_iq3_i8tc_tr128_type[g.gu_type][1] > 0 ? d.occ_iq3_i8tc_tr128_type[g.gu_type][1] : d.occ_iq3_i8tc_tr128;
                const int occ_d_i8 =
                    d.occ_iq3_i8tc_tr128_type[g.d_type][0] > 0 ? d.occ_iq3_i8tc_tr128_type[g.d_type][0] : d.occ_iq3_i8tc_tr128;
                const int64_t work_gu_i8 = tiles_tr * (GU_ROWS_N / weight_rows(2));
                const int64_t work_d_i8 = tiles_tr * (D_ROWS_N / weight_rows(2));
                const unsigned g_gu_i8 = preempt_np
                    ? (unsigned) work_gu_i8
                    : (unsigned) std::min<int64_t>(work_gu_i8, (int64_t) d.sms * std::max(1, occ_gu_i8));
                const unsigned g_d_i8 = preempt_np
                    ? (unsigned) work_d_i8
                    : (unsigned) std::min<int64_t>(work_d_i8, (int64_t) d.sms * std::max(1, occ_d_i8));
                const uint16_t* x16 = static_cast<const uint16_t*>(g_q4_f16a_x16);
                uint8_t* x_q8 = const_cast<uint8_t*>(static_cast<const uint8_t*>(xa));
                const int64_t n_tok = g_q4_f16a_tokens;
                float* x_sc = reinterpret_cast<float*>(x_q8 + (size_t) n_tok * (size_t) GU_ROWS_K);
                if (g_q4_f16a_e8_kind != 3 || g_q4_f16a_e8_src != g_q4_f16a_x16 || g_q4_f16a_e8_dst != xa ||
                    g_q4_f16a_e8_tok != n_tok || g_q4_f16a_e8_stream != stream) {
                    const int64_t nblk64 = (n_tok * (int64_t) GU_ROWS_K) / 64;
                    if (nblk64 > 0) {
                        const unsigned qgrid = (unsigned) std::min<int64_t>((nblk64 + 31) / 32, (int64_t) d.sms * 16);
                        q4_x16_to_q8_64_kernel<<<qgrid, 256, 0, sf>>>(x16, x_q8, x_sc, nblk64);
                    }
                    g_q4_f16a_e8_src = g_q4_f16a_x16;
                    g_q4_f16a_e8_dst = xa;
                    g_q4_f16a_e8_tok = n_tok;
                    g_q4_f16a_e8_stream = stream;
                    g_q4_f16a_e8_kind = 3;
                }
                uint8_t* h_q8 = static_cast<uint8_t*>(ha);
                float* h_sc = reinterpret_cast<float*>(h_q8 + (size_t) n * (size_t) D_ROWS_K);
                if (g.gu_type == T_IQ3_XXS) {
                    native_iq3_i8tc_tr128_kernel<T_IQ3_XXS, true><<<g_gu_i8, 512, q4_iq3_i8tc_tr128_smem_bytes(T_IQ3_XXS), sf>>>(
                        b, g, tbf, x_q8, x_sc, src, h_q8, h_sc, nullptr);
                } else {
                    native_iq3_i8tc_tr128_kernel<T_IQ3_S, true><<<g_gu_i8, 512, q4_iq3_i8tc_tr128_smem_bytes(T_IQ3_S), sf>>>(
                        b, g, tbf, x_q8, x_sc, src, h_q8, h_sc, nullptr);
                }
                if (g.d_type == T_IQ3_XXS) {
                    native_iq3_i8tc_tr128_kernel<T_IQ3_XXS, false><<<g_d_i8, 512, q4_iq3_i8tc_tr128_smem_bytes(T_IQ3_XXS), sf>>>(
                        b, g, tbf, h_q8, h_sc, src, nullptr, nullptr, dm);
                } else {
                    native_iq3_i8tc_tr128_kernel<T_IQ3_S, false><<<g_d_i8, 512, q4_iq3_i8tc_tr128_smem_bytes(T_IQ3_S), sf>>>(
                        b, g, tbf, h_q8, h_sc, src, nullptr, nullptr, dm);
                }
                ck(cudaGetLastError(), "experts_native (IQ3_I8TC)");
                return;
            }
        }
        if (ks_t_active && q4_kscalar_fp8_pair_active(g.gu_type, g.d_type, d)) {
            const size_t kscalar_need_h = (size_t) n * (size_t) D_ROWS_K * sizeof(uint16_t);
            if (g_rot_on || g_q4_f16a_x16 == nullptr || g_q4_f16a_h_bytes < kscalar_need_h) {
                if (!ks_legacy_wide_ok) {
                    std::fprintf(stderr,
                                 "prefill fused experts (native, wide KSCALAR_FP8): types %d / %d require FP16 input/H scratch "
                                 "(rot=%d x16=%p h_bytes=%zu need=%zu)\n",
                                 g.gu_type, g.d_type, g_rot_on ? 1 : 0, g_q4_f16a_x16, g_q4_f16a_h_bytes, kscalar_need_h);
                    std::exit(1);
                }
            } else {
            const cudaStream_t sf = (cudaStream_t) stream;
            const Tables tbf = tables(const_cast<void*>(scratch), n_expert);
            const int64_t tilesf = (n + kTileRows - 1) / kTileRows + (b.e1 - b.e0);
            const char* async_v = std::getenv("STRATA_QWEN4_PF_MOE_ASYNC_PIPE");
            const bool async_allowed = (async_v == nullptr || async_v[0] == '\0' || async_v[0] == '1');
            const bool use_async =
                async_allowed &&
                (ks_tok >= std::min<int64_t>(256, q4_pf_moe_kscalar_min_t())) &&
                d.occ_kscalar_fp8_async > 0 &&
                xa != nullptr && xa != g_q4_f16a_x16 && ha != nullptr &&
                ((reinterpret_cast<uintptr_t>(g_q4_f16a_x16) | reinterpret_cast<uintptr_t>(xa) | reinterpret_cast<uintptr_t>(ha)) & 15u) == 0 &&
                g_q4_f16a_tokens > 0;
            const int occ_gu_f = use_async
                ? (d.occ_f16a_i8tc_async_type[g.gu_type][1] > 0 ? d.occ_f16a_i8tc_async_type[g.gu_type][1] : d.occ_kscalar_fp8_async)
                : (d.occ_f16a_i8tc_type[g.gu_type][1] > 0 ? d.occ_f16a_i8tc_type[g.gu_type][1] : d.occ_kscalar_fp8_sync);
            const bool use_dm16_ks =
                use_async && g_dm16_want && ((reinterpret_cast<uintptr_t>(dm) & 7u) == 0) &&
                g.d_type >= 0 && g.d_type < 64 && d.occ_f16a_i8tc_async_dm16_type[g.d_type] > 0;
            const int occ_d_f = use_dm16_ks
                ? d.occ_f16a_i8tc_async_dm16_type[g.d_type]
                : (use_async
                    ? (d.occ_f16a_i8tc_async_type[g.d_type][0] > 0 ? d.occ_f16a_i8tc_async_type[g.d_type][0] : d.occ_kscalar_fp8_async)
                    : (d.occ_f16a_i8tc_type[g.d_type][0] > 0 ? d.occ_f16a_i8tc_type[g.d_type][0] : d.occ_kscalar_fp8_sync));
            const bool preempt_np_fp8 = q4_pf_moe_preempt_active();
            const int64_t tiles_fp8 = use_async ? ((n + 127) / 128 + (b.e1 - b.e0)) : tilesf;
            const int64_t work_gu_fp8 = tiles_fp8 * (GU_ROWS_N / weight_rows(2));
            const int64_t work_d_fp8 = tiles_fp8 * (D_ROWS_N / weight_rows(2));
            const unsigned g_gu_f = preempt_np_fp8
                ? (unsigned) work_gu_fp8
                : (unsigned) std::min<int64_t>(work_gu_fp8, (int64_t) d.sms * std::max(1, occ_gu_f));
            const unsigned g_d_f = preempt_np_fp8
                ? (unsigned) work_d_fp8
                : (unsigned) std::min<int64_t>(work_d_fp8, (int64_t) d.sms * std::max(1, occ_d_f));
            const uint16_t* x16 = static_cast<const uint16_t*>(g_q4_f16a_x16);
            const uint16_t* gu_act = x16;
            if (use_async) {
                uint8_t* x_e8 = const_cast<uint8_t*>(static_cast<const uint8_t*>(xa));
                const int64_t n_tok = g_q4_f16a_tokens;
                if (g_q4_f16a_e8_kind != 1 || g_q4_f16a_e8_src != g_q4_f16a_x16 || g_q4_f16a_e8_dst != xa ||
                    g_q4_f16a_e8_tok < n_tok || g_q4_f16a_e8_stream != stream) {
                    const int64_t n_vec16 = (n_tok * (int64_t) GU_ROWS_K) / 16;
                    if (n_vec16 > 0) {
                        const unsigned qgrid = (unsigned) std::min<int64_t>((n_vec16 + 255) / 256, (int64_t) d.sms * 16);
                        q4_x16_to_e4m3_kernel<<<qgrid, 256, 0, sf>>>(x16, x_e8, n_vec16);
                    }
                    g_q4_f16a_e8_src = g_q4_f16a_x16;
                    g_q4_f16a_e8_dst = xa;
                    g_q4_f16a_e8_tok = n_tok;
                    g_q4_f16a_e8_stream = stream;
                    g_q4_f16a_e8_kind = 1;
                }
                gu_act = reinterpret_cast<const uint16_t*>(x_e8);
            }
            uint16_t* h16 = static_cast<uint16_t*>(ha);
            auto launch_ks = [&](auto tag_wt, auto tag_gu, unsigned grid_k, const uint16_t* act_k, uint16_t* out_k, float* dm_k) {
                constexpr int WT = decltype(tag_wt)::value;
                constexpr bool GU = decltype(tag_gu)::value;
                if (use_async) {
                    if constexpr (!GU) {
                        if (use_dm16_ks) {
                            native_f16a_i8tc_async_dm16_kernel<WT><<<grid_k, 256, q4_f16a_i8tc_async_smem_bytes(WT), sf>>>(
                                b, g, tbf, reinterpret_cast<const uint8_t*>(act_k), src, out_k, dm_k);
                            return;
                        }
                    }
                    native_f16a_i8tc_async_kernel<WT, GU><<<grid_k, 256, q4_f16a_i8tc_async_smem_bytes(WT), sf>>>(
                        b, g, tbf, reinterpret_cast<const uint8_t*>(act_k), src, out_k, dm_k);
                } else {
                    native_f16a_i8tc_kernel<WT, GU><<<grid_k, 256, q4_f16a_i8tc_smem_bytes(WT), sf>>>(
                        b, g, tbf, act_k, src, out_k, dm_k);
                }
            };
            switch (g.gu_type) {
                case T_Q2_K: launch_ks(std::integral_constant<int, T_Q2_K>{}, std::true_type{}, g_gu_f, gu_act, h16, nullptr); break;
                case T_Q3_K: launch_ks(std::integral_constant<int, T_Q3_K>{}, std::true_type{}, g_gu_f, gu_act, h16, nullptr); break;
                case T_Q2_0: launch_ks(std::integral_constant<int, T_Q2_0>{}, std::true_type{}, g_gu_f, gu_act, h16, nullptr); break;
                case T_Q4_K: launch_ks(std::integral_constant<int, T_Q4_K>{}, std::true_type{}, g_gu_f, gu_act, h16, nullptr); break;
                default:     launch_ks(std::integral_constant<int, T_Q5_K>{}, std::true_type{}, g_gu_f, gu_act, h16, nullptr); break;
            }
            if (n > 0) {
                const unsigned qgrid = (unsigned) std::min<int64_t>(n, (int64_t) d.sms * 16);
                q4_h16_inplace_e4m3_kernel<<<qgrid, 128, 0, sf>>>(reinterpret_cast<uint8_t*>(h16), tbf.off, b.e0, b.e1);
            }
            switch (g.d_type) {
                case T_Q2_K: launch_ks(std::integral_constant<int, T_Q2_K>{}, std::false_type{}, g_d_f, h16, nullptr, dm); break;
                case T_Q3_K: launch_ks(std::integral_constant<int, T_Q3_K>{}, std::false_type{}, g_d_f, h16, nullptr, dm); break;
                case T_Q2_0: launch_ks(std::integral_constant<int, T_Q2_0>{}, std::false_type{}, g_d_f, h16, nullptr, dm); break;
                case T_Q4_K: launch_ks(std::integral_constant<int, T_Q4_K>{}, std::false_type{}, g_d_f, h16, nullptr, dm); break;
                default:     launch_ks(std::integral_constant<int, T_Q5_K>{}, std::false_type{}, g_d_f, h16, nullptr, dm); break;
            }
            g_dm16_used = use_dm16_ks;
            ck(cudaGetLastError(), "experts_native (KSCALAR_FP8)");
            return;
            }
        }
        if (((ks_tok >= q4_e4m3_fp16acc_min_t()) ||
             ((g.gu_type == T_IQ1_M || g.d_type == T_IQ1_M) &&
              !q4_iq1m_fused_pair_active(g.gu_type, g.d_type, d) &&
              !q4_iq_int8_2cta_pair_active(g.gu_type, g.d_type, d))) &&
            q4_e4m3_fp16acc_pair_active(g.gu_type, g.d_type, d)) {
            const size_t fp16acc_need_h = (size_t) n * (size_t) D_ROWS_K * sizeof(uint16_t);
            const bool fp16acc_bufs_ok =
                !g_rot_on && g_q4_f16a_x16 != nullptr && xa != nullptr && xa != g_q4_f16a_x16 && ha != nullptr &&
                ((reinterpret_cast<uintptr_t>(g_q4_f16a_x16) | reinterpret_cast<uintptr_t>(xa) | reinterpret_cast<uintptr_t>(ha)) & 15u) == 0 &&
                g_q4_f16a_tokens > 0 && g_q4_f16a_h_bytes >= fp16acc_need_h;
            if (!fp16acc_bufs_ok && (g.gu_type == T_IQ1_M || g.d_type == T_IQ1_M) &&
                !q4_iq1m_fused_pair_active(g.gu_type, g.d_type, d)) {
                std::fprintf(stderr,
                             "prefill fused experts (native, wide E4M3_FP16ACC): types %d / %d require aligned FP16/xa/H scratch "
                             "(rot=%d x16=%p xa=%p ha=%p tok=%lld h_bytes=%zu need=%zu)\n",
                             g.gu_type, g.d_type, g_rot_on ? 1 : 0, g_q4_f16a_x16, xa, ha,
                             (long long) g_q4_f16a_tokens, g_q4_f16a_h_bytes, fp16acc_need_h);
                std::exit(1);
            }
            if (fp16acc_bufs_ok) {
                const cudaStream_t sf = (cudaStream_t) stream;
                const Tables tbf = tables(const_cast<void*>(scratch), n_expert);
                const bool preempt_np = q4_pf_moe_preempt_active();
                const int64_t tiles_tr = (n + 127) / 128 + (b.e1 - b.e0);
                const int occ_gu = d.occ_f16a_e4m3_fp16acc_type[g.gu_type][1] > 0 ? d.occ_f16a_e4m3_fp16acc_type[g.gu_type][1] : d.occ_f16a_e4m3_fp16acc;
                const int occ_d  = d.occ_f16a_e4m3_fp16acc_type[g.d_type][0]  > 0 ? d.occ_f16a_e4m3_fp16acc_type[g.d_type][0]  : d.occ_f16a_e4m3_fp16acc;
                const int64_t wr_gu = (g.gu_type == T_IQ1_M) ? 64 : 128;
                const int64_t wr_d  = (g.d_type  == T_IQ1_M) ? 64 : 128;
                const int64_t work_gu = tiles_tr * (GU_ROWS_N / wr_gu);
                const int64_t work_d  = tiles_tr * (D_ROWS_N  / wr_d);
                const unsigned g_gu = preempt_np
                    ? (unsigned) work_gu
                    : (unsigned) std::min<int64_t>(work_gu, (int64_t) d.sms * std::max(1, occ_gu));
                const unsigned g_d = preempt_np
                    ? (unsigned) work_d
                    : (unsigned) std::min<int64_t>(work_d, (int64_t) d.sms * std::max(1, occ_d));
                const uint16_t* x16 = static_cast<const uint16_t*>(g_q4_f16a_x16);
                uint8_t* x_e8 = const_cast<uint8_t*>(static_cast<const uint8_t*>(xa));
                const int64_t n_tok = g_q4_f16a_tokens;
                if (g_q4_f16a_e8_kind != 1 || g_q4_f16a_e8_src != g_q4_f16a_x16 || g_q4_f16a_e8_dst != xa ||
                    g_q4_f16a_e8_tok < n_tok || g_q4_f16a_e8_stream != stream) {
                    const int64_t n_vec16 = (n_tok * (int64_t) GU_ROWS_K) / 16;
                    if (n_vec16 > 0) {
                        const unsigned qgrid = (unsigned) std::min<int64_t>((n_vec16 + 255) / 256, (int64_t) d.sms * 16);
                        q4_x16_to_e4m3_kernel<<<qgrid, 256, 0, sf>>>(x16, x_e8, n_vec16);
                    }
                    g_q4_f16a_e8_src = g_q4_f16a_x16;
                    g_q4_f16a_e8_dst = xa;
                    g_q4_f16a_e8_tok = n_tok;
                    g_q4_f16a_e8_stream = stream;
                    g_q4_f16a_e8_kind = 1;
                }
                uint16_t* h16 = static_cast<uint16_t*>(ha);
                switch (g.gu_type) {
                    case T_IQ3_XXS: native_f16a_e4m3_fp16acc_async_kernel<T_IQ3_XXS, true><<<g_gu, 256, q4_f16a_e4m3_fp16acc_smem_bytes(T_IQ3_XXS), sf>>>(b, g, tbf, x_e8, src, h16, nullptr); break;
                    case T_IQ3_S:   native_f16a_e4m3_fp16acc_async_kernel<T_IQ3_S,   true><<<g_gu, 256, q4_f16a_e4m3_fp16acc_smem_bytes(T_IQ3_S),   sf>>>(b, g, tbf, x_e8, src, h16, nullptr); break;
                    case T_IQ2_S:   native_f16a_e4m3_fp16acc_async_kernel<T_IQ2_S,   true><<<g_gu, 256, q4_f16a_e4m3_fp16acc_smem_bytes(T_IQ2_S),   sf>>>(b, g, tbf, x_e8, src, h16, nullptr); break;
                    case T_IQ2_XS:  native_f16a_e4m3_fp16acc_async_kernel<T_IQ2_XS,  true><<<g_gu, 256, q4_f16a_e4m3_fp16acc_smem_bytes(T_IQ2_XS),  sf>>>(b, g, tbf, x_e8, src, h16, nullptr); break;
                    case T_IQ2_XXS: native_f16a_e4m3_fp16acc_async_kernel<T_IQ2_XXS, true><<<g_gu, 256, q4_f16a_e4m3_fp16acc_smem_bytes(T_IQ2_XXS), sf>>>(b, g, tbf, x_e8, src, h16, nullptr); break;
                    default:        native_f16a_e4m3_fp16acc_async_kernel<T_IQ1_M,   true><<<g_gu, 256, q4_f16a_e4m3_fp16acc_smem_bytes(T_IQ1_M),   sf>>>(b, g, tbf, x_e8, src, h16, nullptr); break;
                }
                if (n > 0) {
                    const unsigned qgrid = (unsigned) std::min<int64_t>(n, (int64_t) d.sms * 16);
                    q4_h16_inplace_e4m3_fp16acc_kernel<<<qgrid, 128, 0, sf>>>(reinterpret_cast<uint8_t*>(h16), tbf.off, b.e0, b.e1);
                }
                switch (g.d_type) {
                    case T_IQ3_XXS: native_f16a_e4m3_fp16acc_async_kernel<T_IQ3_XXS, false><<<g_d, 256, q4_f16a_e4m3_fp16acc_smem_bytes(T_IQ3_XXS), sf>>>(b, g, tbf, reinterpret_cast<const uint8_t*>(h16), src, nullptr, dm); break;
                    case T_IQ3_S:   native_f16a_e4m3_fp16acc_async_kernel<T_IQ3_S,   false><<<g_d, 256, q4_f16a_e4m3_fp16acc_smem_bytes(T_IQ3_S),   sf>>>(b, g, tbf, reinterpret_cast<const uint8_t*>(h16), src, nullptr, dm); break;
                    case T_IQ2_S:   native_f16a_e4m3_fp16acc_async_kernel<T_IQ2_S,   false><<<g_d, 256, q4_f16a_e4m3_fp16acc_smem_bytes(T_IQ2_S),   sf>>>(b, g, tbf, reinterpret_cast<const uint8_t*>(h16), src, nullptr, dm); break;
                    case T_IQ2_XS:  native_f16a_e4m3_fp16acc_async_kernel<T_IQ2_XS,  false><<<g_d, 256, q4_f16a_e4m3_fp16acc_smem_bytes(T_IQ2_XS),  sf>>>(b, g, tbf, reinterpret_cast<const uint8_t*>(h16), src, nullptr, dm); break;
                    case T_IQ2_XXS: native_f16a_e4m3_fp16acc_async_kernel<T_IQ2_XXS, false><<<g_d, 256, q4_f16a_e4m3_fp16acc_smem_bytes(T_IQ2_XXS), sf>>>(b, g, tbf, reinterpret_cast<const uint8_t*>(h16), src, nullptr, dm); break;
                    default:        native_f16a_e4m3_fp16acc_async_kernel<T_IQ1_M,   false><<<g_d, 256, q4_f16a_e4m3_fp16acc_smem_bytes(T_IQ1_M),   sf>>>(b, g, tbf, reinterpret_cast<const uint8_t*>(h16), src, nullptr, dm); break;
                }
                ck(cudaGetLastError(), "experts_native (E4M3_FP16ACC)");
                return;
            }
        }
        if (q4_iq1m_fused_pair_active(g.gu_type, g.d_type, d)) {
            const size_t iq1m_need_h = (size_t) n * (size_t) D_ROWS_K * sizeof(uint16_t);
            const bool iq1m_bufs_ok =
                !g_rot_on && g_q4_f16a_x16 != nullptr && xa != nullptr && xa != g_q4_f16a_x16 && ha != nullptr &&
                ((reinterpret_cast<uintptr_t>(g_q4_f16a_x16) | reinterpret_cast<uintptr_t>(xa) | reinterpret_cast<uintptr_t>(ha)) & 15u) == 0 &&
                g_q4_f16a_tokens > 0 && g_q4_f16a_h_bytes >= iq1m_need_h;
            if (!iq1m_bufs_ok) {
                std::fprintf(stderr,
                             "prefill fused experts (native, IQ1_M): types %d / %d require aligned FP16/xa/H scratch "
                             "(rot=%d x16=%p xa=%p ha=%p tok=%lld h_bytes=%zu need=%zu)\n",
                             g.gu_type, g.d_type, g_rot_on ? 1 : 0, g_q4_f16a_x16, xa, ha,
                             (long long) g_q4_f16a_tokens, g_q4_f16a_h_bytes, iq1m_need_h);
                std::exit(1);
            }
            const cudaStream_t sf = (cudaStream_t) stream;
            const Tables tbf = tables(const_cast<void*>(scratch), n_expert);
            const bool preempt_np_iq1m = q4_pf_moe_preempt_active();
            const int64_t tiles_iq1m = (n + 127) / 128 + (b.e1 - b.e0);
            const bool use_dm16_iq1m =
                g_dm16_want && ((reinterpret_cast<uintptr_t>(dm) & 7u) == 0) &&
                g.d_type >= 0 && g.d_type < 64 && d.occ_f16a_i8tc_async_dm16_type[g.d_type] > 0;
            const int occ_gu_iq1m = d.occ_f16a_i8tc_async_type[T_IQ1_M][1] > 0 ? d.occ_f16a_i8tc_async_type[T_IQ1_M][1] : d.occ_f16a_iq1m_async;
            const int occ_d_iq1m = use_dm16_iq1m
                ? d.occ_f16a_i8tc_async_dm16_type[g.d_type]
                : (d.occ_f16a_i8tc_async_type[g.d_type][0] > 0 ? d.occ_f16a_i8tc_async_type[g.d_type][0] : d.occ_f16a_iq1m_async);
            const int64_t work_gu_iq1m = tiles_iq1m * (GU_ROWS_N / weight_rows(2));
            const int64_t work_d_iq1m = tiles_iq1m * (D_ROWS_N / weight_rows(2));
            const unsigned g_gu_iq1m = preempt_np_iq1m
                ? (unsigned) work_gu_iq1m
                : (unsigned) std::min<int64_t>(work_gu_iq1m, (int64_t) d.sms * std::max(1, occ_gu_iq1m));
            const unsigned g_d_iq1m = preempt_np_iq1m
                ? (unsigned) work_d_iq1m
                : (unsigned) std::min<int64_t>(work_d_iq1m, (int64_t) d.sms * std::max(1, occ_d_iq1m));
            const uint16_t* x16 = static_cast<const uint16_t*>(g_q4_f16a_x16);
            uint8_t* x_e8 = const_cast<uint8_t*>(static_cast<const uint8_t*>(xa));
            const int64_t n_tok = g_q4_f16a_tokens;
            if (g_q4_f16a_e8_kind != 1 || g_q4_f16a_e8_src != g_q4_f16a_x16 || g_q4_f16a_e8_dst != xa ||
                g_q4_f16a_e8_tok < n_tok || g_q4_f16a_e8_stream != stream) {
                const int64_t n_vec16 = (n_tok * (int64_t) GU_ROWS_K) / 16;
                if (n_vec16 > 0) {
                    const unsigned qgrid = (unsigned) std::min<int64_t>((n_vec16 + 255) / 256, (int64_t) d.sms * 16);
                    q4_x16_to_e4m3_kernel<<<qgrid, 256, 0, sf>>>(x16, x_e8, n_vec16);
                }
                g_q4_f16a_e8_src = g_q4_f16a_x16;
                g_q4_f16a_e8_dst = xa;
                g_q4_f16a_e8_tok = n_tok;
                g_q4_f16a_e8_stream = stream;
                g_q4_f16a_e8_kind = 1;
            }
            uint16_t* h16 = static_cast<uint16_t*>(ha);
            native_f16a_i8tc_async_kernel<T_IQ1_M, true><<<g_gu_iq1m, 256, q4_f16a_i8tc_async_smem_bytes(T_IQ1_M), sf>>>(
                b, g, tbf, x_e8, src, h16, nullptr);
            if (n > 0) {
                const unsigned qgrid = (unsigned) std::min<int64_t>(n, (int64_t) d.sms * 16);
                q4_h16_inplace_e4m3_kernel<<<qgrid, 128, 0, sf>>>(reinterpret_cast<uint8_t*>(h16), tbf.off, b.e0, b.e1);
            }
            if (use_dm16_iq1m) {
                switch (g.d_type) {
                    case T_IQ2_XXS: native_f16a_i8tc_async_dm16_kernel<T_IQ2_XXS><<<g_d_iq1m, 256, q4_f16a_i8tc_async_smem_bytes(T_IQ2_XXS), sf>>>(b, g, tbf, reinterpret_cast<const uint8_t*>(h16), src, nullptr, dm); break;
                    case T_IQ2_XS:  native_f16a_i8tc_async_dm16_kernel<T_IQ2_XS> <<<g_d_iq1m, 256, q4_f16a_i8tc_async_smem_bytes(T_IQ2_XS),  sf>>>(b, g, tbf, reinterpret_cast<const uint8_t*>(h16), src, nullptr, dm); break;
                    case T_IQ2_S:   native_f16a_i8tc_async_dm16_kernel<T_IQ2_S>  <<<g_d_iq1m, 256, q4_f16a_i8tc_async_smem_bytes(T_IQ2_S),   sf>>>(b, g, tbf, reinterpret_cast<const uint8_t*>(h16), src, nullptr, dm); break;
                    case T_IQ3_XXS: native_f16a_i8tc_async_dm16_kernel<T_IQ3_XXS><<<g_d_iq1m, 256, q4_f16a_i8tc_async_smem_bytes(T_IQ3_XXS), sf>>>(b, g, tbf, reinterpret_cast<const uint8_t*>(h16), src, nullptr, dm); break;
                    default:        native_f16a_i8tc_async_dm16_kernel<T_IQ3_S>  <<<g_d_iq1m, 256, q4_f16a_i8tc_async_smem_bytes(T_IQ3_S),   sf>>>(b, g, tbf, reinterpret_cast<const uint8_t*>(h16), src, nullptr, dm); break;
                }
                g_dm16_used = true;
            } else {
                switch (g.d_type) {
                    case T_IQ2_XXS: native_f16a_i8tc_async_kernel<T_IQ2_XXS, false><<<g_d_iq1m, 256, q4_f16a_i8tc_async_smem_bytes(T_IQ2_XXS), sf>>>(b, g, tbf, reinterpret_cast<const uint8_t*>(h16), src, nullptr, dm); break;
                    case T_IQ2_XS:  native_f16a_i8tc_async_kernel<T_IQ2_XS,  false><<<g_d_iq1m, 256, q4_f16a_i8tc_async_smem_bytes(T_IQ2_XS),  sf>>>(b, g, tbf, reinterpret_cast<const uint8_t*>(h16), src, nullptr, dm); break;
                    case T_IQ2_S:   native_f16a_i8tc_async_kernel<T_IQ2_S,   false><<<g_d_iq1m, 256, q4_f16a_i8tc_async_smem_bytes(T_IQ2_S),   sf>>>(b, g, tbf, reinterpret_cast<const uint8_t*>(h16), src, nullptr, dm); break;
                    case T_IQ3_XXS: native_f16a_i8tc_async_kernel<T_IQ3_XXS, false><<<g_d_iq1m, 256, q4_f16a_i8tc_async_smem_bytes(T_IQ3_XXS), sf>>>(b, g, tbf, reinterpret_cast<const uint8_t*>(h16), src, nullptr, dm); break;
                    default:        native_f16a_i8tc_async_kernel<T_IQ3_S,   false><<<g_d_iq1m, 256, q4_f16a_i8tc_async_smem_bytes(T_IQ3_S),   sf>>>(b, g, tbf, reinterpret_cast<const uint8_t*>(h16), src, nullptr, dm); break;
                }
            }
            ck(cudaGetLastError(), "experts_native (IQ1_M)");
            return;
        }
    }
#endif
#if !defined(__HIPCC__)
    // (no Q5_0 / K-quant / Q5_1 form of the NT = 256 kernels: native_supported keeps those layers off this path)
#ifdef STRATA_Q4_OPT
    const bool q50 = g.d_type == T_Q5_0 || g.gu_type == T_Q4_K || g.gu_type == T_Q5_K || g.d_type == T_Q5_1 || g.d_type == T_Q8_0 ||
                     is_tq(g.gu_type) || is_tq(g.d_type) || g.gu_type == T_NVFP4 ||
                     g.gu_type == T_IQ1_M || g.gu_type == T_Q2_K || g.gu_type == T_Q3_K || g.gu_type == T_Q6_K ||
                     g.d_type == T_Q2_K || g.d_type == T_Q3_K || g.d_type == T_Q4_K || g.d_type == T_Q5_K || g.d_type == T_Q6_K;
#else
    const bool q50 = g.d_type == T_Q5_0 || g.gu_type == T_Q4_K || g.gu_type == T_Q5_K || g.d_type == T_Q5_1 || g.d_type == T_Q8_0 ||
                     is_tq(g.gu_type) || is_tq(g.d_type) || g.gu_type == T_NVFP4;
#endif
#else
    constexpr bool q50 = false;
#endif
    if ((d.occ_nt <= 0 && !d.ws) || !gu_covered(g.gu_type) || !d_covered_on(g.d_type, d) || q50) {
        std::fprintf(stderr, "prefill fused experts (native, NT = 256): types %d / %d are not covered here\n", g.gu_type,
                     g.d_type);
        std::exit(1);
    }
#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__)
    g_dm16_used = false;
    const bool q4_iq_moe = q4_pf_moe_grouped() || q4_decode_moe_fused_iq();
    if constexpr (kKqDownGeo) {
        const int64_t k_used = strata::core::kCompiledGeometry.n_expert_used;
        const int dec_mode = q4_decode_moe_fused_iq_mode();
        const bool smallm_on = (dec_mode == 1 && n < (int64_t) 128 * k_used && d.occ_f16a_smallm > 0) ||
                               (dec_mode == 2 && n <= (int64_t) 160 * k_used && d.occ_f16a_smallm > 0);
        const bool f16a_ok =
            q4_iq_moe && (d.occ_f16a > 0 || smallm_on) && !d.ws &&
            iq_down_format(g.gu_type) && iq_down_format(g.d_type) &&
            g_q4_f16a_x16 != nullptr &&
            g_q4_f16a_h_bytes >= (size_t) n * (size_t) D_ROWS_K * sizeof(uint16_t);
        if (q4_decode_moe_fused_iq() && !f16a_ok && iq_down_format(g.gu_type) && iq_down_format(g.d_type)) {
            static std::atomic<int> fb_wide_logged{0};
            if (fb_wide_logged.fetch_add(1, std::memory_order_relaxed) < 4) {
                int dev_id = -1;
                (void) cudaGetDevice(&dev_id);
                std::fprintf(stderr,
                             "[QWEN4-MOE-F16A-FALLBACK] wide dev=%d n=%lld gu=%d d=%d x16=%p h_bytes=%zu need=%zu ws=%d occ=%d/%d/%d\n",
                             dev_id, (long long) n, g.gu_type, g.d_type, g_q4_f16a_x16, g_q4_f16a_h_bytes,
                             (size_t) n * (size_t) D_ROWS_K * sizeof(uint16_t), (int) d.ws,
                             d.occ_f16a, d.occ_f16a_smallm, d.occ_f16a_exact);
            }
        }
        if (f16a_ok) {
            const cudaStream_t sf = (cudaStream_t) stream;
            const Tables tbf = tables(const_cast<void*>(scratch), n_expert);
            const int64_t tilesf = (n + kTileRows - 1) / kTileRows + (b.e1 - b.e0);
            const bool large_t = n >= (int64_t) 256 * k_used;
            const bool dec_m1_only = (n <= 1) || ((b.e1 - b.e0) >= k_used && n <= k_used);
            const int fast_env = large_t ? q4_pf_f16a_fast() : 0;
            int f16a_mode = 0;
            if (smallm_on) {
                if (dec_mode == 1) {
                    f16a_mode = dec_m1_only ? 6 : (d.occ_f16a_exact > 0 ? 5 : 4);
                } else {
                    f16a_mode = 4;
                }
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
            } else if (fast_env == 2 && !g_rot_on && q4_pf_moe_async_pipe() && d.occ_f16a_i8tc_async > 0 &&
                       xa != nullptr && xa != g_q4_f16a_x16 && ha != nullptr &&
                       ((reinterpret_cast<uintptr_t>(g_q4_f16a_x16) | reinterpret_cast<uintptr_t>(xa) | reinterpret_cast<uintptr_t>(ha)) & 15u) == 0 &&
                       g_q4_f16a_tokens > 0) {
                f16a_mode = 7;
#endif
            } else if (fast_env == 2 && d.occ_f16a_i8tc > 0) {
                f16a_mode = 3;
            } else if (fast_env == 1 && d.occ_f16a_fast > 0) {
                f16a_mode = 2;
            } else if (large_t && q4_pf_f16a_opt() && d.occ_f16a_opt > 0) {
                f16a_mode = 1;
            }
            auto pick_occ = [&](int wt, int gu_idx, int mode_sel) -> int {
                if (wt >= 0 && wt < 64) {
                    if ((mode_sel == 4 || mode_sel == 6) && d.occ_f16a_smallm_type[wt][gu_idx] > 0) return d.occ_f16a_smallm_type[wt][gu_idx];
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
                    if (mode_sel == 7 && d.occ_f16a_i8tc_async_type[wt][gu_idx] > 0) return d.occ_f16a_i8tc_async_type[wt][gu_idx];
#endif
                    if (mode_sel == 3 && d.occ_f16a_i8tc_type[wt][gu_idx] > 0) return d.occ_f16a_i8tc_type[wt][gu_idx];
                    if (mode_sel == 2 && d.occ_f16a_fast_type[wt][gu_idx] > 0) return d.occ_f16a_fast_type[wt][gu_idx];
                    if (mode_sel == 1 && d.occ_f16a_opt_type[wt][gu_idx] > 0) return d.occ_f16a_opt_type[wt][gu_idx];
                }
                if (mode_sel == 5) return d.occ_f16a_exact;
                return (mode_sel == 4 || mode_sel == 6) ? d.occ_f16a_smallm : d.occ_f16a;
            };
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
            const bool use_dm16_f16a =
                (f16a_mode == 7) && g_dm16_want && ((reinterpret_cast<uintptr_t>(dm) & 7u) == 0) &&
                g.d_type >= 0 && g.d_type < 64 && d.occ_f16a_i8tc_async_dm16_type[g.d_type] > 0;
#else
            constexpr bool use_dm16_f16a = false;
#endif
            const int occ_gu_f = pick_occ(g.gu_type, 1, f16a_mode);
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
            const int occ_d_f = use_dm16_f16a ? d.occ_f16a_i8tc_async_dm16_type[g.d_type] : pick_occ(g.d_type, 0, f16a_mode);
#else
            const int occ_d_f = pick_occ(g.d_type, 0, f16a_mode);
#endif
            const int64_t nfb_gu = (f16a_mode == 4 || f16a_mode == 6) ? (D_ROWS_K / 16) : (GU_ROWS_N / weight_rows(2));
            const int64_t nfb_d = (f16a_mode == 4 || f16a_mode == 6) ? (D_ROWS_N / 32) : (D_ROWS_N / weight_rows(2));
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
            const bool preempt_np_f16a = q4_pf_moe_preempt_active();
#else
            constexpr bool preempt_np_f16a = false;
#endif
            const int64_t tiles_f16a_grid = (f16a_mode == 7) ? ((n + 127) / 128 + (b.e1 - b.e0)) : tilesf;
            const unsigned g_gu_f = preempt_np_f16a
                ? (unsigned) (tiles_f16a_grid * nfb_gu)
                : (unsigned) std::min<int64_t>(tiles_f16a_grid * nfb_gu, (int64_t) d.sms * occ_gu_f);
            const unsigned g_d_f = preempt_np_f16a
                ? (unsigned) (tiles_f16a_grid * nfb_d)
                : (unsigned) std::min<int64_t>(tiles_f16a_grid * nfb_d, (int64_t) d.sms * occ_d_f);
            const unsigned g_gu_sm = f16a_mode == 5
                ? (unsigned) std::min<int64_t>(tilesf * (D_ROWS_K / 16), (int64_t) d.sms * pick_occ(g.gu_type, 1, 4))
                : 0u;
            const unsigned g_d_sm = f16a_mode == 5
                ? (unsigned) std::min<int64_t>(tilesf * (D_ROWS_N / 32), (int64_t) d.sms * pick_occ(g.d_type, 0, 4))
                : 0u;
            const uint16_t* x16 = static_cast<const uint16_t*>(g_q4_f16a_x16);
            const uint16_t* gu_act = x16;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL)
            if (f16a_mode == 7) {
                uint8_t* x_e8 = const_cast<uint8_t*>(static_cast<const uint8_t*>(xa));
                const int64_t n_tok = g_q4_f16a_tokens;
                if (g_q4_f16a_e8_kind != 1 || g_q4_f16a_e8_src != g_q4_f16a_x16 || g_q4_f16a_e8_dst != xa ||
                    g_q4_f16a_e8_tok < n_tok || g_q4_f16a_e8_stream != stream) {
                    const int64_t n_vec16 = (n_tok * (int64_t) GU_ROWS_K) / 16;
                    if (n_vec16 > 0) {
                        const unsigned qgrid = (unsigned) std::min<int64_t>((n_vec16 + 255) / 256, (int64_t) d.sms * 16);
                        q4_x16_to_e4m3_kernel<<<qgrid, 256, 0, sf>>>(x16, x_e8, n_vec16);
                    }
                    g_q4_f16a_e8_src = g_q4_f16a_x16;
                    g_q4_f16a_e8_dst = xa;
                    g_q4_f16a_e8_tok = n_tok;
                    g_q4_f16a_e8_stream = stream;
                    g_q4_f16a_e8_kind = 1;
                }
                gu_act = reinterpret_cast<const uint16_t*>(x_e8);
            }
#endif
            uint16_t* h16 = static_cast<uint16_t*>(ha);
            switch (g.gu_type) {
                case T_IQ2_XXS: launch_f16a<T_IQ2_XXS, true>(g_gu_f, b, g, tbf, gu_act, src, h16, nullptr, sf, f16a_mode, g_gu_sm); break;
                case T_IQ2_XS:  launch_f16a<T_IQ2_XS,  true>(g_gu_f, b, g, tbf, gu_act, src, h16, nullptr, sf, f16a_mode, g_gu_sm); break;
                case T_IQ2_S:   launch_f16a<T_IQ2_S,   true>(g_gu_f, b, g, tbf, gu_act, src, h16, nullptr, sf, f16a_mode, g_gu_sm); break;
                case T_IQ3_XXS: launch_f16a<T_IQ3_XXS, true>(g_gu_f, b, g, tbf, gu_act, src, h16, nullptr, sf, f16a_mode, g_gu_sm); break;
                default:        launch_f16a<T_IQ3_S,   true>(g_gu_f, b, g, tbf, gu_act, src, h16, nullptr, sf, f16a_mode, g_gu_sm); break;
            }
            if ((f16a_mode == 3 || f16a_mode == 7) && n > 0) {
                const unsigned qgrid = (unsigned) std::min<int64_t>(n, (int64_t) d.sms * 16);
                q4_h16_inplace_e4m3_kernel<<<qgrid, 128, 0, sf>>>(reinterpret_cast<uint8_t*>(h16), tbf.off, b.e0, b.e1);
            }
            switch (g.d_type) {
                case T_IQ2_XXS: launch_f16a<T_IQ2_XXS, false>(g_d_f, b, g, tbf, h16, src, nullptr, dm, sf, f16a_mode, g_d_sm, use_dm16_f16a); break;
                case T_IQ2_XS:  launch_f16a<T_IQ2_XS,  false>(g_d_f, b, g, tbf, h16, src, nullptr, dm, sf, f16a_mode, g_d_sm, use_dm16_f16a); break;
                case T_IQ2_S:   launch_f16a<T_IQ2_S,   false>(g_d_f, b, g, tbf, h16, src, nullptr, dm, sf, f16a_mode, g_d_sm, use_dm16_f16a); break;
                case T_IQ3_XXS: launch_f16a<T_IQ3_XXS, false>(g_d_f, b, g, tbf, h16, src, nullptr, dm, sf, f16a_mode, g_d_sm, use_dm16_f16a); break;
                default:        launch_f16a<T_IQ3_S,   false>(g_d_f, b, g, tbf, h16, src, nullptr, dm, sf, f16a_mode, g_d_sm, use_dm16_f16a); break;
            }
            if (use_dm16_f16a) g_dm16_used = true;
            ck(cudaGetLastError(), "experts_native (F16A)");
            return;
        }
        if (iq_down_format(g.d_type) && q4_iq_moe && (!q4_iq_down_nt256(g.d_type) || d.occ_nt_iq_down <= 0)) {
            // Route IQ2_* down (or when NT=256 IQ-down is unavailable) into kMaxBatch slices on already-compiled NT=512.
            for (int e0 = b.e0; e0 < b.e1; e0 += kMaxBatch) {
                Batch sb;
                sb.e0 = e0;
                sb.e1 = std::min(b.e1, e0 + kMaxBatch);
                std::copy(b.blob + (e0 - b.e0), b.blob + (sb.e1 - b.e0), sb.blob);
                experts_native(sb, g, n_expert, n, scratch, xa, src, ha, dm, stream);
            }
            return;
        }
    }
#endif
    const cudaStream_t s = (cudaStream_t) stream;
    const Tables tb = tables(const_cast<void*>(scratch), n_expert);
    // WW 2 (128 x 64 items), as many blocks as are resident (the WS kernel: one a multiprocessor); the tiles as in
    // experts_native(const Batch&)
    const int64_t tiles = (n + kTileRows - 1) / kTileRows + (b.e1 - b.e0);
    const bool ws = d.ws;
    const int occ = ws ? 1 : d.occ_nt;
    int occ_gu = occ, occ_d = occ;
#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__)
    if constexpr (kKqDownGeo) {
        if (!ws && iq_down_format(g.d_type) && q4_iq_moe && d.occ_nt_iq_down > 0)
            occ_d = d.occ_nt_iq_down;
    }
#endif
    if (!ws && per_format_occ_requested()) {   // the global min is poisoned by the one widest format
        auto own_occ = [&](int t, bool gu) {
            const int v = (t >= 0 && t < 64) ? d.occ_nt_type[t][gu ? 1 : 0] : 0;
            return v > 0 ? v : occ;
        };
        occ_gu = own_occ(g.gu_type, true);
#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__)
        const int down_t = (kKqDownGeo && iq_down_format(g.d_type) && q4_iq_moe)
                               ? g.d_type
                               : (g.d_type == T_Q2_0 ? T_Q2_0 : T_IQ4_NL);
#else
        const int down_t = g.d_type == T_Q2_0 ? T_Q2_0 : T_IQ4_NL;
#endif
        occ_d = own_occ(down_t, false);
    }
    const unsigned g_gu = (unsigned) std::min<int64_t>(tiles * (GU_ROWS_N / weight_rows(2)), (int64_t) d.sms * occ_gu);
    const unsigned g_d = (unsigned) std::min<int64_t>(tiles * (D_ROWS_N / weight_rows(2)), (int64_t) d.sms * occ_d);
    switch (g.gu_type) {
        case T_IQ2_XXS: launch<T_IQ2_XXS, true>(ws, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_IQ2_XS: launch<T_IQ2_XS, true>(ws, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_IQ2_S: launch<T_IQ2_S, true>(ws, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_IQ3_XXS: launch<T_IQ3_XXS, true>(ws, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_IQ3_S: launch<T_IQ3_S, true>(ws, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_Q2_0: launch<T_Q2_0, true>(ws, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        default: launch<T_IQ4_XS, true>(ws, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
    }
#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__)
    if constexpr (kKqDownGeo) {
        if (q4_iq_down_nt256(g.d_type) && q4_iq_moe) {
            if (g.d_type == T_IQ3_XXS) launch_nt_iq_down<T_IQ3_XXS>(g_d, b, g, tb, ha, src, dm, s);
            else launch_nt_iq_down<T_IQ3_S>(g_d, b, g, tb, ha, src, dm, s);
            ck(cudaGetLastError(), "experts_native (NT = 256 IQ down)");
            return;
        }
    }
#endif
    if (g.d_type == T_Q2_0) launch<T_Q2_0, false>(ws, g_d, b, g, tb, ha, src, nullptr, dm, s);
    else launch<T_IQ4_NL, false>(ws, g_d, b, g, tb, ha, src, nullptr, dm, s);
    ck(cudaGetLastError(), "experts_native (NT = 256)");
}
#endif

#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__) && !defined(STRATA_FUSED_GEO_N_EMBD) && !defined(STRATA_FUSED_DECODE_ONLY)
namespace {
struct KqDownQ36 {
    bool ok = false;
    int occ5 = 1, occ6 = 1;
};

const KqDownQ36& kqdown_info_q36() {
    static std::mutex mu;
    static KqDownQ36 per[32];
    static bool done[32] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 32) {
        (void) cudaGetLastError();
        static const KqDownQ36 unavailable{};
        return unavailable;
    }
    std::lock_guard<std::mutex> lk(mu);
    KqDownQ36& k = per[dev];
    if (done[dev]) return k;
    done[dev] = true;
    const DevInfo& d = dev_info();
    int o5 = 1 << 20, o6 = 1 << 20;
    if (d.ok && d.kq &&
        (d.t75 ? setup_ww<T_Q5_K, false, 2>(o5) && setup_ww<T_Q6_K, false, 2>(o6)
               : setup_one<T_Q5_K, false>(o5) && setup_one<T_Q6_K, false>(o6))) {
        k.ok = true;
        k.occ5 = o5;
        k.occ6 = o6;
    }
    cudaGetLastError();
    return k;
}

bool is_kq_down_pair_q36(int gu_type, int d_type) {
    return (gu_type == T_Q4_K || gu_type == T_Q5_K) && (d_type == T_Q5_K || d_type == T_Q6_K);
}
}  // namespace

namespace detail {
bool q36_native_supported_ext_impl(int gu_type, int d_type) {
    if (is_kq_down_pair_q36(gu_type, d_type)) return native_supported(gu_type, T_Q5_1) && kqdown_info_q36().ok;
    return native_supported(gu_type, d_type);
}

bool q36_native_layer_ext_impl(int gu_type, int d_type) {
    static const int env = strata::prefill::fused_tile::pf_env(std::getenv("STRATA_PF_FUSED"));
    static const int sm40_env = strata::prefill::fused_tile::sm40_env_of(std::getenv("STRATA_PF_FUSED_SM40"));
    if (env == 0 || !q36_native_supported_ext_impl(gu_type, d_type)) return false;
    const DevInfo& d = dev_info();
    const bool down_ok = sw_on(d_type, false) || d_type == T_IQ4_NL || d_type == T_Q2_0;
    return strata::prefill::fused_tile::q36_takes(env, {d.s120, d.s121, d.sms, d.s86}, sm40_env,
                                                  sw_on(gu_type, true), down_ok, true);
}

void q36_experts_native_ext_impl(const Batch& b, const NativeGeom& g, int n_expert, int64_t n, const void* scratch,
                                 const void* xa, const int32_t* src, void* ha, float* dm, void* stream) {
    if (!is_kq_down_pair_q36(g.gu_type, g.d_type)) {
        experts_native(b, g, n_expert, n, scratch, xa, src, ha, dm, stream);
        return;
    }
    if (b.e1 <= b.e0 || n <= 0) return;
    const DevInfo& d = dev_info();
    const KqDownQ36& kd = kqdown_info_q36();
    if (!d.ok || !d.kq || !kd.ok) {
        std::fprintf(stderr, "prefill fused experts (Qwen3.6): types %d / %d are not covered here\n",
                     g.gu_type, g.d_type);
        std::exit(1);
    }
    const cudaStream_t s = (cudaStream_t) stream;
    const Tables tb = tables(const_cast<void*>(scratch), n_expert);
    const bool staged = sw_on(g.gu_type, true) || sw_on(g.d_type, false);
    const int ww = launch_ww(b, g, n, n_expert, staged,
                             strata::prefill::fused_tile::wide_pair(g.gu_type, g.d_type));
    const int64_t tiles = (n + kTileRows - 1) / kTileRows + (b.e1 - b.e0);
    const unsigned k_gu = (unsigned) std::min<int64_t>(tiles * (GU_ROWS_N / weight_rows(ww)),
                                                       (int64_t) d.sms * d.occ_kq);
    const unsigned k_d = (unsigned) std::min<int64_t>(tiles * (D_ROWS_N / weight_rows(ww)),
                                                      (int64_t) d.sms * (g.d_type == T_Q5_K ? kd.occ5 : kd.occ6));
    if (g.gu_type == T_Q4_K) launch<T_Q4_K, true>(ww, k_gu, b, g, tb, xa, src, ha, nullptr, s);
    else launch<T_Q5_K, true>(ww, k_gu, b, g, tb, xa, src, ha, nullptr, s);
    if (g.d_type == T_Q5_K) launch<T_Q5_K, false>(ww, k_d, b, g, tb, ha, src, nullptr, dm, s);
    else launch<T_Q6_K, false>(ww, k_d, b, g, tb, ha, src, nullptr, dm, s);
    ck(cudaGetLastError(), "experts_native_ext");
}
}  // namespace detail
#endif
}  // namespace strata::prefill::fused

#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__) && !defined(STRATA_FUSED_GEO_N_EMBD) && !defined(STRATA_FUSED_DECODE_ONLY)
#include "strata/prefill/moe_fused_q36.hpp"
namespace strata::prefill::fused_q36 {
namespace {
static_assert(fused::kMoeEmbd == kQ36Embd && fused::kMoeFF == kQ36FF && fused::kMaxBatch == kQ36MaxBatch,
              "fused_q36 forwarding requires q4_lite (2048, 512) geometry");
static_assert(sizeof(Batch) == sizeof(fused::Batch) && offsetof(Batch, blob) == offsetof(fused::Batch, blob),
              "fused_q36::Batch layout matches fused::Batch");
static_assert(sizeof(NativeGeom) == sizeof(fused::NativeGeom) &&
                  offsetof(NativeGeom, up_off) == offsetof(fused::NativeGeom, up_off),
              "fused_q36::NativeGeom layout matches fused::NativeGeom");

inline fused::Batch to_fused_batch(const Batch& b) {
    fused::Batch out{};
    out.e0 = b.e0;
    out.e1 = b.e1;
    std::memcpy(out.blob, b.blob, sizeof(out.blob));
    return out;
}

inline fused::NativeGeom to_fused_geom(const NativeGeom& g) {
    return fused::NativeGeom{g.gu_type, g.d_type, g.gu_row, g.d_row, g.up_off, g.down_off};
}
}  // namespace

bool native_supported(int gu_type, int d_type) { return fused::native_supported(gu_type, d_type); }

void quantize_act_native(const float* x, int64_t rows, int64_t cols, void* xa, void* stream) {
    fused::quantize_act_native(x, rows, cols, xa, stream);
}

void experts_native(const Batch& b, const NativeGeom& g, int n_expert, int64_t n, const void* scratch, const void* xa,
                    const int32_t* src, void* ha, float* dm, void* stream) {
    fused::experts_native(to_fused_batch(b), to_fused_geom(g), n_expert, n, scratch, xa, src, ha, dm, stream);
}

int staged_blob_fallbacks() { return fused::staged_blob_fallbacks(); }

bool native_supported_ext(int gu_type, int d_type) {
    return fused::detail::q36_native_supported_ext_impl(gu_type, d_type);
}

bool native_layer_ext(int gu_type, int d_type) { return fused::detail::q36_native_layer_ext_impl(gu_type, d_type); }

void experts_native_ext(const Batch& b, const NativeGeom& g, int n_expert, int64_t n, const void* scratch,
                        const void* xa, const int32_t* src, void* ha, float* dm, void* stream) {
    fused::detail::q36_experts_native_ext_impl(to_fused_batch(b), to_fused_geom(g), n_expert, n, scratch, xa, src, ha,
                                               dm, stream);
}
}  // namespace strata::prefill::fused_q36
#endif
