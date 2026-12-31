#pragma once
// include/strata/agx/env_prefill.hpp - Prefill & PLE sidecar environment switches & Anti-Xid hook.
//
// Self-contained header-only registry owned by the prefill/PLE sidecar so prefill and PLE
// levers stay cleanly isolated with zero merge conflicts against shared env.hpp/env.cpp.
// Every optimization defaults to OFF / upstream-identical when its env var is unset.

#include "strata/agx/env.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace strata::agx {

struct PrefillEnvFlags {
    // ---- Persistent W8A8 Dense Prefill Cache Reserve (`gemm.cu:2461`) ----
    // Default 3072 MiB (3 GiB) matches upstream v0.2.42 identically when unset.
    // Setting STRATA_PF_W8A8_RESERVE_MIB=1024 unlocks 4/4 GPU W8A8 caching on 4x24 GiB rigs.
    int64_t pf_w8a8_reserve_mib = 3072;

    // ---- PP4 Micro-Chunking & SGLang CPP Dynamic Shrinking (`STRATA_PP4_MICRO_CHUNK`) ----
    // 0 = off (upstream-identical); 1 = auto PP4 micro-chunking (caps 4-stage 4096 chunks at 2048
    // to cut 47K fill/drain bubble 20.0% -> 11.1%); 2 = 1-release backward-compatible alias for
    // `STRATA_PREFILL_STAGE_MICRO_CHUNK=1`; >= 512 = explicit micro-chunk token cap.
    // Setting STRATA_PP4_MICRO_CHUNK=dynamic or STRATA_PP4_DYNAMIC_SHRINK=1 enables smooth
    // context-length chunk shrinking over 131K-262K to equalize per-chunk QSA latency and collapse
    // pipeline drain bubbles (gamma = 0.50 at P_ref = 131072, floor >= max(512, stream_all_min)).
    int64_t pp4_micro_chunk_val = 0;
    int64_t pp4_dynamic_shrink = 0;        // STRATA_PP4_DYNAMIC_SHRINK (0=off, 1=default 50% @131K, or 10..200 percent)

    // ---- Opt-In Dual-Rig Stage Cost-Model Micro-Chunk (`STRATA_PREFILL_STAGE_MICRO_CHUNK=1`, default 0) ----
    // 1-release backward-compatible alias: `STRATA_PP4_MICRO_CHUNK=2`.
    // Selects PP4 (<=12K->1024, >12K->2048) & PP2 (<=8K->1024, <=49K->2048, >49K->4096) strictly
    // clamped to `eff_floor = align_up_256(max(1024, live stream_all_min()))` (preserves fused_bufs).
    // Precedence: explicit `STRATA_PREFILL_STAGE_MICRO_CHUNK` (0 or 1) overrides `STRATA_PP4_MICRO_CHUNK=2`;
    // `STRATA_PP4_MICRO_CHUNK=1` (legacy PP4 2048 cap) or `>= 512` applies when this flag is unset/0, and
    // if both are enabled (`=1` + `=1`), stage micro-chunk refines within `<= cap` (>= `eff_floor`).
    bool prefill_stage_micro_chunk = false;

    // ---- Opt-In Producer-Fused HC-Mix / RMSNorm -> Q8_1 (`STRATA_PF_FUSE_RMS_Q8=1`, default 0) ----
    // Eliminates the redundant 32 MiB FP32 m.mixed DRAM round-trip before MoE INT8 TC prefill.
    bool pf_fuse_rms_q8 = false;

    // ---- Opt-In QSA Attention Gate + FWHT-256 Epilogue Fusion (`STRATA_PF_QSA_GATE_EPILOGUE=1`, default 0) ----
    // Fuses QSA prompt attention (q4_0 shared-KV 3 CTAs/SM, k8v4, int8, fp16) + in-epilogue FWHT-256
    // + sigmoid output gate directly into FP16 m.attn_h (zero FP32 m.attn / fwht256 / gate_attn passes).
    bool pf_qsa_gate_epilogue = false;

    // ---- Opt-In Inter-Stage Prefill Handoff Precision (`STRATA_PF_HANDOFF_BF16`, default 0) ----
    // 0 = exact 0-ULP FP32 (default; upstream-identical when STRATA_PF_P2P_DIRECT=0 and
    //     STRATA_PF_HANDOFF_ASYNC_H2D=0; pairs with STRATA_PF_P2P_DIRECT=1|2 for 0-ULP FP32 BAR1-P2P
    //     or STRATA_PF_HANDOFF_ASYNC_H2D=1 for 0-ULP FP32 double-buffered async H2D);
    // 1 = raw 7-bit BF16 (2x smaller wire payload, full legacy compatibility);
    // 2 = diagnostic per-stream pow2-scaled FP16 (e5m10, opt-in diagnostic only).
    int64_t pf_handoff_bf16 = 0;

    // ---- Opt-In Double-Buffered Async Consumer H2D Prefill Handoff (`STRATA_PF_HANDOFF_ASYNC_H2D=1`, default 0) ----
    // Overlaps consumer-stage H2D upload of chunk k on a dedicated h2d_stream with consumer compute of chunk k-1
    // (eliminates serialized PCIe Gen4 x4 H2D stall on non-P2P hops; supports exact 0-ULP FP32 when
    // STRATA_PF_HANDOFF_BF16=0 guarded by a 600 MiB free VRAM floor, as well as compressed modes 1|2).
    bool pf_handoff_async_h2d = false;

    // ---- Opt-In Ampere sm_86 6 MiB L2 Persistence Window Guard (`STRATA_SM86_L2_PERSIST_MIB`, default 0) ----
    // 0 = off (recommended default on 6 MiB L2 GPUs); >0 (integer or fractional e.g. "3.5", "2.5") = requested
    // persisting L2 MiB, strictly clamped to <= min(3.5 MiB, 0.75 * L2, persistingL2CacheMaxSize) on L2 <= 8 MiB
    // GPUs and WDDM-safe no-op.
    int64_t sm86_l2_persist_mib = 0;
    int64_t sm86_l2_persist_kib = 0;

    // ---- Opt-In sm_80+ PTX L2::128B / L2::evict_first Streaming Loads (`STRATA_SM86_L2_EVICT_FIRST=1` or `STRATA_MOE_RO_EVICT_FIRST=1`, default 0) ----
    // Emits `cp.async.cg.shared.global.L2::128B` prefetch (strictly no `.L2::cache_hint` on `cp.async`
    // to avoid sm_86/sm_89 illegal-instruction faults) and `L2::evict_first` on explicit `ld.global` paths.
    bool sm86_l2_evict_first = false;

    // ---- Opt-In W64_TC Minimum Entry Override (`STRATA_MOE_W64_TC_MIN_ENT`, default 0) ----
    // 0 = upstream-identical; >= 32 overrides `min_ent` in `launch_moe_w64_tc_kq` without setting `tc_min_set`,
    // unlocking 0-ULP mode=10 calibrated 1/4/9999 per-quant dispatch at T=8..32 on sm_86.
    int64_t moe_w64_tc_min_ent = 0;

    // ---- Opt-In FP16 Dense Prefill Cache Reserve Override (`STRATA_PF_W16_RESERVE_MIB`, default 0) ----
    // 0 = upstream-identical; >0 overrides `w16_reserve_` in `gemm.cu` while honoring a hard >= 600 MiB floor.
    int64_t pf_w16_reserve_mib = 0;

    // ---- Opt-In 0-ULP Batched 256x8 Router on sm_86 (`STRATA_SM86_ROUTER_BATCHED=1`, default 0) ----
    bool sm86_router_batched = false;

    // ---- Opt-In 0-ULP Coalesced 128-Bit Streaming FP32 Decode Handoff (`STRATA_DEC_HANDOFF_FP32_FUSED=1`, default 0) ----
    bool dec_handoff_fp32_fused = false;

    // ---- Opt-In Write-Combined Payload Decode Handoff (`STRATA_DEC_HANDOFF_WC=1`, default 0) ----
    // Allocates payload hand[s]/cyc_in/hand_b with cudaHostAllocWriteCombined while keeping sync flags
    // (`hflag_h`) in separate non-WC coherent allocations.
    bool dec_handoff_wc = false;

    // ---- Opt-In Separate-Graph CUDA Green Context SM Partition (`STRATA_SM86_GREEN_CTX`, default "" = off) ----
    // e.g. "70,12" on 82-SM sm_86 GA102, "96,32" / "112,16" on 128-SM sm_89 AD102, or "auto".
    char sm86_green_ctx[32] = {};

    // ---- Opt-In 0-Reg-Spill 4-CTA/SM Exact W64_TC=10 GU & Down Kernels (`STRATA_SM86_W64_EXACT_4CTA`, default 0) ----
    // 0 = off (upstream-identical); 1 = 4-CTA/SM exact on sm_86 & sm_89 keeping upstream buckets;
    // 2 = 4-CTA/SM exact + silicon-calibrated per-quant min_cnt (hot-only bucketed IQ4_XS/Q3_K + Q2_K m>=2).
    int sm86_w64_exact_4cta = 0;

    // ---- Opt-In Double-Buffered Streaming Prefill Handoff (`STRATA_SM86_PF_HANDOFF_WC`, default 0) ----
    // 0 = off (upstream-identical); 1 = exact 0-ULP FP32 Pipelined-DMA;
    // 2 = per-stream pow2-FP16 Pipelined-DMA (2x wire cut);
    // 3 = exact 0-ULP FP32 Zero-D2D kernel; 4 = per-stream pow2-FP16 Zero-D2D kernel.
    int sm86_pf_handoff_wc = 0;

    // ---- Opt-In Triple-Pipe SASS 4-CTA/SM Exact W64_TC=10 MoE Kernels (`STRATA_MOE_W64_TRIPLE_PIPE=1`, default 0) ----
    // Overlaps LDGSTS || PRMT+LOP3 dequant || IMMA for IQ4_XS and Q4_K GU & Down with 0-ULP parity and 0 B ptxas reg-spills.
    bool moe_w64_triple_pipe = false;

    // ---- Opt-In Single-CTA WDDM Lock-Free Decode Handoff (`STRATA_SM86_WDDM_LOCKFREE_DEC=1`, default 0) ----
    // Fuses wait_handoff + 4x-unrolled coherent unpack into one CUDA Graph node + streaming publish.
    bool sm86_wddm_lockfree_dec = false;

    // ---- Opt-In Ampere sm_86 Tile Specialization (`STRATA_SM86_TILE_SPEC=1`, default 0) ----
    // Enables 82-SM wave-aligned 4-CTA/SM W8I8 K_GRP=32 dense tiles for N <= 512 and TR=64 MoE prefill
    // tiles when avg rows/expert <= 72 on sm_86.
    bool sm86_tile_spec = false;

    // ---- Opt-In TR=64 MoE Prefill Tile Threshold (`STRATA_PF_MOE_TR64`, default 0) ----
    // 0 = off (follows STRATA_SM86_TILE_SPEC on sm_86); 1 = auto (TR=64 when avg_rows/expert <= 72);
    // >1 = explicit max avg_rows/expert threshold for TR=64 dispatch.
    int64_t pf_moe_tr64 = 0;

    // ---- Opt-In Native BAR1-P2P Direct-Store + Release/Acquire Semaphores (`STRATA_PF_P2P_DIRECT`, default 0) ----
    // 0 = off (upstream-identical); 1 = dedicated non-blocking p2p_stream 128-bit BAR1 direct-store + local-VRAM
    // acquire semaphores; 2 = zero-copy direct push from m.R (0 MiB outgoing handoff VRAM).
    // Strictly honors STRATA_PF_HANDOFF_BF16 (0 = exact 0-ULP FP32, 1 = raw BF16, 2 = diagnostic pow2-FP16).
    int pf_p2p_direct = 0;
    int64_t bar1_p2p_sem_timeout_ms = 5000;  // STRATA_BAR1_P2P_SEM_TIMEOUT_MS (default 5000 ms, clamped 10..60000)

    // ---- Opt-In Non-Blocking Periodic Stage Checkpoints (`STRATA_PF_ASYNC_CKPT`, default 0) ----
    // 0 = off (upstream-identical); 1 = intermediate stages 0..N-2 snapshot via ~20 us on-GPU D2D into
    // a VRAM shadow buffer and run on_stage_chunk host allocation + D2H asynchronously on a background worker;
    // 2 = ALL stages including the final stage (Stage N-1) snapshot + async pinned-ring D2H + checkpoint assembly.
    bool pf_async_ckpt = false;
    int pf_async_ckpt_mode = 0;

    // ---- Opt-In Multi-GPU Batched Draft KV (`STRATA_PF_SPLIT_MTP_BATCH=1`, default 0) ----
    // Enables Prefill::draft_kv() on multi-GPU layer splits without disabling STRATA_PIPED_CONCURRENT,
    // capping batch rows so dense W8A8 activation scratch never reallocates/frees mid-read.
    bool pf_split_mtp_batch = false;

    // ---- Opt-In Layer-Major Later-Stage VRAM Residuals (`STRATA_PF_LM_LATER_VRAM=1`, default 0) ----
    // Allows stages LB > 0 to hold layer-major super-chunk residuals in VRAM (1 H2D at stage entry
    // + 1 D2H at stage exit) instead of bouncing R_host over PCIe on every layer during BADMIT.
    bool pf_lm_later_vram = false;

    // ---- Opt-In QSA Q4_0 V3/V4 Transposed Gated Prompt Attention (`STRATA_PF_QSA_Q4_V3`, default 0) ----
    // 0 = off (upstream-identical); 1 = V3 Ozaki hi+lo FP32-parity 4-warp/CTA Q4_0 + fused FWHT-256 + gate;
    // 2 = V3 1-pass FP16 4-warp/CTA Q4_0 + fused FWHT-256 + gate;
    // 3 = V4 Split-D 2-warp coop 4-CTA/SM 0-ULP Ozaki (OZAKI_QK=true, OZAKI_PV=true + exact sum32);
    // 4 = V4 Split-D 2-warp coop 4-CTA/SM Asymmetric Ozaki (OZAKI_QK=true, OZAKI_PV=false + ex2.approx).
    int pf_qsa_q4_v3 = 0;

    // ---- Opt-In Zero-Shadow Fused Prefill Top-K Selector (`STRATA_QSA_ZS_PF_FUSED_TOPK=1`, default 0) ----
    // Eliminates [nq, max_blocks] FP32 scores DRAM round-trip by fusing 2-stage cp.async.ca TC scoring
    // with 10-bit coarse histogram + super-tile pruned band-only top-K directly inside m.sel_scores scratch.
    bool qsa_zs_pf_fused_topk = false;

    // ---- Opt-In Zero-Shadow Prefill u16 BF16-Key Selector (`STRATA_QSA_ZS_PF_U16=1`, default 0) ----
    // Single-pass QM=64 NB=32 TC scorer writing uint16_t order keys into m.sel_scores (+0 B VRAM, 2x less DRAM,
    // 0 atomics) + vectorized LDG.128 2-level 8-bit SMEM radix + exact FP32 cut-bin tie-rescore (100% recall).
    bool qsa_zs_pf_u16 = false;

    // ---- Opt-In Producer-Fused HC-UpMix -> Q8_1 (`STRATA_PF_HC_UPMIX_Q8=1`, default 0) ----
    // Fuses gr_upmix with fused::quantize_act_native 80B Q8_1 Xa output on MoE halves, skipping dead m.mixed.
    bool pf_hc_upmix_q8 = false;

    // ---- Dense Prefill GEMM Guards & Persistent W8I8 K_GRP=32 Cache (`gemm_fp8_e4m3_agx.cu`) ----
    bool pf_w8i8_kgrp_force_sm89 = false;  // STRATA_PF_W8I8_KGRP_FORCE_SM89=1
    bool pf_gemm_w8a8_on = false;          // STRATA_PF_GEMM_W8A8 > 0
    int64_t pf_w8i8_kgrp_cache_mib = 0;    // STRATA_PF_W8I8_KGRP_CACHE_MIB (0=off; e.g. 1024 on 2x3090 sm_86)
    int64_t pf_w8i8_kgrp_reserve_mib = 1024; // STRATA_PF_W8I8_KGRP_RESERVE_MIB (min free VRAM floor)

    // ---- Precision Gate for DM16 FP16 MoE Down (`STRATA_PF_DM16_MIN_T`, default 256) ----
    int64_t pf_dm16_min_t = 256;

    // ---- Opt-In CUDA-Graph Fixed Micro-Chunk Prefill (`STRATA_PF_CUDA_GRAPH`, default 0) ----
    // 0 = off (upstream-identical); 1 = capture/replay fixed C in {512, 1024, 2048} segments;
    // 2 = on + verbose stderr capture/eviction/epoch-invalidation trace.
    int64_t pf_cuda_graph = 0;
    int64_t pf_cuda_graph_cap = 60;           // STRATA_PF_CUDA_GRAPH_CAP (max live execs/stage, default 60, range 1..256)
    int64_t pf_cuda_graph_max_mib = 48;       // STRATA_PF_CUDA_GRAPH_MAX_MIB (hard graph pool cap MiB/GPU, default 48, range 4..256)
    int64_t pf_cuda_graph_min_free_mib = 700; // STRATA_PF_CUDA_GRAPH_MIN_FREE_MIB (free VRAM floor MiB, default 700, range 600..4096)

    // ---- Opt-In Signed-IQ 2-CTA/SM INT8 TC MoE Prefill (`STRATA_PF_MOE_IQ_I8_2CTA=1`, default 0) ----
    // Covers IQ3_S, IQ3_XXS, IQ2_XXS, IQ2_XS, IQ2_S, IQ1_M (and mixed signed-IQ / K-scalar / IQ4_XS pairs)
    // across all 40/40 layers on sm_86 and sm_89 at <= 48 KiB SMEM, 0 B ptxas reg-spills, including FWHT-128 down_rot.
    bool pf_moe_iq_i8_2cta = false;

    // ---- Opt-In Multi-Stage Unread Final-Layer (Layer 39) Skip (`STRATA_PF_SKIP_UNREAD_L39=1`, default 0) ----
    // Preserves 100% of layer-39 QSA KV cache and indexer appends while skipping unread query/attention-out
    // and stateless MoE FFN/HC rows when p0 + T <= first_needed (0.0-ULP bit-exact across PP2/PP4).
    bool pf_skip_unread_l39 = false;

    // ---- Opt-In Tail-Balanced Prefill Chunk Split (`STRATA_PREFILL_TAIL_BALANCE=1`, default 0) ----
    // Eliminates <1024-token runt tails via k=ceil(n/C), C'=align_up(ceil(n/k),256) with 3072-token knee.
    bool prefill_tail_balance = false;

    // ---- Opt-In PP4 Ramp Chunking (`STRATA_PP4_RAMP_CHUNKS`, default 0) ----
    // 0 = off (upstream-identical); 1 = symmetric 1024,2048,4096..,2048,1024 ramp on 4+ stage resident PP4;
    // 2 = tail-only 4096..,2048,1024 drain-bubble ramp on 4+ stage resident PP4.
    int pp4_ramp_chunks = 0;

    // ---- prefill-opt Prefill Overhaul Opt-In Flags (0 env.hpp edits, all default 0) ----
    // Part B: Fused W8A8 -> BF16 m.qkv/m.z (kills 25.4 GB/L R_32I round-trip; keeps state S strictly FP32).
    bool pf_gdn_qkvz_bf16 = false;       // STRATA_PF_GDN_QKVZ_BF16=1
    // Opt-in CUDA dense prefill fused W8A8 & multi-projection fusion (0 extra VRAM, 0 new spills, strict 0-ULP; default 0):
    //   STRATA_PF_GDN_QKVZ_CAT2=1:       fused dual-output attn_qkv + attn_gate (W8A8 FP32/BF16 + W8I8 K_GRP=32, T>=128).
    //   STRATA_PF_GDN_AB_CAT2=1:         fused dual-pointer BF16 TC ssm_alpha + ssm_beta -> m.ab.
    //   STRATA_PF_W8A8_FUSED=1:          universal fused-epilogue 0-ULP W8A8 IMMA.16832 replacing cuBLAS+rescale (T>=128).
    //   STRATA_PF_QSA_QKV_CAT3=1:        fused triple-output QSA attn_k + attn_v + attn_q via W8A8 IMMA (T>=128).
    //   STRATA_PF_QSA_QKV_CAT3_KGRP32=1: fused triple-output QSA attn_k + attn_v + attn_q via W8I8 K_GRP=32 (sm_86, T>=128).
    bool pf_gdn_qkvz_cat2 = false;          // STRATA_PF_GDN_QKVZ_CAT2=1
    bool pf_gdn_ab_cat2 = false;            // STRATA_PF_GDN_AB_CAT2=1
    bool pf_w8a8_fused = false;             // STRATA_PF_W8A8_FUSED=1
    bool pf_qsa_qkv_cat3 = false;           // STRATA_PF_QSA_QKV_CAT3=1
    bool pf_qsa_qkv_cat3_kgrp32 = false;    // STRATA_PF_QSA_QKV_CAT3_KGRP32=1
    // Part C: Boot-time pre-quantized K_GRP=256 HC down/up (eliminates hc_bf16_view + m.xn16/m.gated DRAM).
    bool pf_hc_k256_prequant = false;    // STRATA_PF_HC_K256_PREQUANT=1
    // Opt-in inject fusion inside fused hc_write K256 (default false for exact parity).
    bool pf_hc_k256_fuse_inj = false;    // STRATA_PF_HC_K256_FUSE_INJ=1
    // Part C: Boot-time pre-quantized K_GRP=128 ssm_out/attn_output on sm_89 (128x128 48 KiB 3-stage IMMA).
    bool pf_kgrp128_out_sm89 = false;    // STRATA_PF_KGRP128_OUT_SM89=1

    // ---- Opt-In 0-ULP L2-Hot HC Strip Transition & Static [wd;wi] Cat-GEMM (default 0) ----
    // STRATA_PF_HC_STRIP (alias STRATA_PF_HC_STRIP_512): 0 = off, 1 = T_strip=512, or positive multiple of 64.
    int64_t pf_hc_strip = 0;
    // STRATA_PF_HC_CAT_WDWI: 0 = off, 1 = padded [264, 8192] [wd;wi] Cat-GEMM gated on runtime 0-ULP parity
    // vs separate wd/wi calls (auto-falls back to separate / bf16_hcd_exact on any diff), 2 = force on.
    int pf_hc_cat_wdwi = 0;

    // ---- Opt-In Zero-Sync Stage-3, Safe draft_kv Uncap, Stream-Ordered Pinned Ckpt & Fused Exit Pack (default 0) ----
    // STRATA_PF_ZERO_SYNC_S3=1: double-buffered Stage-3 m.R + explicit cross-stream GPU events to drop
    // forced per-chunk cudaStreamSynchronize(m.cs) without racing on_chunk / cur_mtp.prefill.
    bool pf_zero_sync_s3 = false;
    // STRATA_PF_DRAFT_KV_UNCAP=1: allows draft_kv B up to 2048 ONLY when !q8 && !pf_gemm_w8a8_on (or m_T >= B*hc);
    // whenever q8 || pf_gemm_w8a8_on, B is strictly capped to (m_T / hc) & ~63 (<= 512 at m_T=2048).
    bool pf_draft_kv_uncap = false;
    // STRATA_PF_ASYNC_CKPT_PINNED=1: replaces whole-device cudaDeviceSynchronize() in checkpoint_at with
    // per-stage stream event ordering + 2 x 4 MiB portable pinned-ring D2H + async suffix-automaton build.
    bool pf_async_ckpt_pinned = false;
    // STRATA_PF_EXIT_FUSE_PACK=1: fuses stage-exit gr_write + BF16 pack into d_bf16_out (strictly gated on
    // pf_p2p_direct != 2 && pf_handoff_bf16 == 1 && !steered && !loop_mat && !use_r16 && !r16_live).
    bool pf_exit_fuse_pack = false;
};

namespace detail {

inline bool pf_env_bool(const char* name, bool def = false) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return def;
    if (v[0] == '0' && v[1] == '\0') return false;
    if (v[0] == '1' && v[1] == '\0') return true;
    return std::strcmp(v, "true") == 0 || std::strcmp(v, "TRUE") == 0 || std::strcmp(v, "on") == 0;
}

inline int64_t pf_env_i64(const char* name, int64_t def) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return def;
    char* end = nullptr;
    const long long parsed = std::strtoll(v, &end, 10);
    if (end == v) return def;
    return static_cast<int64_t>(parsed);
}

inline PrefillEnvFlags load_prefill_env_flags() noexcept {
    PrefillEnvFlags f{};

    const int64_t rsv = pf_env_i64("STRATA_PF_W8A8_RESERVE_MIB", 3072);
    f.pf_w8a8_reserve_mib = (rsv >= 0) ? rsv : 3072;

    const char* mc_s = std::getenv("STRATA_PP4_MICRO_CHUNK");
    if (mc_s != nullptr && mc_s[0] != '\0') {
        if (std::strcmp(mc_s, "dynamic") == 0 || std::strcmp(mc_s, "DYNAMIC") == 0 ||
            std::strcmp(mc_s, "auto") == 0 || std::strcmp(mc_s, "AUTO") == 0) {
            f.pp4_micro_chunk_val = 1;
            f.pp4_dynamic_shrink = 1;
        } else if (std::strcmp(mc_s, "true") == 0 || std::strcmp(mc_s, "TRUE") == 0 || std::strcmp(mc_s, "on") == 0) {
            f.pp4_micro_chunk_val = 1;
        } else {
            const int64_t v = pf_env_i64("STRATA_PP4_MICRO_CHUNK", 0);
            f.pp4_micro_chunk_val = v > 0 ? v : 0;
        }
    }
    const int64_t dyn_s = pf_env_i64("STRATA_PP4_DYNAMIC_SHRINK", -1);
    if (dyn_s >= 0) {
        f.pp4_dynamic_shrink = dyn_s;
    }
    {
        const char* smc_s = std::getenv("STRATA_PREFILL_STAGE_MICRO_CHUNK");
        if (smc_s != nullptr && smc_s[0] != '\0') {
            f.prefill_stage_micro_chunk = pf_env_bool("STRATA_PREFILL_STAGE_MICRO_CHUNK", false);
        } else {
            // 1-release backward-compatible alias: STRATA_PP4_MICRO_CHUNK=2
            f.prefill_stage_micro_chunk = (f.pp4_micro_chunk_val == 2);
        }
    }

    f.pf_fuse_rms_q8 = pf_env_bool("STRATA_PF_FUSE_RMS_Q8", false);
    f.pf_qsa_gate_epilogue = pf_env_bool("STRATA_PF_QSA_GATE_EPILOGUE", false);
    const char* pf_ho_s = std::getenv("STRATA_PF_HANDOFF_BF16");
    if (pf_ho_s != nullptr && pf_ho_s[0] != '\0') {
        if (std::strcmp(pf_ho_s, "true") == 0 || std::strcmp(pf_ho_s, "TRUE") == 0 ||
            std::strcmp(pf_ho_s, "on") == 0 || std::strcmp(pf_ho_s, "ON") == 0 ||
            std::strcmp(pf_ho_s, "yes") == 0 || std::strcmp(pf_ho_s, "YES") == 0) {
            f.pf_handoff_bf16 = 1;
        } else {
            const int64_t v = pf_env_i64("STRATA_PF_HANDOFF_BF16", 0);
            f.pf_handoff_bf16 = (v == 2) ? 2 : (v > 0 ? 1 : 0);
        }
    }
    f.pf_handoff_async_h2d = pf_env_bool("STRATA_PF_HANDOFF_ASYNC_H2D", false);
    {
        const char* l2p_s = std::getenv("STRATA_SM86_L2_PERSIST_MIB");
        if (l2p_s != nullptr && l2p_s[0] != '\0') {
            char* end = nullptr;
            const double d = std::strtod(l2p_s, &end);
            if (end != l2p_s && std::isfinite(d) && d > 0.0) {
                const double clamped_mib = std::min(d, static_cast<double>(int64_t(1) << 20));
                const int64_t kib = static_cast<int64_t>(std::llround(clamped_mib * 1024.0));
                if (kib > 0) {
                    f.sm86_l2_persist_kib = kib;
                    f.sm86_l2_persist_mib = (kib >= 1024) ? (kib >> 10) : 1;
                }
            }
        }
    }
    f.sm86_l2_evict_first = pf_env_bool("STRATA_SM86_L2_EVICT_FIRST", false) ||
                            pf_env_bool("STRATA_MOE_RO_EVICT_FIRST", false);
    {
        const int64_t me = pf_env_i64("STRATA_MOE_W64_TC_MIN_ENT", 0);
        f.moe_w64_tc_min_ent = (me >= 32) ? me : 0;
        const int64_t w16_rsv = pf_env_i64("STRATA_PF_W16_RESERVE_MIB", 0);
        f.pf_w16_reserve_mib = (w16_rsv > 0) ? std::max<int64_t>(w16_rsv, 600) : 0;
    }
    f.sm86_router_batched = pf_env_bool("STRATA_SM86_ROUTER_BATCHED", false);
    f.dec_handoff_fp32_fused = pf_env_bool("STRATA_DEC_HANDOFF_FP32_FUSED", false);
    f.dec_handoff_wc = pf_env_bool("STRATA_DEC_HANDOFF_WC", false);
    if (const char* gc = std::getenv("STRATA_SM86_GREEN_CTX"); gc != nullptr && gc[0] != '\0') {
        if (!(gc[0] == '0' && gc[1] == '\0') &&
            std::strcmp(gc, "off") != 0 && std::strcmp(gc, "OFF") != 0 &&
            std::strcmp(gc, "false") != 0 && std::strcmp(gc, "FALSE") != 0) {
            std::strncpy(f.sm86_green_ctx, gc, sizeof(f.sm86_green_ctx) - 1u);
            f.sm86_green_ctx[sizeof(f.sm86_green_ctx) - 1u] = '\0';
        }
    }
    {
        const char* c4_s = std::getenv("STRATA_SM86_W64_EXACT_4CTA");
        if (c4_s != nullptr && c4_s[0] != '\0') {
            if (std::strcmp(c4_s, "true") == 0 || std::strcmp(c4_s, "TRUE") == 0 ||
                std::strcmp(c4_s, "on") == 0 || std::strcmp(c4_s, "ON") == 0) {
                f.sm86_w64_exact_4cta = 1;
            } else {
                const int64_t v = pf_env_i64("STRATA_SM86_W64_EXACT_4CTA", 0);
                f.sm86_w64_exact_4cta = (v >= 2) ? 2 : (v == 1 ? 1 : 0);
            }
        }
        const char* pfwc_s = std::getenv("STRATA_SM86_PF_HANDOFF_WC");
        if (pfwc_s != nullptr && pfwc_s[0] != '\0') {
            if (std::strcmp(pfwc_s, "true") == 0 || std::strcmp(pfwc_s, "TRUE") == 0 ||
                std::strcmp(pfwc_s, "on") == 0 || std::strcmp(pfwc_s, "ON") == 0) {
                f.sm86_pf_handoff_wc = 1;
            } else {
                const int64_t v = pf_env_i64("STRATA_SM86_PF_HANDOFF_WC", 0);
                f.sm86_pf_handoff_wc = static_cast<int>(std::clamp<int64_t>(v, 0, 4));
            }
        }
        f.moe_w64_triple_pipe = pf_env_bool("STRATA_MOE_W64_TRIPLE_PIPE", false);
        f.sm86_wddm_lockfree_dec = pf_env_bool("STRATA_SM86_WDDM_LOCKFREE_DEC", false);
    }
    f.sm86_tile_spec = pf_env_bool("STRATA_SM86_TILE_SPEC", false);
    const int64_t tr64 = pf_env_i64("STRATA_PF_MOE_TR64", 0);
    f.pf_moe_tr64 = (tr64 > 0) ? tr64 : 0;
    {
        const int64_t p2p_d = pf_env_i64("STRATA_PF_P2P_DIRECT", 0);
        f.pf_p2p_direct = (p2p_d == 2) ? 2 : ((p2p_d == 1) ? 1 : 0);
        const int64_t to_ms = pf_env_i64("STRATA_BAR1_P2P_SEM_TIMEOUT_MS", 5000);
        f.bar1_p2p_sem_timeout_ms = (to_ms <= 0) ? 5000 : std::clamp<int64_t>(to_ms, 10, 60000);
    }
    {
        const char* ac_s = std::getenv("STRATA_PF_ASYNC_CKPT");
        if (ac_s != nullptr && ac_s[0] != '\0') {
            if (std::strcmp(ac_s, "true") == 0 || std::strcmp(ac_s, "TRUE") == 0 ||
                std::strcmp(ac_s, "on") == 0 || std::strcmp(ac_s, "ON") == 0) {
                f.pf_async_ckpt_mode = 1;
            } else {
                const int64_t v = pf_env_i64("STRATA_PF_ASYNC_CKPT", 0);
                f.pf_async_ckpt_mode = (v >= 2) ? 2 : (v == 1 ? 1 : 0);
            }
        }
        f.pf_async_ckpt = (f.pf_async_ckpt_mode >= 1);
    }
    f.pf_split_mtp_batch = pf_env_bool("STRATA_PF_SPLIT_MTP_BATCH", false);
    f.pf_lm_later_vram = pf_env_bool("STRATA_PF_LM_LATER_VRAM", false);
    {
        const char* q4v3_s = std::getenv("STRATA_PF_QSA_Q4_V3");
        if (q4v3_s != nullptr && q4v3_s[0] != '\0') {
            if (std::strcmp(q4v3_s, "true") == 0 || std::strcmp(q4v3_s, "TRUE") == 0 ||
                std::strcmp(q4v3_s, "on") == 0 || std::strcmp(q4v3_s, "ON") == 0) {
                f.pf_qsa_q4_v3 = 1;
            } else {
                const int64_t v = pf_env_i64("STRATA_PF_QSA_Q4_V3", 0);
                f.pf_qsa_q4_v3 = static_cast<int>(std::clamp<int64_t>(v, 0, 4));
            }
        }
    }
    f.qsa_zs_pf_fused_topk = pf_env_bool("STRATA_QSA_ZS_PF_FUSED_TOPK", false);
    f.qsa_zs_pf_u16 = pf_env_bool("STRATA_QSA_ZS_PF_U16", false);
    f.pf_hc_upmix_q8 = pf_env_bool("STRATA_PF_HC_UPMIX_Q8", false);
    f.pf_w8i8_kgrp_force_sm89 = pf_env_bool("STRATA_PF_W8I8_KGRP_FORCE_SM89", false);
    f.pf_gemm_w8a8_on = pf_env_i64("STRATA_PF_GEMM_W8A8", 0) > 0;
    const int64_t kcache = pf_env_i64("STRATA_PF_W8I8_KGRP_CACHE_MIB", 0);
    f.pf_w8i8_kgrp_cache_mib = (kcache > 0) ? kcache : 0;
    const int64_t krsv = pf_env_i64("STRATA_PF_W8I8_KGRP_RESERVE_MIB", 1024);
    f.pf_w8i8_kgrp_reserve_mib = (krsv >= 0) ? krsv : 1024;
    const int64_t dm_min = pf_env_i64("STRATA_PF_DM16_MIN_T", 256);
    f.pf_dm16_min_t = (dm_min >= 0) ? dm_min : 256;
    const int64_t pf_cg = pf_env_i64("STRATA_PF_CUDA_GRAPH", 0);
    f.pf_cuda_graph = (pf_cg > 0) ? pf_cg : 0;
    f.pf_cuda_graph_cap = std::clamp<int64_t>(pf_env_i64("STRATA_PF_CUDA_GRAPH_CAP", 60), 1, 256);
    f.pf_cuda_graph_max_mib = std::clamp<int64_t>(pf_env_i64("STRATA_PF_CUDA_GRAPH_MAX_MIB", 48), 4, 256);
    f.pf_cuda_graph_min_free_mib = std::clamp<int64_t>(pf_env_i64("STRATA_PF_CUDA_GRAPH_MIN_FREE_MIB", 700), 600, 4096);
    f.pf_moe_iq_i8_2cta = pf_env_bool("STRATA_PF_MOE_IQ_I8_2CTA", false);
    f.pf_skip_unread_l39 = pf_env_bool("STRATA_PF_SKIP_UNREAD_L39", false);
    f.prefill_tail_balance = pf_env_bool("STRATA_PREFILL_TAIL_BALANCE", false);
    {
        const char* rc_s = std::getenv("STRATA_PP4_RAMP_CHUNKS");
        if (rc_s != nullptr && rc_s[0] != '\0') {
            if (std::strcmp(rc_s, "true") == 0 || std::strcmp(rc_s, "TRUE") == 0 ||
                std::strcmp(rc_s, "on") == 0 || std::strcmp(rc_s, "ON") == 0) {
                f.pp4_ramp_chunks = 1;
            } else {
                const int64_t v = pf_env_i64("STRATA_PP4_RAMP_CHUNKS", 0);
                f.pp4_ramp_chunks = (v >= 2) ? 2 : (v == 1 ? 1 : 0);
            }
        }
    }
    f.pf_gdn_qkvz_bf16 = pf_env_bool("STRATA_PF_GDN_QKVZ_BF16", false);
    f.pf_gdn_qkvz_cat2 = pf_env_bool("STRATA_PF_GDN_QKVZ_CAT2", false);
    f.pf_gdn_ab_cat2 = pf_env_bool("STRATA_PF_GDN_AB_CAT2", false);
    f.pf_w8a8_fused = pf_env_bool("STRATA_PF_W8A8_FUSED", false);
    f.pf_qsa_qkv_cat3 = pf_env_bool("STRATA_PF_QSA_QKV_CAT3", false);
    f.pf_qsa_qkv_cat3_kgrp32 = pf_env_bool("STRATA_PF_QSA_QKV_CAT3_KGRP32", false);
    f.pf_hc_k256_prequant = pf_env_bool("STRATA_PF_HC_K256_PREQUANT", false);
    f.pf_hc_k256_fuse_inj = pf_env_bool("STRATA_PF_HC_K256_FUSE_INJ", false);
    f.pf_kgrp128_out_sm89 = pf_env_bool("STRATA_PF_KGRP128_OUT_SM89", false);
    {
        int64_t st = pf_env_i64("STRATA_PF_HC_STRIP", -1);
        if (st < 0) {
            if (pf_env_bool("STRATA_PF_HC_STRIP_512", false)) {
                st = 512;
            } else if (pf_env_bool("STRATA_PF_HC_STRIP_256", false)) {
                st = 256;
            } else {
                st = 0;
            }
        } else if (st == 1) {
            st = 512;
        }
        if (st >= 64) {
            f.pf_hc_strip = std::clamp<int64_t>(st & ~int64_t(63), 64, 2048);
        }
        const char* cw_s = std::getenv("STRATA_PF_HC_CAT_WDWI");
        if (cw_s != nullptr && cw_s[0] != '\0') {
            if (std::strcmp(cw_s, "true") == 0 || std::strcmp(cw_s, "TRUE") == 0 ||
                std::strcmp(cw_s, "on") == 0 || std::strcmp(cw_s, "ON") == 0) {
                f.pf_hc_cat_wdwi = 1;
            } else {
                const int64_t v = pf_env_i64("STRATA_PF_HC_CAT_WDWI", 0);
                f.pf_hc_cat_wdwi = (v >= 2) ? 2 : (v == 1 ? 1 : 0);
            }
        }
    }
    f.pf_zero_sync_s3 = pf_env_bool("STRATA_PF_ZERO_SYNC_S3", false);
    f.pf_draft_kv_uncap = pf_env_bool("STRATA_PF_DRAFT_KV_UNCAP", false);
    f.pf_async_ckpt_pinned = pf_env_bool("STRATA_PF_ASYNC_CKPT_PINNED", false);
    f.pf_exit_fuse_pack = pf_env_bool("STRATA_PF_EXIT_FUSE_PACK", false);
    return f;
}

inline std::mutex& pf_env_mu() noexcept {
    static std::mutex mu;
    return mu;
}

inline PrefillEnvFlags& pf_env_storage() noexcept {
    static PrefillEnvFlags g{};
    return g;
}

inline std::atomic<bool>& pf_env_inited() noexcept {
    static std::atomic<bool> inited{false};
    return inited;
}

using PlePreCloseFn = void (*)() noexcept;

inline std::atomic<PlePreCloseFn>& ple_pre_close_slot() noexcept {
    static std::atomic<PlePreCloseFn> fn{nullptr};
    return fn;
}

}  // namespace detail

inline const PrefillEnvFlags& prefill_env() noexcept {
    if (!detail::pf_env_inited().load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(detail::pf_env_mu());
        if (!detail::pf_env_inited().load(std::memory_order_relaxed)) {
            detail::pf_env_storage() = detail::load_prefill_env_flags();
            detail::pf_env_inited().store(true, std::memory_order_release);
        }
    }
    return detail::pf_env_storage();
}

inline void reset_prefill_env_for_tests() noexcept {
    std::lock_guard<std::mutex> lk(detail::pf_env_mu());
    detail::pf_env_storage() = detail::load_prefill_env_flags();
    detail::pf_env_inited().store(true, std::memory_order_release);
}

inline int64_t pf_w8a8_reserve_bytes() noexcept {
    constexpr int64_t kMaxReserveMib = int64_t(1) << 40;
    const int64_t mib = std::clamp<int64_t>(prefill_env().pf_w8a8_reserve_mib, 0, kMaxReserveMib);
    return static_cast<int64_t>(static_cast<uint64_t>(mib) << 20);
}

inline bool ple_vram_list_has_positive(const char* list) noexcept {
    if (list == nullptr || list[0] == '\0') return false;
    const char* p = list;
    while (*p != '\0') {
        while (*p == ' ' || *p == '\t' || *p == ',') ++p;
        if (*p == '\0') break;
        char* end = nullptr;
        const long long v = std::strtoll(p, &end, 10);
        if (end == p) {
            while (*p != '\0' && *p != ',') ++p;
            continue;
        }
        if (v > 0) return true;
        p = end;
    }
    return false;
}

/// Per-device persistent W8A8 dense weight cache telemetry (`gemm.cu:2461-2499`).
struct PfW8A8CacheTelemetry {
    uint64_t cached_entries = 0;
    uint64_t cached_bytes = 0;
    uint64_t reserve_skipped = 0;
    uint64_t reserve_skipped_bytes = 0;
    uint64_t budget_skipped = 0;
    uint64_t budget_skipped_bytes = 0;
    uint64_t capture_skipped = 0;
    uint64_t alloc_failed = 0;
    bool warned = false;
};

/// Record a W8A8 dense weight cache attempt on the current CUDA device and emit a one-time
/// per-device stderr warning if ANY matrix skips caching due to `free_vram <= entry_bytes + reserve`,
/// budget exhaustion, stream capture, or allocation failure.
void pf_w8a8_note_cache_attempt_agx(
    bool cached,
    bool cap_active,
    bool budget_ok,
    size_t entry_bytes,
    size_t free_vram,
    int64_t reserve_bytes,
    size_t cached_entries_now,
    int64_t cached_bytes_now) noexcept;

PfW8A8CacheTelemetry pf_w8a8_get_cache_telemetry_agx(int dev) noexcept;
void pf_w8a8_reset_cache_telemetry_agx(int dev = -1) noexcept;

/// Returns `wc_flag` (cudaHostAllocWriteCombined) iff `STRATA_DEC_HANDOFF_WC=1`, else 0.
inline unsigned dec_handoff_wc_flag_agx(unsigned wc_flag) noexcept {
    return prefill_env().dec_handoff_wc ? wc_flag : 0u;
}

/// Silicon-calibrated per-quant `min_cnt` for `STRATA_SM86_W64_EXACT_4CTA=2` (`mode=10`, `!tc_min_set`).
/// Pure host-testable policy: avoids launching wide 8-row TC tiles on cold m=1..3 IQ4_XS groups while
/// unlocking 0-reg-spill 4-CTA Q2_K at m>=2 and keeping Q4_K/Q5_K/Q6_K GU on faster DP4A (`9999`).
inline constexpr int sm86_w64_exact_4cta_min_cnt(
    int gu_type, int d_type, int64_t cap_entries, int upstream_min_cnt) noexcept {
    (void) d_type;
    (void) cap_entries;
    if (gu_type == 12 || gu_type == 13 || gu_type == 14) return 9999;  // Q4_K/Q5_K/Q6_K GU: DP4A faster on skewed decode
    if (gu_type == 10) return 2;                                       // Q2_K GU (0-reg-spill 4-CTA): beats DP4A from m>=2
    if (gu_type == 11 || gu_type == 23) return 4;                      // Q3_K & IQ4_XS GU: bucketed m>=4 beats m=1 & DP4A
    return upstream_min_cnt;
}

inline bool ple_vram_requested() noexcept {
    const auto& e = env();
    return e.ple_vram_cache_mib > 0 || e.ple_vram_per_gpu_mib > 0 ||
           ple_vram_list_has_positive(e.ple_vram_per_gpu_mib_list.c_str());
}

/// Register an Anti-Xid pre-close callback invoked by PleTable::close() strictly BEFORE
/// munmap() / file teardown so cudaHostUnregister always executes while host pages are mapped.
inline void ple_set_pre_close_hook(void (*fn)() noexcept) noexcept {
    detail::ple_pre_close_slot().store(fn, std::memory_order_release);
}

inline void ple_invoke_pre_close_hook() noexcept {
    if (auto fn = detail::ple_pre_close_slot().exchange(nullptr, std::memory_order_acq_rel)) {
        fn();
    }
}

/// Monotonic weight-mutation epoch shared header-only between LoRA in-place swap (`lora_agx.cpp`)
/// and the persistent W8I8 K_GRP=32 dense weight cache (`gemm_fp8_e4m3_agx.cu`). Zero link coupling.
inline std::atomic<uint64_t>& w8i8_kgrp_weight_epoch() noexcept {
    static std::atomic<uint64_t> epoch{1ull};
    return epoch;
}

inline void bump_w8i8_kgrp_weight_epoch() noexcept {
    w8i8_kgrp_weight_epoch().fetch_add(1ull, std::memory_order_acq_rel);
}

/// Optional boot-time sync callback for per-TU W64 TC `__constant__ int g_agx_w64_l2_ef`
/// (registered by `iq_kernels.cu` when `STRATA_VERIFY_MAX_T > 8`; zero link coupling on WT=8 builds).
using Sm86W64L2EfSyncFn = void (*)(int device) noexcept;

inline std::atomic<Sm86W64L2EfSyncFn>& sm86_w64_l2_ef_sync_slot() noexcept {
    static std::atomic<Sm86W64L2EfSyncFn> fn{nullptr};
    return fn;
}

inline void sm86_sync_w64_l2_ef_dev(int device) noexcept {
    if (auto fn = sm86_w64_l2_ef_sync_slot().load(std::memory_order_acquire)) {
        fn(device);
    }
}

namespace cuda {

/// 0-ULP bit-exact FP32 native BAR1-P2P 128-bit posted store (`st.global.cs.v4.u32`) +
/// local-VRAM multi-CTA arrival + single system release semaphore publish (`0` spills on sm_86/sm_89).
bool try_bar1_p2p_push_fp32_publish_agx(const float* src_fp32, float* peer_dst_fp32,
                                        int64_t n_elems, uint32_t* local_cta_ctr,
                                        uint32_t* peer_ready_sem, uint32_t gen,
                                        const uint32_t* d_abort, void* stream) noexcept;

/// 0-ULP bit-exact FP32 local-VRAM acquire semaphore wait + vectorized copy +
/// reverse `in_buf_free` credit publish (`0` spills on sm_86/sm_89).
bool try_bar1_p2p_wait_copy_fp32_agx(const uint32_t* local_ready_sem, uint32_t target_gen,
                                     const float* local_src_fp32, float* dst_fp32,
                                     int64_t n_elems, uint32_t* local_cta_ctr,
                                     uint32_t* prev_free_sem, uint32_t free_gen,
                                     const uint32_t* d_abort, uint32_t* d_fault,
                                     uint64_t timeout_ns, void* stream) noexcept;

}  // namespace cuda

}  // namespace strata::agx
