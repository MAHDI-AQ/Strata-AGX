#pragma once
// include/strata/agx/env.hpp - Centralized cached Strata-AGX environment switch registry.
//
// All optimization levers default to OFF (0) so unset environment matches upstream v0.2.42
// behavior cleanly. Read once into a process-lifetime struct (zero hot-path getenv calls).

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace strata::agx {

struct EnvFlags {
    // ---- Multi-GPU / Transfer / Graph ----
    bool     partial_p2p = false;          // STRATA_PARTIAL_P2P (opt-in per-pair partial P2P matrix)
    bool     p2p_hop_mask_set = false;     // true when STRATA_P2P_HOP_MASK is explicitly set in env
    uint32_t p2p_hop_mask = 0u;            // STRATA_P2P_HOP_MASK (bit 0: 0->1, 1: 1->2, 2: 2->3, 3: GroupMtp 3<->0)
    bool     x570_async_hop_overlap = false; // STRATA_X570_ASYNC_HOP_OVERLAP (opt-in asymmetric chipset micro-slice + priority arbiter)
    int      x570_hop_slice_mib = 4;       // STRATA_X570_HOP_SLICE_MIB (chipset micro-slice MiB, clamped 1..16, default 4)
    bool     segpool_v2 = false;           // STRATA_SEGPOOL_V2 (PinnedBounceRing 8x64 MiB non-P2P ring)
    bool dec_handoff_bf16 = false;         // STRATA_DEC_HANDOFF_BF16 / STRATA_QWEN4_DEC_HANDOFF_BF16
    bool dec_p2p_direct = false;           // STRATA_DEC_P2P_DIRECT (0-ULP FP32 overlapped R_+inj2_ push + fused bo_ BAR1-P2P epilogue)
    bool dec_p2p_direct_w32 = false;       // STRATA_DEC_P2P_DIRECT_W32 (opt-in 0-ULP FP32 BAR1-P2P decode handoff across T=1..32, G in {1,2}, default 0)
    uint64_t l2_persist_mib = 0;           // STRATA_L2_PERSIST_MIB (0=off; AD102/sm_80+ L2 persistence set-aside MiB, clamped <= persistingL2CacheMaxSize)
    bool l2_evict_last_hot = false;        // STRATA_L2_EVICT_LAST_HOT (0=off; zero-arena L2::evict_last + 128-SM saturated router & shared-expert kernels)
    int  graph_collapse_mode = 0;          // STRATA_GRAPH_KEY_COLLAPSE / STRATA_GRAPH_COLLAPSE (0=off, 1=collapse, 2=canonical uniform-width + MoE pad masking + cap=128)
    bool graph_collapse = false;           // true when graph_collapse_mode >= 1
    bool indirect_knapsack = false;        // STRATA_INDIRECT_KNAPSACK (opt-in double-buffered IndirectSlotMapDesc single-graph T<=16 knapsack, default 0)
    bool dynamic_pgroup = false;           // STRATA_DYNAMIC_PGROUP (opt-in dynamic PGroup re-partitioner harvesting idle GPUs, default 0)
    int  graph_lazy_capture_hits = 0;      // STRATA_GRAPH_LAZY_CAPTURE_HITS (0=off default, rec 12: run unseen partial-group deferred batch shapes eagerly until N hits)
    bool graph_coalesce = false;           // STRATA_GRAPH_COALESCE / STRATA_QWEN4_GRAPH_COALESCE
    int  batch_graph_cap = 0;              // STRATA_BATCH_GRAPH_CAP (0=default; raises Verifier batch LRU cap)
    bool gdn_pingpong = false;             // STRATA_GDN_PINGPONG (deprecated 1-release compatibility no-op)
    bool split_head_bm64_topk64 = false;   // STRATA_SPLIT_HEAD_BM64_TOPK64 (zero-DRAM fused BM=64 Top-64 + in-CTA penalty bitmap)
    bool split_head_bm64_grammar_mask = false; // STRATA_SPLIT_HEAD_BM64_GRAMMAR_MASK (in-CTA per-row penalties + post-</think> XGrammar bitmask)
    bool split_head_dist_topk = false;     // STRATA_SPLIT_HEAD_DIST_TOPK
    bool split_head_tp4 = false;           // STRATA_SPLIT_HEAD_TP4 (opt-in multi-GPU 2/3/4-way vocab-sharded LM head, default 0)
    bool split_head_tp4_mask_set = false;  // true when STRATA_SPLIT_HEAD_TP4_MASK is explicitly set in env
    uint32_t split_head_tp4_mask = 0x9u;   // STRATA_SPLIT_HEAD_TP4_MASK (default 0x9 = 2-way stage0+stage3; supports 0xD 3-way, 0xF 4-way)
    std::string split_head_tp4_rows;       // STRATA_SPLIT_HEAD_TP4_ROWS (optional 64-aligned row counts e.g. "100352:47616:100352")
    uint64_t split_head_tp4_min_free_mib = 900; // STRATA_SPLIT_HEAD_TP4_MIN_FREE_MIB (per-peer free VRAM floor safety clamp, default 900 MiB)
    bool split_head_flash_sampling = false; // STRATA_SPLIT_HEAD_FLASH_SAMPLING (opt-in 16 B/row zero-FP64 Gumbel-Max epilogue, default 0)
    bool split_head_planar_q6k = false;    // STRATA_SPLIT_HEAD_PLANAR_Q6K (opt-in in-place 16-row planar Q6_K hi4/lo2 exact 2-pass screening, default 0)
    bool split_head_tp2_wc_bridge = false; // STRATA_SPLIT_HEAD_TP2_WC_BRIDGE (opt-in fenced WC host bridge + 1-shot VRAM pull for non-P2P peers, default 0)
    std::string split_head_tp4_sync_mode;  // STRATA_SPLIT_HEAD_TP4_SYNC_MODE (events|sem|ll; default events)
    bool split_head_flash_spec_verify = false; // STRATA_SPLIT_HEAD_FLASH_SPEC_VERIFY (opt-in position-keyed exact Gumbel-Max speculative verify, default 0)
    bool group_dist_mtp = false;           // STRATA_GROUP_DIST_MTP / STRATA_GROUP_DISTRIBUTED_MTP
    uint32_t group_dist_mtp_exclude_mask = 0u; // STRATA_GROUP_DIST_MTP_EXCLUDE_DEVS (comma-separated CUDA device IDs excluded from peer MTP pools)
    bool piped_mtp_wide = false;           // STRATA_PIPED_MTP_WIDE (widen piped MTP group cap from 8 to 16 or kVerifyMaxT)
    int  piped_mtp_wide_cap = 0;           // effective cap for STRATA_PIPED_MTP_WIDE (0=off, 16=WT=16-safe default, 9..32=wide)
    bool t32_dense_exact_on = false;       // true when STRATA_T32_DENSE_EXACT parses to non-zero (1|2|3)
    bool piped_mtp_adaptive = false;       // STRATA_PIPED_MTP_ADAPTIVE_DEPTH (c-adaptive MTP/SAM depth)
    bool piped_mtp_adaptive_ema = false;   // STRATA_PIPED_MTP_ADAPTIVE_EMA (opt-in EMA calibrated MoE depth expansion under adaptive depth, default 0; 2=unlock WT=32 d=2 at c>8)
    int  piped_mtp_adaptive_ema_mode = 0;  // 0=off, 1=T<=16-capped legacy EMA, 2=WT=32 high-conc d=2 unlock
    bool piped_suffix = false;             // STRATA_PIPED_SUFFIX (ragged SAM packing + full-group blk.40 KV-only skip)
    bool gpu_sam_trie = false;             // STRATA_GPU_SAM_TRIE (<32 MiB GPU-resident lock-free rolling N-gram hash-trie)
    bool gpu_sam_per_slot_skip = false;    // STRATA_GPU_SAM_PER_SLOT_SKIP (per-slot blk.40 bypass on confident SAM hit; default 0, auto-ON with piped_suffix+gpu_sam_trie unless =0)
    bool gpu_sam_arctic_shared = false;    // STRATA_GPU_SAM_ARCTIC_SHARED (dual-tree local + tenant-isolated shared GPU SAM corpus inside 26 MiB arena, default 0)
    bool mtp_sam_direct_handoff = false;   // STRATA_MTP_SAM_DIRECT_HANDOFF (CUDA 12.4 CU_GRAPH_COND_TYPE_IF zero-sync SAM->blk.40 conditional skip, default 0)
    bool mtp_full_chain_graph = false;     // STRATA_MTP_FULL_CHAIN_GRAPH (multi-pool captured CU_GRAPH_COND_TYPE_IF SAM->WideLaunchBundle full-chain graph, default 0)
    bool jetspec_budget = false;           // STRATA_JETSPEC_BUDGET (MoE fanout-aware mixed SAM+MTP row budget inside WT=32, default 0)
    float verify_moe_trunc_tau = 0.0f;     // STRATA_VERIFY_MOE_TRUNC_TAU (in-graph adaptive MoE routing mask cutoff tau; 0.0=off, rec 0.12)
    bool mtp_reuse_qsa_index = false;      // STRATA_MTP_REUSE_QSA_INDEX (reuse step-0 QSA sparse indices across MTP draft steps 2..d, default 0)
    bool deferred_gpu_eos = false;         // STRATA_DEFERRED_GPU_EOS (1-step-deferred mapped pinned GPU multi-EOS check, default 0)
    bool mtp_chain_wide = false;           // STRATA_MTP_CHAIN_WIDE (packed WideLaunchBundle single-pass group MTP)
    bool mtp_merged_catchup_draft = false; // STRATA_MTP_MERGED_CATCHUP_DRAFT (merged single-pass blk.40 catch-up + draft-1, zero draft KV pollution)
    bool token_tree = false;               // STRATA_TOKEN_TREE (opt-in Ada/Ampere PP4 iso-budget token-tree verify + exact KL=0 tree rejection sampler)
    float token_tree_fork_thresh = 0.60f;  // STRATA_TOKEN_TREE_FORK_THRESH (confidence threshold [0.05..0.95] for iso-W root forking, default 0.60)
    bool token_tree_iso2 = false;          // STRATA_TOKEN_TREE_ISO2 (opt-in iso-budget 2-branch token-tree cascade, default 0)
    float token_tree_iso2_fork_thresh = 0.60f; // STRATA_TOKEN_TREE_ISO2_FORK_THRESH (confidence threshold [0.05..0.95] for iso2 root forking, default 0.60)
    int  spec_row_budget = 0;              // STRATA_SPEC_ROW_BUDGET (0=off; Bole/TreeWY knee-law ragged total batch row cap)
    bool entropy_draft_budget = false;     // STRATA_ENTROPY_DRAFT_BUDGET (opt-in entropy-gated dynamic 0..3 draft allocation)
    bool dec_short_batch_mma = false;      // STRATA_DEC_SHORT_BATCH_MMA (40/40 Q4_K_S + IQ3_S/IQ3_XXS short-batch m16n8k32 MoE)
    bool dec_short_batch_mma_ext = false;  // STRATA_DEC_SHORT_BATCH_MMA_EXT (sub-gate for Q2_K/Q3_K/IQ3_S/IQ3_XXS; unset follows master)
    int  dec_short_batch_mma_min = 2;      // STRATA_DEC_SHORT_BATCH_MMA_MIN (min active rows/expert for short-batch TC; 1..8)
    int  dec_short_batch_mma_min_entries = 0; // STRATA_DEC_SHORT_BATCH_MMA_MIN_ENTRIES (0=existing 16 floor; >0 skips short-batch TC below threshold)
    bool dec_cold_ef_gemv = false;         // STRATA_DEC_COLD_EF_GEMV (opt-in 0-VRAM L2::evict_first vectorized GEMV for cold Q4_K/IQ4_XS experts)
    bool dec_fuse_epilogue_q8 = false;     // STRATA_DEC_FUSE_EPILOGUE_Q8 (fused Top-8 + shared + HC residual + next-layer RMSNorm -> Q8_1, default 0)
    bool dec_qsa_gate_epilogue = false;    // STRATA_DEC_QSA_GATE_EPILOGUE (0-ULP fused QSA decode merge + FWHT256(ROT) + gate + warp-32 Q8_1, default 0)
    bool commit_qsa_chunk16 = false;       // STRATA_COMMIT_QSA_CHUNK16 (chunk QsaIndexerAppendGroups in slices of kMax=16 on commit, default 0)
    bool dec_qsa_batch_append = false;     // STRATA_DEC_QSA_BATCH_APPEND (batched Q4_0 KV append + chunked idx_snap multi + G==2 group-1 GDN Q8 fuse, default 0)
    bool dec_async_barrier_opt = false;    // STRATA_DEC_ASYNC_BARRIER_OPT (grouped dcommit, fused dc_save, LRU deferred eviction, mapped done-seq poll, SHM fflush skip, default 0)
    bool dc_direct_write = false;          // STRATA_DC_DIRECT_WRITE (0-ULP direct writes into dc_* in record_window, eliminating save_bm_ capture/launch, default 0)
    bool qsa_smem_carveout = false;        // STRATA_QSA_SMEM_CARVEOUT (100 KiB SMEM carveout on sm_80+ QSA decode attention)
    bool qsa_splitkv_worksteal = false;    // STRATA_QSA_SPLITKV_WORKSTEAL (LPT skew-resistant FlashDecoding Split-KV work-stealing)
    bool qsa_splitkv_worksteal_streamed_only = false; // STRATA_QSA_SPLITKV_WORKSTEAL_STREAMED_ONLY (0=all eligible paths, 1=streamed kv_mode==1 rg.ng>0 only)
    int  qsa_splitkv_worksteal_min_ctx = 0;           // STRATA_QSA_SPLITKV_WORKSTEAL_MIN_CTX (0=off, >0=require window max_pos >= N with 1-bit ws_long graph key)

    // ---- Prefill / Micro-Batch / BADMIT ----
    bool batch_admit = false;              // STRATA_BATCH_ADMIT (coalesced BADMIT/BGBD cohort admission)
    int  batch_admit_max = 8;              // STRATA_BATCH_ADMIT_MAX (max cohort size; 1..64)
    int  batch_admit_max_delta = 8704;     // STRATA_BATCH_ADMIT_MAX_DELTA / STRATA_BADMIT_COLD_MAX_DELTA / STRATA_QWEN4_BADMIT_COLD_MAX_DELTA
    bool badmit_conc_prefill = false;      // STRATA_BADMIT_CONC_PREFILL / STRATA_QWEN4_BADMIT_CONC_PREFILL
    int  badmit_cold_cap = 0;              // STRATA_BADMIT_COLD_CAP / STRATA_QWEN4_BADMIT_COLD_CAP
    bool badmit_piggyback_warm = false;    // STRATA_BADMIT_PIGGYBACK_WARM (zero-drain warm-delta <=1K piggybacked admission, default 0)
    int  badmit_piggyback_max_delta = 1024;// STRATA_BADMIT_PIGGYBACK_MAX_DELTA (max warm delta tokens for zero-drain piggyback, 64..2048)
    int  badmit_piggyback_rows = 16;       // STRATA_BADMIT_PIGGYBACK_ROWS (max prompt rows/window for piggybacking rd_on slots, 2..32)
    int  admit_decode_fair_steps = 0;      // STRATA_ADMIT_DECODE_FAIR_STEPS (0=off; force N pump() decode steps after admission before next try_next_line)
    bool slot_read_cold = false;           // STRATA_SLOT_READ_COLD (0=off; allow cold short text prompts rd_from=0 via slot_read with zero pipe_drain)
    bool mrope_decoupled_prefill = false;  // STRATA_MROPE_DECOUPLED_PREFILL (0=off; keep decode mrope_table()==nullptr + scalar mrope_delta, dedicated d_mrope_pf for prefill)
    bool badmit_async_prep = false;        // STRATA_BADMIT_ASYNC_PREP (0=off; async per-stage batched session_zero + event-fenced async MTP prefill inside BADMIT)
    bool contig_snapshot_clone = false;    // STRATA_CONTIG_SNAPSHOT_CLONE (0=off; 0.0%-decode-overhead immutable flat contiguous snapshot pool + 1-to-N uint4 multicast D2D clone)
    uint64_t contig_snapshot_pool_mib = 512;      // STRATA_CONTIG_SNAPSHOT_POOL_MIB (per-stage VRAM LRU budget MiB, default 512)
    uint64_t contig_snapshot_min_free_mib = 1200; // STRATA_CONTIG_SNAPSHOT_MIN_FREE_MIB (hard per-GPU free VRAM floor MiB, default 1200)
    int  contig_snapshot_min_prefix = 256;        // STRATA_CONTIG_SNAPSHOT_MIN_PREFIX (min shared prefix tokens to snapshot/clone, default 256)
    bool contig_snapshot_stream_st = true;        // STRATA_CONTIG_SNAPSHOT_STREAM_ST (1=st.global.cs streaming stores on multicast clone to protect L2 decode weights)
    bool pp4_group_balance = false;        // STRATA_PP4_GROUP_BALANCE / STRATA_QWEN4_PP4_GROUP_BALANCE
    bool pp4_micro_chunk = false;          // STRATA_PP4_MICRO_CHUNK
    bool disjoint_draft_scratch = false;   // STRATA_DISJOINT_DRAFT_SCRATCH
    bool pf_i8_2cta = false;               // STRATA_PF_MOE_I8_2CTA (40/40 Q4_K_S + IQ3_S INT8 TC prefill)
    bool marlin_repack = false;            // STRATA_MARLIN_REPACK (opt-in pack-trunk40 v2 Marlin TC pre-swizzle, default 0)
    bool pf_dm16_e4m3 = false;             // STRATA_PF_MOE_FP16_OUT (legacy alias: STRATA_PF_E4M3_DM16)
    bool pf_hc_imma = false;               // STRATA_PF_HC_IMMA
    bool pf_hc_down_silu_bf16 = false;     // STRATA_PF_HC_DOWN_SILU_BF16 (fused BF16->FP32 MMA + SiLU -> lo16 prefill HC down, default 0)
    bool pf_shexp_imma = false;            // STRATA_PF_SHEXP_IMMA
    bool pf_gdn_bf16out = false;           // STRATA_PF_GDN_BF16OUT / STRATA_GDN_BF16OUT
    bool gdn_tc_tiles4_fuse_norm = false;  // STRATA_GDN_TC_TILES4_FUSE_NORM (deadlock-free Last-Tile-Wins fused gdn_out_norm in TILES4=1 scan, default 0)
    bool gdn_kgrp128 = false;              // STRATA_GDN_KGRP128 (K_GRP=128 ssm_out IMMA, default 0)
    bool gdn_flashqla = false;             // STRATA_GDN_FLASHQLA (decoupled FP32 chunkwise GDN + fused epilogue, default 0)
    int  gdn_flashqla_v2 = 0;              // STRATA_GDN_FLASHQLA_V2 (0=off, 1=FP16-split, 2=BF16-split 64x128 ping-pong TC)
    bool gdn_replay_ssm = false;           // STRATA_GDN_REPLAY_SSM (CUDA-Graph-capturable ReplaySSM ring, default 0)
    int  gdn_replay_ssm_l = 0;             // STRATA_GDN_REPLAY_SSM_L (0=default/off, 8=compact FP32, 16=v1, 32=v2)
    int  gdn_state_bf16 = 0;               // STRATA_GDN_STATE_BF16 (0=off FP32, 1=bf16, 2=scaled_fp16+kahan)
    bool gdn_cow_fork = false;             // STRATA_GDN_COW_FORK (<0.2 ms GPU Copy-on-Write GDN state forking, default 0)
    uint64_t gdn_cow_pool_mib = 0;         // STRATA_GDN_COW_POOL_MIB (snapshot VRAM cap MiB for COW parent promotions; 0=default 64 MiB)
    bool gdn_dec_fuse_prep = false;        // STRATA_GDN_DEC_FUSE_PREP (fused GDN decode conv1d+SiLU+max-L2+ab+gate/beta, default 0)
    int  pf_w8i8_kgrp = 0;                 // STRATA_PF_W8I8_KGRP (0=off, 32/64/128)
    int64_t pf_w8a8_reserve_mib = 3072;    // STRATA_PF_W8A8_RESERVE_MIB (default 3072 MiB; upstream-identical)
    int  pf_p2p_direct = 0;                // STRATA_PF_P2P_DIRECT (0=off, 1=async p2p_stream BAR1 direct-store+sem, 2=zero-copy direct pack-push)
    int64_t bar1_p2p_sem_timeout_ms = 5000;// STRATA_BAR1_P2P_SEM_TIMEOUT_MS (watchdog timeout ms for BAR1-P2P semaphore waits)
    bool pf_async_ckpt = false;            // STRATA_PF_ASYNC_CKPT (opt-in async non-blocking periodic checkpoints)

    // ---- PLE Hugepage RAM & Distributed Per-GPU Hot VRAM Cache ----
    bool     ple_hugepage_ram = false;     // STRATA_PLE_HUGEPAGE_RAM (2 MiB THP / 1 GiB hugetlb)
    bool     ple_gather_pool = false;      // STRATA_PLE_GATHER_POOL
    bool     ple_postops_fast = false;     // STRATA_PLE_POSTOPS_COALESCED_24CTA (legacy aliases: STRATA_PLE_POSTOPS_FAST, STRATA_QWEN4_PLE_POSTOPS_FAST)
    bool     ple_history_rewind = false;   // STRATA_PLE_HISTORY_REWIND (0-ULP 1-row PLE norm capture + rewind commit, 8/9 dc_hist VRAM savings, default 0)
    uint64_t ple_vram_cache_mib = 0;       // STRATA_PLE_VRAM_CACHE_MIB (total or per-GPU budget; 0=off)
    uint64_t ple_vram_per_gpu_mib = 0;     // STRATA_PLE_VRAM_PER_GPU_MIB (explicit per-GPU distributed BF16 PLE MiB)
    std::string ple_vram_per_gpu_mib_list; // STRATA_PLE_VRAM_PER_GPU_MIB_LIST (asymmetric comma-separated MiB/GPU, 0=skip)
    uint64_t ple_vram_reserve_mib = 0;     // STRATA_PLE_VRAM_RESERVE_MIB (free-VRAM safety floor MiB; >=1200 default)
    bool     ple_vram_distributed = true;  // STRATA_PLE_VRAM_DISTRIBUTED (default 1 when cache > 0: shard across all stages)
    bool     ple_early_stage = false;      // STRATA_PLE_EARLY_STAGE (opt-in pre-graph PLE staging & wait_flag_ge bypass, default 0)

    // ---- PEFT Static LoRA & Vision Bypass ----
    bool lora_static_merge_q8 = true;      // STRATA_LORA_STATIC_MERGE_Q8 (active when --lora is passed)
    bool lora_fast_bf16 = true;            // STRATA_LORA_FAST_BF16
    bool lora_promote_q8 = true;           // STRATA_LORA_PROMOTE_Q8

    // ---- KV Lifecycle / NVMe Delta V2 / SharedKvPool ----
    bool nvme_persist = false;             // STRATA_NVME_PERSIST
    bool nvme_delta_v2 = false;            // STRATA_NVME_DELTA_V2
    bool nvme_delta_v3 = false;            // STRATA_NVME_DELTA_V3
    bool shared_kv_batch_prep = false;     // STRATA_SHARED_KV_BATCH_PREP
    bool shared_kv_prefix_epoch = false;   // STRATA_SHARED_KV_PREFIX_EPOCH
    bool kv_radix_cow = false;             // STRATA_KV_RADIX_COW (zero-copy shared-prefix radix-COW KV pool)
    bool merkle_cursor = false;            // STRATA_MERKLE_CURSOR
    bool async_park_worker = false;        // STRATA_PARK_SLOT_ASYNC
    bool kv_gdn_lookahead_prefetch = false; // STRATA_KV_GDN_LOOKAHEAD_PREFETCH (3-GDN-layer lookahead PCIe KV prefetch, default 0)
    uint64_t kv_prefetch_staging_mib = 64;  // STRATA_KV_PREFETCH_STAGING_MIB (double-buffered VRAM staging budget/GPU, default 64)
    uint64_t kv_prefetch_pinned_ring_mib = 16; // STRATA_KV_PREFETCH_PINNED_RING_MIB (WSL2 /dev/dxg small pinned ring, default 16, <=32)
    int  kv_prefetch_recency_blocks = 16;   // STRATA_KV_PREFETCH_RECENCY_BLOCKS (sliding-window recency blocks unioned with Top-K)
    int  kv_turboquant = 0;                // STRATA_KV_TURBOQUANT (0=off, 1=TQ4_prod, 2=TQ4_mse, 3=TQ35_prod, 4=TQ3_prod, 5=TQ4_qjl, 6=TQ3_mse)

    // ---- Decode Kernels (GDN / QSA / HC) ----
    bool qsa_idx_fp8 = false;              // STRATA_QSA_IDX_FP8 (deprecated 1-release compatibility no-op)
    int  qsa_indexer_tc = 0;               // STRATA_QSA_INDEXER_TC (0=off, 1=INT8 TC+Bitonic+ExactRescore, 2=sm_89 FP8 E4M3 TC+Bitonic+ExactRescore, 3=INT8 TC+Bitonic fast, 4=FP8 E4M3 TC+Bitonic fast)
    int  qsa_indexer_tc_zeroshadow = 0;    // STRATA_QSA_INDEXER_TC_INPLACE (legacy: STRATA_QSA_INDEXER_TC_ZEROSHADOW; 0=off, 1=in-place INT8 K_GRP=32, 2=in-place FP16)
    bool qsa_zs_pf_tiled = false;          // STRATA_QSA_INPLACE_PF_TILED (legacy: STRATA_QSA_ZS_PF_TILED; QM=32 tiled in-place INT8/FP16 prefill block scorer)
    bool qsa_topk_gvr = false;             // STRATA_QSA_TOPK_GVR
    bool hc_wide_fused = false;            // STRATA_HC_WIDE_FUSED
    bool shm_token_ring = false;           // STRATA_SHM_TOKEN_RING (lock-free SPSC SHM token ring, default 0)
    bool ruling4_filter = false;           // STRATA_AGX_ARCH_DEFAULTS_FILTER (legacy: STRATA_AGX_RULING4; keeps upstream nv_defaults_test intact)

    // ---- Vision Zero-Copy Shared-Memory & CUDA IPC Transport ----
    bool vision_shm_ipc = false;           // STRATA_VISION_SHM_IPC (opt-in zero-copy POSIX shm / memfd ring)
    bool vision_cuda_ipc = false;          // STRATA_VISION_CUDA_IPC (opt-in same-GPU cudaIpcMemHandle_t fast path)
    bool vision_shm_full_crc = false;      // STRATA_VISION_SHM_FULL_CRC (opt-in full-payload CRC32 verification)

    // ---- Non-ECC GDDR6X VRAM Integrity Guard (Layers 1 & 2, opt-in default=0) ----
    bool        vram_integrity_canary = false;  // STRATA_VRAM_INTEGRITY_CANARY (0=off, 1=quiescent CRC32 + canary pages + NaN pinpoint)
    int         vram_canary_interval_s = 90;    // STRATA_VRAM_CANARY_INTERVAL_S (quiescent sweep interval seconds, default 90)
    std::string vram_corruption_report_path;    // STRATA_VRAM_CORRUPTION_REPORT_PATH (default /run/strata-vram-corruption.json)

    // ---- Per-Device Async Park Ring, Image-Aware SLRU, Ratio-of-Sums Governor, BurstEdit (opt-in default=0) ----
    bool        park_per_device_ring = false;       // STRATA_PARK_PER_DEVICE_RING (per-device VRAM ring + non-blocking D2H, default 0)
    std::string park_ring_mib_by_dev;               // STRATA_PARK_RING_MIB_BY_DEV (e.g. "512,256,256,512"; empty = default 256 MiB/dev when active)
    std::string park_ring_floor_mib_by_dev;         // STRATA_PARK_RING_FLOOR_MIB_BY_DEV (default "600,1200,600,600" MiB free floor per dev)
    bool        contig_snapshot_image_keys = false; // STRATA_CONTIG_SNAPSHOT_IMAGE_KEYS (image-span digest prefix keys + mRoPE delta, default 0)
    bool        ratio_of_sums_governor = false;     // STRATA_RATIO_OF_SUMS_GOVERNOR (unbiased decaying ratio-of-sums + capture guard + context routing, default 0)
    bool        burst_edit = false;                 // STRATA_BURST_EDIT (OpenAI prediction shadow view for SuffixDrafter, default 0)

    // ---- Dormant Silicon & Microarchitectural Levers (opt-in default=0) ----
    int         mtp_24_sparse = 0;            // STRATA_MTP_24_SPARSE (0=off, 1=Wanda W4A8 2:4, 2=Mag W4A8 2:4, 3=Wanda INT8 2:4, 4=Mag INT8 2:4, 5=W24C collector)
    std::string mtp_24_calib_path;            // STRATA_MTP_24_CALIB_PATH (optional activation-norm calibration file for Wanda 2:4)
    int         qsa_coarse_s4 = 0;            // STRATA_QSA_COARSE_S4 (0=off, 1=INT4 m8n8k32.s4 Stage-1 + exact Stage-2 rescore)
    int         qsa_coarse_s4_oversample = 4; // STRATA_QSA_COARSE_S4_OVERSAMPLE (coarse candidate multiplier, 2..8, default 4)
    int         vit_fp8_tc = 0;               // STRATA_VIT_FP8_TC (0=off, 1=sm_89 FP8 E4M3 per-tensor, 2=per-row dynamic, 3=K_GRP=128 block-scaled QMMA)
    int         vit_fp8_protect_ends = 0;            // STRATA_VIT_FP8_PROTECT_ENDS (0=off, 1=blk.0+26, 2=blk.0+26+mm.0+mm.2, 3=blk.0+1+25+26+mm.0+mm.2)
    bool        base2_ex2_sfu = false;        // STRATA_BASE2_EX2_SFU (base-2 MUFU.EX2 + audited MUFU.TANH SFU offload)
    bool        const_ldc_lut = false;        // STRATA_CONST_LDC_LUT (warp-uniform __constant__ LDC 1-cycle LUT broadcasts)
    bool        short_mma_ovlp_mode = false;        // STRATA_MOE_SHORT_MMA_OVLP_MODE (legacy: STRATA_VULCAN_TRIPLE_PIPE; 2/3-stage LOP3+PRMT || IMMA || LDGSTS overlap)
    bool        l2_persist_split = false;           // STRATA_L2_PERSIST_SPLIT (legacy: STRATA_VULCAN_L2_PERSIST; partition-aware GA102 <=2.8 MiB / AD102 48-54 MiB L2)
    int         l2_persist_split_mib = 0;           // STRATA_L2_PERSIST_SPLIT_MIB (legacy: STRATA_VULCAN_L2_PERSIST_MIB; 0=arch auto ceiling, >0 explicit MiB)
    bool        vision_tex_hw = false;              // STRATA_VISION_TEX_HW (NVDEC nvJPEG + TEX cudaTextureObject_t zero-SM 1440p prep)
    bool        dma_ce = false;                     // STRATA_VISION_DMA_CE (legacy: STRATA_VULCAN_DMA_CE; dedicated DMA Copy Engine async stream routing)
    int         dma_ce_min_kib = 64;                // STRATA_VISION_DMA_CE_MIN_KIB (legacy: STRATA_VULCAN_DMA_CE_MIN_KIB; crossover KiB, 16..4096, default 64)

    // ---- Zero-Copy Parallel Shared-Memory Grammar Bitmask Pool (opt-in default=0) ----
    bool        shm_grammar_mask = false;           // STRATA_SHM_GRAMMAR_MASK (zero-copy slotted SHM grammar mask exchange, default 0)
    int         shm_grammar_mask_max_slots = 64;    // STRATA_SHM_GRAMMAR_MASK_MAX_SLOTS (default 64, clamped 1..64)
    int         shm_grammar_mask_max_rows = 8;      // STRATA_SHM_GRAMMAR_MASK_MAX_ROWS (default 8, clamped 1..32)
    int         shm_grammar_mask_threads = 0;       // STRATA_SHM_GRAMMAR_MASK_THREADS (0=auto, clamped 0..32)

    // ---- Trunk Kernel Vectorization, RMSNorm-Reorder & Commit Fusion (opt-in default=0) ----
    bool        pf_mhc_rmsnorm_reorder = false;      // STRATA_PF_MHC_RMSNORM_REORDER (4-stream load-folded BF16 TC down+inj skipping xn16 DRAM traffic)
    bool        gdn_y_f16_norm_i8 = false;           // STRATA_GDN_Y_F16_NORM_I8 (fused GDN out-norm -> W8A8 X_i8/X_sc + clamped FP16 y reader)
    bool        pf_producer_epilogue_i8 = false;     // STRATA_PF_PRODUCER_EPILOGUE_I8 (producer-epilogue activation INT8 quantization side-table)
    bool        qsa_dec_q4_vec128 = false;           // STRATA_QSA_DEC_Q4_VEC128 (0 B ptxas reg-spill 9x LDG.E.128 + lop3.b32 Q4_0 decode attention chunk kernel)
    bool        qsa_worksteal_t32 = false;           // STRATA_QSA_WORKSTEAL_T32 (lift wide QSA rows & worksteal row limit from 16 to 32)
    bool        qsa_fuse_post_qkv = false;           // STRATA_QSA_FUSE_POST_QKV (single-launch Q/KV RMSNorm + RoPE + FWHT256 post-QKV fusion)
    bool        gdn_groups_w64_cs = false;           // STRATA_GDN_GROUPS_W64_CS (0-barrier 512*G-CTA grouped GDN decode with st.global.cs.f32 commit)
    bool        hc_soa128_wide = false;              // STRATA_HC_SOA128_WIDE (single-weight-read T=9..32 SoA128 wide HC up/down kernels, 0 B reg-spill)
    bool        bf16_hmma_wide = false;              // STRATA_BF16_HMMA_WIDE (single-pass 3-term FP32-accurate BF16 HMMA.16816 for T=5..32 PLE/QSA/GDN/Router, default 0)
    bool        fuse_commit_mega = false;            // STRATA_FUSE_COMMIT_MEGA (single-launch per-GPU heterogeneous stage commit mega-kernel)

    // ---- Zero-Stall Cohort Admission, MTP Ring & Vision Pack (opt-in default=0) ----
    bool        badmit_subcohort_stream = false;    // STRATA_BADMIT_SUBCOHORT_STREAM (stream-release BADM per sub-wave + pump interleave, default 0)
    int         badmit_subcohort_size = 8;          // STRATA_BADMIT_SUBCOHORT_SIZE (slots per streamed sub-wave, default 8, clamped 1..64)
    bool        slot_read_cold_nodrain = false;     // STRATA_SLOT_READ_COLD_NODRAIN (exempt cold short slot_read=1 from pipe_drain under strict invariants, default 0)
    bool        badmit_mtp_ring_async = false;      // STRATA_BADMIT_MTP_RING_ASYNC (2-slot event-fenced async MTP bounce ring during BADMIT, default 0)
    bool        contig_snapshot_mtp = false;        // STRATA_CONTIG_SNAPSHOT_MTP (snapshot & multicast blk.40 MTP KV alongside trunk prefix, default 0)
    bool        bgeni_binary_ipc = false;           // STRATA_VISION_IPC_BINARY (legacy: STRATA_BGENI_BINARY_IPC; binary int32 LE BGENIB framing for vision requests)
    bool        badmit_vision_pack = false;         // STRATA_BADMIT_VISION_PACK (dedicated vision-only BADMIT BGBDI cohort packing, default 0)
    int         badmit_vision_pack_max = 4;         // STRATA_BADMIT_VISION_PACK_MAX (max packed vision tickets per BADMIT cohort, default 4, clamped 1..16)

    // ---- Prefill GDN/P2P, Unified L2 Arbiter & Vision Graph Pipeline (opt-in default=0) ----
    bool        gdn_tc_fp16_cross = false;           // STRATA_GDN_TC_FP16_CROSS (2x-rate FP16-acc cross-terms w/ per-k16 FP32 fold, default 0)
    bool        gdn_tc_base2_ex2 = false;            // STRATA_GDN_TC_BASE2_EX2 (base-2 MUFU.EX2 + rcp.approx.ftz in GDN TC prep, default 0)
    bool        l2_mtp_dense_pin = false;            // STRATA_L2_MTP_DENSE_PIN (unified L2 arbiter + contiguous MTP dense_ L2 pin, default 0)
    bool        pf_p2p_pieced_dma_ce = false;        // STRATA_PF_P2P_PIECED_DMA_CE (early-queued 4x-pieced DMA CE P2P prefill handoff, default 0)
    bool        vit_cuda_graph = false;              // STRATA_VIT_CUDA_GRAPH (fixed-res ViT CUDA Graph capture + ULDC freq LUT, default 0)
    bool        vision_zero_copy_out = false;        // STRATA_VISION_ZERO_COPY_OUT (CUDA-IPC-only + pinned SHM D2H zero-copy ViT output, default 0)
    int         vision_pipeline_depth = 1;           // STRATA_VISION_PIPELINE_DEPTH (1=serial default, 2=double-buffered decode/TEX || ViT overlap)

    // ---- Async Decoupled Park / Evict / L3 NVMe KV Offload Pipeline (opt-in default=0) ----
    bool        park_async_pipeline = false;         // STRATA_PARK_ASYNC_PIPELINE (decoupled async park/evict/NVMe KV offload pipeline, default 0)
    int         park_spill_queue_depth = 4;          // STRATA_PARK_SPILL_QUEUE_DEPTH (bounded async L2->L3 NVMe KV offload queue depth, 1..16, default 4)
    uint64_t    park_host_slab_mib = 0;              // STRATA_PARK_HOST_SLAB_MIB (pre-touched cross-platform host slab pool MiB, default 0)
    bool        park_host_nt_copy = false;           // STRATA_PARK_HOST_NT_COPY (runtime-gated AVX2 non-temporal host copy >=256 KiB, default 0)
    bool        park_cold_spill_defer = false;       // STRATA_PARK_COLD_SPILL_DEFER (defer eager L3 NVMe KV offload for cold 1-token prompts, default 0)
};

/// Process-lifetime cached AGX flags (initialized on first call; reloadable in unit tests via reset_env()).
const EnvFlags& env() noexcept;

/// Force re-reading environment variables (intended for unit tests only).
void reset_env_for_tests() noexcept;

/// Arch defaults filter seam called via 1-line hook in src/core/nv_defaults.cpp.
/// Active when STRATA_AGX_ARCH_DEFAULTS_FILTER=1 (legacy alias: STRATA_AGX_RULING4=1) is set.
void filter_nv_defaults(std::vector<std::pair<std::string, std::string>>& t, int major, int minor);

}  // namespace strata::agx
