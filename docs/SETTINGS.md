# Engine settings

<!-- Generated from terminal/data/settings-register.json by tools/settings_register.py --docs. Do not edit by hand; change the register. -->

The engine reads its settings from environment variables whose names start with `STRATA_`. The Terminal and the app choose what
your hardware needs, so most people never set one. This page lists the ones meant for people: switches that are off until you
turn them on, and switches that take a newer default back to the earlier behaviour. The other settings are for measuring and
debugging and are kept in `terminal/data/settings-register.json`.

A number or a word is set like any environment variable, for example `STRATA_KVA=1`. In the Terminal, `strata launch --set NAME=value`
puts it in the model's run configuration.

## Switches you can turn on (974)

Off unless you set them. The last column says where each one is described.

| Setting | Value | Applies to | Described in |
|---|---|---|---|
| `STRATA_ADAPTIVE_BYIELD` | number | NVIDIA | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md) |
| `STRATA_ADAPT_FETCH_MIN` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_ADAPT_OVERLAP` | text | NVIDIA and AMD | [OLDER_GPUS.md](OLDER_GPUS.md), [DETAILS.md](DETAILS.md), [SECOND_GPU.md](SECOND_GPU.md) |
| `STRATA_ALLOW_PIPED_MTP` | text | NVIDIA and AMD | - |
| `STRATA_AMD_COMMUNITY_TUNING` | on / off | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_AMPERE_SM86_STAGE` | number | NVIDIA | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md) |
| `STRATA_ARENA_COPY_REGISTER` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_ARENA_FALLBACK_RESIDENT` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_ARENA_MMAP` | on / off | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md), [README.md](bench-results/2026-10-03-community-2x-mi50/README.md) |
| `STRATA_ARENA_PIN_GIB` | on / off | NVIDIA and AMD, Intel Arc | [BATCHING.md](BATCHING.md), [DETAILS.md](DETAILS.md), [SECOND_GPU.md](SECOND_GPU.md) |
| `STRATA_ARENA_RAM_WAIT_S` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_ARGMAX_MULTI` | number | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md) |
| `STRATA_ARGMAX_ROWS_SM70` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_ASYNC_BASE_SAVE` | on / off | NVIDIA | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md) |
| `STRATA_ASYNC_STAGE_WAIT` | number | NVIDIA and AMD | [AGENTS.md](../AGENTS.md) |
| `STRATA_ATTN_NOSPLIT_MIN_CHUNKS` | number | NVIDIA and AMD | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [AGENTS.md](../AGENTS.md) |
| `STRATA_ATTN_PRE75` | on / off | NVIDIA and AMD, Intel Arc | [OLDER_GPUS.md](OLDER_GPUS.md), [NVIDIA_V100.md](NVIDIA_V100.md), [README.md](bench-results/2026-10-04-rdna2-pre75-attention/README.md) |
| `STRATA_ATTN_PRE75_SLOTS` | number | NVIDIA and AMD | - |
| `STRATA_ATTN_RS` | number | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_ATTN_SPLIT_HEAD` | number | NVIDIA and AMD | - |
| `STRATA_AUX_CPUS` | on / off | NVIDIA and AMD, Intel Arc | [INTEL.md](INTEL.md), [DETAILS.md](DETAILS.md) |
| `STRATA_AUX_STAGER` | number | NVIDIA and AMD, Intel Arc | [INTEL.md](INTEL.md), [DETAILS.md](DETAILS.md), [README.md](bench-results/2026-10-08-community-2x-rtx3080-20gb-ud-q4-k-xl-512k-pool/README.md) |
| `STRATA_BASE_CLONE_CACHE` | on / off | NVIDIA and AMD | - |
| `STRATA_BASE_CLONE_DIRECT` | on / off | NVIDIA and AMD | - |
| `STRATA_BATCH_ADMIT` | on / off | NVIDIA and AMD | [BATCHING.md](BATCHING.md), [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md), [2026-11-27-badmit-stage2.md](bench-results/2026-11-27-badmit-stage2.md) |
| `STRATA_BATCH_ADMIT_MAX` | number | NVIDIA and AMD | [BATCHING.md](BATCHING.md), [2026-11-27-badmit-stage2.md](bench-results/2026-11-27-badmit-stage2.md), [README.md](../README.md) |
| `STRATA_BATCH_ADMIT_MAX_DELTA` | number | NVIDIA and AMD | [BATCHING.md](BATCHING.md) |
| `STRATA_BATCH_ADMIT_WAKE` | on / off | NVIDIA and AMD | [RELEASE_NOTES_DRAFT.md](RELEASE_NOTES_DRAFT.md), [BATCHING.md](BATCHING.md), [README.md](../README.md) |
| `STRATA_BATCH_ASYNC_COMMIT` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_BATCH_DECODE_SHARE` | number | NVIDIA and AMD, Intel Arc | [QWEN4_35B.md](QWEN4_35B.md), [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [BATCHING.md](BATCHING.md) |
| `STRATA_BATCH_DOORBELL` | text | NVIDIA and AMD | - |
| `STRATA_BATCH_FIXED_GRAPH` | number | NVIDIA and AMD | - |
| `STRATA_BATCH_FIXED_GRAPH_BUCKETS` | on / off | NVIDIA and AMD | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md) |
| `STRATA_BATCH_GRAPH_CAP` | number | NVIDIA and AMD | [2026-11-27-badmit-stage2.md](bench-results/2026-11-27-badmit-stage2.md) |
| `STRATA_BATCH_GROUPS` | number | NVIDIA and AMD | - |
| `STRATA_BATCH_HANDOFF` | on / off | NVIDIA and AMD | - |
| `STRATA_BATCH_ITL_MIN_CHUNK` | number | NVIDIA and AMD | [BATCHING.md](BATCHING.md) |
| `STRATA_BATCH_ITL_TARGET_MS` | number | NVIDIA and AMD | [BATCHING.md](BATCHING.md) |
| `STRATA_BATCH_MTP` | on / off | NVIDIA and AMD, Intel Arc | [BATCHING.md](BATCHING.md), [INTEL.md](INTEL.md), [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md) |
| `STRATA_BATCH_MTP_ATTN_SLOTS` | number | NVIDIA and AMD | - |
| `STRATA_BATCH_MTP_FUSED` | number | NVIDIA and AMD | - |
| `STRATA_BATCH_MTP_MODE` | text | NVIDIA and AMD | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md) |
| `STRATA_BATCH_MTP_WIDE` | on / off | NVIDIA and AMD | - |
| `STRATA_BATCH_PLE_OVERLAP` | on / off | NVIDIA and AMD | - |
| `STRATA_BATCH_QSA_ATTN` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_BATCH_QSA_STREAM_OPT` | number | NVIDIA and AMD | - |
| `STRATA_BATCH_SIDE_MIXER` | on / off | NVIDIA and AMD | - |
| `STRATA_BATCH_WIDE_DF2` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_BATCH_YIELD_CHUNKS` | number | NVIDIA and AMD | [QWEN4_35B.md](QWEN4_35B.md), [BATCHING.md](BATCHING.md) |
| `STRATA_BOOT_WEIGHT_CRC` | on / off | NVIDIA and AMD | - |
| `STRATA_BOUNCE_RING_SLABS` | number | NVIDIA and AMD | - |
| `STRATA_BOUNCE_RING_SLAB_MIB` | number | NVIDIA and AMD | - |
| `STRATA_BW_Q4` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_BW_Q4_DF2_CHAIN_THRESH` | number | NVIDIA and AMD | - |
| `STRATA_BW_Q4_DF2_EXACT_HEAD` | text | NVIDIA and AMD | - |
| `STRATA_BW_Q4_EXACT` | on / off | NVIDIA and AMD | - |
| `STRATA_BW_Q4_WIN_NS` | on / off | NVIDIA and AMD | - |
| `STRATA_BYIELD_SUBCHUNK` | number | NVIDIA and AMD | - |
| `STRATA_CACHE_DIR` | on / off | Intel Arc | [INTEL_INT8_EXPERTS.md](INTEL_INT8_EXPERTS.md) |
| `STRATA_CACHE_MESSAGE_BOUNDARY` | number | NVIDIA and AMD, Intel Arc | [MESSAGE_BOUNDARY_CACHE.md](MESSAGE_BOUNDARY_CACHE.md), [PROMPT_CACHE_TAIL.md](PROMPT_CACHE_TAIL.md) |
| `STRATA_CKPT_ASYNC` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_CKPT_REREAD` | on / off | NVIDIA and AMD, Intel Arc | [KVA.md](KVA.md), [PROMPT_CACHE_TAIL.md](PROMPT_CACHE_TAIL.md) |
| `STRATA_CKPT_THREADS` | on / off | NVIDIA and AMD | [BATCHING.md](BATCHING.md) |
| `STRATA_CKPT_VRAM_SLOTS` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_COLD_OVERLAP` | number | NVIDIA and AMD | [release-notes-0.2.0.md](release-notes-0.2.0.md), [DETAILS.md](DETAILS.md) |
| `STRATA_COLD_TRACE` | on / off | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_CONC_SUBCHUNK` | number | NVIDIA and AMD | [AGENTS.md](../AGENTS.md) |
| `STRATA_CONVERSATION_CACHE_DIR` | on / off | NVIDIA and AMD | [README.md](../README.md) |
| `STRATA_CONV_ADMIT_GDSF` | on / off | NVIDIA and AMD | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md) |
| `STRATA_CONV_CACHE_MEM_FLOOR` | on / off | NVIDIA and AMD | [AGENTS.md](../AGENTS.md) |
| `STRATA_CONV_CKPT_POOL` | on / off | NVIDIA and AMD | - |
| `STRATA_CONV_JEMALLOC_PURGE` | on / off | NVIDIA and AMD | [AGENTS.md](../AGENTS.md) |
| `STRATA_CONV_MADV_DONTNEED` | on / off | NVIDIA and AMD | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [README.md](../README.md) |
| `STRATA_CONV_NOHUGEPAGE` | on / off | NVIDIA and AMD | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md), [AGENTS.md](../AGENTS.md) |
| `STRATA_CONV_NO_MLOCK` | on / off | NVIDIA and AMD | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [README.md](../README.md) |
| `STRATA_CONV_PARK_KEEP_CKPTS` | number | NVIDIA and AMD | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md) |
| `STRATA_CONV_RAM_BASE_DEDUP` | on / off | NVIDIA and AMD | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md) |
| `STRATA_CONV_RAM_CAP_GIB` | number | NVIDIA and AMD | - |
| `STRATA_COPY_ENGINE` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_COPY_HIP_PRIO` | number | NVIDIA and AMD | - |
| `STRATA_CUDA_PEER_P2P` | number | NVIDIA and AMD | - |
| `STRATA_CUDA_PEER_PINNED` | number | NVIDIA and AMD | - |
| `STRATA_CUDA_STACK_BYTES` | on / off | NVIDIA | - |
| `STRATA_DBG_GDN` | on / off | NVIDIA and AMD | [BATCHING.md](BATCHING.md) |
| `STRATA_DENSE_F32` | number | NVIDIA | [OLDER_GPUS.md](OLDER_GPUS.md), [COMMUNITY_BENCHMARKS.md](COMMUNITY_BENCHMARKS.md), [README.md](bench-results/2026-10-12-p40-sm61-kernels/README.md) |
| `STRATA_DENSE_I8_TC` | number | NVIDIA and AMD | - |
| `STRATA_DENSE_I8_TC_FUSE` | on / off | NVIDIA and AMD | - |
| `STRATA_DENSE_I8_TC_K512` | on / off | NVIDIA and AMD | - |
| `STRATA_DENSE_I8_TC_L2ACT` | on / off | NVIDIA and AMD | - |
| `STRATA_DENSE_I8_TC_Q8_ONLY` | number | NVIDIA and AMD | - |
| `STRATA_DENSE_MMQ` | on / off | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md), [AMD_HIP.md](AMD_HIP.md), [prefill-ab.md](bench-results/2026-10-05-community-gfx1151/prefill-ab.md) |
| `STRATA_DENSE_XMX` | on / off | Intel Arc | - |
| `STRATA_DEQUANT_SIDE` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_DETERMINISTIC` | on / off | NVIDIA and AMD | [DETERMINISTIC.md](DETERMINISTIC.md) |
| `STRATA_DF2_ATTN_SPLIT` | on / off | NVIDIA and AMD | - |
| `STRATA_DF2_BATCH_AUTO` | text | NVIDIA and AMD | - |
| `STRATA_DF2_GEMM_TC` | on / off | NVIDIA and AMD | - |
| `STRATA_DF2_KV_FUSE` | on / off | NVIDIA and AMD | - |
| `STRATA_DF2_MAX_ACTIVE_SLOTS` | text | NVIDIA and AMD | - |
| `STRATA_DF2_OVERLAP_CTX` | on / off | NVIDIA and AMD | - |
| `STRATA_DF2_SM120_GEMM` | on / off | NVIDIA and AMD | - |
| `STRATA_DISJOINT_ADAPT` | number | NVIDIA and AMD, Intel Arc | [DISJOINT_EXPERT_CACHE.md](DISJOINT_EXPERT_CACHE.md), [README.md](bench-results/2026-10-09-community-rtx-5080-4060ti-0.1.41/README.md) |
| `STRATA_DISTRIBUTED_MTP` | on / off | NVIDIA and AMD | - |
| `STRATA_DMA_BATCH` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [BATCHED_DMA.md](BATCHED_DMA.md) |
| `STRATA_DOWN_WS` | on / off | NVIDIA and AMD | [release-notes-0.2.7.md](release-notes-0.2.7.md), [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_DROP_GGUF_PAGECACHE` | number | NVIDIA and AMD | [AGENTS.md](../AGENTS.md) |
| `STRATA_DROP_STARTUP_MMAP` | number | NVIDIA and AMD | [AGENTS.md](../AGENTS.md) |
| `STRATA_DUMP_FIRST_LOGITS` | on / off | NVIDIA and AMD, Intel Arc | [DGX_SPARK_LINUX.md](DGX_SPARK_LINUX.md) |
| `STRATA_DUMP_MOE_INPUT` | text | NVIDIA and AMD | [NVFP4.md](NVFP4.md) |
| `STRATA_DYNAMIC_PREFILL` | on / off | NVIDIA and AMD | - |
| `STRATA_EMBED_IN_VRAM` | on / off | NVIDIA and AMD | - |
| `STRATA_EMBED_VRAM` | on / off | NVIDIA and AMD | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [DETAILS.md](DETAILS.md), [AGENTS.md](../AGENTS.md) |
| `STRATA_EP_MIRROR` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_EP_PREFILL_PUSH` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_EP_PREFILL_REDUCE` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_EVICT_VRAM_PAGE_CACHE` | on / off | NVIDIA and AMD | - |
| `STRATA_EXACT` | on / off | NVIDIA and AMD | - |
| `STRATA_EXCHANGE_ROTATE` | on / off | NVIDIA and AMD, Intel Arc, CPU | [EXCHANGE_ROTATION.md](EXCHANGE_ROTATION.md), [DETAILS.md](DETAILS.md), [README.md](bench-results/2026-10-06-community-rtxpro-v0140/README.md) |
| `STRATA_EXPDEC_MINB` | number | NVIDIA and AMD | [EXPERTDEC.md](EXPERTDEC.md) |
| `STRATA_EXPDEC_MINBLK` | number | NVIDIA and AMD | [EXPERTDEC.md](EXPERTDEC.md) |
| `STRATA_EXPDEC_RB` | number | NVIDIA and AMD | [EXPERTDEC.md](EXPERTDEC.md) |
| `STRATA_EXPERT_NIBBLE` | on / off | NVIDIA and AMD | [release-notes-0.2.7.md](release-notes-0.2.7.md), [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_EXPERT_NIBBLE_FMTS` | on / off | NVIDIA and AMD | [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_EXPERT_NIBBLE_RECHECK` | on / off | NVIDIA and AMD | [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_EXPERT_NIBBLE_SKIP` | on / off | NVIDIA and AMD | [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_EXPERT_V2K` | on / off | NVIDIA and AMD, Intel Arc | [QWEN36.md](QWEN36.md), [QUANTS.md](QUANTS.md) |
| `STRATA_EXP_MODE` | on / off | NVIDIA and AMD, Intel Arc | [QWEN4_35B.md](QWEN4_35B.md), [OLDER_GPUS.md](OLDER_GPUS.md), [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_F16_RANGE` | on / off | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md), [README.md](bench-results/2026-10-04-rdna2-fp16-prompt/README.md), [README.md](bench-results/2026-10-09-community-2x-rx-6900xt-0.1.41/README.md) |
| `STRATA_FETCH_THREADS` | number | NVIDIA and AMD, Intel Arc | [UNSLOTH_Q4.md](UNSLOTH_Q4.md) |
| `STRATA_FILE_CACHE_OLD_RULE` | on / off | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_FILE_RELEASE` | on / off | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md), [README.md](bench-results/2026-10-04-windows-mapped-release/README.md) |
| `STRATA_FILL_AHEAD` | number | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md) |
| `STRATA_FS_SLOTS` | number | NVIDIA and AMD | [BATCHING.md](BATCHING.md), [OLDER_GPUS.md](OLDER_GPUS.md), [DETAILS.md](DETAILS.md) |
| `STRATA_FUSED_ATTN` | on / off | NVIDIA and AMD | - |
| `STRATA_GDN_AB_OCC16` | on / off | NVIDIA and AMD | - |
| `STRATA_GDN_AB_SPLIT_T` | on / off | NVIDIA | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md) |
| `STRATA_GDN_CHUNK` | number | NVIDIA and AMD | [NVIDIA_V100.md](NVIDIA_V100.md), [GDN_CONTRACT.md](GDN_CONTRACT.md), [RESULTS.md](bench-results/2026-10-02-gdn-chunk/RESULTS.md) |
| `STRATA_GDN_DEFERRED` | on / off | NVIDIA and AMD | - |
| `STRATA_GDN_GROUPS_QFUSE_COMMIT` | on / off | NVIDIA | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md) |
| `STRATA_GDN_NORM_QFUSE` | number | NVIDIA and AMD | [AGENTS.md](../AGENTS.md) |
| `STRATA_GDN_NORM_WARP` | on / off | NVIDIA and AMD | - |
| `STRATA_GDN_PARK_BF16_LZ4` | on / off | NVIDIA and AMD | - |
| `STRATA_GDN_PARK_FP8` | on / off | NVIDIA and AMD | - |
| `STRATA_GDN_PIPELINE` | number | NVIDIA and AMD, Intel Arc | [GDN_CONTRACT.md](GDN_CONTRACT.md) |
| `STRATA_GDN_PIPE_T8` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_GDN_QKVZ` | number | NVIDIA and AMD | [AGENTS.md](../AGENTS.md) |
| `STRATA_GDN_REC_HEADS` | on / off | NVIDIA and AMD, Intel Arc | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_GDN_STEP_VEC128` | on / off | NVIDIA and AMD | - |
| `STRATA_GDN_TC_ANY_SMS` | number | NVIDIA and AMD | - |
| `STRATA_GDN_TC_TILES4` | on / off | NVIDIA and AMD | [README.md](../README.md) |
| `STRATA_GDN_TC_VEC128` | on / off | NVIDIA and AMD | - |
| `STRATA_GDN_W64_PIPE` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_GFX1030_EXP8` | text | AMD | - |
| `STRATA_GFX11_CHUNK` | on / off | AMD | - |
| `STRATA_GFX12_CHUNK` | text | AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_GFX12_RING` | on / off | AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_GFX906_ATTN_QUERY_SWIZZLE` | on / off | AMD | [AMD_HIP.md](AMD_HIP.md), [README.md](bench-results/2026-10-08-gfx906-qsa-query-swizzle/README.md) |
| `STRATA_GFX906_ATTN_REDUCE12` | on / off | AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_GRAPH_KEY_COLLAPSE` | number | NVIDIA and AMD | [README.md](../README.md) |
| `STRATA_GRAPH_S_TIERS` | number | NVIDIA and AMD | - |
| `STRATA_GREEN_PREFILL_MIN_TOKENS` | number | NVIDIA | [BATCHING.md](BATCHING.md) |
| `STRATA_GREEN_PREFILL_SMS` | number | NVIDIA | [BATCHING.md](BATCHING.md) |
| `STRATA_GROUP_SPREAD_MTP` | text | NVIDIA and AMD | - |
| `STRATA_GR_DOWN_LOWREG` | on / off | NVIDIA and AMD | - |
| `STRATA_GR_DOWN_NOSPILL` | on / off | NVIDIA and AMD | - |
| `STRATA_GR_DOWN_TG` | number | NVIDIA and AMD | [DGX_SPARK_LINUX.md](DGX_SPARK_LINUX.md), [DETAILS.md](DETAILS.md) |
| `STRATA_GR_FUSED` | on / off | NVIDIA and AMD, Intel Arc | [INTEL.md](INTEL.md), [README.md](bench-results/2026-12-05-community-rx-9070-xt-linux-hip/README.md) |
| `STRATA_GR_Q8_DOWN_MODE` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_GR_Q8_UP_COLS` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_GR_Q8_UP_MODE` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_GR_RDNA` | on / off | NVIDIA and AMD | - |
| `STRATA_GR_SMEM_SWIZZLE` | number | NVIDIA and AMD | - |
| `STRATA_GR_SPLIT` | on / off | AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_GR_UP_3CTA` | on / off | NVIDIA and AMD | - |
| `STRATA_GR_V70` | number | NVIDIA and AMD | [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_HALO_Q4` | text | NVIDIA and AMD | [QWEN4_35B.md](QWEN4_35B.md) |
| `STRATA_HALO_Q4_EXACT` | text | NVIDIA and AMD | [QWEN4_35B.md](QWEN4_35B.md) |
| `STRATA_HALO_Q4_MTP_VOCAB` | on / off | NVIDIA and AMD | - |
| `STRATA_HALO_Q4_PACK` | on / off | NVIDIA and AMD | - |
| `STRATA_HALO_Q4_PA_FAST` | on / off | AMD | - |
| `STRATA_HALO_Q4_PF_I8_NS` | on / off | AMD | - |
| `STRATA_HALO_Q4_PLD` | text | NVIDIA and AMD | - |
| `STRATA_HALO_Q4_PLE_SEED` | on / off | NVIDIA and AMD | - |
| `STRATA_HALO_Q4_RADIX_MAX_MP` | on / off | AMD | - |
| `STRATA_HALO_Q4_SCORES_MIN` | number | AMD | - |
| `STRATA_HALO_Q4_SCREEN` | on / off | NVIDIA and AMD | - |
| `STRATA_HALO_Q4_SCREEN_ROWS` | on / off | NVIDIA and AMD | - |
| `STRATA_HALO_Q4_SELECT_WMMA` | text | AMD | - |
| `STRATA_HALO_Q4_TWO_PASS_SB` | text | NVIDIA and AMD | - |
| `STRATA_HALO_SF4_TRUNK` | text | AMD | - |
| `STRATA_HANDOFF_BF16` | on / off | NVIDIA and AMD | - |
| `STRATA_HANDOFF_FP8` | on / off | NVIDIA and AMD | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md) |
| `STRATA_HANDOFF_FP8_ASYNC` | on / off | NVIDIA and AMD | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md) |
| `STRATA_HANDOFF_PACK_ASYNC` | on / off | NVIDIA and AMD | - |
| `STRATA_HANDOFF_PIPE` | number | NVIDIA and AMD | [BATCHING.md](BATCHING.md) |
| `STRATA_HC_BF16TC` | number | NVIDIA and AMD | - |
| `STRATA_HC_PERSIST` | number | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md), [README.md](bench-results/README.md), [README.md](bench-results/2026-10-12-hc-persist-gfx1030/README.md) |
| `STRATA_HC_Q8_BF16TC` | number | NVIDIA and AMD | - |
| `STRATA_HC_Q8_FAST` | text | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_HC_Q8_Q4` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_HC_Q8_TC` | number | NVIDIA and AMD | - |
| `STRATA_HC_Q8_UP_FAST` | number | NVIDIA and AMD | - |
| `STRATA_HC_REQ8` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_HC_SOA128` | text | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_HEAD_HOST` | on / off | NVIDIA and AMD | - |
| `STRATA_HEAD_WIDE2` | on / off | NVIDIA and AMD | - |
| `STRATA_HIPBLASLT_MOE_MIN_B` | number | AMD | - |
| `STRATA_HIPBLASLT_TUNING` | on / off | AMD, Intel Arc | [RADEON_780M.md](RADEON_780M.md), [AMD_HIP_PERFORMANCE.md](AMD_HIP_PERFORMANCE.md), [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_HIPBLASLT_VERBOSE` | text | AMD, Intel Arc | [AMD_HIP.md](AMD_HIP.md), [README.md](bench-results/2026-10-07-community-gfx1150/README.md), [README.md](bench-results/2026-10-03-community-r9700-windows/README.md) |
| `STRATA_HIP_ADAPT_KERNEL_COPY` | on / off | AMD, Intel Arc | [DETAILS.md](DETAILS.md), [AMD_HIP.md](AMD_HIP.md), [README.md](bench-results/2026-10-07-rdna2-qsa-select-simt/README.md) |
| `STRATA_HIP_DYNAMIC_QUEUES` | on / off | NVIDIA and AMD | - |
| `STRATA_HIP_GRAPH_1STREAM` | on / off | AMD | - |
| `STRATA_HIP_KV_FP8_SMALL` | on / off | AMD | [INKLING_KV.md](INKLING_KV.md) |
| `STRATA_HIP_MMVQ_IL` | number | NVIDIA and AMD | - |
| `STRATA_HIP_RDNA2_MOE` | on / off | AMD | - |
| `STRATA_HIP_ROUTER_OLD` | on / off | NVIDIA and AMD, Intel Arc | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_HIP_WMMA_MIN_Q` | number | AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_HOST_CCD0_AFFINITY` | on / off | NVIDIA and AMD | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md) |
| `STRATA_HOST_CORE` | on / off | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md) |
| `STRATA_HY4_FLASH_GRAPHS` | number | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_PHASES` | on / off | NVIDIA and AMD | - |
| `STRATA_HY4_FLASH_VERIFY_PER_QUERY` | number | NVIDIA and AMD | - |
| `STRATA_HY4_PEER_XMX` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_HY4_RAM_GB` | number | NVIDIA and AMD | - |
| `STRATA_HY4_TAIL_SKIP` | number | NVIDIA and AMD | - |
| `STRATA_HY4_VRAM_GB` | number | NVIDIA and AMD | - |
| `STRATA_I8_DBG` | number | Intel Arc | [INTEL_INT8_EXPERTS.md](INTEL_INT8_EXPERTS.md) |
| `STRATA_I8_DEFER` | on / off | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_I8_GRF` | number | Intel Arc | [INTEL_INT8_EXPERTS.md](INTEL_INT8_EXPERTS.md) |
| `STRATA_I8_MT` | number | Intel Arc | [INTEL_INT8_EXPERTS.md](INTEL_INT8_EXPERTS.md) |
| `STRATA_I8_PASCAL_GRID` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_I8_WG` | number | Intel Arc | [INTEL_INT8_EXPERTS.md](INTEL_INT8_EXPERTS.md) |
| `STRATA_INK_5060TI_MACRO_BF16` | text | NVIDIA and AMD | - |
| `STRATA_INK_5090_DRAFTPOL_EXACT` | number | NVIDIA | - |
| `STRATA_INK_ATTN_PROBE` | on / off | NVIDIA and AMD | - |
| `STRATA_INK_ATTN_PROBE_DUMP` | on / off | NVIDIA and AMD | - |
| `STRATA_INK_ATTN_PROBE_DUMP_VISIT` | number | NVIDIA and AMD | - |
| `STRATA_INK_ATTN_PROBE_EVERY` | number | NVIDIA and AMD | - |
| `STRATA_INK_ATTN_PROBE_MAXREC` | number | NVIDIA and AMD | - |
| `STRATA_INK_ATTN_PROBE_MINCTX` | number | NVIDIA and AMD | - |
| `STRATA_INK_ATTN_PROBE_NEEDLE` | on / off | NVIDIA and AMD | - |
| `STRATA_INK_B70_KERNELS` | text | Intel Arc | - |
| `STRATA_INK_B70_TURBO` | text | NVIDIA and AMD, Intel Arc | - |
| `STRATA_INK_DF2_RING_PLAN` | on / off | NVIDIA and AMD | - |
| `STRATA_INK_DFLASH2_FORCE` | on / off | NVIDIA and AMD | [MODELS.md](MODELS.md) |
| `STRATA_INK_DYNAMIC_PINNED_MIB` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_INK_ELASTIC_1M` | text | NVIDIA and AMD | [INKLING_SM120.md](INKLING_SM120.md) |
| `STRATA_INK_ELASTIC_COMPACT_MAX_CTX` | number | NVIDIA and AMD | - |
| `STRATA_INK_ELASTIC_DRAFT_HOST_PCT` | number | NVIDIA and AMD | - |
| `STRATA_INK_ELASTIC_HEAT` | on / off | NVIDIA and AMD | - |
| `STRATA_INK_ELASTIC_HOST_GIB` | number | AMD | - |
| `STRATA_INK_FAST_KERNELS` | on / off | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_INK_GGUF_DP4A` | on / off | Intel Arc | - |
| `STRATA_INK_INTELARC` | text | Intel Arc | [INTEL_ARC.md](INTEL_ARC.md) |
| `STRATA_INK_INTELARC_BF16_SCONV` | on / off | Intel Arc | - |
| `STRATA_INK_INTELARC_BMG_FAST` | text | Intel Arc | - |
| `STRATA_INK_INTELARC_EXACT` | text | Intel Arc | - |
| `STRATA_INK_INTELARC_FP8_KV` | text | Intel Arc | - |
| `STRATA_INK_KV_FIRST` | on / off | NVIDIA and AMD | - |
| `STRATA_INK_KV_FLOOR_MIB` | number | AMD | - |
| `STRATA_INK_KV_K8V4` | on / off | NVIDIA and AMD | - |
| `STRATA_INK_KV_PREALLOC` | on / off | NVIDIA and AMD | [INKLING_KV.md](INKLING_KV.md) |
| `STRATA_INK_KV_RAM_MB` | number | NVIDIA and AMD | - |
| `STRATA_INK_KV_SSD_DIR` | on / off | NVIDIA and AMD | - |
| `STRATA_INK_M1_DNPF` | on / off | NVIDIA and AMD | - |
| `STRATA_INK_M5MAX` | on / off | Mac | - |
| `STRATA_INK_M5MAX_EXACT` | on / off | Mac | - |
| `STRATA_INK_MAX_PREFILL_CHUNK` | number | AMD | - |
| `STRATA_INK_NUMA` | on / off | NVIDIA and AMD | - |
| `STRATA_INK_PREFILL_CAP` | number | NVIDIA and AMD | - |
| `STRATA_INK_R9700` | text | AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_INK_R9700_ASYNC_CKPT` | text | AMD | - |
| `STRATA_INK_R9700_BSPEC_K` | text | AMD | - |
| `STRATA_INK_R9700_CAND` | on / off | AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_INK_R9700_CHUNK` | on / off | AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_INK_R9700_CODA_SF4` | text | AMD | - |
| `STRATA_INK_R9700_DF2_FAST` | on / off | AMD | - |
| `STRATA_INK_R9700_EXACT` | text | AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_INK_R9700_EXACT_CHUNK` | on / off | AMD | - |
| `STRATA_INK_R9700_FIXED_SWA` | text | AMD | - |
| `STRATA_INK_R9700_FP8_BLASLT` | number | AMD | - |
| `STRATA_INK_R9700_FP8_DECODE` | text | AMD | - |
| `STRATA_INK_R9700_FP8_MOE` | text | AMD | - |
| `STRATA_INK_R9700_FP8_TAIL` | number | AMD | - |
| `STRATA_INK_R9700_FP8_TAPS` | on / off | AMD | - |
| `STRATA_INK_R9700_FP8_TRUNK` | text | AMD | - |
| `STRATA_INK_R9700_FUSED_ATTN` | text | AMD | - |
| `STRATA_INK_R9700_GQA4` | text | AMD | - |
| `STRATA_INK_R9700_GRAPH_WARM` | on / off | AMD | - |
| `STRATA_INK_R9700_INT4_SCREEN` | number | AMD | - |
| `STRATA_INK_R9700_KCOAL_MOE` | text | AMD | - |
| `STRATA_INK_R9700_NT_MALL` | text | AMD | - |
| `STRATA_INK_R9700_PREWARM` | text | AMD | - |
| `STRATA_INK_R9700_Q4_SCREEN` | on / off | AMD | - |
| `STRATA_INK_R9700_Q8_TRUNK` | text | AMD | - |
| `STRATA_INK_R9700_SPEC` | text | AMD | - |
| `STRATA_INK_R9700_TGRAPH_WARM` | on / off | AMD | - |
| `STRATA_INK_R9700_TREE_FP8_MOE` | text | AMD | - |
| `STRATA_INK_RAM_CAP_MB` | number | NVIDIA and AMD | - |
| `STRATA_INK_SLOT_CACHE_MIB` | number | NVIDIA and AMD | - |
| `STRATA_INK_SM120_BEAM` | number | NVIDIA | - |
| `STRATA_INK_SM120_BSPEC_KD` | number | NVIDIA and AMD | - |
| `STRATA_INK_SM120_C64_DRAFT_K` | number | NVIDIA | - |
| `STRATA_INK_SM120_C64_TAIL_MODE` | number | NVIDIA and AMD | - |
| `STRATA_INK_SM120_CHAIN2` | on / off | NVIDIA and AMD | - |
| `STRATA_INK_SM120_CHAIN2_THR` | number | NVIDIA and AMD | - |
| `STRATA_INK_SM120_CHUNK` | number | NVIDIA and AMD | - |
| `STRATA_INK_SM120_EXACT` | text | NVIDIA | [INKLING_SM120.md](INKLING_SM120.md) |
| `STRATA_INK_SM120_M1_TC` | on / off | NVIDIA and AMD | - |
| `STRATA_INK_SM120_MACRO_BF16` | text | NVIDIA and AMD | - |
| `STRATA_INK_SM120_MAX_NODES` | number | NVIDIA | - |
| `STRATA_INK_SM120_MOE_FORCE` | on / off | NVIDIA | [INKLING_SM120.md](INKLING_SM120.md) |
| `STRATA_INK_SM120_MX8_TO_SF4` | on / off | NVIDIA and AMD | - |
| `STRATA_INK_SM120_PCIE_SHARE` | text | NVIDIA | - |
| `STRATA_INK_SM120_PF_MX8` | number | NVIDIA | - |
| `STRATA_INK_SM120_PLD` | on / off | NVIDIA and AMD | - |
| `STRATA_INK_SM120_PLD_MAX_M` | number | NVIDIA | - |
| `STRATA_INK_SM120_SF4_TRUNK` | number | NVIDIA | - |
| `STRATA_INK_SM120_SPEC_COST` | text | NVIDIA | - |
| `STRATA_INK_SM120_SPEC_PLAIN` | text | NVIDIA | - |
| `STRATA_INK_STRIXHALO` | on / off | AMD | - |
| `STRATA_INK_STRIXHALO_ASYNC_CKPT` | text | AMD | - |
| `STRATA_INK_STRIXHALO_C64` | text | AMD | - |
| `STRATA_INK_STRIXHALO_C64_K` | number | AMD | - |
| `STRATA_INK_STRIXHALO_C64_SPEC` | text | AMD | - |
| `STRATA_INK_STRIXHALO_CHUNK` | number | AMD | - |
| `STRATA_INK_STRIXHALO_EXACT` | text | AMD | - |
| `STRATA_INK_STRIXHALO_FLUSH` | number | AMD | - |
| `STRATA_INK_STRIXHALO_FP8_KV_C64` | text | AMD | - |
| `STRATA_INK_STRIXHALO_NT` | on / off | AMD | - |
| `STRATA_INK_STRIXHALO_PASS0_PRUNE` | text | AMD | - |
| `STRATA_INK_STRIXHALO_PASS0_SURVIVE` | number | AMD | - |
| `STRATA_INK_STRIXHALO_PF_I8` | text | AMD | - |
| `STRATA_INK_STRIXHALO_PF_IU4` | text | AMD | - |
| `STRATA_INK_STRIXHALO_PLD` | text | AMD | - |
| `STRATA_INK_STRIXHALO_SAMPLED_TREE` | text | AMD | - |
| `STRATA_INK_STRIXHALO_SCREEN_U4` | text | AMD | - |
| `STRATA_INK_STRIXHALO_SF4_TAPS` | on / off | AMD | - |
| `STRATA_INK_STRIXHALO_SLAB` | text | AMD | - |
| `STRATA_INK_STRIXHALO_SWA_FUSED` | on / off | AMD | - |
| `STRATA_INK_STRIXHALO_TREE16` | text | AMD | - |
| `STRATA_INK_STRIXHALO_TRI_ENGINE` | text | AMD | - |
| `STRATA_INK_STRIXHALO_TRUNK_Q8` | text | AMD | - |
| `STRATA_INK_STRIXHALO_TURBO` | text | AMD | - |
| `STRATA_INK_STRIXHALO_ZEN5` | text | AMD | - |
| `STRATA_INK_TAIL_SKIP` | on / off | NVIDIA and AMD, Intel Arc | [INTEL_ARC.md](INTEL_ARC.md), [INKLING_TURBO.md](INKLING_TURBO.md) |
| `STRATA_INK_TC_ATTN_DEPTH` | on / off | NVIDIA and AMD | [INKLING_SM120.md](INKLING_SM120.md) |
| `STRATA_INK_TC_ATTN_KV8` | on / off | NVIDIA and AMD | [INKLING_SM120.md](INKLING_SM120.md) |
| `STRATA_INK_TC_ATTN_NBUF` | on / off | NVIDIA and AMD | [INKLING_SM120.md](INKLING_SM120.md) |
| `STRATA_INK_TC_ATTN_SPLITS` | number | NVIDIA and AMD | - |
| `STRATA_INK_TOPUP_MAXB` | number | AMD | - |
| `STRATA_INK_TOPUP_MOE` | number | AMD | - |
| `STRATA_INK_VERIFY_SHARED_KV` | on / off | NVIDIA and AMD | - |
| `STRATA_INK_VERIFY_SHARED_ROWS` | number | NVIDIA and AMD | - |
| `STRATA_IO_PF_AHEAD` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_IO_PF_GATE` | number | NVIDIA and AMD | [release-notes-0.2.0.md](release-notes-0.2.0.md), [DETAILS.md](DETAILS.md) |
| `STRATA_IO_PF_GATE_LO` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_IO_PF_GATE_USEFUL` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_IO_PF_STAGE` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [README.md](bench-results/2026-10-08-community-rtx4090-iq3xxs-200k-ru/README.md), [README.md](bench-results/2026-10-08-community-rtx4090-iq3xxs-200k-code/README.md) |
| `STRATA_IO_PF_THREADS` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_IO_PREFETCH` | on / off | NVIDIA and AMD | [release-notes-0.2.1.md](release-notes-0.2.1.md), [RADEON_780M.md](RADEON_780M.md), [release-notes-0.2.0.md](release-notes-0.2.0.md) |
| `STRATA_IO_PREFETCH_DEPTH` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_IQ3S_MT1` | on / off | CPU | [DETAILS.md](DETAILS.md) |
| `STRATA_IQ3S_WIDE` | number | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_IQ3_SH9` | number | NVIDIA and AMD | - |
| `STRATA_IQ512_FUSED_MAX` | number | CPU | - |
| `STRATA_IQ_DECODE_FAST` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_IQ_DECODE_FAST_FMTS` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_IQ_STAGE_GRID` | on / off | NVIDIA and AMD, Intel Arc | [GYRO.md](GYRO.md), [release-notes-0.2.2.md](release-notes-0.2.2.md), [README.md](bench-results/2026-10-04-community-rx-6800-windows/README.md) |
| `STRATA_IQ_STAGE_TABLES` | on / off | NVIDIA and AMD | [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_KVA` | on / off | NVIDIA and AMD | [release-notes-0.2.7.md](release-notes-0.2.7.md), [KVA.md](KVA.md) |
| `STRATA_KVA_ANY_MODEL` | on / off | NVIDIA and AMD | [KVA.md](KVA.md) |
| `STRATA_KVA_CAPTURE` | on / off | NVIDIA and AMD | [KVA.md](KVA.md) |
| `STRATA_KVA_CAPTURE_FP32` | on / off | NVIDIA and AMD | [KVA.md](KVA.md) |
| `STRATA_KVA_GDN_NORM` | number | NVIDIA and AMD | [KVA.md](KVA.md) |
| `STRATA_KVA_MIN_PROMPT` | number | NVIDIA and AMD | [KVA.md](KVA.md) |
| `STRATA_KVA_MODE` | on / off | NVIDIA and AMD | [KVA.md](KVA.md) |
| `STRATA_KVA_ONLY` | on / off | NVIDIA and AMD | [KVA.md](KVA.md) |
| `STRATA_KVA_ORACLE` | on / off | NVIDIA and AMD | [KVA.md](KVA.md) |
| `STRATA_KVA_SKIP` | on / off | NVIDIA and AMD | [KVA.md](KVA.md) |
| `STRATA_KVA_SUFFIX` | number | NVIDIA and AMD | [KVA.md](KVA.md) |
| `STRATA_KV_GROW` | on / off | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md) |
| `STRATA_KV_GROW_HOLD` | number | NVIDIA and AMD | - |
| `STRATA_KV_HOST_FAST_INIT` | on / off | NVIDIA and AMD | - |
| `STRATA_KV_HOST_LAZY` | number | NVIDIA and AMD | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [README.md](../README.md), [AGENTS.md](../AGENTS.md) |
| `STRATA_KV_HOST_REGISTER` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_KV_HOST_SHRINK` | on / off | NVIDIA and AMD | - |
| `STRATA_KV_HOST_TRIM_IDLE` | on / off | NVIDIA and AMD | [AGENTS.md](../AGENTS.md) |
| `STRATA_KV_HOST_TRIM_IDLE_S` | number | NVIDIA and AMD | - |
| `STRATA_KV_HOST_TRIM_MAIN` | on / off | NVIDIA and AMD | - |
| `STRATA_KV_PARK_RING` | on / off | NVIDIA | [README.md](../README.md) |
| `STRATA_KV_PARTIAL_INVALIDATE` | number | NVIDIA and AMD | - |
| `STRATA_KV_PREFETCH` | number | NVIDIA and AMD, Intel Arc | [KV_PREFETCH.md](KV_PREFETCH.md), [README.md](bench-results/README.md), [README.md](bench-results/2026-10-06-community-rtx4090-opt-ins/README.md) |
| `STRATA_KV_RESOLVE_BATCH` | number | NVIDIA and AMD | [AGENTS.md](../AGENTS.md) |
| `STRATA_KV_ROT` | on / off | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md), [SPLIT_SERVE.md](SPLIT_SERVE.md) |
| `STRATA_KV_STAGE_LAZY` | on / off | NVIDIA and AMD | [AGENTS.md](../AGENTS.md) |
| `STRATA_KV_STAGE_SEL_GPU` | number | NVIDIA and AMD | [AGENTS.md](../AGENTS.md) |
| `STRATA_KV_STREAM_FAST` | number | NVIDIA and AMD | - |
| `STRATA_KV_STREAM_WIDE` | on / off | NVIDIA and AMD | [AGENTS.md](../AGENTS.md) |
| `STRATA_L2_PERSIST` | on / off | NVIDIA and AMD | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [README.md](../README.md) |
| `STRATA_L2_PERSIST_MIB` | number | NVIDIA and AMD | - |
| `STRATA_L32_KDA_SEQ` | number | Intel Arc | - |
| `STRATA_L32_MTP_ONLINE` | on / off | NVIDIA and AMD | - |
| `STRATA_L32_SEGMENTED` | on / off | NVIDIA and AMD | - |
| `STRATA_L32_SKIP_TAU` | number | NVIDIA and AMD | - |
| `STRATA_L3_PF` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [README.md](bench-results/2026-12-06-community-rx-6900-xt-qwen4-35b-a3b-q6k-384k/README.md) |
| `STRATA_L3_PF_TOP` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_LEND_MIRROR` | text | Intel Arc | [INTEL.md](INTEL.md), [INTEL_ARC.md](INTEL_ARC.md) |
| `STRATA_LM_BATCH_DENSE_PROJS` | on / off | NVIDIA and AMD | [RELEASE_NOTES_DRAFT.md](RELEASE_NOTES_DRAFT.md) |
| `STRATA_LM_FUSED_FO` | on / off | NVIDIA and AMD | - |
| `STRATA_LM_HANDOFF_BF16` | text | NVIDIA | [README.md](../README.md) |
| `STRATA_LM_HEAD_FP8` | on / off | NVIDIA and AMD | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md) |
| `STRATA_LM_HEAD_FP8_FAST` | on / off | NVIDIA and AMD | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md), [AGENTS.md](../AGENTS.md) |
| `STRATA_LM_HIP` | on / off | AMD | - |
| `STRATA_LM_RESIDENT_GPU_GROUP` | on / off | NVIDIA and AMD | [RELEASE_NOTES_DRAFT.md](RELEASE_NOTES_DRAFT.md) |
| `STRATA_LM_STAGE_R_VRAM` | on / off | NVIDIA and AMD | [RELEASE_NOTES_DRAFT.md](RELEASE_NOTES_DRAFT.md), [README.md](../README.md) |
| `STRATA_LOGITS_DUMP` | on / off | NVIDIA and AMD, Intel Arc | [KVA.md](KVA.md), [DETERMINISTIC.md](DETERMINISTIC.md) |
| `STRATA_LOGPOS_TOPK` | number | NVIDIA and AMD, Intel Arc | [UNSLOTH_Q4.md](UNSLOTH_Q4.md), [QUANTS.md](QUANTS.md), [README.md](bench-results/2026-10-03-v100-prompt-attn/README.md) |
| `STRATA_LOOKUP_MAX_T` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_LORA_FAST_BF16` | number | NVIDIA and AMD | - |
| `STRATA_LORA_STATIC_MERGE_Q8` | number | NVIDIA and AMD | - |
| `STRATA_MAIN_SS_AUTO_RELEASE` | number | NVIDIA | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md) |
| `STRATA_MEGAKERNEL` | number | NVIDIA and AMD | - |
| `STRATA_MEMORY_LIMIT_MIB` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_MERKLE_CACHE` | text | NVIDIA and AMD | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md), [README.md](../README.md) |
| `STRATA_MERKLE_CURSOR` | on / off | NVIDIA | - |
| `STRATA_METAL_ARENA_GB` | number | Mac | [MAC.md](MAC.md), [README_MAC-Metal.md](hy4-flash/README_MAC-Metal.md) |
| `STRATA_METAL_CONTIG` | number | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_EXP_CACHE_GB` | number | Mac | - |
| `STRATA_METAL_GYRO_TILES` | on / off | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_KEEP_FREE_GB` | number | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_KEEP_HOST_WEIGHTS` | on / off | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_KPROF` | number | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_LEAVE_SHARE` | number | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_MTP_CHAIN` | on / off | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_PROMPT` | on / off | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_PROMPT_CHUNK` | text | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_PROMPT_EXPERTS` | on / off | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_SEG_FILL` | text | Mac | - |
| `STRATA_METAL_STREAM` | on / off | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_TRACE` | on / off | Mac | [MAC.md](MAC.md) |
| `STRATA_METAL_WIRE_ARENA` | number | Mac | [MAC.md](MAC.md) |
| `STRATA_MIRROR_DROP_CACHE` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_MIRROR_MIB` | number | Intel Arc | [INTEL.md](INTEL.md), [INTEL_ARC.md](INTEL_ARC.md), [BUILD.md](bench-results/2026-10-05-community-arc-b65/BUILD.md) |
| `STRATA_MLOCK_CODE` | number | NVIDIA and AMD | [AGENTS.md](../AGENTS.md) |
| `STRATA_MMQ_GROUP_SORT` | text | NVIDIA and AMD | - |
| `STRATA_MMVQ_IL_89` | text | NVIDIA and AMD | [release-notes-0.2.7.md](release-notes-0.2.7.md), [DETAILS.md](DETAILS.md), [MMVQ_IL_TABLE.md](MMVQ_IL_TABLE.md) |
| `STRATA_MMVQ_IL_89_WIDE` | on / off | NVIDIA and AMD | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md), [README.md](../README.md) |
| `STRATA_MMVQ_IL_PF` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md), [MMVQ_IL_TABLE.md](MMVQ_IL_TABLE.md) |
| `STRATA_MMVQ_IL_ROWS` | on / off | NVIDIA and AMD | [MMVQ_IL_TABLE.md](MMVQ_IL_TABLE.md) |
| `STRATA_MMVQ_IL_V2` | on / off | NVIDIA and AMD | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md) |
| `STRATA_MMVQ_IL_V2_EXT` | on / off | NVIDIA | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md) |
| `STRATA_MMVQ_KREG` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_MMVQ_WIDE_32` | number | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_MOE_SH9` | text | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_MTP_2TIER_VOCAB` | on / off | NVIDIA and AMD | - |
| `STRATA_MTP_ATTN_CHUNK256` | number | NVIDIA and AMD | - |
| `STRATA_MTP_COND_GRAPH` | on / off | NVIDIA | - |
| `STRATA_MTP_CONF_TAU` | text | NVIDIA and AMD | - |
| `STRATA_MTP_DUAL_STREAM` | on / off | NVIDIA | - |
| `STRATA_MTP_FAST_PROB_SAMPLE` | on / off | NVIDIA | - |
| `STRATA_MTP_FUSED_CHAIN` | number | NVIDIA and AMD | - |
| `STRATA_MTP_FUSED_CHAIN_COUPLED` | number | NVIDIA and AMD | - |
| `STRATA_MTP_KEEP` | on / off | NVIDIA and AMD | [MULTI_GPU.md](MULTI_GPU.md) |
| `STRATA_MTP_KEPT_ROUND` | on / off | NVIDIA and AMD | - |
| `STRATA_MTP_KV_RING_TOKENS` | number | NVIDIA and AMD | - |
| `STRATA_MTP_KV_SINK_TOKENS` | number | NVIDIA and AMD | - |
| `STRATA_MTP_P2P_STREAM` | on / off | NVIDIA and AMD | - |
| `STRATA_MTP_PAIR_ADAPTIVE_NOUT` | number | NVIDIA and AMD | - |
| `STRATA_MTP_PAIR_T2` | number | NVIDIA and AMD | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md) |
| `STRATA_MTP_PAIR_T2_COUPLED` | on / off | NVIDIA | - |
| `STRATA_MTP_Q4_SHARED` | on / off | NVIDIA and AMD | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [README.md](../README.md), [AGENTS.md](../AGENTS.md) |
| `STRATA_MTP_Q8_SM60` | on / off | NVIDIA and AMD | [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_MTP_ROOM_MIN` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_MTP_STOCH_TAU` | text | NVIDIA and AMD | - |
| `STRATA_MTP_STOP_BOUND` | on / off | NVIDIA and AMD | - |
| `STRATA_MTP_T2_BATCH_KERNELS` | number | NVIDIA and AMD | [README.md](../README.md) |
| `STRATA_NATIVE_DENSE_ARENA` | text | NVIDIA and AMD | - |
| `STRATA_NATIVE_EMBED_FP8` | on / off | NVIDIA and AMD | - |
| `STRATA_NATIVE_HEAD_FP8` | on / off | NVIDIA and AMD | - |
| `STRATA_NIB_GU_PROTO` | number | NVIDIA and AMD | [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_NO_ARENA_THP` | on / off | NVIDIA and AMD, Intel Arc | [QWEN4_35B.md](QWEN4_35B.md), [TROUBLESHOOTING.md](TROUBLESHOOTING.md), [README.md](bench-results/2026-12-04-community-rtx-3090-qwen4-35b-a3b-ud-q4-k-xl/README.md) |
| `STRATA_NO_AVXVNNI` | on / off | CPU | [DETAILS.md](DETAILS.md) |
| `STRATA_NO_HOT_DEV_SYNC` | on / off | NVIDIA and AMD | - |
| `STRATA_NO_SOLO_BUFFERS` | on / off | NVIDIA and AMD | - |
| `STRATA_NO_TQ_KERNELS` | number | CPU | [GYRO.md](GYRO.md) |
| `STRATA_NUMA_ARENA` | on / off | NVIDIA and AMD, CPU | [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_NV8211` | text | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_NVFP4_DEC_SM120` | on / off | NVIDIA | - |
| `STRATA_NVME_DELTA_V2` | on / off | NVIDIA and AMD | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md) |
| `STRATA_NVME_ENGINE_IDLE_MS` | number | NVIDIA and AMD | - |
| `STRATA_NVME_FLUSH_MIN_DELTA_TOKENS` | number | NVIDIA and AMD | - |
| `STRATA_NVME_HYDRATE_PUSH` | on / off | NVIDIA and AMD | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [README.md](../README.md) |
| `STRATA_NVME_HYDRATE_THREADS` | number | NVIDIA and AMD | - |
| `STRATA_NVME_IDLE_FLUSH_MS` | number | NVIDIA and AMD | - |
| `STRATA_NVME_MAX_FILE_BYTES` | number | NVIDIA and AMD | - |
| `STRATA_NVME_PERSIST` | on / off | NVIDIA and AMD | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md), [README.md](../README.md) |
| `STRATA_NVME_PERSIST_DIR` | on / off | NVIDIA and AMD | [README.md](../README.md) |
| `STRATA_NVME_STREAM_HYDRATE` | on / off | NVIDIA and AMD | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md) |
| `STRATA_NVME_WRITE_QUEUE_MAX_MIB` | number | NVIDIA and AMD | - |
| `STRATA_NVME_WRITE_THREADS` | number | NVIDIA and AMD | - |
| `STRATA_NV_Q4` | on / off | NVIDIA and AMD | [QWEN4_35B.md](QWEN4_35B.md), [DETAILS.md](DETAILS.md) |
| `STRATA_NV_Q4_EXACT` | on / off | NVIDIA and AMD | - |
| `STRATA_OWNED_PRICE` | on / off | NVIDIA and AMD, Intel Arc | [INTEL.md](INTEL.md), [DETAILS.md](DETAILS.md) |
| `STRATA_PAIR_CHAIN_CTRL` | number | NVIDIA and AMD | - |
| `STRATA_PARALLEL_STAGE_PARK` | on / off | NVIDIA and AMD | [RELEASE_NOTES_DRAFT.md](RELEASE_NOTES_DRAFT.md), [README.md](../README.md) |
| `STRATA_PARK_ASYNC` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PARK_COPY_THREADS` | number | NVIDIA and AMD | - |
| `STRATA_PARK_HOST_MEMCPY` | on / off | NVIDIA and AMD | - |
| `STRATA_PARK_SLOT_ASYNC` | on / off | NVIDIA | - |
| `STRATA_PARK_STAGE_POOL` | number | NVIDIA and AMD | [AGENTS.md](../AGENTS.md) |
| `STRATA_PARK_STAGE_THREADS` | on / off | NVIDIA and AMD | [AGENTS.md](../AGENTS.md) |
| `STRATA_PARK_TRACE` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PARK_VRAM_MIB` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PARTIAL_PIN` | number | NVIDIA and AMD, Intel Arc | [UNSLOTH_Q4.md](UNSLOTH_Q4.md) |
| `STRATA_PARTIAL_PIN_GIB` | number | NVIDIA and AMD, Intel Arc | [UNSLOTH_Q4.md](UNSLOTH_Q4.md) |
| `STRATA_PATTN_SM60` | number | NVIDIA and AMD | [release-notes-0.2.7.md](release-notes-0.2.7.md), [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_PA_V2T` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PCIE_AUTO_CANON` | on / off | NVIDIA and AMD | - |
| `STRATA_PCIE_FAST_LINK` | text | NVIDIA and AMD | - |
| `STRATA_PCIE_FRAC_DEFAULT` | on / off | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md), [AMD_HIP.md](AMD_HIP.md), [README.md](bench-results/2026-11-14-rdna2-pcie-auto/README.md) |
| `STRATA_PCIE_K_RULE` | text | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PCIE_MIN1` | number | NVIDIA and AMD | [README.md](bench-results/2026-10-11-community-rtx3090-5600x-arena-pin-by-need/README.md) |
| `STRATA_PEER_AUTONOMOUS` | number | NVIDIA and AMD | [SECOND_GPU.md](SECOND_GPU.md) |
| `STRATA_PEER_AUTONOMOUS_FORCE` | on / off | NVIDIA and AMD | [SECOND_GPU.md](SECOND_GPU.md) |
| `STRATA_PEER_AUTONOMOUS_LOSSY` | on / off | NVIDIA and AMD | [SECOND_GPU.md](SECOND_GPU.md) |
| `STRATA_PEER_DIRECT_SIGNAL` | number | NVIDIA and AMD | [SECOND_GPU.md](SECOND_GPU.md) |
| `STRATA_PEER_HEAD_SPLIT` | text | NVIDIA | [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_PEER_NO_P2P` | number | NVIDIA and AMD | [SECOND_GPU.md](SECOND_GPU.md) |
| `STRATA_PENALTY_PROMPT` | on / off | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md) |
| `STRATA_PF_BATCH` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PF_BATCH_COPY` | number | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_PF_DENSE_FP4` | number | NVIDIA and AMD | - |
| `STRATA_PF_DMA_PAGEABLE` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_PF_FP8_AUTOTUNE` | on / off | NVIDIA and AMD | - |
| `STRATA_PF_FP8_FORCE_NO_ALGO` | number | NVIDIA and AMD | - |
| `STRATA_PF_FP8_FUSED_AMAX` | on / off | NVIDIA and AMD | - |
| `STRATA_PF_FP8_MIN_T` | number | NVIDIA and AMD | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md), [AGENTS.md](../AGENTS.md) |
| `STRATA_PF_FP8_PAD_ALIGN16` | on / off | NVIDIA and AMD | [RELEASE_NOTES_DRAFT.md](RELEASE_NOTES_DRAFT.md) |
| `STRATA_PF_FP8_PAD_SMALL_T` | on / off | NVIDIA and AMD | [AGENTS.md](../AGENTS.md) |
| `STRATA_PF_FP8_PAIR_TICKET` | number | NVIDIA and AMD | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md) |
| `STRATA_PF_FP8_PER_TOKEN` | number | NVIDIA and AMD | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md), [README.md](../README.md) |
| `STRATA_PF_FP8_SMALL_T_REUSE` | on / off | NVIDIA and AMD | [AGENTS.md](../AGENTS.md) |
| `STRATA_PF_FUSED_F16` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PF_FUSED_IQ2S` | text | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PF_FUSED_NATIVE` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_PF_FUSED_NT` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PF_FUSED_PER_FORMAT_OCC` | on / off | NVIDIA and AMD | - |
| `STRATA_PF_FUSED_Q2N` | on / off | NVIDIA and AMD | [release-notes-0.2.7.md](release-notes-0.2.7.md), [DETAILS.md](DETAILS.md) |
| `STRATA_PF_FUSED_SM75` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PF_FUSED_WS` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PF_FUSE_GATE_ATTN` | on / off | NVIDIA and AMD | - |
| `STRATA_PF_FUSE_INJECT` | on / off | NVIDIA | - |
| `STRATA_PF_GEMM_FUSED_SCALE_EPILOGUE` | on / off | NVIDIA and AMD | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md) |
| `STRATA_PF_GROUP_SCRATCH` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PF_GR_FUSED_UPMIX` | on / off | NVIDIA and AMD | - |
| `STRATA_PF_HCDOWN_CUDA` | on / off | NVIDIA | - |
| `STRATA_PF_HC_REGION` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PF_I8` | on / off | Intel Arc | [INTEL_INT8_EXPERTS.md](INTEL_INT8_EXPERTS.md) |
| `STRATA_PF_MOE_PREEMPT_NONPERSISTENT` | on / off | NVIDIA | - |
| `STRATA_PF_MXFP8` | number | NVIDIA and AMD | - |
| `STRATA_PF_MXFP8_CACHE_MIB` | number | NVIDIA and AMD | - |
| `STRATA_PF_MXFP8_HCDOWN` | on / off | NVIDIA and AMD | - |
| `STRATA_PF_MXFP8_IQD` | number | NVIDIA and AMD | - |
| `STRATA_PF_MXFP8_MIN_T` | number | NVIDIA and AMD | - |
| `STRATA_PF_MXFP8_MOE` | number | NVIDIA and AMD | - |
| `STRATA_PF_MXFP8_MOE_V2` | on / off | NVIDIA and AMD | - |
| `STRATA_PF_MXFP8_N512` | on / off | NVIDIA and AMD | - |
| `STRATA_PF_OWN_CHUNK` | number | NVIDIA and AMD | - |
| `STRATA_PF_P1A_FL3` | on / off | NVIDIA and AMD | - |
| `STRATA_PF_P1A_L2` | on / off | NVIDIA and AMD | - |
| `STRATA_PF_PEER_CPU` | number | NVIDIA and AMD | - |
| `STRATA_PF_R16` | on / off | NVIDIA | - |
| `STRATA_PF_RESIDENT_SMALL_T` | number | NVIDIA and AMD | [AGENTS.md](../AGENTS.md) |
| `STRATA_PF_SG_DOT` | on / off | NVIDIA | - |
| `STRATA_PF_SMALL_T_RESIDENT_STAGED` | on / off | NVIDIA and AMD | [AGENTS.md](../AGENTS.md) |
| `STRATA_PF_SMALL_T_RUN` | on / off | NVIDIA and AMD | [AGENTS.md](../AGENTS.md) |
| `STRATA_PF_SWITCH_MIN_T` | number | NVIDIA and AMD, Intel Arc | [AMD_HIP.md](AMD_HIP.md), [STRIX_HALO.md](STRIX_HALO.md), [README.md](bench-results/2026-10-09-community-strix-halo-laptop-70w/README.md) |
| `STRATA_PF_W8_CACHE` | text | NVIDIA and AMD | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md), [README.md](../README.md) |
| `STRATA_PF_W8_CACHE_MIB` | text | NVIDIA and AMD | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md), [AGENTS.md](../AGENTS.md) |
| `STRATA_PF_W8_FREEZE_ON_SERVE` | on / off | NVIDIA and AMD | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md) |
| `STRATA_PF_W8_MIN_WEIGHT_MIB` | number | NVIDIA and AMD | - |
| `STRATA_PF_W8_PER_ROW` | text | NVIDIA and AMD | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md) |
| `STRATA_PF_W8_SIZE_PRIORITY` | text | NVIDIA and AMD | - |
| `STRATA_PF_WMMA` | on / off | NVIDIA | [NVIDIA_V100.md](NVIDIA_V100.md), [README.md](bench-results/2026-10-07-v100-prompt-experts/README.md) |
| `STRATA_PF_WMMA2` | on / off | NVIDIA and AMD | [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_PICK_SLOT_GROUP_SPREAD` | on / off | NVIDIA and AMD | [AGENTS.md](../AGENTS.md) |
| `STRATA_PIN_BY_NEED` | on / off | NVIDIA and AMD | [DOCKER.md](DOCKER.md), [TERMINAL_LAUNCH.md](TERMINAL_LAUNCH.md), [DETAILS.md](DETAILS.md) |
| `STRATA_PIN_GUARD` | number | NVIDIA and AMD | [TROUBLESHOOTING.md](TROUBLESHOOTING.md) |
| `STRATA_PIN_RESERVE_GIB` | number | NVIDIA and AMD | [TROUBLESHOOTING.md](TROUBLESHOOTING.md) |
| `STRATA_PIPED_CONCURRENT` | text | NVIDIA and AMD | [QWEN4_35B.md](QWEN4_35B.md), [BATCHING.md](BATCHING.md), [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md) |
| `STRATA_PIPED_CONCURRENT_PRIO` | number | NVIDIA and AMD | [BATCHING.md](BATCHING.md) |
| `STRATA_PIPED_DECODE_MAX_MS` | number | NVIDIA and AMD | [BATCHING.md](BATCHING.md) |
| `STRATA_PIPED_DECODE_MIN_MS` | number | NVIDIA and AMD | [BATCHING.md](BATCHING.md) |
| `STRATA_PIPED_LAUNCH_FIRST` | on / off | NVIDIA and AMD | - |
| `STRATA_PIPED_MTP` | text | NVIDIA and AMD | [release-notes-0.2.7.md](release-notes-0.2.7.md), [BATCHING.md](BATCHING.md), [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md) |
| `STRATA_PIPED_MTP_ADAPTIVE_DEPTH` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md) |
| `STRATA_PIPED_READ_LEAD_IN_MIN_TOKENS` | number | NVIDIA and AMD | - |
| `STRATA_PIPED_READ_PIECE` | number | NVIDIA and AMD | [BATCHING.md](BATCHING.md) |
| `STRATA_PIPED_SUFFIX` | on / off | NVIDIA and AMD | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [DETAILS.md](DETAILS.md), [AGENTS.md](../AGENTS.md) |
| `STRATA_PIPELINE_AUTO` | text | NVIDIA and AMD, Intel Arc | [MULTI_GPU.md](MULTI_GPU.md) |
| `STRATA_PIPELINE_DEBUG` | on / off | NVIDIA and AMD, Intel Arc | [MULTI_GPU.md](MULTI_GPU.md) |
| `STRATA_PIPE_ADAPT_EVERY` | text | NVIDIA and AMD | [release-notes-0.2.7.md](release-notes-0.2.7.md), [BATCHING.md](BATCHING.md) |
| `STRATA_PIPE_BYIELD_NODRAIN` | on / off | NVIDIA and AMD | [BATCHING.md](BATCHING.md) |
| `STRATA_PLE_COMPACT` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md), [README.md](bench-results/2026-12-06-community-rx-6900-xt-qwen4-35b-a3b-q6k-384k/README.md) |
| `STRATA_PLE_COPY_STREAM` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md), [README.md](bench-results/2026-12-06-community-rx-6900-xt-qwen4-35b-a3b-q6k-384k/README.md) |
| `STRATA_PLE_GATHER_POOL` | on / off | NVIDIA and AMD | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md) |
| `STRATA_PLE_HUGEPAGE_RAM` | on / off | NVIDIA and AMD | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md) |
| `STRATA_POOL_CORES` | on / off | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md), [release-notes-0.2.2.md](release-notes-0.2.2.md) |
| `STRATA_POOL_STATIC` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PP4_FUSED_HANDOFF` | on / off | NVIDIA and AMD | - |
| `STRATA_PREFILL_ALWAYS_BORROW` | on / off | NVIDIA and AMD | - |
| `STRATA_PREFILL_AUTO_MAX` | number | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md) |
| `STRATA_PREFILL_BORROW` | on / off | NVIDIA, AMD | [STRIX_HALO_WINDOWS.md](STRIX_HALO_WINDOWS.md), [STRIX_HALO.md](STRIX_HALO.md) |
| `STRATA_PREFILL_CPU_SHARE_BATCH` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PREFILL_CPU_SHARE_MAX` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PREFILL_CPU_SHARE_NT` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PREFILL_DENSE_I8_TC` | number | NVIDIA and AMD | - |
| `STRATA_PREFILL_DISJOINT_DRAFT_SCRATCH` | on / off | NVIDIA and AMD | - |
| `STRATA_PREFILL_EQUAL` | text | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md), [README.md](bench-results/2026-10-08-community-2x-rtx3080-20gb-ud-q4-k-xl-512k-pool/README.md) |
| `STRATA_PREFILL_FIRST` | number | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_PREFILL_HELP` | number | NVIDIA and AMD, Intel Arc | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [BATCHING.md](BATCHING.md), [GYRO.md](GYRO.md) |
| `STRATA_PREFILL_HELP_FRAC` | number | NVIDIA and AMD, Intel Arc | [MULTI_GPU.md](MULTI_GPU.md) |
| `STRATA_PREFILL_HOST_PLAN` | on / off | NVIDIA and AMD | [release-notes-0.2.0.md](release-notes-0.2.0.md), [DETAILS.md](DETAILS.md) |
| `STRATA_PREFILL_ISSUER` | number | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md) |
| `STRATA_PREFILL_LAYER_MAJOR` | on / off | NVIDIA and AMD | [release-notes-0.2.7.md](release-notes-0.2.7.md) |
| `STRATA_PREFILL_LOW_PRIO` | number | NVIDIA and AMD | [AGENTS.md](../AGENTS.md) |
| `STRATA_PREFILL_MMQ` | number | NVIDIA and AMD, Intel Arc | [ORCA_Q4_K_S.md](ORCA_Q4_K_S.md), [release-notes-0.2.0.md](release-notes-0.2.0.md), [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_PREFILL_PIPE` | number | NVIDIA and AMD | [MULTI_GPU.md](MULTI_GPU.md) |
| `STRATA_PREFILL_RAM_RESERVE_MIB` | on / off | NVIDIA and AMD | - |
| `STRATA_PREFILL_ROUTED_STREAM` | text | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PREFILL_ROUTED_STREAM_DEPTH` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PREFILL_SLIM_WORKSPACE` | text | NVIDIA and AMD | - |
| `STRATA_PREFILL_SMALL_T_RESIDENT` | on / off | NVIDIA and AMD | - |
| `STRATA_PREFILL_STREAM_ALL` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_PREFILL_YIELD_TOKENS` | text | NVIDIA and AMD | - |
| `STRATA_PREFILL_YIELD_TOKENS_EXACT` | text | NVIDIA and AMD | - |
| `STRATA_PREFIX_AUTO_CKPT` | on / off | NVIDIA and AMD | - |
| `STRATA_PREFIX_COW` | on / off | NVIDIA and AMD | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md), [README.md](../README.md) |
| `STRATA_PRIMARY_DEVICE` | number | NVIDIA and AMD | [SECOND_GPU.md](SECOND_GPU.md) |
| `STRATA_PROMPT_ATTN_IMMA` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_PROMPT_ATTN_P2` | number | NVIDIA and AMD | - |
| `STRATA_PROMPT_ATTN_Q4_IMMA` | on / off | NVIDIA and AMD | [2026-11-28-phase3-q4-imma-rejected.md](bench-results/2026-11-28-phase3-q4-imma-rejected.md), [2026-11-28-phase3-final-qualification.md](bench-results/2026-11-28-phase3-final-qualification.md), [2026-11-28-phase3-kernels.md](bench-results/2026-11-28-phase3-kernels.md) |
| `STRATA_PROMPT_ATTN_SPLIT_KV` | number | NVIDIA and AMD | [AGENTS.md](../AGENTS.md) |
| `STRATA_PROMPT_ATTN_UNION` | number | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_PROMPT_DIRECT` | on / off | NVIDIA and AMD | [QUANTS.md](QUANTS.md) |
| `STRATA_PW_WITH_BATCH` | on / off | NVIDIA and AMD, Intel Arc | [INTEL.md](INTEL.md), [DETAILS.md](DETAILS.md) |
| `STRATA_Q2_BITPLANE` | on / off | CPU | [DETAILS.md](DETAILS.md), [README.md](bench-results/2026-10-09-community-rtx-5060-ti-e5-2680-v4/README.md) |
| `STRATA_Q36_CKPT_EVERY` | on / off | NVIDIA and AMD | - |
| `STRATA_Q36_CKPT_N` | on / off | NVIDIA and AMD | - |
| `STRATA_Q36_FIXED_SLOTS` | on / off | NVIDIA and AMD | [QWEN36.md](QWEN36.md) |
| `STRATA_Q36_MTP_SAMPLED` | on / off | NVIDIA and AMD | - |
| `STRATA_Q36_PEER_FIXED` | on / off | NVIDIA and AMD | - |
| `STRATA_Q36_PEER_SWAPS` | number | NVIDIA and AMD | - |
| `STRATA_Q36_PEER_SWAP_MIB` | number | NVIDIA and AMD | - |
| `STRATA_Q36_PEER_SWAP_QUIET` | on / off | NVIDIA and AMD | - |
| `STRATA_Q36_READ_WINDOWS` | number | NVIDIA and AMD | [QWEN36.md](QWEN36.md) |
| `STRATA_Q36_VERIFY` | on / off | NVIDIA and AMD | [QWEN36.md](QWEN36.md) |
| `STRATA_Q4S_EXACT` | on / off | NVIDIA and AMD, Intel Arc | - |
| `STRATA_Q4S_PCIE_TIER_KEEP_MIB` | number | NVIDIA and AMD | - |
| `STRATA_Q4S_PCIE_TIER_MIB` | number | NVIDIA and AMD | - |
| `STRATA_Q4_ARCH` | on / off | NVIDIA and AMD, Mac | - |
| `STRATA_Q4_ARCH_EXACT` | on / off | NVIDIA and AMD, Intel Arc | - |
| `STRATA_Q4_ASYNC_ELASTIC` | text | NVIDIA and AMD | - |
| `STRATA_Q4_BF16_GATES` | on / off | NVIDIA and AMD | - |
| `STRATA_Q4_CONST_LUT` | number | NVIDIA and AMD | - |
| `STRATA_Q4_DF2_VOCAB` | number | Intel Arc | - |
| `STRATA_Q4_DYN_DRAFT_K` | on / off | NVIDIA and AMD | - |
| `STRATA_Q4_D_DP4A` | number | NVIDIA and AMD | - |
| `STRATA_Q4_D_PDL` | on / off | NVIDIA and AMD | - |
| `STRATA_Q4_ELASTIC_IX` | on / off | NVIDIA and AMD | - |
| `STRATA_Q4_FORCE_CTX` | text | Intel Arc | - |
| `STRATA_Q4_GDN_FUSE_IN` | on / off | NVIDIA and AMD | - |
| `STRATA_Q4_GDN_FUSE_IN_EXACT` | on / off | NVIDIA and AMD | - |
| `STRATA_Q4_GDN_TC_NORM` | text | NVIDIA and AMD | - |
| `STRATA_Q4_GDN_TC_TILES` | number | NVIDIA and AMD | - |
| `STRATA_Q4_HC_BF16` | on / off | NVIDIA and AMD | - |
| `STRATA_Q4_HC_BF16_EXACT` | on / off | NVIDIA and AMD | - |
| `STRATA_Q4_HC_DPB` | number | NVIDIA and AMD | - |
| `STRATA_Q4_LAZY_MODULES` | text | NVIDIA and AMD | - |
| `STRATA_Q4_MOE_UNIFIED` | on / off | NVIDIA and AMD | - |
| `STRATA_Q4_MOE_UNIFIED_EXACT` | on / off | NVIDIA and AMD | - |
| `STRATA_Q4_MONOMOE` | on / off | NVIDIA and AMD | - |
| `STRATA_Q4_MONOMOE_EXACT` | on / off | NVIDIA and AMD | - |
| `STRATA_Q4_MORE_PREFETCH` | text | NVIDIA and AMD | - |
| `STRATA_Q4_MTP_BF16` | on / off | NVIDIA and AMD | - |
| `STRATA_Q4_MTP_F32` | on / off | NVIDIA and AMD | - |
| `STRATA_Q4_M_NORM_FUSE` | on / off | NVIDIA and AMD | - |
| `STRATA_Q4_NO_SCREEN` | on / off | NVIDIA and AMD | - |
| `STRATA_Q4_PACK_FORCE` | on / off | Intel Arc | - |
| `STRATA_Q4_PACK_S8` | on / off | NVIDIA and AMD | - |
| `STRATA_Q4_PF_I8_DENSE` | number | NVIDIA and AMD | - |
| `STRATA_Q4_PF_I8_MOE` | number | NVIDIA and AMD | - |
| `STRATA_Q4_PLE_BATCH` | on / off | NVIDIA and AMD | - |
| `STRATA_Q4_PLE_BATCH_EXACT` | on / off | NVIDIA and AMD | - |
| `STRATA_Q4_PLE_SPEC_BATCH` | text | NVIDIA and AMD | - |
| `STRATA_Q4_PROMPT_CKPT` | on / off | NVIDIA and AMD | - |
| `STRATA_Q4_SCRATCH_ALIAS` | on / off | NVIDIA and AMD | - |
| `STRATA_Q4_SCRATCH_ALIAS_EXACT` | on / off | NVIDIA and AMD | - |
| `STRATA_Q4_SCREEN_AUTO` | on / off | NVIDIA and AMD | - |
| `STRATA_Q4_SPECMOEOFF` | text | NVIDIA and AMD | - |
| `STRATA_Q4_SPECMOEOFF_EXACT` | on / off | NVIDIA and AMD | - |
| `STRATA_Q4_SPEC_GPU` | on / off | NVIDIA and AMD | - |
| `STRATA_Q4_STAGE_PROF` | on / off | Intel Arc | - |
| `STRATA_Q4_SUBLAYER_MEGA` | on / off | NVIDIA and AMD | - |
| `STRATA_Q4_SUBLAYER_MEGA_EXACT` | text | NVIDIA and AMD | - |
| `STRATA_Q6K_BM64_DEC` | on / off | NVIDIA and AMD | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md) |
| `STRATA_Q6_PLANAR` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_Q8_BM64_DEC` | on / off | NVIDIA and AMD | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md) |
| `STRATA_Q8_GATHER_WIDE` | on / off | NVIDIA | [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_Q8_INPLACE` | on / off | NVIDIA and AMD | [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_Q8_INPLACE_MIN_OUT` | number | NVIDIA and AMD | [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_Q8_SM60` | on / off | NVIDIA and AMD | [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_Q8_V70` | number | NVIDIA and AMD | [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_QSA_ATTN_BATCH64` | on / off | NVIDIA and AMD | - |
| `STRATA_QSA_ATTN_FAST` | number | NVIDIA and AMD | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [README.md](../README.md) |
| `STRATA_QSA_CLUSTER` | number | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md) |
| `STRATA_QSA_HALVE_SM89` | on / off | NVIDIA and AMD | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md) |
| `STRATA_QSA_IDX_FP16` | number | NVIDIA and AMD | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md), [AGENTS.md](../AGENTS.md) |
| `STRATA_QSA_IDX_FP8` | number | NVIDIA | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md) |
| `STRATA_QSA_K8V4_TC` | on / off | NVIDIA and AMD | - |
| `STRATA_QSA_LSA_SCAN` | on / off | NVIDIA and AMD | - |
| `STRATA_QSA_LSA_SCAN_EXACT` | text | NVIDIA and AMD | - |
| `STRATA_QSA_MERGE_SPLIT_MIN` | number | NVIDIA and AMD | - |
| `STRATA_QSA_PA_V3` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_QSA_PROMPT_ATTN_POW2` | on / off | NVIDIA and AMD | - |
| `STRATA_QSA_PROMPT_ATTN_SHARED_KV` | on / off | NVIDIA and AMD | - |
| `STRATA_QSA_Q4_COALESCE` | on / off | NVIDIA and AMD | - |
| `STRATA_QSA_ROWS_RUNS` | on / off | NVIDIA and AMD | [AGENTS.md](../AGENTS.md) |
| `STRATA_QSA_SCORES_META_RUN_SHARE` | number | NVIDIA and AMD | - |
| `STRATA_QSA_SCORES_TRANSPOSED` | text | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_QSA_SHARED_PREFIX_DEDUP` | number | NVIDIA | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md) |
| `STRATA_QSA_SLOT_RESOLVE` | on / off | NVIDIA and AMD | - |
| `STRATA_QSA_SPLIT_ATTN` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_QSA_SPLIT_MAX_SP` | number | NVIDIA and AMD | - |
| `STRATA_QSA_TAU_PRUNE` | on / off | NVIDIA and AMD | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md) |
| `STRATA_QSA_TOPK_GVR` | number | NVIDIA | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md) |
| `STRATA_QSA_TOPK_REG_NOSPILL` | on / off | NVIDIA and AMD | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md) |
| `STRATA_QSA_TOPK_SCAN` | text | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_QSA_TP_SCORE1_4CTA` | on / off | NVIDIA and AMD | - |
| `STRATA_QSA_VERIFY_SHARE` | on / off | NVIDIA and AMD | - |
| `STRATA_QSA_VERIFY_SHARE_EXACT` | text | NVIDIA and AMD | - |
| `STRATA_QSA_WARD_LSA` | text | NVIDIA and AMD | - |
| `STRATA_QSA_WARD_LSA_EXACT` | text | NVIDIA and AMD | - |
| `STRATA_QSA_WAVE_ALIGN` | number | NVIDIA and AMD | - |
| `STRATA_QWEN4_ADAPTIVE_BYIELD` | on / off | NVIDIA | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [README.md](../README.md) |
| `STRATA_QWEN4_BADMIT_COLD_CAP` | number | NVIDIA | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [README.md](../README.md) |
| `STRATA_QWEN4_BADMIT_COLD_MAX_DELTA` | number | NVIDIA | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [README.md](../README.md) |
| `STRATA_QWEN4_BADMIT_CONC_PREFILL` | on / off | NVIDIA | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [README.md](../README.md) |
| `STRATA_QWEN4_BATCH_GROUP_GRAPHS` | number | NVIDIA and AMD | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [README.md](../README.md) |
| `STRATA_QWEN4_BOOT_WARMUP` | on / off | NVIDIA | - |
| `STRATA_QWEN4_C1_ROUTE_PLAN` | number | NVIDIA and AMD | [README.md](../README.md) |
| `STRATA_QWEN4_DECODE_MOE_FUSED_IQ` | on / off | NVIDIA and AMD | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md), [README.md](../README.md) |
| `STRATA_QWEN4_DECODE_MOE_KSCALAR` | number | NVIDIA and AMD | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md) |
| `STRATA_QWEN4_DEDUP_QSA_PROJ` | number | NVIDIA and AMD | [README.md](../README.md) |
| `STRATA_QWEN4_FP8_FAST_ACCUM` | text | NVIDIA and AMD | - |
| `STRATA_QWEN4_FRONTIER_ZERO` | number | NVIDIA and AMD | [README.md](../README.md) |
| `STRATA_QWEN4_GDN_INLINE_COMMIT` | number | NVIDIA and AMD | [README.md](../README.md) |
| `STRATA_QWEN4_GDN_PINGPONG` | number | NVIDIA and AMD | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md) |
| `STRATA_QWEN4_GDN_STATE_BF16` | number | NVIDIA and AMD | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md) |
| `STRATA_QWEN4_GDN_T2_SKIP` | number | NVIDIA and AMD | - |
| `STRATA_QWEN4_GEMM_BOOT_INVARIANCE` | number | NVIDIA and AMD | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md) |
| `STRATA_QWEN4_GRAPH_COALESCE` | number | NVIDIA and AMD | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [README.md](../README.md) |
| `STRATA_QWEN4_GRAPH_COLLAPSE` | number | NVIDIA and AMD | - |
| `STRATA_QWEN4_GRAPH_PARALLEL_LAUNCH` | number | NVIDIA and AMD | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [README.md](../README.md) |
| `STRATA_QWEN4_GR_FUSE_ZERO_ULP` | number | NVIDIA and AMD | - |
| `STRATA_QWEN4_GR_UP_ZERO_ULP` | number | NVIDIA and AMD | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md), [README.md](../README.md) |
| `STRATA_QWEN4_HANDOFF_Q8` | on / off | NVIDIA | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [README.md](../README.md) |
| `STRATA_QWEN4_INGRAPH_ZERO_EPOCH` | number | NVIDIA and AMD | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md) |
| `STRATA_QWEN4_MOE_NC8` | number | NVIDIA and AMD | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md), [README.md](../README.md) |
| `STRATA_QWEN4_MOE_NC8_DOWN_ONLY` | number | NVIDIA and AMD | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md), [README.md](../README.md) |
| `STRATA_QWEN4_MOE_W64_TC` | number | NVIDIA and AMD | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md) |
| `STRATA_QWEN4_MTP_HC_Q8` | number | NVIDIA and AMD | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [README.md](../README.md) |
| `STRATA_QWEN4_MTP_QUAD_FAST` | number | NVIDIA and AMD | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [README.md](../README.md) |
| `STRATA_QWEN4_PA_F16TC_FAST` | on / off | NVIDIA and AMD | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md), [README.md](../README.md) |
| `STRATA_QWEN4_PA_FP16_TC` | on / off | NVIDIA and AMD | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [README.md](../README.md) |
| `STRATA_QWEN4_PA_FP16_TC_MIN_NQ` | number | NVIDIA and AMD | [README.md](../README.md) |
| `STRATA_QWEN4_PF_ACTIVE_1K_KV_MIN` | text | NVIDIA | - |
| `STRATA_QWEN4_PF_ASYNC_PP4` | on / off | NVIDIA | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [README.md](../README.md) |
| `STRATA_QWEN4_PF_ASYNC_RING_WINS` | number | NVIDIA | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [README.md](../README.md) |
| `STRATA_QWEN4_PF_CKPT_ASYNC_D2H` | number | NVIDIA | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [README.md](../README.md) |
| `STRATA_QWEN4_PF_COMBINE_GR_FUSE` | on / off | NVIDIA and AMD | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md), [README.md](../README.md) |
| `STRATA_QWEN4_PF_DOUBLE_BUF` | on / off | NVIDIA | [README.md](../README.md) |
| `STRATA_QWEN4_PF_F16A_FAST` | number | NVIDIA and AMD | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md), [README.md](../README.md) |
| `STRATA_QWEN4_PF_F16A_OPT` | on / off | NVIDIA and AMD | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md), [README.md](../README.md) |
| `STRATA_QWEN4_PF_GDN_FUSE` | on / off | NVIDIA and AMD | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md), [README.md](../README.md) |
| `STRATA_QWEN4_PF_LM_HC_UPMIX` | on / off | NVIDIA and AMD | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md), [README.md](../README.md) |
| `STRATA_QWEN4_PF_MICRO_CHUNK` | number | NVIDIA | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [README.md](../README.md) |
| `STRATA_QWEN4_PF_MICRO_CHUNK_ACTIVE` | number | NVIDIA | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [README.md](../README.md) |
| `STRATA_QWEN4_PF_MOE_ASYNC_PIPE` | on / off | NVIDIA | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md), [README.md](../README.md) |
| `STRATA_QWEN4_PF_MOE_GROUPED` | on / off | NVIDIA and AMD | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md), [README.md](../README.md) |
| `STRATA_QWEN4_PF_MOE_IQ1M_FUSED` | on / off | NVIDIA | - |
| `STRATA_QWEN4_PF_MOE_KSCALAR_FP8` | on / off | NVIDIA | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md) |
| `STRATA_QWEN4_PF_MOE_KSCALAR_I8TC` | on / off | NVIDIA | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md) |
| `STRATA_QWEN4_PF_MOE_KSCALAR_MIN_T` | number | NVIDIA | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md) |
| `STRATA_QWEN4_PF_MOE_KSCALAR_TR128` | on / off | NVIDIA | - |
| `STRATA_QWEN4_PF_NOBLOCK_SYNC` | on / off | NVIDIA | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [README.md](../README.md) |
| `STRATA_QWEN4_PF_PIPELINE_OVERLAP` | on / off | NVIDIA | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [README.md](../README.md) |
| `STRATA_QWEN4_PF_POOL_BARRIERS` | on / off | NVIDIA and AMD | [README.md](../README.md) |
| `STRATA_QWEN4_PF_PREALLOC_HOST` | on / off | NVIDIA and AMD | [README.md](../README.md) |
| `STRATA_QWEN4_PF_TAIL_FUSE` | on / off | NVIDIA | - |
| `STRATA_QWEN4_PF_W8I8` | number | NVIDIA and AMD | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md), [README.md](../README.md) |
| `STRATA_QWEN4_PF_W8I8_AUTOTUNE` | on / off | NVIDIA and AMD | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md) |
| `STRATA_QWEN4_PF_W8I8_G3` | on / off | NVIDIA and AMD | - |
| `STRATA_QWEN4_PF_W8I8_T256` | number | NVIDIA and AMD | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md), [README.md](../README.md) |
| `STRATA_QWEN4_PLE_COMPACT_Q8` | on / off | NVIDIA and AMD | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md), [README.md](../README.md) |
| `STRATA_QWEN4_PMTP_LAUNCH_FIRST` | number | NVIDIA and AMD | [README.md](../README.md) |
| `STRATA_QWEN4_PP4_GROUP_BALANCE` | on / off | NVIDIA | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md), [README.md](../README.md) |
| `STRATA_QWEN4_QSA_IDX_I8` | on / off | NVIDIA | - |
| `STRATA_QWEN4_QSA_IDX_Q32` | on / off | NVIDIA and AMD | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md), [README.md](../README.md) |
| `STRATA_QWEN4_QSA_PAGED_TC` | on / off | NVIDIA and AMD | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [README.md](../README.md) |
| `STRATA_QWEN4_QSA_TPSCORE_FP16_TC` | on / off | NVIDIA and AMD | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [README.md](../README.md) |
| `STRATA_QWEN4_SHORT_CKPT_GATE` | number | NVIDIA and AMD | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [README.md](../README.md) |
| `STRATA_QWEN4_SHORT_CKPT_MIN_TOKENS` | number | NVIDIA and AMD | - |
| `STRATA_QWEN4_SPLIT_HEAD_GPU0` | number | NVIDIA and AMD | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md) |
| `STRATA_QWEN4_SPLIT_HEAD_HOST` | number | NVIDIA and AMD | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md), [README.md](../README.md) |
| `STRATA_QWEN4_W8_RESERVE_MIB` | on / off | NVIDIA and AMD | - |
| `STRATA_QWEN4_W8_SAFE` | number | NVIDIA and AMD | [README.md](../README.md) |
| `STRATA_R9700_Q4_EXACT` | text | NVIDIA and AMD | - |
| `STRATA_RAM_ADAPT` | number | NVIDIA and AMD | [release-notes-0.2.7.md](release-notes-0.2.7.md), [DETAILS.md](DETAILS.md) |
| `STRATA_RAM_KEEP_GIB` | number | NVIDIA and AMD | [UNSLOTH_Q4.md](UNSLOTH_Q4.md), [DETAILS.md](DETAILS.md), [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_RDNA23` | text | NVIDIA and AMD | [QWEN4_35B.md](QWEN4_35B.md), [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_RDNA23_EXACT` | text | NVIDIA and AMD | [QWEN4_35B.md](QWEN4_35B.md), [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_RDNA23_FORCE_7900_SHARE` | on / off | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_RDNA23_LOOKUP` | number | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_RDNA23_MTP_SUB` | on / off | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_RDNA23_PF_HEADROOM_MB` | number | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_RDNA23_PF_STAGE_MB` | number | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_RDNA23_PLE_QD` | number | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_RDNA23_SELFTEST` | on / off | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_RDNA23_SPEC` | number | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_RDNA23_SPEC_K` | number | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_RDNA23_THREADS` | number | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_RDNA2_SGEMM` | number | NVIDIA and AMD | [AMD_HIP.md](AMD_HIP.md), [README.md](bench-results/2026-10-04-rdna2-fp16-prompt/README.md) |
| `STRATA_RDNA_Q6K` | on / off | NVIDIA and AMD | - |
| `STRATA_RDNA_Q80_WMMA` | on / off | NVIDIA and AMD | - |
| `STRATA_READ_WIN_MAX_T` | number | NVIDIA and AMD | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [AGENTS.md](../AGENTS.md) |
| `STRATA_READ_WIN_NO_HEAD` | on / off | NVIDIA and AMD | [AGENTS.md](../AGENTS.md) |
| `STRATA_RESIDENT_EXPERTS_ONLY` | on / off | NVIDIA and AMD | - |
| `STRATA_RESIDENT_HEADROOM_GIB` | number | NVIDIA and AMD, Intel Arc | [UNSLOTH_Q4.md](UNSLOTH_Q4.md), [TROUBLESHOOTING.md](TROUBLESHOOTING.md), [DETAILS.md](DETAILS.md) |
| `STRATA_RESIDENT_PLAN_FAST` | on / off | NVIDIA and AMD | - |
| `STRATA_RMSNORM_HOIST` | on / off | NVIDIA and AMD | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md) |
| `STRATA_ROCBLAS_TUNING` | on / off | AMD | [AMD_HIP.md](AMD_HIP.md), [README.md](bench-results/2026-10-06-community-2x-rx-6900xt-0.1.40.1/README.md), [README.md](bench-results/2026-10-05-rdna2-rocblas-table/README.md) |
| `STRATA_ROCBLAS_VERBOSE` | text | AMD | [AMD_HIP.md](AMD_HIP.md), [README.md](bench-results/2026-10-05-rdna2-rocblas-table/README.md) |
| `STRATA_ROPE_TABLE_SKIP` | on / off | NVIDIA and AMD | - |
| `STRATA_ROUTER_FUSED` | number | NVIDIA and AMD | - |
| `STRATA_ROUTER_WIDE` | on / off | NVIDIA and AMD | - |
| `STRATA_ROUTE_PER_TOKEN` | on / off | NVIDIA and AMD, Intel Arc | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_ROUTE_PRIOR` | on / off | NVIDIA and AMD | [release-notes-0.2.7.md](release-notes-0.2.7.md), [release-notes-0.2.0.md](release-notes-0.2.0.md), [DETAILS.md](DETAILS.md) |
| `STRATA_ROUTE_RESIDENT` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_ROUTE_RESIDENT_MTP` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_ROUTE_TAIL_RENORM` | text | NVIDIA and AMD | - |
| `STRATA_RTX30_Q4` | text | NVIDIA and AMD | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md) |
| `STRATA_RTX30_Q4_DEVHITS` | text | NVIDIA | - |
| `STRATA_RTX30_Q4_GDN_BV8` | text | NVIDIA and AMD | - |
| `STRATA_RTX30_Q4_GDN_RECOV_MS` | number | NVIDIA and AMD | - |
| `STRATA_RTX30_Q4_HYST` | number | NVIDIA and AMD | - |
| `STRATA_RTX30_Q4_LM` | text | NVIDIA and AMD | - |
| `STRATA_RTX30_Q4_LM_BELOW` | on / off | NVIDIA and AMD | - |
| `STRATA_RTX30_Q4_LM_T` | on / off | NVIDIA and AMD | - |
| `STRATA_RTX30_Q4_SPEC_EV` | on / off | NVIDIA and AMD | - |
| `STRATA_RTX30_Q4_STAGE_MIB` | text | NVIDIA and AMD | - |
| `STRATA_RTX30_Q4_STAGE_NBUF` | text | NVIDIA and AMD | - |
| `STRATA_SAMPLER_ASYNC` | number | NVIDIA and AMD | [AGENTS.md](../AGENTS.md) |
| `STRATA_SAMPLER_BATCH_ROWS` | on / off | AMD | [AGENTS.md](../AGENTS.md) |
| `STRATA_SCORES_HALVE` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_SCORES_THREAD_TRACE` | text | AMD | [AMD_HIP.md](AMD_HIP.md), [README.md](bench-results/2026-10-11-gfx1100-qsa-scores/README.md) |
| `STRATA_SEGPOOL_V2` | on / off | NVIDIA and AMD | - |
| `STRATA_SEGPOOL_V2_MIB` | number | NVIDIA and AMD | - |
| `STRATA_SELECT_F16` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md) |
| `STRATA_SELECT_LONG` | on / off | NVIDIA and AMD | [release-notes-0.2.7.md](release-notes-0.2.7.md), [OLDER_GPUS.md](OLDER_GPUS.md), [DETAILS.md](DETAILS.md) |
| `STRATA_SELECT_LONG_AT` | number | NVIDIA and AMD | [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_SELECT_LONG_META` | on / off | NVIDIA and AMD | - |
| `STRATA_SELECT_SIMT` | on / off | NVIDIA and AMD | [OLDER_GPUS.md](OLDER_GPUS.md), [DETAILS.md](DETAILS.md), [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_SELECT_TC_V2` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_SELECT_TWO_PASS_CHECK` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_SELECT_TWO_PASS_MIN` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_SELECT_XMX` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_SH9_IQ3S` | text | NVIDIA and AMD | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md) |
| `STRATA_SH9_VEC128` | number | NVIDIA and AMD | - |
| `STRATA_SHARED_KV_CELLS` | number | NVIDIA and AMD | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md) |
| `STRATA_SHARED_KV_POOL` | on / off | NVIDIA and AMD | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md), [README.md](../README.md) |
| `STRATA_SHARED_KV_TIER0_MAX_MIB` | number | NVIDIA and AMD | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [README.md](../README.md) |
| `STRATA_SHARE_BATCH_ROPE` | on / off | NVIDIA and AMD | - |
| `STRATA_SHORT_READ_MAX` | number | NVIDIA and AMD | - |
| `STRATA_SKIP_REDUNDANT_MAIN_PARK` | on / off | NVIDIA and AMD | - |
| `STRATA_SKIP_REDUNDANT_SLOT_PARK` | on / off | NVIDIA and AMD | - |
| `STRATA_SKIP_SHORT_PARK_MAX` | number | NVIDIA and AMD | - |
| `STRATA_SKIP_SMALL_GAIN_PARK` | on / off | NVIDIA and AMD | - |
| `STRATA_SLOT_COPY_STREAM_SYNC` | on / off | NVIDIA and AMD | [AGENTS.md](../AGENTS.md) |
| `STRATA_SLOT_KV_ELASTIC` | text | NVIDIA and AMD | - |
| `STRATA_SLOT_PROMPT_CACHE` | number | NVIDIA and AMD | [AGENTS.md](../AGENTS.md) |
| `STRATA_SLOT_SLIM` | on / off | NVIDIA and AMD | - |
| `STRATA_SM100_PERF` | on / off | NVIDIA | - |
| `STRATA_SM120_5070` | text | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_SM120_UNMEASURED` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_SM70_TABLE` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [COMMUNITY_BENCHMARKS.md](COMMUNITY_BENCHMARKS.md), [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_SM80_PERF` | on / off | NVIDIA | - |
| `STRATA_SM86_DOWN_WS` | number | NVIDIA and AMD | - |
| `STRATA_SM89_PERF` | text | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_SM90_PERF` | on / off | NVIDIA | - |
| `STRATA_SOLO_DF2_DEFER` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_SPEC_COST_MAXP` | number | NVIDIA and AMD | - |
| `STRATA_SPEC_COUPLED` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_SPEC_FIXED` | on / off | NVIDIA and AMD | [DETERMINISTIC.md](DETERMINISTIC.md) |
| `STRATA_SPEC_FIXED_TABLE` | number | NVIDIA and AMD | - |
| `STRATA_SPEC_GUMBEL` | text | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [README.md](bench-results/2026-10-08-community-rtx4090-iq3xxs-200k-ru/README.md), [README.md](bench-results/2026-10-08-community-rtx4090-iq3xxs-200k-code/README.md) |
| `STRATA_SPEC_MIN_TEMP` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_SPEC_PROB` | on / off | NVIDIA and AMD | [release-notes-0.2.7.md](release-notes-0.2.7.md), [DETAILS.md](DETAILS.md) |
| `STRATA_SPEC_PROB_GATE` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_SPEC_WATCH` | number | NVIDIA and AMD | [release-notes-0.2.2.md](release-notes-0.2.2.md) |
| `STRATA_SPILL_IO_THREADS` | number | NVIDIA and AMD | - |
| `STRATA_SPLIT_DFLASH2` | number | NVIDIA and AMD | - |
| `STRATA_SPLIT_HEADROOM` | number | Intel Arc | [INTEL_ARC.md](INTEL_ARC.md) |
| `STRATA_SPLIT_HEADROOM_TOL` | number | Intel Arc | [INTEL_ARC.md](INTEL_ARC.md) |
| `STRATA_SPLIT_LINK_MIN` | text | NVIDIA and AMD | [MULTI_GPU.md](MULTI_GPU.md) |
| `STRATA_SPLIT_MTP_BATCH` | on / off | NVIDIA and AMD | [BATCHING.md](BATCHING.md), [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md), [MULTI_GPU.md](MULTI_GPU.md) |
| `STRATA_SPLIT_OVERLAP` | number | NVIDIA and AMD | [LOOPED_ADAPTER.md](LOOPED_ADAPTER.md), [MULTI_GPU.md](MULTI_GPU.md), [README.md](bench-results/2026-10-20-0.2.1-idle-gpu/README.md) |
| `STRATA_SPLIT_UNIFORM` | on / off | NVIDIA and AMD | [MULTI_GPU.md](MULTI_GPU.md) |
| `STRATA_SPLIT_WAIT_MS` | number | NVIDIA and AMD | [MULTI_GPU.md](MULTI_GPU.md) |
| `STRATA_SSD_GBPS` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_STAGER_SLEEP` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [README.md](bench-results/2026-10-08-community-rtx4090-iq3xxs-200k-ru/README.md), [README.md](bench-results/2026-10-08-community-2x-rtx3080-20gb-ud-q4-k-xl-512k-pool/README.md) |
| `STRATA_STAGER_SSD` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_STAGE_PIN` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_STATE_HASH` | on / off | NVIDIA and AMD, Intel Arc | [SPLIT_SERVE.md](SPLIT_SERVE.md) |
| `STRATA_SUFFIX_BATCH_APPEND` | on / off | NVIDIA and AMD | - |
| `STRATA_SUFFIX_CONS` | number | NVIDIA and AMD | - |
| `STRATA_SUFFIX_DIGIT0` | number | NVIDIA and AMD | - |
| `STRATA_SUFFIX_EPOCH_TABLE` | on / off | NVIDIA and AMD | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md) |
| `STRATA_SUFFIX_SAM_528K` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md), [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md) |
| `STRATA_SUFFIX_SHADOW` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_SUFFIX_V2` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_SUFFIX_V3` | on / off | NVIDIA and AMD | - |
| `STRATA_SYCL_BMG_EXPERT_WINDOW` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_SYCL_GEMM_STAGE` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_SYCL_NO_GRAPH` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_SYCL_NO_XMX` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_SYCL_TLA_ATTN` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_SYNC_MTP` | on / off | NVIDIA and AMD | - |
| `STRATA_TBW_HARD_GB_DAY` | number | NVIDIA and AMD | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md) |
| `STRATA_TBW_SOFT_GB_DAY` | number | NVIDIA and AMD | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md) |
| `STRATA_TEST_BELL_SLEEP_US` | number | NVIDIA and AMD | [BATCHING.md](BATCHING.md) |
| `STRATA_THP_DISABLE` | on / off | NVIDIA and AMD | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md), [README.md](../README.md) |
| `STRATA_THREAD_LOCAL_CUDA_DEV` | number | NVIDIA and AMD | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md) |
| `STRATA_TIER0_PINNED_ASYNC` | on / off | NVIDIA and AMD | - |
| `STRATA_TINY_CACHE` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_TOPK_512` | on / off | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_TOPK_ACTIVE_SM89` | on / off | NVIDIA and AMD | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md), [AGENTS.md](../AGENTS.md) |
| `STRATA_TOPK_MULTI` | on / off | NVIDIA and AMD | [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_TOPK_OLD` | on / off | NVIDIA and AMD, Intel Arc | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_TOPK_WIDE_V2` | number | NVIDIA and AMD | [DETAILS.md](DETAILS.md) |
| `STRATA_TQ_ISA` | on / off | CPU | [GYRO.md](GYRO.md) |
| `STRATA_UMA_COHERENT` | number | AMD | - |
| `STRATA_UMA_HEADROOM_GIB` | number | NVIDIA and AMD, Intel Arc | [INTEL.md](INTEL.md), [INTEL_ARC.md](INTEL_ARC.md), [STRIX_HALO.md](STRIX_HALO.md) |
| `STRATA_UNBUFFERED_LOAD` | on / off | NVIDIA and AMD, Intel Arc | [TROUBLESHOOTING.md](TROUBLESHOOTING.md), [QUANTS.md](QUANTS.md), [README.md](bench-results/2026-10-01-community-rtx-5090-5950x/README.md) |
| `STRATA_UNIEP_COMM_COMP` | on / off | NVIDIA and AMD | - |
| `STRATA_UNIEP_MULTICAST` | on / off | NVIDIA and AMD | - |
| `STRATA_UNIEP_MULTICAST_EXACT` | on / off | NVIDIA and AMD | - |
| `STRATA_USM_HOST_CAP_MIB` | number | Intel Arc | - |
| `STRATA_USM_HOST_CHUNK_MIB` | number | Intel Arc | - |
| `STRATA_VERIFY_ALL_SLOTS` | on / off | Intel Arc | [INTEL.md](INTEL.md) |
| `STRATA_VERIFY_EARLY_PLE_FLAG` | number | NVIDIA and AMD | [release-notes-0.2.2.md](release-notes-0.2.2.md) |
| `STRATA_VERIFY_HETERO_BATCH` | number | AMD | - |
| `STRATA_VERIFY_NO_HOST` | on / off | Intel Arc | [A770_SPEED_SPEC.md](A770_SPEED_SPEC.md), [INTEL.md](INTEL.md), [INTEL_ARC.md](INTEL_ARC.md) |
| `STRATA_VERIFY_TIMEOUT_S` | number | NVIDIA and AMD | - |
| `STRATA_VERIFY_TLS_DEV` | number | NVIDIA and AMD | - |
| `STRATA_VHEAD_BITPLANE` | number | NVIDIA and AMD | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md) |
| `STRATA_VOLTA_FOREVER` | text | NVIDIA and AMD | - |
| `STRATA_VRAM_FREE` | on / off | NVIDIA and AMD | [release-notes-0.2.7.md](release-notes-0.2.7.md), [DETAILS.md](DETAILS.md) |
| `STRATA_WARM_DELTA_CKPT_MIN` | number | NVIDIA and AMD | - |
| `STRATA_WATCHDOG_S` | text | NVIDIA and AMD, Intel Arc | [DETAILS.md](DETAILS.md) |
| `STRATA_WDDM_BUDGET` | number | AMD, Intel Arc | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_ZERO_COPY_BYIELD` | on / off | NVIDIA | - |
| `STRATA_ZERO_COPY_CKPT` | on / off | NVIDIA | - |
| `STRATA_ZERO_DRAM_SAMPLER` | on / off | NVIDIA and AMD | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md) |

## Switches that go back to earlier behaviour (277)

These behaviours are on by default. Setting the switch returns the earlier behaviour; the notes in the register say which
version made it the default.

| Setting | Value | Applies to | Named in the engine since | Described in |
|---|---|---|---|---|
| `STRATA_ADAPT_SIGNAL` | on / off | NVIDIA and AMD | v0.2.16 | [DETAILS.md](DETAILS.md) |
| `STRATA_ATTN_V3` | on / off | NVIDIA and AMD | v0.2.16 | [DETAILS.md](DETAILS.md) |
| `STRATA_BATCH_GROUPS_AUTO` | number | Intel Arc | v0.2.16 | - |
| `STRATA_BATCH_GROUPS_NV_SERIAL` | text | NVIDIA and AMD | v0.2.16 | [release-notes-0.2.1.md](release-notes-0.2.1.md), [release-notes-0.2.7.md](release-notes-0.2.7.md), [BATCHING.md](BATCHING.md) |
| `STRATA_BATCH_MTP_SERIAL` | on / off | NVIDIA and AMD | v0.2.16 | [BATCHING.md](BATCHING.md) |
| `STRATA_BW_Q4_DF2` | text | NVIDIA and AMD | v0.2.29 | - |
| `STRATA_CONVERT_THREADS` | number | NVIDIA and AMD | v0.2.17 | - |
| `STRATA_CUDA_ROUTER_OLD` | on / off | NVIDIA and AMD | v0.2.29 | - |
| `STRATA_DEFAULTS` | on / off | NVIDIA and AMD | v0.2.16 | [DGX_SPARK_LINUX.md](DGX_SPARK_LINUX.md), [release-notes-0.2.7.md](release-notes-0.2.7.md), [BATCHING.md](BATCHING.md) |
| `STRATA_DENSE_GEMM_ESIMD` | on / off | Intel Arc | v0.2.25 | - |
| `STRATA_DENSE_GEMM_PK` | on / off | Intel Arc | v0.2.25 | - |
| `STRATA_DEQUANT_WIDE` | number | NVIDIA and AMD | v0.2.16 | [release-notes-0.2.7.md](release-notes-0.2.7.md), [OLDER_GPUS.md](OLDER_GPUS.md), [DETAILS.md](DETAILS.md) |
| `STRATA_DF2_ATTN_TC` | on / off | NVIDIA and AMD | v0.2.19 | - |
| `STRATA_DF2_BF16_RING` | on / off | NVIDIA and AMD | v0.2.29 | - |
| `STRATA_DF2_CTX_BATCH` | on / off | NVIDIA and AMD | v0.2.19 | - |
| `STRATA_DOT_X4` | text | CPU | v0.2.21 | - |
| `STRATA_EP_PREFILL` | number | Intel Arc | v0.2.30 | [INTEL.md](INTEL.md) |
| `STRATA_EXPERT_I8` | text | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_FILE_TIER_IDLE` | number | NVIDIA and AMD | v0.2.16 | [DETAILS.md](DETAILS.md) |
| `STRATA_GFX1151_CHUNK` | text | AMD | v0.2.16 | [STRIX_HALO_WINDOWS.md](STRIX_HALO_WINDOWS.md), [release-notes-0.2.3.md](release-notes-0.2.3.md), [STRIX_HALO.md](STRIX_HALO.md) |
| `STRATA_GFX1151_DEFAULTS` | on / off | NVIDIA and AMD | v0.2.16 | [STRIX_HALO_WINDOWS.md](STRIX_HALO_WINDOWS.md), [DETAILS.md](DETAILS.md), [STRIX_HALO.md](STRIX_HALO.md) |
| `STRATA_GFX11_DEFAULTS` | on / off | NVIDIA and AMD | v0.2.19 | - |
| `STRATA_GFX11_EXP8` | text | AMD | v0.2.19 | - |
| `STRATA_GFX11_WMMA_DEFAULTS` | on / off | NVIDIA and AMD | v0.2.19 | - |
| `STRATA_GFX12_DEFAULTS` | on / off | NVIDIA and AMD | v0.2.16 | [DETAILS.md](DETAILS.md), [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_GFX12_EXP8` | text | AMD | v0.2.20 | - |
| `STRATA_GR_DOWN_RPW` | number | NVIDIA and AMD | v0.2.28 | - |
| `STRATA_GR_V3` | number | NVIDIA and AMD, Intel Arc | v0.2.16 | [DETAILS.md](DETAILS.md), [README.md](bench-results/2026-10-04-community-rx7900xtx-hipblaslt-100500/README.md), [README.md](bench-results/2026-10-09-community-rtx-5080-4060ti-0.1.41/README.md) |
| `STRATA_GU_NT512` | on / off | NVIDIA and AMD | v0.2.28 | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_HALO_Q4_ACTQ8` | on / off | NVIDIA and AMD | v0.2.29 | - |
| `STRATA_HALO_Q4_ATTN_BATCH` | text | NVIDIA and AMD | v0.2.29 | - |
| `STRATA_HALO_Q4_ATTN_GRAPH` | on / off | NVIDIA and AMD | v0.2.29 | - |
| `STRATA_HALO_Q4_BATCH_MIXERS` | on / off | NVIDIA and AMD | v0.2.29 | - |
| `STRATA_HALO_Q4_BUCKET_MOE` | on / off | AMD | v0.2.29 | - |
| `STRATA_HALO_Q4_CHUNK4K` | on / off | AMD | v0.2.29 | - |
| `STRATA_HALO_Q4_DENSE_Q8` | on / off | NVIDIA and AMD | v0.2.29 | - |
| `STRATA_HALO_Q4_DIRX` | on / off | AMD | v0.2.29 | - |
| `STRATA_HALO_Q4_DIR_WIRE` | on / off | AMD | v0.2.29 | - |
| `STRATA_HALO_Q4_GDN_BF16` | on / off | NVIDIA and AMD | v0.2.29 | - |
| `STRATA_HALO_Q4_GDN_H16` | on / off | AMD | v0.2.29 | - |
| `STRATA_HALO_Q4_GRAPH` | on / off | NVIDIA and AMD | v0.2.29 | - |
| `STRATA_HALO_Q4_HC_PF` | on / off | NVIDIA and AMD | v0.2.29 | - |
| `STRATA_HALO_Q4_HC_Q8` | on / off | NVIDIA and AMD | v0.2.29 | - |
| `STRATA_HALO_Q4_KV_AUTO` | on / off | AMD | v0.2.29 | - |
| `STRATA_HALO_Q4_MTP_BITS` | on / off | NVIDIA and AMD | v0.2.29 | - |
| `STRATA_HALO_Q4_MTP_HEAD_Q4` | on / off | NVIDIA and AMD | v0.2.29 | - |
| `STRATA_HALO_Q4_MTP_Q8` | on / off | NVIDIA and AMD | v0.2.29 | - |
| `STRATA_HALO_Q4_MTP_TAIL` | on / off | NVIDIA and AMD | v0.2.29 | - |
| `STRATA_HALO_Q4_PAGED_KV` | on / off | AMD | v0.2.29 | - |
| `STRATA_HALO_Q4_S6_Q8` | on / off | NVIDIA and AMD | v0.2.29 | - |
| `STRATA_HALO_Q4_S8F_GDN` | on / off | NVIDIA and AMD | v0.2.29 | - |
| `STRATA_HALO_Q4_TWO_PASS` | on / off | NVIDIA and AMD | v0.2.29 | - |
| `STRATA_HALO_Q4_WIN_GRP` | on / off | NVIDIA and AMD | v0.2.29 | - |
| `STRATA_HC_Q8_ALL_STAGES` | on / off | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_HIPBLASLT` | number | AMD | v0.2.19 | - |
| `STRATA_HIP_CPU_SPLIT` | on / off | AMD | v0.2.21 | - |
| `STRATA_HIP_EXP8` | text | AMD | v0.2.20 | - |
| `STRATA_HIP_MAPPED_COHERENT` | on / off | NVIDIA and AMD | v0.2.19 | - |
| `STRATA_HIP_QUEUE_PRIME` | on / off | NVIDIA and AMD | v0.2.16 | [release-notes-0.2.1.md](release-notes-0.2.1.md), [release-notes-0.2.2.md](release-notes-0.2.2.md), [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_HIP_RDNA2_GEMM` | on / off | AMD | v0.2.23 | - |
| `STRATA_I8_SM70` | text | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_IGPU_DEFAULTS` | on / off | NVIDIA and AMD | v0.2.16 | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_IGPU_PROMPT_SET` | on / off | NVIDIA and AMD | v0.2.16 | [release-notes-0.2.1.md](release-notes-0.2.1.md), [RADEON_780M.md](RADEON_780M.md), [STRIX_HALO_WINDOWS.md](STRIX_HALO_WINDOWS.md) |
| `STRATA_IL_PAD` | number | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_INK_5090_DRAFTPOL` | text | NVIDIA | v0.2.24 | - |
| `STRATA_INK_5090_PF_ATOMIC` | on / off | NVIDIA and AMD | v0.2.24 | - |
| `STRATA_INK_B70_OFF` | text | Intel Arc | v0.2.25 | - |
| `STRATA_INK_CHUNK_AUTO` | number | NVIDIA and AMD | v0.2.21 | - |
| `STRATA_INK_DF2_NO_Q4_SCREEN` | on / off | Intel Arc | v0.2.25 | - |
| `STRATA_INK_ELASTIC_COMPACT` | text | NVIDIA and AMD | v0.2.25 | - |
| `STRATA_INK_ELASTIC_EXPERTS` | on / off | NVIDIA and AMD | v0.2.25 | [INKLING_KV.md](INKLING_KV.md) |
| `STRATA_INK_ELASTIC_MACRO_HOST` | on / off | NVIDIA and AMD | v0.2.25 | - |
| `STRATA_INK_ELASTIC_MULTI` | on / off | AMD | v0.2.25 | - |
| `STRATA_INK_ELASTIC_STAGE` | on / off | AMD | v0.2.25 | - |
| `STRATA_INK_EXACT_GRAPH` | on / off | NVIDIA and AMD | v0.2.21 | - |
| `STRATA_INK_EXACT_ROWS` | on / off | AMD | v0.2.21 | - |
| `STRATA_INK_GGUF_CHUNK256` | on / off | NVIDIA and AMD | v0.2.23 | - |
| `STRATA_INK_GGUF_COMPACT` | text | NVIDIA and AMD | v0.2.23 | - |
| `STRATA_INK_GGUF_SPEC` | on / off | NVIDIA and AMD | v0.2.23 | - |
| `STRATA_INK_INTELARC_NO_Q8_UNEMBED` | on / off | Intel Arc | v0.2.25 | - |
| `STRATA_INK_IQ4NL_TC` | on / off | NVIDIA and AMD | v0.2.23 | - |
| `STRATA_INK_IQ_TC` | on / off | NVIDIA and AMD | v0.2.23 | - |
| `STRATA_INK_IQ_TC_MASK` | number | NVIDIA and AMD | v0.2.23 | - |
| `STRATA_INK_KEEP_MAPPED_PAGES` | on / off | NVIDIA and AMD | v0.2.21 | - |
| `STRATA_INK_KV_VMM` | on / off | NVIDIA and AMD | v0.2.24 | [INKLING_KV.md](INKLING_KV.md) |
| `STRATA_INK_LANE_PROBE_OLD` | on / off | NVIDIA and AMD | v0.2.25 | [INKLING_KV.md](INKLING_KV.md) |
| `STRATA_INK_MOE_V1` | on / off | NVIDIA and AMD | v0.2.21 | - |
| `STRATA_INK_NO_B70_DEFAULTS` | on / off | Intel Arc | v0.2.25 | - |
| `STRATA_INK_NO_B70_KERNELS` | on / off | Intel Arc | v0.2.25 | - |
| `STRATA_INK_NO_CAND` | on / off | NVIDIA and AMD | v0.2.21 | - |
| `STRATA_INK_NO_DF2_XMX_SCR` | text | Intel Arc | v0.2.25 | - |
| `STRATA_INK_NO_EXACT_XMX` | on / off | Intel Arc | v0.2.25 | - |
| `STRATA_INK_NO_EXACT_XMX_ATTN` | on / off | Intel Arc | v0.2.25 | - |
| `STRATA_INK_NO_GGUF_DP4A` | on / off | Intel Arc | v0.2.25 | - |
| `STRATA_INK_NO_GRAPH_WARMUP` | on / off | Intel Arc | v0.2.25 | - |
| `STRATA_INK_NO_PLD` | text | Intel Arc | v0.2.25 | - |
| `STRATA_INK_NO_Q8_XMX` | text | Intel Arc | v0.2.25 | - |
| `STRATA_INK_NO_QUEST` | text | Intel Arc | v0.2.25 | - |
| `STRATA_INK_NO_SG32_MOE` | text | Intel Arc | v0.2.25 | - |
| `STRATA_INK_NO_SPEC_TREE` | on / off | Intel Arc | v0.2.25 | - |
| `STRATA_INK_NO_TURBO_CODA_SF4` | on / off | Intel Arc | v0.2.25 | - |
| `STRATA_INK_NO_XMX_ATTN` | text | Intel Arc | v0.2.25 | - |
| `STRATA_INK_NO_XMX_SPLITK` | text | Intel Arc | v0.2.25 | - |
| `STRATA_INK_OOM_RETRY` | number | NVIDIA and AMD | v0.2.21 | - |
| `STRATA_INK_PF_TILE` | on / off | NVIDIA and AMD | v0.2.21 | - |
| `STRATA_INK_PIN_GB` | on / off | NVIDIA and AMD | v0.2.21 | - |
| `STRATA_INK_PREFILL_MIN_SLOT` | number | NVIDIA and AMD | v0.2.24 | - |
| `STRATA_INK_PROMOTE_ASYNC` | text | AMD | v0.2.21 | - |
| `STRATA_INK_Q80_TC` | number | NVIDIA and AMD | v0.2.21 | - |
| `STRATA_INK_Q8_0_DENSE` | on / off | NVIDIA and AMD | v0.2.21 | - |
| `STRATA_INK_RTX5060TI` | text | NVIDIA | v0.2.23 | [INKLING_SM120.md](INKLING_SM120.md) |
| `STRATA_INK_RTX5060TI_EXACT` | text | NVIDIA | v0.2.23 | [INKLING_SM120.md](INKLING_SM120.md) |
| `STRATA_INK_RTX5090` | text | NVIDIA | v0.2.23 | [INKLING_SM120.md](INKLING_SM120.md) |
| `STRATA_INK_RTX5090_EXACT` | text | NVIDIA | v0.2.23 | [INKLING_SM120.md](INKLING_SM120.md) |
| `STRATA_INK_SM120_PF` | number | NVIDIA | v0.2.21 | - |
| `STRATA_INK_SM120_PFQ` | on / off | NVIDIA | v0.2.23 | - |
| `STRATA_INK_SPLIT` | on / off | NVIDIA and AMD | v0.2.21 | - |
| `STRATA_INK_TC_ATTN_DEFAULT` | on / off | NVIDIA and AMD | v0.2.26 | [INKLING_SM120.md](INKLING_SM120.md) |
| `STRATA_INK_TIER` | on / off | NVIDIA and AMD | v0.2.21 | - |
| `STRATA_INK_VRAM_GUARD` | on / off | NVIDIA and AMD | v0.2.25 | [INKLING_KV.md](INKLING_KV.md) |
| `STRATA_IQ_MT_MIN` | on / off | NVIDIA and AMD, CPU | v0.2.16 | [RESEARCH_RUNS.md](RESEARCH_RUNS.md), [BATCHING.md](BATCHING.md), [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_KEEP_MAPPING` | on / off | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_KV_HOST_DMA` | on / off | NVIDIA and AMD, Intel Arc | v0.2.16 | [TROUBLESHOOTING.md](TROUBLESHOOTING.md) |
| `STRATA_L32_BIGSLOTS` | on / off | NVIDIA and AMD | v0.2.25 | - |
| `STRATA_L32_BUFFERED` | on / off | NVIDIA and AMD | v0.2.25 | - |
| `STRATA_L32_GATE_ROWS` | on / off | NVIDIA and AMD | v0.2.25 | - |
| `STRATA_L32_LAZY_KV` | on / off | NVIDIA and AMD | v0.2.25 | - |
| `STRATA_L32_MLA_EXPANDED` | on / off | NVIDIA and AMD | v0.2.25 | - |
| `STRATA_L32_MLA_EXP_MODE` | number | Intel Arc | v0.2.25 | - |
| `STRATA_L32_MLA_FD_ORIG` | on / off | Intel Arc | v0.2.25 | - |
| `STRATA_L32_MTP_FLOOR` | on / off | NVIDIA and AMD | v0.2.25 | - |
| `STRATA_L32_MTP_GROUPED` | on / off | NVIDIA and AMD | v0.2.25 | - |
| `STRATA_L32_MTP_PLAIN` | on / off | NVIDIA and AMD | v0.2.25 | - |
| `STRATA_L32_MTP_POOL` | on / off | NVIDIA and AMD | v0.2.25 | - |
| `STRATA_L32_PF_VERIFY` | number | NVIDIA and AMD | v0.2.25 | - |
| `STRATA_L32_PRELOAD` | on / off | NVIDIA and AMD | v0.2.25 | - |
| `STRATA_L32_SPAN_HINT` | number | NVIDIA and AMD | v0.2.25 | - |
| `STRATA_L32_SPEC_SPAN` | on / off | NVIDIA and AMD | v0.2.25 | - |
| `STRATA_L32_TIER_GROUPED_OFF` | on / off | NVIDIA and AMD | v0.2.25 | - |
| `STRATA_L32_W2_PACK` | number | NVIDIA and AMD | v0.2.25 | - |
| `STRATA_MEM_CREDIT_INACTIVE` | text | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_METAL_ARENA_FROM_AVAIL` | number | Mac | v0.2.28 | - |
| `STRATA_METAL_LDB` | on / off | Mac | v0.2.16 | - |
| `STRATA_METAL_MTP_OVERLAP` | on / off | Mac | v0.2.16 | - |
| `STRATA_METAL_MTP_Q8` | on / off | Mac | v0.2.16 | [MAC.md](MAC.md) |
| `STRATA_METAL_WRAP_PLE` | on / off | Mac | v0.2.16 | - |
| `STRATA_MLA_MMA` | on / off | NVIDIA and AMD | v0.2.25 | - |
| `STRATA_MMVQ_A2` | number | Intel Arc | v0.2.16 | [INTEL.md](INTEL.md) |
| `STRATA_MMVQ_IL` | on / off | NVIDIA and AMD | v0.2.16 | [OLDER_GPUS.md](OLDER_GPUS.md), [MMVQ_IL_TABLE.md](MMVQ_IL_TABLE.md), [README.md](bench-results/2026-10-08-community-rtx4090-iq3xxs-200k-ru/README.md) |
| `STRATA_MMVQ_IL_SM80` | on / off | NVIDIA and AMD | v0.2.16 | [release-notes-0.2.7.md](release-notes-0.2.7.md), [DETAILS.md](DETAILS.md), [MMVQ_IL_TABLE.md](MMVQ_IL_TABLE.md) |
| `STRATA_MOE_W64_TC` | on / off | NVIDIA and AMD | v0.2.29 | - |
| `STRATA_MTP_BATCH_F16` | on / off | NVIDIA and AMD, Intel Arc | v0.2.16 | - |
| `STRATA_MTP_BATCH_RING` | on / off | NVIDIA and AMD, Intel Arc | v0.2.16 | - |
| `STRATA_NAN_GUARD` | number | NVIDIA and AMD | v0.2.16 | [DETAILS.md](DETAILS.md) |
| `STRATA_NO_DOT_X4` | on / off | CPU | v0.2.20 | - |
| `STRATA_NO_IQ512` | on / off | CPU | v0.2.16 | - |
| `STRATA_NO_KQ512` | on / off | CPU | v0.2.17 | [DETAILS.md](DETAILS.md) |
| `STRATA_NUMA_CARD` | text | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_NUMA_POOL` | on / off | NVIDIA and AMD, CPU | v0.2.16 | [DETAILS.md](DETAILS.md), [release-notes-0.2.2.md](release-notes-0.2.2.md) |
| `STRATA_NUMA_SPLIT` | on / off | NVIDIA and AMD, CPU | v0.2.16 | [DETAILS.md](DETAILS.md), [release-notes-0.2.2.md](release-notes-0.2.2.md) |
| `STRATA_NVFP4_DOWN_SUB8` | on / off | NVIDIA and AMD | v0.2.29 | - |
| `STRATA_NVFP4_GU_SUB16` | on / off | NVIDIA and AMD | v0.2.29 | - |
| `STRATA_NV_CHUNK` | on / off | NVIDIA | v0.2.16 | [DETAILS.md](DETAILS.md) |
| `STRATA_PF_FUSED_IQ2X` | text | AMD | v0.2.16 | - |
| `STRATA_PF_FUSED_KQ` | on / off | NVIDIA and AMD | v0.2.16 | [DGX_SPARK_LINUX.md](DGX_SPARK_LINUX.md), [QUANTS.md](QUANTS.md), [STRIX_HALO.md](STRIX_HALO.md) |
| `STRATA_PF_FUSED_KQD` | on / off | NVIDIA and AMD | v0.2.28 | - |
| `STRATA_PF_FUSED_Q50` | on / off | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_PF_FUSED_SM75_IQ` | on / off | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_PF_FUSED_SM75_KQ` | on / off | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_PF_KQ_GROUP` | text | Intel Arc | v0.2.32 | [INTEL.md](INTEL.md) |
| `STRATA_PF_P1A_PLAIN` | on / off | NVIDIA and AMD | v0.2.19 | - |
| `STRATA_PF_PLAIN_FLOOR` | text | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_PF_S120_MID_ALL` | on / off | NVIDIA and AMD | v0.2.28 | - |
| `STRATA_PF_SHARE_OWN` | text | NVIDIA and AMD | v0.2.16 | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_PF_SMALL_FUSED` | on / off | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_PF_STAGED_FO` | on / off | NVIDIA and AMD | v0.2.16 | [STRIX_HALO.md](STRIX_HALO.md) |
| `STRATA_PF_W16_CACHE_MIB` | on / off | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_PF_XMX` | text | Intel Arc | v0.2.16 | [release-notes-0.2.0.md](release-notes-0.2.0.md), [INTEL.md](INTEL.md) |
| `STRATA_PIPELINE_ADAPT_ASYNC` | number | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_PLE_AUTO_MMAP` | number | NVIDIA and AMD, Intel Arc | v0.2.16 | [DETAILS.md](DETAILS.md) |
| `STRATA_PREFILL_CPU_SHARE_AUTO` | text | NVIDIA and AMD | v0.2.17 | [DETAILS.md](DETAILS.md) |
| `STRATA_PREFILL_LOAN_WALK` | on / off | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_PREFILL_STREAM_MIN` | number | NVIDIA and AMD, Intel Arc | v0.2.16 | [AMD_HIP.md](AMD_HIP.md), [STRIX_HALO.md](STRIX_HALO.md), [README.md](bench-results/2026-10-09-community-strix-halo-laptop-70w/README.md) |
| `STRATA_PREFILL_TAIL_LOAN` | on / off | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_PROMPT_ATTN_ESIMD` | number | Intel Arc | v0.2.16 | - |
| `STRATA_PROMPT_ATTN_OLD` | on / off | NVIDIA and AMD, Intel Arc | v0.2.16 | [OLDER_GPUS.md](OLDER_GPUS.md), [NVIDIA_V100.md](NVIDIA_V100.md), [README.md](bench-results/2026-10-03-v100-prompt-attn/README.md) |
| `STRATA_Q2_WARP` | on / off | NVIDIA and AMD | v0.2.16 | [DETAILS.md](DETAILS.md) |
| `STRATA_Q36_CHUNK` | number | NVIDIA and AMD | v0.2.16 | [QWEN36.md](QWEN36.md) |
| `STRATA_Q36_KEEP_STAGING` | on / off | NVIDIA and AMD | v0.2.17 | - |
| `STRATA_Q4S_PCIE_TIER` | on / off | NVIDIA and AMD | v0.2.32 | - |
| `STRATA_Q4S_SWAP_FILE` | on / off | NVIDIA and AMD | v0.2.32 | - |
| `STRATA_Q4S_TIER_LENT` | on / off | NVIDIA and AMD | v0.2.32 | - |
| `STRATA_Q4S_TIER_PCIE` | on / off | NVIDIA and AMD | v0.2.32 | - |
| `STRATA_Q4S_WMMA` | text | AMD | v0.2.33 | - |
| `STRATA_Q4S_XMX` | number | Intel Arc | v0.2.30 | - |
| `STRATA_Q4_ATTN_EAGER` | on / off | NVIDIA and AMD | v0.2.26 | - |
| `STRATA_Q4_D_ARGMAX` | on / off | NVIDIA and AMD | v0.2.28 | - |
| `STRATA_Q4_D_HC` | on / off | NVIDIA and AMD | v0.2.28 | - |
| `STRATA_Q4_D_MI` | on / off | NVIDIA and AMD | v0.2.28 | - |
| `STRATA_Q4_D_PLE` | on / off | NVIDIA and AMD | v0.2.28 | - |
| `STRATA_Q4_D_ROUTER` | on / off | NVIDIA and AMD | v0.2.28 | - |
| `STRATA_Q4_D_S8F` | on / off | NVIDIA and AMD | v0.2.28 | - |
| `STRATA_Q4_D_WIN` | on / off | NVIDIA and AMD | v0.2.28 | - |
| `STRATA_Q4_ELASTIC_KEEP` | on / off | AMD | v0.2.28 | - |
| `STRATA_Q4_GRAPH` | on / off | NVIDIA and AMD | v0.2.26 | - |
| `STRATA_Q4_HIP_NO_CHUNK` | on / off | AMD | v0.2.26 | - |
| `STRATA_Q4_MOE_1PASS` | number | Intel Arc | v0.2.28 | - |
| `STRATA_Q4_NOFUSE` | on / off | NVIDIA and AMD | v0.2.26 | - |
| `STRATA_Q4_NO_CHUNK` | on / off | NVIDIA and AMD | v0.2.26 | - |
| `STRATA_Q4_NO_PACK` | on / off | NVIDIA and AMD, Intel Arc | v0.2.26 | - |
| `STRATA_Q4_ONE_STREAM` | on / off | NVIDIA and AMD | v0.2.26 | - |
| `STRATA_Q4_OPT` | on / off | NVIDIA and AMD | v0.2.26 | [STRATA-AGX-GUIDE.md](STRATA-AGX-GUIDE.md), [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_Q4_PF_I8_DIR` | number | AMD | v0.2.28 | - |
| `STRATA_Q4_PF_I8_DIRX` | number | AMD | v0.2.28 | - |
| `STRATA_Q4_PF_I8_TRUNK` | on / off | NVIDIA and AMD | v0.2.28 | - |
| `STRATA_Q4_PLD` | number | Intel Arc | v0.2.28 | - |
| `STRATA_Q4_PROMPT_XMX` | on / off | Intel Arc | v0.2.29 | - |
| `STRATA_Q4_TC_MIN_N` | number | NVIDIA and AMD | v0.2.26 | - |
| `STRATA_Q4_TRUNK_1PASS` | number | Intel Arc | v0.2.28 | - |
| `STRATA_QFUSE_HC_LOCAL` | text | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_QSA_EARLY_EXIT` | number | NVIDIA and AMD, Intel Arc | v0.2.16 | - |
| `STRATA_QSA_FUSE_NR` | on / off | NVIDIA and AMD | v0.2.16 | - |
| `STRATA_QSA_SPLIT_FUSE_Q8` | on / off | NVIDIA and AMD | v0.2.32 | - |
| `STRATA_R9700_Q4` | text | NVIDIA and AMD | v0.2.32 | - |
| `STRATA_RDNA23_CPU_MOE` | on / off | NVIDIA and AMD | v0.2.29 | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_RDNA23_HC` | on / off | NVIDIA and AMD | v0.2.29 | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_RDNA23_KEEP_PCIE` | on / off | NVIDIA and AMD | v0.2.29 | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_RDNA23_MTP` | on / off | NVIDIA and AMD | v0.2.29 | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_RDNA23_NO_I8_CPU` | on / off | NVIDIA and AMD | v0.2.29 | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_RDNA23_NO_MTP_SUB` | on / off | NVIDIA and AMD | v0.2.29 | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_RDNA23_NO_PF_SHARE` | on / off | NVIDIA and AMD | v0.2.29 | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_RDNA23_NO_PLE_MMAP` | on / off | NVIDIA and AMD | v0.2.29 | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_RDNA23_PF_DIRECT` | on / off | NVIDIA and AMD | v0.2.29 | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_RDNA23_PF_STAGE` | on / off | NVIDIA and AMD | v0.2.29 | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_RDNA23_RDNA2_PF` | on / off | NVIDIA and AMD | v0.2.29 | [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_RDNA_KQ_ALL` | on / off | NVIDIA and AMD | v0.2.19 | - |
| `STRATA_REMOTE_SPIN` | on / off | NVIDIA, AMD, Intel Arc | v0.2.16 | - |
| `STRATA_RESIDENT_PIN` | on / off | NVIDIA and AMD, Intel Arc | v0.2.16 | [UNSLOTH_Q4.md](UNSLOTH_Q4.md), [TROUBLESHOOTING.md](TROUBLESHOOTING.md), [DETAILS.md](DETAILS.md) |
| `STRATA_RING_BYTES` | on / off | NVIDIA and AMD, Intel Arc | v0.2.16 | [DETAILS.md](DETAILS.md), [README.md](bench-results/2026-10-04-community-rtx-4080s-iq3s/README.md), [README.md](bench-results/2026-10-04-community-rx-6800-windows/README.md) |
| `STRATA_S2_SWIGLU_Q8` | on / off | NVIDIA and AMD, Intel Arc | v0.2.16 | - |
| `STRATA_SCORES_THREAD` | number | NVIDIA and AMD | v0.2.16 | [DETAILS.md](DETAILS.md), [NVIDIA_V100.md](NVIDIA_V100.md), [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_SELECT_OLD` | on / off | NVIDIA and AMD, Intel Arc | v0.2.16 | - |
| `STRATA_SM120_PERF` | on / off | NVIDIA and AMD | v0.2.16 | [DETAILS.md](DETAILS.md), [README.md](bench-results/2026-12-03-community-rtx-5090-qwen4-35b-a3b/README.md) |
| `STRATA_SM121_PERF` | number | NVIDIA and AMD | v0.2.16 | [DGX_SPARK_LINUX.md](DGX_SPARK_LINUX.md), [DETAILS.md](DETAILS.md) |
| `STRATA_SM60_PERF` | text | NVIDIA and AMD | v0.2.16 | [release-notes-0.2.0.md](release-notes-0.2.0.md), [OLDER_GPUS.md](OLDER_GPUS.md), [DETAILS.md](DETAILS.md) |
| `STRATA_SM60_TABLE` | number | NVIDIA and AMD | v0.2.16 | [OLDER_GPUS.md](OLDER_GPUS.md) |
| `STRATA_SM70_PERF` | text | NVIDIA and AMD | v0.2.20 | [DETAILS.md](DETAILS.md), [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_SM75_PERF` | text | NVIDIA | v0.2.16 | [DETAILS.md](DETAILS.md) |
| `STRATA_SM86_PERF` | text | NVIDIA and AMD | v0.2.16 | [release-notes-0.2.0.md](release-notes-0.2.0.md), [DETAILS.md](DETAILS.md) |
| `STRATA_SPLIT_CHUNK16K` | number | NVIDIA and AMD | v0.2.16 | [MULTI_GPU.md](MULTI_GPU.md) |
| `STRATA_SPLIT_FEWER_PCT` | number | NVIDIA and AMD | v0.2.21 | [MULTI_GPU.md](MULTI_GPU.md) |
| `STRATA_SPLIT_LEND_RESERVE` | on / off | NVIDIA and AMD | v0.2.22 | [DETAILS.md](DETAILS.md) |
| `STRATA_SPLIT_OWN` | on / off | NVIDIA and AMD, Intel Arc | v0.2.16 | [MULTI_GPU.md](MULTI_GPU.md), [README.md](bench-results/2026-10-09-community-4x-rx-7900-xt/README.md), [README.md](bench-results/2026-10-02-community-2x5060ti/README.md) |
| `STRATA_SWITCH_POINT` | on / off | NVIDIA and AMD | v0.2.16 | [DETAILS.md](DETAILS.md) |
| `STRATA_SYCL_BF16_DET` | number | Intel Arc | v0.2.16 | - |
| `STRATA_SYCL_BMG_ROUTED_EXPERTS` | on / off | Intel Arc | v0.2.20 | [INTEL.md](INTEL.md) |
| `STRATA_SYCL_DENSE_Q8` | on / off | Intel Arc | v0.2.30 | - |
| `STRATA_SYCL_GDN_PREFILL_REG_QK` | on / off | Intel Arc | v0.2.16 | [INTEL.md](INTEL.md) |
| `STRATA_SYCL_IQ4_LOOKUP` | number | Intel Arc | v0.2.16 | - |
| `STRATA_SYCL_IQ4_PAIR_REUSE` | on / off | Intel Arc | v0.2.16 | - |
| `STRATA_SYCL_IQ4_Q8_SPLIT` | on / off | Intel Arc | v0.2.16 | - |
| `STRATA_SYCL_Q2_WORD_EXPAND` | on / off | Intel Arc | v0.2.16 | - |
| `STRATA_SYCL_QSA_CHUNK_DOWN` | on / off | Intel Arc | v0.2.16 | - |
| `STRATA_SYCL_QSA_VALUE8_K8_VEC` | on / off | Intel Arc | v0.2.16 | - |
| `STRATA_SYCL_VMM` | on / off | Intel Arc | v0.2.30 | - |
| `STRATA_SY_L0_V2` | on / off | Intel Arc | v0.2.28 | - |
| `STRATA_TOPK_SAMPLE` | number | NVIDIA and AMD | v0.2.16 | [DETAILS.md](DETAILS.md), [NVIDIA_V100.md](NVIDIA_V100.md) |
| `STRATA_TOPK_SPLIT` | number | NVIDIA and AMD | v0.2.16 | [SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md), [DETAILS.md](DETAILS.md), [AGENTS.md](../AGENTS.md) |
| `STRATA_TOPK_STREAM` | on / off | NVIDIA and AMD, Intel Arc | v0.2.16 | [TROUBLESHOOTING.md](TROUBLESHOOTING.md), [DETAILS.md](DETAILS.md), [AMD_HIP.md](AMD_HIP.md) |
| `STRATA_TQ_STAGE` | on / off | NVIDIA and AMD | v0.2.16 | [GYRO.md](GYRO.md), [release-notes-0.2.2.md](release-notes-0.2.2.md) |
| `STRATA_UMA` | on / off | Intel Arc | v0.2.20 | [INTEL.md](INTEL.md), [INTEL_ARC.md](INTEL_ARC.md) |
| `STRATA_UMA_PIN_CAP` | on / off | AMD | v0.2.16 | [BATCHING.md](BATCHING.md) |
| `STRATA_UMA_PREFILL_BORROW` | on / off | Intel Arc | v0.2.30 | [INTEL.md](INTEL.md), [INTEL_ARC.md](INTEL_ARC.md) |
| `STRATA_UMA_RESERVE_GIB` | on / off | NVIDIA and AMD | v0.2.16 | [release-notes-0.2.2.md](release-notes-0.2.2.md), [STRIX_HALO.md](STRIX_HALO.md) |
| `STRATA_WDDM_SHARED_RESERVE_MIB` | number | NVIDIA and AMD | v0.2.17 | - |
| `STRATA_WIN_L0_DIRECT_COPY` | on / off | Intel Arc | v0.2.30 | [INTEL.md](INTEL.md) |
| `STRATA_XN_F16` | on / off | NVIDIA and AMD | v0.2.16 | [DETAILS.md](DETAILS.md) |

## Ling-3.2-Air options (29)

These are command-line options and variables of `strata launch` and setup, not engine variables. Nothing here is on unless you ask,
except the thinking default (off) and the memory tier (chosen for your computer when you say `auto`).

| Option | What it does | Kind | Status |
|---|---|---|---|
| `--thinking on/off` | whether Ling-3.2-Air thinks before it answers (reasoning_content); off by default, a request can ask the other way. Goes to the run config key `thinking`, not to the engine | launcher-flag | opt-in |
| `--tier auto/A/B/C` | where the experts live: auto lets Strata choose from video memory, RAM and disk (the engine's planner, strata_control/ling32_fit.py); A all in video memory, B card + RAM, C card + RAM + SSD | launcher-flag | default |
| `--vram-budget-gib N` | use at most N GiB of the card for the engine (default: what is free less 600 MiB) | launcher-flag | opt-in |
| `--ram-budget-gib N` | let the engine hold at most N GiB of RAM (default: the available RAM less 6 GiB) | launcher-flag | opt-in |
| `--turbo-ssd` | faster, may change answers: in tier C the engine skips a cold expert read from the SSD once memory covers enough of the routing weight; off unless asked | launcher-flag | opt-in |
| `--cpu-coexec N` | N CPU threads work on the experts that are not on the card; answers stay identical; off unless asked | launcher-flag | opt-in |
| `--expert-skip LEVEL` | Ling-3.2-Air expert skip: medium = the engine's --skip-tau 0.05, faster (about +9 to 10 % on a 3090) and slightly less exact (about 1 word in 60 differs); offered on every Ling engine except the Mac's (measured: +9 to 10 % on a 3090 on Linux in tier B, +9 to 11 % on an RTX 5070 12 GB on Windows in tier C); off unless asked; written into the saved run config as `--skip-tau 0.05` only when on; the desktop app's Ling panel (Models page and the model's settings) has the same choice, Expert skip Off / Medium, and writes the same pair | launcher-flag | opt-in |
| `--expert-skip LEVEL (setup)` | Ling-3.2-Air expert skip: medium = the engine's --skip-tau 0.05, faster (about +9 to 10 % on a 3090) and slightly less exact (about 1 word in 60 differs); offered on every Ling engine except the Mac's (measured: +9 to 10 % on a 3090 on Linux in tier B, +9 to 11 % on an RTX 5070 12 GB on Windows in tier C); off unless asked; written into the saved run config as `--skip-tau 0.05` only when on | setup-flag | opt-in |
| `--tier / --vram-budget-gib / --ram-budget-gib / --turbo-ssd / --cpu-coexec / --thinking` | the same options for setup.py (the first install writes them into the run config) | setup-flag | opt-in |
| `--tier vram/hybrid/nvme` | the engine's own words for tiers A / B / C (strata-ling32 --tier); passed only when the person chose one | engine-flag | default |
| `--vram-budget-gib / --ram-budget-gib / --turbo-ssd / --cpu-coexec` | passed to strata-ling32 only when given | engine-flag | opt-in |
| `--map-experts` | maps the model file in place on a unified-memory PC that holds all of it (DGX Spark, Strix Halo): later starts take seconds | engine-flag | default |
| `--tc 16 --tc-moe 128 --graph --mla-kernel simt` | the NVIDIA (CUDA) fast path, passed explicitly so a start never depends on an engine default that may move; the engine drops --tc-moe and --graph itself in tiers B and C. AMD and Mac engines get their own sets (the next entries) | engine-flag | default |
| `STRATA_LING32_SOURCE` | a base URL that holds the Ling-3.2-Air files (a model held as parts: parts+<base>; the model is not published; nothing is built in) | env | opt-in |
| `STRATA_LING32_SHOW` | 1 lists Ling-3.2-Air in the model list without a source or a file (the tests use it); the release itself is the one word released in data/ling32-sources.json | env | research |
| `--vision on/off/gpu/cpu` | pictures: on by default (the Vision shard Ling-3.2-Air-Vision.strata, 869 MB, is in the download set); off leaves the shard out; gpu / cpu name the picture encoder's device (the engine's --vision-device). A card of 24 GB or more reads on the card (about 1.6 GiB of its memory, freed when idle), a smaller one on the processor (about 1 GiB of RAM) | launcher-flag | default |
| `--vision FILE` | the Vision shard the engine reads pictures with; setup writes it, serve takes it out when the engine does not say images=1 | engine-flag | default |
| `--vision-device auto/cpu/gpu` | where the picture encoder runs (auto: the card from 24 GiB of device memory, the processor below); written only when --vision gpu/cpu is given | engine-flag | opt-in |
| `--vision-max-pixels N` | big pictures are downscaled to about 1 megapixel (~1000 embeddings) on CPU-encoder backends: the CPU encoder's cost grows with the patches squared (a full-HD photo ~24 s, a 12 MP photo up to ~85 s on an M5 Max; 1 MP ~6 s). Setup writes it for the planned CPU encoder and serve adds it for SYCL and --vision-device cpu (or when the engine's --info --kv line says vision=cpu); a value the person gives wins. The Mac engine encodes on the GPU now (a full-HD photo 2 s instead of 22 s), so the Mac has no cap | engine-flag | default |
| `--probe-cap` | asked once by setup on a Windows integrated GPU (Strix Halo): the engine allocates 1 GiB pieces until the driver refuses and frees them (a few seconds); the answer, gpu_alloc_cap_gib, is the cap the plan follows (card budget = min(free, cap - 4 GiB), RAM tier = available RAM - 9.5 GiB) | engine-flag | default |
| `--mtp auto/on/off` | the MTP sidecar (Ling-3.2-Air-MTP.strata, in the default download set, MIT): the model's own multi-token-prediction layer drafts several tokens per step and the model checks them in one pass, so the answers are the same. auto (the default): the ENGINE decides at start whether the sidecar pays here (`--mtp-auto`): loaded when the whole model is on the card or in one memory pool, never in tier C, and in tier B only over a host-to-device link of 32 GB/s or more (it measures the link); the status line says which it chose. EXCEPT on a discrete card of 12 GB or less, where the file takes room the expert pool needs: off by default there, not downloaded, not counted by the planner. `--mtp on` forces it, `--mtp off` always turns it off | launcher-flag | default |
| `ling32_mtp (run config key)` | the sidecar's path in the run config; serve makes `--mtp FILE` (forced) or `--mtp-auto FILE` (the engine decides) plus `--spec mtp --spec-adaptive` from it at the start. Not kept in the arguments, because Control reads `--mtp <folder>` as Flash-Next's draft layer | launcher-flag | default |
| `ling32_mtp_mode (run config key)` | the word next to the sidecar's path: `auto` (the engine decides at start) or `on` (forced); no path = off | launcher-flag | default |
| `ling32_plan_tier (run config key)` | the tier the launcher's plan gave: what `auto` does with an engine that cannot decide by itself (no mtp_auto=1 in its --info --kv line): the sidecar only in tier A or on one memory pool | launcher-flag | opt-in |
| `ling32_spec_block (run config key)` | a ceiling for the adaptive K (the engine's default, the one measured, is 4) | launcher-flag | opt-in |
| `--mtp FILE --spec mtp --spec-adaptive [--spec-block K]` | the engine's flags for the sidecar, written by serve at the start only when the file is there and the engine says mtp=1 in `--info FILE --kv`; INFO then says spec=mtp, STAT carries spec_accept, tok_per_verify and spec_k | engine-flag | default |
| `--mtp-auto FILE --spec mtp --spec-adaptive` | the engine decides about the sidecar after its memory plan: tier A or one memory pool loads it, tier C never, tier B only over a measured host-to-device link of 32 GB/s or more (`tier store: host-to-device link moved N GB/s`); written by serve only when the engine says mtp_auto=1 in `--info FILE --kv`; the serve INFO line then carries h2d_gbps and spec=off/mtp | engine-flag | default |
| `--graph (AMD fast path)` | the AMD (HIP, Windows and Linux) engine gets only --graph besides --ctx and --chunk: the NVIDIA-tuned --tc / --tc-moe / --mla-kernel are not repeated, the engine's own choice for AMD is the measured one | engine-flag | default |
| `--mtp FILE --spec mtp (Mac)` | the Metal engine takes the MTP sidecar like the CUDA and HIP ones since its command line was aligned (L32-METAL f9fbc1d186): --mtp FILE --spec mtp --spec-adaptive, only when its --info FILE --kv says mtp=1; a Mac keeps the whole model in memory: no tiers, no pictures | engine-flag | default |


## Qwen4-35B-A3B options (29)

These are command-line options and variables of `strata launch` and setup, not engine variables. Nothing here is on unless you ask,
except the build and the PLE table (chosen for your computer), pictures and the MTP sidecar (on by default; `--mtp off` and `--vision off` leave them out).
The engine flags named here are provisional until the engine's own list is final.

| Option | What it does | Kind | Status |
|---|---|---|---|
| `--effort off/low/high/xhigh` | how hard Qwen4-35B-A3B thinks before it answers (reasoning_content): high is the model's own default; low and xhigh think less and more, off answers at once. Goes to the run config key `effort` and, through qwen4_family.EFFORT_TEMPLATE_VALUE, to the config's reasoning_effort (the level of requests that name none; a request's own level wins). Not an engine flag | launcher-flag | default |
| `--thinking on/off` | for Qwen4-35B-A3B the older on / off word for --effort: on is high, off is off (strata_control/qwen4_family.py effort_of) | launcher-flag | default |
| `--loop on/off` | COMING SOON (not in this release: Loop stays off per model source and graphics-card make until the engine support lands, qwen4_family.LOOP_READY). Qwen4-35B-A3B Loop adapter (2 steps): Looped transformer loops over each word twice. Performance will be slower but the quality of response will be higher with much less thinking (the Loop file is strata_dual_coda_loop_v1 with bypass_effort_off: no effect while Effort is Off). Strata's own builds only. On downloads the Loop file (Qwen4-35B-A3B-Loop.safetensors, 147 MB) and counts it in the memory plan; off leaves it out of the download and the plan | launcher-flag | opt-in |
| `--ple q4/q8` | the PLE n-gram table of Qwen4-35B-A3B: Q4 (Qwen4-35B-A3B-PLE-Q4.gguf, 11.5 GB) or Q8_0 (21.8 GB, more exact). Nothing said: the fit rule of strata_control/qwen4_fit.py (Q8_0 only when the RAM also holds it) | launcher-flag | default |
| `--model Compact/Balanced/Ultra/UD-Q4_K_XL` | the build of Qwen4-35B-A3B: Compact for a 12 to 16 GB card, Balanced for 24 GB, Ultra for 32 GB or more (qwen4_fit.VRAM_BUILDS, one table; a Mac or Spark pool takes the biggest that fits); the fourth build UD-Q4_K_XL is Unsloth's GGUF (community-supported, the same engine, shard 2 holds the PLE table so --ple is not used), listed next to the three and never recommended by the rule | launcher-flag | default |
| `--model GSQ-RCO-IQ2_S/GSQ-RCO-IQ3_XXS/GSQ-RCO-IQ3_S` | ISTA-DASLab's GSQ-RCO GGUFs of Qwen4-35B-A3B (2.75, 3.25 and 3.50 bits per weight; community-supported, the same engine, never recommended by the rule): their own draft layer is the block blk.40 inside the file (no download, 576 MiB on the card), shard 2 is the Q8_0 PLE table; offered on NVIDIA and AMD cards with engine 0.1.76 or newer only, hidden on a Mac and on Intel Arc; the Control's --spec 3 is unchanged (PR #8499 measured 3 best of 2, 3, 4 on one R9700) | launcher-flag | opt-in |
| `--mtp auto/on/off` | the MTP sidecar of Qwen4-35B-A3B (Qwen4-35B-A3B-MTP.strata, 375 MB, in the default download set): the model's own multi-token-prediction layer drafts several tokens per step and the model checks them in one pass, so the answers are the same. auto (the default) lets the engine decide at start, on forces it, off leaves it out | launcher-flag | default |
| `--vision on/off/gpu/cpu` | pictures for Qwen4-35B-A3B: on by default (the Vision shard Qwen4-35B-A3B-Vision.strata, 893 MB, is in the download set); off leaves the shard out. Only on an engine that says images=1 (serve starts without the reader and says so otherwise) | launcher-flag | default |
| `--vision FILE` | the Vision shard of Qwen4-35B-A3B the engine reads pictures with (flag name in qwen4_family.ENGINE_FILE_FLAGS, provisional until Q4-CORE's CORE-API.md); serve takes it out when the engine does not say images=1 | engine-flag | default |
| `--native FILE --ple-gguf FILE (engine)` | how the engine is handed the Qwen4-35B-A3B model (.strata) and its PLE table (.gguf): one table, qwen4_family.ENGINE_FILE_FLAGS, provisional until Q4-CORE's CORE-API.md | engine-flag | default |
| `--loop-adapter FILE --loop-passes 2 --loop-coda universal/compact (engine)` | Per model source and graphics-card make (qwen4_family.LOOP_READY: Strata builds on NVIDIA, AMD and Mac; the Unsloth UD-Q4_K_XL build on NVIDIA and Mac, coming on AMD). The Loop file, 2 passes and the coda (compact only for the Compact build, universal for Balanced, Ultra and UD-Q4_K_XL), never --loop-direct-t1 (the server's own option, made from the config key), made from the run config key `qwen4_loop` at the start (only when Loop is on; off passes nothing) | engine-flag | opt-in |
| `STRATA_QWEN4_SOURCE` | a base URL that holds the Qwen4-35B-A3B files (a source set by hand comes first; the shipped list is the public Hugging Face repo and its two ModelScope copies, www.modelscope.ai and www.modelscope.cn, in the order of the Download source setting; `released` is true in data/qwen4-sources.json since 0.2.26) | env | opt-in |
| `STRATA_QWEN4_SHOW` | 1 lists Qwen4-35B-A3B in the model list without a source or a file (the tests and the owner use it); the release itself is the one word released in data/qwen4-sources.json | env | research |
| `qwen4_mtp (run config key)` | the sidecar's path in the run config; serve makes the engine's MTP flags from it at the start (qwen4_family.mtp_engine_args). Not kept in the arguments, because Control reads `--mtp <folder>` as Flash-Next's draft layer | launcher-flag | default |
| `qwen4_mtp_mode (run config key)` | the word next to the sidecar's path: auto (also when absent) or on (forced); no path = off | launcher-flag | default |
| `qwen4_loop (run config key)` | Counts where qwen4_family.LOOP_READY says so (the Unsloth UD-Q4_K_XL build: NVIDIA and Mac; coming on AMD). The Loop file's path in the run config, present only when Loop is on; serve makes `--loop-adapter FILE --loop-passes 2 --loop-coda C` from it (the UD-Q4_K_XL build also starts without the draft layer while Loop is on; the server bypasses the Loop for Effort Off itself) at the start | launcher-flag | opt-in |
| `effort (run config key)` | the thinking effort of Qwen4-35B-A3B (off / low / high / xhigh) the launcher writes next to the plain `thinking` switch; serve turns it into the config's reasoning_effort | launcher-flag | default |
| `--effort off/low/high/xhigh (setup)` | setup's thinking effort of Qwen4-35B-A3B: written to the run config key `effort` (and the plain `thinking` switch beside it); the launcher's --effort is the same setting | setup-flag | default |
| `--loop on/off (setup)` | Counts where qwen4_family.LOOP_READY says so (the Unsloth UD-Q4_K_XL build: NVIDIA and Mac; coming on AMD). setup's Loop choice for Qwen4-35B-A3B: on fetches Qwen4-35B-A3B-Loop.safetensors (147 MB) and writes the run config key `qwen4_loop` and the engine's loop flags (--loop-adapter, --loop-passes, --loop-coda); off (the default) fetches and writes nothing | setup-flag | opt-in |
| `--ple q4/q8 (setup)` | setup's PLE table choice for Qwen4-35B-A3B (the same setting as the launcher's --ple) | setup-flag | default |
| `STRATA_QWEN4_ON_MAIN` | ONE ENGINE (owner decision 2026-12-14, release 0.2.32): on NVIDIA (CUDA), Intel Arc (SYCL) and Mac (Metal) every Qwen4-35B-A3B .strata tier (Compact / Balanced / Ultra) runs on the main `strata` engine, always (the dense half is converted once and the routed experts run in place, the ones that do not fit the card in host RAM); the packages of those backends no longer hold strata-q4-lite, so this variable changes nothing there (0 cannot reach a program that is not in the package). Only AMD (HIP) keeps strata-q4-lite until the owner hands AMD over: there 1 puts a tier on the main engine and 0 (or unset, the default) keeps strata-q4-lite. A saved run config that still names strata-q4-lite keeps running as saved until the one-time move to the main engine (first Load, `strata models move-to-main`, or `strata update`) rewrites it. The host's switch sets it (qwen4.mjs QWEN4_ON_MAIN_SWITCH); no engine code reads the variable | env | default |
| `STRATA_QWEN4_STRP_PROFILE` | Off switch of the calibrated expert profile (0.2.33): on a CUDA GGUF install setup / `strata update` / Load publishes terminal/data/qwen4_strp_ranks.bin as expert-profile-40x256.bin and migrates an unmodified uniform profile (sha 2d2b771d...) to it (golden top-1 / KL equal or slightly better, decode +4..+30% on a spilling 12 GB card; answers change at noise level). STRATA_QWEN4_STRP_PROFILE=0 (also off / false / no) in the environment those commands run in: no profile is published or migrated (the uniform profile is written when none exists), and an already-published profile is never touched in either direction. SYCL / HIP / Metal are not affected. Python-side only: no engine code reads it. | env | rollback |
| `STRATA_QWEN4_BADMIT_COLD_COHORT_BUDGET` | Python-side cold BADMIT cohort token budget when STRATA_QWEN4_BADMIT_CONC_PREFILL=1 (clamped to [2048, 131072], default 34816 = 16 x (2048 + 128) = 8 x (4096 + 256) = 4 x (8192 + 512) so 16 x 2071, 8 x 4119, and 4 x 8215 chat-templated bursts pack cleanly into full cohorts without stranding a tail ticket into serial fallback). | env | opt-in |
| `STRATA_QWEN4_BADMIT_MIXED_COLD_BUDGET` | Python-side mixed-traffic cold BADMIT cohort token cap when active_decode > 0 and STRATA_QWEN4_BADMIT_CONC_PREFILL=1 (clamped to [2048, 32768], default 8192) to bound active decoders' ITL during concurrent cold arrivals. | env | opt-in |
| `STRATA_QWEN4_BADMIT_COLD_COALESCE_INIT_MS` | Python-side stage-1 adaptive cold BADMIT coalescing wait in ms when active_decode == 0 and STRATA_QWEN4_BADMIT_CONC_PREFILL=1 (clamped to [0.0, 50.0], default 7.0; 0 disables solo hold). | env | opt-in |
| `STRATA_QWEN4_BADMIT_COLD_COALESCE_GAP_MS` | Python-side stage-2 sliding inter-arrival gap in ms for cold BADMIT coalescing once >= 2 cold burst tickets arrive under STRATA_QWEN4_BADMIT_CONC_PREFILL=1 (clamped to [0.0, 20.0], default 2.5). | env | opt-in |
| `STRATA_QWEN4_BADMIT_COLD_COALESCE_MAX_MS` | Python-side hard upper bound in ms for adaptive cold BADMIT coalescing when active_decode == 0 and STRATA_QWEN4_BADMIT_CONC_PREFILL=1 (clamped to [0.0, 50.0], default 14.0). | env | opt-in |
| `STRATA_QWEN4_SCHED_HRRN_LREM` | Highest-response-ratio-next (HRRN) remaining-length priority for Qwen4-35B-A3B admission scheduling (default 0). | env | opt-in |
| `--lora FILE[:SCALE] (engine)` | Single-pass (passes=1) PEFT Safetensors LoRA loader for dense projections (GDN, QSA, shared expert, router gate) on q4_lite CUDA builds; compatible with --batch, CUDA graphs, --pipeline-windows, and MTP (default off). | engine-flag | opt-in |


## Serve-side scheduling, session, vision & NVMe switches (Terminal) (45)

Environment variables read by the Python serving frontend (`terminal/serve/`). All opt-in switches stay off unless enabled.

| Setting | What it does | Kind | Status |
|---|---|---|---|
| `STRATA_BIN_TOKEN_IPC` | Opt-in (default 0). Enables C-speed strata_session_hash64 via libnvme_streamer.so (with pure-Python fallback), single-pack int32 array/memoryview sharing across hash/CRC/Merkle/IPC, optional orjson request-body parsing, and binary BGENI/GENI framing. | env | opt-in |
| `STRATA_FAST_PROMPT_PREP` | Opt-in (default 0). Pre-warms fork tokenizer offload workers by inheriting the parent tokenizer via copy-on-write and uses fail-closed special-token hist_marks boundary slicing in extract_base_prefix() to avoid double-tokenizing long static prefixes. | env | opt-in |
| `STRATA_ADMIT_FIFO` | Strict FIFO admission ordering when set to 1; default 0 allows short-first / priority admission. | env | opt-in |
| `STRATA_ADMIT_INTERLEAVE_AGED` | Interleave aged long-prompt waiters with short interactive turns under admission backpressure (default 0). | env | opt-in |
| `STRATA_ADMIT_MAX_WAIT_S` | Aging deadline in seconds after which a waiting long prompt is promoted ahead of newer short turns (default 30). | env | opt-in |
| `STRATA_ADMIT_SHORT_FIRST` | Token threshold below which interactive turns are admitted ahead of deep prefills (0 disables; e.g. 2048). | env | opt-in |
| `STRATA_BADMIT_HEAVY_MAX_DELTA` | Maximum delta-token ceiling for grouping heavy prefill tickets in batch admission (e.g. 5120). | env | opt-in |
| `STRATA_BADMIT_HEAVY_PREP_WINDOW_MS` | Coalescing preparation window in milliseconds for heavy batch-admission tickets (default 0). | env | opt-in |
| `STRATA_BADMIT_STEAL_IDLE_LEASE` | Allow batch admission to reclaim idle session slot leases without stalling pending cohorts (default 0). | env | opt-in |
| `STRATA_BASE_MIN_TOKENS` | Minimum shared root prefix length in tokens before base-prefix capture and cloning activates (default 2048). | env | opt-in |
| `STRATA_BASE_PREFIX_CLONE` | Enable zero-leak shared-prefix cloning across concurrent sessions sharing a common root prompt (default 0). | env | opt-in |
| `STRATA_BATCH_ADMIT_PREP_WINDOW_MS` | Short coalescing preparation window in milliseconds before dispatching a batch-admit cohort (default 0). | env | opt-in |
| `STRATA_BINARY_IPC` | Use compact binary token-ID IPC framing between the Python server and the native engine process (default 0). | env | opt-in |
| `STRATA_CACHE_TELEMETRY` | Emit 2026 prompt cache write/tier/TTL telemetry in usage JSON and X-Strata-Cache-* / Server-Timing HTTP headers, and honor prompt_cache_retention, prompt_cache_options, and Anthropic cache_control.ttl (default 0). | env | opt-in |
| `STRATA_CANONICAL_TOOLS` | Canonicalize tool-definition ordering and formatting to maximize prompt-prefix cache hit rate (default 0). | env | opt-in |
| `STRATA_DELTA_ADMIT` | On by default (1); set to 0 to disable delta-token admission accounting for warm multi-turn sessions. | env | rollback |
| `STRATA_DELTA_ADMIT_TIER2` | Extend delta-token admission accounting to tier-2 (NVMe/host-cached) session resumes (default 0). | env | opt-in |
| `STRATA_HASH_V2_PREHYDRATE` | Trigger speculative NVMe session pre-hydration on v2 prefix-hash matches before slot prepare (default 0). | env | opt-in |
| `STRATA_HTTP_KEEPALIVE` | Enable HTTP/1.1 persistent keep-alive connections on the OpenAI-compatible server socket (default 0). | env | opt-in |
| `STRATA_IPC_DELTA` | Send only new suffix token IDs over binary IPC when a resident session continues in-place (default 0). | env | opt-in |
| `STRATA_LOGPROBS_OPENAI_COMPAT` | Emit OpenAI-compatible top_logprobs schema fields on chat/completions responses (default 0). | env | opt-in |
| `STRATA_MSG_PREFIX_CACHE` | Cache tokenized message prefixes in the server frontend (1 = standard, 2 = fast orjson path; default 0). | env | opt-in |
| `STRATA_NVME_BIN_TOKENS` | Store session token arrays in compact binary format inside NVMe session streamer checkpoints (default 0). | env | opt-in |
| `STRATA_NVME_HIGH_GIB` | High-watermark disk usage threshold in GiB at which the NVMe cache reaper starts LRU eviction (default 700). | env | opt-in |
| `STRATA_NVME_LOW_GIB` | Low-watermark target in GiB to which the NVMe cache reaper trims persisted sessions during eviction (default 600). | env | opt-in |
| `STRATA_NVME_MIN_FREE_GIB` | Emergency filesystem free-space floor in GiB enforced by the NVMe cache reaper via statvfs (default 350). | env | opt-in |
| `STRATA_NVME_PREHYDRATE_OVERLAP` | Overlap speculative NVMe checkpoint hydration with request preparation in session_router (default 0). | env | opt-in |
| `STRATA_NVME_REAPER` | Start the background NVMe session-cache reaper daemon enforcing TTL, watermarks, and free-space floor (default 0). | env | opt-in |
| `STRATA_NVME_TTL_SEC` | Maximum age in seconds before idle NVMe session checkpoints expire under the background reaper (default 604800 = 7 days). | env | opt-in |
| `STRATA_PARALLEL_SOLO` | Set to 0 to keep single-user requests in the unified batch slot path rather than switching to solo buffers. | env | rollback |
| `STRATA_SESSION_HASH` | Derive deterministic session routing IDs from conversation message prefixes when clients omit explicit IDs (default 0). | env | opt-in |
| `STRATA_SESSION_HASH_V2` | Enable version-2 multi-depth prefix hashing in the session router for faster cache lookup and base cloning (default 0). | env | opt-in |
| `STRATA_SLOT_HELD_FAST_META` | Use fast metadata lookup for sessions already holding a live VRAM slot lease during admission (default 0). | env | opt-in |
| `STRATA_STRICT_SESSION_LEASE` | Prevent pass-1 slot stealing from active leased sessions so multi-turn state stays resident in VRAM (default 0). | env | opt-in |
| `STRATA_TOK_OFFLOAD_WORKERS` | Number of background worker threads for offloading long-prompt tokenization off the async HTTP event loop. | env | opt-in |
| `STRATA_TOOL_MARKUP_RETRY` | On by default (1); set to 0 to pass malformed tool-call markup through as text instead of issuing a retry. | env | rollback |
| `STRATA_UNIFIED_SESSION_LEASE` | Route Chat Completions and Responses API traffic through the unified session lease manager (default 0). | env | opt-in |
| `STRATA_VISION_LAZY` | Load the vision encoder on demand and unload after idle timeout so text-only workloads keep maximum VRAM headroom (default 0). | env | opt-in |
| `STRATA_VISION_IDLE_S` | Idle timeout in seconds before a lazily loaded vision encoder is unloaded (default 300). | env | opt-in |
| `STRATA_HTTP_TCP_NODELAY` | On by default (1); set to 0 to disable TCP_NODELAY (disable_nagle_algorithm) on HTTP and SSE server sockets. | env | rollback |
| `STRATA_SSE_KEEPALIVE_S` | Opt-in interval in seconds to emit SSE keepalive comment heartbeats while a streaming request waits in queue or runs a long prefill (default 0, disabled). | env | opt-in |
| `STRATA_VISION_GPU_DEV` | CUDA device index for the GPU vision encoder (e.g. '0'), or 'auto'/'max_free' to pick the GPU with maximum free VRAM (default unset; falls back to existing cuda_device=2 under STRATA_VISION_LAZY=1). | env | opt-in |
| `STRATA_LINEAGE_MEM_MAX_MIB` | Maximum in-memory byte cap in MiB for the ResponseLineageStore response cache (default 64). | env | opt-in |
| `STRATA_LINEAGE_TTL_SEC` | Maximum age in seconds before response_lineage.sqlite rows expire under the background reaper (default inherits STRATA_NVME_TTL_SEC = 604800 = 7 days). | env | opt-in |
| `STRATA_LINEAGE_MAX_ROWS` | Maximum retained rows per table in response_lineage.sqlite enforced by the background reaper (default 50000). | env | opt-in |

## Serve-side scheduling, session, vision & NVMe switches (Terminal) (53)

Environment variables read by the Python serving frontend (`terminal/serve/`). All opt-in switches stay off unless enabled.

| Setting | What it does | Kind | Status |
|---|---|---|---|
| `STRATA_BIN_TOKEN_IPC` | Opt-in (default 0). Enables C-speed strata_session_hash64 via libnvme_streamer.so (with pure-Python fallback), single-pack int32 array/memoryview sharing across hash/CRC/Merkle/IPC, optional orjson request-body parsing, and binary BGENI/GENI framing. | env | opt-in |
| `STRATA_FAST_PROMPT_PREP` | Opt-in (default 0). Pre-warms fork tokenizer offload workers by inheriting the parent tokenizer via copy-on-write and uses fail-closed special-token hist_marks boundary slicing in extract_base_prefix() to avoid double-tokenizing long static prefixes. | env | opt-in |
| `STRATA_ADMIT_FIFO` | Strict FIFO admission ordering when set to 1; default 0 allows short-first / priority admission. | env | opt-in |
| `STRATA_ADMIT_INTERLEAVE_AGED` | Interleave aged long-prompt waiters with short interactive turns under admission backpressure (default 0). | env | opt-in |
| `STRATA_ADMIT_MAX_WAIT_S` | Aging deadline in seconds after which a waiting long prompt is promoted ahead of newer short turns (default 30). | env | opt-in |
| `STRATA_ADMIT_SHORT_FIRST` | Token threshold below which interactive turns are admitted ahead of deep prefills (0 disables; e.g. 2048). | env | opt-in |
| `STRATA_BADMIT_HEAVY_MAX_DELTA` | Maximum delta-token ceiling for grouping heavy prefill tickets in batch admission (e.g. 5120). | env | opt-in |
| `STRATA_BADMIT_HEAVY_PREP_WINDOW_MS` | Coalescing preparation window in milliseconds for heavy batch-admission tickets (default 0). | env | opt-in |
| `STRATA_BADMIT_STEAL_IDLE_LEASE` | Allow batch admission to reclaim idle session slot leases without stalling pending cohorts (default 0). | env | opt-in |
| `STRATA_BASE_MIN_TOKENS` | Minimum shared root prefix length in tokens before base-prefix capture and cloning activates (default 2048). | env | opt-in |
| `STRATA_BASE_PREFIX_CLONE` | Enable zero-leak shared-prefix cloning across concurrent sessions sharing a common root prompt (default 0). | env | opt-in |
| `STRATA_BATCH_ADMIT_PREP_WINDOW_MS` | Short coalescing preparation window in milliseconds before dispatching a batch-admit cohort (default 0). | env | opt-in |
| `STRATA_BINARY_IPC` | Use compact binary token-ID IPC framing between the Python server and the native engine process (default 0). | env | opt-in |
| `STRATA_CACHE_TELEMETRY` | Emit 2026 prompt cache write/tier/TTL telemetry in usage JSON and X-Strata-Cache-* / Server-Timing HTTP headers, and honor prompt_cache_retention, prompt_cache_options, and Anthropic cache_control.ttl (default 0). | env | opt-in |
| `STRATA_CANONICAL_TOOLS` | Canonicalize tool-definition ordering and formatting to maximize prompt-prefix cache hit rate (default 0). | env | opt-in |
| `STRATA_DELTA_ADMIT` | On by default (1); set to 0 to disable delta-token admission accounting for warm multi-turn sessions. | env | rollback |
| `STRATA_DELTA_ADMIT_TIER2` | Extend delta-token admission accounting to tier-2 (NVMe/host-cached) session resumes (default 0). | env | opt-in |
| `STRATA_HASH_V2_PREHYDRATE` | Trigger speculative NVMe session pre-hydration on v2 prefix-hash matches before slot prepare (default 0). | env | opt-in |
| `STRATA_HTTP_KEEPALIVE` | Enable HTTP/1.1 persistent keep-alive connections on the OpenAI-compatible server socket (default 0). | env | opt-in |
| `STRATA_IPC_DELTA` | Send only new suffix token IDs over binary IPC when a resident session continues in-place (default 0). | env | opt-in |
| `STRATA_LOGPROBS_OPENAI_COMPAT` | Emit OpenAI-compatible top_logprobs schema fields on chat/completions responses (default 0). | env | opt-in |
| `STRATA_MSG_PREFIX_CACHE` | Cache tokenized message prefixes in the server frontend (1 = standard, 2 = fast orjson path; default 0). | env | opt-in |
| `STRATA_NVME_BIN_TOKENS` | Store session token arrays in compact binary format inside NVMe session streamer checkpoints (default 0). | env | opt-in |
| `STRATA_NVME_HIGH_GIB` | High-watermark disk usage threshold in GiB at which the NVMe cache reaper starts LRU eviction (default 700). | env | opt-in |
| `STRATA_NVME_LOW_GIB` | Low-watermark target in GiB to which the NVMe cache reaper trims persisted sessions during eviction (default 600). | env | opt-in |
| `STRATA_NVME_MIN_FREE_GIB` | Emergency filesystem free-space floor in GiB enforced by the NVMe cache reaper via statvfs (default 350). | env | opt-in |
| `STRATA_NVME_PREHYDRATE_OVERLAP` | Overlap speculative NVMe checkpoint hydration with request preparation in session_router (default 0). | env | opt-in |
| `STRATA_NVME_REAPER` | Start the background NVMe session-cache reaper daemon enforcing TTL, watermarks, and free-space floor (default 0). | env | opt-in |
| `STRATA_NVME_TTL_SEC` | Maximum age in seconds before idle NVMe session checkpoints expire under the background reaper (default 604800 = 7 days). | env | opt-in |
| `STRATA_PARALLEL_SOLO` | Set to 0 to keep single-user requests in the unified batch slot path rather than switching to solo buffers. | env | rollback |
| `STRATA_SESSION_HASH` | Derive deterministic session routing IDs from conversation message prefixes when clients omit explicit IDs (default 0). | env | opt-in |
| `STRATA_SESSION_HASH_V2` | Enable version-2 multi-depth prefix hashing in the session router for faster cache lookup and base cloning (default 0). | env | opt-in |
| `STRATA_SLOT_HELD_FAST_META` | Use fast metadata lookup for sessions already holding a live VRAM slot lease during admission (default 0). | env | opt-in |
| `STRATA_STRICT_SESSION_LEASE` | Prevent pass-1 slot stealing from active leased sessions so multi-turn state stays resident in VRAM (default 0). | env | opt-in |
| `STRATA_TOK_OFFLOAD_WORKERS` | Number of background worker threads for offloading long-prompt tokenization off the async HTTP event loop. | env | opt-in |
| `STRATA_TOOL_MARKUP_RETRY` | On by default (1); set to 0 to pass malformed tool-call markup through as text instead of issuing a retry. | env | rollback |
| `STRATA_UNIFIED_SESSION_LEASE` | Route Chat Completions and Responses API traffic through the unified session lease manager (default 0). | env | opt-in |
| `STRATA_VISION_LAZY` | Load the vision encoder on demand and unload after idle timeout so text-only workloads keep maximum VRAM headroom (default 0). | env | opt-in |
| `STRATA_VISION_IDLE_S` | Idle timeout in seconds before a lazily loaded vision encoder is unloaded (default 300). | env | opt-in |
| `STRATA_HTTP_TCP_NODELAY` | On by default (1); set to 0 to disable TCP_NODELAY (disable_nagle_algorithm) on HTTP and SSE server sockets. | env | rollback |
| `STRATA_SSE_KEEPALIVE_S` | Opt-in interval in seconds to emit SSE keepalive comment heartbeats while a streaming request waits in queue or runs a long prefill (default 0, disabled). | env | opt-in |
| `STRATA_VISION_GPU_DEV` | CUDA device index for the GPU vision encoder (e.g. '0'), or 'auto'/'max_free' to pick the GPU with maximum free VRAM (default unset; falls back to existing cuda_device=2 under STRATA_VISION_LAZY=1). | env | opt-in |
| `STRATA_LINEAGE_MEM_MAX_MIB` | Maximum in-memory byte cap in MiB for the ResponseLineageStore response cache (default 64). | env | opt-in |
| `STRATA_LINEAGE_TTL_SEC` | Maximum age in seconds before response_lineage.sqlite rows expire under the background reaper (default inherits STRATA_NVME_TTL_SEC = 604800 = 7 days). | env | opt-in |
| `STRATA_LINEAGE_MAX_ROWS` | Maximum retained rows per table in response_lineage.sqlite enforced by the background reaper (default 50000). | env | opt-in |
| `STRATA_BADMIT_THINK_REWIND` | Enable `<think>`-aware turn-checkpoint (`turn_k`) prefix matching inside batch admission (`BADMIT`) so stripped multi-turn prompts join cohorts cleanly (default 0). | env | opt-in |
| `STRATA_BADMIT_ZERO_WAIT_BYPASS` | Bypass the `BADMIT` coalescing wait (`0 ms`) for over-delta leaders and idle single-request arrivals when no cohort can form (default 0). | env | opt-in |
| `STRATA_FAST_BINARY_PREFIX` | Use zero-copy `memoryview(array('i'))` `O(log N)` binary-search prefix matching in scheduler and slot admission (default 0). | env | opt-in |
| `STRATA_NVME_SINGLEFLIGHT` | Coalesce concurrent inflight `NVME_HYDRATE_START` and `NVME_CLONE_BASE` IPC requests with single-sibling leader promotion (default 0). | env | opt-in |
| `STRATA_SINGLEFLIGHT_HIERARCHY` | Deduplicate concurrent `L0 -> L1 -> L2` forked-agent prefix captures via hierarchical singleflight with single-sibling promotion (default 0). | env | opt-in |
| `STRATA_TAIL_CHUNK_ANCHOR` | Compute 2048-token prompt-tail floor anchors on non-ephemeral requests for prefix-sharing continuity (default 0). | env | opt-in |
| `STRATA_TAIL_CHUNK_ANCHOR_WIRE` | Emit `tail_anchor=<N>` on engine IPC commands when `STRATA_TAIL_CHUNK_ANCHOR=1` and the engine supports tail-chunk anchor fusion (default 0). | env | opt-in |
| `STRATA_TURN_K_LINEAGE` | Register pre-`<think>` `turn_k` prefix aliases in `session_router` so evicted multi-turn sessions rehydrate cleanly to their parked checkpoint (default 0). | env | opt-in |

