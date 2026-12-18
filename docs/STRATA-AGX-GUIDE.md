# Strata-AGX Operator & Agent Guide

Strata-AGX adds opt-in multi-GPU CUDA optimizations, prefix caching, bounded direct-NVMe session persistence, and quality add-ons on top of [Niko1221/Strata](https://github.com/Niko1221/Strata). Every optimization is opt-in: with `STRATA_Q4_OPT=0`, the engine stays byte-identical to the upstream baseline.

This guide gives human operators and automated AI agents a clear map of the curated profiles, architecture-specific switches, safety boundaries, and HTTP cache contracts. For the exhaustive, auto-generated flag register, see [docs/SETTINGS.md](SETTINGS.md).

---

## 1. Quickstart: Curated Profiles & Turnkey Recipes

Instead of hand-tuning hundreds of environment variables, start from one of the four ready-to-run server recipes in `configs/` or the consolidated preset catalog in [configs/agx-profiles.json](../configs/agx-profiles.json).

### Ready-to-Run Server Configs

| Config File | Target Hardware | Quantization | Topology | Concurrent Slots |
| :--- | :--- | :--- | :--- | :--- |
| `configs/qwen4-35b-iq3xxs-4x4090.json` | 4× RTX 4090 (`sm_89`, 96 GiB) | `IQ3_XXS` | 4-stage pipeline (`--layer-split 11,22,32 --split-device 3,2,1`) | 16 × 512K |
| `configs/qwen4-35b-q3kxxs-4x4090.json` | 4× RTX 4090 (`sm_89`, 96 GiB) | `Q3_K_XXS` | 4-stage pipeline (`--layer-split 11,22,32 --split-device 3,2,1`) | 16 × 512K |
| `configs/qwen4-35b-iq3xxs-2x3090-asym.json` | 2× RTX 3090 (`sm_86`, 48 GiB) | `IQ3_XXS` | Asymmetric 2-stage (`--layer-split 14 --split-device 1`, 2.5 GiB GPU0 display reserve) | 4 × 512K |
| `configs/qwen4-35b-q3kxxs-2x3090-asym.json` | 2× RTX 3090 (`sm_86`, 48 GiB) | `Q3_K_XXS` | Asymmetric 2-stage (`--layer-split 12 --split-device 1`, 2.5 GiB GPU0 display reserve) | 4 × 512K |

### Preset Profiles (`configs/agx-profiles.json`)

| Profile Name | Hardware Class | Purpose |
| :--- | :--- | :--- |
| `ada-4x4090-max-concurrency` | 4× RTX 4090 (`sm_89`) | Peak prefill, decode, and 16-user concurrent throughput (`512K` context). |
| `ada-4x4090-max-quality` | 4× RTX 4090 (`sm_89`) | Maximum numerical fidelity: `BF16` or `Q8_0` PLE, optional LoRA/Loop adapters, strict zero-drift paths. |
| `ampere-2x3090-asym` | 2× RTX 3090 (`sm_86`) | Dual-3090 workstation serving with display headroom on GPU0, INT8 Tensor Core prefill, and Ampere `cp.async` decode kernels. |
| `safe-minimal` | Any CUDA GPU | Baseline parity and debugging mode (`STRATA_Q4_OPT=0`, `STRATA_RTX30_Q4=0`). |

### Launching a Server

```bash
# 4x RTX 4090 (Ada sm_89)
python3 terminal/serve/server.py --config configs/qwen4-35b-iq3xxs-4x4090.json

# 2x RTX 3090 (Ampere sm_86, asymmetric display + headless GPU)
python3 terminal/serve/server.py --config configs/qwen4-35b-q3kxxs-2x3090-asym.json
```

For build instructions (`build-q4lite` for `sm_89` and `build-q4lite-sm86` for `sm_86`), see the [README Quickstart](../README.md#quickstart) and [docs/SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md).

---

## 2. Flag Classification by Architecture & Purpose

All active Strata-AGX flags fall into four clean functional groups plus a list of unsafe combinations to avoid.

### 2.1 Universal Flags (Ada, Ampere, Hopper, Blackwell)

These flags work cleanly across all CUDA `sm_80+` GPUs and the Python serving plane:

- **Prefix Caching & Direct-NVMe Persistence:** `STRATA_SHARED_KV_POOL=1`, `STRATA_PREFIX_COW=1`, `STRATA_MERKLE_CACHE=1`, `STRATA_NVME_PERSIST=1`, `STRATA_NVME_DELTA_V2=1`, `STRATA_NVME_STREAM_HYDRATE=1`, `STRATA_NVME_REAPER=1`, `STRATA_TBW_SOFT_GB_DAY=150`, `STRATA_TBW_HARD_GB_DAY=200`, `STRATA_CONV_PARK_KEEP_CKPTS=2`, `STRATA_CONV_RAM_BASE_DEDUP=1`, `STRATA_CONV_ADMIT_GDSF=1`, `STRATA_ASYNC_BASE_SAVE=1`.
- **Sparse Attention & Indexer:** `STRATA_QSA_IDX_FP8=1` (uses native FP8 conversion on `sm_89+` and a constant-memory lookup table on `sm_80`/`sm_86`; keep `STRATA_QSA_IDX_FP16=0` when enabled), `STRATA_QSA_TOPK_GVR=1`, `STRATA_QSA_TOPK_REG_NOSPILL=1`, `STRATA_QSA_SHARED_PREFIX_DEDUP=1`.
- **Prefill & Decode Core:** `STRATA_PF_GEMM_FUSED_SCALE_EPILOGUE=1`, `STRATA_QWEN4_PF_W8I8=1`, `STRATA_QWEN4_PF_W8I8_T256=1`, `STRATA_QWEN4_PF_MOE_GROUPED=1`, `STRATA_QWEN4_PF_F16A_OPT=1`, `STRATA_QWEN4_PF_F16A_FAST=2`, `STRATA_QWEN4_PF_GDN_FUSE=1`, `STRATA_QWEN4_GDN_PINGPONG=1`, `STRATA_QWEN4_INGRAPH_ZERO_EPOCH=1`, `STRATA_THREAD_LOCAL_CUDA_DEV=1`, `STRATA_GDN_AB_SPLIT_T=1`, `STRATA_MMVQ_IL_V2=1`, `STRATA_MMVQ_IL_V2_EXT=1`.
- **Speculative Decoding & Scheduler:** `STRATA_BATCH_ADMIT=1`, `STRATA_BATCH_MTP=1`, `STRATA_BATCH_MTP_MODE=shared`, `STRATA_PIPED_MTP=1`, `STRATA_PIPED_CONCURRENT=1`, `STRATA_ADAPTIVE_BYIELD=1`, `STRATA_MAIN_SS_AUTO_RELEASE=1`, `STRATA_SUFFIX_EPOCH_TABLE=1`, `STRATA_SUFFIX_SAM_528K=1`, `STRATA_PIPED_LOOKUP=1`.
- **Serving Plane IPC & Compatibility:** `STRATA_FAST_PROMPT_PREP=1`, `STRATA_BINARY_IPC=1`, `STRATA_BIN_TOKEN_IPC=1`, `STRATA_IPC_DELTA=1`, `STRATA_HTTP_TCP_NODELAY=1`, `STRATA_CANONICAL_TOOLS=1`, `STRATA_LOGPROBS_OPENAI_COMPAT=1`.
- **Quantization-Specific MoE Dispatch:**
  - For **`IQ3_XXS`**: `STRATA_SH9_IQ3S=1`, `STRATA_QWEN4_DECODE_MOE_FUSED_IQ=1`, `STRATA_QWEN4_PF_MOE_KSCALAR_I8TC=0`.
  - For **`Q3_K_XXS`**: `STRATA_SH9_IQ3S=0`, `STRATA_QWEN4_DECODE_MOE_FUSED_IQ=0`, `STRATA_QWEN4_DECODE_MOE_KSCALAR=1`, `STRATA_QWEN4_PF_MOE_KSCALAR_I8TC=1` (unified `sm_80+` INT8 Tensor Core MoE prefill), `STRATA_QWEN4_PF_MOE_KSCALAR_MIN_T=65`.

### 2.2 Ada Lovelace (`sm_89` / RTX 4090) Specific Flags

Enable these on Ada Lovelace GPUs (`sm_89`) with hardware FP8 E4M3 Tensor Cores and large L2 caches:

- **FP8 Dense Prefill & Indexer:** `STRATA_PF_W8_CACHE=1`, `STRATA_PF_W8_CACHE_MIB=768`, `STRATA_PF_W8_PER_ROW=1`, `STRATA_PF_W8_FREEZE_ON_SERVE=1`, `STRATA_PF_FP8_MIN_T=128`, `STRATA_PF_FP8_PER_TOKEN=1`, `STRATA_PF_FP8_PAIR_TICKET=1`, `STRATA_QWEN4_QSA_IDX_Q32=1`, `STRATA_QWEN4_PF_MOE_ASYNC_PIPE=1`.
- **Ada Kernel Tuning:** `STRATA_MMVQ_IL_89_WIDE=1`, `STRATA_MMVQ_IL_PF=1`, `STRATA_QSA_HALVE_SM89=1`, `STRATA_TOPK_ACTIVE_SM89=1`, `STRATA_QWEN4_MOE_NC8=1`, `STRATA_QWEN4_MOE_NC8_DOWN_ONLY=1`, `STRATA_QWEN4_GR_UP_ZERO_ULP=1`, `STRATA_QWEN4_PF_COMBINE_GR_FUSE=1`, `STRATA_QWEN4_PF_LM_HC_UPMIX=2`, `STRATA_QWEN4_PA_F16TC_FAST=1`.
- **4-GPU Pipeline Topology:** `STRATA_QWEN4_SPLIT_HEAD_HOST=1`, `STRATA_QWEN4_SPLIT_HEAD_GPU0=1` (places the split `lm_head` peer half on GPU0 for balanced VRAM headroom), `STRATA_QWEN4_PP4_GROUP_BALANCE=1`, `STRATA_PIPED_MTP_ADAPTIVE_DEPTH=1`, `STRATA_HOST_CCD0_AFFINITY=1`.
- **Note for `Q3_K_XXS` on 4× RTX 4090:** Keep `STRATA_QWEN4_MOE_W64_TC=0` (4-GPU verify batches stay below the tile threshold, and disabling it preserves strict `KL = 0.0` on layer 2 prefill).

### 2.3 Ampere (`sm_86` / RTX 3090) Specific Flags

Ampere GPUs lack hardware FP8 Tensor Cores (`sm_86`) and have a smaller 6 MiB L2 cache. Use the INT8 Tensor Core and `cp.async` staged decode stack:

- **Ampere Master & Dense Prefill:** `STRATA_RTX30_Q4=1`, `STRATA_RTX30_Q4_PF_DENSE_MODE=i8`, `STRATA_SELECT_F16=1`, `STRATA_PF_W8_CACHE=0`, `STRATA_QWEN4_QSA_IDX_Q32=0`.
- **Ampere Decode Kernels:** `STRATA_AMPERE_SM86_STAGE=8` (`cp.async.cg` shared-memory staged MMVQ), `STRATA_Q8_BM64_DEC=1` (or `STRATA_Q6K_BM64_DEC=1` for `Q6_K` heads), `STRATA_RMSNORM_HOIST=1`, `STRATA_GDN_GROUPS_QFUSE_COMMIT=1`, `STRATA_BATCH_FIXED_GRAPH_BUCKETS=1`.
- **Dual-3090 Asymmetric VRAM Budget:** `STRATA_SHARED_KV_CELLS=2097152` (4 slots × 512K), `STRATA_QWEN4_SPLIT_HEAD_HOST=0`, `--vram-reserve-mib 2500 --vram-reserve-later-mib 250`. Use `--layer-split 14` for `IQ3_XXS` (larger expert footprint on GPU1) and `--layer-split 12` for `Q3_K_XXS`.

### 2.4 Quality-Lift Optional Add-Ons

- **Higher-Precision PLE N-Gram Tables:** Select `--ple-gguf <path>` with `IQ4_NL`, `Q8_0`, or `BF16` tables (`STRATA_PLE_COMPACT=1`, `STRATA_QWEN4_PLE_COMPACT_Q8=1`, `STRATA_PLE_COPY_STREAM=1`, `STRATA_PLE_GATHER_POOL=1`, `STRATA_PLE_HUGEPAGE_RAM=1`).
- **Hugepages Note:** Setting `STRATA_PLE_HUGEPAGE_RAM=1` cuts PLE RAM lock boot time by ~3–4× when backed by hugepages. If `STRATA_THP_DISABLE=1` is active, anonymous transparent hugepages (`MADV_HUGEPAGE`) are blocked by the kernel and explicit `hugetlbfs` (`vm.nr_hugepages`) must be provisioned; setting `STRATA_THP_DISABLE=0` allows automatic 2 MiB anonymous THP for the PLE table while keeping `STRATA_CONV_NOHUGEPAGE=1` on conversation cache buffers.
- **LoRA & Loop Adapters:** `q4_lite` builds include adapter support (`STRATA_WITH_LOOP=1`). Pass `--lora <file>[:scale]` for single-pass LoRA adapters or `--loop-adapter <file> --loop-passes 2` for looped-core adapters.
- **Reasoning Effort & Tool Recovery:** Set `--effort off|low|high|xhigh` on the engine CLI, and `"tool_call_recovery": true`, `"fit_max_tokens": true`, `"reasoning_loop_recovery": true` in server configs when clients disable thinking on tool calls.
- **Lazy Vision Sidecar:** `STRATA_VISION_LAZY=1`, `STRATA_VISION_IDLE_S=300`, optional `STRATA_VISION_GPU_DEV=<ordinal>`.

---

## 3. Hard Safety Bans & Unsafe Combinations

Never enable the following flags or combinations in production configs:

| Forbidden Flag / Combination | Why It Is Banned | Safe Setting |
| :--- | :--- | :--- |
| `STRATA_SPLIT_MTP_BATCH=1` + `--layer-split` | Disables `STRATA_PIPED_CONCURRENT=1` on layer-split topologies, causing serialized prefill/decode stalls. | `STRATA_SPLIT_MTP_BATCH=0` |
| `STRATA_PREFILL_HELP=1` + `STRATA_PIPED_CONCURRENT=1` | Disables concurrent prefill/decode overlap. | `STRATA_PREFILL_HELP=0` |
| `STRATA_BATCH_SELF_COMMIT=1` + `STRATA_PIPED_MTP=1` | Incompatible with piped MTP (forced off at startup). | `STRATA_BATCH_SELF_COMMIT=0` |
| `STRATA_QWEN4_GDN_STATE_BF16=1` + `STRATA_QWEN4_GDN_PINGPONG=1` | Disables zero-copy GDN ping-pong buffers and adds precision loss. | `STRATA_QWEN4_GDN_STATE_BF16=0` |
| `STRATA_VHEAD_BITPLANE=1` on 24 GiB `sm_86` (`2×3090`) | Increases VRAM pressure and risks eviction/OOM on dual-3090 splits. | `STRATA_VHEAD_BITPLANE=0` |
| `STRATA_HANDOFF_FP8=1` / `STRATA_HANDOFF_FP8_ASYNC=1` | Lossy pipeline-stage handoff quantization (breaks `KL = 0.0` parity). | Keep `0` |
| `STRATA_LM_HEAD_FP8=1` / `STRATA_LM_HEAD_FP8_FAST=1` | Degrades rare-token, JSON, and tool-calling accuracy. | Keep `0` |
| `STRATA_QSA_TAU_PRUNE > 0` | Drops selected sparse-attention blocks (non-zero KL drift). | `STRATA_QSA_TAU_PRUNE=0` |
| `STRATA_QWEN4_PF_MOE_KSCALAR_FP8=1` | Superseded by `STRATA_QWEN4_PF_MOE_KSCALAR_I8TC=1` (FP8 triple-quant caused high layer error on K-scalar MoE). | Remove / keep `0` |
| `STRATA_ZERO_DRAM_SAMPLER=1` (unseeded requests) | Only valid for seeded FP8-head paths; unsafe for general serving. | `STRATA_ZERO_DRAM_SAMPLER=0` |

---

## 4. Automation & AI Agent Integration Contract

When automated agents or orchestrators drive Strata-AGX over HTTP:

### Deterministic Config Precedence

When resolving settings from [configs/agx-profiles.json](../configs/agx-profiles.json) and a recipe JSON:
1. Explicit process environment variables (`os.environ`) — highest priority
2. Recipe JSON `"env": { ... }`
3. Selected profile `"env"` + `"quant_overrides"`
4. `"_base_universal"` (when `inherit_universal` is `true`)

Before launching, validate all rules in `unsafe_guards` inside [configs/agx-profiles.json](../configs/agx-profiles.json) and run `python3 tools/settings_register.py --check` after any engine flag edit.

### Session Affinity & Prompt Cache Telemetry Headers

Set `STRATA_CACHE_TELEMETRY=1` (enabled by default in all recipes) to expose full prompt-cache observability on `/v1/chat/completions` and `/v1/responses`:

- **Request Header:** Pass a stable `X-Strata-Session-Id: <agent-or-thread-id>` across multi-turn agent loops so the router pins conversation state and avoids cold re-prefill.
- **Response Headers:**
  - `X-Strata-Cache-Status`: `HIT`, `PARTIAL`, or `MISS`
  - `X-Strata-Cache-Tier`: `gpu_slot`, `ram_base`, `nvme_v2`, or `none`
  - `X-Strata-Cache-TTL-Seconds` / `X-Strata-Cache-Expires-At`: retention window for NVMe-backed sessions
  - `Server-Timing`: server-side prefill, hydration, and decode timing breakdown
- **OpenAI Usage Payload:** Read `usage.prompt_tokens_details.cached_tokens` to track prefix reuse across turns.

---

## 5. Related Documentation

- [docs/SETTINGS.md](SETTINGS.md) — Complete auto-generated engine and server flag reference.
- [docs/BENCHMARKS.md](BENCHMARKS.md) — Verified throughput, latency, memory footprint, and paired accuracy benchmarks.
- [docs/SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md](SM89-ARCHITECTURE-AND-UPSTREAM-SYNC.md) — Engine architecture, multi-GPU topologies, verification gates, and upstream sync protocol.
