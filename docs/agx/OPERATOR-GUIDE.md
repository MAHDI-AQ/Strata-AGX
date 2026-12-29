# Strata-AGX Operator & Agent Guide

Strata-AGX adds opt-in multi-GPU CUDA optimizations, Merkle prefix caching, bounded direct-NVMe session persistence, and quality-lift add-ons (`BF16 PLE`, single-pass LoRA) on top of [Niko1221/Strata](https://github.com/Niko1221/Strata). Every optimization is opt-in: with `STRATA_Q4_OPT=0`, the engine stays byte-identical to the upstream baseline.

For the exhaustive auto-generated flag register, see [docs/SETTINGS.md](../SETTINGS.md). For dual-3090 benchmarks and power guidance, see [docs/AMPERE-DUAL-3090.md](AMPERE-DUAL-3090.md). For quantization/PLE/LoRA tradeoffs, see [docs/QUALITY-LIFT.md](QUALITY-LIFT.md).

---

## 1. Quickstart: Curated Profiles & Turnkey Recipes

Start from one of the four checked-in server configs in `configs/` or the preset catalog in [configs/agx-profiles.json](../../configs/agx-profiles.json). All four checked-in configs ship with `STRATA_THP_DISABLE=0`, `STRATA_PLE_HUGEPAGE_RAM=1`, `STRATA_CONV_NOHUGEPAGE=1`, `STRATA_SHARED_KV_POOL=1`, `STRATA_MERKLE_CACHE=1`, and `STRATA_QWEN4_W8_SAFE=3`.

### Ready-to-Run Server Configs

| Config File | Target Hardware | Quantization | Topology | Concurrent Slots |
| :--- | :--- | :--- | :--- | :--- |
| `configs/qwen4-35b-iq3xxs-4x4090.json` | 4× RTX 4090 (`sm_89`, 96 GiB) | `IQ3_XXS` | 4-stage pipeline (`--layer-split 11,22,32 --split-device 3,2,1`) | 16 × 512K |
| `configs/qwen4-35b-q3kxxs-4x4090.json` | 4× RTX 4090 (`sm_89`, 96 GiB) | `Q3_K_XXS` | 4-stage pipeline (`--layer-split 11,22,32 --split-device 3,2,1`) | 16 × 512K |
| `configs/qwen4-35b-iq3xxs-2x3090-asym.json` | 2× RTX 3090 (`sm_86`, 48 GiB, `300 W`/GPU cap) | `IQ3_XXS` | Asymmetric 2-stage (`--layer-split 14 --split-device 1`, 2.5 GiB GPU0 display reserve) | 4 × 512K |
| `configs/qwen4-35b-q3kxxs-2x3090-asym.json` | 2× RTX 3090 (`sm_86`, 48 GiB, `300 W`/GPU cap) | `Q3_K_XXS` | Asymmetric 2-stage (`--layer-split 12 --split-device 1`, 2.5 GiB GPU0 display reserve) | 4 × 512K |

### Preset Profiles (`configs/agx-profiles.json`)

| Profile Name | Hardware Class | Purpose |
| :--- | :--- | :--- |
| `ada-4x4090-max-concurrency` | 4× RTX 4090 (`sm_89`) | Peak prefill (`52.4K tok/s`), `16`-user decode (`2,537 tok/s`), `512K` resident KV. |
| `ada-4x4090-max-quality` | 4× RTX 4090 (`sm_89`) | Higher-precision `BF16` or `Q8_0` PLE with optional LoRA/Loop adapters. |
| `ampere-2x3090-asym` | 2× RTX 3090 (`sm_86`) | Dual-3090 desktop serving with `2.5 GiB` GPU 0 reserve, INT8 TC prefill, and `cp.async` stage-8 decode. |
| `safe-minimal` | Any CUDA GPU | Baseline parity and debugging mode (`STRATA_Q4_OPT=0`, `STRATA_RTX30_Q4=0`). |

### Launching & Verifying

```bash
# 4x RTX 4090 (Ada sm_89)
python3 terminal/serve/server.py --config configs/qwen4-35b-iq3xxs-4x4090.json

# 2x RTX 3090 (Ampere sm_86, asymmetric desktop display + 300 W/GPU cap)
python3 terminal/serve/server.py --config configs/qwen4-35b-q3kxxs-2x3090-asym.json

# Reproducible smoke verification
./scripts/reproduce_showcase.sh --rig 4x4090 --config configs/qwen4-35b-iq3xxs-4x4090.json --tier smoke
```

---

## 2. Flag Classification by Architecture & Purpose

### 2.1 Universal Flags (Ada, Ampere, Hopper, Blackwell)

- **Prefix Caching & Direct-NVMe Persistence:** `STRATA_SHARED_KV_POOL=1`, `STRATA_PREFIX_COW=1`, `STRATA_MERKLE_CACHE=1`, `STRATA_NVME_PERSIST=1`, `STRATA_NVME_DELTA_V2=1`, `STRATA_NVME_STREAM_HYDRATE=1`, `STRATA_NVME_REAPER=1`, `STRATA_TBW_SOFT_GB_DAY=150`, `STRATA_TBW_HARD_GB_DAY=200`, `STRATA_CONV_PARK_KEEP_CKPTS=2`, `STRATA_CONV_RAM_BASE_DEDUP=1`, `STRATA_CONV_ADMIT_GDSF=1`, `STRATA_ASYNC_BASE_SAVE=1`.
- **Memory & Hugepages (`2 MiB` THP):** All checked-in configs set `STRATA_THP_DISABLE=0` + `STRATA_PLE_HUGEPAGE_RAM=1` so the PLE table automatically benefits from `2 MiB` transparent hugepages (`85.7%–91.3%` THP observed on Ada), while keeping `STRATA_CONV_NOHUGEPAGE=1` on conversation cache buffers to avoid RSS bloat.
- **Sparse Attention & Indexer:** `STRATA_QSA_IDX_FP8=1` (native FP8 conversion on `sm_89+`; constant-memory LUT fallback on `sm_80`/`sm_86`; keep `STRATA_QSA_IDX_FP16=0`), `STRATA_QSA_TOPK_GVR=1`, `STRATA_QSA_TOPK_REG_NOSPILL=1`, `STRATA_QSA_SHARED_PREFIX_DEDUP=1`.
- **Prefill & Decode Core:** `STRATA_PF_GEMM_FUSED_SCALE_EPILOGUE=1`, `STRATA_QWEN4_PF_W8I8=1`, `STRATA_QWEN4_PF_W8I8_T256=1`, `STRATA_QWEN4_PF_MOE_GROUPED=1`, `STRATA_QWEN4_PF_F16A_OPT=1`, `STRATA_QWEN4_PF_F16A_FAST=2`, `STRATA_QWEN4_PF_GDN_FUSE=1`, `STRATA_QWEN4_GDN_PINGPONG=1`, `STRATA_QWEN4_INGRAPH_ZERO_EPOCH=1`, `STRATA_THREAD_LOCAL_CUDA_DEV=1`, `STRATA_GDN_AB_SPLIT_T=1`, `STRATA_MMVQ_IL_V2=1`, `STRATA_MMVQ_IL_V2_EXT=1`.
- **Speculative Decoding & Scheduler:** `STRATA_BATCH_ADMIT=1`, `STRATA_BATCH_MTP=1`, `STRATA_BATCH_MTP_MODE=shared`, `STRATA_PIPED_MTP=1`, `STRATA_PIPED_CONCURRENT=1`, `STRATA_ADAPTIVE_BYIELD=1`, `STRATA_MAIN_SS_AUTO_RELEASE=1`, `STRATA_SUFFIX_EPOCH_TABLE=1`, `STRATA_SUFFIX_SAM_528K=1`, `STRATA_PIPED_LOOKUP=1`.
- **Serving Plane IPC & Compatibility:** `STRATA_FAST_PROMPT_PREP=1`, `STRATA_BINARY_IPC=1`, `STRATA_BIN_TOKEN_IPC=1`, `STRATA_IPC_DELTA=1`, `STRATA_HTTP_TCP_NODELAY=1`, `STRATA_CANONICAL_TOOLS=1`, `STRATA_LOGPROBS_OPENAI_COMPAT=1`.
- **Quantization-Specific MoE Dispatch:**
  - **`IQ3_XXS`:** `STRATA_SH9_IQ3S=1`, `STRATA_QWEN4_DECODE_MOE_FUSED_IQ=1`, `STRATA_QWEN4_PF_MOE_KSCALAR_I8TC=0`.
  - **`Q3_K_XXS`:** `STRATA_SH9_IQ3S=0`, `STRATA_QWEN4_DECODE_MOE_FUSED_IQ=0`, `STRATA_QWEN4_DECODE_MOE_KSCALAR=1`, `STRATA_QWEN4_PF_MOE_KSCALAR_I8TC=1`, `STRATA_QWEN4_PF_MOE_KSCALAR_MIN_T=65`.

### 2.2 Ada Lovelace (`sm_89` / RTX 4090) Specific Flags

- **FP8 Dense Prefill & Indexer:** `STRATA_PF_W8_CACHE=1`, `STRATA_PF_W8_CACHE_MIB=768`, `STRATA_PF_W8_PER_ROW=1`, `STRATA_PF_W8_FREEZE_ON_SERVE=1`, `STRATA_PF_FP8_MIN_T=128`, `STRATA_PF_FP8_PER_TOKEN=1`, `STRATA_PF_FP8_PAIR_TICKET=1`, `STRATA_QWEN4_QSA_IDX_Q32=1`, `STRATA_QWEN4_PF_MOE_ASYNC_PIPE=1`.
- **Ada Kernel Tuning:** `STRATA_MMVQ_IL_89_WIDE=1`, `STRATA_MMVQ_IL_PF=1`, `STRATA_QSA_HALVE_SM89=1`, `STRATA_TOPK_ACTIVE_SM89=1`, `STRATA_QWEN4_MOE_NC8=1`, `STRATA_QWEN4_MOE_NC8_DOWN_ONLY=1`, `STRATA_QWEN4_GR_UP_ZERO_ULP=1`, `STRATA_QWEN4_PF_COMBINE_GR_FUSE=1`, `STRATA_QWEN4_PF_LM_HC_UPMIX=2`, `STRATA_QWEN4_PA_F16TC_FAST=1`.
- **4-GPU Pipeline Topology:** `STRATA_QWEN4_SPLIT_HEAD_HOST=1`, `STRATA_QWEN4_SPLIT_HEAD_GPU0=1`, `STRATA_QWEN4_PP4_GROUP_BALANCE=1`, `STRATA_PIPED_MTP_ADAPTIVE_DEPTH=1`, `STRATA_HOST_CCD0_AFFINITY=1`.
- **Precision Note (`STRATA_QWEN4_W8_SAFE=3`):** Keep `STRATA_QWEN4_W8_SAFE=3` set in Ada configs. Note that under `STRATA_SHARED_KV_POOL=1` in the `2026-12-21` benchmark snapshot, an engine gating bug bypassed `W8_SAFE` across free-VRAM bands (tracked for the upcoming precision patch; see [BENCHMARKS.md](BENCHMARKS.md#methodology-and-scorer-disclosures)).
- **Note for `Q3_K_XXS` on 4× RTX 4090:** Keep `STRATA_QWEN4_MOE_W64_TC=0`.

### 2.3 Ampere (`sm_86` / RTX 3090) Specific Flags

- **Ampere Master & INT8 TC Prefill:** `STRATA_RTX30_Q4=1`, `STRATA_RTX30_Q4_PF_DENSE_MODE=i8`, `STRATA_SELECT_F16=1`, `STRATA_PF_W8_CACHE=0`, `STRATA_QWEN4_QSA_IDX_Q32=0`.
- **Ampere Decode Kernels:** `STRATA_AMPERE_SM86_STAGE=8`, `STRATA_Q8_BM64_DEC=1` (or `STRATA_Q6K_BM64_DEC=1`), `STRATA_RMSNORM_HOIST=1`, `STRATA_GDN_GROUPS_QFUSE_COMMIT=1`, `STRATA_BATCH_FIXED_GRAPH_BUCKETS=1`.
- **Dual-3090 Asymmetric Budget:** `STRATA_SHARED_KV_CELLS=2097152` (4 × 512K), `STRATA_QWEN4_SPLIT_HEAD_HOST=0`, `--vram-reserve-mib 2500 --vram-reserve-later-mib 250`, `--layer-split 14` (`IQ3_XXS`) / `12` (`Q3_K_XXS`), **locked `300 W`/GPU power cap** on `1000 W` PSU.

### 2.4 Quality-Lift Optional Add-Ons

- **PLE Precision (`Q8_0` vs. `BF16`):** Select `--ple-gguf <path>` (`+17.9 GiB` host RAM for `BF16` over `Q8_0`; use Full-RAM where budget allows, as read-only NVMe RAM caps slow `2× 3090` `c=4` decode by `24.6%–34.8%`).
- **Adapters:** `q4_lite` builds include `--lora <file>[:scale]` (single-pass LoRA, e.g., `jamesarslan` Pi-Agent LoRA — `+17.7 pp` BFCL irrelevance refusal, `-28%..-38%` unfused `c=16` decode tax on Ada) and `--loop-adapter <file> --loop-passes 2`.
- **Tool Recovery & Reasoning:** Enable `"tool_call_recovery": true`, `"fit_max_tokens": true`, and `"reasoning_loop_recovery": true` in server configs. Pass `--effort off|low|high` (or full reasoning mode) per workload.
- **Lazy Vision Sidecar:** `STRATA_VISION_LAZY=1`, `STRATA_VISION_IDLE_S=300`, optional `STRATA_VISION_GPU_DEV=<ordinal>`.

---

## 3. Hard Safety Bans & Unsafe Combinations

| Forbidden Flag / Combination | Why It Is Banned | Safe Setting |
| :--- | :--- | :--- |
| `STRATA_SPLIT_MTP_BATCH=1` + `--layer-split` | Disables `STRATA_PIPED_CONCURRENT=1`, causing serialized stalls. | `STRATA_SPLIT_MTP_BATCH=0` |
| `STRATA_PREFILL_HELP=1` + `STRATA_PIPED_CONCURRENT=1` | Disables concurrent prefill/decode overlap. | `STRATA_PREFILL_HELP=0` |
| `STRATA_BATCH_SELF_COMMIT=1` + `STRATA_PIPED_MTP=1` | Incompatible with piped MTP (forced off at startup). | `STRATA_BATCH_SELF_COMMIT=0` |
| `STRATA_QWEN4_GDN_STATE_BF16=1` + `STRATA_QWEN4_GDN_PINGPONG=1` | Disables zero-copy GDN ping-pong buffers and adds precision loss. | `STRATA_QWEN4_GDN_STATE_BF16=0` |
| `STRATA_VHEAD_BITPLANE=1` on 24 GiB `sm_86` (`2× 3090`) | Increases VRAM pressure and risks OOM on dual-3090 splits. | `STRATA_VHEAD_BITPLANE=0` |
| `STRATA_HANDOFF_FP8=1` / `STRATA_HANDOFF_FP8_ASYNC=1` | Lossy pipeline-stage handoff quantization. | Keep `0` |
| `STRATA_LM_HEAD_FP8=1` / `STRATA_LM_HEAD_FP8_FAST=1` | Degrades rare-token, JSON, and tool-calling accuracy. | Keep `0` |
| `STRATA_QSA_TAU_PRUNE > 0` | Drops sparse-attention blocks (non-zero KL drift). | `STRATA_QSA_TAU_PRUNE=0` |
| `STRATA_QWEN4_PF_MOE_KSCALAR_FP8=1` | Superseded by `STRATA_QWEN4_PF_MOE_KSCALAR_I8TC=1`. | Keep `0` |
| `STRATA_READ_WIN_MAX_T=1` + multi-stage `--layer-split` | Can emit `T > S` and misalign hidden state at `turn_at`. | `STRATA_READ_WIN_MAX_T=0` |
| `STRATA_ZERO_DRAM_SAMPLER=1` (unseeded) | Unsafe outside seeded FP8-head paths. | `STRATA_ZERO_DRAM_SAMPLER=0` |

---

## 4. Automation & Prompt-Cache Telemetry Contract

### Config Precedence

When resolving settings from [configs/agx-profiles.json](../../configs/agx-profiles.json) and a recipe JSON:
1. Explicit process environment variables (`os.environ`) — highest priority
2. Recipe JSON `"env": { ... }`
3. Selected profile `"env"` + `"quant_overrides"`
4. `"_base_universal"` (when `inherit_universal` is `true`)

Run `python3 tools/settings_register.py --check` after any engine flag edit.

### Prompt Cache Headers (`STRATA_CACHE_TELEMETRY=1`)

- **Request Header:** `X-Strata-Session-Id: <agent-or-thread-id>` pins multi-turn sessions for maximum prefix reuse (`94.0%–94.5%` cache hit measured on Terminal-Bench 2.0).
- **Response Headers:** `X-Strata-Cache-Status` (`HIT` / `PARTIAL` / `MISS`), `X-Strata-Cache-Tier` (`gpu_slot` / `ram_base` / `nvme_v2` / `none`), `X-Strata-Cache-TTL-Seconds`, `X-Strata-Cache-Expires-At`, and `Server-Timing`.
- **Usage Payload:** `usage.prompt_tokens_details.cached_tokens`.

---

## 5. Related Documentation

- [BENCHMARKS.md](BENCHMARKS.md) — Dual-rig serving, energy, token efficiency, ROI, and provenance.
- [AMPERE-DUAL-3090.md](AMPERE-DUAL-3090.md) — Dual RTX 3090 (`sm_86`) guide and standalone report.
- [QUALITY-LIFT.md](QUALITY-LIFT.md) — Quant × PLE × LoRA Pareto matrix and external `BF16` / peer context.
- [SETTINGS.md](../SETTINGS.md) — Exhaustive auto-generated flag register.
- [ATTRIBUTION.md](ATTRIBUTION.md) & [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) — Licenses and citations.
