# Strata-AGX Operator & Agent Guide (`v0.2.42-agx`)

Strata-AGX adds opt-in multi-GPU CUDA kernels, Merkle prefix caching, bounded direct-NVMe session persistence, and quality-lift add-ons (RAM-locked `BF16` PLE, LoRA adapters, lazy vision sidecar) on top of [Niko1221/Strata](https://github.com/Niko1221/Strata) (`v0.2.42 @ 64056e7d7`). Most AGX runtime switches default to off (`0`); use a separate clean `64056e7d7` checkout binary for strict clean-upstream A/B comparisons.

> **Default-ON Flags (Exceptions to Default-OFF):**
> - **`STRATA_Q4_OPT=1`:** Default-ON on CUDA `q4_lite` builds (`STRATA_Q4_OPT=0` disables `q4_lite` fast paths on the same binary).
> - **5 `engine/src/agx/env.cpp` flags (`default=true`):** `STRATA_CONTIG_SNAPSHOT_STREAM_ST`, `STRATA_PLE_VRAM_DISTRIBUTED`, `STRATA_LORA_STATIC_MERGE_Q8`, `STRATA_LORA_FAST_BF16`, `STRATA_LORA_PROMOTE_Q8`.
> - **`STRATA_VIT_FP8_FAST_ACCUM=1`:** Default-ON whenever ViT FP8 (`STRATA_VIT_FP8_TC=1`) is active.

See [docs/SETTINGS.md](../SETTINGS.md) (human-facing switches; `3,120` tracked register entries in `terminal/data/settings-register.json`), [AMPERE-DUAL-3090.md](AMPERE-DUAL-3090.md), [QUALITY-LIFT.md](QUALITY-LIFT.md), and [HARDWARE-AND-REPRODUCIBILITY.md](HARDWARE-AND-REPRODUCIBILITY.md).

---

## 1. Quickstart: `v0.2.42-agx` `Q4_K_S` Reference Configs

Start from the two sanitized `v0.2.42-agx` daily-production **`Q4_K_S` + `BF16` PLE** configs in `configs/` (replace `<path-to-model>` and `<path-to-spill-dir>` with your local paths) or explore presets in [configs/agx-profiles.json](../../configs/agx-profiles.json).

### Daily-Production `Q4_K_S` Reference Configs (`v0.2.42-agx`)

| Config File | Target Hardware | Quant / PLE | Topology (`--kv q4_0`) | Concurrent Slots |
| :--- | :--- | :--- | :--- | :--- |
| [`configs/qwen4-35b-a3b-q4ks-4x4090.json`](../../configs/qwen4-35b-a3b-q4ks-4x4090.json) | `4× RTX 4090` (`sm_89`, `96 GiB`) | `Q4_K_S` / `BF16` (`anon`) | 4-stage (`--layer-split 10,21,32 --split-device 3,2,1`) | `24 × 262K` |
| [`configs/qwen4-35b-a3b-q4ks-2x3090.json`](../../configs/qwen4-35b-a3b-q4ks-2x3090.json) | `2× RTX 3090` (`sm_86`, `48 GiB`, `285 W`/GPU) | `Q4_K_S` / `BF16` (`ram`) | 2-stage (`--layer-split 20 --split-device 1`, `2.5 GiB` GPU 0 reserve) | `12 × 262K` (`160K` res. bench) |

<sub>Archived `2026-12-30` `2×3090` benchmark config (`agx_2x3090_daily_prod.json`) ran `--layer-split 21`, `--vram-reserve-mib 900`, `--vram-reserve-later-mib 900`, and `--kv-resident 163840`. Legacy `2026-12-21` `IQ3_XXS`/`Q3_K_XXS` configs (`configs/qwen4-35b-{iq3xxs,q3kxxs}-*.json`) remain checked in for historical `3-bit` profiles.</sub>

### Measured `v0.2.42-agx` `Q4_K_S` Reference Headlines (`2026-12-30`)

> **Mandatory Build Flag (`-DSTRATA_WINDOW_MAX_T=32`):** Always pass **`-DSTRATA_WINDOW_MAX_T=32`** when compiling `engine/` for Ada (`sm_89`) or Ampere (`sm_86`). Upstream CMake `auto` defaults non-Blackwell CUDA builds to `8` rows, which silently disables `STRATA_PIPED_MTP` at high concurrency (`c >= 12`).

From [`docs/results/2026-12-30/official_oss_eval_summary.json`](../results/2026-12-30/official_oss_eval_summary.json) (`NVIDIA aiperf==0.14.0` + `evalscope[bfcl,sandbox]`) and [`dual_rig_showcase_summary.json`](../results/2026-12-30/dual_rig_showcase_summary.json) (both rigs running daily prod with `STRATA_Q8_PACKED=0` vs. clean upstream `v0.2.42`):

- **`4× RTX 4090*` (`sm_89`, `BAR1-P2P`):** `aiperf` `128→512` `c=24` `2,402.1` (`R1 bmtp=0: 2,563.7`) vs. `1,300.9 tok/s` (`+84.6%`-`+97.1%`, `2.385` vs. `1.670 tok/J`, ITL p95 `9.55` vs. `18.14 ms`); `aiperf` `pf_131k` `82,899` vs. `37,218 tok/s` (`2.23×`; `0%`-cache cold `51,513` vs. `23,023`, `2.24×`); `evalscope` 12-bench macro `86.58%` (`R3`) / `85.70%` (`R2`) vs. `86.01%` (`R0`).
- **`2× RTX 3090` (`sm_86`, `285 W`/GPU):** `aiperf` `128→512` `c=12` `771.7` (`0L 766.0`) vs. `584.5 tok/s` (`+32.0%`, ITL p95 `15.53` vs. `19.49 ms`, `-20.3%`); `0%`-cache `128K` cold prefill `11,551` vs. `8,005 tok/s` (`1.44×`); `evalscope` 12-bench `86.44%` (`0L`) / `86.16%` (`+LoRA`).

### Preset Profiles (`configs/agx-profiles.json`)

| Profile Name | Hardware Class | Purpose |
| :--- | :--- | :--- |
| `ada-4x4090-max-concurrency` | `4× RTX 4090` (`sm_89`) | High-throughput `24`-slot concurrent serving preset (`--layer-split 9,21,33`). |
| `ada-4x4090-max-quality` | `4× RTX 4090` (`sm_89`) | High-fidelity `BF16` PLE preset with optional LoRA/Loop adapters and strict `KL = 0.0` paths. |
| `ampere-2x3090-asym` | `2× RTX 3090` (`sm_86`) | Dual-3090 desktop serving (`2.5 GiB` GPU 0 reserve, `285 W`/GPU cap, INT8 TC prefill). |
| `safe-minimal` | Any CUDA GPU | Baseline parity and debugging mode (`STRATA_Q4_OPT=0`, `STRATA_RTX30_Q4=0`). |

### Building `strata-vision` & Preparing `pack-trunk40` from GGUF

`cmake -S engine` builds the main `strata` binary only; the multimodal vision encoder (`strata-vision`) has its own CMake project at `terminal/tools/vision/CMakeLists.txt` and writes `<build-dir>/bin/strata-vision`. Likewise, published 41-block `Qwen4-35B-A3B` GGUFs (`40` trunk layers + in-file `blk.40` MTP block) must be split into a 40-block trunk view and packed into `pack-trunk40/` before serving:

```bash
# 1. Build the CUDA vision encoder (outputs build-vision/bin/strata-vision; pass "89" or "86" for a single rig)
cmake -S terminal/tools/vision -B build-vision -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_VISION_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="89;86" -DSTRATA_PORTABLE=OFF
cmake --build build-vision --target strata-vision -j

# 2. Cut 41-block shard 1 to the 40-block trunk view (byte-exact row splits; no re-quantization)
python3 terminal/tools/qwen4_split_gguf.py \
  --gguf <path-to-model>/Swift-Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf \
  --out  <path-to-model>/qwen4-35b-a3b-q4ks-trunk40.gguf

# 3. Build pack-trunk40/ (dense.bin, index.txt, native_experts.txt, tokenizer/)
python3 terminal/tools/iq_pack.py \
  --gguf <path-to-model>/qwen4-35b-a3b-q4ks-trunk40.gguf \
  --out  <path-to-model>/pack-trunk40 --compat-bf16

# 4. Generate a uniform 40x256 expert profile (or pass --dump-routing traces with --reorder)
python3 terminal/tools/make_profile.py --no-base --n-layer 40 --n-expert 256 \
  --out <path-to-model>/expert-profile.bin

# 5. Extract the in-file blk.40 MTP drafter runtime pack from shard 1 (for --mtp)
python3 terminal/tools/qwen4_mtp_rt.py \
  --gguf <path-to-model>/Swift-Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf \
  --out  <path-to-model>/mtp-rt-blk40 --experts iq4_nl
```

Point `vision.exe` in your server config to `./build-vision/bin/strata-vision`, keep `--ple-gguf` pointed at the unsplit `Qwen4-35B-A3B-ngram-BF16.gguf` shard (`--ple-io ram` or `--ple-io anon`), and optionally extend `draft_vocab.bin` with `terminal/tools/draft_vocab.py`. See [docs/QWEN4_35B.md](../QWEN4_35B.md) for upstream `q4_lite` pack details and [ATTRIBUTION.md](ATTRIBUTION.md) for exact verified SHA-256 hashes.

### Launching & Verifying

> **Important CLI Defaults:** `terminal/serve/server.py` defaults to `--engine mock --port 8095`. Always pass **`--engine strata --port 8080`** when launching a real CUDA server.

```bash
# 1. Inspect available topologies, Q4_K_S reference configs, RAM tiers, and GPU catalog
python3 tools/agx_wizard.py --list

# 2. Probe local GPUs, VRAM, host RAM, CUDA, and GCC (always exits 0)
python3 tools/agx_wizard.py --probe

# 3. Verify generated community recipes match configs/agx-profiles.json
python3 tools/agx_wizard.py --check-rendered

# 4. Launch 4x RTX 4090 (Ada sm_89) Q4_K_S + BF16 PLE daily-prod reference
CUDA_DEVICE_ORDER=PCI_BUS_ID python3 terminal/serve/server.py \
  --engine strata --port 8080 \
  --config configs/qwen4-35b-a3b-q4ks-4x4090.json

# 5. Launch 2x RTX 3090 (Ampere sm_86, 285 W/GPU PSU-safe cap) Q4_K_S + BF16 PLE
CUDA_DEVICE_ORDER=PCI_BUS_ID python3 terminal/serve/server.py \
  --engine strata --port 8080 \
  --config configs/qwen4-35b-a3b-q4ks-2x3090.json

# 6. Dry-run matched same-binary STRATA_Q4_OPT=0 vs. AGX A/B verification
python3 tools/agx_ab_verify.py --config configs/qwen4-35b-a3b-q4ks-4x4090.json --dry-run
```

---

## 2. Flag Classification (Verified 1:1 Against `configs/qwen4-35b-a3b-q4ks-*.json`)

### 2.1 Shared Flags (Identical Values in Both `4× 4090` and `2× 3090` Reference Configs - `172` Identical Keys)

| Subsystem | Key Flags | Note |
| :--- | :--- | :--- |
| **Master & Baseline Guard** | `STRATA_Q4_OPT=1` · `STRATA_Q8_PACKED=0` · `CUDA_DEVICE_ORDER=PCI_BUS_ID` | `Q4_OPT=0` turns off `q4_lite` fast paths; `Q8_PACKED=0` after regressions |
| **Prefix & KV Pool** | `STRATA_SHARED_KV_POOL=0` · `STRATA_SHARED_KV_BATCH_PREP=1` · `STRATA_SHARED_KV_TIER0_MAX_MIB=1024` · `STRATA_PREFIX_COW=1` · `STRATA_MERKLE_CACHE=1` · `STRATA_BASE_CLONE_DIRECT=1` · `STRATA_BASE_PREFIX_CLONE=1` · `STRATA_CONV_CACHE_GDSF=1` · `STRATA_CACHE_COMPAT_NS=1` | Merkle prefix reuse + copy-on-write base cloning |
| **Direct-NVMe L3 & Park** | `STRATA_NVME_PERSIST=1` · `STRATA_NVME_DELTA_V2=1` · `STRATA_NVME_REAPER=1` · `STRATA_NVME_TBW_HARD_GB=200` · `STRATA_NVME_TTL_SEC=604800` · `STRATA_PARK_ASYNC_PIPELINE=1` · `STRATA_PF_ASYNC_CKPT=2` | Bounded L3 persistence + async L2 park/evict |
| **PLE & Memory (`2 MiB` THP)** | `STRATA_PLE_HUGEPAGE_RAM=1` · `STRATA_PLE_COMPACT=1` · `STRATA_PLE_COPY_STREAM=1` · `STRATA_PLE_GATHER_POOL=1` | Keep `BF16` PLE RAM-locked (`--ple-io anon`/`ram`, `>= 64 GiB` min / `96 GiB+` rec) |
| **Sparse Attn & Prefill Core** | `STRATA_QSA_IDX_FP16=0` · `STRATA_SPLIT_HEAD_BM64_TOPK64=1` · `STRATA_GDN_STATE_BF16=0` · `STRATA_GDN_TC_NP=2` · `STRATA_HC_SOA128=1` · `STRATA_HC_UPMIX=1` · `STRATA_PF_GDN_BF16OUT=1` · `STRATA_PF_W8I8_KGRP=0` · `STRATA_MOE_W64_TC=10` · `STRATA_RESIDENT_PLAN_FAST=1` · `STRATA_PREFILL_HELP=0` | Exact sparse QSA/GDN/HC/MoE fast path |
| **Spec-Dec & Admission** | `STRATA_BATCH_ADMIT=1` · `STRATA_BATCH_MTP=1` · `STRATA_BATCH_SELF_COMMIT=0` · `STRATA_SPLIT_MTP_BATCH=0` · `STRATA_PIPED_CONCURRENT=1` · `STRATA_PIPED_LOOKUP=1` | Per-rig `STRATA_PIPED_MTP` in §§2.2-2.3 |
| **Serving IPC & LoRA** | `STRATA_FAST_PROMPT_PREP=1` · `STRATA_BINARY_IPC=1` · `STRATA_BIN_TOKEN_IPC=1` · `STRATA_IPC_DELTA=1` · `STRATA_HTTP_TCP_NODELAY=1` · `STRATA_CANONICAL_TOOLS=1` · `STRATA_LORA_FAST_BF16=1` · `STRATA_LORA_STATIC_MERGE_Q8=1` | Binary IPC, fast prompt prep, static Q8 LoRA merge |

### 2.2 Ada Lovelace (`sm_89` / `4× RTX 4090`) Specific Flags

| Subsystem | Key Flags | Note |
| :--- | :--- | :--- |
| **P2P & Pipeline** | `STRATA_PF_P2P_DIRECT=0` · `STRATA_PF_P2P_PIECED_DMA_CE=1` · `STRATA_PP4_GROUP_BALANCE=1` · `STRATA_PIPE_STREAM_PRIO=2` · `STRATA_HOST_CCD0_PIN=1` · `STRATA_RTX30_Q4=0` · `STRATA_SSE_KEEPALIVE_S=15` | Set `STRATA_PF_P2P_PIECED_DMA_CE=0` on stock non-BAR1-P2P drivers |
| **Multi-Pool MTP** | `STRATA_GROUP_DIST_MTP=3` · `STRATA_PIPED_MTP=2` · `STRATA_PIPED_SUFFIX=1` · `STRATA_PIPED_MTP_ADAPTIVE_DEPTH=1` · `STRATA_PIPED_MTP_WIDE=32` | `env.cpp` accepts `0|1|2|3|4` (alias `STRATA_GROUP_DISTRIBUTED_MTP`, opt. `STRATA_GROUP_DIST_MTP_EXCLUDE_DEVS`) |
| **Ada Kernel & Cache** | `STRATA_DEC_HANDOFF_BF16=1` · `STRATA_PF_SHEXP_IMMA=0` · `STRATA_L2_HOT_ARENA=1` · `STRATA_MMVQ_IL_PF=1` · `STRATA_MMVQ_IL_WIDE=1` · `STRATA_PF_DM16=1` · `STRATA_PLE_POSTOPS_FAST=1` | `L2_HOT_ARENA=1` uses `+0 MiB` net VRAM on `4×4090` |
| **Park & Admission** | `STRATA_PARK_PER_DEVICE_RING=1` · `STRATA_PARK_RING_MIB_BY_DEV=512,512,512,512` · `STRATA_PARK_SEGPOOL_MIB=4608` · `STRATA_BADMIT_COLD_CAP=24` · `STRATA_BATCH_ADMIT_MAX=24` | Per-device VRAM bounce rings + 24-slot admission |
| **NVMe Watermarks** | `STRATA_NVME_TBW_SOFT_GB=85` · `STRATA_NVME_HIGH_GIB=160` · `STRATA_NVME_LOW_GIB=120` · `STRATA_NVME_MIN_FREE_GIB=64` | Daily TBW soft governor + free-space bounds |
| **Vision Sidecar** | `STRATA_VISION_SHM_IPC=1` · `STRATA_VIT_CUDA_GRAPH=1` · `STRATA_VIT_FP8_TC=3` | Elastic unload after `300 s` idle |

### 2.3 Ampere (`sm_86` / `2× RTX 3090`, `285 W`/GPU Cap) Specific Flags

| Subsystem | Key Flags | Note |
| :--- | :--- | :--- |
| **Master & INT8 TC** | `STRATA_RTX30_Q4=1` · `STRATA_RTX30_Q4_PF_DENSE_MODE=i8` · `STRATA_SELECT_F16=1` · `STRATA_MOE_W64_TC=10` · `STRATA_SM86_W64_EXACT_4CTA=2` · `STRATA_MOE_W64_TRIPLE_PIPE=1` · `STRATA_PF_SHEXP_IMMA=1` · `STRATA_DEC_HANDOFF_BF16=0` | `EXACT_4CTA=2` strictly paired with `TRIPLE_PIPE=1` |
| **LM Head** | `STRATA_VHEAD_BITPLANE=1` | `+277.6 MiB` VRAM for exact `Q6_K` head; set `=0` when VRAM is tight |
| **Decode & Scheduling** | `STRATA_BATCH_FIXED_GRAPH=1` · `STRATA_BGEN_INPLACE_STREAMED=1` · `STRATA_PIPED_MTP=1` · `STRATA_PIPED_MTP_WIDE=1` · `STRATA_GROUP_DIST_MTP=0` | Archived `agx_2x3090_daily_prod.json` ran `STRATA_GROUP_DIST_MTP=1` |
| **Disabled on Ampere** | `STRATA_PF_DM16=0` · `STRATA_PLE_POSTOPS_FAST=0` · `STRATA_L2_HOT_ARENA=0` · `STRATA_PP4_GROUP_BALANCE=0` · `STRATA_PIPED_SUFFIX=0` | Slower or inapplicable on `sm_86` `6 MiB` L2 |
| **Park & Admission** | `STRATA_PARK_SEGPOOL_MIB=2048` · `STRATA_BADMIT_COLD_CAP=12` · `STRATA_BATCH_ADMIT_MAX=12` | Sized for 12-slot dual-3090 pool |
| **NVMe Watermarks** | `STRATA_NVME_TBW_SOFT_GB=150` · `STRATA_NVME_HIGH_GIB=120` · `STRATA_NVME_LOW_GIB=90` · `STRATA_NVME_MIN_FREE_GIB=48` | Daily TBW soft governor + free-space bounds |

- **Dual-3090 Budget & PSU Safety:** Starter config sets `12 × 262K` static `--kv q4_0`, `--layer-split 20 --split-device 1`, `--vram-reserve-mib 2500 --vram-reserve-later-mib 250`. **Benchmarked `2026-12-30` prod runs** (`agx_2x3090_daily_prod.json`) ran `--max-context 262144 --kv-resident 163840` (`160K`), `--layer-split 21`, `--vram-reserve-mib 900 --vram-reserve-later-mib 900` (and carried upstream fault-injection `STRATA_TEST_PAGEABLE=1`, removed from the starter config). Always enforce the **`285 W`/GPU undervolted V/F curve** (tightened from the earlier `300 W`/GPU cap on `1000 W` consumer PSUs).

### 2.4 Quality & Serving Options

- **`BF16` PLE (`--ple-io ram`):** Production configs lock `Qwen4-35B-A3B-ngram-BF16.gguf` in RAM (`>= 64 GiB` host RAM min; `96 GiB+` recommended) to preserve full fidelity. Only fall back to `--ple-io direct` on `32 GiB` host-RAM PCs where RAM locking would swap.
- **LoRA Adapters:** Pass `--lora <file>[:scale]` (daily-prod benchmark configs use `:0.5`). When `STRATA_LORA_PROMOTE_Q8=1` (default-ON), pass an explicit `--layer-split` for balanced multi-GPU placement. See [QUALITY-LIFT.md](QUALITY-LIFT.md) for LoRA parity and tradeoff notes.
- **Frontend Safety Default:** Upstream `terminal/serve/frontend.py:775-776` defaults `ENV_TO_USER = False`; starter configs (`configs/qwen4-35b-a3b-q4ks-*.json`) and `vanilla_4x4090_baseline_high_bg4.json` keep `"env_to_user": false`, whereas archived `2026-12-30` prod configs (`agx_4x4090_daily_prod.json`, `agx_2x3090_daily_prod.json`, and `vanilla_2x3090_bg2_pmtp0.json`) ran with **`"env_to_user": true`** (our fork adds a local `O(N)` anchor fix to avoid upstream's `O(N^2)` regex backtracking on long prompts without `<env>` tags).
- **Tool Recovery & Reasoning:** Enable `"tool_call_recovery": true`, `"fit_max_tokens": true`, `"reasoning_close_retry": true`, and `"reasoning_loop_recovery": true`.
- **Allocator, Prompt-Cache & WDDM VRAM Safety:** Preload `LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libjemalloc.so.2` (`MALLOC_CONF=background_thread:true,dirty_decay_ms:1000,muzzy_decay_ms:1000`) on Linux and WSL2 so freed arena pages return to the OS (measured `-10.75 GiB` non-reclaimable `RssAnon` on `2×3090` WSL2 vs stock glibc). Use `--prompt-cache 6` + `STRATA_PARK_SPILL_QUEUE_DEPTH=1` to cut worst-case multi-slot GDN checkpoint and spill-queue RAM spikes without affecting append-only multi-turn cache reuse. On `2× RTX 3090` under Windows WDDM (`23.0 GiB` cliff), pair `STRATA_PARK_RING_FLOOR_MIB_BY_DEV=1536,1536` + `STRATA_BATCH_GRAPH_CAP=128` (and `--kv-resident 196608` when running 12 simultaneous `>230K` agents) to keep peak VRAM below `22.5 GiB`.
- **GDSF & TBW Governance:** `STRATA_CONV_CACHE_GDSF=1` enables constraint-aware Greedy-Dual-Size-Frequency L2 RAM eviction (weighting prefix recompute cost and hit count over byte footprint, with a 64-entry taken-hint ring for up to 24+ concurrent agents). Use canonical decimal-GB vars `STRATA_NVME_TBW_SOFT_GB` (default `150 GB/day`) and `STRATA_NVME_TBW_HARD_GB` (default `200 GB/day`) across both the C++ engine and `nvme_reaper.py`; legacy aliases (`STRATA_TBW_SOFT_GB_DAY`, binary-GiB `STRATA_NVME_DAILY_BUDGET_GIB`) remain supported as lower-precedence fallbacks.

---

## 3. Hard Safety Bans & Default-OFF Guards

| Forbidden / Guarded Flag | Why Disabled | Safe Setting |
| :--- | :--- | :--- |
| `STRATA_Q8_PACKED=1` | Regresses decode (`-5.1%` `4×4090`, `-7.65%` `2×3090`, `-1.3 GiB` VRAM) | `STRATA_Q8_PACKED=0` |
| `STRATA_SPLIT_MTP_BATCH=1` + `--layer-split` | Disables `STRATA_PIPED_CONCURRENT=1`; causes serialized stalls | `STRATA_SPLIT_MTP_BATCH=0` |
| `STRATA_PREFILL_HELP=1` + `STRATA_PIPED_CONCURRENT=1` | Disables concurrent prefill/decode overlap | `STRATA_PREFILL_HELP=0` |
| `STRATA_BATCH_SELF_COMMIT=1` + `STRATA_PIPED_MTP=1` | Incompatible with piped MTP (forced off at startup) | `STRATA_BATCH_SELF_COMMIT=0` |
| `STRATA_GDN_STATE_BF16=1` | Adds BF16 GDN state precision loss on long contexts | `STRATA_GDN_STATE_BF16=0` |
| `STRATA_VHEAD_BITPLANE=1` *(VRAM caveat)* | Tight VRAM headroom on 24 GiB `sm_86` (`+277.6 MiB` VRAM) | `=1` (headroom) / `=0` (tight) |
| `STRATA_QSA_IDX_FP16=1` | Reduces KV/indexer VRAM headroom in `Q4_K_S` configs | `STRATA_QSA_IDX_FP16=0` |
| `STRATA_GROUP_DIST_MTP` on `2×3090` WDDM | Multi-pool MTP (`=3`) tuned for `4×4090` Linux (`=1` archived `2×3090`) | `=3` (`4×4090`) / `=0` (`q4ks-2x3090`) |

---

## 4. Automation & Prompt-Cache Telemetry Contract

### Config Precedence

When resolving settings from [configs/agx-profiles.json](../../configs/agx-profiles.json) and a recipe JSON:
1. Explicit process environment variables (`os.environ`) - highest priority
2. Recipe JSON `"env": { ... }`
3. Selected profile `"env"` + `"quant_overrides"`
4. `"_base_universal"` (when `inherit_universal` is `true`)

Run `python3 tools/settings_register.py --check` after any engine flag edit, `python3 tools/agx/check_active_flags.py --config configs/qwen4-35b-a3b-q4ks-4x4090.json --src engine` (and `--config configs/qwen4-35b-a3b-q4ks-2x3090.json --src engine`) to confirm zero dead config flags, and `python3 tools/agx_wizard.py --check-rendered` after editing `configs/agx-profiles.json`.

### Prompt Cache Headers

- **Request Header:** `X-Strata-Session-Id: <agent-or-thread-id>` pins multi-turn sessions for maximum prefix reuse.
- **Response Headers:** `X-Strata-Cache-Status` (`HIT` / `PARTIAL` / `MISS`), `X-Strata-Cache-Tier` (`gpu_slot` / `ram_base` / `nvme_v2` / `none`), `X-Strata-Cache-TTL-Seconds`, `X-Strata-Cache-Expires-At`, and `Server-Timing`.
- **Usage Payload:** `usage.prompt_tokens_details.cached_tokens`.

---

## 5. Related Documentation

- [BENCHMARKS.md](BENCHMARKS.md) - Dual-rig `v0.2.42-agx` serving, energy, token efficiency, and provenance.
- [HARDWARE-AND-REPRODUCIBILITY.md](HARDWARE-AND-REPRODUCIBILITY.md) - Stock vs. modded drivers, `285 W` V/F curve, and verification commands.
- [AMPERE-DUAL-3090.md](AMPERE-DUAL-3090.md) - Dual RTX 3090 (`sm_86`) guide and standalone report.
- [COMMUNITY-RECIPES.md](COMMUNITY-RECIPES.md) - `1×`-`4×` scaling matrix and extended `12-96 GB` GPU catalog.
- [QUALITY-LIFT.md](QUALITY-LIFT.md) - Quant × PLE × LoRA Pareto matrix.
- [SETTINGS.md](../SETTINGS.md) - Auto-generated human-facing switches (all `3,120` tracked register entries live in `terminal/data/settings-register.json`).
- [ATTRIBUTION.md](ATTRIBUTION.md) & [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) - Licenses and citations.
