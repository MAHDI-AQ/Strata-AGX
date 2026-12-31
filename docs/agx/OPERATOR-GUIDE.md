# Strata-AGX Operator & Agent Guide (`v0.2.43-agx`)

Strata-AGX adds opt-in multi-GPU CUDA optimizations, Merkle prefix caching, bounded direct-NVMe session persistence, and quality-lift add-ons (RAM-locked `BF16` PLE, LoRA adapters, lazy vision sidecar) on top of [Niko1221/Strata](https://github.com/Niko1221/Strata) (`v0.2.42 @ 64056e7d7`). Most AGX runtime switches default to off (`0`), aside from five explicit `default=true` flags in `engine/src/agx/env.cpp` (`STRATA_CONTIG_SNAPSHOT_STREAM_ST`, `STRATA_PLE_VRAM_DISTRIBUTED`, `STRATA_LORA_STATIC_MERGE_Q8`, `STRATA_LORA_FAST_BF16`, `STRATA_LORA_PROMOTE_Q8`), `STRATA_VIT_FP8_FAST_ACCUM=1` when ViT FP8 is active, and `STRATA_Q4_OPT=1` default-ON on CUDA `q4_lite` builds (`STRATA_Q4_OPT=0` turns `q4_lite` fast paths off on the same binary; for strict clean-upstream A/B comparisons, run a separate clean `64056e7d7` checkout binary).

For the exhaustive auto-generated flag register (`3,091` tracked register entries in `terminal/data/settings-register.json`; [docs/SETTINGS.md](../SETTINGS.md) lists human-facing switches), see [docs/SETTINGS.md](../SETTINGS.md). For dual-3090 benchmarks and power guidance, see [AMPERE-DUAL-3090.md](AMPERE-DUAL-3090.md). For quantization/PLE/LoRA tradeoffs, see [QUALITY-LIFT.md](QUALITY-LIFT.md). For stock vs. modded hardware caveats, see [HARDWARE-AND-REPRODUCIBILITY.md](HARDWARE-AND-REPRODUCIBILITY.md).

---

## 1. Quickstart: `v0.2.43-agx` `Q4_K_S` Reference Configs

Start from the two sanitized `v0.2.43-agx` daily-production **`Q4_K_S` + `BF16` PLE** configs in `configs/` (replace `<path-to-model>` and `<path-to-spill-dir>` with your local paths) or explore presets in [configs/agx-profiles.json](../../configs/agx-profiles.json).

### Daily-Production `Q4_K_S` Reference Configs (`v0.2.43-agx`)

| Config File | Target Hardware | Quant / PLE | Topology (`--kv q4_0`) | Concurrent Slots |
| :--- | :--- | :--- | :--- | :--- |
| [`configs/qwen4-35b-a3b-q4ks-4x4090.json`](../../configs/qwen4-35b-a3b-q4ks-4x4090.json) | `4× RTX 4090` (`sm_89`, `96 GiB`) | `Q4_K_S` / `BF16` (`anon`) | 4-stage pipeline (`--layer-split 10,21,32 --split-device 3,2,1`) | `24 × 262K` |
| [`configs/qwen4-35b-a3b-q4ks-2x3090.json`](../../configs/qwen4-35b-a3b-q4ks-2x3090.json) | `2× RTX 3090` (`sm_86`, `48 GiB`, `285 W`/GPU) | `Q4_K_S` / `BF16` (`ram`) | Asymmetric 2-stage (`--layer-split 20 --split-device 1`, `2.5 GiB` GPU 0 reserve; archived `2026-12-30` run used `--layer-split 21`, `--vram-reserve-mib 900/900`, `--kv-resident 163840`) | `12 × 262K` max-ctx (`160K` res. benchmarked) |

Legacy `2026-12-21` `IQ3_XXS`/`Q3_K_XXS` configs (`configs/qwen4-35b-{iq3xxs,q3kxxs}-*.json`, regenerated cleanly from `configs/agx-profiles.json`) remain checked in for historical `3-bit` profiles and are not the headline `v0.2.43-agx` `Q4_K_S` configs.

### Measured `v0.2.43-agx` `Q4_K_S` Reference Headlines (`2026-12-30`)

> **Mandatory Build Flag (`-DSTRATA_WINDOW_MAX_T=32`):** Always pass **`-DSTRATA_WINDOW_MAX_T=32`** when compiling `engine/` for Ada (`sm_89`) or Ampere (`sm_86`). Upstream CMake `auto` defaults non-Blackwell CUDA builds to `8` rows, which silently disables `STRATA_PIPED_MTP` at high concurrency (`c >= 12`).

From [`docs/results/2026-12-30/official_oss_eval_summary.json`](../results/2026-12-30/official_oss_eval_summary.json) (`NVIDIA aiperf==0.14.0` + `evalscope[bfcl,sandbox]`) and [`dual_rig_showcase_summary.json`](../results/2026-12-30/dual_rig_showcase_summary.json) (both rigs running daily prod with `STRATA_Q8_PACKED=0` vs. clean upstream `v0.2.42`):

- **`4× RTX 4090*` (`sm_89`, `BAR1-P2P`):** `aiperf` `128→512` `c=24` `2,402.1` (`R1 bmtp=0: 2,563.7`) vs. `1,300.9 tok/s` (`+84.6%`–`+97.1%`, `2.385` vs. `1.670 tok/J`, ITL p95 `9.55` vs. `18.14 ms`); `aiperf` `pf_131k` `82,899` vs. `37,218 tok/s` (`2.23×`; `0%`-cache cold `51,513` vs. `23,023`, `2.24×`); `evalscope` 12-bench macro `86.58%` (`R3`) / `85.70%` (`R2`) vs. `86.01%` (`R0`).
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

### 2.1 Shared Flags (Identical Values in Both `4× 4090` and `2× 3090` Reference Configs — `173` Identical Keys)

- **Master Switch & Baseline Guard:** `STRATA_Q4_OPT=1` (`0` = disables CUDA `q4_lite` fast paths), `STRATA_Q8_PACKED=0` (default-OFF after measured regressions on both rigs), `CUDA_DEVICE_ORDER=PCI_BUS_ID`.
- **Prefix Caching & Direct-NVMe L3 Persistence:** `STRATA_SHARED_KV_POOL=0`, `STRATA_SHARED_KV_BATCH_PREP=1`, `STRATA_SHARED_KV_TIER0_MAX_MIB=1024`, `STRATA_PREFIX_COW=1`, `STRATA_MERKLE_CACHE=1`, `STRATA_BASE_CLONE_DIRECT=1`, `STRATA_BASE_PREFIX_CLONE=1`, `STRATA_CONV_CACHE_GDSF=1`, `STRATA_CACHE_COMPAT_NS=1`, `STRATA_NVME_PERSIST=1`, `STRATA_NVME_DELTA_V2=1`, `STRATA_NVME_REAPER=1`, `STRATA_NVME_TBW_HARD_GB=200`, `STRATA_NVME_TTL_SEC=604800`, `STRATA_PARK_ASYNC_PIPELINE=1`, `STRATA_PF_ASYNC_CKPT=2`.
- **PLE & Memory (`2 MiB` THP):** `STRATA_PLE_HUGEPAGE_RAM=1`, `STRATA_PLE_COMPACT=1`, `STRATA_PLE_COPY_STREAM=1`, `STRATA_PLE_GATHER_POOL=1`. Keep **`BF16` PLE RAM-locked** (`--ple-io anon` on `4× 4090`, `--ple-io ram` on `2× 3090`) on production rigs (`>= 64 GiB` host RAM minimum; `96 GiB+` recommended).
- **Sparse Attention & Prefill/Decode Core:** `STRATA_QSA_IDX_FP16=0`, `STRATA_SPLIT_HEAD_BM64_TOPK64=1`, `STRATA_GDN_STATE_BF16=0`, `STRATA_GDN_TC_NP=2`, `STRATA_HC_SOA128=1`, `STRATA_HC_UPMIX=1`, `STRATA_PF_GDN_BF16OUT=1`, `STRATA_PF_W8I8_KGRP=0`, `STRATA_MOE_W64_TC=10`, `STRATA_RESIDENT_PLAN_FAST=1`, `STRATA_PREFILL_HELP=0`.
- **Speculative Decoding & Admission Scheduler:** `STRATA_BATCH_ADMIT=1`, `STRATA_BATCH_MTP=1`, `STRATA_BATCH_SELF_COMMIT=0`, `STRATA_SPLIT_MTP_BATCH=0`, `STRATA_PIPED_CONCURRENT=1`, `STRATA_PIPED_LOOKUP=1` (per-rig `STRATA_PIPED_MTP` is listed in Sections 2.2 and 2.3).
- **Serving Plane IPC & LoRA:** `STRATA_FAST_PROMPT_PREP=1`, `STRATA_BINARY_IPC=1`, `STRATA_BIN_TOKEN_IPC=1`, `STRATA_IPC_DELTA=1`, `STRATA_HTTP_TCP_NODELAY=1`, `STRATA_CANONICAL_TOOLS=1`, `STRATA_LORA_FAST_BF16=1`, `STRATA_LORA_STATIC_MERGE_Q8=1`.

### 2.2 Ada Lovelace (`sm_89` / `4× RTX 4090`) Specific Flags

- **Ada Pipeline, Multi-Pool MTP & P2P:** `STRATA_PF_P2P_DIRECT=0`, `STRATA_PF_P2P_PIECED_DMA_CE=1` (**set `STRATA_PF_P2P_PIECED_DMA_CE=0` on stock non-BAR1-P2P drivers**), `STRATA_GROUP_DIST_MTP=3` (3-pool distributed MTP across GPUs; `engine/src/agx/env.cpp` accepts `STRATA_GROUP_DIST_MTP=0|1|2|3|4` with legacy alias `STRATA_GROUP_DISTRIBUTED_MTP`, and optional `STRATA_GROUP_DIST_MTP_EXCLUDE_DEVS` to exclude a device), `STRATA_PP4_GROUP_BALANCE=1`, `STRATA_PIPED_MTP=2`, `STRATA_PIPED_SUFFIX=1`, `STRATA_PIPED_MTP_ADAPTIVE_DEPTH=1`, `STRATA_PIPED_MTP_WIDE=32`, `STRATA_PIPE_STREAM_PRIO=2`, `STRATA_HOST_CCD0_PIN=1`, `STRATA_RTX30_Q4=0`, `STRATA_SSE_KEEPALIVE_S=15`.
- **Ada Kernel & Cache Tuning:** `STRATA_DEC_HANDOFF_BF16=1`, `STRATA_PF_SHEXP_IMMA=0`, `STRATA_TBW_SOFT_GB_DAY=85`, `STRATA_L2_HOT_ARENA=1` (`+0 MiB` net VRAM on `4× 4090`), `STRATA_MMVQ_IL_PF=1`, `STRATA_MMVQ_IL_WIDE=1`, `STRATA_PF_DM16=1`, `STRATA_PLE_POSTOPS_FAST=1`, `STRATA_PARK_PER_DEVICE_RING=1`, `STRATA_PARK_RING_MIB_BY_DEV=512,512,512,512`, `STRATA_PARK_SEGPOOL_MIB=4608`, `STRATA_BADMIT_COLD_CAP=24`, `STRATA_BATCH_ADMIT_MAX=24`.
- **NVMe Watermarks (`4× 4090`):** `STRATA_NVME_HIGH_GIB=160`, `STRATA_NVME_LOW_GIB=120`, `STRATA_NVME_MIN_FREE_GIB=64`.
- **Vision Sidecar (`4× 4090`):** `STRATA_VISION_SHM_IPC=1`, `STRATA_VIT_CUDA_GRAPH=1`, `STRATA_VIT_FP8_TC=3` (elastic unload after `300 s` idle).

### 2.3 Ampere (`sm_86` / `2× RTX 3090`, `285 W`/GPU Cap) Specific Flags

- **Ampere Master & INT8 TC Prefill:** `STRATA_RTX30_Q4=1`, `STRATA_RTX30_Q4_PF_DENSE_MODE=i8`, `STRATA_SELECT_F16=1`, `STRATA_MOE_W64_TC=10`, `STRATA_SM86_W64_EXACT_4CTA=2` (paired with `STRATA_MOE_W64_TRIPLE_PIPE=1`), `STRATA_PF_SHEXP_IMMA=1`, `STRATA_DEC_HANDOFF_BF16=0`, `STRATA_VHEAD_BITPLANE=1` (enabled in both `q4ks-2x3090.json` and archived `agx_2x3090_daily_prod.json`; `+277.6 MiB` VRAM for exact `Q6_K` bit-plane LM head — set `=0` when VRAM headroom is tight).
- **Ampere Decode & Scheduling:** `STRATA_BATCH_FIXED_GRAPH=1`, `STRATA_BGEN_INPLACE_STREAMED=1`, `STRATA_PIPED_MTP=1`, `STRATA_PIPED_MTP_WIDE=1`, `STRATA_GROUP_DIST_MTP=0` (`=1` in archived `agx_2x3090_daily_prod.json`), `STRATA_TBW_SOFT_GB_DAY=150`, `STRATA_PF_DM16=0`, `STRATA_PLE_POSTOPS_FAST=0`, `STRATA_L2_HOT_ARENA=0`, `STRATA_PP4_GROUP_BALANCE=0`, `STRATA_PIPED_SUFFIX=0`, `STRATA_PARK_SEGPOOL_MIB=2048`, `STRATA_BADMIT_COLD_CAP=12`, `STRATA_BATCH_ADMIT_MAX=12`.
- **Dual-3090 Budget & PSU Safety:** Starter config sets `12 × 262K` static `--kv q4_0`, `--layer-split 20 --split-device 1`, `--vram-reserve-mib 2500 --vram-reserve-later-mib 250`. **Benchmarked `2026-12-30` prod runs** (`agx_2x3090_daily_prod.json`) ran `--max-context 262144 --kv-resident 163840` (`160K`), `--layer-split 21`, `--vram-reserve-mib 900 --vram-reserve-later-mib 900` (and carried upstream fault-injection `STRATA_TEST_PAGEABLE=1`, removed from the starter config). Always enforce the **`285 W`/GPU undervolted V/F curve** (tightened from the earlier `300 W`/GPU cap on `1000 W` consumer PSUs).
- **NVMe Watermarks (`2× 3090`):** `STRATA_NVME_HIGH_GIB=120`, `STRATA_NVME_LOW_GIB=90`, `STRATA_NVME_MIN_FREE_GIB=48`.

### 2.4 Quality & Serving Options

- **`BF16` PLE (`--ple-io ram`):** Production configs lock `Qwen4-35B-A3B-ngram-BF16.gguf` in RAM (`>= 64 GiB` host RAM min; `96 GiB+` recommended) to preserve full fidelity. Only fall back to `--ple-io direct` on `32 GiB` host-RAM PCs where RAM locking would swap.
- **LoRA Adapters:** Pass `--lora <file>[:scale]` (daily-prod benchmark configs use `:0.5`). When `STRATA_LORA_PROMOTE_Q8=1` (default-ON), pass an explicit `--layer-split` for balanced multi-GPU placement. See [QUALITY-LIFT.md](QUALITY-LIFT.md) for LoRA parity and tradeoff notes.
- **Frontend Safety Default:** Upstream `terminal/serve/frontend.py:775–776` defaults `ENV_TO_USER = False`; starter configs (`configs/qwen4-35b-a3b-q4ks-*.json`) and `vanilla_4x4090_baseline_high_bg4.json` keep `"env_to_user": false`, whereas archived `2026-12-30` prod configs (`agx_4x4090_daily_prod.json`, `agx_2x3090_daily_prod.json`, and `vanilla_2x3090_bg2_pmtp0.json`) ran with **`"env_to_user": true`** (our fork adds a local `O(N)` anchor fix to avoid upstream's `O(N^2)` regex backtracking on long prompts without `<env>` tags).
- **Tool Recovery & Reasoning:** Enable `"tool_call_recovery": true`, `"fit_max_tokens": true`, `"reasoning_close_retry": true`, and `"reasoning_loop_recovery": true`.

---

## 3. Hard Safety Bans & Default-OFF Guards

| Forbidden / Guarded Flag | Why It Is Disabled | Safe Setting |
| :--- | :--- | :--- |
| `STRATA_Q8_PACKED=1` | Regressed live decode (`-2.6%` to `-5.1%` on `4× 4090`, `-7.65%` `c=1` on `2× 3090`) and cost `1,310 MiB` free VRAM on `4× 4090` (`748`/`672 MiB` on `2× 3090`). | `STRATA_Q8_PACKED=0` |
| `STRATA_SPLIT_MTP_BATCH=1` + `--layer-split` | Disables `STRATA_PIPED_CONCURRENT=1`, causing serialized stalls. | `STRATA_SPLIT_MTP_BATCH=0` |
| `STRATA_PREFILL_HELP=1` + `STRATA_PIPED_CONCURRENT=1` | Disables concurrent prefill/decode overlap. | `STRATA_PREFILL_HELP=0` |
| `STRATA_BATCH_SELF_COMMIT=1` + `STRATA_PIPED_MTP=1` | Incompatible with piped MTP (forced off at startup). | `STRATA_BATCH_SELF_COMMIT=0` |
| `STRATA_GDN_STATE_BF16=1` | Adds BF16 GDN recurrent-state precision loss on long contexts; kept off (`0`) in `Q4_K_S` reference configs. | `STRATA_GDN_STATE_BF16=0` |
| `STRATA_VHEAD_BITPLANE=1` *(VRAM caveat, not a hard ban)* | `+277.6 MiB` VRAM for exact `Q6_K` bit-plane LM head increases VRAM pressure on tight 24 GiB `sm_86` splits (`configs/agx-profiles.json`). Enabled in `q4ks-2x3090.json` and archived `agx_2x3090_daily_prod.json`; community recipes default to `0`. | `=1` (with headroom) / `=0` (tight VRAM) |
| `STRATA_QSA_IDX_FP16=1` | Disabled in `Q4_K_S` reference configs to preserve KV/indexer VRAM headroom. | `STRATA_QSA_IDX_FP16=0` |
| `STRATA_GROUP_DIST_MTP` on `2× 3090` WDDM | Multi-pool MTP (`STRATA_GROUP_DIST_MTP=3`, legacy alias `STRATA_GROUP_DISTRIBUTED_MTP`) is active on `4× 4090` Linux (`=3`), set `=0` in starter `q4ks-2x3090.json` (`=1` in archived `agx_2x3090_daily_prod.json`). | `=3` (`4× 4090`) / `=0` (`q4ks-2x3090.json`) |

---

## 4. Automation & Prompt-Cache Telemetry Contract

### Config Precedence

When resolving settings from [configs/agx-profiles.json](../../configs/agx-profiles.json) and a recipe JSON:
1. Explicit process environment variables (`os.environ`) — highest priority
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

- [BENCHMARKS.md](BENCHMARKS.md) — Dual-rig `v0.2.43-agx` serving, energy, token efficiency, and provenance.
- [HARDWARE-AND-REPRODUCIBILITY.md](HARDWARE-AND-REPRODUCIBILITY.md) — Stock vs. modded drivers, `285 W` V/F curve, and verification commands.
- [AMPERE-DUAL-3090.md](AMPERE-DUAL-3090.md) — Dual RTX 3090 (`sm_86`) guide and standalone report.
- [COMMUNITY-RECIPES.md](COMMUNITY-RECIPES.md) — `1×`–`4×` scaling matrix and extended `12–96 GB` GPU catalog.
- [QUALITY-LIFT.md](QUALITY-LIFT.md) — Quant × PLE × LoRA Pareto matrix.
- [SETTINGS.md](../SETTINGS.md) — Auto-generated human-facing switches (all `3,091` tracked register entries live in `terminal/data/settings-register.json`).
- [ATTRIBUTION.md](ATTRIBUTION.md) & [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) — Licenses and citations.
