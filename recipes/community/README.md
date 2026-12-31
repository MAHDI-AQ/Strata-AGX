# Strata-AGX Community Multi-GPU Recipes

Drop-in, validated `Qwen4-35B-A3B` serving configs for consumer NVIDIA GPUs (`1×`/`2× RTX 3090` Ampere `sm_86` and `1×`/`2×`/`3×`/`4× RTX 4090` Ada `sm_89`). All CLI flags and `STRATA_*` environment variables are verified against engine/terminal source. The 12 flat goal-based JSON files validate against [`schema.json`](schema.json); the 6 turnkey folders below are generated deterministically from [`configs/agx-profiles.json`](../../configs/agx-profiles.json) (`agx-profiles-v2`) and drift-checked with `python3 tools/agx_wizard.py --check-rendered`.

See [`docs/agx/COMMUNITY-RECIPES.md`](../../docs/agx/COMMUNITY-RECIPES.md) for the full sizing guide, `12–96 GB` GPU catalog, verified benchmark numbers, and LoRA/benchmarking instructions.

## Auto-Detect, List, or Probe Your Rig

```bash
# List all curated topologies, Q4_K_S reference configs, RAM tiers, and 12-96 GB GPU catalog
python3 tools/agx_wizard.py --list

# Probe local GPUs, VRAM, host RAM, CUDA, and GCC (graceful fallback on Blackwell sm_120 and 12-16 GB cards)
python3 tools/agx_wizard.py --probe

# Auto-detect supported 24 GiB+ GPUs and write a validated local config
python3 tools/agx_wizard.py --non-interactive --write-config ./strata-local.json
```

## Reference `Q4_K_S` + `BF16` PLE Daily-Prod Configs

Clean sanitized starter configs for `Q4_K_S` + RAM-locked `BF16` PLE serving (replace `<path-to-model>` and `<path-to-spill-dir>` with your local paths). For exact `v0.2.42-agx` benchmark CLI/env reproduction, use [`docs/results/2026-12-30/configs/agx_4x4090_daily_prod.json`](../../docs/results/2026-12-30/configs/agx_4x4090_daily_prod.json) and [`docs/results/2026-12-30/configs/agx_2x3090_daily_prod.json`](../../docs/results/2026-12-30/configs/agx_2x3090_daily_prod.json):

| Reference Config | Topology | Capacity (`--kv q4_0`) | Highlights |
| :--- | :--- | :--- | :--- |
| [`configs/qwen4-35b-a3b-q4ks-4x4090.json`](../../configs/qwen4-35b-a3b-q4ks-4x4090.json) | `4× RTX 4090` (`sm_89`, `96 GiB`) | `--layer-split 10,21,32` · `24 × 262K` | `--lora <path>:0.5`, `--conversation-spill-*`, `STRATA_Q8_PACKED=0`, `STRATA_L2_HOT_ARENA=1`, `STRATA_PARK_ASYNC_PIPELINE=1`, `STRATA_PARK_RING_MIB_BY_DEV=512,512,512,512` |
| [`configs/qwen4-35b-a3b-q4ks-2x3090.json`](../../configs/qwen4-35b-a3b-q4ks-2x3090.json) | `2× RTX 3090` (`sm_86`, `48 GiB`, `285 W`/GPU) | `--layer-split 20` · `12 × 262K` | `--lora <path>:0.5`, `--conversation-spill-*`, `STRATA_Q8_PACKED=0`, `STRATA_L2_HOT_ARENA=0`, `STRATA_PARK_ASYNC_PIPELINE=1`, `STRATA_PF_ASYNC_CKPT=2`, `STRATA_BGEN_INPLACE_STREAMED=1` |

## Turnkey Folders (Generated from `configs/agx-profiles.json` v2)

Each folder contains `README.md`, `docker-compose.yml`, `config-32g.json`, `config-64g.json`, and `config-96g.json`, regenerated with `python3 tools/agx_wizard.py --render-community-recipes`:

| Folder | Topology | Default Split / Turnkey Slots (`--kv q4_0`) | Verified Scaling Status |
| :--- | :--- | :--- | :--- |
| [`1x3090/`](1x3090/README.md) | `1× RTX 3090` (`sm_86`, `24 GiB`, `285 W`) | Single GPU · `2 × 128K` | Measured (`1×` `Q4_K_S` + `IQ3_XXS` sweep) |
| [`2x3090/`](2x3090/README.md) | `2× RTX 3090` (`sm_86`, `48 GiB`, `285 W`/GPU) | `--layer-split 14` (display) · `4 × 512K` (`12 × 262K` `Q4_K_S` headless) | Measured (`2×` daily-prod + scaling sweep) |
| [`1x4090/`](1x4090/README.md) | `1× RTX 4090` (`sm_89`, `24 GiB`) | Single GPU · `2 × 128K` | Measured (`1×` `Q4_K_S` + `IQ3_XXS` sweep) |
| [`2x4090/`](2x4090/README.md) | `2× RTX 4090` (`sm_89`, `48 GiB`) | `--layer-split 20` · `4 × 512K` (`12 × 262K` `Q4_K_S` sweep) | Measured (`2×` `Q4_K_S` + `IQ3_XXS` sweep) |
| [`3x4090/`](3x4090/README.md) | `3× RTX 4090` (`sm_89`, `72 GiB`) | `--layer-split 14,27` · `8 × 512K` (`18 × 262K` `Q4_K_S` sweep) | Measured (`3×` `Q4_K_S` + `IQ3_XXS` sweep) |
| [`4x4090/`](4x4090/README.md) | `4× RTX 4090` (`sm_89`, `96 GiB`) | `--layer-split 9,21,33` · `24 × 512K` (`24 × 262K` `Q4_K_S` prod) | Measured (`4×` daily-prod + scaling sweep) |

## Goal-Based Flat Recipe Index

| Tier | Architecture | Single-Agent Quality (`Q3_K_XXS`) | Multi-Agent Concurrency (`IQ3_XXS`) | Verified Capacities & Status |
| :--- | :--- | :--- | :--- | :--- |
| `1× RTX 3090` (`24 GiB`) | Ampere `sm_86` (`285 W`) | [`1x3090-24gb-quality.json`](1x3090-24gb-quality.json) | [`1x3090-24gb-concurrency.json`](1x3090-24gb-concurrency.json) | Measured (`1×128K` quality / `2×128K` concurrency) |
| `2× RTX 3090` (`48 GiB`) | Ampere `sm_86` (`285 W`/GPU) | [`2x3090-48gb-quality.json`](2x3090-48gb-quality.json) | [`2x3090-48gb-concurrency.json`](2x3090-48gb-concurrency.json) | Measured (`2×512K` quality / `4×512K` display; `12×262K` `Q4_K_S`) |
| `1× RTX 4090` (`24 GiB`) | Ada `sm_89` | [`1x4090-24gb-quality.json`](1x4090-24gb-quality.json) | [`1x4090-24gb-concurrency.json`](1x4090-24gb-concurrency.json) | Measured (`1×256K` quality / `2×128K` concurrency) |
| `2× RTX 4090` (`48 GiB`) | Ada `sm_89` | [`2x4090-48gb-quality.json`](2x4090-48gb-quality.json) | [`2x4090-48gb-concurrency.json`](2x4090-48gb-concurrency.json) | Measured (`2×512K` quality / `6×256K` concurrency; `12×262K` `Q4_K_S`) |
| `3× RTX 4090` (`72 GiB`) | Ada `sm_89` | [`3x4090-72gb-quality.json`](3x4090-72gb-quality.json) | [`3x4090-72gb-concurrency.json`](3x4090-72gb-concurrency.json) | Measured (`2×512K` quality / `12×512K` concurrency; `18×262K` `Q4_K_S`) |
| `4× RTX 4090` (`96 GiB`) | Ada `sm_89` | [`4x4090-96gb-quality.json`](4x4090-96gb-quality.json) | [`4x4090-96gb-concurrency.json`](4x4090-96gb-concurrency.json) | Measured (`2×512K` quality / `16×512K` concurrency; `24×262K` `Q4_K_S`) |
