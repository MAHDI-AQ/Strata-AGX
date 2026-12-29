# Strata-AGX Community Multi-GPU Recipes

Drop-in, validated `Qwen4-35B-A3B` serving configs for consumer NVIDIA GPUs (`1×`/`2× RTX 3090` Ampere `sm_86` and `1×`/`2×`/`3×`/`4× RTX 4090` Ada `sm_89`). The 12 flat goal-based JSON files validate against [`schema.json`](schema.json); the 6 turnkey folders below are generated deterministically from [`configs/agx-profiles.json`](../../configs/agx-profiles.json) (`agx-profiles-v2`) and validated by `tests/test_community_recipes.py`.

See [`docs/agx/COMMUNITY-RECIPES.md`](../../docs/agx/COMMUNITY-RECIPES.md) for the full sizing guide, verified benchmark numbers, and LoRA/benchmarking instructions.

## Auto-Detect Your Rig

```bash
python3 tools/agx_wizard.py --non-interactive --write-config ./strata-local.json
```

## Turnkey Folders (Generated from `configs/agx-profiles.json` v2)

Each folder contains `README.md`, `docker-compose.yml`, `config-32g.json`, `config-64g.json`, and `config-96g.json`, regenerated with `python3 tools/agx_wizard.py --render-community-recipes`:

| Folder | Topology | Default Split / Slots | Status |
| :--- | :--- | :--- | :--- |
| [`1x3090/`](1x3090/README.md) | `1× RTX 3090` (`sm_86`, `24 GiB`, `300 W`) | Single GPU · `2 × 128K` | Pending live multi-GPU sweep |
| [`2x3090/`](2x3090/README.md) | `2× RTX 3090` (`sm_86`, `48 GiB`, `300 W`/GPU) | `--layer-split 14` (display) · `4 × 512K` | Verified baseline |
| [`1x4090/`](1x4090/README.md) | `1× RTX 4090` (`sm_89`, `24 GiB`) | Single GPU · `2 × 128K` | Pending live multi-GPU sweep |
| [`2x4090/`](2x4090/README.md) | `2× RTX 4090` (`sm_89`, `48 GiB`) | `--layer-split 20` · `6 × 256K` | Pending live multi-GPU sweep |
| [`3x4090/`](3x4090/README.md) | `3× RTX 4090` (`sm_89`, `72 GiB`) | `--layer-split 14,27` · `12 × 512K` | Pending live multi-GPU sweep |
| [`4x4090/`](4x4090/README.md) | `4× RTX 4090` (`sm_89`, `96 GiB`) | `--layer-split 9,21,33` · `24 × 512K` | Verified baseline |

## Goal-Based Flat Recipe Index

| Tier | Architecture | Single-Agent Max-Quality (`Q3_K_XXS`) | Multi-Agent High-Concurrency (`IQ3_XXS`) | Status |
| :--- | :--- | :--- | :--- | :--- |
| `1× RTX 3090` (`24 GiB`) | Ampere `sm_86` (`300 W`) | [`1x3090-24gb-quality.json`](1x3090-24gb-quality.json) | [`1x3090-24gb-concurrency.json`](1x3090-24gb-concurrency.json) | TBD (pending multi-GPU sweep) |
| `2× RTX 3090` (`48 GiB`) | Ampere `sm_86` (`300 W`/GPU) | [`2x3090-48gb-quality.json`](2x3090-48gb-quality.json) | [`2x3090-48gb-concurrency.json`](2x3090-48gb-concurrency.json) | Verified (`M-I1` / `M-Q3` basis) |
| `1× RTX 4090` (`24 GiB`) | Ada `sm_89` | [`1x4090-24gb-quality.json`](1x4090-24gb-quality.json) | [`1x4090-24gb-concurrency.json`](1x4090-24gb-concurrency.json) | TBD (pending multi-GPU sweep) |
| `2× RTX 4090` (`48 GiB`) | Ada `sm_89` | [`2x4090-48gb-quality.json`](2x4090-48gb-quality.json) | [`2x4090-48gb-concurrency.json`](2x4090-48gb-concurrency.json) | TBD (pending multi-GPU sweep) |
| `3× RTX 4090` (`72 GiB`) | Ada `sm_89` | [`3x4090-72gb-quality.json`](3x4090-72gb-quality.json) | [`3x4090-72gb-concurrency.json`](3x4090-72gb-concurrency.json) | TBD (pending multi-GPU sweep) |
| `4× RTX 4090` (`96 GiB`) | Ada `sm_89` | [`4x4090-96gb-quality.json`](4x4090-96gb-quality.json) | [`4x4090-96gb-concurrency.json`](4x4090-96gb-concurrency.json) | Verified (`A-I1` / `A-Q3` basis) |
