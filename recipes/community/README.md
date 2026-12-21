# Strata-AGX Community Multi-GPU Recipes

Drop-in, schema-validated `Qwen4-35B-A3B` serving configs for consumer NVIDIA GPUs (`1×`/`2× RTX 3090` Ampere `sm_86` and `1×`/`2×`/`3×`/`4× RTX 4090` Ada `sm_89`). Every recipe validates against [`schema.json`](schema.json) and includes explicit VRAM/RAM budget math, opt-in acceleration flags, and safety guards.

See [`docs/COMMUNITY-RECIPES.md`](../../docs/COMMUNITY-RECIPES.md) for the full sizing guide, verified benchmark numbers, and LoRA/benchmarking instructions.

## Auto-Detect Your Rig

```bash
python3 scripts/recommend_recipe.py --goal balanced
```

## Recipe Index

| Tier | Architecture | Single-Agent Max-Quality (`Q3_K_XXS`) | Multi-Agent High-Concurrency (`IQ3_XXS`) | Status |
| :--- | :--- | :--- | :--- | :--- |
| `1× RTX 3090` (`24 GiB`) | Ampere `sm_86` (`300 W`) | [`1x3090-24gb-quality.json`](1x3090-24gb-quality.json) | [`1x3090-24gb-concurrency.json`](1x3090-24gb-concurrency.json) | TBD (pending multi-GPU sweep) |
| `2× RTX 3090` (`48 GiB`) | Ampere `sm_86` (`300 W`/GPU) | [`2x3090-48gb-quality.json`](2x3090-48gb-quality.json) | [`2x3090-48gb-concurrency.json`](2x3090-48gb-concurrency.json) | Verified (`M-I1` / `M-Q3` basis) |
| `1× RTX 4090` (`24 GiB`) | Ada `sm_89` | [`1x4090-24gb-quality.json`](1x4090-24gb-quality.json) | [`1x4090-24gb-concurrency.json`](1x4090-24gb-concurrency.json) | TBD (pending multi-GPU sweep) |
| `2× RTX 4090` (`48 GiB`) | Ada `sm_89` | [`2x4090-48gb-quality.json`](2x4090-48gb-quality.json) | [`2x4090-48gb-concurrency.json`](2x4090-48gb-concurrency.json) | TBD (pending multi-GPU sweep) |
| `3× RTX 4090` (`72 GiB`) | Ada `sm_89` | [`3x4090-72gb-quality.json`](3x4090-72gb-quality.json) | [`3x4090-72gb-concurrency.json`](3x4090-72gb-concurrency.json) | TBD (pending multi-GPU sweep) |
| `4× RTX 4090` (`96 GiB`) | Ada `sm_89` | [`4x4090-96gb-quality.json`](4x4090-96gb-quality.json) | [`4x4090-96gb-concurrency.json`](4x4090-96gb-concurrency.json) | Verified (`A-I1` / `A-Q3` basis) |
