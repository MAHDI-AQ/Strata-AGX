# Strata-AGX Documentation Hub (`v0.2.42-agx`)

Welcome to the dedicated documentation namespace for **Strata-AGX** — the opt-in multi-GPU NVIDIA Ada Lovelace (`sm_89` / RTX 4090) and Ampere (`sm_86` / RTX 3090) CUDA & serving sidecar fork of [`Niko1221/Strata`](https://github.com/Niko1221/Strata).

## Core Engineering Guides

| Guide | What It Covers |
| --- | --- |
| **[ARCHITECTURE.md](ARCHITECTURE.md)** | `sm_89` / `sm_86` sidecar architecture, hook boundary (`engine/src/agx/`, `terminal/serve/agx/`, `tools/agx/`), and audited upstream cherry-pick workflow |
| **[BENCHMARKS.md](BENCHMARKS.md)** | Full matched head-to-head tables, confidence intervals, McNemar / BH-FDR significance tests, energy per solve, and methodology disclosures |
| **[AMPERE-DUAL-3090.md](AMPERE-DUAL-3090.md)** | Dual `RTX 3090 (sm_86)` workstation tuning, `6 MiB` L2 considerations, WSL2/Linux serving profiles, and VRAM budgeting |
| **[QUALITY-LIFT.md](QUALITY-LIFT.md)** | Paired intelligence benchmarks (`MRCR`, `RULER`, `Terminal-Bench 2.0`, `GPQA`, `AIME`, `LiveCodeBench`, `BFCL`), reasoning failure tax, and anti-yapping LoRA analysis |
| **[COMMUNITY-RECIPES.md](COMMUNITY-RECIPES.md)** | Turnkey `1×3090`, `2×3090`, `1×4090`, `2×4090`, `3×4090`, and `4×4090` community recipes (`recipes/community/`) |
| **[OPERATOR-GUIDE.md](OPERATOR-GUIDE.md)** | Multi-GPU deployment, `2 MiB` THP setup, RAM-locked `BF16` PLE, prefix caching, and production verification |
| **[CONTRIBUTING-CI.md](CONTRIBUTING-CI.md)** | Local-first CI mirror (`tools/agx/local_ci_mirror.py`), Linux Python 3.12 parity setup, and failure remediation workbook |
| **[TEAM-PROXY.md](TEAM-PROXY.md)** | Equal-peer teamwork proxy (`clients/`) and OpenAI-compatible multi-agent gateway integration |
| **[ATTRIBUTION.md](ATTRIBUTION.md)** & **[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)** | Upstream `Niko1221/Strata` credit, cleanroom guarantees, and MIT / third-party license notices |

## Preserved Showcase Figures (`docs/assets/`)

All `12` dual-theme (`light` + `dark`) editorial figures and the `1280×640` social preview are preserved under `docs/assets/`:

- **Hero Figures (embedded in root [README.md](../../README.md)):** `fig10` (1×3090–4×4090 Scaling), `fig8` (Engine Pipeline Architecture), `fig1` (4×4090 Serving Scaling), `fig3` (2×3090 Workstation), `fig4` (Quality Pareto & Honesty), `fig9` (Local vs. 2026 Western Frontier).
- **Deep-Dive Figures (embedded in [BENCHMARKS.md](BENCHMARKS.md) & [QUALITY-LIFT.md](QUALITY-LIFT.md) and expandable in root README):** `fig2` (Multi-Agent Stability & Latency), `fig5` (Reasoning Failure Tax & Energy), `fig6` (Terminal-Bench Trajectories), `fig7` (`Qwen4` vs. `Qwen3.8` Head-to-Head), `fig11` (Tokens-to-Answer Pareto), `fig12` (Frontier Teamwork Scaling).

For upstream multi-vendor Strata documentation (AMD HIP, Intel Arc, Apple Silicon Metal, desktop app), see [docs/README.md](../README.md).
