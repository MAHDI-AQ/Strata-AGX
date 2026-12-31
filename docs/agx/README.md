# Strata-AGX Documentation Hub (`v0.2.43-agx`)

Documentation namespace for **Strata-AGX** — the opt-in multi-GPU NVIDIA Ada Lovelace (`sm_89` / RTX 4090) and Ampere (`sm_86` / RTX 3090) CUDA & serving sidecar fork of [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (baseline pinned to `v0.2.42 @ 64056e7d7`; upstream `v0.2.45` shipped Dec 29; release binary links zero GGML, MIT).

## Core Engineering Guides

| Guide | What It Covers |
| --- | --- |
| **[RELEASE-NOTES-v0.2.43-agx.md](RELEASE-NOTES-v0.2.43-agx.md)** | Curated `v0.2.43-agx` release summary, verified `Q4_K_S` dual-rig tables, agentic TTFT scenarios, caveats, and verification commands |
| **[ARCHITECTURE.md](ARCHITECTURE.md)** | `sm_89` / `sm_86` sidecar architecture (`137` runtime / `117` tests = `254`), hook boundary (`tools/agx/check_agx_hooks.py`), and audited upstream cherry-pick workflow |
| **[BENCHMARKS.md](BENCHMARKS.md)** | Verified `v0.2.43-agx` `Q4_K_S` head-to-head tables (`2026-12-30`), archival `IQ3_XXS` / `Q3_K_XXS` study (`2026-12-22`), statistical parity, and methodology disclosures |
| **[AMPERE-DUAL-3090.md](AMPERE-DUAL-3090.md)** | Dual `RTX 3090 (sm_86)` workstation tuning (`285 W`/GPU V/F curve, WSL2/WDDM reserve, `6 MiB` L2 considerations, and `Q4_K_S` receipts; archival 3-bit study in [archive/ARCHIVAL-3BIT-STUDY-2026-12.md](archive/ARCHIVAL-3BIT-STUDY-2026-12.md)) |
| **[HARDWARE-AND-REPRODUCIBILITY.md](HARDWARE-AND-REPRODUCIBILITY.md)** | Stock vs. modded hardware matrix (`BAR1-P2P`, `gpu_unlock`, `285 W` V/F curve, `10,501`/`10,001 MHz` P2 clocks, `2 MiB` THP `BF16` PLE), `STRATA_Q4_OPT` & clean-upstream checkout A/B isolation, and 1-command verification matrix |
| **[AGENTIC-ENGINEERING.md](AGENTIC-ENGINEERING.md)** | Dual-plane research/execution workflow, pre-silicon CPU warp/TSan simulation, 3-tier quality & verbosity gates, local pre-push CI parity, and negative-results discipline |
| **[NEGATIVE-RESULTS.md](NEGATIVE-RESULTS.md)** | `42` numbered campaigns + `9` related single-knob/spec-depth rejections (`51` total) bucketed by physical root cause (`Register-Spill`, `>= 88% SOL`, `L2/SMEM/PCIe`, `KL > 0`, `Launch Tax`, `Batched/Spec Regressions`) |
| **[NAMING-MIGRATION.md](NAMING-MIGRATION.md)** | Wave-1 zero-breakage flag & kernel naming migration map (`v0.2.43-agx` frozen binary -> `v0.2.44+` industry-standard names with 1-release dual-read aliases) |
| **[QUALITY-LIFT.md](QUALITY-LIFT.md)** | `v0.2.43-agx` official `evalscope[bfcl,sandbox]` 12-benchmark dual-rig quality parity, `BFCL-v4` 6-subset breakdown, `AIME 2026` 3-peer teamwork, `Terminal-Bench 2.0`, and archival Quant/PLE/LoRA Pareto analysis |
| **[COMMUNITY-RECIPES.md](COMMUNITY-RECIPES.md)** & **[Static Explorer](../explorer/index.html)** | Hardware-verified `1×3090..4×4090` recipes (`recipes/community/`), pre-silicon `12–96 GiB` GPU catalog (explicitly skipping `8 GiB` cards), and `< 25 KiB` zero-dependency static HTML explorer |
| **[OPERATOR-GUIDE.md](OPERATOR-GUIDE.md)** | Multi-GPU deployment, `2 MiB` THP setup, RAM-locked `BF16` PLE, prefix caching, and production verification |
| **[CONTRIBUTING-CI.md](CONTRIBUTING-CI.md)** | Local-first CI mirror (`tools/agx/local_ci_mirror.py`), Linux Python 3.12 parity setup, and failure remediation workbook |
| **[TEAM-PROXY.md](TEAM-PROXY.md)** | TLS reverse proxy and client-side OpenAI-compatible 3-peer equal-teamwork guide (`clients/`) |
| **[ATTRIBUTION.md](ATTRIBUTION.md)**, **[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)**, & **[SUPPORTERS.md](../../SUPPORTERS.md)** | Upstream `Niko1221/Strata` credit, zero-GGML source-origin policy, MIT / third-party license notices, and project supporters |

## Showcase Figures (`docs/assets/`, `17` PNGs)

All `8` dual-theme (`light` + `dark`) Option-B Silicon Monograph plates and the `1280×640` social preview (`17` PNGs total, verified in [`docs/assets/showcase_manifest.json`](../assets/showcase_manifest.json)) render directly from `docs/results/2026-12-30/`:

- **Inline in root [README.md](../../README.md) (`3` figures):** `fig4` (4-Row Factorized Ablation & Paired McNemar/Newcombe CIs), `fig10` (`1×3090`–`4×4090*` Uniform HTTP Wall Scaling), `fig8` (Multi-GPU Engine Pipeline Architecture).
- **Deep-Dive Plates in [BENCHMARKS.md](BENCHMARKS.md), [QUALITY-LIFT.md](QUALITY-LIFT.md) & [AMPERE-DUAL-3090.md](AMPERE-DUAL-3090.md) (`5` figures):** `fig1` (`4×4090*` Serving Scaling), `fig2` (Multi-Agent Stability & Heavy Agentic TTFT), `fig3` (`2×3090` Workstation & Paired Parity), `fig5` (Live NVML Energy `tok/J` & `kJ/solve`), `fig6` (`Terminal-Bench 2.0` Trajectories).

For upstream multi-vendor Strata documentation (AMD HIP, Intel Arc, Apple Silicon Metal, desktop app), see [docs/README.md](../README.md).
