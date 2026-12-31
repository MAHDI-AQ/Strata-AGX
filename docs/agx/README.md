# Strata-AGX Documentation Hub (`v0.2.44-agx`)

Documentation namespace for **Strata-AGX** — the opt-in multi-GPU NVIDIA Ada Lovelace (`sm_89` / RTX 4090) and Ampere (`sm_86` / RTX 3090) CUDA & serving sidecar fork of [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (baseline pinned to `v0.2.42 @ 64056e7d7`; fork tags `v0.2.43-agx`/`v0.2.44-agx` remain on the `v0.2.42` base while upstream latest is `v0.2.47` as of Dec 30; release binary links zero GGML, MIT).

## Core Engineering Guides

| Guide | What It Covers |
| --- | --- |
| **[RELEASE-NOTES-v0.2.44-agx.md](RELEASE-NOTES-v0.2.44-agx.md)** | `0-ULP` Waves 2–3 naming cleanup, 1-release dual-read `STRATA_*` aliases, and verification |
| **[RELEASE-NOTES-v0.2.43-agx.md](RELEASE-NOTES-v0.2.43-agx.md)** | `v0.2.43-agx` release summary, KL/BF16 parity physics, dual-rig tables, and verification commands |
| **[ARCHITECTURE.md](ARCHITECTURE.md)** | `sm_89` / `sm_86` sidecar layout, hook boundary (`check_agx_hooks.py`), and upstream cherry-pick workflow |
| **[BENCHMARKS.md](BENCHMARKS.md)** | Official `NVIDIA aiperf` + `evalscope` tables (`2026-12-30`), archival 3-bit study, and disclosures |
| **[AMPERE-DUAL-3090.md](AMPERE-DUAL-3090.md)** | Dual `RTX 3090 (sm_86)` tuning (`285 W`/GPU, WSL2/WDDM reserve, `6 MiB` L2, `Q4_K_S` receipts) |
| **[HARDWARE-AND-REPRODUCIBILITY.md](HARDWARE-AND-REPRODUCIBILITY.md)** | Stock vs. modded hardware (`BAR1-P2P`, `gpu_unlock`, THP `BF16` PLE), A/B isolation, and repro commands |
| **[AGENTIC-ENGINEERING.md](AGENTIC-ENGINEERING.md)** | Dual-plane workflow, pre-silicon CPU sim, 3-tier quality gates, and local pre-push CI parity |
| **[NEGATIVE-RESULTS.md](NEGATIVE-RESULTS.md)** | `42` numbered campaigns + `9` related rejections (`51` total) grouped by physical root cause |
| **[NAMING-MIGRATION.md](NAMING-MIGRATION.md)** | Flag & kernel naming migration map (`v0.2.43-agx` → `v0.2.44+` with 1-release dual-read aliases) |
| **[QUALITY-LIFT.md](QUALITY-LIFT.md)** | 12-benchmark `evalscope[bfcl,sandbox]` parity, `BFCL-v4` 6-subset breakdown, and `AIME 2026` teamwork |
| **[COMMUNITY-RECIPES.md](COMMUNITY-RECIPES.md)** | Verified `1×3090..4×4090` recipes (`recipes/community/`) and pre-silicon `12–96 GiB` catalog |
| **[OPERATOR-GUIDE.md](OPERATOR-GUIDE.md)** | Multi-GPU deployment, `-DSTRATA_WINDOW_MAX_T=32`, `2 MiB` THP, RAM-locked PLE, and prefix caching |
| **[CONTRIBUTING-CI.md](CONTRIBUTING-CI.md)** | Local-first CI mirror (`local_ci_mirror.py`), Linux Python 3.12 parity, and failure remediation |
| **[TEAM-PROXY.md](TEAM-PROXY.md)** | TLS reverse proxy and OpenAI-compatible 3-peer equal-teamwork guide (`clients/`) |
| **[ATTRIBUTION.md](ATTRIBUTION.md)** | Upstream `Niko1221/Strata` credit, zero-GGML policy, and 5-row stack provenance |
| **[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)** | MIT and third-party license notices (also see [SUPPORTERS.md](../../SUPPORTERS.md)) |

## Showcase Figures (`docs/assets/`, `17` PNGs) & Live Views

All **`8` dual-theme (`light` + `dark`) Silicon Monograph plates** (`fig1`–`fig6`, `fig8`, `fig10`) and the `1280×640` social preview (`17` PNGs total, verified in [`showcase_manifest.json`](../assets/showcase_manifest.json)) render directly from `docs/results/2026-12-30/` and appear **inline in root [README.md](../../README.md)** as well as full-screen on GitHub Pages:

- **Full-Screen 8-Plate Gallery (Live):** <https://mahdi-aq.github.io/Strata-AGX/>
- **Interactive Explorer (Live):** <https://mahdi-aq.github.io/Strata-AGX/explorer/> (local static copy: [docs/explorer/index.html](../explorer/index.html))
- **Plate Index in Root [README.md](../../README.md):**
  - **Primary:** `fig4` (4-Row Factorized Ablation), `fig1` (`4×4090*` Serving Scaling), `fig10` (`1×3090`–`4×4090*` HTTP Wall Scaling), `fig8` (Multi-GPU Pipeline Architecture).
  - **2×2 Bento Grid (`#showcase-gallery`):** `fig2` (Multi-Agent Stability & 150K L2 Resume), `fig5` (Live `pynvml` Energy), `fig3` (`2×3090` Workstation), `fig6` (`Terminal-Bench 2.0` Trajectories).

For upstream multi-vendor Strata documentation (AMD HIP, Intel Arc, Apple Silicon Metal, desktop app), see [docs/README.md](../README.md).
