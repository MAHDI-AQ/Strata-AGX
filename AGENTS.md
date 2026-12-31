# Strata-AGX — Contributor & Coding Agent Guide

Version 0.2.42, engine 0.1.94. (Upstream base; Strata-AGX sidecar release: `v0.2.44-agx`.)

**Strata-AGX** (`v0.2.44-agx`, pinned to upstream `v0.2.42 @ 64056e7d7`) is an opt-in multi-GPU NVIDIA Ada Lovelace (`sm_89` / RTX 4090) and Ampere (`sm_86` / RTX 3090) CUDA & serving sidecar fork of [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (`v0.2.42 @ 64056e7d7`, MIT; release binary links zero GGML).

## Architecture Boundaries (Upstream-Safe Sidecar Layout)

- **AGX C++/CUDA Engine Sidecar:** `engine/src/agx/` (`137` runtime + `117` tests = `254` files across `cuda/`, `core/`, `program/`, `env.cpp`, `tests/`) and `engine/include/strata/agx/` (`123` headers). Most AGX switches default to `0` (`env.cpp` has 5 `default=true` flags and `STRATA_Q4_OPT=1` is default-ON on CUDA `q4_lite` builds; strict upstream A/B compares against a separate clean `64056e7d7` checkout binary).
- **AGX Python Serving Sidecar:** `terminal/serve/agx/` (`25` modules: cohort batch admission, prefix/NVMe tiers, CHBL routing, zero-copy IPC, streaming SSE, tool/LoRA APIs).
- **AGX Verification & CI Mirror:** `tools/agx/` (`36` files: `local_ci_mirror.py`, `ci_mirror_manifest.json`, `open_pr.py`, `check_public_boundary.py`, `check_agx_hooks.py`, `hook_budget_baseline.json`, `sync_settings_register.py`, `verify_active_kernels.py`, `kl_suite_extended.py`, `upstream_base.json`).
- **AGX Documentation & Showcase:** `docs/agx/` (`README.md`, `ARCHITECTURE.md`, `BENCHMARKS.md`, `AMPERE-DUAL-3090.md`, `HARDWARE-AND-REPRODUCIBILITY.md`, `NEGATIVE-RESULTS.md`, `NAMING-MIGRATION.md`, `AGENTIC-ENGINEERING.md`, `QUALITY-LIFT.md`, `COMMUNITY-RECIPES.md`, `OPERATOR-GUIDE.md`, `CONTRIBUTING-CI.md`, `TEAM-PROXY.md`, `RELEASE-NOTES-v0.2.44-agx.md`, `RELEASE-NOTES-v0.2.43-agx.md`, `ATTRIBUTION.md`, `THIRD_PARTY_NOTICES.md`) and `docs/assets/` (`17` PNGs — update in place, never delete).
- **Upstream Base:** `tools/agx/upstream_base.json` pins the audited `Niko1221/Strata` base commit. Never blindly rebase/merge upstream or churn untouched upstream `docs/` files.

## Local-First Pre-PR CI Gate

Every commit must pass **all 4 mirrored public workflows** locally against a clean `git archive` Linux (`ubuntu-24.04` / Python 3.12 / Node 22) snapshot before pushing or opening a PR:

```bash
# 1. Fast dev check & deterministic autofix (settings register, capability table, recipes)
python3 tools/agx/local_ci_mirror.py --fix --live --profile fast

# 2. Mandatory clean-snapshot Linux parity mirror + SHA-256-bound commit receipt
python3 tools/agx/local_ci_mirror.py --pre-push --linux-mirror --pr-title "[Engine] short summary"

# 3. Open PR with validated title & receipt
python3 tools/agx/open_pr.py --title "[Engine] short summary" --body-file pr.md
```

Full troubleshooting & remediation workbook: [docs/agx/CONTRIBUTING-CI.md](docs/agx/CONTRIBUTING-CI.md).

## CUDA Build & Register-Spill Gate

```bash
cmake -S engine -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="86;89" \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_GEOMETRY=q4_lite -DSTRATA_WINDOW_MAX_T=32
cmake --build build -j
python3 tools/check_cuda_spills.py \
  build/libstrata_kernels.a build/libstrata_core.a build/libstrata_engine.a
```

## Contribution & Pull Request Rules

1. **PR Titles:** Start every PR title with `[Engine] `, `[GUI] `, `[TUI] `, `[Benchmark] `, `[Docs] `, or `[Other] ` (single ASCII space, enforced by `title-area.yml`).
2. **Clean Branches & Tags:** Open PRs from clean `feat/*`, `fix/*`, `perf/*`, `docs/*`, `chore/*`, or `release/*` branches against `main` (auto-deleted on merge). Release tags use semantic `vX.Y.Z-agx` pointing only to merged `main` commits.
3. **Opt-In Defaults & Numerical Parity:** Every new kernel or serving lever MUST default to off (`=0`), maintain verified `KL = 0.0` parity when disabled, report `0` disallowed register spills, pass `compute-sanitizer`, and disclose prefill, decode, and behavioral parity.
4. **Source-Origin & Privacy Hygiene:** Zero new `ggml`, `llama.cpp`, `MMQ`, copied codebooks, or `MITNC-1.0` code (`tools/check_no_ggml.py --sources`). Never commit private IPs, personal home paths, hostnames, credentials, or internal tracker IDs (`tools/agx/check_public_boundary.py --mode repo --strict` and `--mode push --base <sha> --head HEAD --strict`).
5. **Fill `.github/pull_request_template.md` Verbatim:** Report exact commit SHAs, hardware, commands, and measured outputs — never fabricate or cherry-pick single peak runs.
