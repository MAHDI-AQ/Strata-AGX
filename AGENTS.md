# Strata-AGX — Contributor & Coding Agent Guide

Version 0.2.42, engine 0.1.94.

**Strata-AGX** (`v0.2.42-agx`) is an opt-in multi-GPU NVIDIA Ada Lovelace (`sm_89` / RTX 4090) and Ampere (`sm_86` / RTX 3090) CUDA & serving sidecar fork of [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (`v0.2.42`, MIT, zero-GGML).

## Architecture Boundaries (Upstream-Safe Sidecar Layout)

- **AGX C++/CUDA Engine Sidecar:** `engine/src/agx/` (`cuda/`, `core/`, `program/`, `tests/`) and `engine/include/strata/agx/` — all opt-in (`default=0`, byte-identical to upstream when disabled).
- **AGX Python Serving Sidecar:** `terminal/serve/agx/` (cohort batch admission, prefix/NVMe tiers, CHBL routing, zero-copy IPC, streaming SSE, tool/LoRA APIs).
- **AGX Verification & CI Mirror:** `tools/agx/` (`local_ci_mirror.py`, `ci_mirror_manifest.json`, `open_pr.py`, `check_public_boundary.py`, `check_agx_hooks.py`, `sync_settings_register.py`, `verify_active_kernels.py`, `kl_suite_extended.py`, `upstream_base.json`).
- **AGX Documentation & Showcase:** `docs/agx/` (`README.md`, `ARCHITECTURE.md`, `BENCHMARKS.md`, `AMPERE-DUAL-3090.md`, `QUALITY-LIFT.md`, `COMMUNITY-RECIPES.md`, `OPERATOR-GUIDE.md`, `CONTRIBUTING-CI.md`) and `docs/assets/` (never delete existing showcase charts — update in place).
- **Upstream Base:** `tools/agx/upstream_base.json` pins the audited `Niko1221/Strata` base commit. Never blindly rebase/merge upstream or churn untouched upstream `docs/` files.

## Local-First Pre-PR CI Gate (Zero Public Red CI)

Every commit must pass **all 4 active public workflows** locally against a clean `git archive` Linux (`ubuntu-24.04` / Python 3.12 / Node 22) snapshot before pushing or opening a PR:

```bash
# 1. Fast dev check & deterministic autofix (settings register, capability table, recipes)
python3 tools/agx/local_ci_mirror.py --fix --live --profile fast

# 2. Mandatory clean-snapshot Linux parity mirror + signed commit receipt
python3 tools/agx/local_ci_mirror.py --pre-push --linux-mirror --pr-title "[Engine] short summary"

# 3. Open PR with validated title & receipt
python3 tools/agx/open_pr.py --title "[Engine] short summary" --body-file pr.md
```

Full troubleshooting & remediation workbook: [docs/agx/CONTRIBUTING-CI.md](docs/agx/CONTRIBUTING-CI.md).

## CUDA Build & Spill Gate

```bash
cmake -S engine -B build -DCMAKE_CUDA_ARCHITECTURES="86;89"
cmake --build build -j
python3 tools/check_cuda_spills.py \
  build/libstrata_kernels.a build/libstrata_core.a build/libstrata_engine.a
```

## Contribution & Pull Request Rules

1. **PR Titles:** Start every PR title with `[Engine] `, `[GUI] `, `[TUI] `, `[Benchmark] `, `[Docs] `, or `[Other] ` (single ASCII space, enforced by `title-area.yml`).
2. **Clean Branches & Tags:** Open PRs from clean `feat/*`, `fix/*`, `perf/*`, `docs/*`, `chore/*`, or `release/*` branches against `main` (auto-deleted on merge). Release tags use semantic `vX.Y.Z-agx` pointing only to merged `main` commits.
3. **Opt-In Defaults & Numerical Parity:** Every new kernel or serving lever MUST default to off (`=0`), remain byte-identical (`KL = 0.0`) when disabled, report `0` disallowed register spills, pass `compute-sanitizer`, and disclose prefill, decode, and behavioral parity.
4. **100% Cleanroom & Privacy Hygiene:** Zero `ggml`, `llama.cpp`, `MMQ`, copied codebooks, or `MITNC-1.0` code. Never commit private IPs, personal home paths, hostnames, credentials, or internal tracker IDs (`check_public_boundary.py` enforces this in CI).
5. **Fill `.github/pull_request_template.md` Verbatim:** Report exact commit SHAs, hardware, commands, and measured outputs — never fabricate or cherry-pick single peak runs.
