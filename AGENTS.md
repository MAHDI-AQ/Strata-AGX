# Strata-AGX — Contributor & Coding Agent Guide

Version 0.2.42, engine 0.1.94.

**Strata-AGX** (`v0.2.42-agx`) is an opt-in multi-GPU NVIDIA Ada Lovelace (`sm_89` / RTX 4090) and Ampere (`sm_86` / RTX 3090) CUDA & serving sidecar fork of [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (`v0.2.42`, MIT, zero-GGML).

## Architecture Boundaries (Upstream-Safe Sidecar Layout)

- **AGX C++/CUDA Engine Sidecar:** `engine/src/agx/` (`cuda/`, `core/`, `program/`, `tests/`) and `engine/include/strata/agx/` — all opt-in (`default=0`, byte-identical to upstream when disabled).
- **AGX Python Serving Sidecar:** `terminal/serve/agx/` (cohort batch admission, prefix/NVMe tiers, CHBL routing, zero-copy IPC, streaming SSE, tool/LoRA APIs).
- **AGX Verification & Tooling:** `tools/agx/` (`check_public_boundary.py`, `check_agx_hooks.py`, `sync_settings_register.py`, `verify_active_kernels.py`, `kl_suite_extended.py`, `upstream_base.json`).
- **AGX Documentation & Showcase:** `docs/agx/` (`README.md`, `ARCHITECTURE.md`, `BENCHMARKS.md`, `AMPERE-DUAL-3090.md`, `QUALITY-LIFT.md`, `COMMUNITY-RECIPES.md`, `OPERATOR-GUIDE.md`) and `docs/assets/` (never delete existing showcase charts — update in place).
- **Upstream Base:** `tools/agx/upstream_base.json` pins the audited `Niko1221/Strata` base commit. Never blindly rebase/merge upstream or churn untouched upstream `docs/` files.

## Build & Verification Commands

```bash
# 1. Configure & build CUDA targets (Ada sm_89 + Ampere sm_86)
cmake -S engine -B build -DCMAKE_CUDA_ARCHITECTURES="86;89"
cmake --build build -j

# 2. Cleanroom, public-boundary, and settings-register gates
python3 tools/check_no_ggml.py --sources
python3 tools/agx/check_public_boundary.py --strict
python3 tools/agx/sync_settings_register.py --check-only

# 3. 3-archive CUDA spill gate (must report 0 disallowed spills)
python3 tools/check_cuda_spills.py \
  build/libstrata_kernels.a build/libstrata_core.a build/libstrata_engine.a

# 4. Unit & recipe tests
pytest tools/agx/test_check_public_boundary.py tools/test_agx_wizard.py tests/test_community_recipes.py -q
```

## Contribution & Pull Request Rules

1. **PR Titles:** Start every PR title with `[Engine]`, `[GUI]`, `[TUI]`, `[Benchmark]`, `[Docs]`, or `[Other]` (enforced by `.github/workflows/title-area.yml`).
2. **Clean Branches & Tags:** Open PRs from clean `feat/*`, `fix/*`, `perf/*`, `docs/*`, `chore/*`, or `release/*` branches against `main` (branches auto-delete on merge). Release tags use semantic `vX.Y.Z-agx`.
3. **Opt-In Defaults & Numerical Parity:** Every new kernel or serving lever MUST default to off (`=0`), remain byte-identical (`KL = 0.0`) when disabled, report `0` disallowed register spills, pass `compute-sanitizer`, and disclose both prefill and decode numbers plus quality/behavioral parity.
4. **100% Cleanroom & Privacy Hygiene:** Zero `ggml`, `llama.cpp`, `MMQ`, copied codebooks, or `MITNC-1.0` code. Never commit private IPs, personal home paths, hostnames, credentials, or internal tracker IDs (`check_public_boundary.py` enforces this in CI).
5. **Fill `.github/pull_request_template.md` Verbatim:** Report exact commit SHAs, hardware, commands, and measured outputs — never fabricate or cherry-pick single peak runs.
