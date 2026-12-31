# Strata-AGX `v0.2.44-agx` Release Notes

`v0.2.44-agx` delivers **Waves 2–3 naming cleanup** on top of `v0.2.43-agx` with **zero behavioral or mathematical changes** and a **1-release dual-read backward-compatibility guarantee** for all renamed `STRATA_*` environment flags.

## Highlights

- **32 Renamed AGX Sidecar Files & Internal Symbols:** Replaced opaque codename prefixes (`vulcan*`), misleading pipeline-depth names (`triple_pipe` → `2stage_ovlp`), `L2::evict_first` misnomers on `cp.async.cg`, and single-arch `sm86_*`/`_sm89` suffixes on dual-arch (`sm_86` + `sm_89`) helpers with silicon-accurate functional names. Compatibility forwarding headers (`sm86_l2_evict.cuh`, `sm86_l2_policy.hpp`, `ad102_l2_persist.hpp`, `nvme_delta_v2.hpp`, `prefill_s28_agx.hpp`) preserve clean includes.
- **1-Release Dual-Read `STRATA_*` Aliases (`env_alias.hpp`):** Canonical `STRATA_*` flags always take strict precedence (including explicit `"0"`/`"false"`/`"off"` and single-char `"t/T/y/Y/f/F/n/N"` bool tokens). Legacy names remain active as fallbacks for one full release and emit a one-shot `[strata-agx] deprecated env: <OLD> -> use <NEW>` notice on first fallback use.
- **Precedence & Warning Fixes:** Fixed Python serving-plane `_env_first` precedence in `terminal/serve/agx/badmit.py` so canonical `STRATA_*` names always override legacy `STRATA_QWEN4_*` names; added one-shot deprecation warnings in `badmit.py` and `vision_tex_dma.py`; dual-read `STRATA_L2_EVICT_FIRST` in `moe_kqp_marlin_env.hpp`.
- **Settings Register Scanner Fix:** Updated `tools/settings_register.py` to recognize `env_alias_*` wrappers around `env_var("STRATA_...")` so canonical flags record accurate `flag`/`int`/`float` parse types in `terminal/data/settings-register.json` (`3,120` tracked settings) and `docs/SETTINGS.md`.
- **v0.2.43-agx Safety Preservation:** Cherry-picked strictly onto `v0.2.43-agx` (no divergent rebase), preserving 100% of Blind Swarm 1–6 safety fixes (`dma_ce_router_agx.cpp` 4-event ring + unload guard, `mtp_sparse24_agx.cu` bounds/alignment guards, `sfu_base2_ldc_agx.cu` overflow guards, `vision_tex_prep_vit.cu` `ScopedCudaDevice`, `vit_fp8_tc_vit.cu` scratch epoch/cap/alignment checks, `terminal/serve/agx/__init__.py` lazy loader, and `badmit.py` clamped parsers).

## Verification

- **Numerical / Kernel Equivalence:** `0-ULP` rename/alias release; `sm_86;sm_89` `cuobjdump` `0 B` new/worse register spills, `CUDA2` `compute-sanitizer memcheck` `0 errors`, and live `KL = 0.0 (15/15)` parity on `4× RTX 4090` (`sm_89`) and `2× RTX 3090` (`sm_86`).
- **CI & Hygiene:** `check_agx_hooks.py` PASS on both `origin/main` and `64056e7d7`, `check_public_boundary.py --strict` `0` violations, `settings_register.py --check` PASS, `agx_env_alias_test` PASS (including single-char bool + `STRATA_L2_EVICT_FIRST` + canonical-override cases), and `10/10` Linux Docker CI mirror PASS.

## Migration Notes

Existing `v0.2.43-agx` configurations continue to work unchanged during the 1-release compatibility window. See [NAMING-MIGRATION.md](NAMING-MIGRATION.md) and [NAMING-INVENTORY-W2W3.md](NAMING-INVENTORY-W2W3.md) for the complete rename map.
