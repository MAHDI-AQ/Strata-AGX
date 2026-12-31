# Strata-AGX `v0.2.44-agx` Release Notes

**Release Date:** `2026-12-31` · **Upstream Pin:** [`Niko1221/Strata`](https://github.com/Niko1221/Strata) `v0.2.42 @ 64056e7d7` *(fork sidecar increment on `v0.2.42`, not a rebase onto upstream `v0.2.44` — upstream latest `v0.2.47` as of Dec 30, 2026)* · **Targets:** Ada (`sm_89` / RTX 4090) & Ampere (`sm_86` / RTX 3090).

`v0.2.44-agx` delivers **Waves 2–3 naming cleanup** on top of `v0.2.43-agx` with **zero behavioral or mathematical changes (`0-ULP`)** and a **1-release dual-read backward-compatibility guarantee** for all renamed `STRATA_*` environment flags.

## Summary of Changes

| Area | Change | Compatibility |
| --- | --- | --- |
| **Sidecar Files & Symbols** | Renamed `32` AGX sidecar files and internal symbols (`vulcan*`, `triple_pipe` → `2stage_ovlp`, `L2::evict_first` misnomers on `cp.async.cg`, single-arch suffixes on dual-arch helpers) to silicon-accurate names | Forwarding headers preserved (`sm86_l2_evict.cuh`, `sm86_l2_policy.hpp`, `ad102_l2_persist.hpp`, `nvme_delta_v2.hpp`, `prefill_s28_agx.hpp`) |
| **Dual-Read Env Aliases (`env_alias.hpp`)** | Added canonical-first dual-read aliases honoring explicit `"0"`/`"false"`/`"off"` and single-char `"t/T/y/Y/f/F/n/N"` bool tokens; dual-read `STRATA_L2_EVICT_FIRST` in `moe_kqp_marlin_env.hpp` | Legacy names remain active for 1 release; emits one-shot `[strata-agx] deprecated env: <OLD> -> use <NEW>` notice |
| **Python Serving Precedence** | Fixed inverted `_env_first` precedence in `terminal/serve/agx/badmit.py` so canonical `STRATA_*` overrides legacy `STRATA_QWEN4_*`; added one-shot warnings in `badmit.py` and `vision_tex_dma.py` | Existing `STRATA_QWEN4_*` configs continue to load |
| **Settings Register Scanner** | Updated `tools/settings_register.py` to recognize `env_alias_*` wrappers around `env_var("STRATA_...")` so canonical flags record exact `flag`/`int`/`float` types | `3,120` synced settings in `terminal/data/settings-register.json` & `docs/SETTINGS.md` |
| **`v0.2.43-agx` Safety Preservation** | Cherry-picked onto `v0.2.43-agx` with no divergent rebase, keeping all Blind Swarm 1–6 fixes (`dma_ce_router_agx.cpp`, `mtp_sparse24_agx.cu`, `sfu_base2_ldc_agx.cu`, `vision_tex_prep_vit.cu`, `vit_fp8_tc_vit.cu`, `terminal/serve/agx/__init__.py`, `badmit.py`) | 100% safety parity with `v0.2.43-agx` |

## Dual-Rig Verification

- **Numerical equivalence:** `0-ULP` rename/alias release; live `KL = 0.0 (15/15)` parity on `4× RTX 4090` (`sm_89`) and `2× RTX 3090` (`sm_86`).
- **Kernel & sanitizer gates:** `sm_86;sm_89` `cuobjdump` `0 B` new/worse register spills; `CUDA2` `compute-sanitizer memcheck` `0` errors.
- **CI & hygiene:** `check_agx_hooks.py` PASS (`origin/main` & `64056e7d7`), `check_public_boundary.py --strict` `0` violations, `settings_register.py --check` PASS, `agx_env_alias_test` PASS, and `10/10` Linux Docker CI mirror PASS.

## Migration Notes

Existing `v0.2.43-agx` configurations work unchanged during the 1-release compatibility window. See [NAMING-MIGRATION.md](NAMING-MIGRATION.md) and [NAMING-INVENTORY-W2W3.md](NAMING-INVENTORY-W2W3.md) for the complete rename map.
