# Strata-AGX Changelog

All notable Strata-AGX releases are documented here. Upstream multi-vendor release notes remain under `docs/release-notes-*.md`.

> **Fork versioning:** `v0.2.43-agx` and `v0.2.44-agx` are Strata-AGX sidecar increments pinned to upstream [`Niko1221/Strata`](https://github.com/Niko1221/Strata) `v0.2.42 @ 64056e7d7` (not rebases onto upstream `v0.2.43–v0.2.47`).

## `v0.2.44-agx` (2026-12-31) — Waves 2–3 Naming Cleanup & 1-Release Dual-Read `STRATA_*` Aliases

`0-ULP` naming/alias release layered cleanly on top of `v0.2.43-agx` with zero behavioral changes and 1-release backward compatibility.

| Area | Summary | Compatibility |
| --- | --- | --- |
| **32 file & symbol renames** | Replaced codenames (`vulcan*`), `triple_pipe`, `L2::evict_first` misnomers, and misleading arch suffixes | Forwarding headers preserved |
| **`env_alias.hpp` dual-read** | Strict canonical-first lookup including `"t/T/y/Y/f/F/n/N"` bool tokens + `STRATA_L2_EVICT_FIRST` | 1-release fallback + one-shot warning |
| **Python serving precedence** | Fixed `_env_first` in `terminal/serve/agx/badmit.py`; added warnings in `badmit.py` & `vision_tex_dma.py` | Legacy `STRATA_QWEN4_*` active |
| **Settings register scanner** | `tools/settings_register.py` classifies `env_alias_*` wrappers (`3,120` synced settings) | Verified via `--check` |
| **`v0.2.43-agx` safety fixes** | All Blind Swarm 1–6 bounds, alignment, device-guard, and ring fixes retained intact | Zero divergent rebase |

- **Verification:** `0 B` new/worse `cuobjdump` register spills (`sm_86;sm_89`), `CUDA2` `compute-sanitizer memcheck` `0` errors, live `KL = 0.0 (15/15)` on both rigs, and `10/10` Linux Docker CI mirror PASS.
- **Details:** [RELEASE-NOTES-v0.2.44-agx.md](docs/agx/RELEASE-NOTES-v0.2.44-agx.md) · [NAMING-MIGRATION.md](docs/agx/NAMING-MIGRATION.md) · [NAMING-INVENTORY-W2W3.md](docs/agx/NAMING-INVENTORY-W2W3.md).

## `v0.2.43-agx` (2026-12-30) — Official `NVIDIA aiperf` + `evalscope` Campaign & Vision SHM Ownership Fix

Pinned to [`Niko1221/Strata`](https://github.com/Niko1221/Strata) `v0.2.42 @ 64056e7d7` (zero-GGML release binary, MIT; upstream latest `v0.2.47` as of Dec 30, 2026). Always compile with `-DSTRATA_WINDOW_MAX_T=32` on Ada/Ampere so `STRATA_PIPED_MTP` stays active at high concurrency.

### Runtime & Safety Additions

- **Async KV Pipeline & LoRA/L2:** Added `STRATA_PARK_ASYNC_PIPELINE=1`, lazy GPU LoRA delta allocation (`delta_pairs=0` across `6/6` GPUs), and Ada `L2HotArena` (`120/120` shared-expert tensors, `+0 MiB` VRAM).
- **Correctness Fixes:** Fixed WDDM/WSL2 async checkpoint stream-sync (`0` errors), greedy `T <= 0.0` sampling sanitization, and multi-worker Vision SHM write-lease ownership + `2 s` grace window (`0` HTTP 400s / slot mismatches on `ocr_bench`: `79.0%` 0-LoRA, `81.0%` `+LoRA :0.5`).
- **Parity Physics:** Lossless internal `batch_mtp` & all-slot `>2K` M-RoPE `KL = 0.000000` (`78/78` & `72/72` on `4×4090*`; `42/42` & `36/36` on `2×3090`). Cross-engine vs. `64056e7d7`: `mean KL = 0.60` / `p50 = 0.31`, `max_kl = 4.71` (`4×4090*`, single `</think>` boundary flip) / `mean KL = 0.31`, `max_kl = 1.49` (`2×3090`).

### Official Dual-Rig Headlines (`docs/results/2026-12-30/official_oss_eval_summary.json`)

| Rig | `aiperf` Fleet Decode | `aiperf` `2K→256` / Prefill | `aiperf` Poisson / `1080p` | `evalscope` 12-Bench Macro |
| --- | ---: | ---: | ---: | ---: |
| **`4×4090*`** (`24 × 262K`) | `c=24`: `2,402.1` (`R1 2,563.7`) vs. `1,300.9` (`+84.6%`–`+97.1%`) | `pf_131k`: `82,899` vs. `37,218` (`2.23×`) | `2.0/s`: `208.9` vs. `92.6 tok/s/u` (`2.25×`) | `R3 86.58%` · `R2 85.70%` vs. `R0 86.01%` |
| **`2×3090`** (`12 × 262K`) | `c=12`: `771.7` (`0L 766.0`) vs. `584.5` (`+32.0%`) | `pf_32k`: `+31.0%` (`0%` cache) | `1.0/s`: `139.8` vs. `83.3 tok/s/u` (`1.68×`) | `0L 86.44%` · `+LoRA 86.16%` (8-common: `89.72%` Van) |

- **Additional Verified Gates:**
  - `4×4090*` `pynvml` `c=24` efficiency: `2.385` vs. `1.670 tok/J` (`+42.8%`); real-text multi-agent `c=24`: `72.3%` MTP accept (`2,848.8` e2e / `3,120.8` pure `tok/s`).
  - `Chaos 110 PASS` (`92.56 s`, `0` stalls `> 2 s`, `0` bleed/canary/unclosed `<think>`); `150K` **L2 Host-RAM** resume `110.16 ms` (`99.98%` hit, `from SSD = 0` via `force_ram_only` TBW guard).
  - `harbor` `Terminal-Bench 2.0` (`n=30` `A..F`, `c=6`): `20/30` (`66.67%` ITT) / `20/29` (`68.97%` scored), `95.94%` KV hit (`641` episodes). `AIME 2026` (`n=30`): `25/30` → `26/30` → `29/30` (`p = 0.125`).
  - Disclosed `2×3090` Vanilla gaps: `vanilla_0l/bfcl_v4` hit `APITimeoutError` @ `1,690.5 s` and lacked `strata-vision`.
- **Showcase & Docs:** Refreshed `17` Option-B Silicon Monograph PNGs (`8` dual-theme plates + `1280×640` social preview), sanitized repro commands ([HARDWARE-AND-REPRODUCIBILITY.md](docs/agx/HARDWARE-AND-REPRODUCIBILITY.md)), `51` rejected levers ([NEGATIVE-RESULTS.md](docs/agx/NEGATIVE-RESULTS.md)), and static explorer (`docs/explorer/index.html`).
- **Details:** [RELEASE-NOTES-v0.2.43-agx.md](docs/agx/RELEASE-NOTES-v0.2.43-agx.md).

## `v0.2.42-agx` (2026-12-29) — Dual-Rig `sm_89` + `sm_86` Sidecar Upgrade & Portfolio Hygiene

- **Upstream Base:** Audited upgrade to [`Niko1221/Strata`](https://github.com/Niko1221/Strata) `v0.2.42` (zero-GGML release binary, MIT), tracked via `tools/agx/upstream_base.json`.
- **CUDA & Runtime Sidecar (`engine/src/agx/`):**
  - Dual-rig `Qwen4-35B-A3B` (`Q4_K_S` + RAM-locked `BF16` PLE) across `4× RTX 4090 (sm_89)` (`24 × 262K`) and `2× RTX 3090 (sm_86)` (`12 × 262K`).
  - Opt-in W8A8/INT8 TC prefill epilogues, GDN `qkvz_cat2`/`ab_cat2`, QSA `qkv_cat3` & `q4_v3`, `BN128` tiled MoE, BAR1-P2P semaphore ring, graph key collapse, Marlin repack, and 3-tier L2/NVMe Delta V2 prefix caching.
  - Fixed `#ifdef STRATA_EXP_LAYOUTS` guard around `sh9_dev_cc_ok()` in `engine/src/kernels/cuda/iq_kernels.cu`; `0` disallowed register spills.
- **Repository & CI Hygiene:** Added `docs/agx/` layout, `tools/agx/check_public_boundary.py` + tests, upgraded `.github/workflows/agx-ci.yml`, and tightened `AGENTS.md`.

## `v0.2.29-agx` (2026-12-14) — Ada Lovelace (`sm_89`) Multi-GPU Release

- Added `24` verified opt-in `STRATA_QWEN4_*` Ada `sm_89` optimizations for `Qwen4-35B-A3B` (`16 × 512K`) and `Qwen3.8-Flash-Next` (`8 × 512K`).
- Verified `68/68` Compute Sanitizer runs (`0` errors), `0` disallowed `sm_89` register spills, and `KL = 0.0` default execution.

## `v0.2.16-agx` (2026-12-01) — Initial Public Ada Lovelace (`sm_89`) Release

- Initial public release combining upstream `Niko1221/Strata v0.2.16` with opt-in collapsed CUDA graph keys, `park_per_device_ring` (`256–512 MiB`/dev VRAM ring) KV parking, BF16 cross-stage handoff, and batched `T=2` MTP speculative decoding.
