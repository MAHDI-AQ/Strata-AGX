# Strata-AGX Changelog

All notable Strata-AGX releases are documented here. Upstream multi-vendor release notes remain under `docs/release-notes-*.md`.

## `v0.2.44-agx` (2026-12-31) — Waves 2–3 Naming Cleanup & 1-Release Dual-Read `STRATA_*` Aliases

- **Internal Renames (`0-ULP`):** Renamed `32` AGX sidecar files and internal `vulcan*` / misleading `triple_pipe` / `*_ef` / dual-arch `sm86_*` / `_sm89` symbols to silicon-accurate domain names while preserving compatibility forwarding headers and 100% of `v0.2.43-agx` safety fixes.
- **1-Release Dual-Read Aliases (`env_alias.hpp`):** Added strict canonical-first dual-read aliases with one-shot deprecation notices (including single-char `"t/T/y/Y/f/F/n/N"` bool tokens and `STRATA_L2_EVICT_FIRST` in `moe_kqp_marlin_env.hpp`), fixed inverted `_env_first` precedence in `terminal/serve/agx/badmit.py`, and updated `tools/settings_register.py` to classify `env_alias_*` wrappers accurately (`3,120` synced settings).
- **Details:** See [docs/agx/RELEASE-NOTES-v0.2.44-agx.md](docs/agx/RELEASE-NOTES-v0.2.44-agx.md), [docs/agx/NAMING-MIGRATION.md](docs/agx/NAMING-MIGRATION.md), and [docs/agx/NAMING-INVENTORY-W2W3.md](docs/agx/NAMING-INVENTORY-W2W3.md).

## `v0.2.43-agx` (2026-12-30) — Official `NVIDIA aiperf` + `evalscope` Dual-Rig Campaign, Vision SHM Ownership Fix & Transparency Release

- **Upstream Base & Runtime Additions:** Audited sidecar pinned to [`Niko1221/Strata`](https://github.com/Niko1221/Strata) `v0.2.42 @ 64056e7d7` (zero-GGML release binary, MIT; upstream `v0.2.45` shipped Dec 29, 2026), compiled with `-DSTRATA_WINDOW_MAX_T=32` (required on Ada/Ampere so `STRATA_PIPED_MTP` stays active at high concurrency). Adds async park/evict KV pipeline (`STRATA_PARK_ASYNC_PIPELINE=1`), lazy GPU LoRA delta allocation (`delta_pairs=0` across `6/6` GPUs), Ada `L2HotArena` (`120/120` shared-expert tensors, `+0 MiB` VRAM), WDDM/WSL2 async checkpoint stream-sync fix (`0` errors), greedy `T <= 0.0` sampling sanitization, and multi-worker Vision SHM write-lease ownership + `2 s` grace fix (verified with `0` HTTP 400s and `0` slot mismatches on `evalscope` `ocr_bench`: `79.0%` 0-LoRA, `81.0%` `+LoRA :0.5`). Internal `batch_mtp=1 vs 0` and all-slot `>2K` M-RoPE parity is bit-exact `KL = 0.0` (`78/78` & `72/72` on `4×4090*`; `42/42` & `36/36` on `2×3090`), with disclosed `max_kl = 4.7095` (`4×4090*`) / `1.4891` (`2×3090`) vs. clean upstream `64056e7d7` from opt-in BF16/IMMA speed flags.
- **Official `NVIDIA aiperf==0.14.0` + `evalscope[bfcl,sandbox]` Dual-Rig Receipts (`docs/results/2026-12-30/official_oss_eval_summary.json`):**
  - **`4× RTX 4090*` (`sm_89`, `24 × 262K` `--kv q4_0`, `BF16` PLE `--ple-io anon`, `tinygrad` `BAR1-P2P` + `gpu_unlock`, `0` Xids):** `aiperf` `128→512` `c=24` `2,402.1` (`R3 +LoRA`) / `2,365.4` (`R2 0L`) / `2,563.7` (`R1 bmtp=0`) vs. `1,300.9 tok/s` (`+84.6%`–`+97.1%`, ITL p95 `9.55` vs. `18.14 ms`, `pynvml` `2.385` vs. `1.670 tok/J` `+42.8%`; real-text paired `c=24` hits `72.3%` MTP accept at `2,848.8` e2e / `3,120.8` pure in `dual_rig_showcase_summary.json`); `2K→256` `c=24` `1,057.9` vs. `647.8` (`+63.3%`, TTFT `-43.7%`); `pf_131k` `82,899` (`1.58 s`) vs. `37,218` (`3.52 s`, `2.23×`, English prose + `49.99%` shared prefix: `65,536` newly evaluated + `65,536` prefix-reused; `0%`-cache uniform-vocab cold stress `51.5K` vs. `23.0K`, `2.24×`); `Poisson 2.0 req/s` `208.9` vs. `92.6 tok/s/user` (`2.25×`, ITL p95 `-53.4%`); `1080p` Vision `c=1` `368.8` vs. `827.8 ms` (`2.24×`), `c=4` `306.7` vs. `183.1 tok/s`. Silicon gates: `Chaos 110 PASS` (`92.56 s`, `0` stalls `> 2 s`, `0` bleed/canary/unclosed `<think>`); `150K` L2 Host-RAM resume `110.16 ms` (`99.98%` hit, `from SSD = 0` via `force_ram_only` TBW guard). Official `evalscope` 12-bench macro: `R3` `86.58%` (`LCB 95.0%`, `HE+ 93.3%`, `DocVQA 97.2%`, `MRCR 100%`, `OCRBench 81%`) · `R2` `85.70%` (`BFCL-v4 59.6%`, `GPQA 88.0%`) vs. `R0` `86.01%`.
  - **`2× RTX 3090` (`sm_86`, WSL2/WDDM, `285 W`/GPU, `12 × 262K` max-ctx / `--kv-resident 163840` benchmarked, `--ple-io ram`, `0` Xids):** `aiperf` `128→512` `c=12` `771.7` (`0L 766.0`) vs. `584.5 tok/s` (`+32.0%`, TTFT `-47.4%`, ITL p95 `15.53` vs. `19.49 ms` `-20.3%`); `c=4` `+42.0%`; `2K→256` `c=12` `+17.8%` (`-47.7%` TTFT); `Poisson 1.0 req/s` `139.8` vs. `83.3 tok/s/user` (`1.68×`); `pf_32k` (`0%` cache) `+31.0%` (`0%`-cache cold `64K`/`128K` `10.3K`/`11.6K` vs. `7.9K`/`8.0K`, `1.32×`/`1.44×`). Official `evalscope`: AGX `0L` `86.44%` / `+LoRA` `86.16%` (12-bench); 8 common benchmarks: Vanilla `89.72%` vs. AGX `88.97%`/`89.01%` (disclosing `vanilla_0l/bfcl_v4` `APITimeoutError` @ `1,690.5 s` and Vanilla lacking `strata-vision`).
  - **Standalone `harbor` `Terminal-Bench 2.0` (`n=30` `A..F`, `c=6`, `4×4090*`):** `20/30` (`66.67%` ITT) / `20/29` (`68.97%` scored), `95.94%` KV hit (`641` episodes). `AIME 2026` (`n=30`): `25/30` -> `26/30` -> `29/30` (`p = 0.125`).
- **Showcase, Community Profiles & Transparency Docs:**
  - Refreshed all `17` Option-B Silicon Monograph showcase PNGs (`8` dual-theme plates `fig1..fig6`, `fig8`, `fig10` + `1280×640` social preview) and `docs/assets/showcase_manifest.json` from official `aiperf` + `evalscope` receipts.
  - Added sanitized copy-paste official `aiperf`, `evalscope[bfcl,sandbox]`, and `harbor` reproduction commands to [HARDWARE-AND-REPRODUCIBILITY.md](docs/agx/HARDWARE-AND-REPRODUCIBILITY.md), `-DSTRATA_WINDOW_MAX_T=32` build guidance to [OPERATOR-GUIDE.md](docs/agx/OPERATOR-GUIDE.md), `51` rejected levers in [NEGATIVE-RESULTS.md](docs/agx/NEGATIVE-RESULTS.md), and `< 25 KiB` static explorer (`docs/explorer/index.html`).

## `v0.2.42-agx` (2026-12-29) — Dual-Rig `sm_89` + `sm_86` Sidecar Upgrade & Portfolio Hygiene

- **Upstream Base:** Audited upgrade to [`Niko1221/Strata`](https://github.com/Niko1221/Strata) `v0.2.42` (zero-GGML release binary, MIT), tracked dynamically via `tools/agx/upstream_base.json`.
- **CUDA & Runtime Sidecar (`engine/src/agx/`):**
  - Dual-rig `Qwen4-35B-A3B` (`Q4_K_S` + RAM-locked `BF16` PLE) support across `4× RTX 4090 (sm_89)` (`24 × 262K`) and `2× RTX 3090 (sm_86)` (`12 × 262K`).
  - Opt-in W8A8/INT8 Tensor Core fused prefill epilogues, GDN `qkvz_cat2` / `ab_cat2`, QSA `qkv_cat3` & `q4_v3` prompt attention kernels, `BN128` tiled MoE, BAR1-P2P semaphore ring, canonical CUDA graph key collapse, Marlin repack runtime, and 3-tier L2/NVMe Delta V2 prefix caching.
  - Fixed `#ifdef STRATA_EXP_LAYOUTS` guard around `sh9_dev_cc_ok()` in `engine/src/kernels/cuda/iq_kernels.cu` so default non-`q4_lite` CUDA builds compile cleanly.
  - `ccache`-cacheable CUDA builds with `0` disallowed register spills.
- **Repository & CI Hygiene:** Organized Strata-AGX docs under `docs/agx/`, preserved showcase PNGs under `docs/assets/`, added `tools/agx/check_public_boundary.py` + unit tests, upgraded `.github/workflows/agx-ci.yml`, and tightened `AGENTS.md` to a self-contained `<= 80`-line contributor contract.

## `v0.2.29-agx` (2026-12-14) — Ada Lovelace (`sm_89`) Multi-GPU Release

- Added `24` verified opt-in `STRATA_QWEN4_*` Ada `sm_89` optimizations for `Qwen4-35B-A3B` (`16 × 512K`) and `Qwen3.8-Flash-Next` (`8 × 512K`).
- Verified `68/68` Compute Sanitizer runs (`0` errors), `0` disallowed `sm_89` register spills, and verified `KL = 0.0` default execution.

## `v0.2.16-agx` (2026-12-01) — Initial Public Ada Lovelace (`sm_89`) Release

- Initial public release combining upstream `Niko1221/Strata v0.2.16` with opt-in collapsed CUDA graph keys, `park_per_device_ring` (`256–512 MiB`/dev VRAM ring) KV parking, BF16 cross-stage handoff, and batched `T=2` MTP speculative decoding.
