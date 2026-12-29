# Strata-AGX Changelog

All notable Strata-AGX releases are documented here. Upstream multi-vendor release notes remain under `docs/release-notes-*.md`.

## `v0.2.42-agx` (2026-12-29) — Dual-Rig `sm_89` + `sm_86` Sidecar Upgrade & Portfolio Hygiene

- **Upstream Base:** Audited upgrade to [`Niko1221/Strata`](https://github.com/Niko1221/Strata) `v0.2.42` (`64056e7d7`, zero-GGML, MIT), tracked dynamically via `tools/agx/upstream_base.json`.
- **CUDA & Runtime Sidecar (`engine/src/agx/`, `241` files + `120` headers):**
  - Dual-rig `Qwen4-35B-A3B` (`Q4_K_S` + RAM-locked `BF16` PLE) support across `4× RTX 4090 (sm_89)` (`24 × 262K`) and `2× RTX 3090 (sm_86)` (`12 × 262K`).
  - Opt-in W8A8/INT8 Tensor Core fused prefill epilogues, GDN `qkvz_cat2` / `ab_cat2`, QSA `qkv_cat3` & `q4_v3` decode kernels, `BN128` tiled MoE, BAR1-P2P semaphore ring, canonical CUDA graph key collapse, Marlin repack runtime, and 3-tier L2/NVMe Delta V2 prefix caching.
  - Fixed `#ifdef STRATA_EXP_LAYOUTS` guard around `sh9_dev_cc_ok()` in `engine/src/kernels/cuda/iq_kernels.cu` so default non-`q4_lite` CUDA builds compile cleanly.
  - Full `100%` `ccache`-cacheable CUDA builds (`156/156` `sm_89`, `317/317` `sm_86`, `~1s` warm incremental rebuilds) with `0` disallowed register spills.
- **Verified Dual-Rig Production Receipts (`KL = 0.0`, `VmSwap = 0`, `0` Xids):**
  - `4× RTX 4090 (sm_89)`: `46,260.8 tok/s` peak / `43,662.6 tok/s` median `131K` cold prefill (`+6.4%`), `39,667.3 tok/s` `32K` prefill (`+5.1%`), `507/507` `inspect10` (`78.00%`, `BFCL 100%`, `MRCR 87.5%`, `GPQA 85.4%`), `Chaos 110/110` (`0` tool-parse errors, `0` GPF), `15/15` needle gate.
  - `2× RTX 3090 (sm_86)`: `935.2 tok/s` sustained 12-agent decode (`+2.4%`), `234.0 tok/s` single-stream decode (`+3.9%`), `12,066.0 tok/s` `128K` prefill, `15/15` needle gate, `KL = 0.0`.
- **Repository & CI Hygiene:** Organized all Strata-AGX docs under `docs/agx/`, preserved all `25` showcase PNGs under `docs/assets/`, added `tools/agx/check_public_boundary.py` + unit tests, upgraded `.github/workflows/agx-ci.yml`, and tightened `AGENTS.md` to a self-contained `<= 80`-line contributor contract.

## `v0.2.29-agx` (2026-12-14) — Ada Lovelace (`sm_89`) Multi-GPU Release

- Added `24` verified opt-in `STRATA_QWEN4_*` Ada `sm_89` optimizations for `Qwen4-35B-A3B` (`16 × 512K`) and `Qwen3.8-Flash-Next` (`8 × 512K`).
- Verified `68/68` Compute Sanitizer runs (`0` errors), `0` disallowed `sm_89` spills, and byte-identical `KL = 0.0` default execution.

## `v0.2.16-agx` (2026-12-01) — Initial Public Ada Lovelace (`sm_89`) Release

- Initial public release combining upstream `Niko1221/Strata v0.2.16` with opt-in collapsed CUDA graph keys, zero-VRAM `DeviceDmaRing` KV parking, BF16 cross-stage handoff, and batched `T=2` MTP speculative decoding.
