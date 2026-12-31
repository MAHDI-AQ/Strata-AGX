# Strata-AGX `v0.2.42-agx` Release Notes

**Release Date:** `2026-12-31` · **Upstream Pin:** [`Niko1221/Strata`](https://github.com/Niko1221/Strata) `v0.2.42 @ 64056e7d7` *(1-to-1 upstream version alignment; zero-GGML release binary, MIT; upstream latest `v0.2.47` as of Dec 30, 2026)* · **Targets:** Ada (`sm_89` / RTX 4090) & Ampere (`sm_86` / RTX 3090).

`v0.2.42-agx` consolidates the full dual-rig **`Q4_K_S` + RAM-locked `BF16` PLE** serving stack, official **`NVIDIA aiperf` + `evalscope` + `harbor`** evaluation campaign, Vision SHM & WDDM safety fixes, and **Waves 2-3 `0-ULP` naming cleanup** with **1-release dual-read `STRATA_*` aliases** - aligned 1-to-1 with upstream `Niko1221/Strata v0.2.42 @ 64056e7d7`.

## Key Highlights

- **Paired `Q4_K_S` + `BF16` PLE Dual-Rig Serving:** Ships `ukisai/Swift-Qwen4-35B-A3B` `Q4_K_S` + RAM-locked `Qwen4-35B-A3B-ngram-BF16.gguf` (`-DSTRATA_WINDOW_MAX_T=32`) on `4×4090*` (`24 × 262K`) and `2×3090` (`12 × 262K`).
- **Async KV Pipeline & Zero-VRAM Optimizations:** Decoupled `STRATA_PARK_ASYNC_PIPELINE=1`, lazy GPU LoRA delta allocation (`delta_pairs=0` across `6/6` GPUs), and Ada `L2HotArena` (`120/120` shared-expert tensors, `+0 MiB` VRAM).
- **WDDM & Vision SHM Race Fixes:** Fixed WSL2/WDDM async checkpoint stream-sync (`0` errors on `2×3090`), greedy `T <= 0.0` sampling sanitization, and multi-worker Vision SHM write-lease ownership + `2 s` grace window (`0` HTTP 400s / slot mismatches on `ocr_bench`: `79.0%` 0-LoRA, `81.0%` `+LoRA :0.5`).
- **Lossless Internal Batching & Clean Silicon:** `0 B` disallowed `ptxas` register spills across all 3 archives, `0` Xids, and bit-exact internal `KL = 0.000000` (`78/78` & `72/72` on `4×4090*`; `42/42` & `36/36` on `2×3090`).
- **Official OSS Verification:** All serving, energy, and 12-suite quality numbers come from `NVIDIA aiperf 0.14.0`, `evalscope[bfcl,sandbox]`, and `harbor` (`docs/results/2026-12-30/official_oss_eval_summary.json`).
- **Waves 2-3 `0-ULP` Naming Cleanup & Dual-Read Aliases:** Renamed `32` AGX sidecar files and internal symbols to silicon-accurate names, added canonical-first dual-read aliases in `env_alias.hpp` (`3,120` synced settings), and preserved 100% of Blind Swarm 1-6 safety fixes with zero behavioral changes (`KL = 0.0`, `15/15` on both rigs).
- **`17` Option-B Showcase PNGs & Live Pages Gallery:** Refreshed `8` dual-theme Silicon Monograph plates (`fig1..fig6`, `fig8`, `fig10`) + `1280×640` social preview in `docs/assets/` (`17/17 all_verified=true`) plus the live full-screen Pages gallery.

---

## 1. Numerical Parity & BF16 Tensor-Core Physics

- **Lossless internal batching (`KL = 0.000000`):** `batch_mtp=1 vs 0` and all-slot `>2K` M-RoPE vs. `c=1` are bit-identical (`78/78` & `72/72` on `4×4090*`, `42/42` & `36/36` on `2×3090`, `6/6` greedy32 on both rigs).
- **Cross-engine BF16/IMMA FMA re-association vs. `64056e7d7`:** `mean KL = 0.60` / `p50 = 0.31` on `4×4090*` (`57/78` top-1, `max 4.7095`) and `mean KL = 0.31` on `2×3090` (`38/42` top-1, `max 1.4891`); the `4.71` max outlier comes from 1 single `3,865`-token bimodal boundary (`T4096_ops_s11`) tipping `</think>` (`91.0%`) vs. `"6"` (`92.3%`), flipping the *exact opposite* way on sibling `T4096_ops_s14`. Greedy math differs only in whitespace (`"37*43"` vs. `"37 * 43"`).
- **`AIME 2025` attribution (`R2` vs. `R3`):** Pure 0-LoRA engine **`R2`** ties **`R0`** Vanilla at `24/30` (`80.00%`, `0.00 pp`, McNemar `p = 1.0`) and leads `BFCL-v4` (`59.57%`). Optional third-party `Pi-Agent-LoRA v5.0` (`:0.5`, `R3`) lifts `LiveCodeBench` to `95.00%` (`+12.50 pp` vs. `R2`) and `HumanEval+` to `93.29%` (`+3.05 pp`) for `86.58%` macro while trading `-2/30` olympiad math items (`22/30 = 73.33%`, exact same `idx=6, 11` on both rigs) - omit `--lora` for pure math or `BFCL-v4`.

---

## 2. 4-Row Factorized Ablation (`4× RTX 4090*`)

Stack: `ukisai/Swift-Qwen4-35B-A3B` (`Q4_K_S`, `47b07532...`, Apache-2.0) + `Qwen4-35B-A3B-ngram-BF16.gguf` (`7acac59c...`, `--ple-io anon` / `ram`) + `mmproj-Qwen4-35B-A3B-BF16.gguf` (`93d26db1...`). Optional `R3` adds `jamesarslan/Qwen4-35B-A3B-Pi-Agent-LoRA` v5.0 (`c1c600c2...`, `:0.5`, `+0 MiB` VRAM).

### 2A. Serving Throughput, Tail Latency & Energy (`NVIDIA aiperf 0.14.0`)

<table>
  <thead>
    <tr>
      <th rowspan="2" align="left">Arm (<code>4×4090*</code>)</th>
      <th colspan="2" align="center">131K Prefill<sup>†</sup></th>
      <th align="right">c=4</th>
      <th colspan="4" align="center">128→512 Fleet (<code>c=24</code>)</th>
    </tr>
    <tr>
      <th align="right">tok/s</th>
      <th align="right">TTFT (s)</th>
      <th align="right">tok/s</th>
      <th align="right">tok/s</th>
      <th align="right">vs. R0</th>
      <th align="right">ITL p95 (ms)</th>
      <th align="right">tok/J</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><b>R0. Upstream <code>v0.2.42</code></b></td>
      <td align="right">37,218</td>
      <td align="right">3.52</td>
      <td align="right">463.6</td>
      <td align="right">1,300.9</td>
      <td align="right"> - </td>
      <td align="right">18.14</td>
      <td align="right">1.670</td>
    </tr>
    <tr>
      <td><b>R1. Strata-AGX</b> (<code>0L, bmtp=0</code>)</td>
      <td align="right">80,447</td>
      <td align="right">1.63</td>
      <td align="right">530.8</td>
      <td align="right"><b>2,563.7</b></td>
      <td align="right"><b>+97.1%</b></td>
      <td align="right"><b>8.87</b></td>
      <td align="right">2.155</td>
    </tr>
    <tr>
      <td><b>R2. Strata-AGX</b> (<code>0L, bmtp=1</code>)</td>
      <td align="right"><b>82,899</b></td>
      <td align="right"><b>1.58</b></td>
      <td align="right"><b>831.9</b></td>
      <td align="right">2,365.4</td>
      <td align="right">+81.8%</td>
      <td align="right">9.72</td>
      <td align="right">2.336</td>
    </tr>
    <tr>
      <td><b>R3. Strata-AGX Prod</b> (<code>+LoRA :0.5</code>)</td>
      <td align="right">82,130</td>
      <td align="right">1.60</td>
      <td align="right">830.2</td>
      <td align="right">2,402.1</td>
      <td align="right">+84.6%</td>
      <td align="right">9.55</td>
      <td align="right"><b>2.385</b></td>
    </tr>
  </tbody>
</table>

<sub><sup>†</sup><code>aiperf pf_131k</code> uses English prose with <code>49.99%</code> sequential prefix reuse across all 4 arms (<code>65,536</code> new + <code>65,536</code> cached). Strict <code>0%</code>-cache uniform-vocab cold stress scales <code>~1.6×</code> slower (<code>51.5K</code> vs. <code>23.0K</code>, <b><code>2.24×</code></b> speedup).</sub>

### 2B. Factorized Quality (`evalscope[bfcl,sandbox]`, `T=0.0, seed=42`)

| Arm (`4×4090*`) | 12-Bench Macro (%) | `HumanEval+` (%) | `LiveCodeBench` (%) | `BFCL-v4` (%) | `AIME 2025` (%) | `GPQA-D` (%) | `OCRBench` (%) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **R0. Upstream `v0.2.42`** | `86.01` | `90.24` | `87.50` | `55.32` | **`80.00`** | `84.00` | **`81.00`** |
| **R1. Strata-AGX** (`0L, bmtp=0`) | *eq. R2* | - | - | - | - | - | - |
| **R2. Strata-AGX** (`0L, bmtp=1`) | `85.70` | `90.24` | `82.50` | **`59.57`** | **`80.00`** | **`88.00`** | `79.00` |
| **R3. Strata-AGX Prod** (`+LoRA :0.5`) | **`86.58`** | **`93.29`** | **`95.00`** | `55.32` | `73.33` | `86.00` | **`81.00`** |

---

## 3. Dual-Rig Serving & Silicon Gate Summary

### 3A. Paired `NVIDIA aiperf` Workloads (`4×4090*` & `2×3090`)

| Rig | Workload | Unit | Vanilla | AGX `0L` | AGX `+LoRA` | AGX Gain |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `4×4090*` | `128→512 c=24` | tok/s | `1,300.9` | `2,365.4` | **`2,402.1`** | **`+84.6%`** |
| `4×4090*` | `2K→256 c=24` | tok/s | `647.8` | `1,043.9` | **`1,057.9`** | **`+63.3%`** |
| `4×4090*` | `Poisson 2.0 req/s` | tok/s/u | `92.6` | **`210.5`** | `208.9` | **`2.25×`** |
| `4×4090*` | `1080p Vision c=1` | TTFT ms | `827.8` | **`368.8`** | `375.6` | **`2.20×`** |
| `4×4090*` | `1080p Vision c=4` | tok/s | `183.1` | **`306.7`** | `278.8` | **`+52.2%`** |
| `2×3090` | `pf_32k` (`0%` cache) | tok/s | `6,232` | **`8,164`** | `8,124` | **`+31.0%`** |
| `2×3090` | `128→512 c=4` | tok/s | `359.6` | `476.7` | **`510.4`** | **`+42.0%`** |
| `2×3090` | `128→512 c=12` | tok/s | `584.5` | `766.0` | **`771.7`** | **`+32.0%`** |
| `2×3090` | `2K→256 c=12` | tok/s | `317.3` | **`376.8`** | `373.8` | **`+17.8%`** |
| `2×3090` | `Poisson 1.0 req/s` | tok/s/u | `83.3` | `137.9` | **`139.8`** | **`1.68×`** |
| `2×3090` | `1080p Vision c=1` | TTFT ms |  - <sup>†</sup> | **`847.1`** | `1,154.5` | AGX-only<sup>†</sup> |

<sub><sup>†</sup><code>2×3090</code> ran <code>12 × 262K</code> max-ctx (<code>--kv-resident 163840</code>, <code>--layer-split 21</code>, <code>--vram-reserve-mib 900/900</code>, <code>285 W</code>/GPU). Vanilla <code>2×3090</code> lacked <code>strata-vision</code> and timed out on <code>bfcl_v4</code> (<code>APITimeoutError</code> @ <code>1,690.5 s</code>; 8 common: Van <code>89.72%</code> vs. AGX <code>88.97%</code>/<code>89.01%</code>, 12-bench macro: AGX <code>0L 86.44%</code> / <code>+LoRA 86.16%</code>).</sub>

### 3B. Silicon & Standalone Agentic Gates (`4×4090*`)

| Gate | Outcome | Detail |
| --- | --- | --- |
| **`Chaos 110`** | **`PASS (110/110)`** | `92.56 s`, `0` stalls `> 2 s`, `max_gap = 858.4 ms`, `0` bleed/canary/unclosed `<think>` |
| **`150K` L2 Host-RAM** | **`110.16 ms`** | `99.98%` hit, `28.38×` vs. `3,126 ms` cold; `from SSD = 0` (`force_ram_only` TBW guard) |
| **Real-text `c=24`** | **`2,848.8 tok/s`** e2e | `3,120.8` pure `tok/s`, `72.3%` MTP draft acceptance (`dual_rig_showcase_summary.json`) |
| **`harbor` `Terminal-Bench 2.0`** | **`20/30` (`66.67%` ITT)** | `20/29` (`68.97%` scored), `95.94%` KV hit (`641` episodes, `n=30 A..F`, `c=6`) |
| **`AIME 2026`** | **`29/30` (`96.7%`)** | `1× 25/30` → `maj@3 26/30` → 3-peer teamwork `29/30` (`p = 0.125`) |

---

## 4. Waves 2-3 Naming Cleanup & 1-Release Dual-Read `STRATA_*` Aliases

Included in `v0.2.42-agx` with **zero behavioral or mathematical changes (`0-ULP`)** and **1-release backward compatibility** for legacy flag names.

| Area | Change | Compatibility |
| --- | --- | --- |
| **Sidecar Files & Symbols** | Renamed `32` AGX sidecar files and internal symbols (`vulcan*`, `triple_pipe` → `2stage_ovlp`, `L2::evict_first` misnomers on `cp.async.cg`, single-arch suffixes on dual-arch helpers) to silicon-accurate names | Forwarding headers preserved (`sm86_l2_evict.cuh`, `sm86_l2_policy.hpp`, `ad102_l2_persist.hpp`, `nvme_delta_v2.hpp`, `prefill_s28_agx.hpp`) |
| **Dual-Read Env Aliases (`env_alias.hpp`)** | Added canonical-first dual-read aliases honoring explicit `"0"`/`"false"`/`"off"` and single-char `"t/T/y/Y/f/F/n/N"` bool tokens; dual-read `STRATA_L2_EVICT_FIRST` in `moe_kqp_marlin_env.hpp` | Legacy names remain active for 1 release; emits one-shot `[strata-agx] deprecated env: <OLD> -> use <NEW>` notice |
| **Python Serving Precedence** | Fixed inverted `_env_first` precedence in `terminal/serve/agx/badmit.py` so canonical `STRATA_*` overrides legacy `STRATA_QWEN4_*`; added one-shot warnings in `badmit.py` and `vision_tex_dma.py` | Existing `STRATA_QWEN4_*` configs continue to load |
| **Settings Register Scanner** | Updated `tools/settings_register.py` to recognize `env_alias_*` wrappers around `env_var("STRATA_...")` so canonical flags record exact `flag`/`int`/`float` types | `3,120` synced settings in `terminal/data/settings-register.json` & `docs/SETTINGS.md` |
| **Safety Preservation** | Retained all Blind Swarm 1-6 bounds, alignment, device-guard, and ring fixes intact (`dma_ce_router_agx.cpp`, `mtp_sparse24_agx.cu`, `sfu_base2_ldc_agx.cu`, `vision_tex_prep_vit.cu`, `vit_fp8_tc_vit.cu`, `terminal/serve/agx/__init__.py`, `badmit.py`) | Zero divergent rebase |

- **Dual-Rig Alias Verification:** `0-ULP` rename/alias cleanup; live `KL = 0.0 (15/15)` parity on `4× RTX 4090` (`sm_89`) and `2× RTX 3090` (`sm_86`), `sm_86;sm_89` `cuobjdump` `0 B` new/worse register spills, `CUDA2` `compute-sanitizer memcheck` `0` errors, `agx_env_alias_test` PASS, and `10/10` Linux Docker CI mirror PASS.
- **Migration Notes:** Existing configs work unchanged during the 1-release compatibility window. See [NAMING-MIGRATION.md](NAMING-MIGRATION.md) and [NAMING-INVENTORY-W2W3.md](NAMING-INVENTORY-W2W3.md) for the complete rename map.

---

## 5. Build Requirement, Showcase Assets & Verification

1. **Mandatory `-DSTRATA_WINDOW_MAX_T=32`:** Always pass `-DSTRATA_WINDOW_MAX_T=32` on Ada/Ampere CUDA builds; upstream `auto` defaults non-Blackwell CUDA to `8` rows and disables `STRATA_PIPED_MTP` at high concurrency.
2. **Multi-Worker Vision SHM Fix:** Tightened SHM write-lease ownership with a `2 s` grace window, eliminating concurrent `ocr_bench` HTTP 400 and slot-mismatch errors (`0` errors on `R2` & `R3`).
3. **`17` Option-B Showcase PNGs:** Refreshed `8` dual-theme plates (`fig1..fig6`, `fig8`, `fig10`) + `1280×640` social preview in `docs/assets/` (`17/17 all_verified=true`).
4. **Sanitized Repro Commands:** Official `NVIDIA aiperf`, `evalscope[bfcl,sandbox]`, and `harbor` recipes live in [HARDWARE-AND-REPRODUCIBILITY.md](HARDWARE-AND-REPRODUCIBILITY.md).

```bash
python3 tools/check_cuda_spills.py build-q4lite/libstrata_kernels.a build-q4lite/libstrata_core.a build-q4lite/libstrata_engine.a
python3 tools/agx/check_agx_hooks.py && python3 tools/agx_wizard.py --check-rendered
python3 tools/agx/check_results_consistency.py --check-sha
python3 tools/agx/check_public_boundary.py --mode repo --strict
```
