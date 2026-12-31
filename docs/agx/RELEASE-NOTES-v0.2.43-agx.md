# Strata-AGX `v0.2.43-agx` Release Notes

**Release Date:** `2026-12-30` · **Upstream Pin:** [`Niko1221/Strata`](https://github.com/Niko1221/Strata) `v0.2.42 @ 64056e7d7` (zero-GGML release binary, MIT; upstream `v0.2.45` shipped Dec 29, 2026) · **Targets:** NVIDIA Ada (`sm_89` / RTX 4090) and Ampere (`sm_86` / RTX 3090).

`v0.2.43-agx` ships paired daily-production **`ukisai/Swift-Qwen4-35B-A3B` `Q4_K_S`** + RAM-locked **`BF16` PLE** (`-DSTRATA_WINDOW_MAX_T=32`) with decoupled async park/evict KV pipeline (`STRATA_PARK_ASYNC_PIPELINE=1`), lazy GPU LoRA allocation (`delta_pairs=0` across `6/6` GPUs), Ada `L2HotArena` (`120/120` shared-expert tensors, `+0 MiB` VRAM), the WSL2/WDDM async checkpoint fix (`0` errors on `2×3090`), and a multi-worker Vision SHM write-lease & slot-ownership fix (`2 s` grace window; `0` HTTP 400s and `0` slot mismatches on `ocr_bench`, scoring `79.0%` 0-LoRA and `81.0%` `+LoRA :0.5`). Zero disallowed register spills across all 3 archives, `0` Xids, internal/`batch_mtp` & all-slot `>2K` M-RoPE **`KL = 0.0`** (`78/78` & `72/72` on `4×4090*`; `42/42` & `36/36` on `2×3090`), and disclosed `max_kl = 4.7095` (`4×4090*`) / `1.4891` (`2×3090`) vs. clean upstream `64056e7d7` from opt-in BF16/IMMA speed flags.

---

## 1. Canonical Provenance & 4-Row Official Ablation (`4× RTX 4090*`)

All benchmarks run **`ukisai/Swift-Qwen4-35B-A3B`** (`Q4_K_S` via **IST-DASLab GSQ-RCO**, `47b07532...`, Apache-2.0) + **`Qwen4-35B-A3B-ngram-BF16.gguf`** (`7acac59c...`, `--ple-io anon` on `4×4090`, `ram` on `2×3090`) + **`mmproj-Qwen4-35B-A3B-BF16.gguf`** (`93d26db1...`). Daily prod (`R3`) loads unmodified **`jamesarslan/Qwen4-35B-A3B-Pi-Agent-LoRA` v5.0** (`c1c600c2...`) at `:0.5` (`+0 MiB` VRAM; omit `--lora` to opt out to `R2`). Serving metrics use **official `NVIDIA aiperf==0.14.0`** (`--streaming`, `--gpu-telemetry pynvml`, `seed=42`); quality metrics use **official `evalscope[bfcl,sandbox]`** (`T=0.0, seed=42`, `</think>` stripped). Source: [`official_oss_eval_summary.json`](../results/2026-12-30/official_oss_eval_summary.json).

| Arm (`4× RTX 4090*`, `Q4_K_S`) | `aiperf` `pf_131k` (`tok/s` · TTFT) | `aiperf` `128→512` `c=4` (`tok/s`) | `aiperf` `128→512` `c=24` (`tok/s` · ITL p95 · `tok/J`) | `evalscope` 12-Bench Macro · `BFCL-v4` · `LCB` · `HE+` |
| --- | ---: | ---: | ---: | ---: |
| **R0. Upstream `v0.2.42`** (`64056e7d7`) | `37,218` · `3.52 s` | `463.6` | `1,300.9` · `18.14 ms` · `1.670` | `86.01%` · `55.32%` · `87.50%` · `90.24%` |
| **R1. Strata-AGX** (`0L, bmtp=0`) | `80,447` (`2.16×`) · `1.63 s` | `530.8` | **`2,563.7`** (`+97.1%`) · `8.87 ms` · `2.155` | *eq. R2* (`KL = 0.0` `78/78` vs. R2) |
| **R2. Strata-AGX** (`0L, bmtp=1`) | **`82,899`** (`2.23×`) · **`1.58 s`** | **`831.9`** | `2,365.4` (`+81.8%`) · `9.72 ms` · `2.336` | `85.70%` · **`59.57%`** · `82.50%` · `90.24%` |
| **R3. Strata-AGX Prod** (`+LoRA :0.5`) | `82,130` (`2.21×`) · `1.60 s` | `830.2` | `2,402.1` (`+84.6%`) · **`9.55 ms`** · **`2.385`** | **`86.58%`** · `55.32%` · **`95.00%`** · **`93.29%`** |

---

## 2. Dual-Rig Official Headlines (`NVIDIA aiperf` + `evalscope` + Silicon Gates)

- **`4× RTX 4090*` (`96 GiB`, `sm_89`, `24 × 262K`, `tinygrad` `BAR1-P2P` + `gpu_unlock`):**
  - `aiperf` `128→512` `c=24`: **`2,402.1`** (`R1 2,563.7`) vs. `1,300.9 tok/s` (`+84.6%` / `+97.1%`), ITL p95 **`9.55`** vs. `18.14 ms` (`-47.4%`), `pynvml` **`2.385`** vs. `1.670 tok/J` (**`+42.8%`**). Real-text multi-agent decode hits `72.3%` MTP acceptance (`2,848.8` e2e / `3,120.8` pure `tok/s`, `dual_rig_showcase_summary.json`).
  - `aiperf` `2K→256` `c=24`: **`1,057.9`** (`R1 1,172.7`) vs. `647.8 tok/s` (`+63.3%`), TTFT p50 `1,270` vs. `2,257 ms` (`-43.7%`).
  - `aiperf` `pf_131k` (`R2`): **`82,899`** (`1.58 s`) vs. `37,218 tok/s` (`3.52 s`, `2.23×`; English prose corpus + `49.99%` shared `--random-seed 42` prefix: `65,536` newly evaluated + `65,536` prefix-reused; `0%`-cache uniform-vocab cold stress scales `~1.6×` slower at `51.5K` vs. `23.0K` with the same `2.24×` speedup).
  - `aiperf` `Poisson 2.0 req/s` (`R3`): **`208.9`** vs. `92.6 tok/s/user` (**`2.25×`**), ITL p95 `6.50` vs. `13.95 ms` (`-53.4%`); `1080p` Vision `R2`: `c=1` **`368.8`** vs. `827.8 ms` (`2.24×`), `c=4` **`748.9 ms`** / **`306.7`** vs. `1,202.4 ms` / `183.1 tok/s` (`+67.5%`) · `R3`: `c=1` `375.6 ms`, `c=4` `963.3 ms`.
  - Silicon gates: `Chaos 110 PASS` (`110/110` in `92.56 s`, `0` stalls `> 2 s`, `max_gap = 858.4 ms`, `0` bleed/canary/unclosed `<think>`); `150K` **L2 Host-RAM** resume **`110.16 ms`** (`99.98%` hit, `28.38×` vs. `3,126 ms` cold; `from SSD = 0`, L3 NVMe spill blocked by `force_ram_only` TBW governor).
  - `evalscope` 12-benchmark macro: `R3` **`86.58%`** (`LCB 95.0%`, `HE+ 93.3%`, `DocVQA 97.2%`, `MRCR 100%`, `OCRBench 81%`) · `R2` `85.70%` (`BFCL-v4 59.6%`, `GPQA 88.0%`) vs. `R0` `86.01%`.
- **`2× RTX 3090` (`48 GiB`, `sm_86`, WSL2/WDDM, `285 W`/GPU, `12 × 262K` max-ctx / `--kv-resident 163840` [`160K`] benchmarked w/ `--layer-split 21`, `--vram-reserve-mib 900/900`):**
  - `aiperf` `128→512` `c=12`: **`771.7`** (`0L 766.0`) vs. `584.5 tok/s` (`+32.0%`), TTFT `-47.4%`, ITL p95 **`15.53`** vs. `19.49 ms` (`-20.3%`); `c=4` `+42.0%`; `2K→256` `c=12` `+17.8%` (`-47.7%` TTFT); `Poisson 1.0 req/s` `139.8` vs. `83.3 tok/s/user` (`1.68×`); `pf_32k` (`0%` cache) `+31.0%` (`0%`-cache `64K`/`128K` cold `10.3K`/`11.6K` vs. `7.9K`/`8.0K`, `1.32×`/`1.44×`).
  - `evalscope`: AGX `0L` **`86.44%`** / `+LoRA` `86.16%` across all 12 benchmarks (`BFCL-v4` `55.3%`/`54.6%`); 8 common benchmarks: Vanilla `89.72%` vs. AGX `88.97%`/`89.01%`. **Disclosed Vanilla gaps:** `vanilla_0l/bfcl_v4` timed out (`APITimeoutError` @ `1,690.5 s`) and Vanilla `2×3090` lacked `strata-vision`.
- **Standalone Official `harbor` `Terminal-Bench 2.0` (`4×4090*`, `n=30` `A..F`, `c=6`, unpaired):** `20/30` (`66.67%` ITT) / `20/29` (`68.97%` scored), `95.94%` KV hit across `641` episodes. `AIME 2026` (`n=30`): `25/30` -> `26/30` -> `29/30` (3-peer teamwork, `p = 0.125`).

---

## 3. Release Highlights, Build Requirement & Verification

1. **Mandatory `-DSTRATA_WINDOW_MAX_T=32` Build Flag:** Always compile Ada/Ampere CUDA builds with `-DSTRATA_WINDOW_MAX_T=32`; upstream `auto` defaults non-Blackwell CUDA to `8` rows and disables `STRATA_PIPED_MTP` at high concurrency.
2. **Multi-Worker Vision SHM Race Fix:** Tightened SHM write-lease ownership with a 2 s grace window, eliminating concurrent `ocr_bench` HTTP 400 and slot-mismatch errors (`0` errors on `R2` & `R3`).
3. **`17` Option-B Showcase PNGs:** Refreshed `8` dual-theme plates (`fig1..fig6`, `fig8`, `fig10`) + `1280×640` social preview in `docs/assets/` from `official_oss_eval_summary.json` (`17/17 all_verified=true`).
4. **Sanitized Repro Commands:** Copy-paste `NVIDIA aiperf`, `evalscope[bfcl,sandbox]`, and `harbor` commands live in [HARDWARE-AND-REPRODUCIBILITY.md](HARDWARE-AND-REPRODUCIBILITY.md).

```bash
python3 tools/check_cuda_spills.py build-q4lite/libstrata_kernels.a build-q4lite/libstrata_core.a build-q4lite/libstrata_engine.a
python3 tools/agx/check_agx_hooks.py && python3 tools/agx_wizard.py --check-rendered
python3 tools/agx/check_results_consistency.py --check-sha
python3 tools/agx/check_public_boundary.py --mode repo --strict
```
