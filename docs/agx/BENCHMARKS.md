# Strata-AGX Benchmark & Qualification Reference (`v0.2.43-agx` `Q4_K_S`)

Paired serving, tail-latency, energy, consumer GPU scaling, and 12-benchmark quality evaluations for **`Strata-AGX v0.2.43-agx`** on **Ada Lovelace (`4× RTX 4090*`, `96 GiB`)** and **Ampere (`2× RTX 3090`, `48 GiB`)** using **`ukisai/Swift-Qwen4-35B-A3B` `Q4_K_S`** + RAM-locked **`BF16` PLE**.

> **Archival 3-Bit (`2026-12-21` / `2026-12-22`) & `Qwen3.8` Note:** Earlier `v0.2.37` `3-bit` (`IQ3_XXS` / `Q3_K_XXS`) and `Qwen3.8-Flash-Next` (`125B`) studies are separated in [archive/ARCHIVAL-3BIT-STUDY-2026-12.md](archive/ARCHIVAL-3BIT-STUDY-2026-12.md) to prevent cross-era metric mixing.

---

## 0. Official OSS Tooling, Stack Provenance & Physics Disclosures

- **Official Benchmark Stack:**
  - **Serving & Power:** **`NVIDIA aiperf==0.14.0`** (`--endpoint-type chat --streaming --extra-inputs ignore_eos:true --random-seed 42`, with `--gpu-telemetry pynvml` on `4×4090*`).
  - **Quality, Coding, Tools, Vision & Long-Context:** **`evalscope[bfcl,sandbox]`** (`temperature=0.0, seed=42`, `filters.remove_until="</think>"`, Docker execution sandbox enabled on `humaneval_plus`).
  - **Docker Agent Trajectories:** **`harbor`** (`Terminal-Bench 2.0`, `n=30` alphabetical `A..F`).
  - **Source JSON:** [`docs/results/2026-12-30/official_oss_eval_summary.json`](../results/2026-12-30/official_oss_eval_summary.json) (SHA-256 verified in [`SHA256SUMS`](../results/2026-12-30/SHA256SUMS); `0` Xids across all runs).
- **Exact 5-Row Stack Provenance:** **`ukisai/Swift-Qwen4-35B-A3B`** (`Q4_K_S` via **IST-DASLab GSQ-RCO**, `47b07532...`, Apache-2.0) + RAM-locked **`Qwen4-35B-A3B-ngram-BF16.gguf`** (`7acac59c...`, `--ple-io anon` on `4×4090`, `ram` on `2×3090`) + **`mmproj-Qwen4-35B-A3B-BF16.gguf`** (`93d26db1...`). Daily production (`R3`) loads unmodified **`jamesarslan/Qwen4-35B-A3B-Pi-Agent-LoRA` v5.0** (`c1c600c2...`, scale `0.5`, `+0 MiB` VRAM via static merge; omit `--lora` to opt out to `R2`). `*2×–4× RTX 4090` uses `tinygrad` `BAR1-P2P` + `gpu_unlock`. Full details: [ATTRIBUTION.md](ATTRIBUTION.md) & [HARDWARE-AND-REPRODUCIBILITY.md](HARDWARE-AND-REPRODUCIBILITY.md).
- **Prefill & MTP Physics Disclosures:**
  1. **`aiperf` `pf_131k` (`82,899` vs. `37,218 tok/s`, `2.23×`) vs. uniform-vocab `0%`-cache stress:** `aiperf` draws synthetic prompts from an English prose corpus (higher MoE expert locality than uniform-vocab random-token stress) and reuses `--random-seed 42` prefixes sequentially across `pf_8k -> pf_32k -> pf_64k -> pf_131k` (`4×4090*` `cache_read_pct`: `0.0%`, `24.98%`, `49.98%`, `49.99%`, identical across `R0..R3`; `2×3090`: `0.0%` @ `8K`/`32K`, `41.00%` AGX vs. `24.99%` Vanilla @ `64K`). Under strict `0%`-cache uniform-vocab cold stress (`dual_rig_showcase_summary.json`), both engines scale `~1.6×` slower (`49.2K`–`51.5K` vs. `22.3K`–`23.0K`) with the exact same `~2.24×` speedup ratio.
  2. **`aiperf` `c=24` `bmtp=0` vs. `bmtp=1`:** On synthetic random-text `aiperf` prompts (`ignore_eos:true`), `R1` (`bmtp=0`: `2,563.7 tok/s`) edges `R2`/`R3` (`bmtp=1`: `2,365.4`/`2,402.1 tok/s`) at `c=24`, whereas `bmtp=1` gains `+56.7%` over `bmtp=0` at `c=4` (`+79.4%` over Vanilla), reduces `c=24` power `-13.5%` (`+10.7%` `tok/J` -> `2.385 tok/J`), and reaches **`72.3%`** MTP draft acceptance (`2,848.8` e2e / `3,120.8` pure `tok/s` in `dual_rig_showcase_summary.json`) on real-text multi-agent workloads.
- **KL Scope & L3 NVMe Disclosures:** Internal `batch_mtp=1 vs 0` and all-slot `>2K` M-RoPE parity is bit-exact **`KL = 0.0`** (`78/78` & `72/72` on `4×4090*`; `42/42` & `36/36` on `2×3090`). Against clean upstream `v0.2.42` (`64056e7d7`), 0-LoRA AGX records `57/78` (`max_kl = 4.7095`) on `4×4090*` and `38/42` (`max_kl = 1.4891`) on `2×3090` from opt-in BF16/IMMA speed flags. In the `150K` KV resume gate (`110.16 ms`, `99.98%` hit), 100% of restored tokens came from **L2 Host-RAM** (`from SSD = 0`; L3 NVMe `O_DIRECT` spill was blocked by `global_tbw_governor(): force_ram_only`).

---

## 1. 4-Row Factorized Ablation (`4× RTX 4090*`, Official `NVIDIA aiperf` + `evalscope`)

Source: [`official_oss_eval_summary.json`](../results/2026-12-30/official_oss_eval_summary.json) (`--batch 24 --batch-groups 4 --ple-io anon --kv q4_0`, `-DSTRATA_WINDOW_MAX_T=32`, `STRATA_Q8_PACKED=0`).

| Arm (`4× RTX 4090*`, `Q4_K_S`) | `aiperf` `pf_64k` / `pf_131k` (`tok/s` · TTFT) | `aiperf` `128→512` `c=4` / `c=8` (`tok/s`) | `aiperf` `128→512` `c=24` (`tok/s` · ITL p95 · `pynvml tok/J`) | `evalscope` 12-Bench Macro · `BFCL-v4` · `LCB` · `HE+` |
| --- | ---: | ---: | ---: | ---: |
| **R0. Upstream `v0.2.42`** (0-LoRA, `64056e7d7`) | `32,671` (`2.01 s`) / `37,218` (`3.52 s`) | `463.6` / `754.0` | `1,300.9` · `18.14 ms` · `1.670` (`763 W`) | `86.01%` · `55.32%` · `87.50%` · `90.24%` |
| **R1. Strata-AGX** (0-LoRA, `bmtp=0`) | `71,288` (`0.92 s`) / `80,447` (`1.63 s`) | `530.8` / `994.4` | **`2,563.7`** (`+97.1%`) · `8.87 ms` · `2.155` (`1,110 W`) | *eq. R2* (`KL = 0.0` `78/78` vs. R2) |
| **R2. Strata-AGX** (0-LoRA, `bmtp=1`) | **`73,015`** (`0.90 s`) / **`82,899`** (`1.58 s`) | **`831.9`** / **`1,337.1`** | `2,365.4` (`+81.8%`) · `9.72 ms` · `2.336` (`975 W`) | `85.70%` · **`59.57%`** · `82.50%` · `90.24%` |
| **R3. Strata-AGX Prod** (`+LoRA :0.5`, `bmtp=1`) | `71,356` (`0.92 s`) / `82,130` (`1.60 s`) | `830.2` / `1,271.2` | `2,402.1` (`+84.6%`) · **`9.55 ms`** · **`2.385`** (`961 W`) | **`86.58%`** · `55.32%` · **`95.00%`** · **`93.29%`** |

---

## 2. `4× RTX 4090*` (`96 GiB`, Ada `sm_89`) — Official `NVIDIA aiperf` & Silicon Gates

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/fig1_ada_serving_scaling_dark.png">
  <img src="../assets/fig1_ada_serving_scaling_light.png" alt="4x RTX 4090 Official NVIDIA aiperf Multi-User Decode Scaling">
</picture>

| Workload (`NVIDIA aiperf==0.14.0`, `4× RTX 4090*`) | R0 Upstream `v0.2.42` | R1 AGX `0L bmtp=0` | R2 AGX `0L bmtp=1` | R3 AGX `+LoRA :0.5` | R3 vs. R0 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `pf_8k` (`0%` cache · TTFT p50) | `9,052` (`946 ms`) | `19,337` (`481 ms`) | **`19,388`** (`479 ms`) | `18,594` (`509 ms`) | `2.05×` (`R2 2.14×`) |
| `pf_32k` (`25%` shared · TTFT p50) | `22,132` (`1,483 ms`) | `46,170` (`710 ms`) | `46,782` (`701 ms`) | **`47,140`** (`695 ms`) | **`2.13×`** |
| `pf_64k` (`50%` shared · TTFT p50) | `32,671` (`2,008 ms`) | `71,288` (`920 ms`) | **`73,015`** (`898 ms`) | `71,356` (`919 ms`) | `2.18×` (`R2 2.23×`) |
| `pf_131k` (`50%` shared · TTFT p50) | `37,218` (`3,523 ms`) | `80,447` (`1,629 ms`) | **`82,899`** (`1,581 ms`) | `82,130` (`1,596 ms`) | `2.21×` (`R2 2.23×`) |
| `dec_128_512` `c=1` (`tok/s` · `tok/s/u`) | `319.4` (`340.4`) | `304.9` (`317.9`) | **`326.6`** (`341.7`) | `282.9` (`295.1`) | `-11.4%` (`R2 +2.3%`) |
| `dec_128_512` `c=4` (`tok/s` · ITL p50) | `463.6` (`8.25 ms`) | `530.8` (`7.33 ms`) | **`831.9`** (`4.25 ms`) | `830.2` (`4.22 ms`) | **`+79.1%`** (`-48.8%` ITL) |
| `dec_128_512` `c=8` (`tok/s` · ITL p50) | `754.0` (`10.15 ms`) | `994.4` (`7.72 ms`) | **`1,337.1`** (`5.47 ms`) | `1,271.2` (`5.52 ms`) | **`+68.6%`** (`R2 +77.3%`) |
| `dec_128_512` `c=16` (`tok/s` · `tok/J`) | `1,112.6` (`1.417`) | `1,754.5` (`1.577`) | `1,752.1` (`1.905`) | **`1,802.5`** (`1.974`) | **`+62.0%`** (`+39.3% tok/J`) |
| `dec_128_512` `c=24` (`tok/s` · ITL p95 · `tok/J`) | `1,300.9` (`18.14 ms` · `1.670`) | **`2,563.7`** (`8.87 ms` · `2.155`) | `2,365.4` (`9.72 ms` · `2.336`) | `2,402.1` (`9.55 ms` · **`2.385`**) | **`+84.6%`** (`+42.8% tok/J`) |
| `dec_2k256` `c=1` (`tok/s` · TTFT p50) | `212.9` (`260 ms`) | **`249.0`** (`174 ms`) | `237.9` (`176 ms`) | `238.7` (`176 ms`) | `+12.1%` (`-32.4%` TTFT) |
| `dec_2k256` `c=4 / c=8` (`tok/s`) | `337.4` / `465.7` | `485.6` / `696.7` | `537.4` / `731.7` | **`564.3`** / **`776.1`** | **`+67.2%`** / **`+66.7%`** |
| `dec_2k256` `c=16` (`tok/s` · TTFT p50) | `572.8` (`2,091 ms`) | **`1,024.2`** (`1,180 ms`) | `973.1` (`1,317 ms`) | `954.6` (**`699 ms`**) | `+66.7%` (**`-66.6%` TTFT**) |
| `dec_2k256` `c=24` (`tok/s` · TTFT p50 · `tok/J`) | `647.8` (`2,257 ms` · `1.076`) | **`1,172.7`** (`1,552 ms` · `1.306`) | `1,043.9` (`1,262 ms` · `1.314`) | `1,057.9` (`1,270 ms` · **`1.352`**) | **`+63.3%`** (`+25.6% tok/J`) |
| `poisson_05rps` (`tok/s/u` · ITL p95) | `262.8` (`5.37 ms`) | `278.2` (`8.09 ms`) | **`296.8`** (**`3.94 ms`**) | `289.8` (`3.97 ms`) | `+10.3%` (`-26.1%` ITL) |
| `poisson_10rps` (`tok/s/u` · ITL p95) | `171.0` (`8.95 ms`) | `184.7` (`8.41 ms`) | `255.8` (**`5.06 ms`**) | **`258.6`** (`5.45 ms`) | **`+51.2%`** (`-39.1%` ITL) |
| `poisson_20rps` (`tok/s/u` · ITL p95 · `tok/J`) | `92.6` (`13.95 ms` · `0.630`) | `140.0` (`10.45 ms` · `0.581`) | **`210.5`** (**`6.36 ms`** · `0.781`) | `208.9` (`6.50 ms` · **`0.791`**) | **`2.25×`**/u (`-53.4%` ITL) |
| `vis_1080p` `c=1` (`TTFT p50` · `tok/s`) | `827.8 ms` (`102.1`) | `371.6 ms` (**`162.1`**) | **`368.8 ms`** (`156.0`) | `375.6 ms` (`160.1`) | **`2.20×`** TTFT (`+56.8%` tok/s) |
| `vis_1080p` `c=4` (`TTFT p50` · `tok/s` · ITL p95) | `1,202.4 ms` (`183.1` · `13.59 ms`) | `1,111.2 ms` (`236.5` · `9.16 ms`) | **`748.9 ms`** (**`306.7`** · **`4.92 ms`**) | `963.3 ms` (`278.8` · `5.43 ms`) | **`+52.2%`** tok/s (`-60.1%` ITL) |

- **Strict `0%`-cache cold prefill & real-text silicon gates (`dual_rig_showcase_summary.json` & final silicon gate):** `64K` cold `49,199`–`49,910` vs. `21,674`–`22,330 tok/s` (`2.20×`–`2.30×`); `131K` cold `51,513` (`53,249` peak) vs. `23,023 tok/s` (`2.24×`); real-text `c=24` `2,848.8` e2e / `3,120.8` pure (`72.3%` DAR, `dual_rig_showcase_summary.json`); `Chaos 110 PASS` (`110/110` in `92.56 s`, `0` stalls `>2 s`, `max_gap = 858.4 ms`, `0` bleed/canary/unclosed `<think>`); `150K` **L2 Host-RAM** restore **`110.16 ms`** (`99.98%` hit, `28.38×` vs. `3,126 ms` cold; `from SSD = 0` due to `force_ram_only` TBW governor).
- **Disclosed `aiperf` TTFT regressions (`official_oss_eval_summary.json`):** `4×4090*` `dec_128_512_c24` TTFT p50 rises `230.43 -> 345.80 ms` (`R2`) / `412.17 ms` (`R3`, `R1 413.30 ms`) while `c=24` throughput rises `+81.8%`–`+97.1%` and ITL p95 drops `-46.4%`–`-51.1%`. On `2×3090`, `poisson_05rps` TTFT p50 rises `305.84 -> 671.70 ms` (`0L`) / `764.67 ms` (`+LoRA`), `poisson_10rps` TTFT p50 rises `316.91 -> 862.62 ms` (`0L`) / `715.79 ms` (`+LoRA`), and `vis_1080p_c4` `+LoRA` TTFT p50 rises `2,962.78 -> 6,070.35 ms` (`114.54 -> 74.50 tok/s`, `-35.0%` vs. `0L`).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/fig2_multi_agent_stability_and_latency_dark.png">
  <img src="../assets/fig2_multi_agent_stability_and_latency_light.png" alt="Multi-Agent Stability, 150K L2 Host-RAM Resume, and Agentic TTFT">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/fig5_reasoning_failure_tax_and_energy_dark.png">
  <img src="../assets/fig5_reasoning_failure_tax_and_energy_light.png" alt="Live pynvml and NVML Energy Efficiency across 4x4090 and 2x3090">
</picture>

---

## 3. Official `evalscope[bfcl,sandbox]` 12-Benchmark Suite (Dual-Rig)

All evaluations ran **official `evalscope[bfcl,sandbox]`** (`temperature=0.0, seed=42`, `remove_until="</think>"`, Docker sandbox on `humaneval_plus`). Multi-worker Vision SHM write-lease ownership fix resolved concurrent `ocr_bench` slot contention (`0` HTTP 400s, `0` slot mismatches). Full analysis & `bfcl_v4` 6-subset breakdown: [QUALITY-LIFT.md](QUALITY-LIFT.md).

| Official `evalscope` Benchmark (`n`) | Metric | `4090` R0 Vanilla | `4090` R2 AGX `0L` | `4090` R3 AGX `+LoRA` | `3090` Vanilla `0L` | `3090` AGX `0L` | `3090` AGX `+LoRA` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `aime25` (`30`) | accuracy | `80.00%` | `80.00%` | `73.33%` | **`83.33%`** | `80.00%` | `73.33%` |
| `gpqa_diamond` (`50`) | accuracy | `84.00%` | **`88.00%`** | `86.00%` | `88.00%` | `88.00%` | **`92.00%`** |
| `math_500` (`60`) | accuracy | `98.33%` | `98.33%` | `98.33%` | `98.33%` | `98.33%` | `98.33%` |
| `mmlu_pro` (`98`) | accuracy | `84.69%` | `83.67%` | `83.67%` | **`85.71%`** | `82.65%` | `84.69%` |
| `ifeval` (`99` / `160` inst) | prompt strict | `85.86%` | `83.84%` | `85.86%` | `77.78%` | **`83.84%`** | `79.80%` |
| `humaneval_plus` (`164`, Docker) | accuracy | `90.24%` | `90.24%` | **`93.29%`** | `92.07%` | `91.46%` | `91.46%` |
| `live_code_bench` (`40`) | accuracy | `87.50%` | `82.50%` | **`95.00%`** | `92.50%` | `87.50%` | `92.50%` |
| `bfcl_v4` (`141`, 6 subsets) | accuracy | `55.32%` | **`59.57%`** | `55.32%` | *TIMEOUT (1,691s)†* | **`55.32%`** | `54.61%` |
| `ocr_bench` (`100`) | accuracy | `81.00%` | `79.00%` | `81.00%` | *N/A (no ViT)†* | `81.00%` | `80.00%` |
| `docvqa` (`50`) | ANLS | `97.21%` | `97.21%` | `97.16%` | *N/A (no ViT)†* | `97.21%` | `97.21%` |
| `real_world_qa` (`50`) | accuracy | `88.00%` | `86.00%` | **`90.00%`** | *N/A (no ViT)†* | **`92.00%`** | `90.00%` |
| `openai_mrcr` (`16`, `32K–131K`) | mrcr_score | `100.00%` | `100.00%` | `99.99%` | `100.00%` | `100.00%` | `100.00%` |
| **12-Benchmark Macro** | mean | `86.01%` | `85.70%` | **`86.58%`** | *8/12 only†* | **`86.44%`** | `86.16%` |
| **8-Common Macro** (excl. BFCL+ViT) | mean | `88.83%` | `88.32%` | **`89.43%`** | **`89.72%`** | `88.97%` | `89.01%` |

<sub>†Disclosed `2×3090` Vanilla gaps: `vanilla_0l/bfcl_v4` terminated with `APITimeoutError` after `1,690.5 s` (`rc=1`; AGX arms finished in `401.9 s` / `377.9 s`), and Vanilla `2×3090` did not ship `strata-vision`.</sub>

---

## 4. `2× RTX 3090` (`48 GiB`, Ampere `sm_86`, WSL2/WDDM, `285 W`/GPU)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/fig3_ampere_workstation_dark.png">
  <img src="../assets/fig3_ampere_workstation_light.png" alt="2x RTX 3090 Official aiperf and evalscope Ampere Workstation Benchmarks">
</picture>

| Workload (`2× RTX 3090`, `Q4_K_S` + `BF16` PLE) | Vanilla `0L` | AGX `0L` (`bmtp=1`) | AGX `+LoRA :0.5` | AGX `+LoRA` vs. Vanilla |
| --- | ---: | ---: | ---: | ---: |
| `aiperf` `pf_8k` / `pf_32k` (`0%` cache · TTFT p50) | `4,537` (`1.89 s`) / `6,232` (`5.27 s`) | `5,231` (`1.76 s`) / **`8,164`** (`4.02 s`) | **`5,466`** (`1.65 s`) / `8,124` (`4.04 s`) | `+20.5%` / **`+30.4%`** |
| `aiperf` `pf_64k` (`41%` AGX / `25%` Van cache†) | `9,612` (`7.05 s`) | `13,776` (`4.76 s`) | `13,949` (`4.70 s`) | *cold 0% 64K/128K: `1.32×`/`1.44×`* |
| `aiperf` `128→512` `c=1` / `c=4` (`tok/s`) | `212.4` / `359.6` | `186.1` / `476.7` | `192.5` / **`510.4`** | `-9.4%` / **`+42.0%`** |
| `aiperf` `128→512` `c=8` / `c=12` (`tok/s` · ITL p95) | `531.9` / `584.5` (`19.49 ms`) | **`684.1`** / `766.0` (**`14.89 ms`**) | `657.0` / **`771.7`** (`15.53 ms`) | **`+23.5%`** / **`+32.0%`** (`-20.3%` ITL) |
| `aiperf` `2K→256` `c=12` (`tok/s` · TTFT p50) | `317.3` (`3,243 ms`) | **`376.8`** (`1,976 ms`) | `373.8` (**`1,697 ms`**) | **`+17.8%`** (**`-47.7%` TTFT**) |
| `aiperf` `poisson_10rps` (`tok/s/u` · ITL p50) | `83.3` (`13.14 ms`) | `137.9` (**`7.30 ms`**) | **`139.8`** (`7.40 ms`) | **`1.68×`**/u (`-43.7%` ITL) |
| `aiperf` `vis_1080p` `c=1` / `c=4` (TTFT p50) | *N/A (no ViT)†* | **`847 ms`** / **`2,963 ms`** | `1,155 ms` / `6,070 ms` | *AGX-only (`strata-vision`)* |

Full dual-3090 WDDM, cold `0%`-cache prefill (`10.3K`/`11.6K`), and NVML energy details live in [AMPERE-DUAL-3090.md](AMPERE-DUAL-3090.md).

---

## 5. Consumer GPU Scaling (`1×3090`–`4×4090*`) & `Terminal-Bench 2.0` (`harbor`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/fig10_community_gpu_scaling_dark.png">
  <img src="../assets/fig10_community_gpu_scaling_light.png" alt="Consumer GPU Scaling 1x to 4x RTX 3090 and RTX 4090 in Uniform HTTP Wall tok/s">
</picture>

| Hardware Tier (`Q4_K_S` + `BF16` PLE, `0%`-cache ladders) | `64K` Cold Prefill (AGX / Upst.) | Solo `c=1` (AGX / Upst.) | Fleet Decode (AGX / Upst.) | Live NVML `tok/J` |
| --- | ---: | ---: | ---: | ---: |
| `1× RTX 3090` (`24 GiB`, `285 W`, 0-LoRA) | `6,634` / `5,323` (`1.25×`) | `236.0` / `213.6` (`+10.5%`) | `c=2`: `249.1` / `211.7` (`+17.7%`) | `1.282` (`c=2`) |
| `2× RTX 3090` (`48 GiB`, `285 W`/GPU, `+LoRA :0.5`) | `10,341` / `7,858` (`1.32×`) | `231.6` / `234.0` (`-1.0%`) | `c=12` sust: `925.3` / `664.6` (`1.39×`; `aiperf 772`) | `2.180` (`c=12` burst) |
| `1× RTX 4090` (`24 GiB`, no ViT, 0-LoRA) | `10,124` / `8,629` (`1.17×`) | `292.3` / `236.7` (`+23.5%`) | `c=2`: `383.0` / `298.1` (`+28.5%`) | *omitted‡* |
| `2× RTX 4090*` (`48 GiB`, no ViT, 0-LoRA) | `27,300` / `14,695` (`1.86×`) | `322.1` / `311.8` (`+3.3%`) | `c=12`: `1,485.1` / `878.5` (`+69.0%`) | *omitted‡* |
| `3× RTX 4090*` (`72 GiB`, no ViT, 0-LoRA) | `36,472` / `17,896` (`2.04×`) | `367.6` / `295.3` (`+24.5%`) | `c=18`: `2,228.7` / `874.0` (`+155.0%`) | *omitted‡* |
| `4× RTX 4090*` (`96 GiB`, w/ ViT, `+LoRA :0.5`) | `49,199` / `22,330` (`2.20×`) | `371.2` / `376.6` (`-1.4%`) | `c=24`: `2,848.8` / `1,764.3` (`+61.5%`; `aiperf 2,402`) | `2.385` (`aiperf` `pynvml`) |

<sub>`*` Patched `BAR1-P2P` + `gpu_unlock`. ‡Short `16–30 s` `1×–3× 4090` sweeps hit NVML average-power refresh lag (`tok/J` omitted). Source: [`community_scaling_summary.json`](../results/2026-12-30/community_scaling_summary.json).</sub>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/fig6_terminal_bench_trajectories_dark.png">
  <img src="../assets/fig6_terminal_bench_trajectories_light.png" alt="Terminal-Bench 2.0 Docker Agent Trajectories and Prefix Cache Hit Rate">
</picture>

- **`harbor` `Terminal-Bench 2.0` (`n=30` alphabetical `A..F`, `c=6`, `4,501 s` cap, unpaired):** **`20/30` (`66.67%` ITT)** / **`20/29` (`68.97%` scored-only**, excluding unscored `caffe-cifar-10` after `2,400 s` timeout), **`641`** episodes, **`95.94%`** KV hit (`20.70M` input tokens), `8` timeouts.
- **`AIME 2026` (`n=30`, unpaired):** `1×` `25/30` (`83.3%`) · `maj@3` `26/30` (`86.7%`) · 3-peer teamwork `29/30` (`96.7%`, `4.73×` output tokens, McNemar `p = 0.125`, not significant at `α = 0.05`).

---

## 6. Receipt Index (`SHA256SUMS` Verified)

- **Primary Official OSS Receipt:** [`docs/results/2026-12-30/official_oss_eval_summary.json`](../results/2026-12-30/official_oss_eval_summary.json) (`NVIDIA aiperf==0.14.0` + `evalscope[bfcl,sandbox]` dual-rig + silicon gates + sanitized repro commands).
- **Companion Sealed Receipts (`SHA256SUMS`):** [`dual_rig_showcase_summary.json`](../results/2026-12-30/dual_rig_showcase_summary.json), [`ablation_nolora_mtp_summary.json`](../results/2026-12-30/ablation_nolora_mtp_summary.json), [`community_scaling_summary.json`](../results/2026-12-30/community_scaling_summary.json), [`terminal_bench_summary.json`](../results/2026-12-30/terminal_bench_summary.json), [`aime26_teamwork_summary.json`](../results/2026-12-30/aime26_teamwork_summary.json), [`agentic_ttft_scenarios.json`](../results/2026-12-30/agentic_ttft_scenarios.json), [`inspect10_paired_summary.json`](../results/2026-12-30/inspect10_paired_summary.json), [`showcase_campaign_receipt.json`](../results/2026-12-30/showcase_campaign_receipt.json).
