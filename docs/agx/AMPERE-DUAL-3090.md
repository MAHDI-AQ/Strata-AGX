# Strata-AGX on Dual NVIDIA RTX 3090 (`48 GiB`, Ampere `sm_86`)

Dedicated guide and official **`NVIDIA aiperf==0.14.0` + `evalscope[bfcl,sandbox]`** benchmark reference for serving `ukisai/Swift-Qwen4-35B-A3B` (`Q4_K_S` + RAM-locked `BF16` PLE) on consumer `2× RTX 3090` (`sm_86`, `48 GiB` total VRAM) under Windows + WSL2 (`WDDM`) with desktop display headroom on GPU 0 and strict `285 W`/GPU PSU caps.

> **Archival 3-Bit Study Moved:** Earlier `2026-12-21` / `2026-12-22` `3-bit` (`IQ3_XXS` / `Q3_K_XXS`, `300 W`/GPU) tables are archived cleanly in [archive/ARCHIVAL-3BIT-STUDY-2026-12.md](archive/ARCHIVAL-3BIT-STUDY-2026-12.md).

---

## 1. Hardware, Power & Topology (`v0.2.43-agx` `Q4_K_S`)

| Component | Production Configuration (`2× RTX 3090`) |
| --- | --- |
| **GPUs & Power Cap** | `2× NVIDIA RTX 3090` (`24 GiB` GDDR6X each, `48 GiB` total, Ampere `sm_86`, `6 MiB` L2/GPU, stock `10,001 MHz` P2 memory clocks), **`285 W`/GPU undervolted V/F curve** (`570 W` combined on a `1000 W` PSU) |
| **OS & Host RAM** | Windows + WSL2 (`WDDM`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`), `>= 64 GiB` host RAM min (`96 GiB+` recommended for RAM-locked `BF16` PLE with `2 MiB` THP) |
| **Stack Provenance** | `ukisai/Swift-Qwen4-35B-A3B` (`Q4_K_S`, `47b07532...`) + RAM-locked `Qwen4-35B-A3B-ngram-BF16.gguf` (`7acac59c...`, `--ple-io ram`) + `mmproj-Qwen4-35B-A3B-BF16.gguf` (`93d26db1...`) |
| **Topology & Optional LoRA** | Starter config `configs/qwen4-35b-a3b-q4ks-2x3090.json`: `--layer-split 20 --split-device 1`, `--vram-reserve-mib 2500 --vram-reserve-later-mib 250`, `--max-context 262144 --kv-resident 262144` (`12 × 262K`). **Benchmarked `2026-12-30` prod runs** (`agx_2x3090_daily_prod.json`): `--layer-split 21`, `--vram-reserve-mib 900 --vram-reserve-later-mib 900`, `--max-context 262144 --kv-resident 163840` (`160K` resident KV); optional `jamesarslan/Qwen4-35B-A3B-Pi-Agent-LoRA` v5.0 (`c1c600c2...`, `:0.5`, `+0 MiB` static merge; omit `--lora` for 0-LoRA) |

**Ampere (`sm_86`) Kernel Profile:** Enables `STRATA_RTX30_Q4=1`, `STRATA_RTX30_Q4_PF_DENSE_MODE=i8`, `STRATA_SELECT_F16=1`, `STRATA_MOE_W64_TC=10`, `STRATA_SM86_W64_EXACT_4CTA=2` (paired with `STRATA_MOE_W64_TRIPLE_PIPE=1`), `STRATA_VHEAD_BITPLANE=1` (`+277.6 MiB` VRAM, exact Q6_K bit-plane LM head on `2×3090` `Q4_K_S`; keep `0` on `1×3090` / tight-VRAM `IQ3_XXS` display profiles), `STRATA_BATCH_FIXED_GRAPH=1`, `STRATA_BGEN_INPLACE_STREAMED=1`, `STRATA_PF_ASYNC_CKPT=2` (with WSL2/WDDM stream-sync fix), and `-DSTRATA_WINDOW_MAX_T=32`. Disables `STRATA_Q8_PACKED=0`, `STRATA_L2_HOT_ARENA=0`, `STRATA_PF_DM16=0`, `STRATA_DEC_HANDOFF_BF16=0` in `configs/qwen4-35b-a3b-q4ks-2x3090.json` (uses `STRATA_DEC_HANDOFF_FP32_FUSED=1`; historical `IQ3_XXS` presets in `configs/agx-profiles.json` keep `STRATA_DEC_HANDOFF_BF16=1`), `STRATA_GROUP_DIST_MTP=0` (`=1` in archived `agx_2x3090_daily_prod.json`), and `STRATA_MOE_DEC_MLP_V2=0`.

---

## 2. Official `NVIDIA aiperf==0.14.0` Serving Benchmarks (`2× RTX 3090`)

Source: [`docs/results/2026-12-30/official_oss_eval_summary.json`](../results/2026-12-30/official_oss_eval_summary.json) (`--streaming`, `ignore_eos:true`, `seed=42`) & [`dual_rig_showcase_summary.json`](../results/2026-12-30/dual_rig_showcase_summary.json) (`0%`-cache cold prefill + live NVML `tok/J`).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../assets/fig3_ampere_workstation_dark.png">
  <img src="../assets/fig3_ampere_workstation_light.png" alt="2x RTX 3090 Official aiperf and evalscope Ampere Workstation Benchmarks">
</picture>

| Workload (`2× RTX 3090`, `Q4_K_S` + `BF16` PLE) | Vanilla `v0.2.42` (`0L`) | AGX `0L` (`bmtp=1`) | AGX `+LoRA :0.5` | `+LoRA` vs. Vanilla |
| --- | ---: | ---: | ---: | ---: |
| `aiperf` `pf_8k` (`0%` cache · TTFT p50) | `4,537` (`1,890 ms`) | `5,231` (`1,755 ms`) | **`5,466`** (`1,646 ms`) | **`+20.5%`** |
| `aiperf` `pf_32k` (`0%` cache · TTFT p50) | `6,232` (`5,268 ms`) | **`8,164`** (`4,016 ms`) | `8,124` (`4,035 ms`) | **`+30.4%`** (`0L +31.0%`) |
| `aiperf` `pf_64k` (`41%` AGX / `25%` Van cache†) | `9,612` (`7,049 ms`) | `13,776` (`4,759 ms`) | `13,949` (`4,699 ms`) | *see 0% cold below†* |
| Cold `0%`-cache `64K` / `128K` (NVML `tok/J`) | `7,858` (`17.88`) / `8,005` (`16.84`) | — | **`10,341`** (`23.55`) / **`11,551`** (`24.01`) | **`1.32×`** / **`1.44×`** (`+42.6% tok/J`) |
| `aiperf` `128→512` `c=1` (`tok/s` · `tok/s/u`) | **`212.4`** (`246.0`) | `186.1` (`212.2`) | `192.5` (`219.5`) | `-9.4%` (`1×3090 0L +10.5%`) |
| `aiperf` `128→512` `c=4` (`tok/s` · ITL p95) | `359.6` (`10.40 ms`) | `476.7` (`7.83 ms`) | **`510.4`** (**`7.39 ms`**) | **`+42.0%`** (`-28.9%` ITL) |
| `aiperf` `128→512` `c=8` (`tok/s` · ITL p95) | `531.9` (`14.31 ms`) | **`684.1`** (**`11.69 ms`**) | `657.0` (`11.80 ms`) | **`+23.5%`** (`0L +28.6%`) |
| `aiperf` `128→512` `c=12` (`tok/s` · TTFT · ITL p95) | `584.5` (`1,325 ms` · `19.49 ms`) | `766.0` (**`680 ms`** · **`14.89 ms`**) | **`771.7`** (`697 ms` · `15.53 ms`) | **`+32.0%`** (`-47.4%` TTFT · **`-20.3%` ITL**) |
| `aiperf` `2K→256` `c=4` / `c=8` (`tok/s`) | `229.0` / `290.4` | `282.1` / `335.5` | **`284.7`** / **`336.7`** | `+24.3%` / `+15.9%` |
| `aiperf` `2K→256` `c=12` (`tok/s` · TTFT p50) | `317.3` (`3,243 ms`) | **`376.8`** (`1,976 ms`) | `373.8` (**`1,697 ms`**) | **`+17.8%`** (**`-47.7%` TTFT**) |
| `aiperf` `poisson_05rps` (`tok/s/u` · ITL p50) | `126.7` (`8.97 ms`) | `178.0` (`5.32 ms`) | **`178.0`** (**`5.21 ms`**) | **`1.40×`**/u (`-41.9%` ITL) |
| `aiperf` `poisson_10rps` (`tok/s/u` · ITL p50) | `83.3` (`13.14 ms`) | `137.9` (**`7.30 ms`**) | **`139.8`** (`7.40 ms`) | **`1.68×`**/u (`-43.7%` ITL) |
| `aiperf` `vis_1080p` `c=1` / `c=4` (TTFT p50) | *N/A (no `strata-vision`)†* | **`847 ms`** / **`2,963 ms`** | `1,155 ms` / `6,070 ms` | *AGX-only (`strata-vision`)* |

<sub>†Disclosures: `aiperf pf_64k` reused sequential prefixes unevenly (`41.0%` AGX vs. `25.0%` Vanilla), so rely on `aiperf pf_32k` (`0%` cache, `+31.0%`) and the `0%`-cache `64K`/`128K` ladder (`1.32×`/`1.44×`) for strict cold prefill. **Disclosed TTFT & vision regressions:** `poisson_05rps` TTFT p50 rose `305.8 -> 671.7 ms` (`0L`) / `764.7 ms` (`+LoRA`), `poisson_10rps` TTFT p50 rose `316.9 -> 862.6 ms` (`0L`) / `715.8 ms` (`+LoRA`), and `vis_1080p_c4` `+LoRA` TTFT p50 rose `2,962.8 -> 6,070.4 ms` (`114.5 -> 74.5 tok/s`, `-35.0%` vs. `0L`). Note archived `agx_2x3090_daily_prod.json` carried upstream fault-injection `STRATA_TEST_PAGEABLE=1` (removed from `configs/qwen4-35b-a3b-q4ks-2x3090.json`). Live NVML burst/sustained `c=12` efficiency: `2.180` vs. `1.263 tok/J` (`+72.6%`) and `1.926` vs. `1.449 tok/J` (`+32.9%`); `0` Xids, max core `44.0 °C`, `VRAM Tj: N/A` under WSL2 (monitor via Windows NVAPI).</sub>

---

## 3. Official `evalscope[bfcl,sandbox]` & KL Parity (`2× RTX 3090`)

- **KL Parity (`2×3090`):** Internal `batch_mtp=1 vs 0` (`42/42`, `6/6` greedy32) and all-slot `>2K` M-RoPE (`36/36` across `12` slots) are bit-exact **`KL = 0.0`**. Against clean upstream `v0.2.42` (`64056e7d7`), 0-LoRA AGX records `38/42` top-1 (`max_kl = 1.4891`, `mean_kl = 0.3134`, `4/6` greedy32).

| Official `evalscope` Benchmark (`n`) | Vanilla `0L` | AGX `0L` (`bmtp=1`) | AGX `+LoRA :0.5` |
| --- | ---: | ---: | ---: |
| `aime25` (`30`) / `math_500` (`60`) | **`83.33%`** / `98.33%` | `80.00%` / `98.33%` | `73.33%` / `98.33%` |
| `gpqa_diamond` (`50`) / `mmlu_pro` (`98`) | `88.00%` / **`85.71%`** | `88.00%` / `82.65%` | **`92.00%`** / `84.69%` |
| `ifeval` (`99` strict) / `openai_mrcr` (`16`) | `77.78%` / `100.00%` | **`83.84%`** / `100.00%` | `79.80%` / `100.00%` |
| `humaneval_plus` (`164`, Docker) / `live_code_bench` (`40`) | **`92.07%`** / `92.50%` | `91.46%` / `87.50%` | `91.46%` / `92.50%` |
| `bfcl_v4` (`141`, real multi-turn + AST) | *TIMEOUT (`1,690.5 s`)†* | **`55.32%`** (`401.9 s`) | `54.61%` (`377.9 s`) |
| `ocr_bench` (`100`) / `docvqa` (`50`) / `real_world_qa` (`50`) | *N/A (no `strata-vision`)†* | `81.00%` / `97.21%` / **`92.00%`** | `80.00%` / `97.21%` / `90.00%` |
| **8-Common Macro** / **12-Bench Macro** | **`89.72%`** / *N/A* | `88.97%` / **`86.44%`** | `89.01%` / `86.16%` |

---

## 4. Build & Launch on `2× RTX 3090`

```sh
# Build sm_86 engine with q4_lite geometry and REQUIRED -DSTRATA_WINDOW_MAX_T=32
cmake -S engine -B build-q4lite-sm86 -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="86" \
  -DCMAKE_CXX_COMPILER=g++-13 -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_SPLIT=ON \
  -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_OWN_CPU_QUANT=ON -DSTRATA_Q6K_EXPERTS=ON \
  -DSTRATA_GEOMETRY=q4_lite -DSTRATA_WINDOW_MAX_T=32
cmake --build build-q4lite-sm86 -j

# Prepare pack-trunk40 (and optional strata-vision) per docs/agx/OPERATOR-GUIDE.md, then launch:
CUDA_DEVICE_ORDER=PCI_BUS_ID python3 terminal/serve/server.py \
  --engine strata --port 8080 --config configs/qwen4-35b-a3b-q4ks-2x3090.json
```
