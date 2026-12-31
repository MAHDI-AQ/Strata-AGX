<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="app/host/public/brand/strata-lockup-dark.svg">
    <img src="app/host/public/brand/strata-lockup-light.svg" alt="Strata-AGX" width="320">
  </picture>
</p>

<h2 align="center">Strata-AGX — Multi-GPU CUDA & Serving Sidecar for Ada (<code>sm_89</code>) & Ampere (<code>sm_86</code>)</h2>

<p align="center">
  C++/CUDA multi-GPU LLM inference sidecar pinned to <a href="https://github.com/Niko1221/Strata"><code>Niko1221/Strata</code></a> <code>v0.2.42 @ 64056e7d7</code> (release binary links zero GGML — MIT; upstream <code>v0.2.45</code> shipped Dec 29, 2026) targeting <b>NVIDIA RTX 4090 (<code>sm_89</code>)</b> and <b>RTX 3090 (<code>sm_86</code>)</b>.<br>
  <b>Zero disallowed register spills across all 3 archives · Internal/<code>batch_mtp</code> & all-slot <code>&gt;2K</code> M-RoPE <code>KL = 0.0</code> (<code>78/78</code> on <code>4×4090</code>, <code>42/42</code> on <code>2×3090</code>; <code>max_kl = 4.71 / 1.49</code> vs. upstream <code>64056e7d7</code> from opt-in BF16/IMMA flags) · <code>0</code> Xids · <code>2×–4× RTX 4090*</code> requires community <code>BAR1-P2P</code> driver patches.</b>
</p>

<p align="center">
  <a href="https://github.com/MAHDI-AQ/Strata-AGX/actions/workflows/agx-ci.yml"><img src="https://github.com/MAHDI-AQ/Strata-AGX/actions/workflows/agx-ci.yml/badge.svg?branch=main" alt="AGX Sidecar Gates"></a>
  <a href="https://github.com/MAHDI-AQ/Strata-AGX/actions/workflows/docs.yml"><img src="https://github.com/MAHDI-AQ/Strata-AGX/actions/workflows/docs.yml/badge.svg?branch=main" alt="Docs CI"></a>
  <a href="https://github.com/MAHDI-AQ/Strata-AGX/releases"><img src="https://img.shields.io/badge/release-v0.2.43--agx-0ab887" alt="Release v0.2.43-agx"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT License"></a>
  <img src="https://img.shields.io/badge/CUDA-sm__89%20%7C%20sm__86-76B900?logo=nvidia&logoColor=white" alt="CUDA sm_89 and sm_86">
</p>

<p align="center">
  <a href="#factorized-ablation"><b>Factorized Ablation</b></a> ·
  <a href="#dual-rig-results"><b>Dual-Rig Headlines</b></a> ·
  <a href="#consumer-gpu-scaling"><b>1×–4× Scaling</b></a> ·
  <a href="#architecture"><b>Architecture</b></a> ·
  <a href="#quickstart"><b>Quickstart & Repro</b></a> ·
  <a href="docs/explorer/index.html"><b>Static Explorer</b></a> ·
  <a href="docs/agx/README.md"><b>AGX Docs</b></a>
</p>

---

<a id="factorized-ablation"></a>

## 1. 4-Row Factorized Ablation (`4× RTX 4090*`, Official `NVIDIA aiperf` + `evalscope`)

Every `v0.2.43-agx` benchmark serves **`ukisai/Swift-Qwen4-35B-A3B`** (`Q4_K_S` via **IST-DASLab GSQ-RCO**, SHA-256 `47b07532...`, Apache-2.0) + RAM-locked **`Qwen4-35B-A3B-ngram-BF16.gguf`** (`7acac59c...`, `--ple-io anon` on `4×4090`, `ram` on `2×3090`) + **`mmproj-Qwen4-35B-A3B-BF16.gguf`** (`93d26db1...`). Daily production (`R3`) loads unmodified **`jamesarslan/Qwen4-35B-A3B-Pi-Agent-LoRA` v5.0** (`c1c600c2...`, scale `0.5`, `+0 MiB` VRAM via static merge; omit `--lora` to opt out cleanly to `R2`). Multi-GPU `2×–4× RTX 4090*` uses `tinygrad` `BAR1-P2P` + `gpu_unlock`. Full 5-row provenance: [docs/agx/ATTRIBUTION.md](docs/agx/ATTRIBUTION.md).

All serving throughput and power metrics below come directly from **official `NVIDIA aiperf==0.14.0`** (`--streaming`, `--gpu-telemetry pynvml`, `ignore_eos:true`, `seed=42`) and all 12 quality, coding, tool-calling, vision, and long-context metrics come from **official `evalscope[bfcl,sandbox]`** (`temperature=0.0, seed=42`, `</think>` stripped, Docker sandbox for `humaneval_plus`) against a separate clean upstream `v0.2.42 @ 64056e7d7` checkout binary (`docs/results/2026-12-30/official_oss_eval_summary.json`):

| Arm (`4× RTX 4090*`, `Q4_K_S` + `BF16` PLE, `24 × 262K`) | `aiperf` `pf_131k` (`tok/s` · TTFT) | `aiperf` `128→512` `c=4` (`tok/s` · ITL p50) | `aiperf` `128→512` `c=24` (`tok/s` · ITL p95 · `pynvml tok/J`) | `evalscope` 12-Bench Macro · `BFCL-v4` · `LCB` · `HE+` |
| --- | ---: | ---: | ---: | ---: |
| **R0. Upstream `v0.2.42`** (0-LoRA, `64056e7d7`) | `37,218` · `3.52 s` | `463.6` · `8.25 ms` | `1,300.9` · `18.14 ms` · `1.670` (`763 W`) | `86.01%` · `55.32%` · `87.50%` · `90.24%` |
| **R1. Strata-AGX** (0-LoRA, `batch_mtp=0`) | `80,447` (`2.16×`) · `1.63 s` | `530.8` · `7.33 ms` | **`2,563.7`** (`+97.1%`) · `8.87 ms` · `2.155` (`1,110 W`) | *eq. R2* (`KL = 0.0` `78/78` & `6/6` greedy32 vs. R2) |
| **R2. Strata-AGX** (0-LoRA, `batch_mtp=1`) | **`82,899`** (`2.23×`) · **`1.58 s`** | **`831.9`** (`+79.4%`) · `4.25 ms` | **`2,365.4`** (`+81.8%`) · `9.72 ms` · `2.336` (`975 W`) | `85.70%` · **`59.57%`** · `82.50%` · `90.24%` |
| **R3. Strata-AGX Prod** (`+LoRA :0.5`, `batch_mtp=1`) | `82,130` (`2.21×`) · `1.60 s` | `830.2` (`+79.1%`) · **`4.22 ms`** | **`2,402.1`** (`+84.6%`) · **`9.55 ms`** · **`2.385`** (`961 W`) | **`86.58%`** · `55.32%` · **`95.00%`** · **`93.29%`** |

- **Prefill physics transparency (`aiperf pf_131k` vs. uniform-vocab cold stress):** `aiperf` draws synthetic prompts from an English prose corpus (higher MoE expert locality than uniform-vocab random-token stress) and sequentially reuses `--random-seed 42` prefixes across rungs (`cache_read_pct: 49.99%` on `pf_131k` and `49.98%` on `pf_64k`, i.e., `65,536` newly evaluated + `65,536` prefix-reused tokens on `pf_131k`, identical across all 4 arms in `official_oss_eval_summary.json`). Under strict `0%`-cache uniform-vocab cold stress, both engines scale `~1.6×` slower (`51.5K` vs. `23.0K tok/s`) with the exact same **`2.24×`** speedup ratio.
- **Decode & MTP physics transparency:** Pure CUDA/runtime kernels (`R1` vs. `R0`) deliver **`+97.1%`** `aiperf` `c=24` throughput. On synthetic random-text `aiperf` prompts (`ignore_eos:true`), `bmtp=0` (`R1`: `2,563.7 tok/s`) edges `bmtp=1` (`R2`/`R3`: `2,365.4`/`2,402.1 tok/s`) at `c=24`, while `bmtp=1` delivers **`+56.7%`** over `bmtp=0` at `c=4` (`+79.4%` over Vanilla), cuts `c=24` GPU power `-13.5%` (`+10.7%` `tok/J` -> **`2.385 tok/J`**, `+42.8%` vs. Vanilla), and hits **`72.3%`** MTP draft acceptance (**`2,848.8` e2e / `3,120.8` pure `tok/s`** in `dual_rig_showcase_summary.json`) on real-text multi-agent workloads.
- **Disclosed `aiperf` TTFT regressions:** `4×4090*` `dec_128_512_c24` TTFT p50 rises `230.4 -> 345.8` (`R2`) / `412.2 ms` (`R3`); `2×3090` `poisson_05rps` TTFT p50 rises `305.8 -> 671.7` (`0L`) / `764.7 ms` (`+LoRA`), `poisson_10rps` `316.9 -> 862.6` / `715.8 ms`, and `vis_1080p_c4` `+LoRA` `2.96 -> 6.07 s` (`-35.0%` tok/s vs. `0L`). Full breakdown: [docs/agx/BENCHMARKS.md](docs/agx/BENCHMARKS.md).
- **Factorized quality (`evalscope[bfcl,sandbox]`):** Pure 0-LoRA AGX (`R2`) matches Vanilla across all 12 benchmarks (`85.70%` vs. `86.01%`) and leads on real multi-turn+AST **`BFCL-v4`** (`59.57%` vs. `55.32%`) and `GPQA-Diamond` (`88.0%` vs. `84.0%`). Adding optional `--lora :0.5` (`R3`) lifts `LiveCodeBench` **`+7.50 pp`** (`95.00%`, `+12.50 pp` vs. `R2`) and Docker-sandboxed `HumanEval+` **`+3.05 pp`** (`93.29%`), lifting 12-bench macro to **`86.58%`**, while trading `-6.67 pp` on `AIME 2025` (`73.33%` vs. `80.00%`) and `-4.25 pp` on `BFCL-v4` vs. `R2`.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/fig4_quality_pareto_and_honesty_dark.png">
  <img src="docs/assets/fig4_quality_pareto_and_honesty_light.png" alt="4-Row Official aiperf and evalscope Factorized Ablation and 12-Benchmark Paired Deltas">
</picture>

<sub>Figure 1 of 3 (Plate 4) — 4-row factorized `NVIDIA aiperf` + `evalscope[bfcl,sandbox]` ablation (`4×4090*`) and 12-benchmark paired deltas (`R3` + `R2` vs. `R0` Vanilla). Full breakdown: [docs/agx/QUALITY-LIFT.md](docs/agx/QUALITY-LIFT.md).</sub>

---

<a id="dual-rig-results"></a>

## 2. Verified Dual-Rig Headlines (`4× RTX 4090*` & `2× RTX 3090`)

```text
# Verified CUDA register & shared-memory gate (tools/check_cuda_spills.py across all 3 static archives, sm_86;sm_89):
#   qsa_prompt_attn_q4_v3_agx.cu (mode=1 Ozaki / mode=2 FP16): 44.0 / 28.0 KiB SMEM, 2-3 CTAs/SM, 0 B STACK, 0 B LOCAL
#   moe_w64_tc_sm86_agx.cu       (IQ4_XS / Q4_K / Q3_K / Q2_K): 20.6-24.3 KiB SMEM,  4 CTAs/SM,   0 B STACK, 0 B LOCAL
#   t32_dense_2cta_agx.cu        (Q8_0 / Q6_K 0-ULP FP parity): <=52-56 GPRs,        2 CTAs/SM,   0 B STACK, 0 B LOCAL
```

| Rig (`--kv q4_0`, `BF16` PLE in RAM) | Official `aiperf` Decode (`128→512` · `2K→256`) | `aiperf` Poisson & `1080p` Vision | Official `evalscope[bfcl,sandbox]` (12 Benchmarks) | Silicon Gates & Honest Disclosures |
| --- | ---: | ---: | ---: | --- |
| **`4× RTX 4090*`** (`96 GiB`, `sm_89`, `24 × 262K`, `BAR1-P2P`) | `c=24`: **`2,402.1`** (`R1 2,563.7`) vs. `1,300.9` (`+84.6%` / `+97.1%`, ITL p95 `9.55` vs. `18.14 ms`)<br>`2K→256 c=24`: **`1,057.9`** vs. `647.8` (`+63.3%`, TTFT `1.27` vs. `2.26 s`) | Poisson `2.0/s`: **`208.9`** vs. `92.6 tok/s/u` (**`2.25×`**, ITL p95 `-53.4%`)<br>`1080p` `c=1/c=4`: **`R2: 369 / 749 ms · R3: 376 / 963 ms`** vs. `828` / `1,202 ms` (`R2 2.24× / 1.61×`) | `R3`: **`86.58%`** · `R2`: `85.70%` vs. `R0`: `86.01%` (`MRCR 100%`, `DocVQA 97.2%`, `OCRBench 81%` w/ `0` HTTP 400s) | `KL=0.0` (`78/78` `bmtp`, `72/72` `>2K` M-RoPE; `max_kl=4.71` vs. `64056e7d7`); `Chaos 110 PASS` (`92.56 s`, `0` stalls); `150K L2 Host-RAM` **`110.16 ms`** (`99.98%` hit, `from SSD = 0` via `force_ram_only` TBW guard) |
| **`2× RTX 3090`** (`48 GiB`, `sm_86`, WSL2, `285 W`/GPU, `12 × 262K`) | `c=12`: **`771.7`** (`0L 766.0`) vs. `584.5` (`+32.0%`, ITL p95 **`15.53`** vs. `19.49 ms` `-20.3%`, TTFT `-47.4%`)<br>`2K→256 c=12`: **`373.8`** vs. `317.3` (`+17.8%`, TTFT `-47.7%`) | Poisson `1.0/s`: **`139.8`** vs. `83.3 tok/s/u` (**`1.68×`**, ITL p50 `-43.7%`)<br>`1080p` `c=1`: **`847 ms`** (`0L`, AGX-only†) | AGX `0L`: **`86.44%`** · `+LoRA`: `86.16%` (12-bench); 8 common: Van `89.72%` vs. AGX `88.97%`/`89.01%` | `KL=0.0` (`42/42` `bmtp`, `36/36` `>2K` M-RoPE; `max_kl=1.49` vs. `64056e7d7`); **†Vanilla `2×3090` `bfcl_v4` failed with `APITimeoutError` @ `1,690.5 s` and lacked `strata-vision`** |

- **Official `harbor` `Terminal-Bench 2.0` (`n=30` alphabetical `A..F`, `c=6`, `4×4090*`, unpaired):** Intent-to-treat **`20/30` (`66.67%`)** / scored-only **`20/29` (`68.97%`)**, `95.94%` KV hit across `641` episodes (`20.7M` input tokens, `8` timeouts). `AIME 2026` (`n=30`): `1×` `25/30` -> `maj@3` `26/30` -> 3-peer teamwork `29/30` (`96.7%`, `p = 0.125`).
- **Mandatory disclosures:** `*2×–4× RTX 4090` requires patched `BAR1-P2P` + `gpu_unlock`; `150K` cache resume ran 100% in **L2 Host-RAM** (`110.16 ms`, `from SSD = 0`; L3 NVMe spill blocked by `force_ram_only` TBW governor — zero SSD restore claims). `STRATA_Q4_OPT=1` + 5 `env.cpp` flags default ON, so strict upstream baselines always run a separate clean `64056e7d7` binary. Full tables & disclosures: [docs/agx/BENCHMARKS.md](docs/agx/BENCHMARKS.md) · [docs/agx/HARDWARE-AND-REPRODUCIBILITY.md](docs/agx/HARDWARE-AND-REPRODUCIBILITY.md).

---

<a id="consumer-gpu-scaling"></a>

## 3. Consumer GPU Scaling (`1×` to `4×` `RTX 3090` & `RTX 4090`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/fig10_community_gpu_scaling_dark.png">
  <img src="docs/assets/fig10_community_gpu_scaling_light.png" alt="Consumer GPU Scaling 1x to 4x RTX 3090 and RTX 4090 in Uniform HTTP Wall tok/s">
</picture>

<sub>Figure 2 of 3 (Plate 10) — Uniform **HTTP wall `tok/s`** across `1×3090..4×4090*` (`Q4_K_S` + RAM-locked `BF16` PLE, `0%`-cache cold prefill & decode ladders). Source: [`community_scaling_summary.json`](docs/results/2026-12-30/community_scaling_summary.json). Full 6-tier table & interactive picker: [docs/agx/BENCHMARKS.md](docs/agx/BENCHMARKS.md) · [docs/explorer/index.html](docs/explorer/index.html).</sub>

---

<a id="architecture"></a>

## 4. Sidecar Architecture & Active Kernels

Core AGX code lives in explicit `agx/` sidecars (`engine/src/agx/`, `engine/include/strata/agx/`, `terminal/serve/agx/`, `tools/agx/`), with `0` new CUDA entry-point kernels outside `agx/` and upstream diffs hunk-capped by `tools/agx/check_agx_hooks.py`. Start code review at the **24-file Active `v0.2.43-agx` Kernels Guide** in [docs/agx/ARCHITECTURE.md](docs/agx/ARCHITECTURE.md).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/fig8_engine_pipeline_architecture_dark.png">
  <img src="docs/assets/fig8_engine_pipeline_architecture_light.png" alt="Strata-AGX Multi-GPU Engine Pipeline Architecture">
</picture>

<sub>Figure 3 of 3 (Plate 8) — Dual-silicon pipeline: Ada `W8A8 INT8 TC` (text) / `FP8` (ViT), `GROUP_DIST_MTP=3` / `PIPED_MTP=2`, RAM-locked `BF16` PLE (`--ple-io anon` / `ram`), and `150K` L2 Host-RAM resume (`110.2 ms`, `99.98%` hit, `from SSD = 0`).</sub>

---

<a id="quickstart"></a>

## 5. Quickstart & Official OSS Reproduction (`aiperf` + `evalscope`)

> **Build-flag note (`-DSTRATA_WINDOW_MAX_T=32`):** Always pass **`-DSTRATA_WINDOW_MAX_T=32`** on Ada (`sm_89`) and Ampere (`sm_86`). Upstream CMake `auto` defaults non-Blackwell CUDA builds to `8` rows, which silently disables `STRATA_PIPED_MTP` at high concurrency (`c >= 12`).

```bash
# 1. Build text engine (sm_86 + sm_89, q4_lite, REQUIRED -DSTRATA_WINDOW_MAX_T=32 for piped MTP)
cmake -S engine -B build-q4lite -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="86;89" -DCMAKE_CXX_COMPILER=g++-13 \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_SPLIT=ON -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_OWN_CPU_QUANT=ON -DSTRATA_Q6K_EXPERTS=ON \
  -DSTRATA_GEOMETRY=q4_lite -DSTRATA_WINDOW_MAX_T=32 && cmake --build build-q4lite -j

# 2. Build strata-vision separately (required for --vision) & prepare pack-trunk40/ (see OPERATOR-GUIDE.md)
cmake -S terminal/tools/vision -B build-vision -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_VISION_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="89;86" -DSTRATA_PORTABLE=OFF
cmake --build build-vision --target strata-vision -j

# 3. Launch 4x4090 or 2x3090 reference config (always pass --engine strata --port 8080)
CUDA_DEVICE_ORDER=PCI_BUS_ID python3 terminal/serve/server.py \
  --engine strata --port 8080 --config configs/qwen4-35b-a3b-q4ks-4x4090.json

# 4. Reproduce official serving & quality benchmarks (NVIDIA aiperf==0.14.0 + evalscope[bfcl,sandbox])
export STRATA_URL="http://127.0.0.1:8080" API_KEY="local" MODEL_ID="Swift-Qwen4-35B-A3B-Q4_K_S"
aiperf profile --endpoint-type chat --streaming --url "$STRATA_URL" --model "$MODEL_ID" --api-key "$API_KEY" \
  --extra-inputs ignore_eos:true --gpu-telemetry pynvml --random-seed 42 --concurrency 24 --request-count 48 \
  --synthetic-input-tokens-mean 128 --synthetic-input-tokens-stddev 0 --output-tokens-mean 512 --output-tokens-stddev 0

evalscope eval --model "$MODEL_ID" --api-url "$STRATA_URL/v1" --api-key "$API_KEY" --eval-type openai_api \
  --datasets bfcl_v4 --dataset-args '{"bfcl_v4":{"subset_list":["live_multiple","live_parallel","live_irrelevance","multi_turn_base","multi_turn_miss_func","multi_turn_miss_param"],"extra_params":{"is_fc_model":true,"underscore_to_dot":true},"filters":{"remove_until":"</think>"}}}' \
  --generation-config '{"temperature":0.0,"max_tokens":4096,"timeout":300}' --seed 42 --eval-batch-size 8 --limit 25
```

### Documentation Index (`17` Showcase PNGs in `docs/assets/`)

- **Benchmarks & Dual-Rig Plates (`fig1, fig2, fig3, fig5, fig6, fig10`):** [docs/agx/BENCHMARKS.md](docs/agx/BENCHMARKS.md) · [docs/agx/AMPERE-DUAL-3090.md](docs/agx/AMPERE-DUAL-3090.md) · [docs/agx/archive/ARCHIVAL-3BIT-STUDY-2026-12.md](docs/agx/archive/ARCHIVAL-3BIT-STUDY-2026-12.md)
- **Official `evalscope` Quality Parity & Factorized Ablation (`fig4`):** [docs/agx/QUALITY-LIFT.md](docs/agx/QUALITY-LIFT.md)
- **Active Kernels Guide & Sidecar Layout (`fig8`):** [docs/agx/ARCHITECTURE.md](docs/agx/ARCHITECTURE.md) · [docs/agx/NAMING-MIGRATION.md](docs/agx/NAMING-MIGRATION.md)
- **Hardware, 5-Row Provenance, Repro Commands & Operator Guide:** [docs/agx/HARDWARE-AND-REPRODUCIBILITY.md](docs/agx/HARDWARE-AND-REPRODUCIBILITY.md) · [docs/agx/OPERATOR-GUIDE.md](docs/agx/OPERATOR-GUIDE.md)
- **Rejected Levers (`51` Total) & Release Notes:** [docs/agx/NEGATIVE-RESULTS.md](docs/agx/NEGATIVE-RESULTS.md) · [docs/agx/RELEASE-NOTES-v0.2.43-agx.md](docs/agx/RELEASE-NOTES-v0.2.43-agx.md) · [CHANGELOG.md](CHANGELOG.md)
- **Recipes, Explorer, Verification & Attribution:** [docs/explorer/index.html](docs/explorer/index.html) · [docs/agx/COMMUNITY-RECIPES.md](docs/agx/COMMUNITY-RECIPES.md) · [docs/agx/AGENTIC-ENGINEERING.md](docs/agx/AGENTIC-ENGINEERING.md) · [docs/agx/ATTRIBUTION.md](docs/agx/ATTRIBUTION.md) · [SUPPORTERS.md](SUPPORTERS.md) · [LICENSE](LICENSE)
