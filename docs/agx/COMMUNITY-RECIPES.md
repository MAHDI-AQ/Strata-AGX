# Strata-AGX Community Multi-GPU Recipes

Run `Qwen4-35B-A3B` across **consumer `1×` to `4×` 24 GiB NVIDIA GPUs** — both Ampere (`RTX 3090`, `sm_86`) and Ada Lovelace (`RTX 4090`, `sm_89`) — with schema-validated recipes, automatic hardware detection, explicit VRAM/RAM budgets, and zero magic-flag guesswork.

Every recipe lives under [`recipes/community/`](../../recipes/community/) (see [`recipes/community/README.md`](../../recipes/community/README.md)) and is validated against [`recipes/community/schema.json`](../../recipes/community/schema.json). For the `v0.2.42-agx` daily-production **`Q4_K_S` + `BF16` PLE** reference configs, see [`configs/qwen4-35b-a3b-q4ks-4x4090.json`](../../configs/qwen4-35b-a3b-q4ks-4x4090.json) (`4× RTX 4090`, `24 × 262K`) and [`configs/qwen4-35b-a3b-q4ks-2x3090.json`](../../configs/qwen4-35b-a3b-q4ks-2x3090.json) (`2× RTX 3090`, `285 W`/GPU, `12 × 262K`).

---

## 1. Quickstart: Auto-Detect Your Rig in 10 Seconds

```bash
# List all curated topologies, Q4_K_S reference configs, RAM tiers, and 12-96 GB GPU catalog
python3 tools/agx_wizard.py --list

# Probe local GPUs, VRAM, host RAM, CUDA, and GCC (always exits 0)
python3 tools/agx_wizard.py --probe

# Auto-detect GPUs and emit a validated config
python3 tools/agx_wizard.py --non-interactive --write-config ./strata-local.json --json

# Offline / CI dry-run or GPU-fit recommendation
python3 tools/agx_wizard.py --topology 2x3090 --ram-gb 64 --display --json
python3 tools/agx_wizard.py --fit --gpu "RTX 3090" --count 2 --ram 64 --json

# Verify health, model list, tool calling & X-Strata-Cache-Status header
python3 tools/agx_wizard.py --verify-server http://127.0.0.1:8080
```

> **Copy-Paste Prompt for Coding Agents:**
> *"Run `python3 tools/agx_wizard.py --non-interactive --write-config ./strata-local.json --json`, run the printed `cmake_command`, start `terminal/serve/server.py --engine strata --port 8080 --config ./strata-local.json` from the repository root, and confirm `python3 tools/agx_wizard.py --verify-server http://127.0.0.1:8080` passes."*

Per-rig recipe folders (each containing `README.md`, `docker-compose.yml`, `config-32g.json`, `config-64g.json`, and `config-96g.json`) are generated deterministically from [`configs/agx-profiles.json`](../../configs/agx-profiles.json) (`$schema: agx-profiles-v2`):
[`1x3090`](../../recipes/community/1x3090/) ·
[`2x3090`](../../recipes/community/2x3090/) ·
[`1x4090`](../../recipes/community/1x4090/) ·
[`2x4090`](../../recipes/community/2x4090/) ·
[`3x4090`](../../recipes/community/3x4090/) ·
[`4x4090`](../../recipes/community/4x4090/).

---

## 2. Hardware Sizing & Recipe Matrix (`Qwen4-35B-A3B`)

All 6 topologies below are hardware-verified — **`1×` & `2× RTX 3090`** (`sm_86`, PSU-safe `285 W`/GPU V/F curve in `v0.2.42-agx`; earlier `2026-12-22` sweeps used a `300 W`/GPU cap) and **`1×`, `2×`, `3×`, & `4× RTX 4090`** (`sm_89`) — in [`docs/results/2026-12-30/community_scaling_summary.json`](../results/2026-12-30/community_scaling_summary.json) (`Q4_K_S + BF16 PLE`) and historical [`docs/results/2026-12-22/community_scaling_summary.json`](../results/2026-12-22/community_scaling_summary.json) (`IQ3_XXS + BF16 PLE`).

| Topology | Arch / VRAM | Recipes (`Q3_K_XXS` / `IQ3_XXS`) | Layer Split / Devices | Verified Slots × Max Context | Est. Peak RAM (`Q8_0` / `BF16` PLE) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`1× RTX 3090`** | `sm_86` (`24 GiB`, `285 W`) | [quality](../../recipes/community/1x3090-24gb-quality.json) / [concurrency](../../recipes/community/1x3090-24gb-concurrency.json) | *(single GPU)* | `2 × 128K` (`1 × 256K` solo & `2 × 256K` probe) | `8.91 GiB` (`direct`, `32 GB`) · `49.6 GiB` (`BF16`) |
| **`2× RTX 3090`** | `sm_86` (`48 GiB`, `285 W`/GPU) | [quality](../../recipes/community/2x3090-48gb-quality.json) / [concurrency](../../recipes/community/2x3090-48gb-concurrency.json) | `14` (`disp.`) / `20` (`headl.`) · dev `1` | `4 × 512K` (`disp.`) / `12 × 262K` (`Q4_K_S`) | `36.9 GiB` / `54.8 GiB` |
| **`1× RTX 4090`** | `sm_89` (`24 GiB`) | [quality](../../recipes/community/1x4090-24gb-quality.json) / [concurrency](../../recipes/community/1x4090-24gb-concurrency.json) | *(single GPU)* | `2 × 128K` (`1 × 256K` solo) | `32.9 GiB` (`Q8_0`) · `55.5 GiB` (`BF16`) |
| **`2× RTX 4090`** | `sm_89` (`48 GiB`) | [quality](../../recipes/community/2x4090-48gb-quality.json) / [concurrency](../../recipes/community/2x4090-48gb-concurrency.json) | `20` · dev `1` | `4 × 512K` (`12 × 262K` `Q4_K_S` sweep) | `38.9 GiB` / `46.5 GiB` |
| **`3× RTX 4090`** | `sm_89` (`72 GiB`) | [quality](../../recipes/community/3x4090-72gb-quality.json) / [concurrency](../../recipes/community/3x4090-72gb-concurrency.json) | `14,27` · dev `2,1` | `8 × 512K` (`18 × 262K` `Q4_K_S` sweep) | `42.9 GiB` / `50.9 GiB` |
| **`4× RTX 4090`** | `sm_89` (`96 GiB`) | [quality](../../recipes/community/4x4090-96gb-quality.json) / [concurrency](../../recipes/community/4x4090-96gb-concurrency.json) | `10,21,32` (`prod`) / `9,21,33` · dev `3,2,1` | `24 × 262K` (`Q4_K_S`) / `24 × 512K` (`IQ3_XXS`) | `52.9 GiB` / `70.8 GiB` |

> **Power Safety (RTX 3090):** Enforce the PSU-safe undervolted **`285 W`/GPU V/F curve** (tightened from the earlier `300 W`/GPU cap, `sudo nvidia-smi -pl 285` on Linux) on `1000 W` consumer PSUs. See [AMPERE-DUAL-3090.md](AMPERE-DUAL-3090.md) for full details.


<!-- BEGIN:AGX_CATALOG_GENERATED -->
### 2b. Extended Consumer & Pro GPU Quick-Start Catalog (`12–96 GB`, Skipping `8 GB`)

Generated deterministically from [`configs/agx-profiles.json`](../../configs/agx-profiles.json) via `python3 tools/agx_wizard.py --render-community-recipes` (drift-checked in CI with `--check-rendered`).

- **Evidence tags are strict:** only owned `1–2× RTX 3090` and `1–4× RTX 4090` configs carry `[HW-VERIFIED]`. Unowned Ampere/Ada cards are marked `[PRE-SILICON: sm_86/sm_89 ISA-Compat]` and Blackwell cards are marked `[PRE-SILICON: sm_120 PTX-JIT]` — no live hardware benchmarks are claimed for unowned GPUs.
- **Unowned GPU caveat:** Unowned `[PRE-SILICON: ...]` cards carry zero live hardware benchmarks, OOM checks, or kernel occupancy measurements.
- **`8 GB` Cards Explicitly Skipped:** `RTX 3070 8G`, `RTX 3070 Ti 8G`, `RTX 4060 8G`, `RTX 4060 Ti 8G`, `RTX 5060 8G`. Skipped intentionally: Qwen4-35B-A3B quantized trunk weights, KV cache, and CUDA workspace exceed an 8 GiB VRAM budget without heavy CPU offload that defeats local interactive latency.

| GPU Model | VRAM / Card | Arch | Evidence Tag | Recommended Counts (`--max-context`, `--batch`) | `BF16` PLE RAM Floor | Key Caveat |
| :--- | ---: | :--- | :--- | :--- | ---: | :--- |
| **`RTX 3080 12 GB`** | `12 GiB` | `sm_86` | `[PRE-SILICON: sm_86 ISA-Compat]` | `1×`: `1×64K`, `batch=1` · `2×`: `2×128K`, `batch=2` | `96 GiB` | Tight 12 GiB; smaller ctx/batch |
| **`RTX 4070 Ti 12 GB`** | `12 GiB` | `sm_89` | `[PRE-SILICON: sm_89 ISA-Compat]` | `1×`: `1×64K`, `batch=1` · `2×`: `2×128K`, `batch=2` | `96 GiB` | 192-bit bus (504 GB/s) BW cap |
| **`RTX 4080 16 GB`** | `16 GiB` | `sm_89` | `[PRE-SILICON: sm_89 ISA-Compat]` | `1×`: `1×128K`, `batch=1` · `2×`: `2×128K`, `batch=2` | `96 GiB` | Tight 16 GiB vs. 24 GiB 4090 |
| **`RTX 3090 24 GB`** | `24 GiB` | `sm_86` | `[HW-VERIFIED]` | `1×`: `2×128K`, `batch=2` · `2×`: `12×256K`, `batch=12` | `96 GiB` | 285 W/GPU cap (1000 W PSU) |
| **`RTX 4090 24 GB`** | `24 GiB` | `sm_89` | `[HW-VERIFIED]` | `1×`: `2×128K`, `batch=2` · `2×`: `12×256K`, `batch=12` · `3×`: `18×256K`, `batch=18` · `4×`: `24×256K`, `batch=24` | `96 GiB` | BAR1-P2P + >=96 GiB BF16 PLE |
| **`RTX 5070 Ti 16 GB`** | `16 GiB` | `sm_120` | `[PRE-SILICON: sm_120 PTX-JIT]` | `1×`: `1×128K`, `batch=1` · `2×`: `2×128K`, `batch=2` | `96 GiB` | 1st-boot PTX JIT; sm_120 driver |
| **`RTX 5080 16 GB`** | `16 GiB` | `sm_120` | `[PRE-SILICON: sm_120 PTX-JIT]` | `1×`: `1×128K`, `batch=1` · `2×`: `2×128K`, `batch=2` | `96 GiB` | 1st-boot PTX JIT; sm_120 driver |
| **`RTX 5090 32 GB`** | `32 GiB` | `sm_120` | `[PRE-SILICON: sm_120 PTX-JIT]` | `1×`: `2×256K`, `batch=2` · `2×`: `8×512K`, `batch=8` · `4×`: `24×512K`, `batch=24` | `96 GiB` | Plan PSU for 575 W/GPU TDP |
| **`RTX Pro 6000 96 GB`** | `96 GiB` | `sm_120` | `[PRE-SILICON: sm_120 PTX-JIT]` | `1×`: `16×512K`, `batch=16` · `2×`: `24×512K`, `batch=24` · `4×`: `32×512K`, `batch=32` | `96 GiB` | Needs >=96 GiB RAM for BF16 PLE |

```bash
# Query single-source GPU fit recommendations (skips 8 GB cards)
python3 tools/agx_wizard.py --fit --gpu "RTX 5090" --count 1 --ram 96 --json
python3 tools/agx_wizard.py --fit --gpu "RTX 3080 12G" --count 1 --ram 32

# Regenerate community folders + this catalog table, or fail CI on drift
python3 tools/agx_wizard.py --render-community-recipes
python3 tools/agx_wizard.py --check-rendered
```
<!-- END:AGX_CATALOG_GENERATED -->

---

## 3. Verified 1× to 4× Consumer Scaling Benchmark Reference (`Qwen4-35B-A3B`)

### 3a. `v0.2.42-agx` Multi-GPU Scaling Matrix (`Q4_K_S + BF16 PLE`, `2026-12-30`, `n=3` Reps)

All numbers below are sourced directly from [`docs/results/2026-12-30/community_scaling_summary.json`](../results/2026-12-30/community_scaling_summary.json) (`64K` cold HTTP prefill, paired against clean tuned Upstream Strata `v0.2.42` with `0` AGX flags). Short `16–30 s` scaling sweeps omit `tok/J` due to driver `615.71.09` Average Power Draw refresh lag.

<table>
<thead>
<tr>
<th rowspan="2" align="left">Topology</th>
<th rowspan="2" align="left">Profile</th>
<th colspan="3" align="center"><code>64K</code> Cold Prefill (tok/s)</th>
<th colspan="2" align="center"><code>c=1</code> Decode (tok/s)</th>
<th colspan="3" align="center"><code>c=max</code> Decode (tok/s)</th>
</tr>
<tr>
<th align="right">AGX</th>
<th align="right">Van.</th>
<th align="right">Speedup</th>
<th align="right">AGX</th>
<th align="right">Van.</th>
<th align="center">Regime</th>
<th align="right">AGX</th>
<th align="right">Van.</th>
</tr>
</thead>
<tbody>
<tr>
<td align="left"><b><code>1× RTX 3090</code></b> (<code>sm_86</code>, <code>285 W</code>)</td>
<td align="left"><code>0c68f9dc7</code> (0L)</td>
<td align="right"><b>6,634.0</b></td>
<td align="right">5,323.2</td>
<td align="right">1.25×</td>
<td align="right"><b>236.0</b></td>
<td align="right">213.6</td>
<td align="center"><code>c=2</code></td>
<td align="right"><b>249.1</b></td>
<td align="right">211.7</td>
</tr>
<tr>
<td align="left"><b><code>2× RTX 3090</code></b> (<code>sm_86</code>, <code>285 W</code>/GPU)</td>
<td align="left"><code>cdd77eb1f</code> (prod)</td>
<td align="right"><b>10,340.6</b></td>
<td align="right">7,857.5</td>
<td align="right">1.32×</td>
<td align="right"><b>231.6</b></td>
<td align="right">234.0</td>
<td align="center"><code>c=12</code> burst</td>
<td align="right"><b>885.0</b></td>
<td align="right">477.6</td>
</tr>
<tr>
<td align="left"><b><code>2× RTX 3090</code></b> (<code>s12</code> sustained)</td>
<td align="left"><code>cdd77eb1f</code> (prod)</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="right">—</td>
<td align="center"><code>s12</code></td>
<td align="right"><b>925.3</b></td>
<td align="right">664.6</td>
</tr>
<tr>
<td align="left"><b><code>1× RTX 4090</code></b> (<code>sm_89</code>, no ViT)</td>
<td align="left"><code>0c68f9dc7</code> (0L)</td>
<td align="right"><b>10,124.3</b></td>
<td align="right">8,629.4</td>
<td align="right">1.17×</td>
<td align="right"><b>292.3</b></td>
<td align="right">236.7</td>
<td align="center"><code>c=2</code></td>
<td align="right"><b>383.0</b></td>
<td align="right">298.1</td>
</tr>
<tr>
<td align="left"><b><code>2× RTX 4090*</code></b> (<code>sm_89</code>, no ViT)</td>
<td align="left"><code>0c68f9dc7</code> (0L)</td>
<td align="right"><b>27,300.3</b>§</td>
<td align="right">14,694.7</td>
<td align="right">1.86×</td>
<td align="right"><b>322.1</b></td>
<td align="right">311.8</td>
<td align="center"><code>c=12</code></td>
<td align="right"><b>1,485.1</b></td>
<td align="right">878.5</td>
</tr>
<tr>
<td align="left"><b><code>3× RTX 4090*</code></b> (<code>sm_89</code>, no ViT)</td>
<td align="left"><code>0c68f9dc7</code> (0L)</td>
<td align="right"><b>36,472.1</b></td>
<td align="right">17,896.1</td>
<td align="right">2.04×</td>
<td align="right"><b>367.6</b></td>
<td align="right">295.3</td>
<td align="center"><code>c=18</code></td>
<td align="right"><b>2,228.7</b>¶</td>
<td align="right">874.0</td>
</tr>
<tr>
<td align="left"><b><code>4× RTX 4090*</code></b> (<code>sm_89</code>, w/ ViT)</td>
<td align="left"><code>cdd77eb1f</code> (prod)</td>
<td align="right"><b>49,199.1</b></td>
<td align="right">22,330.1</td>
<td align="right">2.20×</td>
<td align="right"><b>371.2</b></td>
<td align="right">376.6</td>
<td align="center"><code>c=24</code></td>
<td align="right"><b>2,848.8</b></td>
<td align="right">1,764.3</td>
</tr>
</tbody>
</table>

<sub>`*` Multi-GPU `2×–4× RTX 4090` benchmarks use community-patched `BAR1-P2P` + `gpu_unlock`; `0L` = no LoRA, `prod` = `+LoRA 0.5`; `4× RTX 4090*` `c=1` pure decode is `386.2 tok/s` (`371.2` e2e). §`2× RTX 4090*` recorded a rep-0 cold prefill spike (`16,610 tok/s`, TTFT p95 `3,989 ms`) before settling to `27,300.3 tok/s` median. ¶`3× RTX 4090*` (`18 × 262K`) dipped to `min_free_mib = 398 MiB` (`< 600 MiB` floor); reduce `--batch` for extra VRAM headroom.</sub>

<details><summary><b>Historical 3-Bit (IQ3_XXS / Q3_K_XXS) Scaling Reference (2026-12-21 / 2026-12-22)</b></summary>

### 3b. Historical `IQ3_XXS + BF16 PLE` Scaling Matrix (`2026-12-22`, Earlier `300 W`/GPU Cap on `3090`)

All numbers below are sourced directly from [`docs/results/2026-12-22/community_scaling_summary.json`](../results/2026-12-22/community_scaling_summary.json) (`64K` cold HTTP prompt processing, `512`-token steady HTTP decode, `0%` prefix cache, `VmSwap = 0`).

| Topology | Verified Pool | `64K` Cold PF (AGX / Vanilla) | `c=1` Decode (AGX / Vanilla) | `c=max` Decode (AGX / Vanilla) | Per-GPU (`c=max`) | GPU Energy (`tok/J_gpu`) | Min Free VRAM (Post) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`1× RTX 3090`** (`sm_86`) | `2 × 128K` (`256K`; `1×256K` solo ok) | **6,914** / 4,072 tok/s (`1.70×`) | **155.0** / 149.7 tok/s | **`c=2`: 263.4** / 172.1 tok/s (`+53%`) | **263 /GPU** | **0.894** vs 0.591 | 3,313 MiB |
| **`1× RTX 3090` (`32G` `--ple-io direct`)** | `2 × 128K` (`8.91 GiB` host RAM!) | **6,858** tok/s (`32K`) | **176.2** tok/s | **`c=2`: 246.2** tok/s | **246 /GPU** | **0.846** | 3,933 MiB |
| **`2× RTX 3090`** (`sm_86`) | `12 × 256K` (`3.1M` vs `1.3M` Van) | **12,389** / 5,668 tok/s (`2.19×`) | **205.7** / 132.5 tok/s | **`c=12`: 769.9** (`900` dec-win) / 306.0 (`c=4`) | **385 /GPU** | — *(prod)* | 898 MiB |
| **`1× RTX 4090`** (`sm_89`) | `2 × 128K` (`256K`; `1×256K` solo ok) | **11,872** / 9,026 tok/s (`1.32×`) | **304.4** / 247.5 tok/s | **`c=2`: 377.4** / 325.8 tok/s (`+16%`) | **377 /GPU** | **1.391** vs 1.211 | 3,080 MiB |
| **`2× RTX 4090`** (`sm_89`) | `4 × 512K` (`2.1M`) | **31,505** / 15,296 tok/s (`2.06×`) | **267.5** / 175.1 tok/s | **`c=4`: 641.7** / 545.3 tok/s (`+18%`) | **321 /GPU** | **1.414** vs 1.155 | 3,384 MiB |
| **`3× RTX 4090`** (`sm_89`) | `8 × 512K` (`4.2M`) | **41,391** / 19,467 tok/s (`2.13×`) | **243.8** / 147.0 tok/s | **`c=8`: 945.7** / 743.9 tok/s (`+27%`) | **315 /GPU** | **1.505** vs 1.147 | 2,516 MiB |
| **`4× RTX 4090`** (`sm_89`) | `24 × 512K` (`12.6M` vs `5.2M` Van) | **51,778** / 20,344 tok/s (`2.55×`) | **285.2** / 126.9 tok/s | **`c=24`: 2,645.5** / 1,548.6 (`c=16`) | **661 /GPU** | — *(prod)* | 1,152 MiB |

<sub>Notes: `1× RTX 4090` top cold prefill rung is `90K*` (`118,192` actual BPE tokens inside `131K` ctx: `12,110` vs `9,048` tok/s); `1× RTX 3090` & `1× RTX 4090` disable `STRATA_BATCH_ADMIT=0` on single-GPU setups to avoid the non-piped `BADMIT + batch-mtp` race. `4× RTX 4090` production config includes `4 GiB` hot VRAM BF16 PLE, `310/310` statically fused LoRA tensors, and lazy vision sidecar; `4× 4090` and `2× 3090` Vanilla references are the sealed `2026-12-21` `320K`-ceiling runs. `1× RTX 3090` `32 GiB` host-RAM bonus (`--ple-io direct`) runs in just **`8.91 GiB` host RSS** with `0` swap and `6,858 tok/s` `32K` cold prefill.</sub>

### 3c. Historical Dual-Rig Quantization & PLE Reference (`2026-12-21`, `IQ3_XXS`/`Q3_K_XXS`)

All metrics below are from [`docs/results/2026-12-21/dual_rig_showcase_summary.json`](../results/2026-12-21/dual_rig_showcase_summary.json) (`512`-token steady decode, cold HTTP prompt processing).

| Topology & Arm | Quant / PLE | `c=1` Decode (tok/s) | `c=4` Decode (tok/s) | `c=16` Decode (tok/s) | `64K` Cold Prefill (tok/s) | `256K` Cold Prefill (tok/s) | Boot Free VRAM (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`4× RTX 4090` Vanilla** | `IQ3_XXS` / `Q8_0` | 126.90 | 451.79 | 1,548.58 | 20,343.93 | Fail | 4,930 |
| **`4× RTX 4090` AGX** | `IQ3_XXS` / `Q8_0` | 337.23 | 1,023.41 | **2,537.37** | **52,352.03** | **50,651.94** | 3,066 |
| **`4× RTX 4090` AGX** | `IQ3_XXS` / `BF16` | **344.94** | 822.46 | 2,376.81 | 52,190.48 | 50,309.95 | 3,066 |
| **`4× RTX 4090` AGX** | `Q3_K_XXS` / `Q8_0` | 278.05 | 903.53 | 2,262.00 | 46,026.04 | 45,323.62 | 2,308 |
| **`4× RTX 4090` AGX** | `Q3_K_XXS` / `BF16` | 313.14 | **1,033.38** | 2,234.36 | 45,959.10 | 45,230.75 | 3,376 |
| **`2× RTX 3090` Vanilla** | `Q3_K_XXS` / `Q8_0` | 119.98 | 293.26 | — | 5,596.63 | 5,456.01 | 4,128 |
| **`2× RTX 3090` AGX** | `IQ3_XXS` / `Q8_0` | **184.58** | 392.48 | — | 9,239.64 | 8,430.98 | 2,242 |
| **`2× RTX 3090` AGX** | `IQ3_XXS` / `BF16` | 168.66 | **398.00** | — | **9,765.53** | **8,852.99** | 2,856 |
| **`2× RTX 3090` AGX** | `Q3_K_XXS` / `Q8_0` | 138.72 | 309.06 | — | 8,875.86 | 7,910.65 | 2,746 |
| **`2× RTX 3090` AGX** | `Q3_K_XXS` / `BF16` | 145.16 | 313.77 | — | 9,059.75 | 8,304.46 | 3,370 |

<sub>Historical `2× RTX 3090` `2026-12-21` baseline ran at `c=1..4` with the earlier `300 W`/GPU cap and `2.5 GiB` GPU 0 display reserve; `v0.2.42-agx` `Q4_K_S` daily-prod uses `285 W`/GPU (see Section 3a and [`docs/results/2026-12-30/dual_rig_showcase_summary.json`](../results/2026-12-30/dual_rig_showcase_summary.json)).</sub>

</details>

---

## 4. Single-Agent Max-Quality vs. Multi-Agent High-Concurrency

| Tradeoff | `*-quality.json` (`Q3_K_XXS` + `BF16 PLE`) | `*-concurrency.json` (`IQ3_XXS` + `Q8_0 PLE`) |
| :--- | :--- | :--- |
| **Best For** | `c=1–2` coding, math, complex tool calls, max fidelity | `c=4–16` parallel coding agents, IDE swarms, fastest prefill |
| **N-Gram PLE Table** | `BF16` (`~38.8 GiB` locked RAM; `Q8_0` on `1×` 24 GiB) | `Q8_0` (`~20.9 GiB` locked RAM) |
| **Host RAM Sweet Spot** | **`>= 64 GiB` min (`96 GiB+` recommended)** | **`64 GiB`** (`32 GiB` works with `--ple-io direct`) |
| **Ada Prefill Precision** | `STRATA_SELECT_F16=1`, `STRATA_PF_DM16=1`, `STRATA_PF_GDN_BF16OUT=1` | `STRATA_PF_DM16=1`, `STRATA_PF_GDN_BF16OUT=1`, `STRATA_PF_SHEXP_IMMA=1` |

### Host RAM Tier Overrides (`32 GB` / `64 GB` / `96 GB+`)

When `python3 tools/agx_wizard.py --ram-gb <gb>` sees **`< 48 GiB` host RAM** (e.g., `32 GiB` gaming PCs or WSL2), it selects the `low-ram-32g` tier with NVMe-direct PLE overrides baked into the generated config JSON `"env"` and `"args"` arrays (so `terminal/serve/server.py --engine strata --port 8080 --config ./strata-local.json` applies them automatically without swapping):

```bash
export STRATA_PLE_HUGEPAGE_RAM=0
export STRATA_KV_HOST_LAZY=1
# Corresponding engine args placed inside the config JSON "args" array:
# "--ple-io", "direct", "--conversation-cache-mib", "2048", "--conversation-cache-min-free-mib", "4096"
```

---

## 5. Key Opt-In Flags & Static LoRA Fusion

All community recipes enable the core opt-in switches while keeping every lossy or unsafe combination forced to `0`:

| Flag | Value | Purpose |
| :--- | :--- | :--- |
| `STRATA_Q4_OPT` | `1` | Master `q4_lite` switch (default-ON on CUDA `q4_lite` builds; set `0` to disable `q4_lite` fast paths on the same binary, or use a separate clean `64056e7d7` checkout for strict upstream A/B). |
| `STRATA_LORA_STATIC_MERGE_Q8` | `1` | Statically merges active LoRA weights into Q8 paths to remove per-token decode overhead. |
| `STRATA_LORA_FAST_BF16` | `1` | Enables fast BF16 LoRA projection path when dynamic/unfused adapter scaling is active. |
| `STRATA_CACHE_COMPAT_NS` | `1` | Namespaces persisted NVMe sessions by model + config fingerprint; returns clean `MISS` on mismatch. |
| `STRATA_VISION_GPU_DEV` | `0` (`1–2` GPU) / `auto` (`3–4` GPU) | Pins lazy `strata-vision` sidecar to GPU 0 on 1–2 GPU rigs (or resolves the max-free-VRAM GPU at launch on 3–4 GPU rigs, never writing literal `"auto"` into `CUDA_VISIBLE_DEVICES`); unloads after `STRATA_VISION_IDLE_S=300` s. |
| `STRATA_RTX30_Q4` + `STRATA_RTX30_Q4_PF_DENSE_MODE` | `1` / `i8` | Ampere (`sm_86`) master switch + INT8 Tensor Core dense prefill. |

### Enabling Static LoRA Fusion

Add your adapter to the recipe's `"args"` (both fusion flags are already pre-enabled in every community recipe):

```json
"--lora", "./models/qwen4-35b-a3b/loras/my-adapter.gguf:1.0"
```

Keep these hard safety bans at `0` (verified automatically by `tests/test_community_recipes.py` and `tests/test_agx_profiles_wizard.py`): `STRATA_Q8_PACKED=0`, `STRATA_BATCH_SELF_COMMIT=0`, `STRATA_PREFILL_HELP=0`, `STRATA_SPLIT_MTP_BATCH=0`, `STRATA_GDN_STATE_BF16=0`, `STRATA_QSA_IDX_FP16=0`, `STRATA_READ_WIN_MAX_T=0`, `STRATA_VHEAD_BITPLANE=0` (on `sm_86`).

---

## 6. Drop-In Coding-Agent Clients & A/B Verifier

Copy-paste client templates live under [`clients/`](../../clients/README.md) with `X-Strata-Session-Id` prefix-cache affinity and low tool-calling temperature (`0.0–0.2`):
[`cline.json`](../../clients/cline.json), [`roo-code.json`](../../clients/roo-code.json), [`opencode.json`](../../clients/opencode.json), [`cursor.json`](../../clients/cursor.json), [`continue.yaml`](../../clients/continue.yaml), [`hermes.yaml`](../../clients/hermes.yaml), and [`anthropic-sdk.py`](../../clients/anthropic-sdk.py).

Compare same-binary `STRATA_Q4_OPT=0` (upstream's `q4_lite` switch; use a clean `64056e7d7` checkout for strict upstream `KL = 0.0` parity) vs `Strata-AGX` back-to-back on your own GPU(s):

```bash
# Preview the A/B plan without launching the server
python3 tools/agx_ab_verify.py --config recipes/community/2x3090/config-64g.json --dry-run

# Run 4K/16K/64K cold prefill + c=1 decode + greedy parity + tok/J table
python3 tools/agx_ab_verify.py --config recipes/community/2x3090/config-64g.json
```

### Architecture-Specific Tunings in `configs/agx-profiles.json` v2

- **Ada (`sm_89`):** Enables `STRATA_SPLIT_HEAD_BM64_TOPK64=1`, `STRATA_HC_SOA128=1`, `STRATA_DEC_HANDOFF_BF16=1`, `STRATA_RESIDENT_PLAN_FAST=1`, `STRATA_SHARED_KV_BATCH_PREP=1`, `STRATA_PLE_POSTOPS_FAST=1`, `STRATA_PF_DM16=1`, `STRATA_PF_W8I8_KGRP=2`, `STRATA_PF_SHEXP_IMMA=1`, `STRATA_GDN_TC_NP=2`, and `STRATA_PF_GDN_BF16OUT=1` (`STRATA_GROUP_DIST_MTP=0`). The `4x4090` recipe folder uses `--layer-split 9,21,33` for `24 × 512K`.
- **Ampere (`sm_86`):** Same stack except **`STRATA_PLE_POSTOPS_FAST=0`** and **`STRATA_PF_DM16=0`** (faster on `sm_86`).
- **Single-GPU (`1x3090`, `1x4090`):** Disables multi-stage pipeline flags (`--prefill-pipe 0`, no `--layer-split`, `STRATA_DEC_HANDOFF_BF16=0`, `STRATA_SPLIT_HEAD_BM64_TOPK64=0`, `STRATA_BATCH_ADMIT=0`, `STRATA_SHARED_KV_TIER0_MAX_MIB=512`). On `32 GiB` host-RAM PCs, `--ple-io direct` keeps total host RAM at **`8.91 GiB`** (`0` swap) while maintaining `6,858 tok/s` `32K` prefill and `246.2 tok/s` `c=2` decode on a single `RTX 3090`.

---

## 7. One-Command Community Verification & Benchmarking

Run the repository-native offline checks and A/B dry-run verifier:

```bash
# Verify community recipes & catalog match configs/agx-profiles.json (no GPU needed)
python3 tools/agx_wizard.py --check-rendered

# Verify settings register & public boundary hygiene
python3 tools/settings_register.py --check
python3 tools/agx/check_public_boundary.py --mode repo --strict

# Preview matched same-binary STRATA_Q4_OPT=0 (upstream's q4_lite switch; use clean 64056e7d7 checkout for strict upstream KL = 0.0 parity) vs. AGX A/B plan on a Q4_K_S reference config
python3 tools/agx_ab_verify.py --config configs/qwen4-35b-a3b-q4ks-4x4090.json --dry-run
python3 tools/agx_ab_verify.py --config configs/qwen4-35b-a3b-q4ks-2x3090.json --dry-run
```

Validate all community recipes, the wizard CLI, and the deterministic folder renderer offline at any time:

```bash
python3 -m pytest tools/test_agx_wizard.py tests/test_community_recipes.py tests/test_agx_profiles_wizard.py -v
```
