# Strata-AGX on Dual NVIDIA RTX 3090 (`48 GiB`, Ampere `sm_86`)

Dedicated guide and standalone benchmark report for running `Qwen4-35B-A3B` on consumer `2× RTX 3090` (`sm_86`, `48 GiB` total VRAM) with full `512K` context, desktop display headroom on GPU 0, and strict power/thermal safety.

> **Hardware Power Disclosure:** Both RTX 3090 GPUs are **power-capped at `300 W`/GPU** (`600 W` total GPU budget) on a **`1000 W` PSU** with uniform clocks across Upstream Vanilla and Strata-AGX. Do not raise the power cap above `300 W`/GPU on a `1000 W` consumer PSU under dual-GPU full-load spikes.

---

## 1. Hardware & Configuration Disclosure

| Component | Configuration |
| --- | --- |
| **GPUs** | `2× NVIDIA RTX 3090` (`24 GiB` GDDR6X each, `48 GiB` total, Ampere `sm_86`, `6 MiB` L2 cache/GPU, **locked `300 W`/GPU**) |
| **Power Supply** | `1000 W` ATX PSU (consumer workstation) |
| **Host CPU & Memory** | Consumer desktop CPU, `64 GiB` DDR5 system RAM (`CUDA_DEVICE_ORDER=PCI_BUS_ID`) |
| **Storage** | PCIe Gen4 NVMe (read-only `mmap` for hybrid PLE testing; `0` write wear) |
| **Topology** | Asymmetric 2-stage pipeline: `--vram-reserve-mib 2500 --vram-reserve-later-mib 250` (`2.5 GiB` GPU 0 display reserve); `--layer-split 14` (`IQ3_XXS`) / `--layer-split 12` (`Q3_K_XXS`) |
| **Concurrent Slots & Context** | `4` slots × `524,288` tokens (`512K`) on Strata-AGX; `327,680` (`320K`) safe ceiling on Upstream Vanilla |

---

## 2. Why Ampere (`sm_86`) Uses a Dedicated Kernel Stack

Ampere GPUs lack Ada Lovelace's hardware FP8 E4M3 Tensor Cores and carry a `6 MiB` L2 cache (vs. `72 MiB` on RTX 4090). Enabling Ada FP8 paths on `sm_86` would either fail or fall back slowly. Strata-AGX instead routes `sm_86` through:

- **INT8 Tensor Core Prefill:** `STRATA_RTX30_Q4=1`, `STRATA_RTX30_Q4_PF_DENSE_MODE=i8`, `STRATA_QWEN4_PF_MOE_KSCALAR_I8TC=1` (for `Q3_K_XXS`), with `STRATA_PF_W8_CACHE=0` and `STRATA_QWEN4_QSA_IDX_Q32=0`.
- **Staged Decode (`cp.async`):** `STRATA_AMPERE_SM86_STAGE=8` shared-memory pipelined MMVQ, `STRATA_Q8_BM64_DEC=1` (or `STRATA_Q6K_BM64_DEC=1` for `Q6_K` heads), `STRATA_RMSNORM_HOIST=1`, `STRATA_GDN_GROUPS_QFUSE_COMMIT=1`, and `STRATA_BATCH_FIXED_GRAPH_BUCKETS=1`.
- **FP8 Indexer Fallback:** `STRATA_QSA_IDX_FP8=1` uses a constant-memory lookup table on `sm_80`/`sm_86` (preserving low VRAM footprint with zero FP8 hardware required).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/fig4_ampere_dual_3090_serving_dark.png">
  <img src="assets/fig4_ampere_dual_3090_serving_light.png" alt="Ampere 2x RTX 3090 Prefill, Decode, Chaos, and VRAM Profile">
</picture>

---

## 3. Standalone Serving Benchmarks (`2× RTX 3090`, `300 W`/GPU Cap)

### 3A. Cold Prompt Processing (`4K–480K`, Single User, `0` Cached Tokens)

| Arm (`2× RTX 3090`, `48 GiB`) | Context | `4K` | `8K` | `16K` | `32K` | `64K` | `131K` | `256K` | `320K` | `480K` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Upstream Vanilla (`Q3_K_XXS`)** | `320K` | 3,061 | 4,212 | 4,827 | 5,096 | 5,597 | 5,617 | 5,456 | Fail | Fail |
| **Upstream Vanilla (`IQ3_XXS`)** | `320K` | 3,093 | 4,185 | 4,822 | 5,139 | 5,668 | 5,728 | 5,547 | Fail | Fail |
| **Strata-AGX (`IQ3_XXS`, `Q8_0 PLE`)** | `512K` | 5,887 | 7,509 | 7,732 | 7,577 | 9,240 | 9,346 | 8,431 | 8,226 | 6,640 |
| **Strata-AGX (`IQ3_XXS`, `Q8_0 PLE` + LoRA)** | `512K` | 4,854 | 6,664 | 7,460 | 7,679 | 8,178 | 8,024 | 7,370 | 7,142 | 6,516 |
| **Strata-AGX (`IQ3_XXS`, `BF16 PLE`)** | `512K` | **6,026** | **7,585** | **8,695** | **9,213** | **9,766** | **9,623** | **8,853** | **8,497** | **7,684** |
| **Strata-AGX (`IQ3_XXS`, `BF16 PLE` + LoRA)** | `512K` | 5,299 | 6,684 | 7,486 | 7,890 | 8,275 | 8,219 | 7,679 | 7,391 | 6,761 |
| **Strata-AGX (`Q3_K_XXS`, `Q8_0 PLE`)** | `512K` | 4,936 | 6,405 | 6,374 | 7,630 | 8,876 | 8,502 | 7,911 | 7,491 | 6,630 |
| **Strata-AGX (`Q3_K_XXS`, `Q8_0 PLE` + LoRA)** | `512K` | 4,652 | 6,709 | 7,345 | 8,242 | 8,528 | 8,342 | 7,776 | 7,459 | 6,372 |
| **Strata-AGX (`Q3_K_XXS`, `BF16 PLE`)** | `512K` | 5,061 | 7,244 | 8,166 | 8,618 | 9,060 | 8,940 | 8,304 | 7,977 | 7,240 |
| **Strata-AGX (`Q3_K_XXS`, `BF16 PLE` + LoRA)** | `512K` | 5,021 | 7,010 | 7,956 | 8,409 | 8,780 | 8,664 | 8,048 | 7,741 | 7,047 |

<sub>Units: `tok/s` (HTTP gateway). Every Strata-AGX arm passes the full `480K` cold prefill rung; both Upstream Vanilla arms fail at `320K` and `480K`.</sub>

### 3B. Multi-User Decode (`512`-tok Steady & `128`-tok Short), Energy & Latency

| Arm (`2× RTX 3090`, `300 W`/GPU cap) | `512`-tok `c=1 / c=2 / c=4` (tok/s) | `128`-tok `c=1 / c=2 / c=4` (tok/s) | `c=4` `TTFT p50` / `ITL p95` (ms) | `c=4` `tok/J` (`Wh/1M`) |
| --- | ---: | ---: | ---: | ---: |
| **Upstream Vanilla (`Q3_K_XXS`, `320K`)** | 120.0 / 172.3 / 293.3 | 99.2 / 144.1 / 224.7 | 575.3 / 19.60 | 0.489 (568.0) |
| **Upstream Vanilla (`IQ3_XXS`, `320K`)** | 132.5 / 205.9 / 306.0 | 100.2 / 138.2 / 222.6 | 640.8 / 20.93 | 0.460 (603.4) |
| **Strata-AGX (`IQ3_XXS`, `Q8_0 PLE`)** | **184.6 / 288.2 / 392.5** | 153.5 / 240.0 / 346.4 | **219.8 / 19.46** | **0.626 (444.0)** |
| **Strata-AGX (`IQ3_XXS`, `Q8_0 PLE` + LoRA)** | 170.0 / 278.8 / 360.3 | 124.3 / 232.8 / 291.1 | 375.9 / 21.59 | 0.553 (502.3) |
| **Strata-AGX (`IQ3_XXS`, `BF16 PLE`)** | 168.7 / 233.1 / **398.0** | **157.8 / 261.2 / 356.3** | **216.2 / 19.81** | **0.642 (432.7)** |
| **Strata-AGX (`IQ3_XXS`, `BF16 PLE` + LoRA)** | 164.2 / 215.3 / 356.1 | 130.9 / 235.8 / 305.7 | 386.4 / 21.73 | 0.548 (507.0) |
| **Strata-AGX (`Q3_K_XXS`, `Q8_0 PLE`)** | 138.7 / 239.6 / 309.1 | 111.4 / 155.0 / 207.1 | 911.5 / 21.94 | 0.512 (542.4) |
| **Strata-AGX (`Q3_K_XXS`, `Q8_0 PLE` + LoRA)** | 135.8 / 230.5 / 294.0 | 113.3 / 164.8 / 207.9 | 1,100.4 / 23.37 | 0.491 (565.7) |
| **Strata-AGX (`Q3_K_XXS`, `BF16 PLE`)** | 145.2 / 202.6 / 313.8 | 130.1 / 166.2 / 213.0 | 895.0 / 22.05 | 0.520 (533.9) |
| **Strata-AGX (`Q3_K_XXS`, `BF16 PLE` + LoRA)** | 143.1 / 222.6 / 287.7 | 120.4 / 157.9 / 200.6 | 1,160.0 / 23.32 | 0.483 (574.9) |

### 3C. Multi-Agent Chaos, Memory Footprint & Teacher-Forced Parity

| Arm (`2× RTX 3090`) | Realistic Async Chaos (`turns/min` / wall) | Boot Free VRAM (MiB) | Boot / End `VmSwap` (MiB) | Teacher-Forced Parity (`30` prompts) |
| --- | ---: | ---: | ---: | ---: |
| **Upstream Vanilla (`Q3_K_XXS`)** | 26.3 tpm / 54.7 s (PASS) | 4,128 | 0.0 / 2,466.0 | Reference |
| **Upstream Vanilla (`IQ3_XXS`)** | 22.4 tpm / 64.3 s (PASS) | 3,856 | 0.0 / 2,881.5 | Reference |
| **Strata-AGX (`IQ3_XXS`, `Q8_0 PLE`)** | 47.5 tpm / 30.4 s (PASS) | 2,242 | 41.9 / 8,314.2 | `mean KL 0.062`, `30/30` top-1, `3/6` gen |
| **Strata-AGX (`IQ3_XXS`, `Q8_0 PLE` + LoRA)** | 4.5 tpm / 320.1 s (FAIL) | 2,244 | 266.0 / 0.0 | Interrupted (0/0) |
| **Strata-AGX (`IQ3_XXS`, `BF16 PLE`)** | 38.3 tpm / 37.7 s (PASS) | 2,856 | 0.0 / 1,631.3 | `mean KL 0.079`, `30/30` top-1, `3/6` gen |
| **Strata-AGX (`IQ3_XXS`, `BF16 PLE` + LoRA)** | 37.0 tpm / 39.0 s (PASS) | 2,856 | 0.0 / 1,922.5 | `mean KL 0.218`, `30/30` top-1, `3/6` gen |
| **Strata-AGX (`Q3_K_XXS`, `Q8_0 PLE`)** | **79.8 tpm / 18.1 s (PASS)** | 2,746 | 77.4 / 8,953.1 | **`mean KL 0.011`, `30/30` top-1, `6/6` gen** |
| **Strata-AGX (`Q3_K_XXS`, `Q8_0 PLE` + LoRA)** | 26.1 tpm / 55.2 s (PASS) | 2,758 | 158.0 / 11,179.7 | `mean KL 0.031`, `30/30` top-1, `6/6` gen |
| **Strata-AGX (`Q3_K_XXS`, `BF16 PLE`)** | 49.0 tpm / 29.4 s (PASS) | 3,370 | 0.0 / 1,920.9 | **`mean KL 0.010`, `30/30` top-1, `5/6` gen** |
| **Strata-AGX (`Q3_K_XXS`, `BF16 PLE` + LoRA)** | 4.2 tpm / 342.0 s (FAIL) | 3,370 | 0.0 / 0.0 | `mean KL 0.027`, `30/30` top-1, `5/6` gen |

<sub>All Strata-AGX arms passed the `>= 600 MiB` VRAM floor with `0` NVMe write bytes (`io_write_end_bytes = 0`). The `pyramid` chaos test hit `FAIL` on Strata-AGX arms (`2.9–5.2 tpm` vs. `5.4 tpm` Vanilla), disclosed openly while realistic async multi-agent throughput jumped up to `3.03×` (`79.8` vs. `26.3 tpm`). Post-stress host `VmSwap` increased on the `64 GiB` workstation under concurrent long-context stress.</sub>

---

## 4. Hybrid RAM + Read-Only NVMe `BF16 PLE` Study

On a `64 GiB` workstation, locking the full `BF16` PLE table (`38.8 GiB` locked `VmLck`, `47.4 GiB` boot RSS) leaves tight RAM headroom for OS and agent containers. We tested un-locked read-only NVMe `mmap` under `20 GiB` and `30 GiB` RAM caps (`0` write wear, `VmSwap = 0.0 MiB` verified):

| `Q3_K_XXS + BF16 PLE` Mode | `512`-tok `c=1 / c=2 / c=4` (tok/s) | `128`-tok `c=1 / c=2 / c=4` (tok/s) | Boot / Peak RSS (GiB) | `VmSwap` (MiB) | `c=4` vs. Full-RAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Full-RAM (`BF16 PLE` locked)** | **145.2 / 202.6 / 313.8** | **130.1 / 166.2 / 213.0** | 47.4 / 52.9 | 0.0 / 1,920.9 | Baseline |
| **Hybrid `30 GiB` RAM Cap + Read-Only NVMe** | 100.9 / 187.7 / 236.6 | 90.6 / 137.4 / 177.1 | 8.2 / 10.6 | **0.0 / 0.0** | **-24.6%** |
| **Hybrid `20 GiB` RAM Cap + Read-Only NVMe** | 87.0 / 181.7 / 204.5 | 73.3 / 112.6 / 184.1 | 7.7 / 10.1 | **0.0 / 0.0** | **-34.8%** |

**Takeaway:** Because layer-major token lookup scatters reads across the `BF16` table, capping RAM causes a `24.6%–34.8%` decode penalty — **use Full-RAM `BF16 PLE` or `Q8_0 PLE` when memory allows**, and reserve Hybrid NVMe strictly for RAM-constrained systems.

---

## 5. Full Accuracy Certification (`2× RTX 3090`, Same-Rig Paired)

Harbor Docker runtime was unavailable on this workstation, so `Terminal-Bench 2.0` was **not run** on Ampere. All other 13 suites ran identically across arms (with committed `EVAL-1` BFCL irrelevance and `EVAL-2` GPQA heading scorer fixes):

| Suite | Upstream Vanilla (`IQ3_XXS`, `320K`) | Strata-AGX (`IQ3_XXS`, `Q8_0 PLE` + LoRA) | Strata-AGX (`IQ3_XXS`, `BF16 PLE`) | Significant Delta vs. Vanilla (`BH-FDR q < 0.05`) |
| --- | ---: | ---: | ---: | --- |
| **GPQA-Diamond (`avg@3`, `n=594`)** | 80.64% (`479/594`) | 79.63% (`473/594`) | **80.81% (`480/594`)** | None (`q = 0.90–1.00`) |
| **MMLU-Pro (`n=1,000`)** | 72.30% (`723/1,000`) | **74.10% (`741/1,000`)** | 71.40% (`714/1,000`) | None (`q = 0.41–1.00`) |
| **LiveBench Reasoning (`avg@3`, `n=600`)** | **85.50% (`513/600`)** | 84.67% (`508/600`) | 85.33% (`512/600`) | None (`q = 0.90–1.00`) |
| **AIME 2025 (`avg@3`, `n=90`)** | 78.89% (`71/90`) | 78.89% (`71/90`) | 77.78% (`70/90`) | None (`q = 1.00`) |
| **HMMT Feb 2025 (`avg@3`, `n=90`)** | **53.33% (`48/90`)** | 50.00% (`45/90`) | 51.11% (`46/90`) | None (`q = 0.90–1.00`) |
| **HumanEval+ (`avg@3`, `n=492`)** | 80.08% (`394/492`) | 79.88% (`393/492`) | 80.08% (`394/492`) | None (`q = 1.00`) |
| **LiveCodeBench (`16K`, `n=400`)** | **65.50% (`262/400`)** | 62.25% (`249/400`) | 65.25% (`261/400`) | None (`q = 0.44–1.00`) |
| **Aider Polyglot (`n=60`)** | 36.67% (`22/60`) | **41.67% (`25/60`)** | 36.67% (`22/60`) | None (`q = 0.70–1.00`) |
| **LoCoDiff (`n=60`, `4K` cap†)** | 25.00% (`15/60`) | **26.67% (`16/60`)** | 25.00% (`15/60`) | None (`q = 1.00`) |
| **BFCL Schema (`n=5,051`, corrected)** | 76.50% (`3,864/5,051`) | **79.57% (`4,019/5,051`)** | 76.64% (`3,871/5,051`) | **LoRA `+3.07 pp` (`q = 8.5e-12`)** |
| — *Valid Tool Calls (`n=3,929`)* | 95.04% (`3,734/3,929`) | 94.43% (`3,710/3,929`) | **95.09% (`3,736/3,929`)** | None (`q = 0.20–1.00`) |
| — *Irrelevance Refusal (`n=1,122`)* | 11.59% (`130/1,122`) | **27.54% (`309/1,122`)** | 12.03% (`135/1,122`) | **LoRA `+15.95 pp` (`q = 1.7e-23`)** |
| **BFCL Multi-Turn (`n=150`)** | 97.33% (`146/150`) | 97.33% (`146/150`) | **98.00% (`147/150`)** | None (`q = 1.00`) |
| **MRCR (`avg@3`, `n=288`)** | 69.44% (`200/288`) | **84.38% (`243/288`)** | **84.38% (`243/288`)** | **`+14.93 / +14.93 pp` (`q < 1e-6`)** |
| **RULER (Within-Ceiling / Raw `54`)** | 100.0% (`30/30`) / 55.6% (`30/54`) | **100.0% (`48/48`) / 88.9% (`48/54`)** | **100.0% (`48/48`) / 88.9% (`48/54`)** | **`+33.33 pp` raw (`q < 6e-5`)** |

<sub>†`LoCoDiff` `4,096`-token completion cap hit on `66.7%–68.3%` of prompts across all Ampere arms. All 13 Ampere suites completed `100%` across all 3 certified arms (including full `288/288` `MRCR` on both `Strata-AGX` arms).</sub>

---

## 6. Build & Launch on `2× RTX 3090`

```sh
# Build sm_86 binary
cmake -S engine -B build-q4lite-sm86 -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="86" \
  -DCMAKE_CXX_COMPILER=g++-13 -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_SPLIT=ON \
  -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_OWN_CPU_QUANT=ON -DSTRATA_Q6K_EXPERTS=ON \
  -DSTRATA_GEOMETRY=q4_lite
cmake --build build-q4lite-sm86 -j

# Recommended desktop-safe configs (2.5 GiB GPU 0 reserve, 300 W/GPU PSU-safe)
python3 terminal/serve/server.py --config configs/qwen4-35b-q3kxxs-2x3090-asym.json
# Or higher-throughput IQ3_XXS:
python3 terminal/serve/server.py --config configs/qwen4-35b-iq3xxs-2x3090-asym.json
```
