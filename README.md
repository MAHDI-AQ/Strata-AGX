<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="app/host/public/brand/strata-lockup-dark.svg">
    <img src="app/host/public/brand/strata-lockup-light.svg" alt="Strata-AGX" width="320">
  </picture>
</p>

<h2 align="center">Strata-AGX — Multi-GPU CUDA &amp; Serving Sidecar Engine for Ada (<code>sm_89</code>) &amp; Ampere (<code>sm_86</code>)</h2>

<p align="center">
  High-throughput, opt-in C++/CUDA multi-GPU LLM inference engine built on <a href="https://github.com/Niko1221/Strata"><code>Niko1221/Strata</code></a> (<code>v0.2.42</code>, zero-GGML, MIT) for <b>NVIDIA RTX 4090 (<code>sm_89</code>)</b> and <b>RTX 3090 (<code>sm_86</code>)</b>.<br>
  <b>Default unflagged execution stays byte-identical to upstream (<code>KL = 0.0</code>, <code>0</code> disallowed register spills, <code>0</code> GPU driver faults).</b>
</p>

<p align="center">
  <a href="https://github.com/MAHDI-AQ/Strata-AGX/actions/workflows/agx-ci.yml"><img src="https://github.com/MAHDI-AQ/Strata-AGX/actions/workflows/agx-ci.yml/badge.svg?branch=main" alt="AGX Sidecar Gates"></a>
  <a href="https://github.com/MAHDI-AQ/Strata-AGX/actions/workflows/docs.yml"><img src="https://github.com/MAHDI-AQ/Strata-AGX/actions/workflows/docs.yml/badge.svg?branch=main" alt="Docs CI"></a>
  <a href="https://github.com/MAHDI-AQ/Strata-AGX/releases"><img src="https://img.shields.io/badge/release-v0.2.42--agx-0ab887" alt="Release v0.2.42-agx"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT License"></a>
  <img src="https://img.shields.io/badge/CUDA-sm__89%20%7C%20sm__86-76B900?logo=nvidia&logoColor=white" alt="CUDA sm_89 and sm_86">
</p>

<p align="center">
  <a href="#what-i-engineered"><b>Sidecar Code Map</b></a> ·
  <a href="#dual-rig-production-v0242"><b>v0.2.42 Dual-Rig Results</b></a> ·
  <a href="#consumer-gpu-scaling"><b>1×–4× GPU Scaling</b></a> ·
  <a href="#architecture"><b>Architecture</b></a> ·
  <a href="#quality-and-frontier"><b>Quality &amp; Frontier</b></a> ·
  <a href="#quickstart"><b>Quickstart</b></a> ·
  <a href="docs/agx/README.md"><b>AGX Docs</b></a>
</p>

---

<a id="dual-rig-production-v0242"></a>

## Latest Verified `v0.2.42-agx` Dual-Rig Production Profile (`Qwen4-35B-A3B` `Q4_K_S` + `BF16` PLE)

Current flagship production builds run **`Qwen4-35B-A3B` (`Q4_K_S` weights + RAM-locked `BF16` Per-Layer Embeddings)** across two independent consumer rigs unified behind a `36 × 262,144`-token static KV pool (`KL = 0.0`, `15/15` needle gate, `VmSwap = 0`, `0` Xids):

| Cluster Node | Live Capacity | Peak Cold Prefill | Concurrent Decode | Single-Stream Decode | Quality &amp; Chaos Verification |
| --- | --- | ---: | ---: | ---: | --- |
| **`4× RTX 4090` (`96 GiB`, `sm_89`)** | `24 × 262K` (`6.3M` tok) + Native Vision (`FP8` ViT) | **`46,261 tok/s`** (`131K` rep0 · `43,663` med) · **`39,667`** (`32K`) | **`2,948 tok/s`** pure (`2,744` e2e, `p99 = 15.64 ms`) | **`358–383 tok/s`** (`49 ms` warm TTFT) | **`507/507` `inspect10` (`78.0%`–`79.8%`)** · `BFCL 100%` · `MRCR 87.5%` · **`Chaos 110/110` (`0` tool-parse err)** |
| **`2× RTX 3090` (`48 GiB`, `sm_86`)** | `12 × 262K` (`3.1M` tok) | **`12,066 tok/s`** (`128K` rep0) | **`935 tok/s`** (`c=12` sustained · `766` burst `p99 = 25.71 ms`) | **`234 tok/s`** (`+3.9%` vs baseline) | **`KL = 0.0` (`15/15`)** · **`15/15` needle gate** · `2,837 MiB` min free VRAM · `0` spills |

> **Version &amp; Quant Provenance Note:** The table above reflects our latest **`v0.2.42-agx`** dual-rig **`Q4_K_S + BF16 PLE`** production receipts (`2026-12-29`). The editorial showcase figures below (`Fig 1–12`) report our full matched **`v0.2.37` `3-bit` (`IQ3_XXS` / `Q3_K_XXS`)** multi-GPU scaling and 9-suite paired evaluation study (`docs/results/2026-12-22/`); all `25` PNGs under `docs/assets/` are preserved and linked transparently while the `v0.2.42` chart refresh is in progress.

---

<a id="what-i-engineered"></a>

## What I Engineered — Upstream-Safe Sidecar Code Map

Every Strata-AGX optimization is isolated inside explicit `agx/` sidecar directories (`241` C++/CUDA source files, `120` headers, `25` Python serving modules, `68` C++/CUDA unit tests, `25+` verification harnesses) and gated behind opt-in flags (`default = 0`) so upstream `Niko1221/Strata` cherry-picks remain clean and auditable:

| Engineering Subsystem | Key Technical Work | Verified Source Paths |
| --- | --- | --- |
| **Ada (`sm_89`) &amp; Ampere (`sm_86`) CUDA Kernels** | Opt-in W8A8 / FP8 / INT8 Tensor Core prefill epilogues, fused GDN (`qkvz_cat2`, `ab_cat2`), QSA sparse attention (`qkv_cat3`, `q4_v3`), `BN128` MoE decode, Marlin repack runtime, XOR-swizzled SMEM, `0` disallowed register spills across all 3 archives | [`engine/src/agx/cuda/`](engine/src/agx/cuda/) (`125` files) · [`engine/include/strata/agx/cuda/`](engine/include/strata/agx/cuda/) |
| **Multi-GPU Pipeline &amp; CUDA Graph Runtime** | Canonical CUDA graph key collapse, BAR1-P2P semaphore ring, green-context PP4 overlap, AD102 L2 persistence pinning, contiguous snapshot cloning, zero-tax static LoRA wiring, and RAM-locked `BF16` PLE | [`engine/src/agx/core/`](engine/src/agx/core/) (`43` files) · [`engine/src/agx/program/`](engine/src/agx/program/) |
| **Speculative Decoding (`MTP` / `DFlash2` / `SAM`)** | Batched heterogeneous `MTP` verification, suffix/SAM trie lookup chaining, coupled draft sampling, and experimental `DFlash2` draft-head tooling | [`engine/src/agx/core/mtp_agx.cpp`](engine/src/agx/core/mtp_agx.cpp) · [`engine/src/agx/core/dflash2_agx.cpp`](engine/src/agx/core/dflash2_agx.cpp) · [`engine/src/kernels/cuda/dflash2.cu`](engine/src/kernels/cuda/dflash2.cu) |
| **3-Tier Prefix Cache, NVMe Spill &amp; Cohort Serving** | Zero-VRAM `DeviceDmaRing` KV parking, LZ4/Delta V2 NVMe persistence across restarts, cohort batch admission (`badmit.py`), CHBL cache-aware routing, zero-copy SHM IPC, fast SSE streaming, and `<think>`/tool-call guards | [`terminal/serve/agx/`](terminal/serve/agx/) (`25` modules: `badmit.py`, `prefix_cache.py`, `nvme_tier.py`, `chbl_router.py`, `ipc_zerocopy.py`, `sse_fast.py`) |
| **Correctness, Parity &amp; CI Verification Suite** | Standalone C++/CUDA `0-ULP` parity tests, `check_cuda_spills.py` 3-archive ratchet, extended KL suite, LoRA/vision SVD audits, turnkey hardware wizard, and automated public-boundary CI gate | [`engine/src/agx/tests/`](engine/src/agx/tests/) (`68` tests) · [`tools/agx/`](tools/agx/) (`25+` tools) · [`tools/agx_wizard.py`](tools/agx_wizard.py) |
| **Turnkey Hardware Profiles &amp; Community Recipes** | Hardware-matched multi-GPU serving configs for `1×`–`2× RTX 3090` and `1×`–`4× RTX 4090`, plus equal-peer teamwork proxy client | [`configs/agx-profiles.json`](configs/agx-profiles.json) · [`recipes/community/`](recipes/community/) · [`clients/`](clients/) |

---

<a id="consumer-gpu-scaling"></a>

## Consumer GPU Scaling: `1×` to `4×` `RTX 3090` &amp; `RTX 4090` (`Qwen4-35B-A3B` 3-Bit Suite)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/fig10_community_gpu_scaling_dark.png">
  <img src="docs/assets/fig10_community_gpu_scaling_light.png" alt="Consumer GPU Scaling: 1x to 4x RTX 3090 and RTX 4090 on Qwen4-35B-A3B">
</picture>

<sub>Figure 10 — Matched `Qwen4-35B-A3B` (`IQ3_XXS`, `v0.2.37` community scaling suite) from a single consumer `24 GiB` card up to `4× RTX 4090` (`96 GiB`): `1.32×`–`2.55×` faster cold prefill and up to `2.4×` larger resident KV capacity across all 6 hardware tiers. Full recipes in [docs/agx/COMMUNITY-RECIPES.md](docs/agx/COMMUNITY-RECIPES.md).</sub>

| Hardware Tier | Resident Pool | Cold Prefill (AGX / Vanilla) | Solo Decode (`c=1`) | Fleet Decode (AGX / Vanilla) | Efficiency / GPU | Turnkey Recipe |
| --- | --- | --- | --- | --- | --- | --- |
| **`1× RTX 3090`** (`24G`) | `2 × 128K` | **6.9K** / 4.1K (`1.70×`) | **155** / 150 tok/s | **`c=2`: 263** / 172 (`+53%`) | **263 /GPU** (`0.89 tok/J`) | [`recipes/community/1x3090/`](recipes/community/1x3090/) |
| **`2× RTX 3090`** (`48G`) | `12 × 256K` (`3.1M`) | **12.4K** / 5.7K (`2.19×`) | **206** / 133 tok/s | **`c=12`: 770** (`900` win) / 306 | **385 /GPU** | [`recipes/community/2x3090/`](recipes/community/2x3090/) |
| **`1× RTX 4090`** (`24G`) | `2 × 128K` | **11.9K** / 9.0K (`1.32×`) | **304** / 247 tok/s | **`c=2`: 377** / 326 (`+16%`) | **377 /GPU** (`1.39 tok/J`) | [`recipes/community/1x4090/`](recipes/community/1x4090/) |
| **`2× RTX 4090`** (`48G`) | `4 × 512K` (`2.1M`) | **31.5K** / 15.3K (`2.06×`) | **267** / 175 tok/s | **`c=4`: 642** / 545 (`+18%`) | **321 /GPU** (`1.41 tok/J`) | [`recipes/community/2x4090/`](recipes/community/2x4090/) |
| **`3× RTX 4090`** (`72G`) | `8 × 512K` (`4.2M`) | **41.4K** / 19.5K (`2.13×`) | **244** / 147 tok/s | **`c=8`: 946** / 744 (`+27%`) | **315 /GPU** (`1.51 tok/J`) | [`recipes/community/3x4090/`](recipes/community/3x4090/) |
| **`4× RTX 4090`** (`96G`) | `24 × 512K` (`12.6M`) | **51.8K** / 20.3K (`2.55×`) | **285** / 127 tok/s | **`c=24`: 2,646** / 1,549 (`c=16`) | **661 /GPU** | [`recipes/community/4x4090/`](recipes/community/4x4090/) |

---

<a id="architecture"></a>

## Architecture &amp; Dual-Rig Benchmarks (`4× RTX 4090` &amp; `2× RTX 3090`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/fig8_engine_pipeline_architecture_dark.png">
  <img src="docs/assets/fig8_engine_pipeline_architecture_light.png" alt="Strata-AGX Multi-GPU Engine Pipeline Architecture">
</picture>

<sub>Figure 8 — End-to-end Strata-AGX request lifecycle across PCIe Gen4 multi-GPU pipeline stages, collapsed CUDA graph capture, `BF16` RAM-locked PLE, `DeviceDmaRing` L2/NVMe prefix caching, and batched `MTP` verification. Full technical walkthrough in [docs/agx/ARCHITECTURE.md](docs/agx/ARCHITECTURE.md).</sub>

### Flagship `4× RTX 4090` (`96 GiB`, `sm_89`) — Matched `16 × 512K` Head-to-Head (`IQ3_XXS` &amp; `Q3_K_XXS`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/fig1_ada_serving_scaling_dark.png">
  <img src="docs/assets/fig1_ada_serving_scaling_light.png" alt="Ada 4x RTX 4090 Cold Prompt Processing and Multi-User Decode Scaling">
</picture>

<sub>Figure 1 — Matched `16 × 512K` `4× RTX 4090` comparison (`v0.2.37` study): `52.4K tok/s` cold prefill (`2.57×` at `64K`), `2,537 tok/s` 16-agent decode (`1.64×`), `-44.1%` ITL p95 (`9.88 ms`), `+10.0 pp` on Terminal-Bench 2.0 (`73.33%`), and `+13.89 pp` on MRCR (`q = 1.7e-6`).</sub>

### Consumer Workstation `2× RTX 3090` (`48 GiB`, `sm_86`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/fig3_ampere_workstation_dark.png">
  <img src="docs/assets/fig3_ampere_workstation_light.png" alt="Dual RTX 3090 Ampere Workstation Scaling and Thermal Stability">
</picture>

<sub>Figure 3 — `2× RTX 3090` (`48 GiB`, Ampere `sm_86`) scaling with `12 × 256K` resident KV pool (`2.19×` prefill, `2.5×` multi-agent throughput, `0` spills). Detailed Ampere guide in [docs/agx/AMPERE-DUAL-3090.md](docs/agx/AMPERE-DUAL-3090.md).</sub>

---

<a id="quality-and-frontier"></a>

## Paired Intelligence, Honesty &amp; 2026 Frontier Positioning

Speed claims are never separated from intelligence parity. Every release passes `KL = 0.0` baseline verification plus paired multi-domain evaluations (`MRCR`, `RULER`, `Terminal-Bench 2.0`, `GPQA-Diamond`, `AIME 2025`, `LiveCodeBench`, `BFCL`, and `LiveBench`), disclosing regressions alongside wins.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/fig4_quality_pareto_and_honesty_dark.png">
  <img src="docs/assets/fig4_quality_pareto_and_honesty_light.png" alt="Paired Quality Pareto and Honest Regression Disclosures">
</picture>

<sub>Figure 4 — Paired accuracy and latency Pareto across `Qwen4-35B-A3B` profiles with full McNemar / BH-FDR disclosures ([docs/agx/QUALITY-LIFT.md](docs/agx/QUALITY-LIFT.md)).</sub>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/fig9_local_vs_2026_western_frontier_dark.png">
  <img src="docs/assets/fig9_local_vs_2026_western_frontier_light.png" alt="Local Qwen4-35B on Strata-AGX vs 2026 Open Rivals and Western Frontier Cloud APIs">
</picture>

<sub>Figure 9 — Local `Qwen4-35B-A3B` on Strata-AGX positioned against open local peers and 2026 frontier cloud APIs across cost, throughput, and matched benchmarks ([docs/agx/BENCHMARKS.md](docs/agx/BENCHMARKS.md)).</sub>

<details>
<summary><b>View All 6 Additional Deep-Dive Showcase Figures (<code>Fig 2, 5, 6, 7, 11, 12</code> — preserved in <code>docs/assets/</code>)</b></summary>

#### Figure 2 — Multi-Agent Chaos Stability &amp; Tail Latency
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/fig2_multi_agent_stability_and_latency_dark.png">
  <img src="docs/assets/fig2_multi_agent_stability_and_latency_light.png" alt="Multi-Agent Stability and Tail Latency">
</picture>

#### Figure 5 — Reasoning Failure Tax &amp; Energy per Solve
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/fig5_reasoning_failure_tax_and_energy_dark.png">
  <img src="docs/assets/fig5_reasoning_failure_tax_and_energy_light.png" alt="Reasoning Failure Tax and Energy per Solve">
</picture>

#### Figure 6 — Terminal-Bench 2.0 Docker Agentic Trajectories
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/fig6_terminal_bench_trajectories_dark.png">
  <img src="docs/assets/fig6_terminal_bench_trajectories_light.png" alt="Terminal-Bench 2.0 Trajectories">
</picture>

#### Figure 7 — `Qwen4-35B-A3B` vs. `Qwen3.8-Flash-Next` (`125B`) Head-to-Head
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/fig7_qwen4_vs_qwen38_head_to_head_dark.png">
  <img src="docs/assets/fig7_qwen4_vs_qwen38_head_to_head_light.png" alt="Qwen4 vs Qwen3.8 Head to Head">
</picture>

#### Figure 11 — Tokens-to-Answer Pareto
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/fig11_tokens_to_answer_pareto_dark.png">
  <img src="docs/assets/fig11_tokens_to_answer_pareto_light.png" alt="Tokens to Answer Pareto">
</picture>

#### Figure 12 — 3-Peer Equal-Teamwork Test-Time Scaling
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/fig12_frontier_teamwork_scaling_dark.png">
  <img src="docs/assets/fig12_frontier_teamwork_scaling_light.png" alt="3-Peer Equal Teamwork Scaling">
</picture>

</details>

---

<a id="quickstart"></a>

## 3-Command Quickstart &amp; Verification

```bash
# 1. Build CUDA engine for Ada (sm_89) and Ampere (sm_86)
cmake -S engine -B build -DCMAKE_CUDA_ARCHITECTURES="86;89"
cmake --build build -j

# 2. Verify 0 disallowed spills, cleanroom purity, and public hygiene
python3 tools/check_cuda_spills.py build/libstrata_kernels.a build/libstrata_core.a build/libstrata_engine.a
python3 tools/check_no_ggml.py --sources
python3 tools/agx/check_public_boundary.py --strict

# 3. Generate a turnkey config for your rig (1x3090..4x4090) and verify A/B parity
python3 tools/agx_wizard.py --list
python3 tools/agx_ab_verify.py --help
```

### Honest Tradeoffs &amp; Current Scope

1. **Hardware Focus:** Strata-AGX targets NVIDIA Ada Lovelace (`sm_89`) and Ampere (`sm_86`) Linux/WSL2 multi-GPU rigs. Upstream AMD HIP, Intel Arc, and Apple Silicon backends remain intact for upstream parity but are not benchmarked here.
2. **Host RAM for `BF16` PLE:** Locking full `BF16` Per-Layer Embeddings in host RAM preserves reasoning taste and creativity at zero VRAM cost, requiring `>= 64 GiB` system RAM (`2 MiB` THP enabled).
3. **Experimental Spec-Dec Paths Stay Opt-In:** Aggressive multi-token draft variants (`DFlash2` split-window) remain strictly opt-in (`default = 0`) until `100%` greedy parity and net `C1` speedup are proven across all prompt domains.

---

## Documentation &amp; Upstream Attribution

- **Strata-AGX Documentation Hub:** [docs/agx/README.md](docs/agx/README.md) · [CHANGELOG.md](CHANGELOG.md) · [AGENTS.md](AGENTS.md)
- **Upstream Multi-Vendor Guides:** [docs/README.md](docs/README.md) · [CONTRIBUTING.md](.github/CONTRIBUTING.md)
- **Attribution:** Built with gratitude on [`Niko1221/Strata`](https://github.com/Niko1221/Strata) (`MIT License`, zero-GGML). See [docs/agx/ATTRIBUTION.md](docs/agx/ATTRIBUTION.md) and [LICENSE](LICENSE).
