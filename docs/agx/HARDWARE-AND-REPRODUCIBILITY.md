# Hardware Configuration & Reproducibility Notes

Published `Strata-AGX` `v0.2.43-agx` latency and throughput numbers come from two specific consumer-GPU reference rigs. Because several operating-system, driver, and power-management choices materially affect peer-to-peer transfers, memory bandwidth, and sustained clocks, this page documents the exact configuration and separates **stock** behavior from **modded / non-stock** enablement.

> **Scope note:** `Strata-AGX` targets a narrower set of model architectures and block-quantized formats (primarily `Qwen4-35B-A3B` hybrid GDN+QSA MoE) than general-purpose engines such as `vLLM`, `SGLang`, `llama.cpp`, or `TensorRT-LLM`. Numbers measured on these two rigs should not be extrapolated to unmodified drivers, smaller host RAM, or different PCIe topologies.

---

## 0. Canonical 5-Row Benchmark Stack Provenance (`v0.2.43-agx` `Q4_K_S` Showcase)

Every `v0.2.43-agx` `Q4_K_S` benchmark and paired evaluation ran the exact five external artifacts below (matching [ATTRIBUTION.md](ATTRIBUTION.md); none are redistributed in this repository):

| # | Component | Exact Artifact / Source | Verified SHA-256 / Specs | License & Usage Notes |
| --- | --- | --- | --- | --- |
| 1 | **Base Checkpoint (`Q4_K_S` Trunk + `blk.40` MTP)** | [`ukisai/Swift-Qwen4-35B-A3B`](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B) (`Swift-Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf`, `20,924,383,488` B) | `47b07532c358d98bc9ccb444bce8816703465146b3876b0f6b62e51ac9129ee3` | `Apache-2.0` — 130-projection attention fine-tune of `Qwen/Qwen4-35B-A3B` quantized via IST-DASLab GSQ-RCO. Used identically in both Strata-AGX and Vanilla arms. |
| 2 | **Quantization Method (`GSQ-RCO`)** | **IST-DASLab** & `@mhelcig` ([GSQ arXiv:2604.18556](https://arxiv.org/abs/2604.18556), [RCO arXiv:2605.00649](https://arxiv.org/abs/2605.00649)) | `4.50 bpw` mixed K-quant (`IQ4_XS` / `Q4_K` / `Q3_K` / `Q2_K`) | `Apache-2.0`. Stock [`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) Shard 1 (`1176f80c...`) is **not** the Dec-30 showcase file. |
| 3 | **`BF16` PLE Shard & Vision Projector** | `Qwen/Qwen4-35B-A3B` (`Qwen4-35B-A3B-ngram-BF16.gguf`, `40,960,917,696` B) + `mmproj-Qwen4-35B-A3B-BF16.gguf` (`902,822,048` B) | PLE: `7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49`<br>ViT: `93d26db1c905ea7fe0635cd85ff7622c477b94dc5d6fbe3f9926a14ad123d69a` | `Apache-2.0`. `BF16` PLE is RAM-locked (`--ple-io anon` on `4×4090`, `--ple-io ram` on `2×3090`; `>= 64 GiB` min / `96 GiB+` recommended). |
| 4 | **Optional Runtime LoRA Adapter** | [`jamesarslan/Qwen4-35B-A3B-Pi-Agent-LoRA`](https://huggingface.co/jamesarslan/Qwen4-35B-A3B-Pi-Agent-LoRA) v5.0 (unmodified, scale `0.5`) | `c1c600c2...`, `r=8`, `alpha=16`, `eff_scale=1.0`, `310` dense hooks (`0` routed experts/ViT/MTP), `+0 MiB` VRAM via `STRATA_LORA_STATIC_MERGE_Q8=1` | `Apache-2.0`. **`vis-orth-k32` was NOT loaded** (rejected for text `KL = 1.398`; see [NEGATIVE-RESULTS.md](NEGATIVE-RESULTS.md)). Opt out cleanly by omitting `--lora`. |
| 5 | **Multi-GPU BAR1-P2P Driver Patch** | [`tinygrad/open-gpu-kernel-modules`](https://github.com/tinygrad/open-gpu-kernel-modules) | Enables PCIe BAR1 peer-to-peer DMA on consumer GeForce `2×–4× RTX 4090*` rigs | `MIT` / `GPL-2.0` dual license (stock GeForce drivers disable PCIe P2P). |

### Building `strata-vision` & Preparing `pack-trunk40` from GGUF

`cmake -S engine` builds the text `strata` binary only. Build `strata-vision` from its dedicated CMake project (`terminal/tools/vision/CMakeLists.txt`), and prepare `pack-trunk40/` + `mtp-rt-blk40/` from the 41-block GGUF before launching (full copy-paste commands in [OPERATOR-GUIDE.md](OPERATOR-GUIDE.md#building-strata-vision--preparing-pack-trunk40-from-gguf)):

- **Vision binary:** `cmake -S terminal/tools/vision -B build-vision -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_VISION_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="89;86" -DSTRATA_PORTABLE=OFF && cmake --build build-vision --target strata-vision -j` -> writes `build-vision/bin/strata-vision`.
- **GGUF -> `pack-trunk40` prep:** run `terminal/tools/qwen4_split_gguf.py` (41-block -> 40-block trunk), `terminal/tools/iq_pack.py --compat-bf16` (creates `pack-trunk40/`), `terminal/tools/make_profile.py --no-base --n-layer 40 --n-expert 256` (`expert-profile.bin`), and `terminal/tools/qwen4_mtp_rt.py --experts iq4_nl` (`mtp-rt-blk40/`).

---

## 1. Stock vs. Modded / Reference Environment Matrix

| Dimension | Ada Lovelace (`4× RTX 4090`, `sm_89`) — Stock | Ada Lovelace (`4× RTX 4090`, `sm_89`) — Reference Modded | Ampere (`2× RTX 3090`, `sm_86`) — Stock | Ampere (`2× RTX 3090`, `sm_86`) — Reference Tuned |
| --- | --- | --- | --- | --- |
| **OS & Driver** | Linux, stock GeForce driver (`cudaDeviceCanAccessPeer == 0`; PCIe P2P disabled) | Linux, community-patched `open-gpu-kernel-modules` enabling **`BAR1-P2P`** (`0xF` mesh, `34.93 GB/s` aggregate) + **`gpu_unlock`** (`iommu=pt`) | Windows / Linux stock GeForce driver (`350 W` TDP default) | Windows host + **WSL2 (`WDDM`)**, stock NVIDIA driver (starter `q4ks-2x3090.json`: `--vram-reserve-mib 2500`; archived `agx_2x3090_daily_prod.json`: `--vram-reserve-mib 900 --vram-reserve-later-mib 900 --layer-split 21 --kv-resident 163840`) |
| **Memory Clock (P2)** | `10,501 MHz` effective (stock Micron GDDR6X CUDA P2 state) | **`10,501 MHz`** effective (stock P2; no manual VRAM overclock) | `10,001 MHz` effective (stock Micron GDDR6X CUDA P2 state) | **`10,001 MHz`** effective (stock P2; no manual VRAM overclock) |
| **Power & V/F Policy** | Stock `450 W`/GPU board limit, default fan curve | Active thermal guard targeting `<= 75 °C` core with ramped fan curve and GDDR6X junction monitoring | Stock `350 W`/GPU TDP (high transient spikes on `1000 W` consumer PSU) | **PSU-safe `285 W`/GPU undervolted V/F curve** (tightened from earlier `300 W`/GPU cap for transient headroom) |
| **Host RAM & PLE** | `4 KiB` pages, default `mmap` / disk-backed PLE | **`>= 64 GiB` min (`96 GiB+` recommended)** host RAM, **`2 MiB` Transparent Huge Pages (`THP`)**, **`BF16` PLE RAM-locked** (`--ple-io ram` / `anon`, host swap `< 512 MiB`) | `4 KiB` pages, default `mmap` / disk-backed PLE | **`>= 64 GiB` min (`96 GiB+` recommended)** host RAM (Windows + WSL2 split), **`BF16` PLE RAM-resident** (`--ple-io ram` / `anon`, host swap `< 512 MiB`) |
| **Inter-Host Link** | Standard LAN | Local Linux serving host | Standard LAN | Dedicated **`2.5 GbE` umbilical** between host services (affects API/artifact transfer only, not intra-host GPU token generation) |
| **Thermal Telemetry** | `nvidia-smi` / NVML core & memory telemetry | NVML telemetry with **post-exit cooldown wait** (`5–8 s` after PID exits before polling) to avoid multi-GPU teardown faults | `nvidia-smi` inside WSL2 (omits GDDR6X `Tj`) | WSL2 NVML core telemetry + **Windows-host NVAPI GDDR6X VRAM `Tj` sentinel** |
| **Device Ordering** | Default CUDA fast-first order | `CUDA_DEVICE_ORDER=PCI_BUS_ID` (mandatory) | Default CUDA fast-first order | `CUDA_DEVICE_ORDER=PCI_BUS_ID` (mandatory) |

> **Canonical Hardware, Baseline & Negative-Result Disclosures:**
> - **Daily-Production Profile (`--lora :0.5`, Async L2 Park & Spill Config):** All `v0.2.43-agx` primary `4×4090*` and `2×3090` benchmarks ran the exact sanitized runtime configs archived in [`docs/results/2026-12-30/configs/`](../results/2026-12-30/configs/) (`agx_4x4090_daily_prod.json`, `agx_2x3090_daily_prod.json`; streamlined starter configs live at [`configs/qwen4-35b-a3b-q4ks-4x4090.json`](../../configs/qwen4-35b-a3b-q4ks-4x4090.json) and [`configs/qwen4-35b-a3b-q4ks-2x3090.json`](../../configs/qwen4-35b-a3b-q4ks-2x3090.json)) compiled with `-DSTRATA_WINDOW_MAX_T=32` (upstream CUDA default `auto` = `8`), `--lora :0.5`, `--conversation-spill-*` (configured spill tier; `150K` resume served `100%` from **L2 Host-RAM** with `from SSD = 0`), `STRATA_Q8_PACKED=0`, async park/evict pipeline (`STRATA_PARK_ASYNC_PIPELINE=1`, cutting `131K` back-to-back park latency `275.8 -> 62.9 ms` at `52,032.9 tok/s` engine / `50,529` wall), lazy GPU LoRA delta allocation (`delta_pairs=0` across `6/6` GPUs), and Ada `L2HotArena` (`120/120` shared-expert tensors, `+0 MiB` net VRAM on `4×4090*`). Note mixed-commit serving on `4×4090`: the `cdd77eb1f` `strata` binary ran alongside `terminal/serve/` and `strata-vision` from `0c68f9dc7`.
> - **Upstream `v0.2.42` (`64056e7d7`) Baseline Integrity:** (a) Upstream `terminal/serve/frontend.py:775–776` defaults `ENV_TO_USER = False`; starter configs and `vanilla_4x4090_baseline_high_bg4.json` keep `env_to_user: false`, while archived `agx_4x4090_daily_prod.json`, `agx_2x3090_daily_prod.json`, and `vanilla_2x3090_bg2_pmtp0.json` ran with `env_to_user: true` (this fork adds a local `O(N)` anchor fix to avoid upstream's `O(N^2)` regex backtracking on long prompts without `<env>`). (b) An all-on `43`-flag experimental configuration (`upstream_43_flag_bundle_audit` in `dual_rig_showcase_summary.json`, not an upstream-recommended bundle) caused KL drift (`6/15` top-1 match, `max KL = 2.99`) and ran `13–24%` slower than single-config tuned upstream (`bg=4`, `reasoning_effort=high`), so single-config tuned upstream (`vanilla_4x4090_baseline_high_bg4.json` with `7` env vars on `4×4090*`, `vanilla_2x3090_bg2_pmtp0.json` with `48` env vars / `46` stock flags dumped verbatim on `2×3090`) is used as the stronger, numerically clean baseline. (c) Upstream `v0.2.42` does not engage batched MTP drafting at `c >= 4` (`vanilla_draft_accept_rate = 0.0`), whereas Strata-AGX Stage-0 MTP sustains `54.0%–72.3%`. (d) **KL scope separation:** AGX internal `batch_mtp=1 vs 0` and all-slot `>2K` M-RoPE parity is bit-exact **`KL = 0.0`** on both rigs (`4×4090*`: `78/78` `bmtp`, `72/72` `>2K` M-RoPE, `6/6` greedy32; `2×3090`: `42/42` `bmtp`, `36/36` `>2K` M-RoPE, `6/6` greedy32), whereas 0-LoRA AGX vs. clean Upstream `v0.2.42` (`64056e7d7`) records `57/78` top-1 (`max_kl = 4.7095`, `mean_kl = 0.5969`, `2/6` greedy32) on `4×4090*` and `38/42` (`max_kl = 1.4891`, `mean_kl = 0.3134`, `4/6` greedy32) on `2×3090` from opt-in BF16/IMMA speed flags (on the compact 15-prompt `kl_suite_extended.py` fixture: `15/15` internal `KL = 0.0`, `9/15` / `max_kl = 2.155` vs. upstream `v0.2.42`).
> - **`STRATA_Q8_PACKED=1` Negative Live A/B (`=0` Shipped):** Packed `Q8_0` decode swap buffers regressed live decode on both rigs (`4×4090*`: `-2.64%` `c=1`, `-5.07%` `c=8`, `1,310 MiB` free VRAM cost, `-54.9 tok/s` mixed prefill-decode; `2×3090`: `-7.65%` `c=1`, `748`/`672 MiB` VRAM cost) and remain disabled (`STRATA_Q8_PACKED=0`).
> - **Fairness, Latency & Oversubscription Tradeoffs:** (a) On `4×4090*` mixed prefill-decode (`n=64`), both arms record `verdict=FAIL` against the strict interactive TTFT p95 (`1,500 ms`) and throughput (`280 tok/s`) SLOs; AGX improves mixed prefill-decode throughput `3.07×` and cuts TTFT p95 `-52.8%` while trading `+35.9%` pooled interactive ITL p95 (`24.6` vs. `18.1 ms`). (b) On the 110-request burst storm (`chaos_110`), AGX eliminates `>2 s` stalls (`0` vs. `156`) and cuts overall TTFT p95 `2.10×` while trading lower Jain project fairness (`0.405` vs. `0.951`; agent `0.503` vs. `0.851`) and higher per-class p50 TTFT on `branch`/`warm_delta`/`rehydrate`/`bg_reader`; separately, a 60-second `36`-agent oversubscription probe (`chaos_36agent_60s` on `24` slots, AGX only) recorded `FAIL` (`95/116 ok`, `151.9 tok/s`, Jain `0.732`). (c) On `concurrent_toolcall_mixed` (`n=108` pooled across `c=12/24/36`), AGX cuts pooled p50 TTFT `2.25×` and completes `108/108` tool calls (vs. `105/108` upstream, `0` parse errors) while trading lower Jain fairness at `c=24` (`0.369` vs. `0.738`) and `c=36` (`0.401` vs. `0.980`). (d) On `2×3090`, AGX trades `+22.4%` to `+85.4%` higher ITL p95 at `c >= 4` (`c=4 +71.0%`, `c=8 +85.4%`, `c=12 +65.2%`, sustained `c=12 +22.4%`) for `+39.2%` to `+85.3%` higher decode throughput and `-62.1%` to `-72.4%` lower TTFT; isolated upstream `bg=2` sustained `c=12` measured `768.3 tok/s` vs. `664.58 tok/s` median (`-13.5%`) in the formal 3-rep paired ladder.
> - **NVML Power Lag, Scaling Anomalies & Sensor Caveats:** (a) On `4×4090*`, `8K` (`284 ms`) and `16K` (`443 ms`) prefill bursts finish faster than NVML's `~1 s` power-averaging window (`tok/J` nulled in JSON; use `32K–131K` `>= 740 ms` at `~39.5–40.3 tok/J`), and `c=4` `agx_tok_per_j_pure = 1.163` is `median(tps_i/W_i)` vs. `1.021` ratio-of-medians (`944.4 / 925.28 W`) due to rep-1 wattage ramp (`749.7 W`). (b) Short `16–30 s` `1×–3× RTX 4090` scaling sweeps hit driver `615.71.09` NVML Average Power Draw refresh lag (`tok/J` omitted); `2×4090*` recorded a rep-0 cold prefill spike (`16,610 tok/s` vs. `27,300` median); `3×4090*` (`18 × 262K`) dipped to `min_free_mib = 398 MiB` (`< 600 MiB` target). (c) WSL2 `nvidia-smi` reports `VRAM Tj: N/A` on RTX 3090 (monitored separately via Windows-host NVAPI).

---

## 2. Ada Lovelace Reference Rig (`4× RTX 4090`, `96 GiB` Total VRAM)

- **GPUs & Topology:** `4× NVIDIA RTX 4090` (`24 GiB` GDDR6X each, `72 MiB` L2 cache per GPU, `sm_89`). Cards are addressed in `PCI_BUS_ID` order across a 4-stage pipeline split (`--layer-split 10,21,32 --split-device 3,2,1` on `Q4_K_S`, `24 × 262K` static `--kv q4_0`).
- **BAR1-P2P & `gpu_unlock` Caveat:** Consumer RTX 4090 drivers disable peer-to-peer DMA (`cudaDeviceCanAccessPeer == 0`) by default. Enabling `BAR1-P2P` via community-patched `open-gpu-kernel-modules` (and `gpu_unlock` where applicable) allows direct inter-GPU transfers for stage handoffs. If you run **stock** NVIDIA drivers, disable P2P-only flags (`STRATA_PF_P2P_DIRECT=0`, `STRATA_PF_P2P_PIECED_DMA_CE=0`; note reference `configs/qwen4-35b-a3b-q4ks-4x4090.json` and `agx_4x4090_daily_prod.json` already keep `STRATA_PF_P2P_DIRECT=0` with `STRATA_PF_P2P_PIECED_DMA_CE=1`) and expect higher stage-handoff latency on large prefill chunks and multi-GPU collectives.
- **Clocks & Thermals:** Memory runs at stock CUDA P2 (`10,501 MHz` Micron GDDR6X spec). Sustained runs monitor GPU core temperature (`<= 75 °C` target) and GDDR6X memory temperature under an active fan curve. As a driver stability precaution during multi-GPU teardown, avoid polling `nvidia-smi`/NVML concurrently while a 4-GPU CUDA process is exiting; wait for `/proc/<pid>` to disappear, pause `5–8 s`, and then query telemetry once.
- **`2 MiB` THP & `BF16` PLE:** Configure `2 MiB` Transparent Huge Pages (`madvise` or `always` per host kernel) and verify sufficient free host memory (`>= 64 GiB` min / `96 GiB+` recommended) before launching with `--ple-io ram` (or `anon`). Keeping the `BF16` Per-Layer Embedding table RAM-locked avoids disk latency and preserves output fidelity compared to quantizing the PLE table.

---

## 3. Ampere Reference Rig (`2× RTX 3090`, `48 GiB` Total VRAM, WSL2/WDDM)

- **GPUs & WDDM Reserve:** `2× NVIDIA RTX 3090` (`24 GiB` GDDR6X each, `6 MiB` L2 cache per GPU, `sm_86`). Under Windows + WSL2 (`WDDM`), starter config `configs/qwen4-35b-a3b-q4ks-2x3090.json` keeps `--vram-reserve-mib 2500` on the display GPU, whereas the archived `agx_2x3090_daily_prod.json` benchmark config ran `--vram-reserve-mib 900 --vram-reserve-later-mib 900 --layer-split 21 --kv-resident 163840`.
- **PSU-Safe `285 W` V/F Curve:** Consumer RTX 3090 cards exhibit short power transients above their nominal TDP. Rather than running at stock `350 W` (or uncapped), the reference workstation enforces an undervolted `285 W`/GPU V/F curve (tightened from the `300 W`/GPU cap documented in earlier archival runs in [AMPERE-DUAL-3090.md](AMPERE-DUAL-3090.md)) with stock `10,001 MHz` P2 Micron GDDR6X memory clocks.
- **Host Link & Build Isolation:** Serving traffic and source sync can ride over a dedicated `2.5 GbE` umbilical without interfering with GPU scheduling. Under WSL2 WDDM, stop the running inference server cleanly before compiling CUDA targets or issuing `wsl --shutdown` to avoid driver contention.
- **NVAPI VRAM `Tj` Sentinel:** GDDR6X backplate memory on RTX 3090 cards runs noticeably hotter than the GPU core. Because WSL2 `nvidia-smi` omits memory junction temperature, pair Linux-side monitoring with a Windows-host NVAPI sentinel reading VRAM `Tj` directly.

---

## 4. Opt-In Isolation & Clean-Upstream Baseline Architecture

New `Strata-AGX` engine kernels and serving helpers reside in dedicated `agx/` directories (`engine/src/agx/`, `engine/include/strata/agx/`, `terminal/serve/agx/`, `tools/agx/`), invoked via preprocessor-guarded dispatch hooks across `130+` upstream files (`tools/agx/check_agx_hooks.py`, `0` new CUDA entry-point kernels outside `agx/`).

> **Important Default-ON Disclosure (`STRATA_Q4_OPT` & `env.cpp`):**
> 1. On CUDA `q4_lite` builds (`-DSTRATA_GEOMETRY=q4_lite`), **`STRATA_Q4_OPT` defaults to ON (`=1`)** in `engine/include/strata/core/q4_opt.hpp` (`v == nullptr || v[0] != '0'`); pass `STRATA_Q4_OPT=0` explicitly to turn `q4_lite` fast paths off on the same binary.
> 2. Five runtime flags in `engine/src/agx/env.cpp` default to **`true`**: `STRATA_CONTIG_SNAPSHOT_STREAM_ST`, `STRATA_PLE_VRAM_DISTRIBUTED`, `STRATA_LORA_STATIC_MERGE_Q8`, `STRATA_LORA_FAST_BF16`, and `STRATA_LORA_PROMOTE_Q8` (plus `STRATA_VIT_FP8_FAST_ACCUM=1` when `STRATA_VIT_FP8_TC=1`).
> 3. Therefore, **`STRATA_Q4_OPT=0` is a quick same-binary toggle (`tools/agx_ab_verify.py`), whereas strict clean-upstream A/B comparisons MUST build and run a separate clean `Niko1221/Strata v0.2.42 @ 64056e7d7` checkout binary** (the exact method used for all `docs/results/2026-12-30/` paired tables).

```mermaid
flowchart LR
    REQ["Client Request / CLI Launch"] --> GATE{"Baseline vs. AGX Dispatch\n(Clean Upstream 64056e7d7 Binary\nor Same-Binary STRATA_Q4_OPT=0\nvs. AGX Daily-Prod Config)"}
    GATE -- "Clean Upstream v0.2.42 Checkout\n(or STRATA_Q4_OPT=0 Quick Toggle)" --> UP_SERVE["Upstream Serve Plane\n(terminal/serve/server.py --engine strata)"]
    UP_SERVE --> UP_ENG["Upstream Engine Kernels\n(Niko1221/Strata v0.2.42 Baseline)"]
    UP_ENG --> OUT0["Upstream Baseline Output\n(Verified KL = 0.0 Reference)"]

    GATE -- "Strata-AGX Profile\n(STRATA_Q4_OPT=1 + Opt-In Flags)" --> AGX_SERVE["AGX Serving Helpers\n(terminal/serve/agx/ + config env)"]
    AGX_SERVE --> ARCH{"GPU Arch & Guard Check\n(sm_89 / sm_86, 0-Reg-Spill, Fail-Closed)"}
    ARCH -- "sm_89 (Ada 4090)" --> K89["Ada AGX Kernels\n(engine/src/agx/: FP8 ViT, IMMA, BAR1-P2P)"]
    ARCH -- "sm_86 (Ampere 3090)" --> K86["Ampere AGX Kernels\n(engine/src/agx/: INT8 TC, 6 MiB L2, WDDM-Safe)"]
    ARCH -- "Guard Declined / Fallback" --> UP_ENG
    K89 --> OUT1["AGX Accelerated Output\n(Internal KL = 0.0 / Quality Gates)"]
    K86 --> OUT1
```

---

## 5. Reproducibility & Verification Matrix

Run these repository-native commands to independently verify zero register spills, unit parity, same-binary `STRATA_Q4_OPT=0/1` A/B checks, hardware recipe generation, showcase chart rendering, hook budgets, and public-boundary hygiene:

| Verification Gate | Exact Command | Pass Criterion |
| --- | --- | --- |
| **Build (`4× RTX 4090`, `sm_89`)** | `cmake -S engine -B build-q4lite -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="89" -DCMAKE_CXX_COMPILER=g++-13 -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_SPLIT=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_OWN_CPU_QUANT=ON -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_GEOMETRY=q4_lite -DSTRATA_WINDOW_MAX_T=32 && cmake --build build-q4lite -j` | Clean release build with CUDA + `q4_lite` geometry + `WINDOW_MAX_T=32` |
| **Zero CUDA Register Spills (3 Archives)** | `python3 tools/check_cuda_spills.py build-q4lite/libstrata_kernels.a build-q4lite/libstrata_core.a build-q4lite/libstrata_engine.a` | `0` disallowed `STACK` / `LOCAL` register spills across `sm_86` and `sm_89` |
| **C++/CUDA Unit Parity Suite** | `ctest --test-dir build-q4lite --output-on-failure -R agx_` | `100%` pass (exact integer / `0-ULP` FP reference parity) |
| **Same-Binary `STRATA_Q4_OPT=0` vs. AGX A/B** | `python3 tools/agx_ab_verify.py --config configs/qwen4-35b-a3b-q4ks-4x4090.json --rounds 3` (add `--dry-run` to preview) | Greedy parity match + matched `STRATA_Q4_OPT=0` vs. AGX throughput table *(use a separate clean `64056e7d7` checkout binary for strict upstream A/B)* |
| **Extended Teacher-Forced KL Suite** | `python3 tools/agx/kl_suite_extended.py capture --base-url http://127.0.0.1:8080/v1 --model Qwen4-35B-A3B-Q4_K_S --save cand.json` then `python3 tools/agx/kl_suite_extended.py compare --ref ref.json --cand cand.json` | Subcommands exit `0` (`--url` and `--base-url` are accepted aliases); `KL = 0.0` internal / `batch_mtp` parity (`78/78` on `4×4090*`, `42/42` on `2×3090`; vs. clean upstream `64056e7d7`: `max_kl = 4.7095` on `4×4090*`, `1.4891` on `2×3090`, and `2.155` on the 15-prompt fixture from opt-in BF16/IMMA speed flags) |
| **Hardware Auto-Detect & Recipe Wizard** | `python3 tools/agx_wizard.py --list`, `python3 tools/agx_wizard.py --probe`, and `python3 tools/agx_wizard.py --check-rendered` | All exit `0`; generated `31` files match `configs/agx-profiles.json` |
| **Showcase Chart Renderer** | `python3 scripts/render_showcase_v3.py --help` | Renders `17` PNG assets (`8` dual-theme figures + `1280×640` social preview) and `docs/assets/showcase_manifest.json` from `docs/results/2026-12-30/` |
| **Settings Register, Hooks & Public Boundary** | `python3 tools/settings_register.py --check`, `python3 tools/agx/check_agx_hooks.py`, and `python3 tools/agx/check_public_boundary.py --mode repo --strict` | `0` settings-register drift (`3,091` tracked register entries; `docs/SETTINGS.md` lists human-facing switches), `0` disallowed upstream hooks, `0` privacy/boundary leaks |

### Sanitized Official OSS Benchmark Reproduction (`aiperf`, `evalscope`, `harbor`)

Set `STRATA_URL`, `API_KEY`, and `MODEL_ID` to your local Strata-AGX endpoint (all commands below match [`docs/results/2026-12-30/official_oss_eval_summary.json`](../results/2026-12-30/official_oss_eval_summary.json) verbatim with host-specific paths stripped):

```bash
export STRATA_URL="http://127.0.0.1:8080"
export API_KEY="local"
export MODEL_ID="Swift-Qwen4-35B-A3B-Q4_K_S"

# 1. NVIDIA aiperf==0.14.0 — Concurrent decode (128->512, c=24 on 4x4090 or c=12 on 2x3090)
aiperf profile --endpoint-type chat --streaming --url "$STRATA_URL" --model "$MODEL_ID" --api-key "$API_KEY" \
  --extra-inputs ignore_eos:true --gpu-telemetry pynvml --random-seed 42 \
  --concurrency 24 --request-count 48 \
  --synthetic-input-tokens-mean 128 --synthetic-input-tokens-stddev 0 \
  --output-tokens-mean 512 --output-tokens-stddev 0

# 2. NVIDIA aiperf==0.14.0 — Prompt-heavy decode (2K->256) & Poisson open-loop arrivals (2.0 req/s)
aiperf profile --endpoint-type chat --streaming --url "$STRATA_URL" --model "$MODEL_ID" --api-key "$API_KEY" \
  --extra-inputs ignore_eos:true --gpu-telemetry pynvml --random-seed 42 \
  --concurrency 24 --request-count 48 \
  --synthetic-input-tokens-mean 2048 --synthetic-input-tokens-stddev 0 \
  --output-tokens-mean 256 --output-tokens-stddev 0

aiperf profile --endpoint-type chat --streaming --url "$STRATA_URL" --model "$MODEL_ID" --api-key "$API_KEY" \
  --extra-inputs ignore_eos:true --gpu-telemetry pynvml --random-seed 42 \
  --request-rate 2.0 --request-rate-mode poisson --request-count 32 \
  --synthetic-input-tokens-mean 1024 --synthetic-input-tokens-stddev 0 \
  --output-tokens-mean 256 --output-tokens-stddev 0

# 3. NVIDIA aiperf==0.14.0 — Full-HD (1080p PNG) multimodal vision (c=1 and c=4)
aiperf profile --endpoint-type chat --streaming --url "$STRATA_URL" --model "$MODEL_ID" --api-key "$API_KEY" \
  --extra-inputs ignore_eos:true --gpu-telemetry pynvml --random-seed 42 \
  --concurrency 4 --request-count 8 \
  --synthetic-input-tokens-mean 128 --synthetic-input-tokens-stddev 0 \
  --output-tokens-mean 128 --output-tokens-stddev 0 \
  --image-width-mean 1920 --image-height-mean 1080 \
  --image-width-stddev 0 --image-height-stddev 0 --image-batch-size 1 --image-format png

# 4. evalscope[bfcl,sandbox] — Real multi-turn + live AST BFCL-v4, Docker-sandboxed HumanEval+, & 131K MRCR
evalscope eval --model "$MODEL_ID" --api-url "$STRATA_URL/v1" --api-key "$API_KEY" --eval-type openai_api \
  --datasets bfcl_v4 --dataset-args '{"bfcl_v4":{"subset_list":["live_multiple","live_parallel","live_irrelevance","multi_turn_base","multi_turn_miss_func","multi_turn_miss_param"],"extra_params":{"is_fc_model":true,"underscore_to_dot":true},"filters":{"remove_until":"</think>"}}}' \
  --generation-config '{"temperature":0.0,"max_tokens":4096,"timeout":300}' --seed 42 --eval-batch-size 8 --limit 25

evalscope eval --model "$MODEL_ID" --api-url "$STRATA_URL/v1" --api-key "$API_KEY" --eval-type openai_api \
  --datasets humaneval_plus --dataset-args '{"humaneval_plus":{"filters":{"remove_until":"</think>"}}}' \
  --generation-config '{"temperature":0.0,"max_tokens":8192,"timeout":300}' \
  --seed 42 --eval-batch-size 12 --sandbox '{"enabled":true,"engine":"docker"}'

evalscope eval --model "$MODEL_ID" --api-url "$STRATA_URL/v1" --api-key "$API_KEY" --eval-type openai_api \
  --datasets openai_mrcr --dataset-hub huggingface \
  --dataset-args '{"openai_mrcr":{"dataset_id":"openai/mrcr","extra_params":{"needle_count":[4],"min_context_size":32768,"max_context_size":131072,"tik_enc":"o200k_base"},"filters":{"remove_until":"</think>"}}}' \
  --generation-config '{"temperature":0.0,"max_tokens":2048,"timeout":300}' --seed 42 --eval-batch-size 4 --limit 16

# 5. Laude harbor — Terminal-Bench 2.0 (alphabetical A..F 30-task slice, c=6)
harbor run --dataset terminal-bench@2.0 --agent terminus-2 --model "openai/$MODEL_ID" \
  --agent-kwarg "api_base=$STRATA_URL/v1" --n-concurrent 6
```

---

## 6. Minimum Reproduction Checklist

1. Export `CUDA_DEVICE_ORDER=PCI_BUS_ID` and confirm physical slot mapping (`nvidia-smi -L`).
2. Confirm host driver mode (stock vs. patched `BAR1-P2P` + `gpu_unlock`) and record it alongside any benchmark output.
3. Verify `BF16` PLE file integrity and enough free host RAM (`>= 64 GiB` min / `96 GiB+` recommended) so active swap stays low (`< 512 MiB` cold host swap is normal; active thrashing invalidates latency runs).
4. Record exact memory clock (`10,501 MHz` on 4090 P2 / `10,001 MHz` on 3090 P2), power cap (`W`/GPU), and ambient/core/junction temperatures for both baseline and candidate arms.
5. Run the quality and latency verification steps in [BENCHMARKS.md](BENCHMARKS.md) and [AGENTIC-ENGINEERING.md](AGENTIC-ENGINEERING.md) before comparing throughput across runs.
6. When running strict clean-upstream A/B comparisons against `Niko1221/Strata`, build and serve a **separate clean checkout of `v0.2.42 @ 64056e7d7`** on identical hardware, clocks, and prompt fixtures (reserve `STRATA_Q4_OPT=0` on the AGX binary for fast same-binary sanity toggles), and cite median end-to-end results alongside any peak figures.
