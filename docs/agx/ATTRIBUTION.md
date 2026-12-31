# Attribution

`Strata-AGX` is an opt-in multi-GPU Ada Lovelace (`sm_89`) and Ampere (`sm_86`) performance fork built on open-source research, engines, kernel libraries, quantization formats, adapters, and evaluation frameworks.

## Upstream Engine & Direct Forks

- **[Niko1221/Strata](https://github.com/Niko1221/Strata)** (`MIT`) - Upstream C++/CUDA/HIP/SYCL/Metal inference engine (zero-GGML release engine), Python OpenAI/Anthropic-compatible serving plane, desktop host, and terminal CLI. `v0.2.42-agx` is pinned to upstream `v0.2.42` (`64056e7d7`; note that upstream `Strata v0.2.45` shipped December 29, 2026) and maintains verified `KL = 0.0` unflagged parity when opt-in AGX switches are disabled.
- **[`mw00/project-maya`](https://github.com/mw00/project-maya)** & **[`merbanan/project-maya`](https://github.com/merbanan/project-maya)** (`MIT`) - DeepSeek-V4.1 engine port (`engine/src/dsv41/`), Glimmer Volta kernels (`engine/src/glimmer/`), and `engine/src/inkling2/ink_gguf_loader.h` (see `engine/third_party/project-maya/NOTICE.md`).
- **[`alesha-pro/Strata`](https://github.com/alesha-pro/Strata)** (`MIT`) - Looped `Qwen3.8-Flash-Next` checkpoint/CUDA integration, `qwen4-opt` fused speedups referenced in upstream Strata's `q4_lite` lineage, and `mistral5-nano-sm86` MXFP4 decode ideas referenced in `engine/src/nemochonk/NOTICE.md`.
- **[`jesdga95/basalt`](https://github.com/jesdga95/basalt)** (`MIT`) - Expert-grouped FP8 prefill tile design referenced in `engine/src/nemochonk/NOTICE.md`.
- **[`chenwainuo/qwen4_fast`](https://github.com/chenwainuo/qwen4_fast)** (`Apache-2.0`) - `Qwen4` prefill/decode optimization and QSA sparse indexer technique references.
- **[`RadixArk/Qwen4-35B-A3B-Dflash2`](https://github.com/RadixArk/Qwen4-35B-A3B-Dflash2)** (`Apache-2.0`) - `Qwen4` speculative drafting and MoE serving technique references.
- **[`lxe/inference-optimization`](https://github.com/lxe/inference-optimization)** (`CC0-1.0`) - Public-domain LLM inference optimization technique corpus.

## Kernel Libraries, Serving Engines & Systems References

- **[NVIDIA CUTLASS / CuTe](https://github.com/NVIDIA/cutlass)** - Tensor Core MMA/layout abstractions, tiling conventions, and pipeline design patterns.
- **[FlashAttention](https://github.com/Dao-AILab/flash-attention)** & **[FlashInfer](https://github.com/flashinfer-ai/flashinfer)** - IO-aware attention, split-KV decoding with LSE merging, and paged-KV scheduling ideas.
- **[`FlashQLA` / `FLA` (`flash-linear-attention`)](https://github.com/fla-org/flash-linear-attention)** - Chunkwise linear-attention / Gated DeltaNet (`GDN`) recurrence formulations and fused chunked prefill kernel design patterns.
- **[vLLM](https://github.com/vllm-project/vllm)** & **[SGLang](https://github.com/sgl-project/sglang)** - Serving-plane concepts including prefix caching, chunked prefill, batch scheduling, and `sgl-kernel` naming conventions.
- **[llama.cpp (`ggml-cuda`)](https://github.com/ggml-org/llama.cpp)** - Quantized block layouts (`Q4_K_S`, `Q6_K`, `Q8_0`, i-quants), `mmvq`/`mmq` regime splits, and consumer-GPU inference engineering patterns.
- **[Marlin](https://github.com/IST-DASLab/marlin)** - Weight-only mixed-precision Tensor Core GEMM dequantization and repacking techniques.
- **[`exllamav3` (`turboderp`)](https://github.com/turboderp-org/exllamav3)** (`MIT`) - EXL3 codebooks, trellis window arithmetic, and CPU expert kernel design (see `engine/third_party/exllamav3/NOTICE.md`).
- **[DeepGEMM](https://github.com/deepseek-ai/DeepGEMM)** - Fine-grained scaling and low-precision GEMM kernel design references.
- **Speculative Decoding Research (`EAGLE`, `EAGLE-2/3`, `DFlash` / `DFlash2`)** - Multi-token prediction and draft-verify speculative decoding designs informing the engine's opt-in speculative paths (including upstream `tjm8874` DFlash 2 kernels, `Inco AI` / `z-lab` drafter weights, and `nazeshinjite`'s Q4_0 selector-table layout).
- **[`oneapi-src/SYCLomatic` (`dpct`)](https://github.com/oneapi-src/SYCLomatic)** (`Apache-2.0 WITH LLVM-exception`) - Vendored helper headers for the SYCL backend (`engine/sycl/include/dpct/LICENSE.TXT`).
- **[LobeHub Icons](https://github.com/lobehub/lobe-icons)** (`MIT`) - Model-family marks in `docs/media/models/`.
- **[`tinygrad/open-gpu-kernel-modules`](https://github.com/tinygrad/open-gpu-kernel-modules)** (`MIT` / `GPL-2.0`) - Community BAR1-P2P patches on NVIDIA's open-source kernel driver modules enabling peer-to-peer DMA on consumer multi-GPU GeForce RTX 4090 hosts (`2×-4× RTX 4090*`).

## Verification, Profiling & Engineering References

- **[`0x666c6f/cuda-emulator`](https://github.com/0x666c6f/cuda-emulator)** - External (unbundled) CPU-side CUDA execution and fiber-barrier sandbox used for TSan-instrumented shared-memory and `cp.async` race checks before GPU runs.
- **[`aktor-lab/cuda-xray`](https://github.com/aktor-lab/cuda-xray)** - Offline SASS/PTX compiler inspection and kernel bottleneck analysis workflows.
- **[`RitOnchain/llm-inference-engineering`](https://github.com/RitOnchain/llm-inference-engineering)** - First-principles roofline, memory-hierarchy, quantization, and serving-engine engineering handbook.

## Canonical `v0.2.42-agx` Benchmark Stack Provenance (`2026-12-30` `Q4_K_S` Showcase)

Every published `v0.2.42-agx` `Q4_K_S` benchmark and paired evaluation ran the exact five external artifacts listed below (none are redistributed in this repository):

| # | Component | Exact Artifact / Source | SHA-256 Prefix / Specs | License & Usage Notes |
| --- | --- | --- | --- | --- |
| 1 | **Base Checkpoint (`Q4_K_S` Trunk + `blk.40` MTP)** | [`ukisai/Swift-Qwen4-35B-A3B`](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B) (`Q4_K_S-00001-of-00002.gguf`, `20,924,383,488` B) | `47b07532c358…` | `Apache-2.0` - 130-projection attention fine-tune of `Qwen/Qwen4-35B-A3B` for shorter reasoning, quantized via IST-DASLab GSQ-RCO. Used identically in both Strata-AGX and Vanilla arms. |
| 2 | **Quantization Method (`GSQ-RCO`)** | **IST-DASLab** (IST Austria) & `@mhelcig` ([GSQ arXiv:2604.18556](https://arxiv.org/abs/2604.18556), [RCO arXiv:2605.00649](https://arxiv.org/abs/2605.00649)) | `4.50 bpw` mixed K-quant (`IQ4_XS` / `Q4_K` / `Q3_K` / `Q2_K`) | `Apache-2.0`. **Important distinction:** stock [`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) Shard 1 (`20,924,383,520` B, `1176f80cdc04…`) is **NOT** the file used in the Dec-30 `Q4_K_S` showcase (which used row 1 `47b07532c358…`). |
| 3 | **`BF16` PLE Shard & Vision Projector** | `Qwen/Qwen4-35B-A3B` (`ngram-BF16.gguf`, `40,960,917,696` B) + `mmproj-BF16.gguf` (`902,822,048` B) | PLE: `7acac59cc1bc…`<br>ViT: `93d26db1c905…` | `Apache-2.0` (see `notices/QWEN4-35B-A3B-APACHE-2.0.txt`). `BF16` PLE is RAM-locked (`--ple-io ram` / `anon`) on all production runs (`>= 64 GiB` host RAM min, `96 GiB+` recommended). |
| 4 | **Optional Runtime LoRA Adapter** | [`jamesarslan/Qwen4-35B-A3B-Pi-Agent-LoRA`](https://huggingface.co/jamesarslan/Qwen4-35B-A3B-Pi-Agent-LoRA) v5.0 (unmodified, loaded at scale `0.5`) | `c1c600c2…` (prefix), `r=8`, `alpha=16`, `eff_scale=1.0`, `310` dense hooks (`0` routed experts/ViT/MTP) | `Apache-2.0`; `+0 MiB` VRAM via `STRATA_LORA_STATIC_MERGE_Q8=1`. **`vis-orth-k32` was NOT loaded** (rejected for text `KL = 1.398`; see [NEGATIVE-RESULTS.md](NEGATIVE-RESULTS.md)). Opt out cleanly by omitting `--lora`. |
| 5 | **Multi-GPU BAR1-P2P Driver Patch** | [`tinygrad/open-gpu-kernel-modules`](https://github.com/tinygrad/open-gpu-kernel-modules) | Enables PCIe BAR1 peer-to-peer DMA on consumer GeForce `2×-4× RTX 4090*` rigs | `MIT` / `GPL-2.0` dual license (stock GeForce drivers disable PCIe P2P; see [HARDWARE-AND-REPRODUCIBILITY.md](HARDWARE-AND-REPRODUCIBILITY.md)). |

<details><summary><b>Full 64-character SHA-256 checksums</b></summary>

```text
# Row 1 - Swift-Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf (20,924,383,488 B, showcase file)
47b07532c358d98bc9ccb444bce8816703465146b3876b0f6b62e51ac9129ee3

# Row 2 (comparison only, NOT used in Dec-30 showcase) - ISTA-DASLab stock Shard 1 (20,924,383,520 B)
1176f80cdc04a581ce8490405217ee98112fd96fec488d02d8bd6d4f4390f374

# Row 3a - Qwen4-35B-A3B-ngram-BF16.gguf (40,960,917,696 B)
7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49

# Row 3b - mmproj-Qwen4-35B-A3B-BF16.gguf (902,822,048 B)
93d26db1c905ea7fe0635cd85ff7622c477b94dc5d6fbe3f9926a14ad123d69a

# Row 4 - jamesarslan/Qwen4-35B-A3B-Pi-Agent-LoRA v5.0 (verified prefix recorded in summary JSON)
c1c600c2...
```

</details>

## Additional Models, Archival Quantizations & Screened Adapters

- **Alibaba Cloud / Qwen Team (`Qwen4-35B-A3B` & `Qwen3.8-Flash-Next`)** - Base hybrid Gated DeltaNet + Qwen Sparse Attention Mixture-of-Experts model architectures and official `BF16` weights (`Apache-2.0` for `Qwen4-35B-A3B`, see `notices/QWEN4-35B-A3B-APACHE-2.0.txt`).
- **Archival 3-Bit `GSQ-RCO` GGUFs (`2026-12-21` / `2026-12-22` Study):** `IQ3_XXS`, `Q3_K_XXS`, and `IQ3_S` packs quantized by ISTA-DASLab and `@mhelcig` (see [archive/ARCHIVAL-3BIT-STUDY-2026-12.md](archive/ARCHIVAL-3BIT-STUDY-2026-12.md)).
- **Other Pre-Screened Community LoRA Adapters (`Apache-2.0`, not loaded in daily production):**
  - `wolfiesch/Qwen4-35B-A3B-omp-v3-lora` - Screened coding-agent LoRA (`404/549`).
  - `dymoo/Qwen4-35B-A3B-Pi-Hermes-Concise-LoRA` - Screened concise think-preserving LoRA (`404/549`).

## Evaluation & Benchmarking Frameworks

- **[UK AISI Inspect AI (`inspect-ai`)](https://github.com/UKGovernmentBEIS/inspect_ai)** (`MIT`) - Offline evaluation orchestration, task runners, and `.eval` archive logging.
- **[Harbor / Terminal-Bench 2.0](https://www.tbench.ai/)** - Containerized multi-turn CLI software engineering evaluation harness (`n=30` live Docker task suite).
- **[`AIME 2026` (`math-ai/aime26`)](https://matharena.ai/aime26/)** & **[`τ²-bench` (`sierra-research/tau2-bench`)](https://github.com/sierra-research/tau2-bench)** - Competition math (`n=30`) and multi-turn telecom/retail/airline tool-use agentic evaluation suites.
- **Additional Benchmark Datasets:** `GPQA-Diamond`, `MMLU-Pro`, `LiveBench Reasoning`, `AIME 2025`, `MATH-500`, `HMMT Feb 2025`, `HumanEval+`, `LiveCodeBench`, `Aider Polyglot`, `LoCoDiff`, `BFCL v4` / Multi-Turn, `MRCR`, `RULER`, `BIG-Bench Hard`, `MultiPL-E`, `GraphWalks`, and `BABILong`.

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for license summaries, vendored third-party components, and trademark notices.
