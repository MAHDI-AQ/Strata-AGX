# Attribution

`Strata-AGX` is an opt-in multi-GPU Ada Lovelace (`sm_89`) and Ampere (`sm_86`) performance fork built on open-source research, engines, quantization formats, adapters, and evaluation frameworks.

## Upstream Engine

- **[Niko1221/Strata](https://github.com/Niko1221/Strata)** (MIT License) — Core C++/CUDA/HIP/SYCL/Metal inference engine, Python OpenAI/Anthropic-compatible serving plane, desktop host, and terminal CLI. Strata-AGX preserves upstream defaults when opt-in flags are disabled (`STRATA_Q4_OPT=0`).

## Models, Quantizations & Adapters

- **Alibaba Cloud / Qwen Team (`Qwen4-35B-A3B` & `Qwen3.8-Flash-Next`)** — Base hybrid Gated DeltaNet + Qwen Sparse Attention Mixture-of-Experts model architectures and official BF16 weights.
- **ISTA-DASLab (`GSQ-RCO` GGUF Quantizations)** — Non-uniform gradient-based search quantization (GSQ) and residual-calibration optimization (RCO) formats (`IQ3_XXS`, `Q3_K_XXS`, `IQ3_S`) and published retention baselines ([GSQ arXiv:2604.18556](https://arxiv.org/abs/2604.18556), [RCO arXiv:2605.00649](https://arxiv.org/abs/2605.00649)).
- **Community LoRA Adapters (Apache-2.0):**
  - `jamesarslan/Qwen4-35B-A3B-Pi-Agent-LoRA` — Primary tool-calling / irrelevance-refusal LoRA selected by empirical pre-screen (`408/549`).
  - `wolfiesch/Qwen4-35B-A3B-omp-v3-lora` — Screened coding-agent LoRA (`404/549`).
  - `dymoo/Qwen4-35B-A3B-Pi-Hermes-Concise-LoRA` — Screened concise think-preserving LoRA (`404/549`).

## Evaluation & Benchmarking Frameworks

- **[UK AISI Inspect AI (`inspect-ai`)](https://github.com/UKGovernmentBEIS/inspect_ai)** (MIT License) — Offline evaluation orchestration, task runners, and `.eval` archive logging.
- **[Harbor / Terminal-Bench 2.0](https://www.tbench.ai/)** — Containerized multi-turn CLI software engineering evaluation harness (`n=30` live Docker task suite).
- **Benchmark Datasets:** `GPQA-Diamond`, `MMLU-Pro`, `LiveBench Reasoning`, `AIME 2025`, `HMMT Feb 2025`, `HumanEval+`, `LiveCodeBench`, `Aider Polyglot`, `LoCoDiff`, `BFCL v3`, `MRCR`, `RULER`, `BIG-Bench Hard`, `MultiPL-E`, `GraphWalks`, and `BABILong`.

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for license summaries and trademark notices.
