# Third-Party Notices

This repository incorporates or references third-party software, weights, adapters, and evaluation frameworks. Each component remains governed by its own upstream license.

| Component | Upstream Source | License | Role in Strata-AGX |
| --- | --- | --- | --- |
| **Strata** | `https://github.com/Niko1221/Strata` | MIT License | Upstream inference engine, server, CLI, and desktop host |
| **Inspect AI** | `https://github.com/UKGovernmentBEIS/inspect_ai` | MIT License | Offline evaluation runner and archive format |
| **Terminal-Bench / Harbor** | `https://www.tbench.ai/` | Apache-2.0 / upstream dataset terms | Containerized agentic CLI benchmark (`n=30`) |
| **Qwen4-35B-A3B / Qwen3.8-Flash-Next** | Alibaba Cloud / QwenLM | Upstream Qwen license (weights not redistributed here) | Evaluated base models |
| **ISTA-DASLab GSQ-RCO GGUFs** | `https://huggingface.co/ISTA-DASLab` | Upstream model/quant terms (weights not redistributed here) | Quantized evaluation packs |
| **Pi-Agent LoRA (`jamesarslan`)** | `https://huggingface.co/jamesarslan/Qwen4-35B-A3B-Pi-Agent-LoRA` | Apache-2.0 | Optional runtime LoRA adapter (not bundled) |
| **OMP LoRA (`wolfiesch`)** | `https://huggingface.co/wolfiesch/Qwen4-35B-A3B-omp-v3-lora` | Apache-2.0 | Pre-screened optional LoRA adapter (not bundled) |
| **Pi-Hermes Concise LoRA (`dymoo`)** | `https://huggingface.co/dymoo/Qwen4-35B-A3B-Pi-Hermes-Concise-LoRA` | Apache-2.0 | Pre-screened optional LoRA adapter (not bundled) |
| **Instrument Sans** | `https://github.com/Instrument/instrument-sans` | SIL Open Font License 1.1 (`scripts/showcase_fonts/InstrumentSans-OFL.txt`) | Vendored sans-serif typeface for showcase chart rendering |
| **IBM Plex Mono** | `https://github.com/IBM/plex` | SIL Open Font License 1.1 (`scripts/showcase_fonts/IBMPlexMono-OFL.txt`) | Vendored monospace typeface for showcase chart rendering |

No model weights, LoRA safetensors, or private evaluation datasets are redistributed inside this repository. All product names, logos, and brands are property of their respective owners.
