# Third-Party Notices

This repository incorporates or references third-party software, fonts, test fixtures, weights, adapters, and evaluation frameworks. Each component remains governed by its own upstream license. SPDX identifiers are listed where an explicit license file or model-card declaration is verified.

## Upstream Engine & Bundled Notices

| Component | Upstream Source / Repo Path | SPDX / License | Role in Strata-AGX |
| --- | --- | --- | --- |
| **Strata** | `https://github.com/Niko1221/Strata` (`LICENSE`) | `MIT` | Upstream inference engine (zero-GGML release engine), server, CLI, and desktop host |
| **Qwen4-35B-A3B Tokenizer & Protocol Fixtures** | `notices/QWEN4-35B-A3B-APACHE-2.0.txt`, `terminal/tests/data/qwen4/LICENSE-Apache-2.0.txt` | `Apache-2.0` | Small tokenizer and chat-protocol test fixtures from `Qwen/Qwen4-35B-A3B` (full weights not redistributed) |
| **DFlash 2 Drafter Kernels (`tjm8874`)** | `notices/DFLASH2-TJM8874-MIT.txt` | `MIT` | Adapted CUDA DFlash 2 drafter kernels in upstream `engine/src/inkling2/` |
| **Inkling-2-Mini DFlash2 Notice** | `notices/INKLING-2-MINI-DFLASH2-APACHE-2.0.txt` | `Apache-2.0` | Attribution notice for Inco AI / `z-lab` DFlash 2 drafter weights (weights not redistributed) |
| **Strata Tuned DFlash2 Drafter & `nazeshinjite` Q4_0 Selector** | `terminal/data/dflash2-tuned/LICENSE`, `terminal/data/dflash2-tuned/NOTICE.md`, `https://huggingface.co/nazeshinjite/Qwen3.8-Flash-Next-DFlash2-GGUF` | `Apache-2.0` | Attribution and license for Strata's fine-tuned `incoai/Qwen3.8-Flash-Next-DFlash2` drafter pack and `nazeshinjite`'s Q4_0 selector-table layout |

## Vendored Third-Party Components (`engine/third_party/`, Engine Trees & Web/Chart Assets)

| Component | Upstream Source / Repo Path | SPDX / License | Role in Strata-AGX |
| --- | --- | --- | --- |
| **`ggml` / `strata-ggml`** | `engine/third_party/ggml/LICENSE`, `engine/third_party/strata-ggml/LICENSE`, `engine/third_party/strata-ggml/UPSTREAM.md`, `engine/src/quant/UPSTREAM.md` (`llama.cpp` pin `3cf03257f`) | `MIT` | Reference oracle tests, SIMD quant kernel ports (`engine/src/quant/`), and optional `-DSTRATA_OWN_CPU_QUANT=OFF` CPU fallback (not built into release engines) |
| **`strata-gguf-py`** | `engine/third_party/strata-gguf-py/LICENSE`, `engine/third_party/strata-gguf-py/converter/LICENSE`, `engine/third_party/strata-gguf-py/UPSTREAM.md` (`llama.cpp` `gguf-py` pin `3cf03257f`) | `MIT` | Model preparation, conversion, and GGUF inspection Python utilities |
| **`Project Maya` (`mw00/project-maya` & `merbanan/project-maya`)** | `engine/third_party/project-maya/LICENSE`, `engine/third_party/project-maya/NOTICE.md` (`https://github.com/mw00/project-maya`, `feat/glimmer-volta`) | `MIT` | DeepSeek-V4.1 engine port (`engine/src/dsv41/`, `engine/include/strata/dsv41/`, 32 files), Glimmer Volta kernels (`engine/src/glimmer/*`), and `engine/src/inkling2/ink_gguf_loader.h` |
| **`exllamav3` (`turboderp`)** | `engine/third_party/exllamav3/LICENSE`, `engine/third_party/exllamav3/NOTICE.md` (`https://github.com/turboderp-org/exllamav3`) | `MIT` | EXL3 codebooks, trellis window arithmetic, and CPU expert kernel design referenced in `engine/include/strata/dsv41/exl3*` and `engine/src/dsv41/vendor/exl3*` |
| **`gufo`** | `engine/third_party/gufo/LICENSE`, `engine/third_party/gufo/NOTICE.md`, `engine/src/glimmer/hip/LICENSE.gufo` (`https://github.com/gufo-org/gufo`) | `MIT` | Adapted upstream ROCm/gfx11 routed-expert GEMM kernels and Glimmer HIP sources |
| **`libstrix`** | `engine/third_party/libstrix/LICENSE`, `engine/third_party/libstrix/NOTICE.md` (`https://github.com/asf0/libstrix`) | `MIT` (per port commit `5322f1c2b`; see note) | Workgroup LDS barrier idea/wording in `engine/src/prefill/moe_fused_iq.cu` and `engine/src/prefill/moe_pp890.cuh`. Upstream `asf0/libstrix` currently uses `GPL-3.0-only` for its main repo (with `Apache-2.0` exceptions); no `libstrix` source files are vendored |
| **`nemochonk` (`alesha-pro/Strata` & `jesdga95/basalt`)** | `engine/src/nemochonk/NOTICE.md` (`https://github.com/alesha-pro/Strata/tree/mistral5-nano-sm86`, `https://github.com/jesdga95/basalt`) | `MIT` | MXFP4 `sm_86` PRMT/dp4a decode idea (`alesha-pro/Strata`) and expert-grouped FP8 prefill tile design (`jesdga95/basalt`); no source files copied |
| **`sfnx` (`sFNX`)** | `engine/third_party/sfnx/LICENSE`, `engine/third_party/sfnx/NOTICE.md` (`https://github.com/johnfink8/sfnx`) | `MIT` | Upstream split-every-layer engine sources, CPU tests, and draft/route tables |
| **`stb` (`stb_image.h`)** | `engine/third_party/stb/LICENSE`, `engine/third_party/stb/UPSTREAM.md` | `MIT OR Unlicense` | Image decoder for Strata's native vision tower (MIT / Public Domain dual-licensed) |
| **`zstd-dec` (Zstandard)** | `engine/third_party/zstd-dec/LICENSE` (Meta Platforms, Inc.) | `BSD-3-Clause` | Zstandard decompressor used by engine utilities |
| **`dpct` / SYCLomatic** | `engine/sycl/include/dpct/LICENSE.TXT` (`https://github.com/oneapi-src/SYCLomatic`, oneAPI 2025.3) | `Apache-2.0 WITH LLVM-exception` | Vendored Intel oneAPI DPC++ Compatibility Tool helper headers for the SYCL backend |
| **LobeHub Icons** | `docs/media/models/LICENSE` (`https://github.com/lobehub/lobe-icons`) | `MIT` | Small Qwen, Hunyuan, Mistral, Ling, Meta, and DeepSeek model marks in `docs/media/models/` |
| **KaTeX** | `terminal/serve/web/vendor/katex/LICENSE` (`https://katex.org`) | `MIT` | Vendored client-side LaTeX math renderer for the served web chat UI |
| **Outfit** | `terminal/serve/web/fonts/OFL.txt`, `app/host/public/fonts/OFL.txt` (`https://github.com/Outfitio/Outfit-Fonts`) | `OFL-1.1` | Vendored variable UI typeface for the served web chat interface, `docs/media/` figures, and desktop app host (replacing upstream commercial `GTWalsheimPro-*.woff2`) |
| **Inter** | `scripts/showcase_fonts/Inter-OFL.txt` (`https://github.com/rsms/inter`) | `OFL-1.1` | Vendored sans-serif typeface for `scripts/render_showcase_v3.py` showcase chart rendering |
| **JetBrains Mono** | `scripts/showcase_fonts/JetBrainsMono-OFL.txt` (`https://github.com/JetBrains/JetBrainsMono`) | `OFL-1.1` | Vendored monospace typeface for `scripts/render_showcase_v3.py` showcase chart rendering |
| **`dsh-tool-fs-search` Test Fixture** | `app/host/tests/fixtures/dsh-tool-fs-search-LICENSE` (`Copyright (c) 2026 DeepSeek`) | `MIT` | Desktop host regression test fixture (`dsh-tool-fs-search-0.2.1-alpha.3-index.js.fixture`) |
| **`@earendil-works/pi-ai` Test Fixture** | `app/host/tests/fixtures/pi-ai-LICENSE` (`https://github.com/earendil-works/pi/tree/main/packages/ai`, `Copyright (c) 2025 Mario Zechner`) | `MIT` | Desktop host staging-patch regression fixture (`pi-ai-1.1.0-simple-options.js.fixture`) |

## Packaging Notice Templates (`tools/packaging/`)

These plain-text notice files are copied into release packages alongside their corresponding binaries and dynamically linked system/runtime libraries; no runtime binaries or weights are redistributed in git:

| Notice Path | Scope | SPDX / License Terms |
| --- | --- | --- |
| `tools/packaging/dsv41/NOTICE-dsv41.txt` | DeepSeek-V4.1-Flash-1214 engine (`strata-dsv41`) | Official DeepSeek AI model license (weights fetched separately) |
| `tools/packaging/glimmer/NOTICE-glimmer.txt` | Meta Muse-Glimmer 1.5 30B engine (`strata-glimmer`) | `Apache-2.0` + Meta Muse Glimmer 1.5 `USAGE_POLICY.md` (weights fetched separately) |
| `tools/packaging/ling32/NOTICE-ling32.txt` | Ling-3.2-Air engine (`strata-ling32`) & MTP sidecar | `MIT` (MTP layer) / inclusionAI model-card terms (weights fetched separately) |
| `tools/packaging/nemochonk/NOTICE-nemochonk.txt` | NemoChonk-Nano-95B-A7B engine (`strata-nemochonk`) | Mistral 5 Ecosystem Open-Weight License (weights fetched separately) |
| `tools/packaging/notices/*.txt` & `tools/packaging/notices/intel-oneapi/` | Bundled runtime library notices (`intel-oneapi`, `libatomic`, `libgomp`, `libhwloc`, `libz`, `llvm-openmp`, `microsoft-vc-runtime`, `nvidia-cuda-runtime`, `rocm-*`, `strata-static-components`) | Vendor / runtime licenses retained in full per `tools/packaging/notices/` |

## External Unbundled Models, Adapters, Tools & Evaluation Frameworks

| Component | Upstream Source | SPDX / License | Role in Strata-AGX |
| --- | --- | --- | --- |
| **Inspect AI (`inspect-ai`)** | `https://github.com/UKGovernmentBEIS/inspect_ai` | `MIT` | Offline evaluation runner and archive format |
| **Terminal-Bench / Harbor** | `https://www.tbench.ai/` | `Apache-2.0` + upstream dataset terms | Containerized agentic CLI benchmark (`n=30`) |
| **`τ²-bench` (`tau2-bench`)** | `https://github.com/sierra-research/tau2-bench` | `MIT` | Multi-turn telecom/retail/airline agentic benchmark |
| **`AIME 2026` (`math-ai/aime26`)** | `https://huggingface.co/datasets/math-ai/aime26` (`https://matharena.ai/aime26/`) | Upstream dataset / MAA problem terms (external, unbundled) | Competition math evaluation suite (`n=30`) |
| **`0x666c6f/cuda-emulator`** | `https://github.com/0x666c6f/cuda-emulator` | `NOASSERTION` (no explicit license file upstream; external, unbundled) | CPU-side CUDA execution sandbox for TSan pre-silicon verification (not redistributed) |
| **Swift-Qwen4-35B-A3B (`ukisai`)** | `https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B` | `Apache-2.0` (weights not redistributed) | Dec-30 `Q4_K_S` showcase base checkpoint (`Swift-Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf`, SHA-256 `47b07532c358d98bc9ccb444bce8816703465146b3876b0f6b62e51ac9129ee3`, 130-projection attention fine-tune of `Qwen/Qwen4-35B-A3B`) |
| **IST-DASLab / `@mhelcig` GSQ-RCO Quantization** | `https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` | `Apache-2.0` (weights not redistributed) | GSQ-RCO quantization method (`IQ4_XS`/`Q4_K`/`Q3_K`/`Q2_K`) and archival 3-bit packs. Note: stock `ISTA-DASLab` `Q4_K_S` Shard 1 (`1176f80cdc04a581ce8490405217ee98112fd96fec488d02d8bd6d4f4390f374`) was **not** the file used in the Dec-30 showcase (`ukisai` `47b07532...` ran instead) |
| **Qwen4-35B-A3B `BF16` PLE & Vision Projector** | Alibaba Cloud / QwenLM (`Qwen/Qwen4-35B-A3B`, `Qwen3.8-Flash-Next`) | `Apache-2.0` (`Qwen4-35B-A3B`, weights not redistributed) | `Qwen4-35B-A3B-ngram-BF16.gguf` (`7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49`, RAM-locked) and `mmproj-Qwen4-35B-A3B-BF16.gguf` (`93d26db1c905ea7fe0635cd85ff7622c477b94dc5d6fbe3f9926a14ad123d69a`) |
| **Pi-Agent LoRA v5.0 (`jamesarslan`)** | `https://huggingface.co/jamesarslan/Qwen4-35B-A3B-Pi-Agent-LoRA` | `Apache-2.0` (not bundled) | Optional runtime LoRA loaded unmodified at scale `0.5` (`r=8, alpha=16`, `eff_scale=1.0`, `310` dense hooks, `+0 MiB` static merge via `STRATA_LORA_STATIC_MERGE_Q8=1`; `vis-orth-k32` was NOT loaded; opt out by omitting `--lora`) |
| **`tinygrad/open-gpu-kernel-modules`** | `https://github.com/tinygrad/open-gpu-kernel-modules` | `MIT` / `GPL-2.0` (external host kernel driver, not bundled) | Community BAR1-P2P kernel driver patch enabling PCIe peer-to-peer DMA on consumer multi-GPU GeForce RTX 4090 hosts (`2×-4× RTX 4090*`) |
| **OMP LoRA (`wolfiesch`)** | `https://huggingface.co/wolfiesch/Qwen4-35B-A3B-omp-v3-lora` | `Apache-2.0` | Pre-screened optional LoRA adapter (not bundled, not loaded in prod) |
| **Pi-Hermes Concise LoRA (`dymoo`)** | `https://huggingface.co/dymoo/Qwen4-35B-A3B-Pi-Hermes-Concise-LoRA` | `Apache-2.0` | Pre-screened optional LoRA adapter (not bundled, not loaded in prod) |

No full model weights, LoRA safetensors, or private evaluation datasets are redistributed inside this repository. All product names, logos, and brands are property of their respective owners.
