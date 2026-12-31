# Agentic Engineering & Verification Methodology

`Strata-AGX` is developed with a structured, multi-agent workflow paired with deterministic CPU, pre-silicon, numerical, and CI gates. This document explains how changes are researched, verified, and promoted so external readers can evaluate the engineering process alongside the code.

---

## 1. Separation of Read-Only Research & Serialized Hardware Execution

Work is separated into two distinct operational tracks so exploratory research cannot mutate production serving rigs:

- **Read-Only Research & Pre-Silicon Qualification:** Analyzes bottlenecks (end-to-end `ms/%` attribution and roofline bounds), inspects compiled PTX/SASS (`cuobjdump`/`nvdisasm`), checks existing upstream switches and open-source libraries before writing custom kernels, and gates CUDA proposals on CPU-only verification before they enter the ready queue.
- **Serialized Hardware Execution & Measurement:** Claims queued items, compiles and stages binaries off-GPU whenever possible to avoid idle GPU bubbles, holds an exclusive lock around the single runtime mutator per rig, executes matched A/B measurements with identical baselines, and submits evidence for independent review. Authors do not self-approve completed changes.

---

## 2. Pre-Silicon CPU Warp & TSan Simulation

Before queueing a new or modified CUDA kernel on physical GPUs, kernels pass through CPU-only static and functional checks designed to catch out-of-bounds reads, barrier misuse, and shared-memory races quickly:

1. **Offline Compiler & SASS Forensics:** Compile with `nvcc`/`ptxas` and inspect register counts, shared-memory usage, and local stack spills (`STACK` / `LOCAL` = `0` target on hot kernels) via `cuobjdump` / `nvdisasm` and [`aktor-lab/cuda-xray`](https://github.com/aktor-lab/cuda-xray) heuristics.
2. **ASan/UBSan Functional Warp Simulation:** Execute kernel math and indexing logic on CPU under AddressSanitizer and UndefinedBehaviorSanitizer to verify tail-tile bounds, alignment, warp active masks, shared-memory bank conflicts, and numerical agreement (including negative controls designed to fail when bugs are injected).
3. **Fiber-Barrier & TSan Race Detection:** Run targeted kernels under the external (unbundled) [`0x666c6f/cuda-emulator`](https://github.com/0x666c6f/cuda-emulator) CPU sandbox with ThreadSanitizer instrumentation to check byte-level `cp.async`/shared-memory hazards and barrier schedules across multiple thread-scheduling permutations.

Passing pre-silicon checks does not replace real-GPU testing (`compute-sanitizer` and matched hardware A/B runs); it filters out obvious correctness and register-spill regressions before tying up hardware.

---

## 3. Three-Tier Quality & Verbosity Gates

Token-level speedups are rejected if they degrade intelligence, long-context retrieval, tool calling, or response conciseness. Changes are gated across three tiers (thresholds codified in `docs/results/2026-12-30/inspect10_paired_summary.json` under `verbosity_gate_reference`):

| Tier | Cadence | Primary Gate | Core Verdict |
| --- | --- | --- | --- |
| **Tier 1** | Every A/B arm | `KL = 0.0` + `15/15` guard + vision/burst + chaos | Pass/fail gate before recording throughput |
| **Tier 2** | Per wave | `507`-item `inspect-ai` accuracy + thinking ratchets | Blocks stacking on regression |
| **Tier 3** | Release cutover | Dual-rig `evalscope[bfcl,sandbox]` 12-bench suite | Required on both `sm_89` and `sm_86` |

- **Tier 1 (Per Arm):** Exact/near-exact logit parity (`KL = 0.0` on `15/15` short + `6/6` long-context prompts), `15/15` regression guard, vision sanity (`12/12` FHD on `sm_89`) / concurrent burst isolation (`72/72`, `0` leaks on `sm_86`), and chaos checks (`0` bleed, `0` canary hits, `0` unclosed `<think>` tags, `0` tool-parse errors).
- **Tier 2 (Per Wave):** Full `507`-item `inspect-ai` suite checking both **accuracy** (`mean_acc >= 76.5%`, `>= base - 1.5 pp`; domain floors `inspect_bfcl_multiturn_fast >= 0.9800`, `inspect_tool_recovery_fast >= 0.7200`, `inspect_mrcr_fast >= 0.8125`, `inspect_gpqa_fast >= 0.8000`) and **thinking-length ratchets** (`reasoning_p50 <= 160` and `<= +15%`, `reasoning_p95 <= 3,450` and `<= +10%`, `reasoning_total <= +12%`, `think/output <= 0.85`, `unclosed_think == 0`).
- **Tier 3 (Dual-Rig Promotion):** Parallel official `evalscope[bfcl,sandbox]` 12-benchmark suites on **both** `sm_89` (`4× RTX 4090`) and `sm_86` (`2× RTX 3090`), plus paired adapter evaluations whenever LoRA weights or scales change (historical `Inspect10` retained in `inspect10_paired_summary.json`).

Where sample sizes permit, head-to-head quality comparisons report exact denominators `(n=...)` alongside Wilson 95% CIs and exact two-sided McNemar / Benjamini-Hochberg FDR tests (see [QUALITY-LIFT.md](QUALITY-LIFT.md) and [BENCHMARKS.md](BENCHMARKS.md)).

---

## 4. Local Pre-Push CI Parity Workflow

Public GitHub Actions is treated as a final verification step, never an iterative scratchpad:

1. Changes are validated locally using `tools/agx/local_ci_mirror.py` (documented in [CONTRIBUTING-CI.md](CONTRIBUTING-CI.md)).
2. A clean `git archive` snapshot is streamed into an isolated Linux container (`Ubuntu 24.04`, Python `3.12`, Node `22`) launched by `local_ci_mirror.py` with `--rm -i --network=none --tmpfs /work:rw,exec,size=1g` (optional host wrappers may layer additional CPU/RAM limits) so Linux case-sensitivity, Python `3.12` syntax, executable bits, docs/settings drift, and unit tests match CI before pushing.
3. `tools/agx/check_public_boundary.py` (`--mode repo --strict` locally; `--mode push --base <base> --head <head> --strict` for push/PR checks) scans tracked files, diffs, PR titles, and branch names to block private identifiers, oversized/contaminated `AGENTS.md`, missing showcase assets, or unapproved workflow changes; `tools/agx/check_agx_hooks.py` enforces upstream hook budgets and zero new CUDA entry-point kernels outside `agx/`.
4. Only commits with passing local parity checks and a SHA-256-bound receipt are pushed to public PR branches, and release tags are placed exclusively on merged `main` commits.

---

## 5. Naming & Backward-Compatibility Discipline

New CUDA kernels, host dispatchers, files, and `STRATA_*` flags follow standard ML-systems naming (matching `CUTLASS`, `FlashInfer`, `vLLM`, `SGLang`, and `llama.cpp` conventions): names describe what the code actually executes on silicon (e.g., actual SMEM stage count and cache instruction semantics), without codenames, internal ticket identifiers, or unanchored version suffixes. Where legacy flag names remain in existing configurations, they are kept for backward compatibility during a 1-release dual-read deprecation cycle while [NAMING-MIGRATION.md](NAMING-MIGRATION.md) documents the complete Wave-1 migration map and underlying silicon behavior.

---

## 6. Negative-Results Discipline

Every rejected optimization explored during this work (**`42`** numbered campaigns + **`9`** related single-knob / speculative-depth rejections = **`51`** total engine levers, plus rejected LoRA adapter variants such as `vis-orth-k32`) is cataloged by physical root cause in [NEGATIVE-RESULTS.md](NEGATIVE-RESULTS.md).
