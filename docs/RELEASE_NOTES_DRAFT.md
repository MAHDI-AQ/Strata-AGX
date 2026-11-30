# Release Notes Draft: `v0.2.16-agx`

**Tag:** `v0.2.16-agx`  
**Base:** Upstream [`Niko1221/Strata`](https://github.com/Niko1221/Strata) `v0.2.16` (engine `0.1.62`, zero-GGML) — jumping from `v0.1.40`  
**Verified Commit:** `8b162d96c130e322364f4d0bbe56597beb0dddb0` (`5/5` CI green)

---

## Highlights (v0.1.40 → v0.2.16-agx)

`Strata-AGX` brings upstream's zero-GGML `v0.2.16` modular architecture (`engine/`, `terminal/`, `app/`) together with a full suite of **opt-in** NVIDIA Ada Lovelace (`sm_89`) multi-GPU, FP8 prefill, QSA-KV, EN+AR speculative decoding, and `O(delta)` cohort-batching optimizations. Default upstream execution remains byte-identical (`Suite A KL_mean = 0.00000`, `top1 = 100.00%`) when opt-in flags are unset.

### Key Performance & Reliability Gains (`4× RTX 4090` `sm_89`, `Qwen3.8-Flash-Next IQ3_S`, `8×512k`)

- **36×–99× Agentic Turn Throughput vs. Historical Nov-25 Vanilla:**
  - `burst65`: `11.74` → **`423.15` turns/min** (`427.28 ms` warm TTFT p50 / `560.07 ms` p95, `16/16` needles)
  - `burst196`: `3.88` → **`386.62` turns/min** (`390.54 ms` warm TTFT p50 / `585.71 ms` p95, `16/16` needles)
  - `262K` Concurrent Decode (`SD_r262144_c4`): **`536.95`–`559.11 tok/s`** aggregate decode
- **Zero-Sleep Cohort Batch Admission (`STRATA_BATCH_ADMIT_WAKE=1`):** Event-driven `_ctl_seq` + `slot_cv` wakeup and pair-scheduled `run_batch_slots` (`max_super` up to `1024`), cutting `BADMIT batch_p50` by `-6.9%` to `-25.3%` and `cohort_65k` TTFT p50 by `-6.6%` to `-24.1%`.
- **VRAM-Resident Layer-Major Prefill & Ragged GDN (`STRATA_LM_STAGE_R_VRAM=1`, `STRATA_LM_RESIDENT_GPU_GROUP=1`, `STRATA_LM_BATCH_DENSE_PROJS=1`):** Keeps interior stage residuals in VRAM, groups MoE routing on GPU, batches LM dense projections across slots, and fuses multi-slot GDN across `36/48` layers (`864 → 144` kernel launches).
- **4-GPU Parallel Park/Restore (`STRATA_PARALLEL_STAGE_PARK=1`) & Graph Priority Guard (`STRATA_GRAPH_PRIO=1`):** Concurrent 4-GPU `O_DIRECT` conversation checkpointing plus mixed-priority-gated CUDA graph instantiation (`cuGraphExecDestroy` crash fix).
- **MTP Speculative Decoding (`49,281`-token EN+AR Draft Vocab):** Cuts draft head weight read from `98.7 MiB` to `67.7 MiB` per step while preserving English (`0.5356`) and Arabic (`0.5347`) acceptance.
- **`Gemm::fp8` `Xid 31` Fix (`STRATA_PF_FP8_PAD_ALIGN16=1`) & `BatchGuard` Hardening:** 16-aligned `T_pad` + trailing buffer guards, `on_chunk`/`on_stage_chunk` stage isolation, and `mtp.prefill` synchronization (`0` Xids, `0` `compute-sanitizer memcheck` errors).

### Quality & Parity Verification
- `Suite A`: `16/16 PASS` (`KL_mean = 0.00000`, `KL_max = 0.00000`, `dPPL = +0.000%`, `top1 = 100.00%`)
- `Challenge-20`: `19/20` (`95.0%`, `new_8 = 8/8`, `0` compile errors; `20/20` on `68a82a3d6`)
- `EvalPlus`: `12/12` (`100%` on `68a82a3d6`)
- `lm_kernels_parity`: `5/5` (`max_abs = 0.00e+00`) · `check_cuda_spills.py`: `0` disallowed · `5/5` CI checks green
