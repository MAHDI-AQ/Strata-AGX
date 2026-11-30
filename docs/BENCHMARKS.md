# Strata-AGX Benchmark & Qualification History

All runs below were measured on `4× RTX 4090` (`96 GiB` VRAM, Ada `sm_89`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`) serving `Qwen3.8-Flash-Next IQ3_S` (`512K` max context, `8` concurrent agent slots) unless noted otherwise.

---

## 2026-11-30 — `8b162d96c1` (`Track 1 + 2A + 2B + 2D + P0 Stability + 2C-v3`)

Active opt-in flags on top of Phase 1.2 + Phase 2 (`STRATA_BATCH_ADMIT_WAKE=1`):
- `STRATA_PF_FP8_PAD_ALIGN16=1` (16-aligned `Gemm::fp8` `T_pad` + tail/lifecycle guards)
- `STRATA_LM_STAGE_R_VRAM=1` (interior stage residuals in VRAM)
- `STRATA_LM_RESIDENT_GPU_GROUP=1` (GPU-grouped MoE in `layer-major`)
- `STRATA_PARALLEL_STAGE_PARK=1` + `STRATA_GRAPH_PRIO=1` (4-GPU parallel park/restore + mixed-priority-gated graph prio)
- `STRATA_LM_BATCH_DENSE_PROJS=1` (batched LM dense projs, ragged GDN `864 -> 144` launches, pair-scheduled `run_batch_slots` `max_super`)

**Measured Performance & Quality:**
- **`burst65` (2 runs/arm):** `423.15` turns/min (`+3.3%` vs `A1/A2`), warm TTFT `427.28 ms` p50 / `560.07 ms` p95, `agg_dec` `318.83 tok/s`, `16/16` needles, `0` leaks.
- **`burst196` (2 runs/arm):** `386.62` turns/min (`+14.9%` vs `A1/A2`), warm TTFT `390.54 ms` p50 / `585.71 ms` p95 (`-14.4%` p95 vs `A1/A2`), `16/16` needles, `0` leaks.
- **Barrier-synchronized `cohort_65k` (`A1 / B / A2`):** `BADMIT batch_p50` `-6.9%` to `-25.3%` (`n=7 d=64`: `190.4/191.9 -> 142.8 ms`; `n=7 d=128`: `233.4/233.0 -> 192.8 ms`; `n=8 d=64`: `197.2/196.9 -> 148.4 ms`), `ttft_p50` `-6.6%` to `-24.1%`, `lm_supers` `7->4` / `8->4`, `100%` `R` in VRAM.
- **`fast_gate_262k`:** `SD_r262144_c4` `536.95`–`559.11 tok/s`, `SD_r262144_c8` `482.47 tok/s`, `MPD_a65536_4D_4P` `266.78 tok/s` decode during prefill, `NEEDLE 4/4` (`c=4`) & `8/8` (`c=8`), `min_vram_free >= 1304 MiB`, `0` leaks, `0` new Xids.
- **Quality & Safety:** `Suite A 16/16 PASS` (`top1=100.00%`, `KL_mean=0.00000`, `KL_max=0.00000`, `delta_ppl=+0.000%`), `Challenge-20 c=4` `19/20 (95.0%)` (`new_8=8/8`, `0` compile errors), `lm_kernels_parity 5/5` (`max_abs=0.00e+00`), `compute-sanitizer memcheck` `0` errors, `check_cuda_spills.py` `0` disallowed.

---

## 2026-11-29 — `68a82a3d6` / `f062f6ca` (`STRATA_BATCH_ADMIT_WAKE=1` + Phase 1.2)

Phase 1.2 (`--mtp-draft-vocab draft_vocab_en_ar.bin` `49,281` tokens, `answer_room_reserve_frac=0.40`, `--conversation-cache-mib 40960 --conversation-cache-slots 24`) + Phase 2 (`STRATA_BATCH_ADMIT_WAKE=1`):
- **`burst65`:** `439.41 ms` warm TTFT p50, `8/8` needles, `0` leaks, `0` Xids.
- **`burst196`:** `492.09 ms` warm TTFT p50, `8/8` needles, `0` leaks, `0` Xids.
- **`SD_r262144_c4`:** `350.47 ms` (`522.76 tok/s` agg_dec in Gate 0).
- **400K Deep Context Needle:** Exact match `26.97 s` cold / `0.42 s` warm (`401,600` tokens, `988 MiB` min free VRAM).
- **Quality & Parity:** `Suite A 5/5` (`KL_mean 0.00000`, `dPPL +0.000%`, `0` nonfinite) · `Suite B 100%` think-greedy / `98.61%` sampled / `95.83%` nothink · `Suite C 16/16` coding, `12/12` tools, `23/23` repo, `36/36` long-ctx · `Suite D 8/8` · `Challenge-20 20/20` · `EvalPlus 12/12` · `native_expert_parity 0/4,915,200` bits differ · `0` Xids.

---

## 2026-11-27 — `4573e5df` (Protocol Batch Admission & SM89 Kernels)

`STRATA_BATCH_ADMIT=1`, `STRATA_MTP_PAIR_T2_COUPLED=1`, `STRATA_PF_HCDOWN_CUDA=1`:
- **`burst65` (`c=8`):** warm TTFT p50 `565.63 ms` (`320.76` TPM, `297.15` agg_dec, `8/8` needles; post-drain-fix `371.82` TPM, `575.14 ms` warm mean / `686.83 ms` p50 / `833.01 ms` p95, `8/8` needles vs `947.61`–`1196.11 ms` `A1`/`A2`), cold p50 `3598.93`–`3608.32 ms`.
- **`burst196` (`c=8`):** warm TTFT p50 `815.32 ms` (`310.20` TPM, `1157.24 ms` p95, `8/8` needles vs `1240.45`–`1423.32 ms` `A1`/`A2`).
- **`c=1` overhead:** `-3.48 ms` (`197.13`–`198.06 ms` vs `200.32`–`202.76 ms` baseline, `10/10` exact greedy parity).
- **`400K`:** exact match `32.22 s` (`31.34 s` request) cold / `~0.45 s` warm + `smoke900` `100.0%` (`0%` leaks); `I-7` (`2×20×45K`) `40/40` (`ttft_p50` `531.9` / `532.9 ms`, `0` leaks).
- **Quality & isolation (`BGEND_MISMATCH=0`, `0` Xids):** `Suite A 5/5` byte-identical logits (`0` nonfinite) · `Suite B 100.0%` greedy / `98.61%` sampled / `95.83%` nothink · `Suite C` `16/16` coding, `12/12` tools, `23/23` repo, `36/36` long-ctx · `Suite D 8/8` (`MTP alpha 0.5894–0.6708`) · `Challenge-20 18/20` (`90.0%`, `curated12 12/12`) · `EvalPlus 11/12` (`91.67%`) · `7-Pillar` `P2 120/120 (20K–491K c=1/c=8), P3 32/32 (100%), P4 4/4, P6 8/8 (256/256), P7 32/32`. Opt-out (`STRATA_BATCH_ADMIT` unset): `10/10` greedy parity with `0` `BADMIT` commands.

---

## 2026-11-26 — Piped-Read / Prompt-Attention Profile

Opt-in `STRATA_PIPED_READ_LEAD_IN_MIN_TOKENS`, `STRATA_QSA_PROMPT_ATTN_SHARED_KV`, `STRATA_PF_FUSED_PER_FORMAT_OCC`, `STRATA_PF_FP8_PAD_SMALL_T=1`:
- **`burst65` (`c=8`):** warm p50 `913.19 ms` (vs `1352.58 ms` baseline / `1230.99 ms` prior served, `-25.8%` to `-32.5%`), cold p50 `3645.04 ms`, warm p95 `1329.71 ms`, `280.31` TPM, `8/8` needles, `1724 MiB` min free VRAM.
- **`burst196` (`c=8`):** cold p50 `10558.74 ms`, warm p50 `1274.78 ms`, `237.48` TPM (`+6.3%` vs `223.38`), `8/8` needles. `400K` exact match `31.32 s` cold / `0.45 s` warm.
- **Quality:** `Suite A 5/5` · `Suite B 100% / 0.9583` · `Suite C1..C4 all pass` · `Suite D 8/8` · `Challenge-20 14/20` · `7-Pillar P2 119/120, P3 100/93.8/100, P4 4/4, P6 8/8 (256/256), P7 32/32`.

## 2026-11-26 — Prefill Profile (`a1156dd97`)

- `burst65` cold prefill p50 `3779.64 ms` (`-5.97%`); `burst196` cold prefill p50 `10947.96 ms` (`-4.89%`) and warm TTFT p50 `1375.16 ms` (`-13.28%`); `8/8` needles and `0` Xids across `burst65`, `burst196`, and `agx_fast_gate`.

---

## Quality Parity Summary (`challenge-first` Baseline)

- **Suite B (`13/13 PASS`):** `100.0%` self-determinism · `24/24` (`100.0%`) think-greedy · `98.6%` think-sampled (vs `97.2%` Vanilla) · `0` empty answers & `0` repetition loops (vs `2` & `2` Vanilla).
- **Suite C (`8/8 PASS`):** `13/16` executed coding with `0` compile/syntax errors (vs `12/16`) · `12/12` (`100.0%`) OpenAI tool calls · `23/23` (`100.0%`) multi-turn repo adherence · `36/36` (`100.0%`) long-context accuracy.
- **Isolation:** `8/8` needles passed across all `agx_fast_gate`, `burst65`, and `burst196` runs with `0` cross-session leaks.
