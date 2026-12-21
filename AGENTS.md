# AGENTS.md — Strata-AGX Contributor & Agent Guide

Version 0.2.33, engine 0.1.83.

`Strata-AGX` is an opt-in multi-GPU **Ada Lovelace (`sm_89`)** and **Ampere (`sm_86`)** CUDA serving engine forked from [Niko1221/Strata](https://github.com/Niko1221/Strata) (MIT). Every fork optimization is opt-in (`STRATA_Q4_OPT=0` restores upstream defaults byte-identically).

Start with [README.md](README.md) for current dual-rig results, [docs/STRATA-AGX-GUIDE.md](docs/STRATA-AGX-GUIDE.md) for curated configs and safety rules, [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for methodology and disclosures, and [docs/SETTINGS.md](docs/SETTINGS.md) for the complete generated flag register.

---

## 1. Repository Layout

- **C++/CUDA Engine:** `engine/` (`build-q4lite` for `Qwen4-35B-A3B` on `sm_86`/`sm_89`, `build` for `Qwen3.8-Flash-Next` with `-DSTRATA_GEOMETRY=flash_next`).
- **Python Serving Plane & Benchmarks:** `terminal/serve/` (OpenAI- and Anthropic-compatible API server), `terminal/strata_cli/`, `terminal/benchmarks/serving_eval/`, `terminal/benchmarks/eval_harness/`, and `terminal/tests/benchmarks/`.
- **Curated Server Configs:** `configs/agx-profiles.json`, `configs/qwen4-35b-iq3xxs-4x4090.json`, `configs/qwen4-35b-q3kxxs-4x4090.json`, `configs/qwen4-35b-iq3xxs-2x3090-asym.json`, and `configs/qwen4-35b-q3kxxs-2x3090-asym.json`.
- **Documentation & Receipts:** `docs/BENCHMARKS.md`, `docs/AMPERE-DUAL-3090.md`, `docs/QUALITY-LIFT.md`, `docs/STRATA-AGX-GUIDE.md`, `docs/ATTRIBUTION.md`, `docs/THIRD_PARTY_NOTICES.md`, and `docs/results/`.

---

## 2. Core Engineering & Architecture Rules

- **Opt-In Parity Law:** Gate new CUDA/C++ optimizations behind explicit switches in `terminal/data/settings-register.json` (default `OFF`). Keep the default path byte-identical to upstream.
- **Prefix Caching & Persistence:** Curated configs enable `STRATA_SHARED_KV_POOL=1`, `STRATA_PREFIX_COW=1`, `STRATA_MERKLE_CACHE=1`, `STRATA_NVME_PERSIST=1`, `STRATA_NVME_DELTA_V2=1`, `STRATA_THP_DISABLE=0`, `STRATA_PLE_HUGEPAGE_RAM=1`, and `STRATA_CONV_NOHUGEPAGE=1`. Always validate flag combinations against `unsafe_guards` in `configs/agx-profiles.json`.
- **Multi-GPU Hardware Rules:**
  - Always set `CUDA_DEVICE_ORDER=PCI_BUS_ID`.
  - Keep `STRATA_READ_WIN_MAX_T=0` on multi-stage `--layer-split` topologies.
  - On `2× RTX 3090` (`sm_86`, `1000 W` PSU), cap GPUs at `300 W`/GPU and keep `STRATA_PF_W8_CACHE=0`, `STRATA_VHEAD_BITPLANE=0`, and `--vram-reserve-mib 2500`.
  - On `4× RTX 4090` (`sm_89`), keep `STRATA_QWEN4_MOE_W64_TC=0` for `Q3_K_XXS`, and never enable lossy handoff/head FP8 flags (`STRATA_HANDOFF_FP8=0`, `STRATA_LM_HEAD_FP8=0`, `STRATA_QSA_TAU_PRUNE=0`).
- **Doc Integrity:** Never splice numbers across different GPU rigs, quantizations, or harnesses. Disclose all known negative deltas, scorer fixes, and caps transparently. Commit hashes belong strictly in provenance tables.

---

## 3. Build, Launch & Verification Commands

```sh
# Build Qwen4-35B-A3B (Ada sm_89 + Ampere sm_86; use CUDA 12.4 + g++-13 on Linux)
cmake -S engine -B build-q4lite -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="86;89" \
  -DCMAKE_CXX_COMPILER=g++-13 -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_SPLIT=ON \
  -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_OWN_CPU_QUANT=ON -DSTRATA_Q6K_EXPERTS=ON \
  -DSTRATA_GEOMETRY=q4_lite -DSTRATA_ENABLE_ADA_FP8=ON
cmake --build build-q4lite -j

# Check CUDA register spills across all 5 core archives (0 disallowed spills required)
python3 tools/check_cuda_spills.py --strict-per-template sm_89 --enforce-zero-spill-prefill \
  build-q4lite/libstrata_kernels.a build-q4lite/libstrata_core.a build-q4lite/libstrata_engine.a \
  build-q4lite/libstrata_pf_own.a build-q4lite/libstrata_prefill.a
python3 -m unittest tools.test_check_cuda_spills

# Launch server locally (bind 127.0.0.1 by default)
export CUDA_DEVICE_ORDER=PCI_BUS_ID
python3 terminal/serve/server.py --config configs/qwen4-35b-iq3xxs-4x4090.json

# Mandatory pre-merge validation
python3 tools/settings_register.py --check
python3 tools/check --only docs
PYTHONPATH=terminal python3 -m unittest discover -s terminal/tests/benchmarks -p 'test_*.py' -v
python3 -m pytest terminal/serve/test_server.py
```

For full CI coverage before merging, run `python3 tools/check` (`--list` shows steps; `--only STEP` runs one). If you regenerate `docs/SETTINGS.md` with `python3 tools/settings_register.py --docs`, preserve its footer sections.

---

## 4. Contributing & Upstream Sync

- Follow [CONTRIBUTING.md](.github/CONTRIBUTING.md): prefix PR/issue titles with `[Engine]`, `[GUI]`, `[TUI]`, `[Benchmark]`, `[Docs]`, or `[Other]`.
- One focused problem per PR. State problem, approach, exact measurements with hardware details, and what was passed, failed, or not run.
- Audit divergence from upstream with `git fetch upstream && git log HEAD..upstream/main --oneline` and `python3 terminal/tools/upstream_sync_audit.py --repo . --upstream-ref upstream/main --fetch`.
- Re-run `python3 tools/check --only docs`, spill checks, and GPU parity/sanitizer tests (`memcheck`, `racecheck`, `initcheck`, `synccheck`) before merging engine changes.

## Privacy & Cloud-Egress Guard (MANDATORY)

Applies to **all** repositories (public **and** private), commits, PRs, gists, issues, and CI logs.

1. **No personal identifiers in code, docs, tests, or logs:** Never commit real names, surnames, personal emails, phone numbers, cities/addresses, family names, private domains/URLs, or internal org/lab names. Always use synthetic placeholders (`<user>`, `user@example.com`, `example.com`).
2. **No workstation or network fingerprints:** Never commit OS user paths (`C:\Users\<name>`, `/home/<name>`, `/mnt/c/Users/...`), hostnames, LAN/Tailscale IPs, SSH aliases, or private ports. Use environment variables (`$HOME`, `$env:USERPROFILE`, `tmp_path`).
3. **No real AI/session dumps as fixtures:** Never commit serialized system prompts, assistant memories, chat transcripts, `.env` files, API payloads, or runtime databases as test fixtures, examples, or debug artifacts. Build minimal synthetic fixtures from scratch.
4. **No self-leaking denylists:** Never hardcode real names, emails, hostnames, IPs, or private project names inside tracked privacy scanners, test regexes, `AGENTS.md`, `GEMINI.md`, or CI YAML. Keep private patterns strictly outside git in `~/.config/privacy-guard/denylist.txt` (or an encrypted CI secret).
5. **Commit identity & timezone:** Always commit with the globally configured handle and GitHub noreply email (never override `user.name` or `user.email` with personal details in local `.git/config`), and use UTC timestamps (`TZ=UTC`) when committing.
6. **Never bypass the guard:** Do not use `--no-verify` to skip the global `~/.config/privacy-guard/hooks` checks. On any block or historical leak, stop, fix the flagged line/filename, and notify the user before pushing.
