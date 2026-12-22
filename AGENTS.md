# AGENTS.md — Strata-AGX Agent & Contributor Guide

Version 0.2.37, engine 0.1.89.

`Strata-AGX` is an opt-in CUDA **`sm_86` (RTX 3090)** and **`sm_89` (RTX 4090)** inference engine forked from [Niko1221/Strata](https://github.com/Niko1221/Strata) (MIT). It serves **`Qwen4-35B-A3B`** on consumer **`1×` to `4×` 24 GiB** Linux and WSL2 hosts. Every optimization is opt-in (`STRATA_Q4_OPT=0` restores upstream defaults byte-identically).

Machine-readable doc index: [llms.txt](llms.txt). Human entry points: [README.md](README.md), [docs/COMMUNITY-RECIPES.md](docs/COMMUNITY-RECIPES.md), [docs/STRATA-AGX-GUIDE.md](docs/STRATA-AGX-GUIDE.md), [docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md), and [docs/SETTINGS.md](docs/SETTINGS.md).

## 1. One-Shot Agent Turnkey Setup Playbook

```sh
# 1. Auto-detect GPUs, VRAM, display attachment, RAM, WSL2, CUDA & GCC; emit validated config
python3 tools/agx_wizard.py --non-interactive --write-config ./strata-local.json --json

# 2. Build the exact arch printed by the wizard ("89" for RTX 4090, "86" for RTX 3090)
cmake -S engine -B build-q4lite -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="86;89" \
  -DCMAKE_CXX_COMPILER=g++-13 -DSTRATA_ENABLE_CUDA=ON -DSTRATA_BUILD_SPLIT=ON \
  -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_OWN_CPU_QUANT=ON -DSTRATA_Q6K_EXPERTS=ON \
  -DSTRATA_GEOMETRY=q4_lite -DSTRATA_ENABLE_ADA_FP8=ON
cmake --build build-q4lite -j

# 3. Serve on localhost (OpenAI + Anthropic compatible) and verify health + tool calling
CUDA_DEVICE_ORDER=PCI_BUS_ID python3 terminal/serve/server.py --engine strata --port 8080 --config ./strata-local.json
python3 tools/agx_wizard.py --verify-server http://127.0.0.1:8080
```

## 2. Repo Map

- `engine/` — C++/CUDA inference engine (`build-q4lite` for `sm_89`, `build-q4lite-sm86` for `sm_86`).
- `terminal/serve/server.py` — OpenAI (`/v1/chat/completions`) and Anthropic (`/v1/messages`) HTTP server.
- `configs/agx-profiles.json` — Single-source-of-truth v2 presets (6 topologies × 3 RAM tiers × 2 quants + `unsafe_guards`).
- `recipes/community/{1x3090,2x3090,1x4090,2x4090,3x4090,4x4090}/` — Deterministic turnkey configs + `docker-compose.yml`.
- `tools/agx_wizard.py` — Zero-dep hardware detector, config generator, recipe renderer, and `--verify-server` checker.
- `tools/agx_ab_verify.py` — 1-command Vanilla (`STRATA_Q4_OPT=0`) vs Strata-AGX A/B verifier.
- `clients/` — Drop-in snippets for Cline, Roo Code, OpenCode, Cursor, Continue, Hermes, and Anthropic SDK.
- `docs/` — [COMMUNITY-RECIPES.md](docs/COMMUNITY-RECIPES.md), [STRATA-AGX-GUIDE.md](docs/STRATA-AGX-GUIDE.md), [BENCHMARKS.md](docs/BENCHMARKS.md), [TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md), [SETTINGS.md](docs/SETTINGS.md).

## 3. Contributor & Verification Commands

```sh
python3 tools/settings_register.py --check
python3 tools/check --only docs
python3 -m pytest tools/test_agx_wizard.py tests/test_community_recipes.py terminal/tests/benchmarks/test_community_recipes.py
python3 tools/check_cuda_spills.py --strict-per-template sm_89 --enforce-zero-spill-prefill \
  build-q4lite/libstrata_kernels.a build-q4lite/libstrata_core.a build-q4lite/libstrata_engine.a \
  build-q4lite/libstrata_pf_own.a build-q4lite/libstrata_prefill.a
python3 -m pytest terminal/serve/test_server.py
```

Regenerate turnkey folders after editing `configs/agx-profiles.json`: `python3 tools/agx_wizard.py --render-community-recipes`. Full CI check list: `python3 tools/check --list`. Follow [CONTRIBUTING.md](.github/CONTRIBUTING.md) and audit upstream sync with `git fetch upstream && git log HEAD..upstream/main --oneline`.

## 4. Hard Boundaries — Always / Ask First / Never

- **Always:** Set `CUDA_DEVICE_ORDER=PCI_BUS_ID`; validate configs against `unsafe_guards` in `configs/agx-profiles.json`; bind `127.0.0.1` by default; pass `X-Strata-Session-Id` in multi-turn coding-agent loops; keep `STRATA_QWEN4_PLE_POSTOPS_FAST=0` and `STRATA_PF_DM16=0` on Ampere (`sm_86`); cap dual `RTX 3090` cards at `300 W`/GPU on `1000 W` PSUs.
- **Ask First:** Before downloading multi-GB weights (`15–40 GiB`), installing system drivers/CUDA toolkits, exposing the server on LAN (`0.0.0.0`), or disabling auth beyond localhost.
- **Never:** Run upstream `Niko1221/Strata` release `install.sh` when the user asked for `Strata-AGX`; enable banned flags (`STRATA_HANDOFF_FP8=1`, `STRATA_LM_HEAD_FP8=1`, `STRATA_SPLIT_MTP_BATCH=1` with `--layer-split`, `STRATA_READ_WIN_MAX_T=1` with `--layer-split`, `STRATA_QSA_TAU_PRUNE>0`); flip default-OFF opt-in invariants; splice numbers across GPU rigs or commit unverified benchmarks.

## 5. Client Quick-Connect

Pre-configured templates live in [clients/README.md](clients/README.md) (`cline.json`, `roo-code.json`, `opencode.json`, `cursor.json`, `continue.yaml`, `hermes.yaml`, `anthropic-sdk.py`) with `X-Strata-Session-Id` prefix-cache affinity and `temperature: 0.0–0.2`.

## Privacy & Cloud-Egress Guard (MANDATORY)

Applies to **all** repositories (public **and** private), commits, PRs, gists, issues, and CI logs.

1. **No personal identifiers in code, docs, tests, or logs:** Never commit real names, surnames, personal emails, phone numbers, cities/addresses, family names, private domains/URLs, or internal org/lab names. Always use synthetic placeholders (`<user>`, `user@example.com`, `example.com`).
2. **No workstation or network fingerprints:** Never commit OS user paths (`C:\Users\<name>`, `/home/<name>`, `/mnt/c/Users/...`), hostnames, LAN/Tailscale IPs, SSH aliases, or private ports. Use environment variables (`$HOME`, `$env:USERPROFILE`, `tmp_path`).
3. **No real AI/session dumps as fixtures:** Never commit serialized system prompts, assistant memories, chat transcripts, `.env` files, API payloads, or runtime databases as test fixtures, examples, or debug artifacts. Build minimal synthetic fixtures from scratch.
4. **No self-leaking denylists:** Never hardcode real names, emails, hostnames, IPs, or private project names inside tracked privacy scanners, test regexes, `AGENTS.md`, `GEMINI.md`, or CI YAML. Keep private patterns strictly outside git in `~/.config/privacy-guard/denylist.txt` (or an encrypted CI secret).
5. **Commit identity & timezone:** Always commit with the globally configured handle and GitHub noreply email (never override `user.name` or `user.email` with personal details in local `.git/config`), and use UTC timestamps (`TZ=UTC`) when committing.
6. **Never bypass the guard:** Do not use `--no-verify` to skip the global `~/.config/privacy-guard/hooks` checks. On any block or historical leak, stop, fix the flagged line/filename, and notify the user before pushing.
