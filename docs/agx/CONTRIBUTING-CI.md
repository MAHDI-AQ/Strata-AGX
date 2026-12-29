# Strata-AGX Local-First CI & Contributor Workbook

Every commit, branch, pull request, and release tag targeting public `MAHDI-AQ/Strata-AGX` must pass **100% of active GitHub Actions checks locally** before pushing. Failing locally 100 times is always better than a single red public CI run.

## 1. One-Command Local CI Mirror (Single Source of Truth)

Both local verification and `.github/workflows/agx-ci.yml` execute the exact same runner (`tools/agx/local_ci_mirror.py`) backed by `tools/agx/ci_mirror_manifest.json`:

```bash
# Fast working-tree check during development (~8s)
python3 tools/agx/local_ci_mirror.py --live --profile fast

# Auto-fix deterministic generated artifacts (settings register, capability table, recipes)
python3 tools/agx/local_ci_mirror.py --fix --live --profile fast

# Mandatory clean-snapshot Linux parity mirror + signed receipt (run BEFORE git push / gh pr create)
python3 tools/agx/local_ci_mirror.py --pre-push --linux-mirror --pr-title "[Engine] short summary"

# Open PR only after PR title + signed local Linux CI receipt are verified
python3 tools/agx/open_pr.py --title "[Engine] short summary" --body-file pr.md
```

### Why Clean-Snapshot Linux Parity Matters

- **Clean `git archive <sha>` isolation:** Never lets untracked files or unstaged working-tree edits mask missing links, stale registers, or broken imports.
- **Linux `ubuntu-24.04` / Python 3.12 / Node 22 parity:** Catches Windows-vs-Linux failures locally before push — case-sensitive links (`ext4` vs `NTFS`), `CRLF` blobs, missing `+x` (`100755`) bits, Python `3.13/3.14`-only syntax, and undeclared third-party imports.
- **Cached signed receipt:** A passing `--pre-push` run writes a SHA-bound receipt under `.git/agx-ci-receipts/<commit_sha>.json` so the subsequent `git push` verifies in `<1s`.

## 2. Active Public GitHub Actions Workflows (`ci_mirror_manifest.json`)

| Workflow File | Name | Local Mirror Step(s) | Exact Command |
| --- | --- | --- | --- |
| `.github/workflows/agx-ci.yml` | `AGX Sidecar Gates` | `boundary`, `py312-syntax`, `settings-sync`, `check-no-ggml`, `agx-pytest`, `scripts-test`, `workflow-parity` | `python3 tools/agx/local_ci_mirror.py --live --profile ci --strict` |
| `.github/workflows/docs.yml` | `Docs` | `docs` (all 7 sub-checks) | `python3 tools/check --only docs --strict` |
| `.github/workflows/title-area.yml` | `Title area` | `title-area` | `python3 tools/agx/local_ci_mirror.py --check-pr-title "[Engine] ..."` |
| `.github/workflows/scripts-test.yml` | `Scripts test` | `scripts-test` | `node --test .github/scripts/item-check.test.js` |

## 3. Optional Linux Parity Container Setup (One-Time)

Build the exact `ubuntu:24.04` + Python `3.12` + Node `22` offline mirror image once:

```bash
docker build -t agx-ci-mirror:ubuntu24-py312-node22 -f tools/agx/ci_mirror.Dockerfile tools/agx/
```

On Windows with WSL2 Ubuntu, `local_ci_mirror.py` also supports a Python 3.12 venv at `/opt/agx-ci-venv` (or `AGX_CI_LINUX_PYTHON`) automatically when Docker is not running.

## 4. Failure-to-Fix Remediation Table

| Failing Step | Root Cause | Local Remediation |
| --- | --- | --- |
| `title-area` | PR title missing exact `[Engine] `, `[GUI] `, `[TUI] `, `[Benchmark] `, `[Docs] `, or `[Other] ` prefix (single ASCII space) | Fix `--pr-title` and re-run `local_ci_mirror.py --check-pr-title "..."` |
| `boundary` | `AGENTS.md > 80` lines, forbidden artifact, generic IP/home-path/tracker leak, `< 19` PNGs in `docs/assets/`, or unapproved workflow file | Remove forbidden artifact, redact private strings, restore assets, or register workflow in `tools/agx/ci_mirror_manifest.json` |
| `settings-sync` | Engine reads an unregistered `STRATA_*` flag, orphan entry, or missing judgement note | Run `python3 tools/agx/sync_settings_register.py --with-docs`, inspect diff, commit, and re-run `--check` |
| `docs` | Broken relative link (including case mismatch on Linux), `AGENTS.md` version line mismatch, stale `docs/CAPABILITIES.md`, or register drift | Run `--fix` for generated files, fix broken link paths, and re-run `python3 tools/check --only docs --strict` |
| `py312-syntax` | Python `3.13`/`3.14`-only syntax (e.g. unparenthesized `except A, B:`) | Rewrite to Python 3.12 compatible syntax and re-run `--linux-mirror` |
| `blob-hygiene` | Case-colliding filenames, raw `CRLF` bytes in LF git blobs, or missing `100755` exec bit on shell script | Normalize file to LF (`git update-index --chmod=+x` for scripts) and amend commit |
| `agx-pytest` | Unit, wizard, settings-register, or community-recipe test regression | Run `pytest --timeout=30 -q <failing_test>` and re-run `python3 tools/agx_wizard.py --render-community-recipes` if recipes drifted |
| `scripts-test` | Regression in `.github/scripts/item-check.js` | Run `node --test .github/scripts/item-check.test.js` with Node `>= 22` |
