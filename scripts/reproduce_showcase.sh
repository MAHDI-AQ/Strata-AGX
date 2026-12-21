#!/usr/bin/env bash
# Public-safe reproducible smoke & benchmark runner for Strata-AGX.
# Zero private IPs, hostnames, or user-specific paths.
set -euo pipefail

RIG="4x4090"
CONFIG=""
BASE_URL="http://127.0.0.1:8080/v1"
MODEL="default"
TIER="smoke"
SUMMARY_JSON="docs/results/2026-12-21/dual_rig_showcase_summary.json"
RENDER_CHARTS="0"

usage() {
  cat <<'EOF'
Usage: ./scripts/reproduce_showcase.sh [options]

Options:
  --rig <4x4090|2x3090>      Target hardware profile (default: 4x4090)
  --config <path>            Server config JSON under configs/ (optional override for live checks)
  --base-url <url>           OpenAI-compatible endpoint (default: http://127.0.0.1:8080/v1)
  --model <name>             Served model identifier (default: default)
  --tier <smoke|perf|docs>   Check tier to run (default: smoke)
  --summary <path>           Summary JSON path for chart rendering
  --render-charts            Render dual-theme charts into docs/assets/
  -h, --help                 Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --rig) RIG="$2"; shift 2 ;;
    --config) CONFIG="$2"; shift 2 ;;
    --base-url) BASE_URL="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --tier) TIER="$2"; shift 2 ;;
    --summary) SUMMARY_JSON="$2"; shift 2 ;;
    --render-charts) RENDER_CHARTS="1"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

export CUDA_DEVICE_ORDER=PCI_BUS_ID
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "[reproduce] rig=${RIG} tier=${TIER} base_url=${BASE_URL}"

if [[ "$TIER" == "docs" ]]; then
  python3 tools/settings_register.py --check
  python3 tools/check --only docs
  echo "[reproduce] docs checks passed."
  exit 0
fi

if [[ "$TIER" == "smoke" ]]; then
  echo "[reproduce] running benchmark unit tests..."
  PYTHONPATH=terminal python3 -m unittest discover -s terminal/tests/benchmarks -p 'test_*.py' -v

  echo "[reproduce] running gateway contract gate against ${BASE_URL}..."
  PYTHONPATH=terminal python3 terminal/benchmarks/serving_eval/agx_gateway_contract_gate.py \
    --base-url "$BASE_URL" --model "$MODEL"
fi

if [[ "$TIER" == "perf" ]]; then
  if [[ -n "$CONFIG" && ! -f "$CONFIG" ]]; then
    echo "Config file not found: $CONFIG" >&2
    exit 2
  fi
  echo "[reproduce] running gateway contract + scheduler fairness gates..."
  PYTHONPATH=terminal python3 terminal/benchmarks/serving_eval/agx_gateway_contract_gate.py \
    --base-url "$BASE_URL" --model "$MODEL"
  PYTHONPATH=terminal python3 terminal/benchmarks/serving_eval/agx_scheduler_fairness_gate.py \
    --base-url "$BASE_URL" --model "$MODEL"
fi

if [[ "$RENDER_CHARTS" == "1" ]]; then
  if [[ ! -f "$SUMMARY_JSON" ]]; then
    echo "Summary JSON not found: $SUMMARY_JSON" >&2
    exit 2
  fi
  echo "[reproduce] rendering dual-theme showcase charts + social preview from ${SUMMARY_JSON}..."
  TOKEN_JSON="$(dirname "$SUMMARY_JSON")/token_efficiency_summary.json"
  PYTHONPATH=terminal python3 terminal/benchmarks/eval_harness/render_dual_rig_showcase.py \
    --dual-rig-json "$SUMMARY_JSON" \
    --token-eff-json "$TOKEN_JSON" \
    --assets-dir docs/assets
fi

echo "[reproduce] completed cleanly."
