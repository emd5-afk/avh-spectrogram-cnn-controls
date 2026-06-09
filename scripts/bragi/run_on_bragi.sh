#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="${BRAGI_ENV_FILE:-${SCRIPT_DIR}/bragi.env}"

if [[ ! -f "${ENV_FILE}" ]]; then
  echo "Missing BRAGI env file: ${ENV_FILE}"
  echo "Create it from ${SCRIPT_DIR}/bragi.env.example"
  exit 1
fi

# shellcheck disable=SC1090
source "${ENV_FILE}"

: "${BRAGI_SSH_USER:?BRAGI_SSH_USER is required}"
: "${BRAGI_SSH_HOST:?BRAGI_SSH_HOST is required}"
: "${BRAGI_WORKSPACE_ROOT:?BRAGI_WORKSPACE_ROOT is required}"
: "${BRAGI_REPO_NAME:?BRAGI_REPO_NAME is required}"

require_safe_value() {
  local label="$1"
  local value="$2"
  if [[ ! "${value}" =~ ^[A-Za-z0-9._/@:-]+$ ]]; then
    echo "Invalid ${label}: ${value}"
    exit 1
  fi
}

BRAGI_SSH_PORT="${BRAGI_SSH_PORT:-22}"
BRAGI_REMOTE_VENV="${BRAGI_REMOTE_VENV:-.venv}"
REMOTE_REPO_DIR="${BRAGI_WORKSPACE_ROOT%/}/${BRAGI_REPO_NAME}"
REMOTE="${BRAGI_SSH_USER}@${BRAGI_SSH_HOST}"

require_safe_value "BRAGI_SSH_USER" "${BRAGI_SSH_USER}"
require_safe_value "BRAGI_SSH_HOST" "${BRAGI_SSH_HOST}"
require_safe_value "BRAGI_WORKSPACE_ROOT" "${BRAGI_WORKSPACE_ROOT}"
require_safe_value "BRAGI_REPO_NAME" "${BRAGI_REPO_NAME}"
require_safe_value "BRAGI_SSH_PORT" "${BRAGI_SSH_PORT}"
require_safe_value "BRAGI_REMOTE_VENV" "${BRAGI_REMOTE_VENV}"
require_safe_value "REMOTE_REPO_DIR" "${REMOTE_REPO_DIR}"

RUN_MODE="${1:-default}"
if [[ $# -gt 1 ]]; then
  echo "Usage: $0 [default|ingest|train|hpsvq_binary|hpsvq_3class|evaluate]"
  exit 1
fi

case "${RUN_MODE}" in
  default|ingest|train|hpsvq_binary|hpsvq_3class|evaluate)
    ;;
  *)
    echo "Unknown run mode: ${RUN_MODE}"
    echo "Usage: $0 [default|ingest|train|hpsvq_binary|hpsvq_3class|evaluate]"
    exit 1
    ;;
esac

ssh -p "${BRAGI_SSH_PORT}" "${REMOTE}" bash -s -- "${REMOTE_REPO_DIR}" "${BRAGI_REMOTE_VENV}" "${RUN_MODE}" <<'EOF'
set -euo pipefail
repo_dir="$1"
remote_venv="$2"
run_mode="$3"
cd "${repo_dir}"
if [[ -f .env ]]; then
  set -a
  source .env
  set +a
fi
source "${remote_venv}/bin/activate"
case "${run_mode}" in
  default)
    bash scripts/bragi/default_pipeline.sh
    ;;
  ingest)
    python scripts/ingest_all.py --init-db
    ;;
  train)
    python scripts/train_cnn.py --config configs/train_baseline_cnn.yaml --task avh_vs_control
    ;;
  hpsvq_binary)
    python scripts/train_cnn.py --config configs/train_hpsvq_binary.yaml --task hpsvq_binary
    ;;
  hpsvq_3class)
    python scripts/train_cnn.py --config configs/train_hpsvq_3class.yaml --task hpsvq_3class
    ;;
  evaluate)
    python scripts/evaluate_models.py --model-dir outputs/models/baseline_cnn
    ;;
esac
EOF
