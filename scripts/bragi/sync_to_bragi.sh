#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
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

require_safe_path() {
  local label="$1"
  local value="$2"
  require_safe_value "${label}" "${value}"
  if [[ "${value}" == -* ]] || [[ "${value}" == "//"* ]] || [[ "${value}" == "." ]] || [[ "${value}" == ".." ]] || [[ "${value}" == ./* ]] || [[ "${value}" == ../* ]] || [[ "${value}" == *"/./"* ]] || [[ "${value}" == *"/../"* ]] || [[ "${value}" == *"/." ]] || [[ "${value}" == *"/.." ]]; then
    echo "Invalid ${label}: ${value}"
    exit 1
  fi
}

BRAGI_SSH_PORT="${BRAGI_SSH_PORT:-22}"
REMOTE_REPO_DIR="${BRAGI_WORKSPACE_ROOT%/}/${BRAGI_REPO_NAME}"
REMOTE="${BRAGI_SSH_USER}@${BRAGI_SSH_HOST}"
BRAGI_RSYNC_DELETE="${BRAGI_RSYNC_DELETE:-0}"

require_safe_value "BRAGI_SSH_USER" "${BRAGI_SSH_USER}"
require_safe_value "BRAGI_SSH_HOST" "${BRAGI_SSH_HOST}"
require_safe_value "BRAGI_REPO_NAME" "${BRAGI_REPO_NAME}"
require_safe_value "BRAGI_SSH_PORT" "${BRAGI_SSH_PORT}"
require_safe_path "BRAGI_WORKSPACE_ROOT" "${BRAGI_WORKSPACE_ROOT}"
require_safe_path "REMOTE_REPO_DIR" "${REMOTE_REPO_DIR}"
RSYNC_ARGS=(-az)
if [[ "${BRAGI_RSYNC_DELETE}" == "1" ]]; then
  RSYNC_ARGS+=(--delete)
fi
RSYNC_ARGS+=(
  --exclude=.git/
  --exclude=.venv/
  --exclude=.env
  --exclude=data/raw/
  --exclude=data/interim/
  --exclude=data/processed/
  --exclude=outputs/
  -e
  "ssh -p ${BRAGI_SSH_PORT}"
)

ssh -p "${BRAGI_SSH_PORT}" "${REMOTE}" bash -s -- "${REMOTE_REPO_DIR}" <<'EOF'
set -euo pipefail
mkdir -p "$1"
EOF

rsync "${RSYNC_ARGS[@]}" "${REPO_ROOT}/" "${REMOTE}:${REMOTE_REPO_DIR}/"

echo "Synced repository to ${REMOTE}:${REMOTE_REPO_DIR}"
