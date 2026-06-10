#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="/home/NETID/emd5/miniconda3/envs/myenv/bin/python"

export LD_LIBRARY_PATH="/home/NETID/emd5/miniconda3/envs/myenv/lib/python3.10/site-packages/nvidia/cusparselt/lib:/home/NETID/emd5/miniconda3/envs/myenv/lib/python3.10/site-packages/nvidia/nvshmem/lib:${LD_LIBRARY_PATH:-}"

CONFIG_PATH="${1:-$REPO_ROOT/configs/train_hpsvq_binary.yaml}"
DEVICE="${2:-cuda:0}"

cd "$REPO_ROOT"
exec "$PYTHON_BIN" scripts/train_cnn.py --config "$CONFIG_PATH" --task hpsvq_binary --device "$DEVICE"
