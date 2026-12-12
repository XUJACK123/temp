#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
py="${HERO_WARP_RUNTIME:-$HOME/zhongzhuang-wsl-gpu}/ref_document/fifty_mujoco/.venv/bin/python"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
export PYTHONPATH="${HERO_SOURCE:-/mnt/c/Users/xuyue/zhongzhuang-local/seated_v2_review}:${HERO_WARP_RUNTIME:-$HOME/zhongzhuang-wsl-gpu}/runs/fudan_server_migration_1204/fudan_tail_first_20261204"
exec "$py" -B -m rise "$@"
