#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root="$PWD/whole_seated_prefix_audit_cuda/standing_campaign/recovery12"
py="$HOME/zhongzhuang-wsl-gpu/ref_document/fifty_mujoco/.venv/bin/python"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
"$py" -B robust12_freeze.py
for label in ShortA1 ShortB1 ShortA2 ShortB2; do test -s "$root/confirmRobust$label/paired.json"; done
for label in IdSample1 IdScreen1 IdScreen2; do
  dest="$root/confirmRobust$label"
  case "$label" in
    IdSample*) result=identification.pt ;;
    *) result=scores.json ;;
  esac
  if test -s "$dest/$result"; then continue; fi
  if test -d "$dest"; then echo "Inspect incomplete run $dest"; exit 1; fi
  echo "Starting $label"
  bash run_repeatability.sh "recovery12_confirmRobust$label"
  test -s "$dest/$result"
done
