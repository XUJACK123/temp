#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
python="$HOME/zhongzhuang-wsl-gpu/ref_document/fifty_mujoco/.venv/bin/python"
before=runs/handoff_local_6h_thermal/train_cool_5096/policy.pt
after=runs/remote_robust_1h_archive_20261122/runs/remote_robust_1h/train_guarded_196608_x16/policy.pt
out=${1:-runs/predeploy_20261122/mujoco}
printf '%s  %s\n' \
  2c4940e863f3de9bd975e6c770c98042ee7fcd7cc3314e4ad30f2d2e2752c96c "$before" \
  95c1ecb34113f00d4c4e6849625d826428289cf9b94c770b801780ad7e230c35 "$after" | sha256sum -c
mkdir -p "$(dirname "$out")"
mkdir "$out"
for profile in uniform edges; do
  seed=97615042
  if [[ "$profile" == edges ]]; then seed=97615043; fi
  for label in before after; do
    checkpoint=$before
    if [[ "$label" == after ]]; then checkpoint=$after; fi
    trial="$out/${profile}_${label}"
    "$python" -u run_local_torque.py --device cuda:0 --observation-mode board \
      --num-envs 300 --seed "$seed" --anchored --initial "$checkpoint" --out "$trial" \
      --randomization-profile "$profile" --record-cases > "$trial.log" 2>&1
    "$python" - "$trial/status.json" <<'PY'
import json
from pathlib import Path
import sys

path = Path(sys.argv[1])
result = json.loads(path.read_text())
if result['state'] != 'complete' or result['finished'] != result['envs']:
    raise SystemExit(f'Incomplete validation: {path}')
print(path.parent.name, {name: result[name] for name in
      ('envs', 'supported_50ms', 'handoffs', 'completed_stand_10s')}, flush=True)
PY
  done
done
