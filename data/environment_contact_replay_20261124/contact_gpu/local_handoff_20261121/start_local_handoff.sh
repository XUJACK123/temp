#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

python="$HOME/zhongzhuang-wsl-gpu/ref_document/fifty_mujoco/.venv/bin/python"
initial="inputs/reachable_getup_20261121/long_torque_3h_resume/policy.pt"
mkdir -p runs
chosen=

for mode in board park kinematics reference; do
  if [[ "$mode" == reference ]]; then
    proof="runs/port_remote_32/status.json"
  else
    out="runs/port_${mode}_32"
    proof="$out/status.json"
    if [[ ! -f "$proof" ]]; then
      "$python" -u run_local_torque.py --observation-mode "$mode" --num-envs 32 --seed 97615032 \
        --anchored --initial "$initial" --out "$out" > "$out.log" 2>&1
    fi
  fi
  verdict=$("$python" - "$proof" <<'PY'
import json
from pathlib import Path
import sys
state=json.loads(Path(sys.argv[1]).read_text())
print("keep" if state.get("state")=="complete" and state["completed_stand_10s"]>0 else "retry")
PY
  )
  echo "PORT_MODE $mode $verdict"
  if [[ "$verdict" == keep ]]; then
    chosen="$mode"
    break
  fi
done

if [[ -z "$chosen" ]]; then
  echo "No controller mode completed a local seated rise and ten-second hold"
  exit 2
fi
printf '%s\n' "$chosen" > runs/selected_mode.txt

out="runs/handoff_local_512"
"$python" -u run_local_torque.py --observation-mode "$chosen" --num-envs 512 --seed 128902101 \
  --anchored --initial "$initial" --updates 36 --out "$out" > "$out.log" 2>&1
test -s "$out/policy.pt"
"$python" -u run_local_torque.py --observation-mode "$chosen" --num-envs 96 --seed 97615033 \
  --anchored --initial "$out/policy.pt" --out runs/handoff_local_validation_96 > runs/handoff_local_validation_96.log 2>&1
