#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
python="$HOME/zhongzhuang-wsl-gpu/ref_document/fifty_mujoco/.venv/bin/python"
current="runs/handoff_local_validation_96/status.json"
test -f "$current"
while true; do
  state=$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("state","unknown"))' "$current")
  case "$state" in
    complete) break ;;
    initializing|evaluating) sleep 5 ;;
    *) printf 'Existing validation reported %s\n' "$state" >&2; exit 1 ;;
  esac
done
root="inputs/reachable_getup_20261121/long_torque_3h_resume/policy.pt"
out="runs/handoff_before_96"
"$python" -u run_local_torque.py --observation-mode board --num-envs 96 --seed 97615033 \
  --anchored --initial "$root" --out "$out" > "$out.log" 2>&1
