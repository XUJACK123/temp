#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
src=/mnt/c/Users/xuyue/zhongzhuang-local/seated_v2_review
rt="$HOME/zhongzhuang-wsl-gpu"
root="$src/results/hero_fold_1207"
export PYTHONPATH="$src:$rt/runs/fudan_server_migration_1204/fudan_tail_first_20261204"
export OMP_NUM_THREADS=1
py="$rt/ref_document/fifty_mujoco/.venv/bin/python"
out="$PWD/repeatability_1211"
mkdir -p "$out"
if [[ "$1" == correction_audit ]]; then
    exec "$py" -B standing_selection.py
fi
if [[ "$1" == selective_review ]]; then
    campaign="$PWD/whole_seated_prefix_audit_cuda/standing_campaign"
    until [[ -f "$campaign/selective_fold/minute_15.pt" ]]; do
        if grep -q 'Traceback (most recent call last)' "$out/selective_fold_ppo.log"; then
            exit 1
        fi
        sleep 10
    done
fi
if [[ "$1" == development_audit ]]; then
    exec "$py" -B standing_development_audit.py
fi
if [[ "$1" == entry_audit ]]; then
    exec "$py" -B standing_entry_audit.py
fi
if [[ "$1" == standing_selection || "$1" == third_pose_routing ]]; then
    campaign="$PWD/whole_seated_prefix_audit_cuda/standing_campaign"
    "$py" -B - "$campaign" "$out" <<'PY'
import json,sys,time
from pathlib import Path
campaign,logs=map(Path,sys.argv[1:])
while True:
    for job in ("standing_fold_ppo","standing_balance_ppo","standing_baseline"):
        if "Traceback (most recent call last)" in (logs/(job+".log")).read_text():
            raise RuntimeError(job+" failed; inspect its log")
    try:
        if len(json.loads((campaign/"baseline.json").read_text()))==60 and all(
            (campaign/head/"minute_15.pt").is_file() for head in ("fold_ppo","balance_ppo")):
            break
    except (json.JSONDecodeError, FileNotFoundError):
        pass
    time.sleep(10)
PY
fi
if [[ "$1" == reward ]]; then
    exec "$py" -B repeatability_reward.py
fi
if [[ "$1" == short ]]; then
    "$py" -B - "$out" <<'PY'
import json, sys, time
from pathlib import Path
p=Path(sys.argv[1])
while True:
    try:
        if len(json.loads((p/"diagnosis.json").read_text())["paired"])==6 and len(json.loads((p/"handoff.json").read_text()))==6:
            break
    except (FileNotFoundError,json.JSONDecodeError):
        pass
    for name in ("diagnosis","handoff"):
        log=p/(name+".log")
        if log.exists() and "Traceback (most recent call last)" in log.read_text():
            raise RuntimeError(f"Diagnostic failed: {log}")
    time.sleep(15)
PY
fi
if [[ "$1" == real || "$1" == calibration_audit || "$1" == timing_trial ]]; then
    back=/mnt/d/robomaster_material/electric_contol/zhongzhuang/server_training_20261124/environment_contact_replay_20261124/contact_gpu/local_handoff_20261121
    export PYTHONPATH="$PYTHONPATH:$back:$back/inputs/isaaclab"
    if [[ "$1" == timing_trial ]]; then
        exec "$py" -B standing_actuator_timing.py "$root" "$out/real_replay" /mnt/d/robomaster_material/electric_contol/zhongzhuang/experiment_video/7-12-2026 > "$out/timing_trial.log" 2>&1
    fi
    if [[ "$1" == calibration_audit ]]; then
        exec "$py" -B audit_standing_plant.py "$root" "$out/real_replay" > "$out/calibration_audit.log" 2>&1
    fi
    exec "$py" -B "$src/replay_hero_motor_candidate_1208.py" --inputs "$root/motor_envelope_1208/candidate_frozen" --reference "$root/calibration" --fit "$root/motor_envelope_1208/shaft_response_fit.json" --out "$out/real_replay" > "$out/real.log" 2>&1
fi
export HERO_REPEATABILITY="$out"
export HERO_PROBE_MODE="$1"
export HERO_WHOLE_SEATED_PREFIX=1
exec bash run_whole_seated.sh cuda confirm_observer_7 > "$out/$1.log" 2>&1
