#!/usr/bin/env bash
set -euo pipefail

work="$(cd "$(dirname "$0")" && pwd)"
src="${HERO_SOURCE:-/mnt/c/Users/xuyue/zhongzhuang-local/seated_v2_review}"
runtime="${HERO_WARP_RUNTIME:-$HOME/zhongzhuang-wsl-gpu}"
root="$src/results/hero_fold_1207"
device="${1:-cuda}"
stage="${2:-audit}"
export PYTHONPATH="$src:$runtime/runs/fudan_server_migration_1204/fudan_tail_first_20261204"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python="$runtime/ref_document/fifty_mujoco/.venv/bin/python"
out="$work/whole_seated_run_$device"
if [[ "$stage" == "screen" || "$stage" == "recheck" || "${HERO_WHOLE_SEATED_RECOVERY:-0}" == "1" ]]; then
    out="$work/whole_seated_recovery_$device"
fi
if [[ "$stage" == "prefix_recheck" || "${HERO_WHOLE_SEATED_PREFIX:-0}" == "1" ]]; then
    out="$work/whole_seated_prefix_audit_$device"
fi

if [[ "$stage" == "prefix_recover" ]]; then
    export HERO_WHOLE_SEATED_PREFIX=1
    bash "$0" "$device" prefix_recheck
    exec bash "$0" "$device" continue
fi

if [[ "$stage" == "early_continue" || "$stage" == "adaptive_continue" || "$stage" == "brake_continue" || "$stage" == "impact_continue" ]]; then
    export HERO_WHOLE_SEATED_PREFIX=1
    out="$work/whole_seated_prefix_audit_$device"
    report=validation.json
    if [[ "$stage" == "adaptive_continue" ]]; then
        bash "$0" "$device" early_adaptive
        bash "$0" "$device" adaptive_validate
        report=adaptive_validation.json
    elif [[ "$stage" == "brake_continue" ]]; then
        bash "$0" "$device" brake_validate
        report=before_unload_validation.json
    elif [[ "$stage" == "impact_continue" ]]; then
        bash "$0" "$device" impact_screen
        bash "$0" "$device" impact_validate
        report=impact_validation.json
    else
        bash "$0" "$device" early_validate
    fi
    if "$python" -B - "$out/early_recovery/$report" <<'PY'
import json
from pathlib import Path
import sys

report = json.loads(Path(sys.argv[1]).read_text())
accepted = {row['case'] for row in report['results'] if row['status'] == 'passed'}
raise SystemExit(0 if accepted == {7, 24} else 1)
PY
    then
        exec bash "$0" "$device" early_fit
    fi
    exit 0
fi

if [[ "$stage" == "recover" ]]; then
    export HERO_WHOLE_SEATED_RECOVERY=1
    bash "$0" "$device" recheck
    exec bash "$0" "$device" continue
fi

if [[ "$stage" == "continue" ]]; then
    if [[ -n "${3:-}" ]]; then
        audit_pid="$3"
        [[ "$audit_pid" =~ ^[0-9]+$ ]]
        while [[ -r "/proc/$audit_pid/cmdline" ]] && grep -azq 'train_whole_seated.py' "/proc/$audit_pid/cmdline"; do
            sleep 5
        done
    fi
    bash "$0" "$device" fit
    if "$python" -B - "$out/fit.json" <<'PY'
import json
from pathlib import Path
import sys

fit = json.loads(Path(sys.argv[1]).read_text())
raise SystemExit(0 if any(row['passed'] for row in fit['records']) else 1)
PY
    then
        exit 0
    fi
    bash "$0" "$device" correct
    if "$python" -B - "$out/correction.json" <<'PY'
import json
from pathlib import Path
import sys

correction = json.loads(Path(sys.argv[1]).read_text())
raise SystemExit(0 if any(row['passed'] for row in correction['records']) else 1)
PY
    then
        exit 0
    fi
    exec bash "$0" "$device" diagnose
fi

extra=()
if [[ "$stage" == "recheck" ]]; then
    stage=audit
    extra+=(--teacher-choice "$out/capture_screen.json")
fi
if [[ "$stage" == "prefix_recheck" ]]; then
    stage=audit
    extra+=(--teacher-prefix "$work/whole_seated_run_cuda/teacher_1/commands.pt")
fi
exec "$python" -B "$work/train_whole_seated.py" \
    --root "$root" \
    --checkpoint "$root/standing_campaign_1208/grounded_2976_standing_goal_1209/short_train_103_calibrated_recovery/best.pt" \
    --plan "$work/transition_teacher_search_515/seed_515013/plan.pt" \
    --out "$out" --device "$device" --stage "$stage" "${extra[@]}"
