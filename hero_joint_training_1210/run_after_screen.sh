#!/usr/bin/env bash
set -euo pipefail

work="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source_dir="${HERO_SOURCE:-/mnt/c/Users/xuyue/zhongzhuang-local/seated_v2_review}"
runtime="${HERO_WARP_RUNTIME:-$HOME/zhongzhuang-wsl-gpu}"
python="$runtime/ref_document/fifty_mujoco/.venv/bin/python"
root="$source_dir/results/hero_fold_1207"
campaign="$root/standing_campaign_1208/grounded_2976_standing_goal_1209"
checkpoint="$campaign/short_train_103_calibrated_recovery/best.pt"
screen="$work/screen_1210"
refined="$work/refined_1210"
export PYTHONPATH="$source_dir:$runtime/runs/fudan_server_migration_1204/fudan_tail_first_20261204"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$source_dir"

gate() {
    "$python" -B - "$1/progress.json" <<'PY'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
if not path.is_file():
    raise SystemExit(2)
run = json.loads(path.read_text())
if run["phase"] != "finished":
    raise SystemExit(2)
raise SystemExit(0 if run["start_training"] else 1)
PY
}

while :; do
    if gate "$screen"; then
        break
    else
        result=$?
        if [[ "$result" == 1 ]]; then
            break
        elif [[ "$result" != 2 ]]; then
            exit "$result"
        fi
    fi
    if ! pgrep -f '[p]ython.*paired_transfer.py.*--out.*screen_1210' >/dev/null; then
        printf 'The snapshot screen is incomplete and its worker is absent.\n'
        exit 2
    fi
    sleep 20
done

if ! gate "$screen"; then
    "$python" -B -u "$work/paired_transfer.py" --root "$root" --checkpoint "$checkpoint" \
        --paired "$work/paired_1210" --out "$refined" --refine "$screen" \
        --seed 501101 --seed 501103 --seed 501107 --seed 501109 | tee "$work/refined_1210.log"
    screen="$refined"
fi

if gate "$screen"; then
    "$python" -B -u "$work/train_joint_pilot.py" --root "$root" --checkpoint "$checkpoint" \
        --screen "$screen" --paired "$work/paired_1210" --out "$work/pilot_1210" \
        --standing-bank "$campaign/short_test_60_controller_bank/standing_bank.pt" \
        --late-bank "$campaign/short_test_111_late_bridge_states/seed_499229/transition_bank.pt" \
        | tee "$work/pilot_1210.log"
else
    printf 'The full-seated demonstration gate did not pass.\n'
fi
