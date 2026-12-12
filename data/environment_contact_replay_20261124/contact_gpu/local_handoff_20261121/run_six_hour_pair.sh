set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
python="$HOME/zhongzhuang-wsl-gpu/ref_document/fifty_mujoco/.venv/bin/python"
"$python" -u run_local_torque.py --observation-mode board --num-envs 96 --seed 97615034 --anchored --initial inputs/reachable_getup_20261121/long_torque_3h_resume/policy.pt --out runs/six_hour_pair_original_96 > runs/six_hour_pair_original_96.log 2>&1
