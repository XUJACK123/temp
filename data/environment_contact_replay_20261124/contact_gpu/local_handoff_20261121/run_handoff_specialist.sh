#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
python="$HOME/zhongzhuang-wsl-gpu/ref_document/fifty_mujoco/.venv/bin/python"
out="runs/handoff_specialist_512"
before="runs/handoff_before_96/status.json"
after="runs/handoff_local_validation_96/status.json"

for ((i=0;i<180;i++)); do
  if [[ -f "$before" && -f "$after" ]]; then
    status=$("$python" - "$before" "$after" <<'PY'
import json,sys
a,b=(json.load(open(f)) for f in sys.argv[1:])
states={a.get("state"),b.get("state")}
print("ready" if states=={"complete"} else "error" if "error" in states else "waiting")
PY
    )
    [[ "$status" != error ]] || exit 2
    if [[ "$status" == ready ]]; then break; fi
  fi
  sleep 5
done
test "${status:-waiting}" = ready

selected=$("$python" - "$before" "$after" <<'PY'
import hashlib,json,sys
from pathlib import Path
choices=[
    ("original",Path("inputs/reachable_getup_20261121/long_torque_3h_resume/policy.pt"),json.load(open(sys.argv[1]))),
    ("short_ppo",Path("runs/handoff_local_512/policy.pt"),json.load(open(sys.argv[2]))),
]
def rank(choice):
    _,path,score=choice
    assert score["state"]=="complete" and score["seed"]==97615033 and score["finished"]==96
    assert score["observation_mode"]=="board" and score["backend"]=="mujoco-warp"
    assert hashlib.sha256(path.read_bytes()).hexdigest()==score["checkpoint_sha256"]
    return (score["completed_stand_10s"],score["handoffs"],score["supported_50ms"])
winner=max(choices,key=rank)
summary={"seed":97615033,"selection":[{"name":n,"file":str(p),"result":rank((n,p,s))} for n,p,s in choices],
         "selected":str(winner[1]),"name":winner[0]}
assert winner[2]["completed_stand_10s"]>0, "No policy qualified in the paired replay"
Path("runs/handoff_specialist_selection.json").write_text(json.dumps(summary,indent=2)+"\n")
print(winner[1])
PY
)
printf 'SELECTED %s\n' "$selected"

bank="runs/handoff_state_bank"
"$python" -u run_local_torque.py --observation-mode board --collect-contact-bank --num-envs 128 --seed 128902102 \
  --anchored --initial "$selected" --out "$bank" > "$bank.log" 2>&1
test -s "$bank/contact_bank.pt"
printf 'BANK_READY %s\n' "$bank"

"$python" -u run_local_torque.py --observation-mode board --contact-bank "$bank/contact_bank.pt" --num-envs 512 \
  --seed 128902103 --anchored --initial "$selected" --updates 100 --out "$out" > "$out.log" 2>&1
test -s "$out/policy.pt"
printf 'TRAINING_COMPLETE %s\n' "$out"

validation="runs/handoff_specialist_validation_96"
"$python" -u run_local_torque.py --observation-mode board --num-envs 96 --seed 97615034 \
  --anchored --initial "$out/policy.pt" --out "$validation" > "$validation.log" 2>&1
printf 'VALIDATION_COMPLETE %s\n' "$validation"
