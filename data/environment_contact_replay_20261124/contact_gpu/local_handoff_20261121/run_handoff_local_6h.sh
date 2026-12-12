#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
python="$HOME/zhongzhuang-wsl-gpu/ref_document/fifty_mujoco/.venv/bin/python"
baseline="runs/six_hour_pair_original_96/status.json"
specialist="runs/handoff_specialist_validation_96/status.json"

for ((i=0;i<144;i++)); do
  if [[ -f "$baseline" ]]; then
    state=$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1])).get("state","unknown"))' "$baseline")
    case "$state" in
      complete) break ;;
      error) exit 1 ;;
    esac
  fi
  sleep 5
done
test "${state:-waiting}" = complete

proof="runs/six_hour_start.json"
selected=$("$python" - "$baseline" "$specialist" "$proof" <<'PY'
import hashlib,json,sys
from pathlib import Path
paths=[Path("inputs/reachable_getup_20261121/long_torque_3h_resume/policy.pt"),
       Path("runs/handoff_specialist_512/policy.pt")]
scores=[json.loads(Path(f).read_text()) for f in sys.argv[1:3]]
for p,s in zip(paths,scores):
    if (s["state"]!="complete" or s["seed"]!=97615034 or s["finished"]!=96
            or s["observation_mode"]!="board" or s["backend"]!="mujoco-warp"):
        raise ValueError("Mismatched local test conditions")
    if hashlib.sha256(p.read_bytes()).hexdigest()!=s["checkpoint_sha256"]:
        raise ValueError("A tested checkpoint differs from its report")
old,new=(s["completed_stand_10s"] for s in scores)
winner=int(new>old)
chosen=paths[winner]
payload={"paired_seed":97615034,"paired_worlds":96,"baseline_complete":old,
         "specialist_complete":new,"selected_complete":scores[winner]["completed_stand_10s"],
         "baseline_handoff":scores[0]["handoffs"],"specialist_handoff":scores[1]["handoffs"],
         "selected_model":"specialist" if winner else "original",
         "selected_checkpoint":str(chosen),"checkpoint_sha256":scores[winner]["checkpoint_sha256"],
         "budget_seconds":21600}
if payload["selected_complete"]<=0:
    raise ValueError("No local checkpoint passed the paired rollout")
Path(sys.argv[3]).write_text(json.dumps(payload,indent=2)+"\n")
print(chosen)
PY
)
printf 'START_WEIGHT %s\n' "$selected"

bank="runs/six_hour_late_bank"
"$python" -u run_local_torque.py --observation-mode board --collect-contact-bank --stability-curriculum \
  --num-envs 192 --seed 128902104 --anchored --initial "$selected" --out "$bank" > "$bank.log" 2>&1
test -s "$bank/contact_bank.pt"
printf 'LATE_BANK_READY %s\n' "$bank"

smoke="runs/six_hour_stability_smoke"
"$python" -u run_local_torque.py --observation-mode board --stability-curriculum --contact-bank "$bank/contact_bank.pt" \
  --num-envs 128 --updates 4 --seed 128902105 --anchored --initial "$selected" --out "$smoke" > "$smoke.log" 2>&1
"$python" - "$smoke/status.json" <<'PY'
import json,sys
s=json.load(open(sys.argv[1]))
if s["state"]!="complete" or s["update"]!=4 or s["transition_restores"]<=0 or s["max_unassisted_ms"]<=0:
    raise ValueError("The stability preflight did not complete with physical support")
print("PREFLIGHT_OK",s["samples"],s["transition_restores"],s["max_unassisted_ms"])
PY

run="runs/handoff_local_6h"
"$python" -u run_local_torque.py --observation-mode board --stability-curriculum --contact-bank "$bank/contact_bank.pt" \
  --num-envs 512 --local-budget-seconds 21600 --local-readiness "$proof" --seed 128902106 \
  --anchored --initial "$selected" --out "$run" > "$run.log" 2>&1
test -s "$run/policy.pt"
printf 'TRAINING_COMPLETE %s\n' "$run"

for kind in before after; do
  checkpoint="$selected"
  if [[ "$kind" == after ]]; then checkpoint="$run/policy.pt"; fi
  out="runs/handoff_local_6h_${kind}_96"
  "$python" -u run_local_torque.py --observation-mode board --num-envs 96 --seed 97615036 \
    --anchored --initial "$checkpoint" --out "$out" > "$out.log" 2>&1
done
"$python" - <<'PY'
import json
from pathlib import Path
paired={}
for stage in ("before","after"):
    s=json.loads(Path(f"runs/handoff_local_6h_{stage}_96/status.json").read_text())
    assert s["seed"]==97615036 and s["state"]=="complete" and s["finished"]==96
    paired[stage]={k:s[k] for k in ("checkpoint_sha256","supported_50ms","handoffs","completed_stand_10s")}
report={"seed":97615036,"worlds":96,"progress":paired}
Path("runs/handoff_local_6h_final_pair.json").write_text(json.dumps(report,indent=2)+"\n")
print("FINAL_PAIR",json.dumps(report))
PY
