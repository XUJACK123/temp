from pathlib import Path
import json
import sys
import torch
from train_fudan_tail_first_v9 import keeps,review,setup,load_policy,save_json,status

root=Path.cwd()
source=root/"run_guided_extension"/"round_13"
out=root/"run_guided_extended_freeze"/"round_13"
candidate=source/"final.pt"
held=json.loads((source/"held.json").read_text())
if held["qualified"]:
    raise SystemExit(0)
out.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(1)
with torch.cuda.stream(torch.cuda.Stream()):
    status(out,"full_15s_review")
    factory=setup(Path(sys.argv[1]),out)
    parent=load_policy(root/"start_tail.pt")
    actor=load_policy(candidate)
    batches=review(factory,(parent,actor),(655731,655733),72,decisions_after_enable=1500)
    qualified=all(keeps(b) and b["rows"][1]["transfer"]>=6 and b["rows"][1]["lift"]>=2 for b in batches)
    (out/"final.pt").symlink_to(candidate)
    save_json(out/"held.json",dict(qualified=qualified,profile=held["profile"],batches=batches))
    status(out,"full_15s_done",qualified=qualified)
