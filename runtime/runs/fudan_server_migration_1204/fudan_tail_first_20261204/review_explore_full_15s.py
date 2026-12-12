from pathlib import Path
import sys
import torch
from train_fudan_tail_first_v5 import keeps, review, setup, load_policy, save_json, status

root = Path.cwd()
out = root / "run_explore" / "full_15s"
out.mkdir(parents=True, exist_ok=True)
torch.set_num_threads(1)
with torch.cuda.stream(torch.cuda.Stream()):
    status(out, "full_15s_review")
    factory = setup(Path(sys.argv[1]), out)
    parent = load_policy(root / "start_tail.pt")
    candidate = load_policy(root / "run_explore" / "round_08" / "final.pt")
    batches = review(factory, (parent, candidate), (655631, 655633), 72, decisions_after_enable=1500)
    qualified = all(keeps(b) and b["rows"][1]["transfer"] >= 6 and b["rows"][1]["lift"] >= 2 for b in batches)
    save_json(out / "held.json", dict(qualified=qualified, batches=batches))
    status(out, "full_15s_done", qualified=qualified)
