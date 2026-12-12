"""Leave one successful and one failed full seated reset out of each board comparison."""
from itertools import product
from pathlib import Path
import json
import torch


def analyze(root):
    source=root/"observer_7/confirmation"
    reviews=json.loads((source/"result.json").read_text())["independent"]
    success=[i for i,r in enumerate(reviews) if r[1]["stand_ms"]>=1000]
    failure=[i for i,r in enumerate(reviews) if r[1]["stand_ms"]==0]
    board=torch.stack([torch.load(source/f"floor_{i+1}/commands.pt",weights_only=True)["history"][1,:70,-32:]
                       for i in range(len(reviews))])
    # Scale in board units with finite floors on nearly static channels.
    columns=[0,1,3,4,5,9,10,11,12,13,14,15,16,17,18]
    floors=torch.tensor([.025,.025,.005,.005,.005,.01,.01,.01,.01,.025,.025,.025,.025,.025,.025])
    windows=[]
    prior=source.parent/"policy"
    old=next(r for r in json.loads((prior/"result.json").read_text())["checks"] if r["checkpoint"]=="candidate_23.pt")
    check_board=torch.stack([torch.load(prior/f"floor_23_{i+1}/commands.pt",weights_only=True)["history"][1,:70,-32:]
                             for i in range(len(old["independent"]))])
    for end in range(15,71,5):
        x=board[:,end-5:end,columns].mean(1)
        folds=[]
        for good,bad in product(success,failure):
            a=x[[i for i in success if i!=good]]
            b=x[[i for i in failure if i!=bad]]
            scale=torch.cat((a,b)).std(0).maximum(floors)
            valid=x[[good,bad]]
            da=((valid-a.mean(0))/scale).square().mean(1)
            db=((valid-b.mean(0))/scale).square().mean(1)
            margin=(db-da).tolist()
            folds.append(dict(success_reset=good+1,failure_reset=bad+1,margin=margin))
        valid=check_board[:,end-5:end,columns].mean(1)
        scale=x.std(0).maximum(floors)
        held_margin=(((valid-x[failure].mean(0))/scale).square()-((valid-x[success].mean(0))/scale).square()).mean(1)
        windows.append(dict(last_input_ms=(end-1)*10,folds=folds,prior_selection_margin=held_margin.tolist(),
                            success_votes=sum(f["margin"][0]>0 for f in folds),
                            failure_votes=sum(f["margin"][1]<0 for f in folds)))
    (root/"standing_campaign"/"board_separation.json").write_text(json.dumps(dict(
        unique_success_resets=len(success),unique_fail_resets=len(failure),
        prior_selection_stand_ms=[r[1]["stand_ms"] for r in old["independent"]],windows=windows),indent=2))


if __name__=="__main__":
    analyze(Path(__file__).resolve().parent/"whole_seated_prefix_audit_cuda")
