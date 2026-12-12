from pathlib import Path
import sys
import torch
from fudan_hip_guide import HipKneeExploration
from train_fudan_tail_first_v9 import CONFIG,TailEnv,HORIZON,setup,load_policy,vary_seated_starts,save_json,status

@torch.no_grad()
def audit_one(factory, actor, seed, hip, guided):
    env=TailEnv(factory,72,seed,CONFIG["sustain_real_transfer"],False)
    vary_seated_starts(env,seed,None)
    env.forward()
    guide=HipKneeExploration(env,actor,hip/"target_estimates.json",hip/"pose_arms.json")
    i=guide.indices
    for _ in range(int(env.e.pre_enable_wait.max())+220):
        hist=env.history
        proposed=actor(hist[:,-1],hist.flatten(1))
        env.step(actor.targets(guide(proposed) if guided else proposed),HORIZON)
    signals=env.sequence
    row=dict(tail=int((signals.times[i,0]>=0).sum()),share_pct=100*float(signals.share_best[i].mean()),
             reward_paid=float(signals.transfer_paid[i].sum()),hip=int(((env.reason[i]&1)!=0).sum()))
    env.e.close()
    return row

def main():
    root=Path.cwd()
    out=root/"hip_exploration_preflight_v9"
    out.mkdir(exist_ok=True)
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        factory=setup(Path(sys.argv[1]),out)
        actor=load_policy(root/"run_audited"/"round_05"/"probe_02.pt")
        results=[]
        for seed in (655687,655689):
            status(out,"checking_hip_exploration",seed=seed)
            rows=[audit_one(factory,actor,seed,root/"hip_knee_split",guided) for guided in (False,True)]
            results.append(dict(seed=seed,rows=rows))
        passed=all(b["rows"][1]["tail"]>=.90*b["rows"][0]["tail"] and
                   b["rows"][1]["hip"]<=b["rows"][0]["hip"] and
                   b["rows"][1]["share_pct"]>=b["rows"][0]["share_pct"]+.35 and
                   b["rows"][1]["reward_paid"]>b["rows"][0]["reward_paid"] for b in results)
        save_json(out/"audit.json",dict(passed=passed,batches=results))
        status(out,"hip_exploration_audit_done",passed=passed)
        if not passed:
            raise SystemExit(1)

if __name__=="__main__":
    main()
