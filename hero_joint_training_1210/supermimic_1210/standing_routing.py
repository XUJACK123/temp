"""Evaluate a board-only third sitting-pose prototype, using development seeds."""
import json
import torch
from standing_baseline import evaluate_parent


@torch.inference_mode()
def compare(out,policy,factory,ref,config,teacher,env_type,arm,seed):
    fit_seed=541037
    env=env_type(factory,36,fit_seed,ref)
    try:
        teacher.configure(env,config)
        arm(env,fit_seed)
        features=policy.pose(env.history.flatten(1))
        third=features[env.seat==2].mean(0)
    finally:
        env.e.close()
    previous=policy.prototypes.clone()
    new=torch.cat((previous,third[None]))
    route=torch.tensor([0,1,0],device=new.device)
    out.mkdir(parents=True,exist_ok=True)
    torch.save(dict(fit_seed=fit_seed,prototypes=new,prototype_routes=route,
                    physics=config["physics"],parent="candidate_23.pt"),out/"candidate.pt")
    report={}
    for i,world in enumerate((541039,541043)):
        for adjusted in ((False,True) if i==0 else (True,False)):
            policy.prototypes=new if adjusted else previous
            if adjusted:
                policy.register_buffer("prototype_routes",route)
            elif hasattr(policy,"prototype_routes"):
                del policy.prototype_routes
            name=f"{world}_{'candidate' if adjusted else 'parent'}"
            evaluate_parent(out/name,policy,factory,ref,config,teacher,env_type,arm,seed,
                            runs=(0,),development_seed=world)
            rows=json.loads((out/name/"baseline.json").read_text())
            report[name]=[dict(seat=j,route0=sum(r["route"]==0 for r in rows if r["seat"]==j),
                               reached=sum(r["first_ms"] is not None for r in rows if r["seat"]==j),
                               s1=sum(r["bounded_ms"]>=1000 for r in rows if r["seat"]==j),
                               s10=sum(r["bounded_ms"]>=10000 for r in rows if r["seat"]==j))
                          for j in range(3)]
            (out/"comparison.json").write_text(json.dumps(report,indent=2))
