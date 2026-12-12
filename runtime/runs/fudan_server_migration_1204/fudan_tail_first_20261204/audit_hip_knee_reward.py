import json
from pathlib import Path
import sys
import torch
from probe_fudan_tail_reward_hip_knee import replay, starts
from train_fudan_tail_first_v7 import setup,load_policy,save_json,status

def main():
    root=Path.cwd()
    out=root/"hip_knee_reward_audit"
    out.mkdir(exist_ok=True)
    ref=json.loads((root/"hip_knee_split"/"target_estimates.json").read_text())
    source=json.loads((root/"hip_knee_split"/"full_seated.json").read_text())
    poses=[a["qpos"][7:] for a in ref]
    motor=[a["motor_nm"] for a in ref]
    armed=[a["arm"] for a in source[0]["rows"] if a["arm"][0]==0 or a["arm"][5]==3]
    torch.set_num_threads(1)
    with torch.cuda.stream(torch.cuda.Stream()):
        factory=setup(Path(sys.argv[1]),out)
        actor=load_policy(root/"run_audited"/"round_05"/"probe_02.pt")
        _,_,onset=starts(factory,actor,12,655651)
        stages=[]
        for case in source:
            seed=case["seed"]
            status(out,"audit_replay",seed=seed)
            full,_,_=starts(factory,actor,36,seed)
            measured=replay(factory,actor,seed,full,onset,poses,motor,armed,full_seated=True,
                            compare_legs=True,reward_profile="sustain_real_transfer")
            stages.append(dict(seed=seed,rows=measured))
        passed=all(a["rows"][1]["reward_mean"]>a["rows"][0]["reward_mean"]+.003 and
                   all(x["unsupported_reward_max"]<1e-6 for x in a["rows"]) for a in stages)
        save_json(out/"audit.json",dict(passed=passed,batches=stages))
        status(out,"audit_done",passed=passed)
        if not passed:
            raise SystemExit(1)

if __name__=="__main__":
    main()
