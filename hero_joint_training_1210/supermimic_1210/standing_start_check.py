import json
import torch
from standing_ppo import arm_training


@torch.inference_mode()
def check(out,actor,factory,ref,config,teacher,env_type,arm,seed):
    device=next(actor.parameters()).device
    result={}
    for case in (7,24):
        def capture(training):
            env=env_type(factory,36,seed,ref)
            try:
                teacher.configure(env,config)
                if training:
                    arm_training(env,case,seed,torch.zeros(1,6,device=device),arm)
                else:
                    arm(env,seed)
                h=env.history.flatten(1)
                actor.reset_episode()
                actions=actor.actor(h)[0].tanh()
                driver=env.e.wheel_plant.hero_port().driver
                return {k:v.cpu().clone() for k,v in dict(qpos=env.e.qpos,qvel=env.e.qvel,board_history=h,
                              control=env.parameter,initial_actions=actions,routing=actor.route[:,None],
                              driver=driver.value,driver_queue=driver.buffer.transpose(0,1).flatten(1)).items()}
            finally:
                env.e.close()
        normal=capture(False)
        training=capture(True)
        result[case]={}
        for k,x in training.items():
            delta=(x[:18]-normal[k][case]).abs()
            result[case][k]=dict(maximum=float(delta.max()),per_column_max=delta.amax(0).tolist(),
                                 exact_lanes=int((delta.amax(1)==0).sum()))
    (out/"start_check.json").write_text(json.dumps(result,indent=2))
