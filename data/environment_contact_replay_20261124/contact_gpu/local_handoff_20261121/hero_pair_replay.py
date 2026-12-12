"""Branch the same simulator, observer and delay-line state into RL and HERO recovery."""
import argparse
import json
from pathlib import Path
import sys
from types import MethodType
from textwrap import dedent
import inspect

import torch
import warp as wp
import mujoco_warp as mjw
from hero_pair_capture import EXPERIMENT, ROOT, SEED, launch, runner
from handoff_curriculum import tensors
from hero_pair_control import FRAMES, LowLeg, offset_from_cad
from portable_wheelleg import WheelLegEnv
from observer import angles


def main():
    p=argparse.ArgumentParser()
    p.add_argument("actor",choices=["final","initial"])
    p.add_argument("--config",type=Path,required=True)
    p.add_argument("--tag",default="paired")
    p.add_argument("--wheel-assist",action="store_true")
    p.add_argument("--readiness",action="store_true")
    p.add_argument("--fresh-seed",type=int,default=SEED)
    p.add_argument("--locked-wheel",action="store_true")
    a=p.parse_args()
    directory=EXPERIMENT if a.fresh_seed==SEED else EXPERIMENT/f"fresh_{a.fresh_seed}"
    bank=torch.load(directory/f"{a.actor}_support.pt",weights_only=True)
    ids=bank["case_id"].tolist()
    n=len(ids)
    arms=[("rl",(1,1,1),0),("sham",(1,1,1),0)]
    for mode in (() if a.readiness else (("wheel05","wheel15") if a.wheel_assist else ("literal","geometry"))):
        for sign in FRAMES:
            for span in ((100,) if a.wheel_assist else (30,2400)):
                arms.append((mode,sign,span))
    if a.locked_wheel:
        if not a.wheel_assist: raise ValueError("Use the wheel-assist adapter")
        arms=arms[:2]+[("wheel05",(1,-1,-1),100),("wheel15",(1,1,1),100)]
    def label(arm):
        mode,sign,span=arm
        return mode if span==0 else f"{mode}_{''.join('+' if v>0 else '-' for v in sign)}_{span}"
    labels=list(map(label,arms))
    resultfile=directory/f"{a.actor}_{a.tag}.json"
    if resultfile.exists():
        raise FileExistsError(resultfile)
    load=runner.load_controller
    def loader(mode):
        folder=load(mode)
        from seated_torque_task import SeatedTorqueTask
        init,step=SeatedTorqueTask.__init__,SeatedTorqueTask.step
        def initialize(task,*args,**kwargs):
            init(task,*args,**kwargs)
            env=task.env
            dev=env.device
            def tile(key):
                v=bank[key].to(dev)
                return v.repeat((len(arms),)+(1,)*(v.ndim-1))
            for key,target in tensors(task).items():
                target.copy_(tile(key))
            for key in bank:
                if key.startswith("extra."):
                    setattr(env,key[6:],tile(key))
            motor=env.motor_response
            motor.buffer.copy_(torch.roll(tile("motor.buffer").transpose(0,1),motor.cursor,dims=0))
            for key in task.observation.keys():
                task.observation[key].copy_(tile("obs."+key))
            with wp.ScopedStream(env.stream):
                mjw.forward(env.wmodel,env.data)
            env.contacts.update()
            frame=env.tensor([x[1] for x in arms]).repeat_interleave(n,0)
            literals=torch.tensor([x[0]=="literal" for x in arms],device=dev).repeat_interleave(n)
            assist_limit=env.tensor([.05 if x[0]=="wheel05" else .15 for x in arms]).repeat_interleave(n)
            task.spans=torch.tensor([x[2] for x in arms],device=dev).repeat_interleave(n)
            teacher=LowLeg(env.drive,a.config,offset_from_cad(env.model),frame,literals,env.plant.ratio)
            task.tail=0
            task.recovery_ticks=torch.zeros_like(env.age)
            task.board_ever=torch.zeros_like(env.fresh)
            task.board_streak=torch.zeros_like(env.age)
            task.qualified_pass=torch.zeros_like(env.fresh)
            task.clips=torch.zeros_like(env.age)
            task.demands=torch.zeros_like(env.drive)
            task.post_hold=torch.zeros_like(env.age)
            task.run_hold=torch.zeros_like(env.age)
            task.until_release=torch.ones_like(env.fresh)
            if a.readiness:
                task.best=torch.full_like(env.age,float("inf"),dtype=torch.float32)
                task.best_gate=torch.zeros(env.num_envs,8,device=dev)
                task.best_tick=torch.zeros_like(env.age)
                task.gate_trace=[]
            get_dones=env._get_dones
            def record():
                alive=~task.cohort_done
                done,timeout=get_dones()
                board=task.board_latched
                task.board_ever |= alive & board
                task.board_streak.copy_(torch.where(alive&board&(env.phase>=2),task.board_streak+1,0))
                task.qualified_pass |= alive & env.last_success & (task.board_streak>=1000)
                task.run_hold.copy_(torch.where(alive&(task.live_support>0),task.run_hold+1,0))
                task.post_hold.copy_(torch.maximum(task.run_hold,task.post_hold))
                return done,timeout
            env._get_dones=record
            # Reuse the normal 2 ms motor path and its torque-speed clamp, current
            # delay, spring and contacts. Only the requested motor vector changes.
            src=dedent(inspect.getsource(WheelLegEnv._apply_action))
            anchor="    upper = self.cap"
            noise="torch.randn_like(self.rollout_omega)"
            assert src.count(anchor)==1 and src.count(noise)==1
            rng=torch.Generator(device=dev).manual_seed(a.fresh_seed+931)
            def common_noise():
                return torch.randn((n,3),device=dev,generator=rng).repeat(len(arms),1)
            def request(original,q,qd):
                if not task.any_teaching:
                    return original
                out=teacher(q,qd,angles(env.robot.data.root_quat_w),env.rollout_omega,env.observer.velocity[:,0])
                active=task.teaching
                if a.wheel_assist:
                    # Project the teacher correction onto the two wheel axes,
                    # preserve the RL hip/knee requests, and slew in for 100 ms.
                    cap=assist_limit[:,None]*env.cap[[2,5]]
                    delta=(out[:,[2,5]]-original[:,[2,5]]).clamp(-cap,cap)
                    out=original.clone()
                    out[:,[2,5]]+=delta*min(1.,task.tail/10.)
                if not torch.isfinite(out[active]).all():
                    raise FloatingPointError("Nonfinite HERO output on an active branch")
                task.demands.copy_(torch.maximum(task.demands,torch.where(active[:,None],out.abs(),0.)))
                task.clips.add_(active & (out.abs()>env.cap).any(1))
                return torch.where(active[:,None],out,original)
            src=src.replace(noise,"common_noise()").replace(anchor,
                "    motor = torch.lerp(motor, self.torque_command, self.torque_weight) + self.torque_residual\n"
                "    motor = hero_request(motor,q,qd)\n"+anchor)
            gl=dict(WheelLegEnv._apply_action.__globals__,hero_request=request,common_noise=common_noise)
            exec(compile(src,"<paired_hero_driver>","exec"),gl)
            env._apply_action=MethodType(gl["_apply_action"],env)
        def paired(task,action):
            if a.readiness:
                env=task.env
                q=env._reported_positions(env.robot.data.joint_pos[:,env.ids])
                z,spread=task._estimate_clearance()
                metrics=torch.stack((
                    angles(env.robot.data.root_quat_w)[:,:2].abs().amax(1)/.13962634,
                    spread/.030,(z-env.height).abs()/.020,
                    env.rollout_omega.abs().amax(1)/.5,env.observer.velocity[:,0].abs()/.08,
                    env._leg_offsets(q).abs().amax(1)/.15,
                    .5/env.observer.confidence.clamp_min(1.e-6),(~env.observer.valid).float()*2),1)
                score=(metrics-1).clamp_min(0).sum(1)
                better=(~task.cohort_done)&(task.live_support>0)&(score<task.best)
                task.best=torch.where(better,score,task.best)
                task.best_gate=torch.where(better[:,None],metrics,task.best_gate)
                task.best_tick=torch.where(better,task.tail,task.best_tick)
                signals=torch.cat((metrics, env.rollout_omega, env.observer.velocity[:, :1],
                                   env.qvel[:, [8, 11]], env.drive, action, task.board_stable[:,None],
                                   ((env.phase>0)&~task.cohort_done)[:,None], (task.live_support>0)[:,None]),1)
                task.gate_trace.append(signals[:n].clone())
            task.until_release &= ~task.board_latched & ~task.cohort_done
            task.teaching=(task.tail<task.spans)&task.until_release
            task.any_teaching=bool(task.teaching.any())
            task.recovery_ticks+=task.teaching
            task.tail+=1
            result=step(task,action)
            if task.tail%200==0:
                print("PAIR",a.actor,task.tail,"alive",int((~task.cohort_done).sum()),flush=True)
            if task.cohort_done.all() or task.tail>=2400:
                def by_arm(v,num):
                    return v.reshape(len(arms),n,*v.shape[1:])[num].tolist()
                archive=json.loads((ROOT/'heldout300_20261123'/a.actor/'cases.json').read_bytes())['cases'] if a.fresh_seed==SEED else None
                out={"actor":a.actor,"case_id":ids,"fork_tick":bank["capture_tick"].tolist(),
                     "seed":a.fresh_seed,"capture_support_ms":300,"branch_ticks":task.tail,"archive_pass":[archive["passed"][i] for i in ids] if archive else None,"arms":{}}
                for i,name in enumerate(labels):
                    out["arms"][name]={k:by_arm(v,i) for k,v in
                        dict(success=task.qualified_pass,sim_pass=task.ever_pass,board=task.board_ever,
                             physical=task.ever_handoff,finished=task.cohort_done,post_hold=task.post_hold,
                             requested_peak=task.demands,clip_substeps=task.clips,teacher_ticks=task.recovery_ticks).items()}
                    if a.readiness:
                        out["arms"][name].update(best_gate_ratios=by_arm(task.best_gate,i),best_tick=by_arm(task.best_tick,i))
                resultfile.write_text(json.dumps(out,allow_nan=False))
                if a.readiness:
                    torch.save(dict(cases=ids, tick_seconds=task.env.step_dt,
                                    frames=torch.stack(task.gate_trace).cpu()),
                               resultfile.with_suffix(".pt"))
                print("COMPLETE",a.actor,[(key,sum(v["success"]),sum(v["board"])) for key,v in out["arms"].items()],flush=True)
            return result
        SeatedTorqueTask.__init__=initialize
        SeatedTorqueTask.step=paired
        return folder
    runner.load_controller=loader
    launch(a.actor,n*len(arms),directory/(a.actor+"_"+a.tag+"_run"),a.fresh_seed)


if __name__=="__main__":
    main()
