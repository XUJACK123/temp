"""Pair first-action alternatives at the same observed, loaded handoff states."""
import argparse
import inspect
import subprocess
import sys
from pathlib import Path
from textwrap import dedent
from types import MethodType

import mujoco_warp as mjw
import torch
import warp as wp

from handoff_curriculum import tensors
from portable_wheelleg import WheelLegEnv
from transfer_recovery import save_json
import run_local_torque as runner


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("capture",type=Path)
    parser.add_argument("--weights",required=True)
    parser.add_argument("--reference",required=True)
    parser.add_argument("--out",required=True,type=Path)
    args=parser.parse_args()
    bank=torch.load(args.capture,weights_only=True)
    replicas=8
    worlds=bank["world"].tolist()
    n=len(worlds)*replicas
    arms=("balance","repeat_balance","rise_one_more_tick")
    load=runner.load_controller
    def loader(mode):
        folder=load(mode)
        from seated_torque_task import SeatedTorqueTask
        original_init=SeatedTorqueTask.__init__
        def install(task,*params,**kwargs):
            original_init(task,*params,**kwargs)
            env=task.env
            def tile(key):
                values=bank[key].to(env.device)
                return values.repeat((len(arms)*replicas,)+(1,)*(values.ndim-1))
            for key,t in tensors(task).items():
                t.copy_(tile(key))
            for key in bank:
                if key.startswith("additional."):
                    field=key.split(".",1)[1]
                    restored=tile(key)
                    if hasattr(env,field):
                        getattr(env,field).copy_(restored)
                    else:
                        setattr(env,field,restored)
            motor=env.motor_response
            motor.buffer.copy_(torch.roll(tile("motor.buffer").transpose(0,1),motor.cursor,dims=0))
            for key in task.observation.keys():
                task.observation[key].copy_(tile("obs."+key))
            with wp.ScopedStream(env.stream):
                mjw.forward(env.wmodel,env.data)
            env.contacts.update()
            tick=0
            arm=torch.arange(len(arms),device=env.device).repeat_interleave(n)
            original_gate=task._board_standing
            def select():
                latched=original_gate()
                if tick==0 and not latched.all():
                    raise ValueError("Restored snapshot did not reproduce initial handoff")
                return latched & ((arm!=2) | (tick!=0))
            task._board_standing=select
            source=dedent(inspect.getsource(WheelLegEnv._apply_action))
            source=runner.replace_exact(source,"    upper = self.cap",
                "    motor = torch.lerp(motor, self.torque_command, self.torque_weight) + self.torque_residual\n    upper = self.cap")
            rng=torch.Generator(device=env.device).manual_seed(683319)
            def common_noise():
                return torch.randn((n,3),device=env.device,generator=rng).repeat(len(arms),1)
            source=runner.replace_exact(source,"torch.randn_like(self.rollout_omega)","common_noise()")
            scope=dict(WheelLegEnv._apply_action.__globals__,common_noise=common_noise)
            exec(compile(source,"<matched_first_action>","exec"),scope)
            apply=MethodType(scope["_apply_action"],env)
            board_samples=[]
            def apply_and_measure():
                apply()
                if (env._sim_step_counter-1)%4==0:
                    data=env.robot.data
                    board_samples.append(torch.cat((data.root_quat_w,env._reported_positions(data.joint_pos[:,env.ids]),
                        env.rollout_omega,env.observer.velocity[:,:1],env.observer.confidence[:,None],
                        env.observer.valid[:,None],(env.phase>0)[:,None],(~task.cohort_done)[:,None]),dim=1))
            env._apply_action=apply_and_measure
            rows=[]
            original_done=env._get_dones
            valid_sequence=torch.ones_like(task.fresh)
            def sample():
                nonlocal tick
                alive=(~task.cohort_done).clone()
                done,timeout=original_done()
                from observer import angles
                data=env.robot.data
                z,spread=task._estimate_clearance()
                q=env._reported_positions(data.joint_pos[:,env.ids])
                ready=((angles(data.root_quat_w)[:,:2].abs().amax(1)<=.13962634)&
                    (spread<=.030)&((z-env.height).abs()<=.020)&(env.rollout_omega.abs().amax(1)<=.5)&
                    (env.observer.velocity[:,0].abs()<=.08)&(env._leg_offsets(q).abs().amax(1)<=.15)&
                    (env.observer.confidence>=.5)&env.observer.valid)
                valid_sequence.logical_and_(alive & ~done & ~timeout & ready)
                fields=(alive[:,None],(done|timeout)[:,None],ready[:,None],valid_sequence[:,None],
                        env.rollout_omega,data.root_ang_vel_b,env.drive,motor.value*env.motor_effectiveness)
                rows.append(torch.cat(fields,1).reshape(len(arms),replicas,len(worlds),-1).cpu())
                tick+=1
                if tick==30 or task.cohort_done.all():
                    frames=torch.stack(rows)
                    samples=torch.stack(board_samples).cpu().contiguous()
                    reader=args.capture.parent.parent/"branch_reader"/"replay_startup_samples"
                    bits=[]
                    for raw in samples.unbind(1):
                        encoded=subprocess.run([str(reader),"--ready-stream"],input=raw.contiguous().numpy().tobytes(),
                                               capture_output=True,check=True).stdout
                        if len(encoded)!=len(samples):
                            raise ValueError("Incomplete board readiness stream")
                        bits.append(torch.tensor(list(encoded),dtype=torch.bool))
                    exact=torch.stack(bits,dim=1).reshape(len(samples),len(arms),replicas,len(worlds))
                    torch.save(dict(arms=arms,worlds=worlds,frames=frames,board_ready_2ms=exact),args.out/"paired.pt")
                    results={}
                    for j,world in enumerate(worlds):
                        trials=frames[:,:,:,j]
                        results[str(world)]={}
                        for i,label in enumerate(arms):
                            y=trials[:,i]
                            board=exact[:,i,:,j]
                            results[str(world)][label]=dict(
                                first_abs_yaw=float(y[0,:,6].abs().median()),
                                first_abs_physical_yaw=float(y[0,:,9].abs().median()),
                                first_request_nm=y[0,:,10:16].median(0).values.tolist(),
                                survived_ready_100ms=int(y[9,:,3].sum()) if len(y)>=10 else 0,
                                survived_ready_300ms=int(y[29,:,3].sum()) if len(y)>=30 else 0,
                                board_ready_first_100ms=int((board[:50].all(0) & ~y[:10,:,1].bool().any(0)).sum()) if len(board)>=50 else 0,
                                board_ready_first_300ms=int((board[:150].all(0) & ~y[:30,:,1].bool().any(0)).sum()) if len(board)>=150 else 0)
                        keep=trials[0,0,:,10:16]
                        results[str(world)]["first_max_request_change_nm"]={
                            label:float((trials[0,i,:,10:16]-keep).abs().max())
                            for i,label in enumerate(arms[1:],1)}
                    save_json(args.out/"comparison.json",dict(replicas=replicas,windows=results))
                return done,timeout
            env._get_dones=sample
        SeatedTorqueTask.__init__=install
        return folder
    runner.load_controller=loader
    sys.argv=[sys.argv[0],"--environment","field-rear-transfer","--observation-mode","board",
              "--randomization-profile","mixed","--anchored","--rise-reference",args.reference,
              "--initial",args.weights,"--num-envs",str(n*len(arms)),"--seed","683319","--record-cases",
              "--prefix-eval-steps","30","--out",str(args.out)]
    runner.main()


if __name__=="__main__":
    main()
