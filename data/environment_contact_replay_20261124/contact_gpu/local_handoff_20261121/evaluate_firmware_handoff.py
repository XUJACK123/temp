"""Closed-loop sim diagnostic. The H723 guard selects the frozen balance actor."""
import argparse
import sys
from pathlib import Path

import torch

import run_local_torque as runner
from firmware_readiness import FirmwareReadiness, GATE_LIMITS
from transfer_recovery import save_json


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--header",required=True,type=Path)
    parser.add_argument("--weights",required=True)
    parser.add_argument("--reference",required=True)
    parser.add_argument("--environment",choices=("field-rear-transfer","field-load-v1"),default="field-rear-transfer")
    parser.add_argument("--out",required=True,type=Path)
    parser.add_argument("--num-envs",type=int,default=300)
    parser.add_argument("--seed",type=int,default=2026112307)
    parser.add_argument("--record-control-samples",action="store_true")
    args=parser.parse_args()
    loader=runner.load_controller

    def load(mode):
        folder=loader(mode)
        from seated_torque_task import SeatedTorqueTask
        constructor=SeatedTorqueTask.__init__
        def install(task,*params,**kwargs):
            constructor(task,*params,**kwargs)
            env=task.env
            guard=FirmwareReadiness(args.header,env.device)
            def stamp(): return torch.full_like(env.age,-1)
            enabled,first_ready,handoff,balance,failed,finished=[stamp() for _ in range(6)]
            physical_end,physical_complete=stamp(),stamp()
            overlap_start,strict_finish=stamp(),stamp()
            samples=[]
            gate_names=list(GATE_LIMITS)
            near_violations=torch.zeros(len(gate_names),device=env.device,dtype=torch.long)
            close_samples=torch.zeros((),device=env.device,dtype=torch.long)
            best_dwell=torch.zeros_like(env.age)
            block=0
            def flush():
                nonlocal block
                if samples:
                    torch.save(torch.stack(samples).cpu(),args.out/f"control_{block:03d}.pt")
                    samples.clear()
                    block+=1
            t=0
            apply=env._apply_action
            def advance():
                nonlocal t
                apply()
                if (env._sim_step_counter-1)%4: return
                data=env.robot.data
                live=~task.cohort_done & (env.phase>0) & (failed<0) & (finished<0)
                fields=(data.root_quat_w,env._reported_positions(data.joint_pos[:,env.ids]),env.rollout_omega,
                        env.observer.velocity[:,:1],env.observer.confidence[:,None],env.observer.valid[:,None],
                        (env.phase>0)[:,None],(~task.cohort_done)[:,None])
                sensor=torch.cat(fields,dim=1)
                ready=guard(sensor)
                if args.record_control_samples:
                    wheels=data.joint_vel[:,env.ids][:,[2,5]]
                    samples.append(torch.cat((sensor,ready[:,None],live[:,None],task.live_support[:,None],
                                             wheels,env.drive,env.motor_response.value*env.motor_effectiveness),dim=1))
                    if len(samples)==500:
                        flush()
                first=live & (enabled<0)
                enabled.masked_fill_(first,t)
                balance.masked_fill_(first & ready,t)
                rising=live & (balance<0) & (handoff<0)
                timeout=rising & (t-enabled>12000)
                first_ready.masked_fill_(rising & ~ready,-1)
                first_ready.masked_fill_(rising & ready & (first_ready<0),t)
                handoff.masked_fill_(rising & ~timeout & ready & (t-first_ready>=1000),t)
                best_dwell.copy_(torch.maximum(best_dwell,torch.where(rising & ready & (first_ready>=0),t-first_ready,0)))
                if t%10==0:
                    margins=guard(sensor,margins=True)
                    blocked=torch.stack([margins[k]<0 for k in gate_names],1)
                    close=rising & (task.live_support>=3) & (blocked.sum(1)<=3)
                    near_violations.add_((blocked & close[:,None]).sum(0))
                    close_samples.add_(close.sum())
                engaged=(handoff>=0)|(balance>=0)
                failed.masked_fill_(timeout|(live & engaged & ~ready),t)
                balance.masked_fill_(live & ready & (handoff>=0) & (balance<0) & (t-handoff>=300),t)
                finished.masked_fill_(live & ready & (balance>=0) & (t-balance>=10000),t)
                overlap=live & engaged & ready & (env.phase>=2) & (failed<0)
                overlap_start.masked_fill_(~overlap,-1)
                overlap_start.masked_fill_(overlap & (overlap_start<0),t)
                strict_finish.masked_fill_(overlap & (finished==t) & (t-overlap_start>=10000),t)
                t+=2
            env._apply_action=advance
            def select():
                task.board_latched.copy_(((handoff>=0)|(balance>=0)) & (failed<0) & ~task.cohort_done)
                return task.board_latched
            task._board_standing=select
            physical=task.hooks_dones
            def terminate():
                done,limit=physical()
                alive=~task.cohort_done
                physical_end.masked_fill_(alive & (done|limit),t)
                physical_complete.masked_fill_(alive & env.last_success,t)
                strict_finish.masked_fill_(alive & (done|limit) & ~env.last_success,-1)
                return done | (failed>=0) | (finished>=0), limit
            task.hooks_dones=terminate
            record=env._get_dones
            reported=False
            def summarize():
                nonlocal reported
                done,limit=record()
                if not reported and (bool(task.cohort_done.all()) or t>=env.max_episode_length*10):
                    reported=True
                    flush()
                    fields=dict(enable_ms=enabled,handoff_ms=handoff,balance_ms=balance,failed_ms=failed,
                                complete_ms=finished,physical_end_ms=physical_end,physical_success_ms=physical_complete,
                                qualified_ms=strict_finish,best_ready_ms=best_dwell,seat=task.initial_seat,peak_wheel_support_ticks=task.maximum_support)
                    reached=(handoff>=0)|(balance>=0)
                    save_json(args.out/"firmware_closed_loop.json",dict(seed=args.seed,worlds=env.num_envs,
                        reached=int(reached.sum()),lost_after_handoff=int((reached & (failed>=0)).sum()),
                        qualified=int((strict_finish>=0).sum()), completed=int((finished>=0).sum()), near_samples=int(close_samples), near_violations=dict(zip(gate_names,near_violations.tolist())),
                        censored_after_handoff=int((reached & (failed<0) & (finished<0)).sum()),
                        records={key:tensor.tolist() for key,tensor in fields.items()}))
                return done,limit
            env._get_dones=summarize
        SeatedTorqueTask.__init__=install
        return folder
    runner.load_controller=load
    sys.argv=[sys.argv[0],"--environment",args.environment,"--observation-mode","board",
              "--randomization-profile","mixed","--anchored","--rise-reference",args.reference,
              "--initial",args.weights,"--num-envs",str(args.num_envs),"--seed",str(args.seed),
              "--record-cases","--exhaust-evaluation","--out",str(args.out)]
    runner.main()


if __name__=="__main__":
    main()
