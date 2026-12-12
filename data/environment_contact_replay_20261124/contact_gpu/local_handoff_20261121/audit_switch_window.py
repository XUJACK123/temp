"""Frozen-policy replay: align physical and observed motion with board handoff."""
import argparse
import subprocess
import sys
from pathlib import Path

import torch

import run_local_torque as runner
from transfer_recovery import save_json
from handoff_curriculum import capture


IDS = [16, 76, 125, 202, 238]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--aligned", action="store_true")
    args = parser.parse_args()
    original_loader = runner.load_controller

    def loader(mode):
        folder = original_loader(mode)
        from seated_torque_task import SeatedTorqueTask
        init = SeatedTorqueTask.__init__

        def install(task, *init_args, **kwargs):
            init(task, *init_args, **kwargs)
            env = task.env
            ids = torch.tensor(IDS, device=env.device)
            dwell = torch.zeros_like(env.age)
            engaged = torch.zeros_like(task.board_latched)
            failed = engaged.clone()
            peak = dwell.clone()
            takeover_tick = torch.full_like(env.age, -1)
            drop_tick = takeover_tick.clone()
            last_motor = env.drive.clone()
            rows = []
            forks = []
            motor_samples = []
            sample_chunks = []
            tick = 0
            policy_gate = task._board_standing
            done_hook = env._get_dones
            motor_step = env._apply_action
            gates = None
            prior_dwell = None

            def sample_motor():
                motor_step()
                if (env._sim_step_counter-1) % 4 == 0:
                    data = env.robot.data
                    fields = (data.root_quat_w, env._reported_positions(data.joint_pos[:,env.ids]),
                              env.rollout_omega,env.observer.velocity[:,:1],env.observer.confidence[:,None],
                              env.observer.valid[:,None],(env.phase>0)[:,None],(~task.cohort_done)[:,None])
                    motor_samples.append(torch.cat(fields,dim=1))
                    if len(motor_samples) == 250:
                        sample_chunks.append(torch.stack(motor_samples).cpu())
                        motor_samples.clear()

            def audit_policy():
                nonlocal gates, prior_dwell
                from observer import angles
                data = env.robot.data
                z, spread = task._estimate_clearance()
                q = env._reported_positions(data.joint_pos[:,env.ids])
                attitude = angles(data.root_quat_w)
                ratios = torch.stack((attitude[:,:2].abs().amax(1)/.13962634, spread/.030,
                    (z-env.height).abs()/.020, env.rollout_omega.abs().amax(1)/.5,
                    env.observer.velocity[:,0].abs()/.08, env._leg_offsets(q).abs().amax(1)/.15,
                    .5/env.observer.confidence.clamp_min(1.e-6), (~env.observer.valid).float()*2), 1)
                prior_dwell = task.board_stable.clone()
                ready = (ratios<=1).all(1) & (env.phase>0)
                choose = (ready & (prior_dwell >= 99) & ~task.board_latched & ~task.cohort_done).nonzero().flatten()
                if choose.numel():
                    fork = capture(task,choose)
                    fork["world"] = choose
                    for key in ("pressure_limited","goal","last_success","reset_terminated"):
                        fork["additional."+key] = getattr(env,key)[choose]
                    forks.append({k:v.cpu() for k,v in fork.items()})
                active = ~task.cohort_done & ~failed
                dwell.copy_(torch.where(active & ready, dwell+1, 0))
                peak.copy_(torch.maximum(peak,dwell))
                # First valid sample has elapsed time zero. 101 samples span 1 s at 100 Hz.
                new = active & ~engaged & (dwell>=101)
                takeover_tick[new] = tick
                engaged.logical_or_(new)
                lost = active & engaged & ~ready
                drop_tick[lost] = tick
                failed.logical_or_(lost)
                gates = torch.cat((ratios,env.rollout_omega,data.root_ang_vel_b,
                    data.joint_vel[:,env.ids][:,[2,5]],env.observer.velocity[:,:1],
                    task.board_latched[:,None],prior_dwell[:,None]),1)[ids]
                return policy_gate()

            def record():
                nonlocal tick
                live = ~task.cohort_done
                done, timeout = done_hook()
                wheel, belly, other = env._contact_values()
                post = torch.cat((env.rollout_omega,env.robot.data.root_ang_vel_b,env.drive,
                    env.motor_response.value*env.motor_effectiveness,last_motor,
                    task.board_latched[:,None], env.phase[:,None], env.last_ready[:,None],
                    live[:,None],done[:,None],timeout[:,None], wheel, belly[:,None],other[:,None],
                    env.robot.data.joint_vel[:,env.ids][:,[2,5]]),1)[ids]
                rows.append(torch.cat((gates,post),1))
                last_motor.copy_(env.drive)
                tick += 1
                if task.cohort_done.all() or tick>=env.max_episode_length:
                    if forks:
                        torch.save({k:torch.cat([f[k] for f in forks]) for k in forks[0]},args.out/"fork.pt")
                    frames = torch.stack(rows).cpu()
                    payload=dict(ids=IDS,frames=frames,tick_seconds=env.step_dt)
                    torch.save(payload,args.out/"switch_trace.pt")
                    if motor_samples:
                        sample_chunks.append(torch.stack(motor_samples).cpu())
                    cohort_samples = torch.cat(sample_chunks)
                    torch.save(cohort_samples[:,IDS].contiguous(),args.out/"motor_samples.pt")
                    native_rows = []
                    columns = ("enable_ms","handoff_ms","failed_ms","complete_ms","peak_ready_ms",
                               "last_observed_ms","failure")
                    for case in range(env.num_envs):
                        raw = cohort_samples[:,case].contiguous().numpy().astype("<f4",copy=False)
                        run = subprocess.run([str(args.out.parent/"replay_startup_samples")],
                                             input=raw.tobytes(),capture_output=True,check=True)
                        native_rows.append(dict(zip(columns,map(int,run.stdout.split()),strict=True)))
                    save_json(args.out/"native_cohort.json",native_rows)
                    save_json(args.out/"gate_audit.json",dict(peak=peak.tolist(), engaged=engaged.tolist(),
                        takeover=takeover_tick.tolist(), failed=failed.tolist(), drop=drop_tick.tolist(),
                        pose=task.initial_seat.tolist()))
                return done,timeout

            task._board_standing = audit_policy
            env._get_dones = record
            env._apply_action = sample_motor

        SeatedTorqueTask.__init__ = install
        return folder

    runner.load_controller = loader
    sys.argv = [sys.argv[0],"--environment","field-rear-transfer","--observation-mode","board",
                "--randomization-profile","mixed","--anchored","--rise-reference",args.reference,
                "--initial",args.weights,"--num-envs","300","--seed","2026112307","--record-cases",
                "--record-handoff-commands","--exhaust-evaluation","--out",str(args.out)]
    if args.aligned:
        sys.argv.append("--require-board-for-transfer")
    runner.main()


if __name__ == "__main__":
    main()
