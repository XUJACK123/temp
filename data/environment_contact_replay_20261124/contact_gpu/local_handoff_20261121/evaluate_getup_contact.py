"""Replay a fixed actor with contact and actuator telemetry from before each reset."""
import argparse
from pathlib import Path
import sys

import numpy as np
import torch

import run_local_torque as trainer
from portable_wheelleg import WheelLegEnv, angles

COLUMNS = (
    "age", "phase", "done", "belly_N", "right_N", "left_N", "clearance_m",
    "pitch_deg", "pitch_rate_rad_s", "right_wheel_rad_s", "left_wheel_rad_s",
    "right_hip_pos_rad", "right_knee_pos_rad", "left_hip_pos_rad", "left_knee_pos_rad",
    "right_hip_drive_Nm", "right_knee_drive_Nm", "left_hip_drive_Nm", "left_knee_drive_Nm",
    "right_hip_delivered_Nm", "right_knee_delivered_Nm", "left_hip_delivered_Nm", "left_knee_delivered_Nm",
    "right_hip_effort_Nm", "right_knee_effort_Nm", "left_hip_effort_Nm", "left_knee_effort_Nm",
    "forbidden_contact", "observer_valid", "spring_limited", "support_ticks", "ready_ticks",
)
LEGS = [0, 1, 3, 4]
HANDOFF_COLUMNS = (
    "roll_pitch_rad", "real_height_error_m", "board_height_error_m", "board_wheel_spread_m",
    "real_gyro_max_rad_s", "board_gyro_max_rad_s", "observed_speed_m_s",
    "real_posture_error_rad", "board_posture_error_rad", "observer_confidence",
    "parked", "board_latched", "board_ready_ticks", "pre_reanchor_travel_m",
)

def run():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--telemetry", type=Path, required=True)
    parser.add_argument("--telemetry-steps", type=int, default=349)
    parser.add_argument("--handoff-signals", action="store_true")
    parser.add_argument("--simulation-wheel-damping", type=float, nargs="+")
    parser.add_argument("--simulation-handoff", nargs="+", choices=("native","sync","fade","sync_fade"))
    args, remaining = parser.parse_known_args()
    original_load = trainer.load_controller
    if args.handoff_signals or args.simulation_wheel_damping or args.simulation_handoff:
        def load_controller(mode):
            if mode != "board":
                raise ValueError("Handoff telemetry needs board observation mode")
            folder = original_load(mode)
            task_cls = sys.modules["seated_torque_task"].SeatedTorqueTask
            init = task_cls.__init__
            def assign(task, env, *a, **kw):
                env.handoff_probe_task = task
                init(task, env, *a, **kw)
                if args.simulation_wheel_damping:
                    gains = env.tensor(args.simulation_wheel_damping)
                    gain = gains[torch.arange(task.num_envs,device=env.device) % len(gains)]
                    env.transfer_test_gain = gain
                    advance = env.step
                    def with_wheel_damping(actions):
                        wheels, belly, _ = env._contact_values()
                        allowed = ((env.phase == 1) & ~task.board_latched & ~belly & (wheels.amin(-1) >= .08)
                                   & (env._clearance() >= .03) & env.observer.valid)
                        correction = (-gain*env.observer.velocity[:,0]).clamp(-2.0,2.0) * allowed
                        task.motor_residual[:,[2,5]] += correction[:,None]
                        return advance(actions)
                    env.step = with_wheel_damping
                if args.simulation_handoff:
                    choices = args.simulation_handoff
                    group = torch.arange(task.num_envs,device=env.device) % len(choices)
                    sync = env.tensor([("sync" in k) for k in choices]).bool()[group]
                    fade = env.tensor([("fade" in k) for k in choices]).bool()[group]
                    env.handoff_probe_group = group
                    env.board_transfer_allowed = ~sync
                    advance = env.step
                    def practice_handoff(actions):
                        env.board_transfer_allowed = ~sync | task.board_latched
                        x = (task.board_stable / 35.).clamp(0.,1.)
                        actor_weight = 1.-x.square()*(3.-2.*x)
                        task.motor_residual.mul_(torch.where(fade, actor_weight, 1.)[:,None])
                        return advance(actions)
                    env.step = practice_handoff
            task_cls.__init__ = assign
            return folder
        trainer.load_controller = load_controller
    original = WheelLegEnv._get_dones
    frames = []

    def record(env):
        travel = (env.qpos[:,:2]-env.slide_origin).norm(dim=-1) if args.handoff_signals else None
        done, timeout = original(env)
        if len(frames) < args.telemetry_steps:
            force = env.contacts.data.net_forces_w
            _, _, other = env._contact_values()
            measured = env.motor_response.value * env.motor_effectiveness
            groups = [
                env.age, env.phase, done | timeout, force[:, env.belly_contact, 2],
                force[:, env.wheel_contacts[0], 2], force[:, env.wheel_contacts[1], 2],
                env._clearance(), torch.rad2deg(angles(env.qpos[:, 3:7])[:, 1]), env.qvel[:, 4],
                env.qvel[:, 8], env.qvel[:, 11], *env.qpos[:, [7, 8, 10, 11]].unbind(-1),
                *env.drive[:, LEGS].unbind(-1), *measured[:, LEGS].unbind(-1),
                *env.qfrc[:, [6, 7, 9, 10]].unbind(-1), other, env.observer.valid, env.pressure_limited,
                env.support_ticks, env.stable,
            ]
            if args.handoff_signals:
                task = env.handoff_probe_task
                board_height, board_spread = task._estimate_clearance()
                q = env.robot.data.joint_pos[:, env.ids]
                groups += [
                    angles(env.qpos[:, 3:7])[:, :2].abs().amax(-1),
                    (env._clearance() - env.height).abs(), (board_height - env.height).abs(), board_spread,
                    env.qvel[:, 3:6].abs().amax(-1), env.rollout_omega.abs().amax(-1),
                    env.observer.velocity[:, 0].abs(), env._leg_offsets(q).abs().amax(-1),
                    env._leg_offsets(env._reported_positions(q)).abs().amax(-1), env.observer.confidence,
                    task.parked, task.board_latched, task.board_stable, travel,
                ]
            if args.simulation_wheel_damping:
                groups.append(env.transfer_test_gain)
            if args.simulation_handoff:
                groups.append(env.handoff_probe_group)
            frames.append(torch.stack(groups, dim=1))
        return done, timeout

    if "--prefix-eval-steps" not in remaining:
        for flag in ("--record-cases", "--exhaust-evaluation"):
            if flag not in remaining:
                remaining.append(flag)
    sys.argv = [sys.argv[0], *remaining]
    WheelLegEnv._get_dones = record
    try:
        trainer.main()
    finally:
        WheelLegEnv._get_dones = original
        trainer.load_controller = original_load
    data = torch.stack(frames).cpu().numpy()
    columns = COLUMNS + (HANDOFF_COLUMNS if args.handoff_signals else ())
    if args.simulation_wheel_damping:
        columns += ("simulation_wheel_damping",)
    if args.simulation_handoff:
        columns += ("simulation_handoff_group",)
    np.savez_compressed(args.telemetry, frames=data, columns=columns)

if __name__ == "__main__":
    run()
