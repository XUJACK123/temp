"""Test whether estimated contact poses survive the nominal plant and PD dynamics."""
import argparse
from itertools import product
import json
from pathlib import Path

import torch

import coordination_target_control as pd
from fudan_recover import HORIZON, SIDE_ORDER
from train_fudan_tail_first_v9 import CONFIG, TailEnv, save_json, setup, status


def inverse_arguments(env, qpos):
    e = env.e
    c = e.coordination_target_controller
    q = e._reported_positions(qpos[:, 7:])
    zero = torch.zeros_like(q)
    spring, _ = e.plant.spring(q, zero)
    return q, zero, c.reference, e.plant.linkage(q), e.plant.sign, spring, c.scale


def commanded_target(env, qpos, motor):
    c = env.e.coordination_target_controller
    return pd.requests_to_targets(motor, *inverse_arguments(env, qpos)).clamp(c.minimum, c.maximum)


def initial_state(env, qpos, motor, initial_target):
    e = env.e
    e.qpos.copy_(qpos)
    e.qvel.zero_()
    e.warmstart.zero_()
    e.qfrc.zero_()
    e.pre_enable_wait.zero_()
    e.phase.fill_(1)
    e.age.fill_(60)
    e.motor_response.value.copy_(motor)
    e.motor_response.buffer.copy_(motor.expand_as(e.motor_response.buffer))
    e.drive.copy_(motor)
    e.observer.last_q.copy_(e._reported_positions(qpos[:, 7:]))
    e.observer.qd.zero_()
    c = e.coordination_target_controller
    c.action.copy_(initial_target)
    c.active.fill_(True)
    env.latest.copy_(initial_target[:, SIDE_ORDER])
    env.prior.copy_(env.latest)
    env.prior2.copy_(env.latest)
    env.forward()
    env.history.copy_(env.frame()[:, None])


def test_cases(estimates, static_pose, static_motor, low_branches=None):
    cases = []
    low = [] if low_branches is None else [min((r for r in branch if r["valid"]), key=lambda r:r["target_mm"])
                                            for branch in low_branches]
    for seat, trials in enumerate(estimates, 1):
        for estimate in trials:
            if estimate["valid"] and estimate["belly_fraction"] in (.50, .25):
                for height_mm, ramp_steps, balance in product((-2., 0., 2.), (0, 20, 50), (0., 35., -35.)):
                    row=dict(seat=seat,label=f"support_{1.-estimate['belly_fraction']:.2f}",
                             qpos=estimate["qpos"],motor=estimate["motor_nm"],height_mm=height_mm,
                             ramp_steps=ramp_steps,balance=balance)
                    if low:
                        for target in low if ramp_steps else low[:1]:
                            cases.append(dict(row, goal_qpos=target["qpos"],goal_motor=target["motor_nm"],
                                              goal_mm=target["target_mm"]))
                    else:
                        cases.append(row)
    for index, (pose, motor) in enumerate(zip(static_pose, static_motor, strict=True)):
        cases.append(dict(seat=0, label=f"standing_{index}", qpos=pose, motor=motor,
                          height_mm=0., ramp_steps=0, balance=35.))
    for target in low:
        for shift,balance in product((-2.,0.,2.),(0.,35.,-35.)):
            cases.append(dict(seat=0,label=f"low_standing_{target['target_mm']}",qpos=target["qpos"],
                              motor=target["motor_nm"], height_mm=shift,ramp_steps=0,balance=balance))
    return cases


@torch.no_grad()
def run_probe(factory, cases, out, seed=656011):
    env = TailEnv(factory, len(cases), seed, CONFIG["ordered"], False)
    e = env.e
    c = e.coordination_target_controller
    qpos = e.tensor([case["qpos"] for case in cases])
    nominal = qpos.clone()
    qpos[:, 2] += e.tensor([case["height_mm"] for case in cases]) / 1000.
    motor = e.tensor([case["motor"] for case in cases])
    initial_target = commanded_target(env, nominal, motor)
    initial_state(env, qpos, motor, initial_target)
    stand_pose = e.tensor([r.get("goal_qpos",factory[2]["support_pose"][1]) for r in cases])
    stand_motor = e.tensor([r.get("goal_motor",factory[2]["support_motor"][1]) for r in cases])
    stand_target = commanded_target(env, stand_pose, stand_motor)
    ramp = e.tensor([case["ramp_steps"] for case in cases])
    balance = e.tensor([case["balance"] for case in cases])
    plant = e.wheel_plant
    wheels = list(pd.WHEELS)
    wheel_joints = [plant.joints[i] for i in wheels]
    vertical_streak = torch.zeros((env.n, 3), device=env.device, dtype=torch.long)
    vertical_max = torch.zeros_like(vertical_streak)
    peak_z = torch.zeros_like(balance)
    peak_share = torch.zeros_like(balance)
    records = []
    bank = {}
    for tick in range(145):
        progress = ((tick - 15.) / ramp.clamp_min(1.)).clamp(0., 1.) * (ramp > 0)
        progress = progress.square() * (3. - 2. * progress)
        command = initial_target.lerp(stand_target, progress[:, None])
        xmat = plant.xmat[:, plant.base]
        forward = xmat[:, :2, 0]
        forward = forward / forward.norm(dim=1, keepdim=True).clamp_min(1e-6)
        com = env.axle_com - plant.geom_pos[:, plant.wheels, :2].mean(1)
        lead = (com * forward).sum(1)
        speed = (e.qvel[:, :2] * forward).sum(1)
        lateral = xmat[:, :, 1]
        motion_sign = (plant.axes[:, wheel_joints] * lateral[:, None]).sum(2).sign()
        wheel_speed = (balance * (lead + .16 * speed)).clamp(-8., 8.)
        command[:, wheels] = motion_sign * wheel_speed[:, None] / c.scale[wheels]
        env.step(command.clamp(c.minimum, c.maximum)[:, SIDE_ORDER], HORIZON)
        wheel, belly, other = e._contact_values()
        belly_force = env.belly_force()
        height = e._clearance()
        both = (~env.done) & ~other & (wheel.amin(1) >= .12) & (env.wheel_ground_gap().amax(1) <= .003)
        transfer = both & (wheel.sum(1) >= .50) & (belly_force <= .50)
        carried = both & ~belly & (wheel.sum(1) >= .55)
        gates = torch.stack((transfer, carried & (height >= .003), carried & (height >= .015)), 1)
        if tick >= 10:
            vertical_streak.copy_(torch.where(gates, vertical_streak + 1, 0))
            vertical_max.copy_(vertical_max.maximum(vertical_streak))
            peak_z.copy_(peak_z.maximum(torch.where(carried, height, 0.)))
            peak_share.copy_(peak_share.maximum(torch.where(both, torch.minimum(wheel.sum(1), 1. - belly_force), 0.)))
        if tick % 5 == 0:
            values = torch.column_stack((wheel, belly_force, height, lead, e.qpos[:, 2], env.reason))
            records.append(values.cpu())
        if tick in (19, 29, 39, 49, 64, 79, 99, 119, 144):
            quiet = e.qvel[:, 3:6].abs().amax(1) < .6
            ids = (quiet & (vertical_streak[:, 0] >= 5) & ~env.done).nonzero().flatten()
            if len(ids):
                bank[tick] = dict(case=ids.cpu(), state={k:v.cpu() for k,v in env.capture(ids).items()})
    result = []
    data = torch.stack(records).transpose(0, 1).tolist()
    for index, case in enumerate(cases):
        result.append(dict(case, transfer_ms=10 * int(vertical_max[index, 0]),
                           loaded_3mm_ms=10 * int(vertical_max[index, 1]),
                           loaded_15mm_ms=10 * int(vertical_max[index, 2]),
                           peak_support_percent=100 * float(peak_share[index]),
                           peak_loaded_mm=1000 * float(peak_z[index]), reason=int(env.reason[index]),
                           every_50ms=data[index]))
    save_json(out / "cases.json", result)
    if bank:
        torch.save(bank, out / "physical_snapshots.pt")
    env.e.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "estimates", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--low-branch", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    estimates = json.loads(args.estimates.read_text())
    low = json.loads(args.low_branch.read_text()) if args.low_branch else None
    with torch.cuda.stream(torch.cuda.Stream()):
        factory = setup(args.inputs, args.out)
        cases = test_cases(estimates, factory[2]["support_pose"], factory[2]["support_motor"], low)
        status(args.out, "simulating_nominal_support", cases=len(cases))
        run_probe(factory, cases, args.out)
    status(args.out, "support_probe_complete")


if __name__ == "__main__":
    main()
