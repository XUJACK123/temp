"""Reproduce the 70 ms rise and replay its applied forces in native MuJoCo."""

import argparse
import csv
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
import warp as wp

from screen_hero_grounded_checkpoints import SupportTrace, review_paired, support_case
from train_hero_fold_1207 import digest, ref_data, setup, wheel_centers_in_frame
from train_hero_grounded_cycle import load_grounded_policy
from train_pure_rl import save_json
from train_support_campaign import load_residual
from train_support_reward_ab import EvaluationGate


SEED = 507101
CASE = 24
WORLD = 4 * 36 + CASE
TAPE_BEGIN = 1040
TAPE_END = 1160


class EndOfReplay(Exception):
    pass


class Gate(EvaluationGate):
    def __call__(self, env, history, actions):
        actions = super().__call__(env, history, actions)
        self.action = actions[WORLD].clone()
        self.blend_value = self.blend[WORLD - 72].clone()
        return actions


class ReplayTrace:
    def __init__(self, out, gate, prior):
        self.out, self.gate, self.prior = out, gate, prior
        self.frames, self.substeps = [], []

    def begin(self, env):
        self.env, self.e = env, env.e
        e = self.e
        self.qacc = wp.to_torch(e.data.qacc)
        self.runtime = {name: wp.to_torch(getattr(e.wmodel, name)) for name in
                        ("geom_friction", "dof_frictionloss", "dof_damping")}
        self.plant = e.wheel_plant
        self.initial_state = None
        self.wheelids = list(self.plant.wheels)
        self.floor = e.mj.geom("floor").id
        self.seat = int(env.seat[WORLD]) + 1
        mj.mj_saveModel(e.mj, str(self.out / "frozen_visual.mjb"), None)

    def selected(self, array):
        return array[WORLD if len(array) > 1 else 0]

    def substep(self, index):
        # Constraint forces refer to the collision solve for this integration step.
        c = self.e.contacts
        a, b = c.geoms.unbind(-1)
        belongs = (c.slots < c.total[0]) & (c.worlds == WORLD)
        floor = (a == self.floor) | (b == self.floor)
        body_geom = torch.where(a == self.floor, b, a)
        f = c.force[WORLD, c.address.long().clamp(0, c.force.shape[1] - 1)].clamp_min(0.)
        z = c.frames[:, 0, 2] * torch.where(a == self.floor, 1., -1.)
        inside = belongs & floor & (c.address >= 0)
        by_wheel = torch.stack([body_geom == geom for geom in self.wheelids])
        wheel_force = ((inside & by_wheel) * (f * z)).sum(-1)
        others = (torch.where(inside & ~by_wheel.any(0), f * z, 0.)).sum().reshape(1)
        self.substeps.append({name: value.clone() for name, value in dict(
            qpos=self.e.qpos[WORLD], qvel=self.e.qvel[WORLD], warm=self.e.warmstart[WORLD],
            qacc=self.qacc[WORLD], effort=self.e.qfrc[WORLD], load=wheel_force, other_load=others,
            **{key: self.selected(array) for key, array in self.runtime.items()}).items()})

    def sample(self, env, enabled):
        e, i = self.e, WORLD
        wheel, belly, other = e._contact_values()
        angles = env.angles(e.qpos[:, 3:7])[:, :2]
        time = int(env.elapsed[i]) * 10
        hub = self.plant.geom_pos[i, self.wheelids]
        target = e.coordination_target_controller
        action = getattr(self.gate, "action", e.qfrc[i] * 0.)[-6:]
        blend = getattr(self.gate, "blend_value", env.elapsed[i] * 0)
        state = torch.cat((e.qpos[i], e.qvel[i], e._clearance()[i:i+1]*1000,
                           wheel[i], env.wheel_ground_gap()[i]*1000, angles[i],
                           (hub[:, 2] - e.qpos[i, 2])*1000, wheel_centers_in_frame(env)[i, :, 0]*1000,
                           e.drive[i], e.qfrc[i, 6:], action, blend.reshape(1),
                           (target.reference + target.scale * target.action)[i],
                           self.e.xipos[i, 1:, 2], torch.stack((belly[i], other[i], enabled[i], env.reason[i]))))
        self.frames.append((time, state.clone()))
        tick_ms = (len(self.frames)-1)*10
        if tick_ms == TAPE_BEGIN:
            self.initial_state = [e.qpos[i].clone(), e.qvel[i].clone(), e.warmstart[i].clone()]
            e.observe_contact_step = self.substep
        if len(self.substeps) == (TAPE_END - TAPE_BEGIN) * 2 and getattr(e, "observe_contact_step", None) is not None:
            del e.observe_contact_step
        if tick_ms == 1250:
            self.finish(SEED)
            raise EndOfReplay

    def finish(self, seed):
        ms, frames = zip(*self.frames)
        data = torch.stack(frames).cpu().numpy()
        substeps = {key: torch.stack([row[key] for row in self.substeps]).cpu().numpy()
                    for key in self.substeps[0]}
        assert len(self.substeps) == (TAPE_END - TAPE_BEGIN) * 2, len(self.substeps)
        e = self.e
        pos, vel, warm = (value.cpu().numpy() for value in self.initial_state)
        k = e.mj.nq + e.mj.nv
        shown = slice(99, 116)
        error = abs(data[shown, k:k+5] - self.prior[shown][:, [3, 8, 9, 6, 7]])
        self.error = float((error / [10., .5, .5, 5., 5.]).mean())
        self.max_delta = error.max(axis=0)
        self.saved = self.out / "candidate.npz"
        np.savez_compressed(self.saved, ms=ms, frames=data, initial_qpos=pos, initial_qvel=vel,
                            initial_warm=warm, wheels=self.wheelids, body_mass=e.mj.body_mass,
                            weight=float(e.weight), seat=self.seat, **substeps)


def capture(args):
    plant = args.root / "motor_envelope_1208" / "candidate_frozen"
    physics = digest(plant / "wheel_plant.json")
    config = torch.load(args.checkpoint, map_location="cuda", weights_only=True)
    assert physics == config["physics"]
    original = load_grounded_policy(config).eval()
    start = load_residual(args.run.parent / "support_reward_ab/A.pt", physics)[0]
    saved = [load_residual(args.run / f"minute_{mark:02d}.pt", physics)[0] for mark in (5, 10, 15)]
    actors = (original, original, start, *saved)
    prior = np.load(args.run / f"review_{SEED}/seed_{SEED}.npz")["samples"][WORLD]
    torch.set_num_threads(1)
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        factory, ref = setup(plant, args.out), ref_data(args.root / "calibration", "held")
        best = float("inf")
        for attempt in range(args.attempts):
            gate = Gate(original)
            trace = ReplayTrace(args.out, gate, prior)
            try:
                review_paired(factory, ref, actors, (config,) * len(actors), SEED, 1500, trace, filter_actions=gate)
            except EndOfReplay:
                pass
            print(f"Replay {attempt+1}: distance {trace.error:.4f}, deltas {trace.max_delta.tolist()}", flush=True)
            if trace.error < best:
                best = trace.error
                trace.saved.replace(args.out / "replay.npz")
            else:
                trace.saved.unlink()
            if (trace.max_delta <= [.08, .025, .025, .08, .08]).all():
                break


def actual_gaps(model, state, wheels):
    orientation = state.geom_xmat[wheels].reshape(2, 3, 3)[:, 2, 2]
    r, halfwidth = model.geom_size[wheels, :2].T
    floor_z = state.geom_xpos[model.geom("floor").id, 2]
    return 1000 * (state.geom_xpos[wheels, 2] - r * np.sqrt(np.maximum(0, 1-orientation**2))
                   - halfwidth * abs(orientation) - floor_z)


def native_model(out):
    return mj.MjModel.from_binary_path(str(out / "frozen_visual.mjb"))


def native_replay(out, raw, start_ms, stop_ms, factor):
    model = native_model(out)
    model.opt.timestep /= factor
    if factor > 1:
        model.opt.iterations = 50
    d, kinematic = mj.MjData(model), mj.MjData(model)
    first = (start_ms - TAPE_BEGIN)*2
    for name in ("qpos", "qvel", "warm"):
        dst = getattr(d, "qacc_warmstart" if name == "warm" else name)
        dst[:] = raw[name][first-1] if first else raw[f"initial_{name}"]
    wheels = raw["wheels"]
    floor = model.geom("floor").id
    contact_force = np.zeros(6)
    rows = []
    for index in range(first, (stop_ms-TAPE_BEGIN)*2):
        for name in ("geom_friction", "dof_frictionloss", "dof_damping"):
            getattr(model, name)[:] = raw[name][index]
        d.qfrc_applied[:] = raw["effort"][index]
        for sub in range(factor):
            mj.mj_step(model, d)
            loads = np.zeros(2)
            other = 0.
            pairs = []
            for number, contact in enumerate(d.contact):
                pair = contact.geom.tolist()
                if floor not in pair or contact.efc_address < 0:
                    continue
                geom = pair[0] if pair[1] == floor else pair[1]
                mj.mj_contactForce(model, d, number, contact_force)
                vertical = float((contact.frame.reshape(3, 3).T @ contact_force[:3])[2])
                vertical *= 1. if pair[0] == floor else -1.
                pairs.append([model.geom(geom).name, float(contact.dist)*1000, vertical])
                if geom in wheels:
                    loads[np.flatnonzero(wheels == geom)[0]] += vertical
                else:
                    other += vertical
            kinematic.qpos[:] = d.qpos
            mj.mj_kinematics(model, kinematic)
            rows.append(dict(ms=TAPE_BEGIN + index*.5 + (sub+1)*.5/factor,
                             loads_bw=(loads/raw["weight"]).tolist(), other_load_bw=other/float(raw["weight"]),
                             gap_mm=actual_gaps(model, kinematic, wheels).tolist(),
                             qpos=d.qpos.tolist(), qvel=d.qvel.tolist(), contacts=pairs))
    return rows


def analyze(args):
    raw = np.load(args.out / "replay.npz")
    prior = np.load(args.run / f"review_{SEED}/seed_{SEED}.npz")["samples"][WORLD]
    model = native_model(args.out)
    nq, nv = model.nq, model.nv
    data, ms = raw["frames"], raw["ms"]
    k = nq+nv
    overlap = np.arange(99, 116)
    reference_error = abs(data[overlap, k:k+5] - prior[overlap][:, [3, 8, 9, 6, 7]])
    reproduction = bool(np.array_equal(prior[overlap, 0], ms[overlap]) and
                        (reference_error.max(axis=0) <= [.08, .025, .025, .08, .08]).all())
    native = {f"from_{start}_{factor}x": native_replay(args.out, raw, start, 1150, factor)
              for start, factor in ((1040, 1), (1070, 1), (1070, 2))}
    gaps = []
    d = mj.MjData(model)
    for pose in raw["qpos"]:
        d.qpos[:] = pose
        mj.mj_kinematics(model, d)
        gaps.append(actual_gaps(model, d, raw["wheels"]))
    gaps = np.asarray(gaps)
    sub_ms = TAPE_BEGIN + .5*np.arange(1, len(gaps)+1)
    warp = [dict(ms=t, loads_bw=(wheel / raw["weight"]).tolist(), gap_mm=gap.tolist(),
                 vz_mps=float(vel[2]), az_mps2=float(acc[2]), other_load_bw=float(other[0] / raw["weight"]))
            for t, wheel, gap, vel, acc, other in zip(sub_ms, raw["load"], gaps, raw["qvel"], raw["qacc"], raw["other_load"], strict=True)]

    def events(rows):
        def first_below(select):
            return next((row["ms"] for row in rows if row["ms"] >= 1080 and select(row["loads_bw"]) < .02), None)
        return {"wheel0_below_0p02_bw_ms": first_below(lambda x: x[0]),
                "wheel1_below_0p02_bw_ms": first_below(lambda x: x[1]),
                "both_below_0p02_bw_ms": first_below(max)}

    report = dict(seed=SEED, case=CASE+1, seat=int(raw["seat"]), checkpoint_sha=digest(args.run / "minute_10.pt"),
                  mujo_version=mj.__version__, timestep_ms=model.opt.timestep*1000,
                  wheel_geoms=[model.geom(i).name for i in raw["wheels"]],
                  weight_N=float(raw["weight"]), exact_reproduction=reproduction,
                  max_reproduction_delta=reference_error.max(axis=0).tolist(),
                  original_metrics=support_case(raw["seat"]-1, prior), events={"warp": events(warp)},
                  warp=warp, native=native)
    for label, rows in native.items():
        report["events"][label] = events(rows)
    save_json(args.out / "diagnosis.json", report)
    order = ["ms", "height_mm", "right_load_bw", "left_load_bw", "right_gap_mm", "left_gap_mm", "roll_rad", "pitch_rad",
             "right_hub_minus_base_z_mm", "left_hub_minus_base_z_mm", "right_hub_x_mm", "left_hub_x_mm"]
    with (args.out / "policy_ticks.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(order + [f"{name}{i}" for name in ("drive_", "effort_", "policy_", "blend_", "target_")
                                 for i in range(1 if name == "blend_" else 6)] + ["base_z_m", "base_vz_mps"])
        writer.writerows([int(t), *row[k:k+36], row[2], row[nq+2]] for t, row in zip(ms, data, strict=True))
    print(report["max_reproduction_delta"], report["events"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "checkpoint", "run", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--analysis-only", action="store_true")
    parser.add_argument("--attempts", type=int, default=8)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.analysis_only:
        capture(args)
    analyze(args)


if __name__ == "__main__":
    main()
