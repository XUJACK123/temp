"""Closed-loop imitation of the measured Hero fold, followed by seated-rise PPO."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from board_field_env import FieldEnv
from benchmark_local_frozen_policies import load_actor
from coordination_target_control import VirtualLegTargets, joint_to_motor, motor_to_joint, wrap
from supermimic_dynamics import action_of
from train_board_field import collect, new_policy, save_checkpoint, setup
from train_fudan_recover import vary_seated_starts
from train_pure_rl import save_json, update

WINDOW = 45
LEGS = (0, 1, 3, 4)
SOURCE_HASH = "3694fbbe079c82f3f7a80f28d521d79634d54214f10f1a14e59518126800e853"
PLANT_HASH = "b9047928835fa5a90c629601dc31fdb1eb2f6e7e40cbd720dc38bc5424a618bd"
MODES = ("direct", "stock", "fit")


class FoldTargets(VirtualLegTargets):
    """Bilateral virtual-joint angle and wheel-rate servo at the motor tick."""
    def __init__(self, e, reference, scale):
        super().__init__(e, reference, scale)
        self.kp = e.drive.new_full((len(e.drive), 1), 15.)
        self.kd = e.drive.new_ones((len(e.drive), 1))
        self.wheel_kd = e.drive.new_full((len(e.drive), 1), .10)
        self.mask.fill_(True)

    def request(self, q, qd, direct):
        error = self.reference + self.scale * self.action - q
        error[:, (0, 3)] = wrap(error[:, (0, 3)])
        spring, _ = self.plant.spring(q, self.zero_velocity)
        effort = self.kp * error - self.kd * qd
        effort[:, (1, 4)] -= spring
        effort[:, (2, 5)] = self.wheel_kd * error[:, (2, 5)]
        request = joint_to_motor(effort, self.plant.linkage(q), self.plant.sign)
        return torch.where(self.mask[:, None], torch.where(self.active[:, None], request, 0.), direct)


def geometry(env):
    e, p = env.e, env.e.wheel_plant
    rot = p.xmat[:, p.base]
    h = [p.joints[i] for i in (0, 3)]
    k = [p.joints[i] for i in (1, 4)]
    axle = p.geom_pos[:, p.wheels]
    upper = torch.bmm(p.anchors[:, k] - p.anchors[:, h], rot)
    lower = torch.bmm(axle - p.anchors[:, k], rot)
    direction_h = -torch.bmm(p.axes[:, h], rot)[..., 1].sign()
    direction_k = -torch.bmm(p.axes[:, k], rot)[..., 1].sign()
    return upper[..., (0, 2)], lower[..., (0, 2)], direction_h, direction_k


def wheel_centers_in_frame(env):
    e = env.e
    plant = e.wheel_plant
    hubs = plant.geom_pos[:, plant.wheels] - e.qpos[:, None, :3]
    return torch.bmm(hubs, env.rotation(e.qpos[:, 3:7]))


def lift_scores(wheel, height, belly, other, angles, rate, upright, belly_load):
    alignment = torch.exp(-angles.square().sum(1) / .21**2 - rate.square().sum(1) / 1.8**2)
    weak = (wheel.amin(1) / .12).clamp(0, 1)
    total = (wheel.sum(1) / .55).clamp(0, 1)
    load = torch.minimum(weak, total) * ~other
    off_belly = (1. - belly_load).clamp(0.,1.)
    clearance = ((height-.003) / .077).clamp(0, 1)
    return torch.column_stack((
        .003 * load * off_belly * alignment,
        .010 * load * ~belly * clearance,
        .015 * load * ~belly * clearance * alignment,
        .008 * upright,
    ))


def reward_audit(out, device):
    names = ("seated", "tuck_then_lose_load", "airborne_lift", "supported_lift", "sustained_upright")
    wheel=torch.tensor([[.045,.055],[.10,.11],[.0,.0],[.18,.40],[.25,.35]],device=device)
    height=wheel.new_tensor([.0,.013,.06,.055,.095])
    belly=height<=0.
    other=torch.zeros_like(belly)
    angles=wheel.new_tensor([[.02,.05],[.12,.16],[.20,.20],[.06,.09],[.01,.03]])
    rate=wheel.new_tensor([[.0,.0],[.20,.60],[.8,1.],[.08,.18],[.0,.03]])
    terms=lift_scores(wheel,height,belly,other,angles,rate,height>.08,1-wheel.sum(1))
    total=terms.sum(1)
    if not (float(total[4])>float(total[3])>max(float(total[0]),float(total[1]),float(total[2]))):
        raise ValueError("Unexpected loaded lift reward ordering")
    save_json(out/"reward_audit.json",dict(per_tick=dict(zip(names,total.tolist(),strict=True)),
                  component_order=["prepare_transfer","loaded_clearance","loaded_balance","upright"],
                  note="Representative phase states. Real frozen rollout return is checked separately."))


def planar_angle(vec):
    return torch.atan2(vec[..., 0], -vec[..., 1])


def ref_data(folder, split):
    data = np.load(folder / "measured_prefix.npz")
    ids = {"train": (0, 2, 3, 4, 5), "held": range(6, 12), "video": (1, 12)}[split]
    cases = []
    for i in ids:
        time = data[f"run{i:02d}_time"]
        # Firmware order left/right. Simulation order right/left.
        vector = data[f"run{i:02d}_local"][:, ::-1].copy()
        wheel = data[f"run{i:02d}_axis_rate"][:, [5, 4]]
        ref = np.column_stack((vector.reshape(-1, 4), wheel, data[f"run{i:02d}_cmd"]))
        query = np.arange(0, WINDOW * 10 + 1, 10)
        cases.append(np.column_stack([np.interp(query, time, a) for a in ref.T]))
    return torch.tensor(np.stack(cases), device="cuda", dtype=torch.float32)


class FoldEnv(FieldEnv):
    use_field_rewards = False

    def __init__(self, factory, count, seed, reference):
        self.reference_motion = reference
        super().__init__(factory, count, seed, "A", course=(0, 0, 0, 0, 100), stress="nominal",
                         wheel_stiction=False)
        e = self.e
        e.coordination_target_controller = FoldTargets(e, self.coordination_target_reference,
                                                       self.coordination_target_scale)
        self.parameter = e.drive.new_zeros((self.n, 9))
        self.parameter[:] = e.tensor([15., 1., 1., 0., 1., 0., 0., 0., 0.])
        self.folded = self.done.clone()
        self.deep_folded = self.done.clone()
        self.deep_progress = self.peak.new_zeros(self.n)
        self._base = None

    def reset(self, ids):
        super().reset(ids)
        e = self.e
        if e.wheel_plant.hero_profile is not None:
            # These poses are measured after a stationary wait at the board's
            # enable frame. Start at that observation instead of adding a new
            # second of passive evolution to the measured initial state.
            seated = ids[self.kind[ids] == 4]
            e.pre_enable_wait[seated] = 0
            e.phase[seated] = 1
            e.age[seated] = 0
        if hasattr(self, "folded"):
            self.folded[ids] = False
            self.deep_folded[ids] = False
            self.deep_progress[ids] = 0.

    @property
    def inner(self):
        return self.e.coordination_target_controller

    def apply_control(self):
        self.inner.kp[:, 0] = self.parameter[:, 0]
        self.inner.kd[:, 0] = self.parameter[:, 1]

    def measured(self, tick):
        indices = self.ids % len(self.reference_motion)
        return self.reference_motion[indices, tick.clamp(0, WINDOW)]

    def step(self, action, horizon):
        active = (self.e.phase > 0) & ~self.done
        _, ended, timeout = super().step(action, horizon)
        state = self.observation()[1]
        upper, lower, _, _ = geometry(self)
        current_length = (upper + lower).norm(dim=-1)
        coordinated = (upper + lower)[..., 0].diff(dim=1).abs()[:, 0] < .065
        folded = active & ~ended & coordinated & (self.elapsed <= 57)
        self.folded |= folded & (current_length.amax(1) < .255)
        self.deep_folded |= folded & (current_length.amax(1) < .200)
        wheel, height = state[:, :2], state[:, 2]
        belly, other = state[:, 3] > .5, state[:, 4] > .5
        angles = self.angles(self.e.qpos[:, 3:7])[:, :2]
        rate = self.e.qvel[:, 3:5]
        # Preserve the measured prefix. Once past it, reward only physical
        # support, clearance and balance, with a smooth scoring ramp.
        target = self.measured(self.elapsed)[:, :4].reshape(-1, 2, 2)
        target_length = target.norm(dim=-1)
        minimum = .175 if self.e.wheel_plant.hero_profile is not None else .216
        projected_target = target * (minimum / target_length.clamp_min(.06)).clamp_min(1.)[:, :, None]
        prefix_score = torch.exp(-((upper + lower) - projected_target).square().sum(2).mean(1) / .10**2)
        prefix = (self.elapsed <= WINDOW) * .005 * prefix_score
        rise = ((self.elapsed.float() - 27.) / 18.).clamp(0, 1)
        belly_load = (self.e.contacts.data.net_forces_w[:, self.e.belly_contact, 2]
                      .clamp_min(0.) / self.e.weight)
        terms = lift_scores(wheel,height,belly,other,angles,rate,self.duration[:,2]>0,belly_load)
        compact = ((.255-current_length.amax(1))/.065).clamp(0.,1.)
        signed_center = (upper + lower)[...,0]
        position_score = torch.exp(-(signed_center + .12).square().mean(1) / .10**2)
        synchronized = torch.exp(-signed_center.diff(dim=1)[:,0].square() / .06**2)
        current = compact * position_score * synchronized
        in_transition = (self.elapsed >= 29) & (self.elapsed <= 80) & active & ~ended & ~other
        improved = torch.maximum(current*in_transition,self.deep_progress)
        depth_reward = .25*(improved-self.deep_progress)
        self.deep_progress.copy_(improved)
        reward = prefix + depth_reward + rise * terms.sum(1)
        reward -= .30 * ended
        return torch.where(active, reward, 0.), ended, timeout

    def capture(self, ids):
        state = super().capture(ids)
        if self.e.wheel_plant.hero_profile is not None:
            drive = self.e.wheel_plant.hero_port().driver
            state["hero_driver_value"] = drive.value[ids].clone()
            state["hero_driver_queue"] = torch.roll(drive.buffer[:,ids],-drive.cursor,0).transpose(0,1).clone()
        state.update(fold_parameters=self.parameter[ids].clone(), folded=self.folded[ids].clone(),
                     deep_folded=self.deep_folded[ids].clone(), deep_progress=self.deep_progress[ids].clone())
        return state

    def restore(self, ids, state, picks, forward=True):
        super().restore(ids,state,picks,forward=forward)
        if self.e.wheel_plant.hero_profile is not None:
            drive = self.e.wheel_plant.hero_port().driver
            drive.value[ids] = state["hero_driver_value"][picks]
            drive.buffer[:,ids] = torch.roll(state["hero_driver_queue"][picks].transpose(0,1),drive.cursor,0)
        for name in ("folded","deep_folded","deep_progress"):
            getattr(self,name)[ids] = state[name][picks]
        self.parameter[ids] = state["fold_parameters"][picks]
        self.apply_control()

    def init_geometry(self):
        upper, lower, hs, ks = geometry(self)
        alpha = planar_angle(upper)
        beta = wrap(planar_angle(lower) - alpha)
        reach = upper + lower
        self._base = (alpha, beta, upper.norm(dim=-1), lower.norm(dim=-1), hs, ks, reach,
                      self.e._reported_positions(self.e.qpos[:, 7:]).clone())

    def targets(self, tick, follow=False):
        alpha, beta, upper, lower, hs, ks, start, nominal = self._base
        k, d, time_factor, ahead, depth, angle_add, wheel_gain, release, teach = self.parameter.unbind(1)
        scaled = (time_factor * tick + ahead).round().long().clamp(0, WINDOW)
        motion = self.measured(scaled)
        init = self.measured(torch.zeros_like(scaled))[:, :4].reshape(-1, 2, 2)
        measured = motion[:, :4].reshape(-1, 2, 2)
        desired_length = start.norm(dim=-1) + depth[:, None] * (measured.norm(dim=-1) - init.norm(dim=-1))
        bend = ((desired_length.square() - upper.square() - lower.square()) / (2 * upper * lower)
                ).clamp(-.999, .999).acos() * beta.sign()
        theta = (planar_angle(start) + wrap(planar_angle(measured) - planar_angle(init))
                 + angle_add[:, None] * (scaled[:, None] / 40.))
        # Optional teaching continuation after the measured fold. It moves the
        # wheel ray toward its support position as the legs extend under load.
        if follow:
            blend = ((tick - 42.) / 22.).clamp(0., 1.)[:, None]
            length = desired_length.lerp(.288 + release[:, None], blend)
            bend = ((length.square() - upper.square() - lower.square()) / (2 * upper * lower)
                    ).clamp(-.999, .999).acos() * beta.sign()
            theta = theta.lerp(theta.new_tensor(.04), blend)
        cmd = nominal.clone()
        cmd[:, (1, 4)] += (bend - beta) / ks
        rel = torch.atan2(lower * bend.sin(), upper + lower * bend.cos())
        cmd[:, (0, 3)] += wrap(theta - alpha - rel) / hs
        cmd[:, (2, 5)] = wheel_gain[:, None] * motion[:, 4:6]
        e = self.e
        if e.wheel_plant.hero_profile is not None:
            q = e._reported_positions(e.qpos[:, 7:])
            qd = e.observer.qd
            hero = self.measured((tick+ahead).round().long())[:, 6:12]
            req = e.wheel_plant.hero_port().convert_out(hero,e.qpos[:,7:])
            req[:, (2,5)] = hero[:, (5,4)]
            force = motor_to_joint(req, e.plant.linkage(q), e.plant.sign)
            spring, _ = e.plant.spring(q,torch.zeros_like(q))
            force[:, (1,4)] += spring
            empirical = q + (force + qd*d[:,None])/k[:,None]
            empirical[:, (0,3)] = q[:, (0,3)] + wrap(empirical[:, (0,3)] - q[:, (0,3)])
            empirical[:, (2,5)] = qd[:, (2,5)] + req[:, (2,5)]/.10
            amount = teach*((51.-tick)/6.).clamp(0.,1.)
            cmd = torch.lerp(cmd,empirical,amount[:,None])
            # Braking targets use the observed rate, with a little margin
            # for the 10 ms hold and the measured motor delay.
            qd_h=qd[:,(0,3)]
            limit=self.hip_range
            lower=limit[0]+.022-.022*qd_h.clamp(-5.,0.)
            upper=limit[1]-.022-.022*qd_h.clamp(0.,5.)
            cmd[:,(0,3)] = torch.maximum(lower,torch.minimum(upper,cmd[:,(0,3)]))
        return ((cmd - self.coordination_target_reference) / self.coordination_target_scale).clamp(-.99, .99)


def arm(env, seed, on_step=None):
    vary_seated_starts(env, seed, None)
    env.forward()
    if on_step is not None:
        on_step()
    for _ in range(int(env.e.pre_enable_wait.max()) + 3):
        if bool(((env.e.phase > 0) | env.done).all()):
            break
        env.step(env.zero, 1500)
        if on_step is not None:
            on_step()
    env.init_geometry()


@torch.no_grad()
def replay(factory, ref, seed, count, params, mode, actor=None, follow=False, collect_data=False,
           ramp_s=None):
    env = FoldEnv(factory, count, seed, ref)
    try:
        if params is not None:
            env.parameter.copy_(params)
        env.apply_control()
        if ramp_s is not None:
            env.e.ramp_s = ramp_s
        if mode == "direct":
            env.inner.mask.zero_()
        arm(env, seed)
        prefix, records = [], []
        n_steps = 66 if follow else WINDOW + 1
        for j in range(n_steps):
            current = env.history.flatten(1)
            live = (env.e.phase > 0) & ~env.done
            if mode == "direct":
                cmd = action_of(actor, current)
            elif mode == "actor":
                cmd = actor.actor(current)[0].tanh()
            else:
                cmd = env.targets(env.elapsed.float(), follow)
            before = (current.clone(), cmd.clone()) if collect_data else None
            env.step(cmd, 1500)
            u, v, _, _ = geometry(env)
            state = env.observation()[1]
            now = env.angles(env.e.qpos[:, 3:7])[:, :2]
            prefix.append(torch.column_stack(((u+v).flatten(1), state[:, :5], ~env.done,
                                             now, env.e.drive.abs().amax(1))))
            if before is not None:
                records.append((*before, live & ~env.done))
        trace = torch.stack(prefix, 1)
        reference = ref[env.ids % len(ref), 1:WINDOW+1, :4]
        error = (trace[:, :WINDOW, :4] - reference).reshape(count, WINDOW, 2, 2).norm(dim=-1)
        alive = trace[:, :WINDOW, 9] > .5
        error = torch.where(alive[:, :, None], error, torch.maximum(error, error.new_tensor(.22)))
        score = error.mean((1, 2)) + .45 * error[:, 35:].mean((1, 2))
        measured_reach = trace[:, 40, :4].reshape(-1, 2, 2).norm(dim=-1)
        gap = trace[:, 40, 0] - trace[:, 40, 2]
        fold = alive[:, 40] & (measured_reach.amax(1) < .255) & (gap.abs() < .065)
        deep = env.deep_folded.clone()
        bearing = (trace[..., 4:6].amin(-1) >= .12) & (trace[..., 4:6].sum(-1) >= .55)
        lift = (trace[..., 6] >= .015) & (trace[..., 7] < .5) & (trace[..., 8] < .5) & bearing
        packed = None
        if records:
            packed = tuple(torch.stack(x, 1) for x in zip(*records))
        return dict(score=score, rmse=(error.square().mean((1, 2))).sqrt(), fold=fold, deep=deep,
                    low_ms=env.longest[:, 0].clone() * 10, low_frames=lift.sum(1),
                    reason=env.reason.clone(), trace=trace, packed=packed)
    finally:
        env.e.close()


def stats(rows):
    return dict(count=len(rows["score"]), median_rms_axle_error_mm=float(rows["rmse"].median() * 1000),
                median_score_mm=float(rows["score"].median() * 1000), folded=int(rows["fold"].sum()),
                deep_folded=int(rows["deep"].sum()),
                alive_410_ms=int((rows["trace"][:, 40, 9] > .5).sum()),
                lifted_any=int((rows["low_ms"] > 0).sum()), max_low_ms=int(rows["low_ms"].max()),
                reasons=rows["reason"].unique(return_counts=True)[0].cpu().tolist())


def pulse_search(factory, ref, out, width, rounds, ramp_s):
    device = ref.device
    case_count = len(ref)
    count = case_count * width
    center = torch.tensor([52., 1.8, 1., 2., 1., 0., .4, 0., .60], device=device)
    spread = center.new_tensor([23., .75, .22, 3., .22, .18, .8, .028, .30])
    low = center.new_tensor([14., .35, .63, 0., .68, -.32, -1., -.065, .0])
    high = center.new_tensor([108., 3.6, 1.5, 8., 1.45, .32, 1.8, .065, 1.])
    ranked = []
    for j in range(rounds):
        params = (center + torch.randn((width, len(center)), device=device) * spread).clamp(low, high)
        params[0] = center
        if j == 0 and width > 2:
            params[1,-1],params[2,-1] = 0.,.95
        result = replay(factory, ref, 863201, count, params.repeat_interleave(case_count, 0), "fit",
                        ramp_s=ramp_s)
        score = result["score"].reshape(width, case_count).mean(1)
        score -= .018 * result["deep"].float().reshape(width,case_count).mean(1)
        ids = score.argsort()[:max(2, width//5)]
        center = params[ids[0]].clone()
        spread *= .77
        ranked.append(dict(round=j+1, objective_mm=float(score[ids[0]]*1000),
                           parameters=center.cpu().tolist(), **stats(result)))
        save_json(out / "prefix_search.json", ranked)
        print("fit", ranked[-1], flush=True)
    return center


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def init_policy(parent):
    policy = new_policy()
    base = getattr(parent, "base", parent)
    for layer in ("encoder", "speed_head"):
        getattr(policy, layer).load_state_dict(deepcopy(getattr(base, layer).state_dict()))
    with torch.no_grad():
        policy.log_std.fill_(np.log(.12))
    return policy


def fit_bc(policy, packed, folded, optimizer, steps=500):
    hist, actions, live = packed
    early = torch.arange(live.shape[1], device=live.device) < WINDOW
    mask = live & folded[:, None] & early[None]
    if not mask.any():
        # Truncated teaching data is still useful for following the initial
        # rotation. Its closed-loop evidence is scored and retained separately.
        mask = live & (torch.arange(live.shape[1], device=live.device) < 30)[None]
    if not mask.any():
        raise RuntimeError("No active observations from the closed-loop teacher")
    h, a = hist[mask], actions[mask]
    for _ in range(steps):
        idx = torch.randint(len(h), (min(len(h), 512),), device=h.device)
        pred = policy.actor(h[idx])[0].tanh()
        loss = (pred - a[idx]).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.)
        optimizer.step()
    outcome = dict(frames=len(h), trajectories=int(folded.sum()), target_mse=float(loss.detach()))
    return outcome, h, a


@torch.no_grad()
def freeze(factory, ref, policy, params, seed, elapsed, cases=36, horizon=1500, ramp_s=.002,
           measure_alignment=False):
    # Repeat the gyro noise as well as the seated state when pairing policies.
    # Keep PPO's RNG independent of the number and duration of evaluations.
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.manual_seed(seed)
        return freeze_seeded(factory, ref, policy, params, seed, elapsed, cases, horizon, ramp_s,
                             measure_alignment)


def freeze_seeded(factory, ref, policy, params, seed, elapsed, cases, horizon, ramp_s,
                  measure_alignment=False):
    env = FoldEnv(factory, cases, seed, ref)
    try:
        env.parameter[:] = params
        env.apply_control()
        env.e.ramp_s = ramp_s
        arm(env, seed)
        if measure_alignment:
            skew_sum = env.peak.new_zeros(cases)
            aligned_ticks = torch.zeros_like(env.elapsed)
            window_ticks = torch.zeros_like(env.elapsed)
        for _ in range(horizon):
            action = policy.actor(env.history.flatten(1))[0].tanh()
            env.step(action, horizon)
            if measure_alignment:
                valid = (~env.done) & (env.e.phase > 0) & (env.elapsed >= 45) & (env.elapsed < 95)
                skew = wheel_centers_in_frame(env)[..., 0].diff(dim=1).abs().squeeze(1)
                skew_sum += torch.where(valid, skew, 0.)
                aligned_ticks += valid & (skew <= .065)
                window_ticks += valid
            if bool(env.done.all()):
                break
        low, high, stand = (env.longest.T - 1).clamp_min(0) * 10
        result = dict(update=elapsed, seed=seed, n=cases, fold=int(env.folded.sum()), deep_fold=int(env.deep_folded.sum()),
                    low100=int((low>=100).sum()), low200=int((low>=200).sum()),
                    high1000=int((high>=1000).sum()), stand3=int((stand>=3000).sum()),
                    stand10=int((stand>=10000).sum()), peak_mm=float(env.peak.max()*1000),
                    max_low_ms=int(low.max()), max_high_ms=int(high.max()),
                    max_stand_ms=int(stand.max()), stops=int((env.reason!=0).sum()),
                    duration_basis="elapsed_between_first_and_last_active_frames")
        if measure_alignment:
            complete = window_ticks == 50
            averages_mm = 1000 * skew_sum[complete] / 50
            result["alignment_450_950_ms"] = dict(
                complete=int(complete.sum()),
                mean_skew_mm_median=float(averages_mm.quantile(.5)) if len(averages_mm) else None,
                within_65_mm_all_window=int((aligned_ticks == 50).sum()),
            )
            result["loaded_lift_counts"] = {str(mm): int((env.peak >= mm * .001).sum())
                                            for mm in (3, 5, 10)}
        return result
    finally:
        env.e.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for field in ("inputs", "source", "reference", "out"):
        ap.add_argument(f"--{field}", type=Path, required=True)
    ap.add_argument("--width", type=int, default=16)
    ap.add_argument("--search-rounds", type=int, default=4)
    ap.add_argument("--worlds", type=int, default=512)
    ap.add_argument("--updates", type=int, default=40)
    ap.add_argument("--resume", type=Path)
    ap.add_argument("--ramp-ms", type=float, default=2.)
    ap.add_argument("--prefix-only", action="store_true")
    ap.add_argument("--imitation-only", action="store_true")
    ap.add_argument("--compact", action="store_true")
    ap.add_argument("--calibration-manifest", type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if digest(a.source) != SOURCE_HASH:
        raise ValueError("Expected frozen #53784 as the prior")
    physical = digest(a.inputs / "wheel_plant.json")
    if a.calibration_manifest:
        manifest = json.loads(a.calibration_manifest.read_text(encoding="utf-8-sig"))
        if (not manifest.get("verified") or manifest.get("plant_sha256") != physical or
                manifest.get("starts_sha256") != digest(a.inputs / "starts.json")):
            ap.error("The calibration manifest has not verified these exact inputs")
        expected = manifest.get("startup_ramp_ms")
        if expected != a.ramp_ms:
            ap.error(f"Use the verified startup ramp ({expected} ms)")
    elif not a.prefix_only:
        ap.error("Complete the native and Warp calibration before imitation or PPO")
    elif physical != PLANT_HASH:
        ap.error("An unfrozen plant requires a calibration manifest")
    if not .0 < a.ramp_ms <= 200.:
        ap.error("--ramp-ms must be in (0, 200]")
    ramp_s = a.ramp_ms / 1000.
    torch.manual_seed(863187)
    torch.set_num_threads(1)
    factory = setup(a.inputs, a.out)
    parent, meta = load_actor(a.source, "direct")
    if meta.get("update") != 53784:
        raise ValueError("Unexpected source update")
    train = ref_data(a.reference, "train")
    held = ref_data(a.reference, "held")
    video = ref_data(a.reference, "video")
    policy = init_policy(parent)
    optimizer = torch.optim.Adam(policy.parameters(), lr=3e-5)
    state = dict(phase="calibrating", source=meta, control="joint_target_and_wheel_speed_inner_loop",
                 decision_ms=10, physics_ms=2, startup_ramp_ms=a.ramp_ms,
                 worlds=a.worlds, requested_updates=a.updates)
    if not a.resume:
        save_json(a.out / "progress.json", state)
    first = 0
    retained = None
    if a.resume:
        prior_progress = a.out / "progress.json"
        if prior_progress.is_file():
            earlier = json.loads(prior_progress.read_text())
            for key in ("imitation","imitation_frozen_prefix","prefix"):
                if key in earlier:
                    state[key]=earlier[key]
        saved = torch.load(a.resume, map_location="cuda", weights_only=True)
        if saved.get("startup_ramp_ms", a.ramp_ms) != a.ramp_ms:
            raise ValueError("Requested ramp does not match the checkpoint")
        params = saved["control_parameters"]
        policy.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        first = saved["updates"]
    else:
        params = pulse_search(factory, train, a.out, a.width, a.search_rounds, ramp_s)
    baseline = held.new_tensor([15., 1., 1., 0., 1., 0., 0., 0., 0.])
    pairs = {}
    if not a.resume:
        variants = (("direct", baseline, None), ("stock", baseline, None),
                    ("ramp_only", baseline, ramp_s), ("fit", params, ramp_s))
        if a.compact:
            variants = variants[-1:]
        for label, commands, ramp in variants:
            pairs[label] = {}
            for split, subset in (("held", held), ("video", video)):
                trials = replay(factory, subset, 863309, 18, commands.expand(18,-1), label, parent,
                                ramp_s=ramp)
                pairs[label][split] = stats(trials)
                torch.save(trials["trace"].cpu(), a.out / f"replay_{split}_{label}.pt")
            print(label, pairs[label], flush=True)
            save_json(a.out / "paired_prefix.json", pairs)
        save_json(a.out / "paired_prefix.json", pairs)
        print("paired", pairs, flush=True)
        if a.prefix_only:
            state.update(phase="finished", prefix=pairs, control_parameters=params.cpu().tolist())
            save_json(a.out / "progress.json", state)
            return
        state.update(phase="imitation", prefix=pairs)
        save_json(a.out / "progress.json", state)
        training = replay(factory, train, 863367, 96, params.expand(96,-1), "fit",
                          follow=True, collect_data=True, ramp_s=ramp_s)
        optimizer_bc = torch.optim.Adam(policy.parameters(), lr=2e-4)
        state["imitation"], demo_h, demo_a = fit_bc(policy, training["packed"], training["fold"], optimizer_bc)
        retained = (demo_h, demo_a)
        save_checkpoint(a.out / "prefix_labels.pt", dict(history=demo_h.cpu(), action=demo_a.cpu()))
        # Use the same policy to learn recovery on its own observed distribution.
        proof = replay(factory, held, 863379, 36, params.expand(36,-1), "actor", policy, follow=True,
                       ramp_s=ramp_s)
        state["imitation_frozen_prefix"] = stats(proof)
        print("imitation", state["imitation"], state["imitation_frozen_prefix"], flush=True)
        save_checkpoint(a.out / "imitation.pt", dict(model=policy.state_dict(), updates=0,
                        control_parameters=params.cpu(), optimizer=optimizer.state_dict(),
                        source=meta, action_interface=state["control"], startup_ramp_ms=a.ramp_ms))
        if a.imitation_only:
            save_json(a.out / "progress.json",dict(state,phase="imitation_finished"))
            return
    rounds = []
    if a.resume and (a.out / "freeze.json").is_file():
        rounds = json.loads((a.out / "freeze.json").read_text())
    state.update(phase="ppo", update=first, control_parameters=params.cpu().tolist())
    save_json(a.out / "progress.json", state)
    if retained is None and (a.out / "prefix_labels.pt").exists():
        labels = torch.load(a.out / "prefix_labels.pt", map_location="cuda", weights_only=True)
        retained = labels["history"], labels["action"]

    def retain_prefix(net):
        h, a = retained
        choice = torch.randint(len(h), (min(len(h), 384),), device=h.device)
        return .10 * (net.actor(h[choice])[0].tanh() - a[choice]).square().mean()

    reward_audit(a.out,train.device)
    env = FoldEnv(factory, a.worlds, 863441 + first, train)
    try:
        env.parameter[:] = params
        env.apply_control()
        env.e.ramp_s = ramp_s
        for step in range(first+1, first + a.updates + 1):
            started = time.monotonic()
            data = collect(env, policy, 48, 450, gamma=.9975, record_worlds=512)
            learner = update(policy, optimizer, data, 4096, 3e-5, auxiliary_coef=0.,
                             epochs=2, entropy_coef=.004, std_max=.26,
                             supervision=retain_prefix if retained is not None else None)
            state.update(update=step, actor_loss=learner["actor_loss"], value_loss=learner["value_loss"],
                         kl=learner["kl"], std=policy.std().detach().cpu().tolist(),
                         elapsed_update_s=time.monotonic()-started)
            save_json(a.out / "progress.json", state)
            if step % 5 == 0 or step == first+a.updates:
                payload = dict(model=policy.state_dict(), updates=step, optimizer=optimizer.state_dict(),
                               control_parameters=params.cpu(), source=meta, action_interface=state["control"],
                               startup_ramp_ms=a.ramp_ms)
                save_checkpoint(a.out / f"ppo_{step:04d}.pt", payload)
                state["phase"] = "evaluating"
                save_json(a.out / "progress.json", state)
                cases = 36 if step == first+a.updates else 24
                duration = 1500 if step == first+a.updates else 450
                results = [freeze(factory, held, policy, params, seed, step, cases, duration, ramp_s)
                           for seed in (863591, 863603)]
                rounds.extend(results)
                print(results, flush=True)
                save_json(a.out / "freeze.json", rounds)
                state.update(phase="ppo", latest=results)
            if rounds and all(row["stand10"] > 0 for row in rounds[-2:]):
                break
    finally:
        env.e.close()
    state.update(phase="finished", freeze=rounds[-2:])
    save_json(a.out / "progress.json", state)


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        main()



