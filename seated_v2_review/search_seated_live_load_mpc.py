"""Choose short corrective actions prospectively while the original full-seat rollout continues."""

import argparse
import json
from pathlib import Path

import torch

from probe_seated_contact_mpc import restore, snapshot
from search_board_field_prefix import qualify
from search_seated_cross_pose import archived_options
from search_seated_geometry_catch import motor_correction
from search_seated_wheel_load_feedback import load_feedback
from train_board_field import FieldEnv, closed_loop, new_policy, setup
from train_pure_rl import save_json


def donor_features(qpos, qvel, height):
    w, x, y, z = qpos[..., 3:7].unbind(-1)
    pitch = (2. * (w * y - x * z)).clamp(-1., 1.).asin()
    return torch.cat((qpos[..., [7, 8, 10, 11]], pitch[..., None],
                      qvel[..., 3:5], height[..., None]), dim=-1)


def build_donors(runs, excluded, horizon, caps):
    states, clocks, requests, sources = [], [], [], []
    for run in runs:
        records = json.loads((run / "qualification.json").read_bytes())
        for group in records["groups"]:
            seed = group["seed"]
            if seed in excluded:
                raise ValueError(f"Donor seed {seed} is reserved for this run's evaluation or teacher export")
            lengths = group["load_transfer"]["cases"]["low_ms"]
            cases = [i for i, duration in enumerate(lengths) if duration >= 100]
            if not cases:
                continue
            trace = torch.load(run / f"trace_load_transfer_{seed}.pt", weights_only=True,
                               map_location="cpu")["samples"]
            for case in cases:
                samples = trace[:, case]
                clock, phase, done = samples[:, :3].unbind(1)
                good = (phase > 0) & ~done.bool()
                wheel = samples[:, 28:30]
                loaded = ((wheel.amin(1) >= .12) & (wheel.sum(1) >= .55) & ~samples[:, 30].bool()
                          & ~samples[:, 31].bool() & (samples[:, 32] >= .015) & good)
                qualified_start = next((i for i in range(len(samples) - 10)
                                        if bool(loaded[i:i + 11].all())), None)
                if qualified_start is None:
                    raise ValueError(f"Archived support for {run.name}/{seed}/{case} did not match its trace")
                a = max(0, qualified_start - 25)
                b = min(len(samples) - horizon + 1, qualified_start + 2)
                for tick in range(a, b):
                    window = samples[tick:tick + horizon]
                    if clock[tick] < 60 or not bool(good[tick:tick + horizon].all()):
                        continue
                    expected = clock[tick] + torch.arange(horizon)
                    if not torch.equal(window[:, 0], expected):
                        continue
                    state = donor_features(window[0, 3:16], window[0, 16:28], window[0, 32])
                    commands = (window[:, 35:41] / caps).clamp(-1., 1.)
                    states.append(state)
                    clocks.append(clock[tick])
                    requests.append(commands)
                sources.append(dict(run=run.name, seed=seed, case=case, support_ms=lengths[case]))
    if len(requests) < 2:
        raise ValueError("Need at least two valid windows from positive complete-seat donor trajectories")
    return tuple(torch.stack(v).cuda() for v in (states, clocks, requests)), sources


class LoadPlanner:
    def __init__(self, factory, live, controls, parent, seed, paths, horizon, two_phase=False, pre_unload=False,
                 witness=None, polish=False, commit_support=False, donors=None, warm_plan=False):
        self.live = live
        self.controls = controls
        self.horizon = horizon
        self.paths = min(paths, 12) if live.n > 72 else paths
        self.two_phase = two_phase
        self.pre_unload = pre_unload
        self.witness = witness
        self.polish = polish
        self.commit_support = commit_support
        self.donors = donors
        self.warm_plan = warm_plan
        self.parent = load_feedback(live, parent[live.seat])
        worlds = self.paths * live.n
        self.branch = FieldEnv(factory, worlds, seed, "C",
                               kind=torch.full((worlds,), 4, device=live.device))
        self.picks = self.branch.ids % live.n
        self.rng = torch.Generator(device=live.device).manual_seed(seed)
        self.residual = live.zero.clone()
        self.next_replan = 0
        self.plans = torch.zeros_like(live.elapsed)
        self.changes = torch.zeros_like(live.elapsed)
        self.predicted_ms = torch.zeros_like(live.elapsed)
        self.parent_predicted_ms = torch.zeros_like(live.elapsed)
        self.any_branch_ms = torch.zeros_like(live.elapsed)
        self.committed = torch.full_like(live.elapsed, -horizon)
        self.committed_actions = live.zero[None].expand(horizon, -1, -1).clone()
        self.lock_count = torch.zeros_like(live.elapsed)
        self.donor_selected = torch.zeros_like(live.elapsed)
        self.warm_selected = torch.zeros_like(live.elapsed)
        self.plan_start = torch.full_like(live.elapsed, -horizon)
        self.plan_actions = self.committed_actions.clone()

    def score_paths(self, root, future, primary, follow, sequences=None):
        live, branch = self.live, self.branch
        restore(branch, branch.ids, root, self.picks)
        primary = primary.flatten(0, 1)
        follow = follow.flatten(0, 1)
        before = branch.longest[:, 0].clone()
        score = torch.zeros_like(branch.peak)
        for tick in range(self.horizon):
            if self.two_phase:
                correction = primary if tick < 4 else follow
            else:
                correction = ((self.horizon - tick) / self.horizon) * primary
            action = (future[tick, self.picks] + correction).clamp(-1., 1.)
            if sequences is not None:
                action[-len(sequences) * live.n:] = sequences[:, tick].flatten(0, 1)
            branch.step(action, 225)
            wheel, belly, other = branch.e._contact_values()
            height = branch.e._clearance()
            common = (wheel.amin(1) / .12).clamp(0., 1.) * (wheel.sum(1) / .55).clamp(0., 1.)
            supported = common * (height / .027).clamp(0., 1.) * ~belly * ~other
            if self.pre_unload:
                near = (-branch.wheel_ground_gap().amax(1).clamp_min(0.) / .010).exp()
                progress = ((height + .002) / .024).clamp(0., 1.)
                supported += .35 * common * near * progress * ~other
            if self.witness is not None:
                leg_error = (branch.e.qpos[:, [7, 8, 10, 11]] - self.witness[[7, 8, 10, 11]]).abs().mean(1)
                above_catch = ((height - .025) / .040).clamp(0., 1.)
                supported += common * above_catch * (.55 + .45 * (-4. * leg_error).exp()) * ~belly * ~other
            descent = (-branch.e.qvel[:, 2] / .45).clamp(0., 1.5)
            angular = (branch.e.qvel[:, 3:5].abs().amax(1) / 4.).clamp(0., 1.5)
            score += (supported - (.22 * descent + .18 * angular)) * ~branch.done
        score += 3. * branch.duration[:, 0] + 6. * (branch.longest[:, 0] - before)
        score += 20. * ((branch.longest[:, 0] >= 11) & (before < 11))
        score -= 12. * (branch.reason != 0) + .16 * primary.square().sum(1)
        holds = (branch.longest[:, 0].reshape(self.paths, live.n) - 1).clamp_min(0) * 10
        return score.reshape(self.paths, live.n), holds

    def matching_donors(self, elapsed, clearance):
        live = self.live
        states, clocks, commands = self.donors
        current = donor_features(live.e.qpos, live.e.qvel, clearance)
        scales = current.new_tensor([.17, .10, .17, .18, .15, 2.5, 2.5, .024])
        difference = ((current[:, None, :] - states) / scales).square().mean(2)
        timing = ((elapsed[:, None] - clocks) / 18.).square()
        nearest = torch.topk(difference + timing, 2, dim=1, largest=False).indices
        return commands[nearest.T].transpose(1, 2)

    def shifted_plans(self, elapsed, future):
        live = self.live
        age = elapsed - self.plan_start
        ticks = torch.arange(self.horizon, device=live.device)[:, None]
        index = ticks + age
        usable = (age >= 0) & (age < 6) & (index < self.horizon)
        plan = self.plan_actions[index.clamp(0, self.horizon - 1), live.ids]
        shifted = torch.where(usable[:, :, None], plan, future).clamp(-1., 1.)
        offset = torch.empty_like(live.zero).uniform_(-.16, .16, generator=self.rng)
        decay = (1. - ticks / max(1, self.horizon - 1)).clamp_min(0.)
        perturbed = (shifted + decay[:, :, None] * offset[None]).clamp(-1., 1.)
        return torch.stack((shifted, perturbed))

    def forecast(self, nominal, elapsed, eligible):
        live = self.live
        root = snapshot(live, live.ids)
        n = live.n
        offsets = torch.empty((self.paths, n, 6), device=live.device).uniform_(-1., 1., generator=self.rng)
        offsets *= torch.linspace(.16, .58, self.paths, device=live.device)[:, None, None]
        offsets[0].zero_()
        offsets[1] = self.residual
        offsets[2:6].zero_()
        offsets[2, :, 2::3] = .40
        offsets[3, :, 2::3] = -.40
        offsets[4, :, [1, 4]] = live.e.tensor([-.40, .40])
        offsets[5, :, [1, 4]] = live.e.tensor([.40, -.40])
        if self.witness is not None:
            legs = [7, 8, 10, 11]
            error = (self.witness[legs] - live.e.qpos[:, legs]).clamp(-.40, .40)
            effort = (error * live.e.tensor([24., 31., 24., 31.])
                      - .65 * live.e.qvel[:, [6, 7, 9, 10]]).clamp(-9., 9.)
            offset = (motor_correction(live.e, effort) / live.e.cap).clamp(-.5, .5)
            offsets[6], offsets[7] = .50 * offset, offset
        follow = offsets
        if self.two_phase:
            follow = offsets.clone()
            follow[6::2] = .40 * offsets[6::2]
            follow[7::2].uniform_(-.38, .38, generator=self.rng)
        phase = elapsed[None, :] + torch.arange(self.horizon, device=live.device)[:, None]
        phase = phase.clamp_max(self.controls.shape[1] - 1)
        archive_now = self.controls[live.seat, phase[0]]
        retained = nominal - archive_now
        future = self.controls[live.seat[None, :], phase] + retained[None, :, :]
        proposed_sequences = []
        if self.warm_plan:
            proposed_sequences.append(self.shifted_plans(elapsed, future))
        if self.donors is not None:
            proposed_sequences.append(self.matching_donors(elapsed, live.e._clearance()))
        sequences = torch.cat(proposed_sequences) if proposed_sequences else None
        sequence_base = self.paths - (len(sequences) if sequences is not None else 0)
        if sequences is not None:
            offsets[sequence_base:] = sequences[:, 0] - nominal
            follow[sequence_base:] = sequences[:, 4:9].mean(1) - future[4:9].mean(0)
        score, holds = self.score_paths(root, future, offsets, follow, sequences)
        best = score.argmax(0)
        winner_score, winner_hold = score[best, live.ids], holds[best, live.ids]
        offset, tail = offsets[best, live.ids], follow[best, live.ids]
        maximum = holds.amax(0)
        used_sequence = best >= sequence_base
        refine = eligible & (maximum >= 60) & (maximum < 100)
        if self.polish and bool(refine.any()):
            head_jitter = torch.empty_like(offsets).uniform_(-.19, .19, generator=self.rng)
            tail_jitter = torch.empty_like(follow).uniform_(-.31, .31, generator=self.rng)
            head_jitter[0].zero_()
            tail_jitter[0].zero_()
            heads = (offset + head_jitter).clamp(-.7, .7)
            tails = (tail + tail_jitter).clamp(-.7, .7)
            opt_score, opt_hold = self.score_paths(root, future, heads, tails)
            best_refine = opt_score.argmax(0)
            improved = refine & (opt_score[best_refine, live.ids] > winner_score + .1)
            offset = torch.where(improved[:, None], heads[best_refine, live.ids], offset)
            tail = torch.where(improved[:, None], tails[best_refine, live.ids], tail)
            winner_hold = torch.where(improved, opt_hold[best_refine, live.ids], winner_hold)
            winner_score = torch.where(improved, opt_score[best_refine, live.ids], winner_score)
            maximum = torch.where(refine, torch.maximum(maximum, opt_hold.amax(0)), maximum)
            used_sequence &= ~improved
        better = eligible & (winner_score > score[0] + .55)
        selected_hold = torch.where(better, winner_hold, holds[0])
        self.predicted_ms.copy_(torch.maximum(self.predicted_ms, eligible * selected_hold))
        self.parent_predicted_ms.copy_(torch.maximum(self.parent_predicted_ms, eligible * holds[0]))
        self.any_branch_ms.copy_(torch.maximum(self.any_branch_ms, eligible * maximum))
        self.residual.copy_(torch.where(better[:, None], offset, 0.))
        if self.donors is not None:
            self.donor_selected += (used_sequence & better & (best >= self.paths - 2)).long()
        if self.warm_plan:
            self.warm_selected += (used_sequence & better & (best < sequence_base + 2)).long()
        if self.commit_support or self.warm_plan:
            first_phase = torch.arange(self.horizon, device=live.device)[:, None, None] < 4
            actions = (future + torch.where(first_phase, offset[None], tail[None])).clamp(-1., 1.)
            if sequences is not None:
                chosen_id = (best - sequence_base).clamp(0, len(sequences) - 1)
                selected = sequences.permute(0, 2, 1, 3)[chosen_id, live.ids].transpose(0, 1)
                actions = torch.where(used_sequence[None, :, None], selected, actions)
        if self.warm_plan:
            self.plan_actions.copy_(torch.where(better[None, :, None], actions, self.plan_actions))
            self.plan_start.copy_(torch.where(eligible, torch.where(better, elapsed, -self.horizon),
                                              self.plan_start))
        if self.commit_support:
            lock = better & (winner_hold >= 100) & (live.longest[:, 0] < 11)
            self.committed_actions.copy_(torch.where(lock[None, :, None], actions, self.committed_actions))
            self.committed.copy_(torch.where(lock, elapsed, self.committed))
            self.lock_count += lock.long()
        self.plans += eligible.long()
        self.changes += better.long()

    def __call__(self, current, base, wheel, height, loaded):
        stronger = self.parent(current, base, wheel, height, loaded)
        elapsed = current.elapsed
        lock_age = elapsed - self.committed
        locked = ~current.done & (lock_age < self.horizon) & (current.longest[:, 0] < 11)
        start, height_floor, gap_limit = (62, -.010, .012) if self.pre_unload else (77, .006, .008)
        eligible = ((current.e.phase > 0) & ~current.done & ~locked & (elapsed >= start) & (elapsed < 117)
                    & (height >= height_floor) & (height < .055)
                    & (current.wheel_ground_gap().amax(1) <= gap_limit)
                    & (wheel.amax(1) >= .07))
        self.next_replan ^= 1
        if self.next_replan and bool(eligible.any()):
            self.forecast(stronger, elapsed, eligible)
        self.residual.masked_fill_(~eligible[:, None], 0.)
        result = (stronger + self.residual).clamp(-1., 1.)
        if self.warm_plan:
            age = elapsed - self.plan_start
            step = self.plan_actions[age.clamp(0, self.horizon - 1), current.ids]
            result = torch.where((eligible & (age >= 0) & (age < 2))[:, None], step, result)
        if self.commit_support:
            lock_age = elapsed - self.committed
            locked = ~current.done & (lock_age < self.horizon) & (current.longest[:, 0] < 11)
            scheduled = self.committed_actions[lock_age.clamp(0, self.horizon - 1), current.ids]
            result = torch.where(locked[:, None], scheduled, result)
        return result

    def close(self):
        self.branch.e.close()

    def diagnostics(self):
        return dict(planned_by_seat=[int((self.plans[i::3] > 0).sum()) for i in range(3)],
                    correction_by_seat=[int((self.changes[i::3] > 0).sum()) for i in range(3)],
                    forecast_100ms_by_seat=[int((self.predicted_ms[i::3] >= 100).sum()) for i in range(3)],
                    parent_forecast_100ms_by_seat=[int((self.parent_predicted_ms[i::3] >= 100).sum()) for i in range(3)],
                    any_branch_100ms_by_seat=[int((self.any_branch_ms[i::3] >= 100).sum()) for i in range(3)],
                    committed_by_seat=[int((self.lock_count[i::3] > 0).sum()) for i in range(3)],
                    donor_selected_by_seat=[int((self.donor_selected[i::3] > 0).sum()) for i in range(3)],
                    warm_selected_by_seat=[int((self.warm_selected[i::3] > 0).sum()) for i in range(3)])


@torch.inference_mode()
def run(args):
    tree = json.loads(args.archive.read_bytes())
    if tree["knot_ms"] != 10:
        raise ValueError("Expected one requested action per 10 ms")
    selection = json.loads(args.cross_pose.read_bytes())["selected"]
    rows = json.loads(args.load_teacher.read_bytes())["selected_arms"]
    args.out.mkdir(parents=True, exist_ok=False)
    factory = setup(args.inputs, args.out)
    model = new_policy()
    model.load_state_dict(torch.load(args.checkpoint, weights_only=True, map_location="cuda")["model"])
    policy = closed_loop(model)
    archive = torch.as_tensor(tree["best_controls"], dtype=torch.float32, device="cuda")
    profiles, _ = archived_options(archive)
    controls = profiles[torch.as_tensor(selection, device="cuda"), torch.arange(3, device="cuda")]
    parent = controls.new_tensor([[row["preload_n"], row["common_n_per_fraction"],
                                   row["differential_n_per_fraction"], .001 * row["activate_height_mm"]]
                                  for row in rows])
    ramp = controls.new_tensor([[190., 10.]]).repeat(3, 1)
    collected = []
    planner = None
    donors = None
    if args.donor_run:
        caps = torch.tensor([20., 20., 2., 20., 20., 2.])
        donors, sources = build_donors(args.donor_run, (*args.qualification_seeds, args.seed + 1000),
                                      args.horizon, caps)
        save_json(args.out / "donor_bank.json", dict(sources=sources, windows=len(donors[1]),
                                                   excluded_seeds=list(args.qualification_seeds)))
    witness = None
    if args.support_witness:
        records = json.loads(args.support_witness.read_bytes())
        stable = [row["native_hold"] for rows in records.values() for row in rows
                  if row.get("native_hold", {}).get("contiguous_2wheel_ms", 0) >= 500
                  and row["native_hold"]["min_clearance_mm"] >= 55.]
        if not stable:
            raise ValueError("Expected a 55 mm or higher native support pose holding for 500 ms")
        witness = controls.new_tensor(stable[0]["settled_qpos"])

    def release():
        nonlocal planner
        if planner is not None:
            collected.append(planner.diagnostics())
            planner.close()
            planner = None
            save_json(args.out / "planner_diagnostics.json", dict(arms=collected))

    def feedback(current):
        nonlocal planner
        release()
        planner = LoadPlanner(factory, current, controls, parent, args.seed, args.paths, args.horizon,
                              args.two_phase, args.pre_unload, witness, args.polish, args.commit_support, donors,
                              args.warm_plan)
        return planner

    args.gate_stance = True
    args.baseline_gate_stance = True
    baseline = dict(commands=controls.tolist(), knot_ms=10, ramp=ramp.tolist())
    try:
        qualify(args, factory, policy, controls, ramp, 1., baseline,
                baseline_feedback=lambda current: load_feedback(current, parent[current.seat]), feedback=feedback)
    finally:
        release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "checkpoint", "archive", "cross_pose", "load_teacher", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--paths", type=int, default=12)
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--two-phase", action="store_true", help="separately predict early correction and support tail")
    parser.add_argument("--pre-unload", action="store_true", help="start prediction before the belly has unloaded")
    parser.add_argument("--support-witness", type=Path, help="include the verified native high support pose in forecasting")
    parser.add_argument("--polish", action="store_true", help="resample promising branches near 100 ms")
    parser.add_argument("--commit-support", action="store_true", help="execute the predicted support sequence to 100 ms")
    parser.add_argument("--donor-run", action="append", type=Path, default=[],
                        help="propose already successful action windows from disjoint complete-seat traces")
    parser.add_argument("--warm-plan", action="store_true", help="include the shifted previous plan in every new forecast")
    parser.add_argument("--seed", type=int, default=307513)
    parser.add_argument("--qualification-seeds", type=int, nargs=2, default=(307611, 307619))
    parser.add_argument("--wheel-stiction-profile", type=Path)
    arguments = parser.parse_args()
    if arguments.paths < 6 or arguments.horizon < 3:
        parser.error("Use at least six action proposals and a horizon of three steps")
    if arguments.support_witness and arguments.paths < 8:
        parser.error("The support witness needs eight or more action proposals")
    if (arguments.polish or arguments.commit_support) and not arguments.two_phase:
        parser.error("Branch refinement and support commitment require --two-phase")
    if arguments.donor_run and (not arguments.two_phase or arguments.paths < 10 or arguments.horizon < 9):
        parser.error("Donor matching needs two phases, ten proposals and a nine-step horizon")
    if arguments.warm_plan and (not arguments.two_phase or arguments.paths < 12 or arguments.horizon < 9):
        parser.error("Reuse of the previous plan needs two phases, twelve proposals and a nine-step horizon")
    with torch.cuda.stream(torch.cuda.Stream()):
        run(arguments)
