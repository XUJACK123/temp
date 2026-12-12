"""Curriculum for the transition from loaded wheels to stable standing."""
import hashlib
from pathlib import Path

import torch


ENV_FIELDS = (
    "qpos", "qvel", "warmstart", "qfrc", "episode_length_buf", "age", "phase",
    "pre_enable_wait", "stable", "handoff_ticks", "balance_ticks", "support_ticks",
    "slide_origin", "observer_origin", "heading", "last_velocity", "last_clearance",
    "rollout_omega", "last_encoder_deflection", "spring_force_scale", "motor_effectiveness",
    "encoder_deflection_scale", "drive", "history", "fresh", "actions", "previous_action",
    "last_ready", "last_dual",
)
OBSERVER_FIELDS = ("xy", "velocity", "predicted", "qd", "last_q", "confidence",
                   "residual", "degraded", "realign", "valid")
TASK_FIELDS = ("history", "previous_torque", "approach_dwell", "parked", "park_time",
               "board_stable", "board_latched", "fresh", "live_support")


def tensors(task):
    env = task.env
    values = {}
    for prefix, obj, names in (("env", env, ENV_FIELDS), ("observer", env.observer, OBSERVER_FIELDS),
                               ("task", task, TASK_FIELDS)):
        for name in names:
            values[f"{prefix}.{name}"] = getattr(obj, name)
    values["motor.value"] = env.motor_response.value
    return values


def capture(task, ids):
    values = {k: v.index_select(0, ids).clone() for k, v in tensors(task).items()}
    motor = task.env.motor_response
    relative = torch.roll(motor.buffer, -motor.cursor, dims=0)
    values["motor.buffer"] = relative.index_select(1, ids).transpose(0,1).clone()
    for key in task.observation.keys():
        values[f"obs.{key}"] = task.observation[key].index_select(0, ids).clone()
    return values


def make_bank(task, actor, args, checkpoint_sha, late=False):
    """Save states sampled from real rollouts, including the controller histories."""
    points = (5, 15, 30, 50)
    near_dwell = (20, 50, 80) if late else ()
    seen = torch.zeros(task.num_envs, len(points)+len(near_dwell), dtype=torch.bool, device=task.device)
    chunks, counts = [], [0] * seen.shape[1]
    with torch.inference_mode():
        for tick in range(1, 451):
            task.step(actor(task.observation))
            env = task.env
            wheels, belly, other = env._contact_values()
            eligible = ((env.phase == 1) & ~task.cohort_done & ~task.board_latched
                        & ~belly & ~other & (wheels.amin(-1) >= .10)
                        & (env._clearance() >= .02))
            dwell = torch.maximum(env.stable,task.board_stable)
            masks = [env.support_ticks>=threshold for threshold in points]
            masks += [dwell>=threshold for threshold in near_dwell]
            for i, reached in enumerate(masks):
                ids = (eligible & reached & ~seen[:, i]).nonzero(as_tuple=True)[0]
                if ids.numel():
                    seen[ids, i] = True
                    chunk = capture(task, ids)
                    chunk["late"] = torch.full((len(ids),), i>=len(points), device=task.device)
                    chunks.append(chunk)
                    counts[i] += ids.numel()
    if not chunks:
        raise RuntimeError("The chosen policy produced no eligible loaded-wheel states")
    values = {k: torch.cat([chunk[k] for chunk in chunks]).cpu() for k in chunks[0]}
    if not all(torch.isfinite(v).all() for v in values.values() if v.is_floating_point()):
        raise FloatingPointError("A captured state is nonfinite")
    if (values["env.phase"] != 1).any() or values["task.board_latched"].any():
        raise RuntimeError("A captured state has already entered balance")
    high_speed = values["observer.velocity"][:,0].abs() > .08
    high_gyro = values["env.rollout_omega"].abs().amax(-1) > .5
    summary = {"stationary_speed_above_limit": int(high_speed.sum()),
               "angular_rate_above_limit": int(high_gyro.sum()),
               "late_bank_cases": int(values["late"].sum())}
    sample_count = len(values["env.phase"])
    output = args.out/"contact_bank.pt"
    tmp = output.with_suffix(".tmp")
    torch.save({"seed": args.seed, "sample_count": sample_count, "checkpoint_sha256": checkpoint_sha,
                "support_ticks": points, "near_dwell_ticks": near_dwell, "counts": counts, "values": values}, tmp)
    tmp.replace(output)
    return dict(bank_cases=sample_count, source_worlds=args.num_envs, support_ticks=list(points),
                near_dwell_ticks=list(near_dwell), bank_counts=counts, physics_ticks=tick, **summary)


class HandoffCurriculum:
    """Replay existing transitional states at reset and shape the approach to handoff."""
    def __init__(self, task, bank_path, checkpoint_path, seed, stability=False):
        self.task = task
        self.env = task.env
        data = torch.load(bank_path, map_location=task.device, weights_only=True)
        checkpoint = hashlib.sha256(Path(checkpoint_path).read_bytes()).hexdigest()
        if data["checkpoint_sha256"] != checkpoint:
            raise ValueError("The transition bank was captured with a different checkpoint")
        self.values = data["values"]
        self.count = int(data["sample_count"])
        self.stability = stability
        self.reset_probability = .50 if stability else .65
        mask = self.values.get("late")
        self.late_ids = None if mask is None else mask.nonzero(as_tuple=True)[0]
        if self.stability and (self.late_ids is None or self.late_ids.numel() == 0):
            raise ValueError("Stability training requires near-handoff states")
        self.rng = torch.Generator(device=task.device).manual_seed(seed+19871)
        self.original_step = task.step
        self.restores = 0

    def restore(self, ids):
        if ids.numel() == 0:
            return
        sample = torch.randint(self.count,(len(ids),),device=self.task.device,generator=self.rng)
        if self.stability:
            near = torch.rand(len(ids),device=self.task.device,generator=self.rng) < .5
            picks = torch.randint(len(self.late_ids),(len(ids),),device=self.task.device,generator=self.rng)
            sample = torch.where(near,self.late_ids[picks],sample)
        for name, target in tensors(self.task).items():
            target[ids] = self.values[name].index_select(0, sample)
        motor = self.env.motor_response
        canonical = self.values["motor.buffer"].index_select(0, sample).transpose(0,1)
        motor.buffer[:, ids] = torch.roll(canonical,motor.cursor,dims=0)
        for key in self.task.observation.keys():
            self.task.observation[key][ids] = self.values[f"obs.{key}"].index_select(0,sample)
        self.restores += ids.numel()

    def _progress_potential(self):
        speed = self.env.observer.velocity[:,0].abs()
        omega = self.env.rollout_omega.abs().amax(-1)
        ready_dwell = (self.env.stable.float()/100).clamp(0,1)
        return (.35*torch.exp(-(speed/.16).square()) + .35*torch.exp(-(omega/.8).square())
                + .30*ready_dwell)

    def step(self, action):
        env = self.env
        before = env.phase.clone()
        previous_hold = env.handoff_ticks + env.balance_ticks
        loaded = (before == 1) & (env.support_ticks >= 5)
        initial = loaded * self._progress_potential()
        obs, reward, done, truncated, extras = self.original_step(action)
        reset = done | truncated
        handed = (before == 1) & (env.phase >= 2) & ~reset
        post_load = (before == 1) & (env.phase == 1) & (env.support_ticks >= 5) & ~reset
        final = (post_load | handed) * self._progress_potential()
        reward = reward + (.995*final - initial)
        if self.stability:
            hold = env.handoff_ticks + env.balance_ticks
            steady = (env.phase >= 2) & ~reset
            held_500ms = steady & (previous_hold < 50) & (hold >= 50)
            held_1500ms = steady & (previous_hold < 150) & (hold >= 150)
            lost_early = (before >= 2) & (previous_hold < 150) & done
            reward = reward + .15*handed + .40*held_500ms + .30*held_1500ms - .30*lost_early
        else:
            reward = reward + .4*handed
        included = torch.rand(len(reset),device=self.task.device,generator=self.rng)<self.reset_probability
        self.restore((reset & included).nonzero(as_tuple=True)[0])
        return obs, reward, done, truncated, extras
