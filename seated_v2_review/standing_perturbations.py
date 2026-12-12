"""Per-world perturbations for the archived MuJoCo-Warp seated runner."""
import torch
import warp as wp


class WheelStiction:
    """Sample low-speed breakaway variation independently for each wheel."""

    def __init__(self, env, seed, options):
        self.rng = torch.Generator(device=env.device).manual_seed(seed + 517837)
        self.scale_range = tuple(options["static_scale"])
        self.extra_range = tuple(options["extra_nm"])
        self.duration_steps = tuple(options["duration_steps"])
        self.earliest_steps = options["latest_arm_step"]
        self.probability = options["probability_per_wheel"]
        if (not 0. < self.scale_range[0] <= self.scale_range[1]
                or not 0. <= self.extra_range[0] <= self.extra_range[1]
                or not 0 < self.duration_steps[0] <= self.duration_steps[1]
                or not 0. <= self.probability <= 1. or self.earliest_steps < 0):
            raise ValueError("Invalid low-speed wheel perturbation ranges")
        self.scale = torch.ones_like(env.qvel[:, 8::3])
        self.extra = torch.zeros_like(self.scale)
        self.active_extra = self.extra.clone()
        self.pending = torch.zeros_like(self.scale, dtype=torch.bool)
        self.duration = torch.zeros_like(self.scale, dtype=torch.long)
        self.earliest = self.duration.clone()
        self.remaining = self.duration.clone()
        self.first = self.duration.clone()
        self.trigger_count = self.duration.clone()

    def tensors(self):
        return {"wheel_stiction." + k: getattr(self, k) for k in (
            "scale", "extra", "active_extra", "pending", "duration", "earliest", "remaining", "first")}

    def reset(self, ids):
        u = torch.rand((len(ids), 2, 5), generator=self.rng, device=self.scale.device)
        self.scale[ids] = self.scale_range[0] + (self.scale_range[1] - self.scale_range[0]) * u[:, :, 0]
        self.extra[ids] = self.extra_range[0] + (self.extra_range[1] - self.extra_range[0]) * u[:, :, 1]
        low, high = self.duration_steps
        self.duration[ids] = low + (u[:, :, 2] * (high - low + 1)).long()
        self.earliest[ids] = (u[:, :, 3] * (self.earliest_steps + 1)).long()
        self.pending[ids] = u[:, :, 4] < self.probability
        self.active_extra[ids] = 0.
        self.remaining[ids] = 0
        self.first[ids] = -1

    def advance(self, wheel_speed, submitted_request, active, elapsed, static_speed):
        eligible = active[:, None] & (wheel_speed.abs() < static_speed) & (submitted_request.abs() >= .04)
        trigger = eligible & self.pending & (elapsed[:, None] >= self.earliest)
        self.first.copy_(torch.where(trigger, elapsed[:, None], self.first))
        self.trigger_count.add_(trigger)
        self.pending.logical_and_(~trigger)
        self.remaining.copy_(torch.where(trigger, self.duration, self.remaining))
        self.active_extra.copy_(torch.where(active[:, None] & (self.remaining > 0), self.extra, 0.))
        self.remaining.sub_(1).clamp_min_(0)


class StandingPerturbations:
    def __init__(self, env, cases, mode, seed):
        self.env = env
        self.ids = torch.arange(env.num_envs, device=env.device)
        scenario = self.ids % cases
        group = (scenario // 18) % 9
        gen = torch.Generator(device=env.device).manual_seed(seed + 82359)
        draw = torch.rand((cases, 5), device=env.device, generator=gen)[scenario]
        one = torch.ones_like(draw[:, 0])
        fixed = env.tensor([1., .85, 1.15])
        self.floor_scale = torch.where(group == 1, fixed[1], torch.where(group == 2, fixed[2], one))
        self.knee_scale = torch.where(group == 3, fixed[1], torch.where(group == 4, fixed[2], one))
        self.delay_delta = ((group == 6).long() - (group == 5).long())[:, None].expand(-1, 6).clone()
        self.side_scale = torch.where(group == 7, .98, one)
        if mode == "nominal":
            self.floor_scale = one.clone()
            self.knee_scale = one.clone()
            self.delay_delta.zero_()
            self.side_scale = one.clone()
        elif mode == "combined":
            self.floor_scale = .85 + .30 * draw[:, 0]
            self.knee_scale = .85 + .30 * draw[:, 1]
            self.delay_delta = ((draw[:, 2] * 3).long() - 1)[:, None].expand(-1, 6).clone()
            self.side_scale = .98 + .04 * draw[:, 3]
        self.friction = wp.to_torch(env.wmodel.geom_friction).expand(env.num_envs, -1, -1).contiguous().clone()
        self.nominal_floor = self.friction[0, env.contacts.floor].clone()
        self.nominal_joint = env.plant.friction.clone()
        env.plant.friction = self.nominal_joint.expand(env.num_envs, -1).clone()
        env.wmodel.geom_friction = wp.from_torch(self.friction, dtype=wp.vec3)
        response = env.motor_response
        response.buffer = torch.cat((response.buffer, response.buffer.new_zeros((1, env.num_envs, 6))))
        response.slots += 1
        self.delays = (response.delay + self.delay_delta).clamp_min(0)
        self.side = env.motor_effectiveness[:, 4] * self.side_scale
        self.apply(self.ids)
        self.record_parameters()

        def update(command):
            response.buffer[response.cursor].copy_(command)
            history = (response.cursor - self.delays) % response.slots
            delayed = response.buffer[history, self.ids[:, None], response.channels]
            response.value.lerp_(delayed, 1. - response.decay)
            response.cursor = (response.cursor + 1) % response.slots
            return response.value

        response.update = update

    def apply(self, ids):
        self.friction[ids, self.env.contacts.floor] = self.nominal_floor * self.floor_scale[ids, None]
        self.env.plant.friction[ids[:, None], [1, 4]] = self.nominal_joint[[1, 4]] * self.knee_scale[ids, None]
        self.env.motor_effectiveness[ids, 4] = self.side[ids]

    def export(self):
        return dict(floor_scale=self.floor_scale.tolist(), knee_friction_scale=self.knee_scale.tolist(),
                    delay_steps=self.delays.tolist(), right_left_knee_gain=self.initial_gain.tolist(),
                    spring_scale=self.initial_spring.tolist())

    def record_parameters(self):
        self.initial_gain = self.env.motor_effectiveness[:, [1, 4]].clone()
        self.initial_spring = self.env.spring_force_scale[:, 0].clone()
