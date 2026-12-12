"""Score leg coordination around dual-wheel support using chassis-frame wheel centres."""

import torch


class WheelCatchSync:
    STATE = ('age', 'aligned_at', 'opposed_at', 'opposed_streak', 'support_age', 'longest',
             'aligned_peak', 'opposed_peak', 'admitted', 'wrong_way_catch')

    def __init__(self, env, window_steps=3):
        self.env = env
        n = env.n
        self.frames = env.e.qpos.new_zeros((window_steps, n, 2))
        self.cursor = 0
        self.age = env.elapsed.new_zeros(n)
        self.aligned_at = self.age.new_full((n,), -1000)
        self.opposed_at = self.aligned_at.clone()
        self.opposed_streak = self.age.clone()
        self.support_age = self.age.clone()
        self.longest = self.age.clone()
        self.aligned_peak = env.e.qpos.new_zeros(n)
        self.opposed_peak = self.aligned_peak.clone()
        self.admitted = torch.zeros_like(env.done)
        self.wrong_way_catch = self.admitted.clone()

    def reset(self, ids):
        self.frames[:, ids] = 0
        for key in self.STATE:
            getattr(self, key)[ids] = -1000 if key in ('aligned_at', 'opposed_at') else 0

    def step(self, valid, carrying, wheels, height, *, early_weight=None, motion_floor_mm=2.):
        plant = self.env.e.wheel_plant
        wheel_world = plant.geom_pos[:, plant.wheels]
        base = plant.xpos[:, plant.base]
        rotation = plant.xmat[:, plant.base]
        x = torch.bmm(wheel_world - base[:, None], rotation)[:, :, 0]
        previous = self.frames[self.cursor]
        dx = (x - previous) * 1000.
        previous.copy_(x)
        self.cursor = (self.cursor + 1) % len(self.frames)
        self.age = torch.where(valid, self.age + 1, 0)
        motion = valid & (self.age > len(self.frames)) & (dx.abs().amin(1) >= motion_floor_mm)
        aligned = motion & (dx.prod(1) > 0)
        opposed = motion & (dx.prod(1) < 0)
        self.opposed_streak = torch.where(opposed, self.opposed_streak + 1, 0)
        persistent = self.opposed_streak >= 3
        t = self.env.elapsed
        self.aligned_at = torch.where(aligned, t, self.aligned_at)
        self.opposed_at = torch.where(persistent, t, self.opposed_at)
        rising = carrying & (self.support_age == 0)
        early = carrying & (self.support_age < 10)
        recent_opposition = (t - self.opposed_at <= 8)
        self.wrong_way_catch |= (rising & recent_opposition) | (early & persistent)
        self.admitted = torch.where(rising, (t - self.aligned_at <= 8) & ~recent_opposition,
                                    self.admitted & carrying)
        self.admitted &= ~(early & persistent)
        self.support_age = torch.where(carrying, self.support_age + 1, 0)
        self.longest = torch.maximum(
            self.longest, torch.where(self.admitted, self.support_age, 0))
        # Reward actual concurrent motion only as weight begins to transfer.
        transfer = (height >= .005).to(x.dtype)
        if early_weight is not None:
            transfer = torch.maximum(transfer, early_weight)
        window = valid * (self.support_age <= 10) * transfer
        loaded = (wheels.amin(1) / .12).clamp(0., 1.)
        shared = (dx.abs().amin(1) / 12.).clamp(0., 1.)
        if early_weight is not None:
            shared *= dx.abs().amin(1) / dx.abs().amax(1).clamp_min(motion_floor_mm)
        credit = window * aligned * shared * loaded
        self.aligned_peak = torch.maximum(self.aligned_peak, credit)
        self.opposed_peak = torch.maximum(self.opposed_peak, window * persistent * shared * loaded)
        return credit

    def stats(self):
        return dict(sync_carry_ms=self.longest * 10, sync_aligned=self.aligned_peak,
                    sync_opposed=self.opposed_peak, wrong_way_catch=self.wrong_way_catch)
