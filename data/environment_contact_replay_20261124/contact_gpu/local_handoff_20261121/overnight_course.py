"""Reward and reset choices for full-seated GPU training with the field firmware gate."""
import torch
from firmware_gate_curriculum import FirmwareGateCurriculum

class NightCurriculum(FirmwareGateCurriculum):
    def __init__(self, *args, course, **kwargs):
        super().__init__(*args, **kwargs)
        self.course = course
        self.reset_probability = {"support": .10, "brake": .20, "posture": .25, "handoff": .30}[course]

    def handoff_reward(self, active, reset):
        reward = super().handoff_reward(active, reset)
        rising = active & ~reset & ~self.had_switch
        if self.course == "support":
            # Both wheels must carry load, with the belly clear, for the timer to advance.
            return reward + rising * (.04 * (self.live.float()/30).clamp(0, 1)
                                      + .15 * (self.live == 30))
        if self.course == "posture":
            # reserve is the firmware leg-pose margin normalized by its tolerance.
            error = (1 - self.reserve).clamp_min(0)
            return reward + (rising & (self.live >= 5)) * .035 / (1 + (error/2).square())
        if self.course == "handoff":
            dwell = (self.dwell.float()/1000).clamp(0, 1)
            return reward + rising * (self.live >= 5) * .1 * dwell + .4*self.switch + self.strict.float()
        return reward
