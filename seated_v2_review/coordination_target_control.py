"""Map virtual leg position and wheel velocity targets to board motor requests."""

import torch


HIPS = (0, 3)
KNEES = (1, 4)
WHEELS = (2, 5)
LEGS = (0, 1, 3, 4)
LEG_KP = 15.
LEG_KD = 1.
WHEEL_KD = .1
WHEEL_SCALE = 10.


def wrap(angle):
    return torch.atan2(angle.sin(), angle.cos())


def target_range(reference, hip_guard, knee_guard):
    """Use the inside 97% of each existing leg protection interval."""
    limits = torch.stack((hip_guard.T, knee_guard), dim=1).reshape(4, 2)
    center = reference.clone()
    scale = torch.full_like(reference, WHEEL_SCALE)
    center[..., LEGS] = limits.mean(1)
    scale[..., LEGS] = .485 * (limits[:, 1] - limits[:, 0])
    return center, scale


def joint_to_motor(torque, linkage, side):
    """Map virtual torques to motor coordinates while preserving power."""
    motor = torque.clone()
    motor[..., KNEES] = side * linkage * torque[..., KNEES]
    motor[..., HIPS] = side * torque[..., HIPS] - motor[..., KNEES]
    return motor


def motor_to_joint(motor, linkage, side):
    torque = motor.clone()
    torque[..., HIPS] = side * (motor[..., HIPS] + motor[..., KNEES])
    torque[..., KNEES] = side * motor[..., KNEES] / linkage
    return torque


def targets_to_requests(action, q, qd, reference, linkage, side, spring, scale):
    """Pre-limit motor requests in board axes for one 2 ms PD tick."""
    error = reference + scale * action - q
    error[..., HIPS] = wrap(error[..., HIPS])
    torque = LEG_KP * error - LEG_KD * qd
    # Compensate the nominal elastic spring in the controller. The plant
    # still applies its physical force, seal friction, and damping normally.
    torque[..., KNEES] -= spring
    torque[..., WHEELS] = WHEEL_KD * (scale[..., WHEELS] * action[..., WHEELS] - qd[..., WHEELS])
    return joint_to_motor(torque, linkage, side)


def requests_to_targets(request, q, qd, reference, linkage, side, spring, scale):
    """Invert the same map. Out-of-range normalized targets stay detectable."""
    torque = motor_to_joint(request, linkage, side)
    torque[..., KNEES] += spring
    delta = q - reference + (torque + LEG_KD * qd) / LEG_KP
    delta[..., HIPS] = wrap(delta[..., HIPS])
    action = delta / scale
    action[..., WHEELS] = (qd[..., WHEELS] + request[..., WHEELS] / WHEEL_KD) / scale[..., WHEELS]
    return action


class VirtualLegTargets:
    def __init__(self, env, reference, scale):
        self.plant = env.plant
        self.reference = reference
        self.scale = scale
        self.action = torch.zeros_like(env.drive)
        self.zero_velocity = torch.zeros_like(env.drive)
        self.mask = torch.zeros_like(env.phase, dtype=torch.bool)
        self.active = torch.zeros_like(self.mask)

    def request(self, q, qd, direct):
        spring, _ = self.plant.spring(q, self.zero_velocity)
        motor = targets_to_requests(self.action, q, qd, self.reference,
                                    self.plant.linkage(q), self.plant.sign, spring, self.scale)
        return torch.where(self.mask[:, None], torch.where(self.active[:, None], motor, 0.), direct)
